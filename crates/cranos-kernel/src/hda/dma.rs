use core::sync::atomic::{Ordering, fence};

use cranos_runtime::audio::retry::Attempt;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::hda_dac_volume_gain_step;

use crate::cpu;
use crate::kprintln;
use crate::pci::{pci_read32, pci_write32};

use super::codec::HdaController;
use super::regs::{
    ASYNC_STOP_NS, BdlEntry, DISCONNECTS, FMT_48KHZ_16BIT_STEREO, LOST, MIC_BUF_BYTES, MIC_RUNNING,
    MIC_STREAM_TAG, OWNER, PCM_BUF_BYTES, REG_GCAP, SAMPLE_RATE, SD_BDPL, SD_BDPU, SD_CBL, SD_CTL,
    SD_FMT, SD_LPIB, SD_LVI, SD_STS, STREAM_TAG, mmio_r16, mmio_r32, mmio_w8, mmio_w16, mmio_w32,
    reset_link, start_rings,
};
use super::stream;

impl HdaController {
    pub(super) fn stop_mic_dma(&mut self) {
        MIC_RUNNING.store(false, Ordering::Release);
        let Some(sd) = self.sd_in_base else {
            return;
        };
        let ctl = mmio_r32(sd, SD_CTL);
        mmio_w32(sd, SD_CTL, ctl & !(1 << 1));
        let deadline = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & (1 << 1)) != 0 && cpu::now_nanos() < deadline {
            core::hint::spin_loop();
        }
        mmio_w8(sd, SD_STS, 0x1C);
    }

    pub(super) fn start_mic_dma(&mut self) -> bool {
        let Some(sd) = self.sd_in_base else {
            return false;
        };
        if self.mic_bdl_phys == 0 || self.mic_pcm_phys == 0 || self.adc_nids.is_empty() {
            return false;
        }
        self.stop_mic_dma();
        unsafe {
            core::ptr::write_bytes(self.mic_pcm_phys as *mut u8, 0, MIC_BUF_BYTES);
        }

        mmio_w32(sd, SD_CTL, 1);
        let d1 = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & 1) == 0 {
            if cpu::now_nanos() >= d1 {
                return false;
            }
            core::hint::spin_loop();
        }
        mmio_w32(sd, SD_CTL, 0);
        let d2 = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & 1) != 0 {
            if cpu::now_nanos() >= d2 {
                return false;
            }
            core::hint::spin_loop();
        }

        let part0 = MIC_BUF_BYTES / 2;
        let part1 = MIC_BUF_BYTES - part0;
        let bdl = self.mic_bdl_phys as *mut BdlEntry;
        unsafe {
            bdl.add(0).write_volatile(BdlEntry {
                addr: self.mic_pcm_phys,
                len: part0 as u32,
                ioc: 0,
            });
            bdl.add(1).write_volatile(BdlEntry {
                addr: self.mic_pcm_phys + part0 as u64,
                len: part1 as u32,
                ioc: 0,
            });
        }
        fence(Ordering::SeqCst);

        mmio_w8(sd, SD_STS, 0x1C);
        mmio_w32(sd, SD_CBL, MIC_BUF_BYTES as u32);
        mmio_w16(sd, SD_LVI, 1);
        mmio_w16(sd, SD_FMT, self.mic_fmt);
        mmio_w32(sd, SD_BDPL, self.mic_bdl_phys as u32);
        mmio_w32(sd, SD_BDPU, (self.mic_bdl_phys >> 32) as u32);
        fence(Ordering::SeqCst);

        self.mic_read_pos = 0;
        mmio_w32(sd, SD_CTL, (MIC_STREAM_TAG << 20) | (1 << 1));
        let deadline = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & (1 << 1)) == 0 {
            if cpu::now_nanos() >= deadline {
                self.stop_mic_dma();
                return false;
            }
            core::hint::spin_loop();
        }
        MIC_RUNNING.store(true, Ordering::Release);
        true
    }

    pub(super) fn stop_stream(&mut self) -> bool {
        self.stop_dma_and_zero(false)
    }

    pub(super) fn stop_dma_and_zero(&mut self, cancel_headset_clip: bool) -> bool {
        if !self.stop_dma_only(cancel_headset_clip) {
            return false;
        }
        unsafe { (self.pcm_phys as *mut u8).write_bytes(0, PCM_BUF_BYTES) };
        fence(Ordering::SeqCst);
        true
    }

    pub(super) fn stop_dma_only(&mut self, cancel_headset_clip: bool) -> bool {
        let sd = self.sd_out_base;
        let ctl = mmio_r32(sd, SD_CTL);
        mmio_w32(sd, SD_CTL, ctl & !(1 << 1));
        let deadline = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & (1 << 1)) != 0 {
            if cpu::now_nanos() >= deadline {
                self.lose("the stream did not stop");
                return false;
            }
            core::hint::spin_loop();
        }
        mmio_w8(sd, SD_STS, 0x1C);
        stream::RUNNING.store(false, Ordering::Release);
        if cancel_headset_clip {
            crate::vr_runtime::stop_host_pcm();
        }
        OWNER.store(0, Ordering::Release);
        ASYNC_STOP_NS.store(0, Ordering::Release);
        true
    }

    pub(super) fn reset_and_start_stream(&mut self, total_bytes: usize) -> bool {
        let sd = self.sd_out_base;
        if !self.stop_dma_only(false) {
            return false;
        }

        // Reset stream descriptor (SRST bit 0 -> 1 -> 0)
        mmio_w32(sd, SD_CTL, 1);
        let d1 = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & 1) == 0 {
            if cpu::now_nanos() >= d1 {
                return false;
            }
            core::hint::spin_loop();
        }
        mmio_w32(sd, SD_CTL, 0);
        let d2 = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & 1) != 0 {
            if cpu::now_nanos() >= d2 {
                return false;
            }
            core::hint::spin_loop();
        }

        // HDA requires >= 2 BDL entries and 128-byte-aligned total_bytes.
        let aligned = ((total_bytes + 255) & !255).clamp(256, PCM_BUF_BYTES);
        let half = (aligned / 2) & !127;
        let part0 = half.max(128);
        let part1 = aligned - part0;
        let bdl = self.bdl_phys as *mut BdlEntry;
        unsafe {
            bdl.add(0).write_volatile(BdlEntry {
                addr: self.pcm_phys,
                len: part0 as u32,
                ioc: 0,
            });
            bdl.add(1).write_volatile(BdlEntry {
                addr: self.pcm_phys + part0 as u64,
                len: part1 as u32,
                ioc: 0,
            });
        }
        fence(Ordering::SeqCst);

        mmio_w8(sd, SD_STS, 0x1C);
        mmio_w32(sd, SD_CBL, aligned as u32);
        mmio_w16(sd, SD_LVI, 1);
        mmio_w16(sd, SD_FMT, FMT_48KHZ_16BIT_STEREO);
        mmio_w32(sd, SD_BDPL, self.bdl_phys as u32);
        mmio_w32(sd, SD_BDPU, (self.bdl_phys >> 32) as u32);
        fence(Ordering::SeqCst);

        // Start output DMA with Stream Tag 1 + RUN bit
        mmio_w32(sd, SD_CTL, (STREAM_TAG << 20) | (1 << 1));
        let deadline = cpu::now_nanos() + 5_000_000;
        while mmio_r32(sd, SD_CTL) & (1 << 1) == 0 {
            if cpu::now_nanos() >= deadline {
                self.stop_stream();
                return false;
            }
            core::hint::spin_loop();
        }
        true
    }

    pub(super) fn lose(&mut self, reason: &str) {
        let ctl = mmio_r32(self.sd_out_base, SD_CTL);
        if ctl != u32::MAX && (ctl & (1 << 1)) != 0 {
            mmio_w32(self.sd_out_base, SD_CTL, ctl & !(1 << 1));
        }
        unsafe { (self.pcm_phys as *mut u8).write_bytes(0, PCM_BUF_BYTES) };
        fence(Ordering::SeqCst);
        stream::RUNNING.store(false, Ordering::Release);
        MIC_RUNNING.store(false, Ordering::Release);
        OWNER.store(0, Ordering::Release);
        ASYNC_STOP_NS.store(0, Ordering::Release);
        if self.retry.lose(cpu::now_nanos()) {
            DISCONNECTS.fetch_add(1, Ordering::AcqRel);
            kprintln!("[hda] Output lost: {}", reason);
            LOST.store(true, Ordering::Release);
        }
    }

    pub(super) fn restore(&mut self) -> Attempt {
        let (bus, dev, func) = self.pci_loc;
        if pci_read32(bus, dev, func, 0) as u16 != self.vendor {
            return Attempt::Empty;
        }
        // A power cycle clears the bus address and the command register.
        if pci_read32(bus, dev, func, 0x10) & !0xF != self.bar0 as u32 {
            pci_write32(bus, dev, func, 0x10, self.bar0 as u32);
            if self.bar0 >> 32 != 0 {
                pci_write32(bus, dev, func, 0x14, (self.bar0 >> 32) as u32);
            }
        }
        let command = pci_read32(bus, dev, func, 0x04) & 0xFFFF;
        pci_write32(bus, dev, func, 0x04, command | 0x06 | (1 << 10));
        // The specification requires a stopped stream before the reset.
        mmio_w32(self.sd_out_base, SD_CTL, 0);
        if let Some(sd_in) = self.sd_in_base {
            mmio_w32(sd_in, SD_CTL, 0);
            MIC_RUNNING.store(false, Ordering::Release);
        }
        if matches!(mmio_r16(self.bar0, REG_GCAP), 0 | 0xFFFF)
            || reset_link(self.bar0).is_none_or(|codecs| codecs & (1 << self.codec_addr) == 0)
        {
            return Attempt::Failed;
        }
        start_rings(self.bar0, self.corb_phys, self.rirb_phys);
        self.corb_wp = 0;
        self.rirb_rp = 0;
        let setup_len = self.setup.len();
        let mut done = true;
        for i in 0..setup_len {
            let Some((nid, payload)) = self.setup.get(i) else {
                break;
            };
            let answered = self.verb(nid, payload).is_some();
            if i == 0 {
                // The first setting powers the function group.
                cpu::busy_wait_us(1_000);
            }
            if !answered {
                done = false;
                break;
            }
        }
        if !done {
            return Attempt::Failed;
        }
        Attempt::Restored
    }

    pub(super) fn set_volume(&mut self, config: cranos_runtime::audio::AudioConfig) {
        let vol = u32::from(config.effective_speakers_volume_pct());
        for i in 0..self.dac_amps.len() {
            let (nid, nsteps) = self.dac_amps[i];
            let payload = if vol == 0 {
                0x3B080u32 // Output Left+Right amp mute bit (bit 7)
            } else {
                0x3B000u32 | hda_dac_volume_gain_step(nsteps, vol)
            };
            let _ = self.verb(nid, payload);
        }
    }

    pub(super) fn position(&self) -> Option<usize> {
        let control = mmio_r32(self.sd_out_base, SD_CTL);
        cranos_runtime::audio::player::position(control, self.read_lpib())
    }

    fn read_lpib(&self) -> u32 {
        mmio_r32(self.sd_out_base, SD_LPIB)
    }

    pub(super) fn verify_dma_silent(&mut self) -> (bool, u32) {
        let frames = (SAMPLE_RATE * 25) / 1000; // 25 ms
        let bytes = ((frames * 4 + 255) & !255).min(PCM_BUF_BYTES);
        unsafe {
            core::ptr::write_bytes(self.pcm_phys as *mut u8, 0, bytes);
        }
        if !self.reset_and_start_stream(bytes) {
            return (false, 0);
        }
        let mut max_lpib = 0u32;
        let deadline = cpu::now_nanos() + 30_000_000;
        while cpu::now_nanos() < deadline {
            let p = self.read_lpib();
            if p > max_lpib {
                max_lpib = p;
            }
            if max_lpib >= 256 {
                break;
            }
            cpu::busy_wait_us(500);
        }
        self.stop_stream();
        (max_lpib > 0, max_lpib)
    }
}
