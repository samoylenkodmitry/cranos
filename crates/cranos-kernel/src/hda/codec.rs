use core::sync::atomic::{Ordering, fence};

use cranos_runtime::audio::retry::Retry;
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::InlineCopyVec;
use cranos_runtime::kernel_io_drivers_hotpath::HdaVisitedSet;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{HdaConnList, HdaWidgetPath};
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::{
    HdaSetupVerbBuf, hda_amp_gain_step_from_cap, hda_dac_volume_gain_step,
};

use crate::cpu;
use crate::mem;

use super::regs::{
    FMT_48KHZ_16BIT_MONO, FMT_48KHZ_16BIT_STEREO, MIC_BUF_BYTES, MIC_STREAM_TAG, REG_CORBWP,
    REG_ICS, REG_ICW, REG_IRR, REG_RIRBSTS, REG_RIRBWP, STREAM_TAG, mmio_r16, mmio_r32, mmio_w8,
    mmio_w16, mmio_w32,
};

pub(super) struct HdaController {
    pub(super) pci_loc: (u8, u8, u8),
    pub(super) vendor: u16,
    pub(super) device: u16,
    pub(super) bar0: u64,
    pub(super) sd_out_base: u64,
    pub(super) sd_in_base: Option<u64>,
    pub(super) codec_addr: u8,
    pub(super) codec_vendor: u32,
    pub(super) dac_nids: InlineCopyVec<u8, 16>,
    pub(super) dac_amps: InlineCopyVec<(u8, u32), 16>,
    pub(super) pin_nids: InlineCopyVec<u8, 16>,
    pub(super) adc_nids: InlineCopyVec<u8, 16>,
    pub(super) mic_pin_nids: InlineCopyVec<u8, 16>,
    pub(super) mic_channels: u8,
    pub(super) mic_fmt: u16,
    pub(super) setup: HdaSetupVerbBuf,
    pub(super) corb_phys: u64,
    pub(super) rirb_phys: u64,
    pub(super) corb_entries: usize,
    pub(super) rirb_entries: usize,
    pub(super) corb_wp: usize,
    pub(super) rirb_rp: usize,
    pub(super) use_immediate: bool,
    pub(super) bdl_phys: u64,
    pub(super) pcm_phys: u64,
    pub(super) mic_bdl_phys: u64,
    pub(super) mic_pcm_phys: u64,
    pub(super) mic_read_pos: usize,
    pub(super) dma_verified: bool,
    pub(super) retry: Retry,
}

impl HdaController {
    fn send_verb_imm(&self, cmd: u32) -> Option<u32> {
        let deadline = cpu::now_nanos() + 10_000_000;
        while (mmio_r16(self.bar0, REG_ICS) & 1) != 0 {
            if cpu::now_nanos() >= deadline {
                return None;
            }
            core::hint::spin_loop();
        }
        // Clear IRV (write 1 to bit 1)
        mmio_w16(self.bar0, REG_ICS, 0x02);
        mmio_w32(self.bar0, REG_ICW, cmd);
        mmio_w16(self.bar0, REG_ICS, 0x01);
        let deadline2 = cpu::now_nanos() + 10_000_000;
        loop {
            let ics = mmio_r16(self.bar0, REG_ICS);
            if (ics & 0x02) != 0 && (ics & 0x01) == 0 {
                let resp = mmio_r32(self.bar0, REG_IRR);
                mmio_w16(self.bar0, REG_ICS, 0x02);
                return Some(resp);
            }
            if cpu::now_nanos() >= deadline2 {
                return None;
            }
            core::hint::spin_loop();
        }
    }

    fn send_verb_corb(&mut self, cmd: u32) -> Option<u32> {
        let next_wp = (self.corb_wp + 1) % self.corb_entries;
        unsafe {
            (self.corb_phys as *mut u32)
                .add(next_wp)
                .write_volatile(cmd);
        }
        fence(Ordering::SeqCst);
        self.corb_wp = next_wp;
        mmio_w16(self.bar0, REG_CORBWP, next_wp as u16);

        let deadline = cpu::now_nanos() + 12_000_000;
        loop {
            let hw_wp = (mmio_r16(self.bar0, REG_RIRBWP) as usize) % self.rirb_entries;
            if hw_wp != self.rirb_rp {
                fence(Ordering::SeqCst);
                while self.rirb_rp != hw_wp {
                    self.rirb_rp = (self.rirb_rp + 1) % self.rirb_entries;
                    let entry = unsafe {
                        let ptr = (self.rirb_phys as *const u32).add(self.rirb_rp * 2);
                        let resp = ptr.read_volatile();
                        let resp_ex = ptr.add(1).read_volatile();
                        (resp, resp_ex)
                    };
                    // Skip unsolicited responses (bit 4 in resp_ex)
                    if (entry.1 & 0x10) == 0 {
                        // Clear RINTFL/RIRBOIS so hardware/QEMU resets its RIRB response counter
                        mmio_w8(self.bar0, REG_RIRBSTS, 0x05);
                        return Some(entry.0);
                    }
                }
            }
            if cpu::now_nanos() >= deadline {
                return None;
            }
            core::hint::spin_loop();
        }
    }

    pub(super) fn verb(&mut self, nid: u8, payload: u32) -> Option<u32> {
        let cmd = ((self.codec_addr as u32) << 28) | ((nid as u32) << 20) | (payload & 0xF_FFFF);
        if self.use_immediate {
            self.send_verb_imm(cmd)
        } else {
            self.send_verb_corb(cmd)
        }
    }

    pub(super) fn get_param(&mut self, nid: u8, param: u8) -> u32 {
        self.verb(nid, 0xF0000 | (param as u32)).unwrap_or(0)
    }

    fn get_conn_list(&mut self, nid: u8) -> HdaConnList {
        let raw_len = self.get_param(nid, 0x0E);
        let long_form = (raw_len & 0x80) != 0;
        let count = (raw_len & 0x7F) as usize;
        let mut raw_nodes = [0u16; 128];
        let step = if long_form { 2 } else { 4 };
        let mut idx = 0usize;
        while idx < count {
            let word = self.verb(nid, 0xF0200 | (idx as u32)).unwrap_or(0);
            for k in 0..step {
                if idx + k >= count {
                    break;
                }
                raw_nodes[idx + k] = if long_form {
                    ((word >> (k * 16)) & 0xFFFF) as u16
                } else {
                    ((word >> (k * 8)) & 0xFF) as u16
                };
            }
            idx += step;
        }
        HdaConnList::expand(&raw_nodes[..count], long_form)
    }

    pub(super) fn find_dac_path(
        &mut self,
        nid: u8,
        depth: u8,
        visited: &mut HdaVisitedSet,
    ) -> Option<HdaWidgetPath> {
        if depth > 4 || visited.contains(nid) {
            return None;
        }
        visited.insert(nid);
        let wcaps = self.get_param(nid, 0x09);
        let wtype = (wcaps >> 20) & 0xF;
        if wtype == 0x0 && depth > 0 {
            return Some(HdaWidgetPath::empty());
        }
        let conns = self.get_conn_list(nid);
        let mut child_types = [0xFFu8; 32];
        for (idx, &child) in conns.as_slice().iter().enumerate() {
            let c_wcaps = self.get_param(child, 0x09);
            let c_type = ((c_wcaps >> 20) & 0xF) as u8;
            if idx < child_types.len() {
                child_types[idx] = c_type;
            }
            if c_type == 0x0 {
                // Direct Audio Output DAC (prefer analog over digital if possible)
                if (c_wcaps & (1 << 9)) == 0 {
                    return Some(HdaWidgetPath::single(child, idx as u8));
                }
            }
        }
        for (idx, &child) in conns.as_slice().iter().enumerate() {
            let c_type = if idx < child_types.len() && child_types[idx] != 0xFF {
                child_types[idx]
            } else {
                ((self.get_param(child, 0x09) >> 20) & 0xF) as u8
            };
            // Recurse through Audio Mixers (0x2) and Audio Selectors (0x3)
            if matches!(c_type, 0x2 | 0x3)
                && let Some(mut sub) = self.find_dac_path(child, depth + 1, visited)
                && sub.push_front(child, idx as u8)
            {
                return Some(sub);
            }
        }
        None
    }

    pub(super) fn set(&mut self, nid: u8, payload: u32) {
        if self.verb(nid, payload).is_some() {
            self.setup.push(nid, payload);
        }
    }

    pub(super) fn configure_output_path(
        &mut self,
        pin_nid: u8,
        pincap: u32,
        path: &[(u8, u8)],
    ) -> Option<(u8, u32)> {
        // Power pin to D0
        self.set(pin_nid, 0x70500);
        if let Some(&(_, first_idx)) = path.first() {
            let pin_conns = self.get_conn_list(pin_nid);
            if pin_conns.len() > 1 {
                self.set(pin_nid, 0x70100 | (first_idx as u32));
            }
        }
        // Enable Pin Widget OUT (+ HP amp if supported) and EAPD (critical for laptop speaker amps!)
        let mut pin_ctl = 0x40u32; // OUT_EN
        if (pincap & 0x08) != 0 {
            pin_ctl |= 0x80; // HP_EN
        }
        self.set(pin_nid, 0x70700 | pin_ctl);
        if (pincap & (1 << 16)) != 0 {
            self.set(pin_nid, 0x70C02); // EAPD enable
        }
        // Unmute pin output amplifier
        self.set(pin_nid, 0x3B000);

        let mut dac_info = None;
        for i in 0..path.len() {
            let (nid, _) = path[i];
            self.set(nid, 0x70500); // D0
            let wcaps = self.get_param(nid, 0x09);
            let wtype = (wcaps >> 20) & 0xF;
            if let Some(&(_, next_idx)) = path.get(i + 1) {
                // Select connection on selector & unmute input amp on mixer/selector
                if wtype == 0x3 {
                    self.set(nid, 0x70100 | (next_idx as u32));
                }
                self.set(nid, 0x37000 | ((next_idx as u32) << 8));
                // Also unmute output amp if mixer/selector has one
                self.set(nid, 0x3B000);
            }
            if wtype == 0x0 {
                // Configure Audio Output DAC: Stream 1, Channel 0, 48 kHz 16-bit stereo
                // Set the format first. QEMU ends the clock of a converter that
                // receives a format while its stream runs.
                self.set(nid, 0x20000 | (FMT_48KHZ_16BIT_STEREO as u32));
                self.set(nid, 0x70600 | (STREAM_TAG << 4));
                // Set DAC hardware amp to 0 dB / max clean step; software mixer scales live volume
                // and `set_hw_volume` tracks user Master Volume + Mute on hardware DAC amps.
                let amp_cap = self.get_param(nid, 0x12);
                let nsteps = (amp_cap >> 8) & 0x7F;
                let init_vol = crate::audio::config().volume_pct as u32;
                let gain = hda_dac_volume_gain_step(nsteps, init_vol);
                self.set(nid, 0x3B000 | gain);
                dac_info = Some((nid, nsteps));
            }
        }
        dac_info
    }

    fn find_input_pin_path(
        &mut self,
        nid: u8,
        depth: u8,
        visited: &mut HdaVisitedSet,
    ) -> Option<(u8, HdaWidgetPath)> {
        if depth > 4 || visited.contains(nid) {
            return None;
        }
        visited.insert(nid);
        let conns = self.get_conn_list(nid);
        let mut best: Option<(u8, HdaWidgetPath)> = None;
        for (idx, &child) in conns.as_slice().iter().enumerate() {
            let c_wcaps = self.get_param(child, 0x09);
            let c_type = (c_wcaps >> 20) & 0xF;
            let candidate = if c_type == 0x4 {
                let pincap = self.get_param(child, 0x0C);
                if (pincap & (1 << 5)) == 0 {
                    None
                } else {
                    let cfg = self.verb(child, 0xF1C00).unwrap_or(0);
                    let port_conn = (cfg >> 30) & 0x3;
                    let def_dev = (cfg >> 20) & 0xF;
                    if port_conn == 1 {
                        None
                    } else {
                        let prio = match (def_dev, port_conn) {
                            (0xA, 2) => Some(0u8), // Integrated/fixed mic
                            (0xA, _) => Some(1u8), // Mic-in jack
                            (0x8, _) => Some(2u8), // Line-in (QEMU hda-duplex)
                            (0x9, _) => Some(3u8), // Aux-in
                            _ => None,
                        };
                        prio.map(|p| (p, HdaWidgetPath::single(child, idx as u8)))
                    }
                }
            } else if matches!(c_type, 0x2 | 0x3) {
                self.find_input_pin_path(child, depth + 1, visited)
                    .and_then(|(p, mut sub)| sub.push_front(child, idx as u8).then_some((p, sub)))
            } else {
                None
            };
            if let Some((prio, path)) = candidate
                && best.as_ref().is_none_or(|(bp, _)| prio < *bp)
            {
                best = Some((prio, path));
            }
        }
        visited.remove(nid);
        best
    }

    fn amp_gain_step(
        &mut self,
        afg_nid: u8,
        nid: u8,
        wcaps: u32,
        is_input: bool,
        prefer_mid: bool,
    ) -> u32 {
        let present = if is_input {
            (wcaps & (1 << 1)) != 0
        } else {
            (wcaps & (1 << 2)) != 0
        };
        if !present {
            return 0;
        }
        let param = if is_input { 0x0D } else { 0x12 };
        let cap_nid = if (wcaps & (1 << 7)) != 0 {
            nid
        } else {
            afg_nid
        };
        let amp_cap = self.get_param(cap_nid, param);
        hda_amp_gain_step_from_cap(amp_cap, prefer_mid)
    }

    fn configure_input_path(
        &mut self,
        afg_nid: u8,
        adc_nid: u8,
        path: &[(u8, u8)],
    ) -> Option<(u8, u8, u16)> {
        let &(_, first_idx) = path.first()?;
        self.set(adc_nid, 0x70500); // Power ADC to D0
        let adc_wcaps = self.get_param(adc_nid, 0x09);
        let stereo = (adc_wcaps & 1) != 0;
        let channels = if stereo { 2u8 } else { 1u8 };
        let fmt = if stereo {
            FMT_48KHZ_16BIT_STEREO
        } else {
            FMT_48KHZ_16BIT_MONO
        };
        if self.get_conn_list(adc_nid).len() > 1 {
            self.set(adc_nid, 0x70100 | (first_idx as u32));
        }
        if (adc_wcaps & (1 << 1)) != 0 {
            let gain = self.amp_gain_step(afg_nid, adc_nid, adc_wcaps, true, true);
            self.set(adc_nid, 0x37000 | ((first_idx as u32) << 8) | gain);
        }
        // Set format before stream tag while the input stream is stopped.
        self.set(adc_nid, 0x20000 | (fmt as u32));
        self.set(adc_nid, 0x70600 | (MIC_STREAM_TAG << 4));

        let mut pin_nid = None;
        for i in 0..path.len() {
            let (nid, _) = path[i];
            self.set(nid, 0x70500); // D0
            let wcaps = self.get_param(nid, 0x09);
            let wtype = (wcaps >> 20) & 0xF;
            if let Some(&(_, next_idx)) = path.get(i + 1) {
                if wtype == 0x3 && self.get_conn_list(nid).len() > 1 {
                    self.set(nid, 0x70100 | (next_idx as u32));
                }
                if (wcaps & (1 << 1)) != 0 {
                    let gain = self.amp_gain_step(afg_nid, nid, wcaps, true, false);
                    self.set(nid, 0x37000 | ((next_idx as u32) << 8) | gain);
                }
                if (wcaps & (1 << 2)) != 0 {
                    let gain = self.amp_gain_step(afg_nid, nid, wcaps, false, false);
                    self.set(nid, 0x3B000 | gain);
                }
            } else {
                let pincap = self.get_param(nid, 0x0C);
                let cfg = self.verb(nid, 0xF1C00).unwrap_or(0);
                let def_dev = (cfg >> 20) & 0xF;
                let mut pin_ctl = 0x20u32; // IN_EN
                if def_dev == 0xA {
                    if (pincap & (1 << 12)) != 0 {
                        pin_ctl |= 0x04; // 80% VREF bias
                    } else if (pincap & (1 << 10)) != 0 {
                        pin_ctl |= 0x01; // 50% VREF bias
                    } else if (pincap & (1 << 13)) != 0 {
                        pin_ctl |= 0x05; // 100% VREF bias
                    }
                }
                self.set(nid, 0x70700 | pin_ctl);
                if (wcaps & (1 << 1)) != 0 {
                    let gain = self.amp_gain_step(afg_nid, nid, wcaps, true, false);
                    self.set(nid, 0x37000 | gain);
                }
                pin_nid = Some(nid);
            }
        }
        pin_nid.map(|pin| (pin, channels, fmt))
    }

    pub(super) fn init_mic_path(&mut self, afg_nid: u8, w_start: u8, w_count: u8) {
        if self.sd_in_base.is_none() {
            return;
        }
        let mut best: Option<(u8, u8, HdaWidgetPath)> = None;
        for nid in w_start..w_start.saturating_add(w_count) {
            let wcaps = self.get_param(nid, 0x09);
            let wtype = (wcaps >> 20) & 0xF;
            if wtype != 0x1 || (wcaps & (1 << 9)) != 0 {
                continue; // Not an analog Audio Input (ADC)
            }
            let mut visited = HdaVisitedSet::new();
            if let Some((prio, path)) = self.find_input_pin_path(nid, 0, &mut visited)
                && best.as_ref().is_none_or(|(bp, _, _)| prio < *bp)
            {
                best = Some((prio, nid, path));
            }
        }
        let Some((_, adc_nid, path)) = best else {
            return;
        };
        let (Some(bdl_phys), Some(pcm_phys)) = (
            mem::alloc_dma_zeroed(4096, 4096),
            mem::alloc_dma_zeroed(MIC_BUF_BYTES, 4096),
        ) else {
            return;
        };
        if let Some((pin_nid, channels, fmt)) =
            self.configure_input_path(afg_nid, adc_nid, path.as_slice())
        {
            self.mic_bdl_phys = bdl_phys;
            self.mic_pcm_phys = pcm_phys;
            self.mic_channels = channels;
            self.mic_fmt = fmt;
            self.adc_nids.push(adc_nid);
            self.mic_pin_nids.push(pin_nid);
        }
    }
}
