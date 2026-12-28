use alloc::string::String;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::audio::retry::{Attempt, Retry};
use cranos_runtime::hda_xhci_hotpath::{plan_hda_capture_chunk, upmix_mono_s16le_to_stereo};
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::InlineCopyVec;
use cranos_runtime::kernel_io_drivers_hotpath::{
    HdaSummaryView, HdaVisitedSet, write_hda_summary_line_into,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::HdaPinCandidates;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    hda_decode_pci_bdf, hda_sort_pci_indices_analog_first, hda_state_label,
};
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::HdaSetupVerbBuf;
use cranos_runtime::process::is_device_range;

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::pci::{self, pci_read32, pci_write32};

use super::codec::HdaController;
use super::regs::{
    ASYNC_STOP_NS, DEVICE, DISCONNECTED, DISCONNECTS, FMT_48KHZ_16BIT_STEREO, HDA_MIC_READY,
    HDA_READY, LOCATION, LOST, MIC_BUF_BYTES, MIC_CHUNK_BYTES, MIC_RING, MIC_RUNNING,
    PCM_BUF_BYTES, REG_CORBCTL, REG_GCAP, REG_INTCTL, REG_RIRBCTL, RESTARTS, SD_CTL, SD_LPIB,
    mmio_r16, mmio_r32, mmio_w8, mmio_w32, reset_link, start_rings,
};
use super::stream;

fn try_init_controller(pml4_phys: u64, dev: &pci::Device) -> Option<HdaController> {
    let lo = pci_read32(dev.bus, dev.dev, dev.func, 0x10);
    if lo == 0 || lo == 0xFFFF_FFFF || (lo & 1) != 0 {
        return None;
    }
    let is_64 = ((lo >> 1) & 0x3) == 2;
    let hi = if is_64 {
        pci_read32(dev.bus, dev.dev, dev.func, 0x14) as u64
    } else {
        0
    };
    let bar0 = (hi << 32) | ((lo & !0xF) as u64);
    if !is_device_range(bar0, 64 * 1024) {
        return None;
    }

    // Enable PCI Memory Space + Bus Master + disable legacy INTx (polling mode)
    let cmd = pci_read32(dev.bus, dev.dev, dev.func, 0x04);
    pci_write32(dev.bus, dev.dev, dev.func, 0x04, (cmd | 0x06) | (1 << 10));

    // Map 64 KiB HDA MMIO BAR0 as PAT UC
    cpu::set_identity_range_cache_attr(pml4_phys, bar0, 64 * 1024, cpu::PAT_UC_BITS);

    let gcap = mmio_r16(bar0, REG_GCAP);
    if gcap == 0 || gcap == 0xFFFF {
        kprintln!(
            "[hda] {:02x}:{:02x}.{} invalid GCAP={:#x} @ BAR0={:#x}",
            dev.bus,
            dev.dev,
            dev.func,
            gcap,
            bar0
        );
        return None;
    }
    let iss = ((gcap >> 8) & 0xF) as u64;
    let oss = ((gcap >> 12) & 0xF) as u64;
    if oss == 0 {
        kprintln!(
            "[hda] {:02x}:{:02x}.{} oss=0 GCAP={:#x}",
            dev.bus,
            dev.dev,
            dev.func,
            gcap
        );
        return None;
    }
    let sd_in_base = (iss > 0).then_some(bar0 + 0x80);
    let sd_out_base = bar0 + 0x80 + iss * 0x20;

    let Some(statests) = reset_link(bar0) else {
        kprintln!(
            "[hda] {:02x}:{:02x}.{} CRST timeout",
            dev.bus,
            dev.dev,
            dev.func
        );
        return None;
    };
    kprintln!(
        "[hda] Probe {:02x}:{:02x}.{} {:04x}:{:04x} BAR0={:#x} GCAP={:#x} STATESTS={:#x}",
        dev.bus,
        dev.dev,
        dev.func,
        dev.vendor,
        dev.device,
        bar0,
        gcap,
        statests
    );
    if statests == 0 {
        return None;
    }

    // Allocate DMA rings for CORB, RIRB, BDL, and 512 KiB PCM buffer
    let corb_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let rirb_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let bdl_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let pcm_phys = mem::alloc_dma_zeroed(PCM_BUF_BYTES, 4096)?;

    let (corb_entries, rirb_entries) = start_rings(bar0, corb_phys, rirb_phys);

    // Probe each responding codec address for an analog output path
    for cad in 0..15u8 {
        if (statests & (1 << cad)) == 0 {
            continue;
        }
        let mut ctrl = HdaController {
            pci_loc: (dev.bus, dev.dev, dev.func),
            vendor: dev.vendor,
            device: dev.device,
            bar0,
            sd_out_base,
            sd_in_base,
            codec_addr: cad,
            codec_vendor: 0,
            dac_nids: InlineCopyVec::new_with(0),
            dac_amps: InlineCopyVec::new_with((0, 0)),
            pin_nids: InlineCopyVec::new_with(0),
            adc_nids: InlineCopyVec::new_with(0),
            mic_pin_nids: InlineCopyVec::new_with(0),
            mic_channels: 2,
            mic_fmt: FMT_48KHZ_16BIT_STEREO,
            setup: HdaSetupVerbBuf::new(),
            corb_phys,
            rirb_phys,
            corb_entries,
            rirb_entries,
            corb_wp: 0,
            rirb_rp: 0,
            use_immediate: false,
            bdl_phys,
            pcm_phys,
            mic_bdl_phys: 0,
            mic_pcm_phys: 0,
            mic_read_pos: 0,
            dma_verified: false,
            retry: Retry::new(),
        };

        let vendor_id = match ctrl.verb(0, 0xF0000) {
            Some(v) if v != 0 && v != 0xFFFF_FFFF => v,
            corb_res => {
                // Try Immediate Command transport fallback
                ctrl.use_immediate = true;
                match ctrl.verb(0, 0xF0000) {
                    Some(v) if v != 0 && v != 0xFFFF_FFFF => v,
                    imm_res => {
                        kprintln!(
                            "[hda] cad={} vendor probe failed corb={:?} imm={:?}",
                            cad,
                            corb_res,
                            imm_res
                        );
                        continue;
                    }
                }
            }
        };
        ctrl.codec_vendor = vendor_id;

        // Discover Audio Function Group (AFG, type 0x01)
        let root_nodes = ctrl.get_param(0, 0x04);
        let start_fg = ((root_nodes >> 16) & 0xFF) as u8;
        let count_fg = (root_nodes & 0xFF) as u8;
        let mut afg_nid = None;
        for fg in start_fg..start_fg.saturating_add(count_fg) {
            let fg_type = ctrl.get_param(fg, 0x05) & 0xFF;
            if fg_type == 0x01 {
                afg_nid = Some(fg);
                break;
            }
        }
        let Some(afg) = afg_nid else {
            kprintln!(
                "[hda] cad={} vendor={:#x} no AFG (root_nodes={:#x})",
                cad,
                vendor_id,
                root_nodes
            );
            continue;
        };

        // Power AFG to D0 without resetting vendor BIOS pin configs
        ctrl.set(afg, 0x70500);
        cpu::busy_wait_us(1_000);

        // Scan AFG widgets for connected output pins (Speaker=1, LineOut=0, HPOut=2)
        let sub = ctrl.get_param(afg, 0x04);
        let w_start = ((sub >> 16) & 0xFF) as u8;
        let w_count = (sub & 0xFF) as u8;
        let mut candidate_pins = HdaPinCandidates::new();
        for nid in w_start..w_start.saturating_add(w_count) {
            let wcaps = ctrl.get_param(nid, 0x09);
            let wtype = (wcaps >> 20) & 0xF;
            if wtype != 0x4 {
                continue;
            }
            let pincap = ctrl.get_param(nid, 0x0C);
            if (pincap & (1 << 4)) == 0 {
                continue; // Not output capable
            }
            let cfg = ctrl.verb(nid, 0xF1C00).unwrap_or(0);
            let port_conn = (cfg >> 30) & 0x3;
            let def_dev = (cfg >> 20) & 0xF;
            if port_conn == 1 {
                continue; // No physical connection
            }
            let prio = match def_dev {
                0x1 => 0u8, // Speaker (top priority)
                0x0 => 1u8, // Line Out (QEMU hda-duplex)
                0x2 => 2u8, // Headphone Out
                _ => continue,
            };
            candidate_pins.push(prio, nid, pincap);
        }
        candidate_pins.sort_by_priority();

        for &(_, pin_nid, pincap) in candidate_pins.as_slice() {
            let mut visited = HdaVisitedSet::new();
            if let Some(path) = ctrl.find_dac_path(pin_nid, 0, &mut visited)
                && let Some((dac, nsteps)) =
                    ctrl.configure_output_path(pin_nid, pincap, path.as_slice())
            {
                if !ctrl.pin_nids.contains(&pin_nid) {
                    ctrl.pin_nids.push(pin_nid);
                }
                if !ctrl.dac_nids.contains(&dac) {
                    ctrl.dac_nids.push(dac);
                    ctrl.dac_amps.push((dac, nsteps));
                }
            }
        }

        if !ctrl.dac_nids.is_empty() {
            ctrl.init_mic_path(afg, w_start, w_count);
            let (dma_ok, lpib) = ctrl.verify_dma_silent();
            ctrl.dma_verified = dma_ok;
            kprintln!(
                "[hda] Ready {:02x}:{:02x}.{} {:04x}:{:04x} BAR0={:#x} codec={:#010x} pins={:?} dacs={:?} mic_pins={:?} adcs={:?} mic_ch={} mode={} dma_ok={} lpib={}",
                dev.bus,
                dev.dev,
                dev.func,
                dev.vendor,
                dev.device,
                bar0,
                vendor_id,
                ctrl.pin_nids,
                ctrl.dac_nids,
                ctrl.mic_pin_nids,
                ctrl.adc_nids,
                ctrl.mic_channels,
                if ctrl.use_immediate { "IMM" } else { "CORB" },
                dma_ok,
                lpib
            );
            return Some(ctrl);
        } else {
            kprintln!(
                "[hda] cad={} vendor={:#x} afg={} sub={:#x} found 0 DAC paths",
                cad,
                vendor_id,
                afg,
                sub
            );
        }
    }
    None
}

/// Discovers and initializes the primary analog Intel HD Audio PCIe controller.
pub fn init(pml4_phys: u64) -> bool {
    let all = pci::devices();
    let mut pci_idx = [0usize; 16];
    let mut is_nvidia = [false; 16];
    let mut dev_count = 0usize;
    for (idx, d) in all.iter().enumerate() {
        if d.class == 0x04 && d.subclass == 0x03 && dev_count < pci_idx.len() {
            pci_idx[dev_count] = idx;
            is_nvidia[dev_count] = d.vendor == 0x10DE;
            dev_count += 1;
        }
    }
    if dev_count == 0 {
        kprintln!("[hda] No PCIe HD Audio controller detected");
        return false;
    }
    // Prefer motherboard analog HDA (AMD/Intel) ahead of GPU HDMI HDA (NVIDIA 0x10DE).
    let mut order = [0usize; 16];
    for (slot, item) in order.iter_mut().enumerate().take(dev_count) {
        *item = slot;
    }
    hda_sort_pci_indices_analog_first(&is_nvidia[..dev_count], &mut order[..dev_count]);

    for &slot in &order[..dev_count] {
        let d = &all[pci_idx[slot]];
        if let Some(ctrl) = try_init_controller(pml4_phys, d) {
            let (bus, dev, func) = ctrl.pci_loc;
            let mic_ready =
                ctrl.sd_in_base.is_some() && !ctrl.adc_nids.is_empty() && ctrl.mic_pcm_phys != 0;
            LOCATION.store(u32::from_be_bytes([0, bus, dev, func]), Ordering::Release);
            *DEVICE.lock() = Some(ctrl);
            HDA_READY.store(true, Ordering::Release);
            HDA_MIC_READY.store(mic_ready, Ordering::Release);
            let cfg = crate::audio::config();
            crate::audio::sync_from_system_config(cfg);
            return true;
        }
    }
    kprintln!(
        "[hda] Found {} HDA device(s), none exposed an analog output codec",
        dev_count
    );
    false
}

pub fn is_ready() -> bool {
    HDA_READY.load(Ordering::Acquire)
}

/// Returns true when an analog Intel HDA input stream (ADC + connected input pin) is ready.
pub fn is_mic_ready() -> bool {
    HDA_MIC_READY.load(Ordering::Acquire) && !LOST.load(Ordering::Acquire)
}

/// Starts non-blocking 48 kHz 16-bit Intel HDA microphone DMA capture on input stream tag 2.
pub fn start_mic() -> bool {
    if !is_mic_ready() {
        return false;
    }
    if MIC_RUNNING.load(Ordering::Acquire) {
        return true;
    }
    MIC_RING.lock().clear();
    let mut device = DEVICE.lock();
    let Some(c) = device.as_mut() else {
        return false;
    };
    c.start_mic_dma()
}

/// Stops Intel HDA microphone DMA capture while preserving already-buffered samples for drain.
pub fn stop_mic() {
    if let Some(c) = DEVICE.lock().as_mut() {
        c.stop_mic_dma();
    } else {
        MIC_RUNNING.store(false, Ordering::Release);
    }
}

/// Advances the HDA microphone DMA read cursor, pushes decoded stereo frames into the bounded
/// ring buffer, and forwards S16LE audio to [`crate::audio::push_mic_pcm`] when `MicSource::Auto`
/// has no connected VR headset microphone.
pub fn poll_mic() {
    if !MIC_RUNNING.load(Ordering::Acquire) || !is_mic_ready() {
        return;
    }
    let forward_auto = crate::audio::config().mic_source == cranos_runtime::audio::MicSource::Auto
        && !crate::vr_runtime::is_connected();
    let mut raw = [0u8; MIC_CHUNK_BYTES];
    let mut stereo = [0u8; MIC_CHUNK_BYTES * 2];
    for _ in 0..(MIC_BUF_BYTES / MIC_CHUNK_BYTES) {
        let chunk = {
            let Some(mut device) = DEVICE.try_lock() else {
                break;
            };
            let Some(c) = device.as_mut() else {
                break;
            };
            let Some(sd) = c.sd_in_base else {
                c.stop_mic_dma();
                break;
            };
            if c.mic_pcm_phys == 0 {
                c.stop_mic_dma();
                break;
            }
            if (mmio_r32(sd, SD_CTL) & (1 << 1)) == 0 {
                c.stop_mic_dma();
                break;
            }
            let channels = c.mic_channels.max(1);
            let frame_bytes = usize::from(channels) * 2;
            let lpib = mmio_r32(sd, SD_LPIB) as usize;
            let rp = c.mic_read_pos;
            let raw_take =
                plan_hda_capture_chunk(lpib, rp, MIC_BUF_BYTES, frame_bytes, MIC_CHUNK_BYTES);
            if raw_take == 0 {
                break;
            }
            fence(Ordering::Acquire);
            let src_base = c.mic_pcm_phys as usize + rp;
            if (src_base & 3) == 0 && (raw_take & 3) == 0 {
                let (dst_dwords, _) = raw[..raw_take].as_chunks_mut::<4>();
                for (slot, dst_dw) in dst_dwords.iter_mut().enumerate() {
                    let word = unsafe { (src_base as *const u32).add(slot).read_volatile() };
                    *dst_dw = word.to_le_bytes();
                }
            } else {
                let (dst_words, _) = raw[..raw_take].as_chunks_mut::<2>();
                for (slot, dst_w) in dst_words.iter_mut().enumerate() {
                    let sample = unsafe { (src_base as *const u16).add(slot).read_volatile() };
                    *dst_w = sample.to_le_bytes();
                }
            }
            c.mic_read_pos = (rp + raw_take) % MIC_BUF_BYTES;
            (raw_take, channels)
        };
        let (raw_take, channels) = chunk;
        let stereo_bytes = if channels == 1 {
            let out_len = upmix_mono_s16le_to_stereo(&raw[..raw_take], &mut stereo);
            &stereo[..out_len]
        } else {
            &raw[..raw_take]
        };
        MIC_RING.lock().push_stereo_s16le(stereo_bytes);
        if forward_auto {
            crate::audio::push_mic_pcm(stereo_bytes);
        }
    }
}

/// Drains captured 48 kHz interleaved stereo `f32` samples (`[-1.0, 1.0)`) from the HDA mic ring.
pub fn drain_mic_f32(dst: &mut [f32]) -> usize {
    MIC_RING.lock().drain_f32(dst)
}

/// The output exists and has not lost its device.
pub fn is_usable() -> bool {
    is_ready() && !LOST.load(Ordering::Acquire)
}

pub fn restarts() -> u64 {
    RESTARTS.load(Ordering::Acquire)
}

pub fn disconnects() -> u64 {
    DISCONNECTS.load(Ordering::Acquire)
}

/// Cleanly disconnects the active Intel HDA audio output mid-stream, quiescing DMA, verb rings,
/// and PCM memory without disturbing active streaming clients, holding the output in `lost`
/// state until [`restart_output`] re-initializes hardware.
pub fn disconnect_output() -> Result<(), &'static str> {
    if !is_ready() {
        return Err("no audio output device");
    }
    stream::with_player_and_device(|player, c| {
        player.on_output_lost();
        c.stop_mic_dma();
        let _ = c.stop_dma_and_zero(false);
        if mmio_r16(c.bar0, REG_GCAP) != 0xFFFF {
            mmio_w32(c.bar0, REG_INTCTL, 0);
            mmio_w8(c.bar0, REG_CORBCTL, 0);
            mmio_w8(c.bar0, REG_RIRBCTL, 0);
        }
        DISCONNECTED.store(true, Ordering::Release);
        if !LOST.swap(true, Ordering::AcqRel) {
            DISCONNECTS.fetch_add(1, Ordering::AcqRel);
        }
        kprintln!("[hda] Output disconnected");
    })
    .ok_or("no audio output device")
}

/// Re-initializes the Intel HDA controller, CORB/RIRB rings, codec widget verbs, and DMA stream
/// after a disconnect or fault so active streams resume cleanly with zero stale ring pointers.
pub fn restart_output() -> Result<(), &'static str> {
    if !is_ready() {
        return Err("no audio output device");
    }
    let amp_cfg = crate::audio::amplifier_config();
    stream::with_player_and_device(|player, c| {
        player.on_output_lost();
        c.stop_mic_dma();
        let _ = c.stop_dma_and_zero(false);
        let attempt = c.restore();
        let now = cpu::now_nanos();
        if attempt != Attempt::Restored {
            DISCONNECTED.store(false, Ordering::Release);
            LOST.store(true, Ordering::Release);
            c.retry.tried(now, attempt);
            return Err("audio output restart failed");
        }
        let (dma_ok, _) = c.verify_dma_silent();
        c.dma_verified = dma_ok;
        if !dma_ok {
            DISCONNECTED.store(false, Ordering::Release);
            LOST.store(true, Ordering::Release);
            c.retry.tried(now, Attempt::Failed);
            return Err("audio output DMA verification failed");
        }
        DISCONNECTED.store(false, Ordering::Release);
        c.retry.tried(now, Attempt::Restored);
        RESTARTS.fetch_add(1, Ordering::AcqRel);
        LOST.store(false, Ordering::Release);
        c.set_volume(amp_cfg);
        kprintln!("[hda] Output restarted (restarts={})", restarts());
        Ok(())
    })
    .ok_or("no audio output device")?
}

pub fn is_playing() -> bool {
    is_usable()
        && (stream::RUNNING.load(Ordering::Acquire) || ASYNC_STOP_NS.load(Ordering::Acquire) != 0)
}

pub fn state() -> &'static str {
    hda_state_label(is_ready(), is_usable(), is_playing())
}

pub fn summary_line() -> String {
    let stream::Status {
        underruns,
        dropped_frames,
        ..
    } = stream::status();
    match DEVICE.lock().as_ref().filter(|_| is_ready()) {
        Some(c) => {
            let view = HdaSummaryView {
                pci_loc: c.pci_loc,
                vendor: c.vendor,
                device: c.device,
                codec_vendor: c.codec_vendor,
                pin_nids: &c.pin_nids,
                dac_nids: &c.dac_nids,
                dma_verified: c.dma_verified,
                output_state: state(),
                restarts: restarts(),
                underruns,
                dropped_frames,
            };
            let mut out = String::with_capacity(160);
            let _ = write_hda_summary_line_into(&mut out, &view);
            out
        }
        None => String::from("none"),
    }
}

/// Returns the PCI `(bus, dev, func)` of the initialized HDA audio controller, if any.
pub fn claimed_pci_bdf() -> Option<(u8, u8, u8)> {
    hda_decode_pci_bdf(is_ready(), LOCATION.load(Ordering::Acquire))
}

/// Programs real Intel HDA DAC output amplifier gain and mute bits across all configured DACs.
/// The restoration of a lost output applies the current volume.
pub fn set_hw_volume(config: cranos_runtime::audio::AudioConfig) {
    if is_usable()
        && let Some(c) = DEVICE.lock().as_mut()
    {
        c.set_volume(config);
    }
}

/// Stops local Intel HDA DMA playback without clearing CranVR headset audio state.
pub fn stop_speakers_only() {
    if let Some(c) = DEVICE.lock().as_mut().filter(|_| is_usable()) {
        let _ = c.stop_dma_and_zero(false);
    }
}

pub fn stop() {
    ASYNC_STOP_NS.store(0, Ordering::Release);
    if let Some(c) = DEVICE.lock().as_mut().filter(|_| is_usable()) {
        c.stop_dma_and_zero(true);
    } else {
        crate::vr_runtime::stop_host_pcm();
    }
}

fn stop_natural() {
    ASYNC_STOP_NS.store(0, Ordering::Release);
    if let Some(c) = DEVICE.lock().as_mut().filter(|_| is_usable()) {
        c.stop_dma_and_zero(false);
    }
}

/// Stops stream, CORB, and RIRB DMA engines before ACPI S3 sleep while keeping controller
/// metadata intact so [`resume_after_s3`] can restore the codec without reallocation.
pub fn suspend_for_s3() {
    let Some((bus, dev, func)) = claimed_pci_bdf() else {
        return;
    };
    ASYNC_STOP_NS.store(0, Ordering::Release);
    if let Some(mut device) = DEVICE.try_lock()
        && let Some(c) = device.as_mut()
    {
        c.stop_mic_dma();
        c.stop_stream();
        mmio_w32(c.bar0, REG_INTCTL, 0);
        mmio_w8(c.bar0, REG_CORBCTL, 0);
        mmio_w8(c.bar0, REG_RIRBCTL, 0);
    }
    pci::pci_disable_bus_master(bus, dev, func);
}

fn finish_restore(c: &mut HdaController) {
    DISCONNECTED.store(false, Ordering::Release);
    LOST.store(false, Ordering::Release);
    c.set_volume(crate::audio::amplifier_config());
}

/// Restores the Intel HD Audio controller and codec verbs after ACPI S3 resume.
pub fn resume_after_s3() -> bool {
    if !is_ready() {
        return false;
    }
    if let Some(c) = DEVICE.lock().as_mut() {
        match c.restore() {
            Attempt::Restored => {
                finish_restore(c);
                return true;
            }
            other => {
                c.retry.tried(cpu::now_nanos(), other);
                LOST.store(true, Ordering::Release);
            }
        }
    }
    false
}

/// Stops stream, CORB, and RIRB DMA engines and clears PCI bus-mastering before reboot.
pub fn shutdown() {
    let Some((bus, dev, func)) = claimed_pci_bdf() else {
        return;
    };
    HDA_READY.store(false, Ordering::Release);
    HDA_MIC_READY.store(false, Ordering::Release);
    // A fault can reboot the machine while this core holds the lock. The end of
    // bus mastering stops all DMA of the controller in that case.
    let deadline = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < deadline {
        if let Some(mut device) = DEVICE.try_lock() {
            if let Some(c) = device.as_mut() {
                c.stop_mic_dma();
                c.stop_stream();
                mmio_w32(c.bar0, REG_INTCTL, 0);
                mmio_w8(c.bar0, REG_CORBCTL, 0);
                mmio_w8(c.bar0, REG_RIRBCTL, 0);
            }
            break;
        }
        core::hint::spin_loop();
    }
    pci::pci_disable_bus_master(bus, dev, func);
}

/// Stops an expired clip, restores a lost output and feeds the stream. Called from the kernel
/// idle/present loops.
pub fn poll() {
    let now = cpu::now_nanos();
    if LOST.load(Ordering::Acquire)
        && !DISCONNECTED.load(Ordering::Acquire)
        && let Some(c) = DEVICE.lock().as_mut()
        && c.retry.is_due(now)
    {
        let attempt = c.restore();
        c.retry.tried(cpu::now_nanos(), attempt);
        if attempt == Attempt::Restored {
            RESTARTS.fetch_add(1, Ordering::AcqRel);
            finish_restore(c);
            kprintln!("[hda] Output restored");
        }
    }
    let stop_at = ASYNC_STOP_NS.load(Ordering::Acquire);
    if stop_at == 0 {
        stream::poll();
    } else if now >= stop_at {
        stop_natural();
        stream::poll();
    } else {
        stream::poll_headset_only();
    }
    poll_mic();
}
