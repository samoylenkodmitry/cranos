use core::sync::atomic::Ordering;

use cranos_runtime::audio::retry::Retry;
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::InlineCopyVec;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::hda_sort_pci_indices_analog_first;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::HdaSetupVerbBuf;
use cranos_runtime::process::is_device_range;

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::pci::{self, pci_read32, pci_write32};

use super::super::codec::HdaController;
use super::super::regs::{
    DEVICE, FMT_48KHZ_16BIT_STEREO, HDA_MIC_READY, HDA_READY, LOCATION, PCM_BUF_BYTES, REG_GCAP,
    mmio_r16, reset_link, start_rings,
};
use super::codec_probe::probe_codec;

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
        let ctrl = HdaController {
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
        if let Some(ready) = probe_codec(ctrl) {
            return Some(ready);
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
