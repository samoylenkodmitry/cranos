use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::collect_nvidia_slot_bdfs_by;
use cranos_runtime::kernel_iommu_s3_handoff_hotpath::{decode_pci_bar_raw, gop_overlaps_ram_range};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::InlineBdfSet;
use cranos_x86::iommu::{
    BootDisplayEvidence, PCI_CMD_MEM_SPACE, PciDeviceTarget, PciMmioBarInfo,
    validate_driver_pci_target_with_boot_display,
};
use cranos_x86::pci::NVIDIA_VENDOR_ID;

use crate::ahci;
use crate::forensics;
use crate::hda;
use crate::net;
use crate::nvme;
use crate::pci::{self, pci_read32};
use crate::virtio_gpu;
use crate::xhci;

fn read_all_pci_mmio_bars() -> Vec<PciMmioBarInfo> {
    let mut bars = Vec::with_capacity(16);
    for d in pci::devices() {
        let id = pci_read32(d.bus, d.dev, d.func, 0x00);
        if id == 0xFFFF_FFFF || (id & 0xFFFF) == 0xFFFF {
            continue;
        }
        let cmd_status = pci_read32(d.bus, d.dev, d.func, 0x04);
        let hdr_reg = pci_read32(d.bus, d.dev, d.func, 0x0C);
        if cmd_status == 0xFFFF_FFFF || hdr_reg == 0xFFFF_FFFF {
            continue;
        }
        let header_type = ((hdr_reg >> 16) & 0x7F) as u8;
        let bar_count: u8 = match header_type {
            0x00 => 6,
            0x01 => 2,
            _ => 0,
        };
        let mem_enabled = (cmd_status & u32::from(PCI_CMD_MEM_SPACE)) != 0;
        let is_display = d.class == 0x03;
        let mut bar = 0u8;
        while bar < bar_count {
            let lo = pci_read32(d.bus, d.dev, d.func, 0x10 + bar * 4);
            let can_64 =
                ((lo >> 1) & 0x3) == 2 && bar + 1 < bar_count && (lo & 1) == 0 && lo != 0xFFFF_FFFF;
            let hi = can_64.then(|| pci_read32(d.bus, d.dev, d.func, 0x10 + (bar + 1) * 4));
            bar += decode_pci_bar_raw(
                d.bus,
                d.dev,
                d.func,
                lo,
                hi,
                bar + 1 < bar_count,
                is_display,
                mem_enabled,
                &mut bars,
            );
        }
    }
    bars
}

fn boot_display_evidence() -> BootDisplayEvidence {
    let (fb_phys, fb_size, _, _, _, _) = forensics::gop_framebuffer_info();
    let gop_in_ram = fb_phys != 0
        && fb_size != 0
        && gop_overlaps_ram_range(fb_phys, fb_size, &forensics::memory_map_snapshot());
    BootDisplayEvidence {
        gop_fb_phys: fb_phys,
        gop_fb_bytes: fb_size,
        gop_in_ram,
    }
}

pub(in super::super) fn validate_host_driver_pci_target(
    target: PciDeviceTarget,
) -> Result<(), String> {
    let claimed = claimed_host_pci_bdfs();
    if target.class_code == 0x03 {
        let boot = boot_display_evidence();
        let bars = read_all_pci_mmio_bars();
        validate_driver_pci_target_with_boot_display(target, claimed.as_slice(), boot, &bars)
    } else {
        validate_driver_pci_target_with_boot_display(
            target,
            claimed.as_slice(),
            BootDisplayEvidence {
                gop_fb_phys: 0,
                gop_fb_bytes: 0,
                gop_in_ram: false,
            },
            &[],
        )
    }
}

fn claimed_host_pci_bdfs() -> InlineBdfSet<64> {
    let mut bdfs: InlineBdfSet<64> = InlineBdfSet::new();
    bdfs.extend_unique(net::claimed_pci_bdfs());
    bdfs.extend_unique(nvme::claimed_pci_bdfs());
    bdfs.extend_unique(ahci::claimed_pci_bdfs());
    for (bus, dev, func, _, _, _) in xhci::controllers_info() {
        let _ = bdfs.insert_unique((bus, dev, func));
    }
    if let Some(loc) = hda::claimed_pci_bdf() {
        let _ = bdfs.insert_unique(loc);
    }
    if let Some(loc) = virtio_gpu::claimed_pci_bdf() {
        let _ = bdfs.insert_unique(loc);
    }
    if let Some(loc) = crate::hw_watchdog::claimed_pci_bdf() {
        let _ = bdfs.insert_unique(loc);
    }
    // Protect all NVIDIA GPU slot functions managed by the kernel GPU arbiter / nvgpu.
    collect_nvidia_slot_bdfs_by(
        pci::devices(),
        NVIDIA_VENDOR_ID,
        |d| (d.bus, d.dev, d.func, d.vendor),
        &mut bdfs,
    );
    bdfs
}
