//! PCI configuration-space helpers, FLR, BAR sizing, claimed-device validation, and exclusive
//! `PciFunctionLease` ownership for Ring-3 drivers and IOMMU isolation domains.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::collect_nvidia_slot_bdfs_by;
use cranos_runtime::kernel_iommu_s3_handoff_hotpath::{
    decode_pci_bar_raw, gop_overlaps_ram_range, parse_pci_bridge_bus_range,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::InlineBdfSet;
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_pci_bar_error_into, write_pci_bar_geometry_err_into, write_pci_bar_type_err_into,
    write_pci_bdf_error_into, write_pci_vid_did_mismatch_into, write_u64_framed_err_into,
};
use cranos_x86::iommu::{
    BootDisplayEvidence, EDU_REG_DMA_CMD, FlrResult, PCI_CMD_INTX_DISABLE, PCI_CMD_MEM_SPACE,
    PciDeviceTarget, PciFuncInfo, PciMmioBarInfo, PciMsixCapability, ProbedPciBar,
    parse_pci_msix_capability_optional, quiesce_pci_command,
    validate_driver_pci_target_with_boot_display,
};
use cranos_x86::pci::{
    NVIDIA_VENDOR_ID, PCI_CAP_ID_PCIE, PciBarKindErr, QEMU_EDU_DEVICE, QEMU_EDU_VENDOR,
    classify_mmio_bar_lo, compute_mmio_bar_size, decode_mmio_bar_base, decode_pci_target_regs,
    is_upper_half_of_64bit_bar, pci_cfg_word_extract, pci_cfg_word_merge,
    validate_mmio_bar_geometry,
};

use crate::ahci;
use crate::cpu;
use crate::forensics;
use crate::hda;
use crate::net;
use crate::nvme;
use crate::pci::{self, pci_read32, pci_write32};
use crate::ring0;
use crate::virtio_gpu;
use crate::xhci;

use super::probes::wait_edu_dma_idle;
use super::state::{PCI_RESERVATIONS, is_quarantined};

pub(super) fn read_pci_cfg_header(bus: u8, dev: u8, func: u8) -> [u8; 256] {
    let mut cfg = [0u8; 256];
    for dw in 0..64usize {
        let val = pci_read32(bus, dev, func, (dw * 4) as u8);
        cfg[dw * 4..dw * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    cfg
}

/// Probes whether the exclusively leased PCI function exposes a PCIe MSI-X capability
/// (`cap_id == 0x11`) independently of whether MSI (`0x05`) is also present or `PciIrq` was
/// requested, returning the decoded table/PBA layout so every `PciMmio` BAR grant can reject
/// overlap with the kernel-owned MSI-X table or PBA while preserving devices without interrupts.
pub fn probe_pci_msix_capability(
    lease: &PciFunctionLease,
) -> Result<Option<PciMsixCapability>, String> {
    let t = lease.target();
    let cfg = read_pci_cfg_header(t.bus, t.dev, t.func);
    parse_pci_msix_capability_optional(&cfg)
}

/// Reads one 4-byte-aligned dword from the leased PCI function's standard configuration header.
pub fn read_leased_pci_cfg32(lease: &PciFunctionLease, offset: u8) -> u32 {
    let t = lease.target();
    pci_read32(t.bus, t.dev, t.func, offset & 0xFC)
}

pub(super) fn find_pci_cap(bus: u8, dev: u8, func: u8, cap_id: u8) -> Option<u8> {
    let status = (pci_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (status & (1 << 4)) == 0 {
        return None;
    }
    let mut ptr = (pci_read32(bus, dev, func, 0x34) as u8) & 0xFC;
    for _ in 0..48 {
        if ptr < 0x40 {
            break;
        }
        let hdr = pci_read32(bus, dev, func, ptr);
        if (hdr & 0xFF) as u8 == cap_id {
            return Some(ptr);
        }
        let next = ((hdr >> 8) as u8) & 0xFC;
        if next == ptr {
            break;
        }
        ptr = next;
    }
    None
}

pub(super) fn pci_write16(bus: u8, dev: u8, func: u8, off: u8, val: u16) {
    let aligned = off & 0xFC;
    let cur = pci_read32(bus, dev, func, aligned);
    pci_write32(bus, dev, func, aligned, pci_cfg_word_merge(cur, off, val));
}

pub(super) fn pci_read16(bus: u8, dev: u8, func: u8, off: u8) -> u16 {
    let aligned = off & 0xFC;
    pci_cfg_word_extract(pci_read32(bus, dev, func, aligned), off)
}

fn wait_trans_pending_clear(bus: u8, dev: u8, func: u8, pcie_cap: u8) -> bool {
    let tp_start = cpu::now_nanos();
    while cpu::now_nanos().saturating_sub(tp_start) < 100_000_000 {
        if (pci_read16(bus, dev, func, pcie_cap + 0x0A) & (1 << 5)) == 0 {
            return true;
        }
        cpu::busy_wait_us(500);
    }
    false
}

pub(super) fn quiesce_pci_dma(bus: u8, dev: u8, func: u8) -> bool {
    let cur = pci_read16(bus, dev, func, 0x04);
    pci_write16(bus, dev, func, 0x04, quiesce_pci_command(cur));
    if let Some(cap) = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE) {
        wait_trans_pending_clear(bus, dev, func, cap)
    } else {
        cpu::busy_wait_us(1_000);
        true
    }
}

pub(super) fn discover_nvidia_slot_funcs() -> Vec<PciFuncInfo> {
    let devs = ring0::gpu_devices();
    let Some(primary) = devs.iter().find(|d| d.vendor == NVIDIA_VENDOR_ID) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(4);
    for func in 0..8u8 {
        let id = pci_read32(primary.bus, primary.dev, func, 0x00);
        let vendor = (id & 0xFFFF) as u16;
        if vendor == 0xFFFF || vendor == 0 {
            continue;
        }
        let device = (id >> 16) as u16;
        let pcie_cap = find_pci_cap(primary.bus, primary.dev, func, PCI_CAP_ID_PCIE);
        let flr_supported = pcie_cap
            .is_some_and(|c| (pci_read32(primary.bus, primary.dev, func, c + 4) & (1 << 28)) != 0);
        out.push(PciFuncInfo {
            bus: primary.bus,
            dev: primary.dev,
            func,
            vendor,
            device,
            flr_supported,
        });
    }
    out
}

pub(super) fn pci_bridge_bus_range(bus: u8, dev: u8, func: u8) -> Option<(u8, u8)> {
    let id = pci_read32(bus, dev, func, 0x00);
    let hdr_reg = pci_read32(bus, dev, func, 0x0C);
    let bus_reg = pci_read32(bus, dev, func, 0x18);
    parse_pci_bridge_bus_range(id, hdr_reg, bus_reg, bus)
}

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

pub(super) fn validate_host_driver_pci_target(target: PciDeviceTarget) -> Result<(), String> {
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

/// Validates that an unclaimed, non-boot-critical PCI function with exact `expected_vid:expected_did`
/// is live at `bus:dev.func`.
pub fn probe_unclaimed_pci_device(
    bus: u8,
    dev: u8,
    func: u8,
    expected_vid: u16,
    expected_did: u16,
) -> Result<PciDeviceTarget, String> {
    if dev >= 32 || func >= 8 {
        let mut msg = String::new();
        write_pci_bdf_error_into("invalid PCI BDF ", (bus, dev, func), "", &mut msg);
        return Err(msg);
    }
    let target = read_pci_target(bus, dev, func).ok_or_else(|| {
        let mut msg = String::new();
        write_pci_bdf_error_into("no PCI device present at ", (bus, dev, func), "", &mut msg);
        msg
    })?;
    if target.vendor != expected_vid || target.device != expected_did {
        let mut msg = String::new();
        write_pci_vid_did_mismatch_into(
            (bus, dev, func),
            (target.vendor, target.device),
            (expected_vid, expected_did),
            &mut msg,
        );
        return Err(msg);
    }
    validate_host_driver_pci_target(target)?;
    Ok(target)
}

/// Exclusive RAII ownership lease for an unclaimed, non-boot-critical PCI function.
///
/// Required by type signature before any BAR sizing, `PCI_COMMAND` write, MMIO enable, or IOMMU
/// attach so concurrent MMIO-only drivers, DMA drivers, and `/vm/iommu/driver_probe` can never
/// race on or touch a reserved or quarantined PCI function.
pub struct PciFunctionLease {
    target: PciDeviceTarget,
    active: bool,
}

impl PciFunctionLease {
    pub fn acquire(target: PciDeviceTarget) -> Result<Self, String> {
        validate_host_driver_pci_target(target)?;
        let mut table = PCI_RESERVATIONS.lock();
        if virtio_gpu::claimed_pci_bdf() == Some((target.bus, target.dev, target.func)) {
            let mut msg = String::new();
            write_pci_bdf_error_into(
                "PCI function ",
                (target.bus, target.dev, target.func),
                " is claimed by the kernel virtio-gpu driver",
                &mut msg,
            );
            return Err(msg);
        }
        table.try_reserve((target.bus, target.dev, target.func), is_quarantined())?;
        Ok(Self {
            target,
            active: true,
        })
    }

    pub const fn target(&self) -> PciDeviceTarget {
        self.target
    }

    /// Permanently quarantines this PCI function so no subsequent MMIO or DMA driver can touch it
    /// until reboot.
    pub fn quarantine_forever(&mut self) {
        if self.active {
            self.active = false;
            PCI_RESERVATIONS.lock().quarantine((
                self.target.bus,
                self.target.dev,
                self.target.func,
            ));
        }
    }
}

impl Drop for PciFunctionLease {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            PCI_RESERVATIONS
                .lock()
                .release((self.target.bus, self.target.dev, self.target.func));
        }
    }
}

/// Safely sizes and returns an assigned MMIO BAR on an exclusively reserved unclaimed PCI function,
/// keeping `PCI_COMMAND` silenced (`INTX_DISABLE`, Bus Master & Memory disabled) during BAR sizing.
pub fn probe_unclaimed_pci_bar_mmio(
    lease: &PciFunctionLease,
    bar_index: u8,
) -> Result<ProbedPciBar, String> {
    if bar_index >= 6 {
        let mut msg = String::with_capacity(32);
        write_u64_framed_err_into("invalid PCI BAR index ", u64::from(bar_index), "", &mut msg);
        return Err(msg);
    }
    let target = lease.target();
    validate_host_driver_pci_target(target)?;
    let (bus, dev, func) = (target.bus, target.dev, target.func);
    let mut prior = [0u32; 6];
    for (i, slot) in prior.iter_mut().enumerate().take(usize::from(bar_index)) {
        *slot = pci_read32(bus, dev, func, 0x10 + (i as u8) * 4);
    }
    if is_upper_half_of_64bit_bar(&prior[..usize::from(bar_index)]) {
        let mut msg = String::with_capacity(64);
        write_pci_bar_error_into(
            (bus, dev, func),
            "BAR",
            bar_index,
            " is upper dword of a 64-bit BAR",
            &mut msg,
        );
        return Err(msg);
    }
    let off_lo = 0x10 + bar_index * 4;
    let orig_lo = pci_read32(bus, dev, func, off_lo);
    let is_64 = match classify_mmio_bar_lo(bar_index, orig_lo) {
        Ok(wide) => wide,
        Err(PciBarKindErr::IoSpace) => {
            let mut msg = String::with_capacity(64);
            write_pci_bar_error_into(
                (bus, dev, func),
                "BAR",
                bar_index,
                " is I/O space, not MMIO",
                &mut msg,
            );
            return Err(msg);
        }
        Err(PciBarKindErr::WideOutOfRange) => {
            let mut msg = String::with_capacity(64);
            write_pci_bar_error_into(
                (bus, dev, func),
                "64-bit BAR",
                bar_index,
                " out of range",
                &mut msg,
            );
            return Err(msg);
        }
        Err(PciBarKindErr::UnsupportedType(bar_type)) => {
            let mut msg = String::with_capacity(64);
            write_pci_bar_type_err_into((bus, dev, func), bar_index, bar_type, &mut msg);
            return Err(msg);
        }
    };
    let orig_hi = if is_64 {
        pci_read32(bus, dev, func, off_lo + 4)
    } else {
        0
    };
    let base = decode_mmio_bar_base(orig_lo, orig_hi, is_64);
    if base == 0 {
        let mut msg = String::with_capacity(56);
        write_pci_bar_error_into(
            (bus, dev, func),
            "BAR",
            bar_index,
            " is unassigned",
            &mut msg,
        );
        return Err(msg);
    }

    // Silence device decoding before probing BAR size mask; leave silenced on return.
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);
    pci_write32(bus, dev, func, off_lo, 0xFFFF_FFFF);
    let mask_lo = pci_read32(bus, dev, func, off_lo);
    pci_write32(bus, dev, func, off_lo, orig_lo);
    let mask_hi = if is_64 {
        pci_write32(bus, dev, func, off_lo + 4, 0xFFFF_FFFF);
        let hi = pci_read32(bus, dev, func, off_lo + 4);
        pci_write32(bus, dev, func, off_lo + 4, orig_hi);
        hi
    } else {
        0
    };
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);

    let Some(size) = compute_mmio_bar_size(is_64, mask_lo, mask_hi) else {
        let mut msg = String::with_capacity(64);
        write_pci_bar_error_into(
            (bus, dev, func),
            "BAR",
            bar_index,
            " returned zero size mask",
            &mut msg,
        );
        return Err(msg);
    };

    if !validate_mmio_bar_geometry(base, size) {
        let mut msg = String::with_capacity(96);
        write_pci_bar_geometry_err_into((bus, dev, func), bar_index, base, size, &mut msg);
        return Err(msg);
    }
    Ok(ProbedPciBar {
        bar_index,
        phys_base: base,
        size,
    })
}

/// Returns whether the exclusively leased PCI function advertises a PCI Express capability
/// (which exposes the hardware `Transactions Pending` bit verified by `quiesce_pci_dma`).
pub fn pci_has_pcie_cap(lease: &PciFunctionLease) -> bool {
    let t = lease.target();
    find_pci_cap(t.bus, t.dev, t.func, PCI_CAP_ID_PCIE).is_some()
}

/// Runs a bounded kernel-side DMA-idle probe for supported legacy non-PCIe devices after
/// disabling Bus Master (keeping MMIO decoding enabled only for the status read).
/// Returns `false` for unknown legacy devices or on timeout so callers fail closed to quarantine.
pub fn verify_legacy_pci_dma_idle(
    lease: &PciFunctionLease,
    bar0: Option<(u64, usize)>,
    timeout_ms: u64,
) -> bool {
    let t = lease.target();
    // Silence Bus Master while keeping BAR MMIO readable to sample hardware DMA-idle status.
    set_pci_driver_mmio_only(lease, true);
    if t.vendor == QEMU_EDU_VENDOR
        && t.device == QEMU_EDU_DEVICE
        && let Some((bar0_phys, len)) = bar0
        && len >= (EDU_REG_DMA_CMD as usize) + 8
    {
        wait_edu_dma_idle(bar0_phys, timeout_ms)
    } else {
        false
    }
}

/// Enables or disables Memory Space decoding (without Bus Master and with INTx disabled) on an
/// exclusively reserved unclaimed PCI function used by a non-DMA MMIO-only Ring-3 driver.
pub fn set_pci_driver_mmio_only(lease: &PciFunctionLease, enable: bool) {
    let target = lease.target();
    let cmd = if enable {
        PCI_CMD_MEM_SPACE | PCI_CMD_INTX_DISABLE
    } else {
        PCI_CMD_INTX_DISABLE
    };
    pci_write16(target.bus, target.dev, target.func, 0x04, cmd);
}

pub(super) fn pcie_flr_silenced(bus: u8, dev: u8, func: u8) -> Result<FlrResult, String> {
    let cap = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE).ok_or_else(|| {
        let mut msg = String::new();
        write_pci_bdf_error_into("", (bus, dev, func), " has no PCIe capability", &mut msg);
        msg
    })?;
    let dev_cap = pci_read32(bus, dev, func, cap + 0x04);
    if (dev_cap & (1 << 28)) == 0 {
        let mut msg = String::new();
        write_pci_bdf_error_into(
            "",
            (bus, dev, func),
            " does not advertise FLReset+",
            &mut msg,
        );
        return Err(msg);
    }
    let t0 = cpu::now_nanos();
    let saved_cl_lat = pci_read32(bus, dev, func, 0x0C);
    let mut saved_bars = [0u32; 6];
    for (i, slot) in saved_bars.iter_mut().enumerate() {
        *slot = pci_read32(bus, dev, func, 0x10 + (i as u8) * 4);
    }
    let saved_rom = pci_read32(bus, dev, func, 0x30);
    let saved_int = pci_read32(bus, dev, func, 0x3C);
    let saved_dev_ctl = pci_read16(bus, dev, func, cap + 0x08);

    // Silence INTx, Bus Master, Memory, and I/O transactions before issuing InitiateFLR.
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);
    let trans_pending_cleared = wait_trans_pending_clear(bus, dev, func, cap);

    pci_write16(bus, dev, func, cap + 0x08, saved_dev_ctl | (1 << 15));
    cpu::busy_wait_us(105_000);

    let ready_start = cpu::now_nanos();
    let mut id = pci_read32(bus, dev, func, 0x00);
    while (id & 0xFFFF) == 0xFFFF && cpu::now_nanos().saturating_sub(ready_start) < 500_000_000 {
        cpu::busy_wait_us(1_000);
        id = pci_read32(bus, dev, func, 0x00);
    }
    let vendor = (id & 0xFFFF) as u16;
    let device = (id >> 16) as u16;
    if vendor == 0xFFFF || vendor == 0 {
        let mut msg = String::new();
        write_pci_bdf_error_into(
            "",
            (bus, dev, func),
            " did not return from PCIe FLR",
            &mut msg,
        );
        return Err(msg);
    }

    pci_write32(bus, dev, func, 0x0C, saved_cl_lat);
    for (i, &bar) in saved_bars.iter().enumerate() {
        pci_write32(bus, dev, func, 0x10 + (i as u8) * 4, bar);
    }
    pci_write32(bus, dev, func, 0x30, saved_rom);
    pci_write32(bus, dev, func, 0x3C, saved_int);
    pci_write16(bus, dev, func, cap + 0x08, saved_dev_ctl & !(1 << 15));
    // Leave PCI_COMMAND silenced (Bus Master disabled) until IOMMU passthrough restore finishes.
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);
    cpu::busy_wait_us(5_000);

    Ok(FlrResult {
        vendor,
        device,
        elapsed_ms: cpu::now_nanos().saturating_sub(t0) / 1_000_000,
        trans_pending_cleared,
    })
}

/// Executes a PCIe Base Spec §6.6.2 Function-Level Reset on `bus:dev.func`, saving and restoring
/// the type-0 BAR, command, interrupt, and PCIe `DevCtl` registers around the 105 ms recovery window.
pub fn pcie_flr(bus: u8, dev: u8, func: u8) -> Result<FlrResult, String> {
    let saved_cmd = pci_read16(bus, dev, func, 0x04);
    let res = pcie_flr_silenced(bus, dev, func)?;
    pci_write16(bus, dev, func, 0x04, saved_cmd);
    cpu::busy_wait_us(5_000);
    Ok(res)
}

pub(super) fn read_pci_target(bus: u8, dev: u8, func: u8) -> Option<PciDeviceTarget> {
    let id = pci_read32(bus, dev, func, 0x00);
    let class_reg = pci_read32(bus, dev, func, 0x08);
    let flr_supported = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE)
        .is_some_and(|c| (pci_read32(bus, dev, func, c + 4) & (1 << 28)) != 0);
    decode_pci_target_regs(bus, dev, func, id, class_reg, flr_supported)
}

pub(super) fn read_pci_bar0_mmio(bus: u8, dev: u8, func: u8) -> Result<u64, String> {
    let lo = pci_read32(bus, dev, func, 0x10);
    if (lo & 1) != 0 {
        let mut msg = String::with_capacity(64);
        write_pci_bar_error_into(
            (bus, dev, func),
            "BAR",
            0,
            " is I/O space, not MMIO",
            &mut msg,
        );
        return Err(msg);
    }
    let is_64 = ((lo >> 1) & 0x3) == 0x2;
    let hi = if is_64 {
        pci_read32(bus, dev, func, 0x14)
    } else {
        0
    };
    let base = decode_mmio_bar_base(lo, hi, is_64);
    if base == 0 {
        let mut msg = String::with_capacity(64);
        write_pci_bar_error_into((bus, dev, func), "BAR", 0, " is unassigned", &mut msg);
        return Err(msg);
    }
    Ok(base)
}
