use alloc::string::String;
use alloc::vec::Vec;
use core::cell::Cell;

use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::format_nvme_bdf_tag_stack;
use cranos_runtime::nvme_recovery::{BootPollState, Event};

use crate::kprintln;

use super::controller::NvmeController;

#[derive(Clone, Debug)]
pub struct NvmeDiskInfo {
    pub disk_idx: usize,
    pub model: String,
    pub serial: String,
    pub nsid: u32,
    pub sector_size: usize,
    pub total_sectors: u64,
    pub pci_loc: (u8, u8, u8),
}

pub(super) struct NvmeNamespace {
    pub(super) ctrl_idx: usize,
    pub(super) nsid: u32,
    pub(super) sector_size: usize,
    pub(super) total_sectors: u64,
}

pub(super) struct PendingController {
    pub(super) pci_loc: (u8, u8, u8),
    pub(super) bar: u64,
    pub(super) db_stride: u64,
    pub(super) to_ms: u64,
    pub(super) ctrl: Option<NvmeController>,
    pub(super) began: u64,
    pub(super) stopped: u64,
    pub(super) ready: Cell<u64>,
}

// The controllers of [`super::init`] in the order of the PCI bus. The first `added` ones have an end of their start.
pub(super) struct Starting {
    pub(super) controllers: Vec<(PendingController, BootPollState)>,
    pub(super) added: usize,
    pub(super) pci_devices: usize,
}

pub(super) static mut NVME_CTRLS: Vec<NvmeController> = Vec::new();
pub(super) static mut NVME_DISKS: Vec<NvmeNamespace> = Vec::new();
pub(super) static mut STARTING: Starting = Starting {
    controllers: Vec::new(),
    added: 0,
    pci_devices: 0,
};

#[inline]
pub(super) fn nvme_ctrls() -> &'static [NvmeController] {
    let ptr = &raw const NVME_CTRLS;
    unsafe { &*ptr }
}

#[inline]
pub(super) fn nvme_ctrls_mut() -> &'static mut Vec<NvmeController> {
    let ptr = &raw mut NVME_CTRLS;
    unsafe { &mut *ptr }
}

#[inline]
pub(super) fn nvme_disks() -> &'static [NvmeNamespace] {
    let ptr = &raw const NVME_DISKS;
    unsafe { &*ptr }
}

#[inline]
pub(super) fn nvme_disks_mut() -> &'static mut Vec<NvmeNamespace> {
    let ptr = &raw mut NVME_DISKS;
    unsafe { &mut *ptr }
}

#[inline]
pub(super) fn nvme_starting() -> &'static Starting {
    let ptr = &raw const STARTING;
    unsafe { &*ptr }
}

#[inline]
pub(super) fn nvme_starting_mut() -> &'static mut Starting {
    let ptr = &raw mut STARTING;
    unsafe { &mut *ptr }
}

/// CranOS looks at this many namespaces of a controller.
pub const MOST_NAMESPACES: usize = 8;

// Reports each change in the recovery of a controller.
pub(super) fn log((bus, dev, func): (u8, u8, u8), event: Event) {
    let mut tag_buf = [0u8; 16];
    let at = format_nvme_bdf_tag_stack(bus, dev, func, &mut tag_buf);
    match event {
        Event::AbortSent(cid) => kprintln!("{at} command {cid} timed out, sent an abort"),
        Event::Finished => kprintln!("{at} the lost command finished, no reset"),
        Event::ResetStarted => kprintln!("{at} controller reset"),
        Event::ResetDone => kprintln!("{at} ready after a reset"),
        Event::Failed(reason) => kprintln!("{at} failed: {reason}"),
        Event::Removed => kprintln!("{at} the disk was removed"),
        Event::Returned => kprintln!("{at} the disk returned"),
    }
}

#[inline]
pub(super) fn rd32(addr: u64) -> u32 {
    unsafe { (addr as *const u32).read_volatile() }
}

#[inline]
pub(super) fn wr32(addr: u64, val: u32) {
    unsafe { (addr as *mut u32).write_volatile(val) };
}

#[inline]
pub(super) fn rd64(addr: u64) -> u64 {
    let lo = rd32(addr) as u64;
    let hi = rd32(addr + 4) as u64;
    lo | (hi << 32)
}

#[inline]
pub(super) fn wr64(addr: u64, val: u64) {
    wr32(addr, val as u32);
    wr32(addr + 4, (val >> 32) as u32);
}

pub fn disk_count() -> usize {
    nvme_disks().len()
}

/// Returns PCI `(bus, dev, func)` coordinates for every kernel-claimed NVMe controller so
/// isolated Ring-3 PCI drivers can never attach to boot or host-mounted NVMe disks.
pub fn claimed_pci_bdfs() -> Vec<(u8, u8, u8)> {
    let ctrls = nvme_ctrls();
    let starting = nvme_starting();
    let late_slice = &starting.controllers[starting.added..];
    let mut out = Vec::with_capacity(ctrls.len() + late_slice.len());
    for c in ctrls {
        out.push(c.pci_loc);
    }
    for (p, _) in late_slice {
        out.push(p.pci_loc);
    }
    out
}

pub fn disk_info(disk_idx: usize) -> Option<NvmeDiskInfo> {
    let disks = nvme_disks();
    let ctrls = nvme_ctrls();
    let d = disks.get(disk_idx)?;
    let c = ctrls.get(d.ctrl_idx)?;
    Some(NvmeDiskInfo {
        disk_idx,
        model: c.model.clone(),
        serial: c.serial.clone(),
        nsid: d.nsid,
        sector_size: d.sector_size,
        total_sectors: d.total_sectors,
        pci_loc: c.pci_loc,
    })
}
