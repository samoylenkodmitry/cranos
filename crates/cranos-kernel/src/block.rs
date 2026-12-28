//! Unified read-only block storage index spanning bare-metal NVMe, SATA AHCI, and xHCI USB disks.
//!
//! Indices `0..nvme::disk_count()` map to `nvme{i}`, followed by `sata{j}` and `usb{k}`
//! so existing NVMe indices stay unchanged across `/disk/raw`, `fat32`, `ntfs`, `ext4`,
//! `exfat`, and `iso9660`.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

pub use cranos_fs::block::BlockDiskInfo;
use cranos_fs::block::BlockReader;
use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    BlockBackendKind, resolve_block_target, write_block_disk_name_into,
};
use cranos_runtime::sleeping_linux::Place;
use cranos_runtime::volume_identity::{DiskIdentity, disk_serial_is_unique};

use crate::ahci;
use crate::nvme;
use crate::sync::SpinMutex;
use crate::xhci;

#[derive(Clone, Copy)]
pub(crate) struct KernelBlock(pub usize);

impl BlockReader for KernelBlock {
    fn read_bytes(&self, byte_offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        read_bytes(self.0, byte_offset, dst)
    }
}

pub fn disk_count() -> usize {
    nvme::disk_count() + ahci::disk_count() + xhci::disk_count()
}

fn resolve_disk(disk_idx: usize) -> Option<(BlockBackendKind, usize)> {
    resolve_block_target(
        disk_idx,
        nvme::disk_count(),
        ahci::disk_count(),
        xhci::disk_count(),
    )
}

fn disk_geometry(disk_idx: usize) -> Option<(BlockBackendKind, usize, usize, u64)> {
    let (kind, unit) = resolve_disk(disk_idx)?;
    match kind {
        BlockBackendKind::Nvme => {
            let d = nvme::disk_info(unit)?;
            Some((kind, unit, d.sector_size, d.total_sectors))
        }
        BlockBackendKind::Sata => {
            let d = ahci::disk_info(unit)?;
            Some((kind, unit, d.sector_size, d.total_sectors))
        }
        BlockBackendKind::Usb => {
            let d = xhci::disk_info(unit)?;
            Some((kind, unit, d.sector_size, d.total_sectors))
        }
    }
}

pub fn disk_info(disk_idx: usize) -> Option<BlockDiskInfo> {
    let (kind, unit, sector_size, total_sectors) = disk_geometry(disk_idx)?;
    let mut name = String::with_capacity(8);
    write_block_disk_name_into(kind, unit, &mut name);
    Some(BlockDiskInfo {
        name,
        sector_size,
        total_sectors,
    })
}

/// Returns the number of the disk for [`xhci`], or nothing for a disk inside the computer. The
/// numbers of the NVMe and SATA disks do not change after the start.
pub fn usb_number(disk_idx: usize) -> Option<usize> {
    disk_idx.checked_sub(inside_count())
}

/// The opposite of [`usb_number`].
pub fn usb_disk(number: usize) -> usize {
    inside_count() + number
}

/// The disks inside the computer have the numbers below this one.
pub fn inside_count() -> usize {
    nvme::disk_count() + ahci::disk_count()
}

pub fn read_bytes(disk_idx: usize, byte_offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
    match resolve_disk(disk_idx).ok_or("invalid block disk index")? {
        (BlockBackendKind::Nvme, unit) => nvme::read_bytes(unit, byte_offset, dst),
        (BlockBackendKind::Sata, unit) => ahci::read_bytes(unit, byte_offset, dst),
        (BlockBackendKind::Usb, unit) => xhci::read_bytes(unit, byte_offset, dst),
    }
}

/// Returns `true` when `disk_idx` has a verified bare-metal block write driver (`nvme`).
pub fn is_writable(disk_idx: usize) -> bool {
    disk_idx < nvme::disk_count()
}

pub fn read_bytes_phys(
    disk_idx: usize,
    byte_offset: u64,
    dst_phys: u64,
    len: usize,
) -> Result<(), &'static str> {
    match resolve_disk(disk_idx).ok_or("invalid block disk index")? {
        (BlockBackendKind::Nvme, unit) => nvme::read_bytes_phys(unit, byte_offset, dst_phys, len),
        (BlockBackendKind::Sata, unit) => ahci::read_bytes_phys(unit, byte_offset, dst_phys, len),
        (BlockBackendKind::Usb, unit) => xhci::read_bytes_phys(unit, byte_offset, dst_phys, len),
    }
}

/// Returns `(part_num, byte_start, byte_len)` for GPT or MBR primary partitions on `disk_idx`.
pub fn disk_partitions(disk_idx: usize) -> Vec<(usize, u64, u64)> {
    let Some((_, _, sector_size, total_sectors)) = disk_geometry(disk_idx) else {
        return Vec::new();
    };
    cranos_fs::block::disk_partitions(&KernelBlock(disk_idx), sector_size, total_sectors)
}

/// Physical hardware identity for `disk_idx` (NVMe PCI/NSID/serial, SATA PCI/port/serial, or slot).
pub fn disk_identity(disk_idx: usize) -> DiskIdentity {
    match resolve_disk(disk_idx) {
        Some((BlockBackendKind::Nvme, unit)) => match nvme::disk_info(unit) {
            Some(info) => DiskIdentity::Nvme {
                pci: info.pci_loc,
                nsid: info.nsid,
                serial: String::from(info.serial.trim()),
            },
            None => DiskIdentity::Slot(disk_idx),
        },
        Some((BlockBackendKind::Sata, unit)) => match ahci::disk_info(unit) {
            Some(info) => DiskIdentity::Sata {
                pci: info.pci_loc,
                port: info.port_num,
                serial: String::from(info.serial.trim()),
            },
            None => DiskIdentity::Slot(disk_idx),
        },
        Some((BlockBackendKind::Usb, _)) | None => DiskIdentity::Slot(disk_idx),
    }
}

/// Physical identities and per-disk serial-uniqueness flags for every internal disk (`0..inside_count()`).
pub fn inside_identities() -> Vec<(DiskIdentity, bool)> {
    let count = inside_count();
    let mut ids = Vec::with_capacity(count);
    for disk in 0..count {
        ids.push(disk_identity(disk));
    }
    let mut out = Vec::with_capacity(count);
    for (idx, id) in ids.iter().enumerate() {
        let unique = disk_serial_is_unique(&ids, idx);
        out.push((id.clone(), unique));
    }
    out
}

const MAX_NOT_STARTED_PLACES: usize = 16;
static NOT_STARTED: SpinMutex<Vec<Place>> = SpinMutex::new(Vec::new());
static HAS_NOT_STARTED: AtomicBool = AtomicBool::new(false);

pub(crate) fn did_not_start(place: Place, why: impl core::fmt::Display) {
    crate::kprintln!("[storage] the disk {place} did not start: {why}");
    let mut guard = NOT_STARTED.lock();
    if guard.len() < MAX_NOT_STARTED_PLACES && !guard.contains(&place) {
        guard.push(place);
    }
    HAS_NOT_STARTED.store(true, Ordering::Release);
}

/// All hardware disk locations that failed initialization at power-on.
pub fn not_started_places() -> Vec<Place> {
    if !HAS_NOT_STARTED.load(Ordering::Acquire) {
        return Vec::new();
    }
    NOT_STARTED.lock().clone()
}

pub fn read_raw_sectors(disk_idx: usize, lba: u64, count: usize) -> Result<Vec<u8>, &'static str> {
    let (_, _, sector_size, total_sectors) =
        disk_geometry(disk_idx).ok_or("invalid block disk index")?;
    cranos_fs::block::read_raw_sectors(
        &KernelBlock(disk_idx),
        sector_size,
        total_sectors,
        lba,
        count,
    )
}
