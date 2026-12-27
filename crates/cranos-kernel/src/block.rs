//! Unified read-only block storage index spanning bare-metal NVMe, SATA AHCI, and xHCI USB disks.
//!
//! Indices `0..nvme::disk_count()` map to `nvme{i}`, followed by `sata{j}` and `usb{k}`
//! so existing NVMe indices stay unchanged across `/disk/raw`, `fat32`, `ntfs`, `ext4`,
//! `exfat`, and `iso9660`.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::disk_look;
use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    BlockBackendKind, compute_raw_sector_read, resolve_block_target, write_block_disk_name_into,
};
use cranos_runtime::sleeping_linux::Place;

use crate::ahci;
use crate::nvme;
use crate::sync::SpinMutex;
use crate::xhci;

#[derive(Clone, Debug)]
pub struct BlockDiskInfo {
    pub name: String,
    pub sector_size: usize,
    pub total_sectors: u64,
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
    let Some(parts) = disk_geometry(disk_idx).and_then(|(_, _, sector_size, total_sectors)| {
        let size = total_sectors.saturating_mul(sector_size as u64);
        disk_look::partitions(sector_size, size, |at, bytes| {
            read_bytes(disk_idx, at, bytes).is_ok()
        })
    }) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        out.push((part.part_num, part.byte_start, part.byte_len));
    }
    out
}

static NOT_STARTED: SpinMutex<Option<Place>> = SpinMutex::new(None);
static HAS_NOT_STARTED: AtomicBool = AtomicBool::new(false);

pub(crate) fn did_not_start(place: Place, why: impl core::fmt::Display) {
    crate::kprintln!("[storage] the disk {place} did not start: {why}");
    let mut guard = NOT_STARTED.lock();
    guard.get_or_insert(place);
    HAS_NOT_STARTED.store(true, Ordering::Release);
}

pub fn not_started() -> Option<Place> {
    if !HAS_NOT_STARTED.load(Ordering::Acquire) {
        return None;
    }
    *NOT_STARTED.lock()
}

pub fn read_raw_sectors(disk_idx: usize, lba: u64, count: usize) -> Result<Vec<u8>, &'static str> {
    let (_, _, sector_size, total_sectors) =
        disk_geometry(disk_idx).ok_or("invalid block disk index")?;
    let Some((byte_off, byte_len)) =
        compute_raw_sector_read(total_sectors, sector_size, lba, count)?
    else {
        return Ok(Vec::new());
    };
    let mut buf = vec![0u8; byte_len];
    read_bytes(disk_idx, byte_off, &mut buf)?;
    Ok(buf)
}
