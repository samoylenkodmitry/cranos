//! Unified read-only block storage index spanning bare-metal NVMe, SATA AHCI, and xHCI USB disks.
//!
//! Indices `0..nvme::disk_count()` map to `nvme{i}`, followed by `sata{j}` and `usb{k}`
//! so existing NVMe indices stay unchanged across `/disk/raw`, `fat32`, `ntfs`, `ext4`,
//! `exfat`, and `iso9660`.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::disk_look;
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

pub fn disk_info(disk_idx: usize) -> Option<BlockDiskInfo> {
    let n_nvme = nvme::disk_count();
    if disk_idx < n_nvme {
        let d = nvme::disk_info(disk_idx)?;
        return Some(BlockDiskInfo {
            name: format!("nvme{disk_idx}"),
            sector_size: d.sector_size,
            total_sectors: d.total_sectors,
        });
    }
    let rem = disk_idx - n_nvme;
    let n_sata = ahci::disk_count();
    if rem < n_sata {
        let d = ahci::disk_info(rem)?;
        return Some(BlockDiskInfo {
            name: format!("sata{rem}"),
            sector_size: d.sector_size,
            total_sectors: d.total_sectors,
        });
    }
    let ui = rem - n_sata;
    let d = xhci::disk_info(ui)?;
    Some(BlockDiskInfo {
        name: format!("usb{ui}"),
        sector_size: d.sector_size,
        total_sectors: d.total_sectors,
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
    let n_nvme = nvme::disk_count();
    if disk_idx < n_nvme {
        return nvme::read_bytes(disk_idx, byte_offset, dst);
    }
    let rem = disk_idx - n_nvme;
    let n_sata = ahci::disk_count();
    if rem < n_sata {
        return ahci::read_bytes(rem, byte_offset, dst);
    }
    xhci::read_bytes(rem - n_sata, byte_offset, dst)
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
    let n_nvme = nvme::disk_count();
    if disk_idx < n_nvme {
        return nvme::read_bytes_phys(disk_idx, byte_offset, dst_phys, len);
    }
    let rem = disk_idx - n_nvme;
    let n_sata = ahci::disk_count();
    if rem < n_sata {
        return ahci::read_bytes_phys(rem, byte_offset, dst_phys, len);
    }
    xhci::read_bytes_phys(rem - n_sata, byte_offset, dst_phys, len)
}

/// Returns `(part_num, byte_start, byte_len)` for GPT or MBR primary partitions on `disk_idx`.
pub fn disk_partitions(disk_idx: usize) -> Vec<(usize, u64, u64)> {
    let parts = disk_info(disk_idx).and_then(|info| {
        let size = info.total_sectors.saturating_mul(info.sector_size as u64);
        disk_look::partitions(info.sector_size, size, |at, bytes| read_bytes(disk_idx, at, bytes).is_ok())
    });
    parts.unwrap_or_default().into_iter().map(|part| (part.part_num, part.byte_start, part.byte_len)).collect()
}

/// The first disk that CranOS could not start.
static NOT_STARTED: SpinMutex<Option<Place>> = SpinMutex::new(None);

/// CranOS cannot read this disk before the next power-on, so nobody knows what is on it.
pub(crate) fn did_not_start(place: Place, why: impl core::fmt::Display) {
    crate::kprintln!("[storage] the disk {place} did not start: {why}");
    NOT_STARTED.lock().get_or_insert(place);
}

pub fn not_started() -> Option<Place> {
    *NOT_STARTED.lock()
}

pub fn read_raw_sectors(disk_idx: usize, lba: u64, count: usize) -> Result<Vec<u8>, &'static str> {
    let info = disk_info(disk_idx).ok_or("invalid block disk index")?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let max_secs = (4 * 1024 * 1024) / info.sector_size.max(512);
    let take_secs = count.min(max_secs);
    if lba.saturating_add(take_secs as u64) > info.total_sectors {
        return Err("LBA range exceeds disk size");
    }
    let byte_off = lba.saturating_mul(info.sector_size as u64);
    let byte_len = take_secs * info.sector_size;
    let mut buf = vec![0u8; byte_len];
    read_bytes(disk_idx, byte_off, &mut buf)?;
    Ok(buf)
}
