//! Unified read-only block storage index spanning bare-metal NVMe and SATA AHCI disks.
//!
//! Indices `0..nvme::disk_count()` map to `nvme{i}`; subsequent indices map to `sata{j}`
//! so existing NVMe indices stay unchanged across `/disk/raw`, `fat32`, `ntfs`, and `ext4`.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ahci;
use crate::nvme;

#[derive(Clone, Debug)]
pub struct BlockDiskInfo {
    pub name: String,
    pub sector_size: usize,
    pub total_sectors: u64,
}

pub fn disk_count() -> usize {
    nvme::disk_count() + ahci::disk_count()
}

pub fn disk_info(disk_idx: usize) -> Option<BlockDiskInfo> {
    let n_nvme = nvme::disk_count();
    if disk_idx < n_nvme {
        let d = nvme::disk_info(disk_idx)?;
        Some(BlockDiskInfo {
            name: format!("nvme{}", disk_idx),
            sector_size: d.sector_size,
            total_sectors: d.total_sectors,
        })
    } else {
        let si = disk_idx - n_nvme;
        let d = ahci::disk_info(si)?;
        Some(BlockDiskInfo {
            name: format!("sata{}", si),
            sector_size: d.sector_size,
            total_sectors: d.total_sectors,
        })
    }
}

pub fn read_bytes(disk_idx: usize, byte_offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
    let n_nvme = nvme::disk_count();
    if disk_idx < n_nvme {
        nvme::read_bytes(disk_idx, byte_offset, dst)
    } else {
        ahci::read_bytes(disk_idx - n_nvme, byte_offset, dst)
    }
}

pub fn read_bytes_phys(
    disk_idx: usize,
    byte_offset: u64,
    dst_phys: u64,
    len: usize,
) -> Result<(), &'static str> {
    let n_nvme = nvme::disk_count();
    if disk_idx < n_nvme {
        nvme::read_bytes_phys(disk_idx, byte_offset, dst_phys, len)
    } else {
        ahci::read_bytes_phys(disk_idx - n_nvme, byte_offset, dst_phys, len)
    }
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
