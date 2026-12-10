//! Unified read-only block storage index spanning bare-metal NVMe, SATA AHCI, and xHCI USB disks.
//!
//! Indices `0..nvme::disk_count()` map to `nvme{i}`, followed by `sata{j}` and `usb{k}`
//! so existing NVMe indices stay unchanged across `/disk/raw`, `fat32`, `ntfs`, `ext4`,
//! `exfat`, and `iso9660`.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ahci;
use crate::nvme;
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
    let Some(info) = disk_info(disk_idx) else {
        return Vec::new();
    };
    let ss = info.sector_size.max(512) as u64;
    let mut parts = Vec::new();
    let mut gpt_hdr = vec![0u8; ss as usize];
    if read_bytes(disk_idx, ss, &mut gpt_hdr).is_ok() && &gpt_hdr[0..8] == b"EFI PART" {
        let entries_lba = u64::from_le_bytes(gpt_hdr[72..80].try_into().unwrap_or([0; 8]));
        let num_entries =
            (u32::from_le_bytes(gpt_hdr[80..84].try_into().unwrap_or([0; 4])) as usize).min(128);
        let entry_size = (u32::from_le_bytes(gpt_hdr[84..88].try_into().unwrap_or([0; 4])) as usize)
            .clamp(128, 512);
        let mut table = vec![0u8; num_entries * entry_size];
        if read_bytes(disk_idx, entries_lba.saturating_mul(ss), &mut table).is_ok() {
            for p in 0..num_entries {
                let off = p * entry_size;
                if off + 56 > table.len() || table[off..off + 16].iter().all(|&b| b == 0) {
                    continue;
                }
                let first_lba =
                    u64::from_le_bytes(table[off + 32..off + 40].try_into().unwrap_or([0; 8]));
                let last_lba =
                    u64::from_le_bytes(table[off + 40..off + 48].try_into().unwrap_or([0; 8]));
                if first_lba == 0 || last_lba <= first_lba {
                    continue;
                }
                parts.push((p + 1, first_lba.saturating_mul(ss), (last_lba - first_lba + 1).saturating_mul(ss)));
            }
        }
        return parts;
    }
    let mut mbr = vec![0u8; ss as usize];
    if read_bytes(disk_idx, 0, &mut mbr).is_ok() && mbr[510] == 0x55 && mbr[511] == 0xAA {
        for p in 0..4 {
            let off = 446 + p * 16;
            let ptype = mbr[off + 4];
            if ptype == 0 || ptype == 0xEE {
                continue;
            }
            let first_lba =
                u32::from_le_bytes(mbr[off + 8..off + 12].try_into().unwrap_or([0; 4])) as u64;
            let sectors =
                u32::from_le_bytes(mbr[off + 12..off + 16].try_into().unwrap_or([0; 4])) as u64;
            if first_lba == 0 || sectors == 0 {
                continue;
            }
            parts.push((p + 1, first_lba.saturating_mul(ss), sectors.saturating_mul(ss)));
        }
    }
    parts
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
