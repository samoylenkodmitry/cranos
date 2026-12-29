use alloc::sync::Arc;
use alloc::vec::Vec;
use cranos_fs::ext4::{label, parse_super};
use cranos_runtime::disk_look::DiskPartition;
use cranos_runtime::storage_service::Ext4Part;

use crate::block::{self, KernelBlock};
use crate::kprintln;
use crate::sync::SpinMutex;

pub(super) type Ext4Volume = cranos_fs::ext4::Ext4Volume<KernelBlock>;

static EXT4_VOLUMES: SpinMutex<Vec<Arc<Ext4Volume>>> = SpinMutex::new(Vec::new());

#[inline]
pub(super) fn volumes_snapshot() -> Vec<Arc<Ext4Volume>> {
    EXT4_VOLUMES.lock().clone()
}

#[inline]
pub(super) fn mounted_volume_count() -> usize {
    EXT4_VOLUMES.lock().len()
}

pub(super) fn volume(number: usize) -> Result<Arc<Ext4Volume>, &'static str> {
    EXT4_VOLUMES
        .lock()
        .iter()
        .find(|vol| vol.vol_idx == number)
        .cloned()
        .ok_or("invalid ext4 volume")
}

fn open_volume(found: Ext4Part) -> Option<Arc<Ext4Volume>> {
    let Ext4Part {
        number,
        disk,
        part,
        superblock,
    } = found;
    let (sb, vol_label) = (parse_super(&superblock)?, label(&superblock));
    let name = block::disk_info(disk)?.name;
    let gib = part.byte_len / (1024 * 1024 * 1024);
    kprintln!(
        "[ext4] Mounted vol{number} ({name}p{}, {gib} GiB, bs={}, label='{vol_label}')",
        part.part_num,
        sb.block_size
    );
    Some(Arc::new(Ext4Volume {
        reader: KernelBlock(disk),
        vol_idx: number,
        disk_idx: disk,
        part_byte_start: part.byte_start,
        part_bytes: part.byte_len,
        sb,
    }))
}

/// Takes the ext4 volumes of the first look at the disks. They have the numbers of their names in the table of the
/// storage service, so this reader makes no scan of its own.
pub fn init(found: Vec<Ext4Part>) -> usize {
    let mut vols = Vec::with_capacity(found.len());
    for part in found {
        if let Some(vol) = open_volume(part) {
            vols.push(vol);
        }
    }
    vols.sort_by_key(|v| v.vol_idx);
    let count = vols.len();
    *EXT4_VOLUMES.lock() = vols;
    count
}

/// Appends newly discovered ext4 volumes (for example from a late-answering disk) without
/// renumbering any already-mounted volume.
pub fn add_volumes(found: Vec<Ext4Part>) -> usize {
    if found.is_empty() {
        return 0;
    }
    let mut opened = Vec::with_capacity(found.len());
    for part in found {
        let already = {
            let guard = EXT4_VOLUMES.lock();
            guard.iter().any(|v| {
                v.vol_idx == part.number
                    || (v.disk_idx == part.disk && v.part_byte_start == part.part.byte_start)
            })
        };
        if !already && let Some(vol) = open_volume(part) {
            opened.push(vol);
        }
    }
    if opened.is_empty() {
        return 0;
    }
    let mut guard = EXT4_VOLUMES.lock();
    let mut added = 0usize;
    for vol in opened {
        if !guard.iter().any(|existing| {
            existing.vol_idx == vol.vol_idx
                || (existing.disk_idx == vol.disk_idx
                    && existing.part_byte_start == vol.part_byte_start)
        }) {
            guard.push(vol);
            added += 1;
        }
    }
    guard.sort_by_key(|v| v.vol_idx);
    added
}

/// Appends the ext4 volumes of disks that came later, for example USB storage. The first one gets this number.
pub fn scan_additional_disks(start_disk: usize, mut number: usize) {
    let mut added = Vec::new();
    for disk in start_disk..block::disk_count() {
        let Some(info) = block::disk_info(disk) else {
            continue;
        };
        let mut parts = block::disk_partitions(disk);
        if parts.is_empty() {
            parts.push((
                0,
                0,
                info.total_sectors.saturating_mul(info.sector_size as u64),
            ));
        }
        for (part_num, byte_start, byte_len) in parts {
            let mut superblock = [0; 1024];
            if block::read_bytes(disk, byte_start + 1024, &mut superblock).is_err() {
                continue;
            }
            let part = DiskPartition {
                part_num,
                byte_start,
                byte_len,
                is_esp: false,
            };
            if let Some(volume) = open_volume(Ext4Part {
                number,
                disk,
                part,
                superblock,
            }) {
                added.push(volume);
                number += 1;
            }
        }
    }
    if !added.is_empty() {
        let mut guard = EXT4_VOLUMES.lock();
        guard.extend(added);
        guard.sort_by_key(|v| v.vol_idx);
    }
}

/// Returns `true` when `vol<number>` is currently mounted by the kernel direct reader.
pub fn has_volume(number: usize) -> bool {
    EXT4_VOLUMES.lock().iter().any(|vol| vol.vol_idx == number)
}

/// Each volume has a smaller number. A number can be without a volume that the kernel can read.
pub fn volume_count() -> usize {
    EXT4_VOLUMES
        .lock()
        .iter()
        .map(|vol| vol.vol_idx + 1)
        .max()
        .unwrap_or(0)
}

/// Returns ext4 volume indices backed by writable bare-metal NVMe disks.
pub fn nvme_vol_indices() -> Vec<usize> {
    let n_nvme = crate::nvme::disk_count();
    let vols = EXT4_VOLUMES.lock();
    let mut out = Vec::with_capacity(vols.len());
    for v in vols.iter() {
        if v.disk_idx < n_nvme {
            out.push(v.vol_idx);
        }
    }
    out
}
