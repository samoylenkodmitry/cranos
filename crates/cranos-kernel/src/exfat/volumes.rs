use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    ExfatSummaryEntry, write_exfat_summary_line_into,
};
use cranos_runtime::storage_service::ExfatPart;

use crate::block::{self, KernelBlock};
use crate::kprintln;
use crate::sync::SpinMutex;

pub(super) type ExfatVolume = cranos_fs::exfat::ExfatVolume<KernelBlock>;

static EXFAT_VOLUMES: SpinMutex<Vec<Arc<ExfatVolume>>> = SpinMutex::new(Vec::new());

pub(super) fn find_volume(vol_idx: usize) -> Option<Arc<ExfatVolume>> {
    EXFAT_VOLUMES
        .lock()
        .iter()
        .find(|v| v.vol_idx == vol_idx)
        .cloned()
}

pub(super) fn find_volume_by_disk_part(
    disk_idx: usize,
    part_num: usize,
) -> Option<Arc<ExfatVolume>> {
    EXFAT_VOLUMES
        .lock()
        .iter()
        .find(|v| v.disk_idx == disk_idx && (part_num == 0 || v.part_num == part_num))
        .cloned()
}

pub(super) fn snapshot_volumes() -> Vec<Arc<ExfatVolume>> {
    EXFAT_VOLUMES.lock().clone()
}

fn probe_volume(
    vol_idx: usize,
    disk_idx: usize,
    disk_name: &str,
    part_num: usize,
    part_start: u64,
    part_len: u64,
) -> Option<Arc<ExfatVolume>> {
    if part_len < 65_536 {
        return None;
    }
    let vol = ExfatVolume::probe(
        KernelBlock(disk_idx),
        vol_idx,
        disk_idx,
        disk_name,
        part_num,
        part_start,
    )?;
    let gib = (vol.cluster_count as u64).saturating_mul(vol.cluster_size) >> 30;
    kprintln!(
        "[exfat] Mounted /exfat{} ({}p{}, {} GiB, clus={}K, label='{}')",
        vol_idx,
        disk_name,
        part_num,
        gib,
        vol.cluster_size / 1024,
        vol.label
    );
    Some(Arc::new(vol))
}

fn open_part(found: ExfatPart) -> Option<Arc<ExfatVolume>> {
    let ExfatPart { number, disk, part } = found;
    let info = block::disk_info(disk)?;
    probe_volume(
        number,
        disk,
        &info.name,
        part.part_num,
        part.byte_start,
        part.byte_len,
    )
}

/// Mounts the internal exFAT volumes discovered by `storage_bridge` using their exact canonical
/// `StorageLeaseTable` numbers.
pub fn init(found: Vec<ExfatPart>) -> usize {
    let mut vols = Vec::with_capacity(found.len());
    for part in found {
        if let Some(v) = open_part(part) {
            vols.push(v);
        }
    }
    vols.sort_by_key(|v| v.vol_idx);
    let n = vols.len();
    *EXFAT_VOLUMES.lock() = vols;
    n
}

/// Appends newly discovered internal exFAT volumes (for example from a late-answering disk)
/// without renumbering any already-mounted volume.
pub fn add_volumes(found: Vec<ExfatPart>) -> usize {
    if found.is_empty() {
        return 0;
    }
    let mut opened = Vec::with_capacity(found.len());
    for part in found {
        let already = {
            let guard = EXFAT_VOLUMES.lock();
            guard.iter().any(|v| {
                v.vol_idx == part.number
                    || (v.disk_idx == part.disk && v.part_num == part.part.part_num)
            })
        };
        if !already && let Some(v) = open_part(part) {
            opened.push(v);
        }
    }
    if opened.is_empty() {
        return 0;
    }
    let mut guard = EXFAT_VOLUMES.lock();
    let mut added = 0usize;
    for v in opened {
        if !guard.iter().any(|existing| {
            existing.vol_idx == v.vol_idx
                || (existing.disk_idx == v.disk_idx && existing.part_num == v.part_num)
        }) {
            guard.push(v);
            added += 1;
        }
    }
    guard.sort_by_key(|v| v.vol_idx);
    added
}

/// Scans additional disks (such as USB storage starting at `start_disk`) for exFAT partitions,
/// assigning volume indices starting from `start_number` while skipping any already-used numbers.
pub fn scan_additional_disks(start_disk: usize, mut number: usize) -> usize {
    let mut added = Vec::new();
    let existing_nums: Vec<usize> = EXFAT_VOLUMES.lock().iter().map(|v| v.vol_idx).collect();
    let next_free = |cur: &mut usize| -> usize {
        while existing_nums.contains(cur) {
            *cur += 1;
        }
        let chosen = *cur;
        *cur += 1;
        chosen
    };
    for disk_idx in start_disk..block::disk_count() {
        let Some(info) = block::disk_info(disk_idx) else {
            continue;
        };
        let parts = block::disk_partitions(disk_idx);
        if parts.is_empty() {
            let total = info.total_sectors.saturating_mul(info.sector_size as u64);
            let vol_idx = next_free(&mut number);
            if let Some(v) = probe_volume(vol_idx, disk_idx, &info.name, 0, 0, total) {
                added.push(v);
            } else {
                number = vol_idx;
            }
        } else {
            for (pnum, start, len) in parts {
                let vol_idx = next_free(&mut number);
                if let Some(v) = probe_volume(vol_idx, disk_idx, &info.name, pnum, start, len) {
                    added.push(v);
                } else {
                    number = vol_idx;
                }
            }
        }
    }
    if added.is_empty() {
        return 0;
    }
    let mut guard = EXFAT_VOLUMES.lock();
    let mut count = 0usize;
    for v in added {
        if !guard.iter().any(|existing| {
            existing.vol_idx == v.vol_idx
                || (existing.disk_idx == v.disk_idx && existing.part_num == v.part_num)
        }) {
            guard.push(v);
            count += 1;
        }
    }
    guard.sort_by_key(|v| v.vol_idx);
    count
}

/// Returns `true` when `exfat<vol_idx>` is currently mounted by the kernel direct reader.
pub fn has_volume(vol_idx: usize) -> bool {
    EXFAT_VOLUMES.lock().iter().any(|v| v.vol_idx == vol_idx)
}

/// Upper bound (`max(vol_idx) + 1`) of mounted exFAT volume indices.
pub fn volume_count() -> usize {
    EXFAT_VOLUMES
        .lock()
        .iter()
        .map(|v| v.vol_idx + 1)
        .max()
        .unwrap_or(0)
}

pub fn summary_line() -> String {
    let vols = snapshot_volumes();
    let mut out = String::with_capacity(24 + vols.len() * 32);
    write_exfat_summary_line_into(
        vols.iter().map(|v| ExfatSummaryEntry {
            vol_idx: v.vol_idx,
            label: &v.label,
            disk_name: &v.disk_name,
            part_num: v.part_num,
        }),
        &mut out,
    );
    out
}
