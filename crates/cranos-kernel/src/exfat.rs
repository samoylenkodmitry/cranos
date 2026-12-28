//! Pure-Rust bare-metal exFAT (Rev 1.00) reader over the unified `block` disk index.
//!
//! Uses canonical volume numbers assigned by `storage_bridge` / `StorageLeaseTable` for internal
//! NVMe/SATA drives so kernel reads and `storage-service` always agree on `exfat<N>` names, while
//! scanning additional removable USB drives starting after reserved internal indices.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Deref;

pub use cranos_fs::exfat::ExfatEntry;
use cranos_fs::exfat::ExfatFileHandle;
pub(crate) use cranos_fs::exfat::format_text_slice;
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::parse_prefixed_vol_path;
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    ExfatSummaryEntry, write_exfat_summary_line_into, write_fs_joined_path_into,
    write_vol_joined_path_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    ends_with_ascii_case, format_vol_prefixed, is_cranos_iso_filename,
};
use cranos_runtime::storage_service::ExfatPart;

use crate::block::{self, KernelBlock};
use crate::ext4::{self, DiscoveredModel, ModelSource};
use crate::kprintln;
use crate::sync::SpinMutex;

#[derive(Clone, Debug)]
pub struct ExfatFile(ExfatFileHandle);

impl Deref for ExfatFile {
    type Target = ExfatFileHandle;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

type ExfatVolume = cranos_fs::exfat::ExfatVolume<KernelBlock>;

static EXFAT_VOLUMES: SpinMutex<Vec<Arc<ExfatVolume>>> = SpinMutex::new(Vec::new());

fn find_volume(vol_idx: usize) -> Option<Arc<ExfatVolume>> {
    EXFAT_VOLUMES
        .lock()
        .iter()
        .find(|v| v.vol_idx == vol_idx)
        .cloned()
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
    let vols: Vec<Arc<ExfatVolume>> = EXFAT_VOLUMES.lock().clone();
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

fn parse_vol_path(raw: &str) -> Result<(usize, &str), &'static str> {
    parse_prefixed_vol_path(
        raw,
        "exfat",
        "expected /exfatN/... path",
        "missing exFAT volume index",
        "invalid exFAT index",
    )
}

/// Resolves `raw_path` to `(is_dir, size_bytes)` with zero heap or directory-listing allocations.
pub fn stat_path(raw_path: &str) -> Result<(bool, u64), &'static str> {
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/exfat" || trimmed == "exfat" {
        return Ok((true, 0));
    }
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vol = find_volume(idx).ok_or("exFAT volume not mounted")?;
    vol.stat(rel)
}

pub fn list_dir(raw_path: &str) -> Result<Vec<ExfatEntry>, &'static str> {
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/exfat" || trimmed == "exfat" {
        let vols: Vec<Arc<ExfatVolume>> = EXFAT_VOLUMES.lock().clone();
        let mut out = Vec::with_capacity(vols.len());
        for v in &vols {
            out.push(ExfatEntry {
                name: format_vol_prefixed("exfat", v.vol_idx),
                is_dir: true,
                size: 0,
                first_cluster: v.root_cluster,
            });
        }
        return Ok(out);
    }
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vol = find_volume(idx).ok_or("exFAT volume not mounted")?;
    vol.list_dir(rel)
}

pub fn open_file(raw_path: &str) -> Result<ExfatFile, &'static str> {
    let (idx, rel) = parse_vol_path(raw_path)?;
    open_on_volume(idx, rel)
}

pub fn open_on_disk_part(disk_idx: usize, part_num: usize, rel_path: &str) -> Option<ExfatFile> {
    let vol = EXFAT_VOLUMES
        .lock()
        .iter()
        .find(|v| v.disk_idx == disk_idx && (part_num == 0 || v.part_num == part_num))
        .cloned()?;
    vol.open_file(rel_path).ok().map(ExfatFile)
}

fn open_on_volume(vol_idx: usize, rel: &str) -> Result<ExfatFile, &'static str> {
    let vol = find_volume(vol_idx).ok_or("exFAT volume not mounted")?;
    Ok(ExfatFile(vol.open_file(rel)?))
}

impl ExfatFile {
    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        let vol = find_volume(self.0.vol_idx).ok_or("exFAT volume not mounted")?;
        self.0.read_at_on(&vol, offset, dst)
    }

    pub fn collect_extents(
        &self,
    ) -> Result<(usize, Vec<cranos_runtime::model_load::DiskExtent>), &'static str> {
        let vol = find_volume(self.0.vol_idx).ok_or("exFAT volume not mounted")?;
        Ok((vol.disk_idx, self.0.collect_extents_on(&vol)?))
    }
}

pub fn read_file_range(
    raw_path: &str,
    offset: u64,
    max_len: usize,
) -> Result<(Vec<u8>, u64), &'static str> {
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vol = find_volume(idx).ok_or("exFAT volume not mounted")?;
    vol.read_file_range(rel, offset, max_len)
}

pub fn read_text_file(
    raw_path: &str,
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> Result<String, &'static str> {
    let (raw, total) = read_file_range(raw_path, 0, (max_bytes * 4).clamp(4096, 131_072))?;
    Ok(format_text_slice(
        &raw, total, start_line, max_lines, max_bytes,
    ))
}

pub fn discover_models() -> Vec<DiscoveredModel> {
    let vols: Vec<Arc<ExfatVolume>> = EXFAT_VOLUMES.lock().clone();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut hdr = Vec::new();
    for vol in &vols {
        for base in ["/cranos", "/models", "/llm", "/gguf", "/"] {
            let Ok(entries) = vol.list_dir(base) else {
                continue;
            };
            for e in entries {
                if e.is_dir
                    || e.size < 1024 * 1024
                    || e.name.len() <= 5
                    || !ends_with_ascii_case(&e.name, b".gguf")
                {
                    continue;
                }
                let mut rel = String::with_capacity(base.len() + 1 + e.name.len());
                write_fs_joined_path_into(base, &e.name, &mut rel);
                let (title, arch) = vol
                    .open_file(&rel)
                    .map(ExfatFile)
                    .and_then(|f| {
                        let want = (32 * 1024).min(f.size as usize);
                        hdr.resize(want, 0);
                        let n = f.read_at(0, &mut hdr[..want])?;
                        Ok(ext4::peek_gguf_metadata_bytes(&hdr[..n]))
                    })
                    .unwrap_or_default();
                out.push(DiscoveredModel {
                    source: ModelSource::Exfat,
                    vol_idx: vol.vol_idx,
                    inode: e.first_cluster,
                    path: rel,
                    filename: e.name,
                    size_bytes: e.size,
                    arch,
                    title,
                });
            }
        }
    }
    out
}

pub fn discover_zims() -> Vec<(String, String)> {
    let vols: Vec<Arc<ExfatVolume>> = EXFAT_VOLUMES.lock().clone();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for vol in &vols {
        for base in ["/kiwix", "/zim", "/cranos/kiwix", "/cranos/zim", "/"] {
            let Ok(entries) = vol.list_dir(base) else {
                continue;
            };
            for e in entries {
                if e.is_dir || e.name.len() <= 4 || !ends_with_ascii_case(&e.name, b".zim") {
                    continue;
                }
                let mut full = String::with_capacity(10 + base.len() + e.name.len());
                write_vol_joined_path_into("exfat", vol.vol_idx, base, &e.name, &mut full);
                out.push((full, e.name));
            }
        }
    }
    out
}

/// Returns top-level `cranos*.iso` images on mounted exFAT volumes for automatic ISO discovery.
pub fn find_cranos_isos() -> Vec<(String, ExfatFile)> {
    let vols: Vec<Arc<ExfatVolume>> = EXFAT_VOLUMES.lock().clone();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut rel_buf = String::with_capacity(64);
    for vol in &vols {
        let Ok(entries) = vol.list_dir("/") else {
            continue;
        };
        for e in entries {
            if !e.is_dir && e.size >= 65536 && is_cranos_iso_filename(&e.name) {
                write_fs_joined_path_into("/", &e.name, &mut rel_buf);
                if let Ok(f) = vol.open_file(&rel_buf).map(ExfatFile) {
                    let mut full = String::with_capacity(10 + e.name.len());
                    write_vol_joined_path_into("exfat", vol.vol_idx, "/", &e.name, &mut full);
                    out.push((full, f));
                }
            }
        }
    }
    out
}
