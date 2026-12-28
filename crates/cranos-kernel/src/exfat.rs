//! Pure-Rust bare-metal exFAT (Rev 1.00) reader over the unified `block` disk index.
//!
//! Mounts exFAT partitions across NVMe, SATA AHCI, and xHCI USB drives via `cranos-fs`.

use alloc::string::String;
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

use crate::block::{self, KernelBlock};
use crate::ext4::{self, DiscoveredModel, ModelSource};
use crate::kprintln;

#[derive(Clone, Debug)]
pub struct ExfatFile(ExfatFileHandle);

impl Deref for ExfatFile {
    type Target = ExfatFileHandle;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

type ExfatVolume = cranos_fs::exfat::ExfatVolume<KernelBlock>;

static mut EXFAT_VOLUMES: Vec<ExfatVolume> = Vec::new();

#[inline]
fn volumes() -> &'static [ExfatVolume] {
    let ptr = &raw const EXFAT_VOLUMES;
    unsafe { &*ptr }
}

fn probe_volume(
    vol_idx: usize,
    disk_idx: usize,
    disk_name: &str,
    part_num: usize,
    part_start: u64,
    part_len: u64,
) -> Option<ExfatVolume> {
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
    Some(vol)
}

/// Scans all NVMe, SATA AHCI, and xHCI USB disks for exFAT partitions and mounts them read-only.
pub fn init() -> usize {
    let mut vols = Vec::new();
    for disk_idx in 0..block::disk_count() {
        let Some(info) = block::disk_info(disk_idx) else {
            continue;
        };
        let parts = block::disk_partitions(disk_idx);
        if parts.is_empty() {
            let total = info.total_sectors.saturating_mul(info.sector_size as u64);
            if let Some(v) = probe_volume(vols.len(), disk_idx, &info.name, 0, 0, total) {
                vols.push(v);
            }
        } else {
            for (pnum, start, len) in parts {
                if let Some(v) = probe_volume(vols.len(), disk_idx, &info.name, pnum, start, len) {
                    vols.push(v);
                }
            }
        }
    }
    let n = vols.len();
    unsafe {
        EXFAT_VOLUMES = vols;
    }
    n
}

pub fn volume_count() -> usize {
    volumes().len()
}

pub fn summary_line() -> String {
    let vols = volumes();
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
    let vols = volumes();
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/exfat" || trimmed == "exfat" {
        return Ok((true, 0));
    }
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vol = vols.get(idx).ok_or("exFAT volume not mounted")?;
    vol.stat(rel)
}

fn list_dir_in_vol(
    vols: &[ExfatVolume],
    idx: usize,
    rel: &str,
) -> Result<Vec<ExfatEntry>, &'static str> {
    let vol = vols.get(idx).ok_or("exFAT volume not mounted")?;
    vol.list_dir(rel)
}

pub fn list_dir(raw_path: &str) -> Result<Vec<ExfatEntry>, &'static str> {
    let vols = volumes();
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/exfat" || trimmed == "exfat" {
        let mut out = Vec::with_capacity(vols.len());
        for v in vols {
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
    list_dir_in_vol(vols, idx, rel)
}

pub fn open_file(raw_path: &str) -> Result<ExfatFile, &'static str> {
    let (idx, rel) = parse_vol_path(raw_path)?;
    open_on_volume(idx, rel)
}

pub fn open_on_disk_part(disk_idx: usize, part_num: usize, rel_path: &str) -> Option<ExfatFile> {
    let vols = volumes();
    let vol = vols
        .iter()
        .find(|v| v.disk_idx == disk_idx && (part_num == 0 || v.part_num == part_num))?;
    open_on_volume(vol.vol_idx, rel_path).ok()
}

fn open_on_volume(vol_idx: usize, rel: &str) -> Result<ExfatFile, &'static str> {
    let vols = volumes();
    let vol = vols.get(vol_idx).ok_or("exFAT volume not mounted")?;
    Ok(ExfatFile(vol.open_file(rel)?))
}

impl ExfatFile {
    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        let vols = volumes();
        let vol = vols.get(self.0.vol_idx).ok_or("exFAT volume not mounted")?;
        self.0.read_at_on(vol, offset, dst)
    }

    pub fn collect_extents(
        &self,
    ) -> Result<(usize, Vec<cranos_runtime::model_load::DiskExtent>), &'static str> {
        let vols = volumes();
        let vol = vols.get(self.0.vol_idx).ok_or("exFAT volume not mounted")?;
        Ok((vol.disk_idx, self.0.collect_extents_on(vol)?))
    }
}

pub fn read_file_range(
    raw_path: &str,
    offset: u64,
    max_len: usize,
) -> Result<(Vec<u8>, u64), &'static str> {
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vols = volumes();
    let vol = vols.get(idx).ok_or("exFAT volume not mounted")?;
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
    let vols = volumes();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut hdr = Vec::new();
    for vol in vols {
        for base in ["/cranos", "/models", "/llm", "/gguf", "/"] {
            let Ok(entries) = list_dir_in_vol(vols, vol.vol_idx, base) else {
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
                let (title, arch) = open_on_volume(vol.vol_idx, &rel)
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
    let vols = volumes();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for vol in vols {
        for base in ["/kiwix", "/zim", "/cranos/kiwix", "/cranos/zim", "/"] {
            let Ok(entries) = list_dir_in_vol(vols, vol.vol_idx, base) else {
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
    let vols = volumes();
    if vols.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut rel_buf = String::with_capacity(64);
    for vol in vols {
        let Ok(entries) = list_dir_in_vol(vols, vol.vol_idx, "/") else {
            continue;
        };
        for e in entries {
            if !e.is_dir && e.size >= 65536 && is_cranos_iso_filename(&e.name) {
                write_fs_joined_path_into("/", &e.name, &mut rel_buf);
                if let Ok(f) = open_on_volume(vol.vol_idx, &rel_buf) {
                    let mut full = String::with_capacity(10 + e.name.len());
                    write_vol_joined_path_into("exfat", vol.vol_idx, "/", &e.name, &mut full);
                    out.push((full, f));
                }
            }
        }
    }
    out
}
