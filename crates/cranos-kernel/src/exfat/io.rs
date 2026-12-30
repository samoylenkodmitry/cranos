use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Deref;

use cranos_fs::exfat::{ExfatEntry, ExfatFileHandle, format_text_slice};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::parse_prefixed_vol_path;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::format_vol_prefixed;

use super::volumes::{find_volume, find_volume_by_disk_part, snapshot_volumes};

#[derive(Clone, Debug)]
pub struct ExfatFile(pub(super) ExfatFileHandle);

impl Deref for ExfatFile {
    type Target = ExfatFileHandle;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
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
        let vols = snapshot_volumes();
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
    let vol = find_volume_by_disk_part(disk_idx, part_num)?;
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
