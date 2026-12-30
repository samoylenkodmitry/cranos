use alloc::string::String;
use alloc::vec::Vec;
use cranos_fs::iso9660::{IsoEntry, IsoFileHandle};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::parse_prefixed_vol_path;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::format_vol_prefixed;

use crate::exfat;

use super::backing::IsoVolume;
use super::mount::volumes;

#[derive(Clone)]
pub struct IsoFile(pub(super) IsoFileHandle);

impl IsoFile {
    pub fn size(&self) -> u64 {
        self.0.size()
    }

    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        let vols = volumes();
        let vol = vols.get(self.0.vol_idx).ok_or("ISO volume not mounted")?;
        self.0.read_at_on(vol, offset, dst)
    }
}

fn parse_vol_path(raw: &str) -> Result<(usize, &str), &'static str> {
    parse_prefixed_vol_path(
        raw,
        "iso",
        "expected /isoN/... path",
        "missing ISO volume index",
        "invalid ISO index",
    )
}

/// Resolves `raw_path` to `(is_dir, size_bytes)` with zero directory-listing allocations.
pub fn stat_path(raw_path: &str) -> Result<(bool, u64), &'static str> {
    let vols = volumes();
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/iso" || trimmed == "iso" {
        return Ok((true, 0));
    }
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vol = vols.get(idx).ok_or("ISO volume not mounted")?;
    vol.stat(rel)
}

pub(super) fn list_dir_in_vol(
    vols: &[IsoVolume],
    idx: usize,
    rel: &str,
) -> Result<Vec<IsoEntry>, &'static str> {
    let vol = vols.get(idx).ok_or("ISO volume not mounted")?;
    vol.list_dir(rel)
}

pub fn list_dir(raw_path: &str) -> Result<Vec<IsoEntry>, &'static str> {
    let vols = volumes();
    let trimmed = raw_path.trim().trim_end_matches('/');
    if trimmed == "/iso" || trimmed == "iso" {
        let mut out = Vec::with_capacity(vols.len());
        for i in 0..vols.len() {
            out.push(IsoEntry {
                name: format_vol_prefixed("iso", i),
                is_dir: true,
                size: 0,
            });
        }
        return Ok(out);
    }
    let (idx, rel) = parse_vol_path(raw_path)?;
    list_dir_in_vol(vols, idx, rel)
}

pub fn open_file(raw_path: &str) -> Result<IsoFile, &'static str> {
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vols = volumes();
    let vol = vols.get(idx).ok_or("ISO volume not mounted")?;
    Ok(IsoFile(vol.open_file(idx, rel)?))
}

pub fn read_file_range(
    raw_path: &str,
    offset: u64,
    max_len: usize,
) -> Result<(Vec<u8>, u64), &'static str> {
    let (idx, rel) = parse_vol_path(raw_path)?;
    let vols = volumes();
    let vol = vols.get(idx).ok_or("ISO volume not mounted")?;
    vol.read_file_range(rel, offset, max_len)
}

pub fn read_text_file(
    raw_path: &str,
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> Result<String, &'static str> {
    let (raw, total) = read_file_range(raw_path, 0, (max_bytes * 4).clamp(4096, 131_072))?;
    Ok(exfat::format_text_slice(
        &raw, total, start_line, max_lines, max_bytes,
    ))
}
