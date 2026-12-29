use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use cranos_fs::ext4::FsDirEntry;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::write_ext4_read_err_into;

use crate::block::KernelBlock;

use super::volumes::{Ext4Volume, volume, volumes_snapshot};

pub(super) fn resolve_vol_and_path(
    raw_path: &str,
) -> Result<(Arc<Ext4Volume>, &str), &'static str> {
    let vols = volumes_snapshot();
    if vols.is_empty() {
        return Err("no ext4 NVMe volumes mounted");
    }
    let trimmed = raw_path.trim();
    if let Some(rest) = trimmed.strip_prefix("vol")
        && let Some((num_s, p)) = rest.split_once(':')
        && let Ok(idx) = num_s.parse::<usize>()
        && let Ok(v) = volume(idx)
    {
        return Ok((v, if p.is_empty() { "/" } else { p }));
    }
    let norm = if trimmed.is_empty() { "/" } else { trimmed };
    for v in vols {
        if v.resolve_path(norm).is_ok() {
            return Ok((v, norm));
        }
    }
    Err("path not found on any mounted ext4 volume")
}

pub(super) fn resolve_vol_and_inode(
    raw_path: &str,
) -> Result<(Arc<Ext4Volume>, &str, u32), &'static str> {
    let vols = volumes_snapshot();
    if vols.is_empty() {
        return Err("no ext4 NVMe volumes mounted");
    }
    let trimmed = raw_path.trim();
    if let Some(rest) = trimmed.strip_prefix("vol")
        && let Some((num_s, p)) = rest.split_once(':')
        && let Ok(idx) = num_s.parse::<usize>()
        && let Ok(v) = volume(idx)
    {
        let rel = if p.is_empty() { "/" } else { p };
        let ino = v.resolve_path(rel)?;
        return Ok((v, rel, ino));
    }
    let norm = if trimmed.is_empty() { "/" } else { trimmed };
    for v in vols {
        if let Ok(ino) = v.resolve_path(norm) {
            return Ok((v, norm, ino));
        }
    }
    Err("path not found on any mounted ext4 volume")
}

/// Returns true when the links in `path` lead out of `folder`. Both name a volume, like `vol0:/data`.
pub fn leaves(path: &str, folder: &str) -> bool {
    let Ok((vol_p, rel_p)) = resolve_vol_and_path(path) else {
        return false;
    };
    let mut path_canon = String::with_capacity(rel_p.len().max(1));
    if vol_p
        .resolve_canonical_into(rel_p, 0, &mut path_canon)
        .is_err()
    {
        return false;
    }
    let Ok((vol_f, rel_f)) = resolve_vol_and_path(folder) else {
        return true;
    };
    let mut folder_canon = String::with_capacity(rel_f.len().max(1));
    if vol_f
        .resolve_canonical_into(rel_f, 0, &mut folder_canon)
        .is_err()
    {
        return true;
    }
    if folder_canon == "/" {
        return false;
    }
    let within = path_canon == folder_canon
        || (path_canon.starts_with(folder_canon.as_str())
            && path_canon.as_bytes().get(folder_canon.len()) == Some(&b'/'));
    !within
}

/// Target of a link as the disk stores it. The path names a volume, like `vol0:/etc/localtime`.
pub fn link_target(path: &str) -> Option<String> {
    let (vol, rel) = resolve_vol_and_path(path).ok()?;
    let (folder, name) = rel.rsplit_once('/')?;
    let inode = vol
        .read_inode(
            vol.find_child_inode(vol.resolve_path(folder).ok()?, name)
                .ok()?,
        )
        .ok()?;
    if inode.is_symlink() {
        vol.read_symlink_target(&inode).ok()
    } else {
        None
    }
}

pub fn list_dir(path: &str) -> Result<Vec<FsDirEntry>, &'static str> {
    let (vol, _, ino) = resolve_vol_and_inode(path)?;
    vol.list_dir_sorted(ino)
}

pub fn read_text_file(
    path: &str,
    start_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> Result<String, &'static str> {
    let (vol, _, ino) = resolve_vol_and_inode(path)?;
    vol.read_text_inode(ino, start_line, max_lines, max_bytes)
}

/// Reads an arbitrary byte range `(offset..offset+max_len)` from a regular ext4 file for HTTP rescue pull.
/// Returns `(bytes, total_file_size)`.
pub fn read_file_range(
    path: &str,
    offset: u64,
    max_len: usize,
) -> Result<(Vec<u8>, u64), &'static str> {
    let (vol, _, ino) = resolve_vol_and_inode(path)?;
    vol.read_file_range_inode(ino, offset, max_len)
}

/// Reads an entire regular ext4 file up to `max_bytes` directly into one destination buffer.
pub fn read_file_all(path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let (vol, _, ino) = resolve_vol_and_inode(path).map_err(|e| {
        let mut msg = String::with_capacity(path.len() + e.len() + 16);
        write_ext4_read_err_into(path, e, &mut msg);
        msg
    })?;
    vol.read_file_all_inode(path, ino, max_bytes)
}

pub fn search_files(
    dir: &str,
    query: &str,
    max_results: usize,
) -> Result<Vec<String>, &'static str> {
    let (vol, rel, start_ino) = resolve_vol_and_inode(dir)?;
    vol.search_files_from(rel, start_ino, query, max_results)
}

/// Recursive case-insensitive full-text grep across UTF-8 config/log files on ext4 SSDs
/// (designed for offline rescue inspection of `/etc`, `/var/log`, `/boot`, or user projects).
pub fn grep_dir(dir: &str, pattern: &str, max_hits: usize) -> Result<String, &'static str> {
    let (vol, rel, start_ino) = resolve_vol_and_inode(dir)?;
    vol.grep_dir_from(dir, rel, start_ino, pattern, max_hits)
}

/// Returns the disk, the first byte of the partition and the path of a file without links, like
/// `/cranos/snapshots.img`.
pub fn locate(path: &str) -> Result<(usize, u64, String), &'static str> {
    let (vol, rel) = resolve_vol_and_path(path)?;
    let mut joined = String::with_capacity(rel.len().max(1));
    vol.resolve_canonical_into(rel, 0, &mut joined)?;
    Ok((vol.disk_idx, vol.part_byte_start, joined))
}

/// Returns true when no change of the file system waits in its journal.
pub fn is_settled(disk_idx: usize, part_byte_start: u64) -> Result<bool, &'static str> {
    cranos_fs::ext4::is_settled(&KernelBlock(disk_idx), part_byte_start)
}
