use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_host_openai_hotpath::write_parent_dir_into;
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    cmp_dir_entry_meta, strip_prefix_repeated_in_place,
};
use cranos_runtime::volume_path::volume_kind;

use crate::ext4::FsDirEntry;

pub fn sort_dir_entries(entries: &mut [FsDirEntry]) {
    entries.sort_by(|a, b| cmp_dir_entry_meta(a.is_dir, &a.name, b.is_dir, &b.name));
}

pub(crate) fn normalize_ext4_vol_path(p: &str) -> alloc::borrow::Cow<'_, str> {
    if let Some(rest) = p.strip_prefix("/vol") {
        let (digits, tail) = match rest.find('/') {
            Some(pos) => (&rest[..pos], &rest[pos..]),
            None => (rest, "/"),
        };
        if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            let mut out = String::with_capacity(4 + digits.len() + tail.len());
            out.push_str("vol");
            out.push_str(digits);
            out.push(':');
            out.push_str(tail);
            return alloc::borrow::Cow::Owned(out);
        }
    }
    alloc::borrow::Cow::Borrowed(p)
}

pub fn list_any_dir(path: &str) -> Result<Vec<FsDirEntry>, String> {
    let p = path.trim();
    let mut out = if let Some(live) = crate::storage_bridge::try_list_dir_live(p) {
        live?
    } else if p == "/ram" || p.starts_with("/ram/") {
        let list = crate::cranscript::ram_list();
        let mut entries = Vec::with_capacity(list.len());
        for (mut name, sz) in list {
            strip_prefix_repeated_in_place(&mut name, "/ram/");
            entries.push(FsDirEntry {
                name,
                inode: 0,
                is_dir: false,
                size: sz as u64,
            });
        }
        entries
    } else if volume_kind(p) == Some("ntfs") {
        let list = crate::ntfs::list_dir(p).map_err(String::from)?;
        let mut entries = Vec::with_capacity(list.len());
        for e in list {
            entries.push(FsDirEntry {
                name: e.name,
                inode: 0,
                is_dir: e.is_dir,
                size: e.size,
            });
        }
        entries
    } else if volume_kind(p) == Some("data") {
        let list = crate::fat32::list_dir(p).map_err(String::from)?;
        let mut entries = Vec::with_capacity(list.len());
        for (name, is_dir, sz) in list {
            entries.push(FsDirEntry {
                name,
                inode: 0,
                is_dir,
                size: sz as u64,
            });
        }
        entries
    } else if volume_kind(p) == Some("exfat") {
        let list = crate::exfat::list_dir(p).map_err(String::from)?;
        let mut entries = Vec::with_capacity(list.len());
        for e in list {
            entries.push(FsDirEntry {
                name: e.name,
                inode: 0,
                is_dir: e.is_dir,
                size: e.size,
            });
        }
        entries
    } else if volume_kind(p) == Some("iso") {
        let list = crate::iso9660::list_dir(p).map_err(String::from)?;
        let mut entries = Vec::with_capacity(list.len());
        for e in list {
            entries.push(FsDirEntry {
                name: e.name,
                inode: 0,
                is_dir: e.is_dir,
                size: e.size,
            });
        }
        entries
    } else if volume_kind(p) == Some("esp") {
        let rel = p
            .strip_prefix("/esp0")
            .or_else(|| p.strip_prefix("/esp"))
            .unwrap_or("/");
        let rel = if rel.is_empty() { "/" } else { rel };
        let list = crate::fat32::list_dir(rel).map_err(String::from)?;
        let mut entries = Vec::with_capacity(list.len());
        for (name, is_dir, sz) in list {
            if !crate::wifi::is_restricted_secret_path(&name) {
                entries.push(FsDirEntry {
                    name,
                    inode: 0,
                    is_dir,
                    size: sz as u64,
                });
            }
        }
        entries
    } else {
        let ext4_path = normalize_ext4_vol_path(p);
        crate::ext4::list_dir(&ext4_path).map_err(String::from)?
    };
    sort_dir_entries(&mut out);
    Ok(out)
}

pub fn parent_dir(path: &str) -> String {
    let trimmed = path.trim().trim_end_matches('/');
    let mut out = String::with_capacity(path.len().saturating_add(2));
    write_parent_dir_into(&mut out, path, volume_kind(trimmed));
    out
}

pub fn read_any_text(path: &str) -> Result<String, String> {
    let p = path.trim();
    if let Some(live) = crate::storage_bridge::try_read_text_live(p, 12_000) {
        return live;
    }
    if p.starts_with("/ram/") {
        return crate::cranscript::ram_read(p)
            .ok_or_else(|| String::from("file not found in /ram"));
    }
    if volume_kind(p) == Some("ntfs") {
        return crate::ntfs::read_text_file(p, 1, 160, 12_000).map_err(String::from);
    }
    if volume_kind(p) == Some("data") {
        let bytes = crate::fat32::read_file(p, 12_000).map_err(String::from)?;
        return core::str::from_utf8(&bytes)
            .map(String::from)
            .map_err(|_| String::from("binary file on CranOS storage"));
    }
    if volume_kind(p) == Some("exfat") {
        let (bytes, _) = crate::exfat::read_file_range(p, 0, 12_000).map_err(String::from)?;
        return core::str::from_utf8(&bytes)
            .map(String::from)
            .map_err(|_| String::from("binary file on exFAT volume"));
    }
    if volume_kind(p) == Some("iso") {
        let (bytes, _) = crate::iso9660::read_file_range(p, 0, 12_000).map_err(String::from)?;
        return core::str::from_utf8(&bytes)
            .map(String::from)
            .map_err(|_| String::from("binary file on ISO image"));
    }
    if volume_kind(p) == Some("esp") {
        let rel = p
            .strip_prefix("/esp0")
            .or_else(|| p.strip_prefix("/esp"))
            .unwrap_or("/");
        if crate::wifi::is_restricted_secret_path(rel) {
            return Err(String::from("access denied: reserved credential file"));
        }
        let bytes = crate::fat32::read_file(rel, 12_000).map_err(String::from)?;
        return core::str::from_utf8(&bytes)
            .map(String::from)
            .map_err(|_| String::from("this file is not text"));
    }
    let ext4_path = normalize_ext4_vol_path(p);
    crate::ext4::read_text_file(&ext4_path, 1, 160, 12_000).map_err(String::from)
}

/// Reads up to `max_bytes` from any mounted CranOS filesystem, returning `(bytes, total_size)`.
/// Always rejects restricted secret files and parent-directory traversal.
pub fn read_any_bytes(path: &str, max_bytes: usize) -> Result<(Vec<u8>, u64), String> {
    let p = checked_path(path)?;
    if let Some(live) = crate::storage_bridge::try_read_bytes_live(p, 0, max_bytes) {
        return live;
    }
    read_disk_bytes(p, max_bytes)
}

fn checked_path(path: &str) -> Result<&str, String> {
    let p = path.trim();
    if p.is_empty() || p.split('/').any(|seg| seg == "..") {
        return Err(String::from("invalid file path"));
    }
    if crate::wifi::is_restricted_secret_path(p) {
        return Err(String::from("access denied: reserved credential file"));
    }
    Ok(p)
}

/// Reads the disk without the storage service. This is faster for many files, but it can miss the changes of the
/// last minute.
pub fn read_disk_bytes(path: &str, max_bytes: usize) -> Result<(Vec<u8>, u64), String> {
    let p = checked_path(path)?;
    if p.starts_with("/ram/") {
        let txt =
            crate::cranscript::ram_read(p).ok_or_else(|| String::from("file not found in /ram"))?;
        let mut raw = txt.into_bytes();
        let total = raw.len() as u64;
        raw.truncate(max_bytes);
        return Ok((raw, total));
    }
    crate::storage_bridge::may_read_direct(p)?;
    if volume_kind(p) == Some("ntfs") {
        if max_bytes <= 4 * 1024 * 1024 {
            return crate::ntfs::read_file_range(p, 0, max_bytes).map_err(String::from);
        }
        return crate::ntfs::read_file_all(p, max_bytes).map_err(String::from);
    }
    if volume_kind(p) == Some("data") {
        let bytes = crate::fat32::read_file(p, max_bytes).map_err(String::from)?;
        let total = bytes.len() as u64;
        return Ok((bytes, total));
    }
    if volume_kind(p) == Some("exfat") {
        return crate::exfat::read_file_range(p, 0, max_bytes).map_err(String::from);
    }
    if volume_kind(p) == Some("iso") {
        return crate::iso9660::read_file_range(p, 0, max_bytes).map_err(String::from);
    }
    if volume_kind(p) == Some("esp") {
        let rel = p
            .strip_prefix("/esp0")
            .or_else(|| p.strip_prefix("/esp"))
            .unwrap_or("/");
        if crate::wifi::is_restricted_secret_path(rel) {
            return Err(String::from("access denied: reserved credential file"));
        }
        let bytes = crate::fat32::read_file(rel, max_bytes).map_err(String::from)?;
        let total = bytes.len() as u64;
        return Ok((bytes, total));
    }
    let ext4_path = normalize_ext4_vol_path(p);
    if max_bytes <= 4 * 1024 * 1024 {
        return crate::ext4::read_file_range(&ext4_path, 0, max_bytes).map_err(String::from);
    }
    let bytes = crate::ext4::read_file_all(&ext4_path, max_bytes)?;
    let total = bytes.len() as u64;
    Ok((bytes, total))
}

/// Returns `true` when `path` resolves to an existing directory on any mounted CranOS filesystem.
pub fn is_any_dir(path: &str) -> bool {
    let p = path.trim();
    if p.is_empty() || p.split('/').any(|seg| seg == "..") {
        return false;
    }
    if crate::wifi::is_restricted_secret_path(p) {
        return false;
    }
    if p == "/ram" || p.starts_with("/ram/") {
        return true;
    }
    list_any_dir(p).is_ok()
}
