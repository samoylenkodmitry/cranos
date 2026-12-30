use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::sync::atomic::Ordering;

use cranos_fs::fat32::{MAX_SAFE_WRITE_BYTES, NOT_FOUND, split_name};
use cranos_runtime::kernel_core_npt_fat32_hotpath::write_fat32_write_receipt_into;

use super::io::{FINISH_NS, Io, REVISION, Result, now};
use super::paths::{resolve_esp_borrowed, with_full_path};
use super::queue::{self, finish};

/// Resolves `path` on an ESP or FAT32 data volume to `(is_dir, size_bytes)` without listing the
/// parent directory or allocating per-entry `String`s.
pub fn stat_path(path: &str) -> Result<(bool, u32)> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    match with_full_path(vol, rel, queue::newest_state) {
        Some(queue::Queued::Data(data)) => return Ok((false, data.len() as u32)),
        Some(queue::Queued::Removed) => return Err(NOT_FOUND),
        None => {}
    }
    now(async {
        let mut io = Io::new(vol, true)?;
        match vol.resolve_path(&mut io, rel).await? {
            None => Ok((true, 0)),
            Some(entry) => Ok((entry.is_dir, if entry.is_dir { 0 } else { entry.size })),
        }
    })
}

pub fn list_dir(path: &str) -> Result<Vec<(String, bool, u32)>> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    let mut items = now(async {
        let mut io = Io::new(vol, true)?;
        let folder = vol.folder(&mut io, rel, NOT_FOUND).await?;
        vol.list_dir_tuples(&mut io, folder).await
    })?;
    with_full_path(vol, rel, |full| queue::show_changes(full, &mut items));
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Ok(items)
}

pub fn read_file(path: &str, max_bytes: usize) -> Result<Vec<u8>> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    match with_full_path(vol, rel, queue::newest_state) {
        Some(queue::Queued::Data(data)) => return Ok(data[..data.len().min(max_bytes)].to_vec()),
        Some(queue::Queued::Removed) => return Err(NOT_FOUND),
        None => {}
    }
    now(async {
        let mut io = Io::new(vol, true)?;
        let entry = vol
            .resolve_path(&mut io, rel)
            .await?
            .ok_or("cannot read root directory as file")?;
        vol.read_entry_bytes(&mut io, &entry, max_bytes.min(96 * 1024 * 1024))
            .await
    })
}

fn change<T>(work: impl Future<Output = Result<T>>) -> Result<T> {
    if !finish(FINISH_NS) {
        return Err("the boot disk still saves earlier changes");
    }
    // A failed change can also touch a folder. A reader must never combine two revisions.
    REVISION.fetch_add(1, Ordering::AcqRel);
    now(work)
}

/// Makes the missing folders of a path. See also [`super::save_new`].
pub fn ensure_dir(path: &str) -> Result<()> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async {
        let mut io = Io::new(vol, true)?;
        let mut cur = vol.root_cluster;
        for part in rel.trim().split('/').filter(|s| !s.is_empty()) {
            if part == "." || part == ".." {
                return Err("invalid directory component");
            }
            cur = vol.ensure_subdir(&mut io, cur, part).await?;
        }
        Ok(())
    })
}

pub(crate) fn read_complete(path: &str, limit: usize) -> Result<Vec<u8>> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    match with_full_path(vol, rel, queue::newest_state) {
        Some(queue::Queued::Data(data)) => {
            return if data.len() > limit {
                Err("ESP file exceeds size limit")
            } else {
                Ok(data.to_vec())
            };
        }
        Some(queue::Queued::Removed) => return Err(NOT_FOUND),
        None => {}
    }
    now(async { vol.read_whole(&mut Io::new(vol, true)?, rel, limit).await })
}

/// Writes a small file and waits for the disk. The desktop stands still for this time, so a change by a
/// person uses [`super::save`]. An existing file first gets a copy with the end `.BAK`.
pub fn write_file_safe(path: &str, data: &[u8]) -> Result<String> {
    replace_verified(path, data, MAX_SAFE_WRITE_BYTES)
}

pub(crate) fn replace_only(path: &str, data: &[u8]) -> Result<()> {
    if data.len() > MAX_SAFE_WRITE_BYTES {
        return Err("ESP write exceeds size limit");
    }
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async { vol.replace_only(&mut Io::new(vol, true)?, rel, data).await })
}

pub(crate) fn replace_verified(path: &str, data: &[u8], limit: usize) -> Result<String> {
    if data.len() > limit || data.len() > u32::MAX as usize {
        return Err("ESP write exceeds size limit");
    }
    let (vol, rel) = resolve_esp_borrowed(path)?;
    let note = change(async { vol.replace(&mut Io::new(vol, true)?, rel, data).await })?;
    let mut receipt = String::with_capacity(56 + rel.len() + note.len());
    write_fat32_write_receipt_into(data.len(), rel, &note, &mut receipt);
    Ok(receipt)
}

pub(crate) fn remove_file_sync(path: &str) -> Result<()> {
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async { vol.remove_file(&mut Io::new(vol, true)?, rel).await })
}

pub(crate) fn write_blob_file(path: &str, data: &[u8], limit: usize) -> Result<()> {
    if data.len() > limit || data.len() > u32::MAX as usize {
        return Err("ESP write exceeds size limit");
    }
    let (vol, rel) = resolve_esp_borrowed(path)?;
    change(async {
        let mut io = Io::new(vol, true)?;
        let (folder, name) = split_name(rel)?;
        let mut cluster = vol.root_cluster;
        for part in folder.split('/').filter(|part| !part.is_empty()) {
            if part == "." || part == ".." {
                return Err("invalid directory component");
            }
            cluster = vol.ensure_subdir(&mut io, cluster, part).await?;
        }
        vol.update_or_create_in_dir(&mut io, cluster, name, data)
            .await?;
        vol.verify(&mut io, rel, data).await
    })
}
