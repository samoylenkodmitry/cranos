use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_services_hotpath::should_skip_index_extension;
use cranos_runtime::kernel_boot_s3_search_hotpath::DocIndexScratch;
use cranos_runtime::kernel_cranpose_clip_search_hotpath::{join_path_into, should_skip_search_dir};

use super::store::{IndexStats, ingest_file_bytes, install_index, new_index};
use crate::cpu;
use crate::ext4;
use crate::ntfs;

const MAX_FILE_BYTES: usize = 512 * 1024;

fn should_skip_dir(name: &str) -> bool {
    should_skip_search_dir(name)
}

fn should_skip_ext(name: &str) -> bool {
    should_skip_index_extension(name)
}

fn join_path(dir: &str, name: &str) -> String {
    let mut out = String::with_capacity(dir.len() + 1 + name.len());
    join_path_into(&mut out, dir, name);
    out
}

fn list_dir_entries(
    dir: &str,
    is_ntfs: bool,
    is_other: bool,
) -> Result<Vec<(String, bool, u64)>, &'static str> {
    if is_ntfs {
        let v = ntfs::list_dir(dir)?;
        let mut out = Vec::with_capacity(v.len());
        for e in v {
            out.push((e.name, e.is_dir, e.size));
        }
        Ok(out)
    } else if is_other {
        let v = crate::desktop::list_any_dir(dir).map_err(|_| "the folder has no list")?;
        let mut out = Vec::with_capacity(v.len());
        for e in v {
            out.push((e.name, e.is_dir, e.size));
        }
        Ok(out)
    } else {
        let v = ext4::list_dir(dir)?;
        let mut out = Vec::with_capacity(v.len());
        for e in v {
            out.push((e.name, e.is_dir, e.size));
        }
        Ok(out)
    }
}

async fn yield_once() {
    let mut yielded = false;
    core::future::poll_fn(|_| {
        if yielded {
            core::task::Poll::Ready(())
        } else {
            yielded = true;
            core::task::Poll::Pending
        }
    })
    .await;
}

/// Walks `root` on a mounted volume (e.g. `/etc`, `/ntfs0/...`, `/esp0`, `/ram`)
/// and replaces the RAM-resident trigram + BM25 search index.
pub fn build_index(root: &str, max_files: usize, max_mb: usize) -> Result<IndexStats, String> {
    let t0 = cpu::now_nanos();
    let root_norm = if root.trim().is_empty() {
        "/"
    } else {
        root.trim()
    };
    let volume = cranos_runtime::volume_path::volume_kind(root_norm);
    let is_ntfs = volume == Some("ntfs");
    let is_other = volume.is_some() && !is_ntfs;
    let max_docs = max_files.clamp(1, 32_000);
    let max_bytes = max_mb.clamp(1, 512) * 1024 * 1024;

    let mut idx = new_index(root_norm);
    let mut scratch = DocIndexScratch::new();
    let mut stack: Vec<(String, usize)> = Vec::with_capacity(32);
    stack.push((String::from(root_norm), 0));
    let mut visited_dirs = 0usize;

    while let Some((dir, depth)) = stack.pop() {
        if idx.docs.len() >= max_docs || idx.total_bytes >= max_bytes || visited_dirs >= 8192 {
            break;
        }
        if depth > 14 {
            continue;
        }
        visited_dirs += 1;
        let Ok(entries) = list_dir_entries(&dir, is_ntfs, is_other) else {
            idx.skipped += 1;
            continue;
        };
        for (name, is_dir, size) in entries {
            if name == "." || name == ".." {
                continue;
            }
            if is_dir {
                if !should_skip_dir(&name) {
                    stack.push((join_path(&dir, &name), depth + 1));
                }
                continue;
            }
            if idx.docs.len() >= max_docs || idx.total_bytes >= max_bytes {
                break;
            }
            if size == 0 || size as usize > MAX_FILE_BYTES || should_skip_ext(&name) {
                idx.skipped += 1;
                continue;
            }
            let child = join_path(&dir, &name);
            let Ok((raw, _)) = crate::desktop::read_disk_bytes(&child, size as usize) else {
                idx.skipped += 1;
                continue;
            };
            ingest_file_bytes(&mut idx, &mut scratch, child, raw, max_bytes);
        }
    }

    Ok(install_index(idx, t0))
}

/// Cooperative variant of [`build_index`] that reads one directory or one file per `read_later`
/// step and yields between files so the desktop stays responsive on slow disks or large trees.
pub async fn build_index_later(
    root: String,
    max_files: usize,
    max_mb: usize,
) -> Result<IndexStats, String> {
    let t0 = cpu::now_nanos();
    let root_norm = if root.trim().is_empty() {
        String::from("/")
    } else {
        String::from(root.trim())
    };
    let volume = cranos_runtime::volume_path::volume_kind(&root_norm);
    let is_ntfs = volume == Some("ntfs");
    let is_other = volume.is_some() && !is_ntfs;
    let max_docs = max_files.clamp(1, 32_000);
    let max_bytes = max_mb.clamp(1, 512) * 1024 * 1024;

    let mut idx = new_index(&root_norm);
    let mut scratch = DocIndexScratch::new();
    let mut stack: Vec<(String, usize)> = Vec::with_capacity(32);
    stack.push((root_norm, 0));
    let mut visited_dirs = 0usize;

    while let Some((dir, depth)) = stack.pop() {
        if idx.docs.len() >= max_docs || idx.total_bytes >= max_bytes || visited_dirs >= 8192 {
            break;
        }
        if depth > 14 {
            continue;
        }
        visited_dirs += 1;
        let Ok(entries) =
            crate::read_later::read_later(|| list_dir_entries(&dir, is_ntfs, is_other)).await
        else {
            idx.skipped += 1;
            continue;
        };
        for (name, is_dir, size) in entries {
            if name == "." || name == ".." {
                continue;
            }
            if is_dir {
                if !should_skip_dir(&name) {
                    stack.push((join_path(&dir, &name), depth + 1));
                }
                continue;
            }
            if idx.docs.len() >= max_docs || idx.total_bytes >= max_bytes {
                break;
            }
            if size == 0 || size as usize > MAX_FILE_BYTES || should_skip_ext(&name) {
                idx.skipped += 1;
                continue;
            }
            let child = join_path(&dir, &name);
            let Ok((raw, _)) = crate::read_later::read_later(|| {
                crate::desktop::read_disk_bytes(&child, size as usize)
            })
            .await
            else {
                idx.skipped += 1;
                continue;
            };
            ingest_file_bytes(&mut idx, &mut scratch, child, raw, max_bytes);
            yield_once().await;
        }
    }

    Ok(install_index(idx, t0))
}
