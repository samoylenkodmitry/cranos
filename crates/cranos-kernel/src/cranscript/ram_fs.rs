use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::kernel_tools_devloop_zim_hotpath::ram_path_matches;

use crate::sync::SpinMutex;

use super::runner::check_script;

const MAX_RAM_FILES: usize = 128;
pub(super) const MAX_RAM_FILE_BYTES: usize = 256 * 1024;

static RAM_FILES: SpinMutex<Vec<(String, String)>> = SpinMutex::new(Vec::new());
static RAM_FILES_REV: AtomicU64 = AtomicU64::new(0);

fn norm_ram_path(raw: &str) -> String {
    cranos_runtime::builder::normalize_ram_path(raw)
}

pub fn ram_preflight_batch(
    writes: &[(String, String)],
) -> Result<Vec<(String, String)>, &'static str> {
    let existing: Vec<String> = {
        let files = RAM_FILES.lock();
        let mut out = Vec::with_capacity(files.len());
        for (p, _) in files.iter() {
            out.push(p.clone());
        }
        out
    };
    cranos_runtime::builder::preflight_ram_writes(&existing, writes)
}

pub fn ram_commit_batch(writes: &[(String, String)]) -> Result<(), &'static str> {
    if writes.is_empty() {
        return Ok(());
    }
    let planned = ram_preflight_batch(writes)?;
    {
        let mut files = RAM_FILES.lock();
        for (norm, body) in planned {
            if let Some((_, existing)) = files.iter_mut().find(|(p, _)| p == &norm) {
                *existing = body;
            } else {
                files.push((norm, body));
            }
        }
    }
    RAM_FILES_REV.fetch_add(1, Ordering::AcqRel);
    Ok(())
}

pub fn ram_write(path: &str, content: &str) -> Result<usize, &'static str> {
    if ram_path_matches("/ram/", path) {
        return Err("filename cannot be empty");
    }
    if content.len() > MAX_RAM_FILE_BYTES {
        return Err("file exceeds 256 KiB /ram limit");
    }
    {
        let mut files = RAM_FILES.lock();
        if let Some((_, body)) = files.iter_mut().find(|(p, _)| ram_path_matches(p, path)) {
            body.clear();
            body.push_str(content);
            drop(files);
            RAM_FILES_REV.fetch_add(1, Ordering::AcqRel);
            return Ok(content.len());
        }
        if files.len() >= MAX_RAM_FILES {
            return Err("/ram directory full (max 128 files)");
        }
        files.push((norm_ram_path(path), String::from(content)));
    }
    RAM_FILES_REV.fetch_add(1, Ordering::AcqRel);
    Ok(content.len())
}

pub fn ram_append(path: &str, content: &str) -> Result<usize, &'static str> {
    if ram_path_matches("/ram/", path) {
        return Err("filename cannot be empty");
    }
    let final_len = {
        let mut files = RAM_FILES.lock();
        if let Some((_, body)) = files.iter_mut().find(|(p, _)| ram_path_matches(p, path)) {
            if body.len().saturating_add(content.len()) > MAX_RAM_FILE_BYTES {
                return Err("file exceeds 256 KiB /ram limit");
            }
            body.push_str(content);
            body.len()
        } else {
            if content.len() > MAX_RAM_FILE_BYTES {
                return Err("file exceeds 256 KiB /ram limit");
            }
            if files.len() >= MAX_RAM_FILES {
                return Err("/ram directory full (max 128 files)");
            }
            files.push((norm_ram_path(path), String::from(content)));
            content.len()
        }
    };
    RAM_FILES_REV.fetch_add(1, Ordering::AcqRel);
    Ok(final_len)
}

pub fn ram_read(path: &str) -> Option<String> {
    let files = RAM_FILES.lock();
    files
        .iter()
        .find(|(p, _)| ram_path_matches(p, path))
        .map(|(_, c)| c.clone())
}

pub fn ram_list() -> Vec<(String, usize)> {
    let files = RAM_FILES.lock();
    let mut out = Vec::with_capacity(files.len());
    for (p, c) in files.iter() {
        out.push((p.clone(), c.len()));
    }
    out
}

pub fn ram_remove(path: &str) -> bool {
    let removed = {
        let mut files = RAM_FILES.lock();
        let before = files.len();
        files.retain(|(p, _)| !ram_path_matches(p, path));
        files.len() != before
    };
    if removed {
        RAM_FILES_REV.fetch_add(1, Ordering::AcqRel);
    }
    removed
}

/// Lists all `.cs` CranScript programs created by the LLM in `/ram` during this session.
pub fn ram_scripts() -> Vec<String> {
    let files = RAM_FILES.lock();
    let mut out = Vec::with_capacity(files.len());
    for (p, _) in files.iter() {
        if p.ends_with(".cs") {
            out.push(p.clone());
        }
    }
    out
}

pub fn ram_delete(path: &str) -> bool {
    ram_remove(path)
}

/// Atomic compile-before-swap write for `/ram/` scripts (`.cs`) and Ring-3 assembly (`.asm`).
/// On lex, parse, or assembly failure, any existing live `/ram/` file remains untouched in RAM.
pub fn ram_hot_reload(path: &str, content: &str) -> Result<usize, String> {
    if ram_path_matches("/ram/", path) {
        return Err(String::from("filename cannot be empty"));
    }
    if content.len() > MAX_RAM_FILE_BYTES {
        return Err(String::from("file exceeds 256 KiB /ram limit"));
    }
    let trimmed = path.trim();
    if trimmed.ends_with(".cs") {
        let _ = check_script(content)?;
    } else if trimmed.ends_with(".asm") {
        let _ = crate::sandbox::validate_x86_ring3(content)?;
    }
    ram_write(path, content).map_err(String::from)
}

pub fn ram_snapshot() -> Vec<(String, String)> {
    RAM_FILES.lock().clone()
}

pub fn ram_files_rev() -> u64 {
    RAM_FILES_REV.load(Ordering::Acquire)
}
