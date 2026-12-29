use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::sync::{Mutex, MutexGuard};

use cranos_runtime::capture_storage::{
    CaptureStore, MAX_SINGLE_CAPTURE_BYTES, RECORDINGS_SUBDIR, SCREENSHOTS_SUBDIR,
    choose_capture_target, classify_capture_file, is_safe_capture_filename,
};
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    join_slash_into, write_vr_capture_filename_into,
};
use cranos_runtime::vr_host_hotpath::write_capture_list_json;
use cranos_runtime::work_state::WorkState;

use crate::{cpu, fat32};

use super::persist::{Then, retry_unsaved_with};

static CAPTURE_STORE: Mutex<CaptureStore> = Mutex::new(CaptureStore::new());
static ROOT: Mutex<Option<String>> = Mutex::new(None);

pub(super) fn lock<T>(what: &'static Mutex<T>) -> MutexGuard<'static, T> {
    what.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn store_lock() -> MutexGuard<'static, CaptureStore> {
    lock(&CAPTURE_STORE)
}

pub(super) fn unique_name(prefix: &str, ext: &str, seq: u32) -> String {
    let at = crate::local_time::now();
    let ms = if at.as_ref().is_some_and(|dt| dt.year >= 2020) {
        0
    } else {
        cpu::now_nanos() / 1_000_000
    };
    let mut out = String::with_capacity(prefix.len() + ext.len() + 26);
    write_vr_capture_filename_into(&mut out, prefix, ext, seq, at, ms);
    out
}

// Adds the pictures and the recordings of the disks to the list. Only a remote request needs the list. The
// first one waits for the disks.
fn ensure_hydrated() {
    if store_lock().is_hydrated() {
        return;
    }
    let mut roots = fat32::data_mounts();
    roots.push(String::from("/esp/CRANOS"));

    let mut discovered = Vec::new();
    let mut dir = String::with_capacity(96);
    for root in &roots {
        for (subdir, is_video_dir) in [(SCREENSHOTS_SUBDIR, false), (RECORDINGS_SUBDIR, true)] {
            join_slash_into(&mut dir, root, subdir);
            let Ok(items) = fat32::list_dir(&dir) else {
                continue;
            };
            for (name, is_dir, size) in items {
                if is_dir || size == 0 {
                    continue;
                }
                let Some((kind, content_type)) = classify_capture_file(&name, is_video_dir) else {
                    continue;
                };
                let mut full_path = String::with_capacity(dir.len() + 1 + name.len());
                join_slash_into(&mut full_path, &dir, &name);
                discovered.push((name, kind, content_type, size as usize, full_path));
            }
        }
    }

    store_lock().hydrate_discovered(discovered);
}

/// A look at the disks has found the volume for captures. When writable storage transitions from
/// unavailable to ready, queues a single non-blocking retry pass for any retained RAM captures.
pub fn set_storage_root(root: Option<String>) {
    let became_ready = {
        let mut guard = lock(&ROOT);
        let was_none = guard.is_none();
        let is_some = root.is_some();
        *guard = root;
        was_none && is_some
    };
    if became_ready {
        retry_unsaved_with(Then::Toast("Saved"));
    }
}

/// Number of captures currently retained in RAM awaiting durable storage confirmation.
pub fn ram_only_count() -> usize {
    store_lock().ram_only_count()
}

/// The volume for captures after the last look at the disks. `None`: captures stay in the memory.
pub fn active_storage_root() -> Option<String> {
    lock(&ROOT).clone()
}

/// Chooses the volume for a small picture.
pub fn storage_root(sizes: &fat32::Sizes) -> Option<String> {
    choose_capture_target(&sizes.data, sizes.esp_free, "screenshot", "probe.png", 1024)
        .ok()
        .map(|t| t.root_dir)
}

/// Aggregate [`WorkState`] across all captures currently tracked in the store.
///
/// Empty store resolves to [`WorkState::Unknown`]; any pending, RAM-only, or flush-failed
/// capture resolves to [`WorkState::Unsaved`].
pub fn work_state() -> WorkState {
    store_lock().work_state()
}

/// Explicitly discards one unsaved RAM-only capture by sanitized filename.
pub fn discard_unsaved_capture(name: &str) -> Result<usize, &'static str> {
    let clean = name.trim().trim_start_matches('/');
    store_lock().discard_unsaved(clean)
}

/// Returns a JSON listing of all stored captures (both durable and RAM-only) for `GET /vr/captures`.
pub fn list_captures_json() -> String {
    ensure_hydrated();
    let storage_root = active_storage_root();
    let st = store_lock();
    let est = 192 + st.entries().len().saturating_mul(256);
    let mut out = String::with_capacity(est);
    write_capture_list_json(&mut out, &st, storage_root.as_deref());
    out
}

/// Retrieves one stored capture by exact sanitized filename for `GET /vr/captures/<name>`.
pub fn read_capture(name: &str) -> Option<(&'static str, Arc<Vec<u8>>)> {
    let clean = name.trim().trim_start_matches('/');
    if !is_safe_capture_filename(clean) {
        return None;
    }
    ensure_hydrated();
    enum CaptureLookup {
        Cached(&'static str, Arc<Vec<u8>>),
        Disk(&'static str, String, usize),
    }
    let found = {
        let st = store_lock();
        let entry = st.find_by_name(clean)?;
        if let Some(bytes) = entry.bytes.as_ref() {
            CaptureLookup::Cached(entry.content_type, Arc::clone(bytes))
        } else {
            CaptureLookup::Disk(
                entry.content_type,
                entry.persisted_path.clone()?,
                entry.size_bytes,
            )
        }
    };
    match found {
        CaptureLookup::Cached(content_type, bytes) => Some((content_type, bytes)),
        CaptureLookup::Disk(content_type, path, size_bytes) => {
            let limit = size_bytes.clamp(1, MAX_SINGLE_CAPTURE_BYTES);
            fat32::read_complete(&path, limit)
                .ok()
                .map(|bytes| (content_type, Arc::new(bytes)))
        }
    }
}

pub fn capture_count() -> usize {
    ensure_hydrated();
    store_lock().entries().len()
}
