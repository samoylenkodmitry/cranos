use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::native_llvm_shader_provenance::ToolchainBackendCapabilities;
use cranos_runtime::toolchain::Id;
use std::sync::Mutex;

use crate::mem;

#[derive(Clone)]
struct ActivePin {
    pin: Id,
    commit: String,
}

struct VerifiedVolumeCache {
    pin: Id,
    commit: String,
    entries: Vec<Option<(Id, Arc<[u8]>)>>,
}

const CACHE_MIN_FREE_HEAP_BYTES: usize = 512 << 20;

static ACTIVE_READY: AtomicBool = AtomicBool::new(false);
static ACTIVE: Mutex<Option<ActivePin>> = Mutex::new(None);
static ACTIVE_CAPS: Mutex<ToolchainBackendCapabilities> =
    Mutex::new(ToolchainBackendCapabilities {
        cranelift_present: false,
        llvm_present: false,
        cranos_ld_present: false,
        lld_present: false,
        kernel_linker_script_present: false,
        kernel_target_spec_present: false,
        nak_compiler_present: false,
    });
static VERIFIED_CACHE: Mutex<Option<VerifiedVolumeCache>> = Mutex::new(None);

pub(super) fn cache_lookup(
    pin: Id,
    commit: &str,
    idx: usize,
    expected_hash: Id,
) -> Option<Arc<[u8]>> {
    let guard = VERIFIED_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let cache = guard.as_ref()?;
    if cache.pin != pin || cache.commit != commit {
        return None;
    }
    let (hash, bytes) = cache.entries.get(idx)?.as_ref()?;
    if *hash == expected_hash {
        Some(Arc::clone(bytes))
    } else {
        None
    }
}

pub(super) fn cache_store(
    pin: Id,
    commit: &str,
    entry_count: usize,
    idx: usize,
    hash: Id,
    bytes: Arc<[u8]>,
) {
    if mem::heap_free_bytes() < CACHE_MIN_FREE_HEAP_BYTES {
        return;
    }
    let mut guard = VERIFIED_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let reset = guard
        .as_ref()
        .is_none_or(|c| c.pin != pin || c.commit != commit || c.entries.len() != entry_count);
    if reset {
        *guard = Some(VerifiedVolumeCache {
            pin,
            commit: String::from(commit),
            entries: vec![None; entry_count],
        });
    }
    if let Some(cache) = guard.as_mut()
        && let Some(slot) = cache.entries.get_mut(idx)
    {
        *slot = Some((hash, bytes));
    }
}

pub(super) fn record_verified_catalog(
    pin: Id,
    commit: &str,
    caps: ToolchainBackendCapabilities,
    ready: bool,
) {
    *ACTIVE_CAPS.lock().unwrap_or_else(|e| e.into_inner()) = caps;
    if ready {
        let mut cache_guard = VERIFIED_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if cache_guard
            .as_ref()
            .is_some_and(|c| c.pin != pin || c.commit != commit)
        {
            *cache_guard = None;
        }
        drop(cache_guard);
        let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        *active = Some(ActivePin {
            pin,
            commit: String::from(commit),
        });
        ACTIVE_READY.store(true, Ordering::Release);
    }
}

pub(super) fn clear_failed_pin(pin: Id) {
    let mut cache_guard = VERIFIED_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if cache_guard.as_ref().is_some_and(|c| c.pin == pin) {
        *cache_guard = None;
    }
    drop(cache_guard);
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    if active.as_ref().is_some_and(|a| a.pin == pin) {
        *active = None;
        *ACTIVE_CAPS.lock().unwrap_or_else(|e| e.into_inner()) =
            ToolchainBackendCapabilities::default();
        ACTIVE_READY.store(false, Ordering::Release);
    }
}

pub fn native_compiler_ready() -> bool {
    ACTIVE_READY.load(Ordering::Acquire)
}

pub fn active_pin() -> Option<(Id, String)> {
    ACTIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|a| (a.pin, a.commit.clone()))
}

pub fn active_backend_capabilities() -> ToolchainBackendCapabilities {
    *ACTIVE_CAPS.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn record_active_backend_capabilities(caps: ToolchainBackendCapabilities) {
    *ACTIVE_CAPS.lock().unwrap_or_else(|e| e.into_inner()) = caps;
}
