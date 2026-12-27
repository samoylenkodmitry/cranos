//! Host registration table for multiplatform Cranpose applications compiled directly
//! into a CranOS kernel binary without leaking app-specific dependencies into the core OS.
//!
//! External Cranpose apps (such as `cranshot`, `cranboard`, `cransweep`, `cranamp`) register
//! themselves before [`crate::boot_desktop`] starts, compose their own `Window`, `Tray`,
//! `MenuBar`, and `GlobalShortcut` trees inside CranOS's root composition, and use
//! [`crate::cranpose_services_host`] for screen capture, preferences, file saving, and clipboard.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::sync::SpinMutex;

/// Descriptor for a multiplatform Cranpose app embedded into CranOS.
#[derive(Clone, Copy)]
pub struct EmbeddedAppRegistration {
    /// Stable lowercase command/identifier (e.g., `"cranshot"`).
    pub id: &'static str,
    /// Human-readable application title shown in the Launcher and Hotkeys UI.
    pub label: &'static str,
    /// Called once after CranOS installs `cranpose_services` host backends.
    pub init: fn(),
    /// Called during every root composition pass to mount the app's root composable.
    pub mount: fn(),
    /// Optional launch handler invoked when the user opens the app from the Launcher or a hotkey.
    pub on_launch: Option<fn()>,
    /// Optional interactive screenshot handler invoked by the system screenshot hotkey.
    pub on_screenshot: Option<fn()>,
}

const MAX_EMBEDDED_APPS: usize = 32;

struct EmbeddedAppTable {
    entries: [Option<EmbeddedAppRegistration>; MAX_EMBEDDED_APPS],
    len: usize,
}

impl EmbeddedAppTable {
    const fn new() -> Self {
        Self {
            entries: [None; MAX_EMBEDDED_APPS],
            len: 0,
        }
    }
}

static REGISTRY: SpinMutex<EmbeddedAppTable> = SpinMutex::new(EmbeddedAppTable::new());
static REGISTERED_LEN: AtomicUsize = AtomicUsize::new(0);

/// Registers an embedded Cranpose application before [`crate::boot_desktop`] starts.
///
/// Allocation-free so wrapper entry points can safely call this before the kernel heap is online.
pub fn register(app: EmbeddedAppRegistration) {
    let mut reg = REGISTRY.lock();
    let len = reg.len;
    for existing in reg.entries[..len].iter().flatten() {
        if existing.id == app.id {
            return;
        }
    }
    if len < MAX_EMBEDDED_APPS {
        reg.entries[len] = Some(app);
        reg.len = len + 1;
        REGISTERED_LEN.store(len + 1, Ordering::Release);
    }
}

fn snapshot_stack() -> ([Option<EmbeddedAppRegistration>; MAX_EMBEDDED_APPS], usize) {
    let reg = REGISTRY.lock();
    (reg.entries, reg.len)
}

/// Returns a snapshot of all registered embedded Cranpose applications.
pub fn registered() -> Vec<EmbeddedAppRegistration> {
    if REGISTERED_LEN.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let reg = REGISTRY.lock();
    let mut out = Vec::with_capacity(reg.len);
    for app in reg.entries[..reg.len].iter().flatten().copied() {
        out.push(app);
    }
    out
}

/// Runs every registered application's one-time host service initialization callback.
pub fn init_all() {
    if REGISTERED_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    let (entries, len) = snapshot_stack();
    for app in entries[..len].iter().flatten() {
        (app.init)();
    }
}

/// Mounts every registered application's root composable inside CranOS's desktop composition.
pub fn mount_all() {
    if REGISTERED_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    let (entries, len) = snapshot_stack();
    for app in entries[..len].iter().flatten() {
        (app.mount)();
    }
}

/// Dispatches an explicit launch request to a matching registered embedded app.
pub fn launch(command: &str) -> Option<String> {
    if REGISTERED_LEN.load(Ordering::Acquire) == 0 {
        return None;
    }
    let app = {
        let reg = REGISTRY.lock();
        reg.entries[..reg.len]
            .iter()
            .flatten()
            .copied()
            .find(|a| a.id.eq_ignore_ascii_case(command))?
    };
    if let Some(handler) = app.on_launch {
        handler();
    }
    let mut out = String::with_capacity(7 + app.label.len());
    out.push_str("Opened ");
    out.push_str(app.label);
    Some(out)
}

/// Dispatches the system screenshot trigger to the first registered embedded app that handles it.
pub fn trigger_screenshot() -> bool {
    if REGISTERED_LEN.load(Ordering::Acquire) == 0 {
        return false;
    }
    let handler = {
        let reg = REGISTRY.lock();
        reg.entries[..reg.len]
            .iter()
            .flatten()
            .find_map(|app| app.on_screenshot)
    };
    if let Some(handler) = handler {
        handler();
        true
    } else {
        false
    }
}
