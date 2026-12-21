//! Host registration table for multiplatform Cranpose applications compiled directly
//! into a CranOS kernel binary without leaking app-specific dependencies into the core OS.
//!
//! External Cranpose apps (such as `cranshot`, `cranboard`, `cransweep`, `cranamp`) register
//! themselves before [`crate::boot_desktop`] starts, compose their own `Window`, `Tray`,
//! `MenuBar`, and `GlobalShortcut` trees inside CranOS's root composition, and use
//! [`crate::cranpose_services_host`] for screen capture, preferences, file saving, and clipboard.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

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
    }
}

/// Returns a snapshot of all registered embedded Cranpose applications.
pub fn registered() -> Vec<EmbeddedAppRegistration> {
    let reg = REGISTRY.lock();
    reg.entries[..reg.len].iter().flatten().copied().collect()
}

/// Runs every registered application's one-time host service initialization callback.
pub fn init_all() {
    let apps = registered();
    for app in apps {
        (app.init)();
    }
}

/// Mounts every registered application's root composable inside CranOS's desktop composition.
pub fn mount_all() {
    let apps = registered();
    for app in apps {
        (app.mount)();
    }
}

/// Dispatches an explicit launch request to a matching registered embedded app.
pub fn launch(command: &str) -> Option<String> {
    let app = registered()
        .into_iter()
        .find(|a| a.id.eq_ignore_ascii_case(command))?;
    if let Some(handler) = app.on_launch {
        handler();
    }
    Some(format!("Opened {}", app.label))
}

/// Dispatches the system screenshot trigger to the first registered embedded app that handles it.
pub fn trigger_screenshot() -> bool {
    for app in registered() {
        if let Some(handler) = app.on_screenshot {
            handler();
            return true;
        }
    }
    false
}
