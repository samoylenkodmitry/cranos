use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, Ordering};

use cranos_runtime::app_model::{AppRecord, ContainerProfile, ContainerTarget, joins_container};
use cranos_runtime::desktop_look::{Accent, Appearance, DesktopLook};
use cranos_runtime::dock::DockItems;
use cranos_runtime::gpu_startup_policy::GpuModePreference;
use cranos_runtime::hotkeys::{HotkeyBinding, KeyboardSwitch};
use cranos_runtime::idle::IdleConfig;
use cranos_runtime::kernel_cfg_winbase_hotpath::format_boot_disk_settings_err;
use cranos_runtime::keyboard::Layout;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::system_config::{BootApp, MAX_BYTES, STORE_PATH, SystemConfig, VrRuntimePref};
use cranos_runtime::time_zone::TimeConfig;
use cranos_runtime::vr_presentation::StreamPreferences;

use crate::sync::SpinMutex;
use crate::{fat32, kprintln, vr_host};

pub(super) static CONFIG: SpinMutex<SystemConfig> = SpinMutex::new(SystemConfig {
    vr: cranos_runtime::system_config::VrConfig {
        runtime: VrRuntimePref::OpenXrDirect,
        stream: StreamPreferences::new(),
        floor_offset_mm: 0,
    },
    audio: cranos_runtime::audio::AudioConfig::default_const(),
    look: DesktopLook {
        appearance: Appearance::Dark,
        accent: Accent::Blue,
    },
    dock: DockItems::first(),
    time: TimeConfig::new(),
    keyboard_layouts: Vec::new(),
    keyboard_switch: KeyboardSwitch::Standard,
    idle: IdleConfig::new(),
    gpu_mode: GpuModePreference::Auto,
    windows_processors: None,
    containers: Vec::new(),
    muted: Vec::new(),
    intents: Vec::new(),
    boot_apps: Vec::new(),
    displays: Vec::new(),
    hotkeys: Vec::new(),
    hotkeys_custom: false,
    profiles: Vec::new(),
    apps: Vec::new(),
    unknown: Vec::new(),
});

// CranOS read the settings file, or the disk has none yet.
pub(super) static KNOWN: AtomicBool = AtomicBool::new(false);
// Lock-free mirror of `CONFIG.gpu_mode` for hot startup/model-load policy checks.
static GPU_MODE_PREF: AtomicU8 = AtomicU8::new(GpuModePreference::Auto.to_u8());
// Lock-free mirror of `CONFIG.vr.floor_offset_mm` for per-frame VR pose hot paths.
static VR_FLOOR_OFFSET_MM: AtomicI32 = AtomicI32::new(0);
// Lock-free mirror of `CONFIG.windows_processors()` for 250 ms polling & `/vm/uefi/status`.
static WINDOWS_PROCESSORS: AtomicU8 =
    AtomicU8::new(cranos_runtime::windows_container::DEFAULT_PROCESSORS as u8);
// Monotonic revision bumped after every `CONFIG` mutation for 60 Hz UI snapshot caching.
pub(super) static CONFIG_REV: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(super) fn sync_hot_atomics(cfg: &SystemConfig) {
    GPU_MODE_PREF.store(cfg.gpu_mode.to_u8(), Ordering::Release);
    VR_FLOOR_OFFSET_MM.store(i32::from(cfg.vr.floor_offset_mm), Ordering::Release);
    WINDOWS_PROCESSORS.store(cfg.windows_processors() as u8, Ordering::Release);
}

pub(super) fn persist_config(next: SystemConfig) -> Result<SystemConfig, String> {
    let bytes = next.encode().map_err(String::from)?;
    fat32::save(STORE_PATH, &bytes).map_err(format_boot_disk_settings_err)?;
    sync_hot_atomics(&next);
    *CONFIG.lock() = next.clone();
    CONFIG_REV.fetch_add(1, Ordering::Release);
    Ok(next)
}

pub(super) fn persist_config_in_place(next: SystemConfig) -> Result<(), String> {
    let bytes = next.encode().map_err(String::from)?;
    fat32::save(STORE_PATH, &bytes).map_err(format_boot_disk_settings_err)?;
    sync_hot_atomics(&next);
    *CONFIG.lock() = next;
    CONFIG_REV.fetch_add(1, Ordering::Release);
    Ok(())
}

/// Restores `/esp/CRANCFG.DAT` if present; falls back cleanly to defaults when missing or corrupt.
pub fn restore() {
    let raw = match fat32::read_file(STORE_PATH, MAX_BYTES + 1) {
        Ok(data) => data,
        Err(error) => {
            KNOWN.store(error == fat32::NOT_FOUND, Ordering::Relaxed);
            return;
        }
    };
    match SystemConfig::decode(&raw) {
        Ok(cfg) => {
            KNOWN.store(true, Ordering::Relaxed);
            kprintln!(
                "[config] Restored {} (vr={} {}Hz scale={}% floor={}mm, {} container pref(s), {} boot app(s), {} unknown key(s))",
                STORE_PATH,
                cfg.vr.runtime.as_str(),
                cfg.vr.stream.refresh_hz,
                cfg.vr.stream.scale_pct,
                cfg.vr.floor_offset_mm,
                cfg.containers.len(),
                cfg.boot_apps.len(),
                cfg.unknown.len()
            );
            let vr = cfg.vr;
            let audio = cfg.audio;
            let look = cfg.look;
            sync_hot_atomics(&cfg);
            *CONFIG.lock() = cfg;
            CONFIG_REV.fetch_add(1, Ordering::Release);
            vr_host::sync_from_system_config(&vr);
            crate::audio::sync_from_system_config(audio);
            cranos_shell::theme::set_look(look);
            crate::keyboard::start();
        }
        Err(err) => {
            kprintln!(
                "[config] Ignoring invalid {} ({}); using defaults",
                STORE_PATH,
                err
            );
            let defaults = SystemConfig::default();
            sync_hot_atomics(&defaults);
            *CONFIG.lock() = defaults;
            CONFIG_REV.fetch_add(1, Ordering::Release);
        }
    }
}

pub(crate) fn revision() -> u64 {
    CONFIG_REV.load(Ordering::Acquire)
}

pub fn snapshot() -> SystemConfig {
    CONFIG.lock().clone()
}

pub fn time() -> TimeConfig {
    CONFIG.lock().time
}

pub fn keyboard_layouts() -> Vec<Layout> {
    CONFIG.lock().keyboard_layouts.clone()
}

pub fn idle() -> IdleConfig {
    CONFIG.lock().idle
}

pub fn gpu_mode() -> GpuModePreference {
    GpuModePreference::from_u8(GPU_MODE_PREF.load(Ordering::Acquire))
}

/// The processors that Windows gets on a computer with enough cores.
pub fn windows_processors() -> usize {
    usize::from(WINDOWS_PROCESSORS.load(Ordering::Acquire))
}

pub fn default_temporary(entry: &Entry) -> bool {
    CONFIG.lock().default_temporary(entry)
}

pub fn boot_on_start(app: &BootApp) -> bool {
    CONFIG.lock().boot_on_start(app)
}

/// Programs that a person keeps in the dock.
pub fn dock() -> DockItems {
    CONFIG.lock().dock.clone()
}

pub fn boot_apps() -> Vec<BootApp> {
    CONFIG.lock().boot_apps.clone()
}

pub fn effective_hotkeys() -> Vec<HotkeyBinding> {
    CONFIG.lock().effective_hotkeys()
}

pub fn profiles() -> Vec<ContainerProfile> {
    CONFIG.lock().profiles.clone()
}

pub fn joins_container_app(app: &AppRecord, target: &ContainerTarget, added: bool) -> bool {
    joins_container(&CONFIG.lock().apps, app, target, added)
}

pub fn apply_vr_floor(raw_y: f32) -> f32 {
    if raw_y.is_finite() {
        raw_y + f32::from(VR_FLOOR_OFFSET_MM.load(Ordering::Acquire) as i16) / 1000.0
    } else {
        raw_y
    }
}
