use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::app_model::AppRecord;
use cranos_runtime::desktop_look::DesktopLook;
use cranos_runtime::hotkeys::HotkeyBinding;
use cranos_runtime::idle::IdleConfig;
use cranos_runtime::intent::{IntentTarget, IntentVerb, MediaType};
use cranos_runtime::kernel_cfg_winbase_hotpath::format_boot_disk_settings_err;
use cranos_runtime::keyboard::Layout;
use cranos_runtime::system_config::{
    BootApp, DisplayOutputPref, LaunchPersistence, STORE_PATH, SystemConfig, VrRuntimePref,
};
use cranos_runtime::time_zone::{ClockStyle, Zone};
use cranos_runtime::vr_presentation::StreamPreferences;

use crate::{fat32, kprintln, vr_host};

use super::state::{
    CONFIG, CONFIG_REV, KNOWN, persist_config, persist_config_in_place, sync_hot_atomics,
};

#[derive(Clone, Debug)]
pub enum ConfigChange {
    ContainerPersistence {
        key: String,
        persistence: LaunchPersistence,
    },
    ClearContainerPersistence {
        key: String,
    },
    VrRuntime(VrRuntimePref),
    VrFloorOffsetMm(i16),
    SetIntent {
        media: MediaType,
        verb: IntentVerb,
        target: IntentTarget,
    },
    ClearIntent {
        media: MediaType,
        verb: IntentVerb,
    },
    SetBootOnStart {
        app: BootApp,
        enabled: bool,
    },
    SetMuted {
        key: String,
        muted: bool,
    },
    SetDisplayMode(DisplayOutputPref),
    SetHotkey(HotkeyBinding),
    RemoveHotkey(String),
    ResetHotkeys,
    UpsertApp(AppRecord),
    SetLook(DesktopLook),
    KeepInDock {
        app: BootApp,
        keep: bool,
    },
    /// Moves a program of the dock to the place of another one.
    MoveInDock {
        app: BootApp,
        onto: BootApp,
    },
    /// `None` goes back to the zone that the system finds on the disks at its next start.
    SetZone(Option<Zone>),
    SetClock(ClockStyle),
    /// Time servers on or off.
    SetNetworkTime(bool),
    /// An empty list goes back to the layouts that the system finds on the disks at its next start.
    SetKeyboardLayouts(Vec<Layout>),
    SetIdle(IdleConfig),
    /// The processors of the Windows of all Windows programs.
    SetWindowsProcessors(u8),
}

fn apply_saved_side_effects(
    vr: cranos_runtime::system_config::VrConfig,
    audio: cranos_runtime::audio::AudioConfig,
    look: DesktopLook,
) {
    vr_host::sync_from_system_config(&vr);
    crate::audio::sync_from_system_config(audio);
    cranos_shell::theme::set_look(look);
    crate::keyboard::apply();
    crate::prepare::look_again();
}

pub(super) fn update_and_save_in_place<F>(mutate: F) -> Result<(), String>
where
    F: FnOnce(&mut SystemConfig) -> Result<(), &'static str>,
{
    let mut next = CONFIG.lock().clone();
    mutate(&mut next).map_err(String::from)?;
    let (vr, audio, look) = (next.vr, next.audio, next.look);
    persist_config_in_place(next)?;
    apply_saved_side_effects(vr, audio, look);
    Ok(())
}

fn update_and_save<F>(mutate: F) -> Result<SystemConfig, String>
where
    F: FnOnce(&mut SystemConfig) -> Result<(), &'static str>,
{
    let mut next = CONFIG.lock().clone();
    mutate(&mut next).map_err(String::from)?;
    let saved = persist_config(next)?;
    apply_saved_side_effects(saved.vr, saved.audio, saved.look);
    Ok(saved)
}

pub fn apply_change(change: ConfigChange) -> Result<SystemConfig, String> {
    update_and_save(|cfg| {
        match change {
            ConfigChange::ContainerPersistence { key, persistence } => {
                cfg.set_container_persistence(&key, persistence)?;
            }
            ConfigChange::ClearContainerPersistence { key } => {
                cfg.clear_container_persistence(&key)?;
            }
            ConfigChange::VrRuntime(rt) => cfg.vr.runtime = rt,
            ConfigChange::VrFloorOffsetMm(mm) => cfg.vr.floor_offset_mm = mm,
            ConfigChange::SetIntent {
                media,
                verb,
                target,
            } => {
                cfg.set_intent_binding(media, verb, target)?;
            }
            ConfigChange::ClearIntent { media, verb } => {
                cfg.clear_intent_binding(media, verb);
            }
            ConfigChange::SetBootOnStart { app, enabled } => {
                cfg.set_boot_on_start(app, enabled)?;
            }
            ConfigChange::SetMuted { key, muted } => cfg.set_muted(&key, muted)?,
            ConfigChange::SetDisplayMode(pref) => {
                cfg.set_display_pref(pref)?;
            }
            ConfigChange::SetHotkey(binding) => {
                cfg.set_hotkey(binding)?;
            }
            ConfigChange::RemoveHotkey(id) => {
                cfg.remove_hotkey(&id);
            }
            ConfigChange::ResetHotkeys => {
                cfg.reset_hotkeys();
            }
            ConfigChange::UpsertApp(app) => {
                cfg.upsert_app(app)?;
            }
            ConfigChange::SetLook(look) => cfg.look = look,
            ConfigChange::KeepInDock { app, keep } => cfg.dock.keep(&app, keep)?,
            ConfigChange::MoveInDock { app, onto } => cfg.dock.move_to(&app, &onto),
            ConfigChange::SetZone(zone) => cfg.set_zone(zone),
            ConfigChange::SetClock(clock) => cfg.set_clock(clock),
            ConfigChange::SetNetworkTime(on) => cfg.set_network_time(on),
            ConfigChange::SetKeyboardLayouts(layouts) => cfg.set_keyboard_layouts(layouts),
            ConfigChange::SetIdle(idle) => cfg.set_idle(idle),
            ConfigChange::SetWindowsProcessors(count) => cfg.set_windows_processors(Some(count))?,
        }
        cfg.vr.validate()?;
        cfg.audio.validate()
    })
}

/// Takes a first guess as if the person had chosen it. A settings file that CranOS could not read stays
/// as it is, so the guess then counts until the end of this run.
pub fn guess(set: impl FnOnce(&mut SystemConfig)) {
    let encoded = {
        let mut cfg = CONFIG.lock();
        set(&mut cfg);
        sync_hot_atomics(&cfg);
        CONFIG_REV.fetch_add(1, Ordering::Release);
        KNOWN
            .load(Ordering::Relaxed)
            .then(|| cfg.encode().map_err(String::from))
    };
    if let Some(res) = encoded {
        let saved = res.and_then(|bytes| {
            fat32::save(STORE_PATH, &bytes).map_err(format_boot_disk_settings_err)
        });
        if let Err(error) = saved {
            kprintln!("[config] CranOS cannot keep its first guess: {error}");
        }
    }
}

/// Persists updated system audio settings triggered from the Audio panel, CranVR, or `/audio`.
pub fn save_audio_config(audio_cfg: cranos_runtime::audio::AudioConfig) -> Result<(), String> {
    audio_cfg.validate().map_err(String::from)?;
    let mut next = {
        let guard = CONFIG.lock();
        if guard.audio == audio_cfg {
            return Ok(());
        }
        guard.clone()
    };
    next.audio = audio_cfg;
    persist_config_in_place(next)
}

/// Persists updated VR stream preferences triggered from the in-headset CranVR menu or `/vr/stream`.
pub fn save_vr_stream(stream: StreamPreferences) -> Result<(), String> {
    let mut next = {
        let guard = CONFIG.lock();
        if guard.vr.stream == stream {
            return Ok(());
        }
        guard.clone()
    };
    next.vr.stream = stream;
    persist_config_in_place(next)
}
