//! Crash-safe persistent CranOS system configuration (`/esp/CRANCFG.DAT`).
//!
//! Stores per-container launch persistence defaults and CranVR runtime/stream/floor
//! preferences in a CRC32-protected, versioned format validated before application.
use crate::app_model::{
    AppRecord, ContainerProfile, decode_app_field, decode_profile_field, encode_apps,
    encode_profiles, valid_id,
};
use crate::audio::{AudioConfig, MicSource, OutputSink};
use crate::desktop_look::{Accent, Appearance, DesktopLook};
use crate::dock::DockItems;
use crate::gpu_startup_policy::GpuModePreference;
use crate::block_volume::crc32_ieee;
use crate::hotkeys::{
    HotkeyAction, HotkeyBinding, KEYBOARD_SWITCH, KeyboardSwitch, MAX_HOTKEY_BINDINGS, default_hotkeys,
};
use crate::keyboard::Layout;
use crate::idle::IdleConfig;
use crate::intent::{IntentBinding, IntentTarget, IntentVerb, MAX_INTENT_BINDINGS, MediaType};
use crate::linux_app::{Entry, OpenVrRuntime};
use crate::render::Backend;
use crate::time_zone::{ClockStyle, TimeConfig, Zone};
use crate::vr_bus::Codec;
use crate::vr_presentation::{
    BITRATE_PRESETS_MBPS, REFRESH_PRESETS, SCALE_PRESETS, StreamPreferences,
};
use alloc::{format, string::String, vec::Vec};

/// Result of applying a live VR stream change alongside attempting ESP persistence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamSaveOutcome {
    pub message: String,
    pub persisted: bool,
    pub warning: Option<String>,
}

/// Formats a live VR stream update notice without hiding ESP persistence failures.
pub fn stream_save_outcome(applied_msg: &str, save: Result<(), &str>) -> StreamSaveOutcome {
    match save {
        Ok(()) => StreamSaveOutcome {
            message: String::from(applied_msg),
            persisted: true,
            warning: None,
        },
        Err(err) => StreamSaveOutcome {
            message: format!("{applied_msg} (session only: {err})"),
            persisted: false,
            warning: Some(String::from(err)),
        },
    }
}

/// Shortcuts with an action that the first versions of the list do not know. Such a version refuses the
/// whole file for an unknown action in `hotkey.`, but it keeps a line with an unknown key.
const NEW_HOTKEY: &str = "hotkeys.new.";

pub const STORE_PATH: &str = "/esp/CRANCFG.DAT";
pub const MAGIC: &[u8; 8] = b"CRNCFG01";
pub const MAX_BYTES: usize = 32 * 1024;
pub const MAX_CONTAINER_PREFS: usize = 32;
pub const MAX_BOOT_APPS: usize = 32;
pub const MAX_DISPLAY_PREFS: usize = 8;
pub const MAX_KEY_BYTES: usize = 128;
pub const MIN_FLOOR_OFFSET_MM: i16 = -1000;
pub const MAX_FLOOR_OFFSET_MM: i16 = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VrRuntimePref {
    OpenXrDirect,
    SteamVr,
}

impl VrRuntimePref {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenXrDirect => "openxr",
            Self::SteamVr => "steamvr",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::OpenXrDirect => "Direct OpenXR",
            Self::SteamVr => "SteamVR",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "openxr" | "opencomposite" => Some(Self::OpenXrDirect),
            "steamvr" => Some(Self::SteamVr),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchPersistence {
    Saved,
    Temporary,
}

impl LaunchPersistence {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Saved => "saved",
            Self::Temporary => "temporary",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "saved" => Some(Self::Saved),
            "temporary" => Some(Self::Temporary),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainerPref {
    pub key: String,
    pub persistence: LaunchPersistence,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinBootApp {
    Chat,
    Kiwix,
    Files,
    Editor,
    Web,
    Models,
    Triage,
    Terminal,
    ComposeApp,
    CranVr,
    /// Page of System Settings with an icon of its own.
    Installer,
}

impl BuiltinBootApp {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Kiwix => "kiwix",
            Self::Files => "files",
            Self::Editor => "editor",
            Self::Web => "web",
            Self::Models => "models",
            Self::Triage => "triage",
            Self::Terminal => "terminal",
            Self::ComposeApp => "compose",
            Self::CranVr => "cranvr",
            Self::Installer => "installer",
        }
    }

    /// The one name that a person reads, in each menu, window and page.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Chat => "AI Chat",
            Self::Kiwix => "Kiwix",
            Self::Files => "Files",
            Self::Editor => "Code Studio",
            Self::Web => "Web Search",
            Self::Models => "Models",
            Self::Triage => "System Settings",
            Self::Terminal => "Terminal",
            Self::ComposeApp => "Scripts",
            Self::CranVr => "CranVR",
            Self::Installer => "App Installer",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "chat" => Some(Self::Chat),
            "kiwix" => Some(Self::Kiwix),
            "files" => Some(Self::Files),
            "editor" => Some(Self::Editor),
            "web" => Some(Self::Web),
            "models" => Some(Self::Models),
            "triage" => Some(Self::Triage),
            "terminal" => Some(Self::Terminal),
            "compose" => Some(Self::ComposeApp),
            "cranvr" => Some(Self::CranVr),
            "installer" => Some(Self::Installer),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BootApp {
    Builtin(BuiltinBootApp),
    Container(String),
    App(String),
}

impl BootApp {
    pub fn encode(&self) -> Result<String, &'static str> {
        match self {
            Self::Builtin(app) => Ok(format!("builtin:{}", app.id())),
            Self::Container(key) => {
                if !valid_container_key(key) {
                    return Err("invalid boot app container key");
                }
                Ok(format!("container:{key}"))
            }
            Self::App(id) => {
                if !valid_id(id) {
                    return Err("invalid boot app id");
                }
                Ok(format!("app:{id}"))
            }
        }
    }

    pub fn parse(s: &str) -> Result<Self, &'static str> {
        if let Some(id) = s.strip_prefix("builtin:") {
            return BuiltinBootApp::parse(id)
                .map(Self::Builtin)
                .ok_or("unknown builtin boot app");
        }
        if let Some(key) = s.strip_prefix("container:") {
            if !valid_container_key(key) {
                return Err("invalid boot app container key");
            }
            return Ok(Self::Container(String::from(key)));
        }
        if let Some(id) = s.strip_prefix("app:") {
            if !valid_id(id) {
                return Err("invalid boot app id");
            }
            return Ok(Self::App(String::from(id)));
        }
        Err("invalid boot app identifier")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrConfig {
    pub runtime: VrRuntimePref,
    pub stream: StreamPreferences,
    pub floor_offset_mm: i16,
}

impl Default for VrConfig {
    fn default() -> Self {
        Self {
            runtime: VrRuntimePref::OpenXrDirect,
            stream: StreamPreferences::new(),
            floor_offset_mm: 0,
        }
    }
}

impl VrConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !SCALE_PRESETS.contains(&self.stream.scale_pct) {
            return Err("VR scale_pct must be 40, 50, 60, 70, 85, 100, or 125");
        }
        if !REFRESH_PRESETS.contains(&self.stream.refresh_hz) {
            return Err("VR refresh_hz must be 72, 80, 90, or 120");
        }
        if let Some(mbps) = self.stream.bitrate_mbps
            && !BITRATE_PRESETS_MBPS.contains(&mbps)
        {
            return Err("VR bitrate_mbps must be auto or a supported preset (40..=300)");
        }
        if !(MIN_FLOOR_OFFSET_MM..=MAX_FLOOR_OFFSET_MM).contains(&self.floor_offset_mm) {
            return Err("VR floor offset out of range (-1000..=1000 mm)");
        }
        Ok(())
    }

    pub fn floor_offset_meters(&self) -> f32 {
        f32::from(self.floor_offset_mm) / 1000.0
    }

    /// Applies the persisted floor calibration offset to a headset-reported floor height.
    pub fn apply_floor_offset(&self, raw_floor_y: f32) -> f32 {
        if raw_floor_y.is_finite() {
            raw_floor_y + self.floor_offset_meters()
        } else {
            raw_floor_y
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayLayout {
    Mirror,
    ExtendRight,
    ExtendLeft,
    Off,
}

impl DisplayLayout {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mirror => "mirror",
            Self::ExtendRight => "extend_right",
            Self::ExtendLeft => "extend_left",
            Self::Off => "off",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Mirror => "Mirror",
            Self::ExtendRight => "Extend Right",
            Self::ExtendLeft => "Extend Left",
            Self::Off => "Off",
        }
    }

    pub const fn wire_bits(self) -> u32 {
        match self {
            Self::Mirror => 0,
            Self::ExtendRight => 1,
            Self::ExtendLeft => 2,
            Self::Off => 3,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "mirror" => Some(Self::Mirror),
            "extend_right" | "right" => Some(Self::ExtendRight),
            "extend_left" | "left" => Some(Self::ExtendLeft),
            "off" | "disabled" => Some(Self::Off),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayOutputPref {
    pub name: String,
    pub enabled: bool,
    pub width: u32,
    pub height: u32,
    pub millihz: u32,
    pub layout: DisplayLayout,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SystemConfig {
    pub vr: VrConfig,
    pub audio: AudioConfig,
    pub look: DesktopLook,
    pub dock: DockItems,
    pub time: TimeConfig,
    /// Keyboard layouts that the person chose. An empty list follows the Linux system on the disk.
    pub keyboard_layouts: Vec<Layout>,
    pub keyboard_switch: KeyboardSwitch,
    pub idle: IdleConfig,
    /// Explicit GPU startup ownership override (`Auto` follows live capabilities; `NativeOnly`
    /// forces bare-metal native GSP without starting `gpu-service`).
    pub gpu_mode: GpuModePreference,
    pub containers: Vec<ContainerPref>,
    /// Containers whose messages get no banner.
    pub muted: Vec<String>,
    pub intents: Vec<IntentBinding>,
    pub boot_apps: Vec<BootApp>,
    pub displays: Vec<DisplayOutputPref>,
    pub hotkeys: Vec<HotkeyBinding>,
    pub hotkeys_custom: bool,
    pub profiles: Vec<ContainerProfile>,
    pub apps: Vec<AppRecord>,
    /// Lines of the file whose keys this version does not know. A newer version wrote them.
    /// They go back into the file unchanged.
    pub unknown: Vec<String>,
}

/// Canonical container identity key matching `linux_app::Entry` uniqueness semantics.
pub fn container_key(entry: &Entry) -> String {
    let mut key = format!("{}/{}", entry.image(), entry.program());
    match entry.render {
        Some(Backend::Venus) => key.push_str("+venus"),
        Some(Backend::DirectGpu) => key.push_str("+direct"),
        Some(Backend::Hardware) => key.push_str("+hardware"),
        Some(Backend::Reference) => key.push_str("+reference"),
        None => {}
    }
    if entry.vrbus {
        key.push_str("+vrbus");
    }
    match entry.openvr {
        Some(OpenVrRuntime::OpenComposite) => key.push_str("+opencomposite"),
        Some(OpenVrRuntime::SteamVr) => key.push_str("+steamvr"),
        None => {}
    }
    key
}

pub fn valid_container_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= MAX_KEY_BYTES
        && key.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'/' | b'+' | b'-' | b'_' | b'.')
        })
        && key.contains('/')
}

pub fn codec_as_str(codec: Codec) -> &'static str {
    match codec {
        Codec::Hevc => "hevc",
        Codec::H264 => "h264",
    }
}

pub fn parse_codec(s: &str) -> Option<Codec> {
    match s {
        "hevc" | "h265" => Some(Codec::Hevc),
        "h264" => Some(Codec::H264),
        _ => None,
    }
}

impl SystemConfig {
    /// Returns whether a catalog entry should default to a temporary launch.
    ///
    /// Entries without a persistent home (native directory or legacy `CRANVOL1`) always launch
    /// temporary. Entries with a persistent home default to `Saved` unless overridden to
    /// `Temporary`.
    pub fn default_temporary(&self, entry: &Entry) -> bool {
        if !entry.has_persistent_home() {
            return true;
        }
        let key = container_key(entry);
        matches!(
            self.container_persistence(&key),
            Some(LaunchPersistence::Temporary)
        )
    }

    pub fn container_persistence(&self, key: &str) -> Option<LaunchPersistence> {
        self.containers
            .iter()
            .find(|c| c.key == key)
            .map(|c| c.persistence)
    }

    pub fn set_container_persistence(
        &mut self,
        key: &str,
        persistence: LaunchPersistence,
    ) -> Result<(), &'static str> {
        if !valid_container_key(key) {
            return Err("invalid container config key");
        }
        if let Some(existing) = self.containers.iter_mut().find(|c| c.key == key) {
            existing.persistence = persistence;
            return Ok(());
        }
        if self.containers.len() >= MAX_CONTAINER_PREFS {
            return Err("too many container preferences");
        }
        self.containers.push(ContainerPref {
            key: String::from(key),
            persistence,
        });
        Ok(())
    }

    /// Explicitly removes a stored container preference (including stale/absent keys),
    /// returning `true` when an entry was present and removed.
    pub fn clear_container_persistence(&mut self, key: &str) -> Result<bool, &'static str> {
        if !valid_container_key(key) {
            return Err("invalid container config key");
        }
        let before = self.containers.len();
        self.containers.retain(|c| c.key != key);
        Ok(self.containers.len() != before)
    }

    pub fn is_muted(&self, key: &str) -> bool {
        self.muted.iter().any(|k| k == key)
    }

    pub fn set_muted(&mut self, key: &str, muted: bool) -> Result<(), &'static str> {
        if !valid_container_key(key) {
            return Err("invalid container config key");
        }
        self.muted.retain(|k| k != key);
        let line_start = format!("notices.{key}=");
        self.unknown.retain(|line| !line.trim_start().starts_with(&line_start));
        if muted {
            if self.muted.len() >= MAX_CONTAINER_PREFS {
                return Err("too many container preferences");
            }
            self.muted.push(String::from(key));
        }
        Ok(())
    }

    pub fn intent_binding(&self, media: MediaType, verb: IntentVerb) -> Option<&IntentTarget> {
        self.intents
            .iter()
            .find(|b| b.media == media && b.verb == verb)
            .map(|b| &b.target)
    }

    pub fn set_intent_binding(
        &mut self,
        media: MediaType,
        verb: IntentVerb,
        target: IntentTarget,
    ) -> Result<(), &'static str> {
        let _ = target.encode()?;
        if let Some(existing) = self
            .intents
            .iter_mut()
            .find(|b| b.media == media && b.verb == verb)
        {
            existing.target = target;
            return Ok(());
        }
        if self.intents.len() >= MAX_INTENT_BINDINGS {
            return Err("too many intent bindings");
        }
        self.intents.push(IntentBinding {
            media,
            verb,
            target,
        });
        Ok(())
    }

    pub fn clear_intent_binding(&mut self, media: MediaType, verb: IntentVerb) -> bool {
        let before = self.intents.len();
        self.intents
            .retain(|b| !(b.media == media && b.verb == verb));
        self.intents.len() != before
    }

    pub fn boot_on_start(&self, app: &BootApp) -> bool {
        self.boot_apps.iter().any(|existing| existing == app)
    }

    pub fn container_boot_on_start(&self, entry: &Entry) -> bool {
        let key = container_key(entry);
        self.boot_on_start(&BootApp::Container(key))
    }

    /// The shortcuts in the order of their rank. The first one with the pressed keys runs, so the
    /// switch of the keyboard layout never takes the keys of another shortcut.
    pub fn effective_hotkeys(&self) -> Vec<HotkeyBinding> {
        let mut all = if self.hotkeys_custom { self.hotkeys.clone() } else { default_hotkeys() };
        all.extend(self.keyboard_switch.binding());
        all
    }

    pub fn set_hotkey(&mut self, binding: HotkeyBinding) -> Result<(), &'static str> {
        let _ = binding.encode_value()?;
        match (binding.id == KEYBOARD_SWITCH, binding.action == HotkeyAction::SwitchKeyboard) {
            (true, true) => {
                self.set_keyboard_switch(KeyboardSwitch::Keys(binding));
                return Ok(());
            }
            (false, false) => {}
            _ => return Err("the shortcut keyboard only changes the layout"),
        }
        if !self.hotkeys_custom {
            self.hotkeys = default_hotkeys();
            self.hotkeys_custom = true;
        }
        if let Some(existing) = self.hotkeys.iter_mut().find(|b| b.id == binding.id) {
            *existing = binding;
            return Ok(());
        }
        if self.hotkeys.len() >= MAX_HOTKEY_BINDINGS {
            return Err("too many hotkey bindings");
        }
        self.hotkeys.push(binding);
        Ok(())
    }

    pub fn remove_hotkey(&mut self, id: &str) -> bool {
        if id == KEYBOARD_SWITCH {
            self.set_keyboard_switch(KeyboardSwitch::Off);
            return true;
        }
        if !self.hotkeys_custom {
            self.hotkeys = default_hotkeys();
            self.hotkeys_custom = true;
        }
        let before = self.hotkeys.len();
        self.hotkeys.retain(|b| b.id != id);
        self.hotkeys.len() != before
    }

    pub fn reset_hotkeys(&mut self) {
        self.hotkeys.clear();
        self.hotkeys_custom = false;
        self.set_keyboard_switch(KeyboardSwitch::Standard);
    }

    fn set_keyboard_switch(&mut self, switch: KeyboardSwitch) {
        self.keyboard_switch = switch;
        self.unknown.retain(|line| !line.trim_start().starts_with("keyboard.switch="));
    }

    pub fn set_keyboard_layouts(&mut self, layouts: Vec<Layout>) {
        self.keyboard_layouts = layouts;
        self.unknown.retain(|line| !line.trim_start().starts_with("keyboard.layouts="));
    }

    pub fn upsert_profile(&mut self, profile: ContainerProfile) -> Result<(), &'static str> {
        if !valid_id(&profile.id) || !valid_id(&profile.image) {
            return Err("invalid container profile id or image");
        }
        if let Some(existing) = self.profiles.iter_mut().find(|p| p.id == profile.id) {
            *existing = profile;
            return Ok(());
        }
        if self.profiles.len() >= crate::app_model::MAX_CONTAINER_PROFILES {
            return Err("too many container profiles");
        }
        self.profiles.push(profile);
        Ok(())
    }

    pub fn remove_profile(&mut self, id: &str) -> bool {
        let before = self.profiles.len();
        self.profiles.retain(|p| p.id != id);
        self.forget_unknown_fields("profile.", id);
        self.profiles.len() != before
    }

    pub fn upsert_app(&mut self, app: AppRecord) -> Result<(), &'static str> {
        if !valid_id(&app.id) {
            return Err("invalid app id");
        }
        let _ = app.container_target.encode()?;
        if let Some(existing) = self.apps.iter_mut().find(|a| a.id == app.id) {
            *existing = app;
            return Ok(());
        }
        if self.apps.len() >= crate::app_model::MAX_APP_RECORDS {
            return Err("too many app records");
        }
        self.apps.push(app);
        Ok(())
    }

    pub fn remove_app(&mut self, id: &str) -> bool {
        let before = self.apps.len();
        self.apps.retain(|a| a.id != id);
        self.forget_unknown_fields("app.", id);
        self.apps.len() != before
    }

    /// A field that stays in the file would bring its removed record back.
    fn forget_unknown_fields(&mut self, table: &str, id: &str) {
        self.unknown.retain(|line| {
            let key = line.split('=').next().unwrap_or_default().trim();
            let record = key.strip_prefix(table).and_then(|rest| rest.rsplit_once('.'));
            record.is_none_or(|(owner, _)| owner != id)
        });
    }

    /// Sets the time zone. Without a zone the system looks for one on the disks.
    pub fn set_zone(&mut self, zone: Option<Zone>) {
        self.time.zone = zone;
        self.unknown.retain(|line| !line.trim_start().starts_with("time.zone="));
    }

    pub fn set_clock(&mut self, clock: ClockStyle) {
        self.time.clock = clock;
        self.unknown.retain(|line| !line.trim_start().starts_with("time.clock="));
    }

    pub fn set_network_time(&mut self, on: bool) {
        self.time.network = on;
        self.unknown.retain(|line| !line.trim_start().starts_with("time.network="));
    }

    pub fn set_idle(&mut self, idle: IdleConfig) {
        self.idle = idle;
        self.unknown.retain(|line| !line.trim_start().starts_with("idle."));
    }

    pub fn set_gpu_mode(&mut self, mode: GpuModePreference) {
        self.gpu_mode = mode;
        self.unknown.retain(|line| !line.trim_start().starts_with("gpu.mode="));
    }

    pub fn set_boot_on_start(&mut self, app: BootApp, enabled: bool) -> Result<bool, &'static str> {
        if let BootApp::Container(ref key) = app
            && !valid_container_key(key)
        {
            return Err("invalid boot app container key");
        }
        if let BootApp::App(ref id) = app
            && !valid_id(id)
        {
            return Err("invalid boot app id");
        }
        if enabled {
            if self.boot_on_start(&app) {
                return Ok(false);
            }
            if self.boot_apps.len() >= MAX_BOOT_APPS {
                return Err("too many boot-on-start apps");
            }
            self.boot_apps.push(app);
            Ok(true)
        } else {
            let before = self.boot_apps.len();
            self.boot_apps.retain(|existing| existing != &app);
            Ok(self.boot_apps.len() != before)
        }
    }

    /// Follows a catalog entry whose key changed. The choices for the old key go to the new one.
    pub fn rename_container(&mut self, old: &str, new: &str) -> Result<(), &'static str> {
        if !valid_container_key(new) {
            return Err("invalid container config key");
        }
        let (from, to) = (BootApp::Container(String::from(old)), BootApp::Container(String::from(new)));
        self.dock.rename(&from, &to)?;
        if self.boot_on_start(&from) {
            self.set_boot_on_start(from, false)?;
            self.set_boot_on_start(to, true)?;
        }
        if let Some(persistence) = self.container_persistence(old) {
            self.clear_container_persistence(old)?;
            self.set_container_persistence(new, persistence)?;
        }
        for binding in &mut self.intents {
            if let IntentTarget::Container { key } = &mut binding.target
                && key == old
            {
                *key = String::from(new);
            }
        }
        Ok(())
    }

    /// Selects the catalog index matching the user's preferred VR runtime among VR-bus entries.
    pub fn preferred_vr_entry(&self, catalog: &[Entry]) -> Option<usize> {
        let want = match self.vr.runtime {
            VrRuntimePref::OpenXrDirect => OpenVrRuntime::OpenComposite,
            VrRuntimePref::SteamVr => OpenVrRuntime::SteamVr,
        };
        catalog
            .iter()
            .position(|e| e.vrbus && e.openvr == Some(want))
            .or_else(|| catalog.iter().position(|e| e.vrbus))
    }

    pub fn display_pref(&self, name: &str) -> Option<&DisplayOutputPref> {
        self.displays.iter().find(|d| d.name == name)
    }

    pub fn set_display_pref(&mut self, pref: DisplayOutputPref) -> Result<(), &'static str> {
        if crate::gpu_protocol::displays::parse_connector_name(&pref.name).is_none() {
            return Err("invalid display connector name");
        }
        if pref.enabled && (pref.width == 0 || pref.height == 0 || pref.width > 16384 || pref.height > 16384) {
            return Err("invalid display mode dimensions");
        }
        if let Some(existing) = self.displays.iter_mut().find(|d| d.name == pref.name) {
            *existing = pref;
            return Ok(());
        }
        if self.displays.len() >= MAX_DISPLAY_PREFS {
            return Err("too many display preferences");
        }
        self.displays.push(pref);
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        self.vr.validate()?;
        self.audio.validate()?;
        if self.containers.len() > MAX_CONTAINER_PREFS {
            return Err("too many container preferences");
        }
        if self.intents.len() > MAX_INTENT_BINDINGS {
            return Err("too many intent bindings");
        }
        if self.boot_apps.len() > MAX_BOOT_APPS {
            return Err("too many boot-on-start apps");
        }
        let bitrate = match self.vr.stream.bitrate_mbps {
            Some(mbps) => format!("{mbps}"),
            None => String::from("auto"),
        };
        let mut body = format!(
            "vr.runtime={}\nvr.scale_pct={}\nvr.fps={}\nvr.bitrate_mbps={}\nvr.codec={}\nvr.predict_poses={}\nvr.floor_offset_mm={}\naudio.volume_pct={}\naudio.muted={}\naudio.output_sink={}\naudio.mic_enabled={}\naudio.mic_source={}\n",
            self.vr.runtime.as_str(),
            self.vr.stream.scale_pct,
            self.vr.stream.refresh_hz,
            bitrate,
            codec_as_str(self.vr.stream.preferred_codec),
            if self.vr.stream.predict_poses { "on" } else { "off" },
            self.vr.floor_offset_mm,
            self.audio.volume_pct,
            if self.audio.muted { "on" } else { "off" },
            self.audio.output_sink.as_str(),
            if self.audio.mic_enabled { "on" } else { "off" },
            self.audio.mic_source.as_str(),
        );
        let default_audio = AudioConfig::default_const();
        if self.audio.speakers_volume_pct != default_audio.speakers_volume_pct {
            body.push_str(&format!("audio.speakers_volume_pct={}\n", self.audio.speakers_volume_pct));
        }
        if self.audio.speakers_muted != default_audio.speakers_muted {
            body.push_str(&format!(
                "audio.speakers_muted={}\n",
                if self.audio.speakers_muted { "on" } else { "off" }
            ));
        }
        if self.audio.headset_volume_pct != default_audio.headset_volume_pct {
            body.push_str(&format!("audio.headset_volume_pct={}\n", self.audio.headset_volume_pct));
        }
        if self.audio.headset_muted != default_audio.headset_muted {
            body.push_str(&format!(
                "audio.headset_muted={}\n",
                if self.audio.headset_muted { "on" } else { "off" }
            ));
        }
        // A system from before the look rejects a file with a key that it does not know, so the
        // file names the look only after a change.
        let usual = DesktopLook::default();
        if self.look.appearance != usual.appearance {
            body.push_str(&format!("desktop.appearance={}\n", self.look.appearance.as_str()));
        }
        if self.look.accent != usual.accent {
            body.push_str(&format!("desktop.accent={}\n", self.look.accent.as_str()));
        }
        if let Some(items) = self.dock.encode() {
            body.push_str(&format!("dock.items={items}\n"));
        }
        if let Some(zone) = self.time.zone {
            body.push_str(&format!("time.zone={}\n", zone.name()));
        }
        if self.time.clock != ClockStyle::default() {
            body.push_str(&format!("time.clock={}\n", self.time.clock.as_str()));
        }
        if !self.time.network {
            body.push_str("time.network=off\n");
        }
        if !self.keyboard_layouts.is_empty() {
            let ids: Vec<_> = self.keyboard_layouts.iter().map(|layout| layout.id()).collect();
            body.push_str(&format!("keyboard.layouts={}\n", ids.join(",")));
        }
        match &self.keyboard_switch {
            KeyboardSwitch::Standard => {}
            KeyboardSwitch::Off => body.push_str("keyboard.switch=off\n"),
            KeyboardSwitch::Keys(binding) => {
                body.push_str(&format!("keyboard.switch={}\n", binding.encode_value()?));
            }
        }
        if let Some(minutes) = self.idle.display_minutes {
            body.push_str(&format!("idle.display_min={minutes}\n"));
        }
        if !self.idle.lock {
            body.push_str("idle.lock=off\n");
        }
        if self.gpu_mode != GpuModePreference::Auto {
            body.push_str(&format!("gpu.mode={}\n", self.gpu_mode.as_str()));
        }
        for (i, pref) in self.containers.iter().enumerate() {
            if !valid_container_key(&pref.key) {
                return Err("invalid container config key");
            }
            if self.containers[..i].iter().any(|prev| prev.key == pref.key) {
                return Err("duplicate container config key");
            }
            body.push_str(&format!(
                "container.{}={}\n",
                pref.key,
                pref.persistence.as_str()
            ));
        }
        for key in &self.muted {
            body.push_str(&format!("notices.{key}=off\n"));
        }
        for (i, binding) in self.intents.iter().enumerate() {
            if self.intents[..i]
                .iter()
                .any(|prev| prev.media == binding.media && prev.verb == binding.verb)
            {
                return Err("duplicate intent binding");
            }
            let encoded = binding.target.encode()?;
            body.push_str(&format!(
                "intent.{}.{}={}\n",
                binding.media.mime(),
                binding.verb.as_str(),
                encoded
            ));
        }
        for (i, app) in self.boot_apps.iter().enumerate() {
            if self.boot_apps[..i].iter().any(|prev| prev == app) {
                return Err("duplicate boot-on-start app");
            }
            match app {
                BootApp::Builtin(b) => {
                    body.push_str(&format!("boot_app.builtin.{}=on\n", b.id()));
                }
                BootApp::Container(key) => {
                    if !valid_container_key(key) {
                        return Err("invalid boot app container key");
                    }
                    body.push_str(&format!("boot_app.container.{key}=on\n"));
                }
                BootApp::App(id) => {
                    if !valid_id(id) {
                        return Err("invalid boot app id");
                    }
                    body.push_str(&format!("boot_app.app.{id}=on\n"));
                }
            }
        }
        for (i, disp) in self.displays.iter().enumerate() {
            if crate::gpu_protocol::displays::parse_connector_name(&disp.name).is_none() {
                return Err("invalid display connector name");
            }
            if self.displays[..i].iter().any(|prev| prev.name == disp.name) {
                return Err("duplicate display preference");
            }
            body.push_str(&format!(
                "display.{}={},{}x{}@{},{}\n",
                disp.name,
                if disp.enabled { "on" } else { "off" },
                disp.width,
                disp.height,
                disp.millihz,
                disp.layout.as_str(),
            ));
        }
        if self.hotkeys_custom {
            body.push_str("hotkeys.custom=on\n");
            if self.hotkeys.len() > MAX_HOTKEY_BINDINGS {
                return Err("too many hotkey bindings");
            }
            for (i, hk) in self.hotkeys.iter().enumerate() {
                if self.hotkeys[..i].iter().any(|prev| prev.id == hk.id) {
                    return Err("duplicate hotkey binding id");
                }
                let list = if hk.action == HotkeyAction::LockScreen { NEW_HOTKEY } else { "hotkey." };
                body.push_str(&format!("{list}{}={}\n", hk.id, hk.encode_value()?));
            }
        }
        encode_profiles(&self.profiles, &mut body)?;
        encode_apps(&self.apps, &mut body)?;
        for line in &self.unknown {
            body.push_str(line);
            body.push('\n');
        }
        let payload = body.as_bytes();
        if 12 + payload.len() > MAX_BYTES {
            return Err("the settings file is full");
        }
        let crc = crc32_ieee(payload);
        let mut out = Vec::with_capacity(12 + payload.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(payload);
        Ok(out)
    }

    /// Reads the file. An unknown key keeps its line in [`Self::unknown`]. A known key with a bad
    /// value is an error.
    pub fn decode(raw: &[u8]) -> Result<Self, &'static str> {
        if raw.len() < 12 || raw.len() > MAX_BYTES {
            return Err("system config size out of bounds");
        }
        if &raw[0..8] != MAGIC {
            return Err("system config magic mismatch");
        }
        let expected_crc = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let payload = &raw[12..];
        if crc32_ieee(payload) != expected_crc {
            return Err("system config CRC32 mismatch");
        }
        let text = core::str::from_utf8(payload).map_err(|_| "system config invalid UTF-8")?;
        let mut cfg = Self { dock: DockItems::earlier(), ..Self::default() };
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let (key, value) = line.split_once('=').ok_or("malformed system config line")?;
            match key {
                "vr.runtime" => {
                    cfg.vr.runtime = VrRuntimePref::parse(value).ok_or("invalid vr.runtime")?;
                }
                "vr.scale_pct" => {
                    cfg.vr.stream.scale_pct =
                        value.parse().map_err(|_| "invalid vr.scale_pct")?;
                }
                "vr.fps" => {
                    cfg.vr.stream.refresh_hz = value.parse().map_err(|_| "invalid vr.fps")?;
                }
                "vr.bitrate_mbps" => {
                    cfg.vr.stream.bitrate_mbps = if value == "auto" {
                        None
                    } else {
                        Some(value.parse().map_err(|_| "invalid vr.bitrate_mbps")?)
                    };
                }
                "vr.codec" => {
                    cfg.vr.stream.preferred_codec =
                        parse_codec(value).ok_or("invalid vr.codec")?;
                }
                "vr.predict_poses" => {
                    cfg.vr.stream.predict_poses = match value {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("invalid vr.predict_poses"),
                    };
                }
                "vr.floor_offset_mm" => {
                    cfg.vr.floor_offset_mm =
                        value.parse().map_err(|_| "invalid vr.floor_offset_mm")?;
                }
                "desktop.appearance" => {
                    cfg.look.appearance = Appearance::parse(value).ok_or("invalid desktop.appearance")?;
                }
                "desktop.accent" => {
                    cfg.look.accent = Accent::parse(value).ok_or("invalid desktop.accent")?;
                }
                "dock.items" => cfg.dock = DockItems::parse(value),
                // The list of zones changes with each release. A zone from another release must not
                // cost the other settings.
                "time.zone" => match Zone::find(value) {
                    Some(zone) => cfg.time.zone = Some(zone),
                    None => cfg.unknown.push(String::from(raw_line)),
                },
                "time.clock" => match ClockStyle::parse(value) {
                    Some(clock) => cfg.time.clock = clock,
                    None => cfg.unknown.push(String::from(raw_line)),
                },
                "time.network" => match value {
                    "on" | "off" => cfg.time.network = value == "on",
                    _ => cfg.unknown.push(String::from(raw_line)),
                },
                "keyboard.layouts" => match Layout::parse_list(value) {
                    Some(layouts) => cfg.keyboard_layouts = layouts,
                    None => cfg.unknown.push(String::from(raw_line)),
                },
                "keyboard.switch" if value == "off" => cfg.keyboard_switch = KeyboardSwitch::Off,
                "keyboard.switch" => match HotkeyBinding::decode_entry(KEYBOARD_SWITCH, value) {
                    Ok(binding) if binding.action == HotkeyAction::SwitchKeyboard => {
                        cfg.keyboard_switch = KeyboardSwitch::Keys(binding);
                    }
                    _ => cfg.unknown.push(String::from(raw_line)),
                },
                "idle.display_min" => match value.parse() {
                    Ok(minutes @ 1..) => cfg.idle.display_minutes = Some(minutes),
                    _ => cfg.unknown.push(String::from(raw_line)),
                },
                "idle.lock" => match value {
                    "on" | "off" => cfg.idle.lock = value == "on",
                    _ => cfg.unknown.push(String::from(raw_line)),
                },
                "gpu.mode" => match GpuModePreference::parse(value) {
                    Some(mode) => cfg.gpu_mode = mode,
                    None => cfg.unknown.push(String::from(raw_line)),
                },
                "audio.volume_pct" => {
                    cfg.audio.volume_pct =
                        value.parse().map_err(|_| "invalid audio.volume_pct")?;
                }
                "audio.muted" => {
                    cfg.audio.muted = match value {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("invalid audio.muted"),
                    };
                }
                "audio.output_sink" => {
                    cfg.audio.output_sink =
                        OutputSink::parse(value).ok_or("invalid audio.output_sink")?;
                }
                "audio.mic_enabled" => {
                    cfg.audio.mic_enabled = match value {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("invalid audio.mic_enabled"),
                    };
                }
                "audio.mic_source" => {
                    cfg.audio.mic_source =
                        MicSource::parse(value).ok_or("invalid audio.mic_source")?;
                }
                "audio.speakers_volume_pct" => {
                    cfg.audio.speakers_volume_pct =
                        value.parse().map_err(|_| "invalid audio.speakers_volume_pct")?;
                }
                "audio.speakers_muted" => {
                    cfg.audio.speakers_muted = match value {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("invalid audio.speakers_muted"),
                    };
                }
                "audio.headset_volume_pct" => {
                    cfg.audio.headset_volume_pct =
                        value.parse().map_err(|_| "invalid audio.headset_volume_pct")?;
                }
                "audio.headset_muted" => {
                    cfg.audio.headset_muted = match value {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("invalid audio.headset_muted"),
                    };
                }
                _ if key.starts_with("container.") => {
                    let ckey = &key["container.".len()..];
                    let mode =
                        LaunchPersistence::parse(value).ok_or("invalid container persistence")?;
                    if !valid_container_key(ckey) {
                        return Err("invalid container config key");
                    }
                    if cfg.containers.iter().any(|c| c.key == ckey) {
                        return Err("duplicate container config key");
                    }
                    if cfg.containers.len() >= MAX_CONTAINER_PREFS {
                        return Err("too many container preferences");
                    }
                    cfg.containers.push(ContainerPref {
                        key: String::from(ckey),
                        persistence: mode,
                    });
                }
                _ if key.starts_with("notices.") => {
                    let ckey = &key["notices.".len()..];
                    if value != "off" || cfg.set_muted(ckey, true).is_err() {
                        cfg.unknown.push(String::from(raw_line));
                    }
                }
                _ if key.starts_with("intent.") => {
                    let rest = &key["intent.".len()..];
                    let Some((media, verb)) = rest.rsplit_once('.').and_then(|(mime, verb)| {
                        Some((MediaType::parse_mime(mime)?, IntentVerb::parse(verb)?))
                    }) else {
                        cfg.unknown.push(String::from(raw_line));
                        continue;
                    };
                    let target = IntentTarget::parse(value)?;
                    if cfg
                        .intents
                        .iter()
                        .any(|b| b.media == media && b.verb == verb)
                    {
                        return Err("duplicate intent binding");
                    }
                    if cfg.intents.len() >= MAX_INTENT_BINDINGS {
                        return Err("too many intent bindings");
                    }
                    cfg.intents.push(IntentBinding {
                        media,
                        verb,
                        target,
                    });
                }
                _ if key.starts_with("boot_app.") => {
                    let rest = &key["boot_app.".len()..];
                    let builtin = rest.strip_prefix("builtin.").and_then(BuiltinBootApp::parse);
                    let app = if let Some(app) = builtin {
                        BootApp::Builtin(app)
                    } else if let Some(ckey) = rest.strip_prefix("container.") {
                        if !valid_container_key(ckey) {
                            return Err("invalid boot app container key");
                        }
                        BootApp::Container(String::from(ckey))
                    } else if let Some(aid) = rest.strip_prefix("app.") {
                        if !valid_id(aid) {
                            return Err("invalid boot app id");
                        }
                        BootApp::App(String::from(aid))
                    } else {
                        cfg.unknown.push(String::from(raw_line));
                        continue;
                    };
                    if value != "on" {
                        return Err("invalid boot_app value");
                    }
                    if cfg.boot_apps.iter().any(|existing| existing == &app) {
                        return Err("duplicate boot-on-start app");
                    }
                    if cfg.boot_apps.len() >= MAX_BOOT_APPS {
                        return Err("too many boot-on-start apps");
                    }
                    cfg.boot_apps.push(app);
                }
                _ if key.starts_with("display.") => {
                    let name = &key["display.".len()..];
                    if crate::gpu_protocol::displays::parse_connector_name(name).is_none() {
                        return Err("invalid display connector name");
                    }
                    let mut parts = value.split(',');
                    let enabled = match parts.next() {
                        Some("on") => true,
                        Some("off") => false,
                        _ => return Err("invalid display enabled flag"),
                    };
                    let mode_spec = parts.next().ok_or("missing display mode")?;
                    let (wh, mhz_str) = mode_spec.split_once('@').ok_or("invalid display mode")?;
                    let (w_str, h_str) = wh.split_once('x').ok_or("invalid display dims")?;
                    let width: u32 = w_str.parse().map_err(|_| "invalid display width")?;
                    let height: u32 = h_str.parse().map_err(|_| "invalid display height")?;
                    let millihz: u32 = mhz_str.parse().map_err(|_| "invalid display millihz")?;
                    let layout_str = parts.next().ok_or("missing display layout")?;
                    if parts.next().is_some() {
                        return Err("extra display config fields");
                    }
                    let layout = DisplayLayout::parse(layout_str).ok_or("invalid display layout")?;
                    cfg.set_display_pref(DisplayOutputPref {
                        name: String::from(name),
                        enabled,
                        width,
                        height,
                        millihz,
                        layout,
                    })?;
                }
                "hotkeys.custom" => {
                    cfg.hotkeys_custom = match value {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("invalid hotkeys.custom"),
                    };
                }
                _ if key.starts_with("hotkey.") || key.starts_with(NEW_HOTKEY) => {
                    let binding = match key.strip_prefix(NEW_HOTKEY) {
                        None => HotkeyBinding::decode_entry(&key["hotkey.".len()..], value)?,
                        Some(id) => match HotkeyBinding::decode_entry(id, value) {
                            Ok(binding) => binding,
                            Err(_) => {
                                cfg.unknown.push(String::from(raw_line));
                                continue;
                            }
                        },
                    };
                    if cfg.hotkeys.iter().any(|b| b.id == binding.id) {
                        return Err("duplicate hotkey binding id");
                    }
                    if cfg.hotkeys.len() >= MAX_HOTKEY_BINDINGS {
                        return Err("too many hotkey bindings");
                    }
                    cfg.hotkeys_custom = true;
                    cfg.hotkeys.push(binding);
                }
                _ if key.starts_with("profile.") => {
                    let field = &key["profile.".len()..];
                    if !decode_profile_field(&mut cfg.profiles, field, value)? {
                        cfg.unknown.push(String::from(raw_line));
                    }
                }
                _ if key.starts_with("app.") => {
                    if !decode_app_field(&mut cfg.apps, &key["app.".len()..], value)? {
                        cfg.unknown.push(String::from(raw_line));
                    }
                }
                _ => cfg.unknown.push(String::from(raw_line)),
            }
        }
        cfg.vr.validate()?;
        cfg.audio.validate()?;
        Ok(cfg)
    }
}
