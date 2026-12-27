//! Crash-safe persistent CranOS system configuration (`/esp/CRANCFG.DAT`).
//!
//! Stores per-container launch persistence defaults and CranVR runtime/stream/floor
//! preferences in a CRC32-protected, versioned format validated before application.
use crate::app_model::{
    AppRecord, ContainerProfile, decode_app_field, decode_profile_field, encode_apps,
    encode_profiles, valid_id,
};
use crate::audio::{AudioConfig, MicSource, OutputSink};
use crate::block_volume::crc32_ieee;
use crate::desktop_look::{Accent, Appearance, DesktopLook};
use crate::dock::DockItems;
use crate::gpu_startup_policy::GpuModePreference;
use crate::hotkeys::{
    HotkeyAction, HotkeyBinding, HotkeyChord, HotkeyModifiers, KEYBOARD_SWITCH, KeyboardSwitch,
    MAX_HOTKEY_BINDINGS, copy_binding_into, default_hotkeys_into, match_default_hotkey,
};
use crate::idle::IdleConfig;
use crate::intent::{IntentBinding, IntentTarget, IntentVerb, MAX_INTENT_BINDINGS, MediaType};
use crate::keyboard::{Layout, MAX_LAYOUTS};
use crate::linux_app::{Entry, OpenVrRuntime};
use crate::render::Backend;
use crate::time_zone::{ClockStyle, TimeConfig, Zone};
use crate::vr_bus::Codec;
use crate::vr_presentation::{
    BITRATE_PRESETS_MBPS, REFRESH_PRESETS, SCALE_PRESETS, StreamPreferences,
};
use crate::windows_container::{DEFAULT_PROCESSORS, MOST_PROCESSORS};
use alloc::{string::String, vec::Vec};

trait ConfigSink {
    fn push_byte(&mut self, b: u8);
    fn push_str(&mut self, s: &str);
    fn push_u32(&mut self, v: u32) {
        let mut buf = [0u8; 10];
        let mut n = v;
        let mut idx = buf.len();
        loop {
            idx -= 1;
            buf[idx] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        if let Ok(s) = core::str::from_utf8(&buf[idx..]) {
            self.push_str(s);
        }
    }
    fn push_i16(&mut self, v: i16) {
        if v < 0 {
            self.push_byte(b'-');
        }
        self.push_u32(v.unsigned_abs() as u32);
    }
    fn push_bool_on_off(&mut self, v: bool) {
        self.push_str(if v { "on" } else { "off" });
    }
}

impl ConfigSink for Vec<u8> {
    #[inline]
    fn push_byte(&mut self, b: u8) {
        self.push(b);
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        self.extend_from_slice(s.as_bytes());
    }
}

impl ConfigSink for String {
    #[inline]
    fn push_byte(&mut self, b: u8) {
        self.push(b as char);
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        String::push_str(self, s);
    }
}

fn push_kv_str<S: ConfigSink>(s: &mut S, k: &str, v: &str) {
    s.push_str(k);
    s.push_byte(b'=');
    s.push_str(v);
    s.push_byte(b'\n');
}

fn push_kv_u32<S: ConfigSink>(s: &mut S, k: &str, v: u32) {
    s.push_str(k);
    s.push_byte(b'=');
    s.push_u32(v);
    s.push_byte(b'\n');
}

fn push_kv_on_off<S: ConfigSink>(s: &mut S, k: &str, v: bool) {
    s.push_str(k);
    s.push_byte(b'=');
    s.push_bool_on_off(v);
    s.push_byte(b'\n');
}

fn assign_str_in_place(dst: &mut String, src: &str) {
    dst.clear();
    dst.push_str(src);
}

fn push_reused_string(vec: &mut Vec<String>, len: &mut usize, value: &str) {
    if *len < vec.len() {
        assign_str_in_place(&mut vec[*len], value);
    } else {
        vec.push(String::from(value));
    }
    *len += 1;
}

fn starts_with_notices_key(line: &str, key: &str) -> bool {
    line.trim_start()
        .strip_prefix("notices.")
        .and_then(|rest| rest.strip_prefix(key))
        .is_some_and(|rest| rest.starts_with('='))
}

fn compact_unknown_notices(unknown: &mut [String], n_unknown: &mut usize, key: &str) {
    let mut write_idx = 0usize;
    for read_idx in 0..*n_unknown {
        if !starts_with_notices_key(&unknown[read_idx], key) {
            if write_idx != read_idx {
                unknown.swap(write_idx, read_idx);
            }
            write_idx += 1;
        }
    }
    *n_unknown = write_idx;
}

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
        Err(err) => {
            let mut message = String::with_capacity(applied_msg.len() + 17 + err.len());
            message.push_str(applied_msg);
            message.push_str(" (session only: ");
            message.push_str(err);
            message.push(')');
            StreamSaveOutcome {
                message,
                persisted: false,
                warning: Some(String::from(err)),
            }
        }
    }
}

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
    /// Writes the canonical `"<kind>:<id>"` boot app token directly into `out` without allocating.
    pub fn write_encoded(&self, out: &mut impl core::fmt::Write) -> Result<(), &'static str> {
        match self {
            Self::Builtin(app) => {
                out.write_str("builtin:").map_err(|_| "format error")?;
                out.write_str(app.id()).map_err(|_| "format error")
            }
            Self::Container(key) => {
                if !valid_container_key(key) {
                    return Err("invalid boot app container key");
                }
                out.write_str("container:").map_err(|_| "format error")?;
                out.write_str(key).map_err(|_| "format error")
            }
            Self::App(id) => {
                if !valid_id(id) {
                    return Err("invalid boot app id");
                }
                out.write_str("app:").map_err(|_| "format error")?;
                out.write_str(id).map_err(|_| "format error")
            }
        }
    }

    pub fn encode(&self) -> Result<String, &'static str> {
        let cap = match self {
            Self::Builtin(app) => 8 + app.id().len(),
            Self::Container(key) => 10 + key.len(),
            Self::App(id) => 4 + id.len(),
        };
        let mut out = String::with_capacity(cap);
        self.write_encoded(&mut out)?;
        Ok(out)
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
    /// The processors of the Windows of all Windows programs. `None`: nobody chose a number.
    pub windows_processors: Option<u8>,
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

/// Writes the canonical container identity key for `entry` into `out` without allocating.
pub fn write_container_key(entry: &Entry, out: &mut impl core::fmt::Write) -> core::fmt::Result {
    out.write_str(entry.image())?;
    out.write_char('/')?;
    out.write_str(entry.program())?;
    match entry.render {
        Some(Backend::Venus) => out.write_str("+venus")?,
        Some(Backend::DirectGpu) => out.write_str("+direct")?,
        Some(Backend::Hardware) => out.write_str("+hardware")?,
        Some(Backend::Reference) => out.write_str("+reference")?,
        None => {}
    }
    if entry.vrbus {
        out.write_str("+vrbus")?;
    }
    match entry.openvr {
        Some(OpenVrRuntime::OpenComposite) => out.write_str("+opencomposite")?,
        Some(OpenVrRuntime::SteamVr) => out.write_str("+steamvr")?,
        None => {}
    }
    Ok(())
}

/// Returns `true` when `key` equals the canonical container identity key of `entry`, without allocating.
pub fn container_key_eq(entry: &Entry, key: &str) -> bool {
    let Some(rest) = key.strip_prefix(entry.image()) else {
        return false;
    };
    let Some(rest) = rest.strip_prefix('/') else {
        return false;
    };
    let Some(mut rest) = rest.strip_prefix(entry.program()) else {
        return false;
    };
    let render_suffix = match entry.render {
        Some(Backend::Venus) => "+venus",
        Some(Backend::DirectGpu) => "+direct",
        Some(Backend::Hardware) => "+hardware",
        Some(Backend::Reference) => "+reference",
        None => "",
    };
    let Some(after_render) = rest.strip_prefix(render_suffix) else {
        return false;
    };
    rest = after_render;
    if entry.vrbus {
        let Some(after_vrbus) = rest.strip_prefix("+vrbus") else {
            return false;
        };
        rest = after_vrbus;
    }
    let openvr_suffix = match entry.openvr {
        Some(OpenVrRuntime::OpenComposite) => "+opencomposite",
        Some(OpenVrRuntime::SteamVr) => "+steamvr",
        None => "",
    };
    rest == openvr_suffix
}

/// Canonical container identity key matching `linux_app::Entry` uniqueness semantics.
pub fn container_key(entry: &Entry) -> String {
    let extra = entry.render.map_or(0, |_| 10)
        + if entry.vrbus { 6 } else { 0 }
        + entry.openvr.map_or(0, |_| 14);
    let mut key = String::with_capacity(entry.image().len() + 1 + entry.program().len() + extra);
    let _ = write_container_key(entry, &mut key);
    key
}

pub fn valid_container_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= MAX_KEY_BYTES
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'+' | b'-' | b'_' | b'.'))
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
        self.containers
            .iter()
            .find(|c| container_key_eq(entry, &c.key))
            .is_some_and(|c| c.persistence == LaunchPersistence::Temporary)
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
        self.unknown
            .retain(|line| !starts_with_notices_key(line, key));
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
        self.boot_apps.iter().any(
            |existing| matches!(existing, BootApp::Container(key) if container_key_eq(entry, key)),
        )
    }

    /// The shortcuts in the order of their rank. The first one with the pressed keys runs, so the
    /// switch of the keyboard layout never takes the keys of another shortcut.
    /// Populates `out` with the effective global hotkey list in place, reusing `out` and entry
    /// `String` capacities (`0` steady-state heap allocations for non-`LaunchApp` entries).
    pub fn effective_hotkeys_into(&self, out: &mut Vec<HotkeyBinding>) {
        let base_len = if self.hotkeys_custom {
            for (idx, src) in self.hotkeys.iter().enumerate() {
                if let Some(slot) = out.get_mut(idx) {
                    copy_binding_into(src, slot);
                } else {
                    out.push(src.clone());
                }
            }
            self.hotkeys.len()
        } else {
            default_hotkeys_into(out);
            out.len()
        };
        if matches!(self.keyboard_switch, KeyboardSwitch::Off) {
            out.truncate(base_len);
            return;
        }
        if let Some(slot) = out.get_mut(base_len) {
            self.keyboard_switch.binding_into(slot);
        } else {
            let mut slot = HotkeyBinding {
                id: String::new(),
                chord: HotkeyChord {
                    mods: HotkeyModifiers::none(),
                    key: String::new(),
                },
                action: HotkeyAction::SwitchKeyboard,
                intercept_in_guest: true,
            };
            if self.keyboard_switch.binding_into(&mut slot) {
                out.push(slot);
            }
        }
        out.truncate(base_len + 1);
    }

    /// Matches `(mods, key)` against the effective hotkey table (custom or default + keyboard
    /// switch) with zero heap allocations for built-in actions.
    pub fn match_hotkey(&self, mods: HotkeyModifiers, key: &str) -> Option<(HotkeyAction, bool)> {
        if self.hotkeys_custom {
            for binding in &self.hotkeys {
                if binding.chord.matches(mods, key) {
                    return Some((binding.action.clone(), binding.intercept_in_guest));
                }
            }
        } else if let Some(hit) = match_default_hotkey(mods, key) {
            return Some(hit);
        }
        if self.keyboard_switch.matches(mods, key) {
            let intercept = match &self.keyboard_switch {
                KeyboardSwitch::Standard => true,
                KeyboardSwitch::Off => false,
                KeyboardSwitch::Keys(b) => b.intercept_in_guest,
            };
            return Some((HotkeyAction::SwitchKeyboard, intercept));
        }
        None
    }

    pub fn effective_hotkeys(&self) -> Vec<HotkeyBinding> {
        let cap = if self.hotkeys_custom {
            self.hotkeys.len() + 1
        } else {
            6
        };
        let mut all = Vec::with_capacity(cap);
        self.effective_hotkeys_into(&mut all);
        all
    }

    pub fn set_hotkey(&mut self, binding: HotkeyBinding) -> Result<(), &'static str> {
        let _ = binding.encode_value()?;
        match (
            binding.id == KEYBOARD_SWITCH,
            binding.action == HotkeyAction::SwitchKeyboard,
        ) {
            (true, true) => {
                self.set_keyboard_switch(KeyboardSwitch::Keys(binding));
                return Ok(());
            }
            (false, false) => {}
            _ => return Err("the shortcut keyboard only changes the layout"),
        }
        if !self.hotkeys_custom {
            default_hotkeys_into(&mut self.hotkeys);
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
            default_hotkeys_into(&mut self.hotkeys);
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
        self.unknown
            .retain(|line| !line.trim_start().starts_with("keyboard.switch="));
    }

    pub fn set_keyboard_layouts(&mut self, layouts: Vec<Layout>) {
        self.keyboard_layouts = layouts;
        self.unknown
            .retain(|line| !line.trim_start().starts_with("keyboard.layouts="));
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

    fn forget_unknown_fields(&mut self, table: &str, id: &str) {
        self.unknown.retain(|line| {
            let key = line.split('=').next().unwrap_or_default().trim();
            let record = key
                .strip_prefix(table)
                .and_then(|rest| rest.rsplit_once('.'));
            record.is_none_or(|(owner, _)| owner != id)
        });
    }

    /// Sets the time zone. Without a zone the system looks for one on the disks.
    pub fn set_zone(&mut self, zone: Option<Zone>) {
        self.time.zone = zone;
        self.unknown
            .retain(|line| !line.trim_start().starts_with("time.zone="));
    }

    pub fn set_clock(&mut self, clock: ClockStyle) {
        self.time.clock = clock;
        self.unknown
            .retain(|line| !line.trim_start().starts_with("time.clock="));
    }

    pub fn set_network_time(&mut self, on: bool) {
        self.time.network = on;
        self.unknown
            .retain(|line| !line.trim_start().starts_with("time.network="));
    }

    pub fn set_idle(&mut self, idle: IdleConfig) {
        self.idle = idle;
        self.unknown
            .retain(|line| !line.trim_start().starts_with("idle."));
    }

    pub fn set_gpu_mode(&mut self, mode: GpuModePreference) {
        self.gpu_mode = mode;
        self.unknown
            .retain(|line| !line.trim_start().starts_with("gpu.mode="));
    }

    /// `None` goes back to the default.
    pub fn set_windows_processors(&mut self, count: Option<u8>) -> Result<(), &'static str> {
        if count.is_some_and(|count| !(1..=MOST_PROCESSORS).contains(&count.into())) {
            return Err("unsupported windows_processors");
        }
        self.windows_processors = count;
        self.unknown
            .retain(|line| !line.trim_start().starts_with("windows.processors="));
        Ok(())
    }

    pub fn windows_processors(&self) -> usize {
        self.windows_processors
            .map_or(DEFAULT_PROCESSORS, usize::from)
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
        let (from, to) = (
            BootApp::Container(String::from(old)),
            BootApp::Container(String::from(new)),
        );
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
        if pref.enabled
            && (pref.width == 0 || pref.height == 0 || pref.width > 16384 || pref.height > 16384)
        {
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

    fn write_preamble_and_settings<S: ConfigSink>(&self, w: &mut S) -> Result<(), &'static str> {
        push_kv_str(w, "vr.runtime", self.vr.runtime.as_str());
        push_kv_u32(w, "vr.scale_pct", u32::from(self.vr.stream.scale_pct));
        push_kv_u32(w, "vr.fps", self.vr.stream.refresh_hz);
        w.push_str("vr.bitrate_mbps=");
        match self.vr.stream.bitrate_mbps {
            Some(mbps) => w.push_u32(mbps),
            None => w.push_str("auto"),
        }
        w.push_byte(b'\n');
        push_kv_str(w, "vr.codec", codec_as_str(self.vr.stream.preferred_codec));
        push_kv_on_off(w, "vr.predict_poses", self.vr.stream.predict_poses);
        w.push_str("vr.floor_offset_mm=");
        w.push_i16(self.vr.floor_offset_mm);
        w.push_byte(b'\n');
        push_kv_u32(w, "audio.volume_pct", u32::from(self.audio.volume_pct));
        push_kv_on_off(w, "audio.muted", self.audio.muted);
        push_kv_str(w, "audio.output_sink", self.audio.output_sink.as_str());
        push_kv_on_off(w, "audio.mic_enabled", self.audio.mic_enabled);
        push_kv_str(w, "audio.mic_source", self.audio.mic_source.as_str());

        let default_audio = AudioConfig::default_const();
        if self.audio.speakers_volume_pct != default_audio.speakers_volume_pct {
            push_kv_u32(
                w,
                "audio.speakers_volume_pct",
                u32::from(self.audio.speakers_volume_pct),
            );
        }
        if self.audio.speakers_muted != default_audio.speakers_muted {
            push_kv_on_off(w, "audio.speakers_muted", self.audio.speakers_muted);
        }
        if self.audio.headset_volume_pct != default_audio.headset_volume_pct {
            push_kv_u32(
                w,
                "audio.headset_volume_pct",
                u32::from(self.audio.headset_volume_pct),
            );
        }
        if self.audio.headset_muted != default_audio.headset_muted {
            push_kv_on_off(w, "audio.headset_muted", self.audio.headset_muted);
        }
        // A system from before the look rejects a file with a key that it does not know, so the
        // file names the look only after a change.
        let usual = DesktopLook::default();
        if self.look.appearance != usual.appearance {
            push_kv_str(w, "desktop.appearance", self.look.appearance.as_str());
        }
        if self.look.accent != usual.accent {
            push_kv_str(w, "desktop.accent", self.look.accent.as_str());
        }
        if self.dock != DockItems::earlier() {
            w.push_str("dock.items=");
            let mut first = true;
            self.dock.visit_items(|item| {
                if !first {
                    w.push_byte(b',');
                }
                first = false;
                w.push_str(item);
            });
            w.push_byte(b'\n');
        }
        if let Some(zone) = self.time.zone {
            push_kv_str(w, "time.zone", zone.name());
        }
        if self.time.clock != ClockStyle::default() {
            push_kv_str(w, "time.clock", self.time.clock.as_str());
        }
        if !self.time.network {
            w.push_str("time.network=off\n");
        }
        if !self.keyboard_layouts.is_empty() {
            w.push_str("keyboard.layouts=");
            for (idx, layout) in self.keyboard_layouts.iter().enumerate() {
                if idx > 0 {
                    w.push_byte(b',');
                }
                w.push_str(layout.id());
            }
            w.push_byte(b'\n');
        }
        match &self.keyboard_switch {
            KeyboardSwitch::Standard => {}
            KeyboardSwitch::Off => w.push_str("keyboard.switch=off\n"),
            KeyboardSwitch::Keys(binding) => {
                w.push_str("keyboard.switch=");
                binding.write_encoded_value_with(|part| w.push_str(part))?;
                w.push_byte(b'\n');
            }
        }
        if let Some(minutes) = self.idle.display_minutes {
            push_kv_u32(w, "idle.display_min", u32::from(minutes));
        }
        if !self.idle.lock {
            w.push_str("idle.lock=off\n");
        }
        if self.gpu_mode != GpuModePreference::Auto {
            push_kv_str(w, "gpu.mode", self.gpu_mode.as_str());
        }
        if let Some(count) = self.windows_processors {
            push_kv_u32(w, "windows.processors", u32::from(count));
        }
        for (i, pref) in self.containers.iter().enumerate() {
            if !valid_container_key(&pref.key) {
                return Err("invalid container config key");
            }
            if self.containers[..i].iter().any(|prev| prev.key == pref.key) {
                return Err("duplicate container config key");
            }
            w.push_str("container.");
            w.push_str(&pref.key);
            w.push_byte(b'=');
            w.push_str(pref.persistence.as_str());
            w.push_byte(b'\n');
        }
        for key in &self.muted {
            w.push_str("notices.");
            w.push_str(key);
            w.push_str("=off\n");
        }
        for (i, binding) in self.intents.iter().enumerate() {
            if self.intents[..i]
                .iter()
                .any(|prev| prev.media == binding.media && prev.verb == binding.verb)
            {
                return Err("duplicate intent binding");
            }
            w.push_str("intent.");
            w.push_str(binding.media.mime());
            w.push_byte(b'.');
            w.push_str(binding.verb.as_str());
            w.push_byte(b'=');
            match &binding.target {
                IntentTarget::Native(h) => {
                    w.push_str("native:");
                    w.push_str(h.id());
                }
                IntentTarget::Container { key } => {
                    if !valid_container_key(key) {
                        return Err("invalid intent container key");
                    }
                    w.push_str("container:");
                    w.push_str(key);
                }
            }
            w.push_byte(b'\n');
        }
        for (i, app) in self.boot_apps.iter().enumerate() {
            if self.boot_apps[..i].iter().any(|prev| prev == app) {
                return Err("duplicate boot-on-start app");
            }
            match app {
                BootApp::Builtin(b) => {
                    w.push_str("boot_app.builtin.");
                    w.push_str(b.id());
                    w.push_str("=on\n");
                }
                BootApp::Container(key) => {
                    if !valid_container_key(key) {
                        return Err("invalid boot app container key");
                    }
                    w.push_str("boot_app.container.");
                    w.push_str(key);
                    w.push_str("=on\n");
                }
                BootApp::App(id) => {
                    if !valid_id(id) {
                        return Err("invalid boot app id");
                    }
                    w.push_str("boot_app.app.");
                    w.push_str(id);
                    w.push_str("=on\n");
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
            w.push_str("display.");
            w.push_str(&disp.name);
            w.push_byte(b'=');
            w.push_bool_on_off(disp.enabled);
            w.push_byte(b',');
            w.push_u32(disp.width);
            w.push_byte(b'x');
            w.push_u32(disp.height);
            w.push_byte(b'@');
            w.push_u32(disp.millihz);
            w.push_byte(b',');
            w.push_str(disp.layout.as_str());
            w.push_byte(b'\n');
        }
        if self.hotkeys_custom {
            w.push_str("hotkeys.custom=on\n");
            if self.hotkeys.len() > MAX_HOTKEY_BINDINGS {
                return Err("too many hotkey bindings");
            }
            for (i, hk) in self.hotkeys.iter().enumerate() {
                if self.hotkeys[..i].iter().any(|prev| prev.id == hk.id) {
                    return Err("duplicate hotkey binding id");
                }
                let list = if hk.action == HotkeyAction::LockScreen {
                    NEW_HOTKEY
                } else {
                    "hotkey."
                };
                w.push_str(list);
                w.push_str(&hk.id);
                w.push_byte(b'=');
                hk.write_encoded_value_with(|part| w.push_str(part))?;
                w.push_byte(b'\n');
            }
        }
        Ok(())
    }

    fn write_unknown_lines<S: ConfigSink>(&self, w: &mut S) {
        for line in &self.unknown {
            w.push_str(line);
            w.push_byte(b'\n');
        }
    }

    fn validate_for_encode(&self) -> Result<(), &'static str> {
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
        Ok(())
    }

    fn finish_encoded_vec(out: &mut Vec<u8>) -> Result<(), &'static str> {
        if out.len() > MAX_BYTES {
            out.clear();
            return Err("the settings file is full");
        }
        let crc = crc32_ieee(&out[12..]);
        out[8..12].copy_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Encodes the UTF-8 configuration body (without header/CRC32) into `out`.
    pub fn encode_body_into(&self, out: &mut String) -> Result<(), &'static str> {
        self.validate_for_encode()?;
        out.clear();
        self.write_preamble_and_settings(out)?;
        encode_profiles(&self.profiles, out)?;
        encode_apps(&self.apps, out)?;
        self.write_unknown_lines(out);
        if 12 + out.len() > MAX_BYTES {
            return Err("the settings file is full");
        }
        Ok(())
    }

    /// Encodes the complete `CRNCFG01` file into `out`, reusing both `scratch_body` and `out`
    /// capacities across calls.
    pub fn encode_with_scratch_into(
        &self,
        scratch_body: &mut String,
        out: &mut Vec<u8>,
    ) -> Result<(), &'static str> {
        self.encode_body_into(scratch_body)?;
        let payload = scratch_body.as_bytes();
        let total = 12 + payload.len();
        out.clear();
        out.reserve(total);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&crc32_ieee(payload).to_le_bytes());
        out.extend_from_slice(payload);
        Ok(())
    }

    /// Encodes the complete `CRNCFG01` file directly into `out` without temporary per-line
    /// `String` allocations.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        self.validate_for_encode()?;
        out.clear();
        if out.capacity() < 512 {
            out.reserve(512);
        }
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&[0u8; 4]);
        if let Err(err) = self.write_preamble_and_settings(out) {
            out.clear();
            return Err(err);
        }
        if !self.profiles.is_empty() || !self.apps.is_empty() {
            let mut tail = String::with_capacity(self.profiles.len() * 192 + self.apps.len() * 160);
            if let Err(err) = encode_profiles(&self.profiles, &mut tail)
                .and_then(|()| encode_apps(&self.apps, &mut tail))
            {
                out.clear();
                return Err(err);
            }
            out.extend_from_slice(tail.as_bytes());
        }
        self.write_unknown_lines(out);
        Self::finish_encoded_vec(out)
    }

    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Validates `CRNCFG01` size, magic, CRC32, and UTF-8, returning the borrowed payload slice
    /// without heap allocations.
    pub fn verify_and_payload(raw: &[u8]) -> Result<&str, &'static str> {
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
        core::str::from_utf8(payload).map_err(|_| "system config invalid UTF-8")
    }

    /// Authenticates `raw` and returns the borrowed value for `target_key` (last matching key wins)
    /// without constructing a [`SystemConfig`] or allocating on the heap.
    pub fn lookup_encoded_value<'a>(
        raw: &'a [u8],
        target_key: &str,
    ) -> Result<Option<&'a str>, &'static str> {
        let text = Self::verify_and_payload(raw)?;
        let mut found = None;
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let (key, value) = line.split_once('=').ok_or("malformed system config line")?;
            if key == target_key {
                found = Some(value);
            }
        }
        Ok(found)
    }

    fn reset_for_decode(&mut self) {
        self.vr = VrConfig::default();
        self.audio = AudioConfig::default();
        self.look = DesktopLook::default();
        self.dock = DockItems::earlier();
        self.time = TimeConfig::default();
        self.keyboard_layouts.clear();
        self.keyboard_switch = KeyboardSwitch::Standard;
        self.idle = IdleConfig::default();
        self.gpu_mode = GpuModePreference::Auto;
        self.windows_processors = None;
        self.containers.clear();
        self.muted.clear();
        self.intents.clear();
        self.boot_apps.clear();
        self.displays.clear();
        self.hotkeys.clear();
        self.hotkeys_custom = false;
        self.profiles.clear();
        self.apps.clear();
        self.unknown.clear();
    }

    /// Reads the file directly into `self`, reusing `Vec` and inner `String` capacities across
    /// repeated reloads. On CRC32/header failure `self` is unchanged; on parse error `self` is
    /// reset cleanly to defaults without partial settings.
    pub fn decode_into(&mut self, raw: &[u8]) -> Result<(), &'static str> {
        let text = Self::verify_and_payload(raw)?;
        if let Err(err) = self.decode_payload_into(text) {
            self.reset_for_decode();
            self.dock = DockItems::first();
            return Err(err);
        }
        Ok(())
    }

    fn decode_payload_into(&mut self, text: &str) -> Result<(), &'static str> {
        self.vr = VrConfig::default();
        self.audio = AudioConfig::default();
        self.look = DesktopLook::default();
        self.dock = DockItems::earlier();
        self.time = TimeConfig::default();
        self.keyboard_layouts.clear();
        self.keyboard_switch = KeyboardSwitch::Standard;
        self.idle = IdleConfig::default();
        self.gpu_mode = GpuModePreference::Auto;
        self.windows_processors = None;
        self.hotkeys_custom = false;
        self.profiles.clear();
        self.apps.clear();

        let mut n_containers = 0usize;
        let mut n_muted = 0usize;
        let mut n_intents = 0usize;
        let mut n_boot_apps = 0usize;
        let mut n_displays = 0usize;
        let mut n_hotkeys = 0usize;
        let mut n_unknown = 0usize;

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let (key, value) = line.split_once('=').ok_or("malformed system config line")?;
            match key {
                "vr.runtime" => {
                    self.vr.runtime = VrRuntimePref::parse(value).ok_or("invalid vr.runtime")?;
                }
                "vr.scale_pct" => {
                    self.vr.stream.scale_pct = value.parse().map_err(|_| "invalid vr.scale_pct")?;
                }
                "vr.fps" => {
                    self.vr.stream.refresh_hz = value.parse().map_err(|_| "invalid vr.fps")?;
                }
                "vr.bitrate_mbps" => {
                    self.vr.stream.bitrate_mbps = if value == "auto" {
                        None
                    } else {
                        Some(value.parse().map_err(|_| "invalid vr.bitrate_mbps")?)
                    };
                }
                "vr.codec" => {
                    self.vr.stream.preferred_codec =
                        parse_codec(value).ok_or("invalid vr.codec")?;
                }
                "vr.predict_poses" => {
                    self.vr.stream.predict_poses = match value {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("invalid vr.predict_poses"),
                    };
                }
                "vr.floor_offset_mm" => {
                    self.vr.floor_offset_mm =
                        value.parse().map_err(|_| "invalid vr.floor_offset_mm")?;
                }
                "desktop.appearance" => {
                    self.look.appearance =
                        Appearance::parse(value).ok_or("invalid desktop.appearance")?;
                }
                "desktop.accent" => {
                    self.look.accent = Accent::parse(value).ok_or("invalid desktop.accent")?;
                }
                "dock.items" => self.dock = DockItems::parse(value),
                // The list of zones changes with each release. A zone from another release must not
                // cost the other settings.
                "time.zone" => match Zone::find(value) {
                    Some(zone) => self.time.zone = Some(zone),
                    None => push_reused_string(&mut self.unknown, &mut n_unknown, raw_line),
                },
                "time.clock" => match ClockStyle::parse(value) {
                    Some(clock) => self.time.clock = clock,
                    None => push_reused_string(&mut self.unknown, &mut n_unknown, raw_line),
                },
                "time.network" => match value {
                    "on" | "off" => self.time.network = value == "on",
                    _ => push_reused_string(&mut self.unknown, &mut n_unknown, raw_line),
                },
                "keyboard.layouts" => {
                    let mut parsed = [Layout::us(); MAX_LAYOUTS];
                    let mut count = 0usize;
                    let mut ok = !value.is_empty();
                    for token in value.split(',') {
                        if count >= MAX_LAYOUTS {
                            ok = false;
                            break;
                        }
                        let Some(layout) = Layout::find(token.trim()) else {
                            ok = false;
                            break;
                        };
                        if parsed[..count].contains(&layout) {
                            ok = false;
                            break;
                        }
                        parsed[count] = layout;
                        count += 1;
                    }
                    if ok && count > 0 {
                        self.keyboard_layouts.clear();
                        self.keyboard_layouts.extend_from_slice(&parsed[..count]);
                    } else {
                        push_reused_string(&mut self.unknown, &mut n_unknown, raw_line);
                    }
                }
                "keyboard.switch" if value == "off" => self.keyboard_switch = KeyboardSwitch::Off,
                "keyboard.switch" => match HotkeyBinding::decode_entry(KEYBOARD_SWITCH, value) {
                    Ok(binding) if binding.action == HotkeyAction::SwitchKeyboard => {
                        self.keyboard_switch = KeyboardSwitch::Keys(binding);
                    }
                    _ => push_reused_string(&mut self.unknown, &mut n_unknown, raw_line),
                },
                "idle.display_min" => match value.parse() {
                    Ok(minutes @ 1..) => self.idle.display_minutes = Some(minutes),
                    _ => push_reused_string(&mut self.unknown, &mut n_unknown, raw_line),
                },
                "idle.lock" => match value {
                    "on" | "off" => self.idle.lock = value == "on",
                    _ => push_reused_string(&mut self.unknown, &mut n_unknown, raw_line),
                },
                "gpu.mode" => match GpuModePreference::parse(value) {
                    Some(mode) => self.gpu_mode = mode,
                    None => push_reused_string(&mut self.unknown, &mut n_unknown, raw_line),
                },
                "windows.processors" => match value.parse() {
                    Ok(count) if (1..=MOST_PROCESSORS).contains(&usize::from(count)) => {
                        self.windows_processors = Some(count);
                    }
                    _ => push_reused_string(&mut self.unknown, &mut n_unknown, raw_line),
                },
                "audio.volume_pct" => {
                    self.audio.volume_pct =
                        value.parse().map_err(|_| "invalid audio.volume_pct")?;
                }
                "audio.muted" => {
                    self.audio.muted = match value {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("invalid audio.muted"),
                    };
                }
                "audio.output_sink" => {
                    self.audio.output_sink =
                        OutputSink::parse(value).ok_or("invalid audio.output_sink")?;
                }
                "audio.mic_enabled" => {
                    self.audio.mic_enabled = match value {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("invalid audio.mic_enabled"),
                    };
                }
                "audio.mic_source" => {
                    self.audio.mic_source =
                        MicSource::parse(value).ok_or("invalid audio.mic_source")?;
                }
                "audio.speakers_volume_pct" => {
                    self.audio.speakers_volume_pct = value
                        .parse()
                        .map_err(|_| "invalid audio.speakers_volume_pct")?;
                }
                "audio.speakers_muted" => {
                    self.audio.speakers_muted = match value {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("invalid audio.speakers_muted"),
                    };
                }
                "audio.headset_volume_pct" => {
                    self.audio.headset_volume_pct = value
                        .parse()
                        .map_err(|_| "invalid audio.headset_volume_pct")?;
                }
                "audio.headset_muted" => {
                    self.audio.headset_muted = match value {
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
                    if self.containers[..n_containers]
                        .iter()
                        .any(|c| c.key == ckey)
                    {
                        return Err("duplicate container config key");
                    }
                    if n_containers >= MAX_CONTAINER_PREFS {
                        return Err("too many container preferences");
                    }
                    if n_containers < self.containers.len() {
                        let slot = &mut self.containers[n_containers];
                        assign_str_in_place(&mut slot.key, ckey);
                        slot.persistence = mode;
                    } else {
                        self.containers.push(ContainerPref {
                            key: String::from(ckey),
                            persistence: mode,
                        });
                    }
                    n_containers += 1;
                }
                _ if key.starts_with("notices.") => {
                    let ckey = &key["notices.".len()..];
                    if value == "off" && valid_container_key(ckey) {
                        compact_unknown_notices(&mut self.unknown, &mut n_unknown, ckey);
                        if !self.muted[..n_muted].iter().any(|k| k == ckey) {
                            if n_muted < MAX_CONTAINER_PREFS {
                                push_reused_string(&mut self.muted, &mut n_muted, ckey);
                            } else {
                                push_reused_string(&mut self.unknown, &mut n_unknown, raw_line);
                            }
                        }
                    } else {
                        push_reused_string(&mut self.unknown, &mut n_unknown, raw_line);
                    }
                }
                _ if key.starts_with("intent.") => {
                    let rest = &key["intent.".len()..];
                    let Some((media, verb)) = rest.rsplit_once('.').and_then(|(mime, verb)| {
                        Some((MediaType::parse_mime(mime)?, IntentVerb::parse(verb)?))
                    }) else {
                        push_reused_string(&mut self.unknown, &mut n_unknown, raw_line);
                        continue;
                    };
                    if self.intents[..n_intents]
                        .iter()
                        .any(|b| b.media == media && b.verb == verb)
                    {
                        return Err("duplicate intent binding");
                    }
                    let mut check_only = false;
                    if n_intents >= MAX_INTENT_BINDINGS {
                        let _ = IntentTarget::parse(value)?;
                        return Err("too many intent bindings");
                    }
                    if let Some(id) = value.strip_prefix("native:") {
                        let h = crate::intent::NativeHandler::parse(id)
                            .ok_or("unknown native intent handler")?;
                        if n_intents < self.intents.len() {
                            let slot = &mut self.intents[n_intents];
                            slot.media = media;
                            slot.verb = verb;
                            slot.target = IntentTarget::Native(h);
                        } else {
                            self.intents.push(IntentBinding {
                                media,
                                verb,
                                target: IntentTarget::Native(h),
                            });
                        }
                        check_only = true;
                    } else if let Some(ckey) = value.strip_prefix("container:") {
                        if !valid_container_key(ckey) {
                            return Err("invalid intent container key");
                        }
                        if n_intents < self.intents.len() {
                            let slot = &mut self.intents[n_intents];
                            slot.media = media;
                            slot.verb = verb;
                            match &mut slot.target {
                                IntentTarget::Container { key: dst } => {
                                    assign_str_in_place(dst, ckey);
                                }
                                target => {
                                    *target = IntentTarget::Container {
                                        key: String::from(ckey),
                                    };
                                }
                            }
                        } else {
                            self.intents.push(IntentBinding {
                                media,
                                verb,
                                target: IntentTarget::Container {
                                    key: String::from(ckey),
                                },
                            });
                        }
                        check_only = true;
                    }
                    if !check_only {
                        return Err("invalid intent target");
                    }
                    n_intents += 1;
                }
                _ if key.starts_with("boot_app.") => {
                    let rest = &key["boot_app.".len()..];
                    enum BootKind<'a> {
                        Builtin(BuiltinBootApp),
                        Container(&'a str),
                        App(&'a str),
                    }
                    let parsed = if let Some(app) = rest
                        .strip_prefix("builtin.")
                        .and_then(BuiltinBootApp::parse)
                    {
                        BootKind::Builtin(app)
                    } else if let Some(ckey) = rest.strip_prefix("container.") {
                        if !valid_container_key(ckey) {
                            return Err("invalid boot app container key");
                        }
                        BootKind::Container(ckey)
                    } else if let Some(aid) = rest.strip_prefix("app.") {
                        if !valid_id(aid) {
                            return Err("invalid boot app id");
                        }
                        BootKind::App(aid)
                    } else {
                        push_reused_string(&mut self.unknown, &mut n_unknown, raw_line);
                        continue;
                    };
                    if value != "on" {
                        return Err("invalid boot_app value");
                    }
                    let dup = self.boot_apps[..n_boot_apps].iter().any(|existing| {
                        match (existing, &parsed) {
                            (BootApp::Builtin(a), BootKind::Builtin(b)) => a == b,
                            (BootApp::Container(a), BootKind::Container(b)) => a == b,
                            (BootApp::App(a), BootKind::App(b)) => a == b,
                            _ => false,
                        }
                    });
                    if dup {
                        return Err("duplicate boot-on-start app");
                    }
                    if n_boot_apps >= MAX_BOOT_APPS {
                        return Err("too many boot-on-start apps");
                    }
                    if n_boot_apps < self.boot_apps.len() {
                        match (&mut self.boot_apps[n_boot_apps], parsed) {
                            (BootApp::Container(dst), BootKind::Container(src))
                            | (BootApp::App(dst), BootKind::App(src)) => {
                                assign_str_in_place(dst, src);
                            }
                            (slot, BootKind::Builtin(b)) => *slot = BootApp::Builtin(b),
                            (slot, BootKind::Container(c)) => {
                                *slot = BootApp::Container(String::from(c));
                            }
                            (slot, BootKind::App(a)) => *slot = BootApp::App(String::from(a)),
                        }
                    } else {
                        self.boot_apps.push(match parsed {
                            BootKind::Builtin(b) => BootApp::Builtin(b),
                            BootKind::Container(c) => BootApp::Container(String::from(c)),
                            BootKind::App(a) => BootApp::App(String::from(a)),
                        });
                    }
                    n_boot_apps += 1;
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
                    let layout =
                        DisplayLayout::parse(layout_str).ok_or("invalid display layout")?;
                    if enabled && (width == 0 || height == 0 || width > 16384 || height > 16384) {
                        return Err("invalid display mode dimensions");
                    }
                    if let Some(existing) = self.displays[..n_displays]
                        .iter_mut()
                        .find(|d| d.name == name)
                    {
                        existing.enabled = enabled;
                        existing.width = width;
                        existing.height = height;
                        existing.millihz = millihz;
                        existing.layout = layout;
                    } else {
                        if n_displays >= MAX_DISPLAY_PREFS {
                            return Err("too many display preferences");
                        }
                        if n_displays < self.displays.len() {
                            let slot = &mut self.displays[n_displays];
                            assign_str_in_place(&mut slot.name, name);
                            slot.enabled = enabled;
                            slot.width = width;
                            slot.height = height;
                            slot.millihz = millihz;
                            slot.layout = layout;
                        } else {
                            self.displays.push(DisplayOutputPref {
                                name: String::from(name),
                                enabled,
                                width,
                                height,
                                millihz,
                                layout,
                            });
                        }
                        n_displays += 1;
                    }
                }
                "hotkeys.custom" => {
                    self.hotkeys_custom = match value {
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
                                push_reused_string(&mut self.unknown, &mut n_unknown, raw_line);
                                continue;
                            }
                        },
                    };
                    if self.hotkeys[..n_hotkeys].iter().any(|b| b.id == binding.id) {
                        return Err("duplicate hotkey binding id");
                    }
                    if n_hotkeys >= MAX_HOTKEY_BINDINGS {
                        return Err("too many hotkey bindings");
                    }
                    self.hotkeys_custom = true;
                    if n_hotkeys < self.hotkeys.len() {
                        self.hotkeys[n_hotkeys] = binding;
                    } else {
                        self.hotkeys.push(binding);
                    }
                    n_hotkeys += 1;
                }
                _ if key.starts_with("profile.") => {
                    let field = &key["profile.".len()..];
                    if !decode_profile_field(&mut self.profiles, field, value)? {
                        push_reused_string(&mut self.unknown, &mut n_unknown, raw_line);
                    }
                }
                _ if key.starts_with("app.") => {
                    if !decode_app_field(&mut self.apps, &key["app.".len()..], value)? {
                        push_reused_string(&mut self.unknown, &mut n_unknown, raw_line);
                    }
                }
                _ => push_reused_string(&mut self.unknown, &mut n_unknown, raw_line),
            }
        }
        self.containers.truncate(n_containers);
        self.muted.truncate(n_muted);
        self.intents.truncate(n_intents);
        self.boot_apps.truncate(n_boot_apps);
        self.displays.truncate(n_displays);
        self.hotkeys.truncate(n_hotkeys);
        self.unknown.truncate(n_unknown);
        self.vr.validate()?;
        self.audio.validate()?;
        Ok(())
    }

    /// Reads the file. An unknown key keeps its line in [`Self::unknown`]. A known key with a bad
    /// value is an error.
    pub fn decode(raw: &[u8]) -> Result<Self, &'static str> {
        let mut cfg = Self::default();
        cfg.decode_into(raw)?;
        Ok(cfg)
    }
}
