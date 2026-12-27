//! Unified hardware-calibrated input policy: hotplug registry with zero-stuck-key/button
//! release flushing, multi-layout keymap & modifier remapping, Disable-While-Typing (DWT)
//! touchpad palm rejection, fixed-point multi-pointer scaling, and CRC32 persistence (`CRNINP01`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::block_volume::{crc32_ieee, crc32_ieee_update};

/// Binary magic header for persisted [`InputPolicyConfig`] (`CRNINP01`).
pub const INPUT_POLICY_MAGIC: [u8; 8] = *b"CRNINP01";
/// Binary wire format version for [`InputPolicyConfig`].
pub const INPUT_POLICY_VERSION: u8 = 1;

/// Maximum simultaneously registered active input devices.
pub const MAX_DEVICES: usize = 16;
/// Maximum keyboard layouts retained in the active layout ring.
pub const MAX_LAYOUTS: usize = 8;
/// Maximum distinct per-window layout focus bindings tracked without allocation.
pub const MAX_WINDOW_LAYOUTS: usize = 32;
/// Maximum persisted per-device pointer calibration profiles.
pub const MAX_SAVED_PROFILES: usize = 16;
/// Maximum ASCII bytes for a keyboard layout identifier (`2..=8`).
pub const MAX_LAYOUT_CODE_LEN: usize = 8;
/// Maximum ASCII bytes for a device label.
pub const MAX_DEVICE_LABEL_LEN: usize = 32;

const PROFILE_ENTRY_BYTES: usize = 16;

/// Standard USB HID keyboard usages used by modifier remapping and DWT filtering.
pub mod hid_usage {
    /// USB HID usage for Escape (`0x29`).
    pub const ESCAPE: u8 = 0x29;
    /// USB HID usage for Caps Lock (`0x39`).
    pub const CAPS_LOCK: u8 = 0x39;
    /// USB HID usage for Left Control (`0xE0`).
    pub const LEFT_CTRL: u8 = 0xE0;
    /// USB HID usage for Left Shift (`0xE1`).
    pub const LEFT_SHIFT: u8 = 0xE1;
    /// USB HID usage for Left Alt (`0xE2`).
    pub const LEFT_ALT: u8 = 0xE2;
    /// USB HID usage for Left Super/GUI (`0xE3`).
    pub const LEFT_SUPER: u8 = 0xE3;
    /// USB HID usage for Right Control (`0xE4`).
    pub const RIGHT_CTRL: u8 = 0xE4;
    /// USB HID usage for Right Shift (`0xE5`).
    pub const RIGHT_SHIFT: u8 = 0xE5;
    /// USB HID usage for Right Alt/AltGr (`0xE6`).
    pub const RIGHT_ALT: u8 = 0xE6;
    /// USB HID usage for Right Super/GUI (`0xE7`).
    pub const RIGHT_SUPER: u8 = 0xE7;
}

/// Logical button indices used across pointer devices.
pub mod pointer_button {
    /// Primary pointer button (left click).
    pub const PRIMARY: u8 = 0;
    /// Secondary pointer button (right click).
    pub const SECONDARY: u8 = 1;
    /// Middle pointer button.
    pub const MIDDLE: u8 = 2;
}

/// Unique opaque identifier assigned to an attached input device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceId(pub u32);

/// Focus target (desktop or window/container) receiving routed input and optional per-window layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FocusTargetId(pub u64);

impl FocusTargetId {
    /// Root desktop focus target when no app/container window is focused.
    pub const DESKTOP: Self = Self(0);
}

/// Hardware transport bus of an input device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputBus {
    /// Legacy AT/PS2 i8042 controller.
    Ps2 = 0,
    /// USB HID class interface.
    UsbHid = 1,
    /// I2C HID precision touchpad/digitizer.
    I2cHid = 2,
    /// Bluetooth HID profile device.
    BluetoothHid = 3,
    /// VR headset / controller tracked input stream.
    VrController = 4,
}

impl InputBus {
    /// Lowercase JSON label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ps2 => "ps2",
            Self::UsbHid => "usb_hid",
            Self::I2cHid => "i2c_hid",
            Self::BluetoothHid => "bluetooth_hid",
            Self::VrController => "vr_controller",
        }
    }

    const fn from_u8(raw: u8) -> Result<Self, &'static str> {
        match raw {
            0 => Ok(Self::Ps2),
            1 => Ok(Self::UsbHid),
            2 => Ok(Self::I2cHid),
            3 => Ok(Self::BluetoothHid),
            4 => Ok(Self::VrController),
            _ => Err("invalid input bus tag"),
        }
    }
}

/// Functional class of an attached input device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputClass {
    /// Text/shortcut keyboard.
    Keyboard = 0,
    /// External/dedicated pointing mouse.
    Mouse = 1,
    /// Integrated laptop touchpad subject to DWT and palm-margin filtering.
    Touchpad = 2,
    /// Gaming controller / gamepad.
    Gamepad = 3,
    /// Spatial VR pointer controller.
    VrPointer = 4,
}

impl InputClass {
    /// Lowercase JSON label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Keyboard => "keyboard",
            Self::Mouse => "mouse",
            Self::Touchpad => "touchpad",
            Self::Gamepad => "gamepad",
            Self::VrPointer => "vr_pointer",
        }
    }

    const fn from_u8(raw: u8) -> Result<Self, &'static str> {
        match raw {
            0 => Ok(Self::Keyboard),
            1 => Ok(Self::Mouse),
            2 => Ok(Self::Touchpad),
            3 => Ok(Self::Gamepad),
            4 => Ok(Self::VrPointer),
            _ => Err("invalid input class tag"),
        }
    }
}

/// Operational enablement state of a device in the hotplug registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceStatus {
    /// Device is connected, enabled, and forwarding input.
    Active,
    /// Device was explicitly disabled by owner preference.
    Disabled,
    /// Touchpad was automatically suppressed while an external mouse is attached.
    AutoDisabled,
    /// Device is not attached.
    Disconnected,
}

impl DeviceStatus {
    /// Lowercase JSON label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Disabled => "disabled",
            Self::AutoDisabled => "auto_disabled",
            Self::Disconnected => "disconnected",
        }
    }
}

/// Fixed-capacity ASCII label for allocation-free device metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceLabel {
    bytes: [u8; MAX_DEVICE_LABEL_LEN],
    len: u8,
}

impl Default for DeviceLabel {
    fn default() -> Self {
        Self::new("input")
    }
}

impl DeviceLabel {
    /// Truncating `const` constructor from ASCII/UTF-8 text (keeps valid ASCII prefix cleanly).
    pub const fn new(raw: &str) -> Self {
        let mut bytes = [0u8; MAX_DEVICE_LABEL_LEN];
        let src = raw.as_bytes();
        let max = if src.len() < MAX_DEVICE_LABEL_LEN {
            src.len()
        } else {
            MAX_DEVICE_LABEL_LEN
        };
        let mut len = 0usize;
        while len < max {
            let b = src[len];
            bytes[len] = if b >= 0x20 && b < 0x7F { b } else { b'_' };
            len += 1;
        }
        Self {
            bytes,
            len: len as u8,
        }
    }

    /// Returns the label slice as `&str`.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }
}

/// Validated `2..=8` byte ASCII keyboard layout code (`us`, `ru`, `uk`, `de`, `fr`, `pl`, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutCode {
    bytes: [u8; MAX_LAYOUT_CODE_LEN],
    len: u8,
}

impl LayoutCode {
    /// US QWERTY layout (`"us"`).
    pub const US: Self = Self::from_literal(b"us");
    /// Russian layout (`"ru"`).
    pub const RU: Self = Self::from_literal(b"ru");
    /// UK layout (`"uk"`).
    pub const UK: Self = Self::from_literal(b"uk");
    /// German layout (`"de"`).
    pub const DE: Self = Self::from_literal(b"de");
    /// French layout (`"fr"`).
    pub const FR: Self = Self::from_literal(b"fr");
    /// Polish layout (`"pl"`).
    pub const PL: Self = Self::from_literal(b"pl");

    const fn from_literal(lit: &[u8]) -> Self {
        let mut bytes = [0u8; MAX_LAYOUT_CODE_LEN];
        let mut i = 0usize;
        while i < lit.len() && i < MAX_LAYOUT_CODE_LEN {
            bytes[i] = lit[i];
            i += 1;
        }
        Self {
            bytes,
            len: i as u8,
        }
    }

    /// Parses and normalizes a `2..=8` byte ASCII layout code (alphanumeric or `-`/`_`).
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        let trimmed = raw.trim();
        let src = trimmed.as_bytes();
        if !(2..=MAX_LAYOUT_CODE_LEN).contains(&src.len()) {
            return Err("layout code must be 2..=8 ASCII bytes");
        }
        let mut bytes = [0u8; MAX_LAYOUT_CODE_LEN];
        for (idx, &b) in src.iter().enumerate() {
            let lower = b.to_ascii_lowercase();
            if !(lower.is_ascii_alphanumeric() || matches!(lower, b'-' | b'_')) {
                return Err("layout code contains invalid character");
            }
            bytes[idx] = lower;
        }
        Ok(Self {
            bytes,
            len: src.len() as u8,
        })
    }

    /// Returns the layout code string slice.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("us")
    }
}

/// Scope at which layout switches apply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LayoutScope {
    /// One shared layout across all desktop windows.
    #[default]
    Global = 0,
    /// Separate remembered layout per [`FocusTargetId`].
    PerWindow = 1,
}

impl LayoutScope {
    /// Lowercase JSON identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::PerWindow => "per_window",
        }
    }

    const fn from_u8(raw: u8) -> Result<Self, &'static str> {
        match raw {
            0 => Ok(Self::Global),
            1 => Ok(Self::PerWindow),
            _ => Err("invalid layout scope"),
        }
    }
}

/// Behavior applied when physical `CapsLock` (`0x39`) is pressed/released.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CapsLockMode {
    /// Standard Caps Lock behavior.
    #[default]
    CapsLock = 0,
    /// Remap Caps Lock to Escape (`0x29`).
    Escape = 1,
    /// Remap Caps Lock to Left Control (`0xE0`).
    Control = 2,
    /// Use Caps Lock as a direct layout-switch trigger.
    LayoutToggle = 3,
}

impl CapsLockMode {
    /// Lowercase JSON identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CapsLock => "caps_lock",
            Self::Escape => "escape",
            Self::Control => "control",
            Self::LayoutToggle => "layout_toggle",
        }
    }

    const fn from_u8(raw: u8) -> Result<Self, &'static str> {
        match raw {
            0 => Ok(Self::CapsLock),
            1 => Ok(Self::Escape),
            2 => Ok(Self::Control),
            3 => Ok(Self::LayoutToggle),
            _ => Err("invalid CapsLockMode"),
        }
    }
}

/// Keyboard repeat timing policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyRepeatConfig {
    /// Initial hold delay before repeat starts (`100..=2000 ms`).
    pub delay_ms: u16,
    /// Repeat cadence (`1..=120 Hz`).
    pub rate_hz: u8,
}

impl Default for KeyRepeatConfig {
    fn default() -> Self {
        Self {
            delay_ms: 350,
            rate_hz: 30,
        }
    }
}

impl KeyRepeatConfig {
    /// Clamps delay and repeat rate cleanly within safe bounds.
    pub const fn sanitized(self) -> Self {
        let delay_ms = if self.delay_ms < 100 {
            100
        } else if self.delay_ms > 2000 {
            2000
        } else {
            self.delay_ms
        };
        let rate_hz = if self.rate_hz < 1 {
            1
        } else if self.rate_hz > 120 {
            120
        } else {
            self.rate_hz
        };
        Self { delay_ms, rate_hz }
    }
}

/// Ordered multi-layout ring, layout scoping, and modifier remap configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeymapPolicy {
    layouts: [LayoutCode; MAX_LAYOUTS],
    layout_len: u8,
    active_index: u8,
    window_layouts: [(FocusTargetId, LayoutCode); MAX_WINDOW_LAYOUTS],
    window_used_mask: u32,
    window_next_evict: usize,
    /// Scope deciding whether layout changes apply globally or per focused window.
    pub layout_scope: LayoutScope,
    /// Physical Caps Lock key mapping.
    pub caps_lock_mode: CapsLockMode,
    /// Swap Left/Right Alt and Super modifiers cleanly.
    pub swap_alt_super: bool,
    /// Keyboard repeat delay and rate.
    pub repeat: KeyRepeatConfig,
}

impl Default for KeymapPolicy {
    fn default() -> Self {
        let mut layouts = [LayoutCode::US; MAX_LAYOUTS];
        layouts[0] = LayoutCode::US;
        Self {
            layouts,
            layout_len: 1,
            active_index: 0,
            window_layouts: [(FocusTargetId::DESKTOP, LayoutCode::US); MAX_WINDOW_LAYOUTS],
            window_used_mask: 0,
            window_next_evict: 0,
            layout_scope: LayoutScope::Global,
            caps_lock_mode: CapsLockMode::CapsLock,
            swap_alt_super: false,
            repeat: KeyRepeatConfig::default(),
        }
    }
}

impl KeymapPolicy {
    /// Creates a policy seeded with `ring` (`1..=8` unique valid layouts).
    pub fn with_layouts(ring: &[LayoutCode]) -> Result<Self, &'static str> {
        let mut policy = Self::default();
        policy.set_layouts(ring)?;
        Ok(policy)
    }

    /// Replaces the ordered layout ring (`1..=8` non-duplicate layouts).
    pub fn set_layouts(&mut self, ring: &[LayoutCode]) -> Result<(), &'static str> {
        if ring.is_empty() || ring.len() > MAX_LAYOUTS {
            return Err("layout ring must contain 1..=8 layouts");
        }
        for (idx, code) in ring.iter().enumerate() {
            if ring[..idx].contains(code) {
                return Err("duplicate layout code in ring");
            }
        }
        let prev_active = self.layouts[self.active_index as usize];
        self.layouts = [LayoutCode::US; MAX_LAYOUTS];
        for (idx, &code) in ring.iter().enumerate() {
            self.layouts[idx] = code;
        }
        self.layout_len = ring.len() as u8;
        self.active_index = self.layouts[..self.layout_len as usize]
            .iter()
            .position(|&c| c == prev_active)
            .unwrap_or(0) as u8;
        Ok(())
    }

    /// Returns the configured layout slice (`1..=8`).
    pub fn layouts(&self) -> &[LayoutCode] {
        &self.layouts[..self.layout_len as usize]
    }

    /// Active layout for `target` (respects [`Self::layout_scope`]).
    pub fn active_layout_for(&self, target: FocusTargetId) -> LayoutCode {
        if self.layout_scope == LayoutScope::PerWindow {
            let mut m = self.window_used_mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                if self.window_layouts[idx].0 == target {
                    return self.window_layouts[idx].1;
                }
            }
        }
        self.layouts[self.active_index as usize]
    }

    /// Switches forward to the next layout in the ordered ring for `target`.
    pub fn next_layout(&mut self, target: FocusTargetId) -> LayoutCode {
        let len = self.layout_len as usize;
        let cur = self.active_layout_for(target);
        let cur_idx = self.layouts[..len]
            .iter()
            .position(|&c| c == cur)
            .unwrap_or(0);
        let next_idx = (cur_idx + 1) % len;
        self.select_index(target, next_idx)
    }

    /// Switches backward to the previous layout in the ordered ring for `target`.
    pub fn prev_layout(&mut self, target: FocusTargetId) -> LayoutCode {
        let len = self.layout_len as usize;
        let cur = self.active_layout_for(target);
        let cur_idx = self.layouts[..len]
            .iter()
            .position(|&c| c == cur)
            .unwrap_or(0);
        let prev_idx = (cur_idx + len - 1) % len;
        self.select_index(target, prev_idx)
    }

    /// Switches directly to `code` if present in the layout ring.
    pub fn set_active_layout(
        &mut self,
        target: FocusTargetId,
        code: LayoutCode,
    ) -> Result<LayoutCode, &'static str> {
        let pos = self.layouts[..self.layout_len as usize]
            .iter()
            .position(|&c| c == code)
            .ok_or("layout not present in configured ring")?;
        Ok(self.select_index(target, pos))
    }

    fn select_index(&mut self, target: FocusTargetId, index: usize) -> LayoutCode {
        let code = self.layouts[index];
        match self.layout_scope {
            LayoutScope::Global => {
                self.active_index = index as u8;
            }
            LayoutScope::PerWindow => {
                self.bind_window_layout(target, code);
            }
        }
        code
    }

    fn bind_window_layout(&mut self, target: FocusTargetId, code: LayoutCode) {
        let mut m = self.window_used_mask;
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.window_layouts[idx].0 == target {
                self.window_layouts[idx].1 = code;
                return;
            }
        }
        let free_mask = !self.window_used_mask;
        if free_mask != 0 {
            let idx = free_mask.trailing_zeros() as usize;
            self.window_used_mask |= 1u32 << idx;
            self.window_layouts[idx] = (target, code);
            return;
        }
        let slot = self.window_next_evict % MAX_WINDOW_LAYOUTS;
        self.window_next_evict = (slot + 1) % MAX_WINDOW_LAYOUTS;
        self.window_layouts[slot] = (target, code);
    }

    fn clear_window_binding(&mut self, target: FocusTargetId) {
        let mut m = self.window_used_mask;
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.window_layouts[idx].0 == target {
                self.window_used_mask &= !(1u32 << idx);
            }
        }
    }
}

/// Touchpad gesture, palm-margin, and Disable-While-Typing (DWT) configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TouchpadPolicy {
    /// Convert single-finger tap into primary click.
    pub tap_to_click: bool,
    /// Reverse scroll axis for natural touch scrolling.
    pub natural_scroll: bool,
    /// Convert two-finger tap into secondary click.
    pub two_finger_right_click: bool,
    /// Forward three-finger swipe gestures.
    pub three_finger_swipe: bool,
    /// Edge palm rejection zone percentage along left/right touchpad edges (`0..=40`).
    pub edge_palm_margin_pct: u8,
    /// Suppress accidental touchpad taps/moves right after keyboard typing.
    pub dwt_enabled: bool,
    /// DWT suppression duration after last non-modifier keypress (`0..=2000 ms`).
    pub dwt_window_ms: u16,
}

impl Default for TouchpadPolicy {
    fn default() -> Self {
        Self {
            tap_to_click: true,
            natural_scroll: true,
            two_finger_right_click: true,
            three_finger_swipe: true,
            edge_palm_margin_pct: 12,
            dwt_enabled: true,
            dwt_window_ms: 250,
        }
    }
}

impl TouchpadPolicy {
    /// Clamps edge margin (`<= 40%`) and DWT window (`<= 2000 ms`).
    pub const fn sanitized(self) -> Self {
        let edge_palm_margin_pct = if self.edge_palm_margin_pct > 40 {
            40
        } else {
            self.edge_palm_margin_pct
        };
        let dwt_window_ms = if self.dwt_window_ms > 2000 {
            2000
        } else {
            self.dwt_window_ms
        };
        Self {
            edge_palm_margin_pct,
            dwt_window_ms,
            ..self
        }
    }
}

/// Runtime Disable-While-Typing (DWT) tracking and suppression counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PalmRejectionState {
    /// Monotonic millisecond timestamp of most recent non-modifier keypress.
    pub last_typing_ms: Option<u64>,
    /// Total touchpad events suppressed inside the DWT cooldown window.
    pub suppressed_events: u64,
    /// Total touchpad events suppressed due to landing inside the palm edge zone.
    pub edge_suppressed_events: u64,
}

impl PalmRejectionState {
    /// Creates an idle palm-rejection tracker.
    pub const fn new() -> Self {
        Self {
            last_typing_ms: None,
            suppressed_events: 0,
            edge_suppressed_events: 0,
        }
    }

    /// Records a non-modifier typing timestamp (`ms`).
    pub fn record_typing(&mut self, timestamp_ms: u64) {
        self.last_typing_ms = Some(timestamp_ms);
    }

    /// Returns `true` when `now_ms` falls within `[last_typing_ms, last_typing_ms + window_ms)`,
    /// safely handling wrap-around and out-of-order stale timestamps without panicking.
    pub const fn is_dwt_active(self, now_ms: u64, window_ms: u16) -> bool {
        if window_ms == 0 {
            return false;
        }
        match self.last_typing_ms {
            None => false,
            Some(last) => now_ms.wrapping_sub(last) < (window_ms as u64),
        }
    }
}

/// Pointer acceleration curve selected per device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AccelProfile {
    /// Linear 1:1 scaled motion without speed-dependent acceleration.
    FlatGaming = 0,
    /// Precision slow micro-targeting with speed-adaptive flick acceleration.
    #[default]
    AdaptiveDesktop = 1,
}

impl AccelProfile {
    /// Lowercase JSON identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FlatGaming => "flat_gaming",
            Self::AdaptiveDesktop => "adaptive_desktop",
        }
    }

    const fn from_u8(raw: u8) -> Result<Self, &'static str> {
        match raw {
            0 => Ok(Self::FlatGaming),
            1 => Ok(Self::AdaptiveDesktop),
            _ => Err("invalid AccelProfile tag"),
        }
    }
}

/// Per-device pointer sensitivity, scroll scaling, acceleration curve, and handedness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointerProfile {
    /// Acceleration curve (`FlatGaming` or `AdaptiveDesktop`).
    pub accel_profile: AccelProfile,
    /// Pointer sensitivity multiplier in percent (`25..=400`, default `100`).
    pub sensitivity_pct: u16,
    /// Scroll wheel/swipe scaling in percent (`25..=400`, default `100`).
    pub scroll_scale_pct: u16,
    /// Swap primary (`0`) and secondary (`1`) buttons for left-handed operation.
    pub left_handed: bool,
}

impl Default for PointerProfile {
    fn default() -> Self {
        Self {
            accel_profile: AccelProfile::AdaptiveDesktop,
            sensitivity_pct: 100,
            scroll_scale_pct: 100,
            left_handed: false,
        }
    }
}

impl PointerProfile {
    /// Clamps sensitivity and scroll percentages safely to `25..=400`.
    pub const fn sanitized(self) -> Self {
        Self {
            accel_profile: self.accel_profile,
            sensitivity_pct: clamp_u16(self.sensitivity_pct, 25, 400),
            scroll_scale_pct: clamp_u16(self.scroll_scale_pct, 25, 400),
            left_handed: self.left_handed,
        }
    }
}

/// Input device registration descriptor passed on connect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputDevice {
    /// Unique device identifier.
    pub id: DeviceId,
    /// Hardware transport bus.
    pub bus: InputBus,
    /// Functional device class.
    pub class: InputClass,
    /// Short device name.
    pub label: DeviceLabel,
    /// PCI/USB vendor identifier.
    pub vendor_id: u16,
    /// PCI/USB product identifier.
    pub product_id: u16,
    /// Optional battery percentage (`0..=100`) for wireless devices.
    pub battery_pct: Option<u8>,
    /// Current operational status.
    pub status: DeviceStatus,
    /// Device-specific pointer calibration profile.
    pub pointer_profile: PointerProfile,
}

impl InputDevice {
    /// Creates an active device descriptor with default pointer profile.
    pub const fn new(
        id: DeviceId,
        bus: InputBus,
        class: InputClass,
        label: DeviceLabel,
        vendor_id: u16,
        product_id: u16,
    ) -> Self {
        Self {
            id,
            bus,
            class,
            label,
            vendor_id,
            product_id,
            battery_pct: None,
            status: DeviceStatus::Active,
            pointer_profile: PointerProfile {
                accel_profile: AccelProfile::AdaptiveDesktop,
                sensitivity_pct: 100,
                scroll_scale_pct: 100,
                left_handed: false,
            },
        }
    }
}

/// Synthetic release event emitted when a device unplugs, disables, or loses window focus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyntheticRelease {
    /// Held logical key usage released cleanly.
    Key {
        /// Originating device.
        device_id: DeviceId,
        /// Target window/container that received the original press.
        target: FocusTargetId,
        /// Logical USB HID key usage released.
        usage: u8,
    },
    /// Held logical pointer button released cleanly.
    Button {
        /// Originating device.
        device_id: DeviceId,
        /// Target window/container that received the original press.
        target: FocusTargetId,
        /// Logical pointer button index released.
        button: u8,
    },
}

/// Raw keyboard input sample submitted to [`InputPolicyEngine::process_key_event`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawKeyEvent {
    /// Keyboard device id.
    pub device_id: DeviceId,
    /// Raw USB HID usage (`0..=255`).
    pub usage: u8,
    /// `true` on press, `false` on release.
    pub pressed: bool,
    /// Monotonic timestamp in milliseconds.
    pub timestamp_ms: u64,
}

/// Outcome of processing one [`RawKeyEvent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyProcessStatus {
    /// Key press/release mapped and forwarded to target.
    Forwarded,
    /// `CapsLockMode::LayoutToggle` cycled the active layout without key forwarding.
    LayoutToggled,
    /// Device missing, disabled, or redundant release for non-held key.
    Ignored,
}

/// Transformed keyboard event output (`Copy`, zero allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessedKeyEvent {
    /// Processing disposition.
    pub status: KeyProcessStatus,
    /// Destination window/container focus target.
    pub target: FocusTargetId,
    /// Logical USB HID key usage after CapsLock/Alt/Super remapping.
    pub logical_usage: u8,
    /// `true` on press, `false` on release.
    pub pressed: bool,
    /// Active keyboard layout after processing.
    pub active_layout: LayoutCode,
}

/// Raw pointer/touchpad event submitted to [`InputPolicyEngine::process_pointer_event`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawPointerEvent {
    /// Pointer or touchpad device id.
    pub device_id: DeviceId,
    /// Raw horizontal motion delta.
    pub dx: i32,
    /// Raw vertical motion delta.
    pub dy: i32,
    /// Raw vertical scroll delta.
    pub scroll_v: i32,
    /// Raw horizontal scroll delta.
    pub scroll_h: i32,
    /// Optional button change `(button_index, pressed)`.
    pub button: Option<(u8, bool)>,
    /// Number of contacts touching the touchpad (`0` for mouse).
    pub finger_count: u8,
    /// `true` for touchpad tap-to-click / two-finger tap gestures.
    pub is_tap: bool,
    /// `true` for three-finger swipe gesture packets.
    pub is_three_finger_swipe: bool,
    /// Normalized `(x_pct, y_pct)` contact coordinates on `[0, 100]` for touchpad palm margins.
    pub surface_pos_pct: Option<(u8, u8)>,
    /// Monotonic event timestamp (`ms`).
    pub timestamp_ms: u64,
}

/// Suppression or forwarding classification for pointer events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerEventStatus {
    /// Motion/button/scroll forwarded after calibration & button mapping.
    Forwarded,
    /// Suppressed by Disable-While-Typing cooldown window.
    SuppressedDwt,
    /// Suppressed because touchpad tap/touch landed inside edge palm margin.
    SuppressedPalmEdge,
    /// Device disconnected, disabled, or auto-disabled by external mouse.
    IgnoredDeviceDisabled,
}

/// Calibrated, zero-allocation pointer output emitted by [`InputPolicyEngine::process_pointer_event`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessedPointerEvent {
    /// Disposition status.
    pub status: PointerEventStatus,
    /// Destination window/container focus target.
    pub target: FocusTargetId,
    /// Calibrated horizontal pixel delta.
    pub dx: i32,
    /// Calibrated vertical pixel delta.
    pub dy: i32,
    /// Calibrated vertical scroll delta (includes natural-scroll inversion for touchpads).
    pub scroll_v: i32,
    /// Calibrated horizontal scroll delta.
    pub scroll_h: i32,
    /// Mapped logical button change `(logical_button, pressed)` when applicable.
    pub button: Option<(u8, bool)>,
    /// Forwarded three-finger swipe flag.
    pub three_finger_swipe: bool,
}

/// Persisted per-device calibration record stored inside [`InputPolicyConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedDeviceProfile {
    /// Device id when saved.
    pub id: DeviceId,
    /// Hardware bus.
    pub bus: InputBus,
    /// Device class.
    pub class: InputClass,
    /// Vendor identifier.
    pub vendor_id: u16,
    /// Product identifier.
    pub product_id: u16,
    /// Persisted pointer calibration profile.
    pub profile: PointerProfile,
}

/// Serializable `CRNINP01` configuration snapshot for input policy persistence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputPolicyConfig {
    /// Ordered layout codes (`1..=8`).
    pub layouts: Vec<LayoutCode>,
    /// Active global layout index.
    pub active_index: usize,
    /// Global vs per-window layout scope.
    pub layout_scope: LayoutScope,
    /// Caps Lock key remap mode.
    pub caps_lock_mode: CapsLockMode,
    /// Alt/Super swap flag.
    pub swap_alt_super: bool,
    /// Key repeat configuration.
    pub repeat: KeyRepeatConfig,
    /// Touchpad calibration and DWT settings.
    pub touchpad: TouchpadPolicy,
    /// Auto-disable laptop touchpad while an external mouse is connected.
    pub auto_disable_touchpad_on_mouse: bool,
    /// Saved per-device pointer calibration profiles.
    pub device_profiles: Vec<SavedDeviceProfile>,
}

impl Default for InputPolicyConfig {
    fn default() -> Self {
        Self {
            layouts: alloc::vec![LayoutCode::US],
            active_index: 0,
            layout_scope: LayoutScope::Global,
            caps_lock_mode: CapsLockMode::CapsLock,
            swap_alt_super: false,
            repeat: KeyRepeatConfig::default(),
            touchpad: TouchpadPolicy::default(),
            auto_disable_touchpad_on_mouse: false,
            device_profiles: Vec::new(),
        }
    }
}

impl InputPolicyConfig {
    /// Returns exact encoded wire byte length of this configuration in `CRNINP01` format.
    pub fn encoded_len(&self) -> usize {
        27 + self.layouts.len() * 9 + self.device_profiles.len() * PROFILE_ENTRY_BYTES
    }

    fn validate_for_encode(&self) -> Result<(), &'static str> {
        if self.layouts.is_empty() || self.layouts.len() > MAX_LAYOUTS {
            return Err("config must specify 1..=8 layouts");
        }
        if self.active_index >= self.layouts.len() {
            return Err("active layout index out of bounds");
        }
        if self.device_profiles.len() > MAX_SAVED_PROFILES {
            return Err("too many saved pointer profiles");
        }
        for (idx, code) in self.layouts.iter().enumerate() {
            if self.layouts[..idx].contains(code) {
                return Err("duplicate layout code");
            }
        }
        Ok(())
    }

    fn profile_bytes(p: &SavedDeviceProfile) -> [u8; PROFILE_ENTRY_BYTES] {
        let prof = p.profile.sanitized();
        let mut buf = [0u8; PROFILE_ENTRY_BYTES];
        buf[0..4].copy_from_slice(&p.id.0.to_le_bytes());
        buf[4] = p.bus as u8;
        buf[5] = p.class as u8;
        buf[6..8].copy_from_slice(&p.vendor_id.to_le_bytes());
        buf[8..10].copy_from_slice(&p.product_id.to_le_bytes());
        buf[10] = prof.accel_profile as u8;
        buf[11] = u8::from(prof.left_handed);
        buf[12..14].copy_from_slice(&prof.sensitivity_pct.to_le_bytes());
        buf[14..16].copy_from_slice(&prof.scroll_scale_pct.to_le_bytes());
        buf
    }

    fn wire_view(&self) -> ConfigWireView<'_> {
        ConfigWireView {
            layouts: &self.layouts,
            active_index: self.active_index,
            layout_scope: self.layout_scope,
            caps_lock_mode: self.caps_lock_mode,
            swap_alt_super: self.swap_alt_super,
            repeat: self.repeat,
            touchpad: self.touchpad,
            auto_disable_touchpad_on_mouse: self.auto_disable_touchpad_on_mouse,
            device_profiles: &self.device_profiles,
        }
    }

    /// Computes the `CRNINP01` IEEE CRC32 digest on the stack with zero heap allocations.
    pub fn crc32(&self) -> Result<u32, &'static str> {
        self.validate_for_encode()?;
        Ok(self.wire_view().crc32())
    }

    /// Encodes this configuration directly into caller-owned `out` (`out.clear()` first) with
    /// zero heap allocations when `out` has capacity for [`Self::encoded_len`].
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        self.validate_for_encode()?;
        self.wire_view().encode_into(out);
        Ok(())
    }

    /// Encodes the policy configuration as a CRC32-authenticated `CRNINP01` binary payload.
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        self.validate_for_encode()?;
        let mut out = Vec::with_capacity(self.encoded_len());
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Decodes a `CRNINP01` payload fail-closed on invalid headers, bounds, tags, or CRC32.
    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        // Header(10) + keymap_fixed(8) + >=1 layout(9) + tp(4) + prof_count(1) + crc(4) = 36 bytes min.
        if bytes.len() < 36 || bytes.len() > 2048 {
            return Err("invalid input policy length");
        }
        if bytes[..8] != INPUT_POLICY_MAGIC {
            return Err("invalid input policy magic");
        }
        if bytes[8] != INPUT_POLICY_VERSION {
            return Err("unsupported input policy version");
        }
        if bytes[9] != 0 {
            return Err("non-zero reserved input policy byte");
        }
        let body = &bytes[..bytes.len() - 4];
        let want_crc = u32::from_le_bytes([
            bytes[bytes.len() - 4],
            bytes[bytes.len() - 3],
            bytes[bytes.len() - 2],
            bytes[bytes.len() - 1],
        ]);
        if crc32_ieee(body) != want_crc {
            return Err("input policy CRC32 mismatch");
        }

        let layout_count = body[10] as usize;
        if !(1..=MAX_LAYOUTS).contains(&layout_count) {
            return Err("invalid layout count");
        }
        let active_index = body[11] as usize;
        if active_index >= layout_count {
            return Err("active layout index out of bounds");
        }
        let layout_scope = LayoutScope::from_u8(body[12])?;
        let caps_lock_mode = CapsLockMode::from_u8(body[13])?;
        let swap_alt_super = match body[14] {
            0 => false,
            1 => true,
            _ => return Err("invalid swap_alt_super byte"),
        };
        let delay_ms = u16::from_le_bytes([body[15], body[16]]);
        let rate_hz = body[17];
        if !(100..=2000).contains(&delay_ms) || !(1..=120).contains(&rate_hz) {
            return Err("invalid key repeat parameters");
        }
        let repeat = KeyRepeatConfig { delay_ms, rate_hz };

        let mut cursor = 18usize;
        let layouts_end = cursor + layout_count * 9;
        if body.len() < layouts_end + 5 {
            return Err("truncated layout table");
        }
        let mut layouts = Vec::with_capacity(layout_count);
        for _ in 0..layout_count {
            let len = body[cursor] as usize;
            cursor += 1;
            if !(2..=MAX_LAYOUT_CODE_LEN).contains(&len) {
                return Err("corrupt layout code length");
            }
            let raw_slice = &body[cursor..cursor + MAX_LAYOUT_CODE_LEN];
            cursor += MAX_LAYOUT_CODE_LEN;
            if raw_slice[len..].iter().any(|&b| b != 0) {
                return Err("non-zero padding in layout code");
            }
            let s = core::str::from_utf8(&raw_slice[..len])
                .map_err(|_| "invalid UTF-8 in layout code")?;
            let code = LayoutCode::parse(s)?;
            if layouts.contains(&code) {
                return Err("duplicate layout code");
            }
            layouts.push(code);
        }

        let tp_flags = body[cursor];
        cursor += 1;
        if (tp_flags & !0x3F) != 0 {
            return Err("corrupt touchpad flags");
        }
        let edge_palm_margin_pct = body[cursor];
        cursor += 1;
        let dwt_window_ms = u16::from_le_bytes([body[cursor], body[cursor + 1]]);
        cursor += 2;
        if edge_palm_margin_pct > 40 || dwt_window_ms > 2000 {
            return Err("touchpad policy parameters out of bounds");
        }
        let touchpad = TouchpadPolicy {
            tap_to_click: (tp_flags & 0x01) != 0,
            natural_scroll: (tp_flags & 0x02) != 0,
            two_finger_right_click: (tp_flags & 0x04) != 0,
            three_finger_swipe: (tp_flags & 0x08) != 0,
            edge_palm_margin_pct,
            dwt_enabled: (tp_flags & 0x10) != 0,
            dwt_window_ms,
        };
        let auto_disable_touchpad_on_mouse = (tp_flags & 0x20) != 0;

        let prof_count = body[cursor] as usize;
        cursor += 1;
        if prof_count > MAX_SAVED_PROFILES {
            return Err("saved pointer profile count exceeds limit");
        }
        if body.len() != cursor + prof_count * PROFILE_ENTRY_BYTES {
            return Err("input policy trailing byte length mismatch");
        }
        let mut device_profiles = Vec::with_capacity(prof_count);
        for _ in 0..prof_count {
            let chunk = &body[cursor..cursor + PROFILE_ENTRY_BYTES];
            cursor += PROFILE_ENTRY_BYTES;
            let id = DeviceId(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            let bus = InputBus::from_u8(chunk[4])?;
            let class = InputClass::from_u8(chunk[5])?;
            let vendor_id = u16::from_le_bytes([chunk[6], chunk[7]]);
            let product_id = u16::from_le_bytes([chunk[8], chunk[9]]);
            let accel_profile = AccelProfile::from_u8(chunk[10])?;
            let left_handed = match chunk[11] {
                0 => false,
                1 => true,
                _ => return Err("invalid left_handed byte"),
            };
            let sensitivity_pct = u16::from_le_bytes([chunk[12], chunk[13]]);
            let scroll_scale_pct = u16::from_le_bytes([chunk[14], chunk[15]]);
            if !(25..=400).contains(&sensitivity_pct) || !(25..=400).contains(&scroll_scale_pct) {
                return Err("pointer scaling out of bounds");
            }
            device_profiles.push(SavedDeviceProfile {
                id,
                bus,
                class,
                vendor_id,
                product_id,
                profile: PointerProfile {
                    accel_profile,
                    sensitivity_pct,
                    scroll_scale_pct,
                    left_handed,
                },
            });
        }

        Ok(Self {
            layouts,
            active_index,
            layout_scope,
            caps_lock_mode,
            swap_alt_super,
            repeat,
            touchpad,
            auto_disable_touchpad_on_mouse,
            device_profiles,
        })
    }

    /// Decodes persisted bytes or resets fail-closed to defaults alongside the error string.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, Option<&'static str>) {
        match Self::decode(bytes) {
            Ok(cfg) => (cfg, None),
            Err(err) => (Self::default(), Some(err)),
        }
    }
}

#[derive(Clone, Copy)]
struct DeviceSlot {
    device: InputDevice,
    user_disabled: bool,
    held_keys: [u64; 4],
    key_targets: [FocusTargetId; 256],
    physical_to_logical_key: [u8; 256],
    held_buttons: u32,
    button_targets: [FocusTargetId; 32],
    physical_to_logical_btn: [u8; 32],
    layout_toggle_down: bool,
    frac_x_milli: i64,
    frac_y_milli: i64,
    frac_sv_milli: i64,
    frac_sh_milli: i64,
}

impl DeviceSlot {
    const EMPTY_DEVICE: InputDevice = InputDevice::new(
        DeviceId(0),
        InputBus::UsbHid,
        InputClass::Keyboard,
        DeviceLabel::new("empty"),
        0,
        0,
    );

    const fn empty() -> Self {
        Self {
            device: Self::EMPTY_DEVICE,
            user_disabled: false,
            held_keys: [0u64; 4],
            key_targets: [FocusTargetId::DESKTOP; 256],
            physical_to_logical_key: [0u8; 256],
            held_buttons: 0,
            button_targets: [FocusTargetId::DESKTOP; 32],
            physical_to_logical_btn: [0u8; 32],
            layout_toggle_down: false,
            frac_x_milli: 0,
            frac_y_milli: 0,
            frac_sv_milli: 0,
            frac_sh_milli: 0,
        }
    }

    const fn is_key_held(&self, usage: u8) -> bool {
        let word = (usage >> 6) as usize;
        let bit = usage & 63;
        (self.held_keys[word] & (1u64 << bit)) != 0
    }

    fn set_key_held(&mut self, usage: u8, held: bool, logical: u8, target: FocusTargetId) {
        let word = (usage >> 6) as usize;
        let bit = usage & 63;
        if held {
            self.held_keys[word] |= 1u64 << bit;
            self.key_targets[usage as usize] = target;
            self.physical_to_logical_key[usage as usize] = logical;
        } else {
            self.held_keys[word] &= !(1u64 << bit);
            self.key_targets[usage as usize] = FocusTargetId::DESKTOP;
            self.physical_to_logical_key[usage as usize] = 0;
        }
    }

    const fn is_button_held(&self, btn: u8) -> bool {
        if btn >= 32 {
            return false;
        }
        (self.held_buttons & (1u32 << btn)) != 0
    }

    fn set_button_held(
        &mut self,
        phys_btn: u8,
        held: bool,
        logical_btn: u8,
        target: FocusTargetId,
    ) {
        if phys_btn >= 32 {
            return;
        }
        if held {
            self.held_buttons |= 1u32 << phys_btn;
            self.button_targets[phys_btn as usize] = target;
            self.physical_to_logical_btn[phys_btn as usize] = logical_btn;
        } else {
            self.held_buttons &= !(1u32 << phys_btn);
            self.button_targets[phys_btn as usize] = FocusTargetId::DESKTOP;
            self.physical_to_logical_btn[phys_btn as usize] = 0;
        }
    }

    fn flush_all_held(&mut self, emit: &mut impl FnMut(SyntheticRelease)) -> usize {
        self.layout_toggle_down = false;
        let dev_id = self.device.id;
        let mut released = 0usize;
        for word_idx in 0..4 {
            let mut bits = self.held_keys[word_idx];
            if bits == 0 {
                continue;
            }
            self.held_keys[word_idx] = 0;
            while bits != 0 {
                let tz = bits.trailing_zeros() as u8;
                bits &= bits - 1;
                let phys_usage = ((word_idx as u8) << 6) | tz;
                let logical = self.physical_to_logical_key[phys_usage as usize];
                let target = self.key_targets[phys_usage as usize];
                self.physical_to_logical_key[phys_usage as usize] = 0;
                self.key_targets[phys_usage as usize] = FocusTargetId::DESKTOP;
                emit(SyntheticRelease::Key {
                    device_id: dev_id,
                    target,
                    usage: logical,
                });
                released += 1;
            }
        }
        let mut bmask = self.held_buttons;
        if bmask != 0 {
            self.held_buttons = 0;
            while bmask != 0 {
                let btn = bmask.trailing_zeros() as u8;
                bmask &= bmask - 1;
                let logical = self.physical_to_logical_btn[btn as usize];
                let target = self.button_targets[btn as usize];
                self.physical_to_logical_btn[btn as usize] = 0;
                self.button_targets[btn as usize] = FocusTargetId::DESKTOP;
                emit(SyntheticRelease::Button {
                    device_id: dev_id,
                    target,
                    button: logical,
                });
                released += 1;
            }
        }
        released
    }

    fn flush_for_target(
        &mut self,
        target_filter: FocusTargetId,
        emit: &mut impl FnMut(SyntheticRelease),
    ) -> usize {
        let dev_id = self.device.id;
        let mut released = 0usize;
        for word_idx in 0..4 {
            let mut bits = self.held_keys[word_idx];
            while bits != 0 {
                let tz = bits.trailing_zeros() as u8;
                bits &= bits - 1;
                let phys_usage = ((word_idx as u8) << 6) | tz;
                if self.key_targets[phys_usage as usize] == target_filter {
                    let logical = self.physical_to_logical_key[phys_usage as usize];
                    self.set_key_held(phys_usage, false, 0, FocusTargetId::DESKTOP);
                    emit(SyntheticRelease::Key {
                        device_id: dev_id,
                        target: target_filter,
                        usage: logical,
                    });
                    released += 1;
                }
            }
        }
        let mut bmask = self.held_buttons;
        while bmask != 0 {
            let btn = bmask.trailing_zeros() as u8;
            bmask &= bmask - 1;
            if self.button_targets[btn as usize] == target_filter {
                let logical = self.physical_to_logical_btn[btn as usize];
                self.set_button_held(btn, false, 0, FocusTargetId::DESKTOP);
                emit(SyntheticRelease::Button {
                    device_id: dev_id,
                    target: target_filter,
                    button: logical,
                });
                released += 1;
            }
        }
        released
    }
}

/// Complete allocation-free runtime orchestrator for hotplug input devices, layouts,
/// touchpad palm rejection, and multi-pointer scaling.
pub struct InputPolicyEngine {
    slots: [DeviceSlot; MAX_DEVICES],
    active_mask: u16,
    keyboard_mask: u16,
    active_mouse_mask: u16,
    touchpad_mask: u16,
    last_slot: u8,
    saved_profiles: [Option<SavedDeviceProfile>; MAX_SAVED_PROFILES],
    keymap: KeymapPolicy,
    touchpad: TouchpadPolicy,
    palm: PalmRejectionState,
    auto_disable_touchpad_on_mouse: bool,
    active_focus: FocusTargetId,
}

impl Default for InputPolicyEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl InputPolicyEngine {
    /// Creates an initialized input policy engine with zero connected devices and safe defaults.
    pub const fn new() -> Self {
        Self {
            slots: [DeviceSlot::empty(); MAX_DEVICES],
            active_mask: 0,
            keyboard_mask: 0,
            active_mouse_mask: 0,
            touchpad_mask: 0,
            last_slot: MAX_DEVICES as u8,
            saved_profiles: [None; MAX_SAVED_PROFILES],
            keymap: KeymapPolicy {
                layouts: [LayoutCode::US; MAX_LAYOUTS],
                layout_len: 1,
                active_index: 0,
                window_layouts: [(FocusTargetId::DESKTOP, LayoutCode::US); MAX_WINDOW_LAYOUTS],
                window_used_mask: 0,
                window_next_evict: 0,
                layout_scope: LayoutScope::Global,
                caps_lock_mode: CapsLockMode::CapsLock,
                swap_alt_super: false,
                repeat: KeyRepeatConfig {
                    delay_ms: 350,
                    rate_hz: 30,
                },
            },
            touchpad: TouchpadPolicy {
                tap_to_click: true,
                natural_scroll: true,
                two_finger_right_click: true,
                three_finger_swipe: true,
                edge_palm_margin_pct: 12,
                dwt_enabled: true,
                dwt_window_ms: 250,
            },
            palm: PalmRejectionState::new(),
            auto_disable_touchpad_on_mouse: false,
            active_focus: FocusTargetId::DESKTOP,
        }
    }

    /// Reconstructs an [`InputPolicyEngine`] cleanly from a decoded [`InputPolicyConfig`].
    pub fn from_config(cfg: &InputPolicyConfig) -> Result<Self, &'static str> {
        let mut engine = Self::new();
        let mut keymap = KeymapPolicy::with_layouts(&cfg.layouts)?;
        let active_code = *cfg
            .layouts
            .get(cfg.active_index)
            .ok_or("active layout index out of bounds")?;
        keymap.set_active_layout(FocusTargetId::DESKTOP, active_code)?;
        keymap.layout_scope = cfg.layout_scope;
        keymap.caps_lock_mode = cfg.caps_lock_mode;
        keymap.swap_alt_super = cfg.swap_alt_super;
        keymap.repeat = cfg.repeat.sanitized();
        engine.keymap = keymap;
        engine.touchpad = cfg.touchpad.sanitized();
        engine.auto_disable_touchpad_on_mouse = cfg.auto_disable_touchpad_on_mouse;
        for (idx, p) in cfg
            .device_profiles
            .iter()
            .take(MAX_SAVED_PROFILES)
            .enumerate()
        {
            let mut saved = *p;
            saved.profile = saved.profile.sanitized();
            engine.saved_profiles[idx] = Some(saved);
        }
        Ok(engine)
    }

    fn collect_exported_profiles(
        &self,
        buf: &mut [SavedDeviceProfile; MAX_SAVED_PROFILES],
    ) -> usize {
        let mut count = 0usize;
        for &saved in self.saved_profiles.iter().flatten() {
            if count < MAX_SAVED_PROFILES {
                buf[count] = saved;
                count += 1;
            }
        }
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let dev = &self.slots[idx].device;
            if let Some(existing) = buf[..count].iter_mut().find(|p| p.id == dev.id) {
                existing.profile = dev.pointer_profile;
            } else if count < MAX_SAVED_PROFILES && dev.pointer_profile != PointerProfile::default()
            {
                buf[count] = SavedDeviceProfile {
                    id: dev.id,
                    bus: dev.bus,
                    class: dev.class,
                    vendor_id: dev.vendor_id,
                    product_id: dev.product_id,
                    profile: dev.pointer_profile,
                };
                count += 1;
            }
        }
        count
    }

    const EMPTY_SAVED_PROFILE: SavedDeviceProfile = SavedDeviceProfile {
        id: DeviceId(0),
        bus: InputBus::UsbHid,
        class: InputClass::Mouse,
        vendor_id: 0,
        product_id: 0,
        profile: PointerProfile {
            accel_profile: AccelProfile::AdaptiveDesktop,
            sensitivity_pct: 100,
            scroll_scale_pct: 100,
            left_handed: false,
        },
    };

    /// Exports an [`InputPolicyConfig`] snapshot directly into caller-owned `out`, reusing `out`'s
    /// vector capacities without allocating.
    pub fn export_config_into(&self, out: &mut InputPolicyConfig) {
        let layouts = self.keymap.layouts();
        out.layouts.clear();
        out.layouts.extend_from_slice(layouts);
        let active_code = self.keymap.active_layout_for(FocusTargetId::DESKTOP);
        out.active_index = layouts.iter().position(|&c| c == active_code).unwrap_or(0);
        out.layout_scope = self.keymap.layout_scope;
        out.caps_lock_mode = self.keymap.caps_lock_mode;
        out.swap_alt_super = self.keymap.swap_alt_super;
        out.repeat = self.keymap.repeat;
        out.touchpad = self.touchpad;
        out.auto_disable_touchpad_on_mouse = self.auto_disable_touchpad_on_mouse;

        let mut prof_buf = [Self::EMPTY_SAVED_PROFILE; MAX_SAVED_PROFILES];
        let prof_count = self.collect_exported_profiles(&mut prof_buf);
        out.device_profiles.clear();
        out.device_profiles
            .extend_from_slice(&prof_buf[..prof_count]);
    }

    /// Exports and serializes `CRNINP01` configuration bytes directly into caller-owned `out`
    /// (`out.clear()` first) with zero heap allocations when `out` has capacity.
    pub fn export_config_bytes_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        let layouts = self.keymap.layouts();
        let active_code = self.keymap.active_layout_for(FocusTargetId::DESKTOP);
        let active_index = layouts.iter().position(|&c| c == active_code).unwrap_or(0);
        let mut prof_buf = [Self::EMPTY_SAVED_PROFILE; MAX_SAVED_PROFILES];
        let prof_count = self.collect_exported_profiles(&mut prof_buf);
        ConfigWireView {
            layouts,
            active_index,
            layout_scope: self.keymap.layout_scope,
            caps_lock_mode: self.keymap.caps_lock_mode,
            swap_alt_super: self.keymap.swap_alt_super,
            repeat: self.keymap.repeat,
            touchpad: self.touchpad,
            auto_disable_touchpad_on_mouse: self.auto_disable_touchpad_on_mouse,
            device_profiles: &prof_buf[..prof_count],
        }
        .encode_into(out);
        Ok(())
    }

    /// Exports an [`InputPolicyConfig`] snapshot suitable for `CRNINP01` serialization.
    pub fn export_config(&self) -> InputPolicyConfig {
        let mut out = InputPolicyConfig {
            layouts: Vec::with_capacity(self.keymap.layouts().len()),
            active_index: 0,
            layout_scope: self.keymap.layout_scope,
            caps_lock_mode: self.keymap.caps_lock_mode,
            swap_alt_super: self.keymap.swap_alt_super,
            repeat: self.keymap.repeat,
            touchpad: self.touchpad,
            auto_disable_touchpad_on_mouse: self.auto_disable_touchpad_on_mouse,
            device_profiles: Vec::with_capacity(MAX_SAVED_PROFILES),
        };
        self.export_config_into(&mut out);
        out
    }

    /// Immutable reference to the keymap policy.
    pub const fn keymap(&self) -> &KeymapPolicy {
        &self.keymap
    }

    /// Mutable reference to the keymap policy.
    pub const fn keymap_mut(&mut self) -> &mut KeymapPolicy {
        &mut self.keymap
    }

    /// Immutable reference to the touchpad policy.
    pub const fn touchpad(&self) -> &TouchpadPolicy {
        &self.touchpad
    }

    /// Updates touchpad calibration & DWT settings (clamping bounds safely).
    pub fn set_touchpad_policy(&mut self, policy: TouchpadPolicy) {
        self.touchpad = policy.sanitized();
    }

    /// Returns current DWT and palm-edge suppression telemetry.
    pub const fn palm_state(&self) -> &PalmRejectionState {
        &self.palm
    }

    /// Current focused target window/container.
    pub const fn active_focus(&self) -> FocusTargetId {
        self.active_focus
    }

    /// Returns whether auto-disabling laptop touchpads when an external mouse connects is enabled.
    pub const fn auto_disable_touchpad_on_mouse(&self) -> bool {
        self.auto_disable_touchpad_on_mouse
    }

    /// Configures automatic touchpad disable when an external mouse is attached (flushing held state).
    pub fn set_auto_disable_touchpad_on_mouse_into(
        &mut self,
        enabled: bool,
        emit: &mut impl FnMut(SyntheticRelease),
    ) -> usize {
        self.auto_disable_touchpad_on_mouse = enabled;
        self.reconcile_touchpad_auto_state(emit)
    }

    /// Connects a new device cleanly, applying saved pointer calibration and auto-touchpad policy.
    pub fn connect_device_into(
        &mut self,
        mut dev: InputDevice,
        emit: &mut impl FnMut(SyntheticRelease),
    ) -> Result<(), &'static str> {
        if self.find_slot(dev.id).is_some() {
            return Err("device already connected");
        }
        let free_mask = !self.active_mask;
        if free_mask == 0 {
            return Err("input device registry full");
        }
        let free = free_mask.trailing_zeros() as usize;

        dev.battery_pct = dev.battery_pct.map(|p| p.min(100));
        dev.pointer_profile = self
            .lookup_saved_profile(dev.id, dev.vendor_id, dev.product_id, dev.class)
            .unwrap_or(dev.pointer_profile)
            .sanitized();
        let user_disabled = dev.status == DeviceStatus::Disabled;
        if dev.status == DeviceStatus::Disconnected {
            dev.status = DeviceStatus::Active;
        }

        let slot = &mut self.slots[free];
        slot.device = dev;
        slot.user_disabled = user_disabled;
        slot.layout_toggle_down = false;
        slot.frac_x_milli = 0;
        slot.frac_y_milli = 0;
        slot.frac_sv_milli = 0;
        slot.frac_sh_milli = 0;
        self.active_mask |= 1u16 << free;
        self.refresh_slot_masks(free);

        let _ = self.reconcile_touchpad_auto_state(emit);
        Ok(())
    }

    /// Convenience wrapper connecting a device and returning any synthetic releases caused by
    /// auto-disabling an already-active touchpad.
    pub fn connect_device(
        &mut self,
        dev: InputDevice,
    ) -> Result<Vec<SyntheticRelease>, &'static str> {
        let mut released = Vec::new();
        self.connect_device_into(dev, &mut |ev| released.push(ev))?;
        Ok(released)
    }

    /// Disconnects `id`, zero-allocation emitting synthetic releases for every held key/button.
    pub fn disconnect_device_into(
        &mut self,
        id: DeviceId,
        emit: &mut impl FnMut(SyntheticRelease),
    ) -> Result<usize, &'static str> {
        let idx = self.find_slot(id).ok_or("device not connected")?;
        let mut released = self.slots[idx].flush_all_held(emit);
        self.slots[idx].device = DeviceSlot::EMPTY_DEVICE;
        self.slots[idx].user_disabled = false;
        self.slots[idx].layout_toggle_down = false;
        self.slots[idx].frac_x_milli = 0;
        self.slots[idx].frac_y_milli = 0;
        self.slots[idx].frac_sv_milli = 0;
        self.slots[idx].frac_sh_milli = 0;
        self.active_mask &= !(1u16 << idx);
        self.refresh_slot_masks(idx);
        if usize::from(self.last_slot) == idx {
            self.last_slot = MAX_DEVICES as u8;
        }
        released += self.reconcile_touchpad_auto_state(emit);
        Ok(released)
    }

    /// Convenience wrapper disconnecting `id` and returning all flushed synthetic releases.
    pub fn disconnect_device(
        &mut self,
        id: DeviceId,
    ) -> Result<Vec<SyntheticRelease>, &'static str> {
        let mut released = Vec::new();
        self.disconnect_device_into(id, &mut |ev| released.push(ev))?;
        Ok(released)
    }

    /// Enables or disables `id`, flushing all held keys/buttons when disabled.
    pub fn set_device_enabled_into(
        &mut self,
        id: DeviceId,
        enabled: bool,
        emit: &mut impl FnMut(SyntheticRelease),
    ) -> Result<usize, &'static str> {
        let idx = self.find_slot(id).ok_or("device not connected")?;
        self.slots[idx].user_disabled = !enabled;
        let mut released = 0usize;
        if enabled {
            self.slots[idx].device.status = DeviceStatus::Active;
            self.refresh_slot_masks(idx);
            released += self.reconcile_touchpad_auto_state(emit);
        } else {
            released += self.slots[idx].flush_all_held(emit);
            self.slots[idx].device.status = DeviceStatus::Disabled;
            self.refresh_slot_masks(idx);
            released += self.reconcile_touchpad_auto_state(emit);
        }
        Ok(released)
    }

    /// Updates wireless battery telemetry (`0..=100` clamped).
    pub fn update_battery(
        &mut self,
        id: DeviceId,
        battery_pct: Option<u8>,
    ) -> Result<(), &'static str> {
        let idx = self.find_slot(id).ok_or("device not connected")?;
        self.slots[idx].device.battery_pct = battery_pct.map(|p| p.min(100));
        Ok(())
    }

    /// Updates pointer calibration profile for connected device `id` (and remembers it).
    pub fn set_pointer_profile(
        &mut self,
        id: DeviceId,
        profile: PointerProfile,
    ) -> Result<(), &'static str> {
        let idx = self.find_slot(id).ok_or("device not connected")?;
        let sanitized = profile.sanitized();
        self.slots[idx].device.pointer_profile = sanitized;
        let dev = self.slots[idx].device;
        self.save_profile(SavedDeviceProfile {
            id: dev.id,
            bus: dev.bus,
            class: dev.class,
            vendor_id: dev.vendor_id,
            product_id: dev.product_id,
            profile: sanitized,
        });
        Ok(())
    }

    /// Looks up live device descriptor by `id`.
    pub fn device(&self, id: DeviceId) -> Option<&InputDevice> {
        let idx = self.find_slot(id)?;
        Some(&self.slots[idx].device)
    }

    /// Total count of connected input devices.
    #[inline]
    pub fn connected_count(&self) -> usize {
        self.active_mask.count_ones() as usize
    }

    /// Returns total held keys + held buttons summed across all connected devices.
    pub fn total_held_count(&self) -> usize {
        let mut total = 0usize;
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let slot = &self.slots[idx];
            total += (slot.held_keys[0].count_ones()
                + slot.held_keys[1].count_ones()
                + slot.held_keys[2].count_ones()
                + slot.held_keys[3].count_ones()
                + slot.held_buttons.count_ones()) as usize;
        }
        total
    }

    /// Revokes focus from `target`, flushing synthetic release events for all held keys/buttons bound to it.
    pub fn revoke_focus_into(
        &mut self,
        target: FocusTargetId,
        emit: &mut impl FnMut(SyntheticRelease),
    ) -> usize {
        let mut released = 0usize;
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            released += self.slots[idx].flush_for_target(target, emit);
        }
        released
    }

    /// Switches focus to `new_target` (revoking held inputs from the old focus target first, zero-alloc).
    pub fn set_focus_into(
        &mut self,
        new_target: FocusTargetId,
        emit: &mut impl FnMut(SyntheticRelease),
    ) -> usize {
        let old = self.active_focus;
        let released = if old != new_target {
            self.revoke_focus_into(old, emit)
        } else {
            0
        };
        self.active_focus = new_target;
        released
    }

    /// Notifies the engine that `target` window closed, releasing held keys and clearing per-window layout.
    pub fn close_window_into(
        &mut self,
        target: FocusTargetId,
        emit: &mut impl FnMut(SyntheticRelease),
    ) -> usize {
        let released = self.revoke_focus_into(target, emit);
        self.keymap.clear_window_binding(target);
        if self.active_focus == target {
            self.active_focus = FocusTargetId::DESKTOP;
        }
        released
    }

    /// Processes a raw keyboard event (`0` heap allocations on hot path).
    pub fn process_key_event(&mut self, ev: RawKeyEvent) -> ProcessedKeyEvent {
        let cur_target = self.active_focus;
        let Some(idx) = self.find_slot(ev.device_id) else {
            return ProcessedKeyEvent {
                status: KeyProcessStatus::Ignored,
                target: cur_target,
                logical_usage: ev.usage,
                pressed: ev.pressed,
                active_layout: self.keymap.active_layout_for(cur_target),
            };
        };
        self.last_slot = idx as u8;
        let slot = &self.slots[idx];
        if slot.device.class != InputClass::Keyboard || slot.device.status != DeviceStatus::Active {
            return ProcessedKeyEvent {
                status: KeyProcessStatus::Ignored,
                target: cur_target,
                logical_usage: ev.usage,
                pressed: ev.pressed,
                active_layout: self.keymap.active_layout_for(cur_target),
            };
        }

        if ev.usage == 0 {
            return ProcessedKeyEvent {
                status: KeyProcessStatus::Ignored,
                target: cur_target,
                logical_usage: 0,
                pressed: ev.pressed,
                active_layout: self.keymap.active_layout_for(cur_target),
            };
        }

        if ev.usage == hid_usage::CAPS_LOCK
            && self.keymap.caps_lock_mode == CapsLockMode::LayoutToggle
        {
            if ev.pressed && !self.slots[idx].layout_toggle_down {
                self.slots[idx].layout_toggle_down = true;
                let layout = self.keymap.next_layout(cur_target);
                return ProcessedKeyEvent {
                    status: KeyProcessStatus::LayoutToggled,
                    target: cur_target,
                    logical_usage: 0,
                    pressed: false,
                    active_layout: layout,
                };
            }
            if !ev.pressed {
                self.slots[idx].layout_toggle_down = false;
            }
            return ProcessedKeyEvent {
                status: KeyProcessStatus::Ignored,
                target: cur_target,
                logical_usage: 0,
                pressed: false,
                active_layout: self.keymap.active_layout_for(cur_target),
            };
        }

        if !ev.pressed {
            if !self.slots[idx].is_key_held(ev.usage) {
                return ProcessedKeyEvent {
                    status: KeyProcessStatus::Ignored,
                    target: cur_target,
                    logical_usage: ev.usage,
                    pressed: false,
                    active_layout: self.keymap.active_layout_for(cur_target),
                };
            }
            let logical = self.slots[idx].physical_to_logical_key[ev.usage as usize];
            let original_target = self.slots[idx].key_targets[ev.usage as usize];
            self.slots[idx].set_key_held(ev.usage, false, 0, FocusTargetId::DESKTOP);
            return ProcessedKeyEvent {
                status: KeyProcessStatus::Forwarded,
                target: original_target,
                logical_usage: logical,
                pressed: false,
                active_layout: self.keymap.active_layout_for(original_target),
            };
        }

        let logical = self.map_logical_key(ev.usage);
        self.slots[idx].set_key_held(ev.usage, true, logical, cur_target);
        if !is_modifier_usage(logical) {
            self.palm.record_typing(ev.timestamp_ms);
        }

        ProcessedKeyEvent {
            status: KeyProcessStatus::Forwarded,
            target: cur_target,
            logical_usage: logical,
            pressed: true,
            active_layout: self.keymap.active_layout_for(cur_target),
        }
    }

    /// Processes a raw mouse, touchpad, or VR pointer event (`0` heap allocations on hot path).
    pub fn process_pointer_event(&mut self, ev: RawPointerEvent) -> ProcessedPointerEvent {
        let cur_target = self.active_focus;
        let Some(idx) = self.find_slot(ev.device_id) else {
            return disabled_pointer_out(cur_target, PointerEventStatus::IgnoredDeviceDisabled);
        };
        self.last_slot = idx as u8;
        let (class, status, prof) = {
            let dev = &self.slots[idx].device;
            (dev.class, dev.status, dev.pointer_profile)
        };
        if status != DeviceStatus::Active {
            return disabled_pointer_out(cur_target, PointerEventStatus::IgnoredDeviceDisabled);
        }

        // Release an already-held physical button cleanly even if DWT/palm edge triggers mid-drag.
        let released_btn = match ev.button {
            Some((phys_btn, false)) if self.slots[idx].is_button_held(phys_btn) => {
                let logical_btn = self.slots[idx].physical_to_logical_btn[phys_btn as usize];
                let orig_target = self.slots[idx].button_targets[phys_btn as usize];
                self.slots[idx].set_button_held(phys_btn, false, 0, FocusTargetId::DESKTOP);
                Some((orig_target, logical_btn))
            }
            _ => None,
        };

        let is_touchpad = class == InputClass::Touchpad;
        if is_touchpad {
            let margin = self.touchpad.edge_palm_margin_pct;
            let in_edge_margin = margin > 0
                && ev
                    .surface_pos_pct
                    .is_some_and(|(x_pct, _)| x_pct < margin || x_pct > 100 - margin);
            let in_dwt = !in_edge_margin
                && self.touchpad.dwt_enabled
                && self
                    .palm
                    .is_dwt_active(ev.timestamp_ms, self.touchpad.dwt_window_ms);
            if (in_edge_margin || in_dwt) && !self.any_shortcut_modifier_held() {
                if in_edge_margin {
                    self.palm.edge_suppressed_events += 1;
                } else {
                    self.palm.suppressed_events += 1;
                }
                self.slots[idx].frac_x_milli = 0;
                self.slots[idx].frac_y_milli = 0;
                if let Some((orig_target, logical_btn)) = released_btn {
                    return ProcessedPointerEvent {
                        status: PointerEventStatus::Forwarded,
                        target: orig_target,
                        dx: 0,
                        dy: 0,
                        scroll_v: 0,
                        scroll_h: 0,
                        button: Some((logical_btn, false)),
                        three_finger_swipe: false,
                    };
                }
                return disabled_pointer_out(
                    cur_target,
                    if in_edge_margin {
                        PointerEventStatus::SuppressedPalmEdge
                    } else {
                        PointerEventStatus::SuppressedDwt
                    },
                );
            }
        }

        let button_out = if let Some((_orig_target, logical_btn)) = released_btn {
            Some((logical_btn, false))
        } else if let Some((phys_btn, true)) = ev.button {
            let logical = map_handedness(phys_btn, prof.left_handed);
            self.slots[idx].set_button_held(phys_btn, true, logical, cur_target);
            Some((logical, true))
        } else if ev.button.is_some() {
            // Spurious release for an unheld or already-flushed button: do not double-release.
            None
        } else if is_touchpad && ev.is_tap {
            let phys = match ev.finger_count {
                1 if self.touchpad.tap_to_click => Some(pointer_button::PRIMARY),
                2 if self.touchpad.two_finger_right_click => Some(pointer_button::SECONDARY),
                _ => None,
            };
            phys.map(|p| (map_handedness(p, prof.left_handed), true))
        } else {
            None
        };

        let (dx, dy) = scale_motion(&mut self.slots[idx], prof, ev.dx, ev.dy);
        let raw_sv = if is_touchpad && self.touchpad.natural_scroll {
            ev.scroll_v.saturating_neg()
        } else {
            ev.scroll_v
        };
        let raw_sh = if is_touchpad && self.touchpad.natural_scroll {
            ev.scroll_h.saturating_neg()
        } else {
            ev.scroll_h
        };
        let (scroll_v, scroll_h) = scale_scroll(&mut self.slots[idx], prof, raw_sv, raw_sh);
        let three_finger_swipe =
            is_touchpad && ev.is_three_finger_swipe && self.touchpad.three_finger_swipe;

        ProcessedPointerEvent {
            status: PointerEventStatus::Forwarded,
            target: released_btn.map_or(cur_target, |(t, _)| t),
            dx,
            dy,
            scroll_v,
            scroll_h,
            button: button_out,
            three_finger_swipe,
        }
    }

    /// Returns `true` when any active keyboard currently holds Ctrl, Alt, Shift, or Super.
    pub fn any_shortcut_modifier_held(&self) -> bool {
        // HID usages 0xE0..=0xE7 sit at held_keys[3] bits 32..=39; CAPS_LOCK (0x39) at word 0 bit 57.
        const SHORTCUT_MOD_MASK: u64 = 0xFFu64 << 32;
        const CAPS_LOCK_BIT: u64 = 1u64 << (hid_usage::CAPS_LOCK & 63);
        let mut kbs = self.keyboard_mask;
        while kbs != 0 {
            let idx = kbs.trailing_zeros() as usize;
            kbs &= kbs - 1;
            let slot = &self.slots[idx];
            if (slot.held_keys[3] & SHORTCUT_MOD_MASK) != 0
                || ((slot.held_keys[0] & CAPS_LOCK_BIT) != 0
                    && slot.physical_to_logical_key[hid_usage::CAPS_LOCK as usize]
                        == hid_usage::LEFT_CTRL)
            {
                return true;
            }
        }
        false
    }

    /// Serializes a compact status summary JSON directly into caller-owned `out` (`out.clear()` first)
    /// without allocating when `out` has sufficient capacity.
    pub fn status_json_into(&self, out: &mut String) {
        use crate::notices::push_u64_dec;
        out.clear();
        let active_layout = self.keymap.active_layout_for(self.active_focus);
        out.push_str("{\"connected_count\":");
        push_u64_dec(out, self.connected_count() as u64);
        out.push_str(",\"total_held\":");
        push_u64_dec(out, self.total_held_count() as u64);
        out.push_str(",\"active_focus\":");
        push_u64_dec(out, self.active_focus.0);
        out.push_str(",\"active_layout\":\"");
        out.push_str(active_layout.as_str());
        out.push_str("\",\"layout_scope\":\"");
        out.push_str(self.keymap.layout_scope.as_str());
        out.push_str("\",\"caps_lock_mode\":\"");
        out.push_str(self.keymap.caps_lock_mode.as_str());
        out.push_str("\",\"swap_alt_super\":");
        push_json_bool(out, self.keymap.swap_alt_super);
        out.push_str(",\"auto_disable_touchpad_on_mouse\":");
        push_json_bool(out, self.auto_disable_touchpad_on_mouse);
        out.push_str(",\"touchpad\":{\"tap_to_click\":");
        push_json_bool(out, self.touchpad.tap_to_click);
        out.push_str(",\"natural_scroll\":");
        push_json_bool(out, self.touchpad.natural_scroll);
        out.push_str(",\"two_finger_right_click\":");
        push_json_bool(out, self.touchpad.two_finger_right_click);
        out.push_str(",\"three_finger_swipe\":");
        push_json_bool(out, self.touchpad.three_finger_swipe);
        out.push_str(",\"edge_palm_margin_pct\":");
        push_u64_dec(out, u64::from(self.touchpad.edge_palm_margin_pct));
        out.push_str(",\"dwt_enabled\":");
        push_json_bool(out, self.touchpad.dwt_enabled);
        out.push_str(",\"dwt_window_ms\":");
        push_u64_dec(out, u64::from(self.touchpad.dwt_window_ms));
        out.push_str("},\"palm_state\":{\"suppressed_events\":");
        push_u64_dec(out, self.palm.suppressed_events);
        out.push_str(",\"edge_suppressed_events\":");
        push_u64_dec(out, self.palm.edge_suppressed_events);
        out.push_str("},\"layouts\":[");
        for (i, code) in self.keymap.layouts().iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(code.as_str());
            out.push('"');
        }
        out.push_str("],\"devices\":[");
        let mut first = true;
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if !first {
                out.push(',');
            }
            first = false;
            let dev = &self.slots[idx].device;
            out.push_str("{\"id\":");
            push_u64_dec(out, u64::from(dev.id.0));
            out.push_str(",\"bus\":\"");
            out.push_str(dev.bus.as_str());
            out.push_str("\",\"class\":\"");
            out.push_str(dev.class.as_str());
            out.push_str("\",\"label\":");
            push_json_str(out, dev.label.as_str());
            out.push_str(",\"status\":\"");
            out.push_str(dev.status.as_str());
            out.push_str("\",\"accel\":\"");
            out.push_str(dev.pointer_profile.accel_profile.as_str());
            out.push_str("\",\"sensitivity_pct\":");
            push_u64_dec(out, u64::from(dev.pointer_profile.sensitivity_pct));
            out.push_str(",\"left_handed\":");
            push_json_bool(out, dev.pointer_profile.left_handed);
            out.push('}');
        }
        out.push_str("]}\n");
    }

    /// Serializes a compact status summary JSON (used by `GET /input/policy/status`).
    pub fn status_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        self.status_json_into(&mut out);
        out
    }

    fn refresh_slot_masks(&mut self, idx: usize) {
        let bit = 1u16 << idx;
        if (self.active_mask & bit) == 0 {
            self.keyboard_mask &= !bit;
            self.active_mouse_mask &= !bit;
            self.touchpad_mask &= !bit;
            return;
        }
        let dev = &self.slots[idx].device;
        if dev.class == InputClass::Keyboard {
            self.keyboard_mask |= bit;
        } else {
            self.keyboard_mask &= !bit;
        }
        if dev.class == InputClass::Mouse && dev.status == DeviceStatus::Active {
            self.active_mouse_mask |= bit;
        } else {
            self.active_mouse_mask &= !bit;
        }
        if dev.class == InputClass::Touchpad {
            self.touchpad_mask |= bit;
        } else {
            self.touchpad_mask &= !bit;
        }
    }

    #[inline]
    fn find_slot(&self, id: DeviceId) -> Option<usize> {
        let hint = usize::from(self.last_slot);
        if hint < MAX_DEVICES
            && (self.active_mask & (1u16 << hint)) != 0
            && self.slots[hint].device.id == id
        {
            return Some(hint);
        }
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if self.slots[idx].device.id == id {
                return Some(idx);
            }
        }
        None
    }

    #[inline]
    const fn has_active_external_mouse(&self) -> bool {
        self.active_mouse_mask != 0
    }

    fn reconcile_touchpad_auto_state(&mut self, emit: &mut impl FnMut(SyntheticRelease)) -> usize {
        let should_suppress =
            self.auto_disable_touchpad_on_mouse && self.has_active_external_mouse();
        let mut released = 0usize;
        let mut tp_mask = self.touchpad_mask;
        while tp_mask != 0 {
            let idx = tp_mask.trailing_zeros() as usize;
            tp_mask &= tp_mask - 1;
            if self.slots[idx].user_disabled {
                self.slots[idx].device.status = DeviceStatus::Disabled;
                continue;
            }
            if should_suppress {
                if self.slots[idx].device.status == DeviceStatus::Active {
                    released += self.slots[idx].flush_all_held(emit);
                    self.slots[idx].device.status = DeviceStatus::AutoDisabled;
                }
            } else if self.slots[idx].device.status == DeviceStatus::AutoDisabled {
                self.slots[idx].device.status = DeviceStatus::Active;
            }
        }
        released
    }

    fn lookup_saved_profile(
        &self,
        id: DeviceId,
        vendor_id: u16,
        product_id: u16,
        class: InputClass,
    ) -> Option<PointerProfile> {
        self.saved_profiles
            .iter()
            .flatten()
            .find(|p| {
                p.id == id
                    || (p.vendor_id != 0
                        && p.vendor_id == vendor_id
                        && p.product_id == product_id
                        && p.class == class)
            })
            .map(|p| p.profile)
    }

    fn save_profile(&mut self, saved: SavedDeviceProfile) {
        for existing in self.saved_profiles.iter_mut().flatten() {
            if existing.id == saved.id
                || (saved.vendor_id != 0
                    && existing.vendor_id == saved.vendor_id
                    && existing.product_id == saved.product_id
                    && existing.class == saved.class)
            {
                *existing = saved;
                return;
            }
        }
        for slot in &mut self.saved_profiles {
            if slot.is_none() {
                *slot = Some(saved);
                return;
            }
        }
    }

    const fn map_logical_key(&self, raw_usage: u8) -> u8 {
        let mut mapped = if raw_usage == hid_usage::CAPS_LOCK {
            match self.keymap.caps_lock_mode {
                CapsLockMode::CapsLock => hid_usage::CAPS_LOCK,
                CapsLockMode::Escape => hid_usage::ESCAPE,
                CapsLockMode::Control => hid_usage::LEFT_CTRL,
                CapsLockMode::LayoutToggle => hid_usage::CAPS_LOCK,
            }
        } else {
            raw_usage
        };
        if self.keymap.swap_alt_super {
            mapped = match mapped {
                hid_usage::LEFT_ALT => hid_usage::LEFT_SUPER,
                hid_usage::LEFT_SUPER => hid_usage::LEFT_ALT,
                hid_usage::RIGHT_ALT => hid_usage::RIGHT_SUPER,
                hid_usage::RIGHT_SUPER => hid_usage::RIGHT_ALT,
                other => other,
            };
        }
        mapped
    }
}

/// Runs a concise selftest exercising hotplug release guarantees, DWT, layouts, and `CRNINP01`.
pub fn run_selftest() -> (bool, String) {
    let mut eng = InputPolicyEngine::new();
    let _ = eng
        .keymap_mut()
        .set_layouts(&[LayoutCode::US, LayoutCode::RU]);
    let kb = DeviceId(1);
    let tp = DeviceId(2);
    let ms = DeviceId(3);
    let _ = eng.connect_device(InputDevice::new(
        kb,
        InputBus::Ps2,
        InputClass::Keyboard,
        DeviceLabel::new("internal-kb"),
        0x0001,
        0x0001,
    ));
    let _ = eng.connect_device(InputDevice::new(
        tp,
        InputBus::I2cHid,
        InputClass::Touchpad,
        DeviceLabel::new("synaptics-tp"),
        0x06CB,
        0xCD64,
    ));
    let _ = eng.connect_device(InputDevice::new(
        ms,
        InputBus::UsbHid,
        InputClass::Mouse,
        DeviceLabel::new("usb-mouse"),
        0x046D,
        0xC092,
    ));

    // Press non-modifier 'A' (0x04) at t=1000ms -> suppresses touchpad within 250ms, NOT mouse.
    let _ = eng.process_key_event(RawKeyEvent {
        device_id: kb,
        usage: 0x04,
        pressed: true,
        timestamp_ms: 1000,
    });
    let tp_dwt = eng.process_pointer_event(RawPointerEvent {
        device_id: tp,
        dx: 12,
        dy: -8,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 1,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: Some((50, 50)),
        timestamp_ms: 1120,
    });
    let ms_ok = eng.process_pointer_event(RawPointerEvent {
        device_id: ms,
        dx: 12,
        dy: -8,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        finger_count: 0,
        is_tap: false,
        is_three_finger_swipe: false,
        surface_pos_pct: None,
        timestamp_ms: 1120,
    });
    let mut stuck_released = 0usize;
    let _ = eng.disconnect_device_into(kb, &mut |_| stuck_released += 1);

    let cfg = eng.export_config();
    let encoded = cfg.encode().unwrap_or_default();
    let crc_ok = InputPolicyConfig::decode(&encoded).is_ok();
    let mut tampered = encoded;
    if let Some(last) = tampered.last_mut() {
        *last ^= 0x5A;
    }
    let reject_ok = InputPolicyConfig::decode(&tampered).is_err();

    let dwt_suppressed = tp_dwt.status == PointerEventStatus::SuppressedDwt;
    let mouse_forwarded = ms_ok.status == PointerEventStatus::Forwarded;
    let passed = dwt_suppressed
        && mouse_forwarded
        && stuck_released == 1
        && eng.total_held_count() == 0
        && crc_ok
        && reject_ok;
    let mut json = String::with_capacity(160);
    json.push_str("{\"ok\":");
    push_json_bool(&mut json, passed);
    json.push_str(",\"passed\":");
    push_json_bool(&mut json, passed);
    json.push_str(",\"dwt_suppressed\":");
    push_json_bool(&mut json, dwt_suppressed);
    json.push_str(",\"mouse_forwarded\":");
    push_json_bool(&mut json, mouse_forwarded);
    json.push_str(",\"released_stuck\":");
    crate::notices::push_u64_dec(&mut json, stuck_released as u64);
    json.push_str(",\"crninp01_ok\":");
    push_json_bool(&mut json, crc_ok);
    json.push_str(",\"corrupt_rejected\":");
    push_json_bool(&mut json, reject_ok);
    json.push_str("}\n");
    (passed, json)
}

#[inline]
fn push_json_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
const fn clamp_u16(val: u16, lo: u16, hi: u16) -> u16 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

#[inline]
const fn is_modifier_usage(usage: u8) -> bool {
    usage >= hid_usage::LEFT_CTRL && usage <= hid_usage::RIGHT_SUPER
}

#[inline]
const fn map_handedness(btn: u8, left_handed: bool) -> u8 {
    if !left_handed {
        return btn;
    }
    match btn {
        pointer_button::PRIMARY => pointer_button::SECONDARY,
        pointer_button::SECONDARY => pointer_button::PRIMARY,
        other => other,
    }
}

#[inline]
fn disabled_pointer_out(
    target: FocusTargetId,
    status: PointerEventStatus,
) -> ProcessedPointerEvent {
    ProcessedPointerEvent {
        status,
        target,
        dx: 0,
        dy: 0,
        scroll_v: 0,
        scroll_h: 0,
        button: None,
        three_finger_swipe: false,
    }
}

fn scale_motion(slot: &mut DeviceSlot, prof: PointerProfile, dx: i32, dy: i32) -> (i32, i32) {
    if dx == 0 && dy == 0 {
        return (0, 0);
    }
    let curve_milli: i64 = match prof.accel_profile {
        AccelProfile::FlatGaming => 1000,
        AccelProfile::AdaptiveDesktop => {
            let mag = dx.unsigned_abs().saturating_add(dy.unsigned_abs());
            if mag <= 2 {
                750
            } else if mag <= 6 {
                1000
            } else if mag <= 14 {
                1350
            } else {
                1850
            }
        }
    };
    let gain_milli = (curve_milli * (prof.sensitivity_pct as i64)) / 100;
    let out_x = step_accum(&mut slot.frac_x_milli, (dx as i64) * gain_milli);
    let out_y = step_accum(&mut slot.frac_y_milli, (dy as i64) * gain_milli);
    (out_x, out_y)
}

fn scale_scroll(slot: &mut DeviceSlot, prof: PointerProfile, sv: i32, sh: i32) -> (i32, i32) {
    let gain_milli = (prof.scroll_scale_pct as i64) * 10;
    let out_sv = step_accum(&mut slot.frac_sv_milli, (sv as i64) * gain_milli);
    let out_sh = step_accum(&mut slot.frac_sh_milli, (sh as i64) * gain_milli);
    (out_sv, out_sh)
}

#[inline]
fn step_accum(acc: &mut i64, delta_milli: i64) -> i32 {
    let total = *acc + delta_milli;
    let whole = total / 1000;
    *acc = total - whole * 1000;
    whole.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

struct ConfigWireView<'a> {
    layouts: &'a [LayoutCode],
    active_index: usize,
    layout_scope: LayoutScope,
    caps_lock_mode: CapsLockMode,
    swap_alt_super: bool,
    repeat: KeyRepeatConfig,
    touchpad: TouchpadPolicy,
    auto_disable_touchpad_on_mouse: bool,
    device_profiles: &'a [SavedDeviceProfile],
}

impl<'a> ConfigWireView<'a> {
    fn emit_body(&self, mut sink: impl FnMut(&[u8])) {
        let tp = self.touchpad.sanitized();
        let rep = self.repeat.sanitized();
        let mut hdr = [0u8; 18];
        hdr[0..8].copy_from_slice(&INPUT_POLICY_MAGIC);
        hdr[8] = INPUT_POLICY_VERSION;
        hdr[9] = 0;
        hdr[10] = self.layouts.len() as u8;
        hdr[11] = self.active_index as u8;
        hdr[12] = self.layout_scope as u8;
        hdr[13] = self.caps_lock_mode as u8;
        hdr[14] = u8::from(self.swap_alt_super);
        hdr[15..17].copy_from_slice(&rep.delay_ms.to_le_bytes());
        hdr[17] = rep.rate_hz;
        sink(&hdr);
        for code in self.layouts {
            let mut lbuf = [0u8; 9];
            lbuf[0] = code.len;
            lbuf[1..9].copy_from_slice(&code.bytes);
            sink(&lbuf);
        }
        let tp_flags = u8::from(tp.tap_to_click)
            | (u8::from(tp.natural_scroll) << 1)
            | (u8::from(tp.two_finger_right_click) << 2)
            | (u8::from(tp.three_finger_swipe) << 3)
            | (u8::from(tp.dwt_enabled) << 4)
            | (u8::from(self.auto_disable_touchpad_on_mouse) << 5);
        let mut tp_buf = [0u8; 5];
        tp_buf[0] = tp_flags;
        tp_buf[1] = tp.edge_palm_margin_pct;
        tp_buf[2..4].copy_from_slice(&tp.dwt_window_ms.to_le_bytes());
        tp_buf[4] = self.device_profiles.len() as u8;
        sink(&tp_buf);
        for p in self.device_profiles {
            sink(&InputPolicyConfig::profile_bytes(p));
        }
    }

    fn crc32(&self) -> u32 {
        let mut crc = 0u32;
        self.emit_body(|chunk| {
            crc = crc32_ieee_update(crc, chunk);
        });
        crc
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        let exact = 27 + self.layouts.len() * 9 + self.device_profiles.len() * PROFILE_ENTRY_BYTES;
        out.clear();
        out.reserve(exact);
        self.emit_body(|chunk| out.extend_from_slice(chunk));
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(out.len(), exact);
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    let mut start = 0usize;
    for (i, &b) in s.as_bytes().iter().enumerate() {
        let rep = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0..=0x1f => Some(" "),
            _ => None,
        };
        if let Some(esc) = rep {
            if start < i {
                out.push_str(&s[start..i]);
            }
            out.push_str(esc);
            start = i + 1;
        }
    }
    if start < s.len() {
        out.push_str(&s[start..]);
    }
    out.push('"');
}
