use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{Display, Formatter};

use crate::block_volume::crc32_ieee;
use crate::focus_contract::{FocusSnapshot, RunId};
use crate::hotkeys::{
    HotkeyAction, HotkeyBinding, HotkeyChord, HotkeyModifiers, default_hotkeys, valid_hotkey_ident,
};

use super::owner::DesktopOwner;

/// Owner type alias for runtime global hotkey requests.
pub type HotkeyOwner = DesktopOwner;

/// Maximum active runtime hotkey registrations permitted per owner.
pub const MAX_RUNTIME_HOTKEYS_PER_OWNER: usize = 16;
/// Maximum runtime hotkey registrations permitted globally across all apps/services.
pub const MAX_RUNTIME_HOTKEYS_GLOBAL: usize = 64;
/// Maximum persisted explicit user overrides in [`UserHotkeyOverride`] stores.
pub const MAX_USER_OVERRIDES: usize = 64;
/// Header magic for encoded user hotkey override tables.
pub const OVERRIDE_STORE_MAGIC: &str = "CRNHKOV1";

/// Opaque monotonic identifier assigned to a runtime app hotkey registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RuntimeHotkeyId(pub u64);

/// Input specification for an application requesting a global keyboard shortcut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppHotkeyRequest {
    /// Per-owner stable binding identifier (`[A-Za-z0-9._:/-]`, `<= 64` bytes).
    pub binding_id: String,
    /// Action identifier routed back to the owner when triggered.
    pub action_id: String,
    /// Requested default trigger chord.
    pub chord: HotkeyChord,
    /// Whether this shortcut should still intercept when a guest container window is focused.
    pub intercept_in_guest: bool,
}

/// Identifies the winner that blocked a conflicting hotkey registration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotkeyConflictSource {
    /// Claimed by an effective OS-level system shortcut binding.
    SystemBinding {
        /// Binding ID in the system hotkey table.
        binding_id: String,
        /// Human-readable label of the winning system action.
        action_label: String,
    },
    /// Claimed by another active or user-preferred app runtime registration.
    AppBinding {
        /// Runtime registration identifier of the winning app shortcut.
        runtime_id: RuntimeHotkeyId,
        /// Owner key of the winning registration.
        owner_key: String,
        /// Binding ID of the winning registration.
        binding_id: String,
    },
}

/// Effective resolution state of a runtime app hotkey entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotkeyBindStatus {
    /// Shortcut is active using its app-requested chord with no conflicts.
    Active,
    /// Shortcut is active with user override precedence or custom user rebind.
    ActiveOverridden {
        /// Original chord requested by the app before the user override applied.
        original_chord: HotkeyChord,
    },
    /// Shortcut did not win precedence over `blocked_by` and will not dispatch.
    Conflicted {
        /// Binding that currently holds the effective shortcut chord.
        blocked_by: HotkeyConflictSource,
    },
}

/// Registered runtime hotkey tracked by [`GlobalHotkeyBroker`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppHotkeyBinding {
    /// Broker-allocated identifier.
    pub id: RuntimeHotkeyId,
    /// Authoritative owning application, guest launch, or service.
    pub owner: HotkeyOwner,
    /// Per-owner stable binding identifier.
    pub binding_id: String,
    /// Action identifier routed back on dispatch.
    pub action_id: String,
    /// Chord initially requested by the client.
    pub requested_chord: HotkeyChord,
    /// Effective chord after applying any persisted user override.
    pub effective_chord: HotkeyChord,
    /// Whether this binding intercepts keys while a guest container window is focused.
    pub intercept_in_guest: bool,
    /// Resolution state computed across system bindings, app registrations, and user overrides.
    pub status: HotkeyBindStatus,
}

/// Lightweight registration summary returned when registering an app shortcut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppHotkeyEntry {
    /// Allocated runtime identifier.
    pub id: RuntimeHotkeyId,
    /// Effective chord (including any user override).
    pub effective_chord: HotkeyChord,
    /// Effective active/conflicted status.
    pub status: HotkeyBindStatus,
}

impl AppHotkeyEntry {
    /// Returns `true` when this registration currently wins dispatch on its effective chord.
    pub const fn is_active(&self) -> bool {
        !matches!(self.status, HotkeyBindStatus::Conflicted { .. })
    }
}

/// Persisted user preference granting a specific app binding a custom chord and/or precedence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserHotkeyOverride {
    /// Stable owner key returned by [`DesktopOwner::stable_key`].
    pub stable_owner_key: String,
    /// Target binding identifier within that owner.
    pub binding_id: String,
    /// User-chosen chord taking precedence over conflicts (never overrides OS security chords).
    pub chord: HotkeyChord,
    /// Optional explicit override for guest-focus interception.
    pub intercept_in_guest: Option<bool>,
}

/// Diagnostic row describing one active conflict in the effective global shortcut table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotkeyConflictDiagnostic {
    /// Kind of the shadowed binding (`"system"` or `"app"`).
    pub shadowed_kind: &'static str,
    /// Binding identifier of the shadowed entry.
    pub shadowed_id: String,
    /// Owner key when the shadowed entry belongs to an app.
    pub shadowed_owner_key: Option<String>,
    /// Conflicting effective chord.
    pub chord: HotkeyChord,
    /// Winning source holding effective dispatch rights.
    pub winner: HotkeyConflictSource,
}

/// Unified table view combining effective system bindings and app-registered hotkeys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotkeySnapshotEntry {
    /// Kind (`"system"` or `"app"`).
    pub kind: &'static str,
    /// Identifier (`binding.id` for system, `binding_id` for apps).
    pub binding_id: String,
    /// Owner key for app shortcuts, `"system"` for OS bindings.
    pub owner_key: String,
    /// Effective chord currently evaluated on keypress.
    pub chord: HotkeyChord,
    /// Human-readable label or action identifier.
    pub action: String,
    /// Whether this entry intercepts inside focused guest windows.
    pub intercept_in_guest: bool,
    /// Whether this entry currently wins dispatch on its chord.
    pub active: bool,
    /// Whether this binding is protected as an un-hijackable OS security chord.
    pub security_reserved: bool,
    /// Conflict source if `active == false`.
    pub blocked_by: Option<HotkeyConflictSource>,
}

/// Result returned when resolving a physical keypress against the global shortcut table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotkeyDispatchTarget {
    /// Handled by a system binding (`default_hotkeys()` / `CRANCFG.DAT`).
    System(HotkeyBinding),
    /// Routed back to the owning app or service runtime hotkey handler.
    App {
        /// Runtime registration identifier.
        runtime_id: RuntimeHotkeyId,
        /// Authoritative owner.
        owner: HotkeyOwner,
        /// Per-owner binding identifier.
        binding_id: String,
        /// Action identifier to deliver to the owner.
        action_id: String,
        /// Effective triggered chord.
        chord: HotkeyChord,
        /// Effective guest interception setting.
        intercept_in_guest: bool,
    },
}

/// Error returned when validating or mutating global hotkey registrations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotkeyError {
    /// Attempted to claim or override an OS-reserved security chord.
    ReservedSecurityChord(String),
    /// Attempted to capture an unmodified typing, navigation, or Escape key globally.
    UnsafeUnmodifiedKey(String),
    /// Malformed binding, action, or owner identifier.
    InvalidIdentifier(&'static str),
    /// Invalid or malformed chord specification.
    InvalidChord(&'static str),
    /// Per-owner or global runtime hotkey limit exceeded.
    QuotaExceeded(&'static str),
    /// Caller does not own the referenced [`RuntimeHotkeyId`].
    ForeignOwner,
    /// No runtime hotkey exists with the given [`RuntimeHotkeyId`].
    NotFound(RuntimeHotkeyId),
}

impl Display for HotkeyError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ReservedSecurityChord(reason) => {
                write!(f, "reserved OS security chord: {reason}")
            }
            Self::UnsafeUnmodifiedKey(key) => {
                write!(
                    f,
                    "unmodified key '{key}' cannot be captured as a global hotkey"
                )
            }
            Self::InvalidIdentifier(msg) | Self::InvalidChord(msg) | Self::QuotaExceeded(msg) => {
                write!(f, "{msg}")
            }
            Self::ForeignOwner => write!(f, "caller does not own target runtime hotkey"),
            Self::NotFound(id) => write!(f, "runtime hotkey {} not found", id.0),
        }
    }
}

/// Returns `true` when `chord` uses zero modifiers on a regular typing/navigation/Escape key.
pub fn is_unsafe_unmodified_key(chord: &HotkeyChord) -> bool {
    is_unsafe_unmodified_key_parts(chord.mods, &chord.key)
}

#[inline]
fn is_unsafe_unmodified_key_parts(mods: HotkeyModifiers, key: &str) -> bool {
    if mods != HotkeyModifiers::none() {
        return false;
    }
    !matches!(
        key,
        "printscreen"
            | "f1"
            | "f2"
            | "f3"
            | "f4"
            | "f5"
            | "f6"
            | "f7"
            | "f8"
            | "f9"
            | "f10"
            | "f11"
            | "f12"
            | "f13"
    )
}

fn is_vt_function_key(key: &str) -> bool {
    matches!(
        key,
        "f1" | "f2" | "f3" | "f4" | "f5" | "f6" | "f7" | "f8" | "f9" | "f10" | "f11" | "f12"
    )
}

#[inline]
fn reserved_security_reason_parts(
    m: HotkeyModifiers,
    key: &str,
    system_hotkeys: &[HotkeyBinding],
) -> Option<&'static str> {
    if m.ctrl && m.alt && !m.meta && key == "delete" {
        return Some("emergency session kill (Ctrl+Alt+Delete)");
    }
    if m.ctrl && m.alt && !m.meta && key == "backspace" {
        return Some("display escape reset (Ctrl+Alt+Backspace)");
    }
    if (m.ctrl && m.shift && key == "escape") || (m.meta && m.shift && key == "escape") {
        return Some("emergency force-quit escape");
    }
    if m.ctrl && m.alt && !m.shift && !m.meta && is_vt_function_key(key) {
        return Some("reserved VT/console escape");
    }
    if system_hotkeys
        .iter()
        .any(|b| b.action == HotkeyAction::LockScreen && b.chord.mods == m && b.chord.key == key)
    {
        return Some("reserved OS lock screen");
    }
    if m == (HotkeyModifiers {
        meta: true,
        ..HotkeyModifiers::none()
    }) && key == "l"
    {
        return Some("reserved OS lock screen (Super+L)");
    }
    None
}

/// Returns `Some(reason)` if `chord` is a protected OS security chord that no app may claim.
pub fn reserved_security_reason(
    chord: &HotkeyChord,
    system_hotkeys: &[HotkeyBinding],
) -> Option<&'static str> {
    reserved_security_reason_parts(chord.mods, &chord.key, system_hotkeys)
}

#[derive(Clone, Copy)]
enum CanonicalKey {
    Static(&'static str),
    AsciiLowerChar(u8),
}

fn canonicalize_hotkey_key_noalloc(raw: &str) -> Result<CanonicalKey, &'static str> {
    let t = raw.trim();
    if t.is_empty() {
        return Err("unsupported hotkey key");
    }
    if t.eq_ignore_ascii_case("printscreen")
        || t.eq_ignore_ascii_case("prtscr")
        || t.eq_ignore_ascii_case("prtsc")
        || t.eq_ignore_ascii_case("sysrq")
    {
        return Ok(CanonicalKey::Static("printscreen"));
    }
    if t.eq_ignore_ascii_case("space") {
        return Ok(CanonicalKey::Static("space"));
    }
    if t.eq_ignore_ascii_case("tab") {
        return Ok(CanonicalKey::Static("tab"));
    }
    if t.eq_ignore_ascii_case("enter") || t.eq_ignore_ascii_case("return") {
        return Ok(CanonicalKey::Static("enter"));
    }
    if t.eq_ignore_ascii_case("escape") || t.eq_ignore_ascii_case("esc") {
        return Ok(CanonicalKey::Static("escape"));
    }
    if t.eq_ignore_ascii_case("backspace") {
        return Ok(CanonicalKey::Static("backspace"));
    }
    if t.eq_ignore_ascii_case("delete") || t.eq_ignore_ascii_case("del") {
        return Ok(CanonicalKey::Static("delete"));
    }
    if t.eq_ignore_ascii_case("home") {
        return Ok(CanonicalKey::Static("home"));
    }
    if t.eq_ignore_ascii_case("end") {
        return Ok(CanonicalKey::Static("end"));
    }
    if t.eq_ignore_ascii_case("pageup") || t.eq_ignore_ascii_case("pgup") {
        return Ok(CanonicalKey::Static("pageup"));
    }
    if t.eq_ignore_ascii_case("pagedown") || t.eq_ignore_ascii_case("pgdn") {
        return Ok(CanonicalKey::Static("pagedown"));
    }
    for tok in [
        "up", "down", "left", "right", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10",
        "f11", "f12", "f13",
    ] {
        if t.eq_ignore_ascii_case(tok) {
            return Ok(CanonicalKey::Static(tok));
        }
    }
    if t.len() == 1 && t.as_bytes()[0].is_ascii_alphanumeric() {
        return Ok(CanonicalKey::AsciiLowerChar(
            t.as_bytes()[0].to_ascii_lowercase(),
        ));
    }
    Err("unsupported hotkey key")
}

fn write_validated_chord_wire_into(
    out: &mut String,
    chord: &HotkeyChord,
) -> Result<(), &'static str> {
    let key = canonicalize_hotkey_key_noalloc(&chord.key)?;
    for (held, label) in [
        (chord.mods.ctrl, "ctrl+"),
        (chord.mods.alt, "alt+"),
        (chord.mods.shift, "shift+"),
        (chord.mods.meta, "meta+"),
    ] {
        if held {
            out.push_str(label);
        }
    }
    match key {
        CanonicalKey::Static(s) => out.push_str(s),
        CanonicalKey::AsciiLowerChar(b) => out.push(b as char),
    }
    Ok(())
}

fn parse_chord_noalloc_key(raw: &str) -> Result<(HotkeyModifiers, CanonicalKey), &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty hotkey chord");
    }
    let mut mods = HotkeyModifiers::none();
    let mut key: Option<CanonicalKey> = None;
    for part in trimmed.split('+') {
        let p = part.trim();
        if p.eq_ignore_ascii_case("ctrl") || p.eq_ignore_ascii_case("control") {
            mods.ctrl = true;
        } else if p.eq_ignore_ascii_case("alt")
            || p.eq_ignore_ascii_case("opt")
            || p.eq_ignore_ascii_case("option")
        {
            mods.alt = true;
        } else if p.eq_ignore_ascii_case("shift") {
            mods.shift = true;
        } else if p.eq_ignore_ascii_case("meta")
            || p.eq_ignore_ascii_case("super")
            || p.eq_ignore_ascii_case("win")
            || p.eq_ignore_ascii_case("cmd")
        {
            mods.meta = true;
        } else if p.is_empty() {
            return Err("empty hotkey token");
        } else {
            if key.is_some() {
                return Err("multiple primary keys in hotkey chord");
            }
            key = Some(canonicalize_hotkey_key_noalloc(p)?);
        }
    }
    let Some(key) = key else {
        return Err("hotkey chord missing key");
    };
    Ok((mods, key))
}

#[inline]
fn canonical_key_as_str(key: CanonicalKey, byte_buf: &mut [u8; 1]) -> &str {
    match key {
        CanonicalKey::Static(s) => s,
        CanonicalKey::AsciiLowerChar(b) => {
            byte_buf[0] = b;
            core::str::from_utf8(byte_buf).unwrap_or("")
        }
    }
}

fn push_u32_hex8(out: &mut String, val: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = [
        HEX[((val >> 28) & 0xf) as usize],
        HEX[((val >> 24) & 0xf) as usize],
        HEX[((val >> 20) & 0xf) as usize],
        HEX[((val >> 16) & 0xf) as usize],
        HEX[((val >> 12) & 0xf) as usize],
        HEX[((val >> 8) & 0xf) as usize],
        HEX[((val >> 4) & 0xf) as usize],
        HEX[(val & 0xf) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

impl UserHotkeyOverride {
    /// Encodes `overrides` into `out` reusing `body_scratch` and `out` capacity with zero
    /// intermediate allocations.
    pub fn encode_into(
        overrides: &[Self],
        body_scratch: &mut String,
        out: &mut String,
    ) -> Result<(), HotkeyError> {
        encode_overrides_into(overrides, body_scratch, out)
    }

    /// Decodes and security-validates a persisted override store into `out`, reusing existing
    /// vector and string capacities for zero heap allocations on steady-state reloads.
    pub fn decode_into(
        raw: &str,
        system_hotkeys: &[HotkeyBinding],
        out: &mut Vec<Self>,
    ) -> Result<(), HotkeyError> {
        decode_overrides_into(raw, system_hotkeys, out)
    }
}

fn encode_overrides_into(
    overrides: &[UserHotkeyOverride],
    body_scratch: &mut String,
    out: &mut String,
) -> Result<(), HotkeyError> {
    if overrides.len() > MAX_USER_OVERRIDES {
        return Err(HotkeyError::QuotaExceeded("too many user hotkey overrides"));
    }
    body_scratch.clear();
    let want_body = overrides.len() * 64;
    if body_scratch.capacity() < want_body {
        body_scratch.reserve(want_body - body_scratch.capacity());
    }
    for (i, ov) in overrides.iter().enumerate() {
        if !valid_hotkey_ident(&ov.stable_owner_key) || !valid_hotkey_ident(&ov.binding_id) {
            return Err(HotkeyError::InvalidIdentifier(
                "invalid override owner or binding_id",
            ));
        }
        if overrides[..i].iter().any(|prev| {
            prev.stable_owner_key == ov.stable_owner_key && prev.binding_id == ov.binding_id
        }) {
            return Err(HotkeyError::InvalidIdentifier("duplicate override entry"));
        }
        body_scratch.push_str(&ov.stable_owner_key);
        body_scratch.push('|');
        body_scratch.push_str(&ov.binding_id);
        body_scratch.push('|');
        write_validated_chord_wire_into(body_scratch, &ov.chord)
            .map_err(HotkeyError::InvalidChord)?;
        body_scratch.push('|');
        body_scratch.push_str(match ov.intercept_in_guest {
            Some(true) => "on",
            Some(false) => "off",
            None => "inherit",
        });
        body_scratch.push('\n');
    }
    let crc = crc32_ieee(body_scratch.as_bytes());
    out.clear();
    let want_out = OVERRIDE_STORE_MAGIC.len() + 16 + body_scratch.len();
    if out.capacity() < want_out {
        out.reserve(want_out - out.capacity());
    }
    out.push_str(OVERRIDE_STORE_MAGIC);
    out.push_str("\ncrc32=");
    push_u32_hex8(out, crc);
    out.push('\n');
    out.push_str(body_scratch);
    Ok(())
}

/// Encodes user hotkey overrides into a deterministic, CRC32-authenticated text store.
pub fn encode_overrides(overrides: &[UserHotkeyOverride]) -> Result<String, HotkeyError> {
    let mut body_scratch = String::with_capacity(overrides.len() * 64);
    let mut out = String::with_capacity(OVERRIDE_STORE_MAGIC.len() + 16 + overrides.len() * 64);
    encode_overrides_into(overrides, &mut body_scratch, &mut out)?;
    Ok(out)
}

fn decode_overrides_into(
    raw: &str,
    system_hotkeys: &[HotkeyBinding],
    out: &mut Vec<UserHotkeyOverride>,
) -> Result<(), HotkeyError> {
    let res = (|| -> Result<usize, HotkeyError> {
        let mut lines = raw.lines();
        let Some(magic) = lines.next() else {
            return Err(HotkeyError::InvalidChord("empty hotkey override store"));
        };
        if magic != OVERRIDE_STORE_MAGIC {
            return Err(HotkeyError::InvalidChord("bad hotkey override magic"));
        }
        let Some(crc_line) = lines.next() else {
            return Err(HotkeyError::InvalidChord("missing hotkey override crc32"));
        };
        let Some(crc_hex) = crc_line.strip_prefix("crc32=") else {
            return Err(HotkeyError::InvalidChord("malformed crc32 header"));
        };
        let expected_crc = u32::from_str_radix(crc_hex, 16)
            .map_err(|_| HotkeyError::InvalidChord("bad crc32 hex"))?;
        let body_start = raw
            .find('\n')
            .and_then(|i| raw[i + 1..].find('\n').map(|j| i + 1 + j + 1))
            .unwrap_or(raw.len());
        let actual_crc = crc32_ieee(&raw.as_bytes()[body_start..]);
        if actual_crc != expected_crc {
            return Err(HotkeyError::InvalidChord(
                "corrupted hotkey override checksum",
            ));
        }

        let mut count = 0usize;
        for line in lines {
            if line.is_empty() {
                continue;
            }
            if count >= MAX_USER_OVERRIDES {
                return Err(HotkeyError::QuotaExceeded(
                    "user hotkey override count exceeded",
                ));
            }
            let mut parts = line.split('|');
            let stable_owner_key = parts
                .next()
                .filter(|s| valid_hotkey_ident(s))
                .ok_or(HotkeyError::InvalidIdentifier("bad override owner key"))?;
            let binding_id = parts
                .next()
                .filter(|s| valid_hotkey_ident(s))
                .ok_or(HotkeyError::InvalidIdentifier("bad override binding_id"))?;
            let chord_raw = parts
                .next()
                .ok_or(HotkeyError::InvalidChord("missing override chord"))?;
            let guest_raw = parts
                .next()
                .ok_or(HotkeyError::InvalidChord("missing override guest flag"))?;
            if parts.next().is_some() {
                return Err(HotkeyError::InvalidChord("unexpected override fields"));
            }
            let (mods, parsed_key) =
                parse_chord_noalloc_key(chord_raw).map_err(HotkeyError::InvalidChord)?;
            let mut byte_buf = [0u8; 1];
            let key_str = canonical_key_as_str(parsed_key, &mut byte_buf);
            if is_unsafe_unmodified_key_parts(mods, key_str) {
                return Err(HotkeyError::UnsafeUnmodifiedKey(String::from(key_str)));
            }
            if let Some(reason) = reserved_security_reason_parts(mods, key_str, system_hotkeys) {
                return Err(HotkeyError::ReservedSecurityChord(String::from(reason)));
            }
            let intercept_in_guest = match guest_raw {
                "on" => Some(true),
                "off" => Some(false),
                "inherit" => None,
                _ => return Err(HotkeyError::InvalidChord("invalid guest intercept token")),
            };
            if out[..count]
                .iter()
                .any(|o| o.stable_owner_key == stable_owner_key && o.binding_id == binding_id)
            {
                return Err(HotkeyError::InvalidIdentifier("duplicate override entry"));
            }
            if count < out.len() {
                let slot = &mut out[count];
                slot.stable_owner_key.clear();
                slot.stable_owner_key.push_str(stable_owner_key);
                slot.binding_id.clear();
                slot.binding_id.push_str(binding_id);
                slot.chord.mods = mods;
                slot.chord.key.clear();
                slot.chord.key.push_str(key_str);
                slot.intercept_in_guest = intercept_in_guest;
            } else {
                out.push(UserHotkeyOverride {
                    stable_owner_key: String::from(stable_owner_key),
                    binding_id: String::from(binding_id),
                    chord: HotkeyChord {
                        mods,
                        key: String::from(key_str),
                    },
                    intercept_in_guest,
                });
            }
            count += 1;
        }
        Ok(count)
    })();
    match res {
        Ok(count) => {
            out.truncate(count);
            Ok(())
        }
        Err(err) => {
            out.clear();
            Err(err)
        }
    }
}

/// Decodes and security-validates a persisted [`UserHotkeyOverride`] store.
pub fn decode_overrides(
    raw: &str,
    system_hotkeys: &[HotkeyBinding],
) -> Result<Vec<UserHotkeyOverride>, HotkeyError> {
    let mut out = Vec::new();
    decode_overrides_into(raw, system_hotkeys, &mut out)?;
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WinnerRef {
    System(usize),
    App(usize),
}

#[derive(Clone, Copy, Debug)]
struct DispatchSlot {
    mods_bits: u8,
    priority: u8,
    order: u32,
    key_hash: u64,
    target: WinnerRef,
}

#[derive(Clone, Debug, Default)]
struct RecomputeScratch {
    has_override: Vec<bool>,
    winners: Vec<WinnerRef>,
    winner_table: Vec<u32>,
    sys_winner: Vec<usize>,
    app_winner: Vec<usize>,
    winner_sources: Vec<Option<HotkeyConflictSource>>,
}

/// Brokers system and application global hotkeys with security gating, conflict
/// detection, explicit user override precedence, and deterministic exit cleanup.
#[derive(Clone, Debug)]
pub struct GlobalHotkeyBroker {
    next_id: u64,
    system_hotkeys: Vec<HotkeyBinding>,
    app_hotkeys: Vec<AppHotkeyBinding>,
    user_overrides: Vec<UserHotkeyOverride>,
    system_shadowed_by: Vec<Option<HotkeyConflictSource>>,
    system_security_reserved: Vec<bool>,
    active_mods_mask: u16,
    dispatch_index: Vec<DispatchSlot>,
    scratch: RecomputeScratch,
}

impl Default for GlobalHotkeyBroker {
    fn default() -> Self {
        Self::new(default_hotkeys())
    }
}

impl GlobalHotkeyBroker {
    /// Creates a broker seeded with `system_hotkeys`.
    pub fn new(system_hotkeys: Vec<HotkeyBinding>) -> Self {
        let mut broker = Self {
            next_id: 1,
            system_hotkeys,
            app_hotkeys: Vec::new(),
            user_overrides: Vec::new(),
            system_shadowed_by: Vec::new(),
            system_security_reserved: Vec::new(),
            active_mods_mask: 0,
            dispatch_index: Vec::new(),
            scratch: RecomputeScratch::default(),
        };
        broker.recompute();
        broker
    }

    /// Replaces the OS system hotkey list (e.g. after a `CRANCFG.DAT` change) and recomputes.
    pub fn set_system_hotkeys(&mut self, system_hotkeys: Vec<HotkeyBinding>) {
        self.system_hotkeys = system_hotkeys;
        self.recompute();
    }

    /// Returns the currently registered app hotkeys.
    pub fn app_hotkeys(&self) -> &[AppHotkeyBinding] {
        &self.app_hotkeys
    }

    /// Returns persisted user overrides.
    pub fn user_overrides(&self) -> &[UserHotkeyOverride] {
        &self.user_overrides
    }

    fn validate_app_chord(&self, chord: &HotkeyChord) -> Result<(), HotkeyError> {
        if is_unsafe_unmodified_key(chord) {
            return Err(HotkeyError::UnsafeUnmodifiedKey(chord.key.clone()));
        }
        if let Some(reason) = reserved_security_reason(chord, &self.system_hotkeys) {
            return Err(HotkeyError::ReservedSecurityChord(String::from(reason)));
        }
        Ok(())
    }

    /// Installs or updates an explicit user override, rejecting OS security chords fail-closed.
    pub fn set_user_override(&mut self, ov: UserHotkeyOverride) -> Result<(), HotkeyError> {
        if !valid_hotkey_ident(&ov.stable_owner_key) || !valid_hotkey_ident(&ov.binding_id) {
            return Err(HotkeyError::InvalidIdentifier(
                "invalid override owner or binding_id",
            ));
        }
        self.validate_app_chord(&ov.chord)?;
        if let Some(existing) = self.user_overrides.iter_mut().find(|cur| {
            cur.stable_owner_key == ov.stable_owner_key && cur.binding_id == ov.binding_id
        }) {
            *existing = ov;
        } else {
            if self.user_overrides.len() >= MAX_USER_OVERRIDES {
                return Err(HotkeyError::QuotaExceeded(
                    "user hotkey override limit exceeded",
                ));
            }
            self.user_overrides.push(ov);
        }
        self.recompute();
        Ok(())
    }

    /// Clears a user override for `(stable_owner_key, binding_id)`.
    pub fn clear_user_override(&mut self, stable_owner_key: &str, binding_id: &str) -> bool {
        let before = self.user_overrides.len();
        self.user_overrides
            .retain(|o| !(o.stable_owner_key == stable_owner_key && o.binding_id == binding_id));
        let changed = self.user_overrides.len() != before;
        if changed {
            self.recompute();
        }
        changed
    }

    /// Replaces the user override store cleanly after validating every entry.
    pub fn load_overrides(
        &mut self,
        overrides: Vec<UserHotkeyOverride>,
    ) -> Result<(), HotkeyError> {
        if overrides.len() > MAX_USER_OVERRIDES {
            return Err(HotkeyError::QuotaExceeded(
                "user hotkey override limit exceeded",
            ));
        }
        for (i, ov) in overrides.iter().enumerate() {
            if !valid_hotkey_ident(&ov.stable_owner_key) || !valid_hotkey_ident(&ov.binding_id) {
                return Err(HotkeyError::InvalidIdentifier(
                    "invalid override owner or binding_id",
                ));
            }
            self.validate_app_chord(&ov.chord)?;
            if overrides[..i].iter().any(|prev| {
                prev.stable_owner_key == ov.stable_owner_key && prev.binding_id == ov.binding_id
            }) {
                return Err(HotkeyError::InvalidIdentifier("duplicate override entry"));
            }
        }
        self.user_overrides = overrides;
        self.recompute();
        Ok(())
    }

    /// Registers or updates an application global hotkey request.
    ///
    /// Reserved OS security chords and bare unmodified keys are rejected fail-closed. Non-security
    /// conflicts are detected deterministically without displacing earlier winners unless the user
    /// configured an explicit [`UserHotkeyOverride`].
    pub fn register_app_hotkey(
        &mut self,
        owner: HotkeyOwner,
        req: AppHotkeyRequest,
    ) -> Result<AppHotkeyEntry, HotkeyError> {
        owner.validate().map_err(HotkeyError::InvalidIdentifier)?;
        if !valid_hotkey_ident(&req.binding_id) || !valid_hotkey_ident(&req.action_id) {
            return Err(HotkeyError::InvalidIdentifier(
                "invalid hotkey binding_id or action_id",
            ));
        }
        self.validate_app_chord(&req.chord)?;

        if let Some(pos) = self
            .app_hotkeys
            .iter()
            .position(|e| e.owner == owner && e.binding_id == req.binding_id)
        {
            let id = self.app_hotkeys[pos].id;
            self.app_hotkeys[pos].action_id = req.action_id;
            self.app_hotkeys[pos].requested_chord = req.chord;
            self.app_hotkeys[pos].intercept_in_guest = req.intercept_in_guest;
            self.recompute();
            let updated = &self.app_hotkeys[pos];
            return Ok(AppHotkeyEntry {
                id,
                effective_chord: updated.effective_chord.clone(),
                status: updated.status.clone(),
            });
        }

        let owner_count = self.app_hotkeys.iter().filter(|e| e.owner == owner).count();
        if owner_count >= MAX_RUNTIME_HOTKEYS_PER_OWNER {
            return Err(HotkeyError::QuotaExceeded(
                "per-owner hotkey limit exceeded",
            ));
        }
        if self.app_hotkeys.len() >= MAX_RUNTIME_HOTKEYS_GLOBAL {
            return Err(HotkeyError::QuotaExceeded(
                "global runtime hotkey limit exceeded",
            ));
        }

        let override_match = self.user_overrides.iter().find(|o| {
            owner.matches_stable_key(&o.stable_owner_key) && o.binding_id == req.binding_id
        });
        let effective_chord = override_match.map_or_else(|| req.chord.clone(), |o| o.chord.clone());
        let effective_guest = override_match
            .and_then(|o| o.intercept_in_guest)
            .unwrap_or(req.intercept_in_guest);

        let id = RuntimeHotkeyId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.app_hotkeys.push(AppHotkeyBinding {
            id,
            owner,
            binding_id: req.binding_id,
            action_id: req.action_id,
            requested_chord: req.chord,
            effective_chord,
            intercept_in_guest: effective_guest,
            status: HotkeyBindStatus::Active,
        });
        self.recompute();
        let inserted = self
            .app_hotkeys
            .iter()
            .find(|e| e.id == id)
            .expect("inserted hotkey must exist");
        Ok(AppHotkeyEntry {
            id,
            effective_chord: inserted.effective_chord.clone(),
            status: inserted.status.clone(),
        })
    }

    /// Unregisters one runtime hotkey owned by `owner`. Rejects foreign callers.
    pub fn unregister(
        &mut self,
        owner: &HotkeyOwner,
        id: RuntimeHotkeyId,
    ) -> Result<(), HotkeyError> {
        let Some(pos) = self.app_hotkeys.iter().position(|e| e.id == id) else {
            return Err(HotkeyError::NotFound(id));
        };
        if &self.app_hotkeys[pos].owner != owner {
            return Err(HotkeyError::ForeignOwner);
        }
        self.app_hotkeys.remove(pos);
        self.recompute();
        Ok(())
    }

    /// Releases every runtime hotkey registered by `owner` on process or guest exit.
    pub fn reclaim_owner(&mut self, owner: &HotkeyOwner) -> usize {
        let before = self.app_hotkeys.len();
        self.app_hotkeys.retain(|e| &e.owner != owner);
        let removed = before - self.app_hotkeys.len();
        if removed > 0 {
            self.recompute();
        }
        removed
    }

    /// Releases every runtime hotkey belonging to native run `run_id`.
    pub fn reclaim_run(&mut self, run_id: RunId) -> usize {
        let before = self.app_hotkeys.len();
        self.app_hotkeys.retain(|e| !e.owner.matches_run(run_id));
        let removed = before - self.app_hotkeys.len();
        if removed > 0 {
            self.recompute();
        }
        removed
    }

    /// Releases every runtime hotkey owned by guest session `binding_id`.
    pub fn reclaim_guest_session(&mut self, binding_id: u64) -> usize {
        let before = self.app_hotkeys.len();
        self.app_hotkeys
            .retain(|e| !e.owner.matches_guest_binding(binding_id));
        let removed = before - self.app_hotkeys.len();
        if removed > 0 {
            self.recompute();
        }
        removed
    }

    fn recompute(&mut self) {
        let sys_len = self.system_hotkeys.len();
        let app_count = self.app_hotkeys.len();

        self.system_security_reserved.clear();
        self.system_security_reserved.resize(sys_len, false);
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            self.system_security_reserved[i] =
                reserved_security_reason(&sys.chord, &self.system_hotkeys).is_some();
        }

        self.system_shadowed_by.resize(sys_len, None);

        let scratch = &mut self.scratch;
        scratch.has_override.clear();
        scratch.has_override.resize(app_count, false);

        for (idx, entry) in self.app_hotkeys.iter_mut().enumerate() {
            if let Some(ov) = self.user_overrides.iter().find(|o| {
                entry.owner.matches_stable_key(&o.stable_owner_key)
                    && o.binding_id == entry.binding_id
            }) && !is_unsafe_unmodified_key(&ov.chord)
                && reserved_security_reason(&ov.chord, &self.system_hotkeys).is_none()
            {
                assign_chord_in_place(&mut entry.effective_chord, &ov.chord);
                if let Some(guest) = ov.intercept_in_guest {
                    entry.intercept_in_guest = guest;
                }
                scratch.has_override[idx] = true;
            } else {
                assign_chord_in_place(&mut entry.effective_chord, &entry.requested_chord);
            }
        }

        // Priority order per chord:
        // 1) Security-reserved OS bindings (unconditional winner)
        // 2) Explicit user-overridden app entries (earliest user override wins among overrides)
        // 3) Ordinary non-security OS system bindings (earliest wins)
        // 4) Ordinary app registrations (earliest wins)
        scratch.winners.clear();
        let table_cap = ((sys_len + app_count).saturating_mul(2))
            .max(16)
            .next_power_of_two();
        scratch.winner_table.clear();
        scratch.winner_table.resize(table_cap, u32::MAX);
        scratch.sys_winner.clear();
        scratch.sys_winner.resize(sys_len, usize::MAX);
        scratch.app_winner.clear();
        scratch.app_winner.resize(app_count, usize::MAX);

        // Pass 1: Security-reserved OS system bindings.
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            if self.system_security_reserved[i] {
                let _ = intern_winner_slot(
                    &mut scratch.winners,
                    &mut scratch.winner_table,
                    &self.system_hotkeys,
                    &self.app_hotkeys,
                    &sys.chord,
                    WinnerRef::System(i),
                );
            }
        }

        // Pass 2: Explicit user-overridden app registrations.
        for (idx, entry) in self.app_hotkeys.iter().enumerate() {
            if !scratch.has_override[idx] {
                continue;
            }
            scratch.app_winner[idx] = intern_winner_slot(
                &mut scratch.winners,
                &mut scratch.winner_table,
                &self.system_hotkeys,
                &self.app_hotkeys,
                &entry.effective_chord,
                WinnerRef::App(idx),
            );
        }

        // Pass 3: Remaining non-security OS system bindings.
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            scratch.sys_winner[i] = intern_winner_slot(
                &mut scratch.winners,
                &mut scratch.winner_table,
                &self.system_hotkeys,
                &self.app_hotkeys,
                &sys.chord,
                WinnerRef::System(i),
            );
        }

        // Pass 4: Remaining ordinary app registrations.
        for (idx, entry) in self.app_hotkeys.iter().enumerate() {
            if scratch.has_override[idx] {
                continue;
            }
            scratch.app_winner[idx] = intern_winner_slot(
                &mut scratch.winners,
                &mut scratch.winner_table,
                &self.system_hotkeys,
                &self.app_hotkeys,
                &entry.effective_chord,
                WinnerRef::App(idx),
            );
        }

        scratch.winner_sources.clear();
        scratch.winner_sources.resize(scratch.winners.len(), None);

        for i in 0..sys_len {
            let w_slot = scratch.sys_winner[i];
            if !matches!(scratch.winners[w_slot], WinnerRef::System(wi) if wi == i) {
                let src = build_winner_source(
                    w_slot,
                    &scratch.winners,
                    &mut scratch.winner_sources,
                    &self.system_hotkeys,
                    &self.app_hotkeys,
                );
                if self.system_shadowed_by[i].as_ref() != Some(src) {
                    self.system_shadowed_by[i] = Some(src.clone());
                }
            } else if self.system_shadowed_by[i].is_some() {
                self.system_shadowed_by[i] = None;
            }
        }

        for idx in 0..app_count {
            let w_slot = scratch.app_winner[idx];
            if !matches!(scratch.winners[w_slot], WinnerRef::App(wi) if wi == idx) {
                build_winner_source(
                    w_slot,
                    &scratch.winners,
                    &mut scratch.winner_sources,
                    &self.system_hotkeys,
                    &self.app_hotkeys,
                );
            }
        }

        for (idx, entry) in self.app_hotkeys.iter_mut().enumerate() {
            let w_slot = scratch.app_winner[idx];
            match scratch.winners[w_slot] {
                WinnerRef::App(wi) if wi == idx => {
                    if scratch.has_override[idx] {
                        match &mut entry.status {
                            HotkeyBindStatus::ActiveOverridden { original_chord } => {
                                assign_chord_in_place(original_chord, &entry.requested_chord);
                            }
                            _ => {
                                entry.status = HotkeyBindStatus::ActiveOverridden {
                                    original_chord: entry.requested_chord.clone(),
                                };
                            }
                        }
                    } else if !matches!(entry.status, HotkeyBindStatus::Active) {
                        entry.status = HotkeyBindStatus::Active;
                    }
                }
                WinnerRef::System(_) | WinnerRef::App(_) => {
                    let src = scratch.winner_sources[w_slot]
                        .as_ref()
                        .expect("conflict winner materialized");
                    let already_matches = matches!(
                        &entry.status,
                        HotkeyBindStatus::Conflicted { blocked_by } if blocked_by == src
                    );
                    if !already_matches {
                        entry.status = HotkeyBindStatus::Conflicted {
                            blocked_by: src.clone(),
                        };
                    }
                }
            }
        }

        // Build O(1) modifier bitmask + sorted hash dispatch index from active winning entries.
        self.active_mods_mask = 0;
        self.dispatch_index.clear();
        for &winner in &scratch.winners {
            let (chord, priority, order) = match winner {
                WinnerRef::System(i) => (
                    &self.system_hotkeys[i].chord,
                    if self.system_security_reserved[i] {
                        0u8
                    } else {
                        2u8
                    },
                    i as u32,
                ),
                WinnerRef::App(i) => (&self.app_hotkeys[i].effective_chord, 1u8, i as u32),
            };
            let bits = mods_to_bits(chord.mods);
            self.active_mods_mask |= 1u16 << bits;
            self.dispatch_index.push(DispatchSlot {
                mods_bits: bits,
                priority,
                order,
                key_hash: fnv1a_ascii_lower(&chord.key),
                target: winner,
            });
        }
        self.dispatch_index
            .sort_unstable_by_key(|s| (s.mods_bits, s.key_hash, s.priority, s.order));
    }

    /// Evaluates `(mods, key)` against effective system + app hotkeys and [`FocusSnapshot`] with
    /// zero heap allocations, invoking either `on_system` or `on_app` for the winning binding.
    pub fn dispatch_with<R>(
        &self,
        mods: HotkeyModifiers,
        key: &str,
        snap: &FocusSnapshot,
        on_system: impl FnOnce(&HotkeyBinding) -> R,
        on_app: impl FnOnce(&AppHotkeyBinding) -> R,
    ) -> Option<R> {
        let bits = mods_to_bits(mods);
        if (self.active_mods_mask & (1u16 << bits)) == 0 {
            return None;
        }
        let key_hash = fnv1a_ascii_lower(key);
        let start = self
            .dispatch_index
            .partition_point(|s| (s.mods_bits, s.key_hash) < (bits, key_hash));
        let guest_active = snap.is_guest && !snap.has_host_popover;
        for slot in &self.dispatch_index[start..] {
            if slot.mods_bits != bits || slot.key_hash != key_hash {
                break;
            }
            match slot.target {
                WinnerRef::System(i) => {
                    let sys = &self.system_hotkeys[i];
                    if sys.chord.matches(mods, key) {
                        return (!guest_active || sys.intercept_in_guest).then(|| on_system(sys));
                    }
                }
                WinnerRef::App(i) => {
                    let entry = &self.app_hotkeys[i];
                    if entry.effective_chord.matches(mods, key) {
                        return (!guest_active || entry.intercept_in_guest).then(|| on_app(entry));
                    }
                }
            }
        }
        None
    }

    /// Evaluates `(mods, key)` against effective system + app hotkeys and [`FocusSnapshot`].
    pub fn dispatch(
        &self,
        mods: HotkeyModifiers,
        key: &str,
        snap: &FocusSnapshot,
    ) -> Option<HotkeyDispatchTarget> {
        self.dispatch_with(
            mods,
            key,
            snap,
            |sys| HotkeyDispatchTarget::System(sys.clone()),
            |entry| HotkeyDispatchTarget::App {
                runtime_id: entry.id,
                owner: entry.owner.clone(),
                binding_id: entry.binding_id.clone(),
                action_id: entry.action_id.clone(),
                chord: entry.effective_chord.clone(),
                intercept_in_guest: entry.intercept_in_guest,
            },
        )
    }

    /// Visits active conflict diagnostics `(shadowed_kind, shadowed_id, shadowed_owner, chord, winner)`
    /// with zero heap allocations.
    pub fn visit_conflicts(
        &self,
        mut visitor: impl FnMut(&str, &str, Option<&DesktopOwner>, &HotkeyChord, &HotkeyConflictSource),
    ) {
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            if let Some(winner) = &self.system_shadowed_by[i] {
                visitor("system", &sys.id, None, &sys.chord, winner);
            }
        }
        for entry in &self.app_hotkeys {
            if let HotkeyBindStatus::Conflicted { blocked_by } = &entry.status {
                visitor(
                    "app",
                    &entry.binding_id,
                    Some(&entry.owner),
                    &entry.effective_chord,
                    blocked_by,
                );
            }
        }
    }

    /// Populates `out` with all active conflict diagnostics, reusing existing `out` vector and
    /// nested string capacities for zero steady-state heap allocations.
    pub fn conflicts_into(&self, out: &mut Vec<HotkeyConflictDiagnostic>) {
        let mut pos = 0usize;
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            if let Some(winner) = &self.system_shadowed_by[i] {
                if let Some(dst) = out.get_mut(pos) {
                    dst.shadowed_kind = "system";
                    dst.shadowed_id.clear();
                    dst.shadowed_id.push_str(&sys.id);
                    dst.shadowed_owner_key = None;
                    assign_chord_in_place(&mut dst.chord, &sys.chord);
                    assign_conflict_source_in_place(&mut dst.winner, winner);
                } else {
                    out.push(HotkeyConflictDiagnostic {
                        shadowed_kind: "system",
                        shadowed_id: sys.id.clone(),
                        shadowed_owner_key: None,
                        chord: sys.chord.clone(),
                        winner: winner.clone(),
                    });
                }
                pos += 1;
            }
        }
        for entry in &self.app_hotkeys {
            if let HotkeyBindStatus::Conflicted { blocked_by } = &entry.status {
                if let Some(dst) = out.get_mut(pos) {
                    dst.shadowed_kind = "app";
                    dst.shadowed_id.clear();
                    dst.shadowed_id.push_str(&entry.binding_id);
                    if let Some(ref mut ok) = dst.shadowed_owner_key {
                        ok.clear();
                        entry.owner.write_owner_key(ok);
                    } else {
                        dst.shadowed_owner_key = Some(entry.owner.owner_key());
                    }
                    assign_chord_in_place(&mut dst.chord, &entry.effective_chord);
                    assign_conflict_source_in_place(&mut dst.winner, blocked_by);
                } else {
                    out.push(HotkeyConflictDiagnostic {
                        shadowed_kind: "app",
                        shadowed_id: entry.binding_id.clone(),
                        shadowed_owner_key: Some(entry.owner.owner_key()),
                        chord: entry.effective_chord.clone(),
                        winner: blocked_by.clone(),
                    });
                }
                pos += 1;
            }
        }
        out.truncate(pos);
    }

    /// Returns all active conflict diagnostics across system and app runtime bindings.
    pub fn conflicts(&self) -> Vec<HotkeyConflictDiagnostic> {
        let mut out = Vec::new();
        self.conflicts_into(&mut out);
        out
    }

    /// Visits every effective system hotkey entry by borrow with zero heap allocations.
    pub fn visit_system_snapshot(
        &self,
        mut visitor: impl FnMut(&HotkeyBinding, bool, Option<&HotkeyConflictSource>),
    ) {
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            visitor(
                sys,
                self.system_security_reserved[i],
                self.system_shadowed_by[i].as_ref(),
            );
        }
    }

    /// Visits every effective app hotkey entry by borrow with zero heap allocations.
    pub fn visit_app_snapshot(
        &self,
        mut visitor: impl FnMut(&AppHotkeyBinding, Option<&HotkeyConflictSource>),
    ) {
        for entry in &self.app_hotkeys {
            let blocked_by = match &entry.status {
                HotkeyBindStatus::Conflicted { blocked_by } => Some(blocked_by),
                HotkeyBindStatus::Active | HotkeyBindStatus::ActiveOverridden { .. } => None,
            };
            visitor(entry, blocked_by);
        }
    }

    /// Appends a compact JSON summary of effective system + app hotkeys into `out` without
    /// clearing `out` and with zero steady-state allocations when `out` has capacity.
    pub fn append_snapshot_json_into(&self, out: &mut String) {
        out.push('[');
        let mut first = true;
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            if !first {
                out.push(',');
            }
            first = false;
            let active = self.system_shadowed_by[i].is_none();
            out.push_str("{\"kind\":\"system\",\"binding_id\":\"");
            push_json_escaped(out, &sys.id);
            out.push_str("\",\"chord\":\"");
            push_chord_wire_unchecked(out, &sys.chord);
            out.push_str("\",\"active\":");
            out.push_str(if active { "true" } else { "false" });
            out.push_str(",\"security_reserved\":");
            out.push_str(if self.system_security_reserved[i] {
                "true"
            } else {
                "false"
            });
            out.push('}');
        }
        for entry in &self.app_hotkeys {
            if !first {
                out.push(',');
            }
            first = false;
            let active = !matches!(entry.status, HotkeyBindStatus::Conflicted { .. });
            out.push_str("{\"kind\":\"app\",\"binding_id\":\"");
            push_json_escaped(out, &entry.binding_id);
            out.push_str("\",\"chord\":\"");
            push_chord_wire_unchecked(out, &entry.effective_chord);
            out.push_str("\",\"active\":");
            out.push_str(if active { "true" } else { "false" });
            out.push_str(",\"security_reserved\":false}");
        }
        out.push(']');
    }

    /// Writes a compact JSON summary of effective system + app hotkeys into `out` after clearing it.
    pub fn write_snapshot_json_into(&self, out: &mut String) {
        out.clear();
        self.append_snapshot_json_into(out);
    }

    /// Populates `out` with the combined effective system + app hotkey table, reusing existing
    /// vector and per-entry string capacities for zero steady-state heap allocations.
    pub fn snapshot_into(&self, out: &mut Vec<HotkeySnapshotEntry>) {
        let total = self.system_hotkeys.len() + self.app_hotkeys.len();
        if out.capacity() < total {
            out.reserve(total - out.len());
        }
        let mut pos = 0usize;
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            let blocked = self.system_shadowed_by[i].as_ref();
            if let Some(dst) = out.get_mut(pos) {
                dst.kind = "system";
                dst.binding_id.clear();
                dst.binding_id.push_str(&sys.id);
                dst.owner_key.clear();
                dst.owner_key.push_str("system");
                assign_chord_in_place(&mut dst.chord, &sys.chord);
                dst.action.clear();
                sys.action.write_label_into(&mut dst.action);
                dst.intercept_in_guest = sys.intercept_in_guest;
                dst.active = blocked.is_none();
                dst.security_reserved = self.system_security_reserved[i];
                assign_opt_conflict_source_in_place(&mut dst.blocked_by, blocked);
            } else {
                out.push(HotkeySnapshotEntry {
                    kind: "system",
                    binding_id: sys.id.clone(),
                    owner_key: String::from("system"),
                    chord: sys.chord.clone(),
                    action: sys.action.label(),
                    intercept_in_guest: sys.intercept_in_guest,
                    active: blocked.is_none(),
                    security_reserved: self.system_security_reserved[i],
                    blocked_by: blocked.cloned(),
                });
            }
            pos += 1;
        }
        for entry in &self.app_hotkeys {
            let blocked = match &entry.status {
                HotkeyBindStatus::Conflicted { blocked_by } => Some(blocked_by),
                HotkeyBindStatus::Active | HotkeyBindStatus::ActiveOverridden { .. } => None,
            };
            if let Some(dst) = out.get_mut(pos) {
                dst.kind = "app";
                dst.binding_id.clear();
                dst.binding_id.push_str(&entry.binding_id);
                dst.owner_key.clear();
                entry.owner.write_owner_key(&mut dst.owner_key);
                assign_chord_in_place(&mut dst.chord, &entry.effective_chord);
                dst.action.clear();
                dst.action.push_str(&entry.action_id);
                dst.intercept_in_guest = entry.intercept_in_guest;
                dst.active = blocked.is_none();
                dst.security_reserved = false;
                assign_opt_conflict_source_in_place(&mut dst.blocked_by, blocked);
            } else {
                out.push(HotkeySnapshotEntry {
                    kind: "app",
                    binding_id: entry.binding_id.clone(),
                    owner_key: entry.owner.owner_key(),
                    chord: entry.effective_chord.clone(),
                    action: entry.action_id.clone(),
                    intercept_in_guest: entry.intercept_in_guest,
                    active: blocked.is_none(),
                    security_reserved: false,
                    blocked_by: blocked.cloned(),
                });
            }
            pos += 1;
        }
        out.truncate(pos);
    }

    /// Returns the combined effective system + app hotkey table for inspection and HTTP status.
    pub fn snapshot(&self) -> Vec<HotkeySnapshotEntry> {
        let mut out = Vec::with_capacity(self.system_hotkeys.len() + self.app_hotkeys.len());
        self.snapshot_into(&mut out);
        out
    }
}

#[inline]
const fn mods_to_bits(mods: HotkeyModifiers) -> u8 {
    (mods.ctrl as u8)
        | ((mods.alt as u8) << 1)
        | ((mods.shift as u8) << 2)
        | ((mods.meta as u8) << 3)
}

#[inline]
fn fnv1a_exact(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn fnv1a_ascii_lower(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s.as_bytes() {
        h ^= u64::from(b.to_ascii_lowercase());
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn assign_chord_in_place(dst: &mut HotkeyChord, src: &HotkeyChord) {
    dst.mods = src.mods;
    if dst.key != src.key {
        dst.key.clear();
        dst.key.push_str(&src.key);
    }
}

#[inline]
fn assign_conflict_source_in_place(dst: &mut HotkeyConflictSource, src: &HotkeyConflictSource) {
    match (dst, src) {
        (
            HotkeyConflictSource::SystemBinding {
                binding_id: d_id,
                action_label: d_lbl,
            },
            HotkeyConflictSource::SystemBinding {
                binding_id: s_id,
                action_label: s_lbl,
            },
        ) => {
            d_id.clear();
            d_id.push_str(s_id);
            d_lbl.clear();
            d_lbl.push_str(s_lbl);
        }
        (
            HotkeyConflictSource::AppBinding {
                runtime_id: d_rt,
                owner_key: d_own,
                binding_id: d_id,
            },
            HotkeyConflictSource::AppBinding {
                runtime_id: s_rt,
                owner_key: s_own,
                binding_id: s_id,
            },
        ) => {
            *d_rt = *s_rt;
            d_own.clear();
            d_own.push_str(s_own);
            d_id.clear();
            d_id.push_str(s_id);
        }
        (dst_slot, src_val) => *dst_slot = src_val.clone(),
    }
}

#[inline]
fn assign_opt_conflict_source_in_place(
    dst: &mut Option<HotkeyConflictSource>,
    src: Option<&HotkeyConflictSource>,
) {
    match (dst, src) {
        (Some(d), Some(s)) => assign_conflict_source_in_place(d, s),
        (slot, Some(s)) => *slot = Some(s.clone()),
        (slot, None) => *slot = None,
    }
}

#[inline]
fn winner_chord<'a>(
    w: WinnerRef,
    sys: &'a [HotkeyBinding],
    apps: &'a [AppHotkeyBinding],
) -> &'a HotkeyChord {
    match w {
        WinnerRef::System(i) => &sys[i].chord,
        WinnerRef::App(i) => &apps[i].effective_chord,
    }
}

#[inline]
fn intern_winner_slot(
    winners: &mut Vec<WinnerRef>,
    table: &mut [u32],
    sys: &[HotkeyBinding],
    apps: &[AppHotkeyBinding],
    chord: &HotkeyChord,
    candidate: WinnerRef,
) -> usize {
    let mask = table.len() - 1;
    let hash = fnv1a_exact(&chord.key)
        ^ (u64::from(mods_to_bits(chord.mods)).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut bucket = (hash as usize) & mask;
    loop {
        let entry = table[bucket];
        if entry == u32::MAX {
            let slot = winners.len();
            winners.push(candidate);
            table[bucket] = slot as u32;
            return slot;
        }
        let slot = entry as usize;
        let wc = winner_chord(winners[slot], sys, apps);
        if wc.mods == chord.mods && wc.key == chord.key {
            return slot;
        }
        bucket = (bucket + 1) & mask;
    }
}

fn push_json_escaped(out: &mut String, input: &str) {
    let bytes = input.as_bytes();
    let mut clean_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            0x00..=0x1F => " ",
            _ => continue,
        };
        out.push_str(&input[clean_start..i]);
        out.push_str(esc);
        clean_start = i + 1;
    }
    out.push_str(&input[clean_start..]);
}

fn push_chord_wire_unchecked(out: &mut String, chord: &HotkeyChord) {
    if write_validated_chord_wire_into(out, chord).is_err() {
        push_json_escaped(out, &chord.key);
    }
}

fn build_winner_source<'a>(
    slot: usize,
    winners: &[WinnerRef],
    cache: &'a mut [Option<HotkeyConflictSource>],
    sys: &[HotkeyBinding],
    apps: &[AppHotkeyBinding],
) -> &'a HotkeyConflictSource {
    if cache[slot].is_none() {
        let built = match winners[slot] {
            WinnerRef::System(si) => {
                let s = &sys[si];
                HotkeyConflictSource::SystemBinding {
                    binding_id: s.id.clone(),
                    action_label: s.action.label(),
                }
            }
            WinnerRef::App(ai) => {
                let a = &apps[ai];
                HotkeyConflictSource::AppBinding {
                    runtime_id: a.id,
                    owner_key: a.owner.owner_key(),
                    binding_id: a.binding_id.clone(),
                }
            }
        };
        cache[slot] = Some(built);
    }
    cache[slot].as_ref().expect("populated source")
}
