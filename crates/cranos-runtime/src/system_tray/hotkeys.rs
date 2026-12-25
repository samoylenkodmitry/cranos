use alloc::format;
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
    if chord.mods != HotkeyModifiers::none() {
        return false;
    }
    !matches!(
        chord.key.as_str(),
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

/// Returns `Some(reason)` if `chord` is a protected OS security chord that no app may claim.
pub fn reserved_security_reason(
    chord: &HotkeyChord,
    system_hotkeys: &[HotkeyBinding],
) -> Option<&'static str> {
    let m = chord.mods;
    if m.ctrl && m.alt && !m.meta && chord.key == "delete" {
        return Some("emergency session kill (Ctrl+Alt+Delete)");
    }
    if m.ctrl && m.alt && !m.meta && chord.key == "backspace" {
        return Some("display escape reset (Ctrl+Alt+Backspace)");
    }
    if (m.ctrl && m.shift && chord.key == "escape") || (m.meta && m.shift && chord.key == "escape")
    {
        return Some("emergency force-quit escape");
    }
    if m.ctrl && m.alt && !m.shift && !m.meta && is_vt_function_key(&chord.key) {
        return Some("reserved VT/console escape");
    }
    if system_hotkeys
        .iter()
        .any(|b| b.action == HotkeyAction::LockScreen && b.chord == *chord)
    {
        return Some("reserved OS lock screen");
    }
    if m == (HotkeyModifiers {
        meta: true,
        ..HotkeyModifiers::none()
    }) && chord.key == "l"
    {
        return Some("reserved OS lock screen (Super+L)");
    }
    None
}

/// Encodes user hotkey overrides into a deterministic, CRC32-authenticated text store.
pub fn encode_overrides(overrides: &[UserHotkeyOverride]) -> Result<String, HotkeyError> {
    if overrides.len() > MAX_USER_OVERRIDES {
        return Err(HotkeyError::QuotaExceeded("too many user hotkey overrides"));
    }
    let mut lines = String::new();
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
        let chord = ov.chord.encode().map_err(HotkeyError::InvalidChord)?;
        let guest = match ov.intercept_in_guest {
            Some(true) => "on",
            Some(false) => "off",
            None => "inherit",
        };
        lines.push_str(&format!(
            "{}|{}|{}|{}\n",
            ov.stable_owner_key, ov.binding_id, chord, guest
        ));
    }
    let crc = crc32_ieee(lines.as_bytes());
    Ok(format!("{OVERRIDE_STORE_MAGIC}\ncrc32={crc:08x}\n{lines}"))
}

/// Decodes and security-validates a persisted [`UserHotkeyOverride`] store.
pub fn decode_overrides(
    raw: &str,
    system_hotkeys: &[HotkeyBinding],
) -> Result<Vec<UserHotkeyOverride>, HotkeyError> {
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
    let expected_crc =
        u32::from_str_radix(crc_hex, 16).map_err(|_| HotkeyError::InvalidChord("bad crc32 hex"))?;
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

    let mut out = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if out.len() >= MAX_USER_OVERRIDES {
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
        let chord = HotkeyChord::parse(chord_raw).map_err(HotkeyError::InvalidChord)?;
        if is_unsafe_unmodified_key(&chord) {
            return Err(HotkeyError::UnsafeUnmodifiedKey(chord.key));
        }
        if let Some(reason) = reserved_security_reason(&chord, system_hotkeys) {
            return Err(HotkeyError::ReservedSecurityChord(String::from(reason)));
        }
        let intercept_in_guest = match guest_raw {
            "on" => Some(true),
            "off" => Some(false),
            "inherit" => None,
            _ => return Err(HotkeyError::InvalidChord("invalid guest intercept token")),
        };
        if out.iter().any(|o: &UserHotkeyOverride| {
            o.stable_owner_key == stable_owner_key && o.binding_id == binding_id
        }) {
            return Err(HotkeyError::InvalidIdentifier("duplicate override entry"));
        }
        out.push(UserHotkeyOverride {
            stable_owner_key: String::from(stable_owner_key),
            binding_id: String::from(binding_id),
            chord,
            intercept_in_guest,
        });
    }
    Ok(out)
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

        let stable = owner.stable_key();
        let override_match = self
            .user_overrides
            .iter()
            .find(|o| o.stable_owner_key == stable && o.binding_id == req.binding_id)
            .cloned();
        let effective_chord = override_match
            .as_ref()
            .map_or_else(|| req.chord.clone(), |o| o.chord.clone());
        let effective_guest = override_match
            .as_ref()
            .and_then(|o| o.intercept_in_guest)
            .unwrap_or(req.intercept_in_guest);

        if let Some(pos) = self
            .app_hotkeys
            .iter()
            .position(|e| e.owner == owner && e.binding_id == req.binding_id)
        {
            let id = self.app_hotkeys[pos].id;
            self.app_hotkeys[pos].action_id = req.action_id;
            self.app_hotkeys[pos].requested_chord = req.chord;
            self.app_hotkeys[pos].effective_chord = effective_chord;
            self.app_hotkeys[pos].intercept_in_guest = effective_guest;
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
        self.system_shadowed_by = alloc::vec![None; self.system_hotkeys.len()];
        let app_count = self.app_hotkeys.len();
        let mut has_override = alloc::vec![false; app_count];

        for (idx, entry) in self.app_hotkeys.iter_mut().enumerate() {
            let stable = entry.owner.stable_key();
            if let Some(ov) = self
                .user_overrides
                .iter()
                .find(|o| o.stable_owner_key == stable && o.binding_id == entry.binding_id)
                && !is_unsafe_unmodified_key(&ov.chord)
                && reserved_security_reason(&ov.chord, &self.system_hotkeys).is_none()
            {
                entry.effective_chord = ov.chord.clone();
                if let Some(guest) = ov.intercept_in_guest {
                    entry.intercept_in_guest = guest;
                }
                has_override[idx] = true;
            } else {
                entry.effective_chord = entry.requested_chord.clone();
            }
        }

        // Priority order per chord:
        // 1) Security-reserved OS bindings (unconditional winner)
        // 2) Explicit user-overridden app entries (earliest user override wins among overrides)
        // 3) Ordinary non-security OS system bindings (earliest wins)
        // 4) Ordinary app registrations (earliest wins)
        #[derive(Clone)]
        enum Winner {
            System(usize, HotkeyConflictSource),
            App(usize, HotkeyConflictSource),
        }

        let mut chord_winners: Vec<(HotkeyChord, Winner)> = Vec::new();

        // Pass 1: Security-reserved OS system bindings.
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            if reserved_security_reason(&sys.chord, &self.system_hotkeys).is_some()
                && !chord_winners.iter().any(|(c, _)| *c == sys.chord)
            {
                chord_winners.push((
                    sys.chord.clone(),
                    Winner::System(
                        i,
                        HotkeyConflictSource::SystemBinding {
                            binding_id: sys.id.clone(),
                            action_label: sys.action.label(),
                        },
                    ),
                ));
            }
        }

        // Pass 2: Explicit user-overridden app registrations.
        for (idx, entry) in self.app_hotkeys.iter().enumerate() {
            if !has_override[idx] {
                continue;
            }
            if !chord_winners
                .iter()
                .any(|(c, _)| *c == entry.effective_chord)
            {
                chord_winners.push((
                    entry.effective_chord.clone(),
                    Winner::App(
                        idx,
                        HotkeyConflictSource::AppBinding {
                            runtime_id: entry.id,
                            owner_key: entry.owner.owner_key(),
                            binding_id: entry.binding_id.clone(),
                        },
                    ),
                ));
            }
        }

        // Pass 3: Remaining non-security OS system bindings.
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            if !chord_winners.iter().any(|(c, _)| *c == sys.chord) {
                chord_winners.push((
                    sys.chord.clone(),
                    Winner::System(
                        i,
                        HotkeyConflictSource::SystemBinding {
                            binding_id: sys.id.clone(),
                            action_label: sys.action.label(),
                        },
                    ),
                ));
            }
        }

        // Pass 4: Remaining ordinary app registrations.
        for (idx, entry) in self.app_hotkeys.iter().enumerate() {
            if has_override[idx] {
                continue;
            }
            if !chord_winners
                .iter()
                .any(|(c, _)| *c == entry.effective_chord)
            {
                chord_winners.push((
                    entry.effective_chord.clone(),
                    Winner::App(
                        idx,
                        HotkeyConflictSource::AppBinding {
                            runtime_id: entry.id,
                            owner_key: entry.owner.owner_key(),
                            binding_id: entry.binding_id.clone(),
                        },
                    ),
                ));
            }
        }

        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            if let Some((_, winner)) = chord_winners.iter().find(|(c, _)| *c == sys.chord) {
                let is_self = matches!(winner, Winner::System(wi, _) if *wi == i);
                if !is_self {
                    let src = match winner {
                        Winner::System(_, s) | Winner::App(_, s) => s.clone(),
                    };
                    self.system_shadowed_by[i] = Some(src);
                }
            }
        }

        for (idx, entry) in self.app_hotkeys.iter_mut().enumerate() {
            let winner = chord_winners
                .iter()
                .find(|(c, _)| *c == entry.effective_chord)
                .map(|(_, w)| w);
            entry.status = match winner {
                Some(Winner::App(wi, _)) if *wi == idx => {
                    if has_override[idx] {
                        HotkeyBindStatus::ActiveOverridden {
                            original_chord: entry.requested_chord.clone(),
                        }
                    } else {
                        HotkeyBindStatus::Active
                    }
                }
                Some(Winner::System(_, src)) | Some(Winner::App(_, src)) => {
                    HotkeyBindStatus::Conflicted {
                        blocked_by: src.clone(),
                    }
                }
                None => HotkeyBindStatus::Active,
            };
        }
    }

    /// Evaluates `(mods, key)` against effective system + app hotkeys and [`FocusSnapshot`].
    pub fn dispatch(
        &self,
        mods: HotkeyModifiers,
        key: &str,
        snap: &FocusSnapshot,
    ) -> Option<HotkeyDispatchTarget> {
        let guest_active = snap.is_guest && !snap.has_host_popover;

        // Reserved OS security bindings always trigger first regardless of focus.
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            if self.system_shadowed_by[i].is_none()
                && reserved_security_reason(&sys.chord, &self.system_hotkeys).is_some()
                && sys.chord.matches(mods, key)
            {
                return (!guest_active || sys.intercept_in_guest)
                    .then(|| HotkeyDispatchTarget::System(sys.clone()));
            }
        }

        // Effective winning app bindings.
        for entry in &self.app_hotkeys {
            if !matches!(entry.status, HotkeyBindStatus::Conflicted { .. })
                && entry.effective_chord.matches(mods, key)
            {
                if guest_active && !entry.intercept_in_guest {
                    return None;
                }
                return Some(HotkeyDispatchTarget::App {
                    runtime_id: entry.id,
                    owner: entry.owner.clone(),
                    binding_id: entry.binding_id.clone(),
                    action_id: entry.action_id.clone(),
                    chord: entry.effective_chord.clone(),
                    intercept_in_guest: entry.intercept_in_guest,
                });
            }
        }

        // Active non-shadowed system bindings.
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            if self.system_shadowed_by[i].is_none() && sys.chord.matches(mods, key) {
                return (!guest_active || sys.intercept_in_guest)
                    .then(|| HotkeyDispatchTarget::System(sys.clone()));
            }
        }

        None
    }

    /// Returns all active conflict diagnostics across system and app runtime bindings.
    pub fn conflicts(&self) -> Vec<HotkeyConflictDiagnostic> {
        let mut out = Vec::new();
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            if let Some(winner) = &self.system_shadowed_by[i] {
                out.push(HotkeyConflictDiagnostic {
                    shadowed_kind: "system",
                    shadowed_id: sys.id.clone(),
                    shadowed_owner_key: None,
                    chord: sys.chord.clone(),
                    winner: winner.clone(),
                });
            }
        }
        for entry in &self.app_hotkeys {
            if let HotkeyBindStatus::Conflicted { blocked_by } = &entry.status {
                out.push(HotkeyConflictDiagnostic {
                    shadowed_kind: "app",
                    shadowed_id: entry.binding_id.clone(),
                    shadowed_owner_key: Some(entry.owner.owner_key()),
                    chord: entry.effective_chord.clone(),
                    winner: blocked_by.clone(),
                });
            }
        }
        out
    }

    /// Returns the combined effective system + app hotkey table for inspection and HTTP status.
    pub fn snapshot(&self) -> Vec<HotkeySnapshotEntry> {
        let mut out = Vec::with_capacity(self.system_hotkeys.len() + self.app_hotkeys.len());
        for (i, sys) in self.system_hotkeys.iter().enumerate() {
            let blocked_by = self.system_shadowed_by[i].clone();
            out.push(HotkeySnapshotEntry {
                kind: "system",
                binding_id: sys.id.clone(),
                owner_key: String::from("system"),
                chord: sys.chord.clone(),
                action: sys.action.label(),
                intercept_in_guest: sys.intercept_in_guest,
                active: blocked_by.is_none(),
                security_reserved: reserved_security_reason(&sys.chord, &self.system_hotkeys)
                    .is_some(),
                blocked_by,
            });
        }
        for entry in &self.app_hotkeys {
            let blocked_by = match &entry.status {
                HotkeyBindStatus::Conflicted { blocked_by } => Some(blocked_by.clone()),
                HotkeyBindStatus::Active | HotkeyBindStatus::ActiveOverridden { .. } => None,
            };
            out.push(HotkeySnapshotEntry {
                kind: "app",
                binding_id: entry.binding_id.clone(),
                owner_key: entry.owner.owner_key(),
                chord: entry.effective_chord.clone(),
                action: entry.action_id.clone(),
                intercept_in_guest: entry.intercept_in_guest,
                active: blocked_by.is_none(),
                security_reserved: false,
                blocked_by,
            });
        }
        out
    }
}
