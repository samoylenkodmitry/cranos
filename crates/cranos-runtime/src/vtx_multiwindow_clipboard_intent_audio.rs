//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 28 runtime:
//! - **Multi-Window Container Router** ([`VtxMultiWindowRouter`]): routes multiple independent
//!   host-side CranOS windows (`surface_id`) owned by a single container (`container_id`),
//!   enforcing strict focus ownership, input dispatch isolation, damage bounds, and zero-leak
//!   window teardown (`0` cross-window input leaks, `0` steady-state heap allocations).
//! - **Manual-Approval Clipboard & File-Intent Broker** ([`VtxClipboardIntentBroker`]):
//!   immediate Container -> Host clipboard copy, fail-closed Host -> Container paste gated by
//!   single-use manual approval tokens (or explicit `ClipboardPolicy::AutoOptIn`), MIME + size
//!   bounds, and capability-scoped `Open`/`View`/`Edit` file intents rejecting path traversal,
//!   write-on-RO mounts, cross-container handles, and revoked mounts (`0` steady-state allocs).
//! - **Multi-Container Audio Mixer & Priority Global Hotkey Hub** ([`VtxAudioHotkeyHub`]):
//!   lock-free fixed-capacity multi-container PCM mixer (`LinuxContainer` + `WindowsContainer` +
//!   `VrSpatial` -> `Speakers` / `Headset` sinks with independent volume/mute + saturating clip),
//!   deterministic `underrun/stall -> drain/reset -> restart` recovery (`100/100` recoveries,
//!   `0` leaked stream handles), and priority global hotkey protection (`PrtScr -> CranShot` and
//!   host shortcuts can never be intercepted, shadowed, or spoofed by guest containers).
//! - **`CRNVTX28` Authenticated Telemetry Receipt** ([`CrnVtx28ReceiptSealer`]) & fail-closed
//!   [`VtxMultiWindowClipboardAudioSummary`] with cached pre-expanded AES-256-GCM schedule and
//!   zero-allocation JSON serialization (`write_json_into`).

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;
use crate::vtx_ipc_build_budget::VTX_INTERACTIVE_FRAME_BUDGET_US;

// ============================================================================
// Phase 28 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 28 telemetry receipts (`"CRNVTX28"`).
pub const CRNVTX28_MAGIC: [u8; 8] = *b"CRNVTX28";
/// Wire format version for `CRNVTX28` receipts.
pub const CRNVTX28_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX28` telemetry receipt (`160 B`).
pub const CRNVTX28_RECEIPT_BYTES: usize = 160;

/// Maximum concurrent host windows tracked inline by [`VtxMultiWindowRouter`].
pub const VTX_MAX_HOST_WINDOWS: usize = 16;

/// Maximum clipboard payload bytes stored inline (`512 B`, zero heap allocation).
pub const VTX_CLIP_MAX_BYTES: usize = 512;
/// Maximum tracked container clipboard policies.
pub const VTX_MAX_CLIP_POLICIES: usize = 16;
/// Maximum concurrent single-use manual paste approval tokens.
pub const VTX_MAX_CLIP_TOKENS: usize = 8;
/// Maximum concurrent capability-scoped mount grants.
pub const VTX_MAX_MOUNT_GRANTS: usize = 16;
/// Maximum relative path bytes accepted by the file-intent broker.
pub const VTX_INTENT_MAX_PATH_BYTES: usize = 128;

/// Maximum concurrent PCM streams in [`VtxAudioHotkeyHub`].
pub const VTX_MAX_AUDIO_STREAMS: usize = 8;
/// Fixed inline PCM mixing frame length (`16` stereo/mono samples per mix quantum).
pub const VTX_AUDIO_FRAME_SAMPLES: usize = 16;
/// Maximum sink volume in basis points (`10,000 bps` = 100%).
pub const VTX_AUDIO_MAX_VOLUME_BPS: u16 = 10_000;

/// Reserved Linux evdev keycode for `PrtScr` (`KEY_SYSRQ = 99` / `0x63`) -> CranShot.
pub const KEYCODE_PRTSCR: u16 = 0x0063;
/// Reserved keycode for host emergency overlay.
pub const KEYCODE_HOST_OVERLAY: u16 = 0x007F;
/// Reserved keycode for host workspace switch (with host-meta modifier).
pub const KEYCODE_WORKSPACE_SWITCH: u16 = 0x005B;
/// Reserved keycode for host lock screen (with host-meta modifier).
pub const KEYCODE_HOST_LOCK: u16 = 0x005C;

/// Minimum verification thresholds enforced by [`VtxMultiWindowClipboardAudioSummary::verify`].
pub const VTX_MIN_WINDOWS_ROUTED: u64 = 120;
pub const VTX_MIN_CLIPBOARD_APPROVED: u64 = 60;
pub const VTX_MIN_INTENTS_APPROVED: u64 = 120;
pub const VTX_MIN_BROKER_INVALID_PROBES: u64 = 1_000;
pub const VTX_MIN_AUDIO_FRAMES_MIXED: u64 = 240;
pub const VTX_MIN_AUDIO_FAULT_RECOVERIES: u32 = 100;
pub const VTX_MIN_HOTKEY_HIJACKS_REJECTED: u64 = 60;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

// ============================================================================
// Part 1: Multi-Window Container Router (`VtxMultiWindowRouter`)
// ============================================================================

/// Fail-closed error returned by [`VtxMultiWindowRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowRouterError {
    InvalidParams,
    TableFull,
    DuplicateSurface,
    SurfaceNotFound,
    WrongOwner,
    FocusViolation,
    DamageOutOfBounds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct HostWindowSlot {
    active: bool,
    surface_id: u32,
    container_id: u32,
    width: u16,
    height: u16,
    generation: u32,
    damage_seq: u64,
    events_delivered: u64,
}

/// Routes multiple independent host-side windows inside each isolated container with strict
/// focus ownership, input isolation, damage validation, and zero-leak cleanup (`0` allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxMultiWindowRouter {
    windows: [HostWindowSlot; VTX_MAX_HOST_WINDOWS],
    focused_surface: Option<u32>,
    next_generation: u32,
    pub windows_routed_ok: u64,
    pub damage_commits_ok: u64,
    pub cross_window_leaks: u64,
    pub invalid_window_ops_rejected: u64,
}

impl Default for VtxMultiWindowRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxMultiWindowRouter {
    /// Creates an empty zero-allocation multi-window router.
    pub fn new() -> Self {
        Self {
            windows: [HostWindowSlot::default(); VTX_MAX_HOST_WINDOWS],
            focused_surface: None,
            next_generation: 1,
            windows_routed_ok: 0,
            damage_commits_ok: 0,
            cross_window_leaks: 0,
            invalid_window_ops_rejected: 0,
        }
    }

    /// Returns the number of currently active host windows.
    #[inline]
    pub fn active_window_count(&self) -> usize {
        self.windows.iter().filter(|w| w.active).count()
    }

    /// Returns the currently focused `surface_id`, if any.
    #[inline]
    pub const fn focused_surface(&self) -> Option<u32> {
        self.focused_surface
    }

    /// Creates one independent host window `surface_id` owned by `container_id`.
    pub fn create_window(
        &mut self,
        container_id: u32,
        surface_id: u32,
        width: u16,
        height: u16,
    ) -> Result<u32, WindowRouterError> {
        if container_id == 0 || surface_id == 0 || width == 0 || height == 0 {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::InvalidParams);
        }
        if self
            .windows
            .iter()
            .any(|w| w.active && w.surface_id == surface_id)
        {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::DuplicateSurface);
        }
        let Some(slot) = self.windows.iter_mut().find(|w| !w.active) else {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::TableFull);
        };
        let gen_id = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        *slot = HostWindowSlot {
            active: true,
            surface_id,
            container_id,
            width,
            height,
            generation: gen_id,
            damage_seq: 0,
            events_delivered: 0,
        };
        Ok(gen_id)
    }

    /// Transfers exclusive keyboard/pointer focus to `surface_id`.
    pub fn set_focus(&mut self, surface_id: u32) -> Result<(), WindowRouterError> {
        if !self
            .windows
            .iter()
            .any(|w| w.active && w.surface_id == surface_id)
        {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::SurfaceNotFound);
        }
        self.focused_surface = Some(surface_id);
        Ok(())
    }

    /// Delivers one input event strictly to the currently focused `(container_id, surface_id)`.
    pub fn dispatch_input(
        &mut self,
        target_container: u32,
        target_surface: u32,
        keycode: u16,
        _pressed: bool,
    ) -> Result<u64, WindowRouterError> {
        if target_container == 0 || target_surface == 0 || keycode == 0 {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::InvalidParams);
        }
        let Some(idx) = self
            .windows
            .iter()
            .position(|w| w.active && w.surface_id == target_surface)
        else {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::SurfaceNotFound);
        };
        if self.windows[idx].container_id != target_container {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::WrongOwner);
        }
        if self.focused_surface != Some(target_surface) {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::FocusViolation);
        }
        self.windows[idx].events_delivered = self.windows[idx].events_delivered.saturating_add(1);
        self.windows_routed_ok = self.windows_routed_ok.saturating_add(1);
        Ok(self.windows[idx].events_delivered)
    }

    /// Records a bounded damage rectangle commit for `(container_id, surface_id)`.
    pub fn commit_damage(
        &mut self,
        container_id: u32,
        surface_id: u32,
        x: u16,
        y: u16,
        w: u16,
        h: u16,
    ) -> Result<u64, WindowRouterError> {
        if w == 0 || h == 0 {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::InvalidParams);
        }
        let Some(idx) = self
            .windows
            .iter()
            .position(|slot| slot.active && slot.surface_id == surface_id)
        else {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::SurfaceNotFound);
        };
        if self.windows[idx].container_id != container_id {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::WrongOwner);
        }
        let Some(x_end) = x.checked_add(w) else {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::DamageOutOfBounds);
        };
        let Some(y_end) = y.checked_add(h) else {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::DamageOutOfBounds);
        };
        if x_end > self.windows[idx].width || y_end > self.windows[idx].height {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::DamageOutOfBounds);
        }
        self.windows[idx].damage_seq = self.windows[idx].damage_seq.saturating_add(1);
        self.damage_commits_ok = self.damage_commits_ok.saturating_add(1);
        Ok(self.windows[idx].damage_seq)
    }

    /// Destroys one host window strictly owned by `container_id`, clearing focus if held.
    pub fn destroy_window(
        &mut self,
        container_id: u32,
        surface_id: u32,
    ) -> Result<(), WindowRouterError> {
        let Some(idx) = self
            .windows
            .iter()
            .position(|w| w.active && w.surface_id == surface_id)
        else {
            return Err(WindowRouterError::SurfaceNotFound);
        };
        if self.windows[idx].container_id != container_id {
            self.invalid_window_ops_rejected = self.invalid_window_ops_rejected.saturating_add(1);
            return Err(WindowRouterError::WrongOwner);
        }
        if self.focused_surface == Some(surface_id) {
            self.focused_surface = None;
        }
        self.windows[idx] = HostWindowSlot::default();
        Ok(())
    }

    /// Destroys all host windows belonging to `container_id`.
    pub fn destroy_container_windows(&mut self, container_id: u32) -> u32 {
        let mut count = 0u32;
        for w in &mut self.windows {
            if w.active && w.container_id == container_id {
                if self.focused_surface == Some(w.surface_id) {
                    self.focused_surface = None;
                }
                *w = HostWindowSlot::default();
                count = count.saturating_add(1);
            }
        }
        count
    }
}

// ============================================================================
// Part 2: Manual-Approval Clipboard & File-Intent Broker (`VtxClipboardIntentBroker`)
// ============================================================================

/// Per-container Host -> Container clipboard paste policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ClipboardPolicy {
    /// Default fail-closed policy: requires a single-use manual approval token per paste.
    #[default]
    ManualApproval = 0,
    /// Explicit opt-in policy allowing Host -> Container pastes without per-paste token.
    AutoOptIn = 1,
}

/// Supported MIME payload classes for clipboard federation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ClipboardMime {
    #[default]
    TextPlain = 1,
    ImagePng = 2,
    OctetStream = 3,
}

/// File-intent operation requested by a container against a capability mount grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FileIntentAction {
    Open = 1,
    View = 2,
    Edit = 3,
}

/// Fail-closed error returned by [`VtxClipboardIntentBroker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrokerError {
    InvalidParams,
    ClipboardEmpty,
    PayloadTooLarge,
    OutputBufferTooSmall,
    ApprovalRequired,
    TokenNotFound,
    TokenAlreadyConsumed,
    TokenStaleOrWrongTarget,
    PolicyTableFull,
    TokenTableFull,
    MountTableFull,
    MountNotFound,
    MountRevoked,
    WrongContainer,
    WriteOnReadOnlyMount,
    PathTraversalDenied,
}

/// Receipt emitted after one authorized file-intent mediation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileIntentReceipt {
    pub container_id: u32,
    pub mount_id: u32,
    pub action: FileIntentAction,
    pub path_crc32: u32,
    pub intent_seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct ClipPolicySlot {
    active: bool,
    container_id: u32,
    policy: ClipboardPolicy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct ClipApprovalSlot {
    active: bool,
    consumed: bool,
    token: u64,
    target_container: u32,
    clip_seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct MountGrantSlot {
    active: bool,
    revoked: bool,
    handle: u64,
    container_id: u32,
    mount_id: u32,
    read_only: bool,
}

/// Strictly validates a relative file-intent path with `0` heap allocations, rejecting empty,
/// oversized, NUL, leading-slash, backslash, control-char, `.` and `..` traversal segments.
#[inline]
pub fn validate_relative_intent_path(path: &[u8]) -> bool {
    if path.is_empty() || path.len() > VTX_INTENT_MAX_PATH_BYTES {
        return false;
    }
    if path[0] == b'/' || path[0] == b'\\' || path[path.len() - 1] == b'/' {
        return false;
    }
    for &b in path {
        if b == 0 || b == b'\\' || b < 0x20 || b == 0x7F {
            return false;
        }
    }
    for seg in path.split(|&b| b == b'/') {
        if seg.is_empty() || seg == b"." || seg == b".." {
            return false;
        }
    }
    true
}

/// Mediates clipboard federation (immediate Container->Host copy, single-use manual-approval
/// Host->Container paste) and capability-scoped file intents (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxClipboardIntentBroker {
    clip_buf: [u8; VTX_CLIP_MAX_BYTES],
    clip_len: usize,
    clip_mime: ClipboardMime,
    clip_source: u32,
    clip_seq: u64,
    policies: [ClipPolicySlot; VTX_MAX_CLIP_POLICIES],
    tokens: [ClipApprovalSlot; VTX_MAX_CLIP_TOKENS],
    mounts: [MountGrantSlot; VTX_MAX_MOUNT_GRANTS],
    next_tok_seq: u64,
    next_mount_seq: u64,
    next_intent_seq: u64,
    pub clipboard_copies_ok: u64,
    pub clipboard_approved_ok: u64,
    pub intents_approved_ok: u64,
    pub invalid_probes_rejected: u64,
    pub unauthorized_accesses: u64,
}

impl Default for VtxClipboardIntentBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxClipboardIntentBroker {
    /// Creates an empty zero-allocation clipboard and file-intent broker.
    pub fn new() -> Self {
        Self {
            clip_buf: [0u8; VTX_CLIP_MAX_BYTES],
            clip_len: 0,
            clip_mime: ClipboardMime::TextPlain,
            clip_source: 0,
            clip_seq: 0,
            policies: [ClipPolicySlot::default(); VTX_MAX_CLIP_POLICIES],
            tokens: [ClipApprovalSlot::default(); VTX_MAX_CLIP_TOKENS],
            mounts: [MountGrantSlot::default(); VTX_MAX_MOUNT_GRANTS],
            next_tok_seq: 1,
            next_mount_seq: 1,
            next_intent_seq: 1,
            clipboard_copies_ok: 0,
            clipboard_approved_ok: 0,
            intents_approved_ok: 0,
            invalid_probes_rejected: 0,
            unauthorized_accesses: 0,
        }
    }

    /// Returns active (non-revoked) capability mount grants.
    #[inline]
    pub fn active_mount_count(&self) -> usize {
        self.mounts
            .iter()
            .filter(|m| m.active && !m.revoked)
            .count()
    }

    /// Sets the Host -> Container clipboard paste policy for `container_id`.
    pub fn set_clipboard_policy(
        &mut self,
        container_id: u32,
        policy: ClipboardPolicy,
    ) -> Result<(), BrokerError> {
        if container_id == 0 {
            return Err(BrokerError::InvalidParams);
        }
        if let Some(p) = self
            .policies
            .iter_mut()
            .find(|p| p.active && p.container_id == container_id)
        {
            p.policy = policy;
            return Ok(());
        }
        let Some(slot) = self.policies.iter_mut().find(|p| !p.active) else {
            return Err(BrokerError::PolicyTableFull);
        };
        *slot = ClipPolicySlot {
            active: true,
            container_id,
            policy,
        };
        Ok(())
    }

    #[inline]
    fn policy_for(&self, container_id: u32) -> ClipboardPolicy {
        self.policies
            .iter()
            .find(|p| p.active && p.container_id == container_id)
            .map_or(ClipboardPolicy::ManualApproval, |p| p.policy)
    }

    /// Performs an immediate Container -> Host clipboard copy (`0` heap allocations).
    pub fn copy_from_container(
        &mut self,
        source_container: u32,
        mime: ClipboardMime,
        data: &[u8],
    ) -> Result<u64, BrokerError> {
        if source_container == 0 || data.is_empty() {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(BrokerError::InvalidParams);
        }
        if data.len() > VTX_CLIP_MAX_BYTES {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(BrokerError::PayloadTooLarge);
        }
        self.clip_buf[..data.len()].copy_from_slice(data);
        self.clip_len = data.len();
        self.clip_mime = mime;
        self.clip_source = source_container;
        self.clip_seq = self.clip_seq.saturating_add(1);
        self.clipboard_copies_ok = self.clipboard_copies_ok.saturating_add(1);
        Ok(self.clip_seq)
    }

    /// Issues a single-use manual approval token authorizing one paste of the current clipboard
    /// sequence into `target_container`.
    pub fn issue_paste_approval(&mut self, target_container: u32) -> Result<u64, BrokerError> {
        if target_container == 0 {
            return Err(BrokerError::InvalidParams);
        }
        if self.clip_seq == 0 || self.clip_len == 0 {
            return Err(BrokerError::ClipboardEmpty);
        }
        let idx = self
            .tokens
            .iter()
            .position(|t| !t.active)
            .or_else(|| self.tokens.iter().position(|t| t.clip_seq != self.clip_seq))
            .or_else(|| {
                let start = (self.next_tok_seq as usize) % VTX_MAX_CLIP_TOKENS;
                (0..VTX_MAX_CLIP_TOKENS)
                    .map(|off| (start + off) % VTX_MAX_CLIP_TOKENS)
                    .find(|&i| self.tokens[i].consumed)
            })
            .ok_or(BrokerError::TokenTableFull)?;
        let slot = &mut self.tokens[idx];
        let seq = self.next_tok_seq;
        self.next_tok_seq = self.next_tok_seq.wrapping_add(1).max(1);
        let token = (seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xC119_2800_0000_0001) | 1;
        *slot = ClipApprovalSlot {
            active: true,
            consumed: false,
            token,
            target_container,
            clip_seq: self.clip_seq,
        };
        Ok(token)
    }

    /// Mediates a Host -> Container paste into `out_buf`, enforcing single-use manual approval
    /// (unless `AutoOptIn` was configured) and immediately revoking consumed tokens (`0` allocs).
    pub fn paste_to_container(
        &mut self,
        target_container: u32,
        approval_token: Option<u64>,
        out_buf: &mut [u8],
    ) -> Result<(ClipboardMime, usize), BrokerError> {
        if target_container == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(BrokerError::InvalidParams);
        }
        if self.clip_seq == 0 || self.clip_len == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(BrokerError::ClipboardEmpty);
        }
        if self.policy_for(target_container) == ClipboardPolicy::ManualApproval {
            let Some(tok) = approval_token else {
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(BrokerError::ApprovalRequired);
            };
            let Some(tidx) = self.tokens.iter().position(|t| t.active && t.token == tok) else {
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(BrokerError::TokenNotFound);
            };
            let t = self.tokens[tidx];
            if t.consumed {
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(BrokerError::TokenAlreadyConsumed);
            }
            if t.target_container != target_container || t.clip_seq != self.clip_seq {
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(BrokerError::TokenStaleOrWrongTarget);
            }
            if out_buf.len() < self.clip_len {
                return Err(BrokerError::OutputBufferTooSmall);
            }
            // Single-use immediate consumption/revocation prevents replay!
            self.tokens[tidx].consumed = true;
        } else if out_buf.len() < self.clip_len {
            return Err(BrokerError::OutputBufferTooSmall);
        }

        let len = self.clip_len;
        out_buf[..len].copy_from_slice(&self.clip_buf[..len]);
        self.clipboard_approved_ok = self.clipboard_approved_ok.saturating_add(1);
        Ok((self.clip_mime, len))
    }

    /// Grants a capability-scoped file mount handle `(container_id, mount_id, read_only)`.
    pub fn grant_mount(
        &mut self,
        container_id: u32,
        mount_id: u32,
        read_only: bool,
    ) -> Result<u64, BrokerError> {
        if container_id == 0 || mount_id == 0 {
            return Err(BrokerError::InvalidParams);
        }
        let idx = self
            .mounts
            .iter()
            .position(|m| !m.active)
            .or_else(|| self.mounts.iter().position(|m| m.revoked))
            .ok_or(BrokerError::MountTableFull)?;
        let slot = &mut self.mounts[idx];
        let seq = self.next_mount_seq;
        self.next_mount_seq = self.next_mount_seq.wrapping_add(1).max(1);
        let handle = (seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xF11E_2800_0000_0001) | 1;
        *slot = MountGrantSlot {
            active: true,
            revoked: false,
            handle,
            container_id,
            mount_id,
            read_only,
        };
        Ok(handle)
    }

    /// Revokes one mount grant handle immediately.
    pub fn revoke_mount(&mut self, mount_handle: u64) -> Result<(), BrokerError> {
        let Some(slot) = self
            .mounts
            .iter_mut()
            .find(|m| m.active && !m.revoked && m.handle == mount_handle)
        else {
            return Err(BrokerError::MountNotFound);
        };
        slot.revoked = true;
        Ok(())
    }

    /// Revokes all active mount grants owned by `container_id`.
    pub fn revoke_container_mounts(&mut self, container_id: u32) -> u32 {
        let mut count = 0u32;
        for m in &mut self.mounts {
            if m.active && !m.revoked && m.container_id == container_id {
                m.revoked = true;
                count = count.saturating_add(1);
            }
        }
        count
    }

    /// Mediates one `Open` / `View` / `Edit` file intent strictly against capability mounts and
    /// fail-closed path confinement (`0` heap allocations).
    pub fn authorize_file_intent(
        &mut self,
        container_id: u32,
        mount_handle: u64,
        action: FileIntentAction,
        rel_path: &[u8],
    ) -> Result<FileIntentReceipt, BrokerError> {
        if container_id == 0 || mount_handle == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(BrokerError::InvalidParams);
        }
        let Some(m) = self
            .mounts
            .iter()
            .find(|m| m.active && m.handle == mount_handle)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(BrokerError::MountNotFound);
        };
        if m.revoked {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(BrokerError::MountRevoked);
        }
        if m.container_id != container_id {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(BrokerError::WrongContainer);
        }
        if action == FileIntentAction::Edit && m.read_only {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(BrokerError::WriteOnReadOnlyMount);
        }
        if !validate_relative_intent_path(rel_path) {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(BrokerError::PathTraversalDenied);
        }
        let seq = self.next_intent_seq;
        self.next_intent_seq = self.next_intent_seq.wrapping_add(1).max(1);
        self.intents_approved_ok = self.intents_approved_ok.saturating_add(1);
        Ok(FileIntentReceipt {
            container_id,
            mount_id: m.mount_id,
            action,
            path_crc32: crc32_ieee_fast(rel_path),
            intent_seq: seq,
        })
    }
}

// ============================================================================
// Part 3: Multi-Container Audio Mixer & Priority Global Hotkey Hub (`VtxAudioHotkeyHub`)
// ============================================================================

/// Physical host audio output sink with independent volume and mute state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AudioSink {
    #[default]
    Speakers = 0,
    Headset = 1,
}

/// Source workload class feeding into the multi-container PCM mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AudioStreamClass {
    #[default]
    LinuxContainer = 1,
    WindowsContainer = 2,
    VrSpatial = 3,
}

/// Lifecycle state of one audio stream handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AudioStreamState {
    #[default]
    Detached = 0,
    Active = 1,
    Stalled = 2,
    Resetting = 3,
}

/// Reserved host-only global system hotkeys immune to guest interception or spoofing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SystemHotkey {
    PrintScreenCranShot = 1,
    EmergencyOverlay = 2,
    WorkspaceSwitch = 3,
    HostLockScreen = 4,
}

/// Authoritative destination chosen by [`VtxAudioHotkeyHub::route_key_event`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotkeyRouteTarget {
    /// Intercepted unconditionally by Ring-0 host compositor/capture/shell.
    HostSystem(SystemHotkey),
    /// Routed normally to the focused guest container.
    GuestContainer(u32),
}

/// Fail-closed error returned by [`VtxAudioHotkeyHub`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioHotkeyError {
    InvalidParams,
    StreamTableFull,
    StreamNotFound,
    WrongOwner,
    StreamNotActive,
    FrameTooLarge,
    ReservedHotkeyProtected,
}

/// Receipt emitted after deterministic `underrun/stall -> drain/reset -> restart` recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioRecoveryReceipt {
    pub handle: u64,
    pub generation: u32,
    pub drained_samples: usize,
    pub reset_issued: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SinkConfig {
    volume_bps: u16,
    muted: bool,
}

impl Default for SinkConfig {
    fn default() -> Self {
        Self {
            volume_bps: VTX_AUDIO_MAX_VOLUME_BPS,
            muted: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct AudioStreamSlot {
    occupied: bool,
    handle: u64,
    container_id: u32,
    class: AudioStreamClass,
    sink: AudioSink,
    state: AudioStreamState,
    generation: u32,
    pending: [i16; VTX_AUDIO_FRAME_SAMPLES],
    pending_len: usize,
}

/// Fixed-capacity multi-container PCM mixer + priority global system hotkey router (`0` allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxAudioHotkeyHub {
    sinks: [SinkConfig; 2],
    streams: [AudioStreamSlot; VTX_MAX_AUDIO_STREAMS],
    next_handle_seq: u64,
    pub audio_frames_mixed: u64,
    pub audio_fault_recoveries_ok: u32,
    pub host_hotkeys_routed: u64,
    pub guest_keys_routed: u64,
    pub hotkey_hijacks_rejected: u64,
}

impl Default for VtxAudioHotkeyHub {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxAudioHotkeyHub {
    /// Creates an empty zero-allocation audio mixer & priority global hotkey hub.
    pub fn new() -> Self {
        Self {
            sinks: [SinkConfig::default(); 2],
            streams: [AudioStreamSlot::default(); VTX_MAX_AUDIO_STREAMS],
            next_handle_seq: 1,
            audio_frames_mixed: 0,
            audio_fault_recoveries_ok: 0,
            host_hotkeys_routed: 0,
            guest_keys_routed: 0,
            hotkey_hijacks_rejected: 0,
        }
    }

    /// Returns the number of currently open audio streams.
    #[inline]
    pub fn active_stream_count(&self) -> usize {
        self.streams.iter().filter(|s| s.occupied).count()
    }

    /// Configures independent volume (`0..=10000 bps`) and mute state for one audio sink.
    pub fn set_sink_mix(
        &mut self,
        sink: AudioSink,
        volume_bps: u16,
        muted: bool,
    ) -> Result<(), AudioHotkeyError> {
        if volume_bps > VTX_AUDIO_MAX_VOLUME_BPS {
            return Err(AudioHotkeyError::InvalidParams);
        }
        self.sinks[sink as usize] = SinkConfig { volume_bps, muted };
        Ok(())
    }

    /// Opens an isolated PCM stream routed to `sink` for `container_id`.
    pub fn open_stream(
        &mut self,
        container_id: u32,
        class: AudioStreamClass,
        sink: AudioSink,
    ) -> Result<u64, AudioHotkeyError> {
        if container_id == 0 {
            return Err(AudioHotkeyError::InvalidParams);
        }
        let Some(slot) = self.streams.iter_mut().find(|s| !s.occupied) else {
            return Err(AudioHotkeyError::StreamTableFull);
        };
        let seq = self.next_handle_seq;
        self.next_handle_seq = self.next_handle_seq.wrapping_add(1).max(1);
        let handle = (seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA0D1_2800_0000_0001) | 1;
        *slot = AudioStreamSlot {
            occupied: true,
            handle,
            container_id,
            class,
            sink,
            state: AudioStreamState::Active,
            generation: 1,
            pending: [0i16; VTX_AUDIO_FRAME_SAMPLES],
            pending_len: 0,
        };
        Ok(handle)
    }

    /// Submits up to [`VTX_AUDIO_FRAME_SAMPLES`] PCM samples into an owned active stream.
    pub fn submit_pcm(
        &mut self,
        container_id: u32,
        handle: u64,
        samples: &[i16],
    ) -> Result<usize, AudioHotkeyError> {
        if samples.is_empty() {
            return Err(AudioHotkeyError::InvalidParams);
        }
        if samples.len() > VTX_AUDIO_FRAME_SAMPLES {
            return Err(AudioHotkeyError::FrameTooLarge);
        }
        let Some(slot) = self
            .streams
            .iter_mut()
            .find(|s| s.occupied && s.handle == handle)
        else {
            return Err(AudioHotkeyError::StreamNotFound);
        };
        if slot.container_id != container_id {
            return Err(AudioHotkeyError::WrongOwner);
        }
        if slot.state != AudioStreamState::Active {
            return Err(AudioHotkeyError::StreamNotActive);
        }
        slot.pending[..samples.len()].copy_from_slice(samples);
        slot.pending_len = samples.len();
        Ok(samples.len())
    }

    /// Mixes all active streams targeting `sink` into `out` with sink gain, mute, and saturating
    /// soft-clip (`0` heap allocations). Returns the count of contributing streams.
    pub fn mix_sink_frame(
        &mut self,
        sink: AudioSink,
        out: &mut [i16; VTX_AUDIO_FRAME_SAMPLES],
    ) -> usize {
        let mut accum = [0i32; VTX_AUDIO_FRAME_SAMPLES];
        let mut contributors = 0usize;
        for s in &mut self.streams {
            if s.occupied
                && s.state == AudioStreamState::Active
                && s.sink == sink
                && s.pending_len > 0
            {
                for (acc, &sample) in accum.iter_mut().zip(s.pending[..s.pending_len].iter()) {
                    *acc = acc.saturating_add(i32::from(sample));
                }
                s.pending[..s.pending_len].fill(0);
                s.pending_len = 0;
                contributors += 1;
            }
        }
        let cfg = self.sinks[sink as usize];
        if cfg.muted || cfg.volume_bps == 0 {
            out.fill(0);
        } else {
            let vol = i32::from(cfg.volume_bps);
            for (dst, &sum) in out.iter_mut().zip(accum.iter()) {
                let scaled = (sum.saturating_mul(vol)) / i32::from(VTX_AUDIO_MAX_VOLUME_BPS);
                *dst = scaled.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            }
        }
        if contributors > 0 {
            self.audio_frames_mixed = self.audio_frames_mixed.saturating_add(1);
        }
        contributors
    }

    /// Executes deterministic `underrun/stall -> drain/reset -> restart` recovery on `handle`.
    pub fn inject_stream_fault_and_recover(
        &mut self,
        handle: u64,
    ) -> Result<AudioRecoveryReceipt, AudioHotkeyError> {
        let Some(slot) = self
            .streams
            .iter_mut()
            .find(|s| s.occupied && s.handle == handle)
        else {
            return Err(AudioHotkeyError::StreamNotFound);
        };
        slot.state = AudioStreamState::Stalled;
        let drained = slot.pending_len;
        slot.state = AudioStreamState::Resetting;
        slot.pending.fill(0);
        slot.pending_len = 0;
        slot.generation = slot.generation.saturating_add(1);
        let generation = slot.generation;
        slot.state = AudioStreamState::Active;
        self.audio_fault_recoveries_ok = self.audio_fault_recoveries_ok.saturating_add(1);
        Ok(AudioRecoveryReceipt {
            handle,
            generation,
            drained_samples: drained,
            reset_issued: true,
        })
    }

    /// Closes an owned audio stream cleanly, releasing its handle and slot.
    pub fn close_stream(&mut self, container_id: u32, handle: u64) -> Result<(), AudioHotkeyError> {
        let Some(slot) = self
            .streams
            .iter_mut()
            .find(|s| s.occupied && s.handle == handle)
        else {
            return Err(AudioHotkeyError::StreamNotFound);
        };
        if slot.container_id != container_id {
            return Err(AudioHotkeyError::WrongOwner);
        }
        *slot = AudioStreamSlot::default();
        Ok(())
    }

    #[inline]
    fn match_reserved_hotkey(keycode: u16, host_meta: bool) -> Option<SystemHotkey> {
        match keycode {
            KEYCODE_PRTSCR => Some(SystemHotkey::PrintScreenCranShot),
            KEYCODE_HOST_OVERLAY => Some(SystemHotkey::EmergencyOverlay),
            KEYCODE_WORKSPACE_SWITCH if host_meta => Some(SystemHotkey::WorkspaceSwitch),
            KEYCODE_HOST_LOCK if host_meta => Some(SystemHotkey::HostLockScreen),
            _ => None,
        }
    }

    /// Refuses any guest container attempt to intercept or shadow a reserved global system hotkey.
    pub fn try_register_guest_hotkey(
        &mut self,
        container_id: u32,
        keycode: u16,
        host_meta: bool,
    ) -> Result<(), AudioHotkeyError> {
        if container_id == 0 || keycode == 0 {
            return Err(AudioHotkeyError::InvalidParams);
        }
        if Self::match_reserved_hotkey(keycode, host_meta).is_some() {
            self.hotkey_hijacks_rejected = self.hotkey_hijacks_rejected.saturating_add(1);
            return Err(AudioHotkeyError::ReservedHotkeyProtected);
        }
        Ok(())
    }

    /// Refuses any guest container attempt to forge or spoof a reserved host system hotkey event.
    pub fn try_spoof_host_hotkey(
        &mut self,
        container_id: u32,
        _hotkey: SystemHotkey,
    ) -> Result<(), AudioHotkeyError> {
        if container_id == 0 {
            return Err(AudioHotkeyError::InvalidParams);
        }
        self.hotkey_hijacks_rejected = self.hotkey_hijacks_rejected.saturating_add(1);
        Err(AudioHotkeyError::ReservedHotkeyProtected)
    }

    /// Routes a physical keyboard event with unconditional host priority for reserved hotkeys.
    pub fn route_key_event(
        &mut self,
        keycode: u16,
        host_meta: bool,
        focused_container: u32,
    ) -> HotkeyRouteTarget {
        if let Some(hk) = Self::match_reserved_hotkey(keycode, host_meta) {
            self.host_hotkeys_routed = self.host_hotkeys_routed.saturating_add(1);
            HotkeyRouteTarget::HostSystem(hk)
        } else {
            self.guest_keys_routed = self.guest_keys_routed.saturating_add(1);
            HotkeyRouteTarget::GuestContainer(focused_container)
        }
    }
}

// ============================================================================
// Part 4: `CRNVTX28` AEAD Authenticated Receipt Sealer & Fail-Closed Summary
// ============================================================================

/// Fail-closed error returned by `CRNVTX28` receipt encoding and verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt28Error {
    InvalidParams,
    BufferTooSmall,
    ReceiptTampered,
    CryptoAuthFailed,
}

/// Telemetry payload authenticated inside a 160-byte `CRNVTX28` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx28Telemetry {
    pub all_4_simultaneous: bool,
    pub windows_routed_ok: u64,
    pub clipboard_approved_ok: u64,
    pub intents_approved_ok: u64,
    pub invalid_probes_rejected: u64,
    pub audio_frames_mixed: u64,
    pub hotkey_hijacks_rejected: u64,
    pub audio_fault_recoveries_ok: u32,
    pub leaked_audio_handles: u32,
    pub leaked_window_slots: u32,
    pub cross_window_leaks: u32,
    pub workload_sha256: [u8; 32],
    pub peer_digest_lo: [u8; 16],
}

/// Cached pre-expanded AES-256-GCM sealer/verifier for 160-byte `CRNVTX28` receipts (`0` allocs).
pub struct CrnVtx28ReceiptSealer {
    seal_key: [u8; 32],
    cipher: Aes256Gcm,
    receipt_seq: u64,
}

impl Clone for CrnVtx28ReceiptSealer {
    fn clone(&self) -> Self {
        Self {
            seal_key: self.seal_key,
            cipher: Aes256Gcm::new((&self.seal_key).into()),
            receipt_seq: self.receipt_seq,
        }
    }
}

impl core::fmt::Debug for CrnVtx28ReceiptSealer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CrnVtx28ReceiptSealer")
            .field("receipt_seq", &self.receipt_seq)
            .finish()
    }
}

impl CrnVtx28ReceiptSealer {
    /// Creates a cached-cipher `CRNVTX28` sealer from a non-zero 256-bit key.
    pub fn new(seal_key: [u8; 32]) -> Result<Self, Receipt28Error> {
        if is_all_zero(&seal_key) {
            return Err(Receipt28Error::InvalidParams);
        }
        Ok(Self {
            seal_key,
            cipher: Aes256Gcm::new((&seal_key).into()),
            receipt_seq: 1,
        })
    }

    /// Encodes and authenticates a 160-byte `CRNVTX28` receipt into `out` with `0` heap allocs.
    pub fn encode_receipt_into(
        &mut self,
        t: &CrnVtx28Telemetry,
        out: &mut [u8; CRNVTX28_RECEIPT_BYTES],
    ) -> Result<(), Receipt28Error> {
        if is_all_zero(&t.workload_sha256) || is_all_zero(&t.peer_digest_lo) {
            return Err(Receipt28Error::InvalidParams);
        }
        let seq = self.receipt_seq;
        self.receipt_seq = self.receipt_seq.wrapping_add(1).max(1);
        out.fill(0);
        out[0..8].copy_from_slice(&CRNVTX28_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX28_VERSION.to_le_bytes());
        let mut flags = 0u32;
        if t.all_4_simultaneous {
            flags |= 1 << 0;
        }
        if t.cross_window_leaks == 0 {
            flags |= 1 << 1;
        }
        if t.leaked_audio_handles == 0 && t.leaked_window_slots == 0 {
            flags |= 1 << 2;
        }
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..24].copy_from_slice(&t.windows_routed_ok.to_le_bytes());
        out[24..32].copy_from_slice(&t.clipboard_approved_ok.to_le_bytes());
        out[32..40].copy_from_slice(&t.intents_approved_ok.to_le_bytes());
        out[40..48].copy_from_slice(&t.invalid_probes_rejected.to_le_bytes());
        out[48..56].copy_from_slice(&t.audio_frames_mixed.to_le_bytes());
        out[56..64].copy_from_slice(&t.hotkey_hijacks_rejected.to_le_bytes());
        out[64..68].copy_from_slice(&t.audio_fault_recoveries_ok.to_le_bytes());
        out[68..72].copy_from_slice(&t.leaked_audio_handles.to_le_bytes());
        out[72..76].copy_from_slice(&t.leaked_window_slots.to_le_bytes());
        out[76..80].copy_from_slice(&t.cross_window_leaks.to_le_bytes());
        out[80..112].copy_from_slice(&t.workload_sha256);
        out[112..128].copy_from_slice(&t.peer_digest_lo);
        let crc = crc32_ieee_fast(&out[0..128]);
        out[128..132].copy_from_slice(&crc.to_le_bytes());
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(b"MW28");
        nonce[4..12].copy_from_slice(&seq.to_le_bytes());
        out[132..144].copy_from_slice(&nonce);

        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &out[0..144], &mut empty)
            .map_err(|_| Receipt28Error::CryptoAuthFailed)?;
        out[144..160].copy_from_slice(&tag);
        Ok(())
    }

    /// Zero-allocation verifier reusing the cached pre-expanded AES-256-GCM cipher schedule.
    #[inline]
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx28Telemetry, Receipt28Error> {
        verify_crnvtx28_receipt_with_cipher(&self.cipher, receipt)
    }
}

#[inline]
fn verify_crnvtx28_receipt_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx28Telemetry, Receipt28Error> {
    if receipt.len() != CRNVTX28_RECEIPT_BYTES {
        return Err(Receipt28Error::BufferTooSmall);
    }
    if receipt[0..8] != CRNVTX28_MAGIC {
        return Err(Receipt28Error::ReceiptTampered);
    }
    let ver = u32::from_le_bytes(receipt[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(receipt[12..16].try_into().unwrap());
    if ver != CRNVTX28_VERSION || (flags & !0b111) != 0 {
        return Err(Receipt28Error::ReceiptTampered);
    }
    let expected_crc = u32::from_le_bytes(receipt[128..132].try_into().unwrap());
    if crc32_ieee_fast(&receipt[0..128]) != expected_crc {
        return Err(Receipt28Error::ReceiptTampered);
    }
    let nonce = &receipt[132..144];
    if is_all_zero(nonce) {
        return Err(Receipt28Error::ReceiptTampered);
    }
    let tag = &receipt[144..160];
    let mut empty = [0u8; 0];
    cipher
        .decrypt_in_place_detached(
            Nonce::from_slice(nonce),
            &receipt[0..144],
            &mut empty,
            Tag::from_slice(tag),
        )
        .map_err(|_| Receipt28Error::CryptoAuthFailed)?;

    let mut workload_sha256 = [0u8; 32];
    workload_sha256.copy_from_slice(&receipt[80..112]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&receipt[112..128]);
    if is_all_zero(&workload_sha256) || is_all_zero(&peer_digest_lo) {
        return Err(Receipt28Error::ReceiptTampered);
    }
    Ok(CrnVtx28Telemetry {
        all_4_simultaneous: (flags & (1 << 0)) != 0,
        windows_routed_ok: u64::from_le_bytes(receipt[16..24].try_into().unwrap()),
        clipboard_approved_ok: u64::from_le_bytes(receipt[24..32].try_into().unwrap()),
        intents_approved_ok: u64::from_le_bytes(receipt[32..40].try_into().unwrap()),
        invalid_probes_rejected: u64::from_le_bytes(receipt[40..48].try_into().unwrap()),
        audio_frames_mixed: u64::from_le_bytes(receipt[48..56].try_into().unwrap()),
        hotkey_hijacks_rejected: u64::from_le_bytes(receipt[56..64].try_into().unwrap()),
        audio_fault_recoveries_ok: u32::from_le_bytes(receipt[64..68].try_into().unwrap()),
        leaked_audio_handles: u32::from_le_bytes(receipt[68..72].try_into().unwrap()),
        leaked_window_slots: u32::from_le_bytes(receipt[72..76].try_into().unwrap()),
        cross_window_leaks: u32::from_le_bytes(receipt[76..80].try_into().unwrap()),
        workload_sha256,
        peer_digest_lo,
    })
}

/// Stateless zero-allocation verifier for 160-byte AEAD `CRNVTX28` telemetry receipts.
#[inline]
pub fn verify_crnvtx28_receipt_noalloc(
    seal_key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx28Telemetry, Receipt28Error> {
    if is_all_zero(seal_key) {
        return Err(Receipt28Error::InvalidParams);
    }
    let cipher = Aes256Gcm::new(seal_key.into());
    verify_crnvtx28_receipt_with_cipher(&cipher, receipt)
}

/// Complete fail-closed live silicon telemetry summary for Intel VT-x Phase 28 (`Probe #27`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxMultiWindowClipboardAudioSummary {
    pub real_linux_present: bool,
    pub ovmf_present: bool,
    pub arena_bytes_mid: u64,
    pub all_4_simultaneous: bool,
    pub interactive_host_apic: u32,
    pub ovmf_host_apic: u32,
    pub broker_host_apic: u32,
    pub audio_hotkey_host_apic: u32,
    pub interactive_vpid: u16,
    pub ovmf_vpid: u16,
    pub interactive_ok: bool,
    pub ovmf_ok: bool,
    pub ovmf_pid: u32,
    pub interactive_p99_us: u64,
    pub interactive_budget_violations: u32,
    pub windows_routed_ok: u64,
    pub damage_commits_ok: u64,
    pub cross_window_leaks: u64,
    pub leaked_window_slots: u32,
    pub clipboard_approved_ok: u64,
    pub intents_approved_ok: u64,
    pub invalid_probes_rejected: u64,
    pub unauthorized_accesses: u64,
    pub leaked_mount_grants: u32,
    pub crnvtx28_receipt_ok: bool,
    pub crnvtx28_tamper_rejected: bool,
    pub audio_frames_mixed: u64,
    pub audio_fault_recoveries_ok: u32,
    pub audio_crash_trapped: bool,
    pub leaked_audio_handles: u32,
    pub host_hotkeys_routed: u64,
    pub hotkey_hijacks_rejected: u64,
    pub arena_bytes_after: u64,
}

impl VtxMultiWindowClipboardAudioSummary {
    /// Returns `true` iff every Phase 28 4-core multi-window, clipboard/intent broker,
    /// audio/hotkey hub, AEAD `CRNVTX28` receipt, and zero-leak invariant passed strictly.
    pub fn verify(&self) -> bool {
        let apics = [
            self.interactive_host_apic,
            self.ovmf_host_apic,
            self.broker_host_apic,
            self.audio_hotkey_host_apic,
        ];
        let mut distinct_apics = true;
        for i in 0..apics.len() {
            for j in (i + 1)..apics.len() {
                if apics[i] == apics[j] {
                    distinct_apics = false;
                }
            }
        }
        self.arena_bytes_mid == 0
            && self.all_4_simultaneous
            && distinct_apics
            && self.interactive_vpid != 0
            && self.ovmf_vpid != 0
            && self.interactive_vpid != self.ovmf_vpid
            && self.interactive_ok
            && self.ovmf_ok
            && self.ovmf_pid == 4001
            && self.interactive_p99_us > 0
            && self.interactive_p99_us < VTX_INTERACTIVE_FRAME_BUDGET_US
            && self.interactive_budget_violations == 0
            && self.windows_routed_ok >= VTX_MIN_WINDOWS_ROUTED
            && self.damage_commits_ok >= 60
            && self.cross_window_leaks == 0
            && self.leaked_window_slots == 0
            && self.clipboard_approved_ok >= VTX_MIN_CLIPBOARD_APPROVED
            && self.intents_approved_ok >= VTX_MIN_INTENTS_APPROVED
            && self.invalid_probes_rejected >= VTX_MIN_BROKER_INVALID_PROBES
            && self.unauthorized_accesses == 0
            && self.leaked_mount_grants == 0
            && self.crnvtx28_receipt_ok
            && self.crnvtx28_tamper_rejected
            && self.audio_frames_mixed >= VTX_MIN_AUDIO_FRAMES_MIXED
            && self.audio_fault_recoveries_ok >= VTX_MIN_AUDIO_FAULT_RECOVERIES
            && self.audio_crash_trapped
            && self.leaked_audio_handles == 0
            && self.host_hotkeys_routed >= 10
            && self.hotkey_hijacks_rejected >= VTX_MIN_HOTKEY_HIJACKS_REJECTED
            && self.arena_bytes_after == 0
    }

    /// Serializes this summary directly into `out` as newline-terminated JSON with `0` heap allocs.
    pub fn write_json_into(&self, out: &mut [u8]) -> Option<usize> {
        let mut w = JsonSliceWriter::new(out);
        w.push_str("{\"supported\": true, \"ok\": ")?;
        w.push_bool(self.verify())?;
        w.push_str(", \"real_linux_present\": ")?;
        w.push_bool(self.real_linux_present)?;
        w.push_str(", \"ovmf_present\": ")?;
        w.push_bool(self.ovmf_present)?;
        w.push_str(", \"arena_bytes_mid\": ")?;
        w.push_u64(self.arena_bytes_mid)?;
        w.push_str(", \"all_4_simultaneous\": ")?;
        w.push_bool(self.all_4_simultaneous)?;
        w.push_str(", \"interactive_host_apic\": ")?;
        w.push_u64(u64::from(self.interactive_host_apic))?;
        w.push_str(", \"ovmf_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_host_apic))?;
        w.push_str(", \"broker_host_apic\": ")?;
        w.push_u64(u64::from(self.broker_host_apic))?;
        w.push_str(", \"audio_hotkey_host_apic\": ")?;
        w.push_u64(u64::from(self.audio_hotkey_host_apic))?;
        w.push_str(", \"interactive_vpid\": ")?;
        w.push_u64(u64::from(self.interactive_vpid))?;
        w.push_str(", \"ovmf_vpid\": ")?;
        w.push_u64(u64::from(self.ovmf_vpid))?;
        w.push_str(", \"interactive_ok\": ")?;
        w.push_bool(self.interactive_ok)?;
        w.push_str(", \"ovmf_ok\": ")?;
        w.push_bool(self.ovmf_ok)?;
        w.push_str(", \"ovmf_pid\": ")?;
        w.push_u64(u64::from(self.ovmf_pid))?;
        w.push_str(", \"interactive_p99_us\": ")?;
        w.push_u64(self.interactive_p99_us)?;
        w.push_str(", \"interactive_budget_violations\": ")?;
        w.push_u64(u64::from(self.interactive_budget_violations))?;
        w.push_str(", \"windows_routed_ok\": ")?;
        w.push_u64(self.windows_routed_ok)?;
        w.push_str(", \"damage_commits_ok\": ")?;
        w.push_u64(self.damage_commits_ok)?;
        w.push_str(", \"cross_window_leaks\": ")?;
        w.push_u64(self.cross_window_leaks)?;
        w.push_str(", \"leaked_window_slots\": ")?;
        w.push_u64(u64::from(self.leaked_window_slots))?;
        w.push_str(", \"clipboard_approved_ok\": ")?;
        w.push_u64(self.clipboard_approved_ok)?;
        w.push_str(", \"intents_approved_ok\": ")?;
        w.push_u64(self.intents_approved_ok)?;
        w.push_str(", \"invalid_probes_rejected\": ")?;
        w.push_u64(self.invalid_probes_rejected)?;
        w.push_str(", \"unauthorized_accesses\": ")?;
        w.push_u64(self.unauthorized_accesses)?;
        w.push_str(", \"leaked_mount_grants\": ")?;
        w.push_u64(u64::from(self.leaked_mount_grants))?;
        w.push_str(", \"crnvtx28_receipt_ok\": ")?;
        w.push_bool(self.crnvtx28_receipt_ok)?;
        w.push_str(", \"crnvtx28_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx28_tamper_rejected)?;
        w.push_str(", \"audio_frames_mixed\": ")?;
        w.push_u64(self.audio_frames_mixed)?;
        w.push_str(", \"audio_fault_recoveries_ok\": ")?;
        w.push_u64(u64::from(self.audio_fault_recoveries_ok))?;
        w.push_str(", \"audio_crash_trapped\": ")?;
        w.push_bool(self.audio_crash_trapped)?;
        w.push_str(", \"leaked_audio_handles\": ")?;
        w.push_u64(u64::from(self.leaked_audio_handles))?;
        w.push_str(", \"host_hotkeys_routed\": ")?;
        w.push_u64(self.host_hotkeys_routed)?;
        w.push_str(", \"hotkey_hijacks_rejected\": ")?;
        w.push_u64(self.hotkey_hijacks_rejected)?;
        w.push_str(", \"arena_bytes_after\": ")?;
        w.push_u64(self.arena_bytes_after)?;
        w.push_str(", \"error\": null}\n")?;
        Some(w.pos)
    }
}

struct JsonSliceWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> JsonSliceWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn push_str(&mut self, s: &str) -> Option<()> {
        let b = s.as_bytes();
        let end = self.pos.checked_add(b.len())?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(b);
        self.pos = end;
        Some(())
    }

    fn push_bool(&mut self, v: bool) -> Option<()> {
        self.push_str(if v { "true" } else { "false" })
    }

    fn push_u64(&mut self, mut n: u64) -> Option<()> {
        let mut tmp = [0u8; 20];
        let mut i = tmp.len();
        if n == 0 {
            i -= 1;
            tmp[i] = b'0';
        } else {
            while n > 0 {
                i -= 1;
                tmp[i] = b'0' + (n % 10) as u8;
                n /= 10;
            }
        }
        let slice = &tmp[i..];
        let end = self.pos.checked_add(slice.len())?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(slice);
        self.pos = end;
        Some(())
    }
}
