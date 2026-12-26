//! Host-mediated container screen-share portal, automatic password/vault window redaction,
//! lock-screen full blackout, and target-close auto-revocation (`CRNSHR01`).
//!
//! Pure `#![no_std]` + `alloc` module with `#![forbid(unsafe_code)]` and zero heap
//! allocations on frame-evaluation, redaction-masking, and revocation hot paths.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee;

/// Binary magic header for persisted screen-share policy envelopes.
pub const SHARE_POLICY_MAGIC: &[u8; 8] = b"CRNSHR01";
/// Wire format version for `CRNSHR01`.
pub const SHARE_POLICY_VERSION: u32 = 1;
/// Exact encoded wire length in bytes of a `CRNSHR01` policy payload.
pub const SHARE_POLICY_WIRE_LEN: usize = 8 + 4 + 8 + 4 + 2 + 4 + 1 + 4;
/// Hard fixed capacity of tracked grants inside [`ScreenSharePortal`].
pub const MAX_SHARE_GRANTS: usize = 32;
/// Default share frame-rate ceiling (Hz) preserving desktop/VR GPU headroom.
pub const DEFAULT_MAX_SHARE_FPS: u16 = 30;
/// Maximum configurable share frame-rate ceiling (Hz).
pub const MAX_ALLOWED_SHARE_FPS: u16 = 60;
/// Default maximum screen-share session lease TTL (seconds).
pub const DEFAULT_MAX_SESSION_TTL_SECS: u32 = 3600;
/// Minimum configurable session TTL (seconds).
pub const MIN_SESSION_TTL_SECS: u32 = 60;
/// Maximum configurable session TTL (12 hours, in seconds).
pub const MAX_SESSION_TTL_SECS: u32 = 43_200;
/// Default simultaneous active/pending share grants permitted per requester.
pub const DEFAULT_MAX_GRANTS_PER_REQUESTER: u8 = 2;
/// Hard ceiling on per-requester share grants.
pub const MAX_ALLOWED_GRANTS_PER_REQUESTER: u8 = 8;

/// Origin requesting a screen, window, or VR spectator share stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShareRequester {
    NativeApp(u32),
    Container(u32),
}

/// Authority presented for control-plane approval, revocation, or policy updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortalAuthority {
    HostOwner,
    Requester(ShareRequester),
}

impl PortalAuthority {
    const fn is_host(self) -> bool {
        matches!(self, Self::HostOwner)
    }
}

/// Capture scope targeted by a share request or lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShareTarget {
    SingleWindow { window_id: u64 },
    SingleMonitor { monitor_id: u32 },
    VrSpectatorView,
}

/// Privacy classification attached to a compositor window/surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SurfaceSensitivity {
    Normal = 0,
    SensitiveVaultOrPassword = 1,
    ProtectedDrm = 2,
    LockScreenCover = 3,
}

impl SurfaceSensitivity {
    /// Returns true when the surface contains credentials, secrets, DRM, or lock-screen UI and
    /// MUST never appear unmasked in a screen share.
    pub const fn is_sensitive(self) -> bool {
        !matches!(self, Self::Normal)
    }

    /// Returns canonical ASCII identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::SensitiveVaultOrPassword => "sensitive_vault_or_password",
            Self::ProtectedDrm => "protected_drm",
            Self::LockScreenCover => "lock_screen_cover",
        }
    }
}

/// Axis-aligned pixel rectangle in monitor/surface coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Live window/surface entry inspected per frame for sensitive-window masking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisibleSurface {
    pub window_id: u64,
    pub monitor_id: u32,
    pub rect: SurfaceRect,
    pub sensitivity: SurfaceSensitivity,
    pub visible: bool,
}

/// Output blackout rectangle populated into caller slice during monitor/VR capture evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RedactionRect {
    pub window_id: u64,
    pub rect: SurfaceRect,
    pub sensitivity: SurfaceSensitivity,
}

/// Lifecycle state of a tracked share grant slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrantState {
    PendingOwnerApproval,
    Active,
    Revoked,
}

/// Reason a shared stream must immediately black out all outgoing pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlackoutReason {
    LockScreenActive,
    DynamicSensitiveSurface,
    TargetHiddenOrMinimized,
    RedactionMaskBufferFull,
}

/// Per-frame output returned without heap allocation by [`ScreenSharePortal::evaluate_frame_share_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameShareVerdict {
    AllowStream {
        capped_fps: u16,
        redaction_count: usize,
        frame_throttled: bool,
    },
    FullBlackout(BlackoutReason),
}

/// Errors returned fail-closed by [`ScreenSharePortal`] and `CRNSHR01` codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShareError {
    PortalDisabled,
    InvalidTarget,
    MonitorShareDisallowedByPolicy,
    SensitiveWindowShareForbidden,
    OwnerApprovalRequired,
    UnauthorizedHostAction,
    GrantQuotaExceeded,
    GrantTableFull,
    GrantNotFound,
    GrantRevokedOrStale,
    GrantExpired,
    TargetClosedRevoked,
    InvalidRequestedFps,
    InvalidPolicy(&'static str),
    Truncated,
    TrailingBytes,
    BadMagic,
    UnsupportedVersion(u32),
    CorruptCrc,
    MalformedField(&'static str),
}

impl fmt::Display for ShareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PortalDisabled => f.write_str("screen share portal disabled by policy"),
            Self::InvalidTarget => f.write_str("share target ID must be non-zero"),
            Self::MonitorShareDisallowedByPolicy => {
                f.write_str("container full-monitor screen share disabled by policy")
            }
            Self::SensitiveWindowShareForbidden => {
                f.write_str("sensitive password/vault/DRM/lock window cannot be shared directly")
            }
            Self::OwnerApprovalRequired => {
                f.write_str("host owner approval required before capturing frames")
            }
            Self::UnauthorizedHostAction => f.write_str("operation requires HostOwner authority"),
            Self::GrantQuotaExceeded => {
                f.write_str("requester exceeded max_grants_per_requester ceiling")
            }
            Self::GrantTableFull => f.write_str("screen share portal grant table full"),
            Self::GrantNotFound => f.write_str("share grant slot not found"),
            Self::GrantRevokedOrStale => f.write_str("share grant revoked or stale generation"),
            Self::GrantExpired => f.write_str("share grant exceeded max_session_ttl_secs"),
            Self::TargetClosedRevoked => {
                f.write_str("shared target window/monitor closed; grant revoked")
            }
            Self::InvalidRequestedFps => f.write_str("requested share FPS must be non-zero"),
            Self::InvalidPolicy(msg) => write!(f, "invalid screen share policy: {msg}"),
            Self::Truncated => f.write_str("CRNSHR01 payload truncated"),
            Self::TrailingBytes => f.write_str("CRNSHR01 payload has trailing bytes"),
            Self::BadMagic => f.write_str("invalid CRNSHR01 magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported CRNSHR01 version {v}"),
            Self::CorruptCrc => f.write_str("CRNSHR01 CRC32 mismatch"),
            Self::MalformedField(name) => write!(f, "malformed CRNSHR01 field: {name}"),
        }
    }
}

/// Persistent host screen-share portal policy (`CRNSHR01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScreenSharePolicyConfig {
    pub generation: u64,
    pub portal_enabled: bool,
    pub allow_container_monitor_share: bool,
    pub redact_sensitive_windows: bool,
    pub blackout_on_lock_screen: bool,
    pub max_share_fps: u16,
    pub max_session_ttl_secs: u32,
    pub max_grants_per_requester: u8,
}

impl Default for ScreenSharePolicyConfig {
    fn default() -> Self {
        Self {
            generation: 1,
            portal_enabled: true,
            allow_container_monitor_share: true,
            redact_sensitive_windows: true,
            blackout_on_lock_screen: true,
            max_share_fps: DEFAULT_MAX_SHARE_FPS,
            max_session_ttl_secs: DEFAULT_MAX_SESSION_TTL_SECS,
            max_grants_per_requester: DEFAULT_MAX_GRANTS_PER_REQUESTER,
        }
    }
}

impl ScreenSharePolicyConfig {
    /// Validates FPS cap, bounded session TTL, and per-requester lease quota.
    pub const fn validate(&self) -> Result<(), ShareError> {
        if self.max_share_fps == 0 || self.max_share_fps > MAX_ALLOWED_SHARE_FPS {
            return Err(ShareError::InvalidPolicy("max_share_fps outside [1, 60]"));
        }
        if self.max_session_ttl_secs < MIN_SESSION_TTL_SECS
            || self.max_session_ttl_secs > MAX_SESSION_TTL_SECS
        {
            return Err(ShareError::InvalidPolicy(
                "max_session_ttl_secs outside [60, 43200]",
            ));
        }
        if self.max_grants_per_requester == 0
            || self.max_grants_per_requester > MAX_ALLOWED_GRANTS_PER_REQUESTER
        {
            return Err(ShareError::InvalidPolicy(
                "max_grants_per_requester outside [1, 8]",
            ));
        }
        Ok(())
    }

    /// Encodes this configuration directly into a fixed 35-byte `CRNSHR01` array with zero
    /// heap allocations.
    pub fn encode_to_array(&self) -> Result<[u8; SHARE_POLICY_WIRE_LEN], ShareError> {
        self.validate()?;
        let mut out = [0u8; SHARE_POLICY_WIRE_LEN];
        out[0..8].copy_from_slice(SHARE_POLICY_MAGIC);
        out[8..12].copy_from_slice(&SHARE_POLICY_VERSION.to_le_bytes());
        out[12..20].copy_from_slice(&self.generation.to_le_bytes());
        out[20] = u8::from(self.portal_enabled);
        out[21] = u8::from(self.allow_container_monitor_share);
        out[22] = u8::from(self.redact_sensitive_windows);
        out[23] = u8::from(self.blackout_on_lock_screen);
        out[24..26].copy_from_slice(&self.max_share_fps.to_le_bytes());
        out[26..30].copy_from_slice(&self.max_session_ttl_secs.to_le_bytes());
        out[30] = self.max_grants_per_requester;
        let crc = crc32_ieee(&out[..SHARE_POLICY_WIRE_LEN - 4]);
        out[SHARE_POLICY_WIRE_LEN - 4..].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Encodes this configuration into caller-owned `out` with zero allocations once reserved.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), ShareError> {
        let encoded = self.encode_to_array()?;
        out.clear();
        out.extend_from_slice(&encoded);
        Ok(())
    }

    /// Encodes this configuration into a CRC32-authenticated `CRNSHR01` payload.
    pub fn encode(&self) -> Result<Vec<u8>, ShareError> {
        Ok(self.encode_to_array()?.to_vec())
    }

    /// Decodes and CRC32-authenticates a `CRNSHR01` payload fail-closed.
    pub fn decode(raw: &[u8]) -> Result<Self, ShareError> {
        if raw.len() < SHARE_POLICY_WIRE_LEN {
            return Err(ShareError::Truncated);
        }
        let body = &raw[..raw.len() - 4];
        let expected_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != expected_crc {
            return Err(ShareError::CorruptCrc);
        }
        if raw.len() > SHARE_POLICY_WIRE_LEN {
            return Err(ShareError::TrailingBytes);
        }
        let mut cur = PolicyCursor::new(body);
        if cur.take(8)? != SHARE_POLICY_MAGIC {
            return Err(ShareError::BadMagic);
        }
        let version = cur.u32()?;
        if version != SHARE_POLICY_VERSION {
            return Err(ShareError::UnsupportedVersion(version));
        }
        let cfg = Self {
            generation: cur.u64()?,
            portal_enabled: cur.bool("portal_enabled")?,
            allow_container_monitor_share: cur.bool("allow_container_monitor_share")?,
            redact_sensitive_windows: cur.bool("redact_sensitive_windows")?,
            blackout_on_lock_screen: cur.bool("blackout_on_lock_screen")?,
            max_share_fps: cur.u16()?,
            max_session_ttl_secs: cur.u32()?,
            max_grants_per_requester: cur.u8()?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Decodes `raw`, falling back fail-closed to default configuration on any error.
    pub fn decode_or_default(raw: &[u8]) -> (Self, Option<ShareError>) {
        match Self::decode(raw) {
            Ok(cfg) => (cfg, None),
            Err(err) => (Self::default(), Some(err)),
        }
    }
}

struct PolicyCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PolicyCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], ShareError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or(ShareError::Truncated)?;
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, ShareError> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self, field: &'static str) -> Result<bool, ShareError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(ShareError::MalformedField(field)),
        }
    }

    fn u16(&mut self) -> Result<u16, ShareError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, ShareError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, ShareError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Non-forgeable, generation-bound handle returned to a share requester.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShareGrant {
    pub slot_index: usize,
    pub grant_id: u64,
    pub generation: u64,
    pub requester: ShareRequester,
    pub target: ShareTarget,
    pub state: GrantState,
    pub capped_fps: u16,
    pub expires_at_ms: u64,
}

#[derive(Clone, Copy, Debug)]
struct GrantSlot {
    grant_id: u64,
    generation: u64,
    requester: ShareRequester,
    target: ShareTarget,
    state: GrantState,
    capped_fps: u16,
    expires_at_ms: u64,
    last_frame_ms: Option<u64>,
}

/// Per-frame compositor scene snapshot inspected with zero heap allocation.
#[derive(Clone, Copy, Debug)]
pub struct FrameShareScene<'a> {
    pub now_ms: u64,
    pub lock_screen_active: bool,
    pub target_still_open: bool,
    pub visible_surfaces: &'a [VisibleSurface],
}

/// Host-mediated screen-share portal managing requests, approvals, auto-revocations, and
/// zero-allocation per-frame sensitive window masking.
#[derive(Clone, Debug)]
pub struct ScreenSharePortal {
    config: ScreenSharePolicyConfig,
    slots: [Option<GrantSlot>; MAX_SHARE_GRANTS],
    pending_mask: u32,
    active_mask: u32,
    next_grant_id: u64,
    next_generation: u64,
    total_requested: u64,
    total_approved: u64,
    total_revoked: u64,
}

impl ScreenSharePortal {
    /// Creates a validated [`ScreenSharePortal`] with no initial grants.
    pub fn new(config: ScreenSharePolicyConfig) -> Result<Self, ShareError> {
        config.validate()?;
        Ok(Self {
            config,
            slots: [None; MAX_SHARE_GRANTS],
            pending_mask: 0,
            active_mask: 0,
            next_grant_id: 1,
            next_generation: 1,
            total_requested: 0,
            total_approved: 0,
            total_revoked: 0,
        })
    }

    /// Returns active configuration.
    pub const fn config(&self) -> &ScreenSharePolicyConfig {
        &self.config
    }

    /// Returns `(active_grants, pending_grants, total_revoked)`.
    #[inline]
    pub const fn stats(&self) -> (usize, usize, u64) {
        (
            self.active_mask.count_ones() as usize,
            self.pending_mask.count_ones() as usize,
            self.total_revoked,
        )
    }

    /// Updates policy configuration under `HostOwner` authority, immediately shutting down all
    /// shares if `portal_enabled` is turned off.
    pub fn apply_config(
        &mut self,
        authority: PortalAuthority,
        config: ScreenSharePolicyConfig,
    ) -> Result<(), ShareError> {
        if !authority.is_host() {
            return Err(ShareError::UnauthorizedHostAction);
        }
        config.validate()?;
        self.config = config;
        if !self.config.portal_enabled {
            let _ = self.kill_all_shares(authority);
        }
        Ok(())
    }

    /// Submits a new screen/window share request in [`GrantState::PendingOwnerApproval`].
    /// Sensitive windows and policy-disallowed monitor requests are rejected immediately fail-closed.
    pub fn request_share(
        &mut self,
        requester: ShareRequester,
        target: ShareTarget,
        target_sensitivity: SurfaceSensitivity,
        requested_fps: u16,
        _now_ms: u64,
    ) -> Result<ShareGrant, ShareError> {
        if !self.config.portal_enabled {
            return Err(ShareError::PortalDisabled);
        }
        if requested_fps == 0 {
            return Err(ShareError::InvalidRequestedFps);
        }
        match target {
            ShareTarget::SingleWindow { window_id } => {
                if window_id == 0 {
                    return Err(ShareError::InvalidTarget);
                }
                if target_sensitivity.is_sensitive() {
                    return Err(ShareError::SensitiveWindowShareForbidden);
                }
            }
            ShareTarget::SingleMonitor { monitor_id } => {
                if monitor_id == 0 {
                    return Err(ShareError::InvalidTarget);
                }
                if matches!(requester, ShareRequester::Container(_))
                    && !self.config.allow_container_monitor_share
                {
                    return Err(ShareError::MonitorShareDisallowedByPolicy);
                }
            }
            ShareTarget::VrSpectatorView => {}
        }

        let live_mask = self.pending_mask | self.active_mask;
        let mut live_for_req = 0usize;
        let mut scan = live_mask;
        while scan != 0 {
            let idx = scan.trailing_zeros() as usize;
            scan &= scan - 1;
            if let Some(s) = self.slots[idx]
                && s.requester == requester
            {
                live_for_req += 1;
            }
        }
        if live_for_req >= usize::from(self.config.max_grants_per_requester) {
            return Err(ShareError::GrantQuotaExceeded);
        }

        let free_mask = !live_mask;
        if free_mask == 0 {
            return Err(ShareError::GrantTableFull);
        }
        let slot_idx = free_mask.trailing_zeros() as usize;

        let grant_id = self.next_grant_id;
        let generation = self.next_generation;
        self.next_grant_id = self.next_grant_id.saturating_add(1);
        self.next_generation = self.next_generation.saturating_add(1);
        let capped_fps = requested_fps.min(self.config.max_share_fps);

        let entry = GrantSlot {
            grant_id,
            generation,
            requester,
            target,
            state: GrantState::PendingOwnerApproval,
            capped_fps,
            expires_at_ms: 0,
            last_frame_ms: None,
        };
        self.slots[slot_idx] = Some(entry);
        self.pending_mask |= 1u32 << slot_idx;
        self.total_requested = self.total_requested.saturating_add(1);

        Ok(ShareGrant {
            slot_index: slot_idx,
            grant_id,
            generation,
            requester,
            target,
            state: GrantState::PendingOwnerApproval,
            capped_fps,
            expires_at_ms: 0,
        })
    }

    fn revoke_slot(&mut self, slot_idx: usize) {
        if let Some(slot) = &mut self.slots[slot_idx]
            && slot.state != GrantState::Revoked
        {
            slot.state = GrantState::Revoked;
            slot.generation = self.next_generation;
            self.next_generation = self.next_generation.saturating_add(1);
            let bit = 1u32 << slot_idx;
            self.pending_mask &= !bit;
            self.active_mask &= !bit;
            self.total_revoked = self.total_revoked.saturating_add(1);
        }
    }

    /// Transitions a pending grant to [`GrantState::Active`] strictly under `HostOwner` approval.
    pub fn approve_grant(
        &mut self,
        authority: PortalAuthority,
        pending: &ShareGrant,
        target_sensitivity: SurfaceSensitivity,
        now_ms: u64,
    ) -> Result<ShareGrant, ShareError> {
        if !authority.is_host() {
            return Err(ShareError::OwnerApprovalRequired);
        }
        if !self.config.portal_enabled {
            return Err(ShareError::PortalDisabled);
        }
        let slot = self
            .slots
            .get_mut(pending.slot_index)
            .and_then(Option::as_mut)
            .ok_or(ShareError::GrantNotFound)?;
        if slot.grant_id != pending.grant_id || slot.generation != pending.generation {
            return Err(ShareError::GrantRevokedOrStale);
        }
        if slot.state != GrantState::PendingOwnerApproval {
            return Err(ShareError::GrantRevokedOrStale);
        }
        if matches!(slot.target, ShareTarget::SingleWindow { .. })
            && target_sensitivity.is_sensitive()
        {
            self.revoke_slot(pending.slot_index);
            return Err(ShareError::SensitiveWindowShareForbidden);
        }

        let ttl_ms = u64::from(self.config.max_session_ttl_secs).saturating_mul(1000);
        let expires_at_ms = now_ms.saturating_add(ttl_ms);
        let new_gen = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);

        slot.state = GrantState::Active;
        slot.generation = new_gen;
        slot.expires_at_ms = expires_at_ms;
        let bit = 1u32 << pending.slot_index;
        self.pending_mask &= !bit;
        self.active_mask |= bit;
        self.total_approved = self.total_approved.saturating_add(1);

        Ok(ShareGrant {
            slot_index: pending.slot_index,
            grant_id: slot.grant_id,
            generation: new_gen,
            requester: slot.requester,
            target: slot.target,
            state: GrantState::Active,
            capped_fps: slot.capped_fps,
            expires_at_ms,
        })
    }

    /// Revokes a specific grant on host owner or owning requester stop.
    pub fn revoke_grant(
        &mut self,
        authority: PortalAuthority,
        grant: &ShareGrant,
    ) -> Result<(), ShareError> {
        let slot = self
            .slots
            .get(grant.slot_index)
            .and_then(Option::as_ref)
            .ok_or(ShareError::GrantNotFound)?;
        if slot.grant_id != grant.grant_id {
            return Err(ShareError::GrantRevokedOrStale);
        }
        if !authority.is_host() && authority != PortalAuthority::Requester(slot.requester) {
            return Err(ShareError::UnauthorizedHostAction);
        }
        self.revoke_slot(grant.slot_index);
        Ok(())
    }

    fn revoke_matching(&mut self, mut predicate: impl FnMut(&GrantSlot) -> bool) -> usize {
        let mut live = self.pending_mask | self.active_mask;
        let mut revoked = 0usize;
        while live != 0 {
            let idx = live.trailing_zeros() as usize;
            live &= live - 1;
            if let Some(slot) = self.slots[idx]
                && slot.state != GrantState::Revoked
                && predicate(&slot)
            {
                self.revoke_slot(idx);
                revoked += 1;
            }
        }
        revoked
    }

    /// Immediately revokes all grants targeting `window_id` when that window closes or unmaps.
    pub fn on_window_closed(&mut self, window_id: u64) -> usize {
        self.revoke_matching(|slot| {
            matches!(slot.target, ShareTarget::SingleWindow { window_id: w } if w == window_id)
        })
    }

    /// Immediately revokes all grants targeting a detached physical monitor.
    pub fn on_monitor_detached(&mut self, monitor_id: u32) -> usize {
        self.revoke_matching(|slot| {
            matches!(slot.target, ShareTarget::SingleMonitor { monitor_id: m } if m == monitor_id)
        })
    }

    /// Immediately revokes all grants held by an exiting container or native app.
    pub fn on_requester_exited(&mut self, requester: ShareRequester) -> usize {
        self.revoke_matching(|slot| slot.requester == requester)
    }

    /// Unbypassable emergency kill-switch revoking every pending and active share lease atomically.
    pub fn kill_all_shares(&mut self, authority: PortalAuthority) -> Result<usize, ShareError> {
        if !authority.is_host() {
            return Err(ShareError::UnauthorizedHostAction);
        }
        Ok(self.revoke_matching(|_| true))
    }

    /// Evaluates one frame share request against active grant authentication, TTL, target
    /// lifecycle, lock-screen blackout, and automatic sensitive-window masking with ZERO heap
    /// allocations.
    pub fn evaluate_frame_share_into(
        &mut self,
        caller: ShareRequester,
        grant: &ShareGrant,
        scene: &FrameShareScene<'_>,
        redactions_out: &mut [RedactionRect],
    ) -> Result<FrameShareVerdict, ShareError> {
        let Some(slot) = self.slots.get(grant.slot_index).and_then(|s| *s) else {
            return Err(ShareError::GrantRevokedOrStale);
        };

        if slot.grant_id != grant.grant_id
            || slot.generation != grant.generation
            || slot.requester != caller
            || slot.requester != grant.requester
            || slot.target != grant.target
        {
            return Err(ShareError::GrantRevokedOrStale);
        }
        if slot.state == GrantState::PendingOwnerApproval {
            return Err(ShareError::OwnerApprovalRequired);
        }
        if slot.state != GrantState::Active {
            return Err(ShareError::GrantRevokedOrStale);
        }
        if !self.config.portal_enabled {
            self.revoke_slot(grant.slot_index);
            return Err(ShareError::PortalDisabled);
        }
        if scene.now_ms >= slot.expires_at_ms {
            self.revoke_slot(grant.slot_index);
            return Err(ShareError::GrantExpired);
        }
        if !scene.target_still_open {
            self.revoke_slot(grant.slot_index);
            return Err(ShareError::TargetClosedRevoked);
        }

        // Lock-screen unconditionally blacks out every active share frame regardless of config.
        if scene.lock_screen_active {
            return Ok(FrameShareVerdict::FullBlackout(
                BlackoutReason::LockScreenActive,
            ));
        }

        let capped_fps = slot.capped_fps.min(self.config.max_share_fps).max(1);
        let min_interval_ms = 1000u64 / u64::from(capped_fps);
        let frame_throttled = slot
            .last_frame_ms
            .is_some_and(|prev| scene.now_ms.saturating_sub(prev) < min_interval_ms);

        match slot.target {
            ShareTarget::SingleWindow { window_id } => {
                let mut found_visible = false;
                for s in scene.visible_surfaces {
                    if s.window_id == window_id {
                        if s.sensitivity.is_sensitive() {
                            return Ok(FrameShareVerdict::FullBlackout(
                                BlackoutReason::DynamicSensitiveSurface,
                            ));
                        }
                        if s.visible && s.rect.width > 0 && s.rect.height > 0 {
                            found_visible = true;
                        }
                    }
                }
                if !found_visible {
                    return Ok(FrameShareVerdict::FullBlackout(
                        BlackoutReason::TargetHiddenOrMinimized,
                    ));
                }
                if !frame_throttled && let Some(s) = &mut self.slots[grant.slot_index] {
                    s.last_frame_ms = Some(scene.now_ms);
                }
                Ok(FrameShareVerdict::AllowStream {
                    capped_fps,
                    redaction_count: 0,
                    frame_throttled,
                })
            }
            ShareTarget::SingleMonitor { monitor_id } => {
                let Some(redaction_count) =
                    collect_redactions(scene.visible_surfaces, Some(monitor_id), redactions_out)
                else {
                    // Fail-closed: never risk leaking unmasked sensitive pixels if mask buffer overflows.
                    return Ok(FrameShareVerdict::FullBlackout(
                        BlackoutReason::RedactionMaskBufferFull,
                    ));
                };
                if !frame_throttled && let Some(s) = &mut self.slots[grant.slot_index] {
                    s.last_frame_ms = Some(scene.now_ms);
                }
                Ok(FrameShareVerdict::AllowStream {
                    capped_fps,
                    redaction_count,
                    frame_throttled,
                })
            }
            ShareTarget::VrSpectatorView => {
                let Some(redaction_count) =
                    collect_redactions(scene.visible_surfaces, None, redactions_out)
                else {
                    return Ok(FrameShareVerdict::FullBlackout(
                        BlackoutReason::RedactionMaskBufferFull,
                    ));
                };
                if !frame_throttled && let Some(s) = &mut self.slots[grant.slot_index] {
                    s.last_frame_ms = Some(scene.now_ms);
                }
                Ok(FrameShareVerdict::AllowStream {
                    capped_fps,
                    redaction_count,
                    frame_throttled,
                })
            }
        }
    }
}

fn collect_redactions(
    surfaces: &[VisibleSurface],
    monitor_filter: Option<u32>,
    redactions_out: &mut [RedactionRect],
) -> Option<usize> {
    let mut redaction_count = 0usize;
    for s in surfaces {
        if monitor_filter.is_some_and(|m| s.monitor_id != m) {
            continue;
        }
        if s.visible && s.rect.width > 0 && s.rect.height > 0 && s.sensitivity.is_sensitive() {
            if redaction_count >= redactions_out.len() {
                return None;
            }
            redactions_out[redaction_count] = RedactionRect {
                window_id: s.window_id,
                rect: s.rect,
                sensitivity: s.sensitivity,
            };
            redaction_count += 1;
        }
    }
    Some(redaction_count)
}

/// Deterministic self-test report returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScreenShareSelftestReport {
    pub passed: bool,
    pub owner_approval_and_sensitive_deny_verified: bool,
    pub dynamic_mask_and_lock_blackout_verified: bool,
    pub close_auto_revoke_verified: bool,
    pub fps_quota_and_kill_switch_verified: bool,
    pub codec_crc_verified: bool,
    pub detail: String,
}

impl ScreenShareSelftestReport {
    /// Streams this self-test report as compact JSON directly into `out` without allocating
    /// intermediate strings.
    pub fn write_json_into(&self, out: &mut String) {
        out.reserve(240 + self.detail.len());
        out.push_str("{\"ok\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"passed\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"owner_approval_and_sensitive_deny_verified\":");
        out.push_str(if self.owner_approval_and_sensitive_deny_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"dynamic_mask_and_lock_blackout_verified\":");
        out.push_str(if self.dynamic_mask_and_lock_blackout_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"close_auto_revoke_verified\":");
        out.push_str(if self.close_auto_revoke_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"fps_quota_and_kill_switch_verified\":");
        out.push_str(if self.fps_quota_and_kill_switch_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"codec_crc_verified\":");
        out.push_str(if self.codec_crc_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"detail\":\"");
        crate::print_spool_policy::push_detail_escaped(out, &self.detail);
        out.push_str("\"}");
    }

    /// Serializes this self-test report into compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write_json_into(&mut out);
        out
    }
}

/// Executes deterministic verification of owner approval mediation, sensitive window share
/// rejection, monitor password-manager redaction, lock-screen blackout, window-close auto-revocation,
/// quota/FPS/kill-switch controls, and `CRNSHR01` CRC32 tampering rejection.
pub fn run_selftest() -> ScreenShareSelftestReport {
    let mut portal = match ScreenSharePortal::new(ScreenSharePolicyConfig::default()) {
        Ok(p) => p,
        Err(_) => {
            return ScreenShareSelftestReport {
                passed: false,
                owner_approval_and_sensitive_deny_verified: false,
                dynamic_mask_and_lock_blackout_verified: false,
                close_auto_revoke_verified: false,
                fps_quota_and_kill_switch_verified: false,
                codec_crc_verified: false,
                detail: String::from("failed to initialize ScreenSharePortal"),
            };
        }
    };

    let req_c = ShareRequester::Container(12);
    let sensitive_denied = portal.request_share(
        req_c,
        ShareTarget::SingleWindow { window_id: 99 },
        SurfaceSensitivity::SensitiveVaultOrPassword,
        60,
        100,
    ) == Err(ShareError::SensitiveWindowShareForbidden);

    let pending_win = portal.request_share(
        req_c,
        ShareTarget::SingleWindow { window_id: 42 },
        SurfaceSensitivity::Normal,
        60,
        100,
    );
    let mut masks = [RedactionRect {
        window_id: 0,
        rect: SurfaceRect::default(),
        sensitivity: SurfaceSensitivity::Normal,
    }; 8];
    let surfaces = [
        VisibleSurface {
            window_id: 42,
            monitor_id: 1,
            rect: SurfaceRect {
                x: 0,
                y: 0,
                width: 1280,
                height: 720,
            },
            sensitivity: SurfaceSensitivity::Normal,
            visible: true,
        },
        VisibleSurface {
            window_id: 88,
            monitor_id: 1,
            rect: SurfaceRect {
                x: 100,
                y: 80,
                width: 420,
                height: 300,
            },
            sensitivity: SurfaceSensitivity::SensitiveVaultOrPassword,
            visible: true,
        },
    ];
    let self_approve_denied = pending_win.as_ref().is_ok_and(|g| {
        portal.approve_grant(
            PortalAuthority::Requester(req_c),
            g,
            SurfaceSensitivity::Normal,
            105,
        ) == Err(ShareError::OwnerApprovalRequired)
            && portal.evaluate_frame_share_into(
                req_c,
                g,
                &FrameShareScene {
                    now_ms: 110,
                    lock_screen_active: false,
                    target_still_open: true,
                    visible_surfaces: &surfaces,
                },
                &mut masks,
            ) == Err(ShareError::OwnerApprovalRequired)
    });
    let active_win = pending_win.ok().and_then(|g| {
        portal
            .approve_grant(
                PortalAuthority::HostOwner,
                &g,
                SurfaceSensitivity::Normal,
                120,
            )
            .ok()
    });
    let owner_approval_and_sensitive_deny_verified =
        sensitive_denied && self_approve_denied && active_win.is_some();

    let mon_grant = portal
        .request_share(
            req_c,
            ShareTarget::SingleMonitor { monitor_id: 1 },
            SurfaceSensitivity::Normal,
            120,
            125,
        )
        .ok()
        .and_then(|g| {
            portal
                .approve_grant(
                    PortalAuthority::HostOwner,
                    &g,
                    SurfaceSensitivity::Normal,
                    130,
                )
                .ok()
        });

    let mon_masked_ok = mon_grant.is_some_and(|g| {
        portal.evaluate_frame_share_into(
            req_c,
            &g,
            &FrameShareScene {
                now_ms: 200,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &surfaces,
            },
            &mut masks,
        ) == Ok(FrameShareVerdict::AllowStream {
            capped_fps: 30,
            redaction_count: 1,
            frame_throttled: false,
        }) && masks[0].window_id == 88
            && portal.evaluate_frame_share_into(
                req_c,
                &g,
                &FrameShareScene {
                    now_ms: 250,
                    lock_screen_active: true,
                    target_still_open: true,
                    visible_surfaces: &surfaces,
                },
                &mut masks,
            ) == Ok(FrameShareVerdict::FullBlackout(
                BlackoutReason::LockScreenActive,
            ))
    });
    let dynamic_sensitive_win = active_win.is_some_and(|g| {
        let mut dyn_surfaces = surfaces;
        dyn_surfaces[0].sensitivity = SurfaceSensitivity::SensitiveVaultOrPassword;
        portal.evaluate_frame_share_into(
            req_c,
            &g,
            &FrameShareScene {
                now_ms: 300,
                lock_screen_active: false,
                target_still_open: true,
                visible_surfaces: &dyn_surfaces,
            },
            &mut masks,
        ) == Ok(FrameShareVerdict::FullBlackout(
            BlackoutReason::DynamicSensitiveSurface,
        ))
    });
    let dynamic_mask_and_lock_blackout_verified = mon_masked_ok && dynamic_sensitive_win;

    let close_auto_revoke_verified = active_win.is_some_and(|g| {
        portal.on_window_closed(42) == 1
            && portal.evaluate_frame_share_into(
                req_c,
                &g,
                &FrameShareScene {
                    now_ms: 350,
                    lock_screen_active: false,
                    target_still_open: true,
                    visible_surfaces: &surfaces,
                },
                &mut masks,
            ) == Err(ShareError::GrantRevokedOrStale)
    });

    // Re-add second grant to test max_grants_per_requester = 2 ceiling, then kill_all_shares.
    let second_grant = portal.request_share(
        req_c,
        ShareTarget::VrSpectatorView,
        SurfaceSensitivity::Normal,
        60,
        400,
    );
    let third_denied = portal.request_share(
        req_c,
        ShareTarget::SingleWindow { window_id: 43 },
        SurfaceSensitivity::Normal,
        30,
        400,
    ) == Err(ShareError::GrantQuotaExceeded);
    let kill_ok = portal.kill_all_shares(PortalAuthority::HostOwner) == Ok(2)
        && mon_grant.is_some_and(|g| {
            portal.evaluate_frame_share_into(
                req_c,
                &g,
                &FrameShareScene {
                    now_ms: 450,
                    lock_screen_active: false,
                    target_still_open: true,
                    visible_surfaces: &surfaces,
                },
                &mut masks,
            ) == Err(ShareError::GrantRevokedOrStale)
        });
    let fps_quota_and_kill_switch_verified = second_grant.is_ok() && third_denied && kill_ok;

    let custom_cfg = ScreenSharePolicyConfig {
        generation: 11,
        portal_enabled: true,
        allow_container_monitor_share: false,
        redact_sensitive_windows: true,
        blackout_on_lock_screen: true,
        max_share_fps: 24,
        max_session_ttl_secs: 900,
        max_grants_per_requester: 1,
    };
    let codec_crc_verified = match custom_cfg.encode() {
        Ok(mut raw) => {
            let roundtrip = ScreenSharePolicyConfig::decode(&raw) == Ok(custom_cfg);
            raw[9] ^= 0x01;
            let (fallback, err) = ScreenSharePolicyConfig::decode_or_default(&raw);
            roundtrip
                && err == Some(ShareError::CorruptCrc)
                && fallback == ScreenSharePolicyConfig::default()
        }
        Err(_) => false,
    };

    let passed = owner_approval_and_sensitive_deny_verified
        && dynamic_mask_and_lock_blackout_verified
        && close_auto_revoke_verified
        && fps_quota_and_kill_switch_verified
        && codec_crc_verified;
    let detail = if passed {
        String::from(
            "all screen-share owner-approval, vault masking, lock blackout, close auto-revocation, and CRNSHR01 checks passed",
        )
    } else {
        use core::fmt::Write;
        let mut msg = String::with_capacity(96);
        let _ = write!(
            &mut msg,
            "selftest failed: approve={owner_approval_and_sensitive_deny_verified} mask={dynamic_mask_and_lock_blackout_verified} close={close_auto_revoke_verified} quota={fps_quota_and_kill_switch_verified} codec={codec_crc_verified}"
        );
        msg
    };

    ScreenShareSelftestReport {
        passed,
        owner_approval_and_sensitive_deny_verified,
        dynamic_mask_and_lock_blackout_verified,
        close_auto_revoke_verified,
        fps_quota_and_kill_switch_verified,
        codec_crc_verified,
        detail,
    }
}
