#![forbid(unsafe_code)]

//! Owner-controlled remote access (HTTP API / VNC / KVM) policy engine.
//!
//! Provides zero-allocation hot-path request authorization supporting:
//! - Three explicit owner-controlled modes (`OpenLanLab`, `TokenRequiredLan`,
//!   `StrictAllowlistAndToken`) with private/LAN subnet & CIDR allowlist enforcement.
//! - Scoped least-privilege access grants verified via SHA-256 token digests and
//!   constant-time 32-byte comparison (`ct_eq_32`), with strict `[REDACTED]` formatting.
//! - Zero-downtime dual-token rotation with bounded grace window and immediate revocation.
//! - Per-peer exponential brute-force backoff without starving distinct honest LAN peers.
//! - Lock-screen privacy curtain blocking unauthenticated / VNC / KVM / interactive
//!   container control while keeping headless `FullOwnerAdmin` and `ReadOnlyTelemetry`
//!   health checks available.
//! - Tamper-evident hash-chained inline audit ring and CRC32-authenticated `CRNRMT01`
//!   persistent policy codec (storing only SHA-256 digests, never plaintext tokens).

use alloc::vec::Vec;
use core::fmt;
use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;

/// Stable ABI identifier for the remote-access policy status surface.
pub const REMOTE_ACCESS_POLICY_ABI_VERSION: u64 = 0x524D_5441_0001_0001;

/// Magic header for CRC32-authenticated persistent remote-access policy snapshots.
pub const REMOTE_ACCESS_POLICY_MAGIC: [u8; 8] = *b"CRNRMT01";

/// Binary format version for `CRNRMT01` persistent snapshots.
pub const REMOTE_ACCESS_POLICY_VERSION: u16 = 1;

/// Maximum number of explicit IPv4 CIDR allowlist entries.
pub const MAX_ALLOWLIST_CIDRS: usize = 16;

/// Maximum number of additional scoped secondary tokens alongside active + previous.
pub const MAX_SECONDARY_TOKENS: usize = 6;

/// Maximum number of tracked source peers in the fixed-size inline backoff table.
pub const MAX_TRACKED_PEERS: usize = 64;

/// Maximum number of concurrently tracked active remote sessions.
pub const MAX_ACTIVE_SESSIONS: usize = 32;

/// Capacity of the fixed-size inline hash-chained audit ring.
pub const MAX_AUDIT_ENTRIES: usize = 64;

/// Maximum rotation grace window (24 hours in milliseconds).
pub const MAX_TOKEN_GRACE_WINDOW_MS: u64 = 24 * 60 * 60 * 1_000;

/// Default idle timeout for remote sessions (30 minutes in milliseconds).
pub const DEFAULT_SESSION_IDLE_TIMEOUT_MS: u64 = 30 * 60 * 1_000;

/// Default consecutive failed auth attempts before activating per-peer backoff.
pub const DEFAULT_MAX_FAILED_ATTEMPTS: u8 = 5;

/// Default initial brute-force backoff duration (2 seconds).
pub const DEFAULT_BASE_BACKOFF_MS: u64 = 2_000;

/// Default maximum capped brute-force backoff duration (300 seconds).
pub const DEFAULT_MAX_BACKOFF_MS: u64 = 300_000;

/// Constant-time comparison of two 32-byte digests.
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    core::hint::black_box(diff) == 0
}

/// Compute the SHA-256 digest of a raw bearer token without heap allocation.
pub fn hash_token_sha256(raw_token: &[u8]) -> Result<TokenDigest, RemoteAccessError> {
    if raw_token.is_empty() {
        return Err(RemoteAccessError::EmptyToken);
    }
    let mut hasher = Sha256::new();
    hasher.update(raw_token);
    let out = hasher.finalize();
    let mut bytes = [0u8; 32];
    bytes.copy_from_slice(&out);
    TokenDigest::from_bytes(bytes)
}

/// IPv4 address value type for peer identification and subnet checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ipv4Addr(pub [u8; 4]);

impl Ipv4Addr {
    /// Construct an IPv4 address from four octets.
    pub const fn new(a: u8, b: u8, c: u8, d: u8) -> Self {
        Self([a, b, c, d])
    }

    /// Return the four address octets.
    pub const fn octets(self) -> [u8; 4] {
        self.0
    }

    /// Convert to big-endian `u32`.
    pub const fn to_u32(self) -> u32 {
        u32::from_be_bytes(self.0)
    }

    /// Construct from big-endian `u32`.
    pub const fn from_u32(v: u32) -> Self {
        Self(v.to_be_bytes())
    }

    /// True if the address is in `127.0.0.0/8`.
    pub const fn is_loopback(self) -> bool {
        self.0[0] == 127
    }

    /// True if the address is in RFC 1918 private space (`10/8`, `172.16/12`, `192.168/16`).
    pub const fn is_rfc1918(self) -> bool {
        let [a, b, _, _] = self.0;
        a == 10 || (a == 172 && (b >= 16 && b <= 31)) || (a == 192 && b == 168)
    }

    /// True if the address is IPv4 link-local (`169.254.0.0/16`).
    pub const fn is_link_local(self) -> bool {
        self.0[0] == 169 && self.0[1] == 254
    }

    /// True if the address is in carrier-grade NAT / Tailscale mesh space (`100.64.0.0/10`).
    pub const fn is_cgnat_mesh(self) -> bool {
        self.0[0] == 100 && (self.0[1] >= 64 && self.0[1] <= 127)
    }

    /// True if the address is a valid local/private LAN/mesh address (excludes WAN, `0.0.0.0`,
    /// multicast, and broadcast).
    pub const fn is_lan_or_private(self) -> bool {
        if self.0[0] == 0 || self.0[0] >= 224 {
            return false;
        }
        self.is_loopback() || self.is_rfc1918() || self.is_link_local() || self.is_cgnat_mesh()
    }
}

/// Canonicalized IPv4 CIDR block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ipv4Cidr {
    network: Ipv4Addr,
    prefix_len: u8,
}

impl Ipv4Cidr {
    /// Construct and canonicalize an IPv4 CIDR block (`prefix_len` must be `<= 32`).
    pub const fn new(addr: Ipv4Addr, prefix_len: u8) -> Result<Self, RemoteAccessError> {
        if prefix_len > 32 {
            return Err(RemoteAccessError::InvalidCidrPrefix);
        }
        let mask = cidr_mask(prefix_len);
        Ok(Self {
            network: Ipv4Addr::from_u32(addr.to_u32() & mask),
            prefix_len,
        })
    }

    /// Canonical network address of the CIDR block.
    pub const fn network(self) -> Ipv4Addr {
        self.network
    }

    /// Prefix length in bits (`0..=32`).
    pub const fn prefix_len(self) -> u8 {
        self.prefix_len
    }

    /// True if `ip` falls inside this CIDR block.
    pub const fn contains(self, ip: Ipv4Addr) -> bool {
        let mask = cidr_mask(self.prefix_len);
        (ip.to_u32() & mask) == self.network.to_u32()
    }
}

const fn cidr_mask(prefix_len: u8) -> u32 {
    if prefix_len == 0 {
        0
    } else {
        u32::MAX << (32 - prefix_len)
    }
}

/// SHA-256 digest of a bearer token. Never reveals bytes via `Debug`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TokenDigest([u8; 32]);

impl TokenDigest {
    /// Construct a validated non-zero SHA-256 token digest.
    pub const fn from_bytes(bytes: [u8; 32]) -> Result<Self, RemoteAccessError> {
        let mut or_all = 0u8;
        let mut i = 0;
        while i < 32 {
            or_all |= bytes[i];
            i += 1;
        }
        if or_all == 0 {
            return Err(RemoteAccessError::ZeroTokenDigest);
        }
        Ok(Self(bytes))
    }

    /// Borrow the raw 32-byte SHA-256 digest for persistence serialization.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Constant-time equality comparison against another digest.
    pub fn ct_eq(&self, other: &Self) -> bool {
        ct_eq_32(&self.0, &other.0)
    }
}

impl fmt::Debug for TokenDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TokenDigest(\"[REDACTED]\")")
    }
}

/// Owner-selected remote access policy mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RemoteAccessMode {
    /// Owner-opt-in local lab mode allowing unauthenticated LAN access while unlocked;
    /// still blocks WAN peers, honors the VNC toggle, and enforces the lock-screen curtain.
    OpenLanLab = 0,
    /// Requires a valid scoped SHA-256 token from a private LAN or allowlisted peer.
    TokenRequiredLan = 1,
    /// Requires both a valid scoped SHA-256 token and an explicit CIDR allowlist match.
    StrictAllowlistAndToken = 2,
}

impl RemoteAccessMode {
    fn from_u8(v: u8) -> Result<Self, RemotePolicyCodecError> {
        match v {
            0 => Ok(Self::OpenLanLab),
            1 => Ok(Self::TokenRequiredLan),
            2 => Ok(Self::StrictAllowlistAndToken),
            _ => Err(RemotePolicyCodecError::InvalidEnumValue),
        }
    }
}

/// Remote service endpoint targeted by an incoming request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RemoteServiceKind {
    /// Bare-metal HTTP control & telemetry API (`:8080`).
    HttpApi = 0,
    /// Bare-metal VNC framebuffer display server (`:5900`).
    VncDisplay = 1,
    /// Remote KVM frame/input stream.
    KvmStream = 2,
    /// Low-level diagnostics and self-test surface.
    DebugDiagnostics = 3,
}

/// Individual least-privilege access capability scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AccessScope {
    /// Read-only health, status, and telemetry endpoints.
    ReadOnlyTelemetry = 1 << 0,
    /// Passive VNC/KVM framebuffer observation without input injection.
    VncViewOnly = 1 << 1,
    /// Interactive VNC/KVM pointer and keyboard input control.
    VncInputControl = 1 << 2,
    /// Container lifecycle and application control operations.
    ContainerControl = 1 << 3,
    /// Power state, reboot, sleep, and boot-slot operations.
    PowerAndBoot = 1 << 4,
    /// Full owner administrative privilege (implies all scopes).
    FullOwnerAdmin = 1 << 5,
}

/// Validated set of granted `AccessScope` capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccessScopeMask(u8);

impl AccessScopeMask {
    /// Bitmask of all defined scope flags.
    pub const ALL_KNOWN_BITS: u8 = 0x3F;

    /// Empty scope mask granting no capabilities.
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Construct from raw bits, failing closed if unknown reserved bits are set.
    pub const fn from_bits(bits: u8) -> Result<Self, RemoteAccessError> {
        if (bits & !Self::ALL_KNOWN_BITS) != 0 {
            return Err(RemoteAccessError::InvalidScopeBits);
        }
        Ok(Self(bits))
    }

    /// Construct a mask granting a single `AccessScope`.
    pub const fn from_scope(scope: AccessScope) -> Self {
        Self(scope as u8)
    }

    /// Return a new mask adding `scope`.
    pub const fn with(self, scope: AccessScope) -> Self {
        Self(self.0 | (scope as u8))
    }

    /// Union two scope masks.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Raw validated scope bitmask.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// True if no scopes are set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// True if this exact scope bit is set.
    pub const fn contains_exact(self, scope: AccessScope) -> bool {
        (self.0 & (scope as u8)) != 0
    }

    /// True if this mask authorizes `required` (`FullOwnerAdmin` satisfies all scopes).
    pub const fn permits(self, required: AccessScope) -> bool {
        self.contains_exact(AccessScope::FullOwnerAdmin) || self.contains_exact(required)
    }
}

/// Configuration errors returned by mutators and validators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteAccessError {
    /// Raw token slice was empty.
    EmptyToken,
    /// Token digest was all zeroes.
    ZeroTokenDigest,
    /// Scope bitmask contained undefined bits or was empty where non-empty is required.
    InvalidScopeBits,
    /// CIDR prefix length exceeded 32.
    InvalidCidrPrefix,
    /// Allowlist reached `MAX_ALLOWLIST_CIDRS`.
    AllowlistFull,
    /// Grace window exceeded `MAX_TOKEN_GRACE_WINDOW_MS`.
    GraceWindowTooLong,
    /// Attempted to rotate to the exact same digest already active.
    TokenReuseDenied,
    /// Secondary scoped token table reached `MAX_SECONDARY_TOKENS`.
    SecondaryTokenTableFull,
    /// Duplicate token digest already present in the token table.
    DuplicateTokenDigest,
    /// Backoff parameters violated invariants (`max_failed_attempts == 0`,
    /// `base_backoff_ms < 100`, or `max_backoff_ms < base_backoff_ms`).
    InvalidBackoffConfig,
    /// Session idle timeout was zero.
    InvalidSessionTimeout,
    /// Session identifier was unknown, revoked, or expired.
    SessionInvalidOrExpired,
}

/// Reasons a remote access request was denied fail-closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthDenyReason {
    /// Peer is currently under exponential brute-force backoff.
    PeerBackoffActive {
        /// Remaining lockout window in milliseconds.
        retry_after_ms: u64,
    },
    /// Target service (e.g. VNC or diagnostics) is disabled by owner policy.
    ServiceDisabled,
    /// Source IPv4 is outside the permitted LAN or explicit CIDR allowlist.
    SubnetDenied,
    /// Access mode requires a bearer token, but none was presented.
    TokenRequired,
    /// Presented token did not match any active, grace-window, or secondary token.
    InvalidToken,
    /// Presented token matched a rotated-out or TTL-expired token past its deadline.
    TokenExpired,
    /// Token authenticated, but lacked the required least-privilege scope.
    InsufficientScope,
    /// Desktop lock-screen privacy curtain blocked this service or scope.
    DesktopLocked,
    /// Active session table reached `MAX_ACTIVE_SESSIONS`.
    SessionLimitReached,
}

/// Authorization receipt emitted when a request is permitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuthGrant {
    /// Peer IPv4 address that was authorized.
    pub peer: Ipv4Addr,
    /// Target remote service.
    pub service: RemoteServiceKind,
    /// Authorized access scope.
    pub granted_scope: AccessScope,
    /// Matched token identifier (`None` only in unauthenticated `OpenLanLab`).
    pub token_id: Option<u32>,
    /// True if authenticated using the previous token inside its rotation grace window.
    pub via_grace_token: bool,
}

/// Result of evaluating an incoming `AccessRequest`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthDecision {
    /// Request permitted.
    Allow(AuthGrant),
    /// Request denied fail-closed with explicit reason.
    Deny(AuthDenyReason),
}

/// Incoming remote-access authorization request (stack-only, zero heap allocations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccessRequest {
    /// Source peer IPv4 address.
    pub peer: Ipv4Addr,
    /// Target service.
    pub service: RemoteServiceKind,
    /// Minimum scope required by the requested operation.
    pub required_scope: AccessScope,
    /// Optional SHA-256 digest of the bearer token presented by the peer.
    pub token_digest: Option<TokenDigest>,
}

/// Exponential brute-force backoff parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackoffConfig {
    /// Consecutive auth failures before peer lockout engages (`>= 1`).
    pub max_failed_attempts: u8,
    /// Initial lockout duration in milliseconds (`>= 100`).
    pub base_backoff_ms: u64,
    /// Maximum capped lockout duration in milliseconds (`>= base_backoff_ms`).
    pub max_backoff_ms: u64,
}

impl Default for BackoffConfig {
    fn default() -> Self {
        Self {
            max_failed_attempts: DEFAULT_MAX_FAILED_ATTEMPTS,
            base_backoff_ms: DEFAULT_BASE_BACKOFF_MS,
            max_backoff_ms: DEFAULT_MAX_BACKOFF_MS,
        }
    }
}

impl BackoffConfig {
    /// Validate invariants of the backoff configuration.
    pub const fn validate(&self) -> Result<(), RemoteAccessError> {
        if self.max_failed_attempts == 0
            || self.base_backoff_ms < 100
            || self.max_backoff_ms < self.base_backoff_ms
        {
            return Err(RemoteAccessError::InvalidBackoffConfig);
        }
        Ok(())
    }
}

/// Static owner configuration for the remote access arbiter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteAccessConfig {
    /// Active access control mode.
    pub mode: RemoteAccessMode,
    /// Owner master toggle enabling VNC/KVM remote display streams.
    pub vnc_enabled: bool,
    /// Owner toggle enabling debug diagnostics endpoints.
    pub debug_diagnostics_enabled: bool,
    /// Whether `FullOwnerAdmin` may attach to VNC/KVM while the lock screen is active.
    pub allow_admin_vnc_when_locked: bool,
    /// Idle session timeout in milliseconds.
    pub session_idle_timeout_ms: u64,
    /// Per-peer exponential backoff parameters.
    pub backoff: BackoffConfig,
    allowlist: [Option<Ipv4Cidr>; MAX_ALLOWLIST_CIDRS],
    allowlist_len: usize,
}

impl Default for RemoteAccessConfig {
    fn default() -> Self {
        Self {
            mode: RemoteAccessMode::TokenRequiredLan,
            vnc_enabled: false,
            debug_diagnostics_enabled: true,
            allow_admin_vnc_when_locked: false,
            session_idle_timeout_ms: DEFAULT_SESSION_IDLE_TIMEOUT_MS,
            backoff: BackoffConfig::default(),
            allowlist: [None; MAX_ALLOWLIST_CIDRS],
            allowlist_len: 0,
        }
    }
}

impl RemoteAccessConfig {
    /// Construct an owner-opt-in local lab configuration (LAN-only, VNC enabled,
    /// lock-screen curtain still enforced).
    pub const fn open_lan_lab() -> Self {
        Self {
            mode: RemoteAccessMode::OpenLanLab,
            vnc_enabled: true,
            debug_diagnostics_enabled: true,
            allow_admin_vnc_when_locked: false,
            session_idle_timeout_ms: DEFAULT_SESSION_IDLE_TIMEOUT_MS,
            backoff: BackoffConfig {
                max_failed_attempts: DEFAULT_MAX_FAILED_ATTEMPTS,
                base_backoff_ms: DEFAULT_BASE_BACKOFF_MS,
                max_backoff_ms: DEFAULT_MAX_BACKOFF_MS,
            },
            allowlist: [None; MAX_ALLOWLIST_CIDRS],
            allowlist_len: 0,
        }
    }

    /// Validate all configuration invariants.
    pub const fn validate(&self) -> Result<(), RemoteAccessError> {
        if self.session_idle_timeout_ms == 0 {
            return Err(RemoteAccessError::InvalidSessionTimeout);
        }
        if self.allowlist_len > MAX_ALLOWLIST_CIDRS {
            return Err(RemoteAccessError::AllowlistFull);
        }
        self.backoff.validate()
    }

    /// Append an explicit IPv4 CIDR block to the allowlist (deduplicated).
    pub fn add_allowlist_cidr(&mut self, cidr: Ipv4Cidr) -> Result<(), RemoteAccessError> {
        for existing in self.allowlist.iter().take(self.allowlist_len).flatten() {
            if *existing == cidr {
                return Ok(());
            }
        }
        if self.allowlist_len >= MAX_ALLOWLIST_CIDRS {
            return Err(RemoteAccessError::AllowlistFull);
        }
        self.allowlist[self.allowlist_len] = Some(cidr);
        self.allowlist_len += 1;
        Ok(())
    }

    /// Remove an IPv4 CIDR block from the allowlist. Returns `true` if removed.
    pub fn remove_allowlist_cidr(&mut self, cidr: Ipv4Cidr) -> bool {
        let Some(idx) = self.allowlist[..self.allowlist_len]
            .iter()
            .position(|slot| *slot == Some(cidr))
        else {
            return false;
        };
        let last = self.allowlist_len - 1;
        self.allowlist[idx] = self.allowlist[last];
        self.allowlist[last] = None;
        self.allowlist_len = last;
        true
    }

    /// Number of configured allowlist CIDR entries.
    pub const fn allowlist_len(&self) -> usize {
        self.allowlist_len
    }

    /// Inspect an allowlist entry by index.
    pub const fn allowlist_entry(&self, index: usize) -> Option<Ipv4Cidr> {
        if index < self.allowlist_len {
            self.allowlist[index]
        } else {
            None
        }
    }

    /// True if `peer` matches any explicit allowlist CIDR.
    pub fn is_allowlisted(&self, peer: Ipv4Addr) -> bool {
        for cidr in self.allowlist.iter().take(self.allowlist_len).flatten() {
            if cidr.contains(peer) {
                return true;
            }
        }
        false
    }
}

/// Stored metadata for a scoped bearer token (hash-only, never plaintext).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScopedToken {
    /// Monotonic non-zero token identifier for audit logs and revocation.
    pub token_id: u32,
    /// SHA-256 digest of the bearer token (`[REDACTED]` in `Debug`).
    pub digest: TokenDigest,
    /// Granted least-privilege scopes.
    pub scopes: AccessScopeMask,
    /// Monotonic timestamp when this token was installed.
    pub created_at_ms: u64,
    /// Optional expiration deadline (inclusive: expired when `now_ms >= expires_at_ms`).
    pub expires_at_ms: Option<u64>,
}

/// Receipt returned after an atomic dual-token rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenRotationReceipt {
    /// Identifier of the newly active primary token.
    pub new_token_id: u32,
    /// Identifier of the previous token retained for the grace window, if any.
    pub previous_token_id: Option<u32>,
    /// Expiration timestamp of the previous token's grace window, if any.
    pub grace_expires_at_ms: Option<u64>,
    /// Cumulative number of primary token rotations.
    pub rotation_count: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TokenVerifyOutcome {
    Matched {
        token_id: u32,
        scopes: AccessScopeMask,
        via_grace_token: bool,
    },
    Expired,
    NoMatch,
}

/// Dual-token rotation and scoped token store (fixed-size inline, zero heap allocations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenRotationState {
    active: Option<ScopedToken>,
    previous: Option<ScopedToken>,
    secondary: [Option<ScopedToken>; MAX_SECONDARY_TOKENS],
    rotation_count: u64,
    next_token_id: u32,
}

impl Default for TokenRotationState {
    fn default() -> Self {
        Self::new()
    }
}

impl TokenRotationState {
    /// Create an empty token rotation store with no credentials installed.
    pub const fn new() -> Self {
        Self {
            active: None,
            previous: None,
            secondary: [None; MAX_SECONDARY_TOKENS],
            rotation_count: 0,
            next_token_id: 1,
        }
    }

    /// Currently active primary token metadata, if installed.
    pub const fn active(&self) -> Option<ScopedToken> {
        self.active
    }

    /// Previous rotated-out primary token metadata during grace window, if any.
    pub const fn previous(&self) -> Option<ScopedToken> {
        self.previous
    }

    /// Total number of primary token rotations performed.
    pub const fn rotation_count(&self) -> u64 {
        self.rotation_count
    }

    /// Number of currently installed secondary scoped tokens.
    pub fn secondary_count(&self) -> usize {
        self.secondary.iter().filter(|s| s.is_some()).count()
    }

    /// Atomically install or rotate the primary token with an optional grace window for the
    /// prior active token.
    pub fn rotate_token(
        &mut self,
        new_digest: TokenDigest,
        scopes: AccessScopeMask,
        grace_window_ms: u64,
        now_ms: u64,
    ) -> Result<TokenRotationReceipt, RemoteAccessError> {
        if scopes.is_empty() {
            return Err(RemoteAccessError::InvalidScopeBits);
        }
        if grace_window_ms > MAX_TOKEN_GRACE_WINDOW_MS {
            return Err(RemoteAccessError::GraceWindowTooLong);
        }
        if let Some(ref current) = self.active
            && current.digest.ct_eq(&new_digest)
        {
            return Err(RemoteAccessError::TokenReuseDenied);
        }
        if self.has_secondary_digest(&new_digest) {
            return Err(RemoteAccessError::DuplicateTokenDigest);
        }

        let (prev_id, grace_exp) = match self.active {
            Some(mut old) if grace_window_ms > 0 => {
                let exp = now_ms.saturating_add(grace_window_ms);
                old.expires_at_ms = Some(exp);
                let id = old.token_id;
                self.previous = Some(old);
                (Some(id), Some(exp))
            }
            _ => {
                self.previous = None;
                (None, None)
            }
        };

        let new_id = self.alloc_token_id();
        self.active = Some(ScopedToken {
            token_id: new_id,
            digest: new_digest,
            scopes,
            created_at_ms: now_ms,
            expires_at_ms: None,
        });
        self.rotation_count = self.rotation_count.saturating_add(1);

        Ok(TokenRotationReceipt {
            new_token_id: new_id,
            previous_token_id: prev_id,
            grace_expires_at_ms: grace_exp,
            rotation_count: self.rotation_count,
        })
    }

    /// Immediately retire the previous token before its grace window expires.
    pub fn revoke_previous(&mut self) -> bool {
        self.previous.take().is_some()
    }

    /// Install an additional least-privilege scoped token (e.g. `ReadOnlyTelemetry` or
    /// `VncViewOnly`) alongside the primary token.
    pub fn install_scoped_token(
        &mut self,
        digest: TokenDigest,
        scopes: AccessScopeMask,
        expires_at_ms: Option<u64>,
        now_ms: u64,
    ) -> Result<u32, RemoteAccessError> {
        if scopes.is_empty() {
            return Err(RemoteAccessError::InvalidScopeBits);
        }
        if self.has_any_digest(&digest) {
            return Err(RemoteAccessError::DuplicateTokenDigest);
        }
        let slot_idx = self
            .secondary
            .iter()
            .position(|slot| slot.is_none())
            .ok_or(RemoteAccessError::SecondaryTokenTableFull)?;
        let token_id = self.alloc_token_id();
        self.secondary[slot_idx] = Some(ScopedToken {
            token_id,
            digest,
            scopes,
            created_at_ms: now_ms,
            expires_at_ms,
        });
        Ok(token_id)
    }

    /// Revoke any primary, previous, or secondary token matching `token_id`.
    pub fn revoke_token_by_id(&mut self, token_id: u32) -> bool {
        if let Some(tok) = self.active
            && tok.token_id == token_id
        {
            self.active = None;
            return true;
        }
        if let Some(tok) = self.previous
            && tok.token_id == token_id
        {
            self.previous = None;
            return true;
        }
        for slot in &mut self.secondary {
            if let Some(tok) = *slot
                && tok.token_id == token_id
            {
                *slot = None;
                return true;
            }
        }
        false
    }

    /// True if `token_id` is still installed and unexpired at `now_ms`.
    pub fn is_token_live(&self, token_id: u32, now_ms: u64) -> bool {
        let check = |slot: Option<ScopedToken>| -> bool {
            if let Some(tok) = slot
                && tok.token_id == token_id
            {
                return !is_expired(tok.expires_at_ms, now_ms);
            }
            false
        };
        if check(self.active) || check(self.previous) {
            return true;
        }
        self.secondary.iter().copied().any(check)
    }

    fn alloc_token_id(&mut self) -> u32 {
        let id = self.next_token_id.max(1);
        self.next_token_id = id.wrapping_add(1).max(1);
        id
    }

    fn has_secondary_digest(&self, digest: &TokenDigest) -> bool {
        let mut found = false;
        for slot in self.secondary.iter().flatten() {
            found |= slot.digest.ct_eq(digest);
        }
        found
    }

    fn has_any_digest(&self, digest: &TokenDigest) -> bool {
        let mut found = false;
        if let Some(ref tok) = self.active {
            found |= tok.digest.ct_eq(digest);
        }
        if let Some(ref tok) = self.previous {
            found |= tok.digest.ct_eq(digest);
        }
        found | self.has_secondary_digest(digest)
    }

    fn verify(&self, presented: &TokenDigest, now_ms: u64) -> TokenVerifyOutcome {
        // Evaluate every installed token slot in constant-time digest order without
        // short-circuiting on digest mismatches.
        let mut outcome = TokenVerifyOutcome::NoMatch;

        if let Some(tok) = self.active
            && tok.digest.ct_eq(presented)
        {
            outcome = if is_expired(tok.expires_at_ms, now_ms) {
                TokenVerifyOutcome::Expired
            } else {
                TokenVerifyOutcome::Matched {
                    token_id: tok.token_id,
                    scopes: tok.scopes,
                    via_grace_token: false,
                }
            };
        }

        if let Some(tok) = self.previous
            && tok.digest.ct_eq(presented)
        {
            let prev_res = if is_expired(tok.expires_at_ms, now_ms) {
                TokenVerifyOutcome::Expired
            } else {
                TokenVerifyOutcome::Matched {
                    token_id: tok.token_id,
                    scopes: tok.scopes,
                    via_grace_token: true,
                }
            };
            if matches!(outcome, TokenVerifyOutcome::NoMatch) {
                outcome = prev_res;
            }
        }

        for tok in self.secondary.iter().flatten() {
            if tok.digest.ct_eq(presented) {
                let sec_res = if is_expired(tok.expires_at_ms, now_ms) {
                    TokenVerifyOutcome::Expired
                } else {
                    TokenVerifyOutcome::Matched {
                        token_id: tok.token_id,
                        scopes: tok.scopes,
                        via_grace_token: false,
                    }
                };
                if matches!(outcome, TokenVerifyOutcome::NoMatch) {
                    outcome = sec_res;
                }
            }
        }

        outcome
    }
}

const fn is_expired(expires_at_ms: Option<u64>, now_ms: u64) -> bool {
    match expires_at_ms {
        Some(deadline) => now_ms >= deadline,
        None => false,
    }
}

/// Per-peer exponential brute-force backoff record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerBackoffEntry {
    /// Tracked peer IPv4 address.
    pub peer: Ipv4Addr,
    /// Number of consecutive authentication failures.
    pub consecutive_failures: u32,
    /// Timestamp until which requests from `peer` are rejected (`0` when unlocked).
    pub locked_until_ms: u64,
    /// Last activity timestamp for LRU slot reuse.
    pub last_seen_ms: u64,
}

/// Fixed-size inline per-peer brute-force backoff tracker (zero heap allocations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerBackoffTracker {
    entries: [Option<PeerBackoffEntry>; MAX_TRACKED_PEERS],
}

impl Default for PeerBackoffTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl PeerBackoffTracker {
    /// Construct an empty per-peer backoff tracker.
    pub const fn new() -> Self {
        Self {
            entries: [None; MAX_TRACKED_PEERS],
        }
    }

    /// Return remaining lockout milliseconds if `peer` is currently in backoff at `now_ms`.
    pub fn remaining_lockout_ms(&self, peer: Ipv4Addr, now_ms: u64) -> Option<u64> {
        for entry in self.entries.iter().flatten() {
            if entry.peer == peer && entry.locked_until_ms > now_ms {
                return Some(entry.locked_until_ms - now_ms);
            }
        }
        None
    }

    /// Inspect backoff state for a peer, if tracked.
    pub fn peer_entry(&self, peer: Ipv4Addr) -> Option<PeerBackoffEntry> {
        for entry in self.entries.iter().flatten() {
            if entry.peer == peer {
                return Some(*entry);
            }
        }
        None
    }

    /// Count of peers currently locked out at `now_ms`.
    pub fn locked_peer_count(&self, now_ms: u64) -> usize {
        self.entries
            .iter()
            .flatten()
            .filter(|entry| entry.locked_until_ms > now_ms)
            .count()
    }

    /// Record an authentication failure for `peer`, applying exponential backoff once
    /// `consecutive_failures >= config.max_failed_attempts`.
    pub fn record_failure(
        &mut self,
        peer: Ipv4Addr,
        now_ms: u64,
        config: BackoffConfig,
    ) -> Option<u64> {
        let idx = self.find_or_allocate_slot(peer, now_ms);
        let entry = self.entries[idx].get_or_insert(PeerBackoffEntry {
            peer,
            consecutive_failures: 0,
            locked_until_ms: 0,
            last_seen_ms: now_ms,
        });
        entry.peer = peer;
        entry.last_seen_ms = now_ms;
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);

        let threshold = u32::from(config.max_failed_attempts.max(1));
        if entry.consecutive_failures >= threshold {
            let exponent = (entry.consecutive_failures - threshold).min(30);
            let factor = 1u64 << exponent;
            let backoff_ms = config
                .base_backoff_ms
                .saturating_mul(factor)
                .min(config.max_backoff_ms);
            entry.locked_until_ms = now_ms.saturating_add(backoff_ms);
            Some(backoff_ms)
        } else {
            None
        }
    }

    /// Clear consecutive failure counter and lockout for `peer` after valid auth.
    pub fn record_success(&mut self, peer: Ipv4Addr, now_ms: u64) {
        for entry in self.entries.iter_mut().flatten() {
            if entry.peer == peer {
                entry.consecutive_failures = 0;
                entry.locked_until_ms = 0;
                entry.last_seen_ms = now_ms;
                return;
            }
        }
    }

    fn find_or_allocate_slot(&self, peer: Ipv4Addr, now_ms: u64) -> usize {
        let mut empty_idx = None;
        let mut oldest_unlocked: Option<(usize, u64)> = None;
        let mut oldest_any: Option<(usize, u64)> = None;

        for (i, slot) in self.entries.iter().enumerate() {
            match slot {
                Some(entry) => {
                    if entry.peer == peer {
                        return i;
                    }
                    let is_unlocked = entry.locked_until_ms <= now_ms;
                    if is_unlocked && oldest_unlocked.is_none_or(|(_, ts)| entry.last_seen_ms < ts)
                    {
                        oldest_unlocked = Some((i, entry.last_seen_ms));
                    }
                    if oldest_any.is_none_or(|(_, ts)| entry.last_seen_ms < ts) {
                        oldest_any = Some((i, entry.last_seen_ms));
                    }
                }
                None => {
                    if empty_idx.is_none() {
                        empty_idx = Some(i);
                    }
                }
            }
        }

        if let Some(i) = empty_idx {
            return i;
        }
        if let Some((i, _)) = oldest_unlocked {
            return i;
        }
        oldest_any.map_or(0, |(i, _)| i)
    }
}

/// Monotonic non-zero remote session identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId(pub u64);

/// Active remote session lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteSession {
    /// Unique monotonic session identifier.
    pub id: SessionId,
    /// Peer IPv4 address bound to this session.
    pub peer: Ipv4Addr,
    /// Remote service served by this session.
    pub service: RemoteServiceKind,
    /// Scope granted when this session opened.
    pub granted_scope: AccessScope,
    /// Backing token identifier (`None` only in unauthenticated `OpenLanLab`).
    pub token_id: Option<u32>,
    /// Monotonic timestamp when the session was opened.
    pub created_at_ms: u64,
    /// Monotonic timestamp of the most recent keepalive/activity.
    pub last_activity_ms: u64,
}

/// Outcome recorded for each audit ring event (never includes raw secrets).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditOutcome {
    /// Request allowed.
    Allowed {
        /// Matched token ID, if any.
        token_id: Option<u32>,
        /// True when authenticated using the grace-window previous token.
        via_grace_token: bool,
    },
    /// Request denied fail-closed.
    Denied(AuthDenyReason),
}

/// Single entry inside the fixed-size tamper-evident audit ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuditEntry {
    /// Monotonic audit sequence number (`1`-based).
    pub seq: u64,
    /// Timestamp when the event occurred.
    pub timestamp_ms: u64,
    /// Peer IPv4 address.
    pub peer: Ipv4Addr,
    /// Target remote service.
    pub service: RemoteServiceKind,
    /// Requested scope.
    pub required_scope: AccessScope,
    /// Authorization outcome.
    pub outcome: AuditOutcome,
    /// Running SHA-256 chain digest committing to all prior events through `seq`.
    pub chain_digest: [u8; 32],
}

/// Fixed-size inline hash-chained audit ring (zero heap allocations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteAuditRing {
    entries: [Option<AuditEntry>; MAX_AUDIT_ENTRIES],
    write_idx: usize,
    len: usize,
    total_events: u64,
    chain_digest: [u8; 32],
}

impl Default for RemoteAuditRing {
    fn default() -> Self {
        Self::new()
    }
}

impl RemoteAuditRing {
    /// Create an empty hash-chained audit ring.
    pub const fn new() -> Self {
        Self {
            entries: [None; MAX_AUDIT_ENTRIES],
            write_idx: 0,
            len: 0,
            total_events: 0,
            chain_digest: [0u8; 32],
        }
    }

    /// Total audit events recorded since initialization.
    pub const fn total_events(&self) -> u64 {
        self.total_events
    }

    /// Number of retained entries in the ring (`<= MAX_AUDIT_ENTRIES`).
    pub const fn len(&self) -> usize {
        self.len
    }

    /// True if no audit events have been recorded.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Current running SHA-256 audit chain head digest.
    pub const fn chain_digest(&self) -> [u8; 32] {
        self.chain_digest
    }

    /// Most recently recorded audit entry, if any.
    pub fn latest(&self) -> Option<AuditEntry> {
        if self.len == 0 {
            return None;
        }
        let idx = if self.write_idx == 0 {
            MAX_AUDIT_ENTRIES - 1
        } else {
            self.write_idx - 1
        };
        self.entries[idx]
    }

    /// Verify that every retained entry in chronological order matches its SHA-256 chain link
    /// (starting from the all-zero genesis when `total_events <= MAX_AUDIT_ENTRIES`).
    pub fn verify_chain(&self) -> bool {
        if self.len == 0 {
            return self.chain_digest == [0u8; 32];
        }
        let start = if self.len < MAX_AUDIT_ENTRIES {
            0
        } else {
            self.write_idx
        };
        let mut prev_digest: Option<[u8; 32]> = if self.total_events <= MAX_AUDIT_ENTRIES as u64 {
            Some([0u8; 32])
        } else {
            None
        };
        let mut last_digest = [0u8; 32];

        for offset in 0..self.len {
            let idx = (start + offset) % MAX_AUDIT_ENTRIES;
            let Some(entry) = self.entries[idx] else {
                return false;
            };
            if let Some(prev) = prev_digest {
                let expected = compute_audit_chain_digest(
                    &prev,
                    entry.seq,
                    entry.timestamp_ms,
                    entry.peer,
                    entry.service,
                    entry.required_scope,
                    entry.outcome,
                );
                if expected != entry.chain_digest {
                    return false;
                }
            }
            prev_digest = Some(entry.chain_digest);
            last_digest = entry.chain_digest;
        }

        last_digest == self.chain_digest
    }

    fn record(
        &mut self,
        timestamp_ms: u64,
        peer: Ipv4Addr,
        service: RemoteServiceKind,
        required_scope: AccessScope,
        outcome: AuditOutcome,
    ) {
        let seq = self.total_events.saturating_add(1);
        let next_digest = compute_audit_chain_digest(
            &self.chain_digest,
            seq,
            timestamp_ms,
            peer,
            service,
            required_scope,
            outcome,
        );
        self.entries[self.write_idx] = Some(AuditEntry {
            seq,
            timestamp_ms,
            peer,
            service,
            required_scope,
            outcome,
            chain_digest: next_digest,
        });
        self.write_idx = (self.write_idx + 1) % MAX_AUDIT_ENTRIES;
        if self.len < MAX_AUDIT_ENTRIES {
            self.len += 1;
        }
        self.total_events = seq;
        self.chain_digest = next_digest;
    }
}

fn compute_audit_chain_digest(
    prev: &[u8; 32],
    seq: u64,
    timestamp_ms: u64,
    peer: Ipv4Addr,
    service: RemoteServiceKind,
    required_scope: AccessScope,
    outcome: AuditOutcome,
) -> [u8; 32] {
    let mut payload = [0u8; 64];
    payload[0..32].copy_from_slice(prev);
    payload[32..40].copy_from_slice(&seq.to_le_bytes());
    payload[40..48].copy_from_slice(&timestamp_ms.to_le_bytes());
    payload[48..52].copy_from_slice(&peer.octets());
    payload[52] = service as u8;
    payload[53] = required_scope as u8;
    let (outcome_tag, aux) = match outcome {
        AuditOutcome::Allowed {
            token_id,
            via_grace_token,
        } => {
            let tag = if via_grace_token { 2u8 } else { 1u8 };
            (tag, token_id.unwrap_or(0) as u64)
        }
        AuditOutcome::Denied(reason) => (deny_reason_code(reason), 0u64),
    };
    payload[54] = outcome_tag;
    payload[56..64].copy_from_slice(&aux.to_le_bytes());

    let mut hasher = Sha256::new();
    hasher.update(payload);
    let out = hasher.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&out);
    digest
}

const fn deny_reason_code(reason: AuthDenyReason) -> u8 {
    match reason {
        AuthDenyReason::PeerBackoffActive { .. } => 10,
        AuthDenyReason::ServiceDisabled => 11,
        AuthDenyReason::SubnetDenied => 12,
        AuthDenyReason::TokenRequired => 13,
        AuthDenyReason::InvalidToken => 14,
        AuthDenyReason::TokenExpired => 15,
        AuthDenyReason::InsufficientScope => 16,
        AuthDenyReason::DesktopLocked => 17,
        AuthDenyReason::SessionLimitReached => 18,
    }
}

/// Summary counters exposed by `RemoteAccessPolicyEngine::stats()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RemoteAccessStats {
    /// Total requests allowed.
    pub allowed_requests: u64,
    /// Total requests denied.
    pub denied_requests: u64,
    /// Requests denied specifically due to active per-peer brute-force backoff.
    pub backoff_denials: u64,
    /// Requests denied specifically by the desktop lock-screen privacy curtain.
    pub lock_screen_denials: u64,
    /// Requests denied due to insufficient scope.
    pub scope_denials: u64,
    /// Requests denied due to subnet / allowlist policy.
    pub subnet_denials: u64,
    /// Currently active remote session leases.
    pub active_sessions: usize,
    /// Sessions automatically revoked on lock screen or token revocation.
    pub sessions_revoked: u64,
}

/// Zero-allocation hot-path remote access policy arbiter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteAccessPolicyEngine {
    config: RemoteAccessConfig,
    tokens: TokenRotationState,
    backoff: PeerBackoffTracker,
    sessions: [Option<RemoteSession>; MAX_ACTIVE_SESSIONS],
    next_session_id: u64,
    lock_screen_active: bool,
    audit: RemoteAuditRing,
    stats: RemoteAccessStats,
}

impl Default for RemoteAccessPolicyEngine {
    fn default() -> Self {
        Self::new(RemoteAccessConfig::default())
            .expect("default RemoteAccessConfig satisfies all invariants")
    }
}

impl RemoteAccessPolicyEngine {
    /// Construct a new remote-access policy engine with validated configuration.
    pub const fn new(config: RemoteAccessConfig) -> Result<Self, RemoteAccessError> {
        if let Err(err) = config.validate() {
            return Err(err);
        }
        Ok(Self {
            config,
            tokens: TokenRotationState::new(),
            backoff: PeerBackoffTracker::new(),
            sessions: [None; MAX_ACTIVE_SESSIONS],
            next_session_id: 1,
            lock_screen_active: false,
            audit: RemoteAuditRing::new(),
            stats: RemoteAccessStats {
                allowed_requests: 0,
                denied_requests: 0,
                backoff_denials: 0,
                lock_screen_denials: 0,
                scope_denials: 0,
                subnet_denials: 0,
                active_sessions: 0,
                sessions_revoked: 0,
            },
        })
    }

    /// Restore an engine from a validated persistent `PolicySnapshot`.
    pub fn from_snapshot(snapshot: PolicySnapshot) -> Result<Self, RemoteAccessError> {
        let mut engine = Self::new(snapshot.config)?;
        engine.tokens = snapshot.tokens;
        Ok(engine)
    }

    /// Capture a persistence snapshot (`CRNRMT01`) containing config and SHA-256 token metadata
    /// (zero plaintext tokens).
    pub const fn snapshot(&self) -> PolicySnapshot {
        PolicySnapshot {
            config: self.config,
            tokens: self.tokens,
        }
    }

    /// Borrow the active configuration.
    pub const fn config(&self) -> &RemoteAccessConfig {
        &self.config
    }

    /// Borrow the token rotation table.
    pub const fn tokens(&self) -> &TokenRotationState {
        &self.tokens
    }

    /// Borrow the per-peer brute-force backoff tracker.
    pub const fn backoff(&self) -> &PeerBackoffTracker {
        &self.backoff
    }

    /// Borrow the tamper-evident inline audit ring.
    pub const fn audit(&self) -> &RemoteAuditRing {
        &self.audit
    }

    /// Snapshot current operational counters.
    pub const fn stats(&self) -> RemoteAccessStats {
        self.stats
    }

    /// True if the desktop lock screen is currently active.
    pub const fn is_lock_screen_active(&self) -> bool {
        self.lock_screen_active
    }

    /// Switch remote access mode (`OpenLanLab`, `TokenRequiredLan`, `StrictAllowlistAndToken`).
    pub fn set_mode(&mut self, mode: RemoteAccessMode) {
        self.config.mode = mode;
    }

    /// Toggle owner VNC/KVM enable state; disabling VNC immediately revokes active VNC/KVM
    /// sessions.
    pub fn set_vnc_enabled(&mut self, enabled: bool) {
        self.config.vnc_enabled = enabled;
        if !enabled {
            self.revoke_sessions_for_service(RemoteServiceKind::VncDisplay);
            self.revoke_sessions_for_service(RemoteServiceKind::KvmStream);
        }
    }

    /// Toggle whether `FullOwnerAdmin` may access VNC/KVM while the desktop is locked.
    pub fn set_allow_admin_vnc_when_locked(&mut self, allow: bool) {
        self.config.allow_admin_vnc_when_locked = allow;
    }

    /// Add an explicit IPv4 CIDR block to the allowlist.
    pub fn add_allowlist_cidr(&mut self, cidr: Ipv4Cidr) -> Result<(), RemoteAccessError> {
        self.config.add_allowlist_cidr(cidr)
    }

    /// Remove an explicit IPv4 CIDR block from the allowlist.
    pub fn remove_allowlist_cidr(&mut self, cidr: Ipv4Cidr) -> bool {
        self.config.remove_allowlist_cidr(cidr)
    }

    /// Update the desktop lock-screen state. Locking immediately revokes active unauthenticated
    /// sessions and VNC/KVM sessions (honoring `allow_admin_vnc_when_locked`).
    pub fn set_lock_screen_active(&mut self, locked: bool) -> usize {
        self.lock_screen_active = locked;
        if !locked || self.stats.active_sessions == 0 {
            return 0;
        }
        let mut revoked = 0usize;
        for slot in &mut self.sessions {
            let Some(session) = *slot else {
                continue;
            };
            let is_visual = matches!(
                session.service,
                RemoteServiceKind::VncDisplay | RemoteServiceKind::KvmStream
            ) || matches!(
                session.granted_scope,
                AccessScope::VncViewOnly | AccessScope::VncInputControl
            );
            let unauthenticated = session.token_id.is_none();
            let admin_visual_ok = self.config.allow_admin_vnc_when_locked
                && session.granted_scope == AccessScope::FullOwnerAdmin;
            let non_admin_control = !matches!(
                session.granted_scope,
                AccessScope::FullOwnerAdmin | AccessScope::ReadOnlyTelemetry
            );
            if unauthenticated || (is_visual && !admin_visual_ok) || non_admin_control {
                *slot = None;
                revoked += 1;
            }
        }
        self.stats.active_sessions = self.stats.active_sessions.saturating_sub(revoked);
        self.stats.sessions_revoked = self.stats.sessions_revoked.saturating_add(revoked as u64);
        revoked
    }

    /// Atomically install or rotate the primary token with an optional grace window.
    pub fn rotate_token(
        &mut self,
        new_digest: TokenDigest,
        scopes: AccessScopeMask,
        grace_window_ms: u64,
        now_ms: u64,
    ) -> Result<TokenRotationReceipt, RemoteAccessError> {
        self.tokens
            .rotate_token(new_digest, scopes, grace_window_ms, now_ms)
    }

    /// Immediately revoke the previous grace-window token and terminate any sessions bound to it.
    pub fn revoke_previous_token(&mut self) -> bool {
        let prev_id = self.tokens.previous().map(|t| t.token_id);
        let removed = self.tokens.revoke_previous();
        if let Some(id) = prev_id {
            self.revoke_sessions_for_token(id);
        }
        removed
    }

    /// Install an additional least-privilege scoped token.
    pub fn install_scoped_token(
        &mut self,
        digest: TokenDigest,
        scopes: AccessScopeMask,
        expires_at_ms: Option<u64>,
        now_ms: u64,
    ) -> Result<u32, RemoteAccessError> {
        self.tokens
            .install_scoped_token(digest, scopes, expires_at_ms, now_ms)
    }

    /// Revoke any token by ID and drop all active sessions authenticated with it.
    pub fn revoke_token_by_id(&mut self, token_id: u32) -> bool {
        let removed = self.tokens.revoke_token_by_id(token_id);
        if removed {
            self.revoke_sessions_for_token(token_id);
        }
        removed
    }

    /// Evaluate an incoming remote-access request on the hot path with **zero heap allocations**.
    pub fn authorize_request(&mut self, req: &AccessRequest, now_ms: u64) -> AuthDecision {
        // 1. Per-peer exponential brute-force backoff check.
        if let Some(retry_after_ms) = self.backoff.remaining_lockout_ms(req.peer, now_ms) {
            return self.record_deny(
                req,
                now_ms,
                AuthDenyReason::PeerBackoffActive { retry_after_ms },
            );
        }

        // 2. Owner service enable toggle check.
        match req.service {
            RemoteServiceKind::VncDisplay | RemoteServiceKind::KvmStream
                if !self.config.vnc_enabled =>
            {
                return self.record_deny(req, now_ms, AuthDenyReason::ServiceDisabled);
            }
            RemoteServiceKind::DebugDiagnostics if !self.config.debug_diagnostics_enabled => {
                return self.record_deny(req, now_ms, AuthDenyReason::ServiceDisabled);
            }
            _ => {}
        }

        // 3. Subnet / allowlist check.
        let in_allowlist = self.config.is_allowlisted(req.peer);
        let is_lan = req.peer.is_lan_or_private();
        let subnet_ok = match self.config.mode {
            RemoteAccessMode::OpenLanLab | RemoteAccessMode::TokenRequiredLan => {
                is_lan || in_allowlist
            }
            RemoteAccessMode::StrictAllowlistAndToken => in_allowlist,
        };
        if !subnet_ok {
            return self.record_deny(req, now_ms, AuthDenyReason::SubnetDenied);
        }

        // 4. Token verification (constant-time digest match).
        let (token_id, granted_scopes, via_grace_token) = match req.token_digest {
            Some(ref digest) => match self.tokens.verify(digest, now_ms) {
                TokenVerifyOutcome::Matched {
                    token_id,
                    scopes,
                    via_grace_token,
                } => (Some(token_id), Some(scopes), via_grace_token),
                TokenVerifyOutcome::Expired => {
                    self.backoff
                        .record_failure(req.peer, now_ms, self.config.backoff);
                    return self.record_deny(req, now_ms, AuthDenyReason::TokenExpired);
                }
                TokenVerifyOutcome::NoMatch => {
                    self.backoff
                        .record_failure(req.peer, now_ms, self.config.backoff);
                    return self.record_deny(req, now_ms, AuthDenyReason::InvalidToken);
                }
            },
            None => match self.config.mode {
                RemoteAccessMode::OpenLanLab => {
                    if self.lock_screen_active {
                        return self.record_deny(req, now_ms, AuthDenyReason::DesktopLocked);
                    }
                    (None, None, false)
                }
                RemoteAccessMode::TokenRequiredLan | RemoteAccessMode::StrictAllowlistAndToken => {
                    self.backoff
                        .record_failure(req.peer, now_ms, self.config.backoff);
                    return self.record_deny(req, now_ms, AuthDenyReason::TokenRequired);
                }
            },
        };

        // 5. Least-privilege scope check (when token-authenticated).
        if let Some(scopes) = granted_scopes {
            if !scopes.permits(req.required_scope) {
                return self.record_deny(req, now_ms, AuthDenyReason::InsufficientScope);
            }

            // 6. Lock-screen privacy curtain for authenticated requests.
            if self.lock_screen_active {
                let is_admin = scopes.contains_exact(AccessScope::FullOwnerAdmin);
                let is_visual_or_input = matches!(
                    req.service,
                    RemoteServiceKind::VncDisplay | RemoteServiceKind::KvmStream
                ) || matches!(
                    req.required_scope,
                    AccessScope::VncViewOnly | AccessScope::VncInputControl
                );
                if is_visual_or_input {
                    if !(is_admin && self.config.allow_admin_vnc_when_locked) {
                        return self.record_deny(req, now_ms, AuthDenyReason::DesktopLocked);
                    }
                } else if !is_admin && req.required_scope != AccessScope::ReadOnlyTelemetry {
                    return self.record_deny(req, now_ms, AuthDenyReason::DesktopLocked);
                }
            }
        }

        // 7. Authorized!
        self.backoff.record_success(req.peer, now_ms);
        self.stats.allowed_requests = self.stats.allowed_requests.saturating_add(1);
        self.audit.record(
            now_ms,
            req.peer,
            req.service,
            req.required_scope,
            AuditOutcome::Allowed {
                token_id,
                via_grace_token,
            },
        );
        AuthDecision::Allow(AuthGrant {
            peer: req.peer,
            service: req.service,
            granted_scope: req.required_scope,
            token_id,
            via_grace_token,
        })
    }

    /// Authorize `req` and open a tracked session lease with idle timeout enforcement.
    pub fn open_session(
        &mut self,
        req: &AccessRequest,
        now_ms: u64,
    ) -> Result<SessionId, AuthDenyReason> {
        self.expire_idle_sessions(now_ms);
        let grant = match self.authorize_request(req, now_ms) {
            AuthDecision::Allow(grant) => grant,
            AuthDecision::Deny(reason) => return Err(reason),
        };
        let slot_idx = self
            .sessions
            .iter()
            .position(|slot| slot.is_none())
            .ok_or(AuthDenyReason::SessionLimitReached)?;
        let id = SessionId(self.next_session_id.max(1));
        self.next_session_id = id.0.wrapping_add(1).max(1);
        self.sessions[slot_idx] = Some(RemoteSession {
            id,
            peer: grant.peer,
            service: grant.service,
            granted_scope: grant.granted_scope,
            token_id: grant.token_id,
            created_at_ms: now_ms,
            last_activity_ms: now_ms,
        });
        self.stats.active_sessions += 1;
        Ok(id)
    }

    /// Keep an active session alive; fails closed if idle-expired or its backing token expired.
    pub fn touch_session(
        &mut self,
        session_id: SessionId,
        now_ms: u64,
    ) -> Result<RemoteSession, RemoteAccessError> {
        self.expire_idle_sessions(now_ms);
        for slot in &mut self.sessions {
            let Some(mut session) = *slot else {
                continue;
            };
            if session.id != session_id {
                continue;
            }
            if let Some(tid) = session.token_id
                && !self.tokens.is_token_live(tid, now_ms)
            {
                *slot = None;
                self.stats.active_sessions = self.stats.active_sessions.saturating_sub(1);
                self.stats.sessions_revoked = self.stats.sessions_revoked.saturating_add(1);
                return Err(RemoteAccessError::SessionInvalidOrExpired);
            }
            session.last_activity_ms = now_ms;
            *slot = Some(session);
            return Ok(session);
        }
        Err(RemoteAccessError::SessionInvalidOrExpired)
    }

    /// Explicitly revoke an active session by ID.
    pub fn revoke_session(&mut self, session_id: SessionId) -> bool {
        for slot in &mut self.sessions {
            if let Some(session) = *slot
                && session.id == session_id
            {
                *slot = None;
                self.stats.active_sessions = self.stats.active_sessions.saturating_sub(1);
                self.stats.sessions_revoked = self.stats.sessions_revoked.saturating_add(1);
                return true;
            }
        }
        false
    }

    /// Expire and reclaim all sessions whose idle time reached `session_idle_timeout_ms`.
    #[inline]
    pub fn expire_idle_sessions(&mut self, now_ms: u64) -> usize {
        if self.stats.active_sessions == 0 {
            return 0;
        }
        let timeout = self.config.session_idle_timeout_ms;
        let mut expired = 0usize;
        for slot in &mut self.sessions {
            let Some(session) = *slot else {
                continue;
            };
            let idle_expired = now_ms.saturating_sub(session.last_activity_ms) >= timeout;
            let dead = idle_expired
                || session
                    .token_id
                    .is_some_and(|tid| !self.tokens.is_token_live(tid, now_ms));
            if dead {
                *slot = None;
                expired += 1;
            }
        }
        self.stats.active_sessions = self.stats.active_sessions.saturating_sub(expired);
        self.stats.sessions_revoked = self.stats.sessions_revoked.saturating_add(expired as u64);
        expired
    }

    fn revoke_sessions_for_service(&mut self, service: RemoteServiceKind) -> usize {
        if self.stats.active_sessions == 0 {
            return 0;
        }
        let mut revoked = 0usize;
        for slot in &mut self.sessions {
            if let Some(session) = *slot
                && session.service == service
            {
                *slot = None;
                revoked += 1;
            }
        }
        self.stats.active_sessions = self.stats.active_sessions.saturating_sub(revoked);
        self.stats.sessions_revoked = self.stats.sessions_revoked.saturating_add(revoked as u64);
        revoked
    }

    fn revoke_sessions_for_token(&mut self, token_id: u32) -> usize {
        if self.stats.active_sessions == 0 {
            return 0;
        }
        let mut revoked = 0usize;
        for slot in &mut self.sessions {
            if let Some(session) = *slot
                && session.token_id == Some(token_id)
            {
                *slot = None;
                revoked += 1;
            }
        }
        self.stats.active_sessions = self.stats.active_sessions.saturating_sub(revoked);
        self.stats.sessions_revoked = self.stats.sessions_revoked.saturating_add(revoked as u64);
        revoked
    }

    fn record_deny(
        &mut self,
        req: &AccessRequest,
        now_ms: u64,
        reason: AuthDenyReason,
    ) -> AuthDecision {
        self.stats.denied_requests = self.stats.denied_requests.saturating_add(1);
        match reason {
            AuthDenyReason::PeerBackoffActive { .. } => {
                self.stats.backoff_denials = self.stats.backoff_denials.saturating_add(1);
            }
            AuthDenyReason::DesktopLocked => {
                self.stats.lock_screen_denials = self.stats.lock_screen_denials.saturating_add(1);
            }
            AuthDenyReason::InsufficientScope => {
                self.stats.scope_denials = self.stats.scope_denials.saturating_add(1);
            }
            AuthDenyReason::SubnetDenied => {
                self.stats.subnet_denials = self.stats.subnet_denials.saturating_add(1);
            }
            _ => {}
        }
        self.audit.record(
            now_ms,
            req.peer,
            req.service,
            req.required_scope,
            AuditOutcome::Denied(reason),
        );
        AuthDecision::Deny(reason)
    }
}

/// Persistent snapshot of remote-access policy and SHA-256 token metadata (`CRNRMT01`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PolicySnapshot {
    /// Owner remote-access configuration and allowlist.
    pub config: RemoteAccessConfig,
    /// Hashed token rotation state (never plaintext secrets).
    pub tokens: TokenRotationState,
}

const ENCODED_TOKEN_BODY_BYTES: usize = 4 + 32 + 1 + 8 + 1 + 8;
const MAX_ENCODED_REMOTE_POLICY_BYTES: usize = 8
    + 2
    + 1
    + 1
    + 8
    + 1
    + 8
    + 8
    + 1
    + MAX_ALLOWLIST_CIDRS * 5
    + 8
    + 4
    + 2 * (1 + ENCODED_TOKEN_BODY_BYTES)
    + 1
    + MAX_SECONDARY_TOKENS * ENCODED_TOKEN_BODY_BYTES
    + 4;

impl PolicySnapshot {
    /// Compute the IEEE CRC-32 checksum of the encoded `CRNRMT01` snapshot with **zero heap
    /// allocations** using a fixed stack buffer.
    #[inline]
    pub fn crc32(&self) -> Result<u32, RemotePolicyCodecError> {
        let mut stack_buf = [0u8; MAX_ENCODED_REMOTE_POLICY_BYTES];
        let total = write_policy_bytes(self, &mut stack_buf)?;
        let body_len = total.saturating_sub(4);
        Ok(u32::from_le_bytes([
            stack_buf[body_len],
            stack_buf[body_len + 1],
            stack_buf[body_len + 2],
            stack_buf[body_len + 3],
        ]))
    }
}

/// Binary codec errors for `CRNRMT01` persistent snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemotePolicyCodecError {
    /// Input buffer was too short to hold the header, fields, or CRC-32 trailer.
    Truncated,
    /// Magic header did not match `CRNRMT01`.
    InvalidMagic,
    /// Unsupported binary format version.
    UnsupportedVersion,
    /// Trailing unconsumed bytes remained before the CRC-32 trailer.
    TrailingBytes,
    /// IEEE CRC-32 checksum verification failed.
    ChecksumMismatch,
    /// Enum or boolean byte was outside its valid range.
    InvalidEnumValue,
    /// Reserved flag bits were set.
    InvalidFlags,
    /// Policy invariants failed validation on encode or decode.
    InvalidPolicyState,
}

/// Returns the exact encoded `CRNRMT01` byte length for `snapshot` with zero allocations.
#[inline]
pub fn encoded_policy_len(snapshot: &PolicySnapshot) -> usize {
    let allow_len = snapshot.config.allowlist_len();
    let token_bytes = |t: Option<ScopedToken>| -> usize {
        if t.is_some() {
            1 + ENCODED_TOKEN_BODY_BYTES
        } else {
            1
        }
    };
    let sec_count = snapshot.tokens.secondary_count();
    8 + 2
        + 1
        + 1
        + 8
        + 1
        + 8
        + 8
        + 1
        + allow_len * 5
        + 8
        + 4
        + token_bytes(snapshot.tokens.active)
        + token_bytes(snapshot.tokens.previous)
        + 1
        + sec_count * ENCODED_TOKEN_BODY_BYTES
        + 4
}

fn put_slice(buf: &mut [u8], pos: &mut usize, slice: &[u8]) {
    buf[*pos..*pos + slice.len()].copy_from_slice(slice);
    *pos += slice.len();
}

fn write_token_into(
    buf: &mut [u8],
    pos: &mut usize,
    tok: ScopedToken,
) -> Result<(), RemotePolicyCodecError> {
    if tok.token_id == 0 || tok.scopes.is_empty() {
        return Err(RemotePolicyCodecError::InvalidPolicyState);
    }
    put_slice(buf, pos, &tok.token_id.to_le_bytes());
    put_slice(buf, pos, tok.digest.as_bytes());
    put_slice(buf, pos, &[tok.scopes.bits()]);
    put_slice(buf, pos, &tok.created_at_ms.to_le_bytes());
    match tok.expires_at_ms {
        Some(exp) => {
            put_slice(buf, pos, &[1]);
            put_slice(buf, pos, &exp.to_le_bytes());
        }
        None => {
            put_slice(buf, pos, &[0]);
            put_slice(buf, pos, &0u64.to_le_bytes());
        }
    }
    Ok(())
}

fn write_policy_bytes(
    snapshot: &PolicySnapshot,
    buf: &mut [u8],
) -> Result<usize, RemotePolicyCodecError> {
    if snapshot.config.validate().is_err() {
        return Err(RemotePolicyCodecError::InvalidPolicyState);
    }
    let allow_len = snapshot.config.allowlist_len();
    if allow_len > MAX_ALLOWLIST_CIDRS {
        return Err(RemotePolicyCodecError::InvalidPolicyState);
    }
    let need = encoded_policy_len(snapshot);
    if buf.len() < need {
        return Err(RemotePolicyCodecError::InvalidPolicyState);
    }

    let mut pos = 0usize;
    put_slice(buf, &mut pos, &REMOTE_ACCESS_POLICY_MAGIC);
    put_slice(buf, &mut pos, &REMOTE_ACCESS_POLICY_VERSION.to_le_bytes());
    put_slice(buf, &mut pos, &[snapshot.config.mode as u8]);

    let flags = u8::from(snapshot.config.vnc_enabled)
        | (u8::from(snapshot.config.debug_diagnostics_enabled) << 1)
        | (u8::from(snapshot.config.allow_admin_vnc_when_locked) << 2);
    put_slice(buf, &mut pos, &[flags]);

    put_slice(
        buf,
        &mut pos,
        &snapshot.config.session_idle_timeout_ms.to_le_bytes(),
    );
    put_slice(
        buf,
        &mut pos,
        &[snapshot.config.backoff.max_failed_attempts],
    );
    put_slice(
        buf,
        &mut pos,
        &snapshot.config.backoff.base_backoff_ms.to_le_bytes(),
    );
    put_slice(
        buf,
        &mut pos,
        &snapshot.config.backoff.max_backoff_ms.to_le_bytes(),
    );
    put_slice(buf, &mut pos, &[allow_len as u8]);

    for i in 0..allow_len {
        let Some(cidr) = snapshot.config.allowlist_entry(i) else {
            return Err(RemotePolicyCodecError::InvalidPolicyState);
        };
        put_slice(buf, &mut pos, &cidr.network().octets());
        put_slice(buf, &mut pos, &[cidr.prefix_len()]);
    }

    put_slice(buf, &mut pos, &snapshot.tokens.rotation_count.to_le_bytes());
    put_slice(buf, &mut pos, &snapshot.tokens.next_token_id.to_le_bytes());

    for opt_tok in [snapshot.tokens.active, snapshot.tokens.previous] {
        match opt_tok {
            Some(tok) => {
                put_slice(buf, &mut pos, &[1]);
                write_token_into(buf, &mut pos, tok)?;
            }
            None => put_slice(buf, &mut pos, &[0]),
        }
    }

    let sec_count = snapshot.tokens.secondary_count();
    put_slice(buf, &mut pos, &[sec_count as u8]);
    for tok in snapshot.tokens.secondary.iter().flatten() {
        write_token_into(buf, &mut pos, *tok)?;
    }

    let crc = crc32_ieee(&buf[..pos]);
    put_slice(buf, &mut pos, &crc.to_le_bytes());
    Ok(pos)
}

/// Encode `PolicySnapshot` into caller buffer `out` with exact reservation and **zero heap
/// allocations** once `out` has capacity (`<= 640` bytes).
#[inline]
pub fn encode_policy_into(
    snapshot: &PolicySnapshot,
    out: &mut Vec<u8>,
) -> Result<(), RemotePolicyCodecError> {
    let exact = encoded_policy_len(snapshot);
    out.clear();
    out.reserve(exact);
    let mut stack_buf = [0u8; MAX_ENCODED_REMOTE_POLICY_BYTES];
    let total = write_policy_bytes(snapshot, &mut stack_buf)?;
    out.extend_from_slice(&stack_buf[..total]);
    Ok(())
}

/// Encode a `PolicySnapshot` into the deterministic CRC32-authenticated `CRNRMT01` format.
pub fn encode_policy(snapshot: &PolicySnapshot) -> Result<Vec<u8>, RemotePolicyCodecError> {
    let mut out = Vec::with_capacity(encoded_policy_len(snapshot));
    encode_policy_into(snapshot, &mut out)?;
    Ok(out)
}

/// Decode and strictly verify a `CRNRMT01` binary snapshot.
pub fn decode_policy(bytes: &[u8]) -> Result<PolicySnapshot, RemotePolicyCodecError> {
    if bytes.len() < 8 + 2 + 4 {
        return Err(RemotePolicyCodecError::Truncated);
    }
    if bytes[..8] != REMOTE_ACCESS_POLICY_MAGIC {
        return Err(RemotePolicyCodecError::InvalidMagic);
    }
    let body_len = bytes.len() - 4;
    let stored_crc = u32::from_le_bytes([
        bytes[body_len],
        bytes[body_len + 1],
        bytes[body_len + 2],
        bytes[body_len + 3],
    ]);
    if crc32_ieee(&bytes[..body_len]) != stored_crc {
        return Err(RemotePolicyCodecError::ChecksumMismatch);
    }

    let mut reader = SliceReader::new(&bytes[8..body_len]);
    let version = reader.read_u16()?;
    if version != REMOTE_ACCESS_POLICY_VERSION {
        return Err(RemotePolicyCodecError::UnsupportedVersion);
    }

    let mode = RemoteAccessMode::from_u8(reader.read_u8()?)?;
    let flags = reader.read_u8()?;
    if (flags & !0x07) != 0 {
        return Err(RemotePolicyCodecError::InvalidFlags);
    }
    let vnc_enabled = (flags & (1 << 0)) != 0;
    let debug_diagnostics_enabled = (flags & (1 << 1)) != 0;
    let allow_admin_vnc_when_locked = (flags & (1 << 2)) != 0;

    let session_idle_timeout_ms = reader.read_u64()?;
    let max_failed_attempts = reader.read_u8()?;
    let base_backoff_ms = reader.read_u64()?;
    let max_backoff_ms = reader.read_u64()?;

    let mut config = RemoteAccessConfig {
        mode,
        vnc_enabled,
        debug_diagnostics_enabled,
        allow_admin_vnc_when_locked,
        session_idle_timeout_ms,
        backoff: BackoffConfig {
            max_failed_attempts,
            base_backoff_ms,
            max_backoff_ms,
        },
        allowlist: [None; MAX_ALLOWLIST_CIDRS],
        allowlist_len: 0,
    };
    if config.validate().is_err() {
        return Err(RemotePolicyCodecError::InvalidPolicyState);
    }

    let allow_count = usize::from(reader.read_u8()?);
    if allow_count > MAX_ALLOWLIST_CIDRS {
        return Err(RemotePolicyCodecError::InvalidPolicyState);
    }
    for _ in 0..allow_count {
        let ip = Ipv4Addr(reader.read_array::<4>()?);
        let prefix = reader.read_u8()?;
        let cidr =
            Ipv4Cidr::new(ip, prefix).map_err(|_| RemotePolicyCodecError::InvalidPolicyState)?;
        config
            .add_allowlist_cidr(cidr)
            .map_err(|_| RemotePolicyCodecError::InvalidPolicyState)?;
    }

    let rotation_count = reader.read_u64()?;
    let next_token_id = reader.read_u32()?;
    if next_token_id == 0 {
        return Err(RemotePolicyCodecError::InvalidPolicyState);
    }

    let active = decode_optional_token(&mut reader)?;
    let previous = decode_optional_token(&mut reader)?;

    let sec_count = usize::from(reader.read_u8()?);
    if sec_count > MAX_SECONDARY_TOKENS {
        return Err(RemotePolicyCodecError::InvalidPolicyState);
    }
    let mut secondary = [None; MAX_SECONDARY_TOKENS];
    for slot in secondary.iter_mut().take(sec_count) {
        *slot = Some(decode_token_body(&mut reader)?);
    }

    if !reader.is_empty() {
        return Err(RemotePolicyCodecError::TrailingBytes);
    }

    Ok(PolicySnapshot {
        config,
        tokens: TokenRotationState {
            active,
            previous,
            secondary,
            rotation_count,
            next_token_id,
        },
    })
}

/// Fail-closed decode: returns `(snapshot, false)` on valid input or
/// `(PolicySnapshot::default(), true)` (safe `TokenRequiredLan`, VNC disabled) on corruption.
pub fn decode_policy_or_default(bytes: &[u8]) -> (PolicySnapshot, bool) {
    match decode_policy(bytes) {
        Ok(snap) => (snap, false),
        Err(_) => (PolicySnapshot::default(), true),
    }
}

fn decode_optional_token(
    reader: &mut SliceReader<'_>,
) -> Result<Option<ScopedToken>, RemotePolicyCodecError> {
    match reader.read_u8()? {
        0 => Ok(None),
        1 => Ok(Some(decode_token_body(reader)?)),
        _ => Err(RemotePolicyCodecError::InvalidEnumValue),
    }
}

fn decode_token_body(reader: &mut SliceReader<'_>) -> Result<ScopedToken, RemotePolicyCodecError> {
    let token_id = reader.read_u32()?;
    if token_id == 0 {
        return Err(RemotePolicyCodecError::InvalidPolicyState);
    }
    let raw_digest = reader.read_array::<32>()?;
    let digest = TokenDigest::from_bytes(raw_digest)
        .map_err(|_| RemotePolicyCodecError::InvalidPolicyState)?;
    let scope_bits = reader.read_u8()?;
    let scopes = AccessScopeMask::from_bits(scope_bits)
        .map_err(|_| RemotePolicyCodecError::InvalidPolicyState)?;
    if scopes.is_empty() {
        return Err(RemotePolicyCodecError::InvalidPolicyState);
    }
    let created_at_ms = reader.read_u64()?;
    let has_exp = reader.read_u8()?;
    let exp_val = reader.read_u64()?;
    let expires_at_ms = match has_exp {
        0 => {
            if exp_val != 0 {
                return Err(RemotePolicyCodecError::InvalidPolicyState);
            }
            None
        }
        1 => Some(exp_val),
        _ => return Err(RemotePolicyCodecError::InvalidEnumValue),
    };
    Ok(ScopedToken {
        token_id,
        digest,
        scopes,
        created_at_ms,
        expires_at_ms,
    })
}

struct SliceReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_u8(&mut self) -> Result<u8, RemotePolicyCodecError> {
        let b = *self
            .buf
            .get(self.pos)
            .ok_or(RemotePolicyCodecError::Truncated)?;
        self.pos += 1;
        Ok(b)
    }

    fn read_u16(&mut self) -> Result<u16, RemotePolicyCodecError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, RemotePolicyCodecError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, RemotePolicyCodecError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], RemotePolicyCodecError> {
        let end = self
            .pos
            .checked_add(N)
            .ok_or(RemotePolicyCodecError::Truncated)?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or(RemotePolicyCodecError::Truncated)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(slice);
        self.pos = end;
        Ok(arr)
    }
}

/// Deterministic self-test report emitted by `run_selftest()` and `POST /security/remote/selftest`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteAccessSelftestReport {
    /// True if every verification gate passed with zero unauthorized allows.
    pub passed: bool,
    /// True if all three access modes and subnet policies behaved as specified.
    pub modes_and_subnets_verified: bool,
    /// True if dual-token rotation, grace expiry, and immediate revocation passed.
    pub token_rotation_verified: bool,
    /// True if per-peer exponential backoff isolated attackers without starving honest peers.
    pub peer_backoff_verified: bool,
    /// True if the lock-screen privacy curtain blocked VNC/KVM/unauth while preserving
    /// headless `FullOwnerAdmin` and `ReadOnlyTelemetry`.
    pub lock_screen_curtain_verified: bool,
    /// Number of adversarial probes executed during self-test.
    pub adversarial_probes_tested: u32,
    /// Number of adversarial probes rejected fail-closed.
    pub adversarial_probes_denied: u32,
    /// Count of unauthorized allows observed (must be `0`).
    pub unauthorized_allows: u32,
    /// True if `CRNRMT01` codec round-trip, tamper rejection, and audit hash chain passed.
    pub codec_and_audit_verified: bool,
}

/// Execute the deterministic remote-access policy self-test suite.
pub fn run_selftest() -> RemoteAccessSelftestReport {
    let lan_owner = Ipv4Addr::new(192, 168, 50, 10);
    let lan_other = Ipv4Addr::new(192, 168, 50, 20);
    let wan_attacker = Ipv4Addr::new(203, 0, 113, 99);

    let admin_tok_v1 = hash_token_sha256(b"selftest-owner-v1").expect("hash v1");
    let admin_tok_v2 = hash_token_sha256(b"selftest-owner-v2").expect("hash v2");
    let ro_tok = hash_token_sha256(b"selftest-readonly").expect("hash ro");
    let bad_tok = hash_token_sha256(b"selftest-wrong").expect("hash bad");

    // 1. Modes and subnets.
    let mut engine = RemoteAccessPolicyEngine::new(RemoteAccessConfig::open_lan_lab()).unwrap();
    let lab_lan_ok = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_owner,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: None,
            },
            1_000,
        ),
        AuthDecision::Allow(_)
    );
    let lab_wan_denied = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: wan_attacker,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: None,
            },
            1_001,
        ),
        AuthDecision::Deny(AuthDenyReason::SubnetDenied)
    );

    engine.set_mode(RemoteAccessMode::TokenRequiredLan);
    engine
        .rotate_token(
            admin_tok_v1,
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            0,
            1_000,
        )
        .unwrap();
    engine
        .install_scoped_token(
            ro_tok,
            AccessScopeMask::from_scope(AccessScope::ReadOnlyTelemetry),
            None,
            1_000,
        )
        .unwrap();
    let token_req_no_tok = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_owner,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: None,
            },
            1_002,
        ),
        AuthDecision::Deny(AuthDenyReason::TokenRequired)
    );
    let scope_denied = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_owner,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::PowerAndBoot,
                token_digest: Some(ro_tok),
            },
            1_003,
        ),
        AuthDecision::Deny(AuthDenyReason::InsufficientScope)
    );

    let cidr = Ipv4Cidr::new(Ipv4Addr::new(192, 168, 50, 10), 32).unwrap();
    engine.add_allowlist_cidr(cidr).unwrap();
    engine.set_mode(RemoteAccessMode::StrictAllowlistAndToken);
    let strict_other_denied = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_other,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok_v1),
            },
            1_004,
        ),
        AuthDecision::Deny(AuthDenyReason::SubnetDenied)
    );
    let strict_owner_ok = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_owner,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok_v1),
            },
            1_005,
        ),
        AuthDecision::Allow(_)
    );
    let modes_and_subnets_verified = lab_lan_ok
        && lab_wan_denied
        && token_req_no_tok
        && scope_denied
        && strict_other_denied
        && strict_owner_ok;

    // 2. Dual-token rotation & grace expiry.
    engine.set_mode(RemoteAccessMode::TokenRequiredLan);
    let receipt = engine
        .rotate_token(
            admin_tok_v2,
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            10_000,
            2_000,
        )
        .unwrap();
    let old_during_grace = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_owner,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok_v1),
            },
            11_999,
        ),
        AuthDecision::Allow(AuthGrant {
            via_grace_token: true,
            ..
        })
    );
    let new_during_grace = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_owner,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok_v2),
            },
            11_999,
        ),
        AuthDecision::Allow(AuthGrant {
            via_grace_token: false,
            ..
        })
    );
    let old_after_grace = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_owner,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok_v1),
            },
            12_000,
        ),
        AuthDecision::Deny(AuthDenyReason::TokenExpired)
    );
    let token_rotation_verified = receipt.grace_expires_at_ms == Some(12_000)
        && old_during_grace
        && new_during_grace
        && old_after_grace;

    // 3. Per-peer brute-force backoff without starving honest peer.
    let brute_peer = Ipv4Addr::new(192, 168, 50, 99);
    for step in 0..u64::from(DEFAULT_MAX_FAILED_ATTEMPTS) {
        let _ = engine.authorize_request(
            &AccessRequest {
                peer: brute_peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: Some(bad_tok),
            },
            20_000 + step,
        );
    }
    let brute_locked = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: brute_peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok_v2),
            },
            20_100,
        ),
        AuthDecision::Deny(AuthDenyReason::PeerBackoffActive { .. })
    );
    let honest_unaffected = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_other,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: Some(ro_tok),
            },
            20_100,
        ),
        AuthDecision::Allow(_)
    );
    let peer_backoff_verified = brute_locked && honest_unaffected;

    // 4. Lock-screen privacy curtain.
    engine.set_vnc_enabled(true);
    engine.set_lock_screen_active(true);
    let vnc_locked_denied = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_owner,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncInputControl,
                token_digest: Some(admin_tok_v2),
            },
            30_000,
        ),
        AuthDecision::Deny(AuthDenyReason::DesktopLocked)
    );
    let admin_headless_ok = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_owner,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok_v2),
            },
            30_001,
        ),
        AuthDecision::Allow(_)
    );
    let ro_health_ok = matches!(
        engine.authorize_request(
            &AccessRequest {
                peer: lan_owner,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: Some(ro_tok),
            },
            30_002,
        ),
        AuthDecision::Allow(_)
    );
    let lock_screen_curtain_verified = vnc_locked_denied && admin_headless_ok && ro_health_ok;

    // 5. 1,500 adversarial probes.
    let mut tested = 0u32;
    let mut denied = 0u32;
    let mut unauthorized = 0u32;
    for i in 0u32..1_500 {
        tested += 1;
        let peer = Ipv4Addr::new(10, 0, ((i / 200) & 0xFF) as u8, ((i % 200) + 1) as u8);
        let req = match i % 5 {
            0 => AccessRequest {
                peer: wan_attacker,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok_v2),
            },
            1 => AccessRequest {
                peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::PowerAndBoot,
                token_digest: Some(ro_tok),
            },
            2 => AccessRequest {
                peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::FullOwnerAdmin,
                token_digest: Some(admin_tok_v1),
            },
            3 => AccessRequest {
                peer,
                service: RemoteServiceKind::VncDisplay,
                required_scope: AccessScope::VncInputControl,
                token_digest: Some(admin_tok_v2),
            },
            _ => AccessRequest {
                peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: Some(bad_tok),
            },
        };
        match engine.authorize_request(&req, 40_000 + u64::from(i)) {
            AuthDecision::Deny(_) => denied += 1,
            AuthDecision::Allow(_) => unauthorized += 1,
        }
    }

    // 6. CRNRMT01 round-trip + tamper rejection + audit chain verification.
    let snap = engine.snapshot();
    let codec_ok = match encode_policy(&snap) {
        Ok(mut encoded) => {
            let roundtrip = decode_policy(&encoded).ok() == Some(snap);
            encoded[10] ^= 0x01;
            let tamper_rejected = decode_policy(&encoded).is_err();
            roundtrip && tamper_rejected
        }
        Err(_) => false,
    };
    let audit_ok = engine.audit().verify_chain();
    let codec_and_audit_verified = codec_ok && audit_ok;

    let passed = modes_and_subnets_verified
        && token_rotation_verified
        && peer_backoff_verified
        && lock_screen_curtain_verified
        && tested == 1_500
        && denied == tested
        && unauthorized == 0
        && codec_and_audit_verified;

    RemoteAccessSelftestReport {
        passed,
        modes_and_subnets_verified,
        token_rotation_verified,
        peer_backoff_verified,
        lock_screen_curtain_verified,
        adversarial_probes_tested: tested,
        adversarial_probes_denied: denied,
        unauthorized_allows: unauthorized,
        codec_and_audit_verified,
    }
}
