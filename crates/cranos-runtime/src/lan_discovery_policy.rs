//! App-agnostic LAN service discovery (mDNS/DNS-SD) policy, SHA-256 fingerprint-pinned peer
//! trust against MITM spoofing, untrusted-Wi-Fi/airgap/lock-screen broadcast gating, bounded LRU
//! flood containment, and CRC32 persistence (`CRNLAN01`).

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::block_volume::crc32_ieee;

/// Binary magic header identifying persisted [`LanDiscoveryConfig`] payloads (`CRNLAN01`).
pub const LAN_DISCOVERY_MAGIC: [u8; 8] = *b"CRNLAN01";
/// Binary wire format version for [`LanDiscoveryConfig`].
pub const LAN_DISCOVERY_VERSION: u8 = 1;

/// Maximum live LAN peers cached concurrently without heap allocation.
pub const MAX_LAN_PEERS: usize = 64;
/// Maximum pinned trusted peer fingerprints retained (`0..=32`).
pub const MAX_PINNED_PEERS: usize = 32;
/// Maximum ASCII length for a peer hostname/instance identifier.
pub const MAX_PEER_ID_LEN: usize = 48;
/// Maximum ASCII length for a sanitized display label.
pub const MAX_PEER_LABEL_LEN: usize = 64;
/// Minimum allowed mDNS advertisement TTL (`10 s`).
pub const MIN_TTL_SEC: u32 = 10;
/// Maximum allowed mDNS advertisement TTL (`3,600 s`).
pub const MAX_TTL_SEC: u32 = 3_600;
/// Default mDNS advertisement TTL (`120 s`).
pub const DEFAULT_TTL_SEC: u32 = 120;

const PINNED_RECORD_BYTES: usize = 1 + MAX_PEER_ID_LEN + 32 + 2;

/// App-agnostic service classification advertised or discovered over the local LAN.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LanServiceKind {
    /// Head-mounted VR display streaming host (e.g. Quest headset pairing).
    VrDisplayHost,
    /// Shared Cranpose / desktop multi-device workspace peer.
    UnifiedWorkspacePeer,
    /// Remote desktop / KVM control endpoint.
    RemoteDesktopKvm,
    /// LAN IPP/DNS-SD network printer.
    NetworkPrinter,
    /// Offline LAN compiler / build cluster node.
    OfflineBuildNode,
    /// Local encrypted LAN file share peer.
    LocalFileShare,
    /// Extension slot for custom application services keyed by explicit u32 service code.
    CustomService(u32),
}

impl LanServiceKind {
    /// Lowercase JSON label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VrDisplayHost => "vr_display_host",
            Self::UnifiedWorkspacePeer => "unified_workspace_peer",
            Self::RemoteDesktopKvm => "remote_desktop_kvm",
            Self::NetworkPrinter => "network_printer",
            Self::OfflineBuildNode => "offline_build_node",
            Self::LocalFileShare => "local_file_share",
            Self::CustomService(_) => "custom_service",
        }
    }

    /// Single-bit representation inside [`ServiceMask`].
    pub const fn bit(self) -> u16 {
        match self {
            Self::VrDisplayHost => 1 << 0,
            Self::UnifiedWorkspacePeer => 1 << 1,
            Self::RemoteDesktopKvm => 1 << 2,
            Self::NetworkPrinter => 1 << 3,
            Self::OfflineBuildNode => 1 << 4,
            Self::LocalFileShare => 1 << 5,
            Self::CustomService(_) => 1 << 6,
        }
    }

    /// Returns `true` for interactive/storage services that must stay hidden when lock screen is up.
    pub const fn is_lock_screen_sensitive(self) -> bool {
        matches!(
            self,
            Self::RemoteDesktopKvm
                | Self::LocalFileShare
                | Self::OfflineBuildNode
                | Self::CustomService(_)
        )
    }
}

/// Bitmask controlling allowed broadcast and trust scopes across [`LanServiceKind`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServiceMask(pub u16);

impl ServiceMask {
    /// Empty service set.
    pub const EMPTY: Self = Self(0);
    /// Safe default home-LAN broadcast services (excludes KVM & file shares unless enabled).
    pub const HOME_DEFAULT: Self = Self(
        LanServiceKind::VrDisplayHost.bit()
            | LanServiceKind::UnifiedWorkspacePeer.bit()
            | LanServiceKind::NetworkPrinter.bit()
            | LanServiceKind::OfflineBuildNode.bit(),
    );
    /// All known service classes (`0..7` bits).
    pub const ALL: Self = Self(0x007F);

    /// Returns a combined mask containing every kind in `kinds`.
    pub const fn from_kinds(kinds: &[LanServiceKind]) -> Self {
        let mut mask = 0u16;
        let mut i = 0usize;
        while i < kinds.len() {
            mask |= kinds[i].bit();
            i += 1;
        }
        Self(mask & 0x007F)
    }

    /// Returns `true` when `kind` is enabled in this mask.
    pub const fn contains(self, kind: LanServiceKind) -> bool {
        (self.0 & kind.bit()) != 0
    }
}

/// Physical/SSID trust tier of the active network interface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum InterfaceTrustLevel {
    /// Authenticated private/home LAN Ethernet or known Wi-Fi network.
    TrustedHomeLan = 0,
    /// Untrusted public/captive Wi-Fi where broadcasts and unsolicited discovery must halt.
    #[default]
    UntrustedPublicWifi = 1,
    /// Isolated USB point-to-point gadget link (blocked unless service explicitly opted in).
    UsbPeripheralIsolated = 2,
}

impl InterfaceTrustLevel {
    /// Lowercase JSON identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TrustedHomeLan => "trusted_home_lan",
            Self::UntrustedPublicWifi => "untrusted_public_wifi",
            Self::UsbPeripheralIsolated => "usb_peripheral_isolated",
        }
    }
}

/// Cryptographic identity trust classification assigned to a cached peer entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerTrustState {
    /// Newly heard unpinned LAN peer; requires pairing before elevated trust.
    UnverifiedDiscovered,
    /// Explicitly paired peer whose 32-byte SHA-256 fingerprint matched cleanly.
    PinnedTrusted,
    /// An announcement claimed a pinned peer's identity with a mismatched fingerprint.
    FingerprintMismatchAlert,
}

impl PeerTrustState {
    /// Lowercase JSON label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnverifiedDiscovered => "unverified_discovered",
            Self::PinnedTrusted => "pinned_trusted",
            Self::FingerprintMismatchAlert => "fingerprint_mismatch_alert",
        }
    }
}

/// Fixed-capacity ASCII peer hostname or instance key (`1..=48` ASCII `[a-zA-Z0-9._-]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerId {
    bytes: [u8; MAX_PEER_ID_LEN],
    len: u8,
}

impl Default for PeerId {
    fn default() -> Self {
        Self::from_literal(b"peer.local")
    }
}

impl PeerId {
    const fn from_literal(src: &[u8]) -> Self {
        let mut bytes = [0u8; MAX_PEER_ID_LEN];
        let mut i = 0usize;
        while i < src.len() && i < MAX_PEER_ID_LEN {
            bytes[i] = src[i];
            i += 1;
        }
        Self {
            bytes,
            len: i as u8,
        }
    }

    /// Parses and lowercases a strict ASCII hostname/instance identifier (`1..=48` chars).
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        let trimmed = raw.trim();
        let src = trimmed.as_bytes();
        if src.is_empty() || src.len() > MAX_PEER_ID_LEN {
            return Err("peer id must be 1..=48 ASCII bytes");
        }
        let mut bytes = [0u8; MAX_PEER_ID_LEN];
        for (idx, &b) in src.iter().enumerate() {
            let lower = b.to_ascii_lowercase();
            if !(lower.is_ascii_alphanumeric() || matches!(lower, b'.' | b'-' | b'_')) {
                return Err("peer id contains forbidden character");
            }
            bytes[idx] = lower;
        }
        Ok(Self {
            bytes,
            len: src.len() as u8,
        })
    }

    /// Returns peer identifier as `&str`.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }
}

/// Sanitized printable ASCII human-readable label (`0..=64` bytes, rejecting controls & bidi).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SanitizedLabel {
    bytes: [u8; MAX_PEER_LABEL_LEN],
    len: u8,
}

impl Default for SanitizedLabel {
    fn default() -> Self {
        Self::new("LAN Peer")
    }
}

impl SanitizedLabel {
    /// Truncating `const` constructor filtering any non-printable ASCII cleanly.
    pub const fn new(raw: &str) -> Self {
        let mut bytes = [0u8; MAX_PEER_LABEL_LEN];
        let src = raw.as_bytes();
        let max = if src.len() < MAX_PEER_LABEL_LEN {
            src.len()
        } else {
            MAX_PEER_LABEL_LEN
        };
        let mut len = 0usize;
        while len < max {
            let b = src[len];
            bytes[len] = if b >= 0x20 && b < 0x7F { b } else { b' ' };
            len += 1;
        }
        Self {
            bytes,
            len: len as u8,
        }
    }

    /// Strictly validates an incoming network announcement label, rejecting control characters,
    /// non-ASCII bytes, and Unicode bidirectional/spoof formatting runs fail-closed.
    pub fn parse_strict(raw: &str) -> Result<Self, &'static str> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_PEER_LABEL_LEN {
            return Err("peer label must be 1..=64 bytes");
        }
        for ch in trimmed.chars() {
            if !ch.is_ascii()
                || ch.is_ascii_control()
                || is_bidi_or_invisible(ch)
                || !(0x20..=0x7E).contains(&(ch as u32))
            {
                return Err("peer label contains control, non-ASCII, or bidi character");
            }
        }
        let mut bytes = [0u8; MAX_PEER_LABEL_LEN];
        let src = trimmed.as_bytes();
        bytes[..src.len()].copy_from_slice(src);
        Ok(Self {
            bytes,
            len: src.len() as u8,
        })
    }

    /// Returns label string slice.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }
}

/// Incoming mDNS/DNS-SD discovery packet metadata validated fail-closed before caching.
#[derive(Clone, Copy, Debug)]
pub struct LanAnnouncement<'a> {
    /// Advertised peer id string (must pass [`PeerId::parse`]).
    pub raw_peer_id: &'a str,
    /// Human-readable display label (must pass [`SanitizedLabel::parse_strict`]).
    pub raw_label: &'a str,
    /// Advertised service classification.
    pub service: LanServiceKind,
    /// Advertised IPv4 address (must pass [`is_valid_lan_unicast_ipv4`]).
    pub ipv4: [u8; 4],
    /// Advertised TCP/UDP service port (must be `!= 0`).
    pub port: u16,
    /// Peer SHA-256 identity key fingerprint (must not be all zeros).
    pub fingerprint: [u8; 32],
    /// Interface trust tier where the packet was observed.
    pub iface_trust: InterfaceTrustLevel,
    /// Advertised record TTL (`seconds`, clamped cleanly into `10..=3600`).
    pub ttl_sec: u32,
}

/// Cached discovered LAN service endpoint (`Copy`, fixed storage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanPeerEntry {
    /// Validated peer identity.
    pub peer_id: PeerId,
    /// Validated ASCII label.
    pub label: SanitizedLabel,
    /// Service advertised by this endpoint.
    pub service: LanServiceKind,
    /// Validated LAN unicast IPv4 address.
    pub ipv4: [u8; 4],
    /// Non-zero transport port.
    pub port: u16,
    /// SHA-256 peer fingerprint.
    pub fingerprint: [u8; 32],
    /// Observing interface trust tier.
    pub iface_trust: InterfaceTrustLevel,
    /// Pinned vs unverified trust status.
    pub trust_state: PeerTrustState,
    /// Monotonic millisecond timestamp when record last refreshed.
    pub last_seen_ms: u64,
    /// Clamped entry TTL (`10..=3600 s`).
    pub ttl_sec: u32,
    seq_no: u64,
}

impl LanPeerEntry {
    /// Returns `true` when `now_ms` has reached or passed `last_seen_ms + ttl_sec * 1000`.
    pub const fn is_expired(self, now_ms: u64) -> bool {
        let ttl_ms = (self.ttl_sec as u64) * 1_000;
        now_ms.saturating_sub(self.last_seen_ms) >= ttl_ms
    }
}

/// Pinned trusted peer record persisted inside `CRNLAN01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedPeer {
    /// Paired peer identifier.
    pub peer_id: PeerId,
    /// Pinned 32-byte SHA-256 identity fingerprint.
    pub fingerprint: [u8; 32],
    /// Allowed service bitmask for this trusted peer.
    pub allowed_services: ServiceMask,
}

/// Discovery & broadcast policy controlling airgap, untrusted Wi-Fi, and lock-screen privacy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscoveryPolicy {
    /// Master discovery enable flag.
    pub discovery_enabled: bool,
    /// When `true`, blocks all broadcasts and incoming mDNS processing immediately.
    pub airgap_enabled: bool,
    /// Default advertisement TTL (`10..=3600 s`).
    pub default_ttl_sec: u32,
    /// Suppress sensitive KVM/file/build advertisements while screen is locked.
    pub suppress_sensitive_on_lock_screen: bool,
    /// Permit already-paired VR / workspace discovery even while locked.
    pub allow_paired_vr_on_lock_screen: bool,
    /// Allow ingesting announcements from `UntrustedPublicWifi` (`default: false`).
    pub allow_untrusted_wifi_ingest: bool,
    /// Services advertised on `TrustedHomeLan`.
    pub broadcast_services: ServiceMask,
    /// Services explicitly opted in for `UsbPeripheralIsolated`.
    pub usb_isolated_opt_in_services: ServiceMask,
}

impl Default for DiscoveryPolicy {
    fn default() -> Self {
        Self {
            discovery_enabled: true,
            airgap_enabled: false,
            default_ttl_sec: DEFAULT_TTL_SEC,
            suppress_sensitive_on_lock_screen: true,
            allow_paired_vr_on_lock_screen: true,
            allow_untrusted_wifi_ingest: false,
            broadcast_services: ServiceMask::HOME_DEFAULT,
            usb_isolated_opt_in_services: ServiceMask::EMPTY,
        }
    }
}

impl DiscoveryPolicy {
    /// Clamps TTL and reserved service mask bits cleanly.
    pub const fn sanitized(self) -> Self {
        Self {
            discovery_enabled: self.discovery_enabled,
            airgap_enabled: self.airgap_enabled,
            default_ttl_sec: clamp_u32(self.default_ttl_sec, MIN_TTL_SEC, MAX_TTL_SEC),
            suppress_sensitive_on_lock_screen: self.suppress_sensitive_on_lock_screen,
            allow_paired_vr_on_lock_screen: self.allow_paired_vr_on_lock_screen,
            allow_untrusted_wifi_ingest: self.allow_untrusted_wifi_ingest,
            broadcast_services: ServiceMask(self.broadcast_services.0 & 0x007F),
            usb_isolated_opt_in_services: ServiceMask(self.usb_isolated_opt_in_services.0 & 0x007F),
        }
    }
}

/// Reason an incoming LAN announcement was rejected fail-closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngestRejectReason {
    /// Rejected because discovery is globally disabled.
    DiscoveryDisabled,
    /// Rejected because air-gap mode is enabled.
    AirgapActive,
    /// Rejected because announcement came over `UntrustedPublicWifi` with ingest disallowed.
    UntrustedNetworkBlocked,
    /// Peer identifier failed ASCII length or character checks.
    InvalidPeerId,
    /// Human label contained control bytes, non-ASCII bytes, or Unicode bidi characters.
    InvalidLabel,
    /// IPv4 address was not a valid RFC1918 or RFC3927 unicast LAN address.
    InvalidLanIp,
    /// TCP/UDP service port was `0`.
    ZeroPort,
    /// Identity SHA-256 fingerprint was all zeros.
    ZeroFingerprint,
    /// Announcement claimed a pinned peer identity using a mismatched fingerprint (MITM guard).
    FingerprintMismatchAlert,
    /// Peer cache is filled exclusively with pinned trusted peers (refuses to evict pinned peers).
    CacheFullPinnedProtected,
}

/// Outcome returned by [`LanDiscoveryEngine::ingest_announcement`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngestDecision {
    /// Validated announcement inserted or refreshed in peer cache.
    Accepted {
        /// Resulting trust state (`UnverifiedDiscovered` or `PinnedTrusted`).
        trust_state: PeerTrustState,
        /// `true` if an existing entry was refreshed in place.
        updated: bool,
        /// `true` if an unverified LRU victim was evicted cleanly under load.
        evicted_unverified_lru: bool,
    },
    /// Rejected fail-closed with explicit [`IngestRejectReason`].
    Rejected(IngestRejectReason),
}

/// Broadcast gate decision emitted by [`LanDiscoveryEngine::evaluate_broadcast`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BroadcastDecision {
    /// Safe to advertise service on this interface with `ttl_sec`.
    Allowed {
        /// Advertisement TTL (`seconds`).
        ttl_sec: u32,
    },
    /// Discovery master toggle disabled.
    DiscoveryDisabled,
    /// Airgap mode blocks every mDNS/DNS-SD packet unconditionally.
    AirgapActive,
    /// Untrusted public Wi-Fi interface blocks broadcasts to prevent LAN metadata leaks.
    UntrustedNetworkBlocked,
    /// Isolated USB interface blocked because service is not explicitly opted in.
    UsbIsolationBlocked,
    /// Service class not enabled in `broadcast_services`.
    ServiceNotAdvertised,
    /// Lock-screen privacy policy suppresses sensitive service advertisements.
    LockScreenSuppressed,
}

/// Engine telemetry counters (`Copy`, `0` heap allocations).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiscoveryTelemetry {
    /// Total incoming announcements inspected.
    pub announcements_seen: u64,
    /// Announcements accepted into cache.
    pub accepted_count: u64,
    /// Rejected due to invalid IP, zero port, zero fingerprint, or malformed label/id.
    pub rejected_malformed: u64,
    /// Rejected due to airgap or untrusted public Wi-Fi gating.
    pub rejected_policy: u64,
    /// Detected MITM fingerprint mismatches against pinned trusted peers.
    pub fingerprint_mismatch_alerts: u64,
    /// Unverified LRU evictions executed during floods without touching pinned entries.
    pub lru_flood_evictions: u64,
    /// Expired stale records reaped cleanly.
    pub expired_reaped: u64,
}

/// Returns `true` strictly for valid RFC1918 (`10/8`, `172.16/12`, `192.168/16`) or RFC3927
/// (`169.254/16`) unicast LAN IPv4 addresses, rejecting WAN, loopback (`127/8`), `0.0.0.0`,
/// multicast (`224/4`), and broadcast (`255.255.255.255` and range net/bcast endpoints).
pub const fn is_valid_lan_unicast_ipv4(ip: [u8; 4]) -> bool {
    let a = ip[0];
    let b = ip[1];
    let c = ip[2];
    let d = ip[3];
    if a == 10 {
        !(b == 0 && c == 0 && d == 0) && !(b == 255 && c == 255 && d == 255)
    } else if a == 172 && b >= 16 && b <= 31 {
        !(b == 16 && c == 0 && d == 0) && !(b == 31 && c == 255 && d == 255)
    } else if (a == 192 && b == 168) || (a == 169 && b == 254) {
        !(c == 0 && d == 0) && !(c == 255 && d == 255)
    } else {
        false
    }
}

/// Allocation-free bounded LAN service discovery engine, pinned-fingerprint verifier, and
/// broadcast policy gate.
pub struct LanDiscoveryEngine {
    policy: DiscoveryPolicy,
    peers: [Option<LanPeerEntry>; MAX_LAN_PEERS],
    pinned: [Option<PinnedPeer>; MAX_PINNED_PEERS],
    seq_counter: u64,
    telemetry: DiscoveryTelemetry,
}

impl Default for LanDiscoveryEngine {
    fn default() -> Self {
        Self::new(DiscoveryPolicy::default())
    }
}

impl LanDiscoveryEngine {
    /// Creates an initialized LAN discovery engine with `policy`.
    pub const fn new(policy: DiscoveryPolicy) -> Self {
        Self {
            policy: policy.sanitized(),
            peers: [None; MAX_LAN_PEERS],
            pinned: [None; MAX_PINNED_PEERS],
            seq_counter: 0,
            telemetry: DiscoveryTelemetry {
                announcements_seen: 0,
                accepted_count: 0,
                rejected_malformed: 0,
                rejected_policy: 0,
                fingerprint_mismatch_alerts: 0,
                lru_flood_evictions: 0,
                expired_reaped: 0,
            },
        }
    }

    /// Reconstructs an engine deterministically from a persisted [`LanDiscoveryConfig`].
    pub fn from_config(cfg: &LanDiscoveryConfig) -> Result<Self, &'static str> {
        let mut engine = Self::new(cfg.policy);
        for &pin in &cfg.pinned_peers {
            engine.pair_trusted_peer(pin.peer_id, pin.fingerprint, pin.allowed_services)?;
        }
        Ok(engine)
    }

    /// Exports current policy and paired peer fingerprint pins for `CRNLAN01` encoding.
    pub fn export_config(&self) -> LanDiscoveryConfig {
        let pinned_peers: Vec<PinnedPeer> = self.pinned.iter().flatten().copied().collect();
        LanDiscoveryConfig {
            policy: self.policy,
            pinned_peers,
        }
    }

    /// Current sanitized [`DiscoveryPolicy`].
    pub const fn policy(&self) -> DiscoveryPolicy {
        self.policy
    }

    /// Updates [`DiscoveryPolicy`] (clamping TTL and reserved bits).
    pub fn set_policy(&mut self, policy: DiscoveryPolicy) {
        self.policy = policy.sanitized();
    }

    /// Pairs and pins `peer_id` to `fingerprint` (rejecting all-zero fingerprints cleanly).
    pub fn pair_trusted_peer(
        &mut self,
        peer_id: PeerId,
        fingerprint: [u8; 32],
        allowed_services: ServiceMask,
    ) -> Result<(), &'static str> {
        if fingerprint == [0u8; 32] {
            return Err("trusted peer fingerprint must not be all zeros");
        }
        let mask = ServiceMask(allowed_services.0 & 0x007F);
        let pin = PinnedPeer {
            peer_id,
            fingerprint,
            allowed_services: mask,
        };
        let mut updated = false;
        for existing in self.pinned.iter_mut().flatten() {
            if existing.peer_id == peer_id {
                *existing = pin;
                updated = true;
                break;
            }
        }
        if !updated {
            let Some(free) = self.pinned.iter_mut().find(|s| s.is_none()) else {
                return Err("pinned peer table full");
            };
            *free = Some(pin);
        }

        // Refresh matching live cache entry trust state cleanly without mutating mismatches.
        for entry in self.peers.iter_mut().flatten() {
            if entry.peer_id == peer_id {
                entry.trust_state = if entry.fingerprint == fingerprint {
                    PeerTrustState::PinnedTrusted
                } else {
                    PeerTrustState::FingerprintMismatchAlert
                };
            }
        }
        Ok(())
    }

    /// Removes a trusted fingerprint pin by `peer_id` (returns `true` if previously pinned).
    pub fn unpair_trusted_peer(&mut self, peer_id: PeerId) -> bool {
        let mut removed = false;
        for slot in &mut self.pinned {
            if let Some(pin) = slot
                && pin.peer_id == peer_id
            {
                *slot = None;
                removed = true;
            }
        }
        if removed {
            for entry in self.peers.iter_mut().flatten() {
                if entry.peer_id == peer_id {
                    entry.trust_state = PeerTrustState::UnverifiedDiscovered;
                }
            }
        }
        removed
    }

    /// Reaps all expired peer records deterministically (`0` heap allocations).
    pub fn expire_stale(&mut self, now_ms: u64) -> usize {
        let mut reaped = 0usize;
        for slot in &mut self.peers {
            if let Some(entry) = slot
                && entry.is_expired(now_ms)
            {
                *slot = None;
                reaped += 1;
                self.telemetry.expired_reaped += 1;
            }
        }
        reaped
    }

    /// Evaluates whether outbound mDNS/DNS-SD broadcast is permitted for `service` under `iface_trust`,
    /// `airgap_override`, and `lock_screen_active` (`0` heap allocations).
    pub const fn evaluate_broadcast(
        &self,
        iface_trust: InterfaceTrustLevel,
        service: LanServiceKind,
        airgap_override: bool,
        lock_screen_active: bool,
    ) -> BroadcastDecision {
        if !self.policy.discovery_enabled {
            return BroadcastDecision::DiscoveryDisabled;
        }
        if self.policy.airgap_enabled || airgap_override {
            return BroadcastDecision::AirgapActive;
        }
        match iface_trust {
            InterfaceTrustLevel::UntrustedPublicWifi => {
                return BroadcastDecision::UntrustedNetworkBlocked;
            }
            InterfaceTrustLevel::UsbPeripheralIsolated => {
                if !self.policy.usb_isolated_opt_in_services.contains(service) {
                    return BroadcastDecision::UsbIsolationBlocked;
                }
            }
            InterfaceTrustLevel::TrustedHomeLan => {
                if !self.policy.broadcast_services.contains(service) {
                    return BroadcastDecision::ServiceNotAdvertised;
                }
            }
        }
        if lock_screen_active && self.policy.suppress_sensitive_on_lock_screen {
            if service.is_lock_screen_sensitive() {
                return BroadcastDecision::LockScreenSuppressed;
            }
            if !self.policy.allow_paired_vr_on_lock_screen
                && matches!(
                    service,
                    LanServiceKind::VrDisplayHost | LanServiceKind::UnifiedWorkspacePeer
                )
            {
                return BroadcastDecision::LockScreenSuppressed;
            }
        }
        BroadcastDecision::Allowed {
            ttl_sec: self.policy.default_ttl_sec,
        }
    }

    /// Validates, fingerprint-verifies, and caches an incoming LAN announcement (`0` allocations).
    pub fn ingest_announcement(
        &mut self,
        ann: &LanAnnouncement<'_>,
        now_ms: u64,
    ) -> IngestDecision {
        self.telemetry.announcements_seen += 1;

        if !self.policy.discovery_enabled {
            self.telemetry.rejected_policy += 1;
            return IngestDecision::Rejected(IngestRejectReason::DiscoveryDisabled);
        }
        if self.policy.airgap_enabled {
            self.telemetry.rejected_policy += 1;
            return IngestDecision::Rejected(IngestRejectReason::AirgapActive);
        }
        if matches!(ann.iface_trust, InterfaceTrustLevel::UntrustedPublicWifi)
            && !self.policy.allow_untrusted_wifi_ingest
        {
            self.telemetry.rejected_policy += 1;
            return IngestDecision::Rejected(IngestRejectReason::UntrustedNetworkBlocked);
        }

        let Ok(peer_id) = PeerId::parse(ann.raw_peer_id) else {
            self.telemetry.rejected_malformed += 1;
            return IngestDecision::Rejected(IngestRejectReason::InvalidPeerId);
        };
        let Ok(label) = SanitizedLabel::parse_strict(ann.raw_label) else {
            self.telemetry.rejected_malformed += 1;
            return IngestDecision::Rejected(IngestRejectReason::InvalidLabel);
        };
        if !is_valid_lan_unicast_ipv4(ann.ipv4) {
            self.telemetry.rejected_malformed += 1;
            return IngestDecision::Rejected(IngestRejectReason::InvalidLanIp);
        }
        if ann.port == 0 {
            self.telemetry.rejected_malformed += 1;
            return IngestDecision::Rejected(IngestRejectReason::ZeroPort);
        }
        if ann.fingerprint == [0u8; 32] {
            self.telemetry.rejected_malformed += 1;
            return IngestDecision::Rejected(IngestRejectReason::ZeroFingerprint);
        }

        let trust_state = match self.find_pin(peer_id) {
            Some(pin) => {
                if pin.fingerprint != ann.fingerprint {
                    self.telemetry.fingerprint_mismatch_alerts += 1;
                    return IngestDecision::Rejected(IngestRejectReason::FingerprintMismatchAlert);
                }
                PeerTrustState::PinnedTrusted
            }
            None => PeerTrustState::UnverifiedDiscovered,
        };

        self.expire_stale(now_ms);
        self.seq_counter = self.seq_counter.saturating_add(1);
        let new_entry = LanPeerEntry {
            peer_id,
            label,
            service: ann.service,
            ipv4: ann.ipv4,
            port: ann.port,
            fingerprint: ann.fingerprint,
            iface_trust: ann.iface_trust,
            trust_state,
            last_seen_ms: now_ms,
            ttl_sec: clamp_u32(ann.ttl_sec, MIN_TTL_SEC, MAX_TTL_SEC),
            seq_no: self.seq_counter,
        };

        // 1. Refresh existing `(peer_id, service)` entry in place.
        for slot in self.peers.iter_mut().flatten() {
            if slot.peer_id == peer_id && slot.service == ann.service {
                *slot = new_entry;
                self.telemetry.accepted_count += 1;
                return IngestDecision::Accepted {
                    trust_state,
                    updated: true,
                    evicted_unverified_lru: false,
                };
            }
        }

        // 2. Insert into first empty slot.
        for slot in &mut self.peers {
            if slot.is_none() {
                *slot = Some(new_entry);
                self.telemetry.accepted_count += 1;
                return IngestDecision::Accepted {
                    trust_state,
                    updated: false,
                    evicted_unverified_lru: false,
                };
            }
        }

        // 3. Cache full: evict oldest UnverifiedDiscovered peer cleanly (NEVER evict PinnedTrusted).
        let mut victim_idx: Option<usize> = None;
        let mut victim_seq = u64::MAX;
        for (idx, slot) in self.peers.iter().enumerate() {
            if let Some(entry) = slot
                && !matches!(entry.trust_state, PeerTrustState::PinnedTrusted)
                && entry.seq_no < victim_seq
            {
                victim_seq = entry.seq_no;
                victim_idx = Some(idx);
            }
        }

        if let Some(idx) = victim_idx {
            self.peers[idx] = Some(new_entry);
            self.telemetry.accepted_count += 1;
            self.telemetry.lru_flood_evictions += 1;
            return IngestDecision::Accepted {
                trust_state,
                updated: false,
                evicted_unverified_lru: true,
            };
        }

        IngestDecision::Rejected(IngestRejectReason::CacheFullPinnedProtected)
    }

    /// Hot-path zero-allocation lookup for `(peer_id, service)`, refreshing LRU sequence and
    /// verifying non-expiry at `now_ms`.
    pub fn lookup_peer(
        &mut self,
        peer_id: PeerId,
        service: LanServiceKind,
        now_ms: u64,
    ) -> Option<LanPeerEntry> {
        for slot in &mut self.peers {
            if let Some(entry) = slot
                && entry.peer_id == peer_id
                && entry.service == service
            {
                if entry.is_expired(now_ms) {
                    *slot = None;
                    self.telemetry.expired_reaped += 1;
                    return None;
                }
                self.seq_counter = self.seq_counter.saturating_add(1);
                entry.seq_no = self.seq_counter;
                return Some(*entry);
            }
        }
        None
    }

    /// Number of active live cached peers.
    pub fn cached_peer_count(&self) -> usize {
        self.peers.iter().filter(|s| s.is_some()).count()
    }

    /// Number of pinned trusted peers.
    pub fn pinned_peer_count(&self) -> usize {
        self.pinned.iter().filter(|s| s.is_some()).count()
    }

    /// Engine validation & flood telemetry counters.
    pub const fn telemetry(&self) -> DiscoveryTelemetry {
        self.telemetry
    }

    /// Serializes live policy, pinned peer count, and telemetry summary JSON (`GET /net/discovery/policy`).
    pub fn status_json(&self) -> String {
        let p = self.policy;
        let t = self.telemetry;
        let mut out = String::with_capacity(512);
        let _ = writeln!(
            out,
            "{{\"discovery_enabled\":{},\"airgap_enabled\":{},\"default_ttl_sec\":{},\"suppress_sensitive_on_lock_screen\":{},\"allow_paired_vr_on_lock_screen\":{},\"allow_untrusted_wifi_ingest\":{},\"broadcast_services_mask\":{},\"usb_opt_in_mask\":{},\"cached_peers\":{},\"pinned_peers\":{},\"telemetry\":{{\"announcements_seen\":{},\"accepted_count\":{},\"rejected_malformed\":{},\"rejected_policy\":{},\"fingerprint_mismatch_alerts\":{},\"lru_flood_evictions\":{},\"expired_reaped\":{}}}}}",
            p.discovery_enabled,
            p.airgap_enabled,
            p.default_ttl_sec,
            p.suppress_sensitive_on_lock_screen,
            p.allow_paired_vr_on_lock_screen,
            p.allow_untrusted_wifi_ingest,
            p.broadcast_services.0,
            p.usb_isolated_opt_in_services.0,
            self.cached_peer_count(),
            self.pinned_peer_count(),
            t.announcements_seen,
            t.accepted_count,
            t.rejected_malformed,
            t.rejected_policy,
            t.fingerprint_mismatch_alerts,
            t.lru_flood_evictions,
            t.expired_reaped,
        );
        out
    }

    fn find_pin(&self, peer_id: PeerId) -> Option<&PinnedPeer> {
        self.pinned.iter().flatten().find(|p| p.peer_id == peer_id)
    }
}

/// Serializable CRC32-authenticated `CRNLAN01` discovery configuration and pinned peer list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LanDiscoveryConfig {
    /// Discovery & broadcast policy toggles.
    pub policy: DiscoveryPolicy,
    /// Explicitly paired and SHA-256 fingerprint-pinned peer records (`0..=32`).
    pub pinned_peers: Vec<PinnedPeer>,
}

impl LanDiscoveryConfig {
    /// Encodes policy and pinned peers into a CRC32-authenticated `CRNLAN01` binary payload.
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        if self.pinned_peers.len() > MAX_PINNED_PEERS {
            return Err("too many pinned peers");
        }
        for (idx, pin) in self.pinned_peers.iter().enumerate() {
            if pin.peer_id.as_str().is_empty() {
                return Err("pinned peer id must not be empty");
            }
            if pin.fingerprint == [0u8; 32] {
                return Err("pinned peer fingerprint must not be all zeros");
            }
            if self.pinned_peers[..idx]
                .iter()
                .any(|prev| prev.peer_id == pin.peer_id)
            {
                return Err("duplicate pinned peer id");
            }
        }

        let p = self.policy.sanitized();
        let mut out = Vec::with_capacity(24 + self.pinned_peers.len() * PINNED_RECORD_BYTES + 4);
        out.extend_from_slice(&LAN_DISCOVERY_MAGIC);
        out.push(LAN_DISCOVERY_VERSION);
        out.push(0);

        let flags = u8::from(p.discovery_enabled)
            | (u8::from(p.airgap_enabled) << 1)
            | (u8::from(p.suppress_sensitive_on_lock_screen) << 2)
            | (u8::from(p.allow_paired_vr_on_lock_screen) << 3)
            | (u8::from(p.allow_untrusted_wifi_ingest) << 4);
        out.push(flags);
        out.extend_from_slice(&p.default_ttl_sec.to_le_bytes());
        out.extend_from_slice(&p.broadcast_services.0.to_le_bytes());
        out.extend_from_slice(&p.usb_isolated_opt_in_services.0.to_le_bytes());

        out.push(self.pinned_peers.len() as u8);
        for pin in &self.pinned_peers {
            out.push(pin.peer_id.len);
            out.extend_from_slice(&pin.peer_id.bytes);
            out.extend_from_slice(&pin.fingerprint);
            out.extend_from_slice(&(pin.allowed_services.0 & 0x007F).to_le_bytes());
        }

        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Decodes a `CRNLAN01` payload fail-closed on invalid magic, bounds, padding, or CRC32.
    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        // Header(10) + policy(9) + count(1) + crc(4) = 24 min.
        if bytes.len() < 24 || bytes.len() > 4096 {
            return Err("invalid LAN discovery config length");
        }
        if bytes[..8] != LAN_DISCOVERY_MAGIC {
            return Err("invalid LAN discovery magic");
        }
        if bytes[8] != LAN_DISCOVERY_VERSION {
            return Err("unsupported LAN discovery version");
        }
        if bytes[9] != 0 {
            return Err("non-zero reserved LAN discovery byte");
        }

        let body = &bytes[..bytes.len() - 4];
        let want_crc = u32::from_le_bytes([
            bytes[bytes.len() - 4],
            bytes[bytes.len() - 3],
            bytes[bytes.len() - 2],
            bytes[bytes.len() - 1],
        ]);
        if crc32_ieee(body) != want_crc {
            return Err("LAN discovery CRC32 mismatch");
        }

        let flags = body[10];
        if (flags & !0x1F) != 0 {
            return Err("corrupt LAN discovery flags byte");
        }
        let default_ttl_sec = u32::from_le_bytes([body[11], body[12], body[13], body[14]]);
        if !(MIN_TTL_SEC..=MAX_TTL_SEC).contains(&default_ttl_sec) {
            return Err("LAN discovery TTL out of bounds");
        }
        let bcast_mask = u16::from_le_bytes([body[15], body[16]]);
        let usb_mask = u16::from_le_bytes([body[17], body[18]]);
        if (bcast_mask & !0x007F) != 0 || (usb_mask & !0x007F) != 0 {
            return Err("corrupt LAN service mask");
        }

        let pin_count = body[19] as usize;
        if pin_count > MAX_PINNED_PEERS {
            return Err("pinned peer count exceeds limit");
        }
        if body.len() != 20 + pin_count * PINNED_RECORD_BYTES {
            return Err("LAN discovery trailing byte mismatch");
        }

        let mut cursor = 20usize;
        let mut pinned_peers = Vec::with_capacity(pin_count);
        for _ in 0..pin_count {
            let rec = &body[cursor..cursor + PINNED_RECORD_BYTES];
            cursor += PINNED_RECORD_BYTES;
            let len = rec[0] as usize;
            if !(1..=MAX_PEER_ID_LEN).contains(&len) {
                return Err("corrupt pinned peer id length");
            }
            let raw_id = &rec[1..1 + MAX_PEER_ID_LEN];
            if raw_id[len..].iter().any(|&b| b != 0) {
                return Err("non-zero peer id padding");
            }
            let s = core::str::from_utf8(&raw_id[..len]).map_err(|_| "invalid UTF-8 in peer id")?;
            let peer_id = PeerId::parse(s)?;
            if pinned_peers
                .iter()
                .any(|p: &PinnedPeer| p.peer_id == peer_id)
            {
                return Err("duplicate pinned peer id");
            }
            let mut fingerprint = [0u8; 32];
            fingerprint.copy_from_slice(&rec[49..81]);
            if fingerprint == [0u8; 32] {
                return Err("all-zero pinned fingerprint");
            }
            let svc_raw = u16::from_le_bytes([rec[81], rec[82]]);
            if (svc_raw & !0x007F) != 0 {
                return Err("corrupt pinned service mask");
            }
            pinned_peers.push(PinnedPeer {
                peer_id,
                fingerprint,
                allowed_services: ServiceMask(svc_raw),
            });
        }

        Ok(Self {
            policy: DiscoveryPolicy {
                discovery_enabled: (flags & 0x01) != 0,
                airgap_enabled: (flags & 0x02) != 0,
                default_ttl_sec,
                suppress_sensitive_on_lock_screen: (flags & 0x04) != 0,
                allow_paired_vr_on_lock_screen: (flags & 0x08) != 0,
                allow_untrusted_wifi_ingest: (flags & 0x10) != 0,
                broadcast_services: ServiceMask(bcast_mask),
                usb_isolated_opt_in_services: ServiceMask(usb_mask),
            },
            pinned_peers,
        })
    }

    /// Decodes persisted bytes or resets fail-closed to defaults alongside the failure cause.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, Option<&'static str>) {
        match Self::decode(bytes) {
            Ok(cfg) => (cfg, None),
            Err(err) => (Self::default(), Some(err)),
        }
    }
}

/// Runs a concise selftest exercising MITM fingerprint-pinning, public Wi-Fi/airgap blocking,
/// LAN IPv4 validation, and `CRNLAN01` corruption rejection.
pub fn run_selftest() -> (bool, String) {
    let mut engine = LanDiscoveryEngine::new(DiscoveryPolicy::default());
    let vr_id = PeerId::parse("quest3-hmd.local").unwrap();
    let pin_fp = [0xA7u8; 32];
    let _ = engine.pair_trusted_peer(vr_id, pin_fp, ServiceMask::ALL);

    let ok_ing = engine.ingest_announcement(
        &LanAnnouncement {
            raw_peer_id: "quest3-hmd.local",
            raw_label: "Living Room Quest 3",
            service: LanServiceKind::VrDisplayHost,
            ipv4: [192, 168, 1, 44],
            port: 9943,
            fingerprint: pin_fp,
            iface_trust: InterfaceTrustLevel::TrustedHomeLan,
            ttl_sec: 120,
        },
        1_000,
    );
    let mitm_ing = engine.ingest_announcement(
        &LanAnnouncement {
            raw_peer_id: "quest3-hmd.local",
            raw_label: "Spoofed Quest 3",
            service: LanServiceKind::VrDisplayHost,
            ipv4: [192, 168, 1, 250],
            port: 9943,
            fingerprint: [0x11u8; 32],
            iface_trust: InterfaceTrustLevel::TrustedHomeLan,
            ttl_sec: 120,
        },
        2_000,
    );
    let wifi_blocked = engine.evaluate_broadcast(
        InterfaceTrustLevel::UntrustedPublicWifi,
        LanServiceKind::VrDisplayHost,
        false,
        false,
    ) == BroadcastDecision::UntrustedNetworkBlocked;
    let airgap_blocked = engine.evaluate_broadcast(
        InterfaceTrustLevel::TrustedHomeLan,
        LanServiceKind::VrDisplayHost,
        true,
        false,
    ) == BroadcastDecision::AirgapActive;

    let cfg = engine.export_config();
    let mut encoded = cfg.encode().unwrap_or_default();
    let crc_ok = LanDiscoveryConfig::decode(&encoded).is_ok();
    if let Some(last) = encoded.last_mut() {
        *last ^= 0x55;
    }
    let tamper_rejected = LanDiscoveryConfig::decode(&encoded).is_err();

    let passed = matches!(
        ok_ing,
        IngestDecision::Accepted {
            trust_state: PeerTrustState::PinnedTrusted,
            ..
        }
    ) && matches!(
        mitm_ing,
        IngestDecision::Rejected(IngestRejectReason::FingerprintMismatchAlert)
    ) && wifi_blocked
        && airgap_blocked
        && crc_ok
        && tamper_rejected;

    let json = format!(
        "{{\"ok\":{passed},\"passed\":{passed},\"pinned_ok\":{},\"mitm_rejected\":{},\"wifi_blocked\":{wifi_blocked},\"airgap_blocked\":{airgap_blocked},\"crnlan01_ok\":{crc_ok},\"corrupt_rejected\":{tamper_rejected}}}\n",
        matches!(ok_ing, IngestDecision::Accepted { .. }),
        matches!(
            mitm_ing,
            IngestDecision::Rejected(IngestRejectReason::FingerprintMismatchAlert)
        )
    );
    (passed, json)
}

#[inline]
const fn is_bidi_or_invisible(ch: char) -> bool {
    matches!(
        ch as u32,
        0x061C | 0x200E..=0x200F | 0x202A..=0x202E | 0x2066..=0x2069 | 0xFEFF
    )
}

#[inline]
const fn clamp_u32(val: u32, lo: u32, hi: u32) -> u32 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}
