//! Per-container network firewall, host control-plane shield, RFC1918 LAN guard,
//! egress token-bucket rate limiter, active flow cap, and global airgap kill-switch.
//!
//! Enforces fail-closed packet filtering at the CranOS container network boundary with:
//! - Four per-container [`NetAccessMode`] profiles (`AirgappedOffline`,
//!   `InternetOnlyLanBlocked`, `AllowListedPeers`, `LanAndInternet`),
//! - Unconditional host control-plane isolation blocking container access to host IPs,
//!   loopback (`127.0.0.0/8`), and unspecified (`0.0.0.0/8`) on privileged CranOS control
//!   ports (`8080` HTTP API, `5900` VNC, and any registered host-admin port),
//! - Instant global airgap kill-switch dropping all container traffic with zero grace delay,
//! - Fixed-point per-container egress token-bucket throttling and pre-allocated active flow
//!   tracking with zero heap allocations on the packet evaluation hot path,
//! - Deterministic CRC32-authenticated binary policy codec (`CRNFWL01`) with fail-closed
//!   fallback on corruption and built-in deterministic self-test (`run_selftest`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::block_volume::crc32_ieee;

/// Binary magic header for persisted container network firewall policy blobs.
pub const POLICY_CODEC_MAGIC: [u8; 8] = *b"CRNFWL01";
/// Binary schema version for persisted container network firewall policy blobs.
pub const POLICY_CODEC_VERSION: u16 = 1;
/// Privileged CranOS host HTTP control API port protected unconditionally.
pub const HOST_HTTP_API_PORT: u16 = 8080;
/// Privileged CranOS host VNC display control port protected unconditionally.
pub const HOST_VNC_PORT: u16 = 5900;
/// Maximum number of containers tracked simultaneously by a firewall instance.
pub const MAX_CONTAINERS: usize = 64;
/// Maximum number of allow-list peer rules permitted per container profile.
pub const MAX_ALLOW_RULES_PER_CONTAINER: usize = 32;
/// Maximum number of registered host interface IPv4 addresses.
pub const MAX_HOST_IPS: usize = 16;
/// Maximum number of protected host control-plane ports.
pub const MAX_HOST_CONTROL_PORTS: usize = 32;
/// Maximum concurrent tracked flows allowed for any single container.
pub const MAX_TRACKED_FLOWS_PER_CONTAINER: usize = 256;
/// Default idle timeout in microseconds before a tracked flow slot is reclaimed.
pub const DEFAULT_FLOW_IDLE_TIMEOUT_US: u64 = 60_000_000;

const FLAG_GLOBAL_AIRGAP: u16 = 1 << 0;
const MICROS_PER_SECOND: u128 = 1_000_000;

/// Unique non-zero identifier for an isolated CranOS container.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerId(pub u32);

/// IPv4 address value used in firewall policies and packet metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ipv4Addr(pub [u8; 4]);

impl Ipv4Addr {
    /// Constructs an IPv4 address from four octets.
    pub const fn new(a: u8, b: u8, c: u8, d: u8) -> Self {
        Self([a, b, c, d])
    }

    /// Constructs an IPv4 address from a big-endian `u32`.
    pub const fn from_u32(bits: u32) -> Self {
        Self(bits.to_be_bytes())
    }

    /// Returns the big-endian `u32` representation of the address.
    pub const fn to_u32(self) -> u32 {
        u32::from_be_bytes(self.0)
    }

    /// Returns the raw four octets.
    pub const fn octets(self) -> [u8; 4] {
        self.0
    }

    /// Returns `true` if the address falls in `0.0.0.0/8`.
    pub const fn is_unspecified(self) -> bool {
        self.0[0] == 0
    }

    /// Returns `true` if the address falls in `127.0.0.0/8`.
    pub const fn is_loopback(self) -> bool {
        self.0[0] == 127
    }

    /// Returns `true` if the address falls in RFC1918 private ranges
    /// (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`).
    pub const fn is_rfc1918(self) -> bool {
        let [a, b, _, _] = self.0;
        a == 10 || (a == 172 && b >= 16 && b <= 31) || (a == 192 && b == 168)
    }

    /// Returns `true` if the address falls in RFC6598 CGNAT (`100.64.0.0/10`).
    pub const fn is_cgnat(self) -> bool {
        let [a, b, _, _] = self.0;
        a == 100 && b >= 64 && b <= 127
    }

    /// Returns `true` if the address falls in RFC3927 link-local (`169.254.0.0/16`).
    pub const fn is_link_local(self) -> bool {
        self.0[0] == 169 && self.0[1] == 254
    }

    /// Returns `true` if the address falls in multicast (`224.0.0.0/4`).
    pub const fn is_multicast(self) -> bool {
        self.0[0] >= 224 && self.0[0] <= 239
    }

    /// Returns `true` if the address is the limited broadcast address (`255.255.255.255`).
    pub const fn is_broadcast(self) -> bool {
        self.0[0] == 255 && self.0[1] == 255 && self.0[2] == 255 && self.0[3] == 255
    }

    /// Classifies the IPv4 address into its routing and isolation scope.
    pub const fn scope(self) -> AddressScope {
        if self.is_unspecified() {
            AddressScope::Unspecified
        } else if self.is_loopback() {
            AddressScope::Loopback
        } else if self.is_rfc1918() {
            AddressScope::Rfc1918Private
        } else if self.is_cgnat() {
            AddressScope::Cgnat
        } else if self.is_link_local() {
            AddressScope::LinkLocal
        } else if self.is_multicast() {
            AddressScope::Multicast
        } else if self.is_broadcast() {
            AddressScope::Broadcast
        } else if self.0[0] >= 240 {
            AddressScope::Reserved
        } else {
            AddressScope::PublicRoutable
        }
    }
}

impl From<[u8; 4]> for Ipv4Addr {
    fn from(octets: [u8; 4]) -> Self {
        Self(octets)
    }
}

impl From<core::net::Ipv4Addr> for Ipv4Addr {
    fn from(addr: core::net::Ipv4Addr) -> Self {
        Self(addr.octets())
    }
}

impl fmt::Display for Ipv4Addr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}.{}", self.0[0], self.0[1], self.0[2], self.0[3])
    }
}

/// Classification of an IPv4 address for RFC1918 and non-public LAN filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddressScope {
    /// Publicly routable unicast IPv4 space.
    PublicRoutable,
    /// RFC1918 private LAN space (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`).
    Rfc1918Private,
    /// Shared Carrier-Grade NAT space (`100.64.0.0/10`).
    Cgnat,
    /// Link-local space (`169.254.0.0/16`).
    LinkLocal,
    /// Host loopback space (`127.0.0.0/8`).
    Loopback,
    /// Unspecified network space (`0.0.0.0/8`).
    Unspecified,
    /// IPv4 multicast space (`224.0.0.0/4`).
    Multicast,
    /// Limited broadcast address (`255.255.255.255`).
    Broadcast,
    /// Future/reserved Class E address space (`240.0.0.0/4` excluding broadcast).
    Reserved,
}

/// Validated IPv4 CIDR prefix block (`network/prefix_len`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ipv4Cidr {
    network: Ipv4Addr,
    prefix_len: u8,
}

impl Ipv4Cidr {
    /// Constructs a canonicalized IPv4 CIDR prefix, clearing host bits below `prefix_len`.
    pub fn new(network: Ipv4Addr, prefix_len: u8) -> Result<Self, FirewallError> {
        if prefix_len > 32 {
            return Err(FirewallError::InvalidCidrPrefix(prefix_len));
        }
        let mask = prefix_mask(prefix_len);
        let canonical = Ipv4Addr::from_u32(network.to_u32() & mask);
        Ok(Self {
            network: canonical,
            prefix_len,
        })
    }

    /// Constructs a `/32` host CIDR matching a single IPv4 address.
    pub const fn host(ip: Ipv4Addr) -> Self {
        Self {
            network: ip,
            prefix_len: 32,
        }
    }

    /// Returns the canonicalized network base address.
    pub const fn network(self) -> Ipv4Addr {
        self.network
    }

    /// Returns the prefix length in bits (`0..=32`).
    pub const fn prefix_len(self) -> u8 {
        self.prefix_len
    }

    /// Returns `true` if `ip` lies within this CIDR block.
    pub const fn contains(self, ip: Ipv4Addr) -> bool {
        let mask = prefix_mask(self.prefix_len);
        (ip.to_u32() & mask) == (self.network.to_u32() & mask)
    }
}

const fn prefix_mask(prefix_len: u8) -> u32 {
    if prefix_len == 0 {
        0
    } else if prefix_len >= 32 {
        u32::MAX
    } else {
        !0u32 << (32 - prefix_len)
    }
}

/// Concrete transport protocol carried by a packet crossing the container boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PacketProto {
    /// Transmission Control Protocol.
    Tcp = 1,
    /// User Datagram Protocol.
    Udp = 2,
    /// Internet Control Message Protocol.
    Icmp = 3,
}

/// Transport protocol selector used inside an [`AllowRule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RuleProto {
    /// Matches any concrete [`PacketProto`].
    Any = 0,
    /// Matches TCP only.
    Tcp = 1,
    /// Matches UDP only.
    Udp = 2,
    /// Matches ICMP only.
    Icmp = 3,
}

impl RuleProto {
    /// Returns `true` when this selector matches the packet's transport protocol.
    pub const fn matches(self, proto: PacketProto) -> bool {
        match self {
            Self::Any => true,
            Self::Tcp => matches!(proto, PacketProto::Tcp),
            Self::Udp => matches!(proto, PacketProto::Udp),
            Self::Icmp => matches!(proto, PacketProto::Icmp),
        }
    }

    fn from_byte(raw: u8) -> Result<Self, FirewallError> {
        match raw {
            0 => Ok(Self::Any),
            1 => Ok(Self::Tcp),
            2 => Ok(Self::Udp),
            3 => Ok(Self::Icmp),
            _ => Err(FirewallError::MalformedCodec("invalid rule protocol")),
        }
    }
}

/// Inclusive transport port range (`start..=end`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PortRange {
    start: u16,
    end: u16,
}

impl PortRange {
    /// Constructs a validated inclusive port range where `start <= end`.
    pub fn new(start: u16, end: u16) -> Result<Self, FirewallError> {
        if start > end {
            return Err(FirewallError::InvalidPortRange { start, end });
        }
        Ok(Self { start, end })
    }

    /// Constructs a range matching a single port.
    pub const fn single(port: u16) -> Self {
        Self {
            start: port,
            end: port,
        }
    }

    /// Constructs a range matching every port (`0..=65535`).
    pub const fn any() -> Self {
        Self {
            start: 0,
            end: u16::MAX,
        }
    }

    /// Returns the lower bound port (inclusive).
    pub const fn start(self) -> u16 {
        self.start
    }

    /// Returns the upper bound port (inclusive).
    pub const fn end(self) -> u16 {
        self.end
    }

    /// Returns `true` if `port` lies within `start..=end`.
    pub const fn contains(self, port: u16) -> bool {
        port >= self.start && port <= self.end
    }
}

/// Explicit allow-list peer rule used under [`NetAccessMode::AllowListedPeers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AllowRule {
    /// Allowed peer IPv4 CIDR block.
    pub peer_cidr: Ipv4Cidr,
    /// Allowed transport protocol selector.
    pub proto: RuleProto,
    /// Allowed peer port range.
    pub peer_ports: PortRange,
}

impl AllowRule {
    /// Returns `true` if this rule permits communication with `(peer_ip, proto, peer_port)`.
    pub const fn matches(self, peer_ip: Ipv4Addr, proto: PacketProto, peer_port: u16) -> bool {
        self.peer_cidr.contains(peer_ip)
            && self.proto.matches(proto)
            && self.peer_ports.contains(peer_port)
    }
}

/// Per-container network access mode governing peer reachability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NetAccessMode {
    /// Unconditionally drops all egress and ingress traffic for this container.
    AirgappedOffline = 0,
    /// Permits public routable IPv4 peers only; drops RFC1918, CGNAT, link-local,
    /// loopback, unspecified, multicast, broadcast, and reserved addresses.
    InternetOnlyLanBlocked = 1,
    /// Default-deny except peers explicitly matched by `allow_rules` (still subordinate
    /// to global airgap, loopback guard, and host control-plane protection).
    AllowListedPeers = 2,
    /// Permits public and LAN peers while still unconditionally enforcing host
    /// control-plane isolation and host loopback boundary checks.
    LanAndInternet = 3,
}

impl NetAccessMode {
    fn from_byte(raw: u8) -> Result<Self, FirewallError> {
        match raw {
            0 => Ok(Self::AirgappedOffline),
            1 => Ok(Self::InternetOnlyLanBlocked),
            2 => Ok(Self::AllowListedPeers),
            3 => Ok(Self::LanAndInternet),
            _ => Err(FirewallError::MalformedCodec("invalid net access mode")),
        }
    }
}

/// Direction of a packet relative to a container's network boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PacketDirection {
    /// Traffic leaving the container toward the host or network.
    Egress,
    /// Traffic arriving from the network toward the container.
    Ingress,
}

/// Parsed packet metadata inspected by the container firewall hot path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketMeta {
    /// Direction of the packet relative to the container boundary.
    pub direction: PacketDirection,
    /// Concrete transport protocol.
    pub proto: PacketProto,
    /// Source IPv4 address.
    pub src_ip: Ipv4Addr,
    /// Source transport port (`0` for ICMP).
    pub src_port: u16,
    /// Destination IPv4 address.
    pub dst_ip: Ipv4Addr,
    /// Destination transport port (`0` for ICMP).
    pub dst_port: u16,
    /// Packet size in bytes charged against egress rate limits and byte counters.
    pub payload_bytes: u32,
}

impl PacketMeta {
    /// Constructs egress packet metadata leaving a container.
    pub const fn egress(
        proto: PacketProto,
        src_ip: Ipv4Addr,
        src_port: u16,
        dst_ip: Ipv4Addr,
        dst_port: u16,
        payload_bytes: u32,
    ) -> Self {
        Self {
            direction: PacketDirection::Egress,
            proto,
            src_ip,
            src_port,
            dst_ip,
            dst_port,
            payload_bytes,
        }
    }

    /// Constructs ingress packet metadata arriving at a container.
    pub const fn ingress(
        proto: PacketProto,
        src_ip: Ipv4Addr,
        src_port: u16,
        dst_ip: Ipv4Addr,
        dst_port: u16,
        payload_bytes: u32,
    ) -> Self {
        Self {
            direction: PacketDirection::Ingress,
            proto,
            src_ip,
            src_port,
            dst_ip,
            dst_port,
            payload_bytes,
        }
    }
}

/// Canonical flow identifier normalized across egress and ingress directions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FlowKey {
    /// Transport protocol.
    pub proto: PacketProto,
    /// Container-local transport port.
    pub local_port: u16,
    /// Remote peer IPv4 address.
    pub remote_ip: Ipv4Addr,
    /// Remote peer transport port.
    pub remote_port: u16,
}

impl FlowKey {
    /// Derives the canonical flow key from directional packet metadata.
    pub const fn from_packet(pkt: PacketMeta) -> Self {
        match pkt.direction {
            PacketDirection::Egress => Self {
                proto: pkt.proto,
                local_port: pkt.src_port,
                remote_ip: pkt.dst_ip,
                remote_port: pkt.dst_port,
            },
            PacketDirection::Ingress => Self {
                proto: pkt.proto,
                local_port: pkt.dst_port,
                remote_ip: pkt.src_ip,
                remote_port: pkt.src_port,
            },
        }
    }
}

/// Deterministic fixed-point token-bucket configuration for container egress bandwidth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenBucketConfig {
    /// Sustained egress rate ceiling in bytes per second (must be non-zero).
    pub bytes_per_sec: u64,
    /// Maximum burst capacity in bytes (must be non-zero).
    pub burst_bytes: u64,
}

/// Per-container egress rate-limiter and active flow-table cap configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EgressRateLimiterConfig {
    /// Optional fixed-point egress token bucket (`None` = unthrottled bandwidth).
    pub token_bucket: Option<TokenBucketConfig>,
    /// Maximum simultaneous active flows allowed (`1..=MAX_TRACKED_FLOWS_PER_CONTAINER`).
    pub max_active_flows: u16,
    /// Idle flow expiry window in microseconds (must be non-zero).
    pub flow_idle_timeout_us: u64,
}

impl Default for EgressRateLimiterConfig {
    fn default() -> Self {
        Self {
            token_bucket: None,
            max_active_flows: 64,
            flow_idle_timeout_us: DEFAULT_FLOW_IDLE_TIMEOUT_US,
        }
    }
}

/// Live deterministic fixed-point token-bucket rate limiter state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EgressRateLimiter {
    config: Option<TokenBucketConfig>,
    tokens_bytes: u64,
    remainder_byte_us: u64,
    last_refill_us: Option<u64>,
}

impl EgressRateLimiter {
    /// Initializes a rate limiter with a full burst bucket (or unlimited if `None`).
    pub fn new(config: Option<TokenBucketConfig>) -> Result<Self, FirewallError> {
        if let Some(cfg) = config
            && (cfg.bytes_per_sec == 0 || cfg.burst_bytes == 0)
        {
            return Err(FirewallError::InvalidRateLimit);
        }
        Ok(Self {
            config,
            tokens_bytes: config.map_or(0, |c| c.burst_bytes),
            remainder_byte_us: 0,
            last_refill_us: None,
        })
    }

    /// Returns the configured token-bucket parameters, if bandwidth throttling is enabled.
    pub const fn config(&self) -> Option<TokenBucketConfig> {
        self.config
    }

    /// Returns currently available whole-byte tokens (or `None` when unlimited).
    pub const fn available_bytes(&self) -> Option<u64> {
        if self.config.is_some() {
            Some(self.tokens_bytes)
        } else {
            None
        }
    }

    /// Refills accrued tokens up to `now_us` using exact fixed-point integer arithmetic.
    pub fn refill(&mut self, now_us: u64) {
        let Some(cfg) = self.config else {
            return;
        };
        let Some(last_us) = self.last_refill_us else {
            self.last_refill_us = Some(now_us);
            self.tokens_bytes = cfg.burst_bytes;
            self.remainder_byte_us = 0;
            return;
        };
        if now_us <= last_us {
            return;
        }
        let dt_us = now_us - last_us;
        let total_byte_us = u128::from(dt_us)
            .saturating_mul(u128::from(cfg.bytes_per_sec))
            .saturating_add(u128::from(self.remainder_byte_us));
        let added_bytes = (total_byte_us / MICROS_PER_SECOND).min(u128::from(u64::MAX)) as u64;
        let new_rem = (total_byte_us % MICROS_PER_SECOND) as u64;
        let new_tokens = self.tokens_bytes.saturating_add(added_bytes);
        if new_tokens >= cfg.burst_bytes {
            self.tokens_bytes = cfg.burst_bytes;
            self.remainder_byte_us = 0;
        } else {
            self.tokens_bytes = new_tokens;
            self.remainder_byte_us = new_rem;
        }
        self.last_refill_us = Some(now_us);
    }

    /// Returns `true` if `cost_bytes` can be charged at `now_us` without deducting yet.
    pub fn can_consume(&mut self, cost_bytes: u64, now_us: u64) -> bool {
        if self.config.is_none() {
            return true;
        }
        self.refill(now_us);
        self.tokens_bytes >= cost_bytes
    }

    /// Deducts `cost_bytes` after `can_consume` returned `true`.
    pub fn commit_consume(&mut self, cost_bytes: u64) {
        if self.config.is_some() {
            self.tokens_bytes = self.tokens_bytes.saturating_sub(cost_bytes);
        }
    }
}

/// Complete network isolation and rate-limit profile for a single container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainerNetProfile {
    /// Target container identifier (must be non-zero).
    pub container_id: ContainerId,
    /// Peer reachability access mode.
    pub mode: NetAccessMode,
    /// Explicit peer allow rules enforced under [`NetAccessMode::AllowListedPeers`].
    pub allow_rules: Vec<AllowRule>,
    /// Egress token-bucket and active flow-table cap configuration.
    pub rate_limit: EgressRateLimiterConfig,
}

impl ContainerNetProfile {
    /// Creates an airgapped offline profile with default flow limits.
    pub fn airgapped(container_id: ContainerId) -> Self {
        Self {
            container_id,
            mode: NetAccessMode::AirgappedOffline,
            allow_rules: Vec::new(),
            rate_limit: EgressRateLimiterConfig::default(),
        }
    }

    /// Creates an internet-only profile that blocks all private/LAN/non-public ranges.
    pub fn internet_only(container_id: ContainerId) -> Self {
        Self {
            container_id,
            mode: NetAccessMode::InternetOnlyLanBlocked,
            allow_rules: Vec::new(),
            rate_limit: EgressRateLimiterConfig::default(),
        }
    }

    /// Creates an allow-listed peers profile with explicit rules.
    pub fn allow_listed(container_id: ContainerId, allow_rules: Vec<AllowRule>) -> Self {
        Self {
            container_id,
            mode: NetAccessMode::AllowListedPeers,
            allow_rules,
            rate_limit: EgressRateLimiterConfig::default(),
        }
    }

    /// Creates a LAN-and-internet profile (still enforcing host control-plane protection).
    pub fn lan_and_internet(container_id: ContainerId) -> Self {
        Self {
            container_id,
            mode: NetAccessMode::LanAndInternet,
            allow_rules: Vec::new(),
            rate_limit: EgressRateLimiterConfig::default(),
        }
    }
}

/// Fail-closed reason why a packet was dropped at the container firewall boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DropReason {
    /// Global airgap kill-switch is active; all container traffic is dropped immediately.
    GlobalAirgapActive,
    /// Container is not registered in the firewall (default-deny).
    UnknownContainer,
    /// Packet direction did not match the invoked directional evaluator.
    DirectionMismatch,
    /// Container profile is configured as [`NetAccessMode::AirgappedOffline`].
    ContainerAirgapped,
    /// Packet targeted a host IP, loopback, or unspecified address on a protected CranOS
    /// control-plane port (such as `:8080` HTTP API or `:5900` VNC).
    HostControlPlaneProtected,
    /// Packet attempted to cross the container boundary toward host loopback (`127.0.0.0/8`)
    /// or unspecified (`0.0.0.0/8`) space.
    HostLoopbackBlocked,
    /// Container is in [`NetAccessMode::InternetOnlyLanBlocked`] and peer is non-public.
    NonPublicAddressBlocked(AddressScope),
    /// Container is in [`NetAccessMode::AllowListedPeers`] and no rule matched the peer.
    NotInAllowList,
    /// Container exceeded its active concurrent flow table ceiling.
    FlowLimitExceeded,
    /// Container exceeded its egress token-bucket rate limit.
    EgressRateLimited,
}

/// Result returned by packet evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PacketVerdict {
    /// Packet satisfied every security, access-mode, flow, and rate-limit policy check.
    Allow,
    /// Packet was dropped for the specified fail-closed reason.
    Drop(DropReason),
}

/// Fixed-size per-reason drop counters with zero heap allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DropCounters {
    /// Drops caused by global airgap kill-switch.
    pub global_airgap: u64,
    /// Drops caused by direction mismatch.
    pub direction_mismatch: u64,
    /// Drops caused by container `AirgappedOffline` mode.
    pub container_airgapped: u64,
    /// Drops caused by host control-plane protection (`:8080`, `:5900`, admin ports).
    pub host_control_plane: u64,
    /// Drops caused by host loopback/unspecified boundary guard.
    pub host_loopback: u64,
    /// Drops caused by RFC1918/CGNAT/link-local/multicast/broadcast LAN guard.
    pub non_public_address: u64,
    /// Drops caused by missing match in `AllowListedPeers`.
    pub not_in_allow_list: u64,
    /// Drops caused by active flow cap exhaustion.
    pub flow_limit: u64,
    /// Drops caused by egress token-bucket throttling.
    pub rate_limited: u64,
}

impl DropCounters {
    fn record(&mut self, reason: DropReason) {
        match reason {
            DropReason::GlobalAirgapActive => {
                self.global_airgap = self.global_airgap.saturating_add(1);
            }
            DropReason::UnknownContainer => {}
            DropReason::DirectionMismatch => {
                self.direction_mismatch = self.direction_mismatch.saturating_add(1);
            }
            DropReason::ContainerAirgapped => {
                self.container_airgapped = self.container_airgapped.saturating_add(1);
            }
            DropReason::HostControlPlaneProtected => {
                self.host_control_plane = self.host_control_plane.saturating_add(1);
            }
            DropReason::HostLoopbackBlocked => {
                self.host_loopback = self.host_loopback.saturating_add(1);
            }
            DropReason::NonPublicAddressBlocked(_) => {
                self.non_public_address = self.non_public_address.saturating_add(1);
            }
            DropReason::NotInAllowList => {
                self.not_in_allow_list = self.not_in_allow_list.saturating_add(1);
            }
            DropReason::FlowLimitExceeded => {
                self.flow_limit = self.flow_limit.saturating_add(1);
            }
            DropReason::EgressRateLimited => {
                self.rate_limited = self.rate_limited.saturating_add(1);
            }
        }
    }
}

/// Traffic and drop statistics recorded for a registered container.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContainerNetCounters {
    /// Total packets allowed across the container boundary.
    pub allowed_packets: u64,
    /// Total bytes allowed across the container boundary.
    pub allowed_bytes: u64,
    /// Total packets dropped across the container boundary.
    pub dropped_packets: u64,
    /// Total bytes dropped across the container boundary.
    pub dropped_bytes: u64,
    /// Per-reason drop breakdown.
    pub drop_reasons: DropCounters,
}

/// Errors returned during firewall configuration, registration, or codec decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FirewallError {
    /// Container identifier was zero.
    InvalidContainerId,
    /// CIDR prefix length exceeded 32 bits.
    InvalidCidrPrefix(u8),
    /// Port range had `start > end`.
    InvalidPortRange {
        /// Supplied start port.
        start: u16,
        /// Supplied end port.
        end: u16,
    },
    /// Token bucket rate or burst was zero.
    InvalidRateLimit,
    /// Flow cap was zero or exceeded [`MAX_TRACKED_FLOWS_PER_CONTAINER`], or timeout was zero.
    InvalidFlowConfig,
    /// Container allow-list exceeded [`MAX_ALLOW_RULES_PER_CONTAINER`].
    TooManyAllowRules,
    /// Registered container count reached [`MAX_CONTAINERS`].
    TooManyContainers,
    /// Registered host IP count reached [`MAX_HOST_IPS`].
    TooManyHostIps,
    /// Registered host control-plane port count reached [`MAX_HOST_CONTROL_PORTS`].
    TooManyHostControlPorts,
    /// Attempted to register a protected port of `0` or remove a mandatory core port.
    ProtectedPortImmutable(u16),
    /// Persisted policy payload failed magic, version, CRC32, length, or semantic checks.
    MalformedCodec(&'static str),
}

impl fmt::Display for FirewallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidContainerId => write!(f, "container id must be non-zero"),
            Self::InvalidCidrPrefix(bits) => write!(f, "invalid IPv4 CIDR prefix length {bits}"),
            Self::InvalidPortRange { start, end } => {
                write!(f, "invalid port range {start}..={end}")
            }
            Self::InvalidRateLimit => write!(f, "token bucket rate and burst must be non-zero"),
            Self::InvalidFlowConfig => write!(f, "invalid active flow limit or idle timeout"),
            Self::TooManyAllowRules => write!(f, "allow rule count exceeds maximum"),
            Self::TooManyContainers => write!(f, "container count exceeds maximum"),
            Self::TooManyHostIps => write!(f, "host IP count exceeds maximum"),
            Self::TooManyHostControlPorts => write!(f, "host control port count exceeds maximum"),
            Self::ProtectedPortImmutable(port) => {
                write!(f, "host control port {port} is invalid or mandatory")
            }
            Self::MalformedCodec(msg) => write!(f, "malformed CRNFWL01 policy: {msg}"),
        }
    }
}

impl core::error::Error for FirewallError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActiveFlow {
    key: FlowKey,
    last_seen_us: u64,
}

#[inline]
fn hash_flow_key(key: FlowKey) -> usize {
    let x = (u64::from(key.remote_ip.to_u32()) << 32)
        | (u64::from(key.local_port) << 16)
        | u64::from(key.remote_port) ^ (u64::from(key.proto as u8) << 48);
    let mut h = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    (h ^ (h >> 31)) as usize
}

#[derive(Clone, Debug)]
struct ContainerSlot {
    profile: ContainerNetProfile,
    limiter: EgressRateLimiter,
    flow_cap: u16,
    flows: Vec<ActiveFlow>,
    buckets: Vec<u16>,
    min_last_seen_us: u64,
    counters: ContainerNetCounters,
}

impl ContainerSlot {
    fn new(
        profile: ContainerNetProfile,
        limiter: EgressRateLimiter,
        flow_cap: usize,
        counters: ContainerNetCounters,
    ) -> Self {
        let bucket_len = (flow_cap * 2).next_power_of_two().max(8);
        Self {
            profile,
            limiter,
            flow_cap: flow_cap as u16,
            flows: Vec::with_capacity(flow_cap),
            buckets: vec![0; bucket_len],
            min_last_seen_us: u64::MAX,
            counters,
        }
    }

    fn reset(&mut self, profile: ContainerNetProfile, limiter: EgressRateLimiter, flow_cap: usize) {
        let bucket_len = (flow_cap * 2).next_power_of_two().max(8);
        self.profile = profile;
        self.limiter = limiter;
        self.flow_cap = flow_cap as u16;
        self.flows.clear();
        if self.flows.capacity() < flow_cap {
            self.flows.reserve(flow_cap - self.flows.len());
        }
        self.buckets.clear();
        self.buckets.resize(bucket_len, 0);
        self.min_last_seen_us = u64::MAX;
    }

    #[inline]
    fn find_flow_bucket(&self, key: FlowKey) -> (usize, Option<usize>) {
        let mask = self.buckets.len() - 1;
        let mut pos = hash_flow_key(key) & mask;
        loop {
            let slot = self.buckets[pos];
            if slot == 0 {
                return (pos, None);
            }
            let idx = (slot - 1) as usize;
            if self.flows[idx].key == key {
                return (pos, Some(idx));
            }
            pos = (pos + 1) & mask;
        }
    }

    fn erase_flow_at(&mut self, flow_idx: usize, bucket_pos: usize) {
        let mask = self.buckets.len() - 1;
        let mut hole = bucket_pos;
        let mut scan = (hole + 1) & mask;
        while self.buckets[scan] != 0 {
            let entry_idx = (self.buckets[scan] - 1) as usize;
            let home = hash_flow_key(self.flows[entry_idx].key) & mask;
            if (hole.wrapping_sub(home) & mask) < (scan.wrapping_sub(home) & mask) {
                self.buckets[hole] = self.buckets[scan];
                hole = scan;
            }
            scan = (scan + 1) & mask;
        }
        self.buckets[hole] = 0;

        let last_idx = self.flows.len() - 1;
        self.flows.swap_remove(flow_idx);
        if flow_idx < last_idx {
            let moved_key = self.flows[flow_idx].key;
            let old_tag = (last_idx + 1) as u16;
            let new_tag = (flow_idx + 1) as u16;
            let mut p = hash_flow_key(moved_key) & mask;
            while self.buckets[p] != old_tag {
                p = (p + 1) & mask;
            }
            self.buckets[p] = new_tag;
        }
        if self.flows.is_empty() {
            self.min_last_seen_us = u64::MAX;
        }
    }

    #[cold]
    fn sweep_expired(&mut self, now_us: u64) {
        let idle = self.profile.rate_limit.flow_idle_timeout_us;
        let mut i = 0usize;
        let mut new_min = u64::MAX;
        while i < self.flows.len() {
            let last_seen = self.flows[i].last_seen_us;
            if now_us.saturating_sub(last_seen) >= idle {
                let (bpos, _) = self.find_flow_bucket(self.flows[i].key);
                self.erase_flow_at(i, bpos);
            } else {
                new_min = new_min.min(last_seen);
                i += 1;
            }
        }
        self.min_last_seen_us = new_min;
    }
}

/// Fail-closed per-container network firewall with host control-plane isolation,
/// RFC1918 LAN guard, egress rate-limiting, flow caps, and global airgap kill-switch.
#[derive(Clone, Debug)]
pub struct ContainerNetFirewall {
    global_airgap: bool,
    host_ips: Vec<Ipv4Addr>,
    protected_host_ports: Vec<u16>,
    containers: Vec<ContainerSlot>,
    container_index: Vec<(ContainerId, u16)>,
    unknown_container_drops: u64,
    global_airgap_drops: u64,
}

impl Default for ContainerNetFirewall {
    fn default() -> Self {
        Self::new()
    }
}

impl ContainerNetFirewall {
    /// Creates a new fail-closed firewall with mandatory host control ports (`8080`, `5900`)
    /// protected and zero registered containers.
    pub fn new() -> Self {
        Self {
            global_airgap: false,
            host_ips: Vec::new(),
            protected_host_ports: vec![HOST_HTTP_API_PORT, HOST_VNC_PORT],
            containers: Vec::new(),
            container_index: Vec::new(),
            unknown_container_drops: 0,
            global_airgap_drops: 0,
        }
    }

    #[inline]
    fn slot_index(&self, container_id: ContainerId) -> Option<usize> {
        self.container_index
            .binary_search_by_key(&container_id, |&(id, _)| id)
            .ok()
            .map(|pos| usize::from(self.container_index[pos].1))
    }

    /// Returns whether the global airgap kill-switch is currently active.
    pub const fn is_global_airgap(&self) -> bool {
        self.global_airgap
    }

    /// Toggles the global airgap kill-switch immediately with zero grace delay.
    pub fn set_global_airgap(&mut self, enabled: bool) {
        self.global_airgap = enabled;
    }

    /// Registers a host interface IPv4 address protected by the host control-plane shield.
    pub fn add_host_ip(&mut self, ip: Ipv4Addr) -> Result<(), FirewallError> {
        if self.host_ips.contains(&ip) {
            return Ok(());
        }
        if self.host_ips.len() >= MAX_HOST_IPS {
            return Err(FirewallError::TooManyHostIps);
        }
        self.host_ips.push(ip);
        Ok(())
    }

    /// Removes a previously registered host interface IPv4 address.
    pub fn remove_host_ip(&mut self, ip: Ipv4Addr) -> bool {
        if let Some(pos) = self.host_ips.iter().position(|&x| x == ip) {
            self.host_ips.swap_remove(pos);
            true
        } else {
            false
        }
    }

    /// Returns the registered host interface IPv4 addresses.
    pub fn host_ips(&self) -> &[Ipv4Addr] {
        &self.host_ips
    }

    /// Registers an additional privileged host-admin port to shield unconditionally.
    pub fn add_protected_host_port(&mut self, port: u16) -> Result<(), FirewallError> {
        if port == 0 {
            return Err(FirewallError::ProtectedPortImmutable(port));
        }
        if self.protected_host_ports.contains(&port) {
            return Ok(());
        }
        if self.protected_host_ports.len() >= MAX_HOST_CONTROL_PORTS {
            return Err(FirewallError::TooManyHostControlPorts);
        }
        self.protected_host_ports.push(port);
        Ok(())
    }

    /// Removes a non-mandatory protected host port; refuses removal of `8080` and `5900`.
    pub fn remove_protected_host_port(&mut self, port: u16) -> Result<bool, FirewallError> {
        if port == HOST_HTTP_API_PORT || port == HOST_VNC_PORT {
            return Err(FirewallError::ProtectedPortImmutable(port));
        }
        if let Some(pos) = self.protected_host_ports.iter().position(|&p| p == port) {
            self.protected_host_ports.swap_remove(pos);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Returns all currently protected host control-plane ports.
    pub fn protected_host_ports(&self) -> &[u16] {
        &self.protected_host_ports
    }

    /// Registers or replaces a container's network profile, pre-allocating its fixed flow table
    /// so packet evaluation never allocates on the hot path.
    pub fn upsert_container(&mut self, profile: ContainerNetProfile) -> Result<(), FirewallError> {
        validate_profile(&profile)?;
        let limiter = EgressRateLimiter::new(profile.rate_limit.token_bucket)?;
        let flow_cap = usize::from(profile.rate_limit.max_active_flows);

        if let Some(slot_idx) = self.slot_index(profile.container_id) {
            self.containers[slot_idx].reset(profile, limiter, flow_cap);
            return Ok(());
        }

        if self.containers.len() >= MAX_CONTAINERS {
            return Err(FirewallError::TooManyContainers);
        }

        let cid = profile.container_id;
        let slot_idx = self.containers.len() as u16;
        self.containers.push(ContainerSlot::new(
            profile,
            limiter,
            flow_cap,
            ContainerNetCounters::default(),
        ));
        let idx_pos = self
            .container_index
            .binary_search_by_key(&cid, |&(id, _)| id)
            .expect_err("new container id must not exist in index");
        self.container_index.insert(idx_pos, (cid, slot_idx));
        Ok(())
    }

    /// Removes a container from the firewall, reverting any future packets for that ID to
    /// fail-closed [`DropReason::UnknownContainer`].
    pub fn remove_container(&mut self, container_id: ContainerId) -> bool {
        let Ok(idx_pos) = self
            .container_index
            .binary_search_by_key(&container_id, |&(id, _)| id)
        else {
            return false;
        };
        let slot_idx = usize::from(self.container_index.remove(idx_pos).1);
        let last_slot = self.containers.len() - 1;
        self.containers.swap_remove(slot_idx);
        if slot_idx < last_slot {
            let moved_id = self.containers[slot_idx].profile.container_id;
            if let Ok(moved_pos) = self
                .container_index
                .binary_search_by_key(&moved_id, |&(id, _)| id)
            {
                self.container_index[moved_pos].1 = slot_idx as u16;
            }
        }
        true
    }

    /// Returns the number of registered containers.
    pub fn container_count(&self) -> usize {
        self.containers.len()
    }

    /// Returns the active profile for `container_id`, if registered.
    pub fn profile(&self, container_id: ContainerId) -> Option<&ContainerNetProfile> {
        self.slot_index(container_id)
            .map(|idx| &self.containers[idx].profile)
    }

    /// Returns traffic and drop counters for `container_id`, if registered.
    pub fn counters(&self, container_id: ContainerId) -> Option<ContainerNetCounters> {
        self.slot_index(container_id)
            .map(|idx| self.containers[idx].counters)
    }

    /// Returns the total count of packets dropped because the container ID was unregistered.
    pub const fn unknown_container_drops(&self) -> u64 {
        self.unknown_container_drops
    }

    /// Returns the total count of packets dropped while the global airgap kill-switch was active.
    pub const fn global_airgap_drops(&self) -> u64 {
        self.global_airgap_drops
    }

    /// Returns the number of currently occupied active flow slots for `container_id`.
    pub fn active_flow_count(&self, container_id: ContainerId) -> Option<usize> {
        self.slot_index(container_id)
            .map(|idx| self.containers[idx].flows.len())
    }

    /// Explicitly removes a tracked flow from `container_id`'s flow table.
    pub fn close_flow(&mut self, container_id: ContainerId, key: FlowKey) -> bool {
        let Some(slot_idx) = self.slot_index(container_id) else {
            return false;
        };
        let slot = &mut self.containers[slot_idx];
        let (bpos, found) = slot.find_flow_bucket(key);
        if let Some(flow_idx) = found {
            slot.erase_flow_at(flow_idx, bpos);
            true
        } else {
            false
        }
    }

    /// Evaluates an egress packet leaving `container_id` at timestamp `now_us` with zero heap
    /// allocations on the hot path.
    pub fn evaluate_egress(
        &mut self,
        container_id: ContainerId,
        pkt: PacketMeta,
        now_us: u64,
    ) -> PacketVerdict {
        if pkt.direction != PacketDirection::Egress {
            return self.record_drop(container_id, pkt, DropReason::DirectionMismatch);
        }
        self.evaluate_packet(container_id, pkt, now_us)
    }

    /// Evaluates an ingress packet entering `container_id` at timestamp `now_us` with zero heap
    /// allocations on the hot path.
    pub fn evaluate_ingress(
        &mut self,
        container_id: ContainerId,
        pkt: PacketMeta,
        now_us: u64,
    ) -> PacketVerdict {
        if pkt.direction != PacketDirection::Ingress {
            return self.record_drop(container_id, pkt, DropReason::DirectionMismatch);
        }
        self.evaluate_packet(container_id, pkt, now_us)
    }

    /// Evaluates any egress or ingress packet for `container_id` at timestamp `now_us` with
    /// zero heap allocations.
    pub fn evaluate_packet(
        &mut self,
        container_id: ContainerId,
        pkt: PacketMeta,
        now_us: u64,
    ) -> PacketVerdict {
        if self.global_airgap {
            self.global_airgap_drops = self.global_airgap_drops.saturating_add(1);
            return self.record_drop(container_id, pkt, DropReason::GlobalAirgapActive);
        }

        let Some(slot_idx) = self.slot_index(container_id) else {
            self.unknown_container_drops = self.unknown_container_drops.saturating_add(1);
            return PacketVerdict::Drop(DropReason::UnknownContainer);
        };

        let mode = self.containers[slot_idx].profile.mode;
        if mode == NetAccessMode::AirgappedOffline {
            return self.record_slot_drop(slot_idx, pkt, DropReason::ContainerAirgapped);
        }

        let (peer_ip, peer_port) = match pkt.direction {
            PacketDirection::Egress => (pkt.dst_ip, pkt.dst_port),
            PacketDirection::Ingress => (pkt.src_ip, pkt.src_port),
        };

        if self.is_host_control_plane_target(peer_ip, peer_port) {
            return self.record_slot_drop(slot_idx, pkt, DropReason::HostControlPlaneProtected);
        }

        match mode {
            NetAccessMode::AirgappedOffline => unreachable!(),
            NetAccessMode::InternetOnlyLanBlocked => {
                let scope = peer_ip.scope();
                if scope != AddressScope::PublicRoutable {
                    return self.record_slot_drop(
                        slot_idx,
                        pkt,
                        DropReason::NonPublicAddressBlocked(scope),
                    );
                }
            }
            NetAccessMode::AllowListedPeers => {
                if peer_ip.is_loopback() || peer_ip.is_unspecified() {
                    return self.record_slot_drop(slot_idx, pkt, DropReason::HostLoopbackBlocked);
                }
                let matched = self.containers[slot_idx]
                    .profile
                    .allow_rules
                    .iter()
                    .any(|rule| rule.matches(peer_ip, pkt.proto, peer_port));
                if !matched {
                    return self.record_slot_drop(slot_idx, pkt, DropReason::NotInAllowList);
                }
            }
            NetAccessMode::LanAndInternet => {
                if peer_ip.is_loopback() || peer_ip.is_unspecified() {
                    return self.record_slot_drop(slot_idx, pkt, DropReason::HostLoopbackBlocked);
                }
            }
        }

        let flow_key = FlowKey::from_packet(pkt);
        let slot = &mut self.containers[slot_idx];
        let idle_timeout_us = slot.profile.rate_limit.flow_idle_timeout_us;
        if !slot.flows.is_empty() && now_us.saturating_sub(slot.min_last_seen_us) >= idle_timeout_us
        {
            slot.sweep_expired(now_us);
        }

        let (bucket_pos, existing) = slot.find_flow_bucket(flow_key);
        if existing.is_none() && slot.flows.len() >= usize::from(slot.flow_cap) {
            return self.record_slot_drop(slot_idx, pkt, DropReason::FlowLimitExceeded);
        }

        if pkt.direction == PacketDirection::Egress {
            let cost_bytes = u64::from(pkt.payload_bytes).max(1);
            if !slot.limiter.can_consume(cost_bytes, now_us) {
                return self.record_slot_drop(slot_idx, pkt, DropReason::EgressRateLimited);
            }
            slot.limiter.commit_consume(cost_bytes);
        }

        if let Some(idx) = existing {
            slot.flows[idx].last_seen_us = now_us;
        } else {
            let idx = slot.flows.len();
            slot.flows.push(ActiveFlow {
                key: flow_key,
                last_seen_us: now_us,
            });
            slot.buckets[bucket_pos] = (idx + 1) as u16;
        }
        slot.min_last_seen_us = slot.min_last_seen_us.min(now_us);
        slot.counters.allowed_packets = slot.counters.allowed_packets.saturating_add(1);
        slot.counters.allowed_bytes = slot
            .counters
            .allowed_bytes
            .saturating_add(u64::from(pkt.payload_bytes));
        PacketVerdict::Allow
    }

    #[inline]
    fn is_host_control_plane_target(&self, ip: Ipv4Addr, port: u16) -> bool {
        let is_protected_port = port == HOST_HTTP_API_PORT
            || port == HOST_VNC_PORT
            || self
                .protected_host_ports
                .get(2..)
                .is_some_and(|extra| extra.contains(&port));
        if !is_protected_port {
            return false;
        }
        ip.is_loopback() || ip.is_unspecified() || self.host_ips.contains(&ip)
    }

    fn record_drop(
        &mut self,
        container_id: ContainerId,
        pkt: PacketMeta,
        reason: DropReason,
    ) -> PacketVerdict {
        if let Some(slot_idx) = self.slot_index(container_id) {
            self.record_slot_drop(slot_idx, pkt, reason)
        } else {
            if reason == DropReason::UnknownContainer {
                self.unknown_container_drops = self.unknown_container_drops.saturating_add(1);
            }
            PacketVerdict::Drop(reason)
        }
    }

    fn record_slot_drop(
        &mut self,
        slot_idx: usize,
        pkt: PacketMeta,
        reason: DropReason,
    ) -> PacketVerdict {
        let counters = &mut self.containers[slot_idx].counters;
        counters.dropped_packets = counters.dropped_packets.saturating_add(1);
        counters.dropped_bytes = counters
            .dropped_bytes
            .saturating_add(u64::from(pkt.payload_bytes));
        counters.drop_reasons.record(reason);
        PacketVerdict::Drop(reason)
    }

    /// Returns the exact encoded `CRNFWL01` payload size in bytes.
    pub fn encoded_len(&self) -> usize {
        let mut len = 18 + self.host_ips.len() * 4 + self.protected_host_ports.len() * 2 + 4;
        for slot in &self.containers {
            len += 34 + slot.profile.allow_rules.len() * 10;
        }
        len
    }

    /// Appends the deterministic CRC32-authenticated `CRNFWL01` policy payload into `out`.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(self.encoded_len());
        out.extend_from_slice(&POLICY_CODEC_MAGIC);
        out.extend_from_slice(&POLICY_CODEC_VERSION.to_le_bytes());
        let flags: u16 = if self.global_airgap {
            FLAG_GLOBAL_AIRGAP
        } else {
            0
        };
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(self.host_ips.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.protected_host_ports.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.containers.len() as u16).to_le_bytes());

        for ip in &self.host_ips {
            out.extend_from_slice(&ip.octets());
        }
        for port in &self.protected_host_ports {
            out.extend_from_slice(&port.to_le_bytes());
        }
        for slot in &self.containers {
            let p = &slot.profile;
            out.extend_from_slice(&p.container_id.0.to_le_bytes());
            out.push(p.mode as u8);
            match p.rate_limit.token_bucket {
                Some(tb) => {
                    out.push(1);
                    out.extend_from_slice(&tb.bytes_per_sec.to_le_bytes());
                    out.extend_from_slice(&tb.burst_bytes.to_le_bytes());
                }
                None => {
                    out.push(0);
                    out.extend_from_slice(&0u64.to_le_bytes());
                    out.extend_from_slice(&0u64.to_le_bytes());
                }
            }
            out.extend_from_slice(&p.rate_limit.max_active_flows.to_le_bytes());
            out.extend_from_slice(&p.rate_limit.flow_idle_timeout_us.to_le_bytes());
            out.extend_from_slice(&(p.allow_rules.len() as u16).to_le_bytes());
            for rule in &p.allow_rules {
                out.extend_from_slice(&rule.peer_cidr.network().octets());
                out.push(rule.peer_cidr.prefix_len());
                out.push(rule.proto as u8);
                out.extend_from_slice(&rule.peer_ports.start().to_le_bytes());
                out.extend_from_slice(&rule.peer_ports.end().to_le_bytes());
            }
        }

        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
    }

    /// Encodes the full firewall policy configuration into a deterministic CRC32-authenticated
    /// `CRNFWL01` binary payload.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        self.encode_into(&mut out);
        out
    }

    /// Decodes and validates a `CRNFWL01` binary payload, failing closed on any bad magic,
    /// version, unknown flags, CRC32 mismatch, truncation, trailing garbage, or invalid config.
    pub fn decode(bytes: &[u8]) -> Result<Self, FirewallError> {
        if bytes.len() < 22 {
            return Err(FirewallError::MalformedCodec("buffer too short"));
        }
        let payload_len = bytes.len() - 4;
        let payload = &bytes[..payload_len];
        let expected_crc = u32::from_le_bytes([
            bytes[payload_len],
            bytes[payload_len + 1],
            bytes[payload_len + 2],
            bytes[payload_len + 3],
        ]);
        if crc32_ieee(payload) != expected_crc {
            return Err(FirewallError::MalformedCodec("crc32 mismatch"));
        }

        let mut reader = CodecReader::new(payload);
        let magic = reader.read_bytes::<8>()?;
        if magic != POLICY_CODEC_MAGIC {
            return Err(FirewallError::MalformedCodec("bad magic"));
        }
        let version = reader.read_u16()?;
        if version != POLICY_CODEC_VERSION {
            return Err(FirewallError::MalformedCodec("unsupported version"));
        }
        let flags = reader.read_u16()?;
        if (flags & !FLAG_GLOBAL_AIRGAP) != 0 {
            return Err(FirewallError::MalformedCodec("unknown header flags"));
        }
        let host_ip_count = usize::from(reader.read_u16()?);
        let protected_port_count = usize::from(reader.read_u16()?);
        let container_count = usize::from(reader.read_u16()?);

        if host_ip_count > MAX_HOST_IPS {
            return Err(FirewallError::TooManyHostIps);
        }
        if protected_port_count > MAX_HOST_CONTROL_PORTS {
            return Err(FirewallError::TooManyHostControlPorts);
        }
        if container_count > MAX_CONTAINERS {
            return Err(FirewallError::TooManyContainers);
        }

        let mut fw = Self::new();
        fw.set_global_airgap((flags & FLAG_GLOBAL_AIRGAP) != 0);
        fw.host_ips.reserve(host_ip_count);
        fw.protected_host_ports.reserve(protected_port_count);
        fw.containers.reserve(container_count);
        fw.container_index.reserve(container_count);

        for _ in 0..host_ip_count {
            let octets = reader.read_bytes::<4>()?;
            fw.add_host_ip(Ipv4Addr(octets))?;
        }
        for _ in 0..protected_port_count {
            let port = reader.read_u16()?;
            fw.add_protected_host_port(port)?;
        }

        for _ in 0..container_count {
            let container_id = ContainerId(reader.read_u32()?);
            if fw.profile(container_id).is_some() {
                return Err(FirewallError::MalformedCodec("duplicate container id"));
            }
            let mode = NetAccessMode::from_byte(reader.read_u8()?)?;
            let has_rate_limit = reader.read_u8()?;
            let bytes_per_sec = reader.read_u64()?;
            let burst_bytes = reader.read_u64()?;
            let token_bucket = match has_rate_limit {
                0 => {
                    if bytes_per_sec != 0 || burst_bytes != 0 {
                        return Err(FirewallError::MalformedCodec(
                            "non-zero rate fields with rate limiter disabled",
                        ));
                    }
                    None
                }
                1 => Some(TokenBucketConfig {
                    bytes_per_sec,
                    burst_bytes,
                }),
                _ => return Err(FirewallError::MalformedCodec("invalid rate-limit flag")),
            };
            let max_active_flows = reader.read_u16()?;
            let flow_idle_timeout_us = reader.read_u64()?;
            let rule_count = usize::from(reader.read_u16()?);
            if rule_count > MAX_ALLOW_RULES_PER_CONTAINER {
                return Err(FirewallError::TooManyAllowRules);
            }
            let mut allow_rules = Vec::with_capacity(rule_count);
            for _ in 0..rule_count {
                let net_octets = reader.read_bytes::<4>()?;
                let prefix_len = reader.read_u8()?;
                let proto = RuleProto::from_byte(reader.read_u8()?)?;
                let start = reader.read_u16()?;
                let end = reader.read_u16()?;
                allow_rules.push(AllowRule {
                    peer_cidr: Ipv4Cidr::new(Ipv4Addr(net_octets), prefix_len)?,
                    proto,
                    peer_ports: PortRange::new(start, end)?,
                });
            }
            fw.upsert_container(ContainerNetProfile {
                container_id,
                mode,
                allow_rules,
                rate_limit: EgressRateLimiterConfig {
                    token_bucket,
                    max_active_flows,
                    flow_idle_timeout_us,
                },
            })?;
        }

        if reader.remaining() != 0 {
            return Err(FirewallError::MalformedCodec("trailing bytes"));
        }

        Ok(fw)
    }

    /// Decodes a `CRNFWL01` payload or falls back to a clean fail-closed default firewall.
    ///
    /// Returns `(firewall, true)` on a verified decode and `(Self::new(), false)` on any
    /// corruption or validation failure.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, bool) {
        match Self::decode(bytes) {
            Ok(fw) => (fw, true),
            Err(_) => (Self::new(), false),
        }
    }

    /// Formats read-only JSON status directly into `out`.
    pub fn status_json_into(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&FirewallSelftestReport>,
        out: &mut String,
    ) {
        let mut total_allowed: u64 = 0;
        let mut total_dropped: u64 = 0;
        let mut total_host_shield_drops: u64 = 0;
        let mut total_active_flows: usize = 0;
        for slot in &self.containers {
            total_allowed = total_allowed.saturating_add(slot.counters.allowed_packets);
            total_dropped = total_dropped.saturating_add(slot.counters.dropped_packets);
            total_host_shield_drops = total_host_shield_drops
                .saturating_add(slot.counters.drop_reasons.host_control_plane);
            total_active_flows = total_active_flows.saturating_add(slot.flows.len());
        }
        out.clear();
        let _ = write!(
            out,
            "{{\"ok\":true,\"codec_magic\":\"CRNFWL01\",\"codec_version\":{},\"global_airgap\":{},\"host_ip_count\":{},\"protected_host_port_count\":{},\"container_count\":{},\"active_flows\":{},\"allowed_packets\":{},\"dropped_packets\":{},\"host_control_plane_drops\":{},\"unknown_container_drops\":{},\"global_airgap_drops\":{},\"selftest_runs\":{},\"last_selftest\":",
            POLICY_CODEC_VERSION,
            self.global_airgap,
            self.host_ips.len(),
            self.protected_host_ports.len(),
            self.containers.len(),
            total_active_flows,
            total_allowed,
            total_dropped,
            total_host_shield_drops,
            self.unknown_container_drops,
            self.global_airgap_drops,
            selftest_runs,
        );
        match last_selftest {
            Some(rep) => rep.write_json_object_into(out),
            None => {
                let _ = out.write_str("null");
            }
        }
        let _ = out.write_str("}\n");
    }

    /// Formats read-only JSON status for kernel diagnostics endpoints.
    pub fn status_json(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&FirewallSelftestReport>,
    ) -> String {
        let mut out = String::with_capacity(384);
        self.status_json_into(selftest_runs, last_selftest, &mut out);
        out
    }
}

fn validate_profile(profile: &ContainerNetProfile) -> Result<(), FirewallError> {
    if profile.container_id.0 == 0 {
        return Err(FirewallError::InvalidContainerId);
    }
    if profile.allow_rules.len() > MAX_ALLOW_RULES_PER_CONTAINER {
        return Err(FirewallError::TooManyAllowRules);
    }
    let flows = usize::from(profile.rate_limit.max_active_flows);
    if flows == 0 || flows > MAX_TRACKED_FLOWS_PER_CONTAINER {
        return Err(FirewallError::InvalidFlowConfig);
    }
    if profile.rate_limit.flow_idle_timeout_us == 0 {
        return Err(FirewallError::InvalidFlowConfig);
    }
    if let Some(tb) = profile.rate_limit.token_bucket
        && (tb.bytes_per_sec == 0 || tb.burst_bytes == 0)
    {
        return Err(FirewallError::InvalidRateLimit);
    }
    Ok(())
}

struct CodecReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CodecReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes<const N: usize>(&mut self) -> Result<[u8; N], FirewallError> {
        if self.remaining() < N {
            return Err(FirewallError::MalformedCodec("unexpected end of buffer"));
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.buf[self.pos..self.pos + N]);
        self.pos += N;
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8, FirewallError> {
        Ok(self.read_bytes::<1>()?[0])
    }

    fn read_u16(&mut self) -> Result<u16, FirewallError> {
        Ok(u16::from_le_bytes(self.read_bytes::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, FirewallError> {
        Ok(u32::from_le_bytes(self.read_bytes::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, FirewallError> {
        Ok(u64::from_le_bytes(self.read_bytes::<8>()?))
    }
}

/// Summary report returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FirewallSelftestReport {
    /// `true` when every deterministic firewall self-test check passed.
    pub passed: bool,
    /// Number of self-test checks that passed.
    pub checks_passed: u32,
    /// Total number of self-test checks executed.
    pub checks_total: u32,
    /// First failing check identifier, if any.
    pub failed_check: Option<&'static str>,
}

impl FirewallSelftestReport {
    /// Writes the self-test report as a JSON object string directly into `out`.
    pub fn write_json_object_into(&self, out: &mut String) {
        let _ = write!(
            out,
            "{{\"passed\":{},\"checks_passed\":{},\"checks_total\":{},\"failed_check\":",
            self.passed, self.checks_passed, self.checks_total
        );
        match self.failed_check {
            Some(name) => {
                let _ = out.write_char('"');
                let _ = out.write_str(name);
                let _ = out.write_char('"');
            }
            None => {
                let _ = out.write_str("null");
            }
        }
        let _ = out.write_char('}');
    }

    /// Renders the self-test report as a JSON object string without trailing newline.
    pub fn to_json_object(&self) -> String {
        let mut out = String::with_capacity(96);
        self.write_json_object_into(&mut out);
        out
    }
}

type SelftestCheck = (&'static str, fn() -> bool);

/// Executes the built-in deterministic 6-check firewall verification suite.
pub fn run_selftest() -> FirewallSelftestReport {
    let checks: [SelftestCheck; 6] = [
        ("access_modes_and_lan_guard", selftest_access_modes),
        ("host_control_plane_shield", selftest_host_control_plane),
        ("global_airgap_kill_switch", selftest_global_airgap),
        ("rate_limiter_and_flow_cap", selftest_rate_limit_and_flows),
        ("codec_roundtrip_and_tamper_fallback", selftest_codec),
        ("container_lifecycle_fail_closed", selftest_lifecycle),
    ];

    let mut passed_count = 0u32;
    let mut first_failure = None;
    for (name, check) in checks {
        if check() {
            passed_count += 1;
        } else if first_failure.is_none() {
            first_failure = Some(name);
        }
    }
    let total = checks.len() as u32;
    FirewallSelftestReport {
        passed: passed_count == total,
        checks_passed: passed_count,
        checks_total: total,
        failed_check: first_failure,
    }
}

fn selftest_access_modes() -> bool {
    let mut fw = ContainerNetFirewall::new();
    let src = Ipv4Addr::new(10, 200, 0, 10);
    let public_ip = Ipv4Addr::new(1, 1, 1, 1);
    let lan_ip = Ipv4Addr::new(192, 168, 1, 40);

    let Ok(quest_cidr) = Ipv4Cidr::new(Ipv4Addr::new(192, 168, 1, 99), 32) else {
        return false;
    };
    let rule = AllowRule {
        peer_cidr: quest_cidr,
        proto: RuleProto::Udp,
        peer_ports: PortRange::single(9944),
    };

    if fw
        .upsert_container(ContainerNetProfile::airgapped(ContainerId(1)))
        .is_err()
        || fw
            .upsert_container(ContainerNetProfile::internet_only(ContainerId(2)))
            .is_err()
        || fw
            .upsert_container(ContainerNetProfile::allow_listed(
                ContainerId(3),
                vec![rule],
            ))
            .is_err()
        || fw
            .upsert_container(ContainerNetProfile::lan_and_internet(ContainerId(4)))
            .is_err()
    {
        return false;
    }

    let ok_airgap = fw.evaluate_egress(
        ContainerId(1),
        PacketMeta::egress(PacketProto::Tcp, src, 40000, public_ip, 443, 128),
        100,
    ) == PacketVerdict::Drop(DropReason::ContainerAirgapped);

    let ok_inet_pub = fw.evaluate_egress(
        ContainerId(2),
        PacketMeta::egress(PacketProto::Tcp, src, 40001, public_ip, 443, 128),
        100,
    ) == PacketVerdict::Allow;

    let ok_inet_lan = fw.evaluate_egress(
        ContainerId(2),
        PacketMeta::egress(PacketProto::Tcp, src, 40002, lan_ip, 80, 128),
        100,
    ) == PacketVerdict::Drop(DropReason::NonPublicAddressBlocked(
        AddressScope::Rfc1918Private,
    ));

    let ok_allow_hit = fw.evaluate_egress(
        ContainerId(3),
        PacketMeta::egress(
            PacketProto::Udp,
            src,
            50000,
            Ipv4Addr::new(192, 168, 1, 99),
            9944,
            512,
        ),
        100,
    ) == PacketVerdict::Allow;

    let ok_allow_miss = fw.evaluate_egress(
        ContainerId(3),
        PacketMeta::egress(PacketProto::Tcp, src, 50001, public_ip, 443, 128),
        100,
    ) == PacketVerdict::Drop(DropReason::NotInAllowList);

    let ok_lan_mode = fw.evaluate_egress(
        ContainerId(4),
        PacketMeta::egress(PacketProto::Tcp, src, 50002, lan_ip, 443, 128),
        100,
    ) == PacketVerdict::Allow;

    ok_airgap && ok_inet_pub && ok_inet_lan && ok_allow_hit && ok_allow_miss && ok_lan_mode
}

fn selftest_host_control_plane() -> bool {
    let mut fw = ContainerNetFirewall::new();
    let host_ip = Ipv4Addr::new(192, 168, 1, 10);
    if fw.add_host_ip(host_ip).is_err() {
        return false;
    }
    let Ok(all_cidr) = Ipv4Cidr::new(Ipv4Addr::new(0, 0, 0, 0), 0) else {
        return false;
    };
    let wide_rule = AllowRule {
        peer_cidr: all_cidr,
        proto: RuleProto::Any,
        peer_ports: PortRange::any(),
    };
    if fw
        .upsert_container(ContainerNetProfile::lan_and_internet(ContainerId(10)))
        .is_err()
        || fw
            .upsert_container(ContainerNetProfile::allow_listed(
                ContainerId(11),
                vec![wide_rule],
            ))
            .is_err()
    {
        return false;
    }

    let src = Ipv4Addr::new(10, 200, 0, 20);
    let checks = [
        (ContainerId(10), host_ip, HOST_HTTP_API_PORT),
        (ContainerId(10), host_ip, HOST_VNC_PORT),
        (
            ContainerId(10),
            Ipv4Addr::new(127, 0, 0, 1),
            HOST_HTTP_API_PORT,
        ),
        (ContainerId(11), host_ip, HOST_HTTP_API_PORT),
        (ContainerId(11), Ipv4Addr::new(0, 0, 0, 0), HOST_VNC_PORT),
    ];
    checks.into_iter().all(|(cid, dst, port)| {
        fw.evaluate_egress(
            cid,
            PacketMeta::egress(PacketProto::Tcp, src, 41000, dst, port, 64),
            100,
        ) == PacketVerdict::Drop(DropReason::HostControlPlaneProtected)
    })
}

fn selftest_global_airgap() -> bool {
    let mut fw = ContainerNetFirewall::new();
    if fw
        .upsert_container(ContainerNetProfile::lan_and_internet(ContainerId(20)))
        .is_err()
    {
        return false;
    }
    let pkt = PacketMeta::egress(
        PacketProto::Tcp,
        Ipv4Addr::new(10, 200, 0, 30),
        42000,
        Ipv4Addr::new(8, 8, 8, 8),
        443,
        64,
    );
    let before = fw.evaluate_egress(ContainerId(20), pkt, 100) == PacketVerdict::Allow;
    fw.set_global_airgap(true);
    let during = fw.evaluate_egress(ContainerId(20), pkt, 200)
        == PacketVerdict::Drop(DropReason::GlobalAirgapActive);
    fw.set_global_airgap(false);
    let after = fw.evaluate_egress(ContainerId(20), pkt, 300) == PacketVerdict::Allow;
    before && during && after
}

fn selftest_rate_limit_and_flows() -> bool {
    let mut fw = ContainerNetFirewall::new();
    let mut profile = ContainerNetProfile::internet_only(ContainerId(30));
    profile.rate_limit = EgressRateLimiterConfig {
        token_bucket: Some(TokenBucketConfig {
            bytes_per_sec: 1_000,
            burst_bytes: 2_000,
        }),
        max_active_flows: 2,
        flow_idle_timeout_us: 1_000_000,
    };
    if fw.upsert_container(profile).is_err() {
        return false;
    }
    let src = Ipv4Addr::new(10, 200, 0, 40);
    let dst = Ipv4Addr::new(1, 1, 1, 1);

    let p1 = PacketMeta::egress(PacketProto::Udp, src, 1001, dst, 443, 1_000);
    let p2 = PacketMeta::egress(PacketProto::Udp, src, 1002, dst, 443, 1_000);
    let p3_flow = PacketMeta::egress(PacketProto::Udp, src, 1003, dst, 443, 100);
    let p_rate = PacketMeta::egress(PacketProto::Udp, src, 1001, dst, 443, 500);

    let a1 = fw.evaluate_egress(ContainerId(30), p1, 0) == PacketVerdict::Allow;
    let a2 = fw.evaluate_egress(ContainerId(30), p2, 0) == PacketVerdict::Allow;
    let flow_drop = fw.evaluate_egress(ContainerId(30), p3_flow, 0)
        == PacketVerdict::Drop(DropReason::FlowLimitExceeded);
    let rate_drop = fw.evaluate_egress(ContainerId(30), p_rate, 0)
        == PacketVerdict::Drop(DropReason::EgressRateLimited);
    let refilled = fw.evaluate_egress(ContainerId(30), p_rate, 500_000) == PacketVerdict::Allow;
    a1 && a2 && flow_drop && rate_drop && refilled
}

fn selftest_codec() -> bool {
    let mut fw = ContainerNetFirewall::new();
    if fw.add_host_ip(Ipv4Addr::new(192, 168, 1, 10)).is_err()
        || fw.add_protected_host_port(9090).is_err()
        || fw
            .upsert_container(ContainerNetProfile::internet_only(ContainerId(40)))
            .is_err()
    {
        return false;
    }
    fw.set_global_airgap(true);
    let mut blob = fw.encode();
    let (decoded, ok_good) = ContainerNetFirewall::decode_or_default(&blob);
    let preserved = ok_good
        && decoded.is_global_airgap()
        && decoded.host_ips() == fw.host_ips()
        && decoded.container_count() == 1
        && decoded.protected_host_ports().contains(&9090);

    blob[10] ^= 0x01;
    let (fallback, ok_bad) = ContainerNetFirewall::decode_or_default(&blob);
    preserved && !ok_bad && !fallback.is_global_airgap() && fallback.container_count() == 0
}

fn selftest_lifecycle() -> bool {
    let mut fw = ContainerNetFirewall::new();
    let pkt = PacketMeta::egress(
        PacketProto::Tcp,
        Ipv4Addr::new(10, 200, 0, 50),
        45000,
        Ipv4Addr::new(8, 8, 8, 8),
        443,
        64,
    );
    let unreg = fw.evaluate_egress(ContainerId(50), pkt, 10)
        == PacketVerdict::Drop(DropReason::UnknownContainer);
    if fw
        .upsert_container(ContainerNetProfile::internet_only(ContainerId(50)))
        .is_err()
    {
        return false;
    }
    let allowed = fw.evaluate_egress(ContainerId(50), pkt, 20) == PacketVerdict::Allow;
    let removed = fw.remove_container(ContainerId(50));
    let after_rm = fw.evaluate_egress(ContainerId(50), pkt, 30)
        == PacketVerdict::Drop(DropReason::UnknownContainer);
    unreg && allowed && removed && after_rm && fw.container_count() == 0
}
