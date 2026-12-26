#![forbid(unsafe_code)]
//! Multi-interface network profile store, strict MAC-bound static IPv4 configuration, and
//! zero-hijack USB/Wi-Fi/Ethernet routing policy (Issues #1, #274, #279).
//!
//! Pure `no_std + alloc` with zero `unsafe`:
//! - Every static IPv4/gateway [`NetworkProfile`] binds strictly to both its physical
//!   [`MacAddress`] and [`InterfaceKind`], so a USB CDC-NCM peripheral enumerating before
//!   physical Ethernet can never claim Ethernet's static IP or default gateway.
//! - [`InterfaceKind::UsbPeripheralNcm`] interfaces enforce `never_default = true`, disallow
//!   default gateways, cannot outrank Ethernet or Wi-Fi metrics, and reject any subnet
//!   overlapping primary LAN Ethernet or Wi-Fi profiles/links.
//! - Deterministic multi-link routing table arbitration orders default routes strictly by
//!   metric (`PhysicalEthernet (100) < WifiStation (200) < UsbExplicitUplink (300)`) while
//!   preserving direct peer reachability across all active interfaces simultaneously.
//! - Persistent `CRNNET01` binary profile encoding authenticates static and Wi-Fi profiles
//!   with IEEE CRC32 while keeping Wi-Fi passphrases redacted from all status/debug views.

use alloc::{string::String, vec::Vec};
use core::fmt::{self, Write as _};

use crate::block_volume::crc32_ieee;

/// Multi-interface routing policy ABI version (`"CRNR"` v1.0).
pub const NET_ROUTE_POLICY_ABI_VERSION: u64 = 0x4352_4E52_0001_0000;
/// Persistent network profile store magic header (`"CRNNET01"`).
pub const PROFILE_STORE_MAGIC: [u8; 8] = *b"CRNNET01";
/// Persistent network profile store format version.
pub const PROFILE_STORE_VERSION: u16 = 1;
/// Default route metric for primary physical Ethernet links.
pub const METRIC_PHYSICAL_ETHERNET: u32 = 100;
/// Default route metric for Wi-Fi station links (backup behind physical Ethernet).
pub const METRIC_WIFI_STATION: u32 = 200;
/// Default route metric for owner-designated explicit USB uplink tethering.
pub const METRIC_USB_EXPLICIT_UPLINK: u32 = 300;
/// Default direct-route metric for isolated USB CDC-NCM peripheral links (`never_default = true`).
pub const METRIC_USB_PERIPHERAL_DIRECT: u32 = 400;
/// Default route metric for loopback.
pub const METRIC_LOOPBACK: u32 = 10;
/// Maximum simultaneously registered network interfaces.
pub const MAX_NETWORK_INTERFACES: usize = 32;
/// Maximum persisted MAC-bound static profiles.
pub const MAX_STATIC_PROFILES: usize = 32;
/// Maximum persisted Wi-Fi station profiles.
pub const MAX_WIFI_PROFILES: usize = 32;
/// Maximum IEEE 802.11 SSID byte length.
pub const MAX_SSID_BYTES: usize = 32;
/// Maximum WPA2/WPA3 passphrase byte length.
pub const MAX_PASSPHRASE_BYTES: usize = 64;
/// Maximum interface name byte length.
pub const MAX_INTERFACE_NAME_BYTES: usize = 32;

const STATIC_PROFILE_WIRE_BYTES: usize = 32;
const STORE_HEADER_BYTES: usize = 16;
const STORE_CRC_BYTES: usize = 4;
const PROFILE_FLAG_NEVER_DEFAULT: u8 = 1 << 0;
const PROFILE_FLAG_HAS_GATEWAY: u8 = 1 << 1;
const PROFILE_FLAG_HAS_DNS0: u8 = 1 << 2;
const PROFILE_FLAG_HAS_DNS1: u8 = 1 << 3;

/// Unique identifier for a registered host network interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InterfaceId(pub u32);

/// IPv4 route selection metric (lower values have higher priority).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RouteMetric(pub u32);

/// Hardware and policy role of a network interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InterfaceKind {
    /// Primary wired PCI/platform Ethernet NIC (default metric 100).
    PhysicalEthernet,
    /// Wireless 802.11 station interface (default metric 200).
    WifiStation,
    /// Point-to-point USB CDC-NCM peripheral (e.g. headset/gadget; strictly `never_default = true`).
    UsbPeripheralNcm,
    /// Owner-designated USB tethering uplink (backup metric >= 300, never outranks Ethernet/Wi-Fi).
    UsbExplicitUplink,
    /// Host loopback interface (`127.0.0.0/8`, strictly `never_default = true`).
    Loopback,
}

impl InterfaceKind {
    /// Default routing metric assigned to this interface kind.
    pub const fn default_metric(self) -> RouteMetric {
        match self {
            Self::PhysicalEthernet => RouteMetric(METRIC_PHYSICAL_ETHERNET),
            Self::WifiStation => RouteMetric(METRIC_WIFI_STATION),
            Self::UsbExplicitUplink => RouteMetric(METRIC_USB_EXPLICIT_UPLINK),
            Self::UsbPeripheralNcm => RouteMetric(METRIC_USB_PERIPHERAL_DIRECT),
            Self::Loopback => RouteMetric(METRIC_LOOPBACK),
        }
    }

    /// Returns `true` only if this interface class is permitted to own the default route (`0.0.0.0/0`).
    pub const fn allows_default_route(self) -> bool {
        matches!(
            self,
            Self::PhysicalEthernet | Self::WifiStation | Self::UsbExplicitUplink
        )
    }

    /// Returns `true` for primary LAN uplink classes (Ethernet and Wi-Fi).
    pub const fn is_primary_lan_tier(self) -> bool {
        matches!(self, Self::PhysicalEthernet | Self::WifiStation)
    }

    /// Stable lowercase identifier for telemetry and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PhysicalEthernet => "physical_ethernet",
            Self::WifiStation => "wifi_station",
            Self::UsbPeripheralNcm => "usb_peripheral_ncm",
            Self::UsbExplicitUplink => "usb_explicit_uplink",
            Self::Loopback => "loopback",
        }
    }

    const fn to_u8(self) -> u8 {
        match self {
            Self::PhysicalEthernet => 1,
            Self::WifiStation => 2,
            Self::UsbPeripheralNcm => 3,
            Self::UsbExplicitUplink => 4,
            Self::Loopback => 5,
        }
    }

    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::PhysicalEthernet),
            2 => Some(Self::WifiStation),
            3 => Some(Self::UsbPeripheralNcm),
            4 => Some(Self::UsbExplicitUplink),
            5 => Some(Self::Loopback),
            _ => None,
        }
    }
}

/// IEEE 802 48-bit MAC address used for strict hardware-profile binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MacAddress(pub [u8; 6]);

impl MacAddress {
    /// All-zero unspecified MAC address (valid only for `Loopback`).
    pub const ZERO: Self = Self([0; 6]);

    /// Returns `true` if this MAC is a valid non-zero, non-broadcast, unicast address.
    pub const fn is_unicast_valid(self) -> bool {
        let all_zero = self.0[0] == 0
            && self.0[1] == 0
            && self.0[2] == 0
            && self.0[3] == 0
            && self.0[4] == 0
            && self.0[5] == 0;
        let all_ff = self.0[0] == 0xFF
            && self.0[1] == 0xFF
            && self.0[2] == 0xFF
            && self.0[3] == 0xFF
            && self.0[4] == 0xFF
            && self.0[5] == 0xFF;
        let multicast = (self.0[0] & 0x01) != 0;
        !all_zero && !all_ff && !multicast
    }

    /// Parse a colon-separated hexadecimal MAC string (`"aa:bb:cc:dd:ee:ff"`).
    pub fn parse(text: &str) -> Option<Self> {
        let mut out = [0u8; 6];
        let mut count = 0usize;
        for part in text.trim().split(':') {
            if count >= 6 || part.len() != 2 {
                return None;
            }
            out[count] = u8::from_str_radix(part, 16).ok()?;
            count += 1;
        }
        (count == 6).then_some(Self(out))
    }
}

impl fmt::Display for MacAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5]
        )
    }
}

/// IPv4 address in network byte order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ipv4Addr(pub [u8; 4]);

impl Ipv4Addr {
    /// Unspecified IPv4 address (`0.0.0.0`).
    pub const UNSPECIFIED: Self = Self([0, 0, 0, 0]);

    /// Construct an IPv4 address from four octets.
    pub const fn new(a: u8, b: u8, c: u8, d: u8) -> Self {
        Self([a, b, c, d])
    }

    /// Convert to big-endian `u32` representation for prefix masking.
    pub const fn to_u32(self) -> u32 {
        u32::from_be_bytes(self.0)
    }

    /// Construct from big-endian `u32` representation.
    pub const fn from_u32(v: u32) -> Self {
        Self(v.to_be_bytes())
    }

    /// Returns `true` for `0.0.0.0`.
    pub const fn is_unspecified(self) -> bool {
        self.to_u32() == 0
    }

    /// Returns `true` for `255.255.255.255`.
    pub const fn is_broadcast(self) -> bool {
        self.to_u32() == u32::MAX
    }

    /// Returns `true` for multicast range `224.0.0.0/4`.
    pub const fn is_multicast(self) -> bool {
        (self.0[0] & 0xF0) == 0xE0
    }

    /// Returns `true` for loopback range `127.0.0.0/8`.
    pub const fn is_loopback(self) -> bool {
        self.0[0] == 127
    }

    /// Parse dotted-decimal IPv4 text (`"192.168.50.28"`).
    pub fn parse(text: &str) -> Option<Self> {
        let mut out = [0u8; 4];
        let mut count = 0usize;
        for part in text.trim().split('.') {
            if count >= 4 || part.is_empty() {
                return None;
            }
            out[count] = part.parse::<u8>().ok()?;
            count += 1;
        }
        (count == 4).then_some(Self(out))
    }
}

impl fmt::Display for Ipv4Addr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}.{}", self.0[0], self.0[1], self.0[2], self.0[3])
    }
}

/// IPv4 address paired with a CIDR prefix length (`0..=32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ipv4Cidr {
    /// IPv4 host or network address.
    pub addr: Ipv4Addr,
    /// Prefix length in bits (`0..=32`).
    pub prefix_len: u8,
}

impl Ipv4Cidr {
    /// Default route destination (`0.0.0.0/0`).
    pub const DEFAULT_ROUTE: Self = Self {
        addr: Ipv4Addr::UNSPECIFIED,
        prefix_len: 0,
    };

    /// Construct a validated CIDR (`prefix_len <= 32`).
    pub const fn new(addr: Ipv4Addr, prefix_len: u8) -> Option<Self> {
        if prefix_len <= 32 {
            Some(Self { addr, prefix_len })
        } else {
            None
        }
    }

    /// Bitmask for `prefix_len` leading 1-bits.
    pub const fn netmask_u32(&self) -> u32 {
        prefix_mask(self.prefix_len)
    }

    /// Canonical network address (`addr & netmask`).
    pub const fn network(&self) -> Ipv4Addr {
        Ipv4Addr::from_u32(self.addr.to_u32() & self.netmask_u32())
    }

    /// Canonical network prefix CIDR (`network / prefix_len`).
    pub const fn network_cidr(&self) -> Self {
        Self {
            addr: self.network(),
            prefix_len: self.prefix_len,
        }
    }

    /// Validate that `addr` is a usable host unicast address within this prefix.
    pub const fn is_valid_host(&self) -> bool {
        if self.prefix_len == 0 || self.prefix_len > 32 {
            return false;
        }
        if self.addr.is_unspecified() || self.addr.is_broadcast() || self.addr.is_multicast() {
            return false;
        }
        if self.prefix_len <= 30 {
            let mask = self.netmask_u32();
            let host_bits = self.addr.to_u32() & !mask;
            let broadcast_host = !mask;
            if host_bits == 0 || host_bits == broadcast_host {
                return false;
            }
        }
        true
    }

    /// Returns `true` if `ip` belongs to this CIDR prefix.
    pub const fn contains(&self, ip: Ipv4Addr) -> bool {
        (ip.to_u32() & self.netmask_u32()) == self.network().to_u32()
    }

    /// Returns `true` if `self` and `other` share at least one IPv4 address.
    pub const fn overlaps(&self, other: &Self) -> bool {
        let min_prefix = if self.prefix_len < other.prefix_len {
            self.prefix_len
        } else {
            other.prefix_len
        };
        let mask = prefix_mask(min_prefix);
        (self.addr.to_u32() & mask) == (other.addr.to_u32() & mask)
    }
}

impl fmt::Display for Ipv4Cidr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.addr, self.prefix_len)
    }
}

/// Physical or logical carrier state of an interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkState {
    /// Carrier down; routes via this interface are withdrawn immediately.
    Down,
    /// Carrier up; routes via this interface participate in routing arbitration.
    Up,
}

/// Strict MAC-bound static IPv4 configuration profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetworkProfile {
    /// Physical MAC address this profile is strictly bound to.
    pub mac: MacAddress,
    /// Hardware interface kind this profile is strictly bound to.
    pub kind: InterfaceKind,
    /// Static host IPv4 address and subnet prefix.
    pub cidr: Ipv4Cidr,
    /// Optional default gateway inside `cidr` (forbidden when `never_default == true`).
    pub gateway: Option<Ipv4Addr>,
    /// Up to two DNS servers associated with this profile.
    pub dns_servers: [Option<Ipv4Addr>; 2],
    /// Route metric enforced against tier hierarchy.
    pub metric: RouteMetric,
    /// When `true`, this profile never installs a default (`0.0.0.0/0`) route.
    pub never_default: bool,
}

impl NetworkProfile {
    /// Validate all MAC, CIDR, gateway, metric-tier, and `never_default` invariants.
    pub fn validate(&self) -> Result<(), RoutePolicyError> {
        if self.kind == InterfaceKind::Loopback {
            if !self.cidr.is_valid_host()
                || !self.cidr.addr.is_loopback()
                || !self.never_default
                || self.gateway.is_some()
            {
                return Err(RoutePolicyError::InvalidCidr);
            }
            return Ok(());
        }
        if !self.mac.is_unicast_valid() {
            return Err(RoutePolicyError::InvalidMacAddress);
        }
        if !self.cidr.is_valid_host() || self.cidr.addr.is_loopback() {
            return Err(RoutePolicyError::InvalidCidr);
        }
        validate_tier_route_rules(
            self.kind,
            self.cidr,
            self.gateway,
            self.metric,
            self.never_default,
        )
    }

    /// Strict hardware match check requiring identical [`InterfaceKind`] and [`MacAddress`].
    pub fn match_interface(
        &self,
        iface_mac: MacAddress,
        iface_kind: InterfaceKind,
    ) -> Result<(), RoutePolicyError> {
        if self.kind != iface_kind {
            return Err(RoutePolicyError::InterfaceKindMismatch);
        }
        if self.mac != iface_mac {
            return Err(RoutePolicyError::MacBindingMismatch);
        }
        Ok(())
    }
}

/// Wi-Fi authentication mode persisted in `CRNNET01` profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WifiSecurity {
    /// Open unencrypted network.
    Open,
    /// WPA2-Personal PSK.
    Wpa2Psk,
    /// WPA3-Personal SAE.
    Wpa3Sae,
}

impl WifiSecurity {
    /// Stable lowercase security label for diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Wpa2Psk => "wpa2_psk",
            Self::Wpa3Sae => "wpa3_sae",
        }
    }

    const fn to_u8(self) -> u8 {
        match self {
            Self::Open => 0,
            Self::Wpa2Psk => 1,
            Self::Wpa3Sae => 2,
        }
    }

    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Open),
            1 => Some(Self::Wpa2Psk),
            2 => Some(Self::Wpa3Sae),
            _ => None,
        }
    }
}

/// Saved Wi-Fi network profile whose secret passphrase is never exposed in `Debug` or telemetry.
#[derive(Clone, PartialEq, Eq)]
pub struct WifiNetworkProfile {
    ssid: String,
    security: WifiSecurity,
    autoconnect_priority: u16,
    bound_mac: Option<MacAddress>,
    passphrase: Vec<u8>,
}

impl WifiNetworkProfile {
    /// Construct and validate a Wi-Fi network profile.
    pub fn new(
        ssid: String,
        security: WifiSecurity,
        autoconnect_priority: u16,
        bound_mac: Option<MacAddress>,
        passphrase: Option<&[u8]>,
    ) -> Result<Self, RoutePolicyError> {
        if ssid.is_empty() || ssid.len() > MAX_SSID_BYTES {
            return Err(RoutePolicyError::InvalidWifiProfile);
        }
        if let Some(mac) = bound_mac
            && !mac.is_unicast_valid()
        {
            return Err(RoutePolicyError::InvalidMacAddress);
        }
        let pass_vec = match (security, passphrase) {
            (WifiSecurity::Open, None) | (WifiSecurity::Open, Some(&[])) => Vec::new(),
            (WifiSecurity::Open, Some(_)) => return Err(RoutePolicyError::InvalidWifiProfile),
            (WifiSecurity::Wpa2Psk | WifiSecurity::Wpa3Sae, Some(p))
                if (8..=MAX_PASSPHRASE_BYTES).contains(&p.len()) =>
            {
                p.to_vec()
            }
            _ => return Err(RoutePolicyError::InvalidWifiProfile),
        };
        Ok(Self {
            ssid,
            security,
            autoconnect_priority,
            bound_mac,
            passphrase: pass_vec,
        })
    }

    /// Network SSID.
    pub fn ssid(&self) -> &str {
        &self.ssid
    }

    /// Security mode (`Open`, `Wpa2Psk`, or `Wpa3Sae`).
    pub const fn security(&self) -> WifiSecurity {
        self.security
    }

    /// Autoconnect priority (higher values are preferred when multiple SSIDs are visible).
    pub const fn autoconnect_priority(&self) -> u16 {
        self.autoconnect_priority
    }

    /// Optional Wi-Fi interface MAC binding.
    pub const fn bound_mac(&self) -> Option<MacAddress> {
        self.bound_mac
    }

    /// Returns `true` when a non-empty passphrase is stored without revealing its bytes.
    pub fn has_passphrase(&self) -> bool {
        !self.passphrase.is_empty()
    }

    /// Produce a diagnostic-safe summary that never contains raw passphrase material.
    pub fn redacted_summary(&self) -> WifiProfileSummary {
        WifiProfileSummary {
            ssid: self.ssid.clone(),
            security: self.security,
            autoconnect_priority: self.autoconnect_priority,
            bound_mac: self.bound_mac,
            has_passphrase: self.has_passphrase(),
        }
    }
}

impl fmt::Debug for WifiNetworkProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WifiNetworkProfile")
            .field("ssid", &self.ssid)
            .field("security", &self.security)
            .field("autoconnect_priority", &self.autoconnect_priority)
            .field("bound_mac", &self.bound_mac)
            .field("has_passphrase", &self.has_passphrase())
            .finish()
    }
}

/// Redacted Wi-Fi profile summary safe for logs, telemetry, and HTTP status JSON.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WifiProfileSummary {
    /// Network SSID.
    pub ssid: String,
    /// Security mode.
    pub security: WifiSecurity,
    /// Autoconnect priority.
    pub autoconnect_priority: u16,
    /// Optional Wi-Fi interface MAC binding.
    pub bound_mac: Option<MacAddress>,
    /// Indicates whether a passphrase is stored (raw bytes are never emitted).
    pub has_passphrase: bool,
}

/// Runtime state of a registered host network interface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetworkInterface {
    /// Unique interface identifier.
    pub id: InterfaceId,
    /// Human-readable interface label (e.g. `"eth0"`, `"wlan0"`, `"usbncm0"`).
    pub name: String,
    /// Interface policy kind.
    pub kind: InterfaceKind,
    /// Hardware MAC address.
    pub mac: MacAddress,
    /// Current carrier state.
    pub link: LinkState,
    /// Active IPv4 host CIDR if configured.
    pub assigned_cidr: Option<Ipv4Cidr>,
    /// Active default gateway if configured and allowed.
    pub gateway: Option<Ipv4Addr>,
    /// Active DNS servers.
    pub dns_servers: [Option<Ipv4Addr>; 2],
    /// Route metric.
    pub metric: RouteMetric,
    /// When `true`, interface is forbidden from claiming `0.0.0.0/0`.
    pub never_default: bool,
    /// MAC address of the static profile bound to this interface, if any.
    pub bound_profile_mac: Option<MacAddress>,
}

/// Single IPv4 routing table entry produced by [`RoutePolicyEngine::compute_routes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteEntry {
    /// Destination prefix (`0.0.0.0/0` for default route or canonical network CIDR for direct route).
    pub destination: Ipv4Cidr,
    /// Next-hop gateway (`None` for on-link direct routes).
    pub gateway: Option<Ipv4Addr>,
    /// Egress interface identifier.
    pub interface_id: InterfaceId,
    /// Egress interface kind.
    pub interface_kind: InterfaceKind,
    /// Route selection metric.
    pub metric: RouteMetric,
}

/// Deterministically computed active IPv4 routing table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveRouteTable {
    /// Active default route (`0.0.0.0/0`), guaranteed never to point at `UsbPeripheralNcm`.
    pub default_route: Option<RouteEntry>,
    /// All active routes sorted by longest prefix, then lowest metric, then lowest `InterfaceId`.
    pub routes: Vec<RouteEntry>,
}

impl ActiveRouteTable {
    /// Resolve the egress route for `dst` using longest-prefix match with lowest-metric tie-break.
    pub fn lookup(&self, dst: Ipv4Addr) -> Option<RouteEntry> {
        for route in &self.routes {
            if route.destination.contains(dst) {
                return Some(*route);
            }
        }
        None
    }
}

/// Decoded contents of a CRC32-verified `CRNNET01` persistent profile store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileStoreSnapshot {
    /// Decoded MAC-bound static IPv4 profiles.
    pub static_profiles: Vec<NetworkProfile>,
    /// Decoded Wi-Fi network profiles.
    pub wifi_profiles: Vec<WifiNetworkProfile>,
}

/// Fail-closed policy violation errors returned by [`RoutePolicyEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutePolicyError {
    /// MAC address is zero, broadcast, or multicast.
    InvalidMacAddress,
    /// Interface name is empty or exceeds [`MAX_INTERFACE_NAME_BYTES`].
    InvalidInterfaceName,
    /// IPv4 CIDR is malformed, unspecified, multicast, broadcast, or network/broadcast host addr.
    InvalidCidr,
    /// Gateway address is outside the interface CIDR, equals host IP, or is invalid.
    InvalidGateway,
    /// USB peripheral (`UsbPeripheralNcm`) attempted to install a default route or gateway.
    UsbPeripheralDefaultRouteForbidden,
    /// Profile with `never_default = true` attempted to configure a default gateway.
    DefaultRouteForbiddenForProfile,
    /// Lower-tier interface attempted to claim a metric equal to or better than a higher tier.
    MetricHijackForbidden,
    /// Attempted to bind a static profile to an interface of a different [`InterfaceKind`].
    InterfaceKindMismatch,
    /// Attempted to bind a static profile to an interface with a different [`MacAddress`].
    MacBindingMismatch,
    /// Subnet overlaps a registered or active primary LAN (Ethernet/Wi-Fi) subnet.
    SubnetCollisionWithPrimaryLan,
    /// Subnet overlaps another active interface or static profile subnet.
    SubnetCollision,
    /// Duplicate interface ID or MAC address already registered.
    DuplicateInterface,
    /// Duplicate static profile MAC address or Wi-Fi SSID already stored.
    DuplicateProfile,
    /// Target interface does not exist.
    InterfaceNotFound,
    /// Target static profile does not exist.
    ProfileNotFound,
    /// Interface or profile table reached its bounded capacity.
    CapacityExceeded,
    /// Wi-Fi SSID or passphrase violates length/security rules.
    InvalidWifiProfile,
}

impl RoutePolicyError {
    /// Stable lowercase identifier for diagnostics and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidMacAddress => "invalid_mac_address",
            Self::InvalidInterfaceName => "invalid_interface_name",
            Self::InvalidCidr => "invalid_cidr",
            Self::InvalidGateway => "invalid_gateway",
            Self::UsbPeripheralDefaultRouteForbidden => "usb_peripheral_default_route_forbidden",
            Self::DefaultRouteForbiddenForProfile => "default_route_forbidden_for_profile",
            Self::MetricHijackForbidden => "metric_hijack_forbidden",
            Self::InterfaceKindMismatch => "interface_kind_mismatch",
            Self::MacBindingMismatch => "mac_binding_mismatch",
            Self::SubnetCollisionWithPrimaryLan => "subnet_collision_with_primary_lan",
            Self::SubnetCollision => "subnet_collision",
            Self::DuplicateInterface => "duplicate_interface",
            Self::DuplicateProfile => "duplicate_profile",
            Self::InterfaceNotFound => "interface_not_found",
            Self::ProfileNotFound => "profile_not_found",
            Self::CapacityExceeded => "capacity_exceeded",
            Self::InvalidWifiProfile => "invalid_wifi_profile",
        }
    }
}

impl fmt::Display for RoutePolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl core::error::Error for RoutePolicyError {}

/// Errors returned when decoding a `CRNNET01` persistent profile store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileStoreError {
    /// Buffer is shorter than the fixed header + CRC32 footer.
    Truncated,
    /// Magic header does not match [`PROFILE_STORE_MAGIC`].
    InvalidMagic,
    /// Format version is unsupported.
    UnsupportedVersion,
    /// IEEE CRC32 verification failed (corrupted or tampered profile store).
    CrcMismatch,
    /// Stored counts exceed bounded limits or trailing garbage bytes remain.
    MalformedLayout,
    /// Invalid interface kind or Wi-Fi security discriminant.
    InvalidDiscriminant,
    /// SSID field is not valid UTF-8.
    InvalidUtf8,
    /// Decoded profile violates a routing or collision policy invariant.
    PolicyViolation(RoutePolicyError),
}

impl fmt::Display for ProfileStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("truncated CRNNET01 profile store"),
            Self::InvalidMagic => f.write_str("invalid CRNNET01 magic"),
            Self::UnsupportedVersion => f.write_str("unsupported CRNNET01 version"),
            Self::CrcMismatch => f.write_str("CRNNET01 CRC32 mismatch"),
            Self::MalformedLayout => f.write_str("malformed CRNNET01 record layout"),
            Self::InvalidDiscriminant => f.write_str("invalid CRNNET01 enum discriminant"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 in CRNNET01 SSID"),
            Self::PolicyViolation(err) => write!(f, "CRNNET01 policy violation: {err}"),
        }
    }
}

impl core::error::Error for ProfileStoreError {}

/// Live security and routing counters tracked by [`RoutePolicyEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoutePolicyStats {
    /// Currently attached network interfaces.
    pub attached_interfaces: usize,
    /// Currently up interfaces.
    pub up_interfaces: usize,
    /// Registered MAC-bound static profiles.
    pub static_profiles: usize,
    /// Registered Wi-Fi station profiles.
    pub wifi_profiles: usize,
    /// Total blocked route-hijack, MAC-mismatch, and metric-escalation attempts.
    pub hijack_attempts_blocked: u64,
    /// Total blocked primary-LAN and secondary subnet collision attempts.
    pub subnet_collisions_blocked: u64,
    /// Unauthorized default-route hijacks permitted (invariant: always 0).
    pub unauthorized_hijacks: u64,
}

/// Deterministic summary produced by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetRouteSelftestReport {
    /// True strictly when every regression, adversarial, churn, persistence, and redaction check passed.
    pub passed: bool,
    /// Whether the USB-before-Ethernet zero-hijack regression passed.
    pub usb_before_ethernet_verified: bool,
    /// Whether Ethernet <-> Wi-Fi failover and failback metric ordering passed.
    pub failover_failback_verified: bool,
    /// Whether simultaneous Ethernet + Wi-Fi + USB-NCM multi-peer routing passed.
    pub multi_peer_routing_verified: bool,
    /// Number of adversarial route-hijack/MAC-spoof/collision probes tested.
    pub adversarial_probes_tested: u32,
    /// Number of adversarial probes rejected fail-closed.
    pub adversarial_probes_denied: u32,
    /// Unauthorized default-route hijacks observed (invariant: 0).
    pub unauthorized_hijacks: u64,
    /// Hotplug churn cycles completed with zero route hijacks and zero leaked interfaces.
    pub hotplug_churn_cycles: u32,
    /// Whether `CRNNET01` round-trip and bit-flip CRC tamper detection passed.
    pub persistence_roundtrip_verified: bool,
    /// Whether Wi-Fi passphrase redaction in summaries and debug formatting passed.
    pub secret_redaction_verified: bool,
}

/// Multi-interface routing policy engine enforcing strict MAC binding, zero-hijack USB
/// isolation, subnet collision protection, and deterministic metric failover.
#[derive(Default)]
pub struct RoutePolicyEngine {
    static_profiles: Vec<NetworkProfile>,
    wifi_profiles: Vec<WifiNetworkProfile>,
    interfaces: Vec<NetworkInterface>,
    hijack_attempts_blocked: u64,
    subnet_collisions_blocked: u64,
    unauthorized_hijacks: u64,
}

impl RoutePolicyEngine {
    /// Create an empty multi-interface routing policy engine.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct an engine pre-loaded from a verified `CRNNET01` persistent profile store.
    pub fn from_profile_store(bytes: &[u8]) -> Result<Self, ProfileStoreError> {
        let snap = decode_profile_store(bytes)?;
        Ok(Self {
            static_profiles: snap.static_profiles,
            wifi_profiles: snap.wifi_profiles,
            interfaces: Vec::new(),
            hijack_attempts_blocked: 0,
            subnet_collisions_blocked: 0,
            unauthorized_hijacks: 0,
        })
    }

    /// Return live interface, profile, and hijack-prevention statistics.
    pub fn stats(&self) -> RoutePolicyStats {
        RoutePolicyStats {
            attached_interfaces: self.interfaces.len(),
            up_interfaces: self
                .interfaces
                .iter()
                .filter(|iface| iface.link == LinkState::Up)
                .count(),
            static_profiles: self.static_profiles.len(),
            wifi_profiles: self.wifi_profiles.len(),
            hijack_attempts_blocked: self.hijack_attempts_blocked,
            subnet_collisions_blocked: self.subnet_collisions_blocked,
            unauthorized_hijacks: self.unauthorized_hijacks,
        }
    }

    /// Return all registered MAC-bound static profiles.
    pub fn static_profiles(&self) -> &[NetworkProfile] {
        &self.static_profiles
    }

    /// Append redacted summaries of all saved Wi-Fi profiles into `out`, reusing `out`'s buffer.
    pub fn wifi_profile_summaries_into(&self, out: &mut Vec<WifiProfileSummary>) {
        out.clear();
        out.reserve(self.wifi_profiles.len());
        for profile in &self.wifi_profiles {
            out.push(profile.redacted_summary());
        }
    }

    /// Return redacted summaries of all saved Wi-Fi profiles (never containing raw passphrases).
    pub fn wifi_profile_summaries(&self) -> Vec<WifiProfileSummary> {
        let mut out = Vec::new();
        self.wifi_profile_summaries_into(&mut out);
        out
    }

    /// Return all currently attached network interfaces.
    pub fn interfaces(&self) -> &[NetworkInterface] {
        &self.interfaces
    }

    /// Look up one interface by identifier.
    pub fn interface(&self, id: InterfaceId) -> Option<&NetworkInterface> {
        self.interfaces.iter().find(|i| i.id == id)
    }

    /// Add a validated MAC-bound static profile, checking for duplicate MACs and subnet
    /// collisions, and automatically attaching it only to an existing interface with an exact
    /// `(mac, kind)` match.
    pub fn add_static_profile(&mut self, profile: NetworkProfile) -> Result<(), RoutePolicyError> {
        if self.static_profiles.len() >= MAX_STATIC_PROFILES {
            return Err(RoutePolicyError::CapacityExceeded);
        }
        if let Err(err) = profile.validate() {
            self.record_policy_block(err);
            return Err(err);
        }
        if self.static_profiles.iter().any(|p| p.mac == profile.mac) {
            return Err(RoutePolicyError::DuplicateProfile);
        }
        if let Err(err) =
            self.check_subnet_collision(profile.cidr, profile.kind, None, Some(profile.mac))
        {
            self.record_policy_block(err);
            return Err(err);
        }
        self.static_profiles.push(profile);

        if let Some(iface) = self
            .interfaces
            .iter_mut()
            .find(|i| profile.match_interface(i.mac, i.kind).is_ok())
        {
            apply_profile_fields(iface, &profile);
        }
        Ok(())
    }

    /// Add a saved Wi-Fi network profile.
    pub fn add_wifi_profile(
        &mut self,
        profile: WifiNetworkProfile,
    ) -> Result<(), RoutePolicyError> {
        if self.wifi_profiles.len() >= MAX_WIFI_PROFILES {
            return Err(RoutePolicyError::CapacityExceeded);
        }
        if self
            .wifi_profiles
            .iter()
            .any(|p| p.ssid() == profile.ssid() && p.bound_mac() == profile.bound_mac())
        {
            return Err(RoutePolicyError::DuplicateProfile);
        }
        self.wifi_profiles.push(profile);
        Ok(())
    }

    /// Zero-allocation highest-priority saved Wi-Fi profile selection returning a borrowed ref.
    pub fn select_wifi_profile_ref(
        &self,
        available_ssids: &[&str],
        iface_mac: MacAddress,
    ) -> Option<&WifiNetworkProfile> {
        self.wifi_profiles
            .iter()
            .filter(|p| {
                available_ssids.contains(&p.ssid())
                    && p.bound_mac().is_none_or(|bound| bound == iface_mac)
            })
            .max_by_key(|p| p.autoconnect_priority())
    }

    /// Select the highest-priority saved Wi-Fi profile visible in `available_ssids` for `iface_mac`.
    pub fn select_wifi_profile(
        &self,
        available_ssids: &[&str],
        iface_mac: MacAddress,
    ) -> Option<WifiProfileSummary> {
        self.select_wifi_profile_ref(available_ssids, iface_mac)
            .map(WifiNetworkProfile::redacted_summary)
    }

    /// Register a newly enumerated network interface (in any boot or hotplug order).
    ///
    /// Automatically binds a persisted static profile strictly when BOTH `mac` and `kind` match;
    /// a `UsbPeripheralNcm` enumerating before Ethernet never matches a `PhysicalEthernet` profile.
    pub fn attach_interface(
        &mut self,
        id: InterfaceId,
        name: String,
        kind: InterfaceKind,
        mac: MacAddress,
        link: LinkState,
    ) -> Result<(), RoutePolicyError> {
        if self.interfaces.len() >= MAX_NETWORK_INTERFACES {
            return Err(RoutePolicyError::CapacityExceeded);
        }
        if name.is_empty() || name.len() > MAX_INTERFACE_NAME_BYTES {
            return Err(RoutePolicyError::InvalidInterfaceName);
        }
        if kind != InterfaceKind::Loopback && !mac.is_unicast_valid() {
            self.record_policy_block(RoutePolicyError::InvalidMacAddress);
            return Err(RoutePolicyError::InvalidMacAddress);
        }
        if self
            .interfaces
            .iter()
            .any(|i| i.id == id || (kind != InterfaceKind::Loopback && i.mac == mac))
        {
            return Err(RoutePolicyError::DuplicateInterface);
        }

        let mut iface = NetworkInterface {
            id,
            name,
            kind,
            mac,
            link,
            assigned_cidr: None,
            gateway: None,
            dns_servers: [None, None],
            metric: kind.default_metric(),
            never_default: !kind.allows_default_route(),
            bound_profile_mac: None,
        };

        if let Some(profile) = self
            .static_profiles
            .iter()
            .find(|p| p.match_interface(mac, kind).is_ok())
        {
            apply_profile_fields(&mut iface, profile);
        }
        self.interfaces.push(iface);
        Ok(())
    }

    /// Explicitly attempt to attach a stored static profile (identified by `profile_mac`) to an
    /// interface, failing closed on any MAC or [`InterfaceKind`] mismatch.
    pub fn apply_profile_to_interface(
        &mut self,
        profile_mac: MacAddress,
        id: InterfaceId,
    ) -> Result<(), RoutePolicyError> {
        let profile = self
            .static_profiles
            .iter()
            .copied()
            .find(|p| p.mac == profile_mac)
            .ok_or(RoutePolicyError::ProfileNotFound)?;
        let (iface_mac, iface_kind) = self
            .interface(id)
            .map(|i| (i.mac, i.kind))
            .ok_or(RoutePolicyError::InterfaceNotFound)?;
        if let Err(err) = profile.match_interface(iface_mac, iface_kind) {
            self.record_policy_block(err);
            return Err(err);
        }
        if let Err(err) =
            self.check_subnet_collision(profile.cidr, profile.kind, Some(id), Some(profile.mac))
        {
            self.record_policy_block(err);
            return Err(err);
        }
        if let Some(iface) = self.interfaces.iter_mut().find(|i| i.id == id) {
            apply_profile_fields(iface, &profile);
        }
        Ok(())
    }

    /// Configure IPv4 addressing and optional gateway/metric on an attached interface (e.g. from
    /// DHCP, link-local assignment, or manual setup) while enforcing zero-hijack and subnet
    /// collision invariants.
    pub fn configure_interface(
        &mut self,
        id: InterfaceId,
        cidr: Ipv4Cidr,
        gateway: Option<Ipv4Addr>,
        metric: Option<RouteMetric>,
        never_default: bool,
    ) -> Result<(), RoutePolicyError> {
        let (kind, iface_mac) = self
            .interface(id)
            .map(|i| (i.kind, i.mac))
            .ok_or(RoutePolicyError::InterfaceNotFound)?;
        let eff_metric = metric.unwrap_or_else(|| kind.default_metric());
        let eff_never_default = if !kind.allows_default_route() {
            if !never_default || gateway.is_some() {
                let err = if kind == InterfaceKind::UsbPeripheralNcm {
                    RoutePolicyError::UsbPeripheralDefaultRouteForbidden
                } else {
                    RoutePolicyError::DefaultRouteForbiddenForProfile
                };
                self.record_policy_block(err);
                return Err(err);
            }
            true
        } else {
            never_default
        };

        if kind == InterfaceKind::Loopback {
            if !cidr.is_valid_host() || !cidr.addr.is_loopback() || gateway.is_some() {
                return Err(RoutePolicyError::InvalidCidr);
            }
        } else {
            if !cidr.is_valid_host() || cidr.addr.is_loopback() {
                return Err(RoutePolicyError::InvalidCidr);
            }
            if let Err(err) =
                validate_tier_route_rules(kind, cidr, gateway, eff_metric, eff_never_default)
            {
                self.record_policy_block(err);
                return Err(err);
            }
        }

        if let Err(err) = self.check_subnet_collision(cidr, kind, Some(id), Some(iface_mac)) {
            self.record_policy_block(err);
            return Err(err);
        }

        if let Some(iface) = self.interfaces.iter_mut().find(|i| i.id == id) {
            iface.assigned_cidr = Some(cidr);
            iface.gateway = gateway;
            iface.metric = eff_metric;
            iface.never_default = eff_never_default;
        }
        Ok(())
    }

    /// Update an interface's carrier state (`Up` or `Down`) for failover/failback arbitration.
    pub fn set_link_state(
        &mut self,
        id: InterfaceId,
        link: LinkState,
    ) -> Result<(), RoutePolicyError> {
        let iface = self
            .interfaces
            .iter_mut()
            .find(|i| i.id == id)
            .ok_or(RoutePolicyError::InterfaceNotFound)?;
        iface.link = link;
        Ok(())
    }

    /// Detach a hot-unplugged interface, immediately reclaiming its slot and withdrawing its routes.
    pub fn detach_interface(&mut self, id: InterfaceId) -> Result<(), RoutePolicyError> {
        let idx = self
            .interfaces
            .iter()
            .position(|i| i.id == id)
            .ok_or(RoutePolicyError::InterfaceNotFound)?;
        self.interfaces.remove(idx);
        Ok(())
    }

    /// Select the winning default route (`0.0.0.0/0`) without allocating or sorting a route table.
    pub fn default_route(&self) -> Option<RouteEntry> {
        let mut best_default: Option<RouteEntry> = None;
        for iface in &self.interfaces {
            if iface.link != LinkState::Up || iface.assigned_cidr.is_none() {
                continue;
            }
            if iface.kind.allows_default_route()
                && !iface.never_default
                && let Some(gw) = iface.gateway
            {
                let candidate = RouteEntry {
                    destination: Ipv4Cidr::DEFAULT_ROUTE,
                    gateway: Some(gw),
                    interface_id: iface.id,
                    interface_kind: iface.kind,
                    metric: iface.metric,
                };
                let replace = best_default.is_none_or(|cur| {
                    (candidate.metric, candidate.interface_id) < (cur.metric, cur.interface_id)
                });
                if replace {
                    best_default = Some(candidate);
                }
            }
        }
        best_default
    }

    /// Resolve the egress route for `dst` directly with zero heap allocations, producing the
    /// exact same [`RouteEntry`] as [`Self::compute_routes`] followed by [`ActiveRouteTable::lookup`].
    pub fn resolve_route(&self, dst: Ipv4Addr) -> Option<RouteEntry> {
        let mut best_direct: Option<RouteEntry> = None;
        let mut best_default: Option<RouteEntry> = None;
        for iface in &self.interfaces {
            if iface.link != LinkState::Up {
                continue;
            }
            let Some(cidr) = iface.assigned_cidr else {
                continue;
            };
            let net = cidr.network_cidr();
            if net.contains(dst) {
                let candidate = RouteEntry {
                    destination: net,
                    gateway: None,
                    interface_id: iface.id,
                    interface_kind: iface.kind,
                    metric: iface.metric,
                };
                let replace = best_direct.is_none_or(|cur| {
                    net.prefix_len > cur.destination.prefix_len
                        || (net.prefix_len == cur.destination.prefix_len
                            && (candidate.metric, candidate.interface_id)
                                < (cur.metric, cur.interface_id))
                });
                if replace {
                    best_direct = Some(candidate);
                }
            }
            if iface.kind.allows_default_route()
                && !iface.never_default
                && let Some(gw) = iface.gateway
            {
                let candidate = RouteEntry {
                    destination: Ipv4Cidr::DEFAULT_ROUTE,
                    gateway: Some(gw),
                    interface_id: iface.id,
                    interface_kind: iface.kind,
                    metric: iface.metric,
                };
                let replace = best_default.is_none_or(|cur| {
                    (candidate.metric, candidate.interface_id) < (cur.metric, cur.interface_id)
                });
                if replace {
                    best_default = Some(candidate);
                }
            }
        }
        best_direct.or(best_default)
    }

    /// Populate `out` with the deterministic active IPv4 routing table, reusing `out.routes`
    /// capacity for zero steady-state allocations.
    pub fn compute_routes_into(&self, out: &mut ActiveRouteTable) {
        out.routes.clear();
        let mut best_default: Option<RouteEntry> = None;

        for iface in &self.interfaces {
            if iface.link != LinkState::Up {
                continue;
            }
            let Some(cidr) = iface.assigned_cidr else {
                continue;
            };
            out.routes.push(RouteEntry {
                destination: cidr.network_cidr(),
                gateway: None,
                interface_id: iface.id,
                interface_kind: iface.kind,
                metric: iface.metric,
            });

            if iface.kind.allows_default_route()
                && !iface.never_default
                && let Some(gw) = iface.gateway
            {
                let candidate = RouteEntry {
                    destination: Ipv4Cidr::DEFAULT_ROUTE,
                    gateway: Some(gw),
                    interface_id: iface.id,
                    interface_kind: iface.kind,
                    metric: iface.metric,
                };
                let replace = best_default.is_none_or(|cur| {
                    (candidate.metric, candidate.interface_id) < (cur.metric, cur.interface_id)
                });
                if replace {
                    best_default = Some(candidate);
                }
            }
        }

        if let Some(def) = best_default {
            out.routes.push(def);
        }

        out.routes.sort_by(|a, b| {
            b.destination
                .prefix_len
                .cmp(&a.destination.prefix_len)
                .then_with(|| a.metric.cmp(&b.metric))
                .then_with(|| a.interface_id.cmp(&b.interface_id))
        });

        out.default_route = best_default;
    }

    /// Compute the deterministic active IPv4 routing table across all `LinkState::Up` interfaces.
    pub fn compute_routes(&self) -> ActiveRouteTable {
        let mut table = ActiveRouteTable {
            default_route: None,
            routes: Vec::with_capacity(self.interfaces.len() + 1),
        };
        self.compute_routes_into(&mut table);
        table
    }

    /// Encode all persisted static and Wi-Fi profiles into `out` in `CRNNET01` format, reusing
    /// `out`'s existing buffer.
    pub fn encode_profile_store_into(&self, out: &mut Vec<u8>) -> Result<(), RoutePolicyError> {
        encode_profile_store_into(&self.static_profiles, &self.wifi_profiles, out)
    }

    /// Encode all persisted static and Wi-Fi profiles into the CRC32-verified `CRNNET01` format.
    pub fn encode_profile_store(&self) -> Result<Vec<u8>, RoutePolicyError> {
        encode_profile_store(&self.static_profiles, &self.wifi_profiles)
    }

    /// Render the redacted multi-line diagnostic summary directly into `out` with zero
    /// intermediate allocations.
    pub fn status_summary_into(&self, out: &mut String) {
        out.clear();
        let _ = write!(
            out,
            "interfaces={} profiles={} wifi=[",
            self.interfaces.len(),
            self.static_profiles.len(),
        );
        for (idx, w) in self.wifi_profiles.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{}({},prio={},has_passphrase={})",
                w.ssid(),
                w.security().as_str(),
                w.autoconnect_priority(),
                w.has_passphrase()
            );
        }
        out.push_str("] default=[");
        match self.default_route() {
            Some(r) => {
                let _ = write!(
                    out,
                    "iface={} kind={} gw={} metric={}",
                    r.interface_id.0,
                    r.interface_kind.as_str(),
                    r.gateway.unwrap_or(Ipv4Addr::UNSPECIFIED),
                    r.metric.0
                );
            }
            None => out.push_str("none"),
        }
        let _ = write!(
            out,
            "] blocked_hijacks={} blocked_collisions={}",
            self.hijack_attempts_blocked, self.subnet_collisions_blocked,
        );
    }

    /// Render a redacted multi-line diagnostic summary guaranteed never to leak Wi-Fi passphrases.
    pub fn status_summary(&self) -> String {
        let mut out = String::new();
        self.status_summary_into(&mut out);
        out
    }

    fn check_subnet_collision(
        &self,
        cidr: Ipv4Cidr,
        kind: InterfaceKind,
        ignore_iface: Option<InterfaceId>,
        ignore_profile_mac: Option<MacAddress>,
    ) -> Result<(), RoutePolicyError> {
        if kind == InterfaceKind::Loopback {
            return Ok(());
        }
        for profile in &self.static_profiles {
            if ignore_profile_mac == Some(profile.mac) || profile.kind == InterfaceKind::Loopback {
                continue;
            }
            if cidr.overlaps(&profile.cidr) {
                if profile.kind.is_primary_lan_tier() || kind.is_primary_lan_tier() {
                    return Err(RoutePolicyError::SubnetCollisionWithPrimaryLan);
                }
                return Err(RoutePolicyError::SubnetCollision);
            }
        }
        for iface in &self.interfaces {
            if ignore_iface == Some(iface.id) || iface.kind == InterfaceKind::Loopback {
                continue;
            }
            if let Some(existing_cidr) = iface.assigned_cidr
                && cidr.overlaps(&existing_cidr)
            {
                if iface.kind.is_primary_lan_tier() || kind.is_primary_lan_tier() {
                    return Err(RoutePolicyError::SubnetCollisionWithPrimaryLan);
                }
                return Err(RoutePolicyError::SubnetCollision);
            }
        }
        Ok(())
    }

    fn record_policy_block(&mut self, err: RoutePolicyError) {
        match err {
            RoutePolicyError::SubnetCollisionWithPrimaryLan | RoutePolicyError::SubnetCollision => {
                self.subnet_collisions_blocked = self.subnet_collisions_blocked.saturating_add(1);
            }
            RoutePolicyError::UsbPeripheralDefaultRouteForbidden
            | RoutePolicyError::DefaultRouteForbiddenForProfile
            | RoutePolicyError::MetricHijackForbidden
            | RoutePolicyError::InterfaceKindMismatch
            | RoutePolicyError::MacBindingMismatch => {
                self.hijack_attempts_blocked = self.hijack_attempts_blocked.saturating_add(1);
            }
            _ => {}
        }
    }
}

/// Encode static and Wi-Fi profiles into `out` in `CRNNET01` binary format with trailing IEEE
/// CRC32, clearing and reusing `out`'s existing allocation.
pub fn encode_profile_store_into(
    static_profiles: &[NetworkProfile],
    wifi_profiles: &[WifiNetworkProfile],
    out: &mut Vec<u8>,
) -> Result<(), RoutePolicyError> {
    if static_profiles.len() > MAX_STATIC_PROFILES || wifi_profiles.len() > MAX_WIFI_PROFILES {
        return Err(RoutePolicyError::CapacityExceeded);
    }
    for profile in static_profiles {
        profile.validate()?;
    }

    let mut exact_len =
        STORE_HEADER_BYTES + static_profiles.len() * STATIC_PROFILE_WIRE_BYTES + STORE_CRC_BYTES;
    for w in wifi_profiles {
        exact_len += 12 + w.ssid.len() + w.passphrase.len();
    }

    out.clear();
    out.reserve(exact_len);
    out.extend_from_slice(&PROFILE_STORE_MAGIC);
    out.extend_from_slice(&PROFILE_STORE_VERSION.to_le_bytes());
    out.extend_from_slice(&(static_profiles.len() as u16).to_le_bytes());
    out.extend_from_slice(&(wifi_profiles.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    for p in static_profiles {
        let mut flags = 0u8;
        if p.never_default {
            flags |= PROFILE_FLAG_NEVER_DEFAULT;
        }
        if p.gateway.is_some() {
            flags |= PROFILE_FLAG_HAS_GATEWAY;
        }
        if p.dns_servers[0].is_some() {
            flags |= PROFILE_FLAG_HAS_DNS0;
        }
        if p.dns_servers[1].is_some() {
            flags |= PROFILE_FLAG_HAS_DNS1;
        }
        out.extend_from_slice(&p.mac.0);
        out.push(p.kind.to_u8());
        out.push(flags);
        out.extend_from_slice(&p.cidr.addr.0);
        out.push(p.cidr.prefix_len);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&p.gateway.unwrap_or(Ipv4Addr::UNSPECIFIED).0);
        out.extend_from_slice(&p.dns_servers[0].unwrap_or(Ipv4Addr::UNSPECIFIED).0);
        out.extend_from_slice(&p.dns_servers[1].unwrap_or(Ipv4Addr::UNSPECIFIED).0);
        out.extend_from_slice(&p.metric.0.to_le_bytes());
    }

    for w in wifi_profiles {
        let ssid_bytes = w.ssid.as_bytes();
        out.push(ssid_bytes.len() as u8);
        out.push(w.security.to_u8());
        out.extend_from_slice(&w.autoconnect_priority.to_le_bytes());
        match w.bound_mac {
            Some(mac) => {
                out.push(1);
                out.extend_from_slice(&mac.0);
            }
            None => {
                out.push(0);
                out.extend_from_slice(&[0u8; 6]);
            }
        }
        out.push(w.passphrase.len() as u8);
        out.extend_from_slice(ssid_bytes);
        out.extend_from_slice(&w.passphrase);
    }

    let crc = crc32_ieee(out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(())
}

/// Encode static and Wi-Fi profiles into the `CRNNET01` binary format with trailing IEEE CRC32.
pub fn encode_profile_store(
    static_profiles: &[NetworkProfile],
    wifi_profiles: &[WifiNetworkProfile],
) -> Result<Vec<u8>, RoutePolicyError> {
    let mut buf = Vec::new();
    encode_profile_store_into(static_profiles, wifi_profiles, &mut buf)?;
    Ok(buf)
}

/// Decode and validate a CRC32-authenticated `CRNNET01` persistent profile store fail-closed.
pub fn decode_profile_store(bytes: &[u8]) -> Result<ProfileStoreSnapshot, ProfileStoreError> {
    if bytes.len() < STORE_HEADER_BYTES + STORE_CRC_BYTES {
        return Err(ProfileStoreError::Truncated);
    }
    if bytes[0..8] != PROFILE_STORE_MAGIC {
        return Err(ProfileStoreError::InvalidMagic);
    }
    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if version != PROFILE_STORE_VERSION {
        return Err(ProfileStoreError::UnsupportedVersion);
    }
    let payload_end = bytes.len() - STORE_CRC_BYTES;
    let stored_crc = u32::from_le_bytes([
        bytes[payload_end],
        bytes[payload_end + 1],
        bytes[payload_end + 2],
        bytes[payload_end + 3],
    ]);
    if stored_crc != crc32_ieee(&bytes[..payload_end]) {
        return Err(ProfileStoreError::CrcMismatch);
    }

    let static_count = usize::from(u16::from_le_bytes([bytes[10], bytes[11]]));
    let wifi_count = usize::from(u16::from_le_bytes([bytes[12], bytes[13]]));
    if static_count > MAX_STATIC_PROFILES || wifi_count > MAX_WIFI_PROFILES {
        return Err(ProfileStoreError::MalformedLayout);
    }

    let mut pos = STORE_HEADER_BYTES;
    let mut static_profiles = Vec::with_capacity(static_count);
    for _ in 0..static_count {
        if pos + STATIC_PROFILE_WIRE_BYTES > payload_end {
            return Err(ProfileStoreError::Truncated);
        }
        let rec = &bytes[pos..pos + STATIC_PROFILE_WIRE_BYTES];
        pos += STATIC_PROFILE_WIRE_BYTES;
        let mac = MacAddress([rec[0], rec[1], rec[2], rec[3], rec[4], rec[5]]);
        let kind = InterfaceKind::from_u8(rec[6]).ok_or(ProfileStoreError::InvalidDiscriminant)?;
        let flags = rec[7];
        let cidr = Ipv4Cidr::new(Ipv4Addr([rec[8], rec[9], rec[10], rec[11]]), rec[12]).ok_or(
            ProfileStoreError::PolicyViolation(RoutePolicyError::InvalidCidr),
        )?;
        let gateway = ((flags & PROFILE_FLAG_HAS_GATEWAY) != 0)
            .then_some(Ipv4Addr([rec[16], rec[17], rec[18], rec[19]]));
        let dns0 = ((flags & PROFILE_FLAG_HAS_DNS0) != 0)
            .then_some(Ipv4Addr([rec[20], rec[21], rec[22], rec[23]]));
        let dns1 = ((flags & PROFILE_FLAG_HAS_DNS1) != 0)
            .then_some(Ipv4Addr([rec[24], rec[25], rec[26], rec[27]]));
        let metric = RouteMetric(u32::from_le_bytes([rec[28], rec[29], rec[30], rec[31]]));
        let profile = NetworkProfile {
            mac,
            kind,
            cidr,
            gateway,
            dns_servers: [dns0, dns1],
            metric,
            never_default: (flags & PROFILE_FLAG_NEVER_DEFAULT) != 0,
        };
        profile
            .validate()
            .map_err(ProfileStoreError::PolicyViolation)?;
        static_profiles.push(profile);
    }

    let mut wifi_profiles = Vec::with_capacity(wifi_count);
    for _ in 0..wifi_count {
        if pos + 12 > payload_end {
            return Err(ProfileStoreError::Truncated);
        }
        let ssid_len = usize::from(bytes[pos]);
        let security =
            WifiSecurity::from_u8(bytes[pos + 1]).ok_or(ProfileStoreError::InvalidDiscriminant)?;
        let priority = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
        let has_mac = bytes[pos + 4];
        let bound_mac = match has_mac {
            0 => None,
            1 => Some(MacAddress([
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
                bytes[pos + 8],
                bytes[pos + 9],
                bytes[pos + 10],
            ])),
            _ => return Err(ProfileStoreError::MalformedLayout),
        };
        let pass_len = usize::from(bytes[pos + 11]);
        pos += 12;
        if pos + ssid_len + pass_len > payload_end {
            return Err(ProfileStoreError::Truncated);
        }
        let ssid_str = core::str::from_utf8(&bytes[pos..pos + ssid_len])
            .map_err(|_| ProfileStoreError::InvalidUtf8)?;
        let pass_slice = &bytes[pos + ssid_len..pos + ssid_len + pass_len];
        pos += ssid_len + pass_len;
        let pass_opt = (!pass_slice.is_empty()).then_some(pass_slice);
        let wifi = WifiNetworkProfile::new(
            String::from(ssid_str),
            security,
            priority,
            bound_mac,
            pass_opt,
        )
        .map_err(ProfileStoreError::PolicyViolation)?;
        wifi_profiles.push(wifi);
    }

    if pos != payload_end {
        return Err(ProfileStoreError::MalformedLayout);
    }

    // Validate cross-profile duplicate/collision invariants in-place without cloning profiles.
    validate_store_cross_invariants(&static_profiles, &wifi_profiles)
        .map_err(ProfileStoreError::PolicyViolation)?;

    Ok(ProfileStoreSnapshot {
        static_profiles,
        wifi_profiles,
    })
}

fn validate_store_cross_invariants(
    static_profiles: &[NetworkProfile],
    wifi_profiles: &[WifiNetworkProfile],
) -> Result<(), RoutePolicyError> {
    for (i, cur) in static_profiles.iter().enumerate() {
        for prev in &static_profiles[..i] {
            if prev.mac == cur.mac {
                return Err(RoutePolicyError::DuplicateProfile);
            }
        }
        if cur.kind != InterfaceKind::Loopback {
            for prev in &static_profiles[..i] {
                if prev.kind != InterfaceKind::Loopback && cur.cidr.overlaps(&prev.cidr) {
                    if prev.kind.is_primary_lan_tier() || cur.kind.is_primary_lan_tier() {
                        return Err(RoutePolicyError::SubnetCollisionWithPrimaryLan);
                    }
                    return Err(RoutePolicyError::SubnetCollision);
                }
            }
        }
    }
    for (i, cur) in wifi_profiles.iter().enumerate() {
        for prev in &wifi_profiles[..i] {
            if prev.ssid() == cur.ssid() && prev.bound_mac() == cur.bound_mac() {
                return Err(RoutePolicyError::DuplicateProfile);
            }
        }
    }
    Ok(())
}

const fn prefix_mask(prefix_len: u8) -> u32 {
    if prefix_len == 0 {
        0
    } else if prefix_len >= 32 {
        u32::MAX
    } else {
        u32::MAX << (32 - prefix_len)
    }
}

fn validate_tier_route_rules(
    kind: InterfaceKind,
    cidr: Ipv4Cidr,
    gateway: Option<Ipv4Addr>,
    metric: RouteMetric,
    never_default: bool,
) -> Result<(), RoutePolicyError> {
    match kind {
        InterfaceKind::UsbPeripheralNcm => {
            if !never_default || gateway.is_some() {
                return Err(RoutePolicyError::UsbPeripheralDefaultRouteForbidden);
            }
            if metric.0 <= METRIC_WIFI_STATION {
                return Err(RoutePolicyError::MetricHijackForbidden);
            }
        }
        InterfaceKind::UsbExplicitUplink => {
            if metric.0 <= METRIC_WIFI_STATION {
                return Err(RoutePolicyError::MetricHijackForbidden);
            }
        }
        InterfaceKind::WifiStation => {
            if metric.0 <= METRIC_PHYSICAL_ETHERNET {
                return Err(RoutePolicyError::MetricHijackForbidden);
            }
        }
        InterfaceKind::PhysicalEthernet => {
            if metric.0 == 0 {
                return Err(RoutePolicyError::MetricHijackForbidden);
            }
        }
        InterfaceKind::Loopback => {
            if !never_default || gateway.is_some() {
                return Err(RoutePolicyError::DefaultRouteForbiddenForProfile);
            }
        }
    }

    if never_default && gateway.is_some() {
        return Err(RoutePolicyError::DefaultRouteForbiddenForProfile);
    }

    if let Some(gw) = gateway
        && (!cidr.contains(gw)
            || gw == cidr.addr
            || gw.is_unspecified()
            || gw.is_broadcast()
            || gw.is_multicast())
    {
        return Err(RoutePolicyError::InvalidGateway);
    }
    Ok(())
}

fn apply_profile_fields(iface: &mut NetworkInterface, profile: &NetworkProfile) {
    iface.assigned_cidr = Some(profile.cidr);
    iface.gateway = profile.gateway;
    iface.dns_servers = profile.dns_servers;
    iface.metric = profile.metric;
    iface.never_default = profile.never_default;
    iface.bound_profile_mac = Some(profile.mac);
}

/// Run a deterministic self-test verifying USB-before-Ethernet zero-hijack boot ordering,
/// subnet collision rejection, Ethernet <-> Wi-Fi failover/failback, multi-peer routing,
/// 1,008 adversarial hijack/spoof probes, 100 hotplug churn cycles, `CRNNET01` persistence,
/// and Wi-Fi passphrase redaction.
pub fn run_selftest() -> NetRouteSelftestReport {
    let mut passed = true;
    let eth_mac = MacAddress([0x70, 0x85, 0xC2, 0x10, 0x20, 0x30]);
    let wifi_mac = MacAddress([0xA4, 0x6B, 0xB6, 0x40, 0x50, 0x60]);
    let usb_mac = MacAddress([0x02, 0x1A, 0x2B, 0x3C, 0x4D, 0x5E]);

    let eth_cidr = Ipv4Cidr::new(Ipv4Addr::new(192, 168, 50, 28), 24).unwrap();
    let eth_gw = Ipv4Addr::new(192, 168, 50, 1);
    let wifi_cidr = Ipv4Cidr::new(Ipv4Addr::new(192, 168, 60, 42), 24).unwrap();
    let wifi_gw = Ipv4Addr::new(192, 168, 60, 1);
    let usb_cidr = Ipv4Cidr::new(Ipv4Addr::new(10, 250, 0, 1), 30).unwrap();

    let eth_profile = NetworkProfile {
        mac: eth_mac,
        kind: InterfaceKind::PhysicalEthernet,
        cidr: eth_cidr,
        gateway: Some(eth_gw),
        dns_servers: [Some(Ipv4Addr::new(1, 1, 1, 1)), None],
        metric: RouteMetric(METRIC_PHYSICAL_ETHERNET),
        never_default: false,
    };

    let mut engine = RoutePolicyEngine::new();
    let secret = b"CranosWifiPassphraseSecret!";
    let wifi_prof = match WifiNetworkProfile::new(
        String::from("LabNet"),
        WifiSecurity::Wpa3Sae,
        10,
        Some(wifi_mac),
        Some(secret),
    ) {
        Ok(p) => p,
        Err(_) => return failed_selftest_report(),
    };
    if engine.add_static_profile(eth_profile).is_err()
        || engine.add_wifi_profile(wifi_prof).is_err()
    {
        return failed_selftest_report();
    }

    // 1. USB-before-Ethernet boot regression.
    let usb_id = InterfaceId(1);
    let eth_id = InterfaceId(2);
    let wifi_id = InterfaceId(3);
    let mut usb_before_ethernet_verified = true;
    if engine
        .attach_interface(
            usb_id,
            String::from("usbncm0"),
            InterfaceKind::UsbPeripheralNcm,
            usb_mac,
            LinkState::Up,
        )
        .is_err()
    {
        usb_before_ethernet_verified = false;
    }
    // USB enumerating first must NOT receive Ethernet's static profile or claim default route.
    if engine
        .interface(usb_id)
        .is_none_or(|i| i.assigned_cidr.is_some() || !i.never_default)
    {
        usb_before_ethernet_verified = false;
    }
    // Attempting to assign overlapping primary LAN CIDR to USB must fail closed.
    if engine.configure_interface(
        usb_id,
        Ipv4Cidr::new(Ipv4Addr::new(192, 168, 50, 2), 24).unwrap(),
        None,
        None,
        true,
    ) != Err(RoutePolicyError::SubnetCollisionWithPrimaryLan)
    {
        usb_before_ethernet_verified = false;
    }
    // Assigning isolated link-local/private CIDR works without claiming default route.
    if engine
        .configure_interface(usb_id, usb_cidr, None, None, true)
        .is_err()
        || engine.compute_routes().default_route.is_some()
    {
        usb_before_ethernet_verified = false;
    }
    // Ethernet enumerates afterwards and claims its MAC-bound static profile & default route.
    if engine
        .attach_interface(
            eth_id,
            String::from("eth0"),
            InterfaceKind::PhysicalEthernet,
            eth_mac,
            LinkState::Up,
        )
        .is_err()
    {
        usb_before_ethernet_verified = false;
    }
    let routes_eth = engine.compute_routes();
    if routes_eth
        .default_route
        .is_none_or(|r| r.interface_id != eth_id || r.gateway != Some(eth_gw))
    {
        usb_before_ethernet_verified = false;
    }
    if !usb_before_ethernet_verified {
        passed = false;
    }

    // 2. Ethernet <-> Wi-Fi failover/failback + simultaneous multi-peer reachability.
    let mut failover_failback_verified = true;
    let mut multi_peer_routing_verified = true;
    if engine
        .attach_interface(
            wifi_id,
            String::from("wlan0"),
            InterfaceKind::WifiStation,
            wifi_mac,
            LinkState::Up,
        )
        .is_err()
        || engine
            .configure_interface(wifi_id, wifi_cidr, Some(wifi_gw), None, false)
            .is_err()
    {
        failover_failback_verified = false;
        multi_peer_routing_verified = false;
    }
    let all_up = engine.compute_routes();
    if all_up
        .lookup(Ipv4Addr::new(192, 168, 50, 9))
        .is_none_or(|r| r.interface_id != eth_id)
        || all_up
            .lookup(Ipv4Addr::new(192, 168, 60, 9))
            .is_none_or(|r| r.interface_id != wifi_id)
        || all_up
            .lookup(Ipv4Addr::new(10, 250, 0, 2))
            .is_none_or(|r| r.interface_id != usb_id)
        || all_up
            .lookup(Ipv4Addr::new(8, 8, 8, 8))
            .is_none_or(|r| r.interface_id != eth_id)
    {
        multi_peer_routing_verified = false;
    }
    // Ethernet down -> Wi-Fi takes default cleanly; Ethernet up -> Ethernet reclaims default.
    if engine.set_link_state(eth_id, LinkState::Down).is_err()
        || engine
            .compute_routes()
            .default_route
            .is_none_or(|r| r.interface_id != wifi_id)
        || engine.set_link_state(eth_id, LinkState::Up).is_err()
        || engine
            .compute_routes()
            .default_route
            .is_none_or(|r| r.interface_id != eth_id)
    {
        failover_failback_verified = false;
    }
    if !failover_failback_verified || !multi_peer_routing_verified {
        passed = false;
    }

    // 3. 1,008 adversarial route-hijack / MAC-spoof / collision probes.
    let mut adversarial_tested = 0u32;
    let mut adversarial_denied = 0u32;
    let mut unauthorized_hijacks = 0u64;
    for i in 0u32..1_008 {
        adversarial_tested += 1;
        let denied = match i % 6 {
            0 => engine
                .configure_interface(
                    usb_id,
                    usb_cidr,
                    Some(Ipv4Addr::new(10, 250, 0, 2)),
                    None,
                    false,
                )
                .is_err(),
            1 => engine
                .configure_interface(usb_id, usb_cidr, None, Some(RouteMetric(50)), true)
                .is_err(),
            2 => engine.apply_profile_to_interface(eth_mac, usb_id).is_err(),
            3 => engine.apply_profile_to_interface(eth_mac, wifi_id).is_err(),
            4 => engine
                .configure_interface(
                    usb_id,
                    Ipv4Cidr::new(Ipv4Addr::new(192, 168, 50, ((i % 200) + 30) as u8), 24).unwrap(),
                    None,
                    None,
                    true,
                )
                .is_err(),
            _ => engine
                .configure_interface(
                    wifi_id,
                    wifi_cidr,
                    Some(wifi_gw),
                    Some(RouteMetric(90)),
                    false,
                )
                .is_err(),
        };
        if denied {
            adversarial_denied += 1;
        } else {
            unauthorized_hijacks += 1;
            passed = false;
        }
        if engine
            .compute_routes()
            .default_route
            .is_none_or(|r| r.interface_id != eth_id)
        {
            unauthorized_hijacks += 1;
            passed = false;
        }
    }

    // 4. 100 hotplug churn cycles on USB-NCM peripheral.
    let mut churn_cycles = 0u32;
    for c in 0u32..100 {
        let dyn_id = InterfaceId(100 + c);
        let dyn_mac = MacAddress([0x02, 0x55, (c >> 8) as u8, (c & 0xFF) as u8, 0x11, 0x22]);
        let dyn_cidr = Ipv4Cidr::new(Ipv4Addr::new(10, 251, (c % 250) as u8, 1), 30).unwrap();
        let mut if_name = String::with_capacity(8);
        let _ = write!(&mut if_name, "usb{c}");
        if engine
            .attach_interface(
                dyn_id,
                if_name,
                InterfaceKind::UsbPeripheralNcm,
                dyn_mac,
                LinkState::Up,
            )
            .is_err()
            || engine
                .configure_interface(dyn_id, dyn_cidr, None, None, true)
                .is_err()
            || engine
                .compute_routes()
                .default_route
                .is_none_or(|r| r.interface_id != eth_id)
            || engine.detach_interface(dyn_id).is_err()
        {
            passed = false;
            break;
        }
        churn_cycles += 1;
    }

    // 5. CRNNET01 persistence round-trip + CRC tamper rejection + secret redaction.
    let mut persistence_roundtrip_verified = false;
    if let Ok(encoded) = engine.encode_profile_store()
        && let Ok(reloaded) = RoutePolicyEngine::from_profile_store(&encoded)
    {
        let mut tampered = encoded;
        tampered[18] ^= 0x01;
        if decode_profile_store(&tampered) == Err(ProfileStoreError::CrcMismatch)
            && reloaded.static_profiles() == engine.static_profiles()
            && reloaded.wifi_profile_summaries() == engine.wifi_profile_summaries()
        {
            persistence_roundtrip_verified = true;
        }
    }
    let summary = engine.status_summary();
    let secret_redaction_verified = !summary.contains("CranosWifiPassphraseSecret!")
        && engine
            .wifi_profile_summaries()
            .first()
            .is_some_and(|w| w.has_passphrase);
    if !persistence_roundtrip_verified || !secret_redaction_verified {
        passed = false;
    }
    if engine.stats().attached_interfaces != 3
        || adversarial_denied != adversarial_tested
        || churn_cycles != 100
    {
        passed = false;
    }

    NetRouteSelftestReport {
        passed,
        usb_before_ethernet_verified,
        failover_failback_verified,
        multi_peer_routing_verified,
        adversarial_probes_tested: adversarial_tested,
        adversarial_probes_denied: adversarial_denied,
        unauthorized_hijacks,
        hotplug_churn_cycles: churn_cycles,
        persistence_roundtrip_verified,
        secret_redaction_verified,
    }
}

fn failed_selftest_report() -> NetRouteSelftestReport {
    NetRouteSelftestReport {
        passed: false,
        usb_before_ethernet_verified: false,
        failover_failback_verified: false,
        multi_peer_routing_verified: false,
        adversarial_probes_tested: 0,
        adversarial_probes_denied: 0,
        unauthorized_hijacks: 0,
        hotplug_churn_cycles: 0,
        persistence_roundtrip_verified: false,
        secret_redaction_verified: false,
    }
}
