#![forbid(unsafe_code)]
//! Hardware- and service-agnostic multi-interface IPv4 L2/L3 state, neighbor caches,
//! cross-interface duplicate broadcast suppression, and generic UDP port subscriptions.
//!
//! Zero device IDs or upper-layer service ports belong here: wired Ethernet, Wi-Fi, and future
//! userspace network drivers register interfaces through [`NetRouter`], while services subscribe
//! to UDP ports dynamically and receive exact ingress `(iface, local_ip)` metadata.

use alloc::{string::String, vec::Vec};

/// Stable opaque identifier for a registered network interface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IfaceId(pub u16);

/// Physical link medium of an interface (pure L2 classification, no vendor/service identity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkKind {
    Ethernet,
    Wifi,
}

impl LinkKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ethernet => "ethernet",
            Self::Wifi => "wifi",
        }
    }

    /// Lower numeric priority is preferred when multiple interfaces can reach a destination.
    pub const fn default_priority(self) -> u8 {
        match self {
            Self::Ethernet => 10,
            Self::Wifi => 20,
        }
    }
}

/// Active IPv4 addressing and routing configuration attached to one interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ipv4Lease {
    pub ip: [u8; 4],
    pub mask: [u8; 4],
    pub gw: [u8; 4],
    pub dns: [u8; 4],
    pub from_dhcp: bool,
}

impl Ipv4Lease {
    pub const fn is_configured(&self) -> bool {
        self.ip[0] != 0 || self.ip[1] != 0 || self.ip[2] != 0 || self.ip[3] != 0
    }

    pub const fn has_gateway(&self) -> bool {
        self.gw[0] != 0 || self.gw[1] != 0 || self.gw[2] != 0 || self.gw[3] != 0
    }

    pub const fn prefix_len(&self) -> u32 {
        let mask = u32::from_be_bytes(self.mask);
        let ones = mask.leading_ones();
        if mask.count_ones() == ones { ones } else { 0 }
    }

    pub const fn same_subnet(&self, dst: [u8; 4]) -> bool {
        if !self.is_configured() || self.prefix_len() == 0 {
            return false;
        }
        (dst[0] & self.mask[0]) == (self.ip[0] & self.mask[0])
            && (dst[1] & self.mask[1]) == (self.ip[1] & self.mask[1])
            && (dst[2] & self.mask[2]) == (self.ip[2] & self.mask[2])
            && (dst[3] & self.mask[3]) == (self.ip[3] & self.mask[3])
    }

    pub const fn subnet_broadcast(&self) -> Option<[u8; 4]> {
        if !self.is_configured()
            || (self.mask[0] == 0 && self.mask[1] == 0 && self.mask[2] == 0 && self.mask[3] == 0)
        {
            return None;
        }
        Some([
            self.ip[0] | !self.mask[0],
            self.ip[1] | !self.mask[1],
            self.ip[2] | !self.mask[2],
            self.ip[3] | !self.mask[3],
        ])
    }

    pub fn matches_broadcast(&self, dst: [u8; 4]) -> bool {
        self.is_configured()
            && (dst == [255, 255, 255, 255] || self.subnet_broadcast() == Some(dst))
    }

    pub const fn next_hop(&self, dst: [u8; 4]) -> [u8; 4] {
        if !self.is_configured() || !self.has_gateway() || self.same_subnet(dst) {
            dst
        } else {
            self.gw
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct NeighborEntry {
    ip: [u8; 4],
    mac: [u8; 6],
}

const NEIGHBOR_TABLE_SIZE: usize = 64;

/// Per-interface IPv4-to-MAC neighbor (ARP) cache.
#[derive(Clone, Debug)]
pub struct NeighborTable {
    entries: [NeighborEntry; NEIGHBOR_TABLE_SIZE],
    len: usize,
}

impl Default for NeighborTable {
    fn default() -> Self {
        Self::new()
    }
}

impl NeighborTable {
    pub const fn new() -> Self {
        Self {
            entries: [NeighborEntry {
                ip: [0; 4],
                mac: [0; 6],
            }; NEIGHBOR_TABLE_SIZE],
            len: 0,
        }
    }

    pub fn insert(&mut self, ip: [u8; 4], mac: [u8; 6]) {
        if ip == [0; 4] || mac == [0; 6] || mac == [0xFF; 6] {
            return;
        }
        for e in &mut self.entries[..self.len] {
            if e.ip == ip {
                e.mac = mac;
                return;
            }
        }
        if self.len < NEIGHBOR_TABLE_SIZE {
            self.entries[self.len] = NeighborEntry { ip, mac };
            self.len += 1;
            return;
        }
        let slot = (ip[3] as usize) % NEIGHBOR_TABLE_SIZE;
        self.entries[slot] = NeighborEntry { ip, mac };
    }

    pub fn lookup(&self, ip: [u8; 4]) -> Option<[u8; 6]> {
        self.entries[..self.len]
            .iter()
            .find(|e| e.ip == ip)
            .map(|e| e.mac)
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = ([u8; 4], [u8; 6])> + '_ {
        self.entries[..self.len].iter().map(|e| (e.ip, e.mac))
    }
}

/// Complete L2/L3 state owned independently by a single network interface.
#[derive(Clone, Debug)]
pub struct InterfaceState {
    pub id: IfaceId,
    pub name: String,
    pub kind: LinkKind,
    pub mac: [u8; 6],
    pub link_up: bool,
    pub speed_mbps: u32,
    pub full_duplex: bool,
    pub priority: u8,
    pub ipv4: Option<Ipv4Lease>,
    pub neighbors: NeighborTable,
}

impl InterfaceState {
    pub fn ip(&self) -> [u8; 4] {
        self.ipv4.map_or([0; 4], |l| l.ip)
    }

    pub fn is_routable(&self) -> bool {
        self.link_up && self.ipv4.is_some_and(|l| l.is_configured())
    }
}

/// Opaque handle returned when a service registers a UDP port subscription.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UdpSubId(pub u16);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UdpSubscription {
    id: UdpSubId,
    port: u16,
    allow_broadcast: bool,
}

/// Borrowed parameters for dispatching one inbound IPv4 UDP packet on an interface.
#[derive(Clone, Copy, Debug)]
pub struct UdpIngress<'a> {
    pub iface: IfaceId,
    pub src_mac: [u8; 6],
    pub src_ip: [u8; 4],
    pub dst_ip: [u8; 4],
    pub udp: &'a [u8],
    pub now_ns: u64,
}

/// Borrowed view of an inbound UDP datagram for zero-allocation dispatch callbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UdpDatagramRef<'a> {
    pub iface: IfaceId,
    pub local_ip: [u8; 4],
    pub src_ip: [u8; 4],
    pub src_mac: [u8; 6],
    pub src_port: u16,
    pub dst_ip: [u8; 4],
    pub dst_port: u16,
    pub is_broadcast: bool,
    pub payload: &'a [u8],
}

/// Inbound UDP datagram preserving exact ingress interface and local destination IPv4.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UdpDatagram {
    pub iface: IfaceId,
    pub local_ip: [u8; 4],
    pub src_ip: [u8; 4],
    pub src_mac: [u8; 6],
    pub src_port: u16,
    pub dst_ip: [u8; 4],
    pub dst_port: u16,
    pub is_broadcast: bool,
    pub payload: Vec<u8>,
}

impl UdpDatagramRef<'_> {
    /// Materializes an owned [`UdpDatagram`] by copying `payload`.
    pub fn to_owned(&self) -> UdpDatagram {
        UdpDatagram {
            iface: self.iface,
            local_ip: self.local_ip,
            src_ip: self.src_ip,
            src_mac: self.src_mac,
            src_port: self.src_port,
            dst_ip: self.dst_ip,
            dst_port: self.dst_port,
            is_broadcast: self.is_broadcast,
            payload: self.payload.to_vec(),
        }
    }
}

/// Resolved outbound route for an IPv4 packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EgressRoute {
    pub iface: IfaceId,
    pub local_ip: [u8; 4],
    pub local_mac: [u8; 6],
    pub next_hop: [u8; 4],
    pub next_hop_mac: Option<[u8; 6]>,
}

const BROADCAST_DEDUP_SLOTS: usize = 32;
/// Window within which an identical broadcast arriving on a different interface is suppressed.
pub const BROADCAST_DEDUP_WINDOW_NS: u64 = 50_000_000;
const MAX_UDP_SUBSCRIPTIONS: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BroadcastKey {
    src_mac: [u8; 6],
    src_ip: [u8; 4],
    dst_ip: [u8; 4],
    src_port: u16,
    dst_port: u16,
    payload_len: u16,
    payload_hash: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct DedupEntry {
    key: BroadcastKey,
    first_iface: IfaceId,
    seen_ns: u64,
    valid: bool,
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Multi-interface L2/L3 routing table, per-interface ARP owner, broadcast deduplicator, and
/// generic UDP port subscription registry.
#[derive(Clone, Debug)]
pub struct NetRouter {
    airgap: bool,
    interfaces: Vec<InterfaceState>,
    next_iface_id: u16,
    udp_subs: Vec<UdpSubscription>,
    next_sub_id: u16,
    dedup: [DedupEntry; BROADCAST_DEDUP_SLOTS],
    dedup_cursor: usize,
}

impl Default for NetRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl NetRouter {
    pub const fn new() -> Self {
        Self {
            airgap: false,
            interfaces: Vec::new(),
            next_iface_id: 1,
            udp_subs: Vec::new(),
            next_sub_id: 1,
            dedup: [DedupEntry {
                key: BroadcastKey {
                    src_mac: [0; 6],
                    src_ip: [0; 4],
                    dst_ip: [0; 4],
                    src_port: 0,
                    dst_port: 0,
                    payload_len: 0,
                    payload_hash: 0,
                },
                first_iface: IfaceId(0),
                seen_ns: 0,
                valid: false,
            }; BROADCAST_DEDUP_SLOTS],
            dedup_cursor: 0,
        }
    }

    pub fn set_airgap(&mut self, enabled: bool) {
        self.airgap = enabled;
        if enabled {
            self.interfaces.clear();
            self.udp_subs.clear();
        }
    }

    pub const fn is_airgap(&self) -> bool {
        self.airgap
    }

    pub fn has_interfaces(&self) -> bool {
        !self.interfaces.is_empty()
    }

    pub fn is_ready(&self) -> bool {
        !self.airgap && !self.interfaces.is_empty()
    }

    /// Registers a new physical or logical L2 interface, refusing when air-gap mode is active.
    pub fn try_register_interface(
        &mut self,
        name: String,
        kind: LinkKind,
        mac: [u8; 6],
        priority: Option<u8>,
    ) -> Result<IfaceId, &'static str> {
        if self.airgap {
            return Err("airgap mode active");
        }
        let mut id = IfaceId(self.next_iface_id);
        while id.0 == 0 || self.interfaces.iter().any(|i| i.id == id) {
            id.0 = id.0.wrapping_add(1).max(1);
        }
        self.next_iface_id = id.0.wrapping_add(1).max(1);
        self.interfaces.push(InterfaceState {
            id,
            name,
            kind,
            mac,
            link_up: false,
            speed_mbps: 0,
            full_duplex: true,
            priority: priority.unwrap_or_else(|| kind.default_priority()),
            ipv4: None,
            neighbors: NeighborTable::new(),
        });
        Ok(id)
    }

    /// Registers a new physical or logical L2 interface with independent IP/ARP state.
    pub fn register_interface(
        &mut self,
        name: String,
        kind: LinkKind,
        mac: [u8; 6],
        priority: Option<u8>,
    ) -> IfaceId {
        self.try_register_interface(name, kind, mac, priority)
            .expect("register_interface called while airgap mode is active")
    }

    pub fn interfaces(&self) -> &[InterfaceState] {
        &self.interfaces
    }

    pub fn interface(&self, id: IfaceId) -> Option<&InterfaceState> {
        self.interfaces.iter().find(|i| i.id == id)
    }

    pub fn interface_mut(&mut self, id: IfaceId) -> Option<&mut InterfaceState> {
        self.interfaces.iter_mut().find(|i| i.id == id)
    }

    /// Updates link status for one interface without disturbing any other interface.
    /// Returns `true` when the interface transitioned from `up` to `down`.
    pub fn set_link(&mut self, id: IfaceId, up: bool, speed_mbps: u32, full_duplex: bool) -> bool {
        let Some(iface) = self.interface_mut(id) else {
            return false;
        };
        let went_down = iface.link_up && !up;
        iface.link_up = up;
        iface.speed_mbps = if up { speed_mbps } else { 0 };
        iface.full_duplex = full_duplex;
        if went_down {
            iface.neighbors.clear();
        }
        went_down
    }

    pub fn set_ipv4(&mut self, id: IfaceId, lease: Option<Ipv4Lease>) {
        if let Some(iface) = self.interface_mut(id) {
            iface.ipv4 = lease;
        }
    }

    pub fn record_neighbor(&mut self, id: IfaceId, ip: [u8; 4], mac: [u8; 6]) {
        if let Some(iface) = self.interface_mut(id) {
            iface.neighbors.insert(ip, mac);
        }
    }

    pub fn is_local_mac(&self, mac: [u8; 6]) -> bool {
        mac != [0; 6] && self.interfaces.iter().any(|i| i.mac == mac)
    }

    /// Returns the preferred active interface for status display and default outbound sockets.
    pub fn primary_interface(&self) -> Option<&InterfaceState> {
        self.interfaces
            .iter()
            .filter(|i| i.is_routable())
            .min_by_key(|i| (i.priority, i.id))
            .or_else(|| {
                self.interfaces
                    .iter()
                    .filter(|i| i.link_up)
                    .min_by_key(|i| (i.priority, i.id))
            })
            .or_else(|| self.interfaces.first())
    }

    /// Subscribes an independent service consumer to inbound UDP datagrams on `port`.
    pub fn subscribe_udp(
        &mut self,
        port: u16,
        allow_broadcast: bool,
    ) -> Result<UdpSubId, &'static str> {
        if self.airgap {
            return Err("airgap mode active");
        }
        if port == 0 {
            return Err("invalid UDP port 0");
        }
        if self.udp_subs.len() >= MAX_UDP_SUBSCRIPTIONS {
            return Err("UDP subscription table full");
        }
        let mut id = UdpSubId(self.next_sub_id);
        while id.0 == 0 || self.udp_subs.iter().any(|s| s.id == id) {
            id.0 = id.0.wrapping_add(1).max(1);
        }
        self.next_sub_id = id.0.wrapping_add(1).max(1);
        self.udp_subs.push(UdpSubscription {
            id,
            port,
            allow_broadcast,
        });
        Ok(id)
    }

    pub fn unsubscribe_udp(&mut self, id: UdpSubId) -> bool {
        if let Some(pos) = self.udp_subs.iter().position(|s| s.id == id) {
            self.udp_subs.swap_remove(pos);
            true
        } else {
            false
        }
    }

    /// Returns `true` if any active subscriber receives broadcast UDP datagrams on `dst_port`.
    pub fn wants_udp_broadcast(&self, dst_port: u16) -> bool {
        self.udp_subs
            .iter()
            .any(|s| s.port == dst_port && s.allow_broadcast)
    }

    /// Resolves the outbound interface, source IP/MAC, and next-hop MAC for `dst_ip`.
    ///
    /// - When `pinned_iface` is `Some(id)`, routing is strictly confined to that interface and
    ///   fails closed (`None`) if that interface is down, unconfigured, or has no route (neither
    ///   broadcast, same-subnet, nor default gateway) to `dst_ip`.
    /// - Otherwise prefers the longest matching connected prefix (then lowest priority), then a
    ///   connected interface with a default gateway (by lowest priority).
    pub fn select_egress(
        &self,
        pinned_iface: Option<IfaceId>,
        dst_ip: [u8; 4],
    ) -> Option<EgressRoute> {
        if self.airgap || self.interfaces.is_empty() {
            return None;
        }
        let iface = if let Some(id) = pinned_iface {
            let i = self.interface(id)?;
            if !i.is_routable() {
                return None;
            }
            i
        } else {
            let want_bcast = dst_ip == [255, 255, 255, 255];
            let mut best_direct: Option<(u32, u8, IfaceId, &InterfaceState)> = None;
            let mut best_gw: Option<(u8, IfaceId, &InterfaceState)> = None;
            let mut best_bcast: Option<(u8, IfaceId, &InterfaceState)> = None;
            for candidate in &self.interfaces {
                let Some(lease) = candidate
                    .ipv4
                    .filter(|l| candidate.link_up && l.is_configured())
                else {
                    continue;
                };
                if lease.same_subnet(dst_ip) {
                    let plen = lease.prefix_len();
                    let replace = best_direct.is_none_or(|(bp, bprio, bid, _)| {
                        plen > bp
                            || (plen == bp && (candidate.priority, candidate.id) < (bprio, bid))
                    });
                    if replace {
                        best_direct = Some((plen, candidate.priority, candidate.id, candidate));
                    }
                } else if best_direct.is_none() {
                    if lease.has_gateway()
                        && best_gw.is_none_or(|(bprio, bid, _)| {
                            (candidate.priority, candidate.id) < (bprio, bid)
                        })
                    {
                        best_gw = Some((candidate.priority, candidate.id, candidate));
                    }
                    if want_bcast
                        && best_gw.is_none()
                        && best_bcast.is_none_or(|(bprio, bid, _)| {
                            (candidate.priority, candidate.id) < (bprio, bid)
                        })
                    {
                        best_bcast = Some((candidate.priority, candidate.id, candidate));
                    }
                }
            }
            best_direct
                .map(|(_, _, _, i)| i)
                .or_else(|| best_gw.map(|(_, _, i)| i))
                .or_else(|| best_bcast.map(|(_, _, i)| i))?
        };

        let lease = iface.ipv4?;
        let is_bcast = lease.matches_broadcast(dst_ip);
        if !is_bcast && !lease.same_subnet(dst_ip) && !lease.has_gateway() {
            return None;
        }
        let next_hop = if is_bcast {
            dst_ip
        } else {
            lease.next_hop(dst_ip)
        };
        let next_hop_mac = if is_bcast {
            Some([0xFF; 6])
        } else {
            iface.neighbors.lookup(next_hop)
        };
        Some(EgressRoute {
            iface: iface.id,
            local_ip: lease.ip,
            local_mac: iface.mac,
            next_hop,
            next_hop_mac,
        })
    }

    fn is_cross_iface_duplicate_broadcast(
        &mut self,
        iface: IfaceId,
        key: BroadcastKey,
        now_ns: u64,
    ) -> bool {
        for entry in &mut self.dedup {
            if !entry.valid {
                continue;
            }
            if now_ns.saturating_sub(entry.seen_ns) > BROADCAST_DEDUP_WINDOW_NS {
                entry.valid = false;
                continue;
            }
            if entry.key == key {
                if entry.first_iface != iface {
                    return true;
                }
                // Same-interface retry: refresh timestamp and deliver normally.
                entry.seen_ns = now_ns;
                return false;
            }
        }
        self.dedup[self.dedup_cursor] = DedupEntry {
            key,
            first_iface: iface,
            seen_ns: now_ns,
            valid: true,
        };
        self.dedup_cursor = (self.dedup_cursor + 1) % self.dedup.len();
        false
    }

    fn prepare_udp_dispatch<'a>(
        &mut self,
        pkt: UdpIngress<'a>,
    ) -> Option<([UdpSubId; MAX_UDP_SUBSCRIPTIONS], usize, UdpDatagramRef<'a>)> {
        if self.airgap || pkt.udp.len() < 8 || self.is_local_mac(pkt.src_mac) {
            return None;
        }
        let lease = self
            .interface(pkt.iface)
            .filter(|i| i.link_up)
            .and_then(|i| i.ipv4)?;
        if !lease.is_configured() {
            return None;
        }
        let is_broadcast = if pkt.dst_ip == lease.ip {
            false
        } else if lease.matches_broadcast(pkt.dst_ip) {
            true
        } else {
            return None;
        };

        let src_port = u16::from_be_bytes([pkt.udp[0], pkt.udp[1]]);
        let dst_port = u16::from_be_bytes([pkt.udp[2], pkt.udp[3]]);
        let udp_len = u16::from_be_bytes([pkt.udp[4], pkt.udp[5]]) as usize;
        if udp_len < 8 || udp_len > pkt.udp.len() {
            return None;
        }
        let payload = &pkt.udp[8..udp_len];

        let mut matching = [UdpSubId(0); MAX_UDP_SUBSCRIPTIONS];
        let mut match_count = 0usize;
        for s in &self.udp_subs {
            if s.port == dst_port && (!is_broadcast || s.allow_broadcast) {
                matching[match_count] = s.id;
                match_count += 1;
            }
        }
        if match_count == 0 {
            return None;
        }

        if is_broadcast {
            let key = BroadcastKey {
                src_mac: pkt.src_mac,
                src_ip: pkt.src_ip,
                dst_ip: pkt.dst_ip,
                src_port,
                dst_port,
                payload_len: payload.len().min(u16::MAX as usize) as u16,
                payload_hash: fnv1a64(payload),
            };
            if self.is_cross_iface_duplicate_broadcast(pkt.iface, key, pkt.now_ns) {
                return None;
            }
        }

        let view = UdpDatagramRef {
            iface: pkt.iface,
            local_ip: lease.ip,
            src_ip: pkt.src_ip,
            src_mac: pkt.src_mac,
            src_port,
            dst_ip: pkt.dst_ip,
            dst_port,
            is_broadcast,
            payload,
        };
        Some((matching, match_count, view))
    }

    /// Dispatches one validated IPv4 UDP segment with zero heap allocations, invoking
    /// `on_deliver` once per matching subscriber with a borrowed [`UdpDatagramRef`].
    pub fn dispatch_udp_with<'a, F>(&mut self, pkt: UdpIngress<'a>, mut on_deliver: F) -> usize
    where
        F: FnMut(UdpSubId, UdpDatagramRef<'a>),
    {
        let Some((matching, match_count, view)) = self.prepare_udp_dispatch(pkt) else {
            return 0;
        };
        for &sub_id in &matching[..match_count] {
            on_deliver(sub_id, view);
        }
        match_count
    }

    /// Dispatches one validated IPv4 UDP segment, appending owned deliveries into `out` while
    /// reusing `out`'s existing vector allocation.
    pub fn dispatch_udp_into(
        &mut self,
        pkt: UdpIngress<'_>,
        out: &mut Vec<(UdpSubId, UdpDatagram)>,
    ) {
        out.clear();
        let Some((matching, match_count, view)) = self.prepare_udp_dispatch(pkt) else {
            return;
        };
        out.reserve(match_count);
        for &sub_id in &matching[..match_count] {
            out.push((sub_id, view.to_owned()));
        }
    }

    /// Dispatches one validated IPv4 UDP segment arriving on `iface` to all matching subscribers,
    /// suppressing cross-interface LAN broadcast duplicates and preserving `(iface, local_ip)`.
    pub fn dispatch_udp(
        &mut self,
        iface: IfaceId,
        src_mac: [u8; 6],
        src_ip: [u8; 4],
        dst_ip: [u8; 4],
        udp: &[u8],
        now_ns: u64,
    ) -> Vec<(UdpSubId, UdpDatagram)> {
        let Some((matching, match_count, view)) = self.prepare_udp_dispatch(UdpIngress {
            iface,
            src_mac,
            src_ip,
            dst_ip,
            udp,
            now_ns,
        }) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(match_count);
        for &sub_id in &matching[..match_count] {
            out.push((sub_id, view.to_owned()));
        }
        out
    }
}
