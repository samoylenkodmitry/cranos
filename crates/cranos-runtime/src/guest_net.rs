//! A bounded IPv4 translator for one application. The guest sees a point-to-
//! point interface. The catalog can grant a bounded range of extra public ports.

#![forbid(unsafe_code)]

use alloc::{collections::VecDeque, vec::Vec};

use crate::guest_eth::{fold_raw_u64, ipv4_checksum, ipv4_transport_checksum};

type Ip = [u8; 4];
const CLIENT: Ip = [10, 77, 0, 2];
const RESOLVER: Ip = [10, 77, 0, 1];
pub const CLIENT_IP: [u8; 4] = CLIENT;
pub const GATEWAY_IP: [u8; 4] = RESOLVER;
const TCP: u8 = 6;
const UDP: u8 = 17;
pub const MTU: usize = 1500;
const FLOWS: usize = 256;
const TCP_OPEN_TTL: u64 = 300;
const TCP_CLOSING_TTL: u64 = 15;
const UDP_TTL: u64 = 15;
const VR_UDP_TTL: u64 = 30;
const TCP_FIN_RST_MASK: u8 = 0x05;
// Cover one 16 ms display interval at 1 Gbit/s with full-size packets.
// The queue allocates on demand and retains at most 3 MiB of payload.
const PACKETS: usize = 2048;
// Host ephemeral ports start at 49152. Control services use lower ports.
const FIRST: u16 = 32768;
const COUNT: u16 = 16384;
const PER_SLOT: u16 = COUNT / crate::guest_memory::SLOTS as u16;
const _: () = assert!(PER_SLOT as usize > FLOWS);
const HOST_VNC_PORT: u16 = 5900;
const HOST_HTTP_PORT: u16 = 8080;
const VR_FLOWS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Link {
    pub ip: Ip,
    pub mask: Ip,
    pub gateway: Ip,
    pub dns: Ip,
}

impl Link {
    fn public(&self, ip: Ip) -> bool {
        let local = (u32::from_be_bytes(ip) ^ u32::from_be_bytes(self.ip))
            & u32::from_be_bytes(self.mask)
            == 0;
        !local
            && ip != self.gateway
            && !matches!(
                ip,
                [0 | 10 | 127 | 224.., ..]
                    | [100, 64..=127, ..]
                    | [169, 254, ..]
                    | [172, 16..=31, ..]
                    | [192, 0, 0 | 2, _]
                    | [192, 88, 99, _]
                    | [192, 168, ..]
                    | [198, 18 | 19, ..]
                    | [198, 51, 100, _]
                    | [203, 0, 113, _]
            )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    proto: u8,
    remote: Ip,
    port: u16,
    local: u16,
}

struct Flow {
    key: Key,
    mapped: u16,
    expires: u64,
    closing: bool,
}

/// Optional public TCP and UDP destinations for one installed client.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Ports {
    first: u16,
    last: u16,
}

impl Ports {
    pub fn new(first: u16, last: u16) -> Option<Self> {
        (first >= 1024 && first <= last && last - first < 64).then_some(Self { first, last })
    }

    pub const fn first(self) -> u16 {
        self.first
    }

    pub const fn last(self) -> u16 {
        self.last
    }

    fn contains(self, port: u16) -> bool {
        (self.first..=self.last).contains(&port)
    }

    fn overlaps_range(self, start: u16, end_exclusive: u16) -> bool {
        u32::from(self.first) < u32::from(end_exclusive) && u32::from(self.last) >= u32::from(start)
    }
}

/// Scoped LAN VR headset grant permitting inbound-initiated streaming only from one RFC1918 peer
/// IPv4 address on one TCP control port and an optional bounded UDP media port range.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VrPeerGrant {
    pub peer: Ip,
    pub tcp_port: u16,
    pub udp_ports: Option<Ports>,
}

fn is_rfc1918_unicast(ip: Ip) -> bool {
    let private = matches!(ip, [10, ..] | [172, 16..=31, ..] | [192, 168, ..]);
    private && ip != CLIENT && ip != RESOLVER && ip[3] != 0 && ip[3] != 255
}

fn is_valid_vr_port(port: u16) -> bool {
    port >= 1024
        && port != HOST_VNC_PORT
        && port != HOST_HTTP_PORT
        && !(FIRST..FIRST + COUNT).contains(&port)
}

impl VrPeerGrant {
    /// Creates a validated LAN VR peer grant rejecting host control ports, NAT ephemeral ports,
    /// non-RFC1918 addresses, and reserved guest tunnel addresses.
    pub fn new(peer: Ip, tcp_port: u16, udp_ports: Option<Ports>) -> Option<Self> {
        if !is_rfc1918_unicast(peer) || !is_valid_vr_port(tcp_port) {
            return None;
        }
        if let Some(udp) = udp_ports
            && (udp.contains(HOST_VNC_PORT)
                || udp.contains(HOST_HTTP_PORT)
                || udp.overlaps_range(FIRST, FIRST + COUNT))
        {
            return None;
        }
        Some(Self {
            peer,
            tcp_port,
            udp_ports,
        })
    }

    fn matches_link(self, link: Link) -> bool {
        let mask = u32::from_be_bytes(link.mask);
        if mask == 0 || mask == u32::MAX {
            return false;
        }
        let same_subnet =
            (u32::from_be_bytes(self.peer) & mask) == (u32::from_be_bytes(link.ip) & mask);
        let broadcast = (u32::from_be_bytes(link.ip) & mask) | !mask;
        let network = u32::from_be_bytes(link.ip) & mask;
        let peer_u32 = u32::from_be_bytes(self.peer);
        same_subnet
            && self.peer != link.ip
            && self.peer != link.gateway
            && peer_u32 != network
            && peer_u32 != broadcast
    }

    fn allows_inbound(self, proto: u8, dst_port: u16) -> bool {
        match proto {
            TCP => dst_port == self.tcp_port,
            // Allow UDP discovery on the VR control port alongside the bounded media range.
            UDP => {
                dst_port == self.tcp_port || self.udp_ports.is_some_and(|u| u.contains(dst_port))
            }
            _ => false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct VrFlow {
    proto: u8,
    peer_port: u16,
    local_port: u16,
    expires: u64,
    closing: bool,
}

pub struct Router {
    web: bool,
    extra: Option<Ports>,
    vr_grant: Option<VrPeerGrant>,
    pub link: Link,
    first: u16,
    next: u16,
    flows: Vec<Flow>,
    min_flow_expiry: u64,
    vr_flows: Vec<VrFlow>,
    min_vr_expiry: u64,
    pending: VecDeque<Vec<u8>>,
    pkt_pool: Vec<Vec<u8>>,
    pub sent: u64,
    pub received: u64,
    pub denied: u64,
    pub dropped: u64,
    pub high_water: usize,
}

#[inline]
fn word(p: &[u8], i: usize) -> u16 {
    u16::from_be_bytes([p[i], p[i + 1]])
}

#[inline]
fn transport(p: &[u8]) -> u16 {
    ipv4_transport_checksum(
        [p[12], p[13], p[14], p[15]],
        [p[16], p[17], p[18], p[19]],
        p[9],
        &p[20..],
    )
}

/// Returns true for a packet of the guest to one other computer. Its sender waits for an answer.
pub fn wants_answer(p: &[u8]) -> bool {
    packet(p) && p[12..16] == CLIENT && p[16] < 224
}

// Accept only complete IPv4 datagrams. Ethernet padding is stripped by the caller.
fn packet(p: &[u8]) -> bool {
    if !(28..=MTU).contains(&p.len())
        || p[0] != 0x45
        || p[8] == 0
        || word(p, 2) as usize != p.len()
        || word(p, 6) & !0x4000 != 0
        || ipv4_checksum(&p[..20]) != 0
        || word(p, 20) == 0
        || word(p, 22) == 0
    {
        return false;
    }
    match p[9] {
        TCP => {
            p.len() >= 40
                && p[32] >> 4 >= 5
                && 20 + (p[32] >> 4) as usize * 4 <= p.len()
                && transport(p) == 0
        }
        UDP => word(p, 24) as usize == p.len() - 20 && (word(p, 26) == 0 || transport(p) == 0),
        _ => false,
    }
}

#[inline]
fn rfc1624_add_u16_delta(acc: &mut u64, old: u16, new: u16) {
    if old != new {
        *acc += u64::from(!old) + u64::from(new);
    }
}

#[inline]
fn rfc1624_add_ip_delta(acc: &mut u64, old: Ip, new: Ip) {
    if old != new {
        *acc += u64::from(!u16::from_be_bytes([old[0], old[1]]))
            + u64::from(!u16::from_be_bytes([old[2], old[3]]))
            + u64::from(u16::from_be_bytes([new[0], new[1]]))
            + u64::from(u16::from_be_bytes([new[2], new[3]]));
    }
}

#[inline]
fn rfc1624_finish(old_hc: u16, delta: u64, zero_becomes_ffff: bool) -> u16 {
    let folded = fold_raw_u64(u64::from(!old_hc) + delta);
    // Valid IPv4/TCP/UDP sums contain non-zero words (0x45, proto != 0), so +0 wraps to -0 (0xFFFF).
    let mut ck = if folded == 0 {
        0x0000
    } else {
        !(folded as u16)
    };
    if zero_becomes_ffff && ck == 0 {
        ck = 0xFFFF;
    }
    ck
}

// Rewrites IPv4 addresses and optional L4 ports, updating both checksums incrementally via
// RFC 1624 while falling back to full L4 recomputation when an incoming UDP datagram had 0x0000.
#[inline]
fn apply_nat_rewrite(
    p: &mut [u8],
    new_src: Ip,
    new_dst: Ip,
    new_sport: Option<u16>,
    new_dport: Option<u16>,
) {
    let old_src = [p[12], p[13], p[14], p[15]];
    let old_dst = [p[16], p[17], p[18], p[19]];
    let old_ip_ck = word(p, 10);

    let mut ip_delta = 0u64;
    if new_src != old_src {
        rfc1624_add_ip_delta(&mut ip_delta, old_src, new_src);
        p[12..16].copy_from_slice(&new_src);
    }
    if new_dst != old_dst {
        rfc1624_add_ip_delta(&mut ip_delta, old_dst, new_dst);
        p[16..20].copy_from_slice(&new_dst);
    }

    let mut l4_delta = ip_delta;
    if let Some(sport) = new_sport {
        let old_sport = word(p, 20);
        if old_sport != sport {
            rfc1624_add_u16_delta(&mut l4_delta, old_sport, sport);
            p[20..22].copy_from_slice(&sport.to_be_bytes());
        }
    }
    if let Some(dport) = new_dport {
        let old_dport = word(p, 22);
        if old_dport != dport {
            rfc1624_add_u16_delta(&mut l4_delta, old_dport, dport);
            p[22..24].copy_from_slice(&dport.to_be_bytes());
        }
    }

    let new_ip_ck = rfc1624_finish(old_ip_ck, ip_delta, false);
    p[10..12].copy_from_slice(&new_ip_ck.to_be_bytes());

    let proto = p[9];
    let cksum_off = if proto == TCP { 36 } else { 26 };
    let old_l4_ck = word(p, cksum_off);
    let new_l4_ck = if proto == UDP && old_l4_ck == 0 {
        p[cksum_off..cksum_off + 2].fill(0);
        let c = transport(p);
        if c == 0 { 0xFFFF } else { c }
    } else {
        rfc1624_finish(old_l4_ck, l4_delta, proto == UDP)
    };
    p[cksum_off..cksum_off + 2].copy_from_slice(&new_l4_ck.to_be_bytes());
}

fn flow_ttl(proto: u8, closing: bool, udp_ttl: u64) -> u64 {
    if proto != TCP {
        udp_ttl
    } else if closing {
        TCP_CLOSING_TTL
    } else {
        TCP_OPEN_TTL
    }
}

impl Router {
    /// Returns `true` when the guest has the network permission. A headset alone does not give it.
    pub fn has_web(&self) -> bool {
        self.web
    }

    pub fn new(link: Link, seed: u16, extra: Option<Ports>) -> Self {
        Self::for_slot(link, seed, extra, 0).unwrap()
    }

    /// Give simultaneous leases separate port ranges even for identical peers
    /// and identical guest source ports.
    pub fn for_slot(link: Link, seed: u16, extra: Option<Ports>, slot: usize) -> Option<Self> {
        Self::for_slot_with_grants(link, seed, true, extra, None, slot)
    }

    /// Creates a router for `slot` with explicit public-web, extra-port, and scoped LAN VR grants.
    pub fn for_slot_with_grants(
        link: Link,
        seed: u16,
        web: bool,
        extra: Option<Ports>,
        vr_grant: Option<VrPeerGrant>,
        slot: usize,
    ) -> Option<Self> {
        if slot >= crate::guest_memory::SLOTS {
            return None;
        }
        if extra.is_some() && !web {
            return None;
        }
        if let Some(grant) = vr_grant
            && !grant.matches_link(link)
        {
            return None;
        }
        Some(Self {
            web,
            extra,
            vr_grant,
            link,
            first: FIRST + (slot as u16) * PER_SLOT,
            next: seed % PER_SLOT,
            flows: Vec::new(),
            min_flow_expiry: u64::MAX,
            vr_flows: Vec::new(),
            min_vr_expiry: u64::MAX,
            pending: VecDeque::new(),
            pkt_pool: Vec::new(),
            sent: 0,
            received: 0,
            denied: 0,
            dropped: 0,
            high_water: 0,
        })
    }

    fn map(&mut self, key: Key, open: bool, closing: bool, now: u64) -> Option<u16> {
        if now >= self.min_flow_expiry {
            self.flows.retain(|f| f.expires > now);
            self.min_flow_expiry = self
                .flows
                .iter()
                .map(|f| f.expires)
                .min()
                .unwrap_or(u64::MAX);
        }
        if let Some(flow) = self.flows.iter_mut().find(|f| f.key == key) {
            if open {
                flow.closing = closing;
            } else if closing {
                flow.closing = true;
            }
            let expires = now.saturating_add(flow_ttl(key.proto, flow.closing, UDP_TTL));
            flow.expires = expires;
            self.min_flow_expiry = self.min_flow_expiry.min(expires);
            return Some(flow.mapped);
        }
        if !open || self.flows.len() >= FLOWS {
            return None;
        }
        let expires = now.saturating_add(flow_ttl(key.proto, closing, UDP_TTL));
        for _ in 0..=FLOWS {
            let mapped = self.first + self.next;
            self.next = (self.next + 1) % PER_SLOT;
            if !self.flows.iter().any(|f| f.mapped == mapped) {
                self.flows.push(Flow {
                    key,
                    mapped,
                    expires,
                    closing,
                });
                self.min_flow_expiry = self.min_flow_expiry.min(expires);
                return Some(mapped);
            }
        }
        None
    }

    pub fn outgoing(&mut self, p: &mut [u8], now: u64) -> Option<Ip> {
        let result = self.translate(p, now);
        if result.is_some() {
            self.sent += 1;
        } else {
            self.denied += 1;
        }
        result
    }

    fn translate(&mut self, p: &mut [u8], now: u64) -> Option<Ip> {
        if !packet(p) || p[12..16] != CLIENT {
            return None;
        }
        let proto = p[9];
        let src_port = word(p, 20);
        let dst_port = word(p, 22);
        let dst: Ip = p[16..20].try_into().ok()?;

        // Scoped LAN VR peer reply path: guest may only reply on an inbound-established flow for
        // its exact granted peer and port(s), preserving ports 1:1 for `cranvr-proto`.
        if let Some(grant) = self.vr_grant
            && dst == grant.peer
            && grant.allows_inbound(proto, src_port)
        {
            if now >= self.min_vr_expiry {
                self.vr_flows.retain(|f| f.expires > now);
                self.min_vr_expiry = self
                    .vr_flows
                    .iter()
                    .map(|f| f.expires)
                    .min()
                    .unwrap_or(u64::MAX);
            }
            let flow = self.vr_flows.iter_mut().find(|f| {
                f.proto == proto && f.peer_port == dst_port && f.local_port == src_port
            })?;
            if proto == TCP && p[33] & TCP_FIN_RST_MASK != 0 {
                flow.closing = true;
            }
            let expires = now.saturating_add(flow_ttl(proto, flow.closing, VR_UDP_TTL));
            flow.expires = expires;
            self.min_vr_expiry = self.min_vr_expiry.min(expires);
            apply_nat_rewrite(p, self.link.ip, dst, None, None);
            return Some(grant.peer);
        }

        if !self.web {
            return None;
        }
        let (remote, open) = match (proto, dst_port) {
            (UDP, 53) if dst == RESOLVER && self.link.dns != [0; 4] => (self.link.dns, true),
            (TCP, 80 | 443) if self.link.public(dst) => (dst, p[33] & 0x17 == 2),
            (TCP | UDP, _)
                if self.extra.is_some_and(|r| r.contains(dst_port)) && self.link.public(dst) =>
            {
                (dst, proto == UDP || p[33] & 0x17 == 2)
            }
            _ => return None,
        };
        let closing = proto == TCP && p[33] & TCP_FIN_RST_MASK != 0;
        let mapped = self.map(
            Key {
                proto,
                remote,
                port: dst_port,
                local: src_port,
            },
            open,
            closing,
            now,
        )?;
        apply_nat_rewrite(p, self.link.ip, remote, Some(mapped), None);
        Some(remote)
    }

    pub fn incoming(&mut self, p: &[u8], now: u64) -> bool {
        if p.len() < 28 || !packet(p) {
            return false;
        }
        let mask = u32::from_be_bytes(self.link.mask);
        let subnet_bcast = (u32::from_be_bytes(self.link.ip) & mask) | !mask;
        let dst_u32 = u32::from_be_bytes([p[16], p[17], p[18], p[19]]);
        let is_bcast = dst_u32 == u32::MAX || (mask != 0 && dst_u32 == subnet_bcast);
        if !is_bcast && p[16..20] != self.link.ip {
            return false;
        }
        // Scoped inbound LAN VR streaming listener (strictly matched to peer IP + granted ports).
        if let Some(grant) = self.vr_grant
            && p[12..16] == grant.peer
            && if is_bcast {
                p[9] == UDP && word(p, 22) == grant.tcp_port
            } else {
                grant.allows_inbound(p[9], word(p, 22))
            }
        {
            let proto = p[9];
            let peer_port = word(p, 20);
            let local_port = word(p, 22);
            if now >= self.min_vr_expiry {
                self.vr_flows.retain(|f| f.expires > now);
                self.min_vr_expiry = self
                    .vr_flows
                    .iter()
                    .map(|f| f.expires)
                    .min()
                    .unwrap_or(u64::MAX);
            }
            let open = proto == UDP || (p[33] & 0x17 == 2);
            let closing = proto == TCP && p[33] & TCP_FIN_RST_MASK != 0;
            if let Some(f) = self.vr_flows.iter_mut().find(|f| {
                f.proto == proto && f.peer_port == peer_port && f.local_port == local_port
            }) {
                if open {
                    f.closing = closing;
                } else if closing {
                    f.closing = true;
                }
                let expires = now.saturating_add(flow_ttl(proto, f.closing, VR_UDP_TTL));
                f.expires = expires;
                self.min_vr_expiry = self.min_vr_expiry.min(expires);
            } else {
                if !open || self.vr_flows.len() >= VR_FLOWS {
                    return false;
                }
                let expires = now.saturating_add(flow_ttl(proto, closing, VR_UDP_TTL));
                self.vr_flows.push(VrFlow {
                    proto,
                    peer_port,
                    local_port,
                    expires,
                    closing,
                });
                self.min_vr_expiry = self.min_vr_expiry.min(expires);
            }
            if self.pending.len() >= PACKETS {
                self.dropped += 1;
                return true;
            }
            let mut forwarded = self.alloc_pkt_from_slice(p);
            let src = [forwarded[12], forwarded[13], forwarded[14], forwarded[15]];
            apply_nat_rewrite(&mut forwarded, src, CLIENT, None, None);
            self.pending.push_back(forwarded);
            self.high_water = self.high_water.max(self.pending.len());
            self.received += 1;
            return true;
        }
        if is_bcast {
            return false;
        }
        let dport = word(p, 22);
        if !(self.first..self.first + PER_SLOT).contains(&dport) {
            return false;
        }
        let sport = word(p, 20);
        let proto = p[9];
        let src_ip = &p[12..16];
        let Some(f) = self.flows.iter_mut().find(|f| {
            f.mapped == dport
                && f.expires > now
                && f.key.remote == src_ip
                && f.key.proto == proto
                && f.key.port == sport
        }) else {
            return false;
        };
        let local_port = f.key.local;
        let is_dns = proto == UDP && f.key.port == 53;
        if proto == TCP {
            if p[33] & TCP_FIN_RST_MASK != 0 {
                f.closing = true;
            }
            let expires = now.saturating_add(flow_ttl(TCP, f.closing, UDP_TTL));
            f.expires = expires;
            self.min_flow_expiry = self.min_flow_expiry.min(expires);
        }
        if self.pending.len() >= PACKETS {
            self.dropped += 1;
            return true;
        }
        let mut reply = self.alloc_pkt_from_slice(p);
        let new_src = if is_dns {
            RESOLVER
        } else {
            [reply[12], reply[13], reply[14], reply[15]]
        };
        apply_nat_rewrite(&mut reply, new_src, CLIENT, None, Some(local_port));
        self.pending.push_back(reply);
        self.high_water = self.high_water.max(self.pending.len());
        self.received += 1;
        true
    }

    pub fn readable(&self) -> bool {
        !self.pending.is_empty()
    }

    pub fn pop(&mut self) -> Option<Vec<u8>> {
        self.pending.pop_front()
    }

    /// Pops the next translated inbound packet directly into `out` and recycles the internal buffer
    /// so steady-state NAT delivery performs zero heap allocations.
    pub fn pop_into(&mut self, out: &mut Vec<u8>) -> bool {
        out.clear();
        let Some(pkt) = self.pending.pop_front() else {
            return false;
        };
        out.extend_from_slice(&pkt);
        self.recycle_packet(pkt);
        true
    }

    /// Returns a popped inbound packet buffer back to the router's internal free list.
    pub fn recycle_packet(&mut self, mut pkt: Vec<u8>) {
        if self.pkt_pool.len() < 128 {
            pkt.clear();
            self.pkt_pool.push(pkt);
        }
    }

    fn alloc_pkt_from_slice(&mut self, data: &[u8]) -> Vec<u8> {
        let mut buf = self.pkt_pool.pop().unwrap_or_default();
        buf.clear();
        buf.extend_from_slice(data);
        buf
    }

    /// Clears active NAT flows and queued inbound packets while keeping the lease slot and port
    /// slice reserved (used across in-place guest warm resets so pre-reset replies never leak).
    pub fn reset_session(&mut self) {
        self.flows.clear();
        self.min_flow_expiry = u64::MAX;
        self.vr_flows.clear();
        self.min_vr_expiry = u64::MAX;
        while let Some(pkt) = self.pending.pop_front() {
            self.recycle_packet(pkt);
        }
    }
}

#[cfg(test)]
#[path = "tests/guest_net.rs"]
mod tests;
