//! A bounded IPv4 translator for one application. The guest sees a point-to-
//! point interface. The catalog can grant a bounded range of extra public ports.
use alloc::{collections::VecDeque, vec::Vec};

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
    let private = matches!(
        ip,
        [10, ..] | [172, 16..=31, ..] | [192, 168, ..]
    );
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
        let same_subnet = (u32::from_be_bytes(self.peer) & mask)
            == (u32::from_be_bytes(link.ip) & mask);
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
            UDP => dst_port == self.tcp_port || self.udp_ports.is_some_and(|u| u.contains(dst_port)),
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
    vr_flows: Vec<VrFlow>,
    pending: VecDeque<Vec<u8>>,
    pub sent: u64,
    pub received: u64,
    pub denied: u64,
    pub dropped: u64,
    pub high_water: usize,
}

fn word(p: &[u8], i: usize) -> u16 {
    u16::from_be_bytes([p[i], p[i + 1]])
}

fn sum(p: &[u8]) -> u32 {
    let mut value = 0;
    for chunk in p.chunks(2) {
        value += u16::from_be_bytes([chunk[0], *chunk.get(1).unwrap_or(&0)]) as u32;
    }
    value
}

fn finish(mut value: u32) -> u16 {
    while value > u16::MAX as u32 {
        value = (value & 65535) + (value >> 16);
    }
    !(value as u16)
}

fn transport(p: &[u8]) -> u16 {
    finish(sum(&p[12..20]) + p[9] as u32 + (p.len() - 20) as u32 + sum(&p[20..]))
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
        || finish(sum(&p[..20])) != 0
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

fn checksums(p: &mut [u8]) {
    p[10..12].fill(0);
    let ip = finish(sum(&p[..20]));
    p[10..12].copy_from_slice(&ip.to_be_bytes());
    let i = if p[9] == TCP { 36 } else { 26 };
    p[i..i + 2].fill(0);
    let mut checksum = transport(p);
    if checksum == 0 && p[9] == UDP {
        checksum = 0xffff;
    }
    p[i..i + 2].copy_from_slice(&checksum.to_be_bytes());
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
            vr_flows: Vec::new(),
            pending: VecDeque::new(),
            sent: 0,
            received: 0,
            denied: 0,
            dropped: 0,
            high_water: 0,
        })
    }

    fn map(&mut self, key: Key, open: bool, closing: bool, now: u64) -> Option<u16> {
        self.flows.retain(|f| f.expires > now);
        if let Some(flow) = self.flows.iter_mut().find(|f| f.key == key) {
            if open {
                flow.closing = closing;
            } else if closing {
                flow.closing = true;
            }
            flow.expires = now.saturating_add(flow_ttl(key.proto, flow.closing, UDP_TTL));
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
            self.vr_flows.retain(|f| f.expires > now);
            let flow = self.vr_flows.iter_mut().find(|f| {
                f.proto == proto && f.peer_port == dst_port && f.local_port == src_port
            })?;
            if proto == TCP && p[33] & TCP_FIN_RST_MASK != 0 {
                flow.closing = true;
            }
            flow.expires = now.saturating_add(flow_ttl(proto, flow.closing, VR_UDP_TTL));
            p[12..16].copy_from_slice(&self.link.ip);
            checksums(p);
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
        p[12..16].copy_from_slice(&self.link.ip);
        p[16..20].copy_from_slice(&remote);
        p[20..22].copy_from_slice(&mapped.to_be_bytes());
        checksums(p);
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
            self.vr_flows.retain(|f| f.expires > now);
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
                f.expires = now.saturating_add(flow_ttl(proto, f.closing, VR_UDP_TTL));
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
            }
            if self.pending.len() >= PACKETS {
                self.dropped += 1;
                return true;
            }
            let mut forwarded = p.to_vec();
            forwarded[16..20].copy_from_slice(&CLIENT);
            checksums(&mut forwarded);
            self.pending.push_back(forwarded);
            self.high_water = self.high_water.max(self.pending.len());
            self.received += 1;
            return true;
        }
        if is_bcast {
            return false;
        }
        if !(self.first..self.first + PER_SLOT).contains(&word(p, 22)) {
            return false;
        }
        let Some(f) = self.flows.iter_mut().find(|f| {
            f.expires > now
                && f.mapped == word(p, 22)
                && f.key.remote == p[12..16]
                && f.key.proto == p[9]
                && f.key.port == word(p, 20)
        }) else {
            return false;
        };
        if p[9] == TCP {
            if p[33] & TCP_FIN_RST_MASK != 0 {
                f.closing = true;
            }
            f.expires = now.saturating_add(flow_ttl(TCP, f.closing, UDP_TTL));
        }
        if self.pending.len() >= PACKETS {
            self.dropped += 1;
            return true;
        }
        let mut reply = p.to_vec();
        if p[9] == UDP && f.key.port == 53 {
            reply[12..16].copy_from_slice(&RESOLVER);
        }
        reply[16..20].copy_from_slice(&CLIENT);
        reply[22..24].copy_from_slice(&f.key.local.to_be_bytes());
        checksums(&mut reply);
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

    /// Clears active NAT flows and queued inbound packets while keeping the lease slot and port
    /// slice reserved (used across in-place guest warm resets so pre-reset replies never leak).
    pub fn reset_session(&mut self) {
        self.flows.clear();
        self.vr_flows.clear();
        self.pending.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    const LINK: Link = Link {
        ip: [10, 0, 2, 15],
        mask: [255, 255, 255, 0],
        gateway: [10, 0, 2, 2],
        dns: [10, 0, 2, 3],
    };
    const PEER: Ip = [93, 184, 216, 34];
    fn data(proto: u8, dst: Ip, port: u16) -> Vec<u8> {
        let n: u16 = if proto == TCP { 41 } else { 33 };
        let mut p = vec![0; n as usize];
        p[0] = 0x45;
        p[8] = 64;
        p[9] = proto;
        p[2..4].copy_from_slice(&n.to_be_bytes());
        p[12..16].copy_from_slice(&CLIENT);
        p[16..20].copy_from_slice(&dst);
        p[20..22].copy_from_slice(&50123u16.to_be_bytes());
        p[22..24].copy_from_slice(&port.to_be_bytes());
        if proto == TCP {
            p[32] = 0x50;
            p[33] = 2;
        } else {
            p[24..26].copy_from_slice(&(n - 20).to_be_bytes());
        }
        *p.last_mut().unwrap() = 15;
        checksums(&mut p);
        p
    }
    fn response(p: &[u8]) -> Vec<u8> {
        let mut r = p.to_vec();
        r[12..16].copy_from_slice(&p[16..20]);
        r[16..20].copy_from_slice(&p[12..16]);
        r[20..22].copy_from_slice(&p[22..24]);
        r[22..24].copy_from_slice(&p[20..22]);
        if p[9] == TCP {
            r[33] = 18;
        }
        checksums(&mut r);
        r
    }
    #[test]
    fn a_question_to_one_computer_wants_an_answer() {
        assert!(wants_answer(&data(UDP, LINK.dns, 53)) && wants_answer(&data(TCP, PEER, 443)));
        // A search for printers in the local network.
        assert!(!wants_answer(&data(UDP, [224, 0, 0, 251], 5353)));
        assert!(!wants_answer(&data(UDP, [255; 4], 67)));
        assert!(!wants_answer(&response(&data(TCP, PEER, 443))));
    }

    #[test]
    fn extra_ports_preserve_peer_addresses_and_require_a_matching_lease() {
        let range = Ports::new(27015, 27050);
        for proto in [TCP, UDP] {
            let mut plain = Router::new(LINK, 0, None);
            let mut granted = Router::new(LINK, 0, range);
            for port in [27015, 27021, 27050] {
                let original = data(proto, PEER, port);
                let mut wire = original.clone();
                assert_eq!(plain.outgoing(&mut wire, 1), None);
                assert_eq!(granted.outgoing(&mut wire, 1), Some(PEER));
                let reply = response(&wire);
                assert!(!plain.incoming(&reply, 2));
                assert!(granted.incoming(&reply, 2));
                assert_eq!(granted.pop(), Some(response(&original)));
                assert!(!granted.incoming(&reply, 304));
            }
            for (ip, port) in [
                (LINK.ip, 27015),
                (LINK.gateway, 27015),
                ([192, 168, 1, 50], 27050),
                (PEER, 27014),
                (PEER, 27051),
            ] {
                assert_eq!(granted.outgoing(&mut data(proto, ip, port), 1), None);
            }
        }
    }

    #[test]
    fn a_burst_wakes_the_receiver_until_the_last_packet_leaves() {
        let mut r = Router::new(LINK, 0, None);
        let mut p = data(TCP, PEER, 443);
        assert_eq!(r.outgoing(&mut p, 0), Some(PEER));
        let reply = response(&p);
        assert!(!r.readable());
        for _ in 0..1400 {
            assert!(r.incoming(&reply, 1));
        }
        assert_eq!(r.dropped, 0);
        assert_eq!(r.high_water, 1400);
        for _ in 1400..=PACKETS {
            r.incoming(&reply, 1);
        }
        assert_eq!(r.dropped, 1);
        assert_eq!(r.high_water, PACKETS);
        for _ in 0..PACKETS {
            assert!(r.readable());
            assert!(r.pop().is_some());
        }
        assert!(!r.readable());
    }

    #[test]
    fn simultaneous_routers_keep_identical_guest_flows_separate() {
        for proto in [TCP, UDP] {
            let mut a = Router::for_slot(LINK, u16::MAX, None, 0).unwrap();
            let mut b = Router::for_slot(LINK, u16::MAX, None, 1).unwrap();
            let mut pa = if proto == TCP {
                data(TCP, PEER, 443)
            } else {
                data(UDP, RESOLVER, 53)
            };
            let mut pb = pa.clone();
            assert!(a.outgoing(&mut pa, 1).is_some());
            assert!(b.outgoing(&mut pb, 1).is_some());
            assert_ne!(word(&pa, 20), word(&pb, 20));
            assert!(!a.incoming(&response(&pb), 2));
            assert!(!b.incoming(&response(&pa), 2));
            assert!(a.incoming(&response(&pa), 2));
            drop(a);
            assert!(b.incoming(&response(&pb), 2));
            assert!(b.readable());
        }
    }

    #[test]
    fn only_matching_replies_reach_the_active_session() {
        for (proto, peer, port, dst) in [(TCP, PEER, 443, PEER), (UDP, RESOLVER, 53, LINK.dns)] {
            let mut r = Router::new(LINK, 0, None);
            let p = data(proto, peer, port);
            let mut wire = p.clone();
            assert_eq!(r.outgoing(&mut wire, 1), Some(dst));
            assert!(packet(&wire));
            assert_eq!(&wire[12..16], &LINK.ip);
            assert_eq!(word(&wire, 20), FIRST);
            let reply = response(&wire);
            let mut other = reply.clone();
            other[15] ^= 1;
            checksums(&mut other);
            assert!(!r.incoming(&other, 2));
            assert!(r.incoming(&reply, 2));
            assert_eq!(r.pop(), Some(response(&p)));
            assert!(!r.incoming(&reply, 304));
            assert!(!Router::new(LINK, 1, None).incoming(&reply, 3));
        }
    }

    #[test]
    fn private_addresses_non_web_services_and_broken_packets_are_denied() {
        let mut r = Router::new(LINK, 0, None);
        for dst in [
            CLIENT,
            LINK.gateway,
            LINK.ip,
            [127, 0, 0, 1],
            [100, 64, 0, 1],
            [169, 254, 169, 254],
            [192, 168, 50, 1],
            [172, 31, 0, 1],
            [255; 4],
        ] {
            assert_eq!(r.outgoing(&mut data(TCP, dst, 443), 1), None);
        }
        for (proto, port) in [(TCP, 8080), (UDP, 53), (UDP, 443)] {
            assert_eq!(r.outgoing(&mut data(proto, PEER, port), 1), None);
        }
        let p = data(TCP, PEER, 443);
        for n in 0..p.len() {
            assert_eq!(r.outgoing(&mut p[..n].to_vec(), 1), None);
        }
        for (index, byte) in [(12, 11), (6, 0x20), (32, 0x20), (33, 16)] {
            let mut q = p.clone();
            q[index] = byte;
            checksums(&mut q);
            assert_eq!(r.outgoing(&mut q, 1), None);
        }
        let mut damaged = p;
        damaged[40] ^= 1;
        assert_eq!(r.outgoing(&mut damaged, 1), None);
        assert!(r.flows.is_empty());
    }

    #[test]
    fn scoped_vr_peer_grant_allows_only_configured_peer_ports_and_releases_on_drop() {
        let lan_link = Link {
            ip: [192, 168, 50, 28],
            mask: [255, 255, 255, 0],
            gateway: [192, 168, 50, 1],
            dns: [192, 168, 50, 1],
        };
        let quest = [192, 168, 50, 142];
        let stranger = [192, 168, 50, 99];
        let udp_range = Ports::new(9951, 9966).unwrap();

        // Reject host VNC/HTTP ports, NAT range, non-RFC1918, and off-subnet/host/gateway IPs.
        assert!(VrPeerGrant::new(quest, 5900, None).is_none());
        assert!(VrPeerGrant::new(quest, 8080, None).is_none());
        assert!(VrPeerGrant::new(quest, 32768, None).is_none());
        assert!(VrPeerGrant::new(PEER, 9950, None).is_none());
        assert!(VrPeerGrant::new(quest, 9950, Ports::new(8070, 8090)).is_none());
        let bad_gw = VrPeerGrant::new(lan_link.gateway, 9950, None).unwrap();
        assert!(Router::for_slot_with_grants(lan_link, 0, false, None, Some(bad_gw), 0).is_none());
        let off_sub = VrPeerGrant::new([192, 168, 99, 10], 9950, None).unwrap();
        assert!(Router::for_slot_with_grants(lan_link, 0, false, None, Some(off_sub), 0).is_none());

        let grant = VrPeerGrant::new(quest, 9950, Some(udp_range)).unwrap();
        let mut vr = Router::for_slot_with_grants(lan_link, 0, false, None, Some(grant), 0)
            .expect("valid VR LAN grant");
        let mut normal_web = Router::for_slot(lan_link, 0, None, 1).unwrap();

        // Offline VR guest (web=false) still denies public web traffic and unsolicited LAN sends.
        assert_eq!(vr.outgoing(&mut data(TCP, PEER, 443), 1), None);
        assert_eq!(vr.outgoing(&mut data(TCP, quest, 9950), 1), None);
        assert_eq!(vr.outgoing(&mut data(UDP, quest, 9955), 1), None);

        // Inbound TCP SYN from Quest to host:9950 is DNAT'd to guest:9950 preserving ports 1:1.
        let mut syn = data(TCP, lan_link.ip, 9950);
        syn[12..16].copy_from_slice(&quest);
        syn[20..22].copy_from_slice(&44123u16.to_be_bytes());
        checksums(&mut syn);
        assert!(!normal_web.incoming(&syn, 1));
        assert!(vr.incoming(&syn, 1));
        let delivered = vr.pop().unwrap();
        assert_eq!(&delivered[12..16], &quest);
        assert_eq!(&delivered[16..20], &CLIENT);
        assert_eq!(word(&delivered, 22), 9950);

        // Stranger LAN host or wrong port on Quest is denied.
        let mut stranger_syn = syn.clone();
        stranger_syn[12..16].copy_from_slice(&stranger);
        checksums(&mut stranger_syn);
        assert!(!vr.incoming(&stranger_syn, 1));
        let mut wrong_port = syn.clone();
        wrong_port[22..24].copy_from_slice(&8080u16.to_be_bytes());
        checksums(&mut wrong_port);
        assert!(!vr.incoming(&wrong_port, 1));

        // Guest SYN-ACK reply on established 4-tuple translates src IP back to host IP 1:1.
        let mut syn_ack = response(&delivered);
        assert_eq!(vr.outgoing(&mut syn_ack, 2), Some(quest));
        assert_eq!(&syn_ack[12..16], &lan_link.ip);
        assert_eq!(word(&syn_ack, 20), 9950);
        assert_eq!(word(&syn_ack, 22), 44123);

        // Inbound UDP media hello from Quest to host:9955 establishes bidirectional 1:1 UDP flow.
        let mut udp_in = data(UDP, lan_link.ip, 9955);
        udp_in[12..16].copy_from_slice(&quest);
        udp_in[20..22].copy_from_slice(&51234u16.to_be_bytes());
        checksums(&mut udp_in);
        assert!(vr.incoming(&udp_in, 2));
        let udp_delivered = vr.pop().unwrap();
        let mut udp_out = response(&udp_delivered);
        assert_eq!(vr.outgoing(&mut udp_out, 3), Some(quest));
        assert_eq!(word(&udp_out, 20), 9955);
        assert_eq!(word(&udp_out, 22), 51234);

        // Out-of-range UDP port from Quest is denied.
        let mut udp_bad = udp_in.clone();
        udp_bad[22..24].copy_from_slice(&9967u16.to_be_bytes());
        checksums(&mut udp_bad);
        assert!(!vr.incoming(&udp_bad, 3));

        // Broadcast UDP discovery query on the VR control port from Quest reaches the VR guest
        // and accepts a unicast reply back to Quest; stranger or non-VR guests deny it.
        let mut disc_in = data(UDP, [255, 255, 255, 255], 9950);
        disc_in[12..16].copy_from_slice(&quest);
        disc_in[20..22].copy_from_slice(&53123u16.to_be_bytes());
        checksums(&mut disc_in);
        assert!(!normal_web.incoming(&disc_in, 3));
        assert!(vr.incoming(&disc_in, 3));
        let disc_delivered = vr.pop().unwrap();
        assert_eq!(&disc_delivered[16..20], &CLIENT);
        assert_eq!(word(&disc_delivered, 22), 9950);
        let mut disc_out = response(&disc_delivered);
        assert_eq!(vr.outgoing(&mut disc_out, 4), Some(quest));
        assert_eq!(&disc_out[12..16], &lan_link.ip);
        assert_eq!(word(&disc_out, 20), 9950);
        assert_eq!(word(&disc_out, 22), 53123);

        let mut stranger_disc = disc_in.clone();
        stranger_disc[12..16].copy_from_slice(&stranger);
        checksums(&mut stranger_disc);
        assert!(!vr.incoming(&stranger_disc, 4));
        let mut wrong_bcast_port = disc_in.clone();
        wrong_bcast_port[22..24].copy_from_slice(&9955u16.to_be_bytes());
        checksums(&mut wrong_bcast_port);
        assert!(!vr.incoming(&wrong_bcast_port, 4));

        // Closing a VR TCP flow with FIN must not be re-extended to 300s by trailing ACKs.
        let mut fin_in = syn.clone();
        fin_in[33] = 0x11; // FIN | ACK
        checksums(&mut fin_in);
        assert!(vr.incoming(&fin_in, 10));
        let fin_delivered = vr.pop().unwrap();
        let mut ack_out = response(&fin_delivered);
        ack_out[33] = 0x10; // ACK only
        checksums(&mut ack_out);
        assert_eq!(vr.outgoing(&mut ack_out, 11), Some(quest));
        let mut late_in = fin_in.clone();
        late_in[33] = 0x10;
        checksums(&mut late_in);
        assert!(!vr.incoming(&late_in, 27));
    }

    #[test]
    fn closing_tcp_flow_is_not_reextended_by_trailing_acks_and_reaps_at_15s() {
        let mut r = Router::new(LINK, 0, None);

        // Case 1: remote sends FIN, guest replies ACK and FIN+ACK.
        let mut syn = data(TCP, PEER, 443);
        assert_eq!(r.outgoing(&mut syn, 1), Some(PEER));
        let mut server_fin = response(&syn);
        server_fin[33] = 0x11; // FIN | ACK
        checksums(&mut server_fin);
        assert!(r.incoming(&server_fin, 10));
        let _ = r.pop();

        let mut guest_ack = data(TCP, PEER, 443);
        guest_ack[33] = 0x10; // ACK
        checksums(&mut guest_ack);
        assert_eq!(r.outgoing(&mut guest_ack, 11), Some(PEER));

        let mut server_data = response(&syn);
        server_data[33] = 0x10; // ACK
        checksums(&mut server_data);
        // Must still be alive before 11 + 15 = 26, and expired at 26 (not 311).
        assert!(r.incoming(&server_data, 25));
        let _ = r.pop();
        assert!(!r.incoming(&server_data, 41));

        // Case 2: guest sends FIN, remote replies ACK; flow still expires 15s later.
        let mut syn2 = data(TCP, PEER, 443);
        syn2[20..22].copy_from_slice(&50124u16.to_be_bytes());
        checksums(&mut syn2);
        assert_eq!(r.outgoing(&mut syn2, 50), Some(PEER));

        let mut guest_fin = data(TCP, PEER, 443);
        guest_fin[20..22].copy_from_slice(&50124u16.to_be_bytes());
        guest_fin[33] = 0x11; // FIN | ACK
        checksums(&mut guest_fin);
        assert_eq!(r.outgoing(&mut guest_fin, 60), Some(PEER));

        let mut server_ack = response(&syn2);
        server_ack[33] = 0x10; // ACK
        checksums(&mut server_ack);
        assert!(r.incoming(&server_ack, 61));
        let _ = r.pop();
        // Trailing ACK at t=61 keeps closing TTL (expires at 76), never 361.
        assert!(!r.incoming(&server_ack, 77));

        // Case 3: fresh SYN on the same 4-tuple while closing reopens a full 300s flow.
        let mut syn3 = data(TCP, PEER, 443);
        syn3[20..22].copy_from_slice(&50125u16.to_be_bytes());
        checksums(&mut syn3);
        assert_eq!(r.outgoing(&mut syn3, 100), Some(PEER));
        let mut guest_rst = data(TCP, PEER, 443);
        guest_rst[20..22].copy_from_slice(&50125u16.to_be_bytes());
        guest_rst[33] = 0x04; // RST
        checksums(&mut guest_rst);
        assert_eq!(r.outgoing(&mut guest_rst, 101), Some(PEER));
        let mut reopen = data(TCP, PEER, 443);
        reopen[20..22].copy_from_slice(&50125u16.to_be_bytes());
        checksums(&mut reopen);
        assert_eq!(r.outgoing(&mut reopen, 105), Some(PEER));
        let mut reopen_reply = response(&reopen);
        reopen_reply[33] = 0x10;
        checksums(&mut reopen_reply);
        assert!(r.incoming(&reopen_reply, 200));
    }

    #[test]
    fn tcp_flow_churn_beyond_128_reuses_closed_slots_after_15s() {
        let mut r = Router::new(LINK, 0, None);
        for i in 0..200u16 {
            let mut syn = data(TCP, PEER, 443);
            syn[20..22].copy_from_slice(&(40000 + i).to_be_bytes());
            checksums(&mut syn);
            assert_eq!(r.outgoing(&mut syn, 1), Some(PEER));

            let mut fin = data(TCP, PEER, 443);
            fin[20..22].copy_from_slice(&(40000 + i).to_be_bytes());
            fin[33] = 0x11;
            checksums(&mut fin);
            assert_eq!(r.outgoing(&mut fin, 2), Some(PEER));
        }
        assert_eq!(r.denied, 0);
        // After 15s, all 200 closed flows expire and a fresh burst of 200 flows succeeds.
        for i in 0..200u16 {
            let mut syn = data(TCP, PEER, 443);
            syn[20..22].copy_from_slice(&(41000 + i).to_be_bytes());
            checksums(&mut syn);
            assert_eq!(r.outgoing(&mut syn, 18), Some(PEER));
        }
        assert_eq!(r.denied, 0);
    }
}
