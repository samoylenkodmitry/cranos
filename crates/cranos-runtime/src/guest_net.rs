//! A bounded IPv4 translator for one application. The guest sees a point-to-
//! point interface. The catalog can grant a bounded range of extra public ports.
use alloc::{collections::VecDeque, vec::Vec};

type Ip = [u8; 4];
const CLIENT: Ip = [10, 77, 0, 2];
const RESOLVER: Ip = [10, 77, 0, 1];
const TCP: u8 = 6;
const UDP: u8 = 17;
pub const MTU: usize = 1500;
const FLOWS: usize = 128;
// Cover one 16 ms display interval at 1 Gbit/s with full-size packets.
// The queue allocates on demand and retains at most 3 MiB of payload.
const PACKETS: usize = 2048;
// Host ephemeral ports start at 49152. Control services use lower ports.
const FIRST: u16 = 32768;
const COUNT: u16 = 16384;
const PER_SLOT: u16 = COUNT / crate::guest_memory::SLOTS as u16;
const _: () = assert!(PER_SLOT as usize > FLOWS);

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

    fn contains(self, port: u16) -> bool {
        (self.first..=self.last).contains(&port)
    }
}

pub struct Router {
    extra: Option<Ports>,
    pub link: Link,
    first: u16,
    next: u16,
    flows: Vec<Flow>,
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

impl Router {
    pub fn new(link: Link, seed: u16, extra: Option<Ports>) -> Self {
        Self::for_slot(link, seed, extra, 0).unwrap()
    }

    /// Give simultaneous leases separate port ranges even for identical peers
    /// and identical guest source ports.
    pub fn for_slot(link: Link, seed: u16, extra: Option<Ports>, slot: usize) -> Option<Self> {
        if slot >= crate::guest_memory::SLOTS {
            return None;
        }
        Some(Self {
            extra,
            link,
            first: FIRST + (slot as u16) * PER_SLOT,
            next: seed % PER_SLOT,
            flows: Vec::new(),
            pending: VecDeque::new(),
            sent: 0,
            received: 0,
            denied: 0,
            dropped: 0,
            high_water: 0,
        })
    }

    fn map(&mut self, key: Key, open: bool, now: u64) -> Option<u16> {
        self.flows.retain(|f| f.expires > now);
        let expires = now.saturating_add(if key.proto == TCP { 300 } else { 15 });
        if let Some(flow) = self.flows.iter_mut().find(|f| f.key == key) {
            flow.expires = expires;
            return Some(flow.mapped);
        }
        if !open || self.flows.len() >= FLOWS {
            return None;
        }
        for _ in 0..=FLOWS {
            let mapped = self.first + self.next;
            self.next = (self.next + 1) % PER_SLOT;
            if !self.flows.iter().any(|f| f.mapped == mapped) {
                self.flows.push(Flow {
                    key,
                    mapped,
                    expires,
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
        let port = word(p, 22);
        let dst: Ip = p[16..20].try_into().ok()?;
        let (remote, open) = match (proto, port) {
            (UDP, 53) if dst == RESOLVER && self.link.dns != [0; 4] => (self.link.dns, true),
            (TCP, 80 | 443) if self.link.public(dst) => (dst, p[33] & 0x17 == 2),
            (TCP | UDP, _)
                if self.extra.is_some_and(|r| r.contains(port)) && self.link.public(dst) =>
            {
                (dst, proto == UDP || p[33] & 0x17 == 2)
            }
            _ => return None,
        };
        let mapped = self.map(
            Key {
                proto,
                remote,
                port,
                local: word(p, 20),
            },
            open,
            now,
        )?;
        p[12..16].copy_from_slice(&self.link.ip);
        p[16..20].copy_from_slice(&remote);
        p[20..22].copy_from_slice(&mapped.to_be_bytes());
        checksums(p);
        Some(remote)
    }

    pub fn incoming(&mut self, p: &[u8], now: u64) -> bool {
        if p.len() < 28
            || !(self.first..self.first + PER_SLOT).contains(&word(p, 22))
            || p[16..20] != self.link.ip
            || !packet(p)
        {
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
            f.expires = now.saturating_add(if p[33] & 5 != 0 { 15 } else { 300 });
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
}
