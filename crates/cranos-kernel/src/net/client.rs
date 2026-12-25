//! Non-blocking outbound ARP, DNS, and TCP client primitives driven by `net::poll()`.
//!
//! Incoming packets for active DNS queries and outbound TCP streams are routed from
//! `NetStack::handle_background_frame`, so desktop input, rendering, and Linux guest
//! disk servicing never block while waiting for remote servers.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;

use cranos_runtime::checkpoint;
use cranos_runtime::net_iface::{EgressRoute, IfaceId};
use cranos_runtime::net_tasks::parse_dns_a_record;
use cranos_runtime::sntp::{self, SntpSample};

use super::{
    NET_STATE, NetStack, TCP_ACK, TCP_FIN, TCP_MSS, TCP_PSH, TCP_RST, TCP_SYN, TcpTuple, cpu,
    format_ip, is_airgap, is_ready, parse_ipv4, poll,
};

const MAX_CLIENT_DNS: usize = 16;
const MAX_CLIENT_SNTP: usize = 4;
const MAX_CLIENT_TCP: usize = 16;
const MAX_CLIENT_TCP_RX_BYTES: usize = 512 * 1024;
const MAX_CLIENT_TCP_TX_QUEUE: usize = 64 * 1024;
const TCP_TX_RTO_NS: u64 = 350_000_000;
const TCP_TX_MAX_RETRIES: u8 = 8;
const MAX_CLIENT_TCP_OOO_SEGS: usize = 32;
const MAX_CLIENT_TCP_OOO_WINDOW: usize = 131_072;

struct ClientDnsSlot {
    id: u64,
    iface: IfaceId,
    sport: u16,
    txid: u16,
    result: Option<Result<[u8; 4], &'static str>>,
}

struct ClientSntpSlot {
    id: u64,
    iface: IfaceId,
    dst_ip: [u8; 4],
    dst_port: u16,
    sport: u16,
    orig_secs: u32,
    orig_frac: u32,
    t1_mono_ns: u64,
    rejected: u32,
    result: Option<SntpSample>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClientTcpState {
    Connecting,
    Established,
    Refused,
}

struct ClientTcpSlot {
    id: u64,
    tuple: TcpTuple,
    state: ClientTcpState,
    isn: u32,
    our_seq: u32,
    highest_ack: u32,
    peer_seq: u32,
    peer_mss: usize,
    rx_buf: Vec<u8>,
    rx_pos: usize,
    ooo: Vec<(u32, Vec<u8>)>,
    fin_seq: Option<u32>,
    peer_closed: bool,
}

impl ClientTcpSlot {
    fn drain_ooo(&mut self) {
        loop {
            let mut progressed = false;
            let mut i = 0usize;
            while i < self.ooo.len() {
                let diff = self.ooo[i].0.wrapping_sub(self.peer_seq) as i32;
                if diff <= 0 {
                    let (_, seg) = self.ooo.swap_remove(i);
                    let overlap = (-diff) as usize;
                    if overlap < seg.len() {
                        let tail = &seg[overlap..];
                        self.push_rx(tail);
                        self.peer_seq = self.peer_seq.wrapping_add(tail.len() as u32);
                        progressed = true;
                    }
                } else {
                    i += 1;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    fn push_rx(&mut self, bytes: &[u8]) {
        let unread = self.rx_buf.len().saturating_sub(self.rx_pos);
        let avail = MAX_CLIENT_TCP_RX_BYTES.saturating_sub(unread);
        if avail == 0 {
            return;
        }
        let take = bytes.len().min(avail);
        self.rx_buf.extend_from_slice(&bytes[..take]);
    }

    fn take_rx(&mut self, out: &mut [u8]) -> usize {
        if self.rx_pos >= self.rx_buf.len() {
            return 0;
        }
        let take = (self.rx_buf.len() - self.rx_pos).min(out.len());
        out[..take].copy_from_slice(&self.rx_buf[self.rx_pos..self.rx_pos + take]);
        self.rx_pos += take;
        if self.rx_pos == self.rx_buf.len() {
            self.rx_buf.clear();
            self.rx_pos = 0;
        }
        take
    }
}

pub(super) struct ClientPool {
    next_id: u64,
    dns: Vec<ClientDnsSlot>,
    sntp: Vec<ClientSntpSlot>,
    tcp: Vec<ClientTcpSlot>,
}

impl ClientPool {
    pub(super) fn new() -> Self {
        Self {
            next_id: 1,
            dns: Vec::new(),
            sntp: Vec::new(),
            tcp: Vec::new(),
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }
}

fn parse_tcp_mss(tcp: &[u8]) -> usize {
    let mut peer_mss = TCP_MSS;
    let doff = ((tcp[12] >> 4) as usize) * 4;
    if doff > 20 && doff <= tcp.len() {
        let opts = &tcp[20..doff];
        let mut o = 0usize;
        while o < opts.len() {
            match opts[o] {
                0 => break,
                1 => o += 1,
                k if o + 1 < opts.len() => {
                    let ol = opts[o + 1] as usize;
                    if ol < 2 || o + ol > opts.len() {
                        break;
                    }
                    if k == 2 && ol == 4 {
                        let m = u16::from_be_bytes([opts[o + 2], opts[o + 3]]) as usize;
                        peer_mss = m.clamp(536, TCP_MSS);
                    }
                    o += ol;
                }
                _ => break,
            }
        }
    }
    peer_mss
}

impl NetStack {
    pub(super) fn handle_client_dns(&mut self, iface: IfaceId, udp: &[u8]) -> bool {
        if self.client.dns.is_empty() || udp.len() < 8 + 12 {
            return false;
        }
        let dport = u16::from_be_bytes([udp[2], udp[3]]);
        let dns_p = &udp[8..];
        let mut matched = false;
        for slot in &mut self.client.dns {
            if slot.iface == iface && slot.sport == dport {
                matched = true;
                if slot.result.is_none()
                    && let Some(res) = parse_dns_a_record(slot.txid, dns_p)
                {
                    crate::boot_trace::record_dns_resolved();
                    slot.result = Some(res);
                }
            }
        }
        matched
    }

    pub(super) fn handle_client_sntp(
        &mut self,
        iface: IfaceId,
        src_ip: [u8; 4],
        udp: &[u8],
        rx_mono_ns: u64,
    ) -> bool {
        if self.client.sntp.is_empty() || udp.len() < 8 {
            return false;
        }
        let sport = u16::from_be_bytes([udp[0], udp[1]]);
        let dport = u16::from_be_bytes([udp[2], udp[3]]);
        let payload = &udp[8..];
        let mut matched = false;
        for slot in &mut self.client.sntp {
            if slot.iface == iface
                && slot.dst_ip == src_ip
                && slot.dst_port == sport
                && slot.sport == dport
            {
                matched = true;
                if slot.result.is_none() {
                    match sntp::parse_reply(
                        payload,
                        slot.orig_secs,
                        slot.orig_frac,
                        slot.t1_mono_ns,
                        rx_mono_ns,
                    ) {
                        Ok(sample) => slot.result = Some(sample),
                        Err(_) => {
                            slot.rejected = slot.rejected.saturating_add(1);
                            crate::local_time::record_sntp_rejection();
                        }
                    }
                }
            }
        }
        matched
    }

    pub(super) fn handle_client_tcp(
        &mut self,
        iface: IfaceId,
        src_ip: [u8; 4],
        tcp: &[u8],
    ) -> bool {
        if self.client.tcp.is_empty() || tcp.len() < 20 {
            return false;
        }
        let sport = u16::from_be_bytes([tcp[0], tcp[1]]);
        let dport = u16::from_be_bytes([tcp[2], tcp[3]]);
        let Some(pos) = self.client.tcp.iter().position(|s| {
            s.tuple.iface == iface
                && s.tuple.peer_ip == src_ip
                && s.tuple.peer_port == sport
                && s.tuple.local_port == dport
        }) else {
            return false;
        };

        let fl = tcp[13];
        let ack_send = {
            let slot = &mut self.client.tcp[pos];
            match slot.state {
                ClientTcpState::Connecting => {
                    if (fl & (TCP_SYN | TCP_ACK)) == (TCP_SYN | TCP_ACK) {
                        let ack_num = u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]);
                        let expected_ack = slot.isn.wrapping_add(1);
                        if ack_num == expected_ack {
                            let pseq =
                                u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]).wrapping_add(1);
                            slot.our_seq = expected_ack;
                            slot.highest_ack = expected_ack;
                            slot.peer_seq = pseq;
                            slot.peer_mss = parse_tcp_mss(tcp);
                            slot.state = ClientTcpState::Established;
                            Some((slot.tuple, slot.our_seq, slot.peer_seq))
                        } else {
                            None
                        }
                    } else if (fl & TCP_RST) != 0 {
                        slot.state = ClientTcpState::Refused;
                        slot.peer_closed = true;
                        None
                    } else {
                        None
                    }
                }
                ClientTcpState::Established => {
                    if (fl & TCP_RST) != 0 {
                        slot.peer_closed = true;
                        None
                    } else {
                        if (fl & TCP_ACK) != 0 {
                            let ack = u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]);
                            if ack.wrapping_sub(slot.highest_ack) < 0x8000_0000
                                && slot.our_seq.wrapping_sub(ack) < 0x8000_0000
                            {
                                slot.highest_ack = ack;
                            }
                        }
                        let doff = ((tcp[12] >> 4) as usize) * 4;
                        let mut need_ack = false;
                        if doff >= 20 && doff <= tcp.len() {
                            let data = &tcp[doff..];
                            let rseq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
                            if (fl & TCP_FIN) != 0 {
                                slot.fin_seq = Some(rseq.wrapping_add(data.len() as u32));
                            }
                            if !data.is_empty() {
                                let unread = slot.rx_buf.len().saturating_sub(slot.rx_pos);
                                let diff = rseq.wrapping_sub(slot.peer_seq) as i32;
                                if diff == 0 {
                                    if unread.saturating_add(data.len()) <= MAX_CLIENT_TCP_RX_BYTES {
                                        slot.push_rx(data);
                                        slot.peer_seq =
                                            slot.peer_seq.wrapping_add(data.len() as u32);
                                        slot.drain_ooo();
                                        need_ack = true;
                                    }
                                } else if diff < 0 {
                                    let overlap = (-diff) as usize;
                                    if overlap < data.len() {
                                        let tail = &data[overlap..];
                                        if unread.saturating_add(tail.len())
                                            <= MAX_CLIENT_TCP_RX_BYTES
                                        {
                                            slot.push_rx(tail);
                                            slot.peer_seq =
                                                slot.peer_seq.wrapping_add(tail.len() as u32);
                                            slot.drain_ooo();
                                            need_ack = true;
                                        }
                                    } else {
                                        need_ack = true;
                                    }
                                } else if (diff as usize) < MAX_CLIENT_TCP_OOO_WINDOW
                                    && slot.ooo.len() < MAX_CLIENT_TCP_OOO_SEGS
                                    && unread.saturating_add(diff as usize).saturating_add(data.len())
                                        <= MAX_CLIENT_TCP_RX_BYTES
                                {
                                    if !slot.ooo.iter().any(|(s, _)| *s == rseq) {
                                        slot.ooo.push((rseq, data.to_vec()));
                                    }
                                    need_ack = true;
                                }
                            }
                            if let Some(fseq) = slot.fin_seq
                                && slot.peer_seq == fseq
                                && !slot.peer_closed
                            {
                                slot.peer_seq = slot.peer_seq.wrapping_add(1);
                                slot.peer_closed = true;
                                need_ack = true;
                            }
                        }
                        need_ack.then_some((slot.tuple, slot.our_seq, slot.peer_seq))
                    }
                }
                ClientTcpState::Refused => None,
            }
        };

        if let Some((tuple, seq, ack)) = ack_send {
            self.send_tcp_on(tuple, seq, ack, TCP_ACK, &[]);
        }
        true
    }
}

/// Drives an async network future synchronously for non-interactive callers (e.g. LLM tools).
pub fn block_on_net<T>(fut: impl Future<Output = T>) -> T {
    cranos_runtime::drive(fut, || {
        poll();
        core::hint::spin_loop();
        Ok(())
    })
}

/// Resolves egress route and next-hop MAC without blocking the desktop loop.
pub async fn resolve_route_and_mac_async(
    pinned_iface: Option<IfaceId>,
    dst_ip: [u8; 4],
    timeout_ms: u64,
) -> Result<(EgressRoute, [u8; 6]), &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let route = {
        let guard = NET_STATE.lock();
        let st = guard.as_ref().ok_or("NIC missing")?;
        let route = st
            .router
            .select_egress(pinned_iface, dst_ip)
            .ok_or("no route to host")?;
        if let Some(mac) = route.next_hop_mac {
            return Ok((route, mac));
        }
        route
    };

    let wait_ns = (timeout_ms / 3).max(80) * 1_000_000;
    for attempt in 0..3 {
        {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or("NIC missing")?;
            if let Some(mac) = st
                .router
                .interface(route.iface)
                .and_then(|i| i.neighbors.lookup(route.next_hop))
            {
                return Ok((route, mac));
            }
            st.send_arp_on(route.iface, 1, [0; 6], route.next_hop, [0xFF; 6]);
        }
        let deadline = cpu::now_nanos().saturating_add(wait_ns);
        loop {
            checkpoint().await;
            {
                let guard = NET_STATE.lock();
                let st = guard.as_ref().ok_or("NIC missing")?;
                if let Some(mac) = st
                    .router
                    .interface(route.iface)
                    .and_then(|i| i.neighbors.lookup(route.next_hop))
                {
                    return Ok((route, mac));
                }
            }
            if cpu::now_nanos() >= deadline {
                break;
            }
        }
        if attempt == 2 {
            break;
        }
    }
    Err("ARP resolve failed")
}

struct DnsSlotGuard(u64);

impl Drop for DnsSlotGuard {
    fn drop(&mut self) {
        if let Some(st) = NET_STATE.lock().as_mut()
            && let Some(pos) = st.client.dns.iter().position(|s| s.id == self.0)
        {
            st.client.dns.swap_remove(pos);
        }
    }
}

/// Resolves a hostname via raw UDP DNS A-record query without blocking the desktop loop.
pub async fn dns_resolve_async(host: &str) -> Result<[u8; 4], &'static str> {
    if let Some(ip) = parse_ipv4(host) {
        return Ok(ip);
    }
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }

    let (dns_iface, dns_ip) = {
        let guard = NET_STATE.lock();
        let st = guard.as_ref().ok_or("NIC missing")?;
        st.router
            .interfaces()
            .iter()
            .filter(|i| i.is_routable() && i.ipv4.is_some_and(|l| l.dns != [0; 4]))
            .min_by_key(|i| (i.priority, i.id))
            .and_then(|i| Some((i.id, i.ipv4?.dns)))
            .ok_or("no IP/DNS configured (run DHCP first)")?
    };

    let (route, dns_mac) = resolve_route_and_mac_async(Some(dns_iface), dns_ip, 600)
        .await
        .map_err(|_| "ARP resolve for DNS failed")?;

    let mut q = Vec::with_capacity(64);
    q.extend_from_slice(&[0u8; 2]); // TXID filled below
    q.extend_from_slice(&0x0100u16.to_be_bytes()); // standard recursive query
    q.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT=1
    q.extend_from_slice(&[0; 6]);
    for label in host.trim().split('.') {
        if label.is_empty() || label.len() > 63 {
            return Err("invalid hostname");
        }
        q.push(label.len() as u8);
        q.extend_from_slice(label.as_bytes());
    }
    q.push(0);
    q.extend_from_slice(&1u16.to_be_bytes()); // QTYPE=A
    q.extend_from_slice(&1u16.to_be_bytes()); // QCLASS=IN

    let (slot_id, sport) = {
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or("NIC missing")?;
        if st.client.dns.len() >= MAX_CLIENT_DNS {
            return Err("too many concurrent DNS queries");
        }
        let id = st.client.alloc_id();
        let sport = st.ephemeral_port;
        st.ephemeral_port = st.ephemeral_port.wrapping_add(1).max(49152);
        let txid = (0x5A00u16 ^ (cpu::now_nanos() as u16)).wrapping_add(id as u16);
        q[0..2].copy_from_slice(&txid.to_be_bytes());
        st.client.dns.push(ClientDnsSlot {
            id,
            iface: route.iface,
            sport,
            txid,
            result: None,
        });
        st.send_udp_on(route.iface, dns_mac, route.local_ip, dns_ip, sport, 53, &q);
        (id, sport)
    };
    let _guard = DnsSlotGuard(slot_id);

    let t0 = cpu::now_nanos();
    let deadline = t0.saturating_add(1_500_000_000);
    let mut retried = false;
    loop {
        checkpoint().await;
        let now = cpu::now_nanos();
        {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or("NIC missing")?;
            if let Some(slot) = st.client.dns.iter_mut().find(|s| s.id == slot_id)
                && let Some(res) = slot.result.take()
            {
                return res;
            }
            if !retried && now >= t0.saturating_add(750_000_000) {
                retried = true;
                st.send_udp_on(route.iface, dns_mac, route.local_ip, dns_ip, sport, 53, &q);
            }
        }
        if now >= deadline {
            return Err("DNS query timed out");
        }
    }
}

struct SntpSlotGuard(u64);

impl Drop for SntpSlotGuard {
    fn drop(&mut self) {
        if let Some(st) = NET_STATE.lock().as_mut()
            && let Some(pos) = st.client.sntp.iter().position(|s| s.id == self.0)
        {
            st.client.sntp.swap_remove(pos);
        }
    }
}

/// Sends one non-blocking RFC 4330 SNTPv4 UDP request and waits cooperatively for a valid reply.
pub async fn sntp_query_async(
    dst_ip: [u8; 4],
    dst_port: u16,
    timeout_ms: u64,
) -> Result<SntpSample, &'static str> {
    if is_airgap() {
        return Err("airgap mode active");
    }
    if !is_ready() {
        return Err("no network interface ready");
    }
    let (route, dst_mac) = resolve_route_and_mac_async(None, dst_ip, 800)
        .await
        .map_err(|_| "ARP resolve for SNTP failed")?;

    let (slot_id, t1_mono_ns) = {
        if is_airgap() {
            return Err("airgap mode active");
        }
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or("NIC missing")?;
        if st.client.sntp.len() >= MAX_CLIENT_SNTP {
            return Err("too many concurrent SNTP queries");
        }
        let id = st.client.alloc_id();
        let sport = st.ephemeral_port;
        st.ephemeral_port = st.ephemeral_port.wrapping_add(1).max(49152);
        let t1 = cpu::now_nanos();
        let seed = t1
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ id.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let orig_secs = ((seed >> 32) as u32) | 1;
        let orig_frac = (seed as u32) | 1;
        let req = sntp::build_request(orig_secs, orig_frac);
        st.client.sntp.push(ClientSntpSlot {
            id,
            iface: route.iface,
            dst_ip,
            dst_port,
            sport,
            orig_secs,
            orig_frac,
            t1_mono_ns: t1,
            rejected: 0,
            result: None,
        });
        if !st.send_udp_on(
            route.iface,
            dst_mac,
            route.local_ip,
            dst_ip,
            sport,
            dst_port,
            &req,
        ) {
            if let Some(pos) = st.client.sntp.iter().position(|s| s.id == id) {
                st.client.sntp.swap_remove(pos);
            }
            return Err("SNTP transmit failed");
        }
        (id, t1)
    };
    let _guard = SntpSlotGuard(slot_id);

    let deadline = t1_mono_ns.saturating_add(timeout_ms.clamp(250, 5_000) * 1_000_000);
    loop {
        checkpoint().await;
        if is_airgap() {
            return Err("airgap mode active");
        }
        let now = cpu::now_nanos();
        let rejected = {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or("NIC missing")?;
            if !st
                .router
                .interface(route.iface)
                .is_some_and(|i| i.is_routable())
            {
                return Err("network interface link down");
            }
            let Some(slot) = st.client.sntp.iter_mut().find(|s| s.id == slot_id) else {
                return Err("SNTP slot missing");
            };
            if let Some(sample) = slot.result.take() {
                return Ok(sample);
            }
            slot.rejected
        };
        if now >= deadline {
            return if rejected > 0 {
                Err("SNTP reply rejected")
            } else {
                Err("SNTP query timed out")
            };
        }
    }
}

#[derive(Clone, Copy)]
struct InflightTx {
    seg_seq: u32,
    seg_end: u32,
    len: usize,
    flags: u8,
    next_rto_ns: u64,
    retries: u8,
}

/// Non-blocking TCP operation outcome for cooperative callers.
pub enum TcpNonblockErr {
    WouldBlock,
    TimedOut,
    Closed,
    Io(&'static str),
}

/// Non-blocking outbound bare-metal TCP stream driven cooperatively across desktop frames.
pub struct AsyncTcpStream {
    id: u64,
    timeout_ms: u64,
    closed: bool,
    tx_buf: Vec<u8>,
    tx_pos: usize,
    inflight: Option<InflightTx>,
}

impl AsyncTcpStream {
    pub async fn connect(dst_ip: [u8; 4], dport: u16, timeout_ms: u64) -> Result<Self, String> {
        if !is_ready() {
            return Err(String::from("no Ethernet NIC ready"));
        }
        let (route, dst_mac) = resolve_route_and_mac_async(None, dst_ip, 1200)
            .await
            .map_err(|_| format!("ARP resolve failed for {}", format_ip(dst_ip)))?;

        let syn_opts = [2u8, 4, 0x05, 0xB4]; // MSS = 1460
        let (id, tuple, isn) = {
            let mut guard = NET_STATE.lock();
            let st = guard
                .as_mut()
                .ok_or_else(|| String::from("NIC missing"))?;
            if st.client.tcp.len() >= MAX_CLIENT_TCP {
                return Err(String::from("too many concurrent outbound TCP connections"));
            }
            let id = st.client.alloc_id();
            let sport = st.ephemeral_port;
            st.ephemeral_port = st.ephemeral_port.wrapping_add(1).max(49152);
            let isn = 0x3900_0000u32
                .wrapping_add((cpu::now_nanos() as u32) & 0x00FF_FFFF)
                .wrapping_add((id as u32).wrapping_mul(65537));
            let tuple = TcpTuple {
                iface: route.iface,
                local_ip: route.local_ip,
                local_port: sport,
                peer_mac: dst_mac,
                peer_ip: dst_ip,
                peer_port: dport,
            };
            st.client.tcp.push(ClientTcpSlot {
                id,
                tuple,
                state: ClientTcpState::Connecting,
                isn,
                our_seq: isn,
                highest_ack: isn,
                peer_seq: 0,
                peer_mss: TCP_MSS,
                rx_buf: Vec::new(),
                rx_pos: 0,
                ooo: Vec::new(),
                fin_seq: None,
                peer_closed: false,
            });
            st.send_tcp_opts_on(tuple, isn, 0, TCP_SYN, &syn_opts, &[]);
            (id, tuple, isn)
        };

        let stream = Self {
            id,
            timeout_ms,
            closed: false,
            tx_buf: Vec::new(),
            tx_pos: 0,
            inflight: None,
        };
        let t0 = cpu::now_nanos();
        let dl = t0.saturating_add(timeout_ms.clamp(500, 15_000) * 1_000_000);
        let mut next_retry = t0.saturating_add(600_000_000);
        loop {
            checkpoint().await;
            let now = cpu::now_nanos();
            {
                let mut guard = NET_STATE.lock();
                let st = guard
                    .as_mut()
                    .ok_or_else(|| String::from("NIC missing"))?;
                let slot = st
                    .client
                    .tcp
                    .iter()
                    .find(|s| s.id == stream.id)
                    .ok_or_else(|| String::from("TCP slot missing"))?;
                match slot.state {
                    ClientTcpState::Established => return Ok(stream),
                    ClientTcpState::Refused => {
                        return Err(format!(
                            "TCP connection refused by {}:{}",
                            format_ip(dst_ip),
                            dport
                        ));
                    }
                    ClientTcpState::Connecting => {}
                }
                if now >= next_retry && now < dl {
                    st.send_tcp_opts_on(tuple, isn, 0, TCP_SYN, &syn_opts, &[]);
                    next_retry = now.saturating_add(800_000_000);
                }
            }
            if now >= dl {
                return Err(format!(
                    "TCP connect timeout to {}:{}",
                    format_ip(dst_ip),
                    dport
                ));
            }
        }
    }

    pub async fn write_all_async(&mut self, data: &[u8]) -> Result<(), String> {
        if self.closed {
            return Err(String::from("TCP stream closed"));
        }
        let mut off = 0usize;
        while off < data.len() {
            let (tuple, seg_seq, seg_end, take, flags) = {
                let mut guard = NET_STATE.lock();
                let st = guard
                    .as_mut()
                    .ok_or_else(|| String::from("NIC missing"))?;
                let pos = st
                    .client
                    .tcp
                    .iter()
                    .position(|s| s.id == self.id)
                    .ok_or_else(|| String::from("TCP stream closed"))?;
                let iface = st.client.tcp[pos].tuple.iface;
                if !st
                    .router
                    .interface(iface)
                    .is_some_and(|i| i.is_routable())
                {
                    return Err(String::from("network interface link down"));
                }
                let slot = &mut st.client.tcp[pos];
                if slot.peer_closed {
                    return Err(String::from("TCP stream closed"));
                }
                let take = (data.len() - off).min(slot.peer_mss);
                let seg_seq = slot.our_seq;
                let seg_end = seg_seq.wrapping_add(take as u32);
                let flags = if off + take >= data.len() {
                    TCP_ACK | TCP_PSH
                } else {
                    TCP_ACK
                };
                slot.our_seq = seg_end;
                let tuple = slot.tuple;
                let pseq = slot.peer_seq;
                st.send_tcp_on(tuple, seg_seq, pseq, flags, &data[off..off + take]);
                (tuple, seg_seq, seg_end, take, flags)
            };

            let mut acked = false;
            for attempt in 0..8 {
                if attempt > 0 {
                    let mut guard = NET_STATE.lock();
                    let st = guard
                        .as_mut()
                        .ok_or_else(|| String::from("NIC missing"))?;
                    let Some(slot) = st.client.tcp.iter().find(|s| s.id == self.id) else {
                        return Err(String::from("TCP stream closed"));
                    };
                    if slot.peer_closed {
                        return Err(String::from("TCP peer reset during write"));
                    }
                    let pseq = slot.peer_seq;
                    st.send_tcp_on(tuple, seg_seq, pseq, flags, &data[off..off + take]);
                }
                let rto = cpu::now_nanos().saturating_add(350_000_000);
                loop {
                    checkpoint().await;
                    let now = cpu::now_nanos();
                    {
                        let guard = NET_STATE.lock();
                        let st = guard
                            .as_ref()
                            .ok_or_else(|| String::from("NIC missing"))?;
                        let Some(slot) = st.client.tcp.iter().find(|s| s.id == self.id) else {
                            return Err(String::from("TCP stream closed"));
                        };
                        if !st
                            .router
                            .interface(slot.tuple.iface)
                            .is_some_and(|i| i.is_routable())
                        {
                            return Err(String::from("network interface link down"));
                        }
                        if slot.highest_ack.wrapping_sub(seg_end) < 0x8000_0000 {
                            acked = true;
                            break;
                        }
                        if slot.peer_closed {
                            return Err(String::from("TCP peer reset during write"));
                        }
                    }
                    if now >= rto {
                        break;
                    }
                }
                if acked {
                    break;
                }
            }
            if !acked {
                return Err(String::from("TCP write ACK timed out"));
            }
            off += take;
        }
        Ok(())
    }

    pub async fn read_async(&mut self, out: &mut [u8]) -> Result<usize, String> {
        if out.is_empty() || self.closed {
            return Ok(0);
        }
        let dl = cpu::now_nanos().saturating_add(self.timeout_ms.clamp(200, 15_000) * 1_000_000);
        loop {
            {
                let mut guard = NET_STATE.lock();
                let st = guard
                    .as_mut()
                    .ok_or_else(|| String::from("NIC missing"))?;
                let Some(pos) = st.client.tcp.iter().position(|s| s.id == self.id) else {
                    return Ok(0);
                };
                let got = st.client.tcp[pos].take_rx(out);
                if got > 0 {
                    return Ok(got);
                }
                if st.client.tcp[pos].peer_closed {
                    return Ok(0);
                }
                let iface = st.client.tcp[pos].tuple.iface;
                if !st
                    .router
                    .interface(iface)
                    .is_some_and(|i| i.is_routable())
                {
                    return Err(String::from("network interface link down"));
                }
            }
            if cpu::now_nanos() >= dl {
                return Err(String::from("TCP read timed out"));
            }
            checkpoint().await;
        }
    }

    /// Advances queued outbound TCP segments and handles RTO retransmissions without blocking.
    /// Returns `Ok(true)` once all queued bytes have been acknowledged by the peer.
    pub fn poll_tx(&mut self) -> Result<bool, TcpNonblockErr> {
        if self.closed {
            return Err(TcpNonblockErr::Closed);
        }
        loop {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or(TcpNonblockErr::Io("NIC missing"))?;
            let Some(pos) = st.client.tcp.iter().position(|s| s.id == self.id) else {
                return Err(TcpNonblockErr::Closed);
            };
            let iface = st.client.tcp[pos].tuple.iface;
            if !st
                .router
                .interface(iface)
                .is_some_and(|i| i.is_routable())
            {
                return Err(TcpNonblockErr::Io("network interface link down"));
            }
            if let Some(mut inflight) = self.inflight {
                let slot = &st.client.tcp[pos];
                if slot.highest_ack.wrapping_sub(inflight.seg_end) < 0x8000_0000 {
                    self.tx_pos += inflight.len;
                    if self.tx_pos >= self.tx_buf.len() {
                        self.tx_buf.clear();
                        self.tx_pos = 0;
                    }
                    self.inflight = None;
                    continue;
                }
                if slot.peer_closed {
                    return Err(TcpNonblockErr::Closed);
                }
                let now = cpu::now_nanos();
                if now >= inflight.next_rto_ns {
                    if inflight.retries >= TCP_TX_MAX_RETRIES {
                        return Err(TcpNonblockErr::TimedOut);
                    }
                    let tuple = slot.tuple;
                    let pseq = slot.peer_seq;
                    let end = self.tx_pos + inflight.len;
                    st.send_tcp_on(
                        tuple,
                        inflight.seg_seq,
                        pseq,
                        inflight.flags,
                        &self.tx_buf[self.tx_pos..end],
                    );
                    inflight.retries += 1;
                    inflight.next_rto_ns = now.saturating_add(TCP_TX_RTO_NS);
                    self.inflight = Some(inflight);
                }
                return Ok(false);
            }
            if self.tx_pos >= self.tx_buf.len() {
                return Ok(true);
            }
            if st.client.tcp[pos].peer_closed {
                return Err(TcpNonblockErr::Closed);
            }
            let (tuple, seg_seq, seg_end, take, flags, pseq) = {
                let slot = &mut st.client.tcp[pos];
                let take = (self.tx_buf.len() - self.tx_pos).min(slot.peer_mss);
                let seg_seq = slot.our_seq;
                let seg_end = seg_seq.wrapping_add(take as u32);
                let flags = if self.tx_pos + take >= self.tx_buf.len() {
                    TCP_ACK | TCP_PSH
                } else {
                    TCP_ACK
                };
                slot.our_seq = seg_end;
                (slot.tuple, seg_seq, seg_end, take, flags, slot.peer_seq)
            };
            st.send_tcp_on(
                tuple,
                seg_seq,
                pseq,
                flags,
                &self.tx_buf[self.tx_pos..self.tx_pos + take],
            );
            self.inflight = Some(InflightTx {
                seg_seq,
                seg_end,
                len: take,
                flags,
                next_rto_ns: cpu::now_nanos().saturating_add(TCP_TX_RTO_NS),
                retries: 0,
            });
            return Ok(false);
        }
    }

    /// Buffers outbound bytes up to the bounded send queue and immediately sends the next segment.
    pub fn try_write_nonblocking(&mut self, data: &[u8]) -> Result<usize, TcpNonblockErr> {
        let _ = self.poll_tx()?;
        if data.is_empty() {
            return Ok(0);
        }
        let pending = self.tx_buf.len().saturating_sub(self.tx_pos);
        let avail = MAX_CLIENT_TCP_TX_QUEUE.saturating_sub(pending);
        if avail == 0 {
            return Err(TcpNonblockErr::WouldBlock);
        }
        if self.tx_pos >= 16_384 {
            self.tx_buf.drain(..self.tx_pos);
            self.tx_pos = 0;
        }
        let accept = data.len().min(avail);
        self.tx_buf.extend_from_slice(&data[..accept]);
        let _ = self.poll_tx()?;
        Ok(accept)
    }

    /// Reads already-buffered bytes without blocking. Returns `Ok(None)` when no data is ready
    /// and `Ok(Some(0))` on clean EOF.
    pub fn try_read_nonblocking(&mut self, out: &mut [u8]) -> Result<Option<usize>, &'static str> {
        let _ = self.poll_tx();
        if out.is_empty() || self.closed {
            return Ok(Some(0));
        }
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or("NIC missing")?;
        let Some(pos) = st.client.tcp.iter().position(|s| s.id == self.id) else {
            return Ok(Some(0));
        };
        let got = st.client.tcp[pos].take_rx(out);
        if got > 0 {
            return Ok(Some(got));
        }
        if st.client.tcp[pos].peer_closed {
            return Ok(Some(0));
        }
        let iface = st.client.tcp[pos].tuple.iface;
        if !st
            .router
            .interface(iface)
            .is_some_and(|i| i.is_routable())
        {
            return Err("network interface link down");
        }
        Ok(None)
    }

    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        if let Some(st) = NET_STATE.lock().as_mut()
            && let Some(pos) = st.client.tcp.iter().position(|s| s.id == self.id)
        {
            let slot = st.client.tcp.swap_remove(pos);
            match slot.state {
                ClientTcpState::Established if !slot.peer_closed => {
                    st.send_tcp_on(
                        slot.tuple,
                        slot.our_seq,
                        slot.peer_seq,
                        TCP_ACK | TCP_FIN,
                        &[],
                    );
                }
                ClientTcpState::Connecting => {
                    st.send_tcp_on(slot.tuple, slot.isn.wrapping_add(1), 0, TCP_RST, &[]);
                }
                _ => {}
            }
        }
    }
}

impl Drop for AsyncTcpStream {
    fn drop(&mut self) {
        self.close();
    }
}
