#![forbid(unsafe_code)]
//! Pure `no_std` bare-metal IPv6 link-local (`fe80::`) + ICMPv6 NDP + UDP + TCP stack
//! for direct USB 3.0 CDC-NCM communication with wired VR headsets (e.g. Meta Quest 3)
//! without booting any Linux networking VM.
//!
//! Supported protocols over raw L2 Ethernet II frames (`0x86DD`):
//! - Deterministic locally-administered host MAC distinct from the USB gadget MAC and
//!   RFC 4291 EUI-64 link-local IPv6 address (`fe80::/64`).
//! - ICMPv6 Neighbor Discovery (RFC 4861 NS/NA on solicited-node multicast & unicast) and
//!   ICMPv6 Echo Request/Reply (RFC 4443).
//! - IPv6 UDP (RFC 8200 mandatory checksum) receiving unicast and `ff02::1` link-local
//!   all-nodes multicast datagrams (for CranVR discovery `:9950` and media `:9951`).
//! - IPv6 TCP server with sliding window (`WScale`), MSS negotiation (`1440` B), RTO
//!   retransmission, and clean `FIN`/`RST` teardown (for CranVR `:9950`).

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use crate::usb_ncm::{MAX_ETH_FRAME, MIN_ETH_FRAME, UsbNetBridge};

const ETH_TYPE_IPV6: u16 = 0x86DD;
const IPV6_HDR_LEN: usize = 40;
const NEXT_HDR_TCP: u8 = 6;
const NEXT_HDR_UDP: u8 = 17;
const NEXT_HDR_ICMPV6: u8 = 58;

const ICMPV6_ECHO_REQ: u8 = 128;
const ICMPV6_ECHO_REPLY: u8 = 129;
const ICMPV6_NEIGHBOR_SOLICIT: u8 = 135;
const ICMPV6_NEIGHBOR_ADVERT: u8 = 136;

const TCP_FIN: u8 = 0x01;
const TCP_SYN: u8 = 0x02;
const TCP_RST: u8 = 0x04;
const TCP_PSH: u8 = 0x08;
const TCP_ACK: u8 = 0x10;

/// Standard IPv6 TCP MSS over 1500-byte Ethernet (1500 - 40 IPv6 - 20 TCP).
pub const IPV6_TCP_MSS: usize = 1440;
/// Maximum IPv6 UDP payload fitting in one unfragmented 1500-byte Ethernet frame.
pub const IPV6_UDP_MAX_PAYLOAD: usize = 1452;
const TCP_MAX_INFLIGHT: usize = 256 * 1024;
const TCP_RX_WSCALE: u8 = 2; // Advertise 32768 << 2 = 128 KiB receive window.
const TCP_RX_RAW_WND: u16 = 32768;
const TCP_MAX_TX_BUF: usize = 4 * 1024 * 1024;
const TCP_RTO_NS: u64 = 150_000_000;
const TCP_IDLE_TIMEOUT_NS: u64 = 60_000_000_000;
const MAX_TCP_CONNS: usize = 4;
const MAX_NEIGHBORS: usize = 8;
const MAX_TX_FRAMES: usize = 512;

/// Link-local all-nodes IPv6 multicast address (`ff02::1`).
pub const IPV6_ALL_NODES: [u8; 16] = [0xFF, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];

/// Derives a locally-administered unicast host MAC strictly distinct from `device_mac`.
pub const fn derive_host_mac(device_mac: [u8; 6]) -> [u8; 6] {
    let mut mac = device_mac;
    mac[0] = (mac[0] | 0x02) & !0x01;
    mac[5] ^= 0x01;
    if mac[0] == device_mac[0]
        && mac[1] == device_mac[1]
        && mac[2] == device_mac[2]
        && mac[3] == device_mac[3]
        && mac[4] == device_mac[4]
        && mac[5] == device_mac[5]
    {
        mac[4] ^= 0x01;
    }
    mac
}

/// Computes the RFC 4291 EUI-64 link-local IPv6 address (`fe80::...`) for `mac`.
pub const fn eui64_link_local(mac: [u8; 6]) -> [u8; 16] {
    [
        0xFE,
        0x80,
        0,
        0,
        0,
        0,
        0,
        0,
        mac[0] ^ 0x02,
        mac[1],
        mac[2],
        0xFF,
        0xFE,
        mac[3],
        mac[4],
        mac[5],
    ]
}

/// Computes the RFC 4291 solicited-node multicast address (`ff02::1:ffXX:XXXX`) for `ip`.
pub const fn solicited_node_multicast(ip: [u8; 16]) -> [u8; 16] {
    [
        0xFF, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0xFF, ip[13], ip[14], ip[15],
    ]
}

/// Maps an IPv6 multicast address to its RFC 2464 Ethernet multicast MAC (`33:33:..`).
pub const fn ipv6_multicast_mac(ip: [u8; 16]) -> [u8; 6] {
    [0x33, 0x33, ip[12], ip[13], ip[14], ip[15]]
}

/// Computes the RFC 8200 IPv6 upper-layer checksum (pseudo-header + `payload`).
pub fn ipv6_upper_checksum(
    src_ip: [u8; 16],
    dst_ip: [u8; 16],
    next_hdr: u8,
    payload: &[u8],
) -> u16 {
    let mut total: u64 = u64::from(next_hdr) + u64::from(payload.len() as u32);
    for pair in src_ip.as_chunks::<2>().0 {
        total += u64::from(u16::from_be_bytes(*pair));
    }
    for pair in dst_ip.as_chunks::<2>().0 {
        total += u64::from(u16::from_be_bytes(*pair));
    }
    let (pairs, rem) = payload.as_chunks::<2>();
    // 32,768 pairs * 65,535 < 2^31 < u32::MAX, so `s` never wraps while staying NEON-vectorizable.
    for block in pairs.chunks(32768) {
        let mut s = 0u32;
        for pair in block {
            s += u32::from(u16::from_be_bytes(*pair));
        }
        total += u64::from(s);
    }
    if let Some(&b) = rem.first() {
        total += u64::from(b) << 8;
    }
    while (total >> 16) != 0 {
        total = (total & 0xFFFF) + (total >> 16);
    }
    !(total as u16)
}

/// Borrowed inbound application event produced by [`UsbIpv6Stack::handle_frame_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsbIpv6EventRef<'a> {
    Udp {
        src_ip: [u8; 16],
        src_mac: [u8; 6],
        src_port: u16,
        dst_port: u16,
        payload: &'a [u8],
    },
    TcpAccepted {
        conn_id: u32,
        peer_ip: [u8; 16],
        peer_mac: [u8; 6],
        peer_port: u16,
        local_port: u16,
    },
    TcpData {
        conn_id: u32,
        data: &'a [u8],
    },
    TcpClosed {
        conn_id: u32,
    },
}

/// Inbound application event produced by [`UsbIpv6Stack::handle_frame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UsbIpv6Event {
    Udp {
        src_ip: [u8; 16],
        src_mac: [u8; 6],
        src_port: u16,
        dst_port: u16,
        payload: Vec<u8>,
    },
    TcpAccepted {
        conn_id: u32,
        peer_ip: [u8; 16],
        peer_mac: [u8; 6],
        peer_port: u16,
        local_port: u16,
    },
    TcpData {
        conn_id: u32,
        data: Vec<u8>,
    },
    TcpClosed {
        conn_id: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TcpState {
    Closed,
    SynReceived,
    Established,
    FinWait,
}

struct TcpConn {
    id: u32,
    state: TcpState,
    peer_ip: [u8; 16],
    peer_mac: [u8; 6],
    peer_port: u16,
    local_port: u16,
    our_una: u32,
    peer_seq: u32,
    peer_wnd: u32,
    peer_wscale: u8,
    peer_mss: usize,
    tx_buf: Vec<u8>,
    tx_acked: usize,
    tx_sent: usize,
    close_after_tx: bool,
    last_rx_ns: u64,
    last_tx_ns: u64,
}

impl TcpConn {
    fn new() -> Self {
        Self {
            id: 0,
            state: TcpState::Closed,
            peer_ip: [0; 16],
            peer_mac: [0; 6],
            peer_port: 0,
            local_port: 0,
            our_una: 0,
            peer_seq: 0,
            peer_wnd: 65535,
            peer_wscale: 0,
            peer_mss: IPV6_TCP_MSS,
            tx_buf: Vec::new(),
            tx_acked: 0,
            tx_sent: 0,
            close_after_tx: false,
            last_rx_ns: 0,
            last_tx_ns: 0,
        }
    }

    fn reset(&mut self) {
        self.id = 0;
        self.state = TcpState::Closed;
        self.peer_ip = [0; 16];
        self.peer_mac = [0; 6];
        self.peer_port = 0;
        self.local_port = 0;
        self.our_una = 0;
        self.peer_seq = 0;
        self.peer_wnd = 65535;
        self.peer_wscale = 0;
        self.peer_mss = IPV6_TCP_MSS;
        self.tx_buf.clear();
        self.tx_acked = 0;
        self.tx_sent = 0;
        self.close_after_tx = false;
        self.last_rx_ns = 0;
        self.last_tx_ns = 0;
    }
}

/// Pure `no_std` bare-metal IPv6 link-local stack bound to a USB CDC-NCM Ethernet interface.
pub struct UsbIpv6Stack {
    host_mac: [u8; 6],
    host_ip: [u8; 16],
    solicited_ip: [u8; 16],
    tcp_listen_port: u16,
    next_conn_id: u32,
    isn_counter: u32,
    neighbors: [([u8; 16], [u8; 6]); MAX_NEIGHBORS],
    neighbor_len: usize,
    conns: [TcpConn; MAX_TCP_CONNS],
    tx_frames: VecDeque<Vec<u8>>,
    events: VecDeque<UsbIpv6Event>,
}

impl UsbIpv6Stack {
    /// Creates a new link-local IPv6 stack deriving a distinct locally-administered host MAC from
    /// the attached USB gadget MAC `device_mac`.
    pub fn new(device_mac: [u8; 6], tcp_listen_port: u16) -> Self {
        let host_mac = derive_host_mac(device_mac);
        let host_ip = eui64_link_local(host_mac);
        let solicited_ip = solicited_node_multicast(host_ip);
        Self {
            host_mac,
            host_ip,
            solicited_ip,
            tcp_listen_port,
            next_conn_id: 1,
            isn_counter: 0x4352_5636,
            neighbors: [([0; 16], [0; 6]); MAX_NEIGHBORS],
            neighbor_len: 0,
            conns: core::array::from_fn(|_| TcpConn::new()),
            tx_frames: VecDeque::new(),
            events: VecDeque::new(),
        }
    }

    pub const fn host_mac(&self) -> [u8; 6] {
        self.host_mac
    }

    pub const fn host_ip(&self) -> [u8; 16] {
        self.host_ip
    }

    /// Looks up a cached Ethernet MAC for a link-local IPv6 peer.
    pub fn lookup_neighbor(&self, ip: [u8; 16]) -> Option<[u8; 6]> {
        self.neighbors[..self.neighbor_len]
            .iter()
            .find(|&&(nip, _)| nip == ip)
            .map(|&(_, mac)| mac)
    }

    fn record_neighbor(&mut self, ip: [u8; 16], mac: [u8; 6]) {
        if ip == [0; 16] || ip[0] == 0xFF || (mac[0] & 0x01) != 0 {
            return;
        }
        for entry in &mut self.neighbors[..self.neighbor_len] {
            if entry.0 == ip {
                entry.1 = mac;
                return;
            }
        }
        if self.neighbor_len < MAX_NEIGHBORS {
            self.neighbors[self.neighbor_len] = (ip, mac);
            self.neighbor_len += 1;
        } else {
            self.neighbors.copy_within(1..MAX_NEIGHBORS, 0);
            self.neighbors[MAX_NEIGHBORS - 1] = (ip, mac);
        }
    }

    /// Pops the next outbound Ethernet II frame queued for USB CDC-NCM Bulk-OUT.
    pub fn pop_tx_frame(&mut self) -> Option<Vec<u8>> {
        self.tx_frames.pop_front()
    }

    /// Pops the next decoded UDP or TCP event for the bare-metal CranVR host.
    pub fn pop_event(&mut self) -> Option<UsbIpv6Event> {
        self.events.pop_front()
    }

    /// Processes one inbound raw Ethernet II frame from the USB CDC-NCM interface.
    pub fn handle_frame(&mut self, frame: &[u8], now_ns: u64) {
        let mut events = core::mem::take(&mut self.events);
        let mut tx_frames = core::mem::take(&mut self.tx_frames);
        {
            let mut sink = TxSink::Queue(&mut tx_frames);
            self.handle_frame_core(frame, now_ns, &mut sink, &mut |ev| {
                events.push_back(ev.to_owned())
            });
        }
        self.tx_frames = tx_frames;
        self.events = events;
    }

    /// Processes one inbound raw Ethernet II frame with zero heap allocations for UDP, ICMPv6
    /// NDP/Echo, and TCP control frames, delivering borrowed events to `on_event` and outbound
    /// Ethernet frames via `on_tx`.
    pub fn handle_frame_with<'a, E, T>(
        &mut self,
        frame: &'a [u8],
        now_ns: u64,
        tx_scratch: &mut [u8; MAX_ETH_FRAME],
        mut on_event: E,
        mut on_tx: T,
    ) where
        E: FnMut(UsbIpv6EventRef<'a>),
        T: FnMut(&[u8]),
    {
        let mut sink = TxSink::Slice {
            buf: tx_scratch,
            cb: &mut on_tx,
        };
        self.handle_frame_core(frame, now_ns, &mut sink, &mut on_event);
    }

    fn handle_frame_core<'a>(
        &mut self,
        frame: &'a [u8],
        now_ns: u64,
        tx_sink: &mut TxSink<'_>,
        on_event: &mut dyn FnMut(UsbIpv6EventRef<'a>),
    ) {
        if frame.len() < MIN_ETH_FRAME + IPV6_HDR_LEN || frame.len() > MAX_ETH_FRAME {
            return;
        }
        let eth_type = u16::from_be_bytes([frame[12], frame[13]]);
        if eth_type != ETH_TYPE_IPV6 {
            return;
        }
        let mut src_mac = [0u8; 6];
        src_mac.copy_from_slice(&frame[6..12]);
        let ip = &frame[14..];
        if (ip[0] >> 4) != 6 {
            return;
        }
        let payload_len = u16::from_be_bytes([ip[4], ip[5]]) as usize;
        if IPV6_HDR_LEN + payload_len > ip.len() {
            return;
        }
        let next_hdr = ip[6];
        let hop_limit = ip[7];
        let mut src_ip = [0u8; 16];
        let mut dst_ip = [0u8; 16];
        src_ip.copy_from_slice(&ip[8..24]);
        dst_ip.copy_from_slice(&ip[24..40]);

        let addressed_to_us =
            dst_ip == self.host_ip || dst_ip == IPV6_ALL_NODES || dst_ip == self.solicited_ip;
        if !addressed_to_us {
            return;
        }
        if src_ip != [0; 16] {
            self.record_neighbor(src_ip, src_mac);
        }

        let l4 = &ip[IPV6_HDR_LEN..IPV6_HDR_LEN + payload_len];
        match next_hdr {
            NEXT_HDR_ICMPV6 => self.handle_icmpv6(src_mac, src_ip, dst_ip, hop_limit, l4, tx_sink),
            NEXT_HDR_UDP => handle_udp(src_mac, src_ip, dst_ip, l4, on_event),
            NEXT_HDR_TCP if dst_ip == self.host_ip => {
                self.handle_tcp(src_mac, src_ip, l4, now_ns, tx_sink, on_event);
            }
            _ => {}
        }
    }

    /// Move whole Ethernet frames in order. Retain a blocked head for the next poll.
    pub fn flush_tx(&mut self, bridge: &mut UsbNetBridge) {
        bridge.accept_host_frames(&mut self.tx_frames);
    }

    /// Return the number of rejected datagrams. Give the link a chance to
    /// drain a full queue once per batch without waiting for device completions.
    pub fn send_udp_batch(
        &mut self,
        dst_ip: [u8; 16],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        payloads: &[impl AsRef<[u8]>],
        flush: impl FnOnce(&mut Self),
    ) -> usize {
        let mut flush = Some(flush);
        let mut rejected = 0;
        for (i, payload) in payloads.iter().enumerate() {
            if self.tx_frames.len() == MAX_TX_FRAMES {
                if let Some(drain) = flush.take() {
                    drain(self);
                }
                if self.tx_frames.len() == MAX_TX_FRAMES {
                    return rejected + payloads.len() - i;
                }
            }
            if !self.send_udp(dst_ip, dst_mac, src_port, dst_port, payload.as_ref()) {
                rejected += 1;
            }
        }
        rejected
    }

    fn resolve_udp_target(
        &self,
        dst_ip: [u8; 16],
        dst_mac: Option<[u8; 6]>,
        payload: &[u8],
    ) -> Option<([u8; 6], usize)> {
        if payload.len() > IPV6_UDP_MAX_PAYLOAD {
            return None;
        }
        let mac = if dst_ip[0] == 0xFF {
            ipv6_multicast_mac(dst_ip)
        } else {
            dst_mac.or_else(|| self.lookup_neighbor(dst_ip))?
        };
        let udp_len = 8 + payload.len();
        let total = MIN_ETH_FRAME + IPV6_HDR_LEN + udp_len;
        if total > MAX_ETH_FRAME {
            return None;
        }
        Some((mac, udp_len))
    }

    /// Encodes one IPv6 UDP Ethernet II frame directly into `out`, reusing `out`'s existing
    /// capacity for zero steady-state heap allocations.
    pub fn encode_udp_frame_into(
        &self,
        dst_ip: [u8; 16],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        payload: &[u8],
        out: &mut Vec<u8>,
    ) -> bool {
        let Some((dst_mac, udp_len)) = self.resolve_udp_target(dst_ip, dst_mac, payload) else {
            return false;
        };
        let total = MIN_ETH_FRAME + IPV6_HDR_LEN + udp_len;
        out.resize(total, 0);
        write_ipv6_eth_header(
            out,
            dst_mac,
            self.host_mac,
            self.host_ip,
            dst_ip,
            NEXT_HDR_UDP,
            64,
            udp_len,
        );
        fill_udp_l4(
            &mut out[MIN_ETH_FRAME + IPV6_HDR_LEN..total],
            self.host_ip,
            dst_ip,
            src_port,
            dst_port,
            payload,
        );
        true
    }

    /// Encodes one IPv6 UDP Ethernet II frame directly into stack slice `out`, returning the
    /// encoded frame length on success (`0` heap allocations).
    pub fn encode_udp_frame_slice(
        &self,
        dst_ip: [u8; 16],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        payload: &[u8],
        out: &mut [u8],
    ) -> Option<usize> {
        let (dst_mac, udp_len) = self.resolve_udp_target(dst_ip, dst_mac, payload)?;
        let total = MIN_ETH_FRAME + IPV6_HDR_LEN + udp_len;
        if out.len() < total {
            return None;
        }
        write_ipv6_eth_header(
            &mut out[..total],
            dst_mac,
            self.host_mac,
            self.host_ip,
            dst_ip,
            NEXT_HDR_UDP,
            64,
            udp_len,
        );
        fill_udp_l4(
            &mut out[MIN_ETH_FRAME + IPV6_HDR_LEN..total],
            self.host_ip,
            dst_ip,
            src_port,
            dst_port,
            payload,
        );
        Some(total)
    }

    /// Sends one IPv6 UDP datagram to `dst_ip` (`dst_mac` may be omitted to use the neighbor cache).
    pub fn send_udp(
        &mut self,
        dst_ip: [u8; 16],
        dst_mac: Option<[u8; 6]>,
        src_port: u16,
        dst_port: u16,
        payload: &[u8],
    ) -> bool {
        let Some((dst_mac, udp_len)) = self.resolve_udp_target(dst_ip, dst_mac, payload) else {
            return false;
        };
        let host_ip = self.host_ip;
        let host_mac = self.host_mac;
        let mut sink = TxSink::Queue(&mut self.tx_frames);
        emit_ipv6_l4(
            &mut sink,
            host_mac,
            host_ip,
            dst_mac,
            dst_ip,
            NEXT_HDR_UDP,
            64,
            udp_len,
            &mut |l4| fill_udp_l4(l4, host_ip, dst_ip, src_port, dst_port, payload),
        )
    }

    /// Appends outbound application bytes to TCP connection `conn_id` and transmits immediately.
    pub fn tcp_send(&mut self, conn_id: u32, data: &[u8], now_ns: u64) -> bool {
        if data.is_empty() {
            return true;
        }
        let Some(idx) = self
            .conns
            .iter()
            .position(|c| c.id == conn_id && c.state == TcpState::Established && !c.close_after_tx)
        else {
            return false;
        };
        let conn = &mut self.conns[idx];
        if !crate::tcp::append_record(
            &mut conn.tx_buf,
            &mut conn.tx_acked,
            &mut conn.tx_sent,
            TCP_MAX_TX_BUF,
            data,
        ) {
            return false;
        }
        let host_mac = self.host_mac;
        let host_ip = self.host_ip;
        let mut tx_frames = core::mem::take(&mut self.tx_frames);
        {
            let mut sink = TxSink::Queue(&mut tx_frames);
            pump_tcp_tx_conn(host_mac, host_ip, &mut self.conns[idx], &mut sink, now_ns);
        }
        self.tx_frames = tx_frames;
        true
    }

    /// Requests graceful close (`FIN` once queued bytes are ACKed) of TCP connection `conn_id`.
    pub fn tcp_close(&mut self, conn_id: u32, now_ns: u64) {
        if let Some(idx) = self
            .conns
            .iter()
            .position(|c| c.id == conn_id && c.state == TcpState::Established)
        {
            self.conns[idx].close_after_tx = true;
            let host_mac = self.host_mac;
            let host_ip = self.host_ip;
            let mut tx_frames = core::mem::take(&mut self.tx_frames);
            {
                let mut sink = TxSink::Queue(&mut tx_frames);
                pump_tcp_tx_conn(host_mac, host_ip, &mut self.conns[idx], &mut sink, now_ns);
            }
            self.tx_frames = tx_frames;
        }
    }

    /// Drives RTO retransmissions and idle timeouts for active TCP connections.
    pub fn poll_timers(&mut self, now_ns: u64) {
        let host_mac = self.host_mac;
        let host_ip = self.host_ip;
        let mut tx_frames = core::mem::take(&mut self.tx_frames);
        {
            let mut sink = TxSink::Queue(&mut tx_frames);
            for idx in 0..MAX_TCP_CONNS {
                let state = self.conns[idx].state;
                if state == TcpState::Closed {
                    continue;
                }
                let idle = now_ns.saturating_sub(self.conns[idx].last_rx_ns);
                let limit = match state {
                    TcpState::SynReceived | TcpState::FinWait => 5_000_000_000,
                    TcpState::Established => TCP_IDLE_TIMEOUT_NS,
                    TcpState::Closed => 0,
                };
                if idle >= limit {
                    let conn_id = self.conns[idx].id;
                    let was_established = state == TcpState::Established;
                    self.conns[idx].reset();
                    if was_established && conn_id != 0 {
                        self.events.push_back(UsbIpv6Event::TcpClosed { conn_id });
                    }
                    continue;
                }
                if state == TcpState::Established {
                    pump_tcp_tx_conn(host_mac, host_ip, &mut self.conns[idx], &mut sink, now_ns);
                }
            }
        }
        self.tx_frames = tx_frames;
    }

    fn handle_icmpv6(
        &mut self,
        src_mac: [u8; 6],
        src_ip: [u8; 16],
        dst_ip: [u8; 16],
        hop_limit: u8,
        icmp: &[u8],
        tx_sink: &mut TxSink<'_>,
    ) {
        if icmp.len() < 8 {
            return;
        }
        if ipv6_upper_checksum(src_ip, dst_ip, NEXT_HDR_ICMPV6, icmp) != 0 {
            return;
        }
        let kind = icmp[0];
        let code = icmp[1];
        if code != 0 {
            return;
        }
        let host_mac = self.host_mac;
        let host_ip = self.host_ip;
        match kind {
            ICMPV6_ECHO_REQ => {
                if src_ip == [0; 16] || src_ip[0] == 0xFF {
                    return;
                }
                emit_ipv6_l4(
                    tx_sink,
                    host_mac,
                    host_ip,
                    src_mac,
                    src_ip,
                    NEXT_HDR_ICMPV6,
                    64,
                    icmp.len(),
                    &mut |l4| {
                        l4.copy_from_slice(icmp);
                        l4[0] = ICMPV6_ECHO_REPLY;
                        l4[2] = 0;
                        l4[3] = 0;
                        let csum = ipv6_upper_checksum(host_ip, src_ip, NEXT_HDR_ICMPV6, l4);
                        l4[2..4].copy_from_slice(&csum.to_be_bytes());
                    },
                );
            }
            ICMPV6_NEIGHBOR_SOLICIT if hop_limit == 255 && icmp.len() >= 24 => {
                let mut target = [0u8; 16];
                target.copy_from_slice(&icmp[8..24]);
                if let Some(opt_mac) = parse_ndp_lladdr(&icmp[24..], 1)
                    && src_ip != [0; 16]
                {
                    self.record_neighbor(src_ip, opt_mac);
                }
                if target != host_ip {
                    return;
                }
                // Build Neighbor Advertisement with Target Link-Layer Address option (type 2).
                let (reply_ip, reply_mac, flags) = if src_ip == [0; 16] {
                    (IPV6_ALL_NODES, ipv6_multicast_mac(IPV6_ALL_NODES), 0x20u8)
                } else {
                    (src_ip, src_mac, 0x60u8) // Solicited | Override
                };
                emit_ipv6_l4(
                    tx_sink,
                    host_mac,
                    host_ip,
                    reply_mac,
                    reply_ip,
                    NEXT_HDR_ICMPV6,
                    255,
                    32,
                    &mut |na| {
                        na[0] = ICMPV6_NEIGHBOR_ADVERT;
                        na[1] = 0;
                        na[2] = 0;
                        na[3] = 0;
                        na[4] = flags;
                        na[5] = 0;
                        na[6] = 0;
                        na[7] = 0;
                        na[8..24].copy_from_slice(&host_ip);
                        na[24] = 2; // Option Type: Target Link-Layer Address
                        na[25] = 1; // Length: 1 unit of 8 bytes
                        na[26..32].copy_from_slice(&host_mac);
                        let csum = ipv6_upper_checksum(host_ip, reply_ip, NEXT_HDR_ICMPV6, na);
                        na[2..4].copy_from_slice(&csum.to_be_bytes());
                    },
                );
            }
            ICMPV6_NEIGHBOR_ADVERT if hop_limit == 255 && icmp.len() >= 24 => {
                let mut target = [0u8; 16];
                target.copy_from_slice(&icmp[8..24]);
                let mac = parse_ndp_lladdr(&icmp[24..], 2).unwrap_or(src_mac);
                self.record_neighbor(target, mac);
            }
            _ => {}
        }
    }

    fn handle_tcp<'a>(
        &mut self,
        src_mac: [u8; 6],
        src_ip: [u8; 16],
        tcp: &'a [u8],
        now_ns: u64,
        tx_sink: &mut TxSink<'_>,
        on_event: &mut dyn FnMut(UsbIpv6EventRef<'a>),
    ) {
        if tcp.len() < 20 {
            return;
        }
        if ipv6_upper_checksum(src_ip, self.host_ip, NEXT_HDR_TCP, tcp) != 0 {
            return;
        }
        let src_port = u16::from_be_bytes([tcp[0], tcp[1]]);
        let dst_port = u16::from_be_bytes([tcp[2], tcp[3]]);
        let seq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
        let ack = u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]);
        let hdr_len = ((tcp[12] >> 4) as usize) * 4;
        if hdr_len < 20 || hdr_len > tcp.len() {
            return;
        }
        let flags = tcp[13];
        let raw_wnd = u16::from_be_bytes([tcp[14], tcp[15]]);
        let options = &tcp[20..hdr_len];
        let payload = &tcp[hdr_len..];
        let host_mac = self.host_mac;
        let host_ip = self.host_ip;

        if dst_port != self.tcp_listen_port {
            if (flags & TCP_RST) == 0 {
                let rst_seq = if (flags & TCP_ACK) != 0 { ack } else { 0 };
                let rst_ack = seq
                    .wrapping_add(payload.len() as u32)
                    .wrapping_add(u32::from((flags & TCP_SYN) != 0))
                    .wrapping_add(u32::from((flags & TCP_FIN) != 0));
                let rst_flags = if (flags & TCP_ACK) != 0 {
                    TCP_RST
                } else {
                    TCP_RST | TCP_ACK
                };
                emit_tcp_segment(
                    tx_sink,
                    host_mac,
                    host_ip,
                    src_mac,
                    src_ip,
                    dst_port,
                    src_port,
                    rst_seq,
                    rst_ack,
                    rst_flags,
                    &[],
                    &[],
                );
            }
            return;
        }

        let existing = self.conns.iter().position(|c| {
            c.state != TcpState::Closed
                && c.peer_ip == src_ip
                && c.peer_port == src_port
                && c.local_port == dst_port
        });

        if (flags & TCP_SYN) != 0 && (flags & TCP_ACK) == 0 {
            let (peer_mss, peer_wscale) = parse_tcp_syn_options(options);
            let idx = if let Some(i) = existing {
                i
            } else if let Some(i) = self.conns.iter().position(|c| c.state == TcpState::Closed) {
                i
            } else {
                // Evict oldest FinWait/SynReceived slot if full.
                let Some(i) = self
                    .conns
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| matches!(c.state, TcpState::FinWait | TcpState::SynReceived))
                    .min_by_key(|(_, c)| c.last_rx_ns)
                    .map(|(i, _)| i)
                else {
                    return;
                };
                i
            };
            let isn = self.isn_counter ^ (now_ns as u32);
            self.isn_counter = self.isn_counter.wrapping_add(0x0102_0305);
            let conn_id = self.next_conn_id;
            self.next_conn_id = self.next_conn_id.wrapping_add(1).max(1);
            let c = &mut self.conns[idx];
            c.reset();
            c.id = conn_id;
            c.state = TcpState::SynReceived;
            c.peer_ip = src_ip;
            c.peer_mac = src_mac;
            c.peer_port = src_port;
            c.local_port = dst_port;
            c.our_una = isn.wrapping_add(1);
            c.peer_seq = seq.wrapping_add(1);
            c.peer_wnd = u32::from(raw_wnd);
            c.peer_wscale = peer_wscale;
            c.peer_mss = peer_mss;
            c.last_rx_ns = now_ns;
            c.last_tx_ns = now_ns;

            let syn_opts: [u8; 8] = [
                2,
                4,
                (IPV6_TCP_MSS >> 8) as u8,
                (IPV6_TCP_MSS & 0xFF) as u8,
                1,
                3,
                3,
                TCP_RX_WSCALE,
            ];
            emit_tcp_segment(
                tx_sink,
                host_mac,
                host_ip,
                src_mac,
                src_ip,
                dst_port,
                src_port,
                isn,
                seq.wrapping_add(1),
                TCP_SYN | TCP_ACK,
                &syn_opts,
                &[],
            );
            return;
        }

        let Some(idx) = existing else {
            if (flags & TCP_RST) == 0 {
                let rst_seq = if (flags & TCP_ACK) != 0 { ack } else { 0 };
                emit_tcp_segment(
                    tx_sink,
                    host_mac,
                    host_ip,
                    src_mac,
                    src_ip,
                    dst_port,
                    src_port,
                    rst_seq,
                    0,
                    TCP_RST,
                    &[],
                    &[],
                );
            }
            return;
        };

        if (flags & TCP_RST) != 0 {
            let conn_id = self.conns[idx].id;
            let was_established = self.conns[idx].state == TcpState::Established;
            self.conns[idx].reset();
            if was_established && conn_id != 0 {
                on_event(UsbIpv6EventRef::TcpClosed { conn_id });
            }
            return;
        }

        self.conns[idx].last_rx_ns = now_ns;
        self.conns[idx].peer_mac = src_mac;
        let scaled_wnd = u32::from(raw_wnd) << self.conns[idx].peer_wscale;
        self.conns[idx].peer_wnd = scaled_wnd;

        if self.conns[idx].state == TcpState::SynReceived {
            if (flags & TCP_ACK) != 0 && ack == self.conns[idx].our_una {
                self.conns[idx].state = TcpState::Established;
                let c = &self.conns[idx];
                on_event(UsbIpv6EventRef::TcpAccepted {
                    conn_id: c.id,
                    peer_ip: c.peer_ip,
                    peer_mac: c.peer_mac,
                    peer_port: c.peer_port,
                    local_port: c.local_port,
                });
            } else {
                return;
            }
        }

        if self.conns[idx].state == TcpState::FinWait {
            if (flags & TCP_FIN) != 0 {
                if seq == self.conns[idx].peer_seq {
                    self.conns[idx].peer_seq = self.conns[idx].peer_seq.wrapping_add(1);
                }
                let c = &mut self.conns[idx];
                emit_tcp_segment(
                    tx_sink,
                    host_mac,
                    host_ip,
                    c.peer_mac,
                    c.peer_ip,
                    c.local_port,
                    c.peer_port,
                    c.our_una,
                    c.peer_seq,
                    TCP_ACK,
                    &[],
                    &[],
                );
                c.reset();
            } else if (flags & TCP_ACK) != 0 && ack == self.conns[idx].our_una {
                self.conns[idx].reset();
            }
            return;
        }

        // Established: advance TX window on valid cumulative ACK.
        if (flags & TCP_ACK) != 0 {
            let c = &mut self.conns[idx];
            let inflight = c.tx_sent.saturating_sub(c.tx_acked);
            let advance = ack.wrapping_sub(c.our_una) as usize;
            if advance > 0 && advance <= inflight {
                c.our_una = ack;
                c.tx_acked += advance;
                if c.tx_acked == c.tx_buf.len() {
                    c.tx_buf.clear();
                    c.tx_acked = 0;
                    c.tx_sent = 0;
                } else if c.tx_acked >= 65536 {
                    c.tx_buf.drain(..c.tx_acked);
                    c.tx_sent -= c.tx_acked;
                    c.tx_acked = 0;
                }
            }
        }

        // Deliver in-order payload bytes (trimming any overlapping retransmit prefix).
        let mut need_ack = false;
        if !payload.is_empty() {
            let expected = self.conns[idx].peer_seq;
            let diff = seq.wrapping_sub(expected) as i32;
            if diff <= 0 {
                let overlap = (-diff) as usize;
                if overlap < payload.len() {
                    let fresh = &payload[overlap..];
                    self.conns[idx].peer_seq = expected.wrapping_add(fresh.len() as u32);
                    let conn_id = self.conns[idx].id;
                    on_event(UsbIpv6EventRef::TcpData {
                        conn_id,
                        data: fresh,
                    });
                }
                need_ack = true;
            } else {
                // Out-of-order segment: duplicate-ACK our expected sequence number.
                need_ack = true;
            }
        }

        if (flags & TCP_FIN) != 0
            && seq.wrapping_add(payload.len() as u32) == self.conns[idx].peer_seq
        {
            let c = &mut self.conns[idx];
            c.peer_seq = c.peer_seq.wrapping_add(1);
            let conn_id = c.id;
            emit_tcp_segment(
                tx_sink,
                host_mac,
                host_ip,
                c.peer_mac,
                c.peer_ip,
                c.local_port,
                c.peer_port,
                c.our_una,
                c.peer_seq,
                TCP_ACK | TCP_FIN,
                &[],
                &[],
            );
            c.reset();
            on_event(UsbIpv6EventRef::TcpClosed { conn_id });
            return;
        }

        if need_ack {
            let c = &self.conns[idx];
            let inflight = c.tx_sent.saturating_sub(c.tx_acked) as u32;
            emit_tcp_segment(
                tx_sink,
                host_mac,
                host_ip,
                c.peer_mac,
                c.peer_ip,
                c.local_port,
                c.peer_port,
                c.our_una.wrapping_add(inflight),
                c.peer_seq,
                TCP_ACK,
                &[],
                &[],
            );
        }

        pump_tcp_tx_conn(host_mac, host_ip, &mut self.conns[idx], tx_sink, now_ns);
    }
}

impl UsbIpv6EventRef<'_> {
    /// Materializes an owned [`UsbIpv6Event`], copying any borrowed payload slice.
    pub fn to_owned(&self) -> UsbIpv6Event {
        match *self {
            Self::Udp {
                src_ip,
                src_mac,
                src_port,
                dst_port,
                payload,
            } => UsbIpv6Event::Udp {
                src_ip,
                src_mac,
                src_port,
                dst_port,
                payload: payload.to_vec(),
            },
            Self::TcpAccepted {
                conn_id,
                peer_ip,
                peer_mac,
                peer_port,
                local_port,
            } => UsbIpv6Event::TcpAccepted {
                conn_id,
                peer_ip,
                peer_mac,
                peer_port,
                local_port,
            },
            Self::TcpData { conn_id, data } => UsbIpv6Event::TcpData {
                conn_id,
                data: data.to_vec(),
            },
            Self::TcpClosed { conn_id } => UsbIpv6Event::TcpClosed { conn_id },
        }
    }
}

enum TxSink<'a> {
    Queue(&'a mut VecDeque<Vec<u8>>),
    Slice {
        buf: &'a mut [u8; MAX_ETH_FRAME],
        cb: &'a mut dyn FnMut(&[u8]),
    },
}

#[expect(clippy::too_many_arguments)]
fn write_ipv6_eth_header(
    frame: &mut [u8],
    dst_mac: [u8; 6],
    host_mac: [u8; 6],
    host_ip: [u8; 16],
    dst_ip: [u8; 16],
    next_hdr: u8,
    hop_limit: u8,
    l4_len: usize,
) {
    frame[0..6].copy_from_slice(&dst_mac);
    frame[6..12].copy_from_slice(&host_mac);
    frame[12..14].copy_from_slice(&ETH_TYPE_IPV6.to_be_bytes());
    let ip = &mut frame[14..14 + IPV6_HDR_LEN];
    ip[0] = 0x60;
    ip[1] = 0;
    ip[2] = 0;
    ip[3] = 0;
    ip[4..6].copy_from_slice(&(l4_len as u16).to_be_bytes());
    ip[6] = next_hdr;
    ip[7] = hop_limit;
    ip[8..24].copy_from_slice(&host_ip);
    ip[24..40].copy_from_slice(&dst_ip);
}

fn fill_udp_l4(
    udp: &mut [u8],
    host_ip: [u8; 16],
    dst_ip: [u8; 16],
    src_port: u16,
    dst_port: u16,
    payload: &[u8],
) {
    let udp_len = 8 + payload.len();
    udp[0..2].copy_from_slice(&src_port.to_be_bytes());
    udp[2..4].copy_from_slice(&dst_port.to_be_bytes());
    udp[4..6].copy_from_slice(&(udp_len as u16).to_be_bytes());
    udp[6] = 0;
    udp[7] = 0;
    udp[8..].copy_from_slice(payload);
    let mut csum = ipv6_upper_checksum(host_ip, dst_ip, NEXT_HDR_UDP, udp);
    if csum == 0 {
        csum = 0xFFFF;
    }
    udp[6..8].copy_from_slice(&csum.to_be_bytes());
}

#[expect(clippy::too_many_arguments)]
fn emit_ipv6_l4(
    sink: &mut TxSink<'_>,
    host_mac: [u8; 6],
    host_ip: [u8; 16],
    dst_mac: [u8; 6],
    dst_ip: [u8; 16],
    next_hdr: u8,
    hop_limit: u8,
    l4_len: usize,
    fill_l4: &mut dyn FnMut(&mut [u8]),
) -> bool {
    let total = MIN_ETH_FRAME + IPV6_HDR_LEN + l4_len;
    if total > MAX_ETH_FRAME {
        return false;
    }
    match sink {
        TxSink::Queue(q) => {
            if q.len() >= MAX_TX_FRAMES {
                return false;
            }
            let mut frame = vec![0u8; total];
            write_ipv6_eth_header(
                &mut frame, dst_mac, host_mac, host_ip, dst_ip, next_hdr, hop_limit, l4_len,
            );
            fill_l4(&mut frame[MIN_ETH_FRAME + IPV6_HDR_LEN..total]);
            q.push_back(frame);
            true
        }
        TxSink::Slice { buf, cb } => {
            write_ipv6_eth_header(
                &mut buf[..total],
                dst_mac,
                host_mac,
                host_ip,
                dst_ip,
                next_hdr,
                hop_limit,
                l4_len,
            );
            fill_l4(&mut buf[MIN_ETH_FRAME + IPV6_HDR_LEN..total]);
            cb(&buf[..total]);
            true
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn emit_tcp_segment(
    sink: &mut TxSink<'_>,
    host_mac: [u8; 6],
    host_ip: [u8; 16],
    dst_mac: [u8; 6],
    dst_ip: [u8; 16],
    src_port: u16,
    dst_port: u16,
    seq: u32,
    ack: u32,
    flags: u8,
    options: &[u8],
    payload: &[u8],
) -> bool {
    let hdr_len = 20 + options.len();
    if !hdr_len.is_multiple_of(4) || hdr_len > 60 {
        return false;
    }
    emit_ipv6_l4(
        sink,
        host_mac,
        host_ip,
        dst_mac,
        dst_ip,
        NEXT_HDR_TCP,
        64,
        hdr_len + payload.len(),
        &mut |tcp| {
            tcp[0..2].copy_from_slice(&src_port.to_be_bytes());
            tcp[2..4].copy_from_slice(&dst_port.to_be_bytes());
            tcp[4..8].copy_from_slice(&seq.to_be_bytes());
            tcp[8..12].copy_from_slice(&ack.to_be_bytes());
            tcp[12] = ((hdr_len / 4) as u8) << 4;
            tcp[13] = flags;
            tcp[14..16].copy_from_slice(&TCP_RX_RAW_WND.to_be_bytes());
            tcp[16] = 0;
            tcp[17] = 0;
            tcp[18] = 0;
            tcp[19] = 0;
            if !options.is_empty() {
                tcp[20..hdr_len].copy_from_slice(options);
            }
            if !payload.is_empty() {
                tcp[hdr_len..].copy_from_slice(payload);
            }
            let csum = ipv6_upper_checksum(host_ip, dst_ip, NEXT_HDR_TCP, tcp);
            tcp[16..18].copy_from_slice(&csum.to_be_bytes());
        },
    )
}

fn pump_tcp_tx_conn(
    host_mac: [u8; 6],
    host_ip: [u8; 16],
    c: &mut TcpConn,
    tx_sink: &mut TxSink<'_>,
    now_ns: u64,
) {
    if c.state != TcpState::Established {
        return;
    }
    let in_flight = c.tx_sent.saturating_sub(c.tx_acked);
    if in_flight > 0 && now_ns.saturating_sub(c.last_tx_ns) >= TCP_RTO_NS {
        c.tx_sent = c.tx_acked;
    }

    let mut sent_segs = 0usize;
    let peer_mss = c.peer_mss.clamp(536, IPV6_TCP_MSS);
    let eff_wnd = (c.peer_wnd as usize).min(TCP_MAX_INFLIGHT);
    while sent_segs < 64 {
        let tx_len = c.tx_buf.len();
        if c.tx_sent >= tx_len {
            break;
        }
        let inflight = c.tx_sent - c.tx_acked;
        if eff_wnd == 0 {
            if inflight == 0 && now_ns.saturating_sub(c.last_tx_ns) >= TCP_RTO_NS {
                let probe = [c.tx_buf[c.tx_sent]];
                if emit_tcp_segment(
                    tx_sink,
                    host_mac,
                    host_ip,
                    c.peer_mac,
                    c.peer_ip,
                    c.local_port,
                    c.peer_port,
                    c.our_una,
                    c.peer_seq,
                    TCP_ACK,
                    &[],
                    &probe,
                ) {
                    c.tx_sent += 1;
                    c.last_tx_ns = now_ns;
                }
            }
            break;
        }
        if inflight >= eff_wnd {
            break;
        }
        let avail = (tx_len - c.tx_sent).min(eff_wnd - inflight).min(peer_mss);
        if avail == 0 {
            break;
        }
        let seq = c.our_una.wrapping_add(inflight as u32);
        let burst_end = c.tx_sent + avail >= tx_len || inflight + avail >= eff_wnd;
        let flags = if burst_end {
            TCP_ACK | TCP_PSH
        } else {
            TCP_ACK
        };
        if !emit_tcp_segment(
            tx_sink,
            host_mac,
            host_ip,
            c.peer_mac,
            c.peer_ip,
            c.local_port,
            c.peer_port,
            seq,
            c.peer_seq,
            flags,
            &[],
            &c.tx_buf[c.tx_sent..c.tx_sent + avail],
        ) {
            break;
        }
        c.tx_sent += avail;
        c.last_tx_ns = now_ns;
        sent_segs += 1;
    }

    if c.close_after_tx && c.tx_acked >= c.tx_buf.len() && c.tx_sent >= c.tx_buf.len() {
        let fin_seq = c.our_una;
        emit_tcp_segment(
            tx_sink,
            host_mac,
            host_ip,
            c.peer_mac,
            c.peer_ip,
            c.local_port,
            c.peer_port,
            fin_seq,
            c.peer_seq,
            TCP_ACK | TCP_FIN,
            &[],
            &[],
        );
        c.our_una = fin_seq.wrapping_add(1);
        c.tx_buf.clear();
        c.tx_acked = 0;
        c.tx_sent = 0;
        c.state = TcpState::FinWait;
        c.last_rx_ns = now_ns;
        c.last_tx_ns = now_ns;
    }
}

fn handle_udp<'a>(
    src_mac: [u8; 6],
    src_ip: [u8; 16],
    dst_ip: [u8; 16],
    udp: &'a [u8],
    on_event: &mut dyn FnMut(UsbIpv6EventRef<'a>),
) {
    if udp.len() < 8 {
        return;
    }
    let udp_len = u16::from_be_bytes([udp[4], udp[5]]) as usize;
    let rx_csum = u16::from_be_bytes([udp[6], udp[7]]);
    if rx_csum == 0 || udp_len < 8 || udp_len > udp.len() {
        return;
    }
    let slice = &udp[..udp_len];
    if ipv6_upper_checksum(src_ip, dst_ip, NEXT_HDR_UDP, slice) != 0 {
        return;
    }
    let src_port = u16::from_be_bytes([slice[0], slice[1]]);
    let dst_port = u16::from_be_bytes([slice[2], slice[3]]);
    on_event(UsbIpv6EventRef::Udp {
        src_ip,
        src_mac,
        src_port,
        dst_port,
        payload: &slice[8..],
    });
}

fn parse_ndp_lladdr(opts: &[u8], want_type: u8) -> Option<[u8; 6]> {
    let mut off = 0usize;
    while off + 2 <= opts.len() {
        let opt_type = opts[off];
        let units = opts[off + 1] as usize;
        if units == 0 {
            break;
        }
        let len = units * 8;
        if off + len > opts.len() {
            break;
        }
        if opt_type == want_type && len >= 8 {
            let mut mac = [0u8; 6];
            mac.copy_from_slice(&opts[off + 2..off + 8]);
            return Some(mac);
        }
        off += len;
    }
    None
}

fn parse_tcp_syn_options(opts: &[u8]) -> (usize, u8) {
    let mut mss = IPV6_TCP_MSS;
    let mut wscale = 0u8;
    let mut off = 0usize;
    while off < opts.len() {
        match opts[off] {
            0 => break,
            1 => off += 1,
            kind => {
                if off + 1 >= opts.len() {
                    break;
                }
                let len = opts[off + 1] as usize;
                if len < 2 || off + len > opts.len() {
                    break;
                }
                if kind == 2 && len == 4 {
                    mss = usize::from(u16::from_be_bytes([opts[off + 2], opts[off + 3]]))
                        .clamp(536, IPV6_TCP_MSS);
                } else if kind == 3 && len == 3 {
                    wscale = opts[off + 2].min(14);
                }
                off += len;
            }
        }
    }
    (mss, wscale)
}
