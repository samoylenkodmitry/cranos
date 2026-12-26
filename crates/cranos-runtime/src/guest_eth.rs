//! Layer-2 Ethernet II boundary bridging virtual guest NICs (e.g. Windows 11 Intel 82540EM) to
//! CranOS's L3 IPv4 `guest_net::Router` / `net::guest::transfer` lease boundary.
//!
//! Responsibilities:
//! - Local ARP resolution for gateway `10.77.0.1` (`52:54:00:00:77:01`), ignoring DAD probes so
//!   Windows duplicate-address detection completes immediately.
//! - Local RFC 2131 DHCPv4 server (`DISCOVER -> OFFER`, `REQUEST -> ACK/NAK`, `INFORM -> ACK`)
//!   handing out `10.77.0.2/24`, gateway & DNS `10.77.0.1`, and `MTU = 1500`.
//! - Local ICMP Echo Reply for gateway `10.77.0.1` reachability checks.
//! - Exact stripping of trailing Ethernet padding on TX (using the IPv4 `Total Length` field)
//!   before handing complete IPv4 datagrams to `guest_net::Router`.
//! - Restoration of the 14-byte Ethernet II header (and >= 60-byte minimum frame padding) on RX.

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use crate::guest_net::{CLIENT_IP, GATEWAY_IP, MTU};
use crate::guest_tcp::{LocalTcpServer, TcpEvent};
use crate::win_snapshot::bin::BinReader;

/// Default unicast MAC address assigned to a CranOS UEFI / Windows 11 guest NIC.
pub const GUEST_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
/// Virtual CranOS gateway MAC address (`10.77.0.1`).
pub const GATEWAY_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x00, 0x77, 0x01];
/// Guest IPv4 address on the virtual point-to-point subnet (`10.77.0.2`).
pub const GUEST_IP: [u8; 4] = CLIENT_IP;
/// Virtual gateway and DNS resolver IPv4 address (`10.77.0.1`).
pub const GATEWAY_IP_ADDR: [u8; 4] = GATEWAY_IP;
/// Virtual guest subnet mask (`255.255.255.0`).
pub const SUBNET_MASK: [u8; 4] = [255, 255, 255, 0];

pub const ETHER_HDR_LEN: usize = 14;
pub const MIN_ETH_FRAME_LEN: usize = 60;
pub const MAX_ETH_FRAME_LEN: usize = ETHER_HDR_LEN + MTU;

const ETH_TYPE_IPV4: u16 = 0x0800;
const ETH_TYPE_ARP: u16 = 0x0806;
const IP_PROTO_ICMP: u8 = 1;
const IP_PROTO_TCP: u8 = 6;
const IP_PROTO_UDP: u8 = 17;
const DHCP_SERVER_PORT: u16 = 67;
const DHCP_CLIENT_PORT: u16 = 68;
const DHCP_MAGIC_COOKIE: [u8; 4] = [99, 130, 83, 99];
const DHCP_MSG_DISCOVER: u8 = 1;
const DHCP_MSG_OFFER: u8 = 2;
const DHCP_MSG_REQUEST: u8 = 3;
const DHCP_MSG_ACK: u8 = 5;
const DHCP_MSG_NAK: u8 = 6;
const DHCP_MSG_INFORM: u8 = 8;
const DHCP_LEASE_SECS: u32 = 86_400;
const MAX_LOCAL_RX: usize = 64;

/// Default bounded retry interval (1 second) for re-acquiring a guest network lease after a
/// host cable change, airgap exit, or late host DHCP startup.
pub const DEFAULT_NET_RECOVERY_INTERVAL_NS: u64 = 1_000_000_000;

/// Bounded retry timer for re-acquiring a single guest `net::guest::Lease` binding after loss
/// or offline startup without spinning the host network lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestNetRecovery {
    interval_ns: u64,
    last_attempt_ns: Option<u64>,
    recoveries: u64,
}

impl GuestNetRecovery {
    /// Creates a recovery tracker with `interval_ns` minimum spacing between lease probes.
    pub const fn new(interval_ns: u64) -> Self {
        Self {
            interval_ns,
            last_attempt_ns: None,
            recoveries: 0,
        }
    }

    /// Records the initial boot lease acquisition attempt so an offline start backs off cleanly.
    pub fn note_initial(&mut self, now_ns: u64, acquired: bool) {
        self.last_attempt_ns = if acquired { None } else { Some(now_ns) };
    }

    /// Records a runtime lease loss (e.g., `transfer` returned `None`) and arms the retry timer.
    pub fn note_lost(&mut self, now_ns: u64) {
        self.last_attempt_ns = Some(now_ns);
    }

    /// Returns `true` when no lease is active and at least `interval_ns` has elapsed since the
    /// last attempt or loss, advancing the backoff timestamp on `true`.
    pub fn should_retry(&mut self, now_ns: u64, lease_active: bool) -> bool {
        if lease_active {
            return false;
        }
        let due = self
            .last_attempt_ns
            .is_none_or(|prev| now_ns.saturating_sub(prev) >= self.interval_ns);
        if due {
            self.last_attempt_ns = Some(now_ns);
        }
        due
    }

    /// The time from which [`Self::should_retry`] is true for a guest without a lease.
    pub fn next_retry_ns(&self) -> u64 {
        self.last_attempt_ns
            .map_or(0, |prev| prev.saturating_add(self.interval_ns))
    }

    /// Records a successful lease recovery on the existing guest binding.
    pub fn note_recovered(&mut self) {
        self.last_attempt_ns = None;
        self.recoveries = self.recoveries.saturating_add(1);
    }

    /// Returns total completed lease recoveries for this guest session (`0` on clean initial boot).
    pub const fn recoveries(&self) -> u64 {
        self.recoveries
    }
}

/// Telemetry counters for the guest L2 Ethernet bridge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestEthStats {
    pub tx_frames: u64,
    pub rx_frames: u64,
    pub arp_replies: u64,
    pub dhcp_offers: u64,
    pub dhcp_acks: u64,
    pub icmp_replies: u64,
    pub l3_forwarded: u64,
    pub l3_dropped: u64,
}

/// Stateful Ethernet II <-> IPv4 bridge for one virtual guest NIC.
#[derive(Clone, Debug)]
pub struct GuestEthBridge {
    guest_mac: [u8; 6],
    local_rx: VecDeque<Vec<u8>>,
    rx_pool: Vec<Vec<u8>>,
    stats: GuestEthStats,
    ip_ident: u16,
}

impl GuestEthBridge {
    /// Creates a new Ethernet bridge bound to `guest_mac`.
    pub fn new(guest_mac: [u8; 6]) -> Self {
        Self {
            guest_mac,
            local_rx: VecDeque::new(),
            rx_pool: Vec::new(),
            stats: GuestEthStats::default(),
            ip_ident: 1,
        }
    }

    /// Resets transient queues and protocol counters (called on NIC reset or guest warm reset).
    pub fn reset(&mut self) {
        while let Some(frame) = self.local_rx.pop_front() {
            self.recycle_local_rx(frame);
        }
        self.stats = GuestEthStats::default();
        self.ip_ident = 1;
    }

    /// Returns the guest MAC address configured on this bridge.
    pub const fn guest_mac(&self) -> [u8; 6] {
        self.guest_mac
    }

    /// Returns cumulative bridge statistics.
    pub const fn stats(&self) -> GuestEthStats {
        self.stats
    }

    /// Returns `true` when at least one locally synthesized L2 reply (ARP/DHCP/ICMP) awaits RX.
    pub fn has_local_rx(&self) -> bool {
        !self.local_rx.is_empty()
    }

    /// Pops the next locally synthesized L2 Ethernet frame (without 4-byte FCS), if any.
    pub fn pop_local_rx(&mut self) -> Option<Vec<u8>> {
        self.local_rx.pop_front()
    }

    /// Pops the next locally synthesized L2 Ethernet frame directly into `out`, recycling the
    /// internal frame buffer for zero steady-state heap allocations.
    pub fn pop_local_rx_into(&mut self, out: &mut Vec<u8>) -> bool {
        out.clear();
        let Some(frame) = self.local_rx.pop_front() else {
            return false;
        };
        out.extend_from_slice(&frame);
        self.recycle_local_rx(frame);
        true
    }

    /// Returns a previously popped RX Ethernet frame buffer back to the bridge's pool.
    pub fn recycle_local_rx(&mut self, mut frame: Vec<u8>) {
        if self.rx_pool.len() < MAX_LOCAL_RX {
            frame.clear();
            self.rx_pool.push(frame);
        }
    }

    fn alloc_rx_frame(&mut self, len: usize) -> Vec<u8> {
        let mut frame = self.rx_pool.pop().unwrap_or_default();
        frame.clear();
        frame.resize(len, 0);
        frame
    }

    /// Peeks the next locally synthesized L2 Ethernet frame without removing it.
    pub fn peek_local_rx(&self) -> Option<&[u8]> {
        self.local_rx.front().map(Vec::as_slice)
    }

    /// Re-queues an Ethernet frame at the front of the local RX queue (used if a multi-descriptor
    /// guest RX ring temporarily has fewer free descriptors than the frame needs).
    pub fn requeue_rx(&mut self, frame: Vec<u8>) {
        if self.local_rx.len() >= MAX_LOCAL_RX
            && let Some(dropped) = self.local_rx.pop_back()
        {
            self.recycle_local_rx(dropped);
        }
        self.local_rx.push_front(frame);
    }

    fn enqueue_local_rx(&mut self, mut frame: Vec<u8>) {
        if self.local_rx.len() >= MAX_LOCAL_RX
            && let Some(dropped) = self.local_rx.pop_front()
        {
            self.recycle_local_rx(dropped);
        }
        if frame.len() < MIN_ETH_FRAME_LEN {
            frame.resize(MIN_ETH_FRAME_LEN, 0);
        }
        self.local_rx.push_back(frame);
        self.stats.rx_frames = self.stats.rx_frames.saturating_add(1);
    }

    fn next_ip_ident(&mut self) -> u16 {
        let id = self.ip_ident;
        self.ip_ident = self.ip_ident.wrapping_add(1).max(1);
        id
    }

    /// Processes one guest-transmitted Ethernet II frame (without FCS).
    ///
    /// Local ARP, DHCPv4, and gateway ICMP Echo requests are answered directly into `local_rx`.
    /// Routable IPv4 packets have trailing Ethernet padding stripped to the IPv4 `Total Length`
    /// and are passed to `forward_ipv4`.
    pub fn handle_tx_frame<F>(&mut self, frame: &[u8], forward_ipv4: F)
    where
        F: FnMut(&mut [u8]) -> bool,
    {
        let _ = self.handle_tx_frame_with_tcp(frame, None, 0, forward_ipv4);
    }

    /// Processes one guest-transmitted Ethernet II frame with an optional VM-private local TCP
    /// service bound to `GATEWAY_IP_ADDR:port` (e.g. `10.77.0.1:47701`).
    ///
    /// Packets addressed to `(GATEWAY_IP_ADDR, local_tcp.local_port())` are terminated locally
    /// inside this VM bridge — even when external routing (`forward_ipv4`) is offline — and never
    /// traverse `guest_net` or any host OS listener.
    pub fn handle_tx_frame_with_tcp<F>(
        &mut self,
        frame: &[u8],
        local_tcp: Option<&mut LocalTcpServer>,
        now_ns: u64,
        mut forward_ipv4: F,
    ) -> TcpEvent
    where
        F: FnMut(&mut [u8]) -> bool,
    {
        if frame.len() < ETHER_HDR_LEN {
            return TcpEvent::None;
        }
        self.stats.tx_frames = self.stats.tx_frames.saturating_add(1);
        let ethertype = u16::from_be_bytes([frame[12], frame[13]]);
        match ethertype {
            ETH_TYPE_ARP => {
                self.handle_arp(frame);
                TcpEvent::None
            }
            ETH_TYPE_IPV4 => self.handle_ipv4_tx(frame, local_tcp, now_ns, &mut forward_ipv4),
            _ => TcpEvent::None,
        }
    }

    /// Drains pending outbound IPv4 segments from a VM-private [`LocalTcpServer`] into `local_rx`
    /// as Ethernet II frames without exceeding `MAX_LOCAL_RX`, recycling IPv4 buffers in-place.
    pub fn drain_local_tcp(&mut self, local_tcp: &mut LocalTcpServer) {
        while self.local_rx.len() < MAX_LOCAL_RX {
            let Some(ipv4) = local_tcp.pop_out_ipv4() else {
                break;
            };
            if let Some(frame) = self.wrap_ipv4_rx(&ipv4) {
                self.local_rx.push_back(frame);
            }
            local_tcp.recycle_out_ipv4(ipv4);
        }
    }

    /// Wraps one inbound L3 IPv4 packet from `guest_net::Router` directly into `out` without
    /// allocating once `out` is sized; increments `rx_frames` on success.
    pub fn wrap_ipv4_rx_into(&mut self, ipv4: &[u8], out: &mut Vec<u8>) -> bool {
        if ipv4.len() < 20 || ipv4.len() > MTU || (ipv4[0] >> 4) != 4 {
            return false;
        }
        let ip_len = u16::from_be_bytes([ipv4[2], ipv4[3]]) as usize;
        if ip_len < 20 || ip_len > ipv4.len() {
            return false;
        }
        let frame_len = (ETHER_HDR_LEN + ip_len).max(MIN_ETH_FRAME_LEN);
        out.clear();
        out.resize(frame_len, 0);
        out[0..6].copy_from_slice(&self.guest_mac);
        out[6..12].copy_from_slice(&GATEWAY_MAC);
        out[12..14].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
        out[ETHER_HDR_LEN..ETHER_HDR_LEN + ip_len].copy_from_slice(&ipv4[..ip_len]);
        self.stats.rx_frames = self.stats.rx_frames.saturating_add(1);
        true
    }

    /// Wraps one inbound L3 IPv4 packet from `guest_net::Router` in a 14-byte Ethernet II header
    /// (padded to at least 60 bytes, without FCS).
    pub fn wrap_ipv4_rx(&mut self, ipv4: &[u8]) -> Option<Vec<u8>> {
        let mut frame = self.rx_pool.pop().unwrap_or_default();
        if self.wrap_ipv4_rx_into(ipv4, &mut frame) {
            Some(frame)
        } else {
            self.recycle_local_rx(frame);
            None
        }
    }

    fn handle_arp(&mut self, frame: &[u8]) {
        if frame.len() < ETHER_HDR_LEN + 28 {
            return;
        }
        let arp = &frame[ETHER_HDR_LEN..ETHER_HDR_LEN + 28];
        let htype = u16::from_be_bytes([arp[0], arp[1]]);
        let ptype = u16::from_be_bytes([arp[2], arp[3]]);
        let hlen = arp[4];
        let plen = arp[5];
        let oper = u16::from_be_bytes([arp[6], arp[7]]);
        if htype != 1 || ptype != ETH_TYPE_IPV4 || hlen != 6 || plen != 4 || oper != 1 {
            return;
        }
        let mut sha = [0u8; 6];
        sha.copy_from_slice(&arp[8..14]);
        let spa: [u8; 4] = [arp[14], arp[15], arp[16], arp[17]];
        let tpa: [u8; 4] = [arp[24], arp[25], arp[26], arp[27]];
        if tpa != GATEWAY_IP_ADDR {
            return;
        }
        let mut reply = self.alloc_rx_frame(MIN_ETH_FRAME_LEN);
        reply[0..6].copy_from_slice(&sha);
        reply[6..12].copy_from_slice(&GATEWAY_MAC);
        reply[12..14].copy_from_slice(&ETH_TYPE_ARP.to_be_bytes());
        let r = &mut reply[ETHER_HDR_LEN..ETHER_HDR_LEN + 28];
        r[0..2].copy_from_slice(&1u16.to_be_bytes());
        r[2..4].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
        r[4] = 6;
        r[5] = 4;
        r[6..8].copy_from_slice(&2u16.to_be_bytes()); // ARP Reply
        r[8..14].copy_from_slice(&GATEWAY_MAC);
        r[14..18].copy_from_slice(&GATEWAY_IP_ADDR);
        r[18..24].copy_from_slice(&sha);
        r[24..28].copy_from_slice(&spa);
        self.stats.arp_replies = self.stats.arp_replies.saturating_add(1);
        self.enqueue_local_rx(reply);
    }

    fn handle_ipv4_tx<F>(
        &mut self,
        frame: &[u8],
        local_tcp: Option<&mut LocalTcpServer>,
        now_ns: u64,
        forward_ipv4: &mut F,
    ) -> TcpEvent
    where
        F: FnMut(&mut [u8]) -> bool,
    {
        if frame.len() < ETHER_HDR_LEN + 20 {
            return TcpEvent::None;
        }
        let ip = &frame[ETHER_HDR_LEN..];
        if (ip[0] >> 4) != 4 {
            return TcpEvent::None;
        }
        let ihl = usize::from(ip[0] & 0x0F) * 4;
        let total_len = usize::from(u16::from_be_bytes([ip[2], ip[3]]));
        if ihl < 20 || total_len < ihl || total_len > MTU || total_len > ip.len() {
            return TcpEvent::None;
        }
        // Strip trailing Ethernet padding cleanly to the IPv4 Total Length!
        let ip_pkt = &ip[..total_len];
        let proto = ip_pkt[9];
        let src_ip: [u8; 4] = [ip_pkt[12], ip_pkt[13], ip_pkt[14], ip_pkt[15]];
        let dst_ip: [u8; 4] = [ip_pkt[16], ip_pkt[17], ip_pkt[18], ip_pkt[19]];

        // 1. Local DHCPv4 (`UDP 68 -> 67`).
        if proto == IP_PROTO_UDP && ihl == 20 && total_len >= 28 {
            let src_port = u16::from_be_bytes([ip_pkt[20], ip_pkt[21]]);
            let dst_port = u16::from_be_bytes([ip_pkt[22], ip_pkt[23]]);
            if src_port == DHCP_CLIENT_PORT && dst_port == DHCP_SERVER_PORT {
                let udp_len = usize::from(u16::from_be_bytes([ip_pkt[24], ip_pkt[25]]));
                if udp_len >= 8 && 20 + udp_len <= total_len {
                    let mut src_mac = [0u8; 6];
                    src_mac.copy_from_slice(&frame[6..12]);
                    self.handle_dhcp(src_mac, src_ip, &ip_pkt[28..20 + udp_len]);
                }
                return TcpEvent::None;
            }
        }

        // 2. Local ICMP Echo Request to gateway `10.77.0.1`.
        if proto == IP_PROTO_ICMP
            && ihl == 20
            && dst_ip == GATEWAY_IP_ADDR
            && total_len >= 28
            && ip_pkt[20] == 8
            && ip_pkt[21] == 0
        {
            let mut src_mac = [0u8; 6];
            src_mac.copy_from_slice(&frame[6..12]);
            self.handle_icmp_echo(src_mac, src_ip, &ip_pkt[20..]);
            return TcpEvent::None;
        }

        // 2b. VM-private local TCP endpoint on gateway `10.77.0.1:<local_port>`.
        if proto == IP_PROTO_TCP
            && dst_ip == GATEWAY_IP_ADDR
            && total_len >= ihl + 20
            && let Some(server) = local_tcp
        {
            let dst_port = u16::from_be_bytes([ip_pkt[ihl + 2], ip_pkt[ihl + 3]]);
            if dst_port == server.local_port() {
                let ev = server.handle_ipv4_tcp(ip_pkt, now_ns);
                self.drain_local_tcp(server);
                return ev;
            }
        }

        // 3. Filter local broadcast / multicast / non-client noise before touching `guest_net`.
        if src_ip != GUEST_IP
            || dst_ip == [255, 255, 255, 255]
            || (dst_ip[0] == 10 && dst_ip[1] == 77 && dst_ip[2] == 0 && dst_ip[3] == 255)
            || (dst_ip[0] >= 224)
            || dst_ip[0] == 127
            || (dst_ip[0] == 169 && dst_ip[1] == 254)
            || dst_ip == GUEST_IP
        {
            return TcpEvent::None;
        }

        let mut buf = [0u8; MTU];
        buf[..total_len].copy_from_slice(ip_pkt);
        if forward_ipv4(&mut buf[..total_len]) {
            self.stats.l3_forwarded = self.stats.l3_forwarded.saturating_add(1);
        } else {
            self.stats.l3_dropped = self.stats.l3_dropped.saturating_add(1);
        }
        TcpEvent::None
    }

    fn handle_icmp_echo(&mut self, dst_mac: [u8; 6], dst_ip: [u8; 4], icmp: &[u8]) {
        if icmp.len() < 8 || 20 + icmp.len() > MTU {
            return;
        }
        if ipv4_checksum(icmp) != 0 {
            return;
        }
        let ip_len = 20 + icmp.len();
        let frame_len = (ETHER_HDR_LEN + ip_len).max(MIN_ETH_FRAME_LEN);
        let mut frame = self.alloc_rx_frame(frame_len);
        frame[0..6].copy_from_slice(&dst_mac);
        frame[6..12].copy_from_slice(&GATEWAY_MAC);
        frame[12..14].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
        let ident = self.next_ip_ident();
        {
            let ip = &mut frame[ETHER_HDR_LEN..ETHER_HDR_LEN + ip_len];
            ip[0] = 0x45;
            ip[2..4].copy_from_slice(&(ip_len as u16).to_be_bytes());
            ip[4..6].copy_from_slice(&ident.to_be_bytes());
            ip[8] = 64;
            ip[9] = IP_PROTO_ICMP;
            ip[12..16].copy_from_slice(&GATEWAY_IP_ADDR);
            ip[16..20].copy_from_slice(&dst_ip);
            let hdr_ck = ipv4_checksum(&ip[..20]);
            ip[10..12].copy_from_slice(&hdr_ck.to_be_bytes());

            let rep = &mut ip[20..];
            rep.copy_from_slice(icmp);
            rep[0] = 0; // Echo Reply
            rep[1] = 0;
            rep[2] = 0;
            rep[3] = 0;
            let icmp_ck = ipv4_checksum(rep);
            rep[2..4].copy_from_slice(&icmp_ck.to_be_bytes());
        }
        self.stats.icmp_replies = self.stats.icmp_replies.saturating_add(1);
        self.enqueue_local_rx(frame);
    }

    fn handle_dhcp(&mut self, src_mac: [u8; 6], src_ip: [u8; 4], bootp: &[u8]) {
        // BOOTP fixed header is 236 bytes + 4-byte DHCP magic cookie = 240 bytes.
        if bootp.len() < 240 || bootp[0] != 1 || bootp[1] != 1 || bootp[2] != 6 {
            return;
        }
        if bootp[236..240] != DHCP_MAGIC_COOKIE {
            return;
        }
        let xid = &bootp[4..8];
        let flags = u16::from_be_bytes([bootp[10], bootp[11]]);
        let ciaddr: [u8; 4] = [bootp[12], bootp[13], bootp[14], bootp[15]];
        let mut chaddr = [0u8; 6];
        chaddr.copy_from_slice(&bootp[28..34]);

        let mut msg_type: Option<u8> = None;
        let mut requested_ip: Option<[u8; 4]> = None;
        let mut server_id: Option<[u8; 4]> = None;
        let mut i = 240usize;
        while i < bootp.len() {
            let opt = bootp[i];
            if opt == 0 {
                i += 1;
                continue;
            }
            if opt == 255 {
                break;
            }
            if i + 1 >= bootp.len() {
                break;
            }
            let len = usize::from(bootp[i + 1]);
            if i + 2 + len > bootp.len() {
                break;
            }
            let val = &bootp[i + 2..i + 2 + len];
            match opt {
                53 if len == 1 => msg_type = Some(val[0]),
                50 if len == 4 => requested_ip = Some([val[0], val[1], val[2], val[3]]),
                54 if len == 4 => server_id = Some([val[0], val[1], val[2], val[3]]),
                _ => {}
            }
            i += 2 + len;
        }

        let Some(kind) = msg_type else {
            return;
        };
        if let Some(sid) = server_id
            && sid != GATEWAY_IP_ADDR
        {
            return;
        }

        let (reply_type, include_lease, assign_yiaddr) = match kind {
            DHCP_MSG_DISCOVER => (DHCP_MSG_OFFER, true, true),
            DHCP_MSG_REQUEST => {
                let target = requested_ip.unwrap_or(ciaddr);
                if target != [0, 0, 0, 0] && target != GUEST_IP {
                    (DHCP_MSG_NAK, false, false)
                } else {
                    (DHCP_MSG_ACK, true, true)
                }
            }
            DHCP_MSG_INFORM => (DHCP_MSG_ACK, false, false),
            _ => return,
        };

        const DHCP_REPLY_LEN: usize = 300;
        let udp_len = 8 + DHCP_REPLY_LEN;
        let ip_len = 20 + udp_len;
        let frame_len = (ETHER_HDR_LEN + ip_len).max(MIN_ETH_FRAME_LEN);
        let mut frame = self.alloc_rx_frame(frame_len);

        // RFC 2131 §4.1: broadcast when client requests broadcast flag or NAK; otherwise unicast.
        let broadcast = (flags & 0x8000) != 0 || reply_type == DHCP_MSG_NAK;
        let dst_mac = if broadcast {
            [0xFF; 6]
        } else if chaddr != [0; 6] {
            chaddr
        } else {
            src_mac
        };
        let dst_ip = if broadcast {
            [255, 255, 255, 255]
        } else if kind == DHCP_MSG_INFORM && ciaddr != [0; 4] {
            ciaddr
        } else if kind == DHCP_MSG_INFORM && src_ip != [0; 4] {
            src_ip
        } else {
            GUEST_IP
        };

        frame[0..6].copy_from_slice(&dst_mac);
        frame[6..12].copy_from_slice(&GATEWAY_MAC);
        frame[12..14].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
        let ident = self.next_ip_ident();
        {
            let ip = &mut frame[ETHER_HDR_LEN..ETHER_HDR_LEN + ip_len];
            ip[0] = 0x45;
            ip[2..4].copy_from_slice(&(ip_len as u16).to_be_bytes());
            ip[4..6].copy_from_slice(&ident.to_be_bytes());
            ip[8] = 64;
            ip[9] = IP_PROTO_UDP;
            ip[12..16].copy_from_slice(&GATEWAY_IP_ADDR);
            ip[16..20].copy_from_slice(&dst_ip);
            let hdr_ck = ipv4_checksum(&ip[..20]);
            ip[10..12].copy_from_slice(&hdr_ck.to_be_bytes());

            let udp = &mut ip[20..];
            udp[0..2].copy_from_slice(&DHCP_SERVER_PORT.to_be_bytes());
            udp[2..4].copy_from_slice(&DHCP_CLIENT_PORT.to_be_bytes());
            udp[4..6].copy_from_slice(&(udp_len as u16).to_be_bytes());

            let dhcp = &mut udp[8..8 + DHCP_REPLY_LEN];
            dhcp[0] = 2; // BOOTREPLY
            dhcp[1] = 1; // Ethernet
            dhcp[2] = 6; // MAC length
            dhcp[4..8].copy_from_slice(xid);
            dhcp[10..12].copy_from_slice(&flags.to_be_bytes());
            if kind == DHCP_MSG_INFORM {
                dhcp[12..16].copy_from_slice(&ciaddr);
            }
            if assign_yiaddr {
                dhcp[16..20].copy_from_slice(&GUEST_IP);
            }
            dhcp[20..24].copy_from_slice(&GATEWAY_IP_ADDR); // siaddr
            dhcp[28..34].copy_from_slice(&chaddr);
            dhcp[236..240].copy_from_slice(&DHCP_MAGIC_COOKIE);

            let mut opt_pos = 240usize;
            dhcp[opt_pos..opt_pos + 3].copy_from_slice(&[53, 1, reply_type]);
            opt_pos += 3;
            dhcp[opt_pos..opt_pos + 2].copy_from_slice(&[54, 4]);
            dhcp[opt_pos + 2..opt_pos + 6].copy_from_slice(&GATEWAY_IP_ADDR);
            opt_pos += 6;

            if reply_type != DHCP_MSG_NAK {
                if include_lease {
                    dhcp[opt_pos..opt_pos + 2].copy_from_slice(&[51, 4]);
                    dhcp[opt_pos + 2..opt_pos + 6].copy_from_slice(&DHCP_LEASE_SECS.to_be_bytes());
                    opt_pos += 6;
                    dhcp[opt_pos..opt_pos + 2].copy_from_slice(&[58, 4]);
                    dhcp[opt_pos + 2..opt_pos + 6]
                        .copy_from_slice(&(DHCP_LEASE_SECS / 2).to_be_bytes());
                    opt_pos += 6;
                    dhcp[opt_pos..opt_pos + 2].copy_from_slice(&[59, 4]);
                    dhcp[opt_pos + 2..opt_pos + 6]
                        .copy_from_slice(&((DHCP_LEASE_SECS * 7) / 8).to_be_bytes());
                    opt_pos += 6;
                }
                dhcp[opt_pos..opt_pos + 2].copy_from_slice(&[1, 4]);
                dhcp[opt_pos + 2..opt_pos + 6].copy_from_slice(&SUBNET_MASK);
                opt_pos += 6;
                dhcp[opt_pos..opt_pos + 2].copy_from_slice(&[3, 4]);
                dhcp[opt_pos + 2..opt_pos + 6].copy_from_slice(&GATEWAY_IP_ADDR);
                opt_pos += 6;
                dhcp[opt_pos..opt_pos + 2].copy_from_slice(&[6, 4]);
                dhcp[opt_pos + 2..opt_pos + 6].copy_from_slice(&GATEWAY_IP_ADDR);
                opt_pos += 6;
                dhcp[opt_pos..opt_pos + 2].copy_from_slice(&[26, 2]);
                dhcp[opt_pos + 2..opt_pos + 4].copy_from_slice(&(MTU as u16).to_be_bytes());
                opt_pos += 4;
                dhcp[opt_pos..opt_pos + 6].copy_from_slice(&[28, 4, 10, 77, 0, 255]);
                opt_pos += 6;
            }
            dhcp[opt_pos] = 255; // End option

            let mut udp_ck = ipv4_transport_checksum(GATEWAY_IP_ADDR, dst_ip, IP_PROTO_UDP, udp);
            if udp_ck == 0 {
                udp_ck = 0xFFFF;
            }
            udp[6..8].copy_from_slice(&udp_ck.to_be_bytes());
        }

        match reply_type {
            DHCP_MSG_OFFER => self.stats.dhcp_offers = self.stats.dhcp_offers.saturating_add(1),
            DHCP_MSG_ACK => self.stats.dhcp_acks = self.stats.dhcp_acks.saturating_add(1),
            _ => {}
        }
        self.enqueue_local_rx(frame);
    }
}

/// Computes an RFC 1071 one's-complement checksum over `data`.
pub fn ipv4_checksum(data: &[u8]) -> u16 {
    fold_ones_complement(sum_ones_complement(data))
}

/// Computes an IPv4 pseudo-header + transport payload checksum (TCP or UDP).
pub fn ipv4_transport_checksum(src: [u8; 4], dst: [u8; 4], proto: u8, payload: &[u8]) -> u16 {
    let sum = u64::from(u32::from_be_bytes(src))
        + u64::from(u32::from_be_bytes(dst))
        + u64::from(proto)
        + payload.len() as u64
        + sum_ones_complement(payload);
    fold_ones_complement(sum)
}

#[inline]
pub(crate) fn sum_ones_complement(mut data: &[u8]) -> u64 {
    // Up to 2^30 bytes fits inside 64-bit u32-pair accumulation with zero intermediate carry checks.
    const MAX_CHUNK: usize = 1usize << 30;
    if data.len() > MAX_CHUNK {
        let mut total = 0u64;
        while data.len() > MAX_CHUNK {
            let (head, tail) = data.split_at(MAX_CHUNK);
            total += u64::from(fold_raw_u64(sum_ones_complement(head)));
            data = tail;
        }
        return total + sum_ones_complement(data);
    }

    let mut s0 = 0u64;
    let mut s1 = 0u64;
    let mut s2 = 0u64;
    let mut s3 = 0u64;
    let (chunks16, mut rem) = data.as_chunks::<16>();
    for c in chunks16 {
        s0 += u64::from(u32::from_be_bytes([c[0], c[1], c[2], c[3]]));
        s1 += u64::from(u32::from_be_bytes([c[4], c[5], c[6], c[7]]));
        s2 += u64::from(u32::from_be_bytes([c[8], c[9], c[10], c[11]]));
        s3 += u64::from(u32::from_be_bytes([c[12], c[13], c[14], c[15]]));
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    if rem.len() >= 8 {
        sum += u64::from(u32::from_be_bytes([rem[0], rem[1], rem[2], rem[3]]));
        sum += u64::from(u32::from_be_bytes([rem[4], rem[5], rem[6], rem[7]]));
        rem = &rem[8..];
    }
    if rem.len() >= 4 {
        sum += u64::from(u32::from_be_bytes([rem[0], rem[1], rem[2], rem[3]]));
        rem = &rem[4..];
    }
    if rem.len() >= 2 {
        sum += u64::from(u16::from_be_bytes([rem[0], rem[1]]));
        rem = &rem[2..];
    }
    if let Some(&odd) = rem.first() {
        sum += u64::from(odd) << 8;
    }
    sum
}

#[inline]
pub(crate) fn fold_raw_u64(mut sum: u64) -> u32 {
    sum = (sum & 0xFFFF_FFFF) + (sum >> 32);
    sum = (sum & 0xFFFF_FFFF) + (sum >> 32);
    let mut s = ((sum as u32) & 0xFFFF) + ((sum as u32) >> 16);
    s = (s & 0xFFFF) + (s >> 16);
    s
}

#[inline]
pub(crate) fn fold_ones_complement(sum: u64) -> u16 {
    !(fold_raw_u64(sum) as u16)
}

impl GuestEthBridge {
    /// Serializes guest MAC, IPv4 ident counter, and cumulative stats directly into `out` without
    /// allocating once `out` is sized.
    pub fn encode_snapshot_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(72);
        out.extend_from_slice(&self.guest_mac);
        out.extend_from_slice(&self.ip_ident.to_le_bytes());
        out.extend_from_slice(&self.stats.tx_frames.to_le_bytes());
        out.extend_from_slice(&self.stats.rx_frames.to_le_bytes());
        out.extend_from_slice(&self.stats.arp_replies.to_le_bytes());
        out.extend_from_slice(&self.stats.dhcp_offers.to_le_bytes());
        out.extend_from_slice(&self.stats.dhcp_acks.to_le_bytes());
        out.extend_from_slice(&self.stats.icmp_replies.to_le_bytes());
        out.extend_from_slice(&self.stats.l3_forwarded.to_le_bytes());
        out.extend_from_slice(&self.stats.l3_dropped.to_le_bytes());
    }

    /// Serializes guest MAC, IPv4 ident counter, and cumulative stats (dropping transient L2 RX).
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(72);
        self.encode_snapshot_into(&mut out);
        out
    }

    /// Restores a [`GuestEthBridge`] from bytes produced by [`Self::encode_snapshot`].
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let guest_mac = r.take_array::<6>()?;
        let ip_ident = r.take_u16()?;
        let stats = GuestEthStats {
            tx_frames: r.take_u64()?,
            rx_frames: r.take_u64()?,
            arp_replies: r.take_u64()?,
            dhcp_offers: r.take_u64()?,
            dhcp_acks: r.take_u64()?,
            icmp_replies: r.take_u64()?,
            l3_forwarded: r.take_u64()?,
            l3_dropped: r.take_u64()?,
        };
        r.finish()?;
        Ok(Self {
            guest_mac,
            local_rx: VecDeque::new(),
            rx_pool: Vec::new(),
            stats,
            ip_ident,
        })
    }
}
