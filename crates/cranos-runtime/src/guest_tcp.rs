//! VM-private single-connection RFC 793 loopback TCP endpoint (`10.77.0.1:47701`) for the
//! driverless Windows user-session agent.
//!
//! Strictly local to one VM's [`crate::guest_eth::GuestEthBridge`]:
//! - Never binds a host OS/network listener and never traverses `net::guest::Lease`.
//! - Remains operational offline even when external routing is unavailable.
//! - Enforces a single active connection (rejecting concurrent second `SYN`s with `RST`) and
//!   exposes an explicit `force_reset()` hook so non-magic probes reset on byte 0.
//! - Prioritizes urgent control/input/close frames ahead of normal outbound data so input stays
//!   responsive even under large inbound paints.

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use crate::guest_eth::{GATEWAY_IP_ADDR, ipv4_checksum, ipv4_transport_checksum};
use crate::tcp::append_record;
use crate::win_snapshot::BinReader;

/// Default VM-private TCP port on gateway `10.77.0.1` for the Windows multi-window agent.
pub const WIN_AGENT_TCP_PORT: u16 = 47701;

const IP_PROTO_TCP: u8 = 6;
const TCP_FIN: u8 = 0x01;
const TCP_SYN: u8 = 0x02;
const TCP_RST: u8 = 0x04;
const TCP_PSH: u8 = 0x08;
const TCP_ACK: u8 = 0x10;

const DEFAULT_MSS: usize = 1460;
const LOCAL_WSCALE: u8 = 4; // 65535 << 4 ≈ 1 MiB advertised window when peer supports WS
const MAX_RX_BUFFER: usize = 2 * 1024 * 1024;
const MAX_TX_BUFFER: usize = 512 * 1024;
const MAX_PENDING_SEGMENTS: usize = 128;
const RTO_NS: u64 = 250_000_000; // 250 ms
const MAX_RETRIES: u8 = 8;

/// State of the single active VM-private TCP connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalTcpState {
    Listen,
    SynReceived,
    Established,
    FinWait,
}

/// High-level lifecycle event produced when processing an inbound guest TCP segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcpEvent {
    None,
    Connected,
    DataAvailable,
    Disconnected,
}

/// Cumulative counters for VM-private TCP diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocalTcpStats {
    pub connections_accepted: u64,
    pub concurrent_syn_resets: u64,
    pub forced_resets: u64,
    pub rx_bytes: u64,
    pub tx_bytes: u64,
    pub retransmits: u64,
}

/// Pure-Rust single-connection RFC 793 TCP server embedded inside one VM's `GuestEthBridge`.
#[derive(Clone, Debug)]
pub struct LocalTcpServer {
    local_ip: [u8; 4],
    local_port: u16,
    state: LocalTcpState,
    peer_ip: [u8; 4],
    peer_port: u16,
    peer_mss: usize,
    peer_wscale: u8,
    use_wscale: bool,
    peer_window: u32,
    snd_iss: u32,
    snd_una: u32,
    snd_nxt: u32,
    rcv_nxt: u32,
    ip_ident: u16,
    // Ordered in-flight + current frame TX bytes (compacted via `tcp::append_record`).
    tx_buf: Vec<u8>,
    tx_acked: usize,
    tx_sent: usize,
    // Urgent control/input/close frames committed at exact frame boundaries ahead of normal frames.
    urgent_queue: VecDeque<Vec<u8>>,
    // Normal outbound frames waiting for their frame-boundary commit into `tx_buf`.
    normal_queue: VecDeque<Vec<u8>>,
    normal_queued_bytes: usize,
    // Last TCP receive window advertised to the peer (for zero/low-window reopen ACKs).
    last_advertised_win: u16,
    // Delivered in-order inbound application stream bytes.
    rx_stream: VecDeque<u8>,
    // Outbound raw IPv4 packets waiting to be wrapped in Ethernet frames by `GuestEthBridge`.
    out_ipv4: VecDeque<Vec<u8>>,
    pkt_pool: Vec<Vec<u8>>,
    frame_pool: Vec<Vec<u8>>,
    rto_deadline_ns: u64,
    rto_retries: u8,
    stats: LocalTcpStats,
}

impl LocalTcpServer {
    pub fn new(local_port: u16) -> Self {
        Self {
            local_ip: GATEWAY_IP_ADDR,
            local_port,
            state: LocalTcpState::Listen,
            peer_ip: [0; 4],
            peer_port: 0,
            peer_mss: DEFAULT_MSS,
            peer_wscale: 0,
            use_wscale: false,
            peer_window: 65535,
            snd_iss: 0x1047_7001,
            snd_una: 0,
            snd_nxt: 0,
            rcv_nxt: 0,
            ip_ident: 1,
            tx_buf: Vec::new(),
            tx_acked: 0,
            tx_sent: 0,
            urgent_queue: VecDeque::new(),
            normal_queue: VecDeque::new(),
            normal_queued_bytes: 0,
            last_advertised_win: 65535,
            rx_stream: VecDeque::new(),
            out_ipv4: VecDeque::new(),
            pkt_pool: Vec::new(),
            frame_pool: Vec::new(),
            rto_deadline_ns: 0,
            rto_retries: 0,
            stats: LocalTcpStats::default(),
        }
    }

    pub const fn local_port(&self) -> u16 {
        self.local_port
    }

    pub const fn state(&self) -> LocalTcpState {
        self.state
    }

    pub const fn is_connected(&self) -> bool {
        matches!(self.state, LocalTcpState::Established)
    }

    pub const fn stats(&self) -> LocalTcpStats {
        self.stats
    }

    pub fn has_rx_bytes(&self) -> bool {
        !self.rx_stream.is_empty()
    }

    pub fn rx_buffered_len(&self) -> usize {
        self.rx_stream.len()
    }

    /// Reads up to `max_bytes` from the reassembled inbound TCP stream directly into `out`
    /// without allocating once `out` has sufficient capacity.
    ///
    /// If the receive window was previously low/zero and has now reopened significantly,
    /// emits a window-update ACK so the guest does not stall waiting on a window probe.
    pub fn take_rx_bytes_into(&mut self, max_bytes: usize, out: &mut Vec<u8>) {
        out.clear();
        let n = self.rx_stream.len().min(max_bytes);
        if n > 0 {
            out.reserve(n);
            let (front, back) = self.rx_stream.as_slices();
            let take_front = n.min(front.len());
            out.extend_from_slice(&front[..take_front]);
            let rem = n - take_front;
            if rem > 0 {
                out.extend_from_slice(&back[..rem]);
            }
            self.rx_stream.drain(..n);
            if self.state == LocalTcpState::Established {
                let new_win = self.advertised_window();
                let low_threshold = if self.use_wscale {
                    ((DEFAULT_MSS * 4) >> LOCAL_WSCALE).max(1) as u16
                } else {
                    (DEFAULT_MSS * 4) as u16
                };
                if self.last_advertised_win < low_threshold
                    && new_win >= low_threshold.saturating_mul(2)
                {
                    let ack_pkt = self.build_segment(TcpSegmentSpec {
                        dst_ip: self.peer_ip,
                        dst_port: self.peer_port,
                        seq: self.snd_nxt,
                        ack: self.rcv_nxt,
                        flags: TCP_ACK,
                        payload: &[],
                        syn_options: false,
                    });
                    self.enqueue_out(ack_pkt);
                }
            }
        }
    }

    /// Reads up to `max_bytes` from the reassembled inbound TCP stream.
    /// If the receive window was previously low/zero and has now reopened significantly,
    /// emits a window-update ACK so the guest does not stall waiting on a window probe.
    pub fn take_rx_bytes(&mut self, max_bytes: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.rx_stream.len().min(max_bytes));
        self.take_rx_bytes_into(max_bytes, &mut out);
        out
    }

    pub fn pop_out_ipv4(&mut self) -> Option<Vec<u8>> {
        self.out_ipv4.pop_front()
    }

    /// Pops the next pending outbound IPv4 segment into caller-owned `out`, recycling the internal
    /// packet buffer for zero-allocation steady-state packet emission.
    pub fn pop_out_ipv4_into(&mut self, out: &mut Vec<u8>) -> bool {
        out.clear();
        let Some(pkt) = self.out_ipv4.pop_front() else {
            return false;
        };
        out.extend_from_slice(&pkt);
        self.recycle_out_ipv4(pkt);
        true
    }

    /// Returns a previously popped outbound IPv4 packet buffer to the internal pool.
    pub fn recycle_out_ipv4(&mut self, mut pkt: Vec<u8>) {
        if self.pkt_pool.len() < MAX_PENDING_SEGMENTS {
            pkt.clear();
            self.pkt_pool.push(pkt);
        }
    }

    pub fn has_out_ipv4(&self) -> bool {
        !self.out_ipv4.is_empty()
    }

    /// Resets the listener completely (e.g. on VM warm reset).
    pub fn reset(&mut self) {
        self.clear_conn_state();
        while let Some(pkt) = self.out_ipv4.pop_front() {
            self.recycle_out_ipv4(pkt);
        }
    }

    /// Returns `true` when the urgent outbound queue can accept another control/input frame.
    pub fn can_send_urgent(&self) -> bool {
        self.is_connected() && self.urgent_queue.len() < 256
    }

    fn alloc_frame_buf(&mut self, data: &[u8]) -> Vec<u8> {
        let mut buf = self.frame_pool.pop().unwrap_or_default();
        buf.clear();
        buf.extend_from_slice(data);
        buf
    }

    fn recycle_frame_buf(&mut self, mut buf: Vec<u8>) {
        if self.frame_pool.len() < 64 {
            buf.clear();
            self.frame_pool.push(buf);
        }
    }

    /// Enqueues an urgent control/input/close frame ahead of any unsent bulk data and flushes
    /// immediately into outbound TCP segments.
    pub fn send_urgent(&mut self, data: &[u8], now_ns: u64) -> bool {
        if !self.is_connected() || data.is_empty() {
            return false;
        }
        if self.urgent_queue.len() >= 256 {
            return false;
        }
        if self.urgent_queue.is_empty()
            && self.tx_sent == self.tx_buf.len()
            && append_record(
                &mut self.tx_buf,
                &mut self.tx_acked,
                &mut self.tx_sent,
                MAX_TX_BUFFER,
                data,
            )
        {
            self.flush_tx(now_ns);
            return true;
        }
        let buf = self.alloc_frame_buf(data);
        self.urgent_queue.push_back(buf);
        self.flush_tx(now_ns);
        true
    }

    /// Enqueues a normal outbound frame (committed at frame boundary after any urgent frames)
    /// and flushes available window segments.
    pub fn send_normal(&mut self, data: &[u8], now_ns: u64) -> bool {
        if !self.is_connected() || data.is_empty() {
            return false;
        }
        if self.normal_queued_bytes.saturating_add(data.len()) > MAX_TX_BUFFER {
            return false;
        }
        if self.urgent_queue.is_empty()
            && self.normal_queue.is_empty()
            && self.tx_sent == self.tx_buf.len()
            && append_record(
                &mut self.tx_buf,
                &mut self.tx_acked,
                &mut self.tx_sent,
                MAX_TX_BUFFER,
                data,
            )
        {
            self.flush_tx(now_ns);
            return true;
        }
        self.normal_queued_bytes = self.normal_queued_bytes.saturating_add(data.len());
        let buf = self.alloc_frame_buf(data);
        self.normal_queue.push_back(buf);
        self.flush_tx(now_ns);
        true
    }

    /// Immediately resets the active connection (sending TCP `RST`) and returns to `Listen`.
    /// Used when an inbound client fails preamble validation (e.g. HTTP probe) or framing limits.
    pub fn force_reset(&mut self) {
        if self.state != LocalTcpState::Listen {
            let pkt = self.build_segment(TcpSegmentSpec {
                dst_ip: self.peer_ip,
                dst_port: self.peer_port,
                seq: self.snd_nxt,
                ack: self.rcv_nxt,
                flags: TCP_RST | TCP_ACK,
                payload: &[],
                syn_options: false,
            });
            self.enqueue_out(pkt);
            self.stats.forced_resets = self.stats.forced_resets.saturating_add(1);
        }
        self.clear_conn_state();
    }

    /// Streams the numbers needed by [`Self::force_reset`] directly into `out` without allocating.
    pub fn encode_end_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(17);
        out.push(u8::from(self.state != LocalTcpState::Listen));
        out.extend_from_slice(&self.local_port.to_le_bytes());
        out.extend_from_slice(&self.peer_ip);
        out.extend_from_slice(&self.peer_port.to_le_bytes());
        out.extend_from_slice(&self.snd_nxt.to_le_bytes());
        out.extend_from_slice(&self.rcv_nxt.to_le_bytes());
    }

    /// Writes the numbers that the end of this connection needs. The data on its way does not go along: the
    /// side of CranOS ends a connection from an earlier start with [`Self::force_reset`].
    pub fn encode_end(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(17);
        self.encode_end_into(&mut out);
        out
    }

    /// Reads a connection for [`Self::force_reset`].
    pub fn decode_end(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut reader = BinReader::new(bytes);
        let is_open = reader.take_bool()?;
        let mut tcp = Self::new(reader.take_u16()?);
        (tcp.peer_ip, tcp.peer_port) = (reader.take_array()?, reader.take_u16()?);
        (tcp.snd_nxt, tcp.rcv_nxt) = (reader.take_u32()?, reader.take_u32()?);
        (tcp.snd_una, tcp.snd_iss) = (tcp.snd_nxt, tcp.snd_nxt);
        if is_open {
            tcp.state = LocalTcpState::Established;
        }
        reader.finish()?;
        Ok(tcp)
    }

    /// The time at which [`Self::poll_timers`] has work.
    pub fn next_timer_ns(&self) -> Option<u64> {
        (self.rto_deadline_ns != 0).then_some(self.rto_deadline_ns)
    }

    /// Handles retransmit timer expiry. Returns `true` if the connection timed out and closed.
    pub fn poll_timers(&mut self, now_ns: u64) -> bool {
        if self.rto_deadline_ns == 0 || now_ns < self.rto_deadline_ns {
            return false;
        }
        match self.state {
            LocalTcpState::SynReceived => {
                if self.rto_retries >= MAX_RETRIES {
                    self.clear_conn_state();
                    return true;
                }
                self.rto_retries += 1;
                self.stats.retransmits = self.stats.retransmits.saturating_add(1);
                let pkt = self.build_segment(TcpSegmentSpec {
                    dst_ip: self.peer_ip,
                    dst_port: self.peer_port,
                    seq: self.snd_una,
                    ack: self.rcv_nxt,
                    flags: TCP_SYN | TCP_ACK,
                    payload: &[],
                    syn_options: true,
                });
                self.enqueue_out(pkt);
                self.rto_deadline_ns = now_ns.saturating_add(RTO_NS << self.rto_retries.min(4));
                false
            }
            LocalTcpState::Established => {
                if self.tx_acked >= self.tx_sent {
                    self.rto_deadline_ns = 0;
                    self.rto_retries = 0;
                    return false;
                }
                if self.rto_retries >= MAX_RETRIES {
                    self.force_reset();
                    return true;
                }
                self.rto_retries += 1;
                self.stats.retransmits = self.stats.retransmits.saturating_add(1);
                let end = (self.tx_acked + self.peer_mss).min(self.tx_sent);
                let win = self.advertised_window();
                self.last_advertised_win = win;
                let mut pkt = self.pkt_pool.pop().unwrap_or_default();
                build_segment_into(
                    self.local_ip,
                    self.local_port,
                    &mut self.ip_ident,
                    self.use_wscale,
                    win,
                    TcpSegmentSpec {
                        dst_ip: self.peer_ip,
                        dst_port: self.peer_port,
                        seq: self.snd_una,
                        ack: self.rcv_nxt,
                        flags: TCP_ACK | TCP_PSH,
                        payload: &self.tx_buf[self.tx_acked..end],
                        syn_options: false,
                    },
                    &mut pkt,
                );
                self.enqueue_out(pkt);
                self.rto_deadline_ns = now_ns.saturating_add(RTO_NS << self.rto_retries.min(4));
                false
            }
            LocalTcpState::FinWait => {
                self.clear_conn_state();
                true
            }
            LocalTcpState::Listen => {
                self.rto_deadline_ns = 0;
                false
            }
        }
    }

    /// Processes one inbound IPv4 TCP packet addressed to `(10.77.0.1, local_port)`.
    pub fn handle_ipv4_tcp(&mut self, ipv4: &[u8], now_ns: u64) -> TcpEvent {
        if ipv4.len() < 40 {
            return TcpEvent::None;
        }
        let ihl = usize::from(ipv4[0] & 0x0F) * 4;
        let total_len = usize::from(u16::from_be_bytes([ipv4[2], ipv4[3]]));
        if ihl < 20 || total_len < ihl + 20 || total_len > ipv4.len() {
            return TcpEvent::None;
        }
        let src_ip = [ipv4[12], ipv4[13], ipv4[14], ipv4[15]];
        let dst_ip = [ipv4[16], ipv4[17], ipv4[18], ipv4[19]];
        if dst_ip != self.local_ip {
            return TcpEvent::None;
        }
        let tcp = &ipv4[ihl..total_len];
        let src_port = u16::from_be_bytes([tcp[0], tcp[1]]);
        let dst_port = u16::from_be_bytes([tcp[2], tcp[3]]);
        if dst_port != self.local_port {
            return TcpEvent::None;
        }
        let data_off = usize::from(tcp[12] >> 4) * 4;
        if data_off < 20 || data_off > tcp.len() {
            return TcpEvent::None;
        }
        let seq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
        let ack = u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]);
        let flags = tcp[13];
        let raw_win = u16::from_be_bytes([tcp[14], tcp[15]]);
        let opts = &tcp[20..data_off];
        let payload = &tcp[data_off..];

        // Reject concurrent SYN from a second socket while a live connection is active.
        if (flags & TCP_SYN) != 0 && (flags & TCP_ACK) == 0 {
            if matches!(
                self.state,
                LocalTcpState::SynReceived | LocalTcpState::Established
            ) && (src_ip != self.peer_ip || src_port != self.peer_port)
            {
                self.stats.concurrent_syn_resets =
                    self.stats.concurrent_syn_resets.saturating_add(1);
                let rst = self.build_segment(TcpSegmentSpec {
                    dst_ip: src_ip,
                    dst_port: src_port,
                    seq: 0,
                    ack: seq.wrapping_add(1),
                    flags: TCP_RST | TCP_ACK,
                    payload: &[],
                    syn_options: false,
                });
                self.enqueue_out(rst);
                return TcpEvent::None;
            }
            self.clear_conn_state();
            let (mss, wscale_opt) = parse_tcp_options(opts);
            self.peer_ip = src_ip;
            self.peer_port = src_port;
            self.peer_mss = mss.clamp(536, DEFAULT_MSS);
            self.use_wscale = wscale_opt.is_some();
            self.peer_wscale = wscale_opt.unwrap_or(0).min(14);
            self.peer_window = u32::from(raw_win).max(DEFAULT_MSS as u32);
            self.snd_iss = self.snd_iss.wrapping_add(0x0010_0007);
            self.snd_una = self.snd_iss;
            self.snd_nxt = self.snd_iss.wrapping_add(1);
            self.rcv_nxt = seq.wrapping_add(1);
            self.state = LocalTcpState::SynReceived;
            self.rto_retries = 0;
            self.rto_deadline_ns = now_ns.saturating_add(RTO_NS);
            let syn_ack = self.build_segment(TcpSegmentSpec {
                dst_ip: src_ip,
                dst_port: src_port,
                seq: self.snd_iss,
                ack: self.rcv_nxt,
                flags: TCP_SYN | TCP_ACK,
                payload: &[],
                syn_options: true,
            });
            self.enqueue_out(syn_ack);
            return TcpEvent::None;
        }

        if self.state == LocalTcpState::Listen
            || src_ip != self.peer_ip
            || src_port != self.peer_port
        {
            if (flags & TCP_RST) == 0 {
                let rst_seq = if (flags & TCP_ACK) != 0 { ack } else { 0 };
                let rst_ack = seq.wrapping_add(payload.len() as u32);
                let rst = self.build_segment(TcpSegmentSpec {
                    dst_ip: src_ip,
                    dst_port: src_port,
                    seq: rst_seq,
                    ack: rst_ack,
                    flags: TCP_RST | TCP_ACK,
                    payload: &[],
                    syn_options: false,
                });
                self.enqueue_out(rst);
            }
            return TcpEvent::None;
        }

        if (flags & TCP_RST) != 0 {
            let was_connected = self.state == LocalTcpState::Established;
            self.clear_conn_state();
            return if was_connected {
                TcpEvent::Disconnected
            } else {
                TcpEvent::None
            };
        }

        // Update peer send window.
        let scaled_win = u32::from(raw_win)
            .checked_shl(u32::from(self.peer_wscale))
            .unwrap_or(u32::MAX);
        self.peer_window = scaled_win;

        let mut ev = TcpEvent::None;

        if self.state == LocalTcpState::SynReceived {
            if (flags & TCP_ACK) != 0 && ack == self.snd_nxt {
                self.snd_una = ack;
                self.state = LocalTcpState::Established;
                self.rto_deadline_ns = 0;
                self.rto_retries = 0;
                self.stats.connections_accepted = self.stats.connections_accepted.saturating_add(1);
                ev = TcpEvent::Connected;
            } else {
                return TcpEvent::None;
            }
        }

        if self.state == LocalTcpState::FinWait {
            if (flags & TCP_ACK) != 0 && ack == self.snd_nxt {
                self.clear_conn_state();
            }
            return TcpEvent::None;
        }

        // Process ACK advancing `snd_una`.
        if (flags & TCP_ACK) != 0 {
            let unacked = self.snd_nxt.wrapping_sub(self.snd_una);
            let newly_acked = ack.wrapping_sub(self.snd_una);
            if newly_acked > 0 && newly_acked <= unacked {
                let advance =
                    (newly_acked as usize).min(self.tx_sent.saturating_sub(self.tx_acked));
                self.tx_acked += advance;
                self.snd_una = ack;
                self.rto_retries = 0;
                if self.tx_acked == self.tx_sent {
                    self.rto_deadline_ns = 0;
                    if self.tx_acked >= 64 * 1024 || self.tx_acked == self.tx_buf.len() {
                        self.tx_buf.drain(..self.tx_acked);
                        self.tx_sent -= self.tx_acked;
                        self.tx_acked = 0;
                    }
                } else {
                    self.rto_deadline_ns = now_ns.saturating_add(RTO_NS);
                }
            }
        }

        // Deliver in-order payload bytes (handling partial overlap cleanly).
        let mut need_ack = false;
        if !payload.is_empty() {
            let diff = self.rcv_nxt.wrapping_sub(seq) as i32;
            if diff >= 0 && (diff as usize) < payload.len() {
                let fresh = &payload[diff as usize..];
                let room = MAX_RX_BUFFER.saturating_sub(self.rx_stream.len());
                let take = fresh.len().min(room);
                if take > 0 {
                    self.rx_stream.extend(&fresh[..take]);
                    self.rcv_nxt = self.rcv_nxt.wrapping_add(take as u32);
                    self.stats.rx_bytes = self.stats.rx_bytes.saturating_add(take as u64);
                    if ev == TcpEvent::None {
                        ev = TcpEvent::DataAvailable;
                    }
                }
                need_ack = true;
            } else {
                // Out-of-order or duplicate segment: emit immediate dup-ACK with our `rcv_nxt`.
                need_ack = true;
            }
        }

        if (flags & TCP_FIN) != 0 && seq.wrapping_add(payload.len() as u32) == self.rcv_nxt {
            self.rcv_nxt = self.rcv_nxt.wrapping_add(1);
            let fin_ack = self.build_segment(TcpSegmentSpec {
                dst_ip: self.peer_ip,
                dst_port: self.peer_port,
                seq: self.snd_nxt,
                ack: self.rcv_nxt,
                flags: TCP_FIN | TCP_ACK,
                payload: &[],
                syn_options: false,
            });
            self.snd_nxt = self.snd_nxt.wrapping_add(1);
            self.enqueue_out(fin_ack);
            self.state = LocalTcpState::FinWait;
            self.clear_tx_and_rx_buffers();
            self.rto_deadline_ns = now_ns.saturating_add(RTO_NS);
            self.rto_retries = 0;
            return TcpEvent::Disconnected;
        }

        // Flush any queued outbound data (combining ACK piggyback when possible).
        let before_out = self.out_ipv4.len();
        self.flush_tx(now_ns);
        if need_ack && self.out_ipv4.len() == before_out {
            let ack_pkt = self.build_segment(TcpSegmentSpec {
                dst_ip: self.peer_ip,
                dst_port: self.peer_port,
                seq: self.snd_nxt,
                ack: self.rcv_nxt,
                flags: TCP_ACK,
                payload: &[],
                syn_options: false,
            });
            self.enqueue_out(ack_pkt);
        }
        ev
    }

    fn flush_tx(&mut self, now_ns: u64) {
        if self.state != LocalTcpState::Established {
            return;
        }
        loop {
            // Only commit the next queued frame once all bytes of previously committed frames
            // have been sent — guaranteeing urgent frames preempt normal frames at exact frame
            // boundaries without ever interleaving mid-frame!
            if self.tx_sent == self.tx_buf.len() {
                if let Some(urg) = self.urgent_queue.front() {
                    if append_record(
                        &mut self.tx_buf,
                        &mut self.tx_acked,
                        &mut self.tx_sent,
                        MAX_TX_BUFFER,
                        urg,
                    ) {
                        if let Some(popped) = self.urgent_queue.pop_front() {
                            self.recycle_frame_buf(popped);
                        }
                    } else {
                        break;
                    }
                } else if let Some(norm) = self.normal_queue.front() {
                    if append_record(
                        &mut self.tx_buf,
                        &mut self.tx_acked,
                        &mut self.tx_sent,
                        MAX_TX_BUFFER,
                        norm,
                    ) {
                        if let Some(popped) = self.normal_queue.pop_front() {
                            self.normal_queued_bytes =
                                self.normal_queued_bytes.saturating_sub(popped.len());
                            self.recycle_frame_buf(popped);
                        }
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            if self.out_ipv4.len() >= MAX_PENDING_SEGMENTS {
                break;
            }
            let in_flight = self.snd_nxt.wrapping_sub(self.snd_una);
            let avail_win = self.peer_window.saturating_sub(in_flight) as usize;
            if avail_win == 0 {
                break;
            }
            let rem = self.tx_buf.len() - self.tx_sent;
            let seg_len = rem.min(self.peer_mss).min(avail_win);
            if seg_len == 0 {
                break;
            }
            let seq = self.snd_nxt;
            let start = self.tx_sent;
            let end = start + seg_len;
            self.tx_sent = end;
            self.snd_nxt = self.snd_nxt.wrapping_add(seg_len as u32);
            self.stats.tx_bytes = self.stats.tx_bytes.saturating_add(seg_len as u64);
            let is_last = end == self.tx_buf.len()
                && self.urgent_queue.is_empty()
                && self.normal_queue.is_empty();
            let flags = TCP_ACK | if is_last { TCP_PSH } else { 0 };
            let win = self.advertised_window();
            self.last_advertised_win = win;
            let mut pkt = self.pkt_pool.pop().unwrap_or_default();
            build_segment_into(
                self.local_ip,
                self.local_port,
                &mut self.ip_ident,
                self.use_wscale,
                win,
                TcpSegmentSpec {
                    dst_ip: self.peer_ip,
                    dst_port: self.peer_port,
                    seq,
                    ack: self.rcv_nxt,
                    flags,
                    payload: &self.tx_buf[start..end],
                    syn_options: false,
                },
                &mut pkt,
            );
            self.enqueue_out(pkt);
            if self.rto_deadline_ns == 0 {
                self.rto_deadline_ns = now_ns.saturating_add(RTO_NS);
            }
        }
    }

    fn clear_tx_and_rx_buffers(&mut self) {
        self.tx_buf.clear();
        self.tx_acked = 0;
        self.tx_sent = 0;
        while let Some(buf) = self.urgent_queue.pop_front() {
            self.recycle_frame_buf(buf);
        }
        while let Some(buf) = self.normal_queue.pop_front() {
            self.recycle_frame_buf(buf);
        }
        self.normal_queued_bytes = 0;
        self.rx_stream.clear();
    }

    fn clear_conn_state(&mut self) {
        self.state = LocalTcpState::Listen;
        self.peer_ip = [0; 4];
        self.peer_port = 0;
        self.clear_tx_and_rx_buffers();
        self.last_advertised_win = 65535;
        self.rto_deadline_ns = 0;
        self.rto_retries = 0;
    }

    fn enqueue_out(&mut self, pkt: Vec<u8>) {
        if self.out_ipv4.len() >= MAX_PENDING_SEGMENTS
            && let Some(dropped) = self.out_ipv4.pop_front()
        {
            self.recycle_out_ipv4(dropped);
        }
        self.out_ipv4.push_back(pkt);
    }

    fn advertised_window(&self) -> u16 {
        let free = MAX_RX_BUFFER.saturating_sub(self.rx_stream.len());
        if self.use_wscale {
            (free >> LOCAL_WSCALE).min(u16::MAX as usize) as u16
        } else {
            free.min(u16::MAX as usize) as u16
        }
    }

    fn build_segment(&mut self, spec: TcpSegmentSpec<'_>) -> Vec<u8> {
        let win = if spec.syn_options {
            65535u16
        } else {
            self.advertised_window()
        };
        self.last_advertised_win = win;
        let mut pkt = self.pkt_pool.pop().unwrap_or_default();
        build_segment_into(
            self.local_ip,
            self.local_port,
            &mut self.ip_ident,
            self.use_wscale,
            win,
            spec,
            &mut pkt,
        );
        pkt
    }
}

#[derive(Clone, Copy)]
struct TcpSegmentSpec<'a> {
    dst_ip: [u8; 4],
    dst_port: u16,
    seq: u32,
    ack: u32,
    flags: u8,
    payload: &'a [u8],
    syn_options: bool,
}

fn build_segment_into(
    local_ip: [u8; 4],
    local_port: u16,
    ip_ident: &mut u16,
    use_wscale: bool,
    win: u16,
    spec: TcpSegmentSpec<'_>,
    pkt: &mut Vec<u8>,
) {
    let TcpSegmentSpec {
        dst_ip,
        dst_port,
        seq,
        ack,
        flags,
        payload,
        syn_options,
    } = spec;
    let opts_len = if syn_options {
        if use_wscale { 8 } else { 4 }
    } else {
        0
    };
    let tcp_hdr_len = 20 + opts_len;
    let total_len = 20 + tcp_hdr_len + payload.len();
    pkt.clear();
    pkt.resize(total_len, 0);

    // IPv4 header
    pkt[0] = 0x45;
    pkt[2..4].copy_from_slice(&(total_len as u16).to_be_bytes());
    let id = *ip_ident;
    *ip_ident = ip_ident.wrapping_add(1).max(1);
    pkt[4..6].copy_from_slice(&id.to_be_bytes());
    pkt[6] = 0x40; // Don't Fragment
    pkt[8] = 64; // TTL
    pkt[9] = IP_PROTO_TCP;
    pkt[12..16].copy_from_slice(&local_ip);
    pkt[16..20].copy_from_slice(&dst_ip);
    let ip_csum = ipv4_checksum(&pkt[..20]);
    pkt[10..12].copy_from_slice(&ip_csum.to_be_bytes());

    // TCP header
    let tcp = &mut pkt[20..];
    tcp[0..2].copy_from_slice(&local_port.to_be_bytes());
    tcp[2..4].copy_from_slice(&dst_port.to_be_bytes());
    tcp[4..8].copy_from_slice(&seq.to_be_bytes());
    tcp[8..12].copy_from_slice(&ack.to_be_bytes());
    tcp[12] = ((tcp_hdr_len / 4) as u8) << 4;
    tcp[13] = flags;
    tcp[14..16].copy_from_slice(&win.to_be_bytes());
    if syn_options {
        // Option 2: MSS = 1460
        tcp[20] = 2;
        tcp[21] = 4;
        tcp[22..24].copy_from_slice(&(DEFAULT_MSS as u16).to_be_bytes());
        if use_wscale {
            // NOP + Window Scale (kind=3, len=3, shift=LOCAL_WSCALE)
            tcp[24] = 1;
            tcp[25] = 3;
            tcp[26] = 3;
            tcp[27] = LOCAL_WSCALE;
        }
    }
    tcp[tcp_hdr_len..].copy_from_slice(payload);
    let tcp_csum = ipv4_transport_checksum(local_ip, dst_ip, IP_PROTO_TCP, tcp);
    tcp[16..18].copy_from_slice(&tcp_csum.to_be_bytes());
}

fn parse_tcp_options(opts: &[u8]) -> (usize, Option<u8>) {
    let mut mss = DEFAULT_MSS;
    let mut wscale = None;
    let mut i = 0usize;
    while i < opts.len() {
        let kind = opts[i];
        if kind == 0 {
            break;
        }
        if kind == 1 {
            i += 1;
            continue;
        }
        if i + 1 >= opts.len() {
            break;
        }
        let len = usize::from(opts[i + 1]);
        if len < 2 || i + len > opts.len() {
            break;
        }
        if kind == 2 && len == 4 {
            mss = usize::from(u16::from_be_bytes([opts[i + 2], opts[i + 3]]));
        } else if kind == 3 && len == 3 {
            wscale = Some(opts[i + 2]);
        }
        i += len;
    }
    (mss, wscale)
}
