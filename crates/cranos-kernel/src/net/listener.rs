//! Receive path shared by the HTTP and VNC listeners. The host tests replace
//! the NIC and dispatch callbacks while running this state machine unchanged.

use super::{
    API_PORT, CRANVR_PORT, LAST_REMOTE_ACTIVITY_NS, NetStack, TCP_ACK, TCP_FIN, TCP_MSS, TCP_RST,
    TCP_SYN, VNC_PORT, cpu,
};
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::net_iface::IfaceId;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TcpTuple {
    pub(super) iface: IfaceId,
    pub(super) local_ip: [u8; 4],
    pub(super) local_port: u16,
    pub(super) peer_mac: [u8; 6],
    pub(super) peer_ip: [u8; 4],
    pub(super) peer_port: u16,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ConnKind {
    Http,
    Vnc,
    CranVr,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ApiConnState {
    Free,
    SynRecvd,
    Established,
    WaitingLlm,
    Streaming,
    FinWait,
}

/// The receiver has reported the same missing byte since the last advancing ACK.
///
/// Tracks `recover_seq` (RFC 6582 NewReno) so multiple drops in a large burst recover immediately
/// on each partial ACK without waiting for three more duplicate ACKs or the 150 ms RTO.
#[derive(Clone, Copy)]
pub(super) enum Recovery {
    Counting(u8),
    Pending { recover_seq: u32 },
    Sent { recover_seq: u32 },
}

pub(super) struct ApiConn {
    pub(super) generation: u64,
    pub(super) build: Option<crate::tools::BuildReceipt>,
    pub(super) kind: ConnKind,
    pub(super) state: ApiConnState,
    pub(super) tuple: TcpTuple,
    pub(super) our_una: u32,
    pub(super) tx_acked: usize,
    pub(super) tx_sent: usize,
    pub(super) recovery: Recovery,
    pub(super) peer_seq: u32,
    pub(super) peer_wnd: u32,
    peer_wscale: Option<u8>,
    pub(super) peer_mss: usize,
    pub(super) rx_buf: Vec<u8>,
    pub(super) tx_buf: Vec<u8>,
    pub(super) keep_alive: bool,
    pub(super) peer_fin_recvd: bool,
    pub(super) close_after_tx: bool,
    /// The number of the newest change of a file before this request.
    pub(super) changes_before: u64,
    /// The answer leaves after this change is on the disk.
    pub(super) waits_for_change: Option<u64>,
    /// The body of the answer for a disk that did not take the change. `None`: the request failed.
    pub(super) without_disk: Option<String>,
    pub(super) last_ns: u64,
    pub(super) last_tx_ns: u64,
    pub(super) vnc: Option<crate::kvm::VncSession>,
    pub(super) vr_conn_id: u32,
}

impl ApiConn {
    pub(super) fn new() -> Self {
        Self {
            generation: 1,
            build: None,
            kind: ConnKind::Http,
            state: ApiConnState::Free,
            tuple: TcpTuple {
                local_port: API_PORT,
                ..TcpTuple::default()
            },
            our_una: 0x4352_0001,
            tx_acked: 0,
            tx_sent: 0,
            recovery: Recovery::Counting(0),
            peer_seq: 0,
            peer_wnd: 65535,
            peer_wscale: None,
            peer_mss: TCP_MSS,
            rx_buf: Vec::new(),
            tx_buf: Vec::new(),
            keep_alive: false,
            peer_fin_recvd: false,
            close_after_tx: false,
            changes_before: 0,
            waits_for_change: None,
            without_disk: None,
            last_ns: 0,
            last_tx_ns: 0,
            vnc: None,
            vr_conn_id: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1).max(1);
        self.build = None;
        self.state = ApiConnState::Free;
        self.tuple = TcpTuple::default();
        self.rx_buf.clear();
        self.tx_buf.clear();
        self.tx_acked = 0;
        self.tx_sent = 0;
        self.recovery = Recovery::Counting(0);
        self.keep_alive = false;
        self.peer_fin_recvd = false;
        self.close_after_tx = false;
        self.waits_for_change = None;
        self.without_disk = None;
        self.vnc = None;
        self.vr_conn_id = 0;
    }

    /// Returns the exact byte length of the first complete HTTP request in `rx_buf`, if present.
    pub(super) fn complete_http_request_len(&self) -> Option<usize> {
        let end = self.rx_buf.windows(4).position(|w| w == b"\r\n\r\n")?;
        let headers = core::str::from_utf8(&self.rx_buf[..end]).unwrap_or("");
        let mut len = 0usize;
        for line in headers.lines().skip(1) {
            if let Some((key, value)) = line.split_once(':')
                && key.trim().eq_ignore_ascii_case("content-length")
            {
                len = value.trim().parse::<usize>().unwrap_or(0);
            }
        }
        let total = end.checked_add(4)?.checked_add(len)?;
        (self.rx_buf.len() >= total).then_some(total)
    }

    #[inline]
    pub(super) fn is_idle_keep_alive_http(&self) -> bool {
        self.kind == ConnKind::Http
            && self.state == ApiConnState::Established
            && !self.close_after_tx
            && !self.peer_fin_recvd
            && self.rx_buf.is_empty()
            && self.tx_buf.is_empty()
            && self.waits_for_change.is_none()
    }

    /// Priority key `(tier, last_ns)` for reclaiming a slot when the connection table is full.
    ///
    /// Lower tiers are reclaimed first so silent/half-open clients can never hold all places:
    /// - `0`: half-open `SynRecvd` (client sent `SYN` and never finished the handshake)
    /// - `1`: `FinWait` (server already sent `FIN` and is only waiting for the peer's final `ACK`)
    /// - `2`: silent `Established` HTTP slot that has never sent a request (`!keep_alive`)
    /// - `3`: idle `Established` HTTP keep-alive slot between requests (`keep_alive`)
    ///
    /// Active requests, waiting/streaming replies, VNC and CranVR sessions return `None`.
    #[inline]
    pub(super) fn eviction_priority(&self) -> Option<(u8, u64)> {
        match self.state {
            ApiConnState::SynRecvd => Some((0, self.last_ns)),
            ApiConnState::FinWait => Some((1, self.last_ns)),
            ApiConnState::Established if self.is_idle_keep_alive_http() => {
                let tier = if self.keep_alive { 3 } else { 2 };
                Some((tier, self.last_ns))
            }
            _ => None,
        }
    }

    #[inline]
    pub(super) fn our_nxt(&self) -> u32 {
        self.our_una
            .wrapping_add((self.tx_sent - self.tx_acked) as u32)
    }

    #[inline]
    pub(super) fn has_unsent_or_inflight(&self) -> bool {
        self.state != ApiConnState::Free && self.tx_acked < self.tx_buf.len()
    }
}

/// Determines whether an HTTP request header block requests a persistent connection (RFC 9112 §9.3).
///
/// HTTP/1.1 defaults to keep-alive unless `Connection` contains `close`; HTTP/1.0 defaults to close
/// unless `Connection` contains `keep-alive`. Any `Transfer-Encoding` forces close.
pub(super) fn http_request_wants_keep_alive(headers: &str) -> bool {
    let first_line = headers.lines().next().unwrap_or("");
    let version = first_line.split_whitespace().nth(2).unwrap_or("");
    let is_http11 = version.eq_ignore_ascii_case("HTTP/1.1");
    let is_http10 = version.eq_ignore_ascii_case("HTTP/1.0");
    if !is_http11 && !is_http10 {
        return false;
    }
    let mut saw_close = false;
    let mut saw_keep_alive = false;
    for line in headers.lines().skip(1) {
        if let Some((key, value)) = line.split_once(':') {
            let k = key.trim();
            if k.eq_ignore_ascii_case("transfer-encoding") {
                return false;
            }
            if k.eq_ignore_ascii_case("connection") {
                for tok in value.split(',') {
                    let t = tok.trim();
                    if t.eq_ignore_ascii_case("close") {
                        saw_close = true;
                    } else if t.eq_ignore_ascii_case("keep-alive") {
                        saw_keep_alive = true;
                    }
                }
            }
        }
    }
    if saw_close {
        false
    } else if is_http11 {
        true
    } else {
        saw_keep_alive
    }
}

#[derive(Default)]
pub(super) struct ReceiveStats {
    pub(super) syn_retries: u64,
    pub(super) late_syns: u64,
    pub(super) overlaps: u64,
    pub(super) gaps: u64,
    pub(super) full: u64,
}

impl NetStack {
    fn reply_syn(&mut self, idx: usize) {
        let c = &self.api_conns[idx];
        // The original SYN determines whether both endpoints use window scaling.
        let opts: &[u8] = if c.peer_wscale.is_some() {
            &[2, 4, 0x05, 0xb4, 3, 3, 2, 1]
        } else {
            &[2, 4, 0x05, 0xb4]
        };
        self.send_tcp_opts_on(
            c.tuple,
            c.our_una.wrapping_sub(1),
            c.peer_seq,
            TCP_SYN | TCP_ACK,
            opts,
            &[],
        );
    }

    fn ack_received(&mut self, idx: usize) {
        let c = &self.api_conns[idx];
        self.send_tcp_on(c.tuple, c.our_nxt(), c.peer_seq, TCP_ACK, &[]);
    }

    pub(super) fn dispatch_received(&mut self, idx: usize) {
        let c = &mut self.api_conns[idx];
        match c.kind {
            ConnKind::Http => {
                if c.state == ApiConnState::Established
                    && !c.close_after_tx
                    && c.waits_for_change.is_none()
                    && c.tx_buf.is_empty()
                    && c.complete_http_request_len().is_some()
                {
                    self.handle_api_http_request(idx);
                }
            }
            ConnKind::Vnc => {
                if !c
                    .vnc
                    .as_mut()
                    .is_some_and(|v| v.on_rx(&mut c.rx_buf, &mut c.tx_buf))
                {
                    c.close_after_tx = true;
                }
                self.pump_tx(idx);
            }
            ConnKind::CranVr => {
                self.on_vr_rx(idx);
            }
        }
    }

    pub(super) fn handle_api_tcp(
        &mut self,
        iface: IfaceId,
        local_ip: [u8; 4],
        src_mac: [u8; 6],
        src_ip: [u8; 4],
        tcp: &[u8],
    ) {
        if tcp.len() < 20 {
            return;
        }
        let src_port = u16::from_be_bytes([tcp[0], tcp[1]]);
        let dst_port = u16::from_be_bytes([tcp[2], tcp[3]]);
        if !self.listeners_enabled() {
            return;
        }
        if dst_port != API_PORT
            && dst_port != CRANVR_PORT
            && (dst_port == 0 || dst_port != self.vnc_port())
        {
            return;
        }
        let seq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
        let ack_num = u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]);
        let data_off = ((tcp[12] >> 4) as usize) * 4;
        if data_off < 20 || data_off > tcp.len() {
            return;
        }
        let flags = tcp[13];
        let peer_wnd = u16::from_be_bytes([tcp[14], tcp[15]]) as u32;
        let payload = &tcp[data_off..];
        let now = cpu::now_nanos();
        LAST_REMOTE_ACTIVITY_NS.store(now, Ordering::Release);
        let tuple = TcpTuple {
            iface,
            local_ip,
            local_port: dst_port,
            peer_mac: src_mac,
            peer_ip: src_ip,
            peer_port: src_port,
        };

        let mut slot = None;
        for (i, c) in self.api_conns.iter().enumerate() {
            if c.state != ApiConnState::Free
                && c.tuple.iface == iface
                && c.tuple.local_ip == local_ip
                && c.tuple.local_port == dst_port
                && c.tuple.peer_ip == src_ip
                && c.tuple.peer_port == src_port
            {
                slot = Some(i);
                break;
            }
        }

        if (flags & TCP_SYN) != 0 && (flags & TCP_ACK) == 0 {
            let idx = match slot {
                Some(i) => {
                    let c = &mut self.api_conns[i];
                    match c.state {
                        ApiConnState::SynRecvd if c.peer_seq == seq.wrapping_add(1) => {
                            // A delayed first reply may still reach the peer. Both
                            // replies must accept the same ACK, including a data ACK.
                            self.receive.syn_retries += 1;
                            c.last_ns = now;
                            self.reply_syn(i);
                            return;
                        }
                        ApiConnState::Established
                        | ApiConnState::WaitingLlm
                        | ApiConnState::Streaming => {
                            // A late SYN must never replace live request or VNC state.
                            self.receive.late_syns += 1;
                            self.ack_received(i);
                            return;
                        }
                        _ => i,
                    }
                }
                None => match self
                    .api_conns
                    .iter()
                    .position(|c| c.state == ApiConnState::Free)
                {
                    Some(i) => i,
                    None => {
                        // Reclaim the lowest-value half-open or idle HTTP slot so silent clients
                        // or persistent pools can never starve new incoming connections.
                        let victim = self
                            .api_conns
                            .iter()
                            .enumerate()
                            .filter_map(|(i, c)| c.eviction_priority().map(|prio| (i, prio)))
                            .min_by_key(|&(_, prio)| prio)
                            .map(|(i, _)| i);
                        let Some(i) = victim else {
                            self.receive.full += 1;
                            return;
                        };
                        if self.api_conns[i].state == ApiConnState::Established {
                            let old = &self.api_conns[i];
                            let (old_tuple, old_seq, old_ack) =
                                (old.tuple, old.our_una, old.peer_seq);
                            self.send_tcp_on(old_tuple, old_seq, old_ack, TCP_ACK | TCP_FIN, &[]);
                        }
                        self.api_conns[i].reset();
                        i
                    }
                },
            };
            // Parse TCP SYN options (MSS kind=2, RFC 7323 Window Scale kind=3)
            let mut peer_mss = TCP_MSS;
            let mut peer_wscale = None;
            if data_off > 20 {
                let opts = &tcp[20..data_off];
                let mut o = 0usize;
                while o < opts.len() {
                    match opts[o] {
                        0 => break,
                        1 => o += 1,
                        kind => {
                            if o + 1 >= opts.len() {
                                break;
                            }
                            let olen = opts[o + 1] as usize;
                            if olen < 2 || o + olen > opts.len() {
                                break;
                            }
                            if kind == 2 && olen == 4 {
                                let m = u16::from_be_bytes([opts[o + 2], opts[o + 3]]) as usize;
                                peer_mss = m.clamp(536, TCP_MSS);
                            } else if kind == 3 && olen == 3 {
                                peer_wscale = Some(opts[o + 2].min(14));
                            }
                            o += olen;
                        }
                    }
                }
            }
            let isn = 0x5100_0000u32.wrapping_add((now as u32) & 0x00FF_FFFF);
            let peer_seq = seq.wrapping_add(1);
            let kind = if dst_port == VNC_PORT {
                ConnKind::Vnc
            } else if dst_port == CRANVR_PORT {
                ConnKind::CranVr
            } else {
                ConnKind::Http
            };
            let next_generation = self.api_conns[idx].generation.wrapping_add(1).max(1);
            self.api_conns[idx] = ApiConn {
                generation: next_generation,
                build: None,
                kind,
                state: ApiConnState::SynRecvd,
                tuple,
                our_una: isn.wrapping_add(1),
                tx_acked: 0,
                tx_sent: 0,
                recovery: Recovery::Counting(0),
                peer_seq,
                peer_wnd: peer_wnd.max(1460),
                peer_wscale,
                peer_mss,
                rx_buf: Vec::new(),
                tx_buf: Vec::new(),
                keep_alive: false,
                peer_fin_recvd: false,
                close_after_tx: false,
                changes_before: 0,
                waits_for_change: None,
                without_disk: None,
                last_ns: now,
                last_tx_ns: now,
                vnc: if kind == ConnKind::Vnc {
                    Some(crate::kvm::VncSession::new())
                } else {
                    None
                },
                vr_conn_id: 0,
            };
            self.reply_syn(idx);
            return;
        }

        let Some(idx) = slot else {
            // The ACK of our FIN frees the slot, and the FIN of the peer can come in a later
            // segment. Without an answer the peer stays in LAST_ACK and repeats its FIN.
            if flags & (TCP_SYN | TCP_FIN | TCP_ACK | TCP_RST) == TCP_FIN | TCP_ACK {
                let end = seq.wrapping_add(payload.len() as u32).wrapping_add(1);
                self.send_tcp_on(tuple, ack_num, end, TCP_ACK, &[]);
            } else if (flags & TCP_ACK) != 0
                && (flags & (TCP_SYN | TCP_RST)) == 0
                && !payload.is_empty()
            {
                // RFC 9293 §3.5.2: a peer sending new data on a stale keep-alive socket (after
                // idle expiry or link bounce) needs an immediate RST so it reconnects in <1 ms
                // instead of stalling until client timeout.
                self.send_tcp_on(tuple, ack_num, 0, TCP_RST, &[]);
            }
            return;
        };
        if (flags & TCP_RST) != 0 {
            self.on_vr_close(idx);
            self.api_conns[idx].reset();
            return;
        }
        self.api_conns[idx].last_ns = now;
        let previous_window = self.api_conns[idx].peer_wnd;
        let shift = self.api_conns[idx].peer_wscale.unwrap_or(0);
        self.api_conns[idx].peer_wnd = peer_wnd.saturating_mul(1u32 << shift);

        if self.api_conns[idx].state == ApiConnState::SynRecvd && (flags & TCP_ACK) != 0 {
            if ack_num == self.api_conns[idx].our_una {
                self.api_conns[idx].state = ApiConnState::Established;
                match self.api_conns[idx].kind {
                    ConnKind::Vnc => {
                        let c = &mut self.api_conns[idx];
                        if let Some(mut vnc) = c.vnc.take() {
                            vnc.on_accept(&mut c.tx_buf);
                            c.vnc = Some(vnc);
                        }
                        self.pump_tx(idx);
                    }
                    ConnKind::CranVr => {
                        self.on_vr_accept(idx);
                    }
                    ConnKind::Http => {}
                }
            }
        } else if (flags & TCP_ACK) != 0 {
            let c = &mut self.api_conns[idx];
            let delta = ack_num.wrapping_sub(c.our_una) as usize;
            if c.state == ApiConnState::FinWait {
                if ack_num == c.our_una || (flags & TCP_FIN) != 0 {
                    if (flags & TCP_FIN) != 0 {
                        let fin_ack = seq.wrapping_add(payload.len() as u32).wrapping_add(1);
                        let our_seq = c.our_una;
                        let reply_tuple = c.tuple;
                        self.send_tcp_on(reply_tuple, our_seq, fin_ack, TCP_ACK, &[]);
                    }
                    self.on_vr_close(idx);
                    self.api_conns[idx].reset();
                    return;
                }
            } else {
                let in_flight = c.tx_sent.saturating_sub(c.tx_acked);
                let mut dispatch_pipelined = false;
                if delta > 0 && delta <= in_flight {
                    c.tx_acked += delta;
                    c.our_una = ack_num;
                    c.last_tx_ns = now;
                    // RFC 6582 NewReno: a partial ACK within an active recovery window immediately
                    // schedules the next missing segment instead of waiting for 3 more dupacks/RTO.
                    c.recovery = match c.recovery {
                        Recovery::Pending { recover_seq } | Recovery::Sent { recover_seq }
                            if (ack_num.wrapping_sub(recover_seq) as i32) < 0
                                && c.tx_acked < c.tx_sent =>
                        {
                            Recovery::Pending { recover_seq }
                        }
                        _ => Recovery::Counting(0),
                    };
                    // O(1) compaction: clear immediately when drained, or amortize once >256 KiB acked
                    if c.tx_acked == c.tx_buf.len() {
                        c.tx_buf.clear();
                        c.tx_acked = 0;
                        c.tx_sent = 0;
                        dispatch_pipelined = c.kind == ConnKind::Http
                            && c.state == ApiConnState::Established
                            && !c.close_after_tx
                            && c.waits_for_change.is_none()
                            && !c.rx_buf.is_empty();
                    } else if c.tx_acked >= 262_144 && c.tx_acked * 2 >= c.tx_buf.len() {
                        c.tx_buf.drain(..c.tx_acked);
                        c.tx_sent -= c.tx_acked;
                        c.tx_acked = 0;
                    }
                } else if delta == 0
                    && in_flight > 0
                    && payload.is_empty()
                    && flags & (TCP_SYN | TCP_FIN) == 0
                    && c.peer_wnd != 0
                    && c.peer_wnd == previous_window
                    && seq == c.peer_seq
                    && let Recovery::Counting(count) = c.recovery
                {
                    // RFC 5681 sections 2 and 3.2. Window updates do not report loss.
                    let recover_seq = c.our_nxt();
                    c.recovery = if count == 2 {
                        Recovery::Pending { recover_seq }
                    } else {
                        Recovery::Counting(count + 1)
                    };
                }
                if dispatch_pipelined {
                    self.dispatch_received(idx);
                }
            }
        }

        if self.api_conns[idx].state == ApiConnState::Established && !payload.is_empty() {
            let c = &mut self.api_conns[idx];
            // A retransmission may start in an earlier segment. Only the suffix
            // at RCV.NXT is new. A gap wraps to a large offset, even at rollover.
            let skip = c.peer_seq.wrapping_sub(seq);
            let fresh = payload.get(skip as usize..).unwrap_or_default();
            if skip > 0 && !fresh.is_empty() {
                self.receive.overlaps += 1;
            } else if (skip as i32) < 0 {
                self.receive.gaps += 1;
            }
            let max_rx = match c.kind {
                ConnKind::Vnc => 131_072,
                ConnKind::CranVr => 2 * 1024 * 1024,
                ConnKind::Http => 1024 * 1024,
            };
            if c.rx_buf.len() + fresh.len() > max_rx {
                // No more room for this message. Do not acknowledge discarded bytes.
                let our_seq = c.our_nxt();
                let peer_seq = c.peer_seq;
                let reply_tuple = c.tuple;
                self.on_vr_close(idx);
                self.api_conns[idx].reset();
                self.send_tcp_on(reply_tuple, our_seq, peer_seq, TCP_RST | TCP_ACK, &[]);
                return;
            }
            c.rx_buf.extend_from_slice(fresh);
            c.peer_seq = c.peer_seq.wrapping_add(fresh.len() as u32);
            let dispatch = !fresh.is_empty() && !c.close_after_tx;
            self.ack_received(idx);
            if dispatch {
                self.dispatch_received(idx);
            }
        }
        if (flags & TCP_FIN) != 0 && self.api_conns[idx].state != ApiConnState::Free {
            let end = seq.wrapping_add(payload.len() as u32);
            if end != self.api_conns[idx].peer_seq {
                // FIN occupies sequence space after its payload. A hole must
                // be filled before closing the receive side.
                self.ack_received(idx);
                return;
            }
            let fin_peer_seq = end.wrapping_add(1);
            self.api_conns[idx].peer_seq = fin_peer_seq;
            let reply_tuple = self.api_conns[idx].tuple;
            if self.api_conns[idx].state == ApiConnState::FinWait {
                let our_seq = self.api_conns[idx].our_una;
                self.send_tcp_on(reply_tuple, our_seq, fin_peer_seq, TCP_ACK, &[]);
                self.on_vr_close(idx);
                self.api_conns[idx].reset();
            } else if !matches!(
                self.api_conns[idx].state,
                ApiConnState::WaitingLlm | ApiConnState::Streaming
            ) && self.api_conns[idx].tx_acked >= self.api_conns[idx].tx_buf.len()
            {
                let our_seq = self.api_conns[idx].our_una;
                self.send_tcp_on(reply_tuple, our_seq, fin_peer_seq, TCP_ACK | TCP_FIN, &[]);
                self.on_vr_close(idx);
                self.api_conns[idx].reset();
            } else {
                let our_seq = self.api_conns[idx].our_nxt();
                self.send_tcp_on(reply_tuple, our_seq, fin_peer_seq, TCP_ACK, &[]);
                self.on_vr_close(idx);
                self.api_conns[idx].peer_fin_recvd = true;
                self.api_conns[idx].close_after_tx = true;
            }
            return;
        }

        if self.api_conns[idx].state == ApiConnState::Established {
            self.pump_tx(idx);
        }
    }
}
