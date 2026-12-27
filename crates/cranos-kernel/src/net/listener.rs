//! Receive path shared by the HTTP and VNC listeners. The host tests replace
//! the NIC and dispatch callbacks while running this state machine unchanged.

use super::{
    API_PORT, CRANVR_PORT, LAST_REMOTE_ACTIVITY_NS, NetStack, TCP_ACK, TCP_FIN, TCP_MSS, TCP_RST,
    TCP_SYN, VNC_PORT, cpu,
};
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::kernel_bridge_winagent_net_hotpath::{
    NewRenoRecoveryState, TcpAckEvalInput, TcpAckStep, evaluate_established_tcp_ack,
    parse_tcp_segment_header, select_best_eviction_candidate,
};
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    API_CONN_RETAIN_CAP, clear_with_bounded_retention,
    http_request_wants_keep_alive as parse_http_keep_alive, parse_complete_http_request_len,
    parse_tcp_syn_options, slice_tcp_rx_fresh,
};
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

impl Recovery {
    #[inline]
    const fn to_runtime(self) -> NewRenoRecoveryState {
        match self {
            Self::Counting(c) => NewRenoRecoveryState::Counting(c),
            Self::Pending { recover_seq } => NewRenoRecoveryState::Pending { recover_seq },
            Self::Sent { recover_seq } => NewRenoRecoveryState::Sent { recover_seq },
        }
    }

    #[inline]
    const fn from_runtime(state: NewRenoRecoveryState) -> Self {
        match state {
            NewRenoRecoveryState::Counting(c) => Self::Counting(c),
            NewRenoRecoveryState::Pending { recover_seq } => Self::Pending { recover_seq },
            NewRenoRecoveryState::Sent { recover_seq } => Self::Sent { recover_seq },
        }
    }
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
        clear_with_bounded_retention(&mut self.rx_buf, API_CONN_RETAIN_CAP);
        clear_with_bounded_retention(&mut self.tx_buf, API_CONN_RETAIN_CAP);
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

    #[allow(clippy::too_many_arguments)]
    fn reuse_for_syn(
        &mut self,
        kind: ConnKind,
        tuple: TcpTuple,
        isn: u32,
        peer_seq: u32,
        peer_wnd: u32,
        peer_wscale: Option<u8>,
        peer_mss: usize,
        now: u64,
    ) {
        self.generation = self.generation.wrapping_add(1).max(1);
        self.build = None;
        self.kind = kind;
        self.state = ApiConnState::SynRecvd;
        self.tuple = tuple;
        self.our_una = isn.wrapping_add(1);
        self.tx_acked = 0;
        self.tx_sent = 0;
        self.recovery = Recovery::Counting(0);
        self.peer_seq = peer_seq;
        self.peer_wnd = peer_wnd.max(1460);
        self.peer_wscale = peer_wscale;
        self.peer_mss = peer_mss;
        clear_with_bounded_retention(&mut self.rx_buf, API_CONN_RETAIN_CAP);
        clear_with_bounded_retention(&mut self.tx_buf, API_CONN_RETAIN_CAP);
        self.keep_alive = false;
        self.peer_fin_recvd = false;
        self.close_after_tx = false;
        self.changes_before = 0;
        self.waits_for_change = None;
        self.without_disk = None;
        self.last_ns = now;
        self.last_tx_ns = now;
        self.vnc = (kind == ConnKind::Vnc).then(crate::kvm::VncSession::new);
        self.vr_conn_id = 0;
    }

    /// Returns the exact byte length of the first complete HTTP request in `rx_buf`, if present.
    pub(super) fn complete_http_request_len(&self) -> Option<usize> {
        parse_complete_http_request_len(&self.rx_buf)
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
    parse_http_keep_alive(headers)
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
        let Some(hdr) = parse_tcp_segment_header(tcp) else {
            return;
        };
        if !self.listeners_enabled() {
            return;
        }
        let (src_port, dst_port, seq, ack_num, flags, peer_wnd, payload) = (
            hdr.src_port,
            hdr.dst_port,
            hdr.seq,
            hdr.ack_num,
            hdr.flags,
            hdr.peer_wnd,
            hdr.payload,
        );
        if dst_port != API_PORT
            && dst_port != CRANVR_PORT
            && (dst_port == 0 || dst_port != self.vnc_port())
        {
            return;
        }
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
                        let victim = select_best_eviction_candidate(
                            self.api_conns
                                .iter()
                                .enumerate()
                                .map(|(i, c)| (i, c.eviction_priority())),
                        );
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
            let syn_opts = parse_tcp_syn_options(hdr.options, TCP_MSS);
            let isn = 0x5100_0000u32.wrapping_add((now as u32) & 0x00FF_FFFF);
            let peer_seq = seq.wrapping_add(1);
            let kind = if dst_port == VNC_PORT {
                ConnKind::Vnc
            } else if dst_port == CRANVR_PORT {
                ConnKind::CranVr
            } else {
                ConnKind::Http
            };
            self.api_conns[idx].reuse_for_syn(
                kind,
                tuple,
                isn,
                peer_seq,
                peer_wnd,
                syn_opts.peer_wscale,
                syn_opts.peer_mss,
                now,
            );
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
                let can_pipeline_http = c.kind == ConnKind::Http
                    && c.state == ApiConnState::Established
                    && !c.close_after_tx
                    && c.waits_for_change.is_none()
                    && !c.rx_buf.is_empty();
                let step = evaluate_established_tcp_ack(TcpAckEvalInput {
                    our_una: c.our_una,
                    ack_num,
                    tx_acked: c.tx_acked,
                    tx_sent: c.tx_sent,
                    tx_buf_len: c.tx_buf.len(),
                    recovery: c.recovery.to_runtime(),
                    payload_empty: payload.is_empty(),
                    flags,
                    tcp_syn: TCP_SYN,
                    tcp_fin: TCP_FIN,
                    peer_wnd: c.peer_wnd,
                    previous_window,
                    seq,
                    peer_seq: c.peer_seq,
                    our_nxt: c.our_nxt(),
                    can_pipeline_http,
                });
                let mut dispatch_pipelined = false;
                match step {
                    TcpAckStep::AdvanceClear {
                        new_una,
                        recovery,
                        pipeline,
                    } => {
                        c.our_una = new_una;
                        c.last_tx_ns = now;
                        c.recovery = Recovery::from_runtime(recovery);
                        clear_with_bounded_retention(&mut c.tx_buf, API_CONN_RETAIN_CAP);
                        c.tx_acked = 0;
                        c.tx_sent = 0;
                        dispatch_pipelined = pipeline;
                    }
                    TcpAckStep::AdvanceDrain {
                        new_una,
                        drain_len,
                        new_tx_sent,
                        recovery,
                    } => {
                        c.our_una = new_una;
                        c.last_tx_ns = now;
                        c.recovery = Recovery::from_runtime(recovery);
                        c.tx_buf.drain(..drain_len);
                        c.tx_sent = new_tx_sent;
                        c.tx_acked = 0;
                    }
                    TcpAckStep::AdvanceKeep {
                        new_una,
                        new_tx_acked,
                        recovery,
                    } => {
                        c.our_una = new_una;
                        c.last_tx_ns = now;
                        c.tx_acked = new_tx_acked;
                        c.recovery = Recovery::from_runtime(recovery);
                    }
                    TcpAckStep::UpdateRecovery(recovery) => {
                        c.recovery = Recovery::from_runtime(recovery);
                    }
                    TcpAckStep::Ignored => {}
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
            let rx = slice_tcp_rx_fresh(c.peer_seq, seq, payload);
            if rx.is_overlap {
                self.receive.overlaps += 1;
            } else if rx.is_gap {
                self.receive.gaps += 1;
            }
            let fresh = rx.fresh;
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
