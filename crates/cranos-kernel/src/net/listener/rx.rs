use core::sync::atomic::Ordering;

use cranos_runtime::kernel_bridge_winagent_net_hotpath::{
    TcpAckEvalInput, TcpAckStep, evaluate_established_tcp_ack, parse_tcp_segment_header,
};
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    API_CONN_RETAIN_CAP, clear_with_bounded_retention, slice_tcp_rx_fresh,
};
use cranos_runtime::net_iface::IfaceId;

use super::super::{
    API_PORT, CRANVR_PORT, LAST_REMOTE_ACTIVITY_NS, NetStack, TCP_ACK, TCP_FIN, TCP_RST, TCP_SYN,
    cpu,
};
use super::types::{ApiConnState, ConnKind, Recovery, TcpTuple};

impl NetStack {
    pub(in super::super) fn dispatch_received(&mut self, idx: usize) {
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

    pub(in super::super) fn handle_api_tcp(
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
            self.handle_syn(slot, tuple, &hdr, now);
            return;
        }

        let Some(idx) = slot else {
            self.handle_unmatched_segment(tuple, &hdr);
            return;
        };
        if (flags & TCP_RST) != 0 {
            self.reset_api_conn(idx);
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
                    self.reset_api_conn(idx);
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
                self.reset_api_conn(idx);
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
                self.reset_api_conn(idx);
            } else if !matches!(
                self.api_conns[idx].state,
                ApiConnState::WaitingLlm | ApiConnState::Streaming
            ) && self.api_conns[idx].tx_acked >= self.api_conns[idx].tx_buf.len()
            {
                let our_seq = self.api_conns[idx].our_una;
                self.send_tcp_on(reply_tuple, our_seq, fin_peer_seq, TCP_ACK | TCP_FIN, &[]);
                self.reset_api_conn(idx);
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
