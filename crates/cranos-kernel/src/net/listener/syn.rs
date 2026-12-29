use cranos_runtime::kernel_bridge_winagent_net_hotpath::{
    TcpSegmentHeader, select_best_eviction_candidate,
};
use cranos_runtime::kernel_naga_net_input_pal_hotpath::parse_tcp_syn_options;

use super::super::{CRANVR_PORT, NetStack, TCP_ACK, TCP_FIN, TCP_MSS, TCP_RST, TCP_SYN, VNC_PORT};
use super::types::{ApiConnState, ConnKind, TcpTuple};

impl NetStack {
    pub(super) fn reply_syn(&mut self, idx: usize) {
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

    pub(super) fn ack_received(&mut self, idx: usize) {
        let c = &self.api_conns[idx];
        self.send_tcp_on(c.tuple, c.our_nxt(), c.peer_seq, TCP_ACK, &[]);
    }

    pub(super) fn handle_syn(
        &mut self,
        slot: Option<usize>,
        tuple: TcpTuple,
        hdr: &TcpSegmentHeader<'_>,
        now: u64,
    ) {
        let idx = match slot {
            Some(i) => {
                let c = &mut self.api_conns[i];
                match c.state {
                    ApiConnState::SynRecvd if c.peer_seq == hdr.seq.wrapping_add(1) => {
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
                        let (old_tuple, old_seq, old_ack) = (old.tuple, old.our_una, old.peer_seq);
                        self.send_tcp_on(old_tuple, old_seq, old_ack, TCP_ACK | TCP_FIN, &[]);
                    }
                    self.reset_api_conn(i);
                    i
                }
            },
        };
        // Parse TCP SYN options (MSS kind=2, RFC 7323 Window Scale kind=3)
        let syn_opts = parse_tcp_syn_options(hdr.options, TCP_MSS);
        let isn = 0x5100_0000u32.wrapping_add((now as u32) & 0x00FF_FFFF);
        let peer_seq = hdr.seq.wrapping_add(1);
        let kind = if hdr.dst_port == VNC_PORT {
            ConnKind::Vnc
        } else if hdr.dst_port == CRANVR_PORT {
            ConnKind::CranVr
        } else {
            ConnKind::Http
        };
        self.api_conns[idx].reuse_for_syn(
            kind,
            tuple,
            isn,
            peer_seq,
            hdr.peer_wnd,
            syn_opts.peer_wscale,
            syn_opts.peer_mss,
            now,
        );
        self.reply_syn(idx);
    }

    pub(super) fn handle_unmatched_segment(&mut self, tuple: TcpTuple, hdr: &TcpSegmentHeader<'_>) {
        // The ACK of our FIN frees the slot, and the FIN of the peer can come in a later
        // segment. Without an answer the peer stays in LAST_ACK and repeats its FIN.
        if hdr.flags & (TCP_SYN | TCP_FIN | TCP_ACK | TCP_RST) == TCP_FIN | TCP_ACK {
            let end = hdr
                .seq
                .wrapping_add(hdr.payload.len() as u32)
                .wrapping_add(1);
            self.send_tcp_on(tuple, hdr.ack_num, end, TCP_ACK, &[]);
        } else if (hdr.flags & TCP_ACK) != 0
            && (hdr.flags & (TCP_SYN | TCP_RST)) == 0
            && !hdr.payload.is_empty()
        {
            // RFC 9293 §3.5.2: a peer sending new data on a stale keep-alive socket (after
            // idle expiry or link bounce) needs an immediate RST so it reconnects in <1 ms
            // instead of stalling until client timeout.
            self.send_tcp_on(tuple, hdr.ack_num, 0, TCP_RST, &[]);
        }
    }
}
