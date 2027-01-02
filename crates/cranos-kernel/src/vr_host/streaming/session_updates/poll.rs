use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    vr_cursor_should_send, vr_cursor_uv,
};
use cranvr_proto::message::{Cursor, DESKTOP_STREAM, HostDatagram, RejectReason};

use crate::{fb, vr_runtime};

use super::super::super::state::{
    APPROVAL_TIMEOUT_NS, CURSOR_HEARTBEAT_NS, Ipv4Outbox, MAX_LIFTED_SLOTS, VrHostState,
};
use super::outbound::drain_vr_outbound;

impl VrHostState {
    pub(in crate::vr_host) fn poll_cursor_and_session_updates(
        &mut self,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        // 1. Pairing approval timeout
        let timed_out = self.session.as_ref().is_some_and(|s| {
            s.pending_approval
                .as_ref()
                .is_some_and(|p| now_ns.saturating_sub(p.requested_ns) >= APPROVAL_TIMEOUT_NS)
        });
        if timed_out {
            if self.session.is_some() {
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                let transport = {
                    let sess = self.session.as_mut().expect("checked");
                    sess.core.reject(RejectReason::NoAnswer, &mut out_tcp);
                    sess.transport
                };
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
            }
            self.teardown_session("pairing approval timeout", now_ns, outbox);
            return;
        }

        if !self.session.as_ref().is_some_and(|s| s.core.is_running()) {
            return;
        }

        // 2. Separate cursor datagram (independent of content_seq)
        let cursor_dg = {
            let sess = self.session.as_mut().expect("checked");
            if sess.desktop_wish.enabled {
                let c = fb::cursor_snapshot();
                if vr_cursor_should_send(
                    true,
                    c.seq,
                    sess.last_cursor_seq,
                    now_ns,
                    sess.last_cursor_tx_ns,
                    CURSOR_HEARTBEAT_NS,
                ) {
                    let (dw, dh) = fb::screen_dims();
                    let [u, v] = vr_cursor_uv(c.x, c.y, dw, dh);
                    sess.last_cursor_seq = c.seq;
                    sess.last_cursor_tx_ns = now_ns;
                    sess.cursor_out_seq = sess.cursor_out_seq.wrapping_add(1);
                    Some(HostDatagram::DisplayCursor {
                        stream: DESKTOP_STREAM,
                        cursor: Cursor {
                            seq: sess.cursor_out_seq,
                            u,
                            v,
                            on: c.on,
                        },
                    })
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(dg) = cursor_dg {
            self.send_host_datagram(&dg, now_ns, outbox);
        }

        // 3. Universal VR bus outbound eye frames, audio, haptics, and game state
        let auto_bitrate = self.effective_stream_prefs().bitrate_mbps.is_none();
        let mut outbound = core::mem::take(&mut self.outbound_scratch);
        vr_runtime::take_outbound_into(now_ns, &mut outbound);
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut udp_arena = core::mem::take(&mut self.udp_arena);
        udp_arena.clear();
        let mut closed_slots = [0usize; MAX_LIFTED_SLOTS];

        drain_vr_outbound(
            self.session.as_mut().expect("checked"),
            &mut outbound,
            now_ns,
            &mut out_tcp,
            &mut udp_arena,
        );
        let closed_len = self.sync_lifted_windows(now_ns, &mut out_tcp, &mut closed_slots);
        self.poll_periodic_telemetry(auto_bitrate, now_ns, &mut out_tcp);
        let transport = self.session.as_ref().expect("checked").transport;

        for &slot in &closed_slots[..closed_len] {
            self.begin_channel_close(1 + slot);
        }
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.emit_udp_arena_to_peer(transport, &udp_arena, outbox);
        vr_runtime::recycle_audio_bufs(&mut outbound.audio);
        self.outbound_scratch = outbound;
        udp_arena.clear_bounded(256 * 1024, 512);
        self.udp_arena = udp_arena;
        self.reclaim_tcp_scratch(out_tcp);
    }
}
