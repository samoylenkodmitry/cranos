use alloc::borrow::Cow;
use alloc::string::String;

use cranos_runtime::crandesk_wire::{
    HostControlEvent, decode_host_control, encode_input_datagram_into, encode_pong_into,
    encode_probe, encode_reliable_input_into, encode_viewport_size_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    crandesk_clamp_viewport, write_crandesk_approve_status_into,
    write_crandesk_connected_status_into, write_crandesk_prefixed_status_into,
    write_crandesk_streaming_status_into,
};
use cranvr_proto::wire::KIND_CONTROL;

use crate::app_window::HEADER_H;
use crate::cpu;
use crate::crandesk_app::state::{
    ActiveSession, MAX_CONTROL_LEN, PROBE_INTERVAL_NS, VIEWER_HEADER_H, ViewerSession,
};

use super::media::drain_media_udp;
use super::packet::{PollScratch, enqueue_sealed_control, enqueue_sealed_datagram, flush_tcp_tx};

pub(super) fn poll_active(
    sess: &mut ViewerSession,
    active: &mut ActiveSession,
    io: &mut PollScratch,
) {
    // Drain incoming TCP control stream.
    let mut tmp = [0u8; 4096];
    for _ in 0..8 {
        match active.stream.try_read_nonblocking(&mut tmp) {
            Ok(Some(0)) => {
                io.fatal_err = Some(Cow::Borrowed("host closed connection"));
                break;
            }
            Ok(Some(n)) => active.rx_buf.extend_from_slice(&tmp[..n]),
            Ok(None) => break,
            Err(e) => {
                io.fatal_err = Some(Cow::Borrowed(e));
                break;
            }
        }
    }

    // Parse complete sealed TCP control frames in place with a single trailing consume.
    let mut cursor = 0usize;
    while io.fatal_err.is_none() && active.rx_buf.len().saturating_sub(cursor) >= 4 {
        let frame_len = u32::from_le_bytes([
            active.rx_buf[cursor],
            active.rx_buf[cursor + 1],
            active.rx_buf[cursor + 2],
            active.rx_buf[cursor + 3],
        ]) as usize;
        if frame_len == 0 || frame_len > MAX_CONTROL_LEN {
            io.fatal_err = Some(Cow::Borrowed("invalid control packet length"));
            break;
        }
        if active.rx_buf.len().saturating_sub(cursor + 4) < frame_len {
            break;
        }
        let record = &mut active.rx_buf[cursor + 4..cursor + 4 + frame_len];
        cursor += 4 + frame_len;
        match active.tcp_rx.open(record) {
            Err(_) => {
                io.fatal_err = Some(Cow::Borrowed("control channel decrypt error"));
                break;
            }
            Ok(content) => {
                if content.first().copied() != Some(KIND_CONTROL) {
                    continue;
                }
                if let Some(ev) = decode_host_control(&content[1..]) {
                    handle_host_control(sess, active, io, ev);
                    if io.fatal_err.is_some() {
                        break;
                    }
                }
            }
        }
    }
    if cursor >= active.rx_buf.len() {
        active.rx_buf.clear();
        if active.rx_buf.capacity() > 64 * 1024 {
            active.rx_buf.shrink_to(64 * 1024);
        }
    } else if cursor > 0 {
        active.rx_buf.drain(..cursor);
    }

    if io.fatal_err.is_none() && active.ready {
        poll_ready_channels(sess, active, io);
    }

    if io.fatal_err.is_none()
        && let Err(e) = flush_tcp_tx(&mut active.stream, &mut io.pending_tcp, &mut io.pkt_pool)
    {
        io.fatal_err = Some(Cow::Borrowed(e));
    }
}

fn handle_host_control(
    sess: &mut ViewerSession,
    active: &mut ActiveSession,
    io: &mut PollScratch,
    ev: HostControlEvent,
) {
    match ev {
        HostControlEvent::HostWelcome {
            host_name,
            displays,
            active_display,
            requires_approval,
            ..
        } => {
            sess.host_name.set(&host_name);
            if let Some(d) = displays
                .iter()
                .find(|d| d.index == active_display)
                .or_else(|| displays.first())
            {
                sess.display_w = d.width.max(1);
                sess.display_h = d.height.max(1);
            }
            active.awaiting_approval = requires_approval;
            let mut msg = String::with_capacity(host_name.len() + 36);
            if requires_approval {
                write_crandesk_approve_status_into(&mut msg, &host_name);
            } else {
                write_crandesk_connected_status_into(&mut msg, &host_name);
            }
            io.new_status = Some(msg);
            io.ui_dirty = true;
        }
        HostControlEvent::SessionReady { .. } => {
            active.ready = true;
            active.awaiting_approval = false;
            let hname = sess.host_name.as_str();
            let mut msg = String::with_capacity(hname.len() + 24);
            write_crandesk_streaming_status_into(&mut msg, hname);
            io.new_status = Some(msg);
            // Immediately probe host UDP endpoint and request keyframe + viewport size.
            sess.probe_seq = sess.probe_seq.wrapping_add(1);
            let probe = encode_probe(sess.probe_seq, 0, io.now);
            enqueue_sealed_datagram(
                &mut io.pbuf,
                &active.udp_tx,
                &mut io.pending_udp,
                &mut io.pkt_pool,
                &probe,
            );
            sess.last_probe_ns = io.now;
            let (vw, vh) = crandesk_clamp_viewport(io.win_w, io.win_h, HEADER_H, VIEWER_HEADER_H);
            sess.last_viewport_sent = (vw, vh);
            encode_viewport_size_into(vw, vh, &mut io.wire_scratch);
            enqueue_sealed_control(
                &mut io.pbuf,
                &mut active.tcp_tx,
                &mut io.pending_tcp,
                &mut io.pkt_pool,
                &io.wire_scratch,
            );
            enqueue_sealed_control(
                &mut io.pbuf,
                &mut active.tcp_tx,
                &mut io.pending_tcp,
                &mut io.pkt_pool,
                &[7],
            );
            io.ui_dirty = true;
        }
        HostControlEvent::Rejected { reason } => {
            let mut msg = String::with_capacity(reason.len() + 28);
            write_crandesk_prefixed_status_into(&mut msg, "Host rejected connection: ", &reason);
            io.fatal_err = Some(Cow::Owned(msg));
        }
        HostControlEvent::Displays(displays) => {
            if let Some(d) = displays.first() {
                sess.display_w = d.width.max(1);
                sess.display_h = d.height.max(1);
                io.ui_dirty = true;
            }
        }
        HostControlEvent::Ping { seq, t0_ns } => {
            encode_pong_into(seq, t0_ns, io.now, cpu::now_nanos(), &mut io.wire_scratch);
            enqueue_sealed_control(
                &mut io.pbuf,
                &mut active.tcp_tx,
                &mut io.pending_tcp,
                &mut io.pkt_pool,
                &io.wire_scratch,
            );
        }
        HostControlEvent::Bye => {
            io.fatal_err = Some(Cow::Borrowed("Host ended session"));
        }
        HostControlEvent::Other(_) => {}
    }
}

fn poll_ready_channels(sess: &mut ViewerSession, active: &mut ActiveSession, io: &mut PollScratch) {
    // Periodically probe host UDP path so host knows our UDP port & tracks RTT.
    if io.now.saturating_sub(sess.last_probe_ns) >= PROBE_INTERVAL_NS {
        sess.probe_seq = sess.probe_seq.wrapping_add(1);
        let probe = encode_probe(sess.probe_seq, 0, io.now);
        enqueue_sealed_datagram(
            &mut io.pbuf,
            &active.udp_tx,
            &mut io.pending_udp,
            &mut io.pkt_pool,
            &probe,
        );
        sess.last_probe_ns = io.now;
    }

    // Update remote viewport hint when CranDesk window is resized.
    let cur_vp = crandesk_clamp_viewport(io.win_w, io.win_h, HEADER_H, VIEWER_HEADER_H);
    if cur_vp != sess.last_viewport_sent {
        sess.last_viewport_sent = cur_vp;
        encode_viewport_size_into(cur_vp.0, cur_vp.1, &mut io.wire_scratch);
        enqueue_sealed_control(
            &mut io.pbuf,
            &mut active.tcp_tx,
            &mut io.pending_tcp,
            &mut io.pkt_pool,
            &io.wire_scratch,
        );
    }

    // Forward queued user inputs over sealed UDP (plus ReliableInput over TCP for
    // discrete clicks/key transitions so nothing ever sticks).
    while let Some((action, reliable)) = io.pending_inputs.pop_front() {
        sess.input_seq = sess.input_seq.wrapping_add(1);
        encode_input_datagram_into(sess.input_seq, io.now, &action, &mut io.wire_scratch);
        enqueue_sealed_datagram(
            &mut io.pbuf,
            &active.udp_tx,
            &mut io.pending_udp,
            &mut io.pkt_pool,
            &io.wire_scratch,
        );
        if reliable {
            encode_reliable_input_into(sess.input_seq, io.now, &action, &mut io.wire_scratch);
            enqueue_sealed_control(
                &mut io.pbuf,
                &mut active.tcp_tx,
                &mut io.pending_tcp,
                &mut io.pkt_pool,
                &io.wire_scratch,
            );
        }
    }

    drain_media_udp(sess, &active.udp_tx, &mut active.udp_rx, io);
}
