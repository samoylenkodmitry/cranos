use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::task::{Context, Poll, Waker};

use cranos_runtime::crandesk_wire::{
    CandidateV4, CodecMode, HostControlEvent, KIND_CURSOR, KIND_PROBE_ACK, KIND_TILE, PREAMBLE_LEN,
    PathKind, TileReceiver, decode_cursor_pos, decode_host_control, decode_probe_ack, encode_bye,
    encode_client_hello_into, encode_feedback, encode_input_datagram_into, encode_pong_into,
    encode_probe, encode_reliable_input_into, encode_viewport_size_into, make_preamble,
    validate_preamble,
};
use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::SharedArcStrSlot;
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    crandesk_clamp_viewport, write_crandesk_approve_status_into, write_crandesk_auth_status_into,
    write_crandesk_connected_status_into, write_crandesk_connecting_status_into,
    write_crandesk_prefixed_status_into, write_crandesk_streaming_status_into,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranos_runtime::net_iface::UdpSubId;
use cranos_runtime::vr_host_hotpath::ByteBufPool;
use cranpose_ui::ImageBitmap;
use cranvr_proto::secure::{self, Ephemeral, HostHello, Role, TcpTx, UdpTx};
use cranvr_proto::wire::{KIND_CONTROL, KIND_DATAGRAM, KIND_HANDSHAKE, PacketBuf};

use crate::app_window::HEADER_H;
use crate::cpu;
use crate::net::{self, AsyncTcpStream, TcpNonblockErr};

use super::state::{
    ActiveSession, BITMAP_MIN_INTERVAL_NS, ConnectFut, MAX_CONTROL_LEN, MAX_HANDSHAKE_LEN,
    MEDIA_PORT_BASE, PROBE_INTERVAL_NS, STATE, SessionPhase, VIEWER_HEADER_H, ViewerSession,
    bump_rev, ensure_identity, random_nonce_32,
};

pub(super) fn tear_down_session(status_msg: Option<Cow<'static, str>>) {
    let old_sub = {
        let mut st = STATE.lock();
        let st = &mut *st;
        st.connect_fut = None;
        st.pending_inputs.clear();
        while let Some(buf) = st.pending_tcp_tx.pop_front() {
            st.pkt_pool.recycle(buf);
        }
        for buf in st.pending_udp_tx.drain(..) {
            st.pkt_pool.recycle(buf);
        }
        let mut old_sub = None;
        if let Some(mut sess) = st.session.take() {
            old_sub = sess.media_udp_sub.take();
            if let SessionPhase::Active(active) = &mut sess.phase {
                let pbuf = st.pbuf.get_or_insert_with(PacketBuf::new);
                let body = pbuf.begin(KIND_CONTROL);
                body.extend_from_slice(&encode_bye());
                if let Ok(framed) = active.tcp_tx.seal(pbuf) {
                    let _ = active.stream.try_write_nonblocking(framed);
                    let _ = active.stream.poll_tx();
                }
            }
        }
        if let Some(msg) = status_msg {
            assign_str_reusing_capacity(&mut st.status, &msg);
        }
        old_sub
    };
    if let Some(sub) = old_sub {
        let _ = net::unsubscribe_udp(sub);
    }
    bump_rev();
}

pub(super) fn start_connect(ip: [u8; 4], port: u16, name: String) {
    tear_down_session(None);
    let (local_port, sub_res) = {
        let mut st = STATE.lock();
        let p = MEDIA_PORT_BASE.wrapping_add(st.media_port_cursor % 100);
        st.media_port_cursor = st.media_port_cursor.wrapping_add(1);
        (p, None::<UdpSubId>)
    };
    let _ = sub_res;
    let media_sub = net::subscribe_udp(local_port, false).ok();
    let fut: ConnectFut = Box::pin(async move { AsyncTcpStream::connect(ip, port, 5_000).await });
    {
        let mut st = STATE.lock();
        write_crandesk_connecting_status_into(&mut st.status, &name, ip, port);
        st.connect_fut = Some(fut);
        let mut host_name_slot = SharedArcStrSlot::new();
        host_name_slot.set(&name);
        st.session = Some(ViewerSession {
            peer_ip: ip,
            peer_port: port,
            host_name: host_name_slot,
            phase: SessionPhase::Connecting,
            media_udp_port: local_port,
            media_udp_sub: media_sub,
            tiles: TileReceiver::new(),
            bitmap: None,
            bitmap_dirty: false,
            last_bitmap_ns: 0,
            display_w: 1920,
            display_h: 1080,
            cursor_x: 0,
            cursor_y: 0,
            cursor_visible: false,
            input_seq: 0,
            probe_seq: 0,
            last_probe_ns: 0,
            rtt_us: None,
            frames_in_window: 0,
            fps_window_ns: cpu::now_nanos(),
            fps: 0,
            last_viewport_sent: (0, 0),
        });
    }
    bump_rev();
}

fn enqueue_sealed_control(
    pbuf: &mut PacketBuf,
    tcp_tx: &mut TcpTx,
    out_queue: &mut VecDeque<Vec<u8>>,
    pkt_pool: &mut ByteBufPool,
    payload: &[u8],
) {
    let body = pbuf.begin(KIND_CONTROL);
    body.extend_from_slice(payload);
    if let Ok(framed) = tcp_tx.seal(pbuf) {
        out_queue.push_back(pkt_pool.take_copy(framed));
    }
}

fn enqueue_sealed_datagram(
    pbuf: &mut PacketBuf,
    udp_tx: &UdpTx,
    out_queue: &mut Vec<Vec<u8>>,
    pkt_pool: &mut ByteBufPool,
    payload: &[u8],
) {
    let body = pbuf.begin(KIND_DATAGRAM);
    body.extend_from_slice(payload);
    if udp_tx.seal(pbuf).is_ok() {
        out_queue.push(pkt_pool.take_copy(pbuf.datagram()));
    }
}

fn flush_tcp_tx(
    stream: &mut AsyncTcpStream,
    queue: &mut VecDeque<Vec<u8>>,
    pkt_pool: &mut ByteBufPool,
) -> Result<(), &'static str> {
    let _ = stream.poll_tx();
    while let Some(front) = queue.front() {
        match stream.try_write_nonblocking(front) {
            Ok(n) if n >= front.len() => {
                if let Some(done) = queue.pop_front() {
                    pkt_pool.recycle(done);
                }
            }
            Ok(n) if n > 0 => {
                let mut rest = queue.pop_front().unwrap();
                rest.drain(..n);
                queue.push_front(rest);
                break;
            }
            Ok(_) | Err(TcpNonblockErr::WouldBlock) => break,
            Err(TcpNonblockErr::Closed) => return Err("peer closed TCP control channel"),
            Err(TcpNonblockErr::TimedOut) => return Err("TCP control write timed out"),
            Err(TcpNonblockErr::Io(msg)) => return Err(msg),
        }
    }
    Ok(())
}

pub(super) fn poll_session() {
    // Step A: Poll async TCP connect future outside STATE lock (avoids STATE -> NET_STATE nesting).
    let maybe_fut = STATE.lock().connect_fut.take();
    if let Some(mut fut) = maybe_fut {
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Pending => {
                STATE.lock().connect_fut = Some(fut);
                return;
            }
            Poll::Ready(Err(err)) => {
                let mut msg = String::with_capacity(16 + err.len());
                write_crandesk_prefixed_status_into(&mut msg, "Connect failed: ", &err);
                tear_down_session(Some(Cow::Owned(msg)));
                return;
            }
            Poll::Ready(Ok(stream)) => {
                let mut guard = STATE.lock();
                let st = &mut *guard;
                if let Some(ref mut sess) = st.session {
                    sess.phase = SessionPhase::HandshakePreamble {
                        stream,
                        rx_buf: Vec::with_capacity(8192),
                    };
                    st.pending_tcp_tx
                        .push_back(st.pkt_pool.take_copy(&make_preamble()));
                    write_crandesk_auth_status_into(&mut st.status, sess.host_name.as_str());
                }
                bump_rev();
            }
        }
    }

    // Step B: Advance handshake or active session (temporarily take session out of STATE so
    // AsyncTcpStream & net UDP calls never nest inside STATE lock!).
    let (
        mut sess,
        mut pending_tcp,
        mut pending_udp,
        mut pending_inputs,
        mut udp_rx_scratch,
        mut pkt_pool,
        mut wire_scratch,
        mut pbuf,
        win_w,
        win_h,
    ) = {
        let mut st = STATE.lock();
        let Some(sess) = st.session.take() else {
            return;
        };
        let mut pool = ByteBufPool::new(128, 8192);
        core::mem::swap(&mut pool, &mut st.pkt_pool);
        (
            sess,
            core::mem::take(&mut st.pending_tcp_tx),
            core::mem::take(&mut st.pending_udp_tx),
            core::mem::take(&mut st.pending_inputs),
            core::mem::take(&mut st.udp_rx_scratch),
            pool,
            core::mem::take(&mut st.wire_scratch),
            st.pbuf.take().unwrap_or_default(),
            st.window_w,
            st.window_h,
        )
    };

    let now = cpu::now_nanos();
    let mut ui_dirty = false;
    let mut new_status: Option<String> = None;
    let mut fatal_err: Option<Cow<'static, str>> = None;

    match &mut sess.phase {
        SessionPhase::Connecting => {}
        SessionPhase::HandshakePreamble { stream, rx_buf } => {
            if let Err(e) = flush_tcp_tx(stream, &mut pending_tcp, &mut pkt_pool) {
                fatal_err = Some(Cow::Borrowed(e));
            } else {
                let mut tmp = [0u8; 64];
                match stream.try_read_nonblocking(&mut tmp) {
                    Ok(Some(0)) => fatal_err = Some(Cow::Borrowed("peer closed during preamble")),
                    Ok(Some(n)) => rx_buf.extend_from_slice(&tmp[..n]),
                    Ok(None) => {}
                    Err(e) => fatal_err = Some(Cow::Borrowed(e)),
                }
                if fatal_err.is_none() && rx_buf.len() >= PREAMBLE_LEN {
                    let mut peer_preamble = [0u8; PREAMBLE_LEN];
                    peer_preamble.copy_from_slice(&rx_buf[..PREAMBLE_LEN]);
                    rx_buf.drain(..PREAMBLE_LEN);
                    if let Err(e) = validate_preamble(&peer_preamble) {
                        fatal_err = Some(Cow::Borrowed(e));
                    } else if let Ok(eph) = Ephemeral::new() {
                        let pub_eph = eph.public();
                        let mut pkt = pkt_pool.take_empty();
                        pkt.extend_from_slice(&((1 + pub_eph.len()) as u32).to_le_bytes());
                        pkt.push(KIND_HANDSHAKE);
                        pkt.extend_from_slice(&pub_eph);
                        pending_tcp.push_back(pkt);
                        let leftover = core::mem::take(rx_buf);
                        let dummy = core::mem::replace(&mut sess.phase, SessionPhase::Connecting);
                        if let SessionPhase::HandshakePreamble { stream, .. } = dummy {
                            sess.phase = SessionPhase::HandshakeHostHello {
                                stream,
                                eph,
                                my_preamble: make_preamble(),
                                peer_preamble,
                                rx_buf: leftover,
                            };
                        }
                    } else {
                        fatal_err = Some(Cow::Borrowed("X25519 key generation failed"));
                    }
                }
            }
        }
        SessionPhase::HandshakeHostHello {
            stream,
            eph,
            my_preamble,
            peer_preamble,
            rx_buf,
        } => {
            if let Err(e) = flush_tcp_tx(stream, &mut pending_tcp, &mut pkt_pool) {
                fatal_err = Some(Cow::Borrowed(e));
            } else {
                let mut tmp = [0u8; 512];
                loop {
                    match stream.try_read_nonblocking(&mut tmp) {
                        Ok(Some(0)) => {
                            fatal_err = Some(Cow::Borrowed("peer closed during handshake"));
                            break;
                        }
                        Ok(Some(n)) => {
                            rx_buf.extend_from_slice(&tmp[..n]);
                            if rx_buf.len() > MAX_HANDSHAKE_LEN + 4 {
                                fatal_err = Some(Cow::Borrowed("oversized handshake packet"));
                                break;
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            fatal_err = Some(Cow::Borrowed(e));
                            break;
                        }
                    }
                }
                if fatal_err.is_none() && rx_buf.len() >= 4 {
                    let pkt_len =
                        u32::from_le_bytes([rx_buf[0], rx_buf[1], rx_buf[2], rx_buf[3]]) as usize;
                    if pkt_len == 0 || pkt_len > MAX_HANDSHAKE_LEN {
                        fatal_err = Some(Cow::Borrowed("invalid handshake length"));
                    } else if rx_buf.len() >= 4 + pkt_len {
                        let parsed = {
                            let body = &rx_buf[4..4 + pkt_len];
                            if body.first().copied() != Some(KIND_HANDSHAKE) {
                                Err("missing HostHello")
                            } else {
                                HostHello::parse(&body[1..]).map_err(|_| "malformed HostHello")
                            }
                        };
                        rx_buf.drain(..4 + pkt_len);
                        match parsed {
                            Err(msg) => fatal_err = Some(Cow::Borrowed(msg)),
                            Ok(host_hello) => {
                                let transcript = secure::transcript_hash(
                                    my_preamble,
                                    peer_preamble,
                                    &eph.public(),
                                    &host_hello.ephemeral,
                                    &host_hello.key,
                                );
                                if !secure::verify_host(
                                    &host_hello.key,
                                    &transcript,
                                    &host_hello.signature,
                                ) {
                                    fatal_err = Some(Cow::Borrowed("invalid host signature"));
                                } else {
                                    match eph.agree(&host_hello.ephemeral) {
                                        Err(_) => {
                                            fatal_err =
                                                Some(Cow::Borrowed("X25519 agreement failed"))
                                        }
                                        Ok(shared) => {
                                            let identity = ensure_identity();
                                            let mut ch =
                                                secure::derive(Role::Client, &shared, &transcript);
                                            // Flight 3: Sealed ClientAuth.
                                            let sig =
                                                secure::sign_as_client(&identity, &transcript);
                                            let ab = pbuf.begin(KIND_HANDSHAKE);
                                            ab.extend_from_slice(&identity.public_key());
                                            ab.extend_from_slice(&sig);
                                            if let Ok(framed) = ch.tcp_tx.seal(&mut pbuf) {
                                                pending_tcp.push_back(pkt_pool.take_copy(framed));
                                            }
                                            // ControlMsg::ClientHello requesting CodecMode::Tiles.
                                            let local_ip = net::primary_ipv4().unwrap_or([0; 4]);
                                            let cand_arr = [CandidateV4 {
                                                ip: local_ip,
                                                port: sess.media_udp_port,
                                                kind: PathKind::Lan,
                                            }];
                                            let cands: &[CandidateV4] =
                                                if local_ip != [0; 4] { &cand_arr } else { &[] };
                                            let nonce = random_nonce_32();
                                            encode_client_hello_into(
                                                "CranOS",
                                                cranos_runtime::crandesk_wire::CRANOS_CAPS,
                                                cands,
                                                CodecMode::Tiles,
                                                60,
                                                30_000_000,
                                                &nonce,
                                                &mut wire_scratch,
                                            );
                                            enqueue_sealed_control(
                                                &mut pbuf,
                                                &mut ch.tcp_tx,
                                                &mut pending_tcp,
                                                &mut pkt_pool,
                                                &wire_scratch,
                                            );
                                            let leftover = core::mem::take(rx_buf);
                                            let dummy = core::mem::replace(
                                                &mut sess.phase,
                                                SessionPhase::Connecting,
                                            );
                                            if let SessionPhase::HandshakeHostHello {
                                                stream, ..
                                            } = dummy
                                            {
                                                sess.phase =
                                                    SessionPhase::Active(Box::new(ActiveSession {
                                                        stream,
                                                        tcp_tx: ch.tcp_tx,
                                                        tcp_rx: ch.tcp_rx,
                                                        udp_tx: ch.udp_tx,
                                                        udp_rx: ch.udp_rx,
                                                        rx_buf: leftover,
                                                        ready: false,
                                                        awaiting_approval: false,
                                                    }));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        SessionPhase::Active(active) => {
            let ActiveSession {
                stream,
                tcp_tx,
                tcp_rx,
                udp_tx,
                udp_rx,
                rx_buf,
                ready,
                awaiting_approval,
            } = &mut **active;
            // Drain incoming TCP control stream.
            let mut tmp = [0u8; 4096];
            for _ in 0..8 {
                match stream.try_read_nonblocking(&mut tmp) {
                    Ok(Some(0)) => {
                        fatal_err = Some(Cow::Borrowed("host closed connection"));
                        break;
                    }
                    Ok(Some(n)) => rx_buf.extend_from_slice(&tmp[..n]),
                    Ok(None) => break,
                    Err(e) => {
                        fatal_err = Some(Cow::Borrowed(e));
                        break;
                    }
                }
            }

            // Parse complete sealed TCP control frames in place with a single trailing consume.
            let mut cursor = 0usize;
            while fatal_err.is_none() && rx_buf.len().saturating_sub(cursor) >= 4 {
                let frame_len = u32::from_le_bytes([
                    rx_buf[cursor],
                    rx_buf[cursor + 1],
                    rx_buf[cursor + 2],
                    rx_buf[cursor + 3],
                ]) as usize;
                if frame_len == 0 || frame_len > MAX_CONTROL_LEN {
                    fatal_err = Some(Cow::Borrowed("invalid control packet length"));
                    break;
                }
                if rx_buf.len().saturating_sub(cursor + 4) < frame_len {
                    break;
                }
                let record = &mut rx_buf[cursor + 4..cursor + 4 + frame_len];
                cursor += 4 + frame_len;
                match tcp_rx.open(record) {
                    Err(_) => {
                        fatal_err = Some(Cow::Borrowed("control channel decrypt error"));
                        break;
                    }
                    Ok(content) => {
                        if content.first().copied() != Some(KIND_CONTROL) {
                            continue;
                        }
                        if let Some(ev) = decode_host_control(&content[1..]) {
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
                                    *awaiting_approval = requires_approval;
                                    let mut msg = String::with_capacity(host_name.len() + 36);
                                    if requires_approval {
                                        write_crandesk_approve_status_into(&mut msg, &host_name);
                                    } else {
                                        write_crandesk_connected_status_into(&mut msg, &host_name);
                                    }
                                    new_status = Some(msg);
                                    ui_dirty = true;
                                }
                                HostControlEvent::SessionReady { .. } => {
                                    *ready = true;
                                    *awaiting_approval = false;
                                    let hname = sess.host_name.as_str();
                                    let mut msg = String::with_capacity(hname.len() + 24);
                                    write_crandesk_streaming_status_into(&mut msg, hname);
                                    new_status = Some(msg);
                                    // Immediately probe host UDP endpoint and request keyframe + viewport size.
                                    sess.probe_seq = sess.probe_seq.wrapping_add(1);
                                    let probe = encode_probe(sess.probe_seq, 0, now);
                                    enqueue_sealed_datagram(
                                        &mut pbuf,
                                        udp_tx,
                                        &mut pending_udp,
                                        &mut pkt_pool,
                                        &probe,
                                    );
                                    sess.last_probe_ns = now;
                                    let (vw, vh) = crandesk_clamp_viewport(
                                        win_w,
                                        win_h,
                                        HEADER_H,
                                        VIEWER_HEADER_H,
                                    );
                                    sess.last_viewport_sent = (vw, vh);
                                    encode_viewport_size_into(vw, vh, &mut wire_scratch);
                                    enqueue_sealed_control(
                                        &mut pbuf,
                                        tcp_tx,
                                        &mut pending_tcp,
                                        &mut pkt_pool,
                                        &wire_scratch,
                                    );
                                    enqueue_sealed_control(
                                        &mut pbuf,
                                        tcp_tx,
                                        &mut pending_tcp,
                                        &mut pkt_pool,
                                        &[7],
                                    );
                                    ui_dirty = true;
                                }
                                HostControlEvent::Rejected { reason } => {
                                    let mut msg = String::with_capacity(reason.len() + 28);
                                    write_crandesk_prefixed_status_into(
                                        &mut msg,
                                        "Host rejected connection: ",
                                        &reason,
                                    );
                                    fatal_err = Some(Cow::Owned(msg));
                                    break;
                                }
                                HostControlEvent::Displays(displays) => {
                                    if let Some(d) = displays.first() {
                                        sess.display_w = d.width.max(1);
                                        sess.display_h = d.height.max(1);
                                        ui_dirty = true;
                                    }
                                }
                                HostControlEvent::Ping { seq, t0_ns } => {
                                    encode_pong_into(
                                        seq,
                                        t0_ns,
                                        now,
                                        cpu::now_nanos(),
                                        &mut wire_scratch,
                                    );
                                    enqueue_sealed_control(
                                        &mut pbuf,
                                        tcp_tx,
                                        &mut pending_tcp,
                                        &mut pkt_pool,
                                        &wire_scratch,
                                    );
                                }
                                HostControlEvent::Bye => {
                                    fatal_err = Some(Cow::Borrowed("Host ended session"));
                                    break;
                                }
                                HostControlEvent::Other(_) => {}
                            }
                        }
                    }
                }
            }
            if cursor >= rx_buf.len() {
                rx_buf.clear();
                if rx_buf.capacity() > 64 * 1024 {
                    rx_buf.shrink_to(64 * 1024);
                }
            } else if cursor > 0 {
                rx_buf.drain(..cursor);
            }

            if fatal_err.is_none() && *ready {
                // Periodically probe host UDP path so host knows our UDP port & tracks RTT.
                if now.saturating_sub(sess.last_probe_ns) >= PROBE_INTERVAL_NS {
                    sess.probe_seq = sess.probe_seq.wrapping_add(1);
                    let probe = encode_probe(sess.probe_seq, 0, now);
                    enqueue_sealed_datagram(
                        &mut pbuf,
                        udp_tx,
                        &mut pending_udp,
                        &mut pkt_pool,
                        &probe,
                    );
                    sess.last_probe_ns = now;
                }

                // Update remote viewport hint when CranDesk window is resized.
                let cur_vp = crandesk_clamp_viewport(win_w, win_h, HEADER_H, VIEWER_HEADER_H);
                if cur_vp != sess.last_viewport_sent {
                    sess.last_viewport_sent = cur_vp;
                    encode_viewport_size_into(cur_vp.0, cur_vp.1, &mut wire_scratch);
                    enqueue_sealed_control(
                        &mut pbuf,
                        tcp_tx,
                        &mut pending_tcp,
                        &mut pkt_pool,
                        &wire_scratch,
                    );
                }

                // Forward queued user inputs over sealed UDP (plus ReliableInput over TCP for
                // discrete clicks/key transitions so nothing ever sticks).
                while let Some((action, reliable)) = pending_inputs.pop_front() {
                    sess.input_seq = sess.input_seq.wrapping_add(1);
                    encode_input_datagram_into(sess.input_seq, now, &action, &mut wire_scratch);
                    enqueue_sealed_datagram(
                        &mut pbuf,
                        udp_tx,
                        &mut pending_udp,
                        &mut pkt_pool,
                        &wire_scratch,
                    );
                    if reliable {
                        encode_reliable_input_into(sess.input_seq, now, &action, &mut wire_scratch);
                        enqueue_sealed_control(
                            &mut pbuf,
                            tcp_tx,
                            &mut pending_tcp,
                            &mut pkt_pool,
                            &wire_scratch,
                        );
                    }
                }

                // Drain incoming sealed UDP media datagrams (Tiles, Cursor, ProbeAck).
                if let Some(sub) = sess.media_udp_sub {
                    udp_rx_scratch.clear();
                    net::drain_udp(sub, &mut udp_rx_scratch);
                    let mut saw_frame_end = false;
                    let mut tile_error = false;
                    for mut dg in udp_rx_scratch.drain(..) {
                        let Ok(content) = udp_rx.open(&mut dg.payload) else {
                            continue;
                        };
                        if content.len() < 2 || content[0] != KIND_DATAGRAM {
                            continue;
                        }
                        let inner = &content[1..];
                        match inner[0] {
                            KIND_PROBE_ACK => {
                                if let Some(ack) = decode_probe_ack(inner) {
                                    let rtt_ns = now.saturating_sub(ack.t0_ns);
                                    sess.rtt_us =
                                        Some((rtt_ns / 1_000).min(u32::MAX as u64) as u32);
                                    ui_dirty = true;
                                }
                            }
                            KIND_CURSOR => {
                                if let Some(c) = decode_cursor_pos(inner) {
                                    sess.cursor_x = c.x;
                                    sess.cursor_y = c.y;
                                    sess.cursor_visible = c.visible;
                                    ui_dirty = true;
                                }
                            }
                            KIND_TILE => match sess.tiles.push_tile_datagram(inner) {
                                Ok(Some(frame_end)) => {
                                    sess.bitmap_dirty = true;
                                    if frame_end {
                                        saw_frame_end = true;
                                    }
                                }
                                Ok(None) => {}
                                Err(_) => {
                                    tile_error = true;
                                }
                            },
                            _ => {}
                        }
                    }
                    if tile_error {
                        let fb_pkt = encode_feedback(0, true, 1);
                        enqueue_sealed_datagram(
                            &mut pbuf,
                            udp_tx,
                            &mut pending_udp,
                            &mut pkt_pool,
                            &fb_pkt,
                        );
                    }
                    if sess.bitmap_dirty
                        && sess.tiles.width > 0
                        && sess.tiles.height > 0
                        && (saw_frame_end
                            || now.saturating_sub(sess.last_bitmap_ns) >= BITMAP_MIN_INTERVAL_NS)
                        && let Ok(bmp) = ImageBitmap::from_rgba8(
                            sess.tiles.width,
                            sess.tiles.height,
                            sess.tiles.rgba.clone(),
                        )
                    {
                        sess.bitmap = Some(bmp);
                        sess.bitmap_dirty = false;
                        sess.last_bitmap_ns = now;
                        sess.frames_in_window = sess.frames_in_window.saturating_add(1);
                        if now.saturating_sub(sess.fps_window_ns) >= 1_000_000_000 {
                            sess.fps = sess.frames_in_window;
                            sess.frames_in_window = 0;
                            sess.fps_window_ns = now;
                        }
                        ui_dirty = true;
                    }
                }
            }

            if fatal_err.is_none()
                && let Err(e) = flush_tcp_tx(stream, &mut pending_tcp, &mut pkt_pool)
            {
                fatal_err = Some(Cow::Borrowed(e));
            }
        }
    }

    // Flush sealed UDP datagrams outside STATE lock directly from pending_udp and recycle buffers.
    if !pending_udp.is_empty() && fatal_err.is_none() {
        let _ = net::udp_send_batch(
            None,
            sess.peer_ip,
            None,
            sess.media_udp_port,
            sess.peer_port,
            &pending_udp,
        );
    }
    for buf in pending_udp.drain(..) {
        pkt_pool.recycle(buf);
    }

    if let Some(err) = fatal_err {
        if let Some(sub) = sess.media_udp_sub.take() {
            let _ = net::unsubscribe_udp(sub);
        }
        let mut st = STATE.lock();
        assign_str_reusing_capacity(&mut st.status, &err);
        st.pending_inputs.clear();
        while let Some(buf) = st.pending_tcp_tx.pop_front() {
            pkt_pool.recycle(buf);
        }
        while let Some(buf) = pending_tcp.pop_front() {
            pkt_pool.recycle(buf);
        }
        for buf in st.pending_udp_tx.drain(..) {
            pkt_pool.recycle(buf);
        }
        st.pkt_pool = pkt_pool;
        st.wire_scratch = wire_scratch;
        st.pbuf = Some(pbuf);
        st.udp_rx_scratch = udp_rx_scratch;
        bump_rev();
        return;
    }

    {
        let mut st = STATE.lock();
        if let Some(msg) = new_status {
            st.status = msg;
        }
        st.session = Some(sess);
        st.pending_tcp_tx = pending_tcp;
        st.pending_udp_tx = pending_udp;
        st.pkt_pool = pkt_pool;
        st.wire_scratch = wire_scratch;
        st.pbuf = Some(pbuf);
        st.udp_rx_scratch = udp_rx_scratch;
        // Preserve any new inputs queued during this poll while placing leftovers back.
        for item in pending_inputs.into_iter().rev() {
            st.pending_inputs.push_front(item);
        }
    }
    if ui_dirty {
        bump_rev();
    }
}
