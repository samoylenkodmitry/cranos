use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::task::{Context, Poll, Waker};

use cranos_runtime::crandesk_wire::{TileReceiver, encode_bye, make_preamble};
use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::SharedArcStrSlot;
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    write_crandesk_auth_status_into, write_crandesk_connecting_status_into,
    write_crandesk_prefixed_status_into,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranos_runtime::vr_host_hotpath::ByteBufPool;
use cranvr_proto::wire::{KIND_CONTROL, PacketBuf};

use crate::cpu;
use crate::crandesk_app::state::{
    ConnectFut, MEDIA_PORT_BASE, STATE, SessionPhase, ViewerSession, bump_rev,
};
use crate::net::{self, AsyncTcpStream};

use super::active::poll_active;
use super::handshake::{poll_host_hello, poll_preamble};
use super::packet::PollScratch;

pub(in crate::crandesk_app) fn tear_down_session(status_msg: Option<Cow<'static, str>>) {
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

pub(in crate::crandesk_app) fn start_connect(ip: [u8; 4], port: u16, name: String) {
    tear_down_session(None);
    let local_port = {
        let mut st = STATE.lock();
        let p = MEDIA_PORT_BASE.wrapping_add(st.media_port_cursor % 100);
        st.media_port_cursor = st.media_port_cursor.wrapping_add(1);
        p
    };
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

pub(in crate::crandesk_app) fn poll_session() {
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
    let (mut sess, mut io) = {
        let mut st = STATE.lock();
        let Some(sess) = st.session.take() else {
            return;
        };
        let mut pool = ByteBufPool::new(128, 8192);
        core::mem::swap(&mut pool, &mut st.pkt_pool);
        (
            sess,
            PollScratch {
                pending_tcp: core::mem::take(&mut st.pending_tcp_tx),
                pending_udp: core::mem::take(&mut st.pending_udp_tx),
                pending_inputs: core::mem::take(&mut st.pending_inputs),
                udp_rx_scratch: core::mem::take(&mut st.udp_rx_scratch),
                pkt_pool: pool,
                wire_scratch: core::mem::take(&mut st.wire_scratch),
                pbuf: st.pbuf.take().unwrap_or_default(),
                win_w: st.window_w,
                win_h: st.window_h,
                now: cpu::now_nanos(),
                ui_dirty: false,
                new_status: None,
                fatal_err: None,
            },
        )
    };

    match &sess.phase {
        SessionPhase::Connecting => {}
        SessionPhase::HandshakePreamble { .. } => poll_preamble(&mut sess, &mut io),
        SessionPhase::HandshakeHostHello { .. } => poll_host_hello(&mut sess, &mut io),
        SessionPhase::Active(_) => {
            let phase = core::mem::replace(&mut sess.phase, SessionPhase::Connecting);
            if let SessionPhase::Active(mut active) = phase {
                poll_active(&mut sess, &mut active, &mut io);
                sess.phase = SessionPhase::Active(active);
            }
        }
    }

    // Flush sealed UDP datagrams outside STATE lock directly from pending_udp and recycle buffers.
    if !io.pending_udp.is_empty() && io.fatal_err.is_none() {
        let _ = net::udp_send_batch(
            None,
            sess.peer_ip,
            None,
            sess.media_udp_port,
            sess.peer_port,
            &io.pending_udp,
        );
    }
    for buf in io.pending_udp.drain(..) {
        io.pkt_pool.recycle(buf);
    }

    if let Some(err) = io.fatal_err {
        if let Some(sub) = sess.media_udp_sub.take() {
            let _ = net::unsubscribe_udp(sub);
        }
        let mut st = STATE.lock();
        assign_str_reusing_capacity(&mut st.status, &err);
        st.pending_inputs.clear();
        while let Some(buf) = st.pending_tcp_tx.pop_front() {
            io.pkt_pool.recycle(buf);
        }
        while let Some(buf) = io.pending_tcp.pop_front() {
            io.pkt_pool.recycle(buf);
        }
        for buf in st.pending_udp_tx.drain(..) {
            io.pkt_pool.recycle(buf);
        }
        st.pkt_pool = io.pkt_pool;
        st.wire_scratch = io.wire_scratch;
        st.pbuf = Some(io.pbuf);
        st.udp_rx_scratch = io.udp_rx_scratch;
        bump_rev();
        return;
    }

    {
        let mut st = STATE.lock();
        if let Some(msg) = io.new_status {
            st.status = msg;
        }
        st.session = Some(sess);
        st.pending_tcp_tx = io.pending_tcp;
        st.pending_udp_tx = io.pending_udp;
        st.pkt_pool = io.pkt_pool;
        st.wire_scratch = io.wire_scratch;
        st.pbuf = Some(io.pbuf);
        st.udp_rx_scratch = io.udp_rx_scratch;
        // Preserve any new inputs queued during this poll while placing leftovers back.
        for item in io.pending_inputs.into_iter().rev() {
            st.pending_inputs.push_front(item);
        }
    }
    if io.ui_dirty {
        bump_rev();
    }
}
