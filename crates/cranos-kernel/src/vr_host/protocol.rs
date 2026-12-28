use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    StackOrSpillWriter, with_display_prefixed, write_vr_pair_toast_into,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranos_runtime::vr_presentation::GamePredictor;
use cranvr_host_core::bitrate;
use cranvr_host_core::game_pace::GamePacer;
use cranvr_host_core::hand_controller;
use cranvr_proto::discovery::{Answer, DEFAULT_PORT};
use cranvr_proto::identity::format_code;
use cranvr_proto::media::DEFAULT_SHARD_LEN;
use cranvr_proto::message::{
    ClientCaps, ClientCaptureCommand, ClientDatagram, ClientMsg, DESKTOP_STREAM, DisplayInfo,
    DisplayList, Focus, HostDatagram, HostMsg, Pong, RejectReason, StreamParams, window_stream,
};
use cranvr_proto::session::{HostSessionCore, HostSessionEvent, SessionMediaMode};

use crate::desktop_bridge::{self};
use crate::net::{CRANVR_MEDIA_PORT, CRANVR_PORT, IfaceId, UdpDatagram};
use crate::vr_menu::{self};
use crate::{cpu, fb, kprintln, vr_runtime};

use super::helpers::*;
use super::state::*;

impl VrHostState {
    pub(super) fn handle_discovery_udp_ipv4(
        &mut self,
        iface: IfaceId,
        src_ip: [u8; 4],
        src_mac: [u8; 6],
        src_port: u16,
        payload: &[u8],
        outbox: &mut Ipv4Outbox,
    ) {
        let Some(reply) =
            Answer::reply_to(payload, DEFAULT_PORT, self.fingerprint(), HOST_DISPLAY_NAME)
        else {
            return;
        };
        self.discovery_replies = self.discovery_replies.wrapping_add(1);
        if let Some(sess) = self.session.as_mut() {
            sess.discovery_replies_session = sess.discovery_replies_session.wrapping_add(1);
        }
        outbox.push_udp_owned(iface, src_ip, Some(src_mac), CRANVR_PORT, src_port, reply);
    }

    pub(super) fn handle_discovery_udp_usb(
        &mut self,
        src_ip: [u8; 16],
        src_mac: [u8; 6],
        src_port: u16,
        payload: &[u8],
    ) {
        let Some(reply) =
            Answer::reply_to(payload, DEFAULT_PORT, self.fingerprint(), HOST_DISPLAY_NAME)
        else {
            return;
        };
        self.discovery_replies = self.discovery_replies.wrapping_add(1);
        self.send_usb_udp(src_ip, src_mac, CRANVR_PORT, src_port, &[reply]);
    }

    pub(super) fn accept_transport_conn(
        &mut self,
        transport: PeerTransport,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        if self.session.is_some() {
            kprintln!(
                "[vr] rejecting extra {} connection while session active",
                transport.label()
            );
            let mut rejector = HostSessionCore::new(self.identity_clone(), true);
            let mut out = core::mem::take(&mut self.tcp_scratch);
            out.clear();
            rejector.reject(RejectReason::Busy, &mut out);
            self.emit_tcp_slice_to_peer(transport, &out, now_ns, outbox);
            self.reclaim_tcp_scratch(out);
            self.close_peer(transport, now_ns, outbox);
            return;
        }
        kprintln!("[vr] accepted {} TCP control connection", transport.label());
        self.session = Some(ActiveSession::new(transport, self.identity_clone()));
    }

    pub(super) fn feed_session_tcp(
        &mut self,
        transport_match: impl Fn(PeerTransport) -> bool,
        bytes: &[u8],
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let matches = self
            .session
            .as_ref()
            .is_some_and(|s| transport_match(s.transport));
        if !matches {
            return;
        }
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let (transport, events_res) = {
            let sess = self.session.as_mut().expect("checked");
            let tr = sess.transport;
            let res = sess.core.feed_tcp(bytes, &mut out_tcp);
            (tr, res)
        };
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        match events_res {
            Ok(events) => {
                for ev in events {
                    self.handle_session_event(ev, now_ns, outbox);
                    if self.session.is_none() {
                        break;
                    }
                }
            }
            Err(err) => {
                with_display_prefixed::<192, _, _>("protocol error: ", &err, |reason| {
                    self.teardown_session(reason, now_ns, outbox);
                });
            }
        }
    }

    pub(super) fn feed_session_udp_ipv4(
        &mut self,
        dgram: UdpDatagram,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let UdpDatagram {
            iface,
            src_ip,
            src_mac,
            src_port,
            mut payload,
            ..
        } = dgram;
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let ev = {
            let Some(sess) = self.session.as_mut() else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            let PeerTransport::Ipv4 {
                iface: sess_iface,
                peer_ip,
                ..
            } = sess.transport
            else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            if sess_iface != iface || peer_ip != src_ip {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            }
            let ev = match sess.core.feed_udp(&mut payload, &mut out_tcp) {
                Ok(ev) => ev,
                Err(_) => {
                    self.reclaim_tcp_scratch(out_tcp);
                    return;
                }
            };
            if let PeerTransport::Ipv4 {
                peer_mac: pm,
                udp_port,
                ..
            } = &mut sess.transport
            {
                *pm = src_mac;
                *udp_port = Some(src_port);
            }
            (sess.transport, ev)
        };
        let (transport, ev) = ev;
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        if let Some(event) = ev {
            self.handle_session_event(event, now_ns, outbox);
        }
    }

    pub(super) fn feed_session_udp_usb(
        &mut self,
        src_ip: [u8; 16],
        src_mac: [u8; 6],
        src_port: u16,
        mut payload: Vec<u8>,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let ev = {
            let Some(sess) = self.session.as_mut() else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            let PeerTransport::UsbIpv6 { peer_ip, .. } = sess.transport else {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            };
            if peer_ip != src_ip {
                self.reclaim_tcp_scratch(out_tcp);
                return;
            }
            let ev = match sess.core.feed_udp(&mut payload, &mut out_tcp) {
                Ok(ev) => ev,
                Err(_) => {
                    self.reclaim_tcp_scratch(out_tcp);
                    return;
                }
            };
            if let PeerTransport::UsbIpv6 {
                peer_mac: pm,
                udp_port,
                ..
            } = &mut sess.transport
            {
                *pm = src_mac;
                *udp_port = Some(src_port);
            }
            (sess.transport, ev)
        };
        let (transport, ev) = ev;
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        if let Some(event) = ev {
            self.handle_session_event(event, now_ns, outbox);
        }
    }

    pub(super) fn accept_authenticated_session(
        &mut self,
        caps: ClientCaps,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let active_prefs = self.effective_stream_prefs();
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let Some(sess) = self.session.as_mut() else {
            self.reclaim_tcp_scratch(out_tcp);
            return;
        };
        let transport = sess.transport;
        let is_cable = transport.is_cable() || caps.cable;
        let stream = match negotiate_stream(active_prefs, &caps, is_cable) {
            Ok(s) => s,
            Err(reason) => {
                sess.core.reject(reason, &mut out_tcp);
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
                self.teardown_session("negotiation rejected", now_ns, outbox);
                return;
            }
        };
        let (mode, shard_len) = if caps.tcp_only {
            (SessionMediaMode::Tcp, HYBRID_TCP_SHARD_LEN)
        } else if transport.is_cable() {
            (
                SessionMediaMode::Hybrid {
                    udp_port: CRANVR_MEDIA_PORT,
                },
                HYBRID_TCP_SHARD_LEN,
            )
        } else {
            (
                SessionMediaMode::Udp {
                    udp_port: CRANVR_MEDIA_PORT,
                },
                DEFAULT_SHARD_LEN,
            )
        };
        let media_ready_now = match sess
            .core
            .accept(stream.clone(), mode, shard_len, &mut out_tcp)
        {
            Ok(ready) => ready,
            Err(err) => {
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
                with_display_prefixed::<192, _, _>("accept failed: ", &err, |reason| {
                    self.teardown_session(reason, now_ns, outbox);
                });
                return;
            }
        };
        kprintln!(
            "[vr] accepted '{}' over {} (mode={:?}, shard={}B)",
            caps.name,
            transport.label(),
            mode,
            shard_len
        );
        sess.caps = Some(caps);
        sess.stream = Some(stream);
        sess.pending_approval = None;
        sess.displays.restart(now_ns);
        sess.eyes.restart(now_ns);
        self.sessions_accepted = self.sessions_accepted.wrapping_add(1);
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        if media_ready_now {
            self.on_media_ready(now_ns, outbox);
        }
    }

    pub(super) fn on_media_ready(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let active_prefs = self.effective_stream_prefs();
        vr_menu::sync_audio_config_to_settings(&crate::audio::config(), &mut self.vr_settings);
        let Some(sess) = self.session.as_mut() else {
            return;
        };
        let transport = sess.transport;
        if sess.desktop_grant_id.is_none() {
            sess.desktop_grant_id = Some(desktop_bridge::grant_host_desktop());
        }
        let mut reconciled_stream_update: Option<StreamParams> = None;
        if let Some(caps) = sess.caps.as_ref() {
            let is_cable = transport.is_cable() || caps.cable;
            if let Ok(desired) = negotiate_stream(active_prefs, caps, is_cable)
                && sess.stream.as_ref() != Some(&desired)
            {
                sess.stream = Some(desired.clone());
                reconciled_stream_update = Some(desired);
            }
            if let Some(stream) = sess.stream.clone() {
                let period_ns = (1_000_000_000.0 / f64::from(stream.refresh_hz.max(30.0))) as u64;
                sess.game_pacer = GamePacer::new_at_ns(period_ns, now_ns);
                sess.bitrate_ctrl = Some(bitrate::Control::new(
                    stream.bitrate_bps,
                    bitrate::start_for(stream.bitrate_bps, is_cable, stream.refresh_hz),
                    stream.refresh_hz,
                ));
                sess.ltr.reset();
                vr_runtime::on_session_connected(caps.clone(), stream);
            }
        }
        let (disp_w, disp_h) = fb::screen_dims();
        let display_list = DisplayList {
            displays: vec![DisplayInfo {
                stream: DESKTOP_STREAM,
                name: String::from("CranOS Display"),
                points: [disp_w.max(1), disp_h.max(1)],
                removable: false,
            }],
            can_add: false,
            notice: None,
        };
        let (game_runs, game_screen, tracking_wish, mic_wanted) = vr_runtime::initial_sync();
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        if let Some(updated) = reconciled_stream_update {
            let _ = sess
                .core
                .send_control(&HostMsg::StreamUpdate(updated), &mut out_tcp);
        }
        let _ = sess
            .core
            .send_control(&HostMsg::Displays(display_list), &mut out_tcp);
        let _ = sess
            .core
            .send_control(&HostMsg::GameRuns(game_runs), &mut out_tcp);
        if game_screen.is_some() {
            let _ = sess
                .core
                .send_control(&HostMsg::GameScreen(game_screen), &mut out_tcp);
        }
        let _ = sess
            .core
            .send_control(&HostMsg::TrackingWish(tracking_wish), &mut out_tcp);
        let _ = sess
            .core
            .send_control(&HostMsg::Microphone(mic_wanted), &mut out_tcp);
        let _ = sess.core.send_control(
            &HostMsg::Recording(sess.recording_state.clone()),
            &mut out_tcp,
        );
        let _ = sess.core.send_control(
            &HostMsg::Screenshot(sess.screenshot_state.clone()),
            &mut out_tcp,
        );
        let _ = sess
            .core
            .send_control(&HostMsg::Windows(Vec::new()), &mut out_tcp);

        let status_json = build_menu_status_json(sess);
        let _ = sess
            .core
            .send_control(&HostMsg::MenuStatus(status_json), &mut out_tcp);
        sess.capture_source = self.vr_settings.capture_source;
        sess.sync_headset_captures = self.vr_settings.sync_headset_captures;
        let menu_json = build_unified_menu_json(
            Some(sess),
            &self.vr_settings,
            &self.paired_keys,
            &self.recommend,
            &self.menu_log,
            self.log_watching,
            self.local_notice.as_deref(),
        );
        assign_str_reusing_capacity(&mut sess.last_menu_json, &menu_json);
        let _ = sess
            .core
            .send_control(&HostMsg::Menu(menu_json), &mut out_tcp);
        sess.last_menu_status_ns = now_ns;
        sess.last_window_sync_ns = now_ns;

        if sess.sync_headset_captures && sess.caps.as_ref().is_some_and(|c| c.media_sync) {
            let _ = sess.core.send_control(
                &HostMsg::ClientCapture(ClientCaptureCommand::SetAutoSync(true)),
                &mut out_tcp,
            );
        }
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        kprintln!(
            "[vr] MediaReady on {} (zero Linux active until desktop shown)",
            transport.label()
        );
    }

    pub(super) fn handle_session_event(
        &mut self,
        event: HostSessionEvent,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        match event {
            HostSessionEvent::Authenticated { client_key, caps } => {
                if self.paired_keys.contains(&client_key) {
                    self.accept_authenticated_session(caps, now_ns, outbox);
                } else {
                    let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                    out_tcp.clear();
                    let Some(sess) = self.session.as_mut() else {
                        self.reclaim_tcp_scratch(out_tcp);
                        return;
                    };
                    let transport = sess.transport;
                    sess.caps = Some(caps);
                    if let Err(err) = sess.core.start_approval(HOST_DISPLAY_NAME, &mut out_tcp) {
                        self.reclaim_tcp_scratch(out_tcp);
                        with_display_prefixed::<192, _, _>(
                            "approval start failed: ",
                            &err,
                            |reason| self.teardown_session(reason, now_ns, outbox),
                        );
                        return;
                    }
                    self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                    self.reclaim_tcp_scratch(out_tcp);
                }
            }
            HostSessionEvent::ApprovalCode { client_key, code } => {
                let formatted = format_code(code);
                if let Some(sess) = self.session.as_mut() {
                    let caps = sess.caps.clone().expect("caps present before approval");
                    sess.pending_approval = Some(PendingApproval {
                        client_key,
                        code,
                        caps,
                        requested_ns: now_ns,
                    });
                }
                let client_name = self
                    .session
                    .as_ref()
                    .and_then(|s| s.caps.as_ref().map(|c| c.name.as_str()))
                    .unwrap_or("Headset");
                let mut toast = StackOrSpillWriter::<192>::new();
                write_vr_pair_toast_into(&mut toast, client_name, &formatted);
                let toast_str = toast.as_str();
                kprintln!("[vr] {toast_str}");
                desktop_bridge::show_host_toast(toast_str);
            }
            HostSessionEvent::MediaReady => {
                self.on_media_ready(now_ns, outbox);
            }
            HostSessionEvent::Control(msg) => {
                self.handle_control_msg(msg, now_ns, outbox);
            }
            HostSessionEvent::Datagram(dg) => {
                self.handle_datagram(dg, now_ns, outbox);
            }
        }
    }

    pub(super) fn handle_control_msg(
        &mut self,
        msg: ClientMsg,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        match msg {
            ClientMsg::Bye => {
                self.teardown_session("client Bye", now_ns, outbox);
            }
            ClientMsg::RequestKeyFrame { stream, frame } => {
                if stream == 0 {
                    if vr_runtime::request_eye_recovery_at(now_ns, Some(frame))
                        && let Some(sess) = self.session.as_mut()
                    {
                        sess.idr_recoveries_total = sess.idr_recoveries_total.saturating_add(1);
                    }
                } else {
                    if stream == DESKTOP_STREAM {
                        self.desktop_idle_slept_seq = 0;
                    }
                    for ch in &mut self.channels {
                        if let ChannelPhase::Ready { cfg, force_idr, .. } = ch
                            && cfg.stream == stream
                        {
                            *force_idr = true;
                        }
                    }
                }
            }
            ClientMsg::Views(v) => vr_runtime::push_views(v),
            ClientMsg::Recenter(r) => vr_runtime::push_recenter(r),
            ClientMsg::Floor(y) => {
                if let Some(sess) = self.session.as_mut() {
                    sess.last_raw_floor_y = Some(y);
                }
                vr_runtime::push_floor(crate::system_config::apply_vr_floor(y));
            }
            ClientMsg::TrackingOffer(f) => vr_runtime::push_tracking_offer(f),
            ClientMsg::Focus(focus) => {
                vr_runtime::push_focus(focus);
                if focus == Focus::Focused {
                    vr_runtime::request_mandatory_eye_keyframe();
                    self.desktop_idle_slept_seq = 0;
                    for ch in &mut self.channels {
                        if let ChannelPhase::Ready { force_idr, .. } = ch {
                            *force_idr = true;
                        }
                    }
                } else if let Some(sess) = self.session.as_mut() {
                    sess.game_predictor.reset();
                }
                if focus == Focus::Hidden
                    && let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id)
                {
                    let _ = desktop_bridge::release_inputs(grant);
                }
            }
            ClientMsg::Display(req) => {
                // Bare-metal CranOS exposes its physical GOP framebuffer as a single primary panel.
                let notice = match req {
                    cranvr_proto::message::DisplayRequest::Add => Some(String::from(
                        "CranOS exposes its primary bare-metal display.",
                    )),
                    cranvr_proto::message::DisplayRequest::Remove { .. } => Some(String::from(
                        "The primary CranOS display cannot be removed.",
                    )),
                };
                if self.session.is_some() {
                    let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                    out_tcp.clear();
                    let transport = {
                        let sess = self.session.as_mut().expect("checked");
                        let (disp_w, disp_h) = fb::screen_dims();
                        let list = DisplayList {
                            displays: vec![DisplayInfo {
                                stream: DESKTOP_STREAM,
                                name: String::from("CranOS Display"),
                                points: [disp_w.max(1), disp_h.max(1)],
                                removable: false,
                            }],
                            can_add: false,
                            notice,
                        };
                        let _ = sess
                            .core
                            .send_control(&HostMsg::Displays(list), &mut out_tcp);
                        sess.transport
                    };
                    self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                    self.reclaim_tcp_scratch(out_tcp);
                }
            }
            ClientMsg::DisplayWish { stream, wish } => {
                self.handle_display_wish(stream, wish, now_ns, outbox);
            }
            ClientMsg::KeyText(text) => {
                if let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) {
                    let _ = desktop_bridge::inject_key_text(grant, &text);
                }
            }
            ClientMsg::Key { code, modifiers } => {
                if let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) {
                    let _ = desktop_bridge::inject_key(
                        grant,
                        keycode_to_u16(code),
                        modifiers_to_u8(modifiers),
                    );
                }
            }
            ClientMsg::Window(req) => {
                self.handle_window_request(req, now_ns, outbox);
            }
            ClientMsg::ScreenCutout(req) => {
                self.handle_screen_cutout(req, now_ns, outbox);
            }
            ClientMsg::Console(raw) => {
                self.handle_console_request(&raw, now_ns, outbox);
            }
            ClientMsg::ClientCapture(ev) => {
                self.handle_client_capture_event(ev, now_ns, outbox);
            }
            ClientMsg::HeadsetPage(_) | ClientMsg::Hello(_) | ClientMsg::PairNonce(_) => {}
        }
    }

    pub(super) fn handle_datagram(
        &mut self,
        dg: ClientDatagram,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        match dg {
            ClientDatagram::Ping(ping) => {
                let pong = HostDatagram::Pong(Pong {
                    id: ping.id,
                    ping_sent: ping.sent,
                    received: now_ns,
                    sent: cpu::now_nanos(),
                });
                self.send_host_datagram(&pong, now_ns, outbox);
            }
            ClientDatagram::Loss(report) => {
                if let Some(sess) = self.session.as_mut() {
                    sess.parity.on_report(&report);
                    sess.sec_missed = sess.sec_missed.saturating_add(report.units_lost);
                }
            }
            ClientDatagram::Tracking(mut t) => {
                let predict_poses = self.effective_stream_prefs().predict_poses;
                if let Some(sess) = self.session.as_mut() {
                    // Shared macOS/CranOS hand-tracking -> controller fallback when controllers
                    // are idle and fresh hand joints (< 250 ms) are tracked.
                    const HAND_STALE_NS: u64 = 250_000_000;
                    if let Some((hands_ns, ref hands)) = sess.latest_hands
                        && now_ns.saturating_sub(hands_ns) <= HAND_STALE_NS
                    {
                        let head_pose = wire_motion_to_core(&t.head).pose;
                        let mut synthesized = false;
                        if t.left_grip.is_none()
                            && let Some(ref lh) = hands.left
                            && let Ok(joints) = lh.joints()
                        {
                            let hc = hand_controller::controller(
                                true,
                                &wire_motion_to_core(&lh.root),
                                &joints,
                                Some(&head_pose),
                            );
                            t.left_grip = Some(core_motion_to_wire(&hc.grip));
                            t.left_aim = Some(core_motion_to_wire(&hc.aim));
                            synthesized = true;
                        }
                        if t.right_grip.is_none()
                            && let Some(ref rh) = hands.right
                            && let Ok(joints) = rh.joints()
                        {
                            let hc = hand_controller::controller(
                                false,
                                &wire_motion_to_core(&rh.root),
                                &joints,
                                Some(&head_pose),
                            );
                            t.right_grip = Some(core_motion_to_wire(&hc.grip));
                            t.right_aim = Some(core_motion_to_wire(&hc.aim));
                            synthesized = true;
                        }
                        if synthesized {
                            sess.hand_fallback_frames = sess.hand_fallback_frames.saturating_add(1);
                        }
                    }
                    sess.game_horizon
                        .note_tracking_sample(t.sample_time, t.display_time);
                    if predict_poses && vr_runtime::is_game_running() {
                        let horizon_s = sess.game_horizon.median_seconds().unwrap_or(0.0);
                        if horizon_s > 0.0 {
                            t.head = pose_to_motion(GamePredictor::predict_head(
                                &motion_to_pose(&t.head),
                                horizon_s,
                            ));
                        }
                        predict_hand(
                            &mut sess.game_predictor,
                            0,
                            t.display_time,
                            horizon_s,
                            &mut t.left_grip,
                            &mut t.left_aim,
                        );
                        predict_hand(
                            &mut sess.game_predictor,
                            1,
                            t.display_time,
                            horizon_s,
                            &mut t.right_grip,
                            &mut t.right_aim,
                        );
                    }
                }
                vr_runtime::push_tracking(t);
            }
            ClientDatagram::FrameTiming(ft) => {
                if ft.stream == 0
                    && vr_runtime::is_game_running()
                    && let Some(sess) = self.session.as_mut()
                {
                    sess.timing.record(
                        ft.received,
                        ft.decode_end,
                        ft.display_time,
                        ft.tracking_sample,
                    );
                    sess.game_horizon
                        .on_frame_shown(ft.tracking_sample, ft.display_time);
                    sess.ltr.on_frame_confirmed(ft.frame);
                    vr_runtime::confirm_eye_frame(ft.frame);
                    sess.sec_frames = sess.sec_frames.saturating_add(1);
                    if ft.picked > ft.display_time || ft.decode_end > ft.display_time {
                        sess.sec_missed = sess.sec_missed.saturating_add(1);
                    }
                    let rx_to_dec_ms =
                        ft.decode_end.saturating_sub(ft.received) as f64 / 1_000_000.0;
                    if rx_to_dec_ms.is_finite() && (0.0..=500.0).contains(&rx_to_dec_ms) {
                        sess.sec_network_ms_sum += rx_to_dec_ms;
                        sess.sec_network_ms_n = sess.sec_network_ms_n.saturating_add(1);
                    }
                }
            }
            ClientDatagram::InputHold(ih) => vr_runtime::push_input_hold(ih),
            ClientDatagram::Microphone(mic) => {
                crate::audio::push_mic_pcm(&mic.pcm);
                vr_runtime::push_microphone(mic);
            }
            ClientDatagram::DisplayMouse { stream, mouse } => {
                let Some(sess) = self.session.as_mut() else {
                    return;
                };
                if let Some(slot) = sess.last_mouse_seq.get_mut(usize::from(stream)) {
                    if let Some(prev) = *slot
                        && (mouse.seq.wrapping_sub(prev) as i32) <= 0
                    {
                        return;
                    }
                    *slot = Some(mouse.seq);
                }
                let Some(grant) = sess.desktop_grant_id else {
                    return;
                };
                if stream == DESKTOP_STREAM {
                    let (hit, u, v) = match mouse.hit {
                        Some([u, v]) => (true, u, v),
                        None => (false, 0.0, 0.0),
                    };
                    let _ = desktop_bridge::inject_mouse(
                        grant,
                        hit,
                        u,
                        v,
                        mouse.buttons,
                        mouse.scroll[1],
                    );
                } else if let Some(lifted) = sess
                    .lifted
                    .iter()
                    .find(|l| window_stream(l.slot as u8) == stream)
                {
                    if lifted.is_host_window {
                        if let Some([lu, lv]) = mouse.hit {
                            let _ = desktop_bridge::inject_window_pointer(
                                grant,
                                lifted.window_id,
                                lifted.layout_gen,
                                lu.clamp(0.0, 1.0),
                                lv.clamp(0.0, 1.0),
                                mouse.buttons,
                                mouse.scroll[1],
                            );
                        } else {
                            let _ = desktop_bridge::release_window_pointer(grant, lifted.window_id);
                        }
                    } else {
                        let (hit, u, v) = match mouse.hit {
                            Some([lu, lv]) => {
                                let [u0, v0, u1, v1] = lifted.bounds_uv;
                                (
                                    true,
                                    u0 + lu.clamp(0.0, 1.0) * (u1 - u0),
                                    v0 + lv.clamp(0.0, 1.0) * (v1 - v0),
                                )
                            }
                            None => (false, 0.0, 0.0),
                        };
                        if hit && mouse.buttons != 0 && !crate::live_window::has_grabbing_v2_popup()
                        {
                            let _ = desktop_bridge::focus_window(grant, lifted.window_id);
                        }
                        let _ = desktop_bridge::inject_mouse(
                            grant,
                            hit,
                            u,
                            v,
                            mouse.buttons,
                            mouse.scroll[1],
                        );
                    }
                }
            }
            ClientDatagram::Hands(hands) => {
                if let Some(sess) = self.session.as_mut() {
                    sess.latest_hands = Some((now_ns, hands));
                }
            }
            ClientDatagram::Hello { .. }
            | ClientDatagram::Pong(_)
            | ClientDatagram::Body(_)
            | ClientDatagram::Face(_)
            | ClientDatagram::Eyes(_) => {}
        }
    }

    pub(super) fn send_host_datagram(
        &mut self,
        dg: &HostDatagram,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut udp_arena = core::mem::take(&mut self.udp_arena);
        udp_arena.clear();
        let transport = {
            let Some(sess) = self.session.as_mut() else {
                self.tcp_scratch = out_tcp;
                self.udp_arena = udp_arena;
                return;
            };
            if sess
                .core
                .send_datagram(dg, &mut out_tcp, |raw| udp_arena.push(raw))
                .is_err()
            {
                self.tcp_scratch = out_tcp;
                self.udp_arena = udp_arena;
                return;
            }
            sess.transport
        };
        self.emit_udp_arena_to_peer(transport, &udp_arena, outbox);
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        udp_arena.clear_bounded(256 * 1024, 512);
        self.udp_arena = udp_arena;
        self.reclaim_tcp_scratch(out_tcp);
    }
}
