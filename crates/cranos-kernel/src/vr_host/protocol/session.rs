use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    StackOrSpillWriter, with_display_prefixed, write_vr_pair_toast_into,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranvr_host_core::bitrate;
use cranvr_host_core::game_pace::GamePacer;
use cranvr_proto::identity::format_code;
use cranvr_proto::media::DEFAULT_SHARD_LEN;
use cranvr_proto::message::{
    ClientCaps, ClientCaptureCommand, DESKTOP_STREAM, DisplayInfo, DisplayList, HostMsg,
    StreamParams,
};
use cranvr_proto::session::{HostSessionEvent, SessionMediaMode};

use crate::desktop_bridge;
use crate::net::CRANVR_MEDIA_PORT;
use crate::vr_menu;
use crate::{fb, kprintln, vr_runtime};

use super::super::helpers::*;
use super::super::state::*;

impl VrHostState {
    pub(in crate::vr_host) fn accept_authenticated_session(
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

    pub(in crate::vr_host) fn on_media_ready(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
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
}
