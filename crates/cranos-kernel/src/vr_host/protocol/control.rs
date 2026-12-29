use alloc::string::String;
use alloc::vec;

use cranvr_proto::message::{ClientMsg, DESKTOP_STREAM, DisplayInfo, DisplayList, Focus, HostMsg};

use crate::desktop_bridge;
use crate::{fb, vr_runtime};

use super::super::helpers::*;
use super::super::state::*;

impl VrHostState {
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
}
