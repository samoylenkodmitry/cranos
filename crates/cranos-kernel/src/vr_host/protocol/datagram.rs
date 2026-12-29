use cranos_runtime::vr_presentation::GamePredictor;
use cranvr_host_core::hand_controller;
use cranvr_proto::message::{ClientDatagram, DESKTOP_STREAM, HostDatagram, Pong, window_stream};

use crate::desktop_bridge;
use crate::{cpu, vr_runtime};

use super::super::helpers::*;
use super::super::state::*;

impl VrHostState {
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
}
