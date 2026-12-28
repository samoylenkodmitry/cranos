use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::assign_vec_u8_reusing_capacity;
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    vr_cursor_should_send, vr_cursor_uv,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranvr_host_core::bitrate;
use cranvr_host_core::locate_window;
use cranvr_proto::message::{
    Cursor, DESKTOP_STREAM, HostDatagram, HostMsg, RejectReason, window_stream,
};

use crate::desktop_bridge;
use crate::vr_captures::RecordingTarget;
use crate::vr_menu;
use crate::{fb, kprintln, vr_runtime};

use super::super::helpers::*;
use super::super::state::*;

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
        let mut closed_len = 0usize;
        let transport = {
            let sess = self.session.as_mut().expect("checked");
            if let Some(updated) = outbound.eye_stream_update.take() {
                sess.stream = Some(updated.clone());
                let _ = sess
                    .core
                    .send_control(&HostMsg::StreamUpdate(updated), &mut out_tcp);
            }
            if let Some(runs) = outbound.game_runs.take() {
                sess.eyes.restart(now_ns);
                sess.timing.reset();
                sess.game_horizon.clear();
                sess.game_predictor.reset();
                sess.game_pacer.reset_at_ns(now_ns);
                sess.ltr.reset();
                if let Some(ctrl) = sess.bitrate_ctrl.as_mut() {
                    ctrl.hold();
                }
                let _ = sess
                    .core
                    .send_control(&HostMsg::GameRuns(runs), &mut out_tcp);
            }
            if let Some(screen) = outbound.game_screen.take() {
                let _ = sess
                    .core
                    .send_control(&HostMsg::GameScreen(screen), &mut out_tcp);
            }
            if let Some(wish) = outbound.tracking_wish.take() {
                let _ = sess
                    .core
                    .send_control(&HostMsg::TrackingWish(wish), &mut out_tcp);
            }
            if let Some(mic) = outbound.mic_wanted.take() {
                let _ = sess
                    .core
                    .send_control(&HostMsg::Microphone(mic), &mut out_tcp);
            }
            if let Some((codec, config)) = outbound.eye_config.take() {
                assign_vec_u8_reusing_capacity(&mut sess.eye_config_bytes, &config);
                let _ = sess.core.send_control(
                    &HostMsg::DecoderConfig {
                        stream: 0,
                        codec,
                        config,
                    },
                    &mut out_tcp,
                );
            }
            for eye in outbound.eye_frames.drain(..) {
                // Never discard an already-encoded NVENC eye P-frame on sub-ms delivery jitter:
                // dropping a P-frame breaks the GOP, triggers an IDR storm, and halves bitrate.
                // Capture/encoder pacing runs on the producer; track send timing cleanly here.
                sess.game_pacer.spend_at_ns(now_ns);
                sess.sec_sent = sess.sec_sent.saturating_add(1);
                sess.ltr
                    .note_sent_ns(eye.meta.frame, i64::from(eye.meta.frame), now_ns);
                if eye.meta.tracking_sample != 0 {
                    sess.game_horizon
                        .note_eye_frame_sent(eye.meta.tracking_sample);
                }
                if let Some(rec) = sess.active_recording.as_mut()
                    && rec.target == RecordingTarget::Stream(0)
                {
                    rec.push_video(now_ns, eye.meta.key, &sess.eye_config_bytes, &eye.bitstream);
                }
                let result = sess.core.send_unit(
                    &eye.meta,
                    &eye.bitstream,
                    &sess.parity,
                    &mut out_tcp,
                    |raw| udp_arena.push(raw),
                );
                if result.is_err() {
                    let _ = vr_runtime::request_eye_recovery_at(now_ns, Some(eye.meta.frame));
                }
                sess.eyes.record(result.ok().map(|stats| stats.bytes));
            }
            for hap in outbound.haptics.drain(..) {
                let _ = sess
                    .core
                    .send_datagram(&HostDatagram::Haptics(hap), &mut out_tcp, |raw| {
                        udp_arena.push(raw);
                    });
            }
            for aud in &mut outbound.audio {
                if let Some(rec) = sess.active_recording.as_mut() {
                    rec.push_audio(&aud.pcm);
                }
                let dg = HostDatagram::Audio(cranvr_proto::message::Audio {
                    sequence: aud.sequence,
                    host_time: aud.host_time,
                    pcm: core::mem::take(&mut aud.pcm),
                });
                let _ = sess.core.send_datagram(&dg, &mut out_tcp, |raw| {
                    udp_arena.push(raw);
                });
                if let HostDatagram::Audio(returned) = dg {
                    aud.pcm = returned.pcm;
                }
            }

            // 4. Lifted window live bounds/close tracking
            if !sess.lifted.is_empty()
                && now_ns.saturating_sub(sess.last_window_sync_ns) >= WINDOW_SYNC_INTERVAL_NS
                && let Some(grant) = sess.desktop_grant_id
                && let Ok(state) = desktop_bridge::state_snapshot(grant)
            {
                sess.last_window_sync_ns = now_ns;
                let disp = primary_display_rect(&state);
                let mut infos = core::mem::take(&mut self.window_infos_scratch);
                populate_window_infos_into(&state.windows, &mut infos);
                let mut changed = false;
                let mut idx = 0usize;
                while idx < sess.lifted.len() {
                    let win_id = sess.lifted[idx].window_id;
                    if let Some((win, _, clipped)) =
                        locate_window(&infos, win_id, &[disp], DESKTOP_STREAM)
                    {
                        let entry = &mut sess.lifted[idx];
                        if let Some(tw) = state.windows.iter().find(|w| w.window_id == win.id) {
                            entry.layout_gen = state.layout_gen;
                            entry.is_host_window = matches!(
                                tw.identity,
                                cranos_runtime::host_desktop::WindowIdentity::HostWindow(_)
                            );
                            entry.isolated_surface = tw.isolated_surface;
                        }
                        if entry.bounds_uv != clipped.bounds_uv
                            || entry.size_px != clipped.size_px
                            || entry.title != win.title
                        {
                            entry.bounds_uv = clipped.bounds_uv;
                            entry.size_px = clipped.size_px;
                            entry.points = clipped.points;
                            assign_str_reusing_capacity(&mut entry.title, &win.title);
                            changed = true;
                        }
                        idx += 1;
                    } else {
                        let entry = sess.lifted.remove(idx);
                        changed = true;
                        if closed_len < closed_slots.len() {
                            closed_slots[closed_len] = entry.slot;
                            closed_len += 1;
                        }
                        let _ = sess.core.send_control(
                            &HostMsg::DisplayStream {
                                stream: window_stream(entry.slot as u8),
                                params: None,
                            },
                            &mut out_tcp,
                        );
                    }
                }
                self.window_infos_scratch = infos;
                if changed {
                    let _ = sess.core.send_control(
                        &HostMsg::Windows(lifted_wire_list(&sess.lifted)),
                        &mut out_tcp,
                    );
                }
            }

            // 5. Periodic 1 Hz telemetry, adaptive congestion bitrate control, & catalog menu refresh
            if now_ns.saturating_sub(sess.last_menu_status_ns) >= MENU_STATUS_INTERVAL_NS {
                sess.eyes.sample(now_ns);
                sess.displays.sample(now_ns);
                sess.last_menu_status_ns = now_ns;
                let sec = bitrate::Second {
                    frames: core::mem::take(&mut sess.sec_frames),
                    missed: core::mem::take(&mut sess.sec_missed),
                    sent: core::mem::take(&mut sess.sec_sent),
                    dropped: core::mem::take(&mut sess.sec_dropped),
                    network_ms: if sess.sec_network_ms_n > 0 {
                        core::mem::take(&mut sess.sec_network_ms_sum)
                            / f64::from(core::mem::take(&mut sess.sec_network_ms_n))
                    } else {
                        sess.sec_network_ms_sum = 0.0;
                        0.0
                    },
                };
                if vr_runtime::is_game_running()
                    && auto_bitrate
                    && let Some(ctrl) = sess.bitrate_ctrl.as_mut()
                    && let Some(change) = ctrl.tick(Some(sec))
                {
                    let target = ctrl.target();
                    if let Some(stream) = sess.stream.as_mut() {
                        stream.bitrate_bps = target;
                    }
                    vr_runtime::update_adaptive_bitrate(target);
                    kprintln!(
                        "[vr] adaptive bitrate -> {} Mbps ({change:?})",
                        target / 1_000_000
                    );
                }
                let status = build_menu_status_json(sess);
                let _ = sess
                    .core
                    .send_control(&HostMsg::MenuStatus(status), &mut out_tcp);
                if sess.desktop_grant_id.is_some() {
                    vr_menu::sync_audio_config_to_settings(
                        &crate::audio::config(),
                        &mut self.vr_settings,
                    );
                    let menu = build_unified_menu_json(
                        Some(sess),
                        &self.vr_settings,
                        &self.paired_keys,
                        &self.recommend,
                        &self.menu_log,
                        self.log_watching,
                        self.local_notice.as_deref(),
                    );
                    if menu != sess.last_menu_json {
                        assign_str_reusing_capacity(&mut sess.last_menu_json, &menu);
                        let _ = sess.core.send_control(&HostMsg::Menu(menu), &mut out_tcp);
                    }
                }
            }
            sess.transport
        };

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
