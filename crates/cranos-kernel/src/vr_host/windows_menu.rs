use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::gpu_service::HOST_NVENC_CHANNELS;
use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::{
    ParsedVrMenuRequest, append_vr_menu_request_json_into, parse_vr_menu_request_json,
};
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::vr_pick_free_slot;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    append_vr_floor_height_cm_notice_into, append_vr_lifted_slots_full_into, format_debug_wrapped,
    format_vr_approved_notice, format_vr_recommend_ready, u8_dec_stack,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    assign_str_reusing_capacity, format_vr_floor_offset_notice, write_vr_stream_notice_into,
};
use cranos_runtime::vr_livewin_gpucomp_hotpath::hex_matches_bytes;
use cranos_runtime::vr_presentation::StreamPreferences;
use cranvr_common::menu::Request;
use cranvr_host_core::app_model::AppSettings;
use cranvr_host_core::bitrate;
use cranvr_host_core::pages::{self as core_pages, Effect};
use cranvr_host_core::recommend::RecommendState;
use cranvr_host_core::{WindowInfo, locate_window, pick_at};
use cranvr_proto::identity::format_code;
use cranvr_proto::message::{
    CaptureKind, ClientCaptureCommand, CutoutImage, DESKTOP_STREAM, DesktopWish, HostMsg,
    RejectReason, WindowRequest, WindowTarget, window_stream,
};
use cranvr_proto::wire::Codec;

use crate::desktop_bridge::{self};
use crate::vr_bench::{BENCH_CHANNEL, BenchOutcome, RecommendBench};
use crate::vr_captures::{self, RecordingTarget, Then, cut_desktop_polygon, save_capture};
use crate::vr_menu::{self};
use crate::{cpu, kprintln, vr_runtime};

use super::helpers::*;
use super::state::*;

impl VrHostState {
    pub(super) fn handle_display_wish(
        &mut self,
        stream: u8,
        wish: DesktopWish,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        if stream == DESKTOP_STREAM {
            let mut emit_stop = None;
            if let Some(sess) = self.session.as_mut() {
                let was_enabled = sess.desktop_wish.enabled;
                sess.desktop_wish = wish;
                if was_enabled && !wish.enabled {
                    emit_stop = Some(sess.transport);
                }
            }
            if let Some(transport) = emit_stop {
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                if let Some(sess) = self.session.as_mut() {
                    let _ = sess.core.send_control(
                        &HostMsg::DisplayStream {
                            stream: DESKTOP_STREAM,
                            params: None,
                        },
                        &mut out_tcp,
                    );
                }
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
            }
            self.desktop_idle_slept_seq = 0;
            if !wish.enabled {
                self.begin_channel_close(0);
            }
            return;
        }
        let Some(slot_idx) = cranvr_proto::message::window_index(stream).map(usize::from) else {
            return;
        };
        let ch = 1 + slot_idx;
        if ch >= HOST_NVENC_CHANNELS {
            return;
        }
        let mut notify_stopped = false;
        if let Some(sess) = self.session.as_mut()
            && let Some(entry) = sess.lifted.iter_mut().find(|l| l.slot == slot_idx)
        {
            let was = entry.wish.is_some_and(|w| w.enabled);
            entry.wish = wish.enabled.then_some(wish);
            if was && !wish.enabled {
                notify_stopped = true;
            }
        }
        if !wish.enabled {
            self.begin_channel_close(ch);
            if notify_stopped && self.session.is_some() {
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                let transport = {
                    let sess = self.session.as_mut().expect("checked");
                    let _ = sess.core.send_control(
                        &HostMsg::DisplayStream {
                            stream,
                            params: None,
                        },
                        &mut out_tcp,
                    );
                    sess.transport
                };
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
            }
        }
    }

    pub(super) fn handle_window_request(
        &mut self,
        req: WindowRequest,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) else {
            return;
        };
        let Ok(state) = desktop_bridge::state_snapshot(grant) else {
            return;
        };
        let disp = primary_display_rect(&state);

        match req {
            WindowRequest::Probe { stream, at } => {
                let mut infos = core::mem::take(&mut self.window_infos_scratch);
                populate_window_infos_into(&state.windows, &mut infos);
                let target = if stream == DESKTOP_STREAM {
                    pick_at(&infos, &disp, at).map(|(w, clipped)| WindowTarget {
                        stream,
                        at,
                        window_id: w.id,
                        title: w.title.clone(),
                        size_px: clipped.size_px,
                    })
                } else {
                    None
                };
                self.window_infos_scratch = infos;
                if self.session.is_some() {
                    let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                    out_tcp.clear();
                    let transport = {
                        let sess = self.session.as_mut().expect("checked");
                        let _ = sess
                            .core
                            .send_control(&HostMsg::WindowTarget(target), &mut out_tcp);
                        sess.transport
                    };
                    self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                    self.reclaim_tcp_scratch(out_tcp);
                }
            }
            WindowRequest::Lift { stream, at } => {
                if stream != DESKTOP_STREAM {
                    return;
                }
                let mut infos = core::mem::take(&mut self.window_infos_scratch);
                populate_window_infos_into(&state.windows, &mut infos);
                if let Some((win, clipped)) = pick_at(&infos, &disp, at) {
                    let (is_host_window, isolated_surface) =
                        tracked_window_flags(&state.windows, win.id);
                    let _ = self.lift_window_clipped(
                        win,
                        clipped,
                        state.layout_gen,
                        is_host_window,
                        isolated_surface,
                        now_ns,
                        outbox,
                    );
                }
                self.window_infos_scratch = infos;
            }
            WindowRequest::Drop { window_id } => {
                self.drop_window_by_id(window_id, now_ns, outbox);
            }
            WindowRequest::Focus { window_id } => {
                let _ = desktop_bridge::focus_window(grant, window_id);
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn lift_window_clipped(
        &mut self,
        win: &WindowInfo,
        clipped: cranvr_host_core::ClippedBounds,
        layout_gen: u64,
        is_host_window: bool,
        isolated_surface: bool,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Result<String, String> {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let Some(sess) = self.session.as_mut() else {
            self.reclaim_tcp_scratch(out_tcp);
            return Err(String::from(
                "Connect a Quest headset to lift windows into VR.",
            ));
        };
        if let Some(existing) = sess.lifted.iter_mut().find(|l| l.window_id == win.id) {
            assign_str_reusing_capacity(&mut existing.title, &win.title);
            existing.layout_gen = layout_gen;
            existing.is_host_window = is_host_window;
            existing.isolated_surface = isolated_surface;
            existing.bounds_uv = clipped.bounds_uv;
            existing.size_px = clipped.size_px;
            existing.points = clipped.points;
        } else {
            let crop_busy = matches!(
                sess.active_recording.as_ref().map(|r| r.target),
                Some(RecordingTarget::CropChannel { .. })
            );
            let max_slots = if crop_busy {
                MAX_LIFTED_SLOTS - 1
            } else {
                MAX_LIFTED_SLOTS
            };
            let mut occupied_mask = 0u32;
            for l in &sess.lifted {
                if l.slot < 32 {
                    occupied_mask |= 1u32 << l.slot;
                }
            }
            let Some(slot) = vr_pick_free_slot(occupied_mask, max_slots) else {
                self.reclaim_tcp_scratch(out_tcp);
                let mut msg = String::with_capacity(64);
                append_vr_lifted_slots_full_into(&mut msg, max_slots);
                return Err(msg);
            };
            sess.lifted.push(LiftedEntry {
                slot,
                window_id: win.id,
                layout_gen,
                is_host_window,
                isolated_surface,
                title: win.title.clone(),
                bounds_uv: clipped.bounds_uv,
                size_px: clipped.size_px,
                points: clipped.points,
                wish: None,
            });
        }
        let msg = HostMsg::Windows(lifted_wire_list(&sess.lifted));
        let transport = sess.transport;
        let _ = sess.core.send_control(&msg, &mut out_tcp);
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        Ok(join3("Lifted ", &win.title, " into VR."))
    }

    pub(super) fn lift_window_by_id(
        &mut self,
        window_id: u32,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Result<String, String> {
        let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) else {
            return Err(String::from(
                "Connect a Quest headset to lift windows into VR.",
            ));
        };
        let Ok(state) = desktop_bridge::state_snapshot(grant) else {
            return Err(String::from("Desktop window state unavailable."));
        };
        let disp = primary_display_rect(&state);
        let mut infos = core::mem::take(&mut self.window_infos_scratch);
        populate_window_infos_into(&state.windows, &mut infos);
        let disps = [disp];
        let res = if let Some((win, _, clipped)) =
            locate_window(&infos, window_id, &disps, DESKTOP_STREAM)
        {
            let (is_host_window, isolated_surface) = tracked_window_flags(&state.windows, win.id);
            self.lift_window_clipped(
                win,
                clipped,
                state.layout_gen,
                is_host_window,
                isolated_surface,
                now_ns,
                outbox,
            )
        } else {
            Err(String::from("Window is not visible on the display."))
        };
        self.window_infos_scratch = infos;
        res
    }

    pub(super) fn drop_window_by_id(
        &mut self,
        window_id: u32,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut dropped_slot = None;
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut transport = None;
        if let Some(sess) = self.session.as_mut() {
            if let Some(pos) = sess.lifted.iter().position(|l| l.window_id == window_id) {
                let entry = sess.lifted.remove(pos);
                dropped_slot = Some(entry.slot);
                let _ = sess.core.send_control(
                    &HostMsg::DisplayStream {
                        stream: window_stream(entry.slot as u8),
                        params: None,
                    },
                    &mut out_tcp,
                );
            }
            let _ = sess.core.send_control(
                &HostMsg::Windows(lifted_wire_list(&sess.lifted)),
                &mut out_tcp,
            );
            transport = Some(sess.transport);
        }
        if let Some(slot) = dropped_slot {
            self.begin_channel_close(1 + slot);
        }
        if let Some(tr) = transport {
            self.emit_tcp_slice_to_peer(tr, &out_tcp, now_ns, outbox);
        }
        self.reclaim_tcp_scratch(out_tcp);
    }

    pub(super) fn handle_screen_cutout(
        &mut self,
        req: cranvr_proto::message::CutoutRequest,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) else {
            return;
        };
        let reply = if req.stream != DESKTOP_STREAM {
            CutoutImage {
                id: req.id,
                size_px: [0, 0],
                bounds_uv: [0.0; 4],
                png: Vec::new(),
                saved_path: None,
                error: Some(String::from("Unknown display stream.")),
            }
        } else {
            match self.snapshot_display_into_scratch(grant, 0) {
                Ok(meta) => {
                    let pixels = &self.capture_scratch[..meta.byte_len];
                    match cut_desktop_polygon(
                        meta.width,
                        meta.height,
                        meta.stride_bytes as usize,
                        meta.pixel_format,
                        pixels,
                        &req.polygon_uv,
                    ) {
                        Ok(out) => {
                            let _ = save_capture(
                                "cranvr-cutout",
                                "png",
                                "image/png",
                                "cutout",
                                out.png.clone(),
                                Then::Headset(CaptureKind::Screenshot, "Saved cutout"),
                            );
                            CutoutImage {
                                id: req.id,
                                size_px: out.size_px,
                                bounds_uv: out.bounds_uv,
                                png: out.png,
                                saved_path: None,
                                error: None,
                            }
                        }
                        Err(err) => CutoutImage {
                            id: req.id,
                            size_px: [0, 0],
                            bounds_uv: [0.0; 4],
                            png: Vec::new(),
                            saved_path: None,
                            error: Some(err),
                        },
                    }
                }
                Err(status) => CutoutImage {
                    id: req.id,
                    size_px: [0, 0],
                    bounds_uv: [0.0; 4],
                    png: Vec::new(),
                    saved_path: None,
                    error: Some(format_debug_wrapped(
                        "Display snapshot unavailable (",
                        &status,
                        ").",
                    )),
                },
            }
        };
        if self.session.is_some() {
            let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
            out_tcp.clear();
            let transport = {
                let sess = self.session.as_mut().expect("checked");
                let _ = sess
                    .core
                    .send_control(&HostMsg::ScreenCutout(reply), &mut out_tcp);
                sess.transport
            };
            self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
            self.reclaim_tcp_scratch(out_tcp);
        }
    }

    pub(super) fn handle_console_request(
        &mut self,
        raw: &str,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let Ok(Some(parsed)) = parse_vr_menu_request_json(raw) else {
            return;
        };
        let req = match parsed {
            ParsedVrMenuRequest::Set { id, subject, value } => Request::Set {
                id: id.into_owned(),
                subject: subject.map(alloc::borrow::Cow::into_owned),
                value: value.into_owned(),
            },
            ParsedVrMenuRequest::Run { id, subject } => Request::Run {
                id: id.into_owned(),
                subject: subject.map(alloc::borrow::Cow::into_owned),
            },
        };
        let _ = self.apply_unified_request(req, now_ns, outbox);
    }

    pub(super) fn apply_unified_request(
        &mut self,
        req: Request,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Option<String> {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut notice: Option<String> = None;

        // 1. Handle CranOS-specific pairing / catalog actions before delegating to `cranvr-host-core::pages`.
        match &req {
            Request::Run { id, subject } => match id.as_str() {
                "vr.approve" | "vr.deny" => {
                    if id == "vr.approve" {
                        if let Some(pending) = self
                            .session
                            .as_mut()
                            .and_then(|s| s.pending_approval.take())
                        {
                            if !self.paired_keys.contains(&pending.client_key) {
                                self.paired_keys.push(pending.client_key);
                                vr_captures::save_paired_keys(&self.paired_keys);
                            }
                            let code_str = format_code(pending.code);
                            let approved_msg =
                                format_vr_approved_notice(&pending.caps.name, &code_str);
                            let log_msg = join2("Approved headset ", &pending.caps.name);
                            self.accept_authenticated_session(pending.caps, now_ns, outbox);
                            notice = Some(approved_msg);
                            self.push_menu_log(log_msg);
                        }
                    } else if let Some(sess) = self.session.as_mut()
                        && sess.pending_approval.take().is_some()
                    {
                        sess.core.reject(RejectReason::Denied, &mut out_tcp);
                        notice = Some(String::from("Denied headset pairing."));
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "vr.play_game" => {
                    if let Some(app_id) = subject.as_deref() {
                        notice = Some(match crate::vr_games::launch_vr_game(app_id, false) {
                            Ok(m) | Err(m) => m,
                        });
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "vr.play_game_ep" => {
                    if let Some(app_id) = subject.as_deref() {
                        notice = Some(match crate::vr_games::launch_vr_game(app_id, true) {
                            Ok(m) | Err(m) => m,
                        });
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "vr.rescan_games" => {
                    crate::disk_look::start();
                    notice = Some(String::from(
                        "CranOS looks for VR games. The list shows them in a moment.",
                    ));
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                "cranos.open" | "cranos.open_temp" | "cranos.close" | "cranos.focus" => {
                    if id == "cranos.open" || id == "cranos.open_temp" {
                        crate::vr_games::clear_staged_launch();
                    }
                    let res = if let Some(grant) =
                        self.session.as_ref().and_then(|s| s.desktop_grant_id)
                    {
                        desktop_bridge::run_catalog_action(grant, id, subject.as_deref())
                    } else {
                        desktop_bridge::run_local_catalog_action(id, subject.as_deref())
                    };
                    notice = Some(match res {
                        Ok(msg) => msg,
                        Err(err) => format_debug_wrapped("Action failed (", &err, ")."),
                    });
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                _ => {}
            },
            Request::Set { id, value, .. } => {
                if id == "vr.runtime" {
                    if let Some(rt) = cranos_runtime::system_config::VrRuntimePref::parse(value) {
                        notice = Some(
                            match crate::system_config::apply_change(
                                crate::system_config::ConfigChange::VrRuntime(rt),
                            ) {
                                Ok(_) => join2("Preferred VR runtime: ", rt.label()),
                                Err(err) => err,
                            },
                        );
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
                if id == "vr.floor_mm" {
                    if let Ok(mm) = value.parse::<i16>() {
                        let clamped = mm.clamp(-1000, 1000);
                        notice = Some(
                            match crate::system_config::apply_change(
                                crate::system_config::ConfigChange::VrFloorOffsetMm(clamped),
                            ) {
                                Ok(_) => format_vr_floor_offset_notice(clamped),
                                Err(err) => err,
                            },
                        );
                    }
                    return self.finish_menu_request(notice, out_tcp, now_ns, outbox);
                }
            }
        }

        // 2. Canonical shared CranVR menu request engine (`cranvr-host-core::pages::apply`).
        let sys_audio = crate::audio::config();
        vr_menu::sync_audio_config_to_settings(&sys_audio, &mut self.vr_settings);
        let model = build_unified_model(
            self.session.as_ref(),
            &self.paired_keys,
            &self.recommend,
            &self.menu_log,
            self.log_watching,
        );
        let prev_desktop = self.vr_settings.desktop;
        let prev_audio_output = self.vr_settings.audio_output;
        let outcome = core_pages::apply(&mut self.vr_settings, &model, &req);
        if let Some(refusal) = outcome.refused {
            notice = Some(refusal);
        }

        if outcome.changed {
            vr_menu::sync_settings_to_stream_prefs(&self.vr_settings, &mut self.stream_prefs);
            if let Err(warn) = vr_menu::save_vr_settings(&self.vr_settings) {
                kprintln!("[vr] {warn}");
            }
            let _ = crate::system_config::save_vr_stream(self.stream_prefs);
            if self.vr_settings.audio_output != prev_audio_output
                && !outcome
                    .effects
                    .iter()
                    .any(|e| matches!(e, Effect::TellAudioOutput(_)))
            {
                crate::audio::on_vr_audio_output_choice(self.vr_settings.audio_output);
            }
            if self.vr_settings.desktop != prev_desktop
                && let Some(mut wish) = self.session.as_ref().map(|s| s.desktop_wish)
            {
                wish.enabled = self.vr_settings.desktop;
                self.handle_display_wish(DESKTOP_STREAM, wish, now_ns, outbox);
            }
        }
        if outcome.restart {
            match self.apply_stream_prefs() {
                Ok(msg) => {
                    self.push_menu_log(msg.clone());
                    notice = Some(msg);
                }
                Err(err) => notice = Some(err),
            }
        }

        for effect in outcome.effects {
            match effect {
                Effect::Play(entry) => {
                    let program_key = entry.program.unwrap_or_else(|| entry.app_id.clone());
                    let opts = self
                        .vr_settings
                        .launch
                        .get(&program_key)
                        .cloned()
                        .unwrap_or_default();
                    let target = if entry.app_id.is_empty() {
                        program_key.as_str()
                    } else {
                        entry.app_id.as_str()
                    };
                    let prev_game_prefs = self.active_game_prefs.take();
                    if opts.refresh_rate.is_some() || opts.render_scale.is_some() {
                        let mut game_prefs = self.stream_prefs;
                        if let Some(game_fps) = opts.refresh_rate {
                            game_prefs.refresh_hz = game_fps;
                        }
                        if let Some(game_scale) = opts.render_scale {
                            game_prefs.scale_pct = StreamPreferences::snap_scale_pct(game_scale);
                        }
                        self.active_game_prefs = Some(game_prefs);
                    }
                    if self.active_game_prefs != prev_game_prefs {
                        let _ = self.apply_stream_prefs();
                    }
                    let msg = match crate::vr_games::launch_vr_game_with_options(
                        target,
                        &opts,
                        &self.vr_settings.wine,
                    ) {
                        Ok(m) => {
                            self.vr_settings.game = program_key;
                            let _ = vr_menu::save_vr_settings(&self.vr_settings);
                            m
                        }
                        Err(e) => {
                            if self.active_game_prefs != prev_game_prefs {
                                self.active_game_prefs = prev_game_prefs;
                                let _ = self.apply_stream_prefs();
                            }
                            e
                        }
                    };
                    self.push_menu_log(msg.clone());
                    notice = Some(msg);
                }
                Effect::OpenSteam => {
                    let msg = match crate::vr_games::open_steam_container() {
                        Ok(m) | Err(m) => m,
                    };
                    self.push_menu_log(msg.clone());
                    notice = Some(msg);
                }
                Effect::StopAll => {
                    if self.active_game_prefs.take().is_some() {
                        let _ = self.apply_stream_prefs();
                    }
                    let msg = match crate::vr_games::stop_vr_container() {
                        Ok(m) | Err(m) => m,
                    };
                    self.push_menu_log(msg.clone());
                    notice = Some(msg);
                }
                Effect::TestRecommendedSettings => {
                    if self.recommend_bench.is_some() {
                        notice = Some(String::from(
                            "Recommended settings test is already running.",
                        ));
                    } else if self
                        .session
                        .as_ref()
                        .is_some_and(|s| s.active_recording.is_some())
                    {
                        notice = Some(String::from(
                            "Stop active recording before running the encoder benchmark.",
                        ));
                    } else {
                        let link = self.build_link_snapshot();
                        let gpu_name = detected_gpu_name();
                        self.recommend = RecommendState::Running;
                        self.begin_channel_close(BENCH_CHANNEL);
                        self.recommend_bench = Some(RecommendBench::start(gpu_name, link));
                        let msg =
                            String::from("Testing RTX NVENC profiles for recommended settings...");
                        self.push_menu_log(msg.clone());
                        notice = Some(msg);
                    }
                }
                Effect::ToggleRecording => {
                    if self.session.as_ref().is_some_and(|s| s.core.is_running()) {
                        self.toggle_recording(now_ns, &mut out_tcp);
                        notice = self
                            .session
                            .as_ref()
                            .and_then(|s| s.recording_state.note.clone())
                            .or_else(|| {
                                Some(String::from(
                                    if self
                                        .session
                                        .as_ref()
                                        .is_some_and(|s| s.recording_state.running)
                                    {
                                        "Recording started."
                                    } else {
                                        "Recording stopped."
                                    },
                                ))
                            });
                    } else {
                        notice = Some(String::from("Connect a Quest headset to record VR video."));
                    }
                }
                Effect::StartCropRecording { stream, bounds_uv } => {
                    self.start_crop_recording(stream, bounds_uv, &mut out_tcp);
                }
                Effect::TakeScreenshot => {
                    if self.session.as_ref().is_some_and(|s| s.core.is_running()) {
                        self.take_screenshot(&mut out_tcp);
                        notice = self
                            .session
                            .as_ref()
                            .and_then(|s| s.screenshot_state.note.clone())
                            .or_else(|| Some(String::from("Screenshot requested.")));
                    } else {
                        let then = Then::Toast("Saved");
                        notice = Some(
                            match vr_captures::capture_desktop_screenshot("cranvr-screenshot", then)
                            {
                                Ok(_) => String::from(SAVES_SCREENSHOT),
                                Err(err) => err,
                            },
                        );
                    }
                }
                Effect::SetCaptureConfig(src, sync) => {
                    if let Some(sess) = self.session.as_mut() {
                        sess.capture_source = src;
                        sess.sync_headset_captures = sync;
                        if sess.caps.as_ref().is_some_and(|c| c.media_sync) {
                            let _ = sess.core.send_control(
                                &HostMsg::ClientCapture(ClientCaptureCommand::SetAutoSync(sync)),
                                &mut out_tcp,
                            );
                        }
                    }
                }
                Effect::LiftWindow(win_id) => {
                    match self.lift_window_by_id(win_id, now_ns, outbox) {
                        Ok(msg) | Err(msg) => notice = Some(msg),
                    }
                }
                Effect::DropWindow(win_id) => {
                    self.drop_window_by_id(win_id, now_ns, outbox);
                    notice = Some(String::from("Dropped window from VR."));
                }
                Effect::FocusWindow(win_id) => {
                    let res = if let Some(grant) =
                        self.session.as_ref().and_then(|s| s.desktop_grant_id)
                    {
                        desktop_bridge::focus_window(grant, win_id)
                    } else {
                        desktop_bridge::focus_local_window(win_id)
                    };
                    if let Err(err) = res {
                        notice = Some(format_debug_wrapped("Focus failed (", &err, ")."));
                    }
                }
                Effect::ToggleDesktopLayout => {
                    let res = if let Some(grant) =
                        self.session.as_ref().and_then(|s| s.desktop_grant_id)
                    {
                        desktop_bridge::run_catalog_action(grant, "cranos.layout", None)
                    } else {
                        desktop_bridge::run_local_catalog_action("cranos.layout", None)
                    };
                    if let Ok(msg) = res {
                        notice = Some(msg);
                    }
                }
                Effect::SwitchWorkspace(ws) => {
                    let mut ws_buf = [0u8; 4];
                    let subj = u8_dec_stack(ws, &mut ws_buf);
                    let res = if let Some(grant) =
                        self.session.as_ref().and_then(|s| s.desktop_grant_id)
                    {
                        desktop_bridge::run_catalog_action(grant, "cranos.workspace", Some(subj))
                    } else {
                        desktop_bridge::run_local_catalog_action("cranos.workspace", Some(subj))
                    };
                    if let Ok(msg) = res {
                        notice = Some(msg);
                    }
                }
                Effect::SetFloorHeightCm(cm) => {
                    let offset_mm =
                        cm.map_or(0i16, |c| (c - 175).saturating_mul(10).clamp(-1000, 1000));
                    match crate::system_config::apply_change(
                        crate::system_config::ConfigChange::VrFloorOffsetMm(offset_mm),
                    ) {
                        Ok(_) => {
                            if let Some(raw_y) =
                                self.session.as_ref().and_then(|s| s.last_raw_floor_y)
                            {
                                let vr_cfg = crate::system_config::snapshot().vr;
                                vr_runtime::push_floor(vr_cfg.apply_floor_offset(raw_y));
                            }
                            notice = Some(match cm {
                                Some(c) => {
                                    let mut s = String::with_capacity(28);
                                    append_vr_floor_height_cm_notice_into(&mut s, c);
                                    s
                                }
                                None => {
                                    String::from("Floor height set to headset stage floor (Auto).")
                                }
                            });
                        }
                        Err(err) => notice = Some(err),
                    }
                }
                Effect::SetPredictPoses(on) => {
                    self.stream_prefs.predict_poses = on;
                    if !on && let Some(sess) = self.session.as_mut() {
                        sess.game_predictor.reset();
                    }
                    let _ = crate::system_config::save_vr_stream(self.stream_prefs);
                    notice = Some(String::from(if on {
                        "Motion pose prediction enabled."
                    } else {
                        "Motion pose prediction disabled."
                    }));
                }
                Effect::ToHeadset(hreq) => {
                    if let Some(sess) = self.session.as_mut()
                        && sess.core.is_running()
                    {
                        let mut raw_json = String::with_capacity(96);
                        match &hreq {
                            Request::Set { id, subject, value } => {
                                append_vr_menu_request_json_into(
                                    &mut raw_json,
                                    "set",
                                    id,
                                    subject.as_deref(),
                                    Some(value.as_str()),
                                );
                            }
                            Request::Run { id, subject } => {
                                append_vr_menu_request_json_into(
                                    &mut raw_json,
                                    "run",
                                    id,
                                    subject.as_deref(),
                                    None,
                                );
                            }
                        }
                        let _ = sess
                            .core
                            .send_control(&HostMsg::HeadsetRequest(raw_json), &mut out_tcp);
                    }
                }
                Effect::WatchLog => {
                    self.log_watching = !self.log_watching;
                }
                Effect::ForgetPairing(key_hex) => {
                    let before = self.paired_keys.len();
                    self.paired_keys.retain(|k| !hex_matches_bytes(k, &key_hex));
                    if self.paired_keys.len() < before {
                        vr_captures::save_paired_keys(&self.paired_keys);
                        notice = Some(String::from("Removed paired headset."));
                        self.push_menu_log(String::from("Forgot paired headset key"));
                    }
                }
                Effect::RestartHost => {
                    self.desktop_idle_slept_seq = 0;
                    for ch in 0..HOST_NVENC_CHANNELS {
                        self.begin_channel_close(ch);
                    }
                    if let Ok(msg) = self.apply_stream_prefs() {
                        notice = Some(msg);
                    }
                }
                Effect::ResetBrokenSettings => {
                    self.vr_settings = AppSettings::default();
                    self.active_game_prefs = None;
                    vr_menu::sync_settings_to_stream_prefs(
                        &self.vr_settings,
                        &mut self.stream_prefs,
                    );
                    let _ = vr_menu::save_vr_settings(&self.vr_settings);
                    let _ = crate::system_config::save_vr_stream(self.stream_prefs);
                    crate::audio::on_vr_audio_output_choice(self.vr_settings.audio_output);
                    let _ = self.apply_stream_prefs();
                    notice = Some(String::from("Reset CranVR settings to defaults."));
                }
                Effect::TellGameScale(_) => {
                    vr_menu::sync_settings_to_stream_prefs(
                        &self.vr_settings,
                        &mut self.stream_prefs,
                    );
                    let _ = self.apply_stream_prefs();
                }
                Effect::TellAudioOutput(output) => {
                    crate::audio::on_vr_audio_output_choice(output);
                    notice = Some(join3("Audio output set to ", output.name(), "."));
                }
                Effect::TellConnection(_)
                | Effect::SetHeadsetCounters(_)
                | Effect::ForgetSizes
                | Effect::ForgetGameSize(_)
                | Effect::SyncGameSizes
                | Effect::Setup
                | Effect::InstallSteamVr
                | Effect::DownloadUsb
                | Effect::AskPermission(_)
                | Effect::PermissionSettings(_)
                | Effect::AddProgram(_)
                | Effect::RunProgram(_)
                | Effect::RemoveAddedGame(_) => {}
            }
        }

        self.finish_menu_request(notice, out_tcp, now_ns, outbox)
    }

    pub(super) fn finish_menu_request(
        &mut self,
        notice: Option<String>,
        mut out_tcp: Vec<u8>,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Option<String> {
        if let Some(ref text) = notice {
            assign_str_reusing_capacity(self.local_notice.get_or_insert_with(String::new), text);
        }
        if let Some(sess) = self.session.as_mut() {
            if let Some(ref text) = notice {
                assign_str_reusing_capacity(sess.menu_notice.get_or_insert_with(String::new), text);
            }
            if sess.core.is_running() {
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
                assign_str_reusing_capacity(&mut sess.last_menu_json, &menu);
                let _ = sess.core.send_control(&HostMsg::Menu(menu), &mut out_tcp);
                let status = build_menu_status_json(sess);
                let _ = sess
                    .core
                    .send_control(&HostMsg::MenuStatus(status), &mut out_tcp);
            }
            let transport = sess.transport;
            self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        }
        self.reclaim_tcp_scratch(out_tcp);
        notice
    }

    pub(super) fn build_link_snapshot(&self) -> cranvr_host_core::recommend::LinkSnapshot {
        let Some(sess) = self.session.as_ref().filter(|s| s.core.is_running()) else {
            return vr_menu::build_link_snapshot(
                false,
                false,
                None,
                &[],
                None,
                None,
                None,
                None,
                None,
                None,
            );
        };
        let is_cable = sess.transport.is_cable() || sess.caps.as_ref().is_some_and(|c| c.cable);
        let refresh_rates = sess
            .caps
            .as_ref()
            .map(|c| c.refresh_rates.as_slice())
            .unwrap_or(&[]);
        let eye_size = sess.caps.as_ref().map(|c| c.eye_size);
        let stream_fps = sess.stream.as_ref().map(|s| s.refresh_hz);
        let decode_ms = sess.timing.mean_decode_ms();
        let sent_mbps = Some(f64::from(sess.video(vr_runtime::is_game_running()).mbps));
        let mbps_active = sess.bitrate_ctrl.as_ref().map(|c| c.target() / 1_000_000);
        let mbps_set = sess.stream.as_ref().map(|s| s.bitrate_bps / 1_000_000);
        let link_kbps = is_cable.then_some(5_000_000u32);
        vr_menu::build_link_snapshot(
            true,
            is_cable,
            link_kbps,
            refresh_rates,
            eye_size,
            stream_fps,
            decode_ms,
            sent_mbps,
            mbps_active,
            mbps_set,
        )
    }

    pub(super) fn poll_recommend_bench(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        if !self.channels[BENCH_CHANNEL].is_idle() {
            return;
        }
        let outcome = match self.recommend_bench.as_mut() {
            Some(bench) => bench.poll(),
            None => return,
        };
        self.apply_bench_outcome(outcome, now_ns, outbox);
    }

    pub(super) fn apply_bench_outcome(
        &mut self,
        outcome: BenchOutcome,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        match outcome {
            BenchOutcome::Running => {}
            BenchOutcome::Done(rec, report) => {
                let msg = format_vr_recommend_ready(&rec.reaction.summary, &rec.clarity.summary);
                self.push_menu_log(msg.clone());
                self.recommend = RecommendState::Ready(rec);
                self.last_bench_report = Some(report);
                self.recommend_bench = None;
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                let _ = self.finish_menu_request(Some(msg), out_tcp, now_ns, outbox);
            }
            BenchOutcome::Failed(err) => {
                self.push_menu_log(join2("Recommended settings test failed: ", &err));
                self.recommend = RecommendState::Failed(err.clone());
                self.recommend_bench = None;
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                let _ = self.finish_menu_request(Some(err), out_tcp, now_ns, outbox);
            }
        }
    }

    pub(super) fn apply_stream_prefs(&mut self) -> Result<String, String> {
        let active_prefs = self.effective_stream_prefs();
        let Some(sess) = self.session.as_mut() else {
            return Ok(String::from(
                "Stream settings saved (apply on next headset connect).",
            ));
        };
        if !sess.core.is_running() {
            return Ok(String::from(
                "Stream settings saved (apply once headset session is running).",
            ));
        }
        let Some(caps) = sess.caps.as_ref() else {
            return Ok(String::from("Stream settings saved."));
        };
        let is_cable = sess.transport.is_cable() || caps.cable;
        let new_stream = negotiate_stream(active_prefs, caps, is_cable)
            .map_err(|r| format_debug_wrapped("Stream settings rejected: ", &r, ""))?;
        let prev_refresh = sess.stream.as_ref().map(|s| s.refresh_hz);
        let prev_eye = sess.stream.as_ref().map(|s| s.eye_size);
        if prev_refresh.is_some_and(|r| (r - new_stream.refresh_hz).abs() > 0.5) {
            sess.game_horizon.reset_samples();
            let period_ns = (1_000_000_000.0 / f64::from(new_stream.refresh_hz.max(30.0))) as u64;
            sess.game_pacer
                .set_period_at_ns(period_ns, cpu::now_nanos());
        }
        sess.bitrate_ctrl = Some(bitrate::Control::new(
            new_stream.bitrate_bps,
            bitrate::start_for(new_stream.bitrate_bps, is_cable, new_stream.refresh_hz),
            new_stream.refresh_hz,
        ));
        if !active_prefs.predict_poses {
            sess.game_predictor.reset();
        }
        let mbps = new_stream.bitrate_bps / 1_000_000;
        let codec = match new_stream.codec {
            Codec::Hevc => "HEVC",
            Codec::H264 => "H264",
            _ => "HEVC",
        };
        let eye_size = new_stream.eye_size;
        let refresh_hz = new_stream.refresh_hz as u32;
        let bitrate_bps = new_stream.bitrate_bps;
        let game_runs = vr_runtime::update_base_stream(new_stream.clone());
        if !game_runs {
            sess.stream = Some(new_stream);
        } else if let Some(active) = sess.stream.as_mut() {
            active.bitrate_bps = bitrate_bps;
        }
        let deferred = game_runs && prev_eye.is_some_and(|e| e != eye_size);
        let mut out = String::with_capacity(96);
        write_vr_stream_notice_into(
            &mut out,
            deferred,
            eye_size[0],
            eye_size[1],
            refresh_hz,
            mbps,
            codec,
        );
        Ok(out)
    }
}
