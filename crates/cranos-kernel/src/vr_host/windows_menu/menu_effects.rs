use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::gpu_service::HOST_NVENC_CHANNELS;
use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::append_vr_menu_request_json_into;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    append_vr_floor_height_cm_notice_into, format_debug_wrapped, u8_dec_stack,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::vr_livewin_gpucomp_hotpath::hex_matches_bytes;
use cranos_runtime::vr_presentation::StreamPreferences;
use cranvr_common::menu::Request;
use cranvr_host_core::app_model::AppSettings;
use cranvr_host_core::pages::Effect;
use cranvr_host_core::recommend::RecommendState;
use cranvr_proto::message::{ClientCaptureCommand, HostMsg};

use crate::desktop_bridge;
use crate::vr_bench::{BENCH_CHANNEL, RecommendBench};
use crate::vr_captures::{self, Then};
use crate::vr_menu;
use crate::vr_runtime;

use super::super::helpers::detected_gpu_name;
use super::super::state::{Ipv4Outbox, SAVES_SCREENSHOT, VrHostState};

impl VrHostState {
    pub(super) fn apply_menu_effect(
        &mut self,
        effect: Effect,
        out_tcp: &mut Vec<u8>,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Option<String> {
        let mut notice = None;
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
                    self.toggle_recording(now_ns, out_tcp);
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
                self.start_crop_recording(stream, bounds_uv, out_tcp);
            }
            Effect::TakeScreenshot => {
                if self.session.as_ref().is_some_and(|s| s.core.is_running()) {
                    self.take_screenshot(out_tcp);
                    notice = self
                        .session
                        .as_ref()
                        .and_then(|s| s.screenshot_state.note.clone())
                        .or_else(|| Some(String::from("Screenshot requested.")));
                } else {
                    let then = Then::Toast("Saved");
                    notice = Some(
                        match vr_captures::capture_desktop_screenshot("cranvr-screenshot", then) {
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
                            out_tcp,
                        );
                    }
                }
            }
            Effect::LiftWindow(win_id) => match self.lift_window_by_id(win_id, now_ns, outbox) {
                Ok(msg) | Err(msg) => notice = Some(msg),
            },
            Effect::DropWindow(win_id) => {
                self.drop_window_by_id(win_id, now_ns, outbox);
                notice = Some(String::from("Dropped window from VR."));
            }
            Effect::FocusWindow(win_id) => {
                let res =
                    if let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) {
                        desktop_bridge::focus_window(grant, win_id)
                    } else {
                        desktop_bridge::focus_local_window(win_id)
                    };
                if let Err(err) = res {
                    notice = Some(format_debug_wrapped("Focus failed (", &err, ")."));
                }
            }
            Effect::ToggleDesktopLayout => {
                let res =
                    if let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) {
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
                let res =
                    if let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) {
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
                        if let Some(raw_y) = self.session.as_ref().and_then(|s| s.last_raw_floor_y)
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
                            None => String::from("Floor height set to headset stage floor (Auto)."),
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
                        .send_control(&HostMsg::HeadsetRequest(raw_json), out_tcp);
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
                vr_menu::sync_settings_to_stream_prefs(&self.vr_settings, &mut self.stream_prefs);
                let _ = vr_menu::save_vr_settings(&self.vr_settings);
                let _ = crate::system_config::save_vr_stream(self.stream_prefs);
                crate::audio::on_vr_audio_output_choice(self.vr_settings.audio_output);
                let _ = self.apply_stream_prefs();
                notice = Some(String::from("Reset CranVR settings to defaults."));
            }
            Effect::TellGameScale(_) => {
                vr_menu::sync_settings_to_stream_prefs(&self.vr_settings, &mut self.stream_prefs);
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
        notice
    }
}
