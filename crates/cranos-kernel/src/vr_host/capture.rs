use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::host_desktop::BridgeStatus;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::format_debug_wrapped;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranvr_host_core::{CaptureSource, ResolvedCaptureSource, crop_rect_for_capture};
use cranvr_proto::message::{CaptureKind, ClientCaptureCommand, DESKTOP_STREAM, HostMsg};

use crate::desktop_bridge::{self};
use crate::vr_captures::{
    self, ActiveMp4Recording, ClientCaptureNotice, RecordingTarget, Then,
    encode_desktop_screenshot_png, save_capture,
};
use crate::{fb, kprintln, vr_runtime};

use super::helpers::*;
use super::state::*;

impl VrHostState {
    pub(super) fn toggle_recording(&mut self, _now_ns: u64, out_tcp: &mut Vec<u8>) {
        let Some(sess) = self.session.as_mut() else {
            return;
        };
        if sess.screen_share_recording {
            let _ = sess.core.send_control(
                &HostMsg::ClientCapture(ClientCaptureCommand::StopVideo),
                out_tcp,
            );
            return;
        }
        if let Some(rec) = sess.active_recording.take() {
            let was_crop = matches!(rec.target, RecordingTarget::CropChannel { .. });
            match rec.finish_and_store(Then::Headset(CaptureKind::Video, "Saved")) {
                Ok(summary) => {
                    kprintln!(
                        "[vr] recording finished ({}x{}, {} frames, {} ms)",
                        summary.width,
                        summary.height,
                        summary.video_frames,
                        summary.duration_ms
                    );
                    sess.set_recording_note_str(false, SAVES_RECORDING);
                }
                Err(err) => {
                    sess.set_recording_note(false, Some(err));
                }
            }
            let _ = sess
                .core
                .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
            if was_crop {
                self.begin_channel_close(CROP_RECORDER_CHANNEL);
            }
            return;
        }

        // Start a new recording. Auto prefers headset eye view (HeadsetScreenShare)
        // when supported so recordings match what the user sees in the headset.
        let screen_cap = sess.caps.as_ref().is_some_and(|c| c.screen_capture);
        if sess.capture_source.resolve(false, true, screen_cap)
            == ResolvedCaptureSource::HeadsetScreenShare
        {
            sess.screen_share_recording = true;
            sess.set_recording_note(true, None);
            let _ = sess.core.send_control(
                &HostMsg::ClientCapture(ClientCaptureCommand::StartVideo {
                    width: 1920,
                    height: 1080,
                    fps: 60,
                    bitrate_bps: 20_000_000,
                }),
                out_tcp,
            );
            let _ = sess
                .core
                .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
            return;
        }

        let rt = vr_runtime::summary();
        let started = if rt.game_runs
            && let Some(stream) = sess.stream.as_ref()
        {
            let w = stream.eye_size[0].saturating_mul(2).max(2);
            let h = stream.eye_size[1].max(2);
            let fps = (stream.refresh_hz.round() as u32).clamp(30, 120);
            vr_runtime::request_mandatory_eye_keyframe();
            ActiveMp4Recording::start(
                RecordingTarget::Stream(0),
                "cranvr-game",
                w,
                h,
                fps,
                stream.codec,
            )
        } else if sess.desktop_wish.enabled {
            self.desktop_idle_slept_seq = 0;
            let (w, h, fps, codec) = match &mut self.channels[0] {
                ChannelPhase::Ready { cfg, force_idr, .. } => {
                    *force_idr = true;
                    (cfg.width, cfg.height, cfg.fps, cfg.codec)
                }
                _ => {
                    let (sw, sh) = fb::screen_dims();
                    let (tw, th) = target_desktop_dims(sw, sh, sess.desktop_wish.max_width);
                    (
                        tw,
                        th,
                        u32::from(sess.desktop_wish.max_fps).clamp(15, 120),
                        sess.preferred_video_codec(),
                    )
                }
            };
            ActiveMp4Recording::start(
                RecordingTarget::Stream(DESKTOP_STREAM),
                "cranvr-desktop",
                w,
                h,
                fps,
                codec,
            )
        } else {
            Err(String::from(
                "Show the CranOS desktop or start a VR app to record.",
            ))
        };

        match started {
            Ok(rec) => {
                sess.active_recording = Some(rec);
                sess.set_recording_note(true, None);
            }
            Err(err) => {
                sess.set_recording_note(false, Some(err));
            }
        }
        let _ = sess
            .core
            .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
    }

    pub(super) fn start_crop_recording(
        &mut self,
        stream: u8,
        bounds_uv: [f32; 4],
        out_tcp: &mut Vec<u8>,
    ) {
        if stream != DESKTOP_STREAM {
            if let Some(sess) = self.session.as_mut() {
                sess.set_recording_note_str(false, "Crop recording requires the CranOS display.");
                let _ = sess
                    .core
                    .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
            }
            return;
        }
        let (disp_w, disp_h) = fb::screen_dims();
        let Some(crop_px) = crop_rect_for_capture(bounds_uv, [disp_w, disp_h]) else {
            if let Some(sess) = self.session.as_mut() {
                sess.set_recording_note_str(false, "Crop region is too small.");
                let _ = sess
                    .core
                    .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
            }
            return;
        };
        // Reclaim channel 3 if a 3rd lifted window was using it.
        self.begin_channel_close(CROP_RECORDER_CHANNEL);
        if let Some(sess) = self.session.as_mut() {
            if let Some(prev) = sess.active_recording.take() {
                let _ = prev.finish_and_store(Then::Headset(CaptureKind::Video, "Saved recording"));
            }
            let codec = sess.preferred_video_codec();
            match ActiveMp4Recording::start(
                RecordingTarget::CropChannel { stream, crop_px },
                "cranvr-crop",
                crop_px[2],
                crop_px[3],
                60,
                codec,
            ) {
                Ok(rec) => {
                    sess.active_recording = Some(rec);
                    sess.set_recording_note(true, None);
                }
                Err(err) => {
                    sess.set_recording_note(false, Some(err));
                }
            }
            let _ = sess
                .core
                .send_control(&HostMsg::Recording(sess.recording_state.clone()), out_tcp);
        }
    }

    pub(super) fn take_screenshot(&mut self, out_tcp: &mut Vec<u8>) {
        let Some(sess) = self.session.as_mut() else {
            return;
        };
        let screen_cap = sess.caps.as_ref().is_some_and(|c| c.screen_capture);
        // Only invoke Quest Android MediaProjection when explicitly chosen by the user;
        // `Auto` captures host-directly (matching macOS) with zero Quest system permission dialog.
        if sess.capture_source == CaptureSource::HeadsetScreenShare && screen_cap {
            sess.screen_share_capturing = true;
            sess.set_screenshot_note(true, None);
            let _ = sess.core.send_control(
                &HostMsg::ClientCapture(ClientCaptureCommand::TakeScreenshot {
                    width: 1920,
                    height: 1080,
                }),
                out_tcp,
            );
            let _ = sess
                .core
                .send_control(&HostMsg::Screenshot(sess.screenshot_state.clone()), out_tcp);
            return;
        }
        let Some(grant) = sess.desktop_grant_id else {
            sess.set_screenshot_note_str(false, "Desktop capture unavailable.");
            let _ = sess
                .core
                .send_control(&HostMsg::Screenshot(sess.screenshot_state.clone()), out_tcp);
            return;
        };
        let saves = match self.snapshot_display_into_scratch(grant, 0) {
            Ok(meta) => encode_desktop_screenshot_png(
                meta.width,
                meta.height,
                meta.stride_bytes as usize,
                meta.pixel_format,
                &self.capture_scratch[..meta.byte_len],
            )
            .and_then(|png| {
                let then = Then::Headset(CaptureKind::Screenshot, "Saved");
                save_capture(
                    "cranvr-screenshot",
                    "png",
                    "image/png",
                    "screenshot",
                    png,
                    then,
                )
            }),
            Err(status) => Err(format_debug_wrapped("Screenshot failed (", &status, ").")),
        };
        if let Some(sess) = self.session.as_mut() {
            let ok = saves.is_ok();
            let text = saves
                .err()
                .unwrap_or_else(|| String::from(SAVES_SCREENSHOT));
            sess.set_screenshot_note(ok, Some(text));
            let _ = sess
                .core
                .send_control(&HostMsg::Screenshot(sess.screenshot_state.clone()), out_tcp);
        }
    }

    pub(super) fn handle_client_capture_event(
        &mut self,
        ev: cranvr_proto::message::ClientCaptureEvent,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let Some(sess) = self.session.as_mut() else {
            self.reclaim_tcp_scratch(out_tcp);
            return;
        };
        let Some(notice) = sess.client_capture_rx.on_event(ev) else {
            self.reclaim_tcp_scratch(out_tcp);
            return;
        };
        match notice {
            ClientCaptureNotice::State {
                recording,
                capturing,
                finalizing,
            } => {
                sess.screen_share_recording = recording || finalizing;
                sess.screen_share_capturing = capturing;
                sess.recording_state.running =
                    sess.screen_share_recording || sess.active_recording.is_some();
                sess.screenshot_state.capturing = capturing;
                let _ = sess.core.send_control(
                    &HostMsg::Recording(sess.recording_state.clone()),
                    &mut out_tcp,
                );
                let _ = sess.core.send_control(
                    &HostMsg::Screenshot(sess.screenshot_state.clone()),
                    &mut out_tcp,
                );
            }
            ClientCaptureNotice::SyncStatus {
                enabled,
                permitted,
                blocked,
            } => {
                sess.sync_headset_captures = enabled;
                if enabled && (!permitted || blocked) {
                    sess.menu_notice = Some(String::from(
                        "Allow media access on the headset to sync Quest captures.",
                    ));
                }
            }
            ClientCaptureNotice::Error { kind, message } => match kind {
                CaptureKind::Screenshot => {
                    sess.screen_share_capturing = false;
                    sess.set_screenshot_note(false, Some(message));
                    let _ = sess.core.send_control(
                        &HostMsg::Screenshot(sess.screenshot_state.clone()),
                        &mut out_tcp,
                    );
                }
                CaptureKind::Video => {
                    sess.screen_share_recording = false;
                    sess.set_recording_note(sess.active_recording.is_some(), Some(message));
                    let _ = sess.core.send_control(
                        &HostMsg::Recording(sess.recording_state.clone()),
                        &mut out_tcp,
                    );
                }
            },
            ClientCaptureNotice::Received(CaptureKind::Screenshot) => {
                sess.screen_share_capturing = false;
                sess.set_screenshot_note_str(true, SAVES_SCREENSHOT);
                let _ = sess.core.send_control(
                    &HostMsg::Screenshot(sess.screenshot_state.clone()),
                    &mut out_tcp,
                );
            }
            ClientCaptureNotice::Received(CaptureKind::Video) => {
                sess.screen_share_recording = false;
                sess.set_recording_note_str(sess.active_recording.is_some(), SAVES_RECORDING);
                let _ = sess.core.send_control(
                    &HostMsg::Recording(sess.recording_state.clone()),
                    &mut out_tcp,
                );
            }
        }
        let transport = sess.transport;
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
    }

    pub(super) fn send_capture_notes(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        while let Some((kind, note)) = vr_captures::take_headset_note() {
            assign_str_reusing_capacity(self.local_notice.get_or_insert_with(String::new), &note);
            let Some(sess) = self.session.as_mut() else {
                continue;
            };
            assign_str_reusing_capacity(sess.menu_notice.get_or_insert_with(String::new), &note);
            let state = match kind {
                CaptureKind::Screenshot => {
                    sess.set_screenshot_note(sess.screen_share_capturing, Some(note));
                    HostMsg::Screenshot(sess.screenshot_state.clone())
                }
                CaptureKind::Video => {
                    let running = sess.screen_share_recording || sess.active_recording.is_some();
                    sess.set_recording_note(running, Some(note));
                    HostMsg::Recording(sess.recording_state.clone())
                }
            };
            out_tcp.clear();
            let _ = sess.core.send_control(&state, &mut out_tcp);
            let transport = sess.transport;
            self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        }
        self.reclaim_tcp_scratch(out_tcp);
    }

    pub(super) fn snapshot_display_into_scratch(
        &mut self,
        grant_id: u64,
        after_content_seq: u64,
    ) -> Result<desktop_bridge::CapturedFrameMeta, BridgeStatus> {
        let (w, h) = fb::screen_dims();
        let need = (w as usize).saturating_mul(h as usize).saturating_mul(4);
        if need == 0 {
            return Err(BridgeStatus::Unchanged);
        }
        if self.capture_scratch.len() < need {
            self.capture_scratch.resize(need, 0);
        }
        let dst = &mut self.capture_scratch[..need];
        desktop_bridge::capture_display(grant_id, after_content_seq, need, |off, chunk| {
            let Some(end) = off.checked_add(chunk.len()) else {
                return false;
            };
            if end > dst.len() {
                return false;
            }
            dst[off..end].copy_from_slice(chunk);
            true
        })
    }

    pub(super) fn snapshot_window_into_scratch(
        &mut self,
        grant_id: u64,
        window_id: u32,
        after_content_seq: u64,
    ) -> Result<desktop_bridge::CapturedFrameMeta, BridgeStatus> {
        let (w, h) = fb::screen_dims();
        let cap = (w as usize)
            .saturating_mul(h as usize)
            .saturating_mul(4)
            .max(4 * 1024 * 1024);
        if self.capture_scratch.len() < cap {
            self.capture_scratch.resize(cap, 0);
        }
        let dst = &mut self.capture_scratch[..cap];
        desktop_bridge::capture_window(grant_id, window_id, after_content_seq, cap, |off, chunk| {
            let Some(end) = off.checked_add(chunk.len()) else {
                return false;
            };
            if end > dst.len() {
                return false;
            }
            dst[off..end].copy_from_slice(chunk);
            true
        })
    }
}
