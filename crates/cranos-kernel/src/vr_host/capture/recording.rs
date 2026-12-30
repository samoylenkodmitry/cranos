use alloc::string::String;
use alloc::vec::Vec;

use cranvr_host_core::{ResolvedCaptureSource, crop_rect_for_capture};
use cranvr_proto::message::{CaptureKind, ClientCaptureCommand, DESKTOP_STREAM, HostMsg};

use crate::vr_captures::{ActiveMp4Recording, RecordingTarget, Then};
use crate::{fb, kprintln, vr_runtime};

use super::super::helpers::target_desktop_dims;
use super::super::state::{CROP_RECORDER_CHANNEL, ChannelPhase, SAVES_RECORDING, VrHostState};

impl VrHostState {
    pub(in crate::vr_host) fn toggle_recording(&mut self, _now_ns: u64, out_tcp: &mut Vec<u8>) {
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

    pub(in crate::vr_host) fn start_crop_recording(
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
}
