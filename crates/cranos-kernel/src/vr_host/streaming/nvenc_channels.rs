use alloc::string::String;

use cranos_runtime::gpu_protocol::NvencInitReq;
use cranos_runtime::gpu_service::HOST_NVENC_CHANNELS;
use cranos_runtime::host_desktop::DesktopPixelFormat;
use cranvr_proto::message::{DESKTOP_STREAM, window_stream};

use crate::fb;
use crate::gpu_bridge;
use crate::vr_bench::BENCH_CHANNEL;
use crate::vr_captures::RecordingTarget;

use super::super::helpers::*;
use super::super::state::*;

impl VrHostState {
    fn desired_channel_config(&self, ch: usize) -> Option<ChannelConfig> {
        let sess = self.session.as_ref()?;
        if !sess.core.is_running() || self.lease.is_none() || !gpu_bridge::is_host_nvenc_available()
        {
            return None;
        }
        let codec = sess.preferred_video_codec();
        let (disp_w, disp_h, disp_fmt) =
            fb::live_fb_info().map_or((0, 0, DesktopPixelFormat::Bgrx8), |i| {
                (
                    i.width,
                    i.height,
                    if i.is_bgrx {
                        DesktopPixelFormat::Bgrx8
                    } else {
                        DesktopPixelFormat::Rgbx8
                    },
                )
            });
        if disp_w < 64 || disp_h < 64 {
            return None;
        }
        if ch == 0 {
            if !sess.desktop_wish.enabled {
                return None;
            }
            if self.desktop_idle_slept_seq != 0
                && sess.active_recording.is_none()
                && fb::content_seq() == self.desktop_idle_slept_seq
            {
                return None;
            }
            let (w, h) = target_desktop_dims(disp_w, disp_h, sess.desktop_wish.max_width);
            return Some(ChannelConfig {
                stream: DESKTOP_STREAM,
                window_id: None,
                crop_px: None,
                width: w,
                height: h,
                points: [disp_w, disp_h],
                fps: u32::from(sess.desktop_wish.max_fps).clamp(15, 120),
                bitrate_bps: DESKTOP_BITRATE_BPS as u32,
                codec,
                pixel_format: disp_fmt,
            });
        }
        if ch == BENCH_CHANNEL && self.recommend_bench.is_some() {
            return None;
        }
        if ch == CROP_RECORDER_CHANNEL
            && let Some(rec) = sess.active_recording.as_ref()
            && let RecordingTarget::CropChannel { crop_px, .. } = rec.target
        {
            return Some(ChannelConfig {
                stream: CROP_RECORDER_STREAM,
                window_id: None,
                crop_px: Some(crop_px),
                width: crop_px[2] & !1,
                height: crop_px[3] & !1,
                points: [crop_px[2], crop_px[3]],
                fps: 60,
                bitrate_bps: CROP_BITRATE_BPS as u32,
                codec,
                pixel_format: disp_fmt,
            });
        }
        let slot = ch - 1;
        let entry = sess.lifted.iter().find(|l| l.slot == slot)?;
        let wish = entry.wish.filter(|w| w.enabled)?;
        let (w, h) = target_desktop_dims(entry.size_px[0], entry.size_px[1], wish.max_width);
        let win_fmt = if entry.isolated_surface {
            DesktopPixelFormat::Rgbx8
        } else {
            disp_fmt
        };
        Some(ChannelConfig {
            stream: window_stream(slot as u8),
            window_id: Some(entry.window_id),
            crop_px: None,
            width: w,
            height: h,
            points: entry.points,
            fps: u32::from(wish.max_fps).clamp(15, 120),
            bitrate_bps: WINDOW_BITRATE_BPS as u32,
            codec,
            pixel_format: win_fmt,
        })
    }

    pub(in crate::vr_host) fn pump_nvenc_channels(&mut self, now_ns: u64) {
        if !gpu_bridge::is_host_nvenc_available() {
            return;
        }
        let grant_id = match self.session.as_ref().and_then(|s| s.desktop_grant_id) {
            Some(g) => g,
            None => return,
        };

        const DESKTOP_NVENC_IDLE_SLEEP_NS: u64 = 5_000_000_000;
        let recording_active = self
            .session
            .as_ref()
            .is_some_and(|s| s.active_recording.is_some());
        let cur_fb_seq = fb::content_seq();
        if self.desktop_idle_slept_seq != 0
            && (recording_active || cur_fb_seq != self.desktop_idle_slept_seq)
        {
            self.desktop_idle_slept_seq = 0;
        }
        if !recording_active
            && let ChannelPhase::Ready {
                in_flight,
                last_content_seq,
                last_submit_ns,
                force_idr,
                ..
            } = self.channels[0]
            && !in_flight[0]
            && !in_flight[1]
            && !force_idr
            && last_submit_ns != 0
            && last_content_seq != 0
            && cur_fb_seq == last_content_seq
            && now_ns.saturating_sub(last_submit_ns) >= DESKTOP_NVENC_IDLE_SLEEP_NS
        {
            self.desktop_idle_slept_seq = last_content_seq;
            self.begin_channel_close(0);
        }

        for ch in 0..HOST_NVENC_CHANNELS {
            let desired = self.desired_channel_config(ch);
            match (&self.channels[ch], desired) {
                (ChannelPhase::Idle, Some(cfg)) => {
                    if now_ns < self.channel_retry_after_ns[ch] {
                        continue;
                    }
                    let req = NvencInitReq {
                        width: cfg.width,
                        height: cfg.height,
                        fps_num: cfg.fps,
                        fps_den: 1,
                        bitrate_bps: cfg.bitrate_bps,
                        max_bitrate_bps: cfg.bitrate_bps.saturating_add(cfg.bitrate_bps / 2),
                        codec: cfg.nvenc_codec_u32(),
                        format: cfg.nvenc_format_u32(),
                    };
                    if gpu_bridge::host_nvenc_init(ch, req).is_ok() {
                        self.channels[ch] = ChannelPhase::InitPending { cfg };
                    }
                }
                (ChannelPhase::Closing { .. }, _) => {
                    self.drive_channel_close(ch);
                }
                (phase, None) if !phase.is_idle() => {
                    self.begin_channel_close(ch);
                }
                (phase, Some(want)) if phase.config().is_some_and(|cur| cur != want) => {
                    self.begin_channel_close(ch);
                }
                _ => {}
            }

            // Submit a new frame when channel is Ready, paced, and has a free double-buffer slot.
            let submit_plan = match &self.channels[ch] {
                ChannelPhase::Ready {
                    cfg,
                    in_flight,
                    next_slot,
                    frame_index,
                    last_content_seq,
                    last_submit_ns,
                    force_idr,
                    ..
                } => {
                    let interval_ns = 1_000_000_000u64 / u64::from(cfg.fps.max(1));
                    let due = *last_submit_ns == 0
                        || now_ns.saturating_sub(*last_submit_ns) >= interval_ns;
                    let slot = *next_slot as usize;
                    if due && !in_flight[slot] {
                        Some((
                            *cfg,
                            *next_slot,
                            *frame_index,
                            *last_content_seq,
                            *force_idr,
                        ))
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let Some((cfg, slot_id, frame_idx, last_seq, force_idr)) = submit_plan else {
                continue;
            };
            let after_seq = if force_idr || cfg.is_crop_recorder() {
                0
            } else {
                last_seq
            };
            let snap_res = if let Some(win_id) = cfg.window_id {
                self.snapshot_window_into_scratch(grant_id, win_id, after_seq)
            } else {
                self.snapshot_display_into_scratch(grant_id, after_seq)
            };
            let Ok(meta) = snap_res else {
                continue;
            };
            if meta.pixel_format != cfg.pixel_format {
                self.begin_channel_close(ch);
                continue;
            }
            let write_res = if let Some([cx, cy, cw, ch_px]) = cfg.crop_px {
                let row_bytes = (cw as usize) * 4;
                let src_stride = meta.stride_bytes as usize;
                let start = (cy as usize)
                    .saturating_mul(src_stride)
                    .saturating_add((cx as usize).saturating_mul(4));
                let need_end = start
                    .saturating_add(
                        (ch_px as usize)
                            .saturating_sub(1)
                            .saturating_mul(src_stride),
                    )
                    .saturating_add(row_bytes);
                if need_end <= meta.byte_len && cw == cfg.width && ch_px == cfg.height {
                    gpu_bridge::host_nvenc_write_slot_rows(
                        ch,
                        slot_id,
                        row_bytes,
                        src_stride,
                        &self.capture_scratch[start..meta.byte_len],
                    )
                } else {
                    Err(String::from("crop bounds exceeded display snapshot"))
                }
            } else if meta.width == cfg.width && meta.height == cfg.height {
                gpu_bridge::host_nvenc_write_slot_rows(
                    ch,
                    slot_id,
                    (cfg.width as usize) * 4,
                    meta.stride_bytes as usize,
                    &self.capture_scratch[..meta.byte_len],
                )
            } else {
                downsample_32bpp(
                    &self.capture_scratch[..meta.byte_len],
                    meta.width,
                    meta.height,
                    meta.stride_bytes as usize,
                    cfg.width,
                    cfg.height,
                    &mut self.scale_scratch,
                );
                gpu_bridge::host_nvenc_write_slot_rows(
                    ch,
                    slot_id,
                    (cfg.width as usize) * 4,
                    (cfg.width as usize) * 4,
                    &self.scale_scratch[..(cfg.width as usize * cfg.height as usize * 4)],
                )
            };
            if write_res.is_ok()
                && gpu_bridge::host_nvenc_encode_slot(ch, slot_id, u64::from(frame_idx), force_idr)
                    .is_ok()
                && let ChannelPhase::Ready {
                    in_flight,
                    next_slot,
                    frame_index,
                    last_content_seq,
                    last_submit_ns,
                    force_idr: fidr,
                    ..
                } = &mut self.channels[ch]
            {
                in_flight[slot_id as usize] = true;
                *next_slot = 1 - slot_id;
                *frame_index = frame_index.wrapping_add(1);
                *last_content_seq = meta.content_seq;
                *last_submit_ns = now_ns;
                *fidr = false;
            }
        }
    }
}
