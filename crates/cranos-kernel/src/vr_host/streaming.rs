use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::task::{Context, Poll, Waker};

use cranos_runtime::gpu_protocol::NvencInitReq;
use cranos_runtime::gpu_service::HOST_NVENC_CHANNELS;
use cranos_runtime::host_desktop::DesktopPixelFormat;
use cranos_runtime::host_nvenc::HostNvencEvent;
use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::assign_vec_u8_reusing_capacity;
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    vr_assign_single_slice, vr_cursor_should_send, vr_cursor_uv,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranos_runtime::usb_ipv6::{UsbIpv6Event, UsbIpv6Stack};
use cranvr_host_core::bitrate;
use cranvr_host_core::locate_window;
use cranvr_proto::message::{
    Cursor, DESKTOP_STREAM, DesktopParams, HostDatagram, HostMsg, RejectReason, window_stream,
};
use cranvr_proto::wire::Rect;

use crate::desktop_bridge::{self};
use crate::gpu_bridge::{self};
use crate::net::{self, CRANVR_MEDIA_PORT, CRANVR_PORT};
use crate::vr_bench::BENCH_CHANNEL;
use crate::vr_captures::{ParameterSets, RecordingTarget, inspect_annex_b};
use crate::vr_menu::{self};
use crate::{fb, kprintln, vr_runtime};

use super::helpers::*;
use super::state::*;

impl VrHostState {
    pub(super) fn poll_gpu_lease(&mut self, now_ns: u64) {
        const LEASE_IDLE_GRACE_NS: u64 = 2_000_000_000;
        let want_nvenc = self.any_nvenc_demand();
        if want_nvenc {
            self.lease_idle_since_ns = None;
            if self.lease.is_none()
                && self.lease_acquiring.is_none()
                && now_ns >= self.lease_retry_after_ns
            {
                kprintln!("[vr] acquiring on-demand GPU-service NVENC lease");
                self.lease_acquiring = Some(Box::pin(gpu_bridge::acquire_host_vr_service()));
            }
            if let Some(fut) = self.lease_acquiring.as_mut() {
                let mut cx = Context::from_waker(Waker::noop());
                if let Poll::Ready(res) = fut.as_mut().poll(&mut cx) {
                    self.lease_acquiring = None;
                    match res {
                        Ok(lease) => {
                            kprintln!("[vr] GPU-service hardware NVENC co-processor ready");
                            self.lease = Some(lease);
                            self.lease_error = None;
                        }
                        Err(err) => {
                            kprintln!("[vr] GPU-service NVENC lease failed: {err}");
                            assign_str_reusing_capacity(
                                self.lease_error.get_or_insert_with(String::new),
                                &err,
                            );
                            self.lease_retry_after_ns =
                                now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                            if let Some(sess) = self.session.as_mut() {
                                sess.menu_notice = Some(err);
                            }
                        }
                    }
                }
            }
        } else {
            // Preserve the NVENC channels/lease across transient DisplayWish(false) blinks
            // while a Quest session is still connected (prevents black display flicker).
            let session_connected = self.session.as_ref().is_some_and(|s| s.core.is_running());
            if session_connected && (self.lease.is_some() || self.lease_acquiring.is_some()) {
                let idle_since = *self.lease_idle_since_ns.get_or_insert(now_ns);
                if now_ns.saturating_sub(idle_since) < LEASE_IDLE_GRACE_NS {
                    return;
                }
            }
            self.lease_idle_since_ns = None;
            self.lease_acquiring = None;
            for ch in 0..HOST_NVENC_CHANNELS {
                self.begin_channel_close(ch);
            }
            if self.lease.is_some() && !self.any_channel_active() {
                kprintln!("[vr] releasing idle GPU-service NVENC lease (zero Linux at rest)");
                self.lease = None;
            }
        }
    }

    pub(super) fn poll_nvenc_events(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        while let Some(ev) = gpu_bridge::pop_host_nvenc_event() {
            if self.recommend_bench.is_some() {
                let is_bench_ev = match &ev {
                    HostNvencEvent::ServiceLost => false,
                    HostNvencEvent::Initialized { channel, .. }
                    | HostNvencEvent::SlotAllocated { channel, .. }
                    | HostNvencEvent::Encoded { channel, .. }
                    | HostNvencEvent::SlotFreed { channel, .. }
                    | HostNvencEvent::Shutdown { channel, .. } => *channel == BENCH_CHANNEL,
                };
                if matches!(ev, HostNvencEvent::ServiceLost) {
                    if let Some(bench) = self.recommend_bench.as_mut() {
                        let out = bench.on_event(HostNvencEvent::ServiceLost);
                        self.apply_bench_outcome(out, now_ns, outbox);
                    }
                } else if is_bench_ev && self.channels[BENCH_CHANNEL].is_idle() {
                    let out = self
                        .recommend_bench
                        .as_mut()
                        .expect("recommend_bench active")
                        .on_event(ev);
                    self.apply_bench_outcome(out, now_ns, outbox);
                    continue;
                }
            }
            match ev {
                HostNvencEvent::ServiceLost => {
                    kprintln!("[vr] GPU-service NVENC lost; resetting host channels");
                    for phase in &mut self.channels {
                        *phase = ChannelPhase::Idle;
                    }
                    self.lease = None;
                    self.lease_acquiring = None;
                    self.lease_retry_after_ns = now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                }
                HostNvencEvent::Initialized { channel, result } => {
                    if channel >= HOST_NVENC_CHANNELS {
                        continue;
                    }
                    match result {
                        Ok(()) => {
                            if let ChannelPhase::InitPending { cfg } = self.channels[channel] {
                                let pitch = cfg.width * 4;
                                if gpu_bridge::host_nvenc_alloc_slot(channel, 0, pitch).is_ok() {
                                    self.channels[channel] = ChannelPhase::AllocSlot {
                                        cfg,
                                        next_slot: 0,
                                        pitches: [0, 0],
                                    };
                                } else {
                                    self.begin_channel_close(channel);
                                }
                            } else if self.channels[channel].is_closing() {
                                self.drive_channel_close(channel);
                            }
                        }
                        Err(err) => {
                            kprintln!("[vr] host NVENC ch{channel} init failed: {err}");
                            self.channels[channel] = ChannelPhase::Idle;
                            self.channel_retry_after_ns[channel] =
                                now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                        }
                    }
                }
                HostNvencEvent::SlotAllocated {
                    channel,
                    slot_id,
                    result,
                } => {
                    if channel >= HOST_NVENC_CHANNELS || slot_id >= 2 {
                        continue;
                    }
                    match result {
                        Ok(desc) => {
                            if let ChannelPhase::AllocSlot {
                                cfg,
                                next_slot,
                                mut pitches,
                            } = self.channels[channel]
                                && next_slot == slot_id
                            {
                                pitches[slot_id as usize] = desc.pitch_bytes;
                                if slot_id == 0 {
                                    if gpu_bridge::host_nvenc_alloc_slot(channel, 1, cfg.width * 4)
                                        .is_ok()
                                    {
                                        self.channels[channel] = ChannelPhase::AllocSlot {
                                            cfg,
                                            next_slot: 1,
                                            pitches,
                                        };
                                    } else {
                                        self.channels[channel] = ChannelPhase::Closing {
                                            has_slot: [true, false],
                                            in_flight: [false, false],
                                            freeing: [false, false],
                                            shutdown_sent: false,
                                        };
                                        self.drive_channel_close(channel);
                                    }
                                } else {
                                    self.channels[channel] = ChannelPhase::Ready {
                                        cfg,
                                        in_flight: [false, false],
                                        next_slot: 0,
                                        frame_index: 0,
                                        last_content_seq: 0,
                                        last_submit_ns: 0,
                                        force_idr: true,
                                        params: ParameterSets::default(),
                                        sent_params: false,
                                    };
                                    if !cfg.is_crop_recorder() {
                                        self.send_display_stream_params(cfg, now_ns, outbox);
                                    }
                                }
                            } else if let ChannelPhase::Closing { has_slot, .. } =
                                &mut self.channels[channel]
                            {
                                has_slot[slot_id as usize] = true;
                                self.drive_channel_close(channel);
                            }
                        }
                        Err(err) => {
                            kprintln!(
                                "[vr] host NVENC ch{channel} slot{slot_id} alloc failed: {err}"
                            );
                            let had0 = slot_id == 1;
                            self.channels[channel] = ChannelPhase::Closing {
                                has_slot: [had0, false],
                                in_flight: [false, false],
                                freeing: [false, false],
                                shutdown_sent: false,
                            };
                            self.channel_retry_after_ns[channel] =
                                now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                            self.drive_channel_close(channel);
                        }
                    }
                }
                HostNvencEvent::Encoded {
                    channel,
                    slot_id,
                    frame_index,
                    result,
                } => {
                    if channel >= HOST_NVENC_CHANNELS || slot_id >= 2 {
                        continue;
                    }
                    if let ChannelPhase::Closing { in_flight, .. } = &mut self.channels[channel] {
                        in_flight[slot_id as usize] = false;
                        self.drive_channel_close(channel);
                        continue;
                    }
                    let needs_cached_params = self
                        .session
                        .as_ref()
                        .is_some_and(|s| s.active_recording.is_some());
                    let mut cached_params = core::mem::take(&mut self.cached_params_scratch);
                    cached_params.clear();
                    let mut encoded_ready = None;
                    if let ChannelPhase::Ready {
                        cfg,
                        in_flight,
                        params,
                        sent_params,
                        force_idr,
                        ..
                    } = &mut self.channels[channel]
                    {
                        in_flight[slot_id as usize] = false;
                        match result {
                            Ok(frame) => {
                                let info = inspect_annex_b(
                                    cfg.codec,
                                    &frame.bitstream,
                                    params,
                                    &mut self.nal_scratch,
                                );
                                let send_cfg = if (info.params_changed || !*sent_params)
                                    && !params.is_empty()
                                {
                                    *sent_params = true;
                                    Some(params.as_bytes().to_vec())
                                } else {
                                    None
                                };
                                if needs_cached_params {
                                    cached_params.extend_from_slice(params.as_bytes());
                                }
                                encoded_ready = Some((
                                    *cfg,
                                    frame_index as u32,
                                    info.keyframe,
                                    send_cfg,
                                    frame.bitstream,
                                ));
                            }
                            Err(err) => {
                                kprintln!("[vr] host NVENC ch{channel} encode error: {err}");
                                *force_idr = true;
                            }
                        }
                    }
                    if let Some((cfg, frame_idx, keyframe, send_cfg, bitstream)) = encoded_ready {
                        self.deliver_encoded_channel_frame(
                            cfg,
                            frame_idx,
                            keyframe,
                            send_cfg,
                            &cached_params,
                            &bitstream,
                            now_ns,
                            outbox,
                        );
                    }
                    cached_params.clear();
                    self.cached_params_scratch = cached_params;
                }
                HostNvencEvent::SlotFreed {
                    channel, slot_id, ..
                } => {
                    if channel >= HOST_NVENC_CHANNELS || slot_id >= 2 {
                        continue;
                    }
                    if let ChannelPhase::Closing {
                        has_slot, freeing, ..
                    } = &mut self.channels[channel]
                    {
                        has_slot[slot_id as usize] = false;
                        freeing[slot_id as usize] = false;
                        self.drive_channel_close(channel);
                    }
                }
                HostNvencEvent::Shutdown { channel, .. } => {
                    if channel < HOST_NVENC_CHANNELS {
                        self.channels[channel] = ChannelPhase::Idle;
                    }
                }
            }
        }
    }

    pub(super) fn send_display_stream_params(
        &mut self,
        cfg: ChannelConfig,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let Some(sess) = self.session.as_mut() else {
            self.reclaim_tcp_scratch(out_tcp);
            return;
        };
        let params = DesktopParams {
            stream: cfg.stream,
            codec: cfg.codec,
            size: [cfg.width, cfg.height],
            points: [cfg.points[0] as f32, cfg.points[1] as f32],
            max_fps: cfg.fps as f32,
            bitrate_bps: u64::from(cfg.bitrate_bps),
            full_range: true,
            flipped: false,
            cursor_in_video: false,
        };
        let _ = sess.core.send_control(
            &HostMsg::DisplayStream {
                stream: cfg.stream,
                params: Some(params),
            },
            &mut out_tcp,
        );
        let transport = sess.transport;
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn deliver_encoded_channel_frame(
        &mut self,
        cfg: ChannelConfig,
        frame_idx: u32,
        keyframe: bool,
        send_cfg: Option<Vec<u8>>,
        cached_params: &[u8],
        bitstream: &[u8],
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut udp_arena = core::mem::take(&mut self.udp_arena);
        udp_arena.clear();
        let mut auto_finish_crop = false;
        let mut send_failed = false;
        let transport = {
            let Some(sess) = self.session.as_mut() else {
                self.tcp_scratch = out_tcp;
                self.udp_arena = udp_arena;
                return;
            };
            if cfg.is_crop_recorder() {
                if let Some(rec) = sess.active_recording.as_mut()
                    && matches!(rec.target, RecordingTarget::CropChannel { .. })
                {
                    rec.push_video(now_ns, keyframe, cached_params, bitstream);
                    if rec.is_full() {
                        auto_finish_crop = true;
                    }
                }
                sess.transport
            } else {
                if let Some(config) = send_cfg {
                    let _ = sess.core.send_control(
                        &HostMsg::DecoderConfig {
                            stream: cfg.stream,
                            codec: cfg.codec,
                            config,
                        },
                        &mut out_tcp,
                    );
                }
                sess.frame_meta_scratch.stream = cfg.stream;
                sess.frame_meta_scratch.frame = frame_idx;
                sess.frame_meta_scratch.slice = 0;
                sess.frame_meta_scratch.key = keyframe;
                sess.frame_meta_scratch.tracking_sample = 0;
                sess.frame_meta_scratch.target_display = 0;
                sess.frame_meta_scratch.sent = now_ns;
                vr_assign_single_slice(
                    &mut sess.frame_meta_scratch.slices,
                    Rect {
                        x: 0,
                        y: 0,
                        w: cfg.width,
                        h: cfg.height,
                    },
                );
                let result = sess.core.send_unit(
                    &sess.frame_meta_scratch,
                    bitstream,
                    &sess.parity,
                    &mut out_tcp,
                    |raw| udp_arena.push(raw),
                );
                if result.is_err() {
                    send_failed = true;
                }
                sess.displays.record(result.ok().map(|stats| stats.bytes));
                if let Some(rec) = sess.active_recording.as_mut()
                    && rec.target == RecordingTarget::Stream(cfg.stream)
                {
                    rec.push_video(now_ns, keyframe, cached_params, bitstream);
                    if rec.is_full() {
                        auto_finish_crop = true;
                    }
                }
                sess.transport
            }
        };
        if send_failed {
            for ch in &mut self.channels {
                if let ChannelPhase::Ready {
                    cfg: ch_cfg,
                    force_idr,
                    ..
                } = ch
                    && ch_cfg.stream == cfg.stream
                {
                    *force_idr = true;
                }
            }
        }
        if auto_finish_crop {
            self.toggle_recording(now_ns, &mut out_tcp);
        }
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.emit_udp_arena_to_peer(transport, &udp_arena, outbox);
        udp_arena.clear_bounded(256 * 1024, 512);
        self.udp_arena = udp_arena;
        self.reclaim_tcp_scratch(out_tcp);
    }

    pub(super) fn desired_channel_config(&self, ch: usize) -> Option<ChannelConfig> {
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

    pub(super) fn pump_nvenc_channels(&mut self, now_ns: u64) {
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

    pub(super) fn poll_cursor_and_session_updates(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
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

    pub(super) fn poll_usb_transport(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        let attached = net::usb::is_attached();
        if attached && self.usb_stack.is_none() {
            net::usb::set_host_active(true);
            let dev_mac = net::usb::device_mac();
            let stack = UsbIpv6Stack::new(dev_mac, CRANVR_PORT);
            let ip = stack.host_ip();
            kprintln!(
                "[vr] bare-metal USB 3.0 IPv6 link up ({:02x}{:02x}::{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x})",
                ip[0],
                ip[1],
                ip[8],
                ip[9],
                ip[10],
                ip[11],
                ip[12],
                ip[13],
                ip[14],
                ip[15]
            );
            self.usb_stack = Some(stack);
        } else if !attached && self.usb_stack.is_some() {
            kprintln!("[vr] USB 3.0 CDC-NCM detached");
            self.usb_stack = None;
            if self
                .session
                .as_ref()
                .is_some_and(|s| s.transport.is_cable())
            {
                self.teardown_session("USB cable detached", now_ns, outbox);
            }
            return;
        }

        let mut events = core::mem::take(&mut self.usb_events_scratch);
        events.clear();
        if let Some(stack) = self.usb_stack.as_mut() {
            for _ in 0..128 {
                let Some(frame) = net::usb::host_recv() else {
                    break;
                };
                stack.handle_frame(&frame, now_ns);
            }
            stack.poll_timers(now_ns);
            while let Some(ev) = stack.pop_event() {
                events.push(ev);
            }
        }

        for ev in events.drain(..) {
            match ev {
                UsbIpv6Event::Udp {
                    src_ip,
                    src_mac,
                    src_port,
                    dst_port,
                    payload,
                } => {
                    if dst_port == CRANVR_PORT {
                        self.handle_discovery_udp_usb(src_ip, src_mac, src_port, &payload);
                    } else if dst_port == CRANVR_MEDIA_PORT {
                        self.feed_session_udp_usb(
                            src_ip, src_mac, src_port, payload, now_ns, outbox,
                        );
                    }
                }
                UsbIpv6Event::TcpAccepted {
                    conn_id,
                    peer_ip,
                    peer_mac,
                    ..
                } => {
                    self.accept_transport_conn(
                        PeerTransport::UsbIpv6 {
                            conn_id,
                            peer_ip,
                            peer_mac,
                            udp_port: None,
                        },
                        now_ns,
                        outbox,
                    );
                }
                UsbIpv6Event::TcpData { conn_id, data } => {
                    self.feed_session_tcp(|tr| tr.matches_usb_conn(conn_id), &data, now_ns, outbox);
                }
                UsbIpv6Event::TcpClosed { conn_id } => {
                    if self
                        .session
                        .as_ref()
                        .is_some_and(|s| s.transport.matches_usb_conn(conn_id))
                    {
                        self.teardown_session("USB TCP closed", now_ns, outbox);
                    }
                }
            }
        }
        if events.capacity() > 128 {
            events.shrink_to(128);
        }
        self.usb_events_scratch = events;

        self.flush_usb_tx();
    }

    pub(super) fn flush_usb_tx(&mut self) {
        if let Some(stack) = self.usb_stack.as_mut() {
            net::usb::flush_tx(stack);
        }
    }
}
