use alloc::vec::Vec;

use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::vr_assign_single_slice;
use cranvr_proto::message::{DesktopParams, HostMsg};
use cranvr_proto::wire::Rect;

use crate::vr_captures::RecordingTarget;

use super::super::state::*;

impl VrHostState {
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
}
