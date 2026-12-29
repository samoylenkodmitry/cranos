use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_60hz_pass3_compose_vr_livewin_hotpath::{
    VrBenchProfileScoreView, append_vr_benchmark_report_json_into,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    write_vr_recommend_state_json_into, write_vr_virtual_display_label_into,
};
use cranos_runtime::usb_ipv6::UsbIpv6Stack;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    VrHostStatusView, VrPendingApprovalView, VrRuntimeStatusView, VrSessionSotaView,
    VrSessionStatusView, write_vr_lifted_window_label_into, write_vr_status_json_into,
};
use cranvr_host_core::bitrate;
use cranvr_proto::message::{DESKTOP_STREAM, Focus, window_stream};

use crate::{fb, net, vr_captures, vr_runtime};

use super::super::helpers::*;
use super::super::state::{ChannelPhase, HOST_DISPLAY_NAME};
use super::poll::{host_lock, with_host};

/// Snapshot of a CranVR virtual display or lifted window stream for System Settings -> Displays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualDisplaySummary {
    pub stream_id: u8,
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub transport: String,
    pub fps: u32,
}

/// Diagnostic JSON status for `GET /vr/status`. Safe to call while holding `NET_STATE` because
/// it acquires only `VR_HOST` (leaf lock).
pub fn status_json() -> String {
    with_host(|st| {
        let fp = st.fingerprint();
        let usb_ipv6 = st.usb_stack.as_ref().map(UsbIpv6Stack::host_ip);
        let rt = vr_runtime::summary();
        let active_channels = st.channels.iter().filter(|c| !c.is_idle()).count();
        let pending = st
            .session
            .as_ref()
            .and_then(|s| s.pending_approval.as_ref())
            .map(|p| VrPendingApprovalView {
                client: p.caps.name.as_str(),
                code: p.code,
                client_key: &p.client_key,
            });
        let udp = net::vr_udp_counts();
        let session = st.session.as_ref().map(|s| {
            let video = s.video(rt.game_runs);
            VrSessionStatusView {
                transport: s.transport.label(),
                running: s.core.is_running(),
                client: s.caps.as_ref().map(|c| c.name.as_str()),
                desktop_enabled: s.desktop_wish.enabled,
                lifted_windows: s.lifted.len(),
                recording: s.recording_state.running,
                frames_sent: s.frames_sent(),
                eye_frames_sent: s.eyes.frames,
                eye_packetization_errors: s.eyes.failures,
                display_frames_sent: s.displays.frames,
                display_packetization_errors: s.displays.failures,
                fps: video.fps,
                mbps: video.mbps,
                stream: s.stream.as_ref().map(stream_params_view),
                timing: timing_view(s),
                capture_source: s.capture_source.key(),
                sync_headset_captures: s.sync_headset_captures,
                sota: VrSessionSotaView {
                    adaptive_bitrate_bps: s.bitrate_ctrl.as_ref().map(bitrate::Control::target),
                    bitrate_ceiling_bps: s.bitrate_ctrl.as_ref().map(bitrate::Control::ceiling),
                    paced_drops: s.paced_drops,
                    ltr_refreshes: s.ltr_refreshes_total,
                    idr_recoveries: s.idr_recoveries_total,
                    hand_fallback_frames: s.hand_fallback_frames,
                },
            }
        });
        let mut recommend_json = String::with_capacity(512);
        let rec_view = recommend_state_view(&st.recommend);
        write_vr_recommend_state_json_into(&mut recommend_json, &rec_view);
        let benchmark_report_json = st.last_bench_report.as_ref().map(|r| {
            let mut buf = String::with_capacity(64 + r.gpu.len() + r.profiles.len() * 224);
            append_vr_benchmark_report_json_into(
                &mut buf,
                &r.gpu,
                r.profiles.iter().map(|p| VrBenchProfileScoreView {
                    id: &p.id,
                    codec: &p.codec,
                    foveation: &p.foveation,
                    eye_width: p.eye_width,
                    eye_height: p.eye_height,
                    encoded_width: p.encoded_width,
                    encoded_height: p.encoded_height,
                    ten_bit: p.ten_bit,
                    slices: p.slices,
                    render_ms: p.render_ms,
                    gpu_ms: p.gpu_ms,
                    encode_ms: p.encode_ms,
                    encode_p95_ms: p.encode_p95_ms,
                    max_fps: p.max_fps,
                    avg_kb: p.avg_kb,
                }),
            );
            buf
        });
        let mut out = String::with_capacity(
            1536 + recommend_json.len() + benchmark_report_json.as_deref().map_or(0, str::len),
        );
        write_vr_status_json_into(
            &mut out,
            &VrHostStatusView {
                protocol_version: cranvr_proto::PROTOCOL_VERSION,
                host_name: HOST_DISPLAY_NAME,
                fingerprint: &fp,
                paired_count: st.paired_keys.len(),
                usb_ipv6,
                discovery_replies: st.discovery_replies,
                sessions_accepted: st.sessions_accepted,
                gpu_lease_held: st.lease.is_some(),
                gpu_lease_acquiring: st.lease_acquiring.is_some(),
                gpu_lease_error: st.lease_error.as_deref(),
                nvenc_active_channels: active_channels,
                captures_stored: vr_captures::capture_count(),
                stream_prefs: st.stream_prefs,
                recommend_json_raw: &recommend_json,
                benchmark_report_json_raw: benchmark_report_json.as_deref(),
                pending_approval: pending,
                session,
                vr_runtime: VrRuntimeStatusView {
                    game_runs: rt.game_runs,
                    game_name: rt.game_name.as_deref(),
                    game_fps: st
                        .session
                        .as_ref()
                        .filter(|_| rt.game_runs)
                        .map_or(0.0, |s| s.eyes.input_fps),
                    eye_queue_overflows: rt.eye_queue_overflows,
                    idr_requests_issued: rt.idr_requests_issued,
                    idr_requests_suppressed: rt.idr_requests_suppressed,
                    ipv4_udp_attempted: udp.0,
                    ipv4_udp_rejected: udp.1,
                    usb_udp_attempted: st.usb_udp_attempted,
                    usb_udp_rejected: st.usb_udp_rejected,
                    ipv4_tcp_rejected: st.ipv4_tcp_rejected,
                    usb_tcp_rejected: st.usb_tcp_rejected,
                    focus: match rt.focus {
                        Focus::Focused => "focused",
                        Focus::Visible => "visible",
                        Focus::Hidden => "hidden",
                    },
                    tracking_samples: rt.tracking_samples,
                    eye_frames_submitted: rt.eye_frames_submitted,
                    mic_packets_received: rt.mic_packets_received,
                    host_audio_skipped_frames: rt.host_audio_skipped_frames,
                    game_audio_queue_overflows: rt.game_audio_queue_overflows,
                },
            },
        );
        out
    })
}

/// Returns active CranVR virtual display streams for System Settings -> Displays.
pub fn virtual_displays_summary() -> Vec<VirtualDisplaySummary> {
    let guard = host_lock();
    let Some(st) = guard.as_ref().filter(|st| st.initialized) else {
        return Vec::new();
    };
    let Some(sess) = st.session.as_ref().filter(|s| s.core.is_running()) else {
        return Vec::new();
    };
    let transport = sess.transport.label();
    let mut out = Vec::with_capacity(1 + sess.lifted.len());
    let (dw, dh) = fb::screen_dims();
    if sess.desktop_wish.enabled || !st.channels.iter().all(ChannelPhase::is_idle) {
        let (w, h) = target_desktop_dims(dw, dh, sess.desktop_wish.max_width);
        let mut label = String::with_capacity(48);
        write_vr_virtual_display_label_into(
            &mut label,
            sess.caps.as_ref().map(|c| c.name.as_str()),
        );
        out.push(VirtualDisplaySummary {
            stream_id: DESKTOP_STREAM,
            label,
            width: w,
            height: h,
            transport: String::from(transport),
            fps: sess
                .stream
                .as_ref()
                .map_or(u32::from(sess.desktop_wish.max_fps), |s| {
                    s.refresh_hz as u32
                }),
        });
    }
    for lifted in &sess.lifted {
        let label = if lifted.title.is_empty() {
            let mut s = String::with_capacity(24);
            write_vr_lifted_window_label_into(&mut s, u64::from(lifted.window_id));
            s
        } else {
            lifted.title.clone()
        };
        out.push(VirtualDisplaySummary {
            stream_id: window_stream(lifted.slot as u8),
            label,
            width: lifted.size_px[0],
            height: lifted.size_px[1],
            transport: String::from(transport),
            fps: lifted.wish.map_or(60, |w| u32::from(w.max_fps)),
        });
    }
    out
}
