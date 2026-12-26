#![forbid(unsafe_code)]
//! Zero-allocation `#![no_std]` hot-path JSON streamers, hex/code encoders, and diagnostic
//! formatters for the 120 FPS CranVR host (`vr_host`), 60 Hz live guest windows (`live_window`),
//! Venus/Vulkan host (`gpu_bridge`, `vulkan_host`), and bare-metal GPU compositor (`gpu_compositor`,
//! `wgpu_custom`).

use alloc::string::String;

use crate::vr_bus::Codec as BusCodec;
use crate::vr_host_hotpath::{
    write_ipv6_link_local, write_json_f32, write_json_opt_f32, write_json_opt_str,
    write_json_opt_u32, write_json_opt_u64, write_json_str,
};
use crate::vr_presentation::StreamPreferences;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

fn push_u64_dec(out: &mut String, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_i64_dec(out: &mut String, v: i64) {
    if v < 0 {
        out.push('-');
    }
    push_u64_dec(out, v.unsigned_abs());
}

fn push_u8_2x(out: &mut String, v: u8) {
    let bytes = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0xF) as usize]];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

fn push_hex_raw(out: &mut String, mut v: u64, min_digits: usize) {
    let mut buf = [b'0'; 16];
    let mut i = buf.len();
    let mut count = 0usize;
    loop {
        i -= 1;
        buf[i] = HEX_LOWER[(v & 0xF) as usize];
        v >>= 4;
        count += 1;
        if v == 0 && count >= min_digits {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_hex_prefixed(out: &mut String, v: u64, min_digits: usize) {
    out.push_str("0x");
    push_hex_raw(out, v, min_digits);
}

fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

fn push_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => push_u64_dec(out, n),
        None => out.push_str("null"),
    }
}

fn push_rgba4(out: &mut String, px: [u8; 4]) {
    out.push('[');
    push_u64_dec(out, u64::from(px[0]));
    out.push(',');
    push_u64_dec(out, u64::from(px[1]));
    out.push(',');
    push_u64_dec(out, u64::from(px[2]));
    out.push(',');
    push_u64_dec(out, u64::from(px[3]));
    out.push(']');
}

/// Appends lowercase hexadecimal bytes into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_hex_lower_into(out: &mut String, bytes: &[u8]) {
    for &b in bytes {
        push_u8_2x(out, b);
    }
}

/// Returns `true` when `hex` equals the exact lowercase hexadecimal encoding of `bytes` without
/// allocating a temporary hex string.
pub fn hex_matches_bytes(bytes: &[u8], hex: &str) -> bool {
    let hb = hex.as_bytes();
    if hb.len() != bytes.len().saturating_mul(2) {
        return false;
    }
    for (i, &b) in bytes.iter().enumerate() {
        if hb[i * 2] != HEX_LOWER[(b >> 4) as usize]
            || hb[i * 2 + 1] != HEX_LOWER[(b & 0xF) as usize]
        {
            return false;
        }
    }
    true
}

/// Appends a CranVR pairing code (`"DDD DDD"`, matching `cranvr_proto::identity::format_code`)
/// into `out` with zero heap allocations once `out` has capacity.
pub fn write_vr_pairing_code_into(out: &mut String, code: u32) {
    let mut digits = [b'0'; 10];
    let mut n = code;
    let mut pos = digits.len();
    loop {
        pos -= 1;
        digits[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let start = pos.min(digits.len() - 6);
    let slice = &digits[start..];
    let mid = slice.len() / 2;
    if let Ok(first) = core::str::from_utf8(&slice[..mid]) {
        out.push_str(first);
    }
    out.push(' ');
    if let Ok(second) = core::str::from_utf8(&slice[mid..]) {
        out.push_str(second);
    }
}

/// Active negotiated VR stream parameters for JSON status streaming.
#[derive(Clone, Copy, Debug)]
pub struct VrStreamParamsView<'a> {
    /// Per-eye frame dimensions `[width, height]`.
    pub eye_size: [u32; 2],
    /// Target refresh rate in Hz.
    pub refresh_hz: f32,
    /// Video bitrate in Mbps (`bitrate_bps / 1_000_000`).
    pub bitrate_mbps: u64,
    /// Negotiated codec label (`"hevc"` or `"h264"`).
    pub codec: &'a str,
    /// Whether the stream flips Y.
    pub flip_y: bool,
}

/// Rolling VR motion-to-photon timing snapshot for JSON status streaming.
#[derive(Clone, Copy, Debug)]
pub struct VrTimingView {
    /// Total presentation timing samples observed.
    pub samples: u64,
    /// Median pose-prediction horizon in milliseconds.
    pub horizon_ms: Option<f32>,
    /// Rolling mean headset decode time in milliseconds.
    pub decode_ms_mean: Option<f32>,
    /// Rolling mean pose-to-decode time in milliseconds.
    pub pose_to_decode_ms_mean: Option<f32>,
    /// Rolling mean pose-to-display latency in milliseconds.
    pub pose_to_display_ms_mean: Option<f32>,
    /// Minimum observed pose-to-display latency in milliseconds.
    pub pose_to_display_ms_min: Option<f32>,
    /// Maximum observed pose-to-display latency in milliseconds.
    pub pose_to_display_ms_max: Option<f32>,
}

/// Pending headset pairing approval view for `/vr/status` JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct VrPendingApprovalView<'a> {
    /// Headset display name.
    pub client: &'a str,
    /// Raw numeric pairing code.
    pub code: u32,
    /// Raw client public key bytes.
    pub client_key: &'a [u8],
}

/// SOTA adaptive transport counters for `/vr/status` JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct VrSessionSotaView {
    /// Current adaptive bitrate controller target in bps.
    pub adaptive_bitrate_bps: Option<u64>,
    /// Current adaptive bitrate ceiling in bps.
    pub bitrate_ceiling_bps: Option<u64>,
    /// Frames dropped by pacer.
    pub paced_drops: u64,
    /// Total long-term reference refreshes.
    pub ltr_refreshes: u64,
    /// Total IDR keyframe recoveries.
    pub idr_recoveries: u64,
    /// Frames synthesized with hand-tracking fallback.
    pub hand_fallback_frames: u64,
}

/// Active headset session metrics for `/vr/status` JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct VrSessionStatusView<'a> {
    /// Active transport label (`"usb"` / `"wifi"`).
    pub transport: &'a str,
    /// Whether the streaming core is running.
    pub running: bool,
    /// Connected headset name, if negotiated.
    pub client: Option<&'a str>,
    /// Whether desktop mirroring is enabled.
    pub desktop_enabled: bool,
    /// Count of desktop windows lifted into VR space.
    pub lifted_windows: usize,
    /// Whether video recording is currently running.
    pub recording: bool,
    /// Combined display + eye frames transmitted.
    pub frames_sent: u64,
    /// Eye-stream frames transmitted.
    pub eye_frames_sent: u64,
    /// Eye-stream packetization failures.
    pub eye_packetization_errors: u64,
    /// Display-stream frames transmitted.
    pub display_frames_sent: u64,
    /// Display-stream packetization failures.
    pub display_packetization_errors: u64,
    /// Measured frames per second.
    pub fps: f32,
    /// Measured video throughput in Mbps.
    pub mbps: f32,
    /// Active stream parameters, if negotiated.
    pub stream: Option<VrStreamParamsView<'a>>,
    /// Rolling timing metrics.
    pub timing: VrTimingView,
    /// Capture source key string.
    pub capture_source: &'a str,
    /// Whether headset captures are synchronized.
    pub sync_headset_captures: bool,
    /// Adaptive transport / recovery counters.
    pub sota: VrSessionSotaView,
}

/// VR runtime bridge counters for `/vr/status` JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct VrRuntimeStatusView<'a> {
    /// Whether a VR game is actively running.
    pub game_runs: bool,
    /// Active game display name, if any.
    pub game_name: Option<&'a str>,
    /// Measured game eye-frame input FPS.
    pub game_fps: f32,
    /// Eye-frame queue overflow count.
    pub eye_queue_overflows: u64,
    /// IDR requests issued to encoder.
    pub idr_requests_issued: u64,
    /// Duplicate IDR requests suppressed.
    pub idr_requests_suppressed: u64,
    /// IPv4 UDP datagrams attempted.
    pub ipv4_udp_attempted: u64,
    /// IPv4 UDP datagrams rejected.
    pub ipv4_udp_rejected: u64,
    /// USB IPv6 UDP datagrams attempted.
    pub usb_udp_attempted: u64,
    /// USB IPv6 UDP datagrams rejected.
    pub usb_udp_rejected: u64,
    /// IPv4 TCP connections rejected.
    pub ipv4_tcp_rejected: u64,
    /// USB IPv6 TCP connections rejected.
    pub usb_tcp_rejected: u64,
    /// Runtime focus state label (`"focused"`, `"visible"`, `"hidden"`).
    pub focus: &'a str,
    /// Total 6-DoF tracking samples delivered.
    pub tracking_samples: u64,
    /// Total eye frames submitted by the game.
    pub eye_frames_submitted: u64,
    /// Total headset microphone packets received.
    pub mic_packets_received: u64,
    /// Total host audio frames skipped.
    pub host_audio_skipped_frames: u64,
    /// Total game audio queue overflows.
    pub game_audio_queue_overflows: u64,
}

/// Complete top-level `GET /vr/status` snapshot for zero-allocation alphabetical JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct VrHostStatusView<'a> {
    /// CranVR protocol version.
    pub protocol_version: u16,
    /// Host display name.
    pub host_name: &'a str,
    /// Raw host identity fingerprint bytes.
    pub fingerprint: &'a [u8],
    /// Count of paired headset public keys.
    pub paired_count: usize,
    /// Active USB link-local IPv6 address, if attached.
    pub usb_ipv6: Option<[u8; 16]>,
    /// Discovery replies sent.
    pub discovery_replies: u64,
    /// Total headset sessions accepted.
    pub sessions_accepted: u64,
    /// Whether the GPU-service NVENC lease is held.
    pub gpu_lease_held: bool,
    /// Whether a GPU-service NVENC lease acquisition is inflight.
    pub gpu_lease_acquiring: bool,
    /// Last GPU-service lease error, if any.
    pub gpu_lease_error: Option<&'a str>,
    /// Active NVENC hardware channels.
    pub nvenc_active_channels: usize,
    /// Count of stored VR captures.
    pub captures_stored: usize,
    /// Current stream preferences.
    pub stream_prefs: StreamPreferences,
    /// Pre-serialized `recommend` JSON value.
    pub recommend_json_raw: &'a str,
    /// Optional pre-serialized `benchmark_report` JSON value.
    pub benchmark_report_json_raw: Option<&'a str>,
    /// Pending pairing approval, if any.
    pub pending_approval: Option<VrPendingApprovalView<'a>>,
    /// Active headset session, if connected.
    pub session: Option<VrSessionStatusView<'a>>,
    /// Live VR runtime counters.
    pub vr_runtime: VrRuntimeStatusView<'a>,
}

fn push_vr_stream_prefs_json(out: &mut String, prefs: StreamPreferences) {
    out.push_str("{\"bitrate_mbps\":");
    write_json_opt_u32(out, prefs.bitrate_mbps);
    out.push_str(",\"codec\":\"");
    out.push_str(match prefs.preferred_codec {
        BusCodec::Hevc => "hevc",
        BusCodec::H264 => "h264",
    });
    out.push_str("\",\"fps\":");
    push_u64_dec(out, u64::from(prefs.refresh_hz));
    out.push_str(",\"predict_poses\":");
    push_bool(out, prefs.predict_poses);
    out.push_str(",\"scale_pct\":");
    push_u64_dec(out, u64::from(prefs.scale_pct));
    out.push('}');
}

fn push_vr_stream_params_json(out: &mut String, p: &VrStreamParamsView<'_>) {
    out.push_str("{\"bitrate_mbps\":");
    push_u64_dec(out, p.bitrate_mbps);
    out.push_str(",\"codec\":");
    write_json_str(out, p.codec);
    out.push_str(",\"eye_size\":[");
    push_u64_dec(out, u64::from(p.eye_size[0]));
    out.push(',');
    push_u64_dec(out, u64::from(p.eye_size[1]));
    out.push_str("],\"flip_y\":");
    push_bool(out, p.flip_y);
    out.push_str(",\"refresh_hz\":");
    write_json_f32(out, p.refresh_hz);
    out.push('}');
}

fn push_vr_timing_json(out: &mut String, t: &VrTimingView) {
    out.push_str("{\"decode_ms_mean\":");
    write_json_opt_f32(out, t.decode_ms_mean);
    out.push_str(",\"horizon_ms\":");
    write_json_opt_f32(out, t.horizon_ms);
    out.push_str(",\"pose_to_decode_ms_mean\":");
    write_json_opt_f32(out, t.pose_to_decode_ms_mean);
    out.push_str(",\"pose_to_display_ms_max\":");
    write_json_opt_f32(out, t.pose_to_display_ms_max);
    out.push_str(",\"pose_to_display_ms_mean\":");
    write_json_opt_f32(out, t.pose_to_display_ms_mean);
    out.push_str(",\"pose_to_display_ms_min\":");
    write_json_opt_f32(out, t.pose_to_display_ms_min);
    out.push_str(",\"samples\":");
    push_u64_dec(out, t.samples);
    out.push('}');
}

/// Writes `GET /vr/stream` JSON matching `serde_json::json!` alphabetical key order byte-for-byte
/// with zero heap allocations once `out` has capacity.
pub fn write_vr_stream_config_json_into(
    out: &mut String,
    prefs: StreamPreferences,
    active_stream: Option<&VrStreamParamsView<'_>>,
    timing: Option<&VrTimingView>,
) {
    out.clear();
    out.push_str("{\"active_stream\":");
    match active_stream {
        Some(p) => push_vr_stream_params_json(out, p),
        None => out.push_str("null"),
    }
    out.push_str(",\"stream_prefs\":");
    push_vr_stream_prefs_json(out, prefs);
    out.push_str(",\"timing\":");
    match timing {
        Some(t) => push_vr_timing_json(out, t),
        None => out.push_str("null"),
    }
    out.push('}');
}

/// Writes `POST /vr/stream` JSON line matching `serde_json::json!` alphabetical key order
/// byte-for-byte with zero heap allocations once `out` has capacity.
pub fn write_vr_stream_update_json_into(
    out: &mut String,
    persisted: bool,
    persistence_warning: Option<&str>,
    message: &str,
    prefs: StreamPreferences,
    active_stream: Option<&VrStreamParamsView<'_>>,
) {
    out.clear();
    out.push_str("{\"active_stream\":");
    match active_stream {
        Some(p) => push_vr_stream_params_json(out, p),
        None => out.push_str("null"),
    }
    out.push_str(",\"message\":");
    write_json_str(out, message);
    out.push_str(",\"ok\":true,\"persisted\":");
    push_bool(out, persisted);
    out.push_str(",\"persistence_warning\":");
    write_json_opt_str(out, persistence_warning);
    out.push_str(",\"stream_prefs\":");
    push_vr_stream_prefs_json(out, prefs);
    out.push_str("}\n");
}

/// Writes `POST /vr/menu/request` JSON matching `serde_json::json!` alphabetical key order
/// byte-for-byte with zero heap allocations once `out` has capacity.
pub fn write_vr_menu_request_reply_json_into(
    out: &mut String,
    notice: Option<&str>,
    recommend_json_raw: &str,
) {
    out.clear();
    out.push_str("{\"notice\":");
    write_json_opt_str(out, notice);
    out.push_str(",\"ok\":true,\"recommend\":");
    out.push_str(recommend_json_raw);
    out.push('}');
}

/// Writes `GET /vr/status` JSON matching `serde_json::json!` alphabetical key order byte-for-byte
/// with zero heap allocations once `out` has capacity.
pub fn write_vr_status_json_into(out: &mut String, view: &VrHostStatusView<'_>) {
    out.clear();
    out.push_str("{\"benchmark_report\":");
    match view.benchmark_report_json_raw {
        Some(raw) => out.push_str(raw),
        None => out.push_str("null"),
    }
    out.push_str(",\"captures_stored\":");
    push_u64_dec(out, view.captures_stored as u64);
    out.push_str(",\"discovery_replies\":");
    push_u64_dec(out, view.discovery_replies);
    out.push_str(",\"fingerprint\":\"");
    write_hex_lower_into(out, view.fingerprint);
    out.push_str("\",\"gpu_lease_acquiring\":");
    push_bool(out, view.gpu_lease_acquiring);
    out.push_str(",\"gpu_lease_error\":");
    write_json_opt_str(out, view.gpu_lease_error);
    out.push_str(",\"gpu_lease_held\":");
    push_bool(out, view.gpu_lease_held);
    out.push_str(",\"host_name\":");
    write_json_str(out, view.host_name);
    out.push_str(",\"nvenc_active_channels\":");
    push_u64_dec(out, view.nvenc_active_channels as u64);
    out.push_str(",\"paired_count\":");
    push_u64_dec(out, view.paired_count as u64);
    out.push_str(",\"pending_approval\":");
    match &view.pending_approval {
        Some(p) => {
            out.push_str("{\"client\":");
            write_json_str(out, p.client);
            out.push_str(",\"code\":\"");
            write_vr_pairing_code_into(out, p.code);
            out.push_str("\",\"code_raw\":");
            push_u64_dec(out, u64::from(p.code));
            out.push_str(",\"key_hex\":\"");
            write_hex_lower_into(out, p.client_key);
            out.push_str("\"}");
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"protocol_version\":");
    push_u64_dec(out, u64::from(view.protocol_version));
    out.push_str(",\"recommend\":");
    out.push_str(view.recommend_json_raw);
    out.push_str(",\"session\":");
    match &view.session {
        Some(s) => {
            out.push_str("{\"capture_source\":");
            write_json_str(out, s.capture_source);
            out.push_str(",\"client\":");
            write_json_opt_str(out, s.client);
            out.push_str(",\"desktop_enabled\":");
            push_bool(out, s.desktop_enabled);
            out.push_str(",\"display_frames_sent\":");
            push_u64_dec(out, s.display_frames_sent);
            out.push_str(",\"display_packetization_errors\":");
            push_u64_dec(out, s.display_packetization_errors);
            out.push_str(",\"eye_frames_sent\":");
            push_u64_dec(out, s.eye_frames_sent);
            out.push_str(",\"eye_packetization_errors\":");
            push_u64_dec(out, s.eye_packetization_errors);
            out.push_str(",\"fps\":");
            write_json_f32(out, s.fps);
            out.push_str(",\"frames_sent\":");
            push_u64_dec(out, s.frames_sent);
            out.push_str(",\"lifted_windows\":");
            push_u64_dec(out, s.lifted_windows as u64);
            out.push_str(",\"mbps\":");
            write_json_f32(out, s.mbps);
            out.push_str(",\"recording\":");
            push_bool(out, s.recording);
            out.push_str(",\"running\":");
            push_bool(out, s.running);
            out.push_str(",\"sota\":{\"adaptive_bitrate_bps\":");
            write_json_opt_u64(out, s.sota.adaptive_bitrate_bps);
            out.push_str(",\"bitrate_ceiling_bps\":");
            write_json_opt_u64(out, s.sota.bitrate_ceiling_bps);
            out.push_str(",\"hand_fallback_frames\":");
            push_u64_dec(out, s.sota.hand_fallback_frames);
            out.push_str(",\"idr_recoveries\":");
            push_u64_dec(out, s.sota.idr_recoveries);
            out.push_str(",\"ltr_refreshes\":");
            push_u64_dec(out, s.sota.ltr_refreshes);
            out.push_str(",\"paced_drops\":");
            push_u64_dec(out, s.sota.paced_drops);
            out.push_str("},\"stream\":");
            match &s.stream {
                Some(p) => push_vr_stream_params_json(out, p),
                None => out.push_str("null"),
            }
            out.push_str(",\"sync_headset_captures\":");
            push_bool(out, s.sync_headset_captures);
            out.push_str(",\"timing\":");
            push_vr_timing_json(out, &s.timing);
            out.push_str(",\"transport\":");
            write_json_str(out, s.transport);
            out.push('}');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"sessions_accepted\":");
    push_u64_dec(out, view.sessions_accepted);
    out.push_str(",\"stream_prefs\":");
    push_vr_stream_prefs_json(out, view.stream_prefs);
    out.push_str(",\"usb_ipv6\":");
    match view.usb_ipv6 {
        Some(ip) => {
            out.push('"');
            write_ipv6_link_local(out, ip);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    let rt = &view.vr_runtime;
    out.push_str(",\"vr_runtime\":{\"eye_frames_submitted\":");
    push_u64_dec(out, rt.eye_frames_submitted);
    out.push_str(",\"eye_queue_overflows\":");
    push_u64_dec(out, rt.eye_queue_overflows);
    out.push_str(",\"focus\":");
    write_json_str(out, rt.focus);
    out.push_str(",\"game_audio_queue_overflows\":");
    push_u64_dec(out, rt.game_audio_queue_overflows);
    out.push_str(",\"game_fps\":");
    write_json_f32(out, rt.game_fps);
    out.push_str(",\"game_name\":");
    write_json_opt_str(out, rt.game_name);
    out.push_str(",\"game_runs\":");
    push_bool(out, rt.game_runs);
    out.push_str(",\"host_audio_skipped_frames\":");
    push_u64_dec(out, rt.host_audio_skipped_frames);
    out.push_str(",\"idr_requests_issued\":");
    push_u64_dec(out, rt.idr_requests_issued);
    out.push_str(",\"idr_requests_suppressed\":");
    push_u64_dec(out, rt.idr_requests_suppressed);
    out.push_str(",\"ipv4_tcp_rejected\":");
    push_u64_dec(out, rt.ipv4_tcp_rejected);
    out.push_str(",\"ipv4_udp_attempted\":");
    push_u64_dec(out, rt.ipv4_udp_attempted);
    out.push_str(",\"ipv4_udp_rejected\":");
    push_u64_dec(out, rt.ipv4_udp_rejected);
    out.push_str(",\"mic_packets_received\":");
    push_u64_dec(out, rt.mic_packets_received);
    out.push_str(",\"tracking_samples\":");
    push_u64_dec(out, rt.tracking_samples);
    out.push_str(",\"usb_tcp_rejected\":");
    push_u64_dec(out, rt.usb_tcp_rejected);
    out.push_str(",\"usb_udp_attempted\":");
    push_u64_dec(out, rt.usb_udp_attempted);
    out.push_str(",\"usb_udp_rejected\":");
    push_u64_dec(out, rt.usb_udp_rejected);
    out.push_str("}}");
}

/// Writes `"Lifted Window #{window_id}"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_vr_lifted_window_label_into(out: &mut String, window_id: u64) {
    out.clear();
    out.push_str("Lifted Window #");
    push_u64_dec(out, window_id);
}

/// Writes `"NVIDIA GPU [{vendor:04x}:{device:04x}] (NVENC)"` into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_vr_nvidia_nvenc_name_into(out: &mut String, vendor: u16, device: u16) {
    out.clear();
    out.push_str("NVIDIA GPU [");
    push_hex_raw(out, u64::from(vendor), 4);
    out.push(':');
    push_hex_raw(out, u64::from(device), 4);
    out.push_str("] (NVENC)");
}

/// Modal scope representation for Wire ABI v2 window JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V2ModalScopeView {
    /// Non-modal window.
    None,
    /// Modal to a specific parent host window ID.
    Window(u64),
    /// Modal to a launch/run ID.
    Run(u64),
}

/// Borrowed Wire ABI v2 window record for zero-allocation `/desktop` JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct V2WindowJsonView<'a> {
    /// Host window identifier.
    pub host_id: u64,
    /// Guest-local window identifier.
    pub local_win_id: u32,
    /// Optional parent host window identifier.
    pub parent_host_id: Option<u64>,
    /// Modal relationship scope.
    pub modal_scope: V2ModalScopeView,
    /// Launch identifier within container session.
    pub launch_id: u32,
    /// Owning guest session surface identifier.
    pub session_surface: u64,
    /// Application identifier string.
    pub app_id: &'a str,
    /// Display application label.
    pub app_label: &'a str,
    /// Window title text.
    pub title: &'a str,
    /// Window kind string (`"normal"`, `"dialog"`, `"popup"`, `"tooltip"`).
    pub kind: &'a str,
    /// Whether a frame has been committed.
    pub has_frame: bool,
    /// Whether this window holds input focus.
    pub focused: bool,
    /// Whether hidden behind Windows recovery desktop.
    pub hidden_by_recovery: bool,
    /// Whether minimized.
    pub minimized: bool,
    /// Left desktop coordinate.
    pub x: i32,
    /// Top desktop coordinate.
    pub y: i32,
    /// Width in desktop units.
    pub w: i32,
    /// Height in desktop units.
    pub h: i32,
}

/// Writes one Wire ABI v2 window JSON object matching `serde_json::json!` alphabetical key order
/// byte-for-byte with zero heap allocations once `out` has capacity.
pub fn write_v2_window_json_into(out: &mut String, view: &V2WindowJsonView<'_>) {
    out.clear();
    out.push_str("{\"app_id\":");
    write_json_str(out, view.app_id);
    out.push_str(",\"app_label\":");
    write_json_str(out, view.app_label);
    out.push_str(",\"focused\":");
    push_bool(out, view.focused);
    out.push_str(",\"h\":");
    push_i64_dec(out, i64::from(view.h));
    out.push_str(",\"has_frame\":");
    push_bool(out, view.has_frame);
    out.push_str(",\"hidden_by_recovery\":");
    push_bool(out, view.hidden_by_recovery);
    out.push_str(",\"host_id\":");
    push_u64_dec(out, view.host_id);
    out.push_str(",\"kind\":");
    write_json_str(out, view.kind);
    out.push_str(",\"launch_id\":");
    push_u64_dec(out, u64::from(view.launch_id));
    out.push_str(",\"local_win_id\":");
    push_u64_dec(out, u64::from(view.local_win_id));
    out.push_str(",\"minimized\":");
    push_bool(out, view.minimized);
    out.push_str(",\"modal_scope\":\"");
    match view.modal_scope {
        V2ModalScopeView::None => out.push_str("none"),
        V2ModalScopeView::Window(owner) => {
            out.push_str("window:");
            push_u64_dec(out, owner);
        }
        V2ModalScopeView::Run(run) => {
            out.push_str("run:");
            push_u64_dec(out, run);
        }
    }
    out.push_str("\",\"parent_host_id\":");
    push_opt_u64(out, view.parent_host_id);
    out.push_str(",\"session_surface\":");
    push_u64_dec(out, view.session_surface);
    out.push_str(",\"title\":");
    write_json_str(out, view.title);
    out.push_str(",\"w\":");
    push_i64_dec(out, i64::from(view.w));
    out.push_str(",\"x\":");
    push_i64_dec(out, i64::from(view.x));
    out.push_str(",\"y\":");
    push_i64_dec(out, i64::from(view.y));
    out.push('}');
}

/// Borrowed Wire ABI v2 dock task record for zero-allocation `/desktop` JSON streaming.
#[derive(Clone, Copy, Debug)]
pub struct V2DockTaskJsonView<'a> {
    /// Host window identifier.
    pub host_id: u64,
    /// Effective focus target (modal dialog if blocked).
    pub effective_target_id: u64,
    /// Application display label.
    pub app_label: &'a str,
    /// Window title text.
    pub title: &'a str,
    /// Compact dock badge text.
    pub dock_badge: &'a str,
    /// Full dock tooltip label.
    pub dock_label: &'a str,
    /// Whether currently focused.
    pub focused: bool,
    /// Whether blocked by a modal child dialog.
    pub blocked_by_modal: bool,
}

/// Writes one Wire ABI v2 dock task JSON object matching `serde_json::json!` alphabetical key
/// order byte-for-byte with zero heap allocations once `out` has capacity.
pub fn write_v2_dock_task_json_into(out: &mut String, view: &V2DockTaskJsonView<'_>) {
    out.clear();
    out.push_str("{\"app_label\":");
    write_json_str(out, view.app_label);
    out.push_str(",\"blocked_by_modal\":");
    push_bool(out, view.blocked_by_modal);
    out.push_str(",\"dock_badge\":");
    write_json_str(out, view.dock_badge);
    out.push_str(",\"dock_label\":");
    write_json_str(out, view.dock_label);
    out.push_str(",\"effective_target_id\":");
    push_u64_dec(out, view.effective_target_id);
    out.push_str(",\"focused\":");
    push_bool(out, view.focused);
    out.push_str(",\"host_id\":");
    push_u64_dec(out, view.host_id);
    out.push_str(",\"title\":");
    write_json_str(out, view.title);
    out.push('}');
}

/// Writes `"{Saved|Temporary}    {w} x {h}"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_guest_subtitle_into(out: &mut String, saved: bool, width: u32, height: u32) {
    out.clear();
    out.push_str(if saved { "Saved    " } else { "Temporary    " });
    push_u64_dec(out, u64::from(width));
    out.push_str(" x ");
    push_u64_dec(out, u64::from(height));
}

/// Writes `"guest:session:{surface}"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_guest_session_tag_into(out: &mut String, surface: u64) {
    out.clear();
    out.push_str("guest:session:");
    push_u64_dec(out, surface);
}

/// Writes `"Next Window ({active_wins})"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_next_window_label_into(out: &mut String, active_wins: u32) {
    out.clear();
    out.push_str("Next Window (");
    push_u64_dec(out, u64::from(active_wins));
    out.push(')');
}

/// Writes `"{prefix}{id}"` (such as `"Window #4"` or `"Container #2"`) into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_numbered_label_into(out: &mut String, prefix: &str, id: u64) {
    out.clear();
    out.push_str(prefix);
    push_u64_dec(out, id);
}

/// Writes `"{label} still saves its files."` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_still_saving_notice_into(out: &mut String, label: &str) {
    out.clear();
    out.push_str(label);
    out.push_str(" still saves its files.");
}

/// Borrowed view of `gpu_bridge::DisplayCancel` for zero-allocation JSON appending.
#[derive(Clone, Copy, Debug)]
pub struct DisplayCancelJsonView {
    /// Guest instance identifier.
    pub instance: u64,
    /// Guest surface identifier.
    pub surface_id: u64,
    /// Client generation counter.
    pub generation: u64,
    /// Sequence number of the canceled display copy.
    pub seq: u64,
    /// Display copies completed before cancel.
    pub copies: u64,
    /// Whether renderer copies were still pending at cancellation time.
    pub renderer_pending: bool,
}

/// Appends `last_display_cancel` JSON object or `null` into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_display_cancel_json_into(out: &mut String, hit: Option<&DisplayCancelJsonView>) {
    match hit {
        Some(h) => {
            out.push_str("{\"instance\":");
            push_u64_dec(out, h.instance);
            out.push_str(",\"surface_id\":");
            push_u64_dec(out, h.surface_id);
            out.push_str(",\"generation\":");
            push_u64_dec(out, h.generation);
            out.push_str(",\"seq\":");
            push_u64_dec(out, h.seq);
            out.push_str(",\"copies\":");
            push_u64_dec(out, h.copies);
            out.push_str(",\"renderer_pending\":");
            push_bool(out, h.renderer_pending);
            out.push('}');
        }
        None => out.push_str("null"),
    }
}

/// Appends `last_unmap_cancel` JSON object or `null` into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_unmap_cancel_json_into(out: &mut String, hit: Option<(u64, u64, u64)>) {
    match hit {
        Some((instance, surface_id, revocation)) => {
            out.push_str("{\"instance\":");
            push_u64_dec(out, instance);
            out.push_str(",\"surface_id\":");
            push_u64_dec(out, surface_id);
            out.push_str(",\"revocation\":");
            push_u64_dec(out, revocation);
            out.push('}');
        }
        None => out.push_str("null"),
    }
}

/// Writes `"invalid display connector name '{name}'"` into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_invalid_connector_err_into(out: &mut String, name: &str) {
    out.clear();
    out.push_str("invalid display connector name '");
    out.push_str(name);
    out.push('\'');
}

/// Borrowed snapshot for zero-allocation `vulkan_host::run_self_test` JSON formatting.
#[derive(Clone, Copy, Debug)]
pub struct VulkanSelfTestSnapshot<'a> {
    /// Whether every self-test check succeeded.
    pub all_ok: bool,
    /// Native Vulkan physical device name.
    pub device_name: &'a str,
    /// Active VRAM arbiter mode label.
    pub vram_mode: &'a str,
    /// Device init duration in microseconds.
    pub init_us: u64,
    /// Whether multi-pass swapchain composition succeeded.
    pub composite_ok: bool,
    /// Number of composite passes executed.
    pub composite_passes: usize,
    /// Whether stereo VR swapchain test succeeded.
    pub stereo_ok: bool,
    /// Whether 3D graphics render pass succeeded.
    pub gfx_ok: bool,
    /// 3D render duration in microseconds.
    pub render_3d_us: u64,
    /// Corner RGBA sample.
    pub corner_px: [u8; 4],
    /// Center RGBA sample.
    pub center_px: [u8; 4],
    /// 3D render FNV-1a 64-bit hash.
    pub rt_fnv: u64,
    /// Whether compute dispatch succeeded.
    pub comp_ok: bool,
    /// Compute dispatch duration in microseconds.
    pub compute_us: u64,
    /// Compute output FNV-1a 64-bit hash.
    pub comp_fnv: u64,
    /// Whether 1 MiB DMA copy succeeded.
    pub dma_ok: bool,
    /// 1 MiB DMA duration in microseconds.
    pub dma_1mib_us: u64,
    /// Approximate DMA throughput in MiB/s.
    pub dma_mbs: u64,
    /// Whether zero-copy present succeeded.
    pub present_ok: bool,
    /// Zero-copy present duration in microseconds.
    pub present_us: u64,
    /// Present sequence number.
    pub present_seq: u64,
    /// Display head raster vline observed.
    pub head_vline: u16,
    /// Whether native Venus stream execution succeeded.
    pub venus_ok: bool,
    /// Venus commands executed.
    pub venus_cmds: usize,
    /// Venus replies returned.
    pub venus_replies: usize,
    /// Native Venus execution duration in microseconds.
    pub venus_us: u64,
    /// Timeline semaphore final value.
    pub sem_val: u64,
    /// Whether fence signaled cleanly.
    pub fence_sig: bool,
    /// Peak slab usage in KiB.
    pub peak_slab_used_kib: u64,
    /// Whether all VRAM was reclaimed cleanly.
    pub vram_reclaimed: bool,
}

/// Writes `vulkan_host::run_self_test` JSON line into `out` with zero heap allocations once `out`
/// has capacity.
pub fn write_vulkan_selftest_json_into(out: &mut String, s: &VulkanSelfTestSnapshot<'_>) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool(out, s.all_ok);
    out.push_str(",\"device\":");
    write_json_str(out, s.device_name);
    out.push_str(",\"linux_gpu_vm_used\":false,\"vram_mode\":");
    write_json_str(out, s.vram_mode);
    out.push_str(",\"init_us\":");
    push_u64_dec(out, s.init_us);
    out.push_str(
        ",\"swapchain\":{\"images\":2,\"indexed_quad\":true,\"tic_tsc_bound\":true,\"composite_ok\":",
    );
    push_bool(out, s.composite_ok);
    out.push_str(",\"composite_passes\":");
    push_u64_dec(out, s.composite_passes as u64);
    out.push_str(",\"stereo_ok\":");
    push_bool(out, s.stereo_ok);
    out.push_str("},\"render_3d\":{\"ok\":");
    push_bool(out, s.gfx_ok);
    out.push_str(",\"us\":");
    push_u64_dec(out, s.render_3d_us);
    out.push_str(",\"size\":\"256x256\",\"corner_rgba\":");
    push_rgba4(out, s.corner_px);
    out.push_str(",\"center_rgba\":");
    push_rgba4(out, s.center_px);
    out.push_str(",\"fnv1a64\":\"");
    push_hex_prefixed(out, s.rt_fnv, 16);
    out.push_str("\"},\"compute\":{\"ok\":");
    push_bool(out, s.comp_ok);
    out.push_str(",\"us\":");
    push_u64_dec(out, s.compute_us);
    out.push_str(",\"size\":\"256x256\",\"fnv1a64\":\"");
    push_hex_prefixed(out, s.comp_fnv, 16);
    out.push_str("\"},\"dma_copy_1mib\":{\"ok\":");
    push_bool(out, s.dma_ok);
    out.push_str(",\"us\":");
    push_u64_dec(out, s.dma_1mib_us);
    out.push_str(",\"approx_mib_s\":");
    push_u64_dec(out, s.dma_mbs);
    out.push_str("},\"zero_copy_present\":{\"ok\":");
    push_bool(out, s.present_ok);
    out.push_str(",\"us\":");
    push_u64_dec(out, s.present_us);
    out.push_str(",\"present_seq\":");
    push_u64_dec(out, s.present_seq);
    out.push_str(",\"pdisp_vline\":");
    push_u64_dec(out, u64::from(s.head_vline));
    out.push_str(",\"cpu_bytes_copied\":0},\"venus_native\":{\"ok\":");
    push_bool(out, s.venus_ok);
    out.push_str(",\"cmds\":");
    push_u64_dec(out, s.venus_cmds as u64);
    out.push_str(",\"replies\":");
    push_u64_dec(out, s.venus_replies as u64);
    out.push_str(",\"us\":");
    push_u64_dec(out, s.venus_us);
    out.push_str("},\"timeline_semaphore\":");
    push_u64_dec(out, s.sem_val);
    out.push_str(",\"fence_signaled\":");
    push_bool(out, s.fence_sig);
    out.push_str(",\"slab_used_kib\":");
    push_u64_dec(out, s.peak_slab_used_kib);
    out.push_str(",\"vram_reclaimed\":");
    push_bool(out, s.vram_reclaimed);
    out.push_str("}\n");
}

/// Writes the JSON prefix before hex reply bytes for `vulkan_host::execute_venus_hex` with zero
/// heap allocations once `out` has capacity.
pub fn write_venus_exec_json_prefix_into(
    out: &mut String,
    cmds: usize,
    reply_bytes: usize,
    us: u64,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"linux_gpu_vm_used\":false,\"cmds\":");
    push_u64_dec(out, cmds as u64);
    out.push_str(",\"reply_bytes\":");
    push_u64_dec(out, reply_bytes as u64);
    out.push_str(",\"us\":");
    push_u64_dec(out, us);
    out.push_str(",\"reply_hex\":\"");
}

/// Complete 52-field snapshot for `gpu_compositor::status_json` streaming.
#[derive(Clone, Copy, Debug)]
pub struct GpuCompositorStatusSnapshot<'a> {
    /// Active backend name.
    pub backend: &'a str,
    /// Preferred backend name.
    pub preferred_backend: &'a str,
    /// Whether `nvgpu_ui` hardware engine is attached.
    pub gpu_attached: bool,
    /// Scanout width in pixels.
    pub width: u32,
    /// Scanout height in pixels.
    pub height: u32,
    /// Swapchain slot count.
    pub swap_slots: usize,
    /// Current front slot index.
    pub front_slot: usize,
    /// Latest visible frame sequence.
    pub visible_seq: u64,
    /// Latest completed GPU fence.
    pub gpu_completed_fence: u64,
    /// Live window texture count.
    pub windows: usize,
    /// Retired backing slices awaiting fence completion.
    pub retired_backings: usize,
    /// Skipped presents.
    pub skipped_presents: u64,
    /// Aborted frames.
    pub aborted_frames: u64,
    /// VRAM allocation failures.
    pub alloc_failures: u64,
    /// CPU fallback frames.
    pub fallback_frames: u64,
    /// GPU frames composited.
    pub gpu_frames: u64,
    /// Last GPU frame time in microseconds.
    pub gpu_last_us: u64,
    /// Average GPU frame time in microseconds.
    pub gpu_avg_us: u64,
    /// p99 GPU frame time in microseconds.
    pub gpu_p99_us: u64,
    /// Total GPU damaged pixels.
    pub gpu_damaged_px: u64,
    /// CPU frames composited.
    pub cpu_frames: u64,
    /// Last CPU frame time in microseconds.
    pub cpu_last_us: u64,
    /// Average CPU frame time in microseconds.
    pub cpu_avg_us: u64,
    /// p99 CPU frame time in microseconds.
    pub cpu_p99_us: u64,
    /// Total CPU redrawn pixels.
    pub cpu_redrawn_px: u64,
    /// `wgpu-custom` GPU composites.
    pub wgpu_gpu_composites: u64,
    /// `wgpu-custom` CPU fallback composites.
    pub wgpu_cpu_composites: u64,
    /// `wgpu-custom` layers composited.
    pub wgpu_layers_composited: u64,
    /// `wgpu-custom` damaged pixels.
    pub wgpu_damaged_px: u64,
    /// `wgpu-custom` zero-damage skips.
    pub wgpu_zero_damage_skips: u64,
    /// Active backdrop blur grants.
    pub backdrop_grants: usize,
    /// Backdrop scratch bytes in use.
    pub backdrop_scratch_bytes: u64,
    /// Backdrop scratch cap bytes.
    pub backdrop_scratch_cap_bytes: u64,
    /// Protected window substitutions.
    pub backdrop_protected_substitutions: u64,
    /// Denied backdrop blur requests.
    pub backdrop_denied_requests: u64,
    /// Backdrop client death reclaims.
    pub backdrop_client_reclaims: u64,
    /// UI frames rendered.
    pub ui_frames: u64,
    /// Last UI frame time in microseconds.
    pub ui_last_us: u64,
    /// Cumulative UI frame time in microseconds.
    pub ui_total_us: u64,
    /// p99 UI frame time in microseconds.
    pub ui_p99_us: u64,
    /// Total UI compositions.
    pub ui_compositions: u64,
    /// Texture uploads performed.
    pub uploads: u64,
    /// Zero-upload frames.
    pub zero_upload_frames: u64,
    /// Uploaded KiB.
    pub upload_kib: u64,
    /// Capture readbacks performed.
    pub capture_reads: u64,
    /// Capture cache hits.
    pub capture_cache_hits: u64,
    /// Per-slot capture pin counts.
    pub capture_pins: [u32; 3],
    /// Persistent UI pool capacity in KiB.
    pub ui_pool_kib: u64,
    /// Persistent UI pool live KiB.
    pub ui_pool_live_kib: u64,
    /// Persistent UI pool pending-retire KiB.
    pub ui_pool_pending_retire_kib: u64,
    /// Persistent UI pool free KiB.
    pub ui_pool_free_kib: u64,
    /// Persistent UI pool free fragment count.
    pub ui_pool_fragments: usize,
}

/// Writes `gpu_compositor::status_json` line into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_gpu_compositor_status_json_into(
    out: &mut String,
    s: &GpuCompositorStatusSnapshot<'_>,
) {
    out.clear();
    out.push_str("{\"backend\":\"");
    out.push_str(s.backend);
    out.push_str("\",\"preferred_backend\":\"");
    out.push_str(s.preferred_backend);
    out.push_str("\",\"gpu_attached\":");
    push_bool(out, s.gpu_attached);
    out.push_str(",\"width\":");
    push_u64_dec(out, u64::from(s.width));
    out.push_str(",\"height\":");
    push_u64_dec(out, u64::from(s.height));
    out.push_str(",\"swap_slots\":");
    push_u64_dec(out, s.swap_slots as u64);
    out.push_str(",\"front_slot\":");
    push_u64_dec(out, s.front_slot as u64);
    out.push_str(",\"visible_seq\":");
    push_u64_dec(out, s.visible_seq);
    out.push_str(",\"gpu_completed_fence\":");
    push_u64_dec(out, s.gpu_completed_fence);
    out.push_str(",\"windows\":");
    push_u64_dec(out, s.windows as u64);
    out.push_str(",\"retired_backings\":");
    push_u64_dec(out, s.retired_backings as u64);
    out.push_str(",\"skipped_presents\":");
    push_u64_dec(out, s.skipped_presents);
    out.push_str(",\"aborted_frames\":");
    push_u64_dec(out, s.aborted_frames);
    out.push_str(",\"alloc_failures\":");
    push_u64_dec(out, s.alloc_failures);
    out.push_str(",\"fallback_frames\":");
    push_u64_dec(out, s.fallback_frames);
    out.push_str(",\"gpu_frames\":");
    push_u64_dec(out, s.gpu_frames);
    out.push_str(",\"gpu_last_us\":");
    push_u64_dec(out, s.gpu_last_us);
    out.push_str(",\"gpu_avg_us\":");
    push_u64_dec(out, s.gpu_avg_us);
    out.push_str(",\"gpu_p99_us\":");
    push_u64_dec(out, s.gpu_p99_us);
    out.push_str(",\"gpu_damaged_px\":");
    push_u64_dec(out, s.gpu_damaged_px);
    out.push_str(",\"cpu_frames\":");
    push_u64_dec(out, s.cpu_frames);
    out.push_str(",\"cpu_last_us\":");
    push_u64_dec(out, s.cpu_last_us);
    out.push_str(",\"cpu_avg_us\":");
    push_u64_dec(out, s.cpu_avg_us);
    out.push_str(",\"cpu_p99_us\":");
    push_u64_dec(out, s.cpu_p99_us);
    out.push_str(",\"cpu_redrawn_px\":");
    push_u64_dec(out, s.cpu_redrawn_px);
    out.push_str(",\"wgpu_gpu_composites\":");
    push_u64_dec(out, s.wgpu_gpu_composites);
    out.push_str(",\"wgpu_cpu_composites\":");
    push_u64_dec(out, s.wgpu_cpu_composites);
    out.push_str(",\"wgpu_layers_composited\":");
    push_u64_dec(out, s.wgpu_layers_composited);
    out.push_str(",\"wgpu_damaged_px\":");
    push_u64_dec(out, s.wgpu_damaged_px);
    out.push_str(",\"wgpu_zero_damage_skips\":");
    push_u64_dec(out, s.wgpu_zero_damage_skips);
    out.push_str(",\"backdrop_grants\":");
    push_u64_dec(out, s.backdrop_grants as u64);
    out.push_str(",\"backdrop_scratch_bytes\":");
    push_u64_dec(out, s.backdrop_scratch_bytes);
    out.push_str(",\"backdrop_scratch_cap_bytes\":");
    push_u64_dec(out, s.backdrop_scratch_cap_bytes);
    out.push_str(",\"backdrop_protected_substitutions\":");
    push_u64_dec(out, s.backdrop_protected_substitutions);
    out.push_str(",\"backdrop_denied_requests\":");
    push_u64_dec(out, s.backdrop_denied_requests);
    out.push_str(",\"backdrop_client_reclaims\":");
    push_u64_dec(out, s.backdrop_client_reclaims);
    out.push_str(",\"ui_frames\":");
    push_u64_dec(out, s.ui_frames);
    out.push_str(",\"ui_last_us\":");
    push_u64_dec(out, s.ui_last_us);
    out.push_str(",\"ui_total_us\":");
    push_u64_dec(out, s.ui_total_us);
    out.push_str(",\"ui_p99_us\":");
    push_u64_dec(out, s.ui_p99_us);
    out.push_str(",\"ui_compositions\":");
    push_u64_dec(out, s.ui_compositions);
    out.push_str(",\"uploads\":");
    push_u64_dec(out, s.uploads);
    out.push_str(",\"zero_upload_frames\":");
    push_u64_dec(out, s.zero_upload_frames);
    out.push_str(",\"upload_kib\":");
    push_u64_dec(out, s.upload_kib);
    out.push_str(",\"capture_reads\":");
    push_u64_dec(out, s.capture_reads);
    out.push_str(",\"capture_cache_hits\":");
    push_u64_dec(out, s.capture_cache_hits);
    out.push_str(",\"capture_pins\":[");
    push_u64_dec(out, u64::from(s.capture_pins[0]));
    out.push(',');
    push_u64_dec(out, u64::from(s.capture_pins[1]));
    out.push(',');
    push_u64_dec(out, u64::from(s.capture_pins[2]));
    out.push_str("],\"ui_pool_kib\":");
    push_u64_dec(out, s.ui_pool_kib);
    out.push_str(",\"ui_pool_live_kib\":");
    push_u64_dec(out, s.ui_pool_live_kib);
    out.push_str(",\"ui_pool_pending_retire_kib\":");
    push_u64_dec(out, s.ui_pool_pending_retire_kib);
    out.push_str(",\"ui_pool_free_kib\":");
    push_u64_dec(out, s.ui_pool_free_kib);
    out.push_str(",\"ui_pool_fragments\":");
    push_u64_dec(out, s.ui_pool_fragments as u64);
    out.push_str("}\n");
}

/// Complete 21-field snapshot for `wgpu_custom::status_json` streaming.
#[derive(Clone, Copy, Debug)]
pub struct WgpuCustomStatusSnapshot {
    /// Total buffers created.
    pub buffers: u64,
    /// VRAM-resident buffers.
    pub vram_buffers: u64,
    /// Total textures created.
    pub textures: u64,
    /// VRAM-resident textures.
    pub vram_textures: u64,
    /// Shaders created.
    pub shaders: u64,
    /// Naga-parsed shaders.
    pub naga_shaders: u64,
    /// Passthrough shaders.
    pub passthrough_shaders: u64,
    /// Passthrough SPIR-V/SASS words.
    pub passthrough_words: u64,
    /// Loaded `.crnp` shader pack count.
    pub pack_count: usize,
    /// Total shader pack entries.
    pub pack_entries: usize,
    /// Shader pack cache hits.
    pub pack_hits: u64,
    /// Shader pack cache misses.
    pub pack_misses: u64,
    /// Live shader handle count.
    pub shader_handles: usize,
    /// Expected trusted compiler fingerprint.
    pub expected_compiler_id: u64,
    /// GPU DMA copies executed.
    pub dma_copies: u64,
    /// CPU fallback copies executed.
    pub cpu_copies: u64,
    /// Compute dispatches executed.
    pub compute_dispatches: u64,
    /// Render passes executed.
    pub render_passes: u64,
    /// Draw calls executed.
    pub draws: u64,
    /// Queue submissions executed.
    pub submits: u64,
    /// Yields to interactive/LLM workloads.
    pub llm_yields: u64,
}

/// Writes `wgpu_custom::status_json` line into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_wgpu_custom_status_json_into(out: &mut String, s: &WgpuCustomStatusSnapshot) {
    out.clear();
    out.push_str("{\"enabled\":true,\"buffers\":");
    push_u64_dec(out, s.buffers);
    out.push_str(",\"vram_buffers\":");
    push_u64_dec(out, s.vram_buffers);
    out.push_str(",\"textures\":");
    push_u64_dec(out, s.textures);
    out.push_str(",\"vram_textures\":");
    push_u64_dec(out, s.vram_textures);
    out.push_str(",\"shaders\":");
    push_u64_dec(out, s.shaders);
    out.push_str(",\"naga_shaders\":");
    push_u64_dec(out, s.naga_shaders);
    out.push_str(",\"passthrough_shaders\":");
    push_u64_dec(out, s.passthrough_shaders);
    out.push_str(",\"passthrough_words\":");
    push_u64_dec(out, s.passthrough_words);
    out.push_str(",\"pack_count\":");
    push_u64_dec(out, s.pack_count as u64);
    out.push_str(",\"pack_entries\":");
    push_u64_dec(out, s.pack_entries as u64);
    out.push_str(",\"pack_hits\":");
    push_u64_dec(out, s.pack_hits);
    out.push_str(",\"pack_misses\":");
    push_u64_dec(out, s.pack_misses);
    out.push_str(",\"shader_handles\":");
    push_u64_dec(out, s.shader_handles as u64);
    out.push_str(",\"expected_compiler_id\":\"");
    push_hex_prefixed(out, s.expected_compiler_id, 16);
    out.push_str("\",\"dma_copies\":");
    push_u64_dec(out, s.dma_copies);
    out.push_str(",\"cpu_copies\":");
    push_u64_dec(out, s.cpu_copies);
    out.push_str(",\"compute_dispatches\":");
    push_u64_dec(out, s.compute_dispatches);
    out.push_str(",\"render_passes\":");
    push_u64_dec(out, s.render_passes);
    out.push_str(",\"draws\":");
    push_u64_dec(out, s.draws);
    out.push_str(",\"submits\":");
    push_u64_dec(out, s.submits);
    out.push_str(",\"llm_yields\":");
    push_u64_dec(out, s.llm_yields);
    out.push_str("}\n");
}

/// Writes `"{label}:{entry}:{wgsl_hash:#018x}"` into `out` with zero heap allocations once `out`
/// has capacity.
pub fn write_shader_stage_tag_into(out: &mut String, label: &str, entry: &str, wgsl_hash: u64) {
    out.clear();
    out.push_str(label);
    out.push(':');
    out.push_str(entry);
    out.push(':');
    push_hex_prefixed(out, wgsl_hash, 16);
}

/// Writes `"{left}:{right}"` into `out` with zero heap allocations once `out` has capacity.
pub fn write_colon_pair_into(out: &mut String, left: &str, right: &str) {
    out.clear();
    out.push_str(left);
    out.push(':');
    out.push_str(right);
}

/// Writes `"0000:{bus:02x}:{dev:02x}.{func}"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_pci_bus_id_into(out: &mut String, bus: u8, dev: u8, func: u8) {
    out.clear();
    out.push_str("0000:");
    push_u8_2x(out, bus);
    out.push(':');
    push_u8_2x(out, dev);
    out.push('.');
    push_u64_dec(out, u64::from(func));
}

/// Writes `"CranOS NVIDIA {arch} ({vendor:04x}:{device:04x})"` into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_nvidia_adapter_name_into(
    out: &mut String,
    arch_name: &str,
    vendor_id: u16,
    device_id: u16,
) {
    out.clear();
    out.push_str("CranOS NVIDIA ");
    out.push_str(arch_name);
    out.push_str(" (");
    push_hex_raw(out, u64::from(vendor_id), 4);
    out.push(':');
    push_hex_raw(out, u64::from(device_id), 4);
    out.push(')');
}

/// Writes `"0xC46F/0xC5B5/0xC5C0 ({arch})"` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_nvidia_driver_info_into(out: &mut String, arch_name: &str) {
    out.clear();
    out.push_str("0xC46F/0xC5B5/0xC5C0 (");
    out.push_str(arch_name);
    out.push(')');
}

/// Writes `"CranOS virtio-gpu (1af4:{device:04x})"` into `out` with zero heap allocations once
/// `out` has capacity.
pub fn write_virtio_adapter_name_into(out: &mut String, device_id: u16) {
    out.clear();
    out.push_str("CranOS virtio-gpu (1af4:");
    push_hex_raw(out, u64::from(device_id), 4);
    out.push(')');
}

/// Borrowed snapshot for zero-allocation `vulkan_host::status_json` formatting.
#[derive(Clone, Copy, Debug)]
pub struct VulkanStatusSnapshot<'a> {
    /// Whether bare-metal compute and UI engines are ready.
    pub ready: bool,
    /// Whether the GPU is currently leased to the Linux GPU-service VM.
    pub gpu_service_active: bool,
    /// Active VRAM arbiter mode label.
    pub vram_mode: &'a str,
    /// Dedicated Vulkan VRAM slab size in MiB.
    pub slab_mib: u64,
    /// Optional GOP scanout dimensions `(width, height)`.
    pub gop_dims: Option<(u32, u32)>,
    /// Current display head raster vertical line.
    pub pdisp_vline: u16,
    /// Total Vulkan queue submissions executed.
    pub total_submits: u64,
    /// Total 3D render passes executed.
    pub total_render_passes: u64,
    /// Total compute dispatches executed.
    pub total_compute_dispatches: u64,
    /// Total DMA copies executed.
    pub total_dma_copies: u64,
    /// Total zero-copy VRAM presents executed.
    pub total_zero_copy_presents: u64,
    /// Total native Venus wire commands executed.
    pub total_venus_cmds: u64,
    /// Last 3D render duration in microseconds.
    pub last_render_us: u64,
    /// Last compute dispatch duration in microseconds.
    pub last_compute_us: u64,
    /// Last 1 MiB DMA duration in microseconds.
    pub last_dma_us: u64,
    /// Last zero-copy present duration in microseconds.
    pub last_present_us: u64,
    /// Last Venus stream roundtrip duration in microseconds.
    pub last_venus_us: u64,
}

/// Writes `vulkan_host::status_json` into `out` with zero heap allocations once `out` has
/// capacity.
pub fn write_vulkan_status_json_into(out: &mut String, s: &VulkanStatusSnapshot<'_>) {
    out.clear();
    out.push_str("{\"ready\":");
    push_bool(out, s.ready);
    out.push_str(",\"gpu_service_active\":");
    push_bool(out, s.gpu_service_active);
    out.push_str(",\"vram_mode\":");
    write_json_str(out, s.vram_mode);
    out.push_str(",\"slab_mib\":");
    push_u64_dec(out, s.slab_mib);
    out.push_str(",\"gop_size\":\"");
    match s.gop_dims {
        Some((w, h)) => {
            push_u64_dec(out, u64::from(w));
            out.push('x');
            push_u64_dec(out, u64::from(h));
        }
        None => out.push_str("none"),
    }
    out.push_str("\",\"pdisp_vline\":");
    push_u64_dec(out, u64::from(s.pdisp_vline));
    out.push_str(",\"total_submits\":");
    push_u64_dec(out, s.total_submits);
    out.push_str(",\"total_render_passes\":");
    push_u64_dec(out, s.total_render_passes);
    out.push_str(",\"total_compute_dispatches\":");
    push_u64_dec(out, s.total_compute_dispatches);
    out.push_str(",\"total_dma_copies\":");
    push_u64_dec(out, s.total_dma_copies);
    out.push_str(",\"total_zero_copy_presents\":");
    push_u64_dec(out, s.total_zero_copy_presents);
    out.push_str(",\"total_venus_cmds\":");
    push_u64_dec(out, s.total_venus_cmds);
    out.push_str(",\"last_us\":{\"render_3d\":");
    push_u64_dec(out, s.last_render_us);
    out.push_str(",\"compute\":");
    push_u64_dec(out, s.last_compute_us);
    out.push_str(",\"dma_1mib\":");
    push_u64_dec(out, s.last_dma_us);
    out.push_str(",\"present\":");
    push_u64_dec(out, s.last_present_us);
    out.push_str(",\"venus_roundtrip\":");
    push_u64_dec(out, s.last_venus_us);
    out.push_str("}}");
}

/// Appends one space-delimited `tag=pte` diagnostic entry into `out` with zero heap allocations
/// once `out` has capacity.
pub fn push_pte_kv_into(out: &mut String, tag: &str, pte_desc: &str) {
    if !out.is_empty() {
        out.push(' ');
    }
    out.push_str(tag);
    out.push('=');
    out.push_str(pte_desc);
}

/// Appends one space-delimited `tslot={slot}/bl={bl}/sz={sz:#x}` diagnostic entry into `out` with
/// zero heap allocations once `out` has capacity.
pub fn push_pte_tslot_into(out: &mut String, slot: usize, bl: bool, sz: u64) {
    if !out.is_empty() {
        out.push(' ');
    }
    out.push_str("tslot=");
    push_u64_dec(out, slot as u64);
    out.push_str("/bl=");
    push_bool(out, bl);
    out.push_str("/sz=");
    push_hex_prefixed(out, sz, 1);
}
