use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::host_desktop::{MOD_ALT, MOD_CTRL, MOD_META, MOD_SHIFT, TrackedWindow};
use cranos_runtime::kernel_system_ui_vr_host_hotpath::append_vr_unsupported_eye_size_into;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    VrRecommendPresetView, VrRecommendStateView, write_vr_window_title_into,
};
use cranos_runtime::vr_bus::Codec as BusCodec;
use cranos_runtime::vr_host_hotpath::{
    MenuStatusFields, downsample_32bpp_into, write_menu_status_json,
};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    VrStreamParamsView, VrTimingView, write_vr_nvidia_nvenc_name_into,
};
use cranos_runtime::vr_presentation::{GamePredictor, MotionPose, StreamPreferences};
use cranvr_host_core::app_model::{AppModel, AppSettings};
use cranvr_host_core::pose::{DeviceMotion, Pose as CorePose, Quat, Vec3};
use cranvr_host_core::recommend::RecommendState;
use cranvr_host_core::{DisplayRect, Rect as CoreRect, WindowInfo};
use cranvr_proto::identity::{KEY_LEN, format_code};
use cranvr_proto::message::{
    AudioFormat, ClientCaps, DESKTOP_STREAM, HostWishes, KeyCode, KeyModifiers, LiftedWindow,
    RejectReason, StreamParams, negotiate, window_stream,
};
use cranvr_proto::wire::{Codec, Motion, Pose};

use crate::desktop_bridge::DesktopStateView;
use crate::vr_menu::{self, SessionMenuView};
use crate::vr_runtime;

use super::state::*;

// ============================================================================
// Pure Helpers: Scaling, Menu, Window Geometry & Key Mapping
// ============================================================================

pub(super) fn tracked_window_flags(windows: &[TrackedWindow], window_id: u32) -> (bool, bool) {
    windows
        .iter()
        .find(|w| w.window_id == window_id)
        .map_or((false, false), |w| {
            (
                matches!(
                    w.identity,
                    cranos_runtime::host_desktop::WindowIdentity::HostWindow(_)
                ),
                w.isolated_surface,
            )
        })
}

pub(super) fn target_desktop_dims(src_w: u32, src_h: u32, max_width: u32) -> (u32, u32) {
    let base_w = src_w.max(64) & !1;
    let base_h = src_h.max(64) & !1;
    if max_width == 0 || max_width >= base_w {
        return (base_w, base_h);
    }
    let w = max_width.clamp(64, base_w) & !1;
    let h = (((u64::from(w) * u64::from(base_h)) / u64::from(base_w.max(1))) as u32)
        .clamp(64, base_h)
        & !1;
    (w, h)
}

pub(super) fn downsample_32bpp(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_stride: usize,
    dst_w: u32,
    dst_h: u32,
    dst: &mut Vec<u8>,
) {
    downsample_32bpp_into(src, src_w, src_h, src_stride, dst_w, dst_h, dst);
}

pub(super) fn primary_display_rect(state: &DesktopStateView) -> DisplayRect {
    DisplayRect {
        stream: DESKTOP_STREAM,
        display_id: 0,
        bounds: CoreRect {
            x: 0.0,
            y: 0.0,
            w: f64::from(state.width.max(1)),
            h: f64::from(state.height.max(1)),
        },
        pixels: [state.width.max(2), state.height.max(2)],
    }
}

pub(super) fn recommend_preset_view(
    p: &cranvr_host_core::recommend::Preset,
) -> VrRecommendPresetView<'_> {
    VrRecommendPresetView {
        title: p.title,
        summary: &p.summary,
        fps: p.settings.fps,
        stream_codec: p.settings.stream_codec.name(),
        foveation_level: p.settings.foveation_level.name(),
        mbps: p.settings.mbps,
        ten_bit: p.settings.ten_bit,
        game_scale: p.settings.game_scale,
        game_msaa_limit: p.settings.game_msaa_limit,
    }
}

pub(super) fn recommend_state_view(state: &RecommendState) -> VrRecommendStateView<'_> {
    match state {
        RecommendState::Idle => VrRecommendStateView::Idle,
        RecommendState::Running => VrRecommendStateView::Running,
        RecommendState::Failed(msg) => VrRecommendStateView::Failed(msg.as_str()),
        RecommendState::Ready(rec) => VrRecommendStateView::Ready {
            measurements: rec.measurements.as_str(),
            reaction: recommend_preset_view(&rec.reaction),
            clarity: recommend_preset_view(&rec.clarity),
        },
    }
}

pub(super) fn populate_window_infos_into(windows: &[TrackedWindow], out: &mut Vec<WindowInfo>) {
    if out.len() < windows.len() {
        out.resize_with(windows.len(), || WindowInfo {
            id: 0,
            pid: 1,
            layer: 0,
            alpha: 1.0,
            bounds: CoreRect {
                x: 0.0,
                y: 0.0,
                w: 0.0,
                h: 0.0,
            },
            title: String::with_capacity(64),
        });
    } else if out.len() > windows.len() {
        out.truncate(windows.len());
    }
    for (dst, w) in out.iter_mut().zip(windows.iter()) {
        dst.id = w.window_id;
        dst.pid = 1;
        dst.layer = 0;
        dst.alpha = 1.0;
        dst.bounds = CoreRect {
            x: f64::from(w.bounds.x),
            y: f64::from(w.bounds.y),
            w: f64::from(w.bounds.width),
            h: f64::from(w.bounds.height),
        };
        write_vr_window_title_into(&mut dst.title, Some(&w.title), Some(&w.owner), w.window_id);
    }
}

pub(super) fn lifted_wire_list(entries: &[LiftedEntry]) -> Vec<LiftedWindow> {
    entries
        .iter()
        .map(|e| LiftedWindow {
            window_id: e.window_id,
            parent_stream: DESKTOP_STREAM,
            crop_stream: window_stream(e.slot as u8),
            title: e.title.clone(),
            bounds_uv: e.bounds_uv,
            size_px: e.size_px,
            points: e.points,
        })
        .collect()
}

pub(super) fn build_menu_status_json(sess: &ActiveSession) -> String {
    let rt = vr_runtime::summary();
    let video = sess.video(rt.game_runs);
    let refresh = sess.stream.as_ref().map_or(90.0, |s| s.refresh_hz);
    let mbps_set = sess
        .stream
        .as_ref()
        .map(|s| (s.bitrate_bps as f32) / 1_000_000.0);
    let mut out = String::with_capacity(192);
    write_menu_status_json(
        &mut out,
        &MenuStatusFields {
            refresh,
            fps: video.fps,
            game_fps: if rt.game_runs {
                sess.eyes.input_fps
            } else {
                0.0
            },
            latency_ms: if rt.game_runs {
                sess.timing.mean_pose_to_display_ms()
            } else {
                None
            },
            mbps: video.mbps,
            mbps_set,
            game: rt.game_name.as_deref(),
        },
    );
    out
}

pub(super) fn detected_gpu_name() -> String {
    for dev in crate::pci::devices() {
        if dev.class == 0x03
            && (dev.subclass == 0x00 || dev.subclass == 0x02)
            && dev.vendor == 0x10de
        {
            return match dev.device {
                0x1f14 | 0x1f10 | 0x1f11 | 0x1f15 => {
                    String::from("NVIDIA GeForce RTX 2070 (NVENC)")
                }
                0x1f02 | 0x1f07 => String::from("NVIDIA GeForce RTX 2070 Desktop (NVENC)"),
                0x1e82 | 0x1e87 | 0x1e90 => String::from("NVIDIA GeForce RTX 2080 (NVENC)"),
                id => {
                    let mut out = String::with_capacity(32);
                    write_vr_nvidia_nvenc_name_into(&mut out, dev.vendor, id);
                    out
                }
            };
        }
    }
    String::from("NVIDIA RTX NVENC (CranOS)")
}

pub(super) fn session_menu_view(sess: Option<&ActiveSession>) -> SessionMenuView<'_> {
    match sess {
        Some(s) => {
            let connected = s.core.is_running();
            let is_cable = s.transport.is_cable() || s.caps.as_ref().is_some_and(|c| c.cable);
            let codec = s.stream.as_ref().map(|p| match p.codec {
                Codec::Hevc => cranvr_common::codec::StreamCodec::Hevc,
                Codec::Eac => cranvr_common::codec::StreamCodec::Eac,
                Codec::H264 | Codec::Av1 => cranvr_common::codec::StreamCodec::Auto,
            });
            let mut lifted_window_ids = [0u32; 4];
            let mut lifted_window_count = 0usize;
            for l in &s.lifted {
                if lifted_window_count < lifted_window_ids.len() {
                    lifted_window_ids[lifted_window_count] = l.window_id;
                    lifted_window_count += 1;
                }
            }
            SessionMenuView {
                connected,
                is_cable,
                codec,
                headset_name: s.caps.as_ref().map(|c| c.name.as_str()),
                link_kbps: (connected && is_cable).then_some(5_000_000),
                desktop_enabled: Some(s.desktop_wish.enabled),
                lifted_window_ids,
                lifted_window_count,
                recording_running: s.recording_state.running,
                pending_approval: s
                    .pending_approval
                    .as_ref()
                    .map(|p| (p.caps.name.clone(), format_code(p.code))),
            }
        }
        None => SessionMenuView {
            connected: false,
            is_cable: false,
            codec: None,
            headset_name: None,
            link_kbps: None,
            desktop_enabled: None,
            lifted_window_ids: [0u32; 4],
            lifted_window_count: 0,
            recording_running: false,
            pending_approval: None,
        },
    }
}

pub(super) fn build_unified_model(
    sess: Option<&ActiveSession>,
    paired_keys: &[[u8; KEY_LEN]],
    recommend: &RecommendState,
    menu_log: &VecDeque<String>,
    log_watching: bool,
) -> AppModel {
    let view = session_menu_view(sess);
    vr_menu::build_app_model(&view, paired_keys, recommend, menu_log, log_watching)
}

pub(super) fn build_unified_menu_json(
    sess: Option<&ActiveSession>,
    vr_settings: &AppSettings,
    paired_keys: &[[u8; KEY_LEN]],
    recommend: &RecommendState,
    menu_log: &VecDeque<String>,
    log_watching: bool,
    local_notice: Option<&str>,
) -> String {
    let view = session_menu_view(sess);
    let model = vr_menu::build_app_model(&view, paired_keys, recommend, menu_log, log_watching);
    let notice = sess.and_then(|s| s.menu_notice.as_deref()).or(local_notice);
    vr_menu::build_menu_json(vr_settings, &model, view.pending_approval.as_ref(), notice)
}

pub(super) fn negotiate_stream(
    prefs: StreamPreferences,
    caps: &ClientCaps,
    is_cable: bool,
) -> Result<StreamParams, RejectReason> {
    let target_eye_width = prefs.target_eye_width(caps.eye_size);
    let [c0, c1] = prefs.codec_priority();
    let wishes = HostWishes {
        eye_width: target_eye_width,
        eye_width_unfoveated: target_eye_width,
        refresh_hz: prefs.refresh_hz as f32,
        bitrate_bps: prefs.effective_bitrate_bps(is_cable),
        codecs: vec![bus_codec_to_wire(c0), bus_codec_to_wire(c1)],
        foveation: None,
        full_range: true,
        slices: 1,
    };
    let mut stream = negotiate(&wishes, caps)?;
    if !cranos_runtime::vr_bus::is_valid_nvenc_eye_size(stream.eye_size) {
        let mut msg = String::with_capacity(80);
        append_vr_unsupported_eye_size_into(&mut msg, stream.eye_size[0], stream.eye_size[1]);
        return Err(RejectReason::Other(msg));
    }
    // `cranos-gpu-service` NVENC encodes upright BGRA eye surfaces; never claim flipped Y.
    stream.flip_y = false;
    stream.audio = Some(AudioFormat::HOST_CAPTURE);
    Ok(stream)
}

pub(super) fn stream_params_view(p: &StreamParams) -> VrStreamParamsView<'static> {
    VrStreamParamsView {
        eye_size: p.eye_size,
        refresh_hz: p.refresh_hz,
        bitrate_mbps: p.bitrate_bps / 1_000_000,
        codec: wire_codec_name(p.codec),
        flip_y: p.flip_y,
    }
}

pub(super) fn timing_view(s: &ActiveSession) -> VrTimingView {
    VrTimingView {
        samples: s.timing.samples(),
        horizon_ms: s.game_horizon.median_seconds().map(|h| h * 1000.0),
        decode_ms_mean: s.timing.mean_decode_ms(),
        pose_to_decode_ms_mean: s.timing.mean_pose_to_decode_ms(),
        pose_to_display_ms_mean: s.timing.mean_pose_to_display_ms(),
        pose_to_display_ms_min: s.timing.min_pose_to_display_ms(),
        pose_to_display_ms_max: s.timing.max_pose_to_display_ms(),
    }
}

pub(super) fn predict_hand(
    predictor: &mut GamePredictor,
    hand: usize,
    display_time: u64,
    horizon_s: f32,
    grip_slot: &mut Option<Motion>,
    aim_slot: &mut Option<Motion>,
) {
    if let Some(grip) = *grip_slot {
        let grip_p = motion_to_pose(&grip);
        let aim_p = aim_slot.as_ref().map(motion_to_pose);
        let (gp, ap) =
            predictor.predict_controller(hand, display_time, &grip_p, aim_p.as_ref(), horizon_s);
        *grip_slot = Some(pose_to_motion(gp));
        *aim_slot = ap.map(pose_to_motion);
    } else {
        predictor.reset_hand(hand);
    }
}

pub(super) fn bus_codec_to_wire(c: BusCodec) -> Codec {
    match c {
        BusCodec::Hevc => Codec::Hevc,
        BusCodec::H264 => Codec::H264,
    }
}

pub(super) fn wire_codec_name(c: Codec) -> &'static str {
    match c {
        Codec::Hevc => "hevc",
        Codec::H264 => "h264",
        _ => "hevc",
    }
}

pub(super) fn motion_to_pose(m: &Motion) -> MotionPose {
    MotionPose {
        orientation: m.pose.orientation,
        position: m.pose.position,
        linear_velocity: m.linear_velocity,
        angular_velocity: m.angular_velocity,
    }
}

pub(super) fn pose_to_motion(m: MotionPose) -> Motion {
    Motion {
        pose: Pose {
            orientation: m.orientation,
            position: m.position,
        },
        linear_velocity: m.linear_velocity,
        angular_velocity: m.angular_velocity,
    }
}

pub(super) fn wire_motion_to_core(m: &Motion) -> DeviceMotion {
    DeviceMotion {
        pose: CorePose {
            orientation: Quat::from_array(m.pose.orientation).normalize(),
            position: Vec3::from_array(m.pose.position),
        },
        linear_velocity: Vec3::from_array(m.linear_velocity),
        angular_velocity: Vec3::from_array(m.angular_velocity),
    }
}

pub(super) fn core_motion_to_wire(m: &DeviceMotion) -> Motion {
    Motion {
        pose: Pose {
            orientation: m.pose.orientation.to_array(),
            position: m.pose.position.to_array(),
        },
        linear_velocity: m.linear_velocity.to_array(),
        angular_velocity: m.angular_velocity.to_array(),
    }
}

pub(super) fn modifiers_to_u8(m: KeyModifiers) -> u8 {
    let mut bits = 0u8;
    if m.shift {
        bits |= MOD_SHIFT;
    }
    if m.control {
        bits |= MOD_CTRL;
    }
    if m.option {
        bits |= MOD_ALT;
    }
    if m.command {
        bits |= MOD_META;
    }
    bits
}

pub(super) fn keycode_to_u16(code: KeyCode) -> u16 {
    match code {
        KeyCode::A => 0,
        KeyCode::B => 1,
        KeyCode::C => 2,
        KeyCode::D => 3,
        KeyCode::E => 4,
        KeyCode::F => 5,
        KeyCode::G => 6,
        KeyCode::H => 7,
        KeyCode::I => 8,
        KeyCode::J => 9,
        KeyCode::K => 10,
        KeyCode::L => 11,
        KeyCode::M => 12,
        KeyCode::N => 13,
        KeyCode::O => 14,
        KeyCode::P => 15,
        KeyCode::Q => 16,
        KeyCode::R => 17,
        KeyCode::S => 18,
        KeyCode::T => 19,
        KeyCode::U => 20,
        KeyCode::V => 21,
        KeyCode::W => 22,
        KeyCode::X => 23,
        KeyCode::Y => 24,
        KeyCode::Z => 25,
        KeyCode::Digit0 => 26,
        KeyCode::Digit1 => 27,
        KeyCode::Digit2 => 28,
        KeyCode::Digit3 => 29,
        KeyCode::Digit4 => 30,
        KeyCode::Digit5 => 31,
        KeyCode::Digit6 => 32,
        KeyCode::Digit7 => 33,
        KeyCode::Digit8 => 34,
        KeyCode::Digit9 => 35,
        KeyCode::Return => 36,
        KeyCode::Tab => 37,
        KeyCode::Space => 38,
        KeyCode::Backspace => 39,
        KeyCode::Delete => 40,
        KeyCode::Escape => 41,
        KeyCode::Left => 42,
        KeyCode::Right => 43,
        KeyCode::Up => 44,
        KeyCode::Down => 45,
        KeyCode::Home => 46,
        KeyCode::End => 47,
        KeyCode::PageUp => 48,
        KeyCode::PageDown => 49,
        KeyCode::Minus => 50,
        KeyCode::Equal => 51,
        KeyCode::LeftBracket => 52,
        KeyCode::RightBracket => 53,
        KeyCode::Backslash => 54,
        KeyCode::Semicolon => 55,
        KeyCode::Quote => 56,
        KeyCode::Grave => 57,
        KeyCode::Comma => 58,
        KeyCode::Period => 59,
        KeyCode::Slash => 60,
        KeyCode::F1 => 61,
        KeyCode::F2 => 62,
        KeyCode::F3 => 63,
        KeyCode::F4 => 64,
        KeyCode::F5 => 65,
        KeyCode::F6 => 66,
        KeyCode::F7 => 67,
        KeyCode::F8 => 68,
        KeyCode::F9 => 69,
        KeyCode::F10 => 70,
        KeyCode::F11 => 71,
        KeyCode::F12 => 72,
    }
}
