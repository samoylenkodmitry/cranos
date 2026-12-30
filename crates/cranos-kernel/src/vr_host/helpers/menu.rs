use alloc::collections::VecDeque;
use alloc::string::String;

use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    VrRecommendPresetView, VrRecommendStateView,
};
use cranos_runtime::vr_host_hotpath::{MenuStatusFields, write_menu_status_json};
use cranos_runtime::vr_livewin_gpucomp_hotpath::write_vr_nvidia_nvenc_name_into;
use cranvr_host_core::app_model::{AppModel, AppSettings};
use cranvr_host_core::recommend::{Preset, RecommendState};
use cranvr_proto::identity::{KEY_LEN, format_code};
use cranvr_proto::wire::Codec;

use crate::vr_menu::{self, SessionMenuView};
use crate::vr_runtime;

use super::super::state::ActiveSession;

fn recommend_preset_view(p: &Preset) -> VrRecommendPresetView<'_> {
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

pub(in crate::vr_host) fn recommend_state_view(state: &RecommendState) -> VrRecommendStateView<'_> {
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

pub(in crate::vr_host) fn build_menu_status_json(sess: &ActiveSession) -> String {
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

pub(in crate::vr_host) fn detected_gpu_name() -> String {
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

pub(in crate::vr_host) fn session_menu_view(sess: Option<&ActiveSession>) -> SessionMenuView<'_> {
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

pub(in crate::vr_host) fn build_unified_model(
    sess: Option<&ActiveSession>,
    paired_keys: &[[u8; KEY_LEN]],
    recommend: &RecommendState,
    menu_log: &VecDeque<String>,
    log_watching: bool,
) -> AppModel {
    let view = session_menu_view(sess);
    vr_menu::build_app_model(&view, paired_keys, recommend, menu_log, log_watching)
}

pub(in crate::vr_host) fn build_unified_menu_json(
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
