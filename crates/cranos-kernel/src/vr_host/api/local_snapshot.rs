use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    write_hex_lower_into, write_vr_pairing_code_into,
};
use cranvr_common::menu::Page;
use cranvr_host_core::recommend::RecommendState;
use cranvr_proto::wire::Codec;

use crate::{cpu, net, vr_menu, vr_runtime};

use super::super::helpers::session_menu_view;
use super::poll::host_lock;

/// Owned snapshot of CranVR menu pages and status for the standalone `AppId::CranVr` window.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LocalVrMenuSnapshot {
    pub connected: bool,
    pub headset_name: Option<String>,
    pub transport: Option<String>,
    pub pending_code: Option<String>,
    pub pages: Vec<Page>,
    pub notice: Option<String>,
    pub ui_state: cranvr_menu_ui::UiState,
}

/// Builds an owned snapshot of CranVR menu pages for the standalone CranOS `CranVR` app.
/// Returns a complete UI snapshot for the standalone CranOS `CranVR` window, feeding the exact
/// same `cranvr_menu_ui::CranvrApp` (`UiState`) rendered on macOS `cranvr-app`.
pub fn local_menu_snapshot() -> LocalVrMenuSnapshot {
    let sys_cfg = crate::system_config::snapshot();
    let sys_audio = crate::audio::config();
    let mut guard = host_lock();
    let Some(st) = guard.as_mut().filter(|st| st.initialized) else {
        let mut settings = vr_menu::load_vr_settings(&sys_cfg.vr);
        vr_menu::sync_audio_config_to_settings(&sys_audio, &mut settings);
        let empty_log = VecDeque::new();
        let view = session_menu_view(None);
        let model = vr_menu::build_app_model(&view, &[], &RecommendState::Idle, &empty_log, false);
        let pages = vr_menu::build_pages(&settings, &model, None);
        let ui_state = cranvr_menu_ui::UiState {
            settings,
            model,
            ..Default::default()
        };
        return LocalVrMenuSnapshot {
            connected: false,
            headset_name: None,
            transport: None,
            pending_code: None,
            pages,
            notice: None,
            ui_state,
        };
    };
    vr_menu::sync_audio_config_to_settings(&sys_audio, &mut st.vr_settings);
    let sess = st.session.as_ref();
    let connected = sess.is_some_and(|s| s.core.is_running());
    let headset_name = sess.and_then(|s| s.caps.as_ref().map(|c| c.name.clone()));
    let transport = sess.map(|s| String::from(s.transport.label()));
    let pending_code = sess.and_then(|s| s.pending_approval.as_ref()).map(|p| {
        let mut s = String::with_capacity(12);
        write_vr_pairing_code_into(&mut s, p.code);
        s
    });
    let notice = sess
        .and_then(|s| s.menu_notice.clone())
        .or_else(|| st.local_notice.clone());
    let view = session_menu_view(sess);
    let model = vr_menu::build_app_model(
        &view,
        &st.paired_keys,
        &st.recommend,
        &st.menu_log,
        st.log_watching,
    );
    let pages = vr_menu::build_pages(&st.vr_settings, &model, view.pending_approval.as_ref());

    let pairing = sess
        .and_then(|s| s.pending_approval.as_ref())
        .map(|p| {
            let mut key = String::with_capacity(p.client_key.len() * 2);
            write_hex_lower_into(&mut key, &p.client_key);
            let mut code = String::with_capacity(12);
            write_vr_pairing_code_into(&mut code, p.code);
            vec![cranvr_menu_ui::UiPairingRequest {
                key,
                name: p.caps.name.clone(),
                ip: String::from(sess.map_or("", |ss| ss.transport.label())),
                code,
            }]
        })
        .unwrap_or_default();

    let headset = if let Some(s) = sess.filter(|s| s.core.is_running()) {
        let stream = s.stream.as_ref();
        let eye = stream.map_or((0, 0), |p| (p.eye_size[0], p.eye_size[1]));
        let fps = stream.map_or(0.0, |p| f64::from(p.refresh_hz));
        let codec = stream.map(|p| match p.codec {
            Codec::Hevc => cranvr_common::codec::StreamCodec::Hevc,
            Codec::Eac => cranvr_common::codec::StreamCodec::Eac,
            Codec::H264 | Codec::Av1 => cranvr_common::codec::StreamCodec::Auto,
        });
        let foveation =
            stream.and_then(|p| p.foveation.as_ref().map(|_| st.vr_settings.foveation_level));
        let path = Some(cranvr_host_core::recommend::StreamPath::of(
            s.transport.is_cable(),
        ));
        let video = s.video(vr_runtime::is_game_running());
        let mbps_set = stream.map_or(0, |p| p.bitrate_bps / 1_000_000);
        let stats = Some(cranvr_menu_ui::UiHeadsetStats {
            fps: video.fps as f64,
            render_ms: 0.0,
            encode_ms: 0.0,
            mbps: mbps_set,
            mbps_set,
            sent_mbps: video.mbps as f64,
            latency_ms: s.timing.mean_pose_to_display_ms().map(f64::from),
        });
        let headset_page = pages.iter().find(|p| p.id == "headset").cloned();
        let stats_page = pages.iter().find(|p| p.id == "stats").cloned();
        Some(cranvr_menu_ui::UiHeadset {
            eye,
            fps,
            codec,
            foveation,
            path,
            stats,
            page: headset_page,
            stats_page,
        })
    } else {
        None
    };

    let capture = if let Some(s) = sess {
        let rec_secs = s
            .active_recording
            .as_ref()
            .map_or(0, |r| r.elapsed_secs(cpu::now_nanos()));
        cranvr_menu_ui::UiCaptureState {
            recording_running: s.recording_state.running,
            recording_seconds: rec_secs,
            recording_saving: false,
            recording_blocked: s.recording_state.blocked.clone(),
            recording_note: s.recording_state.note.clone(),
            screenshot_capturing: s.screenshot_state.capturing,
            screenshot_blocked: s.screenshot_state.blocked.clone(),
            screenshot_note: s.screenshot_state.note.clone(),
            saved_path: None,
            saved_name: None,
        }
    } else {
        cranvr_menu_ui::UiCaptureState::default()
    };

    let usb_note = cranvr_menu_ui::UiUsbNote {
        blocked: None,
        unauthorized: false,
        cable_connected: net::usb::is_attached(),
    };

    let ui_state = cranvr_menu_ui::UiState {
        settings: st.vr_settings.clone(),
        model,
        message: notice.clone(),
        notice_window: None,
        start_host_label: String::from("Start"),
        stop_steam_label: String::from("Stop Steam and games"),
        game_startup_status: None,
        open_options: st.open_game_options.clone(),
        pairing,
        headset,
        capture,
        usb_note,
        update: None,
        in_app_bundle: true,
        wine_advanced_hint: None,
        last_program_key: None,
        last_program_name: None,
    };

    LocalVrMenuSnapshot {
        connected,
        headset_name,
        transport,
        pending_code,
        pages,
        notice,
        ui_state,
    }
}
