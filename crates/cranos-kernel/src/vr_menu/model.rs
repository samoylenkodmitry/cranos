use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use std::net::Ipv4Addr;

use cranos_runtime::capture_storage::write_storage_destination_summary;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    write_vr_desktop_label_into, write_vr_lan_label_into, write_vr_primary_display_label_into,
    write_vr_quest_headset_label_into,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::round_refresh_rates_into;
use cranvr_common::codec::StreamCodec;
use cranvr_host_core::DesktopWindowEntry;
use cranvr_host_core::app_model::{
    AppModel, GameEntry, HeadsetInfo, HostPlatform, NativeStatus, PairedHeadset, RecordingControls,
    SteamState, UsbStatus,
};
use cranvr_host_core::launch::Engine;
use cranvr_host_core::recommend::{LinkSnapshot, RecommendState, StreamPath};
use cranvr_proto::discovery::DEFAULT_PORT;
use cranvr_proto::identity::{KEY_LEN, to_hex};

use crate::{desktop_bridge, fb, net, vr_captures, vr_games, vr_runtime};

/// Live CranVR session summary passed from `vr_host` into [`build_app_model`].
pub struct SessionMenuView<'a> {
    pub connected: bool,
    pub is_cable: bool,
    pub codec: Option<StreamCodec>,
    pub headset_name: Option<&'a str>,
    pub link_kbps: Option<u32>,
    pub desktop_enabled: Option<bool>,
    pub lifted_window_ids: [u32; 4],
    pub lifted_window_count: usize,
    pub recording_running: bool,
    pub pending_approval: Option<(String, String)>,
}

impl SessionMenuView<'_> {
    fn is_window_lifted(&self, window_id: u32) -> bool {
        let n = self.lifted_window_count.min(self.lifted_window_ids.len());
        self.lifted_window_ids[..n].contains(&window_id)
    }
}

fn detect_game_engine(game: &vr_games::DiscoveredVrGame) -> Option<Engine> {
    cranvr_host_core::detect_game_engine(&game.exe_rel)
}

fn host_lan_ipv4s() -> Vec<Ipv4Addr> {
    match net::primary_ipv4() {
        Some([a, b, c, d]) => vec![Ipv4Addr::new(a, b, c, d)],
        None => Vec::new(),
    }
}

/// Builds the canonical [`AppModel`] for `HostPlatform::CranOs` fed directly into
/// `cranvr_host_core::pages::{pages, apply, vr_menu_json}`.
pub fn build_app_model(
    sess: &SessionMenuView<'_>,
    paired_keys: &[[u8; KEY_LEN]],
    recommend: &RecommendState,
    log: &VecDeque<String>,
    log_watching: bool,
) -> AppModel {
    let rt = vr_runtime::summary();
    let (disp_w, disp_h) = fb::screen_dims();
    let tracked_windows = desktop_bridge::local_windows();
    let mut desktop_windows = Vec::with_capacity(tracked_windows.len());
    for w in tracked_windows {
        desktop_windows.push(DesktopWindowEntry {
            window_id: w.window_id,
            title: w.title,
            owner: w.owner,
            size_px: [w.bounds.width, w.bounds.height],
            lifted: sess.is_window_lifted(w.window_id),
            liftable: sess.connected,
        });
    }

    let discovered = vr_games::list();
    let mut game_program: Option<String> = None;
    let mut games = Vec::with_capacity(discovered.len());
    for g in discovered {
        let engine = detect_game_engine(&g);
        let is_running = rt.game_runs
            && rt
                .game_name
                .as_deref()
                .is_some_and(|n| n.eq_ignore_ascii_case(&g.name));
        if is_running {
            game_program = Some(g.exe_rel.clone());
        }
        games.push(GameEntry {
            app_id: g.app_id,
            name: g.name,
            program: Some(g.exe_rel),
            playable: true,
            engine,
        });
    }
    if rt.game_runs && game_program.is_none() {
        game_program = rt.game_name.clone();
    }

    let (steam_configured, steam_running) = vr_games::steam_container_status();
    let mut paired = Vec::with_capacity(paired_keys.len());
    for (i, key) in paired_keys.iter().enumerate() {
        let hex = to_hex(key);
        let name = if i == 0
            && let Some(live_name) = sess.headset_name
        {
            String::from(live_name)
        } else {
            let mut label = String::with_capacity(32);
            write_vr_quest_headset_label_into(&mut label, &hex);
            label
        };
        paired.push(PairedHeadset { key: hex, name });
    }

    let storage_root = vr_captures::active_storage_root();
    let ram_only = vr_captures::ram_only_count();
    let mut recording_storage_detail = String::with_capacity(96);
    write_storage_destination_summary(
        &mut recording_storage_detail,
        storage_root.as_deref(),
        ram_only,
    );

    let mut desktop_label = String::with_capacity(48);
    write_vr_desktop_label_into(&mut desktop_label, disp_w, disp_h);
    let mut desktop_display_label = String::with_capacity(48);
    write_vr_primary_display_label_into(&mut desktop_display_label, disp_w, disp_h);

    let mut model = AppModel {
        platform: HostPlatform::CranOs,
        running: true,
        headset: sess.connected.then(|| HeadsetInfo {
            path: Some(StreamPath::of(sess.is_cable)),
            link_kbps: sess.link_kbps,
            codec: sess.codec.or(Some(StreamCodec::Hevc)),
        }),
        game: if rt.game_runs {
            rt.game_name.or_else(|| Some(String::from("VR Game")))
        } else {
            None
        },
        game_program,
        game_drew_frame: rt.eye_frames_submitted > 0,
        desktop: Some((sess.desktop_enabled.unwrap_or(true), desktop_label)),
        desktop_display_label,
        desktop_windows,
        desktop_layout_controls: true,
        audio: Some((true, String::from("Bare-metal HDA & VR audio bus"))),
        native: Some(NativeStatus {
            port: DEFAULT_PORT,
            paired,
        }),
        default_native_port: DEFAULT_PORT,
        lan: host_lan_ipv4s(),
        usb: UsbStatus {
            adb_found: true,
            looked: true,
            blocked: None,
            unauthorized: false,
            ..Default::default()
        },
        log: log.clone(),
        log_watching,
        permissions: [true, true, true],
        steam: if steam_configured {
            SteamState::Ready
        } else {
            SteamState::NotInstalled
        },
        steamvr_installed: steam_configured,
        rosetta: true,
        steam_running,
        steam_signed_in: !games.is_empty(),
        games,
        wine_engine_label: String::from("Bare-metal CranOS Venus + DXVK + Direct OpenXR"),
        wine_prefix_label: String::from("Configured Steam VR container"),
        recording_controls: Some(RecordingControls {
            recording_running: sess.recording_running,
            storage_detail: recording_storage_detail,
            footer_note: String::from(
                "Bare-metal CranOS records headset eye captures or zero-reencode RTX NVENC HEVC with zero Linux networking.",
            ),
        }),
        recommend: recommend.clone(),
        ..Default::default()
    };
    if let Some(ip) = model.lan.first() {
        let mut lan_label = String::with_capacity(32);
        write_vr_lan_label_into(&mut lan_label, ip.octets(), DEFAULT_PORT);
        model.network.push(lan_label);
    }
    model
}

/// Builds a [`LinkSnapshot`] from live session state for [`crate::vr_bench::RecommendBench`].
#[expect(clippy::too_many_arguments)]
pub fn build_link_snapshot(
    connected: bool,
    is_cable: bool,
    link_kbps: Option<u32>,
    refresh_rates: &[f32],
    eye_size: Option<[u32; 2]>,
    stream_fps: Option<f32>,
    decode_ms: Option<f32>,
    sent_mbps: Option<f64>,
    mbps_active: Option<u64>,
    mbps_set: Option<u64>,
) -> LinkSnapshot {
    let mut rounded_rates = Vec::with_capacity(refresh_rates.len());
    round_refresh_rates_into(refresh_rates, &mut rounded_rates);
    LinkSnapshot {
        connected,
        path: connected.then(|| StreamPath::of(is_cable)),
        link_kbps,
        supports_eac: false,
        supports_foveation: true,
        refresh_rates: rounded_rates,
        eye: eye_size.map(|[w, h]| (w, h)),
        stream_fps: stream_fps.map(f64::from),
        rtt_ms: None,
        network_ms: None,
        decode_ms: decode_ms.map(f64::from),
        loss_pct: None,
        sent_mbps,
        mbps_active,
        mbps_set,
    }
}
