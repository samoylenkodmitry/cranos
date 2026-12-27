//! Unified CranVR menu model, ESP settings persistence, and `cranvr-host-core::pages` bridge.
//!
//! Ensures the Quest 3 VR hand console and the standalone CranOS `CranVR` desktop window execute
//! the exact same canonical pages, 3D hologram `ChoiceShape`s, per-game options, Steam tab, and
//! hardware recommendation presets as macOS `cranvr-app`.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use std::net::Ipv4Addr;

use cranos_runtime::audio::{AudioConfig, OutputSink};
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::{
    VrHandControlsView, VrMenuButtonView, VrMenuControlsView, VrMenuHeadsetView, VrMenuJsonWriter,
    VrMenuOptView, VrMenuPressView,
};
use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::vr_menu_json_buffer_cap;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    vr_floor_height_cm_from_offset_mm, vr_scale_pct_from_f32, write_prefixed_err_into,
    write_vr_desktop_label_into, write_vr_lan_label_into, write_vr_pairing_title_into,
    write_vr_primary_display_label_into, write_vr_quest_headset_label_into,
    write_vr_storage_detail_into,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::round_refresh_rates_into;
use cranos_runtime::system_config::VrConfig;
use cranos_runtime::vr_bus::Codec as BusCodec;
use cranos_runtime::vr_presentation::{REFRESH_PRESETS, StreamPreferences};
use cranvr_common::audio::AudioOutput;
use cranvr_common::codec::StreamCodec;
use cranvr_common::controls::HandControls;
use cranvr_common::menu::{Button, Buttons, ChoiceShape, Item, Page, Press, Style, Tone};
use cranvr_host_core::DesktopWindowEntry;
use cranvr_host_core::app_model::{
    AppModel, AppSettings, GameEntry, HeadsetInfo, HostPlatform, NativeStatus, PairedHeadset,
    RecordingControls, SteamState, UsbStatus,
};
use cranvr_host_core::launch::Engine;
use cranvr_host_core::pages::pages as core_pages;
use cranvr_host_core::recommend::{LinkSnapshot, RecommendState, StreamPath};
use cranvr_proto::discovery::DEFAULT_PORT;
use cranvr_proto::identity::{KEY_LEN, to_hex};

use crate::{desktop_bridge, fat32, fb, kprintln, net, vr_captures, vr_games, vr_runtime};

/// Crash-safe JSON settings file on ESP matching macOS `app.json` field-for-field.
pub const VR_SETTINGS_ESP_PATH: &str = "/esp/CRANVR.JSN";
const MAX_VR_SETTINGS_BYTES: usize = 64 * 1024;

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

/// Loads `/esp/CRANVR.JSN` via `AppSettings::read()`, falling back to defaults hydrated from
/// `system_config::VrConfig` when first upgrading an installation.
pub fn load_vr_settings(sys_vr: &VrConfig) -> AppSettings {
    if let Ok(raw) = fat32::read_file(VR_SETTINGS_ESP_PATH, MAX_VR_SETTINGS_BYTES)
        && let Ok(text) = core::str::from_utf8(&raw)
    {
        let reading = AppSettings::read(text);
        if reading.broken.is_none() {
            if !reading.unreadable.is_empty() {
                kprintln!(
                    "[vr] Restored {} with {} fallback field(s)",
                    VR_SETTINGS_ESP_PATH,
                    reading.unreadable.len()
                );
            }
            return reading.settings;
        }
        kprintln!(
            "[vr] Ignoring unreadable {} ({:?}); using defaults",
            VR_SETTINGS_ESP_PATH,
            reading.broken
        );
    }
    let mut settings = AppSettings::default();
    sync_stream_prefs_to_settings(sys_vr.stream, &mut settings);
    if sys_vr.floor_offset_mm != 0 {
        settings.floor_height_cm = Some(vr_floor_height_cm_from_offset_mm(sys_vr.floor_offset_mm));
    }
    settings
}

/// Persists `settings` to `/esp/CRANVR.JSN` in the background and keeps unknown and unreadable entries.
pub fn save_vr_settings(settings: &AppSettings) -> Result<(), String> {
    let existing = fat32::read_file(VR_SETTINGS_ESP_PATH, MAX_VR_SETTINGS_BYTES)
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok());
    let text = settings.file_text(existing.as_deref())?;
    fat32::save(VR_SETTINGS_ESP_PATH, text.as_bytes()).map_err(|e| {
        let mut msg = String::with_capacity(34 + e.len());
        write_prefixed_err_into(&mut msg, "ESP CranVR settings write failed: ", e);
        msg
    })
}

/// Maps `AppSettings` stream preferences into CranOS's bare-metal `StreamPreferences`.
pub fn sync_settings_to_stream_prefs(settings: &AppSettings, prefs: &mut StreamPreferences) {
    prefs.refresh_hz = if REFRESH_PRESETS.contains(&settings.fps) {
        settings.fps
    } else {
        120
    };
    let pct = vr_scale_pct_from_f32(settings.game_scale);
    prefs.scale_pct = StreamPreferences::snap_scale_pct(pct);
    prefs.bitrate_mbps = if settings.mbps == 0 {
        None
    } else {
        Some(StreamPreferences::snap_bitrate_mbps(settings.mbps))
    };
    match settings.stream_codec {
        StreamCodec::Hevc | StreamCodec::Eac => {
            prefs.preferred_codec = BusCodec::Hevc;
        }
        StreamCodec::Auto => {}
    }
    prefs.predict_poses = settings.predict_poses;
}

/// Syncs CranOS system audio routing/mute state back into CranVR menu [`AppSettings`].
pub fn sync_audio_config_to_settings(audio: &AudioConfig, settings: &mut AppSettings) {
    settings.audio_output = if audio.muted || (audio.speakers_muted && audio.headset_muted) {
        AudioOutput::Muted
    } else {
        match audio.output_sink {
            OutputSink::Headset => AudioOutput::HeadsetOnly,
            OutputSink::Speakers => AudioOutput::MacOnly,
            OutputSink::Both => {
                if audio.speakers_muted {
                    AudioOutput::HeadsetOnly
                } else if audio.headset_muted {
                    AudioOutput::MacOnly
                } else {
                    AudioOutput::Both
                }
            }
            OutputSink::Auto => {
                if audio.speakers_muted && !audio.headset_muted {
                    AudioOutput::HeadsetOnly
                } else if audio.headset_muted && !audio.speakers_muted {
                    AudioOutput::MacOnly
                } else {
                    settings.audio_output
                }
            }
        }
    };
}

/// Maps CranOS's `StreamPreferences` back into `AppSettings` (e.g. after `/vr/stream` HTTP updates).
pub fn sync_stream_prefs_to_settings(prefs: StreamPreferences, settings: &mut AppSettings) {
    settings.fps = prefs.refresh_hz;
    settings.game_scale = f32::from(prefs.scale_pct) / 100.0;
    settings.mbps = prefs.bitrate_mbps.unwrap_or(0);
    settings.stream_codec = match prefs.preferred_codec {
        BusCodec::Hevc => StreamCodec::Hevc,
        BusCodec::H264 => StreamCodec::Auto,
    };
    settings.predict_poses = prefs.predict_poses;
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

    let recording_storage_detail = match vr_captures::active_storage_root() {
        Some(root) => {
            let mut detail = String::with_capacity(root.len().saturating_add(48));
            write_vr_storage_detail_into(&mut detail, &root);
            detail
        }
        None => String::from("RAM-only (no writable FAT32 storage with required free headroom)"),
    };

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

/// Builds all canonical CranVR pages via `cranvr_host_core::pages::pages`, injecting only a
/// temporary pairing-approval banner at the top of `play` while a new headset awaits approval.
pub fn build_pages(
    settings: &AppSettings,
    model: &AppModel,
    pending_approval: Option<&(String, String)>,
) -> Vec<Page> {
    let mut pages = core_pages(settings, model);
    if let Some((headset_name, code)) = pending_approval
        && let Some(play) = pages
            .iter_mut()
            .find(|p| p.id == cranvr_host_core::pages::PLAY)
    {
        let mut title = String::with_capacity(headset_name.len() + code.len() + 32);
        write_vr_pairing_title_into(&mut title, headset_name, code);
        let banner = [
            Item::Heading {
                text: String::from("Headset Pairing Request"),
            },
            Item::Buttons(Buttons {
                title,
                detail: String::from("Verify this code matches the headset before approving."),
                hint: String::new(),
                buttons: vec![
                    Button::run("Approve Headset", "vr.approve").styled(Style::Primary),
                    Button::run("Deny", "vr.deny").styled(Style::Danger),
                ],
            }),
        ];
        play.items.splice(0..0, banner);
    }
    pages
}

fn hand_controls_view(hand: HandControls) -> VrHandControlsView {
    VrHandControlsView {
        trigger: hand.trigger.key(),
        grip: hand.grip.key(),
        primary: hand.primary.key(),
        secondary: hand.secondary.key(),
        stick_click: hand.stick_click.key(),
        stick_vertical: hand.stick_vertical.key(),
        stick_horizontal: hand.stick_horizontal.key(),
        menu: hand.menu.key(),
    }
}

fn tone_key(tone: Tone) -> &'static str {
    match tone {
        Tone::Normal => "normal",
        Tone::Muted => "muted",
        Tone::Good => "good",
        Tone::Warn => "warn",
    }
}

fn choice_shape_key(shape: ChoiceShape) -> Option<&'static str> {
    match shape {
        ChoiceShape::Keys => None,
        ChoiceShape::Cubes => Some("cubes"),
        ChoiceShape::Gems => Some("gems"),
        ChoiceShape::Petals => Some("petals"),
        ChoiceShape::Arc => Some("arc"),
        ChoiceShape::Stepper => Some("stepper"),
    }
}

fn button_style_key(style: Style) -> &'static str {
    match style {
        Style::Normal => "normal",
        Style::Primary => "primary",
        Style::Danger => "danger",
    }
}

/// Builds the canonical `vr-menu.json` string sent to Quest 3 and served by `GET /vr/menu`.
pub fn build_menu_json(
    settings: &AppSettings,
    model: &AppModel,
    pending_approval: Option<&(String, String)>,
    notice: Option<&str>,
) -> String {
    let pages = build_pages(settings, model, pending_approval);
    let cap = vr_menu_json_buffer_cap(
        pending_approval.is_some(),
        model.games.len(),
        model.desktop_windows.len(),
    );
    let controls = VrMenuControlsView {
        left: hand_controls_view(settings.controls.left),
        right: hand_controls_view(settings.controls.right),
        models_in_game: settings.controls.models_in_game.key(),
        menu_hand: settings.controls.menu_hand.key(),
    };
    let headset = VrMenuHeadsetView {
        room: settings.headset_room.as_deref(),
        volume: settings.headset_volume,
        interface: settings.headset_interface.as_deref(),
        theme: settings.headset_theme.as_deref(),
        super_resolution: settings.headset_super_resolution.as_deref(),
    };
    let mut out = String::with_capacity(cap);
    let mut writer = VrMenuJsonWriter::begin(&mut out, &controls, &headset, notice);
    for page in &pages {
        writer.begin_page(&page.id, &page.title, &page.short, page.listed);
        for item in &page.items {
            match item {
                Item::Heading { text } => writer.push_heading(text),
                Item::Text { text, tone } => writer.push_text(text, tone_key(*tone)),
                Item::Choice(c) => writer.push_choice(
                    &c.id,
                    c.subject.as_deref(),
                    &c.label,
                    c.options.iter().map(|o| VrMenuOptView {
                        value: &o.value,
                        label: &o.label,
                    }),
                    &c.value,
                    &c.hint,
                    c.restarts,
                    choice_shape_key(c.shape),
                ),
                Item::Toggle(t) => writer.push_toggle(
                    &t.id,
                    t.subject.as_deref(),
                    &t.label,
                    t.on,
                    &t.hint,
                    t.restarts,
                ),
                Item::Field(f) => {
                    writer.push_field(&f.id, f.subject.as_deref(), &f.label, &f.value, &f.hint)
                }
                Item::Buttons(row) => writer.push_buttons(
                    &row.title,
                    &row.detail,
                    row.buttons.iter().map(|b| VrMenuButtonView {
                        label: &b.label,
                        press: match &b.press {
                            Press::Run { id, subject } => VrMenuPressView::Run {
                                id,
                                subject: subject.as_deref(),
                            },
                            Press::Open { page } => VrMenuPressView::Open { page },
                        },
                        style: button_style_key(b.style),
                        running: &b.running,
                        busy: b.busy,
                    }),
                    &row.hint,
                ),
            }
        }
        writer.end_page();
    }
    writer.finish();
    out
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
