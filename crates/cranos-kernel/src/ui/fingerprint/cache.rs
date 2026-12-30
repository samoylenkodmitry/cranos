use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::{CachedRcSlice, CachedStrRc};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    CachedRcSnapshot, CachedString, UiFingerprint,
};
use cranos_runtime::text_edit::TextEdit;

use crate::app_views::{ChatState, ModelsState};
use crate::desktop::{EditorUiState, KiwixUiState, TerminalUiState, WebUiState};
use crate::ext4::DiscoveredModel;

use super::super::types::{ChatMessage, ContainerEditorDraft, SystemSummary};

pub(in crate::ui) fn empty_audio_snapshot() -> crate::audio::AudioUiSnapshot {
    crate::audio::AudioUiSnapshot {
        cfg: cranos_runtime::audio::AudioConfig::default_const(),
        hda_ready: false,
        hda_summary: String::new(),
        headset_connected: false,
        speakers_active: false,
        headset_active: false,
        out_peak_pct: 0,
        mic_peak_pct: 0,
        mic_packets: 0,
        mic_buffered_bytes: 0,
        underruns: 0,
        causes: cranos_runtime::audio::gaps::Causes::default(),
        dropped_frames: 0,
        start_ahead: None,
        output: "none",
        output_restarts: 0,
        active_streams: Vec::new(),
    }
}

pub(in crate::ui) fn empty_wifi_info() -> crate::wifi::WifiInterfaceInfo {
    crate::wifi::WifiInterfaceInfo {
        available: false,
        airgap_blocked: false,
        state: "idle",
        data_port_open: false,
        mac: [0; 6],
        fw_version: String::new(),
        ssid: None,
        bssid: None,
        channel: 0,
        freq_mhz: 0,
        rssi_dbm: 0,
        security: None,
        retry_attempts: 0,
        last_error: None,
        tx_packets: 0,
        rx_packets: 0,
        tx_errors: 0,
        rx_ccmp_errors: 0,
        rx_replays: 0,
        rx_duplicates: 0,
        rx_replays_ooo: 0,
        link_mode: "",
        channel_width_mhz: 0,
        link_speed_mbps: 0,
    }
}

pub(in crate::ui) struct UiFrameSnapshotCache {
    pub(in crate::ui) chat: Option<(UiFingerprint, Option<TextEdit>, Rc<ChatState>)>,
    pub(in crate::ui) chat_messages: CachedRcSlice<ChatMessage>,
    pub(in crate::ui) chat_draft: CachedStrRc,
    pub(in crate::ui) kiwix: CachedRcSnapshot<KiwixUiState>,
    pub(in crate::ui) web: CachedRcSnapshot<WebUiState>,
    pub(in crate::ui) terminal: CachedRcSnapshot<TerminalUiState>,
    pub(in crate::ui) editor: CachedRcSnapshot<EditorUiState>,
    pub(in crate::ui) models: CachedRcSnapshot<ModelsState>,
    pub(in crate::ui) discovered_models: CachedRcSlice<DiscoveredModel>,
    pub(in crate::ui) ai_scripts: CachedRcSlice<String>,
    pub(in crate::ui) gpu_status: CachedStrRc,
    pub(in crate::ui) power_label: CachedStrRc,
    pub(in crate::ui) installer_query: CachedStrRc,
    pub(in crate::ui) hotkey_recording_id: CachedStrRc,
    pub(in crate::ui) cfg: CachedRcSnapshot<cranos_runtime::system_config::SystemConfig>,
    pub(in crate::ui) storage: CachedRcSnapshot<crate::system_config::StorageSnapshot>,
    pub(in crate::ui) container_editor: CachedRcSnapshot<ContainerEditorDraft>,
    pub(in crate::ui) triage_report: CachedRcSnapshot<str>,
    pub(in crate::ui) sys: CachedRcSnapshot<SystemSummary>,
    pub(in crate::ui) empty_cfg: Rc<cranos_runtime::system_config::SystemConfig>,
    pub(in crate::ui) empty_installer: Rc<crate::app_installer::InstallerSnapshot>,
    pub(in crate::ui) empty_storage: Rc<crate::system_config::StorageSnapshot>,
    pub(in crate::ui) empty_sys: Rc<SystemSummary>,
    pub(in crate::ui) empty_str: Rc<str>,
    pub(in crate::ui) kiwix_subtitle: CachedString,
    pub(in crate::ui) editor_subtitle: CachedString,
}

impl UiFrameSnapshotCache {
    pub(in crate::ui) fn new() -> Self {
        Self {
            chat: None,
            chat_messages: CachedRcSlice::new(),
            chat_draft: CachedStrRc::new(),
            kiwix: CachedRcSnapshot::new(),
            web: CachedRcSnapshot::new(),
            terminal: CachedRcSnapshot::new(),
            editor: CachedRcSnapshot::new(),
            models: CachedRcSnapshot::new(),
            discovered_models: CachedRcSlice::new(),
            ai_scripts: CachedRcSlice::new(),
            gpu_status: CachedStrRc::new(),
            power_label: CachedStrRc::new(),
            installer_query: CachedStrRc::new(),
            hotkey_recording_id: CachedStrRc::new(),
            cfg: CachedRcSnapshot::new(),
            storage: CachedRcSnapshot::new(),
            container_editor: CachedRcSnapshot::new(),
            triage_report: CachedRcSnapshot::new(),
            sys: CachedRcSnapshot::new(),
            empty_cfg: Rc::new(cranos_runtime::system_config::SystemConfig::default()),
            empty_installer: Rc::new(crate::app_installer::empty_snapshot()),
            empty_storage: Rc::new(crate::system_config::StorageSnapshot::default()),
            empty_sys: Rc::new(SystemSummary::default()),
            empty_str: Rc::from(""),
            kiwix_subtitle: CachedString::with_capacity(32),
            editor_subtitle: CachedString::with_capacity(48),
        }
    }
}
