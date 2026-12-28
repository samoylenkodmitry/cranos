use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::{CachedRcSlice, CachedStrRc};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    CachedRcSnapshot, CachedString, UiFingerprint, UiFingerprintHasher,
};
use cranos_runtime::text_edit::TextEdit;

use crate::app_views::{ChatState, ModelsState};
use crate::desktop::{EditorUiState, KiwixUiState, TerminalUiState, WebUiState};
use crate::ext4::DiscoveredModel;
use crate::llm_session::SessionPhase;

use super::shared::UiShared;
use super::types::{ChatMessage, ContainerEditorDraft, SystemSummary};

pub(super) fn empty_audio_snapshot() -> crate::audio::AudioUiSnapshot {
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

pub(super) fn empty_wifi_info() -> crate::wifi::WifiInterfaceInfo {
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

pub(super) struct UiFrameSnapshotCache {
    pub(super) chat: Option<(UiFingerprint, Option<TextEdit>, Rc<ChatState>)>,
    pub(super) chat_messages: CachedRcSlice<ChatMessage>,
    pub(super) chat_draft: CachedStrRc,
    pub(super) kiwix: CachedRcSnapshot<KiwixUiState>,
    pub(super) web: CachedRcSnapshot<WebUiState>,
    pub(super) terminal: CachedRcSnapshot<TerminalUiState>,
    pub(super) editor: CachedRcSnapshot<EditorUiState>,
    pub(super) models: CachedRcSnapshot<ModelsState>,
    pub(super) discovered_models: CachedRcSlice<DiscoveredModel>,
    pub(super) ai_scripts: CachedRcSlice<String>,
    pub(super) gpu_status: CachedStrRc,
    pub(super) power_label: CachedStrRc,
    pub(super) installer_query: CachedStrRc,
    pub(super) hotkey_recording_id: CachedStrRc,
    pub(super) cfg: CachedRcSnapshot<cranos_runtime::system_config::SystemConfig>,
    pub(super) storage: CachedRcSnapshot<crate::system_config::StorageSnapshot>,
    pub(super) container_editor: CachedRcSnapshot<ContainerEditorDraft>,
    pub(super) triage_report: CachedRcSnapshot<str>,
    pub(super) sys: CachedRcSnapshot<SystemSummary>,
    pub(super) empty_cfg: Rc<cranos_runtime::system_config::SystemConfig>,
    pub(super) empty_installer: Rc<crate::app_installer::InstallerSnapshot>,
    pub(super) empty_storage: Rc<crate::system_config::StorageSnapshot>,
    pub(super) empty_sys: Rc<SystemSummary>,
    pub(super) empty_str: Rc<str>,
    pub(super) kiwix_subtitle: CachedString,
    pub(super) editor_subtitle: CachedString,
}

impl UiFrameSnapshotCache {
    pub(super) fn new() -> Self {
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

pub(super) fn hash_sys_summary(h: &mut UiFingerprintHasher, sys: &SystemSummary) {
    h.write_str(&sys.cpu_brand);
    h.write_usize(sys.logical_cores);
    h.write_usize(sys.physical_cores);
    h.write_usize(sys.ram_mib);
    h.write_usize(sys.arena_mib);
    h.write_str(&sys.simd_label);
    h.write_bool(sys.huge_pages_1g);
    h.write_u64(sys.barrier_ns);
    h.write_str(&sys.gop_res);
    h.write_str(&sys.input_summary);
    h.write_str(&sys.storage_summary);
    h.write_str(&sys.audio_summary);
    h.write_str(&sys.net_summary);
    match &sys.link {
        Some(link) => {
            h.write_u64(1);
            h.write_bool(link.wireless);
            h.write_bool(link.up);
            match link.address {
                Some(ip) => {
                    h.write_u64(1);
                    h.write_bytes(&ip);
                }
                None => h.write_u64(0),
            }
        }
        None => h.write_u64(0),
    }
    h.write_str(&sys.model_name);
    h.write_str(&sys.model_detail);
    h.write_bool(sys.has_model);
    h.write_bool(sys.is_looped);
    h.write_bool(sys.has_routecrack);
    h.write_bool(sys.has_tools);
    h.write_u64(sys.boot_ms);
}

pub(super) fn fp_sys(sys: &SystemSummary) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    hash_sys_summary(&mut h, sys);
    h.finish()
}

pub(super) fn fp_str(s: &str) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(s);
    h.finish()
}

pub(super) fn fp_str_slice(items: &[String]) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(items.len());
    for item in items {
        h.write_str(item);
    }
    h.finish()
}

pub(super) fn fp_discovered_models(models: &[DiscoveredModel]) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(models.len());
    for m in models {
        h.write_usize(m.vol_idx);
        h.write_u64(u64::from(m.inode));
        h.write_str(&m.path);
        h.write_str(&m.filename);
        h.write_u64(m.size_bytes);
        h.write_str(&m.arch);
        h.write_str(&m.title);
    }
    h.finish()
}

pub(super) fn fp_chat_messages(messages: &[ChatMessage]) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(messages.len());
    for m in messages {
        h.write_bool(m.is_user);
        h.write_str(&m.text);
        h.write_str(&m.meta);
    }
    h.finish()
}

pub(super) fn fp_chat(s: &UiShared, messages_fp: UiFingerprint) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_u64(messages_fp.0);
    h.write_u64(messages_fp.1);
    h.write_usize(s.ai_scripts.len());
    for p in &s.ai_scripts {
        h.write_str(p);
    }
    h.write_str(&s.draft);
    match s.phase {
        SessionPhase::Idle => h.write_u64(0),
        SessionPhase::Prefilling {
            done,
            total,
            kv_base,
            is_tool,
        } => {
            h.write_u64(1);
            h.write_usize(done);
            h.write_usize(total);
            h.write_usize(kv_base);
            h.write_bool(is_tool);
        }
        SessionPhase::Generating => h.write_u64(2),
    }
    h.write_bool(s.thinking);
    h.write_bool(s.tools_enabled);
    h.write_str(s.loopcd_label);
    hash_sys_summary(&mut h, &s.sys);
    h.finish()
}

pub(super) fn fp_kiwix(kw: &KiwixUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(kw.catalog.len());
    for z in &kw.catalog {
        h.write_str(&z.filename);
        h.write_u64(z.size_bytes);
    }
    h.write_str(&kw.selected_archive);
    h.write_str(&kw.mode);
    h.write_str(&kw.query);
    h.write_str(&kw.status);
    h.write_usize(kw.hits.len());
    for hit in &kw.hits {
        h.write_str(&hit.archive);
        h.write_str(&hit.path);
        h.write_str(&hit.title);
        h.write_str(hit.source);
    }
    h.write_str(&kw.article_title);
    h.write_str(&kw.article_archive);
    h.write_str(&kw.article_path);
    h.write_str(&kw.article_text);
    h.write_usize(kw.article_offset);
    h.write_usize(kw.article_total);
    h.write_usize(kw.history.len());
    h.finish()
}

pub(super) fn fp_web(wb: &WebUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(&wb.engine);
    h.write_str(&wb.query);
    h.write_str(&wb.status);
    h.write_str(&wb.page_url);
    h.write_str(&wb.page_text);
    match &wb.failure {
        Some(f) => {
            h.write_u64(1);
            h.write_str(f.text);
            h.write_bool(f.offline);
            h.write_str(&f.cause);
        }
        None => h.write_u64(0),
    }
    h.write_usize(wb.results.len());
    for r in &wb.results {
        h.write_str(&r.title);
        h.write_str(&r.url);
        h.write_str(&r.snippet);
        h.write_str(r.source);
    }
    h.finish()
}

pub(super) fn fp_terminal(tm: &TerminalUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(&tm.input);
    h.write_bool(tm.input_overflow);
    h.write_usize(tm.lines.len());
    for line in &tm.lines {
        h.write_u64(u64::from(line.kind));
        h.write_str(&line.text);
    }
    h.finish()
}

pub(super) fn fp_editor(ed: &EditorUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(&ed.filename);
    h.write_str(&ed.source);
    h.write_bool(ed.is_asm);
    h.write_bool(ed.dirty);
    h.write_str(&ed.output);
    h.write_bool(ed.output_ok);
    h.write_str(&ed.last_error);
    h.write_str(&ed.status);
    h.write_usize(ed.ram_files.len());
    for (p, n) in &ed.ram_files {
        h.write_str(p);
        h.write_usize(*n);
    }
    h.finish()
}

pub(super) fn fp_models(s: &UiShared) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(s.discovered_models.len());
    for m in &s.discovered_models {
        h.write_usize(m.vol_idx);
        h.write_u64(u64::from(m.inode));
        h.write_str(&m.path);
        h.write_str(&m.filename);
        h.write_u64(m.size_bytes);
        h.write_str(&m.arch);
        h.write_str(&m.title);
    }
    h.write_opt_usize(s.active_model_idx);
    h.write_bool(s.gpu_ready);
    h.write_str(&s.gpu_status);
    match &s.loading_progress {
        Some(lp) => {
            h.write_u64(1);
            h.write_str(&lp.title);
            h.write_str(&lp.path);
            h.write_u64(lp.done_bytes);
            h.write_u64(lp.total_bytes);
            h.write_u64(lp.mb_per_sec);
            h.write_str(&lp.stage);
        }
        None => h.write_u64(0),
    }
    h.write_opt_str(s.load_error.as_deref());
    h.write_bool(s.models_scanned);
    h.finish()
}

pub(super) fn fp_storage(st: &crate::system_config::StorageSnapshot) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(st.disks.len());
    for d in &st.disks {
        h.write_usize(d.disk_idx);
        h.write_str(&d.model);
        h.write_u64(u64::from(d.nsid));
        h.write_usize(d.sector_size);
        h.write_u64(d.size_mib);
        h.write_bytes(&[d.pci_loc.0, d.pci_loc.1, d.pci_loc.2]);
    }
    h.write_usize(st.volumes.len());
    for v in &st.volumes {
        h.write_str(&v.id_hex);
        h.write_str(v.kind);
        h.write_usize(v.disk_idx);
        h.write_opt_usize(v.gpt_part);
        h.write_opt_str(v.file_path.as_deref());
        h.write_str(&v.location);
        h.write_str(&v.short_name);
        h.write_u64(v.size_mib);
        h.write_bool(v.duplicate);
        h.write_usize(v.bound_apps.len());
        for app in &v.bound_apps {
            h.write_str(app);
        }
    }
    h.write_usize(st.discovered_images.len());
    for img in &st.discovered_images {
        h.write_str(&img.image);
        h.write_str(&img.path);
        h.write_u64(img.size_mib);
        h.write_bool(img.has_home);
        h.write_bool(img.has_audio);
        h.write_bool(img.has_vfs_ro);
        h.write_bool(img.has_venus_core);
        h.write_bool(img.has_vr_audio);
        h.write_usize(img.programs.len());
        for p in &img.programs {
            h.write_str(p);
        }
    }
    h.write_usize(st.writable_volumes.len());
    for w in &st.writable_volumes {
        h.write_str(&w.mount);
        h.write_str(&w.label);
        h.write_usize(w.disk_idx);
        h.write_usize(w.part_num);
        h.write_u64(w.free_bytes);
        h.write_u64(w.total_bytes);
        h.write_bool(w.is_esp);
    }
    h.write_opt_u64(st.esp_free_mib);
    h.write_opt_u64(st.esp_total_mib);
    h.write_opt_str(st.captures_root.as_deref());
    h.write_usize(st.shares.len());
    for sh in &st.shares {
        h.write_str(&sh.host_path);
        h.write_str(&sh.alias);
        h.write_u64(sh.mode as u64);
    }
    h.finish()
}

pub(super) fn fp_container_editor(d: &ContainerEditorDraft) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_opt_usize(d.index);
    h.write_str(&d.image);
    h.write_str(&d.program);
    h.write_str(&d.label);
    h.write_usize(d.memory_mib);
    h.write_usize(d.vcpus);
    h.write_opt_u64(d.render.map(|r| r as u64));
    h.write_bool(d.web);
    h.write_bool(d.audio);
    h.write_bool(d.vfs_ro);
    h.write_bool(d.allow_grants);
    h.write_u64(d.clipboard_policy as u64);
    h.write_usize(d.mounts.len());
    for m in &d.mounts {
        h.write_str(&m.host_path);
        h.write_str(&m.alias);
        h.write_u64(m.mode as u64);
    }
    h.write_opt_str(d.share_group.as_deref());
    h.write_bool(d.nvenc);
    h.write_bool(d.vrbus);
    h.write_opt_u64(d.openvr.map(|r| r as u64));
    match d.home {
        Some(id) => {
            h.write_u64(1);
            let hex = id.to_hex_buf();
            h.write_bytes(&hex);
        }
        None => h.write_u64(0),
    }
    h.write_opt_str(d.home_dir.as_deref());
    h.write_bool(d.extra.is_some());
    h.write_bool(d.vr_grant.is_some());
    h.write_bool(d.keep_memory);
    h.finish()
}
