//! Persistent CranOS system configuration, storage inventory, and live sync.
//!
//! Backs `/esp/CRANCFG.DAT` via `fat32::write_file_safe` (CoW + `.BAK` + readback verify)
//! and bridges container persistence defaults, verified `CRANVOL1` home volumes, and CranVR
//! streaming/floor settings between the desktop UI, `/config` HTTP API, and `vr_host`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::block_volume::{DiscoveredVolume, discover_all_volumes};
use cranos_runtime::capture_storage::WritableVolumeInfo;
use cranos_runtime::intent::{IntentTarget, IntentVerb, MediaType};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::system_config::{
    BootApp, LaunchPersistence, MAX_BYTES, STORE_PATH, SystemConfig, VrRuntimePref, codec_as_str,
    container_key, parse_codec,
};
use cranos_runtime::vr_presentation::StreamPreferences;

use crate::sync::SpinMutex;
use crate::{fat32, kprintln, live_window, nvme, vr_host};

static CONFIG: SpinMutex<SystemConfig> = SpinMutex::new(SystemConfig {
    vr: cranos_runtime::system_config::VrConfig {
        runtime: VrRuntimePref::OpenXrDirect,
        stream: StreamPreferences::new(),
        floor_offset_mm: 0,
    },
    containers: Vec::new(),
    intents: Vec::new(),
    boot_apps: Vec::new(),
});

#[derive(Clone, Debug)]
pub struct DiskEntry {
    pub disk_idx: usize,
    pub model: String,
    pub nsid: u32,
    pub sector_size: usize,
    pub size_mib: u64,
    pub pci_loc: (u8, u8, u8),
}

#[derive(Clone, Debug)]
pub struct VolumeEntry {
    pub id_hex: String,
    pub disk_idx: usize,
    pub gpt_part: Option<usize>,
    pub size_mib: u64,
    pub duplicate: bool,
    pub bound_apps: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct StorageSnapshot {
    pub disks: Vec<DiskEntry>,
    pub volumes: Vec<VolumeEntry>,
    pub writable_volumes: Vec<WritableVolumeInfo>,
    pub esp_free_mib: Option<u64>,
    pub esp_total_mib: Option<u64>,
    pub captures_root: Option<String>,
}

#[derive(Clone, Debug)]
pub enum ConfigChange {
    ContainerPersistence {
        key: String,
        persistence: LaunchPersistence,
    },
    ClearContainerPersistence {
        key: String,
    },
    VrRuntime(VrRuntimePref),
    VrFloorOffsetMm(i16),
    SetIntent {
        media: MediaType,
        verb: IntentVerb,
        target: IntentTarget,
    },
    ClearIntent {
        media: MediaType,
        verb: IntentVerb,
    },
    SetBootOnStart {
        app: BootApp,
        enabled: bool,
    },
}

/// Restores `/esp/CRANCFG.DAT` if present; falls back cleanly to defaults when missing or corrupt.
pub fn restore() {
    let raw = match fat32::read_file(STORE_PATH, MAX_BYTES + 1) {
        Ok(data) => data,
        Err(_) => return,
    };
    match SystemConfig::decode(&raw) {
        Ok(cfg) => {
            kprintln!(
                "[config] Restored {} (vr={} {}Hz scale={}% floor={}mm, {} container pref(s), {} boot app(s))",
                STORE_PATH,
                cfg.vr.runtime.as_str(),
                cfg.vr.stream.refresh_hz,
                cfg.vr.stream.scale_pct,
                cfg.vr.floor_offset_mm,
                cfg.containers.len(),
                cfg.boot_apps.len()
            );
            *CONFIG.lock() = cfg.clone();
            vr_host::sync_from_system_config(&cfg.vr);
        }
        Err(err) => {
            kprintln!(
                "[config] Ignoring invalid {} ({}); using defaults",
                STORE_PATH,
                err
            );
            *CONFIG.lock() = SystemConfig::default();
        }
    }
}

pub fn snapshot() -> SystemConfig {
    CONFIG.lock().clone()
}

pub fn default_temporary(entry: &Entry) -> bool {
    CONFIG.lock().default_temporary(entry)
}

pub fn boot_on_start(app: &BootApp) -> bool {
    CONFIG.lock().boot_on_start(app)
}

pub fn boot_apps() -> Vec<BootApp> {
    CONFIG.lock().boot_apps.clone()
}

pub fn apply_vr_floor(raw_y: f32) -> f32 {
    CONFIG.lock().vr.apply_floor_offset(raw_y)
}

fn persist_config(next: SystemConfig) -> Result<SystemConfig, String> {
    let bytes = next.encode().map_err(String::from)?;
    fat32::write_file_safe(STORE_PATH, &bytes)
        .map_err(|e| format!("ESP config write failed: {e}"))?;
    *CONFIG.lock() = next.clone();
    Ok(next)
}

pub fn update_and_save<F>(mutate: F) -> Result<SystemConfig, String>
where
    F: FnOnce(&mut SystemConfig) -> Result<(), &'static str>,
{
    let mut next = CONFIG.lock().clone();
    mutate(&mut next).map_err(String::from)?;
    let saved = persist_config(next)?;
    vr_host::sync_from_system_config(&saved.vr);
    Ok(saved)
}

pub fn apply_change(change: ConfigChange) -> Result<SystemConfig, String> {
    update_and_save(|cfg| {
        match change {
            ConfigChange::ContainerPersistence { key, persistence } => {
                cfg.set_container_persistence(&key, persistence)?;
            }
            ConfigChange::ClearContainerPersistence { key } => {
                cfg.clear_container_persistence(&key)?;
            }
            ConfigChange::VrRuntime(rt) => cfg.vr.runtime = rt,
            ConfigChange::VrFloorOffsetMm(mm) => cfg.vr.floor_offset_mm = mm,
            ConfigChange::SetIntent { media, verb, target } => {
                cfg.set_intent_binding(media, verb, target)?;
            }
            ConfigChange::ClearIntent { media, verb } => {
                cfg.clear_intent_binding(media, verb);
            }
            ConfigChange::SetBootOnStart { app, enabled } => {
                cfg.set_boot_on_start(app, enabled)?;
            }
        }
        cfg.vr.validate()
    })
}

/// Persists updated VR stream preferences triggered from the in-headset CranVR menu or `/vr/stream`.
pub fn save_vr_stream(stream: StreamPreferences) -> Result<(), String> {
    let mut next = CONFIG.lock().clone();
    if next.vr.stream == stream {
        return Ok(());
    }
    next.vr.stream = stream;
    persist_config(next)?;
    Ok(())
}

/// Scans live NVMe namespaces and verified GPT/raw `CRANVOL1` home volumes,
/// cross-referenced against the active `LINUX.CFG` catalog.
pub fn discover_storage_snapshot() -> StorageSnapshot {
    let count = nvme::disk_count();
    let mut disks = Vec::with_capacity(count);
    let mut raw_specs = Vec::with_capacity(count);
    for idx in 0..count {
        if let Some(info) = nvme::disk_info(idx) {
            let size_bytes = info.total_sectors.saturating_mul(info.sector_size as u64);
            disks.push(DiskEntry {
                disk_idx: info.disk_idx,
                model: info.model,
                nsid: info.nsid,
                sector_size: info.sector_size,
                size_mib: size_bytes >> 20,
                pci_loc: info.pci_loc,
            });
            raw_specs.push((info.sector_size, info.total_sectors));
        } else {
            raw_specs.push((0, 0));
        }
    }

    let discovered: Vec<DiscoveredVolume> = discover_all_volumes(&raw_specs, nvme::read_bytes);
    let catalog = live_window::catalog();
    let volumes = discovered
        .into_iter()
        .map(|vol| {
            let bound_apps: Vec<String> = catalog
                .iter()
                .filter(|e| e.home == Some(vol.id))
                .map(|e| e.label.clone())
                .collect();
            VolumeEntry {
                id_hex: vol.id.to_hex(),
                disk_idx: vol.range.disk,
                gpt_part: vol.gpt_part,
                size_mib: vol.range.len >> 20,
                duplicate: vol.duplicate,
                bound_apps,
            }
        })
        .collect();

    StorageSnapshot {
        disks,
        volumes,
        writable_volumes: fat32::data_volume_infos(),
        esp_free_mib: fat32::esp_free_bytes().map(|b| b >> 20),
        esp_total_mib: fat32::esp_total_bytes().map(|b| b >> 20),
        captures_root: crate::vr_captures::active_storage_root(),
    }
}

pub fn status_json() -> String {
    let cfg = snapshot();
    let storage = discover_storage_snapshot();
    let catalog = live_window::catalog();

    let disks_json: Vec<serde_json::Value> = storage
        .disks
        .iter()
        .map(|d| {
            serde_json::json!({
                "disk": d.disk_idx,
                "model": d.model,
                "nsid": d.nsid,
                "sector_size": d.sector_size,
                "size_mib": d.size_mib,
                "pci": format!("{:02x}:{:02x}.{}", d.pci_loc.0, d.pci_loc.1, d.pci_loc.2),
            })
        })
        .collect();

    let volumes_json: Vec<serde_json::Value> = storage
        .volumes
        .iter()
        .map(|v| {
            serde_json::json!({
                "id": v.id_hex,
                "disk": v.disk_idx,
                "kind": if v.gpt_part.is_some() { "gpt" } else { "raw" },
                "gpt_part": v.gpt_part,
                "size_mib": v.size_mib,
                "duplicate": v.duplicate,
                "bound_apps": v.bound_apps,
            })
        })
        .collect();

    let catalog_json: Vec<serde_json::Value> = catalog
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let key = container_key(entry);
            let default_mode = if cfg.default_temporary(entry) {
                "temporary"
            } else {
                "saved"
            };
            serde_json::json!({
                "index": index,
                "key": key,
                "label": entry.label,
                "image": entry.image(),
                "program": entry.program(),
                "has_home": entry.home.is_some(),
                "home_id": entry.home.map(|id| id.to_hex()),
                "default_persistence": default_mode,
                "override": cfg.container_persistence(&key).map(|p| p.as_str()),
                "boot_on_start": cfg.boot_on_start(&BootApp::Container(key.clone())),
                "web": entry.web,
                "vrbus": entry.vrbus,
                "memory_mib": entry.memory_mib,
                "vcpus": entry.vcpus,
            })
        })
        .collect();

    let prefs_json: Vec<serde_json::Value> = cfg
        .containers
        .iter()
        .map(|c| {
            let in_catalog = catalog.iter().any(|e| container_key(e) == c.key);
            serde_json::json!({
                "key": c.key,
                "persistence": c.persistence.as_str(),
                "in_catalog": in_catalog,
            })
        })
        .collect();

    let writable_json: Vec<serde_json::Value> = storage
        .writable_volumes
        .iter()
        .map(|w| {
            serde_json::json!({
                "mount": w.mount,
                "label": w.label,
                "disk": w.disk_idx,
                "part": w.part_num,
                "free_mib": w.free_bytes >> 20,
                "total_mib": w.total_bytes >> 20,
            })
        })
        .collect();

    let intents_json: Vec<serde_json::Value> = cfg
        .intents
        .iter()
        .map(|b| {
            serde_json::json!({
                "media": b.media.mime(),
                "verb": b.verb.as_str(),
                "target": b.target.encode().unwrap_or_default(),
            })
        })
        .collect();
    let boot_apps_json: Vec<String> = cfg
        .boot_apps
        .iter()
        .filter_map(|app| app.encode().ok())
        .collect();
    serde_json::json!({
        "store_path": STORE_PATH,
        "cranos_storage": {
            "captures_root": storage.captures_root,
            "screenshots_dir": storage.captures_root.as_ref().map(|r| format!("{r}/Pictures/Screenshots")),
            "recordings_dir": storage.captures_root.as_ref().map(|r| format!("{r}/Videos/Recordings")),
            "esp_free_mib": storage.esp_free_mib,
            "esp_total_mib": storage.esp_total_mib,
            "writable_volumes": writable_json,
        },
        "vr": {
            "runtime": cfg.vr.runtime.as_str(),
            "runtime_label": cfg.vr.runtime.label(),
            "fps": cfg.vr.stream.refresh_hz,
            "scale_pct": cfg.vr.stream.scale_pct,
            "bitrate_mbps": cfg.vr.stream.bitrate_mbps,
            "codec": codec_as_str(cfg.vr.stream.preferred_codec),
            "predict_poses": cfg.vr.stream.predict_poses,
            "floor_offset_mm": cfg.vr.floor_offset_mm,
        },
        "boot_apps": boot_apps_json,
        "container_prefs": prefs_json,
        "intents": intents_json,
        "catalog": catalog_json,
        "disks": disks_json,
        "volumes": volumes_json,
    })
    .to_string()
}

/// Applies a validated JSON update to `/esp/CRANCFG.DAT` and syncs live VR runtime state.
pub fn apply_json_patch(body: &str) -> Result<String, String> {
    let val: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid JSON payload"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| String::from("expected JSON object"))?;
    if obj.is_empty() {
        return Err(String::from("empty config patch"));
    }
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "vr_runtime"
                | "vr_fps"
                | "vr_scale_pct"
                | "vr_bitrate_mbps"
                | "vr_codec"
                | "vr_predict_poses"
                | "vr_floor_offset_mm"
                | "container_key"
                | "persistence"
                | "boot_app"
                | "boot_on_start"
        ) {
            return Err(format!("unknown config field: {key}"));
        }
    }
    if obj.contains_key("container_key") != obj.contains_key("persistence") {
        return Err(String::from(
            "container_key and persistence must be provided together",
        ));
    }
    if obj.contains_key("boot_app") != obj.contains_key("boot_on_start") {
        return Err(String::from(
            "boot_app and boot_on_start must be provided together",
        ));
    }

    update_and_save(|cfg| {
        if let Some(v) = obj.get("vr_runtime") {
            let s = v.as_str().ok_or("invalid vr_runtime")?;
            cfg.vr.runtime = VrRuntimePref::parse(s).ok_or("unsupported vr_runtime")?;
        }
        if let Some(v) = obj.get("vr_fps") {
            let fps = v.as_u64().ok_or("invalid vr_fps")?;
            cfg.vr.stream.refresh_hz = u32::try_from(fps).map_err(|_| "invalid vr_fps")?;
        }
        if let Some(v) = obj.get("vr_scale_pct") {
            let pct = v.as_u64().ok_or("invalid vr_scale_pct")?;
            cfg.vr.stream.scale_pct = u8::try_from(pct).map_err(|_| "invalid vr_scale_pct")?;
        }
        if let Some(v) = obj.get("vr_bitrate_mbps") {
            if v.is_null() || v.as_str() == Some("auto") {
                cfg.vr.stream.bitrate_mbps = None;
            } else {
                let mbps = v.as_u64().ok_or("invalid vr_bitrate_mbps")?;
                cfg.vr.stream.bitrate_mbps =
                    Some(u32::try_from(mbps).map_err(|_| "invalid vr_bitrate_mbps")?);
            }
        }
        if let Some(v) = obj.get("vr_codec") {
            let s = v.as_str().ok_or("invalid vr_codec")?;
            cfg.vr.stream.preferred_codec = parse_codec(s).ok_or("unsupported vr_codec")?;
        }
        if let Some(v) = obj.get("vr_predict_poses") {
            cfg.vr.stream.predict_poses = v.as_bool().ok_or("invalid vr_predict_poses")?;
        }
        if let Some(v) = obj.get("vr_floor_offset_mm") {
            let mm = v.as_i64().ok_or("invalid vr_floor_offset_mm")?;
            cfg.vr.floor_offset_mm =
                i16::try_from(mm).map_err(|_| "vr_floor_offset_mm out of range")?;
        }
        if let (Some(k), Some(p)) = (obj.get("container_key"), obj.get("persistence")) {
            let ckey = k.as_str().ok_or("invalid container_key")?;
            if p.is_null() || matches!(p.as_str(), Some("default" | "clear")) {
                cfg.clear_container_persistence(ckey)?;
            } else {
                let pstr = p.as_str().ok_or("invalid persistence")?;
                let mode = LaunchPersistence::parse(pstr).ok_or("invalid persistence")?;
                cfg.set_container_persistence(ckey, mode)?;
            }
        }
        if let (Some(app_val), Some(en_val)) = (obj.get("boot_app"), obj.get("boot_on_start")) {
            let app_str = app_val.as_str().ok_or("invalid boot_app")?;
            let enabled = en_val.as_bool().ok_or("invalid boot_on_start")?;
            let app = BootApp::parse(app_str)?;
            cfg.set_boot_on_start(app, enabled)?;
        }
        cfg.vr.validate()
    })?;

    Ok(status_json())
}
