//! Persistent CranOS system configuration, storage inventory, and live sync.
//!
//! Backs `/esp/CRANCFG.DAT` via `fat32::save` (CoW + `.BAK` + readback verify, in the background)
//! and bridges container persistence defaults, verified `CRANVOL1` home volumes, and CranVR
//! streaming/floor settings between the desktop UI, `/config` HTTP API, and `vr_host`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use cranos_runtime::app_model::{
    AddedToContainer, AppRecord, ContainerProfile, add_app_to_container,
    reconcile_promoted_container_config,
};
use cranos_runtime::block_volume::Id;
use cranos_runtime::capture_storage::WritableVolumeInfo;
use cranos_runtime::desktop_look::{Accent, Appearance, DesktopLook};
use cranos_runtime::dock::DockItems;
use cranos_runtime::gpu_startup_policy::GpuModePreference;
use cranos_runtime::home_volume::HomeVolumeCandidate;
use cranos_runtime::hotkeys::{HotkeyBinding, KeyboardSwitch};
use cranos_runtime::keyboard::Layout;
use cranos_runtime::idle::IdleConfig;
use cranos_runtime::intent::{IntentTarget, IntentVerb, MediaType};
use cranos_runtime::linux_app::{Entry, InstalledEntry, OpenVrRuntime, register_install};
use cranos_runtime::render::Backend;
use cranos_runtime::storage_service::{FsKind, PartitionOwner};
use cranos_runtime::system_config::{
    BootApp, DisplayOutputPref, LaunchPersistence, MAX_BYTES, STORE_PATH, SystemConfig,
    VrRuntimePref, codec_as_str, container_key, parse_codec,
};
use cranos_runtime::time_zone::{ClockStyle, TimeConfig, Zone};
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};
use cranos_runtime::vr_presentation::StreamPreferences;
use cranos_runtime::windows_disk::WindowsDisk;

use crate::ext4::DiscoveredContainerImage;
use crate::guest_volume::discover_all_homes;
use crate::read_later::look_later;
use crate::sync::SpinMutex;
use crate::{ext4, fat32, kprintln, live_window, nvme, vr_host};

static CONFIG: SpinMutex<SystemConfig> = SpinMutex::new(SystemConfig {
    vr: cranos_runtime::system_config::VrConfig {
        runtime: VrRuntimePref::OpenXrDirect,
        stream: StreamPreferences::new(),
        floor_offset_mm: 0,
    },
    audio: cranos_runtime::audio::AudioConfig::default_const(),
    look: DesktopLook {
        appearance: Appearance::Dark,
        accent: Accent::Blue,
    },
    dock: DockItems::first(),
    time: TimeConfig::new(),
    keyboard_layouts: Vec::new(),
    keyboard_switch: KeyboardSwitch::Standard,
    idle: IdleConfig::new(),
    gpu_mode: GpuModePreference::Auto,
    containers: Vec::new(),
    muted: Vec::new(),
    intents: Vec::new(),
    boot_apps: Vec::new(),
    displays: Vec::new(),
    hotkeys: Vec::new(),
    hotkeys_custom: false,
    profiles: Vec::new(),
    apps: Vec::new(),
    unknown: Vec::new(),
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
    pub kind: &'static str,
    pub disk_idx: usize,
    pub gpt_part: Option<usize>,
    pub file_path: Option<String>,
    pub location: String,
    pub short_name: String,
    pub size_mib: u64,
    pub duplicate: bool,
    pub bound_apps: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct StorageSnapshot {
    pub disks: Vec<DiskEntry>,
    pub volumes: Vec<VolumeEntry>,
    pub discovered_images: Vec<DiscoveredContainerImage>,
    pub writable_volumes: Vec<WritableVolumeInfo>,
    pub esp_free_mib: Option<u64>,
    pub esp_total_mib: Option<u64>,
    pub captures_root: Option<String>,
    /// Folders that a container can get.
    pub shares: Vec<ContainerMount>,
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
    SetMuted {
        key: String,
        muted: bool,
    },
    SetDisplayMode(DisplayOutputPref),
    SetHotkey(HotkeyBinding),
    RemoveHotkey(String),
    ResetHotkeys,
    UpsertProfile(ContainerProfile),
    RemoveProfile(String),
    UpsertApp(AppRecord),
    RemoveApp(String),
    SetLook(DesktopLook),
    KeepInDock {
        app: BootApp,
        keep: bool,
    },
    /// Moves a program of the dock to the place of another one.
    MoveInDock {
        app: BootApp,
        onto: BootApp,
    },
    /// `None` goes back to the zone that the system finds on the disks at its next start.
    SetZone(Option<Zone>),
    SetClock(ClockStyle),
    /// Time servers on or off.
    SetNetworkTime(bool),
    /// An empty list goes back to the layouts that the system finds on the disks at its next start.
    SetKeyboardLayouts(Vec<Layout>),
    SetIdle(IdleConfig),
}

/// CranOS read the settings file, or the disk has none yet.
static KNOWN: AtomicBool = AtomicBool::new(false);
/// Lock-free mirror of `CONFIG.gpu_mode` for hot startup/model-load policy checks.
static GPU_MODE_PREF: AtomicU8 = AtomicU8::new(GpuModePreference::Auto.to_u8());

/// Restores `/esp/CRANCFG.DAT` if present; falls back cleanly to defaults when missing or corrupt.
pub fn restore() {
    let raw = match fat32::read_file(STORE_PATH, MAX_BYTES + 1) {
        Ok(data) => data,
        Err(error) => {
            KNOWN.store(error == fat32::NOT_FOUND, Ordering::Relaxed);
            return;
        }
    };
    match SystemConfig::decode(&raw) {
        Ok(cfg) => {
            KNOWN.store(true, Ordering::Relaxed);
            kprintln!(
                "[config] Restored {} (vr={} {}Hz scale={}% floor={}mm, {} container pref(s), {} boot app(s), {} unknown key(s))",
                STORE_PATH,
                cfg.vr.runtime.as_str(),
                cfg.vr.stream.refresh_hz,
                cfg.vr.stream.scale_pct,
                cfg.vr.floor_offset_mm,
                cfg.containers.len(),
                cfg.boot_apps.len(),
                cfg.unknown.len()
            );
            *CONFIG.lock() = cfg.clone();
            GPU_MODE_PREF.store(cfg.gpu_mode.to_u8(), Ordering::Release);
            vr_host::sync_from_system_config(&cfg.vr);
            crate::audio::sync_from_system_config(cfg.audio);
            cranos_shell::theme::set_look(cfg.look);
            crate::keyboard::start();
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

pub fn time() -> TimeConfig {
    CONFIG.lock().time
}

pub fn keyboard_layouts() -> Vec<Layout> {
    CONFIG.lock().keyboard_layouts.clone()
}

pub fn idle() -> IdleConfig {
    CONFIG.lock().idle
}

pub fn gpu_mode() -> GpuModePreference {
    GpuModePreference::from_u8(GPU_MODE_PREF.load(Ordering::Acquire))
}

pub fn default_temporary(entry: &Entry) -> bool {
    CONFIG.lock().default_temporary(entry)
}

pub fn boot_on_start(app: &BootApp) -> bool {
    CONFIG.lock().boot_on_start(app)
}

/// Programs that a person keeps in the dock.
pub fn dock() -> DockItems {
    CONFIG.lock().dock.clone()
}

pub fn boot_apps() -> Vec<BootApp> {
    CONFIG.lock().boot_apps.clone()
}

pub fn effective_hotkeys() -> Vec<HotkeyBinding> {
    CONFIG.lock().effective_hotkeys()
}

pub fn profiles() -> Vec<ContainerProfile> {
    CONFIG.lock().profiles.clone()
}

pub fn apps() -> Vec<AppRecord> {
    CONFIG.lock().apps.clone()
}

pub fn apply_vr_floor(raw_y: f32) -> f32 {
    CONFIG.lock().vr.apply_floor_offset(raw_y)
}

fn persist_config(next: SystemConfig) -> Result<SystemConfig, String> {
    let bytes = next.encode().map_err(String::from)?;
    fat32::save(STORE_PATH, &bytes)
        .map_err(|e| format!("the boot disk did not take the settings file ({e})"))?;
    *CONFIG.lock() = next.clone();
    GPU_MODE_PREF.store(next.gpu_mode.to_u8(), Ordering::Release);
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
    crate::audio::sync_from_system_config(saved.audio);
    cranos_shell::theme::set_look(saved.look);
    crate::keyboard::apply();
    crate::prepare::look_again();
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
            ConfigChange::SetMuted { key, muted } => cfg.set_muted(&key, muted)?,
            ConfigChange::SetDisplayMode(pref) => {
                cfg.set_display_pref(pref)?;
            }
            ConfigChange::SetHotkey(binding) => {
                cfg.set_hotkey(binding)?;
            }
            ConfigChange::RemoveHotkey(id) => {
                cfg.remove_hotkey(&id);
            }
            ConfigChange::ResetHotkeys => {
                cfg.reset_hotkeys();
            }
            ConfigChange::UpsertProfile(profile) => {
                cfg.upsert_profile(profile)?;
            }
            ConfigChange::RemoveProfile(id) => {
                cfg.remove_profile(&id);
            }
            ConfigChange::UpsertApp(app) => {
                cfg.upsert_app(app)?;
            }
            ConfigChange::RemoveApp(id) => {
                cfg.remove_app(&id);
            }
            ConfigChange::SetLook(look) => cfg.look = look,
            ConfigChange::KeepInDock { app, keep } => cfg.dock.keep(&app, keep)?,
            ConfigChange::MoveInDock { app, onto } => cfg.dock.move_to(&app, &onto),
            ConfigChange::SetZone(zone) => cfg.set_zone(zone),
            ConfigChange::SetClock(clock) => cfg.set_clock(clock),
            ConfigChange::SetNetworkTime(on) => cfg.set_network_time(on),
            ConfigChange::SetKeyboardLayouts(layouts) => cfg.set_keyboard_layouts(layouts),
            ConfigChange::SetIdle(idle) => cfg.set_idle(idle),
        }
        cfg.vr.validate()?;
        cfg.audio.validate()
    })
}

/// Takes a first guess as if the person had chosen it. A settings file that CranOS could not read stays
/// as it is, so the guess then counts until the end of this run.
pub fn guess(set: impl FnOnce(&mut SystemConfig)) {
    set(&mut CONFIG.lock());
    if KNOWN.load(Ordering::Relaxed)
        && let Err(error) = persist_config(snapshot())
    {
        kprintln!("[config] CranOS cannot keep its first guess: {error}");
    }
}

/// Persists updated system audio settings triggered from the Audio panel, CranVR, or `/audio`.
pub fn save_audio_config(audio_cfg: cranos_runtime::audio::AudioConfig) -> Result<(), String> {
    audio_cfg.validate().map_err(String::from)?;
    let mut next = CONFIG.lock().clone();
    if next.audio == audio_cfg {
        return Ok(());
    }
    next.audio = audio_cfg;
    persist_config(next)?;
    Ok(())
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

/// The home folders and the volumes of this computer. A container reads them and writes nothing.
fn share_folders() -> Vec<ContainerMount> {
    let mut shares: Vec<(String, String)> = Vec::new();
    let mut homes = 0;
    for volume in 0..ext4::volume_count() {
        for entry in ext4::list_dir(&format!("vol{volume}:/home")).unwrap_or_default() {
            if entry.is_dir && !entry.name.starts_with('.') && entry.name != "lost+found" && homes < 4 {
                homes += 1;
                let alias = if homes == 1 { "home".into() } else { format!("home{homes}") };
                shares.push((alias, format!("/vol{volume}/home/{}", entry.name)));
            }
        }
        shares.push((format!("vol{volume}"), format!("/vol{volume}")));
    }
    shares.extend((0..crate::ntfs::volume_count()).map(|i| (format!("ntfs{i}"), format!("/ntfs{i}"))));
    shares.push(("esp".into(), "/esp".into()));
    let mode = MountMode::ReadOnly;
    let mounts = shares.into_iter().map(|(alias, host_path)| ContainerMount { alias, host_path, mode });
    // The catalog has no form for some names, for example a name with a space.
    mounts.filter(|mount| mount.validate().is_ok()).collect()
}

/// Scans live NVMe namespaces, verified GPT/raw/file-backed `CRANVOL1` home volumes,
/// and installed `vol0:/cranos/*.img` container images cross-referenced against `LINUX.CFG`.
pub fn storage_snapshot(discovered_images: Vec<DiscoveredContainerImage>, sizes: fat32::Sizes) -> StorageSnapshot {
    let count = nvme::disk_count();
    let mut disks = Vec::with_capacity(count);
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
        }
    }

    let discovered = discover_all_homes();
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
                kind: vol.source.kind(),
                disk_idx: vol.source.disk_idx(),
                gpt_part: vol.source.gpt_part(),
                file_path: vol.source.file_path().map(String::from),
                location: vol.source.display_location(),
                short_name: vol.source.short_name(),
                size_mib: vol.size_mib,
                duplicate: vol.duplicate,
                bound_apps,
            }
        })
        .collect();

    StorageSnapshot {
        disks,
        volumes,
        discovered_images,
        esp_free_mib: sizes.esp_free.map(|b| b >> 20),
        esp_total_mib: fat32::esp_total_bytes().map(|b| b >> 20),
        captures_root: crate::vr_captures::storage_root(&sizes),
        writable_volumes: sizes.data,
        shares: share_folders(),
    }
}

/// Snapshots internal physical partitions from the storage lease table for ext4-first home
/// volume selection and NTFS constraint clarity.
pub(crate) fn home_volume_candidates() -> Vec<HomeVolumeCandidate> {
    let service_running = crate::storage_bridge::is_service_ready();
    let leases = crate::storage_bridge::LEASES.lock();
    let linux_closed = leases.closed.why().map(String::from);
    leases
        .snapshot()
        .into_iter()
        .filter(|(desc, _)| !cranos_runtime::sticks::is_stick(&desc.vol_name))
        .map(|(desc, owner)| {
            let (mounted_by_service, service_rw, legacy_cranvol) = match owner {
                PartitionOwner::StorageService { rw, mounted, .. } => (mounted, rw, false),
                PartitionOwner::LegacyCranvol => (false, false, true),
                PartitionOwner::HostReadOnly | PartitionOwner::Unmounting { .. } => {
                    (false, false, false)
                }
            };
            let windows_state = leases.windows.iter().find_map(|(name, state)| {
                if *state == WindowsDisk::Asleep
                    && matches!(desc.fs_kind, FsKind::Ntfs | FsKind::Exfat | FsKind::Vfat)
                {
                    Some(*state)
                } else if name == &desc.vol_name {
                    Some(*state)
                } else {
                    None
                }
            });
            HomeVolumeCandidate {
                vol: desc.vol_name,
                fs: desc.fs_kind,
                mib: desc.byte_len >> 20,
                is_esp: desc.is_esp,
                writable_backing: desc.writable_backing,
                service_running,
                mounted_by_service,
                service_rw,
                legacy_cranvol,
                linux_closed: linux_closed.clone(),
                windows_state,
            }
        })
        .collect()
}

/// Inserts a new container (`index = None`) or updates an existing container (`index = Some(i)`)
/// in `/esp/EFI/cranos/LINUX.CFG` and reloads the live catalog immediately.
pub fn upsert_container_entry(index: Option<usize>, entry: Entry) -> Result<(), String> {
    let catalog = live_window::catalog();
    let mut next: Vec<Entry> = catalog.to_vec();
    match index {
        Some(idx) if idx >= next.len() => return Err("container index out of range".into()),
        Some(idx) => {
            cranos_runtime::linux_app::replace_entry(&mut next, idx, entry);
            // Focus and file delivery find the running guest by its index. Only the display label and
            // the switch for the memory can change while a guest uses the row, see
            // [`live_window::keeps_memory`]. A new home also changes the other rows of the group.
            for (i, (old, new)) in catalog.iter().zip(&next).enumerate() {
                let mut old = old.clone();
                old.label.clone_from(&new.label);
                old.keep_memory = new.keep_memory;
                if old != *new && live_window::is_in_use(i) {
                    return Err(String::from(
                        "Stop the running container before changing its program or settings",
                    ));
                }
            }
        }
        None => cranos_runtime::linux_app::add_entry(&mut next, entry),
    }
    let next = live_window::save_catalog_edit(next, None)?;
    if let Some(index) = index {
        let (old, new) = (container_key(&catalog[index]), container_key(&next[index]));
        if old != new {
            update_and_save(|cfg| cfg.rename_container(&old, &new)).map_err(|e| {
                format!("The app is saved. Its place in the dock and its startup choice are not: {e}")
            })?;
        }
    }
    Ok(())
}

/// Records a package install. A new entry goes to `/esp/EFI/cranos/LINUX.CFG` and the live catalog.
pub fn register_installed_entry(entry: Entry) -> Result<InstalledEntry, String> {
    let mut next: Vec<Entry> = live_window::catalog().to_vec();
    let (image, program) = (String::from(entry.image()), String::from(entry.program()));
    let result = register_install(&mut next, entry);
    if matches!(result, InstalledEntry::Added(_)) {
        live_window::save_catalog_edit(next, None)?;
    }
    note_installed(&image, &program);
    Ok(result)
}

/// The person wants this program, so CranOS can start it before the first click.
fn note_installed(image: &str, program: &str) {
    let catalog = live_window::catalog();
    if let Some(entry) = catalog.iter().find(|entry| entry.image() == image && entry.program() == program) {
        crate::prepare::note_installed(entry);
    }
}

/// Records a package installed into an existing container, promoting an unshared container to
/// share one session and one folder home and updating saved config overrides if needed.
pub fn register_installed_in_container(
    target: &ContainerProfile,
    program: &str,
    label: &str,
) -> Result<AddedToContainer, String> {
    let catalog = live_window::catalog();
    let saved = snapshot();
    let mut next: Vec<Entry> = catalog.to_vec();
    let added = add_app_to_container(&mut next, &saved, target, program, label)?;
    if added.catalog_changed {
        for (i, (old, new)) in catalog.iter().zip(&next).enumerate() {
            if old != new && live_window::is_in_use(i) {
                return Err(String::from(
                    "Stop the running container before changing its program or settings",
                ));
            }
        }
        live_window::save_catalog_edit(next, None)?;
    }
    let mut probe_cfg = snapshot();
    if reconcile_promoted_container_config(&mut probe_cfg, &target.id, &added) {
        let old_id = target.id.clone();
        let added_for_cfg = added.clone();
        update_and_save(move |cfg| {
            let _ = reconcile_promoted_container_config(cfg, &old_id, &added_for_cfg);
            Ok(())
        })?;
        crate::app_registry::refresh();
    }
    note_installed(&target.image, program);
    Ok(added)
}

/// Removes an existing container entry from `/esp/EFI/cranos/LINUX.CFG` and reloads live.
pub fn remove_container_entry(index: usize) -> Result<(), String> {
    let mut next: Vec<Entry> = live_window::catalog().to_vec();
    if index >= next.len() {
        return Err(String::from("container index out of range"));
    }
    let app = BootApp::Container(container_key(&next.remove(index)));
    live_window::save_catalog_edit(next, Some(index))?;
    // The dock shows no icon for a program without a catalog entry, also when this fails.
    if dock().contains(&app)
        && let Err(e) = update_and_save(|cfg| cfg.dock.keep(&app, false))
    {
        kprintln!("[config] the removed app stays in the dock list: {e}");
    }
    Ok(())
}

/// The answer to `GET /config` and to each change of the settings.
pub async fn status_reply() -> Result<String, String> {
    Ok(format!("{}\n", status_json().await))
}

async fn status_json() -> String {
    // A silent disk gives no homes and no images. The desktop goes on during the looks.
    let sizes = fat32::sizes_later().await;
    let images = look_later(ext4::discover_container_images).await;
    let storage = look_later(|| storage_snapshot(images.clone(), sizes.clone())).await;
    let cfg = snapshot();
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
                "kind": v.kind,
                "gpt_part": v.gpt_part,
                "file_path": v.file_path,
                "location": v.location,
                "short_name": v.short_name,
                "size_mib": v.size_mib,
                "duplicate": v.duplicate,
                "bound_apps": v.bound_apps,
            })
        })
        .collect();

    let images_json: Vec<serde_json::Value> = storage
        .discovered_images
        .iter()
        .map(|img| {
            serde_json::json!({
                "image": img.image,
                "path": img.path,
                "size_mib": img.size_mib,
                "programs": img.programs,
                "has_home": img.has_home,
                "has_audio": img.has_audio,
                "has_vfs_ro": img.has_vfs_ro,
                "has_venus_core": img.has_venus_core,
                "has_vr_audio": img.has_vr_audio,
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
                "has_home": entry.has_persistent_home(),
                "home_id": entry.home.map(|id| id.to_hex()),
                "home_dir": entry.home_dir,
                "default_persistence": default_mode,
                "override": cfg.container_persistence(&key).map(|p| p.as_str()),
                "boot_on_start": cfg.boot_on_start(&BootApp::Container(key.clone())),
                "web": entry.web,
                "audio": entry.audio,
                "vfs_ro": entry.vfs_ro,
                "allow_grants": entry.allow_grants,
                "clipboard_policy": entry.clipboard_policy.as_str(),
                "keep_memory": entry.keep_memory,
                "share_group": entry.share_group,
                "mounts": entry.mounts.iter().map(|m| serde_json::json!({
                    "alias": m.alias,
                    "host_path": m.host_path,
                    "mode": m.mode.as_str(),
                })).collect::<Vec<_>>(),
                "render": match entry.render {
                    Some(Backend::Venus) => Some("venus"),
                    Some(Backend::DirectGpu) => Some("direct"),
                    Some(Backend::Hardware) => Some("gpu"),
                    Some(Backend::Reference) => Some("cpu"),
                    None => None,
                },
                "nvenc": entry.nvenc,
                "vrbus": entry.vrbus,
                "openvr": match entry.openvr {
                    Some(OpenVrRuntime::OpenComposite) => Some("opencomposite"),
                    Some(OpenVrRuntime::SteamVr) => Some("steamvr"),
                    None => None,
                },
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
        "audio": {
            "volume_pct": cfg.audio.volume_pct,
            "muted": cfg.audio.muted,
            "output_sink": cfg.audio.output_sink.as_str(),
            "speakers_volume_pct": cfg.audio.speakers_volume_pct,
            "speakers_muted": cfg.audio.speakers_muted,
            "headset_volume_pct": cfg.audio.headset_volume_pct,
            "headset_muted": cfg.audio.headset_muted,
            "mic_enabled": cfg.audio.mic_enabled,
            "mic_source": cfg.audio.mic_source.as_str(),
        },
        "desktop": {
            "appearance": cfg.look.appearance.as_str(),
            "accent": cfg.look.accent.as_str(),
        },
        "gpu": {
            "mode": cfg.gpu_mode.as_str(),
        },
        "dock": cfg.dock.programs().iter().filter_map(|app| app.encode().ok()).collect::<Vec<_>>(),
        "time": {
            "zone": cfg.time.zone.map(Zone::name),
            "found": crate::local_time::found_zone().map(Zone::name),
            "clock": cfg.time.clock.as_str(),
            "network": cfg.time.network,
        },
        "keyboard": {
            "chosen": crate::keyboard::ids(&cfg.keyboard_layouts),
            "layouts": crate::keyboard::ids(&crate::keyboard::layouts()),
        },
        "boot_apps": boot_apps_json,
        "container_prefs": prefs_json,
        "intents": intents_json,
        "catalog": catalog_json,
        "discovered_images": images_json,
        "disks": disks_json,
        "volumes": volumes_json,
    })
    .to_string()
}

/// Applies a validated JSON update to `/esp/CRANCFG.DAT` and syncs live VR runtime state.
pub fn apply_json_patch(body: &str) -> Result<(), String> {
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
                | "appearance"
                | "accent"
                | "dock"
                | "time_zone"
                | "clock"
                | "network_time"
                | "keyboard_layouts"
                | "gpu_mode"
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
        if let Some(v) = obj.get("appearance") {
            let name = v.as_str().ok_or("invalid appearance")?;
            cfg.look.appearance = Appearance::parse(name).ok_or("unsupported appearance")?;
        }
        if let Some(v) = obj.get("accent") {
            let name = v.as_str().ok_or("invalid accent")?;
            cfg.look.accent = Accent::parse(name).ok_or("unsupported accent")?;
        }
        if let Some(v) = obj.get("dock") {
            for app in cfg.dock.programs() {
                cfg.dock.keep(&app, false)?;
            }
            for name in v.as_array().ok_or("invalid dock")? {
                cfg.dock.keep(&BootApp::parse(name.as_str().ok_or("invalid dock")?)?, true)?;
            }
        }
        if let Some(v) = obj.get("time_zone") {
            cfg.set_zone(match v.as_str() {
                Some(name) => Some(Zone::find(name).ok_or("unsupported time_zone")?),
                None if v.is_null() => None,
                None => return Err("invalid time_zone"),
            });
        }
        if let Some(v) = obj.get("clock") {
            let name = v.as_str().ok_or("invalid clock")?;
            cfg.set_clock(ClockStyle::parse(name).ok_or("unsupported clock")?);
        }
        if let Some(v) = obj.get("network_time") {
            cfg.set_network_time(v.as_bool().ok_or("invalid network_time")?);
        }
        if let Some(v) = obj.get("keyboard_layouts") {
            cfg.set_keyboard_layouts(match v.as_str() {
                Some(list) => Layout::parse_list(list).ok_or("unsupported keyboard_layouts")?,
                None if v.is_null() => Vec::new(),
                None => return Err("invalid keyboard_layouts"),
            });
        }
        if let Some(v) = obj.get("gpu_mode") {
            let mode = match v.as_str() {
                Some(s) => GpuModePreference::parse(s).ok_or("unsupported gpu_mode")?,
                None if v.is_null() => GpuModePreference::Auto,
                None => return Err("invalid gpu_mode"),
            };
            cfg.set_gpu_mode(mode);
        }
        cfg.vr.validate()
    })?;

    Ok(())
}

/// Applies `POST /config/containers` (`{"action":"upsert"|"remove", ...}`) directly to
/// `/esp/EFI/cranos/LINUX.CFG` with live reload.
pub fn apply_container_json(body: &str) -> Result<(), String> {
    let val: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid JSON payload"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| String::from("expected JSON object"))?;
    let action = obj
        .get("action")
        .and_then(|v| v.as_str())
        .ok_or_else(|| String::from("missing 'action' ('upsert' or 'remove')"))?;

    match action {
        "remove" => {
            let idx = obj
                .get("index")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| String::from("missing numeric 'index'"))? as usize;
            remove_container_entry(idx)?;
            Ok(())
        }
        "upsert" => {
            let index = match obj.get("index") {
                None | Some(serde_json::Value::Null) => None,
                Some(v) => Some(
                    v.as_u64()
                        .ok_or_else(|| String::from("invalid 'index'"))? as usize,
                ),
            };
            let existing = index.and_then(|i| live_window::catalog().get(i).cloned());
            let image = obj
                .get("image")
                .and_then(|v| v.as_str())
                .map(String::from)
                .or_else(|| existing.as_ref().map(|e| String::from(e.image())))
                .ok_or_else(|| String::from("missing 'image'"))?;
            let program = obj
                .get("program")
                .and_then(|v| v.as_str())
                .map(String::from)
                .or_else(|| existing.as_ref().map(|e| String::from(e.program())))
                .ok_or_else(|| String::from("missing 'program'"))?;
            let label = obj
                .get("label")
                .and_then(|v| v.as_str())
                .map(String::from)
                .or_else(|| existing.as_ref().map(|e| e.label.clone()))
                .ok_or_else(|| String::from("missing 'label'"))?;
            let web = obj
                .get("web")
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| existing.as_ref().is_some_and(|e| e.web));
            let audio = obj
                .get("audio")
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| existing.as_ref().is_some_and(|e| e.audio));
            let vfs_ro = obj
                .get("vfs_ro")
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| existing.as_ref().is_some_and(|e| e.vfs_ro));
            let allow_grants = obj
                .get("allow_grants")
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| existing.as_ref().map_or(true, |e| e.allow_grants));
            let share_group = match obj.get("share_group") {
                None => existing.as_ref().and_then(|e| e.share_group.clone()),
                Some(serde_json::Value::Null) => None,
                Some(v) => {
                    let s = v.as_str().ok_or("invalid 'share_group'")?.trim();
                    if s.is_empty() || s == "none" {
                        None
                    } else {
                        Some(String::from(s))
                    }
                }
            };
            let mounts = match obj.get("mounts") {
                None => existing.as_ref().map_or_else(Vec::new, |e| e.mounts.clone()),
                Some(v) => {
                    let arr = v.as_array().ok_or("invalid 'mounts' array")?;
                    let mut parsed = Vec::with_capacity(arr.len());
                    for item in arr {
                        let mobj = item.as_object().ok_or("invalid mount object")?;
                        let alias = mobj
                            .get("alias")
                            .and_then(|x| x.as_str())
                            .ok_or("mount missing 'alias'")?;
                        let host_path = mobj
                            .get("host_path")
                            .and_then(|x| x.as_str())
                            .ok_or("mount missing 'host_path'")?;
                        let mode_s = mobj
                            .get("mode")
                            .and_then(|x| x.as_str())
                            .unwrap_or("ro");
                        let mode = MountMode::parse(mode_s).ok_or("invalid mount 'mode'")?;
                        let cm = ContainerMount {
                            alias: String::from(alias),
                            host_path: String::from(host_path),
                            mode,
                        };
                        cm.validate().map_err(String::from)?;
                        parsed.push(cm);
                    }
                    parsed
                }
            };
            let render = match obj.get("render") {
                None => existing.as_ref().and_then(|e| e.render),
                Some(serde_json::Value::Null) => None,
                Some(v) => match v.as_str().ok_or("invalid 'render'")? {
                    "" | "none" => None,
                    "venus" => Some(Backend::Venus),
                    "direct" => Some(Backend::DirectGpu),
                    "gpu" => Some(Backend::Hardware),
                    "cpu" => Some(Backend::Reference),
                    other => return Err(format!("unsupported render backend: {other}")),
                },
            };
            let nvenc = obj
                .get("nvenc")
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| existing.as_ref().is_some_and(|e| e.nvenc));
            let vrbus = obj
                .get("vrbus")
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| existing.as_ref().is_some_and(|e| e.vrbus));
            let openvr = match obj.get("openvr") {
                None => existing.as_ref().and_then(|e| e.openvr),
                Some(serde_json::Value::Null) => None,
                Some(v) => match v.as_str().ok_or("invalid 'openvr'")? {
                    "" | "none" => None,
                    "opencomposite" => Some(OpenVrRuntime::OpenComposite),
                    "steamvr" => Some(OpenVrRuntime::SteamVr),
                    other => return Err(format!("unsupported openvr runtime: {other}")),
                },
            };
            let home = match obj.get("home_id") {
                None => existing.as_ref().and_then(|e| e.home),
                Some(serde_json::Value::Null) => None,
                Some(v) => {
                    let s = v.as_str().ok_or("invalid 'home_id'")?;
                    if s.is_empty() || s == "none" {
                        None
                    } else {
                        Some(Id::parse(s).ok_or("invalid 32-hex CRANVOL1 home_id")?)
                    }
                }
            };
            let home_dir = match obj.get("home_dir") {
                None => existing.as_ref().and_then(|e| e.home_dir.clone()),
                Some(serde_json::Value::Null) => None,
                Some(v) => {
                    let s = v.as_str().ok_or("invalid 'home_dir'")?.trim();
                    if s.is_empty() || s == "none" {
                        None
                    } else {
                        Some(String::from(s))
                    }
                }
            };
            let effective_home = if home_dir.is_some() { None } else { home };
            let memory_mib = match obj.get("memory_mib") {
                None => existing.as_ref().map_or(0, |e| e.memory_mib),
                Some(v) => v.as_u64().ok_or("invalid 'memory_mib'")? as usize,
            };
            let vcpus = match obj.get("vcpus") {
                None => existing.as_ref().map_or(0, |e| e.vcpus),
                Some(v) => v.as_u64().ok_or("invalid 'vcpus'")? as usize,
            };
            let keep_memory = match obj.get("keep_memory") {
                Some(v) => v.as_bool().ok_or("invalid 'keep_memory'")?,
                None => existing.as_ref().is_none_or(|e| e.keep_memory),
            };
            let extra = existing.as_ref().and_then(|e| e.extra);
            let vr_grant = existing.as_ref().and_then(|e| e.vr_grant);
            let clipboard_policy = existing.map(|e| e.clipboard_policy).unwrap_or_default();

            let entry = Entry::new(
                image,
                program,
                label,
                web,
                audio,
                vfs_ro,
                effective_home,
                render,
                nvenc,
                vrbus,
                openvr,
                extra,
                vr_grant,
                memory_mib,
                vcpus,
            )
            .and_then(|e| e.with_policy(allow_grants, mounts, share_group))
            .map(|e| e.with_clipboard_policy(clipboard_policy).with_keep_memory(keep_memory))
            .and_then(|e| e.with_home_dir(home_dir))
            .map_err(String::from)?;
            upsert_container_entry(index, entry)?;
            Ok(())
        }
        other => Err(format!("unknown container action: {other}")),
    }
}
