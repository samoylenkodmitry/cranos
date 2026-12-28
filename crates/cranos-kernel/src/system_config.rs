//! Persistent CranOS system configuration, storage inventory, and live sync.
//!
//! Backs `/esp/CRANCFG.DAT` via `fat32::save` (CoW + `.BAK` + readback verify, in the background)
//! and bridges container persistence defaults, verified `CRANVOL1` home volumes, and CranVR
//! streaming/floor settings between the desktop UI, `/config` HTTP API, and `vr_host`.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, Ordering};

use cranos_runtime::app_config_bridge_hotpath::{
    ConfigDiskRow, ConfigImageRow, ConfigStatusView, ConfigVolumeRow, write_system_config_json,
};
use cranos_runtime::app_model::{
    AddedToContainer, AppRecord, ContainerProfile, ContainerTarget, add_app_to_container,
    joins_container, reconcile_promoted_container_config,
};
use cranos_runtime::capture_storage::WritableVolumeInfo;
use cranos_runtime::container_shaders::clean_program;
use cranos_runtime::desktop_look::{Accent, Appearance, DesktopLook};
use cranos_runtime::dock::DockItems;
use cranos_runtime::gpu_startup_policy::GpuModePreference;
use cranos_runtime::home_volume::HomeVolumeCandidate;
use cranos_runtime::hotkeys::{HotkeyBinding, KeyboardSwitch};
use cranos_runtime::idle::IdleConfig;
use cranos_runtime::intent::{IntentTarget, IntentVerb, MediaType};
use cranos_runtime::kernel_cfg_winbase_hotpath::{
    format_boot_disk_settings_err, format_home_share_alias, format_indexed_mount_name,
    format_indexed_mount_path, format_saved_app_dock_err, format_vol_home_mount_path,
    write_vol_home_dir_into,
};
use cranos_runtime::kernel_zim_config_hotpath::{
    ConfigPatchScratch, ContainerActionKind, ContainerUpsertPatch, JsonNullable,
    entry_changed_beyond_label_and_memory, parse_config_patch, parse_container_action_into,
};
use cranos_runtime::keyboard::Layout;
use cranos_runtime::linux_app::{Entry, InstalledEntry, register_install};
use cranos_runtime::storage_service::{FsKind, PartitionOwner};
use cranos_runtime::system_config::{
    BootApp, DisplayOutputPref, LaunchPersistence, MAX_BYTES, STORE_PATH, SystemConfig,
    VrRuntimePref, container_key,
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
    windows_processors: None,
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
    UpsertApp(AppRecord),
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
    /// The processors of the Windows of all Windows programs.
    SetWindowsProcessors(u8),
}

// CranOS read the settings file, or the disk has none yet.
static KNOWN: AtomicBool = AtomicBool::new(false);
// Lock-free mirror of `CONFIG.gpu_mode` for hot startup/model-load policy checks.
static GPU_MODE_PREF: AtomicU8 = AtomicU8::new(GpuModePreference::Auto.to_u8());
// Lock-free mirror of `CONFIG.vr.floor_offset_mm` for per-frame VR pose hot paths.
static VR_FLOOR_OFFSET_MM: AtomicI32 = AtomicI32::new(0);
// Lock-free mirror of `CONFIG.windows_processors()` for 250 ms polling & `/vm/uefi/status`.
static WINDOWS_PROCESSORS: AtomicU8 =
    AtomicU8::new(cranos_runtime::windows_container::DEFAULT_PROCESSORS as u8);
// Monotonic revision bumped after every `CONFIG` mutation for 60 Hz UI snapshot caching.
static CONFIG_REV: AtomicU64 = AtomicU64::new(1);

#[inline]
fn sync_hot_atomics(cfg: &SystemConfig) {
    GPU_MODE_PREF.store(cfg.gpu_mode.to_u8(), Ordering::Release);
    VR_FLOOR_OFFSET_MM.store(i32::from(cfg.vr.floor_offset_mm), Ordering::Release);
    WINDOWS_PROCESSORS.store(cfg.windows_processors() as u8, Ordering::Release);
}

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
            let vr = cfg.vr;
            let audio = cfg.audio;
            let look = cfg.look;
            sync_hot_atomics(&cfg);
            *CONFIG.lock() = cfg;
            CONFIG_REV.fetch_add(1, Ordering::Release);
            vr_host::sync_from_system_config(&vr);
            crate::audio::sync_from_system_config(audio);
            cranos_shell::theme::set_look(look);
            crate::keyboard::start();
        }
        Err(err) => {
            kprintln!(
                "[config] Ignoring invalid {} ({}); using defaults",
                STORE_PATH,
                err
            );
            let defaults = SystemConfig::default();
            sync_hot_atomics(&defaults);
            *CONFIG.lock() = defaults;
            CONFIG_REV.fetch_add(1, Ordering::Release);
        }
    }
}

pub(crate) fn revision() -> u64 {
    CONFIG_REV.load(Ordering::Acquire)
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

/// The processors that Windows gets on a computer with enough cores.
pub fn windows_processors() -> usize {
    usize::from(WINDOWS_PROCESSORS.load(Ordering::Acquire))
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

pub fn joins_container_app(app: &AppRecord, target: &ContainerTarget, added: bool) -> bool {
    joins_container(&CONFIG.lock().apps, app, target, added)
}

pub fn apply_vr_floor(raw_y: f32) -> f32 {
    if raw_y.is_finite() {
        raw_y + f32::from(VR_FLOOR_OFFSET_MM.load(Ordering::Acquire) as i16) / 1000.0
    } else {
        raw_y
    }
}

fn apply_saved_side_effects(
    vr: cranos_runtime::system_config::VrConfig,
    audio: cranos_runtime::audio::AudioConfig,
    look: DesktopLook,
) {
    vr_host::sync_from_system_config(&vr);
    crate::audio::sync_from_system_config(audio);
    cranos_shell::theme::set_look(look);
    crate::keyboard::apply();
    crate::prepare::look_again();
}

fn persist_config(next: SystemConfig) -> Result<SystemConfig, String> {
    let bytes = next.encode().map_err(String::from)?;
    fat32::save(STORE_PATH, &bytes).map_err(format_boot_disk_settings_err)?;
    sync_hot_atomics(&next);
    *CONFIG.lock() = next.clone();
    CONFIG_REV.fetch_add(1, Ordering::Release);
    Ok(next)
}

fn persist_config_in_place(next: SystemConfig) -> Result<(), String> {
    let bytes = next.encode().map_err(String::from)?;
    fat32::save(STORE_PATH, &bytes).map_err(format_boot_disk_settings_err)?;
    sync_hot_atomics(&next);
    *CONFIG.lock() = next;
    CONFIG_REV.fetch_add(1, Ordering::Release);
    Ok(())
}

fn update_and_save_in_place<F>(mutate: F) -> Result<(), String>
where
    F: FnOnce(&mut SystemConfig) -> Result<(), &'static str>,
{
    let mut next = CONFIG.lock().clone();
    mutate(&mut next).map_err(String::from)?;
    let (vr, audio, look) = (next.vr, next.audio, next.look);
    persist_config_in_place(next)?;
    apply_saved_side_effects(vr, audio, look);
    Ok(())
}

pub fn update_and_save<F>(mutate: F) -> Result<SystemConfig, String>
where
    F: FnOnce(&mut SystemConfig) -> Result<(), &'static str>,
{
    let mut next = CONFIG.lock().clone();
    mutate(&mut next).map_err(String::from)?;
    let saved = persist_config(next)?;
    apply_saved_side_effects(saved.vr, saved.audio, saved.look);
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
            ConfigChange::SetIntent {
                media,
                verb,
                target,
            } => {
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
            ConfigChange::UpsertApp(app) => {
                cfg.upsert_app(app)?;
            }
            ConfigChange::SetLook(look) => cfg.look = look,
            ConfigChange::KeepInDock { app, keep } => cfg.dock.keep(&app, keep)?,
            ConfigChange::MoveInDock { app, onto } => cfg.dock.move_to(&app, &onto),
            ConfigChange::SetZone(zone) => cfg.set_zone(zone),
            ConfigChange::SetClock(clock) => cfg.set_clock(clock),
            ConfigChange::SetNetworkTime(on) => cfg.set_network_time(on),
            ConfigChange::SetKeyboardLayouts(layouts) => cfg.set_keyboard_layouts(layouts),
            ConfigChange::SetIdle(idle) => cfg.set_idle(idle),
            ConfigChange::SetWindowsProcessors(count) => cfg.set_windows_processors(Some(count))?,
        }
        cfg.vr.validate()?;
        cfg.audio.validate()
    })
}

/// Takes a first guess as if the person had chosen it. A settings file that CranOS could not read stays
/// as it is, so the guess then counts until the end of this run.
pub fn guess(set: impl FnOnce(&mut SystemConfig)) {
    let encoded = {
        let mut cfg = CONFIG.lock();
        set(&mut cfg);
        sync_hot_atomics(&cfg);
        CONFIG_REV.fetch_add(1, Ordering::Release);
        KNOWN
            .load(Ordering::Relaxed)
            .then(|| cfg.encode().map_err(String::from))
    };
    if let Some(res) = encoded {
        let saved = res.and_then(|bytes| {
            fat32::save(STORE_PATH, &bytes).map_err(format_boot_disk_settings_err)
        });
        if let Err(error) = saved {
            kprintln!("[config] CranOS cannot keep its first guess: {error}");
        }
    }
}

/// Persists updated system audio settings triggered from the Audio panel, CranVR, or `/audio`.
pub fn save_audio_config(audio_cfg: cranos_runtime::audio::AudioConfig) -> Result<(), String> {
    audio_cfg.validate().map_err(String::from)?;
    let mut next = {
        let guard = CONFIG.lock();
        if guard.audio == audio_cfg {
            return Ok(());
        }
        guard.clone()
    };
    next.audio = audio_cfg;
    persist_config_in_place(next)
}

/// Persists updated VR stream preferences triggered from the in-headset CranVR menu or `/vr/stream`.
pub fn save_vr_stream(stream: StreamPreferences) -> Result<(), String> {
    let mut next = {
        let guard = CONFIG.lock();
        if guard.vr.stream == stream {
            return Ok(());
        }
        guard.clone()
    };
    next.vr.stream = stream;
    persist_config_in_place(next)
}

// The home folders and the volumes of this computer. A container reads them and writes nothing.
fn share_folders() -> Vec<ContainerMount> {
    let ext4_vols = ext4::volume_count();
    let ntfs_vols = crate::ntfs::volume_count();
    let mut mounts = Vec::with_capacity(ext4_vols + ntfs_vols + 5);
    let mut push_valid = |alias: String, host_path: String| {
        let mount = ContainerMount {
            alias,
            host_path,
            mode: MountMode::ReadOnly,
        };
        // The catalog has no form for some names, for example a name with a space.
        if mount.validate().is_ok() {
            mounts.push(mount);
        }
    };
    let mut homes = 0usize;
    let mut dir_path = String::with_capacity(16);
    for volume in 0..ext4_vols {
        write_vol_home_dir_into(&mut dir_path, volume);
        if let Ok(entries) = ext4::list_dir(&dir_path) {
            for entry in entries {
                if entry.is_dir
                    && !entry.name.starts_with('.')
                    && entry.name != "lost+found"
                    && homes < 4
                {
                    homes += 1;
                    push_valid(
                        format_home_share_alias(homes),
                        format_vol_home_mount_path(volume, &entry.name),
                    );
                }
            }
        }
        push_valid(
            format_indexed_mount_name("vol", volume),
            format_indexed_mount_path("vol", volume),
        );
    }
    for i in 0..ntfs_vols {
        push_valid(
            format_indexed_mount_name("ntfs", i),
            format_indexed_mount_path("ntfs", i),
        );
    }
    push_valid(String::from("esp"), String::from("/esp"));
    mounts
}

/// Scans live NVMe namespaces, verified GPT/raw/file-backed `CRANVOL1` home volumes,
/// and installed `vol0:/cranos/*.img` container images cross-referenced against `LINUX.CFG`.
pub fn storage_snapshot(
    discovered_images: Vec<DiscoveredContainerImage>,
    sizes: fat32::Sizes,
) -> StorageSnapshot {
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
    let mut volumes = Vec::with_capacity(discovered.len());
    for vol in discovered {
        let match_count = catalog.iter().filter(|e| e.home == Some(vol.id)).count();
        let bound_apps = if match_count == 0 {
            Vec::new()
        } else {
            let mut apps = Vec::with_capacity(match_count);
            for e in catalog.iter() {
                if e.home == Some(vol.id) {
                    apps.push(e.label.clone());
                }
            }
            apps
        };
        volumes.push(VolumeEntry {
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
        });
    }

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

// Snapshots internal physical partitions from the storage lease table for ext4-first home
// volume selection and NTFS constraint clarity.
pub(crate) fn home_volume_candidates() -> Vec<HomeVolumeCandidate> {
    let service_running = crate::storage_bridge::is_service_ready();
    let leases = crate::storage_bridge::LEASES.lock();
    let linux_closed = leases.closed.why();
    let snap = leases.snapshot();
    let mut out = Vec::with_capacity(snap.len());
    for (desc, owner) in snap {
        if cranos_runtime::sticks::is_stick(&desc.vol_name) {
            continue;
        }
        let (mounted_by_service, service_rw, legacy_cranvol) = match owner {
            PartitionOwner::StorageService { rw, mounted, .. } => (mounted, rw, false),
            PartitionOwner::LegacyCranvol => (false, false, true),
            PartitionOwner::HostReadOnly | PartitionOwner::Unmounting { .. } => {
                (false, false, false)
            }
        };
        let windows_state = leases.windows.iter().find_map(|(name, state)| {
            if (*state == WindowsDisk::Asleep
                && matches!(desc.fs_kind, FsKind::Ntfs | FsKind::Exfat | FsKind::Vfat))
                || name == &desc.vol_name
            {
                Some(*state)
            } else {
                None
            }
        });
        out.push(HomeVolumeCandidate {
            vol: desc.vol_name,
            fs: desc.fs_kind,
            mib: desc.byte_len >> 20,
            is_esp: desc.is_esp,
            writable_backing: desc.writable_backing,
            service_running,
            mounted_by_service,
            service_rw,
            legacy_cranvol,
            linux_closed: linux_closed.map(String::from),
            windows_state,
        });
    }
    out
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
                if live_window::is_in_use(i) && entry_changed_beyond_label_and_memory(old, new) {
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
            update_and_save_in_place(|cfg| cfg.rename_container(&old, &new))
                .map_err(|e| format_saved_app_dock_err(&e))?;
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

// The person wants this program, so CranOS can start it before the first click.
fn note_installed(image: &str, program: &str) {
    let catalog = live_window::catalog();
    if let Some(entry) = catalog
        .iter()
        .find(|entry| entry.image() == image && entry.program() == program)
    {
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
    let mut saved = snapshot();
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
    if reconcile_promoted_container_config(&mut saved, &target.id, &added) {
        update_and_save_in_place(|cfg| {
            let _ = reconcile_promoted_container_config(cfg, &target.id, &added);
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
    let entry = next.remove(index);
    let key = container_key(&entry);
    let is_last = next.iter().all(|other| container_key(other) != key);
    let left: Vec<String> = next.iter().flat_map(crate::session_end::memory_names).collect();
    let gone: Vec<String> = crate::session_end::memory_names(&entry).filter(|name| !left.contains(name)).collect();
    live_window::save_catalog_edit(next, Some(index))?;
    crate::compiled_shaders::retain(|name| {
        gone.iter().all(|gone| gone != name) && !(is_last && clean_program(name) == Some(&key))
    });
    let app = BootApp::Container(key);
    // The dock shows no icon for a program without a catalog entry, also when this fails.
    if dock().contains(&app)
        && let Err(e) = update_and_save_in_place(|cfg| cfg.dock.keep(&app, false))
    {
        kprintln!("[config] the removed app stays in the dock list: {e}");
    }
    Ok(())
}

/// The answer to `GET /config` and to each change of the settings.
pub async fn status_reply() -> Result<String, String> {
    let mut out = status_json().await;
    out.push('\n');
    Ok(out)
}

async fn status_json() -> String {
    // A silent disk gives no homes and no images. The desktop goes on during the looks.
    let sizes = fat32::sizes_later().await;
    let images = look_later(ext4::discover_container_images).await;
    let mut storage = look_later(|| storage_snapshot(Vec::new(), fat32::Sizes::default())).await;
    storage.esp_free_mib = sizes.esp_free.map(|b| b >> 20);
    storage.captures_root = crate::vr_captures::storage_root(&sizes);
    storage.writable_volumes = sizes.data;
    storage.discovered_images = images;
    let cfg = snapshot();
    let catalog = live_window::catalog();
    let dock_apps = cfg.dock.programs();
    let active_layouts = crate::keyboard::layouts();
    let found_zone = crate::local_time::found_zone();

    let est_cap = 1536
        + catalog.len() * 384
        + storage.discovered_images.len() * 192
        + storage.disks.len() * 128
        + storage.volumes.len() * 192;
    let mut out = String::with_capacity(est_cap);
    let mut scratch = String::with_capacity(96);
    write_system_config_json(
        &mut out,
        &mut scratch,
        ConfigStatusView {
            store_path: STORE_PATH,
            cfg: &cfg,
            dock_apps: &dock_apps,
            catalog: &catalog,
            found_zone,
            active_layouts: &active_layouts,
            captures_root: storage.captures_root.as_deref(),
            esp_free_mib: storage.esp_free_mib,
            esp_total_mib: storage.esp_total_mib,
            writable_volumes: &storage.writable_volumes,
            discovered_images: storage.discovered_images.iter().map(|img| ConfigImageRow {
                image: &img.image,
                path: &img.path,
                size_mib: img.size_mib,
                programs: &img.programs,
                has_home: img.has_home,
                has_audio: img.has_audio,
                has_vfs_ro: img.has_vfs_ro,
                has_venus_core: img.has_venus_core,
                has_vr_audio: img.has_vr_audio,
            }),
            disks: storage.disks.iter().map(|d| ConfigDiskRow {
                disk_idx: d.disk_idx,
                model: &d.model,
                nsid: d.nsid,
                sector_size: d.sector_size,
                size_mib: d.size_mib,
                pci_loc: d.pci_loc,
            }),
            volumes: storage.volumes.iter().map(|v| ConfigVolumeRow {
                id_hex: &v.id_hex,
                kind: v.kind,
                disk_idx: v.disk_idx,
                gpt_part: v.gpt_part,
                file_path: v.file_path.as_deref(),
                location: &v.location,
                short_name: &v.short_name,
                size_mib: v.size_mib,
                duplicate: v.duplicate,
                bound_apps: &v.bound_apps,
            }),
        },
    );
    out
}

/// Applies a validated JSON update to `/esp/CRANCFG.DAT` and syncs live VR runtime state.
pub fn apply_json_patch(body: &str) -> Result<(), String> {
    let mut scratch = ConfigPatchScratch::new();
    let patch = parse_config_patch(body, &mut scratch).map_err(|e| e.into_message())?;
    update_and_save_in_place(|cfg| patch.apply(&scratch, cfg))?;
    Ok(())
}

/// Applies `POST /config/containers` (`{"action":"upsert"|"remove", ...}`) directly to
/// `/esp/EFI/cranos/LINUX.CFG` with live reload.
pub fn apply_container_json(body: &str) -> Result<(), String> {
    let mut patch = ContainerUpsertPatch::default();
    match parse_container_action_into(body, &mut patch)? {
        ContainerActionKind::Remove { index } => {
            remove_container_entry(index)?;
            Ok(())
        }
        ContainerActionKind::Upsert => {
            let index = patch.index;
            let catalog = live_window::catalog();
            let existing = index.and_then(|i| catalog.get(i));
            let image = patch
                .image
                .or_else(|| existing.map(|e| String::from(e.image())))
                .ok_or_else(|| String::from("missing 'image'"))?;
            let program = patch
                .program
                .or_else(|| existing.map(|e| String::from(e.program())))
                .ok_or_else(|| String::from("missing 'program'"))?;
            let label = patch
                .label
                .or_else(|| existing.map(|e| e.label.clone()))
                .ok_or_else(|| String::from("missing 'label'"))?;
            let web = patch.web.unwrap_or_else(|| existing.is_some_and(|e| e.web));
            let audio = patch
                .audio
                .unwrap_or_else(|| existing.is_some_and(|e| e.audio));
            let vfs_ro = patch
                .vfs_ro
                .unwrap_or_else(|| existing.is_some_and(|e| e.vfs_ro));
            let allow_grants = patch
                .allow_grants
                .unwrap_or_else(|| existing.is_none_or(|e| e.allow_grants));
            let share_group = match patch.share_group {
                JsonNullable::Absent => existing.and_then(|e| e.share_group.clone()),
                JsonNullable::Null => None,
                JsonNullable::Value(val) => val,
            };
            let mounts = match patch.mounts {
                None => existing.map_or_else(Vec::new, |e| e.mounts.clone()),
                Some(parsed) => parsed,
            };
            let render = match patch.render {
                JsonNullable::Absent => existing.and_then(|e| e.render),
                JsonNullable::Null => None,
                JsonNullable::Value(val) => val,
            };
            let nvenc = patch
                .nvenc
                .unwrap_or_else(|| existing.is_some_and(|e| e.nvenc));
            let vrbus = patch
                .vrbus
                .unwrap_or_else(|| existing.is_some_and(|e| e.vrbus));
            let openvr = match patch.openvr {
                JsonNullable::Absent => existing.and_then(|e| e.openvr),
                JsonNullable::Null => None,
                JsonNullable::Value(val) => val,
            };
            let home = match patch.home_id {
                JsonNullable::Absent => existing.and_then(|e| e.home),
                JsonNullable::Null => None,
                JsonNullable::Value(val) => val,
            };
            let home_dir = match patch.home_dir {
                JsonNullable::Absent => existing.and_then(|e| e.home_dir.clone()),
                JsonNullable::Null => None,
                JsonNullable::Value(val) => val,
            };
            let effective_home = if home_dir.is_some() { None } else { home };
            let memory_mib = patch
                .memory_mib
                .unwrap_or_else(|| existing.map_or(0, |e| e.memory_mib));
            let vcpus = patch
                .vcpus
                .unwrap_or_else(|| existing.map_or(0, |e| e.vcpus));
            let keep_memory = patch
                .keep_memory
                .unwrap_or_else(|| existing.is_none_or(|e| e.keep_memory));
            let extra = existing.and_then(|e| e.extra);
            let vr_grant = existing.and_then(|e| e.vr_grant);
            let clipboard_policy = existing.map(|e| e.clipboard_policy).unwrap_or_default();
            drop(catalog);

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
            .map(|e| {
                e.with_clipboard_policy(clipboard_policy)
                    .with_keep_memory(keep_memory)
            })
            .and_then(|e| e.with_home_dir(home_dir))
            .map_err(String::from)?;
            upsert_container_entry(index, entry)?;
            Ok(())
        }
    }
}
