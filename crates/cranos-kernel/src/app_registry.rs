//! Unified application discovery, launch routing, and global screenshot handoff (`#3`, `#4`, `#9`, `#14`).
//!
//! Keeps **Apps** (Native, Linux/AUR, Windows) cleanly separated from **Containers**
//! (`ContainerProfile`), filters out all dev demos and `"x+y"` combo entries, auto-discovers
//! Linux container images and NTFS Windows/Steam apps, and lets each Windows app choose between
//! `Linux + Wine` and `Windows 11 VM`.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, ContainerProfile, ContainerTarget, DEFAULT_WIN11_IMAGE_PATH,
    LinuxIds, ResolvedLinuxPlacement, apply_saved_app_overrides, is_windows_vm_profile,
    resolve_linux_placement, resolve_windows_placement, resolve_wine_placement, sanitize_id,
    synthesize_linux_catalog,
};
use cranos_runtime::program_types::ProgramTypes;
use cranos_runtime::system_config::BuiltinBootApp;
use cranos_runtime::win_lifecycle::{WindowsReuseDecision, check_running_windows_reuse};

use crate::desktop::AppId;
use crate::sync::SpinMutex;
use crate::ui::UiShared;
use crate::{ext4, live_window, ntfs, system_config, tools, vr_games};

/// What the disks have for the list of programs.
#[derive(Clone, Debug)]
pub struct Found {
    /// The images that a person copied to the disk.
    images: Vec<ext4::DiscoveredContainerImage>,
    /// The other images of the catalog. The App Installer has its own folder.
    installed: Vec<ext4::DiscoveredContainerImage>,
    windows_apps: Vec<AppRecord>,
    /// Images of a managed Windows that CranOS can read.
    windows_images: Vec<String>,
    has_firmware: bool,
}

#[derive(Clone, Debug)]
struct RegistryCache {
    found: Option<Found>,
    profiles: Vec<ContainerProfile>,
    apps: Vec<AppRecord>,
    win11_vm_available: bool,
    program_types: Vec<ProgramTypes>,
}

static CACHE: SpinMutex<RegistryCache> = SpinMutex::new(RegistryCache {
    found: None,
    profiles: Vec::new(),
    apps: Vec::new(),
    win11_vm_available: false,
    program_types: Vec::new(),
});

fn native_apps() -> Vec<AppRecord> {
    let mut out: Vec<AppRecord> = [
        BuiltinBootApp::Chat,
        BuiltinBootApp::Files,
        BuiltinBootApp::Web,
        BuiltinBootApp::Models,
        BuiltinBootApp::CranVr,
        BuiltinBootApp::Kiwix,
        BuiltinBootApp::Triage,
        BuiltinBootApp::Terminal,
        BuiltinBootApp::Editor,
        BuiltinBootApp::ComposeApp,
    ]
    .into_iter()
    .map(|app| AppRecord {
        id: format!("native_{}", app.id()),
        label: String::from(app.name()),
        source: AppSource::Native,
        command: String::from(app.id()),
        backend: AppBackend::Native,
        container_target: ContainerTarget::Dedicated,
        steam_app_id: None,
        library_root: None,
    })
    .collect();
    for app in crate::embedded_apps::registered() {
        let id = format!("native_{}", app.id);
        if !out.iter().any(|existing| existing.id == id) {
            out.push(AppRecord {
                id,
                label: String::from(app.label),
                source: AppSource::Native,
                command: String::from(app.id),
                backend: AppBackend::Native,
                container_target: ContainerTarget::Dedicated,
                steam_app_id: None,
                library_root: None,
            });
        }
    }
    out
}

fn friendly_program_label(program: &str) -> String {
    match program {
        "chrome" => String::from("Google Chrome"),
        "keepassxc" => String::from("KeePassXC"),
        "firefox" => String::from("Firefox"),
        "ranger" => String::from("Ranger"),
        "steam" => String::from("Steam"),
        "cranshot" => String::from("Cranshot"),
        "vlc" => String::from("VLC"),
        "gimp" => String::from("GIMP"),
        "alacritty" => String::from("Alacritty"),
        other => {
            let mut chars = other.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => String::from("App"),
            }
        }
    }
}

fn has_ovmf_firmware() -> bool {
    crate::svm_uefi::resolve_default_firmware_path().is_some()
}

fn normalize_windows_image_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains(":/") {
        String::from(trimmed)
    } else {
        format!("vol0:/cranos/{trimmed}")
    }
}

fn is_readable(image: &str) -> bool {
    ext4::OpenFile::open(image).is_ok()
}

fn has_any_managed_windows_image(profiles: &[ContainerProfile], readable: &mut dyn FnMut(&str) -> bool) -> bool {
    for prof in profiles {
        if is_windows_vm_profile(prof) {
            let path = normalize_windows_image_path(&prof.image);
            if readable(&path) {
                return true;
            }
        }
    }
    readable(DEFAULT_WIN11_IMAGE_PATH)
}

fn pick_fresh_shared_windows_profile_id(profiles: &[ContainerProfile]) -> String {
    if !profiles.iter().any(|p| p.id == "win11_shared") {
        return String::from("win11_shared");
    }
    if !profiles.iter().any(|p| p.id == "win11_managed") {
        return String::from("win11_managed");
    }
    for n in 1..=64u32 {
        let cand = format!("win11_managed_{n}");
        if !profiles.iter().any(|p| p.id == cand) {
            return cand;
        }
    }
    String::from("win11_managed_default")
}

/// Resolves a compatible **shared** managed Windows 11 profile for default guest apps:
/// 1. First existing saved `shared && is_windows_vm_profile` whose image is readable.
/// 2. Otherwise the default `vol0:/cranos/win11.img` under a fresh, non-colliding shared profile ID
///    (never reusing a stale or non-Windows `"win11_shared"` entry).
/// Never probes physical host NVMe disks and never binds shared default apps to a dedicated image.
fn managed_shared_windows_profile_source(
    profiles: &[ContainerProfile],
    readable: &mut dyn FnMut(&str) -> bool,
) -> Option<(String, String, bool)> {
    for prof in profiles {
        if prof.shared && is_windows_vm_profile(prof) {
            let path = normalize_windows_image_path(&prof.image);
            if readable(&path) {
                return Some((prof.id.clone(), path, false));
            }
        }
    }
    if readable(DEFAULT_WIN11_IMAGE_PATH) {
        let fresh_id = pick_fresh_shared_windows_profile_id(profiles);
        return Some((fresh_id, String::from(DEFAULT_WIN11_IMAGE_PATH), true));
    }
    None
}

fn detect_win11_vm_available() -> bool {
    let cfg = system_config::snapshot();
    has_ovmf_firmware() && has_any_managed_windows_image(&cfg.profiles, &mut is_readable)
}

fn is_ignored_windows_exe(lower: &str) -> bool {
    !lower.ends_with(".exe")
        || lower.contains("unins")
        || lower.contains("uninstall")
        || lower.contains("crash")
        || lower.contains("redist")
        || lower.contains("vcredist")
        || lower.contains("dxsetup")
        || lower.contains("setup")
        || lower.contains("helper")
        || lower.contains("updater")
        || lower.contains("elevate")
        || lower.contains("unitycrashhandler")
        || lower.contains("-agent")
        || lower.contains("_agent")
        || lower.contains("-proxy")
        || lower.contains("_proxy")
        || lower.contains("maintenanceservice")
        || lower.contains("appbroker")
        || lower.contains("sso_handler")
        || lower.ends_with("cmd.exe")
        || lower.ends_with("svc.exe")
        || lower.starts_with("vc_")
}

fn score_windows_exe(exe_lower: &str, dir_lower: &str) -> i32 {
    let stem = exe_lower.strip_suffix(".exe").unwrap_or(exe_lower);
    let compact_dir: String = dir_lower.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let compact_stem: String = stem.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let last_word = dir_lower.split_whitespace().last().unwrap_or(dir_lower);
    if stem == dir_lower || compact_stem == compact_dir {
        100
    } else if stem == last_word {
        90
    } else if compact_stem.starts_with(&compact_dir) || compact_dir.ends_with(&compact_stem) {
        70
    } else if stem.contains("launcher") || stem.contains("gui") {
        40
    } else if stem.contains("daemon") || stem.contains("service") || stem.ends_with('d') {
        10
    } else {
        30
    }
}

fn discover_windows_apps() -> Vec<AppRecord> {
    let mut apps = Vec::new();
    let mut seen_steam_ids: Vec<String> = Vec::new();
    let mut seen_exes: Vec<String> = Vec::new();

    // 1. Scan all Windows Steam libraries across mounted NTFS volumes (VR + flat games).
    let mut lib_roots: Vec<String> = Vec::new();
    for entry in live_window::catalog().iter() {
        for m in &entry.mounts {
            let p = m.host_path.trim_end_matches('/');
            if p.starts_with("/ntfs") && !lib_roots.iter().any(|r| r == p) {
                lib_roots.push(String::from(p));
            }
        }
    }
    let vol_count = ntfs::volume_count().min(4);
    for vol in 0..vol_count {
        for suffix in [
            "steamwin",
            "SteamLibrary",
            "Steam",
            "Program Files (x86)/Steam",
            "Games/SteamLibrary",
        ] {
            let cand = format!("/ntfs{vol}/{suffix}");
            if !lib_roots.iter().any(|r| r == &cand) {
                lib_roots.push(cand);
            }
        }
    }

    for root in &lib_roots {
        let steamapps = format!("{root}/steamapps");
        let Ok(files) = ntfs::list_dir(&steamapps) else {
            continue;
        };
        for ent in files {
            if ent.is_dir {
                continue;
            }
            let Some(app_id) = ent
                .name
                .strip_prefix("appmanifest_")
                .and_then(|s| s.strip_suffix(".acf"))
            else {
                continue;
            };
            if app_id == "250820" || app_id == "228980" || seen_steam_ids.iter().any(|s| s == app_id)
            {
                continue;
            }
            let Ok((bytes, _)) = ntfs::read_file_all(&format!("{steamapps}/{}", ent.name), 64 * 1024)
            else {
                continue;
            };
            let text = String::from_utf8_lossy(&bytes);
            let Some(name) = vr_games::parse_vdf_value(&text, "name") else {
                continue;
            };
            let Some(install_dir) = vr_games::parse_vdf_value(&text, "installdir") else {
                continue;
            };
            let game_dir = format!("{root}/steamapps/common/{install_dir}");
            let Ok(gfiles) = ntfs::list_dir(&game_dir) else {
                continue;
            };
            let mut best_exe: Option<String> = None;
            for gf in &gfiles {
                if gf.is_dir {
                    continue;
                }
                let low = gf.name.to_ascii_lowercase();
                if is_ignored_windows_exe(&low) {
                    continue;
                }
                if best_exe.is_none() || low.starts_with(&install_dir.to_ascii_lowercase()) {
                    best_exe = Some(gf.name.clone());
                }
            }
            let exe_path = match best_exe {
                Some(exe) => format!("{game_dir}/{exe}"),
                None => game_dir,
            };
            seen_steam_ids.push(String::from(app_id));
            seen_exes.push(exe_path.clone());
            apps.push(AppRecord {
                id: sanitize_id(&format!("win_steam_{app_id}")),
                label: name,
                source: AppSource::Windows,
                command: exe_path,
                backend: AppBackend::LinuxWine,
                container_target: ContainerTarget::AnyShared,
                steam_app_id: Some(String::from(app_id)),
                library_root: Some(root.clone()),
            });
            if apps.len() >= 48 {
                break;
            }
        }
    }

    // 2. Scan top-level Windows desktop applications in Program Files (1 level deep).
    for vol in 0..vol_count {
        for pf in ["Program Files", "Program Files (x86)"] {
            let base = format!("/ntfs{vol}/{pf}");
            let Ok(dirs) = ntfs::list_dir(&base) else {
                continue;
            };
            for dir in dirs.into_iter().filter(|d| d.is_dir).take(32) {
                let low_dir = dir.name.to_ascii_lowercase();
                if matches!(
                    low_dir.as_str(),
                    "common files"
                        | "windowsapps"
                        | "windows defender"
                        | "windows nt"
                        | "windows mail"
                        | "windows multimedia platform"
                        | "windows photo viewer"
                        | "windows portable devices"
                        | "windows security"
                        | "internet explorer"
                        | "reference assemblies"
                        | "msbuild"
                        | "steam"
                ) {
                    continue;
                }
                let app_dir = format!("{base}/{}", dir.name);
                let Ok(items) = ntfs::list_dir(&app_dir) else {
                    continue;
                };
                let mut picked: Option<(i32, String)> = None;
                for it in &items {
                    if it.is_dir {
                        continue;
                    }
                    let low = it.name.to_ascii_lowercase();
                    if is_ignored_windows_exe(&low) {
                        continue;
                    }
                    let sc = score_windows_exe(&low, &low_dir);
                    if picked.as_ref().is_none_or(|(best, _)| sc > *best) {
                        picked = Some((sc, it.name.clone()));
                    }
                }
                if let Some((_, exe)) = picked {
                    let full = format!("{app_dir}/{exe}");
                    if seen_exes.iter().any(|p| p == &full) {
                        continue;
                    }
                    seen_exes.push(full.clone());
                    apps.push(AppRecord {
                        id: sanitize_id(&format!("win_app_{}", dir.name)),
                        label: dir.name,
                        source: AppSource::Windows,
                        command: full,
                        backend: AppBackend::LinuxWine,
                        container_target: ContainerTarget::AnyShared,
                        steam_app_id: None,
                        library_root: Some(app_dir),
                    });
                    if apps.len() >= 64 {
                        return apps;
                    }
                }
            }
        }
    }

    apps
}

fn is_legacy_unconfigured_image(image: &str) -> bool {
    matches!(image, "desktop" | "vrprobe" | "vrquest" | "vrsteam")
        || image.starts_with("vrbs")
        || image.starts_with("vrgame")
        || image.starts_with("backup")
}

fn is_internal_container_program(prog: &str) -> bool {
    matches!(
        prog,
        "venuscheck" | "nvencprobe" | "shared" | "calc" | "wine" | "beatsaber" | "pkgbuilder"
    ) || crate::embedded_apps::registered()
        .iter()
        .any(|app| app.id.eq_ignore_ascii_case(prog))
}

impl Found {
    pub fn all_images(&self) -> Vec<ext4::DiscoveredContainerImage> {
        self.images.iter().chain(&self.installed).cloned().collect()
    }
}

/// The images of the catalog that are not in the folder `images`.
fn installed_images(images: &[ext4::DiscoveredContainerImage]) -> Vec<String> {
    let mut names: Vec<String> = live_window::catalog().iter().map(|entry| String::from(entry.image())).collect();
    names.sort();
    names.dedup();
    names.retain(|name| images.iter().all(|img| img.image != *name));
    names
}

/// Reads the disks for the list of programs. It changes nothing, so it can run as a background look.
pub fn find() -> Found {
    let images = ext4::discover_container_images();
    let installed = installed_images(&images)
        .into_iter()
        .filter_map(|name| ext4::inspect_installed_image(&name).ok()?)
        .collect();
    let mut found = Found {
        images,
        installed,
        windows_apps: discover_windows_apps(),
        windows_images: Vec::new(),
        has_firmware: has_ovmf_firmware(),
    };
    let mut windows_images = Vec::new();
    list(&found, &mut |image| {
        let readable = is_readable(image);
        if readable {
            windows_images.push(String::from(image));
        }
        readable
    });
    found.windows_images = windows_images;
    found
}

/// Shows a new look at the disks. Returns the number of programs.
pub fn show(found: Found) -> usize {
    let list = list(&found, &mut |image| found.windows_images.iter().any(|known| known == image));
    let programs = list.apps.len();
    *CACHE.lock() = RegistryCache { found: Some(found), ..list };
    programs
}

/// Takes the changes of the settings and of the catalog over. The programs in the images and on the
/// Windows disks come from the last look at the disks. A new look starts and shows its result later.
pub fn refresh() {
    let known = CACHE.lock().found.clone();
    show(known.unwrap_or_else(find));
    crate::disk_look::start();
}

/// Merges the programs of CranOS, of the catalog, of the images and of Windows with the saved choices
/// of the person.
fn list(found: &Found, readable: &mut dyn FnMut(&str) -> bool) -> RegistryCache {
    let catalog = live_window::catalog();
    let cfg = system_config::snapshot();
    let mut ids = LinuxIds::new(&cfg);
    let (mut profiles, mut apps) = synthesize_linux_catalog(&catalog, &mut ids);

    // Prepend built-in native apps.
    let mut merged_apps = native_apps();
    for a in apps.drain(..) {
        if !merged_apps.iter().any(|e| e.id == a.id) {
            merged_apps.push(a);
        }
    }

    // Auto-discover real programs inside configured or user-installed (`pkg_*`) `vol0:/cranos/*.img`
    // images while skipping unconfigured historical/test images and already-configured duplicates.
    let mut program_types = Vec::new();
    for img in &found.images {
        program_types.extend(img.program_types.iter().cloned());
        let already_configured = profiles.iter().any(|p| p.image == img.image);
        if !already_configured && is_legacy_unconfigured_image(&img.image) {
            continue;
        }
        let default_prof_id = sanitize_id(&format!("{}_shared", img.image));
        if !already_configured {
            let mut prof = ContainerProfile::new_default(
                default_prof_id.clone(),
                format!("{} Container", friendly_program_label(&img.image)),
                img.image.clone(),
            );
            prof.audio = img.has_audio;
            prof.vfs_ro = img.has_vfs_ro;
            prof.render = if img.has_venus_core {
                Some(cranos_runtime::render::Backend::Venus)
            } else {
                None
            };
            profiles.push(prof);
        }
        let assigned_prof = profiles
            .iter()
            .find(|p| p.image == img.image)
            .map(|p| p.id.clone())
            .unwrap_or(default_prof_id);
        for prog in &img.programs {
            if is_internal_container_program(prog) {
                continue;
            }
            let id = ids.app_id(&img.image, prog);
            let same_cmd_configured = merged_apps
                .iter()
                .any(|a| a.source == AppSource::Linux && a.command == *prog);
            if !same_cmd_configured && !merged_apps.iter().any(|a| a.id == id) {
                merged_apps.push(AppRecord {
                    id,
                    label: friendly_program_label(prog),
                    source: AppSource::Linux,
                    command: prog.clone(),
                    backend: if prog == "steam" || prog.contains("wine") {
                        AppBackend::LinuxWine
                    } else {
                        AppBackend::LinuxContainer
                    },
                    container_target: ContainerTarget::Assigned(assigned_prof.clone()),
                    steam_app_id: None,
                    library_root: None,
                });
            }
        }
    }

    // Overlay user-saved container profiles from `CRANCFG.DAT` before checking managed Windows
    // disk images so custom managed `.img` profiles are discovered truthfully.
    for prof in cfg.profiles {
        if let Some(existing) = profiles.iter_mut().find(|p| p.id == prof.id) {
            *existing = prof;
        } else {
            profiles.push(prof);
        }
    }

    // Register explicit shared managed Windows 11 profile + built-in guest programs ONLY when a
    // compatible shared managed Windows image exists on storage (never physical host disks, and
    // never binding both default guest programs onto a dedicated profile or stale profile ID).
    if let Some((prof_id, img_path, needs_insert)) = managed_shared_windows_profile_source(&profiles, readable) {
        if needs_insert {
            let mut prof = ContainerProfile::new_default(
                prof_id.clone(),
                String::from("Windows 11"),
                img_path,
            );
            prof.shared = true;
            prof.render = None;
            profiles.push(prof);
        }
        for (id, label, command) in [
            ("win11_notepad", "Notepad", "notepad.exe"),
            ("win11_charmap", "Character Map", "charmap.exe"),
        ] {
            if !merged_apps.iter().any(|a| a.id == id) {
                merged_apps.push(AppRecord {
                    id: String::from(id),
                    label: String::from(label),
                    source: AppSource::Windows,
                    command: String::from(command),
                    backend: AppBackend::Windows11Vm,
                    container_target: ContainerTarget::Assigned(prof_id.clone()),
                    steam_app_id: None,
                    library_root: None,
                });
            }
        }
    }

    // Auto-discover Windows Steam games and desktop apps from mounted NTFS volumes (strictly
    // `LinuxWine`; host NTFS paths are never routed into managed Windows 11 VM images).
    for wa in &found.windows_apps {
        if !merged_apps.iter().any(|a| a.id == wa.id) {
            merged_apps.push(wa.clone());
        }
    }

    apply_saved_app_overrides(&mut merged_apps, cfg.apps);

    let win11_vm_available = found.has_firmware && has_any_managed_windows_image(&profiles, readable);
    program_types.extend(found.installed.iter().flat_map(|img| img.program_types.iter().cloned()));
    RegistryCache { found: None, profiles, apps: merged_apps, win11_vm_available, program_types }
}

/// The desktop looks at the disks after its start. A use before the end of this look reads the disks at
/// once. A reader beside the desktop has no answers for this scan and gets an empty list.
fn look_first() {
    if CACHE.lock().found.is_none() && !crate::read_later::is_reading() {
        show(find());
    }
}

pub fn snapshot() -> (Vec<ContainerProfile>, Vec<AppRecord>, bool) {
    look_first();
    let c = CACHE.lock();
    (c.profiles.clone(), c.apps.clone(), c.win11_vm_available)
}

/// Tells whether the last look found a program that does not belong to CranOS.
pub fn has_installed_programs() -> bool {
    CACHE.lock().apps.iter().any(|app| app.backend != AppBackend::Native)
}

/// Returns what the packages say about the files of the installed programs. The last look at the
/// images found it.
pub fn program_types() -> Vec<ProgramTypes> {
    look_first();
    CACHE.lock().program_types.clone()
}

/// Returns the host-authored display label for `profile_id` from the cached container catalog, if
/// present (without triggering a disk rescan).
pub fn container_label(profile_id: &str) -> Option<String> {
    let c = CACHE.lock();
    c.profiles
        .iter()
        .find(|p| p.id == profile_id)
        .map(|p| p.label.clone())
        .filter(|lbl| !lbl.trim().is_empty())
}

/// Returns `true` when `entry` must run in one guest with the other applications of its container.
pub fn shares_home(entry: &cranos_runtime::linux_app::Entry) -> bool {
    let (profiles, apps, _) = snapshot();
    cranos_runtime::app_model::shares_home(entry, &profiles, &apps)
}

/// Lists sorted real app program names installed inside container image `image` (excluding demos/combos),
/// used by the in-container app icon bar (`#14`) so users can relaunch closed apps or launch sibling apps.
pub async fn programs_for_image(image: &str) -> Vec<(String, String)> {
    let installed = crate::read_later::read_later(|| ext4::inspect_installed_image(image)).await;
    let (profiles, apps, _) = snapshot();
    let mut progs: Vec<String> = Vec::new();
    for app in &apps {
        if app.source != AppSource::Linux || is_internal_container_program(&app.command) {
            continue;
        }
        let matches_img = match &app.container_target {
            ContainerTarget::Assigned(pid) => profiles
                .iter()
                .find(|p| p.id == *pid)
                .is_some_and(|p| p.image == image),
            _ => false,
        };
        if matches_img && !progs.iter().any(|p| p == &app.command) {
            progs.push(app.command.clone());
        }
    }
    if let Ok(Some(img)) = installed {
        for prog in img.programs {
            if !is_internal_container_program(&prog) && !progs.iter().any(|p| p == &prog) {
                progs.push(prog);
            }
        }
    }
    progs.sort();
    progs
        .into_iter()
        .map(|prog| {
            let label = apps
                .iter()
                .find(|a| a.source == AppSource::Linux && a.command == prog)
                .map(|a| a.label.clone())
                .unwrap_or_else(|| friendly_program_label(&prog));
            (prog, label)
        })
        .collect()
}

fn launch_error(label: &str, stage: &str, raw: &str) -> String {
    crate::kprintln!("[apps] '{label}' {stage}: {raw}");
    cranos_runtime::user_message::app_launch_failure(label, raw)
}

fn focus_running_binding(
    binding: cranos_runtime::surface::Binding,
    catalog_index: Option<usize>,
    shared: &Rc<RefCell<UiShared>>,
) {
    if let Some(window) = live_window::window_of_binding(binding, catalog_index) {
        let mut s = shared.borrow_mut();
        s.actions.push(crate::ui::UiAction::FocusV2Window(window));
        s.notify();
    } else {
        let _ = live_window::focus_live_surface(binding);
        let mut s = shared.borrow_mut();
        s.desktop.open_or_focus(AppId::Guest);
        s.notify();
    }
}

/// Launches any registered/discovered app (Native, LinuxContainer, LinuxWine, or Windows11Vm).
pub fn launch_app(
    app_id: &str,
    open_file: Option<(String, Vec<u8>)>,
    shared: &Rc<RefCell<UiShared>>,
) -> Result<String, String> {
    let (profiles, apps, _) = snapshot();
    let Some(app) = apps.into_iter().find(|a| a.id == app_id) else {
        crate::kprintln!("[apps] unknown application id '{app_id}'");
        return Err(cranos_runtime::user_message::app_launch_failure(
            "The program",
            "unknown application",
        ));
    };
    match app.backend {
        AppBackend::Native => {
            if let Some(msg) = crate::embedded_apps::launch(&app.command) {
                shared.borrow_mut().notify();
                return Ok(msg);
            }
            let builtin = BuiltinBootApp::parse(&app.command).ok_or_else(|| {
                crate::kprintln!("[apps] '{}' unknown native command '{}'", app.label, app.command);
                cranos_runtime::user_message::app_launch_failure(&app.label, "unknown native app")
            })?;
            let mut s = shared.borrow_mut();
            match AppId::from_builtin_boot_app(builtin) {
                Some(id) => {
                    s.desktop.open_or_focus(id);
                }
                None => s.actions.push(crate::ui::UiAction::OpenAppInstaller),
            }
            s.notify();
            Ok(format!("Opened {}", app.label))
        }
        AppBackend::Windows11Vm => {
            let placement = resolve_windows_placement(&app, &profiles)?;
            let requested_backing = crate::svm_uefi::resolve_managed_image_backing(
                &placement.profile_id,
                &placement.image_path,
                &placement.overlay_id,
                placement.shared,
                true,
            )
            .map_err(|e| launch_error(&app.label, "backing failed", &e))?;
            let active_backing = crate::svm_uefi::active_backing_mode();
            match check_running_windows_reuse(active_backing.as_ref(), &requested_backing) {
                Ok(WindowsReuseDecision::ReuseActive) => {
                    crate::win_agent_host::enqueue_app_launch(
                        app.label.clone(),
                        placement.exe_path,
                        Vec::new(),
                        String::new(),
                        false,
                    )
                    .map_err(|e| launch_error(&app.label, "enqueue failed", &e))?;
                    let mut s = shared.borrow_mut();
                    s.desktop.open_or_focus(AppId::Guest);
                    s.notify();
                    return Ok(format!("Launching {} in active Windows 11 environment", app.label));
                }
                Err(reason) => return Err(String::from(reason)),
                Ok(WindowsReuseDecision::ColdStart) => {}
            }
            if !detect_win11_vm_available() {
                return Err(launch_error(
                    &app.label,
                    "blocked",
                    "OVMF.fd not found in /cranos/OVMF.fd",
                ));
            }
            let container_label = if placement.shared {
                profiles
                    .iter()
                    .find(|p| p.id == placement.profile_id)
                    .map(|p| p.label.clone())
                    .filter(|lbl| !lbl.trim().is_empty())
                    .unwrap_or_else(|| String::from("Shared Windows"))
            } else {
                format!(
                    "Dedicated {}",
                    cranos_runtime::win_lifecycle::sanitize_host_label(&app.label, 14, "Windows")
                )
            };
            crate::svm_uefi::spawn_background(crate::svm_uefi::UefiVmLaunchConfig {
                firmware_path: None,
                disk_spec: Some(placement.image_path),
                mem_mib: 4096,
                max_ms: 0,
                open_window: true,
                title: Some(format!("Windows 11 — {}", app.label)),
                agent_mode: true,
                backing_override: Some(requested_backing),
                container_label: Some(container_label),
            })
            .map_err(|e| launch_error(&app.label, "VM start failed", &e))?;
            crate::win_agent_host::enqueue_app_launch(
                app.label.clone(),
                placement.exe_path,
                Vec::new(),
                String::new(),
                true,
            )
            .map_err(|e| launch_error(&app.label, "enqueue failed", &e))?;
            let mut s = shared.borrow_mut();
            s.desktop.open_or_focus(AppId::Guest);
            s.notify();
            Ok(format!("Starting Windows 11 VM for {}", app.label))
        }
        AppBackend::LinuxWine => {
            // If this is a discovered Steam VR game, prefer direct OpenXR launch.
            if let Some(ref sid) = app.steam_app_id
                && vr_games::list().iter().any(|g| g.app_id == *sid)
            {
                return vr_games::launch_vr_game(sid, false);
            }
            let catalog = live_window::catalog();
            let discovered: Vec<(String, Vec<String>)> = ext4::discover_container_images()
                .into_iter()
                .map(|img| (img.image, img.programs))
                .collect();
            let placement = resolve_wine_placement(&app, &profiles, &catalog, &discovered)?;
            let payload = if app.steam_app_id.is_some() {
                open_file.or_else(|| {
                    app.steam_app_id.as_ref().map(|sid| {
                        let body = format!(
                            "CRANVR_LAUNCH_APPID={sid}\nCRANVR_LAUNCH_NAME={}\n",
                            app.label.replace('\n', " ")
                        );
                        (String::from("open/cranvr_launch.env"), body.into_bytes())
                    })
                })
            } else {
                open_file
            };
            match placement {
                ResolvedLinuxPlacement::CatalogEntry {
                    catalog_index,
                    profile_id,
                    ..
                } => {
                    let temp = system_config::default_temporary(&catalog[catalog_index]);
                    let res = tools::start_guest_with_file_for_profile(
                        Some(catalog_index),
                        temp,
                        payload,
                        Some(profile_id),
                    );
                    if res.starts_with("error:") {
                        return Err(launch_error(&app.label, "launch failed", &res));
                    }
                    Ok(format!("Launching {} via Linux + Wine", app.label))
                }
                ResolvedLinuxPlacement::Synthesized {
                    entry,
                    profile_id,
                    profile_label,
                    temporary,
                } => {
                    let res = tools::start_custom_guest_entry_for_profile(
                        entry,
                        temporary,
                        payload,
                        Some(profile_id),
                    );
                    if res.starts_with("error:") {
                        return Err(launch_error(&app.label, "launch failed", &res));
                    }
                    Ok(format!("Launching {} in {} (Linux + Wine)", app.label, profile_label))
                }
            }
        }
        AppBackend::LinuxContainer => {
            let catalog = live_window::catalog();
            let discovered: Vec<(String, Vec<String>)> = ext4::discover_container_images()
                .into_iter()
                .map(|img| (img.image, img.programs))
                .collect();
            let placement = resolve_linux_placement(&app, &profiles, &catalog, &discovered)?;
            match placement {
                ResolvedLinuxPlacement::CatalogEntry {
                    catalog_index,
                    profile_id,
                    ..
                } => {
                    let temp = system_config::default_temporary(&catalog[catalog_index]);
                    if open_file.is_none()
                        && live_window::open_after_quit(catalog_index, temp, Some(&profile_id))
                    {
                        return Ok(format!("Launching {}", app.label));
                    }
                    if let cranos_runtime::app_model::FocusRunningSession::MatchingMode { saved } =
                        cranos_runtime::app_model::focus_rule_for_launch(
                            cranos_runtime::app_model::LaunchTrigger::AppOpen {
                                has_open_file: open_file.is_some(),
                            },
                            temp,
                        )
                    {
                        let binding = live_window::running_binding_for_app_and_profile(
                            catalog_index,
                            &profile_id,
                            saved,
                        )
                        .or_else(|| {
                            saved
                                .then(|| crate::zygote_bridge::find_home_host(&catalog[catalog_index]))
                                .flatten()
                                .filter(|&(_, running)| running)
                                .map(|(host, _)| host)
                        });
                        if let Some(binding) = binding {
                            focus_running_binding(binding, Some(catalog_index), shared);
                            return Ok(format!("Focused {}", app.label));
                        }
                    }
                    let res = tools::start_guest_with_file_for_profile(
                        Some(catalog_index),
                        temp,
                        open_file,
                        Some(profile_id),
                    );
                    if res.starts_with("error:") {
                        return Err(launch_error(&app.label, "launch failed", &res));
                    }
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.open_or_focus(AppId::Guest);
                        s.notify();
                    }
                    Ok(format!("Launching {}", app.label))
                }
                ResolvedLinuxPlacement::Synthesized {
                    entry,
                    profile_id,
                    profile_label,
                    temporary,
                } => {
                    if let cranos_runtime::app_model::FocusRunningSession::MatchingMode { saved } =
                        cranos_runtime::app_model::focus_rule_for_launch(
                            cranos_runtime::app_model::LaunchTrigger::AppOpen {
                                has_open_file: open_file.is_some(),
                            },
                            temporary,
                        )
                        && let Some(binding) = live_window::running_binding_for_profile(
                            &profile_id,
                            entry.program(),
                            saved,
                        )
                    {
                        focus_running_binding(binding, None, shared);
                        return Ok(format!("Focused {}", app.label));
                    }
                    let res = tools::start_custom_guest_entry_for_profile(
                        entry,
                        temporary,
                        open_file,
                        Some(profile_id),
                    );
                    if res.starts_with("error:") {
                        return Err(launch_error(&app.label, "launch failed", &res));
                    }
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.open_or_focus(AppId::Guest);
                        s.notify();
                    }
                    Ok(format!("Launching {} in {}", app.label, profile_label))
                }
            }
        }
    }
}

/// Triggers an embedded interactive screenshot app if registered, otherwise captures
/// the desktop framebuffer directly to persistent storage and copies PNG to clipboard.
pub fn trigger_screenshot(shared: &Rc<RefCell<UiShared>>) {
    if crate::embedded_apps::trigger_screenshot() {
        shared.borrow_mut().notify();
        return;
    }
    if let Err(err) = crate::cranpose_services_host::capture_desktop_png_now() {
        let mut s = shared.borrow_mut();
        s.desktop.show_toast(format!("Screenshot failed: {err}"), crate::cpu::now_nanos());
        s.notify();
    }
}
