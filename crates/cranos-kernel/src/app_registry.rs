//! Unified application discovery, launch routing, and global screenshot handoff (`#3`, `#4`, `#9`, `#14`).
//!
//! Keeps **Apps** (Native, Linux/AUR, Windows) cleanly separated from **Containers**
//! (`ContainerProfile`), filters out all dev demos and `"x+y"` combo entries, auto-discovers
//! Linux container images and NTFS Windows/Steam apps, and lets each Windows app choose between
//! `Linux + Wine` and `Windows 11 VM`.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::app_config_bridge_hotpath::is_ignored_program_files_dir;
use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, ContainerProfile, ContainerTarget, DEFAULT_WIN11_IMAGE_PATH,
    LinuxIds, ResolvedLinuxPlacement, apply_saved_app_overrides, install_target,
    is_windows_vm_profile, matches_linux_install, resolve_linux_placement,
    resolve_windows_placement, resolve_wine_placement, sanitize_id, synthesize_linux_catalog,
};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    extract_steam_acf_fields_into, native_builtin_app_id,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    parse_steam_manifest_app_id, pick_best_program_files_exe, pick_best_steam_exe,
    probe_windows_vm_images, push_unique_str, write_dedicated_windows_label_into,
    write_discovered_container_label_into,
};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::{CopyInlineList, str_equals_joined2};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::{
    StackOrSpillList, normalize_win_image_path_into, resolve_sorted_image_program_labels,
    trim_string_in_place,
};
use cranos_runtime::program_types::ProgramTypes;
use cranos_runtime::system_config::BuiltinBootApp;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_friendly_program_label_into, write_joined2_into, write_launching_in_profile_into,
    write_minimal_steam_launch_env_into, write_ntfs_subpath_into, write_prefixed_str_into,
    write_prefixed_u64_into, write_steam_game_dir_into, write_suffixed_str_into,
    write_wrapped_str_into,
};
use cranos_runtime::win_lifecycle::{WindowsReuseDecision, check_running_windows_reuse};

use crate::desktop::AppId;
use crate::sync::SpinMutex;
use crate::ui::UiShared;
use crate::{ext4, live_window, ntfs, system_config, tools, vr_games};

/// What the disks have for the list of programs.
#[derive(Clone, Debug)]
pub struct Found {
    images: Vec<ext4::DiscoveredContainerImage>,
    installed: Vec<ext4::DiscoveredContainerImage>,
    windows_apps: Vec<AppRecord>,
    windows_images: Vec<String>,
    has_firmware: bool,
}

#[derive(Clone, Debug)]
struct RegistryCache {
    found: Option<Arc<Found>>,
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
    const BUILTINS: [BuiltinBootApp; 10] = [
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
    ];
    let embedded = crate::embedded_apps::registered();
    let mut out = Vec::with_capacity(BUILTINS.len() + embedded.len());
    for app in BUILTINS {
        out.push(AppRecord {
            id: String::from(native_builtin_app_id(app)),
            label: String::from(app.name()),
            source: AppSource::Native,
            command: String::from(app.id()),
            backend: AppBackend::Native,
            container_target: ContainerTarget::Dedicated,
            steam_app_id: None,
            library_root: None,
        });
    }
    for app in embedded {
        let mut id = String::with_capacity(7 + app.id.len());
        write_prefixed_str_into(&mut id, "native_", app.id);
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

// The name in the desktop entry of the program. A program without an entry shows its own name.
fn program_label(names: &[(String, String)], program: &str) -> String {
    if let Some((_, name)) = names.iter().find(|(of, _)| of == program) {
        return name.clone();
    }
    let mut out = String::with_capacity(program.len().max(3));
    write_friendly_program_label_into(&mut out, program);
    out
}

fn has_ovmf_firmware() -> bool {
    crate::svm_uefi::resolve_default_firmware_path().is_some()
}

fn has_any_managed_windows_image(
    profiles: &[ContainerProfile],
    readable: &mut dyn FnMut(&str) -> bool,
) -> bool {
    let mut path = String::with_capacity(48);
    for prof in profiles {
        if is_windows_vm_profile(prof) {
            normalize_win_image_path_into(&mut path, &prof.image);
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
    let mut cand = String::with_capacity(20);
    for n in 1..=64u32 {
        write_prefixed_u64_into(&mut cand, "win11_managed_", u64::from(n));
        if !profiles.iter().any(|p| p.id == cand) {
            return cand;
        }
    }
    String::from("win11_managed_default")
}

fn is_readable(image: &str) -> bool {
    ext4::OpenFile::open(image).is_ok()
}

fn managed_shared_windows_profile_source(
    profiles: &[ContainerProfile],
    readable: &mut dyn FnMut(&str) -> bool,
) -> Option<(String, String, bool)> {
    let mut path = String::with_capacity(48);
    for prof in profiles {
        if prof.shared && is_windows_vm_profile(prof) {
            normalize_win_image_path_into(&mut path, &prof.image);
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
    if !has_ovmf_firmware() {
        return false;
    }
    let profiles = system_config::profiles();
    has_any_managed_windows_image(&profiles, &mut is_readable)
}

fn discover_windows_apps() -> Vec<AppRecord> {
    let mut apps: Vec<AppRecord> = Vec::with_capacity(16);
    let mut path_buf = String::with_capacity(128);

    // 1. Scan all Windows Steam libraries across mounted NTFS volumes (VR + flat games).
    let vol_count = ntfs::volume_count().min(4);
    let mut lib_roots: Vec<String> = Vec::with_capacity(vol_count * 5 + 4);
    for entry in live_window::catalog().iter() {
        for m in &entry.mounts {
            let p = m.host_path.trim_end_matches('/');
            if p.starts_with("/ntfs") {
                push_unique_str(&mut lib_roots, p);
            }
        }
    }
    for vol in 0..vol_count {
        for suffix in [
            "steamwin",
            "SteamLibrary",
            "Steam",
            "Program Files (x86)/Steam",
            "Games/SteamLibrary",
        ] {
            write_ntfs_subpath_into(&mut path_buf, vol, suffix);
            push_unique_str(&mut lib_roots, &path_buf);
        }
    }

    let mut steamapps = String::with_capacity(96);
    let mut game_dir = String::with_capacity(128);
    let mut manifest_name = String::with_capacity(64);
    let mut install_dir = String::with_capacity(64);
    for root in &lib_roots {
        write_suffixed_str_into(&mut steamapps, root, "/steamapps");
        let Ok(files) = ntfs::list_dir(&steamapps) else {
            continue;
        };
        for ent in files {
            if ent.is_dir {
                continue;
            }
            let Some(app_id) = parse_steam_manifest_app_id(&ent.name) else {
                continue;
            };
            if apps
                .iter()
                .any(|a| a.steam_app_id.as_deref() == Some(app_id))
            {
                continue;
            }
            write_joined2_into(&mut path_buf, &steamapps, "/", &ent.name);
            let Ok((bytes, _)) = ntfs::read_file_all(&path_buf, 64 * 1024) else {
                continue;
            };
            if !extract_steam_acf_fields_into(&bytes, &mut manifest_name, &mut install_dir) {
                continue;
            }
            write_steam_game_dir_into(&mut game_dir, root, &install_dir);
            let Ok(gfiles) = ntfs::list_dir(&game_dir) else {
                continue;
            };
            let best_exe = pick_best_steam_exe(
                gfiles.iter().map(|gf| (gf.name.as_str(), gf.is_dir)),
                &install_dir,
            );
            let exe_path = match best_exe {
                Some(exe) => {
                    let mut out = String::with_capacity(game_dir.len() + 1 + exe.len());
                    write_joined2_into(&mut out, &game_dir, "/", exe);
                    out
                }
                None => game_dir.clone(),
            };
            write_prefixed_str_into(&mut path_buf, "win_steam_", app_id);
            apps.push(AppRecord {
                id: sanitize_id(&path_buf),
                label: manifest_name.clone(),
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
    let mut base = String::with_capacity(48);
    let mut app_dir = String::with_capacity(128);
    for vol in 0..vol_count {
        for pf in ["Program Files", "Program Files (x86)"] {
            write_ntfs_subpath_into(&mut base, vol, pf);
            let Ok(dirs) = ntfs::list_dir(&base) else {
                continue;
            };
            for dir in dirs.into_iter().filter(|d| d.is_dir).take(32) {
                if is_ignored_program_files_dir(&dir.name) {
                    continue;
                }
                write_joined2_into(&mut app_dir, &base, "/", &dir.name);
                let Ok(items) = ntfs::list_dir(&app_dir) else {
                    continue;
                };
                if let Some(exe) = pick_best_program_files_exe(
                    items.iter().map(|it| (it.name.as_str(), it.is_dir)),
                    &dir.name,
                ) {
                    if apps
                        .iter()
                        .any(|a| str_equals_joined2(&a.command, &app_dir, "/", exe))
                    {
                        continue;
                    }
                    let mut full = String::with_capacity(app_dir.len() + 1 + exe.len());
                    write_joined2_into(&mut full, &app_dir, "/", exe);
                    write_prefixed_str_into(&mut path_buf, "win_app_", &dir.name);
                    apps.push(AppRecord {
                        id: sanitize_id(&path_buf),
                        label: dir.name,
                        source: AppSource::Windows,
                        command: full,
                        backend: AppBackend::LinuxWine,
                        container_target: ContainerTarget::AnyShared,
                        steam_app_id: None,
                        library_root: Some(app_dir.clone()),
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
    cranos_runtime::app_model::is_own_tool(prog)
        || crate::embedded_apps::registered()
            .iter()
            .any(|app| app.id.eq_ignore_ascii_case(prog))
}

fn discover_container_pairs(target: &ContainerTarget) -> Vec<(String, Vec<String>)> {
    if matches!(target, ContainerTarget::Assigned(_)) {
        return Vec::new();
    }
    known_images()
        .images
        .iter()
        .map(|img| (img.image.clone(), img.programs.clone()))
        .collect()
}

// The last look at the disks. A click reads no image again.
fn known_images() -> Arc<Found> {
    let known = CACHE.lock().found.as_ref().map(Arc::clone);
    known.unwrap_or_else(|| Arc::new(find()))
}

/// Returns the start scripts of each image that can run Windows programs.
fn windows_images(target: &ContainerTarget) -> Vec<(String, Vec<String>)> {
    if matches!(target, ContainerTarget::Assigned(_)) {
        return Vec::new();
    }
    let found = known_images();
    found
        .images
        .iter()
        .chain(&found.installed)
        .filter(|img| img.runs_windows_programs)
        .map(|img| (img.image.clone(), img.programs.clone()))
        .collect()
}

impl Found {
    pub fn all_images(&self) -> Vec<ext4::DiscoveredContainerImage> {
        let mut out = Vec::with_capacity(self.images.len() + self.installed.len());
        out.extend_from_slice(&self.images);
        out.extend_from_slice(&self.installed);
        out
    }
}

/// Reads the disks for the list of programs. It changes nothing, so it can run as a background look.
pub fn find() -> Found {
    let images = ext4::discover_container_images();
    let catalog = live_window::catalog();
    let mut installed_names = CopyInlineList::<&str, 16>::new("");
    for entry in catalog.iter() {
        let img = entry.image();
        if images.iter().all(|found| found.image != img) && !installed_names.contains(&img) {
            installed_names.push(img);
        }
    }
    installed_names.sort_unstable();
    let mut installed = Vec::with_capacity(installed_names.len());
    for &name in installed_names.as_slice() {
        if let Ok(Some(info)) = ext4::inspect_installed_image(name) {
            installed.push(info);
        }
    }
    let cfg = system_config::snapshot();
    let mut windows_images = Vec::new();
    probe_windows_vm_images(&cfg.profiles, is_readable, &mut windows_images);
    Found {
        images,
        installed,
        windows_apps: discover_windows_apps(),
        windows_images,
        has_firmware: has_ovmf_firmware(),
    }
}

fn show_arc(found: Arc<Found>) -> usize {
    let list = list(&found, &mut |image| {
        found.windows_images.iter().any(|known| known == image)
    });
    let programs = list.apps.len();
    *CACHE.lock() = RegistryCache {
        found: Some(found),
        ..list
    };
    programs
}

/// Shows a new look at the disks. Returns the number of programs.
pub fn show(found: Found) -> usize {
    show_arc(Arc::new(found))
}

/// Takes the changes of the settings and of the catalog over. The programs in the images and on the
/// Windows disks come from the last look at the disks. A new look starts and shows its result later.
pub fn refresh() {
    let known = CACHE.lock().found.as_ref().map(Arc::clone);
    show_arc(known.unwrap_or_else(|| Arc::new(find())));
    crate::disk_look::start();
}

fn list(found: &Found, readable: &mut dyn FnMut(&str) -> bool) -> RegistryCache {
    let catalog = live_window::catalog();
    let cfg = system_config::snapshot();
    let mut ids = LinuxIds::new(&cfg);
    let (mut profiles, mut apps) = synthesize_linux_catalog(&catalog, &mut ids);

    // Prepend built-in native apps.
    let mut merged_apps = native_apps();
    merged_apps.reserve(apps.len());
    for a in apps.drain(..) {
        if !merged_apps.iter().any(|e| e.id == a.id) {
            merged_apps.push(a);
        }
    }

    // Auto-discover real programs inside configured or user-installed (`pkg_*`) `vol0:/cranos/*.img`
    // images while skipping unconfigured historical/test images and already-configured duplicates.
    let pt_cap = found
        .images
        .iter()
        .map(|i| i.program_types.len())
        .sum::<usize>()
        + found
            .installed
            .iter()
            .map(|i| i.program_types.len())
            .sum::<usize>();
    let mut program_types = Vec::with_capacity(pt_cap);
    let mut prof_scratch = String::with_capacity(48);
    for img in &found.images {
        program_types.extend(img.program_types.iter().cloned());
        let existing_idx = profiles.iter().position(|p| p.image == img.image);
        if existing_idx.is_none() && is_legacy_unconfigured_image(&img.image) {
            continue;
        }
        let prof_idx = match existing_idx {
            Some(idx) => idx,
            None => {
                write_suffixed_str_into(&mut prof_scratch, &img.image, "_shared");
                let default_prof_id = sanitize_id(&prof_scratch);
                let mut label = String::with_capacity(img.image.len().max(13) + 10);
                write_discovered_container_label_into(&mut label, &img.image);
                let mut prof =
                    ContainerProfile::new_default(default_prof_id, label, img.image.clone());
                prof.audio = img.has_audio;
                prof.vfs_ro = img.has_vfs_ro;
                prof.render = if img.has_venus_core {
                    Some(cranos_runtime::render::Backend::Venus)
                } else {
                    None
                };
                profiles.push(prof);
                profiles.len() - 1
            }
        };
        for prog in &img.programs {
            if is_internal_container_program(prog) {
                continue;
            }
            if merged_apps
                .iter()
                .any(|a| a.source == AppSource::Linux && a.command == *prog)
            {
                continue;
            }
            let id = ids.app_id(&img.image, prog);
            if !merged_apps.iter().any(|a| a.id == id) {
                merged_apps.push(AppRecord {
                    id,
                    label: program_label(&img.names, prog),
                    source: AppSource::Linux,
                    command: prog.clone(),
                    backend: AppBackend::LinuxContainer,
                    container_target: ContainerTarget::Assigned(profiles[prof_idx].id.clone()),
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
    if let Some((prof_id, img_path, needs_insert)) =
        managed_shared_windows_profile_source(&profiles, readable)
    {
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
        let mut prof_id_opt = Some(prof_id);
        let builtins = [
            ("win11_notepad", "Notepad", "notepad.exe"),
            ("win11_charmap", "Character Map", "charmap.exe"),
        ];
        for (idx, (id, label, command)) in builtins.into_iter().enumerate() {
            if !merged_apps.iter().any(|a| a.id == id) {
                let assigned = if idx + 1 == builtins.len() {
                    prof_id_opt.take().expect("profile id present")
                } else {
                    prof_id_opt.as_ref().expect("profile id present").clone()
                };
                merged_apps.push(AppRecord {
                    id: String::from(id),
                    label: String::from(label),
                    source: AppSource::Windows,
                    command: String::from(command),
                    backend: AppBackend::Windows11Vm,
                    container_target: ContainerTarget::Assigned(assigned),
                    steam_app_id: None,
                    library_root: None,
                });
            }
        }
    }

    // Auto-discover Windows Steam games and desktop apps from mounted NTFS volumes (strictly
    // `LinuxWine`; host NTFS paths are never routed into managed Windows 11 VM images).
    merged_apps.reserve(found.windows_apps.len());
    for wa in &found.windows_apps {
        if !merged_apps.iter().any(|a| a.id == wa.id) {
            merged_apps.push(wa.clone());
        }
    }

    apply_saved_app_overrides(&mut merged_apps, cfg.apps);

    let win11_vm_available =
        found.has_firmware && has_any_managed_windows_image(&profiles, readable);
    program_types.extend(
        found
            .installed
            .iter()
            .flat_map(|img| img.program_types.iter().cloned()),
    );
    RegistryCache {
        found: None,
        profiles,
        apps: merged_apps,
        win11_vm_available,
        program_types,
    }
}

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

/// Resolves a single target [`ContainerProfile`] by ID without cloning unrelated profiles or apps.
pub fn install_target_profile(wanted: &str) -> Result<ContainerProfile, String> {
    look_first();
    let c = CACHE.lock();
    install_target(&c.profiles, wanted).cloned()
}

/// Finds a single registered Linux app for `(image, program)` without cloning the whole catalog.
pub fn find_linux_install_app(image: &str, program: &str) -> Option<AppRecord> {
    look_first();
    let c = CACHE.lock();
    c.apps
        .iter()
        .find(|a| matches_linux_install(a, image, program))
        .cloned()
}

/// Tells whether the last look found a program that does not belong to CranOS.
pub fn has_installed_programs() -> bool {
    CACHE
        .lock()
        .apps
        .iter()
        .any(|app| app.backend != AppBackend::Native)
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
    look_first();
    let c = CACHE.lock();
    cranos_runtime::app_model::shares_home(entry, &c.profiles, &c.apps)
}

/// Lists sorted real app program names installed inside container image `image` (excluding demos/combos),
/// used by the in-container app icon bar (`#14`) so users can relaunch closed apps or launch sibling apps.
pub async fn programs_for_image(image: &str) -> Vec<(String, String)> {
    let installed = crate::read_later::read_later(|| ext4::inspect_installed_image(image))
        .await
        .ok()
        .flatten();
    let (programs, names) = installed.map_or_else(Default::default, |img| (img.programs, img.names));
    look_first();
    let mut progs: Vec<String> = Vec::with_capacity(8);
    let mut out: Vec<(String, String)> = Vec::with_capacity(8);
    {
        let c = CACHE.lock();
        for app in &c.apps {
            if app.source != AppSource::Linux || is_internal_container_program(&app.command) {
                continue;
            }
            let matches_img = match &app.container_target {
                ContainerTarget::Assigned(pid) => c
                    .profiles
                    .iter()
                    .find(|p| p.id == *pid)
                    .is_some_and(|p| p.image == image),
                _ => false,
            };
            if matches_img {
                progs.push(app.command.clone());
            }
        }
        let extra = programs
            .into_iter()
            .filter(|prog| !is_internal_container_program(prog));
        resolve_sorted_image_program_labels(
            &mut progs,
            extra,
            |prog| {
                c.apps
                    .iter()
                    .find(|a| a.source == AppSource::Linux && a.command == prog)
                    .map(|a| a.label.clone())
            },
            |prog| program_label(&names, prog),
            &mut out,
        );
    }
    out
}

fn launch_error(label: &str, stage: &str, raw: &str) -> String {
    crate::kprintln!("[apps] '{label}' {stage}: {raw}");
    cranos_runtime::user_message::app_launch_failure(label, raw)
}

fn resolve_windows_label(
    app_label: &str,
    placement: &cranos_runtime::app_model::ResolvedWindowsPlacement,
    profiles: &[ContainerProfile],
) -> String {
    if placement.shared {
        profiles
            .iter()
            .find(|p| p.id == placement.profile_id)
            .map(|p| p.label.clone())
            .filter(|label| !label.trim().is_empty())
            .unwrap_or_else(|| String::from("Shared Windows"))
    } else {
        let sanitized =
            cranos_runtime::win_lifecycle::sanitize_host_label(app_label, 14, "Windows");
        let mut out = String::with_capacity(10 + sanitized.len());
        write_dedicated_windows_label_into(&mut out, &sanitized);
        out
    }
}

fn windows_launch_config(
    app_label: &str,
    placement: cranos_runtime::app_model::ResolvedWindowsPlacement,
    host_label: String,
) -> Result<crate::svm_uefi::UefiVmLaunchConfig, String> {
    let backing = crate::svm_uefi::resolve_managed_image_backing(
        &placement.profile_id,
        &placement.image_path,
        &placement.overlay_id,
        placement.shared,
        true,
    )
    .map_err(|e| launch_error(app_label, "backing failed", &e))?;
    Ok(crate::svm_uefi::UefiVmLaunchConfig::programs(
        placement.image_path,
        Some(backing),
        Some(host_label),
    ))
}

fn select_profiles_for_launch(
    target: &ContainerTarget,
    profiles: &[ContainerProfile],
) -> Vec<ContainerProfile> {
    match target {
        ContainerTarget::Assigned(pid) => profiles
            .iter()
            .find(|p| p.id == *pid)
            .cloned()
            .map_or_else(Vec::new, |p| alloc::vec![p]),
        ContainerTarget::AnyShared | ContainerTarget::Dedicated => profiles.to_vec(),
    }
}

/// The Windows that CranOS prepares before the first click. The catalog has a program for it.
pub fn first_windows_container() -> Option<crate::svm_uefi::UefiVmLaunchConfig> {
    look_first();
    let mut candidates = StackOrSpillList::<_, 4>::new();
    {
        let c = CACHE.lock();
        if !c.win11_vm_available {
            return None;
        }
        for app in c
            .apps
            .iter()
            .filter(|app| app.backend == AppBackend::Windows11Vm)
        {
            let Ok(placement) = resolve_windows_placement(app, &c.profiles) else {
                continue;
            };
            let host_label = resolve_windows_label(&app.label, &placement, &c.profiles);
            candidates.push((app.label.clone(), placement, host_label));
        }
    }
    candidates
        .into_iter()
        .find_map(|(app_label, placement, host_label)| {
            windows_launch_config(&app_label, placement, host_label).ok()
        })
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
        let catalog = live_window::catalog();
        let launches = catalog_index
            .and_then(|index| catalog.get(index))
            .map(|entry| crate::zygote_bridge::launches_of(binding, entry.program()));
        let _ = live_window::show_program(binding, &launches.unwrap_or_default());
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
    look_first();
    enum LaunchPlan {
        Native {
            label: String,
            command: String,
        },
        Win11 {
            label: String,
            command: String,
            placement:
                Result<(cranos_runtime::app_model::ResolvedWindowsPlacement, String), String>,
        },
        Linux {
            app: AppRecord,
            profiles: Vec<ContainerProfile>,
        },
    }
    let plan = {
        let c = CACHE.lock();
        let Some(found) = c.apps.iter().find(|a| a.id == app_id) else {
            drop(c);
            crate::kprintln!("[apps] unknown application id '{app_id}'");
            return Err(cranos_runtime::user_message::app_launch_failure(
                "The program",
                "unknown application",
            ));
        };
        match found.backend {
            AppBackend::Native => LaunchPlan::Native {
                label: found.label.clone(),
                command: found.command.clone(),
            },
            AppBackend::Windows11Vm => {
                let placement = resolve_windows_placement(found, &c.profiles).map(|p| {
                    let lbl = resolve_windows_label(&found.label, &p, &c.profiles);
                    (p, lbl)
                });
                LaunchPlan::Win11 {
                    label: found.label.clone(),
                    command: found.command.clone(),
                    placement,
                }
            }
            AppBackend::LinuxWine | AppBackend::LinuxContainer => LaunchPlan::Linux {
                app: found.clone(),
                profiles: select_profiles_for_launch(&found.container_target, &c.profiles),
            },
        }
    };
    match plan {
        LaunchPlan::Native { label, command } => {
            if let Some(msg) = crate::embedded_apps::launch(&command) {
                shared.borrow_mut().notify();
                return Ok(msg);
            }
            let builtin = BuiltinBootApp::parse(&command).ok_or_else(|| {
                crate::kprintln!("[apps] '{}' unknown native command '{}'", label, command);
                cranos_runtime::user_message::app_launch_failure(&label, "unknown native app")
            })?;
            let mut s = shared.borrow_mut();
            match AppId::from_builtin_boot_app(builtin) {
                Some(id) => {
                    s.desktop.open_or_focus(id);
                }
                None => s.actions.push(crate::ui::UiAction::OpenAppInstaller),
            }
            s.notify();
            let mut msg = String::with_capacity(7 + label.len());
            write_prefixed_str_into(&mut msg, "Opened ", &label);
            Ok(msg)
        }
        LaunchPlan::Win11 {
            label,
            command,
            placement,
        } => {
            let (resolved, host_label) = placement?;
            let container = windows_launch_config(&label, resolved, host_label)?;
            // The Windows of a preparation takes no program. Its copy does.
            let active = (!crate::svm_uefi::is_preparing())
                .then(crate::svm_uefi::active_backing_mode)
                .flatten();
            let requested = container
                .backing_override
                .as_ref()
                .ok_or("the program has no Windows")?;
            let mut exe_path = command;
            trim_string_in_place(&mut exe_path);
            let running = check_running_windows_reuse(active.as_ref(), requested)?;
            if running == WindowsReuseDecision::ColdStart {
                if !detect_win11_vm_available() {
                    return Err(launch_error(
                        &label,
                        "blocked",
                        "OVMF.fd not found in /cranos/OVMF.fd",
                    ));
                }
                live_window::place_for_guest()
                    .map_err(|why| launch_error(&label, "blocked", why))?;
            }
            crate::svm_uefi::windows_base::open(container)?;
            let mut msg = String::with_capacity(8 + label.len());
            write_prefixed_str_into(&mut msg, "Opening ", &label);
            crate::win_agent_host::enqueue_app_launch(
                label,
                exe_path,
                Vec::new(),
                String::new(),
                running == WindowsReuseDecision::ColdStart,
            )
            .map_err(|e| launch_error(&msg[8..], "enqueue failed", &e))?;
            shared.borrow_mut().notify();
            Ok(msg)
        }
        LaunchPlan::Linux { app, profiles } if app.backend == AppBackend::LinuxWine => {
            // If this is a discovered Steam VR game, prefer direct OpenXR launch.
            if let Some(ref sid) = app.steam_app_id
                && vr_games::list().iter().any(|g| g.app_id == *sid)
            {
                return vr_games::launch_vr_game(sid, false);
            }
            let catalog = live_window::catalog();
            let images = windows_images(&app.container_target);
            let placement = resolve_wine_placement(&app, &profiles, &images)?;
            let payload = if app.steam_app_id.is_some() {
                open_file.or_else(|| {
                    app.steam_app_id.as_ref().map(|sid| {
                        let mut body = String::with_capacity(44 + sid.len() + app.label.len());
                        write_minimal_steam_launch_env_into(&mut body, sid, &app.label);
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
                    let mut msg = String::with_capacity(28 + app.label.len());
                    write_wrapped_str_into(&mut msg, "Launching ", &app.label, " via Linux + Wine");
                    Ok(msg)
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
                    let mut msg = String::with_capacity(30 + app.label.len() + profile_label.len());
                    write_launching_in_profile_into(&mut msg, &app.label, &profile_label, true);
                    Ok(msg)
                }
            }
        }
        LaunchPlan::Linux { app, profiles } => {
            let catalog = live_window::catalog();
            let discovered = discover_container_pairs(&app.container_target);
            let placement = resolve_linux_placement(&app, &profiles, &catalog, &discovered)?;
            match placement {
                ResolvedLinuxPlacement::CatalogEntry {
                    catalog_index,
                    profile_id,
                    ..
                } => {
                    let temp = system_config::default_temporary(&catalog[catalog_index]);
                    if open_file.is_none()
                        && live_window::open_after_close(catalog_index, temp, Some(&profile_id))
                    {
                        let mut msg = String::with_capacity(10 + app.label.len());
                        write_prefixed_str_into(&mut msg, "Launching ", &app.label);
                        return Ok(msg);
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
                                .then(|| {
                                    crate::zygote_bridge::find_home_host(&catalog[catalog_index])
                                })
                                .flatten()
                                .filter(|&(_, running)| running)
                                .map(|(host, _)| host)
                        });
                        if let Some(binding) = binding {
                            focus_running_binding(binding, Some(catalog_index), shared);
                            let mut msg = String::with_capacity(8 + app.label.len());
                            write_prefixed_str_into(&mut msg, "Focused ", &app.label);
                            return Ok(msg);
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
                    let mut msg = String::with_capacity(10 + app.label.len());
                    write_prefixed_str_into(&mut msg, "Launching ", &app.label);
                    Ok(msg)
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
                        let mut msg = String::with_capacity(8 + app.label.len());
                        write_prefixed_str_into(&mut msg, "Focused ", &app.label);
                        return Ok(msg);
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
                    let mut msg = String::with_capacity(14 + app.label.len() + profile_label.len());
                    write_launching_in_profile_into(&mut msg, &app.label, &profile_label, false);
                    Ok(msg)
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
        let mut toast = String::with_capacity(19 + err.len());
        write_prefixed_str_into(&mut toast, "Screenshot failed: ", &err);
        s.desktop.show_toast(toast, crate::cpu::now_nanos());
        s.notify();
    }
}
