use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, ContainerProfile, ContainerTarget, LinuxIds,
    apply_saved_app_overrides, install_target, matches_linux_install, sanitize_id,
    synthesize_linux_catalog,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::write_discovered_container_label_into;
use cranos_runtime::kernel_ui_registry_launcher_hotpath::resolve_sorted_image_program_labels;
use cranos_runtime::program_types::ProgramTypes;
use cranos_runtime::ui_apps_drvhost_hotpath::write_suffixed_str_into;

use crate::sync::SpinMutex;
use crate::{ext4, live_window, system_config};

use super::discovery::{
    Found, find, is_internal_container_program, is_legacy_unconfigured_image, native_apps,
    program_label,
};
use super::windows::{has_any_managed_windows_image, managed_shared_windows_profile_source};

#[derive(Clone, Debug)]
pub(super) struct RegistryCache {
    pub(super) found: Option<Arc<Found>>,
    pub(super) profiles: Vec<ContainerProfile>,
    pub(super) apps: Vec<AppRecord>,
    pub(super) win11_vm_available: bool,
    pub(super) program_types: Vec<ProgramTypes>,
}

pub(super) static CACHE: SpinMutex<RegistryCache> = SpinMutex::new(RegistryCache {
    found: None,
    profiles: Vec::new(),
    apps: Vec::new(),
    win11_vm_available: false,
    program_types: Vec::new(),
});

pub(super) fn discover_container_pairs(target: &ContainerTarget) -> Vec<(String, Vec<String>)> {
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

// Returns the start scripts of each image that can run Windows programs.
pub(super) fn windows_images(target: &ContainerTarget) -> Vec<(String, Vec<String>)> {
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

pub(super) fn look_first() {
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
    let (programs, names) =
        installed.map_or_else(Default::default, |img| (img.programs, img.names));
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
