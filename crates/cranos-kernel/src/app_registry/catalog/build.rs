use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, ContainerProfile, ContainerTarget, LinuxIds,
    apply_saved_app_overrides, sanitize_id, synthesize_linux_catalog,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::write_discovered_container_label_into;
use cranos_runtime::ui_apps_drvhost_hotpath::write_suffixed_str_into;

use crate::{live_window, system_config};

use super::super::discovery::{
    Found, is_internal_container_program, is_legacy_unconfigured_image, native_apps, program_label,
};
use super::super::windows::{has_any_managed_windows_image, managed_shared_windows_profile_source};
use super::cache::RegistryCache;

pub(super) fn list(found: &Found, readable: &mut dyn FnMut(&str) -> bool) -> RegistryCache {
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
