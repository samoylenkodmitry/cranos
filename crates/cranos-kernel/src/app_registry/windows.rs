use alloc::string::String;

use cranos_runtime::app_model::{
    AppBackend, ContainerProfile, DEFAULT_WIN11_IMAGE_PATH, ResolvedWindowsPlacement,
    is_windows_vm_profile, resolve_windows_placement,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::write_dedicated_windows_label_into;
use cranos_runtime::kernel_ui_registry_launcher_hotpath::{
    StackOrSpillList, normalize_win_image_path_into,
};
use cranos_runtime::ui_apps_drvhost_hotpath::write_prefixed_u64_into;

use crate::{ext4, system_config};

use super::catalog::{CACHE, look_first};
use super::launch::launch_error;

pub(super) fn has_ovmf_firmware() -> bool {
    crate::svm_uefi::resolve_default_firmware_path().is_some()
}

pub(super) fn is_readable(image: &str) -> bool {
    ext4::OpenFile::open(image).is_ok()
}

pub(super) fn has_any_managed_windows_image(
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

pub(super) fn managed_shared_windows_profile_source(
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

pub(super) fn detect_win11_vm_available() -> bool {
    if !has_ovmf_firmware() {
        return false;
    }
    let profiles = system_config::profiles();
    has_any_managed_windows_image(&profiles, &mut is_readable)
}

pub(super) fn resolve_windows_label(
    app_label: &str,
    placement: &ResolvedWindowsPlacement,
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

pub(super) fn windows_launch_config(
    app_label: &str,
    placement: ResolvedWindowsPlacement,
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
