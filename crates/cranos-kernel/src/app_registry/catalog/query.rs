use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, ContainerProfile, ContainerTarget, install_target,
    matches_linux_install,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::resolve_sorted_image_program_labels;
use cranos_runtime::program_types::ProgramTypes;

use crate::ext4;

use super::super::discovery::{is_internal_container_program, program_label};
use super::cache::{CACHE, look_first};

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
