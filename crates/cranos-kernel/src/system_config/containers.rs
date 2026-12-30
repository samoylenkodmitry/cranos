use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_model::{
    AddedToContainer, ContainerProfile, add_app_to_container, reconcile_promoted_container_config,
};
use cranos_runtime::container_shaders::clean_program;
use cranos_runtime::kernel_cfg_winbase_hotpath::format_saved_app_dock_err;
use cranos_runtime::kernel_zim_config_hotpath::entry_changed_beyond_label_and_memory;
use cranos_runtime::linux_app::{Entry, InstalledEntry, register_install};
use cranos_runtime::system_config::{BootApp, container_key};

use crate::{kprintln, live_window};

use super::changes::update_and_save_in_place;
use super::state::{dock, snapshot};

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
            crate::opened_files::renamed(&old, &new);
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
    let left: Vec<String> = next
        .iter()
        .flat_map(crate::session_end::memory_names)
        .collect();
    let gone: Vec<String> = crate::session_end::memory_names(&entry)
        .filter(|name| !left.contains(name))
        .collect();
    live_window::save_catalog_edit(next, Some(index))?;
    crate::compiled_shaders::retain(|name| {
        gone.iter().all(|gone| gone != name) && !(is_last && clean_program(name) == Some(&key))
    });
    if is_last {
        crate::opened_files::removed(&key);
    }
    let app = BootApp::Container(key);
    // The dock shows no icon for a program without a catalog entry, also when this fails.
    if dock().contains(&app)
        && let Err(e) = update_and_save_in_place(|cfg| cfg.dock.keep(&app, false))
    {
        kprintln!("[config] the removed app stays in the dock list: {e}");
    }
    Ok(())
}
