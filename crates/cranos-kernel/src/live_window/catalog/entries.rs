use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::linux_app;
use cranos_runtime::surface::Binding;

use crate::sync::SpinMutex;

use super::super::windows;

/// Height of the compact active-windows switcher shown ONLY when 2+ guest windows/sessions are active.
pub const ACTIVE_STRIP_H: f32 = 28.0;

static CATALOG: SpinMutex<Option<Arc<[linux_app::Entry]>>> = SpinMutex::new(None);
static EMPTY_CATALOG: std::sync::OnceLock<Arc<[linux_app::Entry]>> = std::sync::OnceLock::new();

pub fn restore_catalog() {
    let Ok(data) = crate::fat32::read_file("/esp/EFI/cranos/LINUX.CFG", linux_app::MAX_BYTES + 1)
    else {
        return;
    };
    match linux_app::parse(&data) {
        Ok(entries) => {
            *CATALOG.lock() = Some(Arc::from(entries));
        }
        Err(reason) => crate::kprintln!("[guest] {reason}"),
    }
}

pub fn catalog() -> Arc<[linux_app::Entry]> {
    CATALOG
        .lock()
        .as_ref()
        .map(Arc::clone)
        .unwrap_or_else(|| Arc::clone(EMPTY_CATALOG.get_or_init(|| Arc::from(Vec::new()))))
}

/// Like [`catalog`]. `None`: CranOS found no file or cannot read it.
pub fn saved_catalog() -> Option<Arc<[linux_app::Entry]>> {
    CATALOG.lock().clone()
}

/// Saves a validated Linux container catalog to `/esp/EFI/cranos/LINUX.CFG` in the background
/// and updates the live in-memory catalog immediately without requiring a reboot.
pub fn save_catalog_edit(
    entries: Vec<linux_app::Entry>,
    removed_index: Option<usize>,
) -> Result<Arc<[linux_app::Entry]>, String> {
    if let Some(rm) = removed_index
        && is_in_use(rm)
    {
        return Err(String::from(
            "Stop the running container before removing it from LINUX.CFG",
        ));
    }
    let formatted = linux_app::format_catalog(&entries).map_err(String::from)?;
    crate::fat32::save("/esp/EFI/cranos/LINUX.CFG", formatted.as_bytes())
        .map_err(|e| format_display_err("ESP LINUX.CFG write failed: ", &e))?;
    let next: Arc<[linux_app::Entry]> = Arc::from(entries);
    *CATALOG.lock() = Some(Arc::clone(&next));
    if let Some(rm) = removed_index {
        let mut slots = windows();
        let slots = &mut *slots;
        for w in slots.items.iter_mut().chain(&mut slots.hidden) {
            if let Some(app_idx) = w.app
                && app_idx > rm
            {
                w.app = Some(app_idx - 1);
            }
        }
    }
    // Refresh the app registry snapshot after releasing CATALOG and window locks so newly
    // installed, edited, or removed catalog entries appear immediately in `/apps` and Apps UI.
    crate::app_registry::refresh();
    crate::program_icons::look_again();
    crate::prepare::look_again();
    Ok(next)
}

pub fn is_app_running(index: usize) -> bool {
    windows().items.iter().any(|w| w.app == Some(index))
}

/// Returns `true` when the program of catalog entry `index` runs, alone or in a shared guest. The mark of
/// a closed program stays until the disk has its files.
pub fn is_program_running(index: usize) -> bool {
    is_app_running(index)
        || catalog().get(index).is_some_and(|entry| {
            crate::zygote_bridge::is_member_running(entry)
                || crate::last_save::is_saving(&entry.label)
        })
}

/// Returns `true` when a guest uses catalog entry `index`, alone or for all applications of its home.
pub fn is_in_use(index: usize) -> bool {
    is_app_running(index)
        || catalog().get(index).is_some_and(|entry| {
            crate::zygote_bridge::find_home_host(entry).is_some()
                || crate::zygote_bridge::is_member_running(entry)
        })
}

/// Returns the foreground-most active [`Binding`] for catalog entry `index`, if running.
pub fn running_binding_for_app(index: usize) -> Option<Binding> {
    windows()
        .items
        .iter()
        .rev()
        .find(|w| w.app == Some(index))
        .map(|w| w.channel.id)
}

/// Returns the foreground-most active [`Binding`] for catalog entry `index` running in the
/// requested persistence mode (`saved == true` for Saved, `false` for Temporary).
pub fn running_binding_for_app_mode(index: usize, saved: bool) -> Option<Binding> {
    windows()
        .items
        .iter()
        .rev()
        .find(|w| w.app == Some(index) && w.saved == saved)
        .map(|w| w.channel.id)
}

pub fn running_binding_for_app_and_profile(
    index: usize,
    profile_id: &str,
    saved: bool,
) -> Option<Binding> {
    windows()
        .items
        .iter()
        .rev()
        .find(|w| {
            w.app == Some(index)
                && w.saved == saved
                && w.profile_id.as_deref().is_none_or(|pid| pid == profile_id)
        })
        .map(|w| w.channel.id)
}

/// Returns the foreground-most active [`Binding`] for a synthesized `(profile_id, program)` run in
/// the requested persistence mode.
pub fn running_binding_for_profile(
    profile_id: &str,
    program: &str,
    saved: bool,
) -> Option<Binding> {
    windows()
        .items
        .iter()
        .rev()
        .find(|w| {
            w.saved == saved
                && w.profile_id.as_deref() == Some(profile_id)
                && w.profile_program.as_deref() == Some(program)
        })
        .map(|w| w.channel.id)
}

/// Names a program of a running guest. The name comes from the desktop. The guest cannot change it.
pub fn trusted_label(id: Binding, launch_id: u32) -> String {
    if let Some(label) = crate::zygote_bridge::app_label_for_launch(id, launch_id)
        .or_else(|| crate::win_agent_host::app_label_for_launch(id, launch_id))
    {
        return label;
    }
    let slot = windows();
    slot.items
        .iter()
        .find(|w| w.channel.id == id)
        .and_then(|w| match w.app {
            Some(app) => catalog().get(app).map(|e| e.label.clone()),
            None => w.shared_title.clone(),
        })
        .unwrap_or_else(|| String::from("A program"))
}

/// The containers of the programs that can have this number. A guest can claim a wrong one.
pub fn containers_of(id: Binding, launch_id: u32) -> Vec<String> {
    let app = windows()
        .items
        .iter()
        .find(|w| w.channel.id == id)
        .and_then(|w| w.app);
    let catalog = catalog();
    let key = |e: &linux_app::Entry| cranos_runtime::system_config::container_key(e);
    if let Some(entry) = app.and_then(|app| catalog.get(app)) {
        return vec![key(entry)];
    }
    let programs = crate::zygote_bridge::programs_of(&catalog, id);
    let named = programs.iter().any(|(launch, _, _)| *launch == launch_id);
    let entries = programs
        .iter()
        .filter(|(launch, _, _)| !named || *launch == launch_id);
    entries
        .filter_map(|(_, _, entry)| catalog.get((*entry)?))
        .map(key)
        .collect()
}

pub fn is_running(id: Binding) -> bool {
    windows().items.iter().any(|w| w.channel.id == id)
}
