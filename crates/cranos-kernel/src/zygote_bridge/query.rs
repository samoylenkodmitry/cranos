use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::app_config_bridge_hotpath::{ZygoteGroupStatusView, write_zygote_status_json};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::collect_descending_u32;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::surface::Binding;
use cranos_runtime::zygote::{ZygoteAppRecord, ZygoteGroupTable};

use super::state::{GROUPS, HAS_GROUPS};

/// Returns `true` when the application of `entry` runs in a guest of its group.
pub fn is_member_running(entry: &Entry) -> bool {
    if !HAS_GROUPS.load(Ordering::Acquire) {
        return false;
    }
    GROUPS.lock().iter().any(|g| {
        !g.hidden
            && entry.share_group.as_deref() == Some(g.table.group.as_str())
            && entry.image() == g.table.image
            && g.table.is_running(entry.program())
    })
}

/// The launches of a program that runs in the shared guest `binding`, the oldest one last. A file for a running
/// program starts its command once more, and this process has no window of its own.
pub fn launches_of(binding: Binding, program: &str) -> Vec<u32> {
    if !HAS_GROUPS.load(Ordering::Acquire) {
        return Vec::new();
    }
    let guard = GROUPS.lock();
    let Some(group) = guard.iter().find(|g| g.binding == binding) else {
        return Vec::new();
    };
    let own = group
        .table
        .active_apps()
        .filter(|app| app.program == program)
        .map(|app| app.app_id);
    collect_descending_u32(own)
}

/// The first process of a launch in the shared guest `binding`.
pub fn process_of(binding: Binding, launch: u32) -> Option<u32> {
    if !HAS_GROUPS.load(Ordering::Acquire) {
        return None;
    }
    let guard = GROUPS.lock();
    let group = guard.iter().find(|g| g.binding == binding)?;
    group
        .table
        .active_apps()
        .find(|app| app.app_id == launch)
        .map(|app| app.guest_pid)
        .filter(|&pid| pid != 0)
}

/// Returns the host of the saved home of `entry`, also while it starts, and if the program of
/// `entry` runs in it.
pub fn find_home_host(entry: &Entry) -> Option<(Binding, bool)> {
    if !HAS_GROUPS.load(Ordering::Acquire) {
        return None;
    }
    let group = entry.share_group.as_deref()?;
    entry.home_dir.as_ref()?;
    GROUPS
        .lock()
        .iter()
        .find(|g| !g.hidden && g.is_host(group, entry.image(), entry.home_dir.as_deref()))
        .map(|g| (g.binding, g.table.is_running(entry.program())))
}

/// Returns the [`Binding`] of a ready shared Zygote host for `(group, image)` without a saved home.
pub fn find_ready_group(group: &str, image: &str) -> Option<Binding> {
    if !HAS_GROUPS.load(Ordering::Acquire) {
        return None;
    }
    GROUPS
        .lock()
        .iter()
        .find(|g| g.table.ready && g.is_host(group, image, None))
        .map(|g| g.binding)
}

/// Returns the [`Binding`] of a ready shared Zygote host matching `(group, image)` AND whose
/// VM-level capabilities (`host_caps`) satisfy [`cranos_runtime::app_model::can_dispatch_to_warm_zygote`].
pub fn find_ready_group_matching(
    group: &str,
    image: &str,
    entry: &Entry,
    has_copied_open_file: bool,
) -> Option<Binding> {
    if !HAS_GROUPS.load(Ordering::Acquire) {
        return None;
    }
    GROUPS
        .lock()
        .iter()
        .find(|g| {
            g.table.ready
                && g.table.group == group
                && g.table.image == image
                && cranos_runtime::app_model::can_dispatch_to_warm_zygote(
                    entry,
                    has_copied_open_file,
                    &g.table.host_caps,
                )
        })
        .map(|g| g.binding)
}

/// Resolves the installed application label for `(binding, launch_id)` inside a Zygote session.
pub fn app_label_for_launch(binding: Binding, launch_id: u32) -> Option<String> {
    if launch_id == 0 || !HAS_GROUPS.load(Ordering::Acquire) {
        return None;
    }
    let guard = GROUPS.lock();
    guard
        .iter()
        .find(|g| g.binding == binding)
        .and_then(|g| g.table.app_label(launch_id))
        .map(String::from)
}

/// Catalog entry of the program that runs as `launch_id` in the shared guest `binding`. The entry
/// can have another index than at the launch.
pub fn entry_of_launch(catalog: &[Entry], binding: Binding, launch_id: u32) -> Option<usize> {
    if !HAS_GROUPS.load(Ordering::Acquire) {
        return None;
    }
    let guard = GROUPS.lock();
    let table = &guard.iter().find(|g| g.binding == binding)?.table;
    entry_of(
        catalog,
        table,
        table.apps().iter().find(|app| app.app_id == launch_id)?,
    )
}

fn entry_of(catalog: &[Entry], table: &ZygoteGroupTable, app: &ZygoteAppRecord) -> Option<usize> {
    let same = |entry: &Entry| {
        entry.share_group.as_deref() == Some(table.group.as_str())
            && entry.image() == table.image
            && entry.program() == app.program
    };
    app.catalog_index
        .filter(|&index| catalog.get(index).is_some_and(same))
        .or_else(|| catalog.iter().position(same))
}

/// Programs that run in the shared guest `binding`: the launch, the name and the catalog entry.
pub fn programs_of(catalog: &[Entry], binding: Binding) -> Vec<(u32, String, Option<usize>)> {
    if !HAS_GROUPS.load(Ordering::Acquire) {
        return Vec::new();
    }
    let guard = GROUPS.lock();
    let Some(table) = guard
        .iter()
        .find(|g| g.binding == binding)
        .map(|g| &g.table)
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(table.active_app_count());
    for app in table.active_apps() {
        out.push((app.app_id, app.label.clone(), entry_of(catalog, table, app)));
    }
    out
}

/// Formats JSON telemetry for `GET /zygote/status` and `/vm/status`.
pub fn status_json() -> String {
    let guard = GROUPS.lock();
    let app_count: usize = guard.iter().map(|g| g.table.apps().len()).sum();
    let mut out = String::with_capacity(32 + guard.len() * 192 + app_count * 128);
    write_zygote_status_json(
        &mut out,
        guard.iter().map(|g| ZygoteGroupStatusView {
            surface_id: g.binding.surface,
            table: &g.table,
        }),
    );
    out
}
