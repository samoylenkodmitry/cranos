use alloc::string::String;

use cranos_runtime::app_config_bridge_hotpath::{write_args_joined_into, write_mounts_csv_into};
use cranos_runtime::guest_room::Need;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::joined_str_capacity;
use cranos_runtime::ld_userdrv_zygote_hotpath::{ZygoteGroupErrKind, compute_zygote_spawn_flags};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::render::Backend;
use cranos_runtime::surface::Binding;

use super::state::{GROUPS, by_name, group_err};

/// Enqueues a `<50 ms` Zygote `fork()` spawn pinned to the exact running `host_binding`,
/// re-verifying readiness and `host_caps` under lock so a host restart between grant minting
/// and enqueue never delivers to a replacement VM or mismatched policy.
pub fn enqueue_spawn_entry_on_binding(
    host_binding: Binding,
    catalog_index: Option<usize>,
    entry: &Entry,
    open_file: Option<&str>,
) -> Result<(Binding, u32), String> {
    crate::session_end::may_start()?;
    enqueue_first_spawn(host_binding, catalog_index, entry, open_file)
}

/// Enqueues the program for which this guest starts. The caller holds a place for the guest, so a kept
/// program also wakes for the end of the session.
pub fn enqueue_first_spawn(
    host_binding: Binding,
    catalog_index: Option<usize>,
    entry: &Entry,
    open_file: Option<&str>,
) -> Result<(Binding, u32), String> {
    let flags = compute_zygote_spawn_flags(
        entry.render == Some(Backend::Venus),
        entry.render.is_none(),
        entry.web,
        entry.audio,
        entry.home_dir.is_some(),
    );
    let mut mounts_csv = if entry.mounts.is_empty() {
        String::new()
    } else {
        String::with_capacity(entry.mounts.len().saturating_mul(32))
    };
    write_mounts_csv_into(&entry.mounts, &mut mounts_csv);
    let (wine_exe, wine_workdir, wine_args) = match entry.wine_launch.as_ref() {
        Some(spec) => {
            let mut args = String::with_capacity(joined_str_capacity(&spec.args));
            write_args_joined_into(&spec.args, &mut args);
            (
                spec.exe.as_str(),
                spec.workdir.as_deref().unwrap_or(""),
                args,
            )
        }
        None => ("", "", String::new()),
    };

    // This question takes other locks, so it comes before the lock of the groups.
    let has_room = crate::guest_room::check(Need::LINUX);
    let mut guard = GROUPS.lock();
    let Some(slot) = guard.iter_mut().find(|g| g.binding == host_binding) else {
        return Err(String::from("The shared container has stopped. Try again."));
    };
    if !cranos_runtime::app_model::can_dispatch_to_warm_zygote(entry, false, &slot.table.host_caps)
    {
        return Err(group_err(
            ZygoteGroupErrKind::SettingsMismatch,
            &slot.table.group,
        ));
    }
    // The first program came with the guest, and a running one only opens a file.
    if slot.table.active_app_count() > 0 && !slot.table.is_running(entry.program()) {
        has_room?;
    }
    let binding = slot.binding;
    let pooled = slot.pooled_slot;
    let common_mem = crate::tools::template_size().0;
    let mem_limit_mib =
        cranos_runtime::linux_base::resolve_clone_memory_limit(entry.memory_mib, common_mem)
            .cgroup_limit_mib()
            .unwrap_or(0) as u32;
    let app_id = slot
        .table
        .enqueue_spawn_with_wine(
            binding.surface,
            catalog_index,
            String::from(entry.program()),
            entry.label.clone(),
            flags,
            mem_limit_mib,
            String::from(entry.home_dir.as_deref().unwrap_or("")),
            mounts_csv,
            String::from(open_file.unwrap_or("")),
            String::from(wine_exe),
            String::from(wine_workdir),
            wine_args,
        )
        .map_err(String::from)?;
    crate::guest_room::set_programs(binding.instance, slot.table.active_app_count());
    drop(guard);
    if let Some(p) = pooled {
        let _ = crate::svm_smp::wake_app_vcpu0(p);
    }
    Ok((binding, app_id))
}

/// Enqueues a direct Zygote `CMD_SPAWN` in `group` and immediately wakes its AP vCPU0.
#[allow(clippy::too_many_arguments)]
pub fn enqueue_spawn_raw(
    group: &str,
    catalog_index: Option<usize>,
    program: &str,
    label: &str,
    flags: u32,
    mem_limit_mib: u32,
    home_subpath: &str,
    mounts_csv: &str,
    open_file: &str,
) -> Result<(Binding, u32), String> {
    enqueue_spawn_raw_with_wine(
        group,
        catalog_index,
        program,
        label,
        flags,
        mem_limit_mib,
        home_subpath,
        mounts_csv,
        open_file,
        "",
        "",
        "",
    )
}

#[allow(clippy::too_many_arguments)]
fn enqueue_spawn_raw_with_wine(
    group: &str,
    catalog_index: Option<usize>,
    program: &str,
    label: &str,
    flags: u32,
    mem_limit_mib: u32,
    home_subpath: &str,
    mounts_csv: &str,
    open_file: &str,
    wine_exe: &str,
    wine_workdir: &str,
    wine_args: &str,
) -> Result<(Binding, u32), String> {
    crate::session_end::may_start()?;
    let mut guard = GROUPS.lock();
    let slot = by_name(&mut guard, group)?;
    if !slot.table.ready {
        return Err(group_err(ZygoteGroupErrKind::NotWarm, group));
    }
    let binding = slot.binding;
    let pooled = slot.pooled_slot;
    let app_id = slot
        .table
        .enqueue_spawn_with_wine(
            binding.surface,
            catalog_index,
            String::from(program),
            String::from(label),
            flags,
            mem_limit_mib,
            String::from(home_subpath),
            String::from(mounts_csv),
            String::from(open_file),
            String::from(wine_exe),
            String::from(wine_workdir),
            String::from(wine_args),
        )
        .map_err(String::from)?;
    drop(guard);
    if let Some(p) = pooled {
        let _ = crate::svm_smp::wake_app_vcpu0(p);
    }
    Ok((binding, app_id))
}

/// Terminates one spawned app inside `group` without stopping sibling apps or the host VM.
pub fn enqueue_kill(group: &str, app_id: u32) -> Result<(), String> {
    let mut guard = GROUPS.lock();
    let slot = by_name(&mut guard, group)?;
    let pooled = slot.pooled_slot;
    slot.table.enqueue_kill(app_id).map_err(String::from)?;
    drop(guard);
    if let Some(p) = pooled {
        let _ = crate::svm_smp::wake_app_vcpu0(p);
    }
    Ok(())
}

/// Ends one program of the shared guest `binding`. Returns `false` when no other program runs in
/// it. The guest itself has to end then.
pub fn end_launch(binding: Binding, launch_id: u32) -> bool {
    let mut guard = GROUPS.lock();
    let Some(slot) = guard.iter_mut().find(|g| g.binding == binding) else {
        return false;
    };
    if slot.table.active_app_count() < 2 || slot.table.enqueue_kill(launch_id).is_err() {
        return false;
    }
    let pooled = slot.pooled_slot;
    drop(guard);
    if let Some(p) = pooled {
        let _ = crate::svm_smp::wake_app_vcpu0(p);
    }
    true
}

/// Gracefully shuts down a shared Zygote host VM.
pub fn enqueue_shutdown(group: &str) -> Result<(), String> {
    let mut guard = GROUPS.lock();
    let slot = by_name(&mut guard, group)?;
    let pooled = slot.pooled_slot;
    slot.table.begin_shutdown();
    drop(guard);
    if let Some(p) = pooled {
        let _ = crate::svm_smp::wake_app_vcpu0(p);
    }
    Ok(())
}

/// Asks the applications of a group to end and then stops its guest. Returns `false` when no
/// supervisor can do this, because the guest is another one or still starts.
pub fn request_shutdown(binding: Binding) -> bool {
    let mut guard = GROUPS.lock();
    let Some(slot) = guard
        .iter_mut()
        .find(|g| g.binding == binding && g.table.ready)
    else {
        return false;
    };
    let pooled = slot.pooled_slot;
    slot.table.begin_shutdown();
    drop(guard);
    if let Some(p) = pooled {
        let _ = crate::svm_smp::wake_app_vcpu0(p);
    }
    true
}

/// The second order to a group that ends already. It ends its programs at once and writes its files.
pub fn end_programs(binding: Binding) -> bool {
    let mut groups = GROUPS.lock();
    let Some(slot) = groups
        .iter_mut()
        .find(|g| g.binding == binding && g.table.is_closing())
    else {
        return false;
    };
    slot.table.enqueue_shutdown();
    true
}
