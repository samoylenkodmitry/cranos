use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::ld_userdrv_zygote_hotpath::ZygoteGroupErrKind;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::surface::Binding;
use cranos_runtime::zygote::{MAX_ZYGOTE_GROUPS, SavedGroup, ZygoteGroupTable, ZygoteHostCaps};

use super::commands::enqueue_spawn_entry_on_binding;
use super::state::{CHANGED, GROUPS, GroupSlot, HAS_GROUPS, NEXT_GEN, ZygoteHostGuard, group_err};

pub(crate) fn register_group_vm(
    group: &str,
    image: &str,
    binding: Binding,
    host_caps: ZygoteHostCaps,
    on_demand: bool,
    hidden: bool,
) -> Result<ZygoteHostGuard, String> {
    let mut guard = GROUPS.lock();
    if guard
        .iter()
        .any(|g| (hidden || !g.hidden) && g.is_host(group, image, host_caps.home_dir.as_deref()))
    {
        return Err(group_err(ZygoteGroupErrKind::AlreadyActive, group));
    }
    if guard.len() >= MAX_ZYGOTE_GROUPS {
        return Err(String::from("maximum active zygote groups reached"));
    }
    let generation = NEXT_GEN.fetch_add(1, Ordering::Relaxed);
    let mut table = ZygoteGroupTable::new_with_caps(
        String::from(group),
        String::from(image),
        generation,
        host_caps,
    );
    table.on_demand = on_demand;
    guard.push(GroupSlot {
        binding,
        pooled_slot: None,
        table,
        hidden,
    });
    HAS_GROUPS.store(true, Ordering::Release);
    Ok(ZygoteHostGuard {
        binding,
        generation,
    })
}

pub(crate) fn set_group_pooled_slot(binding: Binding, slot_idx: Option<usize>) {
    let mut guard = GROUPS.lock();
    if let Some(g) = guard.iter_mut().find(|g| g.binding == binding) {
        g.pooled_slot = slot_idx;
    }
}

pub(crate) fn is_zygote_host(binding: Binding) -> bool {
    HAS_GROUPS.load(Ordering::Acquire) && GROUPS.lock().iter().any(|g| g.binding == binding)
}

pub(crate) fn has_own_programs(binding: Binding) -> bool {
    HAS_GROUPS.load(Ordering::Acquire)
        && GROUPS
            .lock()
            .iter()
            .any(|g| g.binding == binding && g.table.on_demand)
}

pub(crate) fn saved(binding: Binding) -> Result<Option<SavedGroup>, &'static str> {
    if !HAS_GROUPS.load(Ordering::Acquire) {
        return Ok(None);
    }
    let groups = GROUPS.lock();
    let Some(group) = groups.iter().find(|g| g.binding == binding) else {
        return Ok(None);
    };
    group
        .table
        .saved()
        .map(Some)
        .ok_or("a program of the container starts or ends")
}

pub(crate) fn member(catalog: &[Entry], surface: u64) -> Option<&Entry> {
    if !HAS_GROUPS.load(Ordering::Acquire) {
        return None;
    }
    let groups = GROUPS.lock();
    let group = groups.iter().find(|g| g.binding.surface == surface)?;
    let is_member = |entry: &&Entry| {
        let name = entry.share_group.as_deref();
        name.is_some_and(|name| group.is_host(name, entry.image(), entry.home_dir.as_deref()))
    };
    catalog.iter().find(is_member)
}

pub(crate) fn continue_from(
    binding: Binding,
    saved: &SavedGroup,
    prepared: bool,
) -> Option<ZygoteGroupTable> {
    let mut groups = GROUPS.lock();
    let group = groups.iter_mut().find(|g| g.binding == binding)?;
    let before = group.table.clone();
    let shown = group.table.continue_from(saved, binding.surface, prepared);
    drop(groups);
    crate::boot_trace::record_zygote_ready();
    if let Some(launch) = shown {
        crate::live_window::continue_with(binding, launch);
    }
    CHANGED.store(true, Ordering::Relaxed);
    Some(before)
}

// This launch only names the container of a kept guest. See `ZygoteGroupTable::wakes_with`.
pub(crate) fn wake_with(binding: Binding, launch: u32) {
    if let Some(group) = GROUPS.lock().iter_mut().find(|g| g.binding == binding) {
        group.table.wakes_with = Some(launch);
    }
}

pub(crate) fn start_again(binding: Binding, before: ZygoteGroupTable) {
    if let Some(group) = GROUPS.lock().iter_mut().find(|g| g.binding == binding) {
        group.table = before;
    }
}

pub(crate) fn cancel_before_ready(binding: Binding) -> bool {
    GROUPS
        .lock()
        .iter_mut()
        .find(|g| g.binding == binding)
        .is_none_or(|g| g.table.cancel_before_ready())
}

pub(crate) fn reveal(surface: u64, index: usize, entry: &Entry) -> bool {
    let binding = {
        let mut groups = GROUPS.lock();
        let Some(group) = groups.iter_mut().find(|g| g.binding.surface == surface) else {
            return true;
        };
        if group.table.is_closing() {
            return false;
        }
        group.hidden = false;
        if group.table.is_running(entry.program()) {
            return true;
        }
        group.binding
    };
    let ordered = enqueue_spawn_entry_on_binding(binding, Some(index), entry, None);
    let mut groups = GROUPS.lock();
    let mut group = groups.iter_mut().find(|g| g.binding == binding);
    let table = group.as_deref_mut().map(|g| &mut g.table);
    if let Err(reason) =
        cranos_runtime::zygote::keep_only(table, entry.program(), ordered.map(|_| ()))
    {
        crate::kprintln!("[zygote] '{}' does not start: {reason}", entry.label);
        if let Some(group) = group {
            group.hidden = true;
        }
        return false;
    }
    drop(groups);
    CHANGED.store(true, Ordering::Relaxed);
    true
}
