//! Kernel host coordinator for opt-in Shared Container Hosts (`+share=<group>`) backed by
//! the Android-Zygote-style warm Linux runtime (`cranos_zygote`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::linux_app::Entry;
use cranos_runtime::render::Backend;
use cranos_runtime::surface::Binding;
use cranos_runtime::zygote::{
    HomeSave, MAX_ZYGOTE_GROUPS, MAX_ZYGOTE_MSG_BYTES, SPAWN_FLAG_AUDIO, SPAWN_FLAG_DIR_HOME,
    SPAWN_FLAG_VENUS, SPAWN_FLAG_WAYLAND, SPAWN_FLAG_WEB, SPAWN_FLAG_X11, SavedGroup, ZygoteAppRecord,
    ZygoteAppState,
    ZygoteEvent, ZygoteGroupTable, ZygoteHostCaps, decode_event, encode_command,
};

use crate::sync::SpinMutex;

/// `cranos_zygote` readiness handshake carrying capability bits in `rbx`.
pub(crate) const HC_ZYGOTE_HELLO: u64 = 0xC4A0_0018;
/// `cranos_zygote` poll/fetch of the next host command frame (`ZYG1`).
pub(crate) const HC_ZYGOTE_RECV: u64 = 0xC4A0_0019;
/// `cranos_zygote` lifecycle event submission (`EVT_SPAWNED` / `EVT_EXITED` / `EVT_ERROR`).
pub(crate) const HC_ZYGOTE_EVENT: u64 = 0xC4A0_001A;

struct GroupSlot {
    binding: Binding,
    pooled_slot: Option<usize>,
    table: ZygoteGroupTable,
    /// CranOS prepares a program in it. It is no guest of the person yet.
    hidden: bool,
}

static NEXT_GEN: AtomicU64 = AtomicU64::new(1);
static GROUPS: SpinMutex<Vec<GroupSlot>> = SpinMutex::new(Vec::new());
static NOTICE: SpinMutex<Option<String>> = SpinMutex::new(None);
static CHANGED: AtomicBool = AtomicBool::new(false);

/// Returns `true` once after a program started or ended in a group. The dock shows each of them.
pub fn take_change() -> bool {
    CHANGED.swap(false, Ordering::Relaxed)
}

/// Returns and clears the message about an application that did not start in its group.
pub fn take_notice() -> Option<String> {
    NOTICE.lock().take()
}

/// The desktop shows this text once.
pub(crate) fn set_notice(text: String) {
    *NOTICE.lock() = Some(text);
}

/// RAII guard unregistering a shared Zygote host VM when its VM exits.
pub(crate) struct ZygoteHostGuard {
    binding: Binding,
    generation: u64,
}

impl ZygoteHostGuard {
    /// Ends the group before its guest starts. `first` gets the guest for itself. The user reads
    /// that the other applications did not start.
    pub(crate) fn give_to(self, first: u32, label: &str) {
        let mut guard = GROUPS.lock();
        let Some(slot) = guard.iter_mut().find(|g| g.binding == self.binding) else {
            return;
        };
        // No application can join between this message and the end of the group.
        slot.table.begin_shutdown();
        let waiting: Vec<&str> = slot
            .table
            .apps()
            .iter()
            .filter(|a| a.app_id != first)
            .map(|a| a.label.as_str())
            .collect();
        if !waiting.is_empty() {
            *NOTICE.lock() = Some(format!(
                "{} did not start. The container image is too old for two applications. Close {label} first.",
                waiting.join(", ")
            ));
        }
    }
}

impl Drop for ZygoteHostGuard {
    fn drop(&mut self) {
        let mut guard = GROUPS.lock();
        guard.retain(|g| !(g.binding == self.binding && g.table.generation == self.generation));
    }
}

impl GroupSlot {
    /// Two images can use one group name. Two homes in one group need two guests.
    fn is_host(&self, group: &str, image: &str, home_dir: Option<&str>) -> bool {
        self.table.group == group
            && self.table.image == image
            && self.table.host_caps.home_dir.as_deref() == home_dir
    }
}

/// Finds the group of an API call that names no image.
fn by_name<'a>(slots: &'a mut [GroupSlot], group: &str) -> Result<&'a mut GroupSlot, String> {
    let mut found = slots.iter_mut().filter(|g| g.table.group == group);
    let slot = found.next().ok_or_else(|| format!("unknown zygote group '{group}'"))?;
    if found.next().is_some() {
        return Err(format!("more than one zygote group has the name '{group}'"));
    }
    Ok(slot)
}

/// Registers a newly launching shared Zygote host VM for `(group, image, home)` with its exact
/// VM-level capabilities (`host_caps`). A host `on_demand` takes applications at once and ends
/// after the last one. `hidden`: CranOS prepares a program of the group. A person can start another guest
/// of the group before this one has ended.
pub(crate) fn register_group_vm(
    group: &str,
    image: &str,
    binding: Binding,
    host_caps: ZygoteHostCaps,
    on_demand: bool,
    hidden: bool,
) -> Result<ZygoteHostGuard, String> {
    let mut guard = GROUPS.lock();
    if guard.iter().any(|g| (hidden || !g.hidden) && g.is_host(group, image, host_caps.home_dir.as_deref())) {
        return Err(format!("zygote group '{group}' is already active"));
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
    guard.push(GroupSlot { binding, pooled_slot: None, table, hidden });
    Ok(ZygoteHostGuard { binding, generation })
}

/// Records the shared AP pool slot for instant IPI wakeups when new commands arrive.
pub(crate) fn set_group_pooled_slot(binding: Binding, slot_idx: Option<usize>) {
    let mut guard = GROUPS.lock();
    if let Some(g) = guard.iter_mut().find(|g| g.binding == binding) {
        g.pooled_slot = slot_idx;
    }
}

/// Returns `true` when `binding` belongs to an active shared Zygote host VM.
pub(crate) fn is_zygote_host(binding: Binding) -> bool {
    GROUPS.lock().iter().any(|g| g.binding == binding)
}

/// True for a group of programs with one home. It starts for them and ends after the last one, so CranOS
/// can keep its memory. A group from the API has no home.
pub(crate) fn has_own_programs(binding: Binding) -> bool {
    GROUPS.lock().iter().any(|g| g.binding == binding && g.table.on_demand)
}

/// The programs in the guest `binding` for a copy of its memory. `Ok(None)` for a program alone. An error
/// while a program of the group starts or ends, because the copy would not know it.
pub(crate) fn saved(binding: Binding) -> Result<Option<SavedGroup>, &'static str> {
    let groups = GROUPS.lock();
    let Some(group) = groups.iter().find(|g| g.binding == binding) else { return Ok(None) };
    group.table.saved().map(Some).ok_or("a program of the container starts or ends")
}

/// A program of the catalog that belongs to the shared container `surface`.
pub(crate) fn member(catalog: &[Entry], surface: u64) -> Option<&Entry> {
    let groups = GROUPS.lock();
    let group = groups.iter().find(|g| g.binding.surface == surface)?;
    let is_member = |entry: &&Entry| {
        let name = entry.share_group.as_deref();
        name.is_some_and(|name| group.is_host(name, entry.image(), entry.home_dir.as_deref()))
    };
    catalog.iter().find(is_member)
}

/// The guest `binding` continues from its saved memory with these programs. Returns the state before for
/// [`start_again`].
pub(crate) fn continue_from(binding: Binding, saved: &SavedGroup, prepared: bool) -> Option<ZygoteGroupTable> {
    let mut groups = GROUPS.lock();
    let group = groups.iter_mut().find(|g| g.binding == binding)?;
    let before = group.table.clone();
    let shown = group.table.continue_from(saved, binding.surface, prepared);
    drop(groups);
    if let Some(launch) = shown {
        crate::live_window::continue_with(binding, launch);
    }
    CHANGED.store(true, Ordering::Relaxed);
    Some(before)
}

/// The guest does not continue. It starts for the programs that a person asked for.
pub(crate) fn start_again(binding: Binding, before: ZygoteGroupTable) {
    if let Some(group) = GROUPS.lock().iter_mut().find(|g| g.binding == binding) {
        group.table = before;
    }
}

/// A window without a frame can stop now unless its supervisor is already running.
/// Hold the same lock as HELLO and RECV until no queued launch can escape.
pub(crate) fn cancel_before_ready(binding: Binding) -> bool {
    GROUPS.lock().iter_mut().find(|g| g.binding == binding)
        .is_none_or(|g| g.table.cancel_before_ready())
}

/// Handles `HC_ZYGOTE_HELLO` from a running shared Zygote host VM.
pub(crate) fn handle_hello(binding: Binding, caps: u32) -> u64 {
    let mut guard = GROUPS.lock();
    let Some(slot) = guard.iter_mut().find(|g| g.binding == binding) else {
        return u64::MAX;
    };
    slot.table.mark_ready(caps);
    let grp = slot.table.group.clone();
    let img = slot.table.image.clone();
    drop(guard);
    crate::kprintln!(
        "[zygote] group='{grp}' image='{img}' ready (caps={caps:#x}, surface={})",
        binding.surface
    );
    0
}

/// Handles `HC_ZYGOTE_RECV`: pops and encodes the next queued host command for `binding`.
pub(crate) fn handle_recv(binding: Binding, max_cap: usize) -> Option<Vec<u8>> {
    crate::live_window::note_alive(binding);
    let mut guard = GROUPS.lock();
    let slot = guard.iter_mut().find(|g| g.binding == binding)?;
    let cmd = slot.table.pop_command()?;
    let bytes = encode_command(&cmd).ok()?;
    if bytes.len() > max_cap || bytes.len() > MAX_ZYGOTE_MSG_BYTES {
        return None;
    }
    Some(bytes)
}

/// Handles `HC_ZYGOTE_EVENT`: decodes and records a guest lifecycle event.
pub(crate) fn handle_event(binding: Binding, frame: &[u8]) -> u64 {
    let Ok(event) = decode_event(frame) else {
        return u64::MAX;
    };
    if let ZygoteEvent::Exited { app_id, exit_code, .. } = event {
        // The desktop forgets the wish of the person as soon as the table says that the launch ended.
        crate::ended_programs::launch_ended(binding, app_id, exit_code);
    }
    if let ZygoteEvent::Exited { app_id, .. } | ZygoteEvent::Error { app_id, .. } = event {
        // The program counts as open until the disk has its files.
        crate::last_save::launch_ended(binding, app_id);
    }
    let mut guard = GROUPS.lock();
    let Some(slot) = guard.iter_mut().find(|g| g.binding == binding) else {
        return u64::MAX;
    };
    let grp = slot.table.group.clone();
    if let ZygoteEvent::Error { app_id, message, .. } = &event
        && let Some(label) = slot.table.app_label(*app_id)
    {
        *NOTICE.lock() = Some(format!("{label} did not start: {message}"));
    }
    // A folder home has the same two messages, see `last_save`.
    if let ZygoteEvent::Exited { app_id, home, .. } = &event
        && let Some(label) = slot.table.app_label(*app_id)
    {
        let text = match home {
            HomeSave::Done => None,
            HomeSave::Late => Some("still saves: its disk is slow and does not have the last changes yet. Keep the power on."),
            HomeSave::Refused => Some("could not save: its disk did not take the last changes. Files can be missing."),
        };
        if let Some(text) = text {
            *NOTICE.lock() = Some(format!("{label} {text}"));
        }
    }
    let _ = slot.table.apply_event(&event);
    drop(guard);
    CHANGED.store(true, Ordering::Relaxed);
    match event {
        ZygoteEvent::Spawned {
            app_id,
            guest_pid,
            spawn_us,
        } => {
            crate::kprintln!(
                "[zygote] group='{grp}' spawned app_id={app_id} pid={guest_pid} in {spawn_us} us"
            );
        }
        ZygoteEvent::Exited { app_id, exit_code, home } => {
            crate::kprintln!("[zygote] group='{grp}' app_id={app_id} exited code={exit_code} home={home:?}");
        }
        ZygoteEvent::Error {
            app_id,
            errno,
            message,
        } => {
            crate::kprintln!(
                "[zygote] group='{grp}' app_id={app_id} error errno={errno} msg='{message}'"
            );
        }
    }
    0
}

/// Returns `true` when the application of `entry` runs in a guest of its group.
pub fn is_member_running(entry: &Entry) -> bool {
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
    let guard = GROUPS.lock();
    let Some(group) = guard.iter().find(|g| g.binding == binding) else { return Vec::new() };
    let own = group.table.active_apps().filter(|app| app.program == program).map(|app| app.app_id);
    let mut launches: Vec<u32> = own.collect();
    launches.sort_unstable_by(|a, b| b.cmp(a));
    launches
}

/// The first process of a launch in the shared guest `binding`.
pub fn process_of(binding: Binding, launch: u32) -> Option<u32> {
    let guard = GROUPS.lock();
    let group = guard.iter().find(|g| g.binding == binding)?;
    group.table.active_apps().find(|app| app.app_id == launch).map(|app| app.guest_pid).filter(|&pid| pid != 0)
}

/// Returns the host of the saved home of `entry`, also while it starts, and if the program of
/// `entry` runs in it.
pub fn find_home_host(entry: &Entry) -> Option<(Binding, bool)> {
    let group = entry.share_group.as_deref()?;
    entry.home_dir.as_ref()?;
    GROUPS
        .lock()
        .iter()
        .find(|g| !g.hidden && g.is_host(group, entry.image(), entry.home_dir.as_deref()))
        .map(|g| (g.binding, g.table.is_running(entry.program())))
}

/// A person opens `entry` while CranOS prepares a program of its group. The guest is one of the person now.
/// Another program than `entry` ends.
pub(crate) fn reveal(surface: u64, index: usize, entry: &Entry) -> bool {
    let binding = {
        let mut groups = GROUPS.lock();
        let Some(group) = groups.iter_mut().find(|g| g.binding.surface == surface) else { return true };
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
    if let Err(reason) = cranos_runtime::zygote::keep_only(table, entry.program(), ordered.map(|_| ())) {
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

/// Returns the [`Binding`] of a ready shared Zygote host for `(group, image)` without a saved home.
pub fn find_ready_group(group: &str, image: &str) -> Option<Binding> {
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
    if launch_id == 0 {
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
    let guard = GROUPS.lock();
    let table = &guard.iter().find(|g| g.binding == binding)?.table;
    entry_of(catalog, table, table.apps().iter().find(|app| app.app_id == launch_id)?)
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
    let guard = GROUPS.lock();
    let Some(table) = guard.iter().find(|g| g.binding == binding).map(|g| &g.table) else {
        return Vec::new();
    };
    let program = |app: &ZygoteAppRecord| (app.app_id, app.label.clone(), entry_of(catalog, table, app));
    table.active_apps().map(program).collect()
}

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
    let mut flags = 0u32;
    if entry.render == Some(Backend::Venus) {
        flags |= SPAWN_FLAG_WAYLAND | SPAWN_FLAG_VENUS;
    } else if entry.render.is_none() {
        flags |= SPAWN_FLAG_X11;
    }
    if entry.web {
        flags |= SPAWN_FLAG_WEB;
    }
    if entry.audio {
        flags |= SPAWN_FLAG_AUDIO;
    }
    if entry.home_dir.is_some() {
        flags |= SPAWN_FLAG_DIR_HOME;
    }
    let mounts_csv: String = entry
        .mounts
        .iter()
        .map(|m| format!("{}:{}", m.alias, m.mode.as_str()))
        .collect::<Vec<_>>()
        .join(",");
    let (wine_exe, wine_workdir, wine_args) = match entry.wine_launch.as_ref() {
        Some(spec) => (
            spec.exe.as_str(),
            spec.workdir.as_deref().unwrap_or(""),
            spec.args.join(" "),
        ),
        None => ("", "", String::new()),
    };

    let mut guard = GROUPS.lock();
    let Some(slot) = guard.iter_mut().find(|g| g.binding == host_binding) else {
        return Err(String::from("The shared container has stopped. Try again."));
    };
    if !cranos_runtime::app_model::can_dispatch_to_warm_zygote(entry, false, &slot.table.host_caps) {
        return Err(format!(
            "The shared container '{}' runs with other settings. Close it first.",
            slot.table.group
        ));
    }
    let binding = slot.binding;
    let pooled = slot.pooled_slot;
    let app_id = slot
        .table
        .enqueue_spawn_with_wine(
            binding.surface,
            catalog_index,
            String::from(entry.program()),
            entry.label.clone(),
            flags,
            entry.memory_mib as u32,
            String::from(entry.home_dir.as_deref().unwrap_or("")),
            mounts_csv,
            String::from(open_file.unwrap_or("")),
            String::from(wine_exe),
            String::from(wine_workdir),
            wine_args,
        )
        .map_err(String::from)?;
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

/// Enqueues a direct Zygote `CMD_SPAWN` with optional Wine executable/workdir/args metadata.
#[allow(clippy::too_many_arguments)]
pub fn enqueue_spawn_raw_with_wine(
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
        return Err(format!("zygote group '{group}' is not warm"));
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
    let Some(slot) = guard.iter_mut().find(|g| g.binding == binding && g.table.ready) else {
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
    let Some(slot) = groups.iter_mut().find(|g| g.binding == binding && g.table.is_closing()) else {
        return false;
    };
    slot.table.enqueue_shutdown();
    true
}

/// Formats JSON telemetry for `GET /zygote/status` and `/vm/status`.
pub fn status_json() -> String {
    let guard = GROUPS.lock();
    let list: Vec<serde_json::Value> = guard
        .iter()
        .map(|g| {
            let apps: Vec<serde_json::Value> = g
                .table
                .apps()
                .iter()
                .map(|a| {
                    let (st, code) = match a.state {
                        ZygoteAppState::Spawning => ("spawning", None),
                        ZygoteAppState::Running => ("running", None),
                        ZygoteAppState::Exited(c) => ("exited", Some(c)),
                        ZygoteAppState::Failed(e) => ("failed", Some(e)),
                    };
                    serde_json::json!({
                        "app_id": a.app_id,
                        "surface_id": a.surface_id,
                        "program": a.program,
                        "label": a.label,
                        "pid": a.guest_pid,
                        "spawn_us": a.spawn_us,
                        "state": st,
                        "code": code,
                    })
                })
                .collect();
            serde_json::json!({
                "group": g.table.group,
                "image": g.table.image,
                "generation": g.table.generation,
                "surface_id": g.binding.surface,
                "ready": g.table.ready,
                "caps": g.table.capabilities,
                "active_apps": g.table.active_app_count(),
                "total_spawns": g.table.total_spawns,
                "last_spawn_us": g.table.last_spawn_us,
                "apps": apps,
            })
        })
        .collect();
    serde_json::json!({ "groups": list }).to_string()
}
