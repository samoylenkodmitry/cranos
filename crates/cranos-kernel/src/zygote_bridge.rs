//! Kernel host coordinator for opt-in Shared Container Hosts (`+share=<group>`) backed by
//! the Android-Zygote-style warm Linux runtime (`cranos_zygote`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::linux_app::Entry;
use cranos_runtime::render::Backend;
use cranos_runtime::surface::Binding;
use cranos_runtime::zygote::{
    MAX_ZYGOTE_GROUPS, MAX_ZYGOTE_MSG_BYTES, SPAWN_FLAG_AUDIO, SPAWN_FLAG_DIR_HOME,
    SPAWN_FLAG_VENUS, SPAWN_FLAG_WAYLAND, SPAWN_FLAG_WEB, SPAWN_FLAG_X11, ZygoteAppState,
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
}

static NEXT_GEN: AtomicU64 = AtomicU64::new(1);
static GROUPS: SpinMutex<Vec<GroupSlot>> = SpinMutex::new(Vec::new());

/// RAII guard unregistering a shared Zygote host VM when its VM exits.
pub(crate) struct ZygoteHostGuard {
    binding: Binding,
    generation: u64,
}

impl Drop for ZygoteHostGuard {
    fn drop(&mut self) {
        let mut guard = GROUPS.lock();
        guard.retain(|g| !(g.binding == self.binding && g.table.generation == self.generation));
    }
}

/// Registers a newly launching shared Zygote host VM for `(group, image)` with its exact
/// VM-level capabilities (`host_caps`).
pub(crate) fn register_group_vm(
    group: &str,
    image: &str,
    binding: Binding,
    host_caps: ZygoteHostCaps,
) -> Result<ZygoteHostGuard, String> {
    let mut guard = GROUPS.lock();
    if guard.iter().any(|g| g.table.group == group) {
        return Err(format!("zygote group '{group}' is already active"));
    }
    if guard.len() >= MAX_ZYGOTE_GROUPS {
        return Err(String::from("maximum active zygote groups reached"));
    }
    let generation = NEXT_GEN.fetch_add(1, Ordering::Relaxed);
    guard.push(GroupSlot {
        binding,
        pooled_slot: None,
        table: ZygoteGroupTable::new_with_caps(
            String::from(group),
            String::from(image),
            generation,
            host_caps,
        ),
    });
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
    let mut guard = GROUPS.lock();
    let Some(slot) = guard.iter_mut().find(|g| g.binding == binding) else {
        return u64::MAX;
    };
    let grp = slot.table.group.clone();
    let _ = slot.table.apply_event(&event);
    drop(guard);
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
        ZygoteEvent::Exited { app_id, exit_code } => {
            crate::kprintln!("[zygote] group='{grp}' app_id={app_id} exited code={exit_code}");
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

/// Returns the [`Binding`] of a ready shared Zygote host matching `(group, image)`.
pub fn find_ready_group(group: &str, image: &str) -> Option<Binding> {
    GROUPS
        .lock()
        .iter()
        .find(|g| g.table.ready && g.table.group == group && g.table.image == image)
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

/// Enqueues a `<50 ms` Zygote `fork()` spawn pinned to the exact running `host_binding`,
/// re-verifying readiness and `host_caps` under lock so a host restart between grant minting
/// and enqueue never delivers to a replacement VM or mismatched policy.
pub fn enqueue_spawn_entry_on_binding(
    host_binding: Binding,
    catalog_index: Option<usize>,
    entry: &Entry,
    open_file: Option<&str>,
) -> Result<(Binding, u32), String> {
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
    let Some(slot) = guard
        .iter_mut()
        .find(|g| g.binding == host_binding && g.table.ready)
    else {
        return Err(String::from("pinned zygote host binding is no longer ready"));
    };
    if !cranos_runtime::app_model::can_dispatch_to_warm_zygote(entry, false, &slot.table.host_caps) {
        return Err(String::from("pinned zygote host capabilities do not match launch entry"));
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
    let mut guard = GROUPS.lock();
    let Some(slot) = guard
        .iter_mut()
        .find(|g| g.table.group == group && g.table.ready)
    else {
        return Err(format!("zygote group '{group}' is not warm"));
    };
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
    let Some(slot) = guard.iter_mut().find(|g| g.table.group == group) else {
        return Err(format!("unknown zygote group '{group}'"));
    };
    let pooled = slot.pooled_slot;
    slot.table.enqueue_kill(app_id).map_err(String::from)?;
    drop(guard);
    if let Some(p) = pooled {
        let _ = crate::svm_smp::wake_app_vcpu0(p);
    }
    Ok(())
}

/// Gracefully shuts down a shared Zygote host VM.
pub fn enqueue_shutdown(group: &str) -> Result<(), String> {
    let mut guard = GROUPS.lock();
    let Some(slot) = guard.iter_mut().find(|g| g.table.group == group) else {
        return Err(format!("unknown zygote group '{group}'"));
    };
    let pooled = slot.pooled_slot;
    slot.table.enqueue_shutdown();
    drop(guard);
    if let Some(p) = pooled {
        let _ = crate::svm_smp::wake_app_vcpu0(p);
    }
    Ok(())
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
