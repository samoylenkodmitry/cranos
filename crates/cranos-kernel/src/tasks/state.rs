use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use crate::{cpu, fat32, persist, power};
use cranos_runtime::kernel_client_tasks_tray_hotpath::write_task_removed_into;
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::StackTaskName;
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    encode_task_persist_stack, write_task_persist_into,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::StackOrSpillList;
use cranos_runtime::lifecycle::ActionId;
use cranos_runtime::tasks::{Action, ActionCaller, ActionLaunch, Registry, Sensor, Task};
use cranpose::prelude::WindowState;

static TASKS: Mutex<Registry> = Mutex::new(Registry::new());
static WINDOW_STATES: Mutex<Vec<(u64, WindowState)>> = Mutex::new(Vec::new());
static HAS_WINDOW_STATES: AtomicBool = AtomicBool::new(false);
static DIRTY: AtomicBool = AtomicBool::new(false);
static VIEW_REV: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
const FILE: &str = "/esp/CRANTASK.DAT";
const BACKUP: &str = "/esp/CRANTASK.BAK";

pub(super) fn registry() -> MutexGuard<'static, Registry> {
    TASKS.lock().unwrap_or_else(|e| e.into_inner())
}

fn save(data: &str) -> Result<(), &'static str> {
    let raw = data.as_bytes();
    let crc = persist::crc32_ieee(raw);
    let mut stack = [0u8; 4100];
    if let Some(framed) = encode_task_persist_stack(crc, raw, &mut stack) {
        return fat32::save(FILE, framed);
    }
    let mut bytes = Vec::with_capacity(4 + raw.len());
    write_task_persist_into(crc, raw, &mut bytes);
    fat32::save(FILE, &bytes)
}

pub fn restore() {
    for path in [FILE, BACKUP] {
        let Ok(raw) = fat32::read_file(path, 4096) else {
            continue;
        };
        let Some((crc, bytes)) = raw.split_at_checked(4) else {
            continue;
        };
        if crc != persist::crc32_ieee(bytes).to_le_bytes() {
            continue;
        }
        if let Ok(text) = core::str::from_utf8(bytes)
            && let Ok(r) = Registry::restore(text)
        {
            crate::kprintln!(
                "[tasks] restored {} pinned definitions from {}",
                r.tasks().len(),
                path
            );
            *registry() = r;
            return;
        }
    }
}

pub(super) fn sensor(s: Sensor) -> Option<u32> {
    let p = power::snapshot();
    let pct = |value: u8| (u32::from(value) * 100) / 255;
    match s {
        Sensor::Cpu => p.temp_c.map(u32::from),
        Sensor::Gpu => p.gpu_temp_c.map(u32::from),
        Sensor::CpuFan => p.fan_duty.map(pct),
        Sensor::GpuFan => p.gpu_fan_duty.map(pct),
        Sensor::Power => p.cpu_w,
        Sensor::Clock => (p.pstate_mhz != 0).then_some(p.pstate_mhz),
    }
}

pub(crate) fn sensor_reading(s: Sensor) -> Option<u32> {
    sensor(s)
}

pub(super) fn publish_action(
    key: &str,
    title: &str,
    task_name: &str,
    source: &str,
    share_sampler: bool,
) -> Result<ActionId, &'static str> {
    registry().publish_action(key, title, task_name, source, share_sampler)
}

pub(crate) fn invoke_action(
    id: ActionId,
    caller: ActionCaller,
    open_surface: bool,
) -> Result<ActionLaunch, &'static str> {
    let mut r = registry();
    let launch = r.invoke_action(id, caller, open_surface, now_ms(), save)?;
    ACTIVE.store(
        r.tasks().iter().any(|t| t.instance().is_some()),
        Ordering::Release,
    );
    DIRTY.store(true, Ordering::Release);
    Ok(launch)
}

fn now_ms() -> u64 {
    cpu::now_nanos() / 1_000_000
}

/// Long operations pump telemetry without entering the compositor. A nested
/// pump during a registry change must never wait for its own lock.
pub fn sample() {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let requests = match TASKS.try_lock() {
        Ok(mut tasks) => tasks.due(now_ms()),
        Err(_) => return,
    };
    for request in requests.into_iter().flatten() {
        let result = sensor(request.sensor());
        if let Ok(mut tasks) = TASKS.try_lock()
            && tasks.deliver(request, result) == Ok(true)
        {
            DIRTY.store(true, Ordering::Release);
        }
    }
}

pub fn poll() -> bool {
    sample();
    let dirty = DIRTY.swap(false, Ordering::AcqRel);
    if dirty {
        VIEW_REV.fetch_add(1, Ordering::Release);
    }
    dirty
}

pub fn view_revision() -> u64 {
    VIEW_REV.load(Ordering::Acquire)
}

// Pending callbacks from a retired view must not affect a replacement with the same name.
pub(super) fn view_action(surface: u64, action: Action<'_>) {
    let mut r = registry();
    let Some(name_ref) = r
        .tasks()
        .iter()
        .find(|t| t.surface() == Some(surface))
        .map(Task::name)
    else {
        return;
    };
    let name = StackTaskName::from_str_inline(name_ref);
    let _ = apply_only(&mut r, name.as_str(), action);
}

pub(super) fn change(name: &str, action: Action<'_>) -> Result<String, &'static str> {
    apply(&mut registry(), name, action)
}

pub(super) fn apply_only(
    r: &mut Registry,
    name: &str,
    action: Action<'_>,
) -> Result<(), &'static str> {
    let now = now_ms();
    r.apply(name, action, now, save)?;
    ACTIVE.store(
        r.tasks().iter().any(|t| t.instance().is_some()),
        Ordering::Release,
    );
    DIRTY.store(true, Ordering::Release);
    Ok(())
}

fn apply(r: &mut Registry, name: &str, action: Action<'_>) -> Result<String, &'static str> {
    apply_only(r, name, action)?;
    Ok(r.get(name).map(Task::report).unwrap_or_else(|_| {
        let mut out = String::with_capacity(8 + name.len());
        write_task_removed_into(&mut out, name);
        out
    }))
}

pub fn window_state(handle: u64) -> Option<WindowState> {
    let surface = registry()
        .tasks()
        .iter()
        .find(|task| task.status().handle == handle)
        .and_then(|task| task.surface())?;
    WINDOW_STATES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|&&(s, _)| s == surface)
        .map(|&(_, state)| state)
}

/// Surface ID of the monitor window with this state.
pub fn surface_of(state: WindowState) -> Option<u64> {
    WINDOW_STATES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|&&(_, s)| s == state)
        .map(|&(surface, _)| surface)
}

pub(super) fn bind_window(surface: u64, state: WindowState) {
    let mut map = WINDOW_STATES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.iter_mut().find(|(s, _)| *s == surface) {
        entry.1 = state;
    } else {
        map.push((surface, state));
        HAS_WINDOW_STATES.store(true, Ordering::Release);
    }
}

pub(super) fn clear_window_states_if_any() {
    if HAS_WINDOW_STATES.load(Ordering::Acquire) {
        let mut map = WINDOW_STATES.lock().unwrap_or_else(|e| e.into_inner());
        map.clear();
        HAS_WINDOW_STATES.store(false, Ordering::Release);
    }
}

pub(super) fn retain_window_states(mut active_ids: StackOrSpillList<u64, 8>) {
    let mut ids_buf = [0u64; 8];
    let mut ids_spill = Vec::new();
    let mut ids_len = 0usize;
    active_ids.drain_each(|id| {
        if ids_len < ids_buf.len() {
            ids_buf[ids_len] = id;
            ids_len += 1;
        } else {
            ids_spill.push(id);
        }
    });
    let mut map = WINDOW_STATES.lock().unwrap_or_else(|e| e.into_inner());
    map.retain(|(s, _)| ids_buf[..ids_len].contains(s) || ids_spill.contains(s));
    HAS_WINDOW_STATES.store(!map.is_empty(), Ordering::Release);
}
