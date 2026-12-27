//! CranOS adapter for generated, read-only time series. The registry owns runtime
//! state and scheduling. Cranpose only holds a snapshot for the current frame.
use crate::app_window::{AppWindow, first_place};
use crate::applications::Entry;
use crate::{cpu, fat32, persist, power};
use alloc::rc::Rc;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    TaskInvokeSummary, write_task_invoke_action_into, write_task_published_action_into,
    write_task_removed_into, write_task_toggle_tag_into, write_task_window_detail_into,
};
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::StackTaskName;
use cranos_runtime::kernel_services_hotpath::{
    truncate_task_label_prefix, write_task_actions_into, write_task_list_into,
    write_task_sources_into, write_task_window_numbers_into,
};
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    encode_task_persist_stack, write_task_persist_into,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::StackOrSpillList;
use cranos_runtime::lifecycle::{ActionId, Command};
use cranos_runtime::tasks::{Action, ActionCaller, ActionLaunch, Plot, Registry, Sensor, Task};
use cranos_shell::controls::ToggleButton;
use cranos_shell::controls::{Action as Click, IconButton};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{palette, radius, size, space, strong};
use cranpose::{Stroke, prelude::*, rememberWindowStateAt};
use std::sync::{Mutex, MutexGuard};

static TASKS: Mutex<Registry> = Mutex::new(Registry::new());
static WINDOW_STATES: Mutex<Vec<(u64, WindowState)>> = Mutex::new(Vec::new());
static HAS_WINDOW_STATES: AtomicBool = AtomicBool::new(false);
static DIRTY: AtomicBool = AtomicBool::new(false);
static VIEW_REV: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
const FILE: &str = "/esp/CRANTASK.DAT";
const BACKUP: &str = "/esp/CRANTASK.BAK";

fn registry() -> MutexGuard<'static, Registry> {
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

fn sensor(s: Sensor) -> Option<u32> {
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

pub(crate) fn publish_action(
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
fn view_action(surface: u64, action: Action<'_>) {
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

fn change(name: &str, action: Action<'_>) -> Result<String, &'static str> {
    apply(&mut registry(), name, action)
}

fn apply_only(r: &mut Registry, name: &str, action: Action<'_>) -> Result<(), &'static str> {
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

fn entry(task: &Task) -> Entry {
    Entry {
        name: task.name().into(),
        status: task.status(),
        kind: "Monitor",
        pinned: task.pinned(),
        controls: Vec::new(),
    }
}

pub fn entries() -> Vec<Entry> {
    let r = registry();
    let tasks = r.tasks();
    let mut out = Vec::with_capacity(tasks.len());
    for task in tasks {
        out.push(entry(task));
    }
    out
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

fn bind_window(surface: u64, state: WindowState) {
    let mut map = WINDOW_STATES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.iter_mut().find(|(s, _)| *s == surface) {
        entry.1 = state;
    } else {
        map.push((surface, state));
        HAS_WINDOW_STATES.store(true, Ordering::Release);
    }
}

pub fn dispatch(handle: u64, cmd: Command<'_>) -> Option<Result<Entry, String>> {
    let mut r = registry();
    let task = r
        .tasks()
        .iter()
        .find(|task| task.status().handle == handle)?;
    if let Err(e) = task.status().validate(cmd) {
        return Some(Err(e.into()));
    }
    let action = match cmd {
        Command::Open => Action::Open,
        Command::Start => Action::Start,
        Command::Close { .. } => Action::Close,
        Command::Stop { .. } => Action::Stop,
        Command::Invoke { .. } => return Some(Err("unknown control".into())),
    };
    let name = StackTaskName::from_str_inline(task.name());
    let name_str = name.as_str();
    let res = apply_only(&mut r, name_str, action).and_then(|()| r.get(name_str).map(entry));
    Some(res.map_err(String::from))
}

pub fn value(name: &str, field: &str) -> Result<Option<u32>, &'static str> {
    registry().read_value(name, field)
}

pub fn handle(action: &str, name: &str, source: &str) -> Result<String, &'static str> {
    let cmd = match action {
        "sources" => {
            let readings = [
                (Sensor::Cpu, sensor(Sensor::Cpu)),
                (Sensor::Gpu, sensor(Sensor::Gpu)),
                (Sensor::Clock, sensor(Sensor::Clock)),
                (Sensor::Power, sensor(Sensor::Power)),
                (Sensor::CpuFan, sensor(Sensor::CpuFan)),
                (Sensor::GpuFan, sensor(Sensor::GpuFan)),
            ];
            let mut out = String::with_capacity(128);
            write_task_sources_into(readings, &mut out);
            return Ok(out);
        }
        "list" => {
            let r = registry();
            let mut out = String::with_capacity(r.tasks().len().saturating_mul(224).max(16));
            write_task_list_into(r.tasks(), &mut out);
            return Ok(out);
        }
        "actions" => {
            let r = registry();
            let mut out = String::with_capacity(r.actions().len().saturating_mul(96).max(32));
            write_task_actions_into(r.actions(), &mut out);
            return Ok(out);
        }
        "publish_action" => {
            let key = if name.is_empty() { "default" } else { name };
            let id = publish_action(key, key, key, source, true)?;
            let mut out = String::with_capacity(32 + key.len());
            write_task_published_action_into(&mut out, id.0, key);
            return Ok(out);
        }
        "invoke_action" => {
            let id = if let Ok(raw) = name.parse::<u64>() {
                ActionId(raw)
            } else {
                registry().action_by_key(name).ok_or("unknown action id")?
            };
            let open_surface = source.eq_ignore_ascii_case("open");
            let launch = invoke_action(id, ActionCaller::Chat, open_surface)?;
            let mut out = String::with_capacity(72 + launch.task_name.len());
            write_task_invoke_action_into(
                &mut out,
                TaskInvokeSummary {
                    action_id: launch.action_id.0,
                    task: &launch.task_name,
                    instance: launch.instance.0,
                    reused_sampler: launch.reused_sampler,
                    visible: launch.surface.is_some(),
                },
            );
            return Ok(out);
        }
        "query" => return registry().get(name).map(Task::report),
        "run" => {
            let mut preview = String::new();
            registry().preview_run_into(name, source, &mut preview)?;
            Action::Run(source)
        }
        "open" => Action::Open,
        "start" => Action::Start,
        "close" => Action::Close,
        "stop" => Action::Stop,
        "undo" => Action::Undo,
        "remove" => Action::Remove,
        "pin" => Action::Pin(true),
        "unpin" => Action::Pin(false),
        _ => return Err("unknown task action"),
    };
    change(name, cmd)
}

/// Buttons that open the tasks. A task with a window has the accent color.
#[composable(no_skip)]
pub fn TaskLauncher(revision: u64) {
    let _ = revision;
    let mut tasks = StackOrSpillList::<(StackTaskName, bool, u64), 12>::new();
    {
        let r = registry();
        for t in r.tasks() {
            tasks.push((
                StackTaskName::from_str_inline(t.name()),
                t.surface().is_some(),
                t.status().handle,
            ));
        }
    }
    let mut iter = tasks.into_iter();
    while let Some(first) = iter.next() {
        let row = [Some(first), iter.next(), iter.next()];
        Row(
            Modifier::empty().fill_max_width(),
            RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
            move || {
                for (name, visible, handle) in row.iter().flatten() {
                    let handle = *handle;
                    let name_str = name.as_str();
                    let label = match truncate_task_label_prefix(name_str) {
                        Some(prefix) => {
                            let mut s = String::with_capacity(prefix.len() + 3);
                            s.push_str(prefix);
                            s.push('…');
                            s
                        }
                        None => String::from(name_str),
                    };
                    let mut tag = String::with_capacity(26);
                    write_task_toggle_tag_into(&mut tag, handle);
                    ToggleButton(tag, label, *visible, move || {
                        let _ = crate::applications::open(handle);
                    });
                }
            },
        );
    }
}

#[composable]
pub fn TaskWindows(revision: u64, front: Option<WindowState>) {
    let _ = revision;
    let mut views = StackOrSpillList::<_, 8>::new();
    let mut active_ids = StackOrSpillList::<u64, 8>::new();
    {
        let r = registry();
        for t in r.tasks() {
            if let Some(surface_id) = t.surface() {
                active_ids.push(surface_id);
                views.push((
                    surface_id,
                    StackTaskName::from_str_inline(t.name()),
                    t.program(),
                    t.latest(),
                    t.peak(),
                    Rc::new(t.series()),
                ));
            }
        }
    }
    if views.is_empty() {
        if HAS_WINDOW_STATES.load(Ordering::Acquire) {
            let mut map = WINDOW_STATES.lock().unwrap_or_else(|e| e.into_inner());
            map.clear();
            HAS_WINDOW_STATES.store(false, Ordering::Release);
        }
        return;
    }
    {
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
    for (id, name, program, latest, peak, series) in views {
        cranpose::key(0x5441_534b_0000_0000u64 ^ id, move || {
            let place = first_place(70.0 + (id % 8) as f32 * 28.0, 430.0, 256.0);
            let state = rememberWindowStateAt(place.x, place.y, 430.0, 256.0);
            bind_window(id, state);
            let series = Rc::clone(&series);
            let p = palette();
            let accent = p.teal;
            let mut numbers_buf = String::with_capacity(48);
            write_task_window_numbers_into(latest, peak, program.sensor.unit(), &mut numbers_buf);
            let numbers = Rc::new(numbers_buf);
            let stop = Rc::new(move || view_action(id, Action::Stop));
            let mut detail = String::with_capacity(program.sensor.key().len() + 20);
            write_task_window_detail_into(&mut detail, program.sensor.key(), program.mean);
            let name_str = name.as_str();
            let window = AppWindow {
                id: String::from(name_str),
                title: String::from(name_str),
                detail,
                state,
                active: front == Some(state),
                limits: None,
                on_close: Click::new(move || {
                    view_action(id, Action::Close);
                }),
                on_resized: Rc::new(|_, _| {}),
                inset: 80.0,
            };
            AppWindow(
                window,
                Modifier::empty(),
                move || {
                    let stop = Rc::clone(&stop);
                    IconButton(
                        "app:stop".into(),
                        "Stop".into(),
                        Symbol::Power,
                        false,
                        true,
                        move || {
                            stop();
                        },
                    );
                },
                move || {
                    let numbers = Rc::clone(&numbers);
                    let series = Rc::clone(&series);
                    Column(
                        Modifier::empty().fill_max_size().padding(space::M),
                        ColumnSpec::default()
                            .vertical_arrangement(LinearArrangement::spaced_by(space::S)),
                        move || {
                            Text(
                                String::from(numbers.as_str()),
                                Modifier::empty(),
                                strong(p.label, size::HEADING),
                            );
                            let points = Rc::clone(&series);
                            Box(
                                Modifier::empty()
                                    .fill_max_width()
                                    .weight(1.0)
                                    .background(p.content)
                                    .rounded_corners(radius::CONTROL)
                                    .draw_behind(move |scope| {
                                        let size = scope.size();
                                        let bottom = size.height - 5.0;
                                        let max =
                                            points.iter().flatten().copied().fold(1.0f32, f32::max);
                                        let dx = (size.width - 12.0)
                                            / points.len().saturating_sub(1).max(1) as f32;
                                        let mut prev = None;
                                        for (idx, v) in points.iter().enumerate() {
                                            let Some(v) = v else {
                                                prev = None;
                                                continue;
                                            };
                                            let x = 6.0 + idx as f32 * dx;
                                            let pt =
                                                Point::new(x, bottom - *v / max * (bottom - 6.0));
                                            let brush = Brush::solid(accent);
                                            match (program.plot, prev) {
                                                (Plot::Bars, _) => scope.draw_line(
                                                    brush,
                                                    Point::new(x, bottom),
                                                    pt,
                                                    Stroke::new((dx * 0.75).clamp(1.0, 9.0)),
                                                ),
                                                (Plot::Line, Some(a)) => {
                                                    scope.draw_line(brush, a, pt, Stroke::new(2.0))
                                                }
                                                (Plot::Line, None) => {
                                                    scope.draw_circle(brush, pt, 2.0)
                                                }
                                            }
                                            prev = Some(pt);
                                        }
                                    }),
                                BoxSpec::default(),
                                || {},
                            );
                        },
                    );
                },
            );
        });
    }
}
