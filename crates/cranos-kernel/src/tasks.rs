//! CranOS adapter for generated, read-only time series. The registry owns runtime
//! state and scheduling. Cranpose only holds a snapshot for the current frame.
use crate::applications::Entry;
use crate::desktop_apps::{DeBtn, DeChip, DeTagBtn, de_txt};
use crate::{cpu, fat32, persist, power};
use alloc::rc::Rc;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::lifecycle::Command;
use cranos_runtime::tasks::{Action, Plot, Registry, Sensor, Task};
use cranpose::{Stroke, WindowConfig, WindowModifierExt, prelude::*, rememberWindowStateAt};
use std::sync::{Mutex, MutexGuard};

static TASKS: Mutex<Registry> = Mutex::new(Registry::new());
static WINDOW_STATES: Mutex<Vec<(u64, WindowState)>> = Mutex::new(Vec::new());
static DIRTY: AtomicBool = AtomicBool::new(false);
static VIEW_REV: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
const FILE: &str = "/esp/CRANTASK.DAT";
const BACKUP: &str = "/esp/CRANTASK.BAK";

fn registry() -> MutexGuard<'static, Registry> {
    TASKS.lock().unwrap_or_else(|e| e.into_inner())
}

fn save(data: &str) -> Result<(), &'static str> {
    let mut bytes = persist::crc32_ieee(data.as_bytes()).to_le_bytes().to_vec();
    bytes.extend_from_slice(data.as_bytes());
    fat32::write_file_safe(FILE, &bytes).map(|_| ())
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
        Sensor::Clock => (p.pstate_mhz != 0).then_some(p.pstate_mhz),
    }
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
    let name = r
        .tasks()
        .iter()
        .find(|t| t.surface() == Some(surface))
        .map(|t| t.name().to_owned());
    if let Some(name) = name {
        let _ = apply(&mut r, &name, action);
    }
}

fn change(name: &str, action: Action<'_>) -> Result<String, &'static str> {
    apply(&mut registry(), name, action)
}

fn apply(r: &mut Registry, name: &str, action: Action<'_>) -> Result<String, &'static str> {
    let now = now_ms();
    r.apply(name, action, now, save)?;
    ACTIVE.store(
        r.tasks().iter().any(|t| t.instance().is_some()),
        Ordering::Release,
    );
    DIRTY.store(true, Ordering::Release);
    Ok(r.get(name)
        .map(Task::report)
        .unwrap_or_else(|_| format!("removed {name}")))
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
    registry().tasks().iter().map(entry).collect()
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
    let name = task.name().to_owned();
    let action = match cmd {
        Command::Open => Action::Open,
        Command::Start => Action::Start,
        Command::Close { .. } => Action::Close,
        Command::Stop { .. } => Action::Stop,
        Command::Invoke { .. } => return Some(Err("unknown control".into())),
    };
    Some(
        apply(&mut r, &name, action)
            .and_then(|_| r.get(&name).map(entry))
            .map_err(String::from),
    )
}

pub fn value(name: &str, field: &str) -> Result<Option<u32>, &'static str> {
    let r = registry();
    let t = r.get(name)?;
    match field {
        "peak" => Ok(t.peak()),
        "latest" => Ok(t.latest()),
        _ => Err("expected peak or latest"),
    }
}

pub fn handle(action: &str, name: &str, source: &str) -> Result<String, &'static str> {
    let cmd = match action {
        "sources" => {
            let sensors = [
                Sensor::Cpu,
                Sensor::Gpu,
                Sensor::Clock,
                Sensor::CpuFan,
                Sensor::GpuFan,
            ];
            return Ok(sensors
                .into_iter()
                .map(|s| {
                    let reading = sensor(s).map_or_else(
                        || String::from("unavailable"),
                        |v| format!("{v} {}", s.unit()),
                    );
                    format!("{}={reading}", s.key())
                })
                .collect::<Vec<_>>()
                .join("\n"));
        }
        "list" => {
            let r = registry();
            if r.tasks().is_empty() {
                return Ok("no tasks".into());
            }
            return Ok(r
                .tasks()
                .iter()
                .map(Task::report)
                .collect::<Vec<_>>()
                .join("\n"));
        }
        "query" => return registry().get(name).map(Task::report),
        "run" => Action::Run(source),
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

#[composable(no_skip)]
pub fn TaskLauncher(accent: Color, revision: u64) {
    let _ = revision;
    let tasks: Vec<_> = registry()
        .tasks()
        .iter()
        .map(|t| {
            (
                t.name().to_owned(),
                t.surface().is_some(),
                t.status().handle,
            )
        })
        .collect();
    if !tasks.is_empty() {
        for chunk in tasks.chunks(3) {
            let row = chunk.to_vec();
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                move || {
                    for (name, visible, handle) in &row {
                        let target = *handle;
                        let label = if name.len() > 16 {
                            format!("{}…", &name[..15])
                        } else {
                            name.clone()
                        };
                        DeChip(label, *visible, accent, move || {
                            let _ = crate::applications::open(target);
                        });
                    }
                },
            );
        }
    }
}

#[composable]
pub fn TaskWindows(revision: u64) {
    let _ = revision;
    let views: Vec<_> = registry()
        .tasks()
        .iter()
        .filter_map(|t| {
            Some((
                t.surface()?,
                t.name().to_owned(),
                t.program(),
                t.latest(),
                t.peak(),
                Rc::new(t.series()),
            ))
        })
        .collect();
    {
        let mut map = WINDOW_STATES.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|(s, _)| views.iter().any(|(id, ..)| id == s));
    }
    for (id, name, program, latest, peak, series) in views {
        cranpose::key(0x5441_534b_0000_0000u64 ^ id, move || {
            let pos = 70.0 + (id % 8) as f32 * 28.0;
            let state = rememberWindowStateAt(pos, pos, 430.0, 256.0);
            bind_window(id, state);
            let cfg = WindowConfig::borderless_for_state(name.clone(), state)
                .with_shadow(true)
                .with_resizable(false)
                .on_close_requested(move || {
                    view_action(id, Action::Close);
                });
            let series = Rc::clone(&series);
            let ink = Color::from_rgb_u8(228, 237, 250);
            let muted = Color::from_rgb_u8(151, 171, 198);
            let accent = Color::from_rgb_u8(66, 211, 184);
            let bg = Color::from_rgb_u8(16, 26, 43);
            let chip = Color::from_rgb_u8(39, 57, 79);
            let value = |v: Option<u32>| {
                v.map_or_else(
                    || String::from("—"),
                    |v| format!("{} {}", v, program.sensor.unit()),
                )
            };
            let numbers = format!("Raw {}     Peak {}", value(latest), value(peak));
            let label = format!(
                "{}     {}     mean {}",
                name,
                program.sensor.key(),
                program.mean
            );
            Column(
                Modifier::empty()
                    .window(cfg)
                    .size_points(430.0, 256.0)
                    .background(bg)
                    .padding(14.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
                move || {
                    Text(
                        label.clone(),
                        Modifier::empty()
                            .fill_max_width()
                            .window_drag_area(|| {}, || {}),
                        de_txt(muted, 13.0),
                    );
                    Text(numbers.clone(), Modifier::empty(), de_txt(ink, 19.0));
                    let points = Rc::clone(&series);
                    Box(
                        Modifier::empty()
                            .fill_max_width()
                            .height(114.0)
                            .background(Color::from_rgb_u8(9, 17, 30))
                            .draw_behind(move |scope| {
                                let size = scope.size();
                                let bottom = size.height - 5.0;
                                let max = points.iter().flatten().copied().fold(1.0f32, f32::max);
                                let dx = (size.width - 12.0)
                                    / points.len().saturating_sub(1).max(1) as f32;
                                let mut prev = None;
                                for (idx, v) in points.iter().enumerate() {
                                    let Some(v) = v else {
                                        prev = None;
                                        continue;
                                    };
                                    let x = 6.0 + idx as f32 * dx;
                                    let pt = Point::new(x, bottom - *v / max * (bottom - 6.0));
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
                                        (Plot::Line, None) => scope.draw_circle(brush, pt, 2.0),
                                    }
                                    prev = Some(pt);
                                }
                            }),
                        BoxSpec::default(),
                        || {},
                    );

                    Row(
                        Modifier::empty().fill_max_width(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(8.0)),
                        move || {
                            DeTagBtn("window:close".into(), "Hide".into(), chip, ink, move || {
                                view_action(id, Action::Close);
                            });
                            DeBtn("Stop".into(), chip, ink, move || {
                                view_action(id, Action::Stop);
                            });
                            if latest.is_none() {
                                Text("Sensor unavailable", Modifier::empty(), de_txt(muted, 12.0));
                            }
                        },
                    );
                },
            );
        });
    }
}
