//! Generated button apps. The Linux workspace is disposable. The active ELF
//! and clock belong to the desktop and survive a new build or model unload.
use crate::{
    cpu,
    desktop_apps::{DeChip, de_txt},
    elf_loader, sandbox, svm,
    tools::json_escape,
};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::interactive::{Clock, Program, State};
use cranos_runtime::saved_apps::{Disk, ELF_MAX, Image, Journal, SLOTS};
use cranpose::{WindowConfig, WindowModifierExt, prelude::*, rememberWindowStateAt};
use std::sync::{Mutex, MutexGuard};

const BUILD: &[u8] = include_bytes!("../../../scripts/build_rust_app.sh");

struct Revision {
    build: u64,
    program: Program,
    bytes: Vec<u8>,
    plan: elf_loader::LoadedElfPlan,
    needs_preview: bool,
}

impl Revision {
    fn image(&self) -> Image<'_> {
        Image {
            build: self.build,
            source: &self.program.source,
            metadata: &self.program.counter,
            elf: &self.bytes,
        }
    }

    fn verify(&mut self, state: State) -> Result<(), String> {
        if self.needs_preview {
            self.program.preview(state, |key, s| self.invoke(key, s))?;
            self.needs_preview = false;
        }
        Ok(())
    }

    fn invoke(&self, button: usize, state: State) -> Result<State, String> {
        let run = sandbox::exec_loaded_elf_ring3(
            &self.bytes,
            &self.plan,
            button as u64,
            state.ms,
            state.count,
            state.running as u64,
            10,
        )
        .map_err(|e| format!("{e:?}"))?;
        State::decode(run.rax).map_err(String::from)
    }
}

struct App {
    name: String,
    instance: u64,
    current: Revision,
    previous: Option<Revision>,
    clock: Clock,
    surface: Option<u64>,
    fault: bool,
    saved: Option<Journal>,
}

struct Esp;
impl Disk for Esp {
    fn read(&self, path: &str, limit: usize) -> Result<Option<Vec<u8>>, &'static str> {
        match crate::fat32::read_file(path, limit) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(crate::fat32::NOT_FOUND) => Ok(None),
            Err(e) => Err(e),
        }
    }
    fn write(&mut self, path: &str, bytes: &[u8]) -> Result<(), &'static str> {
        crate::fat32::write_file_safe(path, bytes).map(|_| ())
    }
}

static FREE: Mutex<Vec<Journal>> = Mutex::new(Vec::new());

fn free() -> MutexGuard<'static, Vec<Journal>> {
    FREE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Validate the file format at boot. Run restored code only on explicit use.
pub fn restore() {
    let mut list = apps();
    for slot in (0..SLOTS).rev() {
        let loaded = Journal::recover(&Esp, slot, State::restore, |name, image, _| {
            let program = Program::parse(name, image.source, image.metadata)?;
            let build = image.build;
            let bytes = image.elf.to_vec();
            let plan =
                elf_loader::parse_and_validate(&bytes).map_err(|_| "invalid app executable")?;
            Ok(Revision {
                build,
                program,
                bytes,
                plan,
                needs_preview: true,
            })
        });
        match loaded {
            Ok((journal, None)) => free().push(journal),
            Ok((journal, Some(app))) => {
                if list
                    .iter()
                    .any(|a| a.name == app.name || a.instance == app.instance)
                {
                    crate::kprintln!("[rust_app] duplicate identity in slot {}", slot);
                    continue;
                }
                let high = app
                    .current
                    .build
                    .max(app.previous.as_ref().map_or(0, |p| p.build));
                svm::reserve_build_ids(high);
                crate::kprintln!(
                    "[rust_app] restored {} build={} paused_ms={} count={}",
                    app.name,
                    app.current.build,
                    app.state.ms,
                    app.state.count
                );
                list.push(App {
                    name: app.name,
                    instance: app.instance,
                    current: app.current,
                    previous: app.previous,
                    clock: Clock::paused(app.state),
                    surface: None,
                    fault: false,
                    saved: Some(journal),
                });
            }
            Err(e) => crate::kprintln!("[rust_app] skipped slot {}: {}", slot, e),
        }
    }
    if !list.is_empty() {
        dirty();
    }
}

pub fn checkpoint() {
    // A remote reboot can be requested during an I/O pump.
    if let Ok(mut list) = APPS.try_lock() {
        for app in list.iter_mut() {
            if let Err(e) = app.checkpoint() {
                crate::kprintln!("[rust_app] could not checkpoint {}: {}", app.name, e);
            }
        }
    }
}

impl App {
    fn checkpoint(&mut self) -> Result<(), String> {
        if let Some(journal) = &mut self.saved {
            journal.checkpoint(
                &mut Esp,
                self.current.build,
                self.clock.read(now()).snapshot(),
            )?;
        }
        Ok(())
    }

    fn save(&mut self) -> Result<(), String> {
        if self.saved.is_some() {
            return self.checkpoint();
        }
        let mut slots = free();
        let slot = slots
            .last_mut()
            .ok_or("no writable app slot on EFI partition")?;
        slot.save(
            &mut Esp,
            &self.name,
            self.instance,
            self.current.image(),
            self.previous.as_ref().map(Revision::image),
            self.clock.read(now()).snapshot(),
        )?;
        self.saved = slots.pop();
        dirty();
        Ok(())
    }

    fn unpin(&mut self) -> Result<(), String> {
        if let Some(slot) = &mut self.saved {
            slot.forget(&mut Esp)?;
            free().push(self.saved.take().unwrap());
            dirty();
        }
        Ok(())
    }

    fn undo(&mut self) -> Result<(), String> {
        let state = self.clock.read(now());
        let previous = self.previous.as_mut().ok_or("no previous build")?;
        previous.verify(state)?;
        if let Some(journal) = &mut self.saved {
            journal.checkpoint(&mut Esp, previous.build, state.snapshot())?;
        }
        core::mem::swap(&mut self.current, previous);
        self.fault = false;
        self.show();
        Ok(())
    }

    fn hide(&mut self) -> Result<(), String> {
        self.checkpoint()?;
        self.surface = None;
        dirty();
        Ok(())
    }

    fn report(&self) -> String {
        let state = self.clock.read(now());
        format!(
            r#"{{"name":"{}","instance":{},"build_id":{},"surface":{},"running":{},"ms":{},"count":{},"counter":"{}","source":"{}","fault":{},"saved":{},"undo_build_id":{}}}"#,
            self.name,
            self.instance,
            self.current.build,
            self.surface.unwrap_or(0),
            state.running,
            state.ms,
            state.count,
            self.current.program.counter,
            json_escape(&self.current.program.source),
            self.fault,
            self.saved.is_some(),
            self.previous.as_ref().map_or(0, |r| r.build)
        )
    }

    fn press(&mut self, index: usize) -> Result<(), String> {
        self.current.verify(self.clock.read(now()))?;
        let mut next = self.clock;
        let result = next
            .press(now(), |s| self.current.invoke(index + 1, s))
            .and_then(|_| {
                if let Some(journal) = &mut self.saved {
                    journal.checkpoint(
                        &mut Esp,
                        self.current.build,
                        next.read(now()).snapshot(),
                    )?;
                }
                self.clock = next;
                Ok::<_, String>(())
            });
        self.fault = result.is_err();
        dirty();
        result
    }

    fn show(&mut self) {
        self.surface = Some(NEXT.fetch_add(1, Ordering::Relaxed));
        dirty();
    }
}

static APPS: Mutex<Vec<App>> = Mutex::new(Vec::new());
static NEXT: AtomicU64 = AtomicU64::new(1);
static DIRTY: AtomicBool = AtomicBool::new(false);
static REV: AtomicU64 = AtomicU64::new(0);
static LAST: AtomicU64 = AtomicU64::new(0);

fn apps() -> MutexGuard<'static, Vec<App>> {
    APPS.lock().unwrap_or_else(|e| e.into_inner())
}
fn now() -> u64 {
    cpu::now_nanos() / 1_000_000
}
fn dirty() {
    DIRTY.store(true, Ordering::Release);
}
pub fn revision() -> u64 {
    REV.load(Ordering::Acquire)
}

pub fn poll() -> bool {
    let t = now();
    let mut changed = DIRTY.swap(false, Ordering::AcqRel);
    if t.saturating_sub(LAST.load(Ordering::Relaxed)) >= 50 {
        LAST.store(t, Ordering::Relaxed);
        changed |= apps()
            .iter()
            .any(|a| a.surface.is_some() && a.clock.read(t).running);
    }
    if changed {
        REV.fetch_add(1, Ordering::Release);
    }
    changed
}

pub struct Candidate {
    name: String,
    program: Program,
    base: Option<u64>,
}

pub fn prepare(
    name: &str,
    append: bool,
    source: &str,
    counter: Option<&str>,
) -> Result<Candidate, String> {
    let list = apps();
    let old = list.iter().find(|a| a.name == name);
    if old.is_none() && list.len() >= SLOTS {
        return Err("four apps already installed".into());
    }
    let mut text = String::new();
    if append {
        let app = old.ok_or("unknown app, use list")?;
        if source.trim().is_empty() {
            return Err("missing additional button".into());
        }
        text.push_str(&app.current.program.source);
        text.push('\n');
    }
    text.push_str(source);
    let label = counter
        .or_else(|| old.map(|a| a.current.program.counter.as_str()))
        .unwrap_or("");
    Ok(Candidate {
        name: name.into(),
        program: Program::parse(name, &text, label)?,
        base: old.map(|a| a.current.build),
    })
}

pub async fn install(id: u64, candidate: Candidate) -> Result<String, String> {
    let source = candidate.program.rust();
    let result = svm::workspace_job(
        "vol0:/boot/vmlinuz-linux-lts",
        "/EFI/cranos/CRANOSBL.CPO",
        Some("vol0:/cranos/slotb_builder.img"),
        768,
        8,
        6_000_000,
        &[(".cmd.sh", BUILD), ("app.rs", source.as_bytes())],
        None,
    )
    .await?;
    if result.arena_bytes_after != 0 {
        return Err("compiler guest still allocated".into());
    }
    let bytes = result
        .out_files
        .into_iter()
        .find(|(name, _)| name == "app.elf")
        .ok_or("missing app.elf")?
        .1;
    if bytes.len() > ELF_MAX {
        return Err("app ELF exceeds 128 KiB".into());
    }
    let plan = elf_loader::parse_and_validate(&bytes)?;
    let mut next = Revision {
        build: id,
        program: candidate.program,
        bytes,
        plan,
        needs_preview: true,
    };
    let mut list = apps();
    let old = list.iter_mut().find(|a| a.name == candidate.name);
    if old.as_ref().map(|a| a.current.build) != candidate.base {
        return Err("app removed or changed during compilation".into());
    }
    let live = old
        .as_ref()
        .map(|a| a.clock.read(now()))
        .unwrap_or_default();
    next.verify(live)?;
    // No mutation before validation. Retain the actual clock including all
    // button presses that arrived while rustc ran.
    let app = if let Some(app) = old {
        if let Some(journal) = &mut app.saved {
            journal.save(
                &mut Esp,
                &app.name,
                app.instance,
                next.image(),
                Some(app.current.image()),
                live.snapshot(),
            )?;
        }
        app.previous = Some(core::mem::replace(&mut app.current, next));
        app.fault = false;
        app
    } else {
        list.push(App {
            name: candidate.name,
            instance: id,
            current: next,
            previous: None,
            clock: Clock::default(),
            surface: None,
            fault: false,
            saved: None,
        });
        list.last_mut().unwrap()
    };
    app.show();
    let report = app.report();
    crate::kprintln!(
        "[rust_app] verified build={} bytes={} arena_bytes_after=0 {}",
        id,
        app.current.bytes.len(),
        report
    );
    Ok(report)
}

pub fn action(action: &str, name: &str, button: &str) -> Result<String, String> {
    let mut list = apps();
    if action == "list" {
        return Ok(format!(
            "[{}]",
            list.iter().map(App::report).collect::<Vec<_>>().join(",")
        ));
    }
    let pos = list
        .iter()
        .position(|a| a.name == name)
        .ok_or("unknown app, use list")?;
    if action == "remove" {
        list[pos].unpin()?;
        list.remove(pos);
        dirty();
        return Ok(format!("removed {name}"));
    }
    let app = &mut list[pos];
    match action {
        "query" => {}
        "open" => {
            app.current.verify(app.clock.read(now()))?;
            app.show();
        }
        "close" => app.hide()?,
        "save" | "pin" => app.save()?,
        "unpin" => app.unpin()?,
        "undo" => app.undo()?,
        "press" => {
            let i = app
                .current
                .program
                .labels
                .iter()
                .position(|s| s.eq_ignore_ascii_case(button))
                .ok_or("unknown button")?;
            app.press(i)?;
        }
        _ => return Err("unknown rust_app action".into()),
    }
    Ok(app.report())
}

enum Control {
    Button(usize),
    Hide,
    Save,
    Undo,
}
fn click(surface: u64, control: Control) {
    if let Some(app) = apps().iter_mut().find(|a| a.surface == Some(surface)) {
        let result = match control {
            Control::Button(i) => app.press(i),
            Control::Hide => app.hide(),
            Control::Save => app.save(),
            Control::Undo => app.undo(),
        };
        app.fault = result.is_err();
        if let Err(e) = result {
            crate::kprintln!("[rust_app] {}: {}", app.name, e);
        }
        dirty();
    }
}

pub fn saved_names() -> Vec<String> {
    apps()
        .iter()
        .filter(|a| a.saved.is_some())
        .map(|a| a.name.clone())
        .collect()
}

#[composable(no_skip)]
pub fn Launcher(accent: Color, revision: u64) {
    let _ = revision;
    let items: Vec<_> = apps()
        .iter()
        .map(|a| (a.name.clone(), a.surface.is_some()))
        .collect();
    for (name, visible) in items {
        DeChip(name.clone(), visible, accent, move || {
            let _ = action("open", &name, "");
        });
    }
}

#[composable]
pub fn Windows(revision: u64) {
    let _ = revision;
    let views: Vec<_> = apps()
        .iter()
        .enumerate()
        .filter_map(|(index, app)| {
            let r = &app.current;
            Some((
                app.surface?,
                index,
                app.name.clone(),
                r.build,
                r.program.labels.clone(),
                r.program.counter.clone(),
                app.clock.read(now()),
                app.fault,
                app.saved.is_some(),
                app.previous.is_some(),
            ))
        })
        .collect();
    for (surface, index, name, build, labels, counter, state, fault, saved, undo) in views {
        cranpose::key(0x5255_5354_0000_0000u64 ^ surface, move || {
            let pos = 88.0 + index as f32 * 36.0;
            let window = rememberWindowStateAt(pos, pos, 516.0, 228.0);
            let cfg = WindowConfig::borderless_for_state(format!("Rust / {name}"), window)
                .with_shadow(true)
                .with_resizable(false)
                .on_close_requested(move || click(surface, Control::Hide));
            let ink = Color::from_rgb_u8(234, 242, 255);
            let dim = Color::from_rgb_u8(153, 177, 208);
            let accent = Color::from_rgb_u8(87, 224, 189);
            let dark = Color::from_rgb_u8(14, 24, 41);
            let title = name.clone();
            let labels = labels.clone();
            let count = if !counter.is_empty() {
                format!("{}   {}", counter, state.count)
            } else if state.count > 0 {
                format!("Count   {}", state.count)
            } else {
                String::new()
            };
            let status = if fault {
                "Action failed"
            } else if state.running {
                "Running"
            } else if state.ms == 0 {
                "Ready"
            } else {
                "Paused"
            };
            Column(
                Modifier::empty()
                    .window(cfg)
                    .size_points(516.0, 228.0)
                    .background(dark)
                    .padding(20.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(13.0)),
                move || {
                    let title = title.clone();
                    Row(
                        Modifier::empty().fill_max_width(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::SpaceBetween)
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            Text(
                                title.clone(),
                                Modifier::empty().weight(1.0).window_drag_area(|| {}, || {}),
                                de_txt(ink, 18.0),
                            );
                            Text(
                                format!("Build {build}"),
                                Modifier::empty().padding_symmetric(14.0, 0.0),
                                de_txt(dim, 12.0),
                            );
                            if undo {
                                crate::desktop_apps::DeBtn("Undo".into(), dark, dim, move || {
                                    click(surface, Control::Undo)
                                });
                            }
                            crate::desktop_apps::DeBtn(
                                if saved { "Saved" } else { "Save" }.into(),
                                dark,
                                accent,
                                move || click(surface, Control::Save),
                            );
                            crate::desktop_apps::DeBtn(
                                "Hide".into(),
                                Color::from_rgb_u8(36, 51, 75),
                                ink,
                                move || click(surface, Control::Hide),
                            );
                        },
                    );
                    Text(state.time(), Modifier::empty(), de_txt(ink, 44.0));
                    let count = count.clone();
                    Row(
                        Modifier::empty().fill_max_width(),
                        RowSpec::default().horizontal_arrangement(LinearArrangement::SpaceBetween),
                        move || {
                            Text(
                                status.to_owned(),
                                Modifier::empty(),
                                de_txt(if state.running { accent } else { dim }, 14.0),
                            );
                            Text(count.clone(), Modifier::empty(), de_txt(ink, 15.0));
                        },
                    );
                    let labels = labels.clone();
                    Row(
                        Modifier::empty().fill_max_width(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(10.0)),
                        move || {
                            for (i, label) in labels.iter().enumerate() {
                                let label = label.clone();
                                let (bg, fg) = if i == 0 {
                                    (accent, dark)
                                } else {
                                    (Color::from_rgb_u8(42, 64, 95), ink)
                                };
                                Button(
                                    Modifier::empty()
                                        .size_points(111.0, 39.0)
                                        .background(bg)
                                        .rounded_corners(8.0)
                                        .padding_symmetric(12.0, 9.0),
                                    ButtonSpec::default(),
                                    move || click(surface, Control::Button(i)),
                                    move || {
                                        Text(label.clone(), Modifier::empty(), de_txt(fg, 14.0));
                                    },
                                );
                            }
                        },
                    );
                },
            );
        });
    }
}
