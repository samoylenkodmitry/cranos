//! Generated button apps. The Linux workspace is disposable. The active ELF
//! and clock belong to the desktop and survive a new build or model unload.
use crate::applications::Entry;
use crate::{
    app_window::{AppWindow, first_place},
    build_service, cpu, elf_loader, sandbox,
};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::application::{Content, Package, Session};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    assign_opt_string_reusing_capacity, take_named_output_bytes,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    write_app_open_tag_into, write_removed_app_msg_into, write_rust_app_build_detail_into,
    write_rust_app_window_id_into,
};
use cranos_runtime::kernel_services_hotpath::{
    InteractiveAppReportView, write_interactive_app_report_into,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::{
    StackOrSpillList, append_debug_str_into,
};
use cranos_runtime::lifecycle::{Command, Lifecycle};
use cranos_runtime::saved_apps::{Disk, ELF_MAX, Image, Journal, Rollback, SLOTS};
use cranos_shell::controls::{Action, ButtonKind, PushButton, ToggleButton};
use cranos_shell::theme::{palette, radius, size, space, text};
use cranpose::{BasicTextField, TextFieldState, prelude::*, rememberWindowStateAt};
use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard};

const BUILD: &[u8] = include_bytes!("../../../scripts/build_rust_app.sh");

struct Revision {
    build: u64,
    program: Package,
    labels: Arc<[String]>,
    bytes: Vec<u8>,
    plan: elf_loader::LoadedElfPlan,
    needs_preview: bool,
}

impl Revision {
    fn image(&self) -> Image<'_> {
        Image {
            build: self.build,
            source: &self.program.source,
            metadata: self.program.metadata(),
            elf: &self.bytes,
        }
    }

    fn verify(&mut self, session: &Session) -> Result<(), String> {
        if self.needs_preview {
            self.program.preview(session, now(), &mut |args, buffer| {
                self.invoke(args, buffer)
            })?;
            self.needs_preview = false;
        }
        Ok(())
    }

    fn invoke(&self, args: [u64; 4], buffer: &mut [u8]) -> Result<u64, String> {
        sandbox::exec_with_exchange(&self.bytes, &self.plan, args, buffer, 10)
            .map(|run| run.rax)
            .map_err(|e| {
                let mut msg = String::with_capacity(32);
                append_debug_str_into(&mut msg, &e);
                msg
            })
    }
}

struct App {
    name: String,
    instance: u64,
    current: Revision,
    previous: Option<Revision>,
    session: Session,
    previous_state: Option<Session>,
    draft: Option<String>,
    life: Lifecycle,
    fault: bool,
    saved: Option<Journal>,
    window: Option<WindowState>,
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
        crate::fat32::save(path, bytes)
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
        let loaded = Journal::recover(&Esp, slot, Session::restore, |name, image, session| {
            let program = Package::parse(name, image.source, image.metadata)?;
            program.check(session)?;
            let build = image.build;
            let bytes = image.elf.to_vec();
            let plan =
                elf_loader::parse_and_validate(&bytes).map_err(|_| "invalid app executable")?;
            let labels = Arc::<[String]>::from(program.labels());
            Ok(Revision {
                build,
                program,
                labels,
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
                build_service::reserve_build_ids(high);
                crate::kprintln!(
                    "[rust_app] restored {} build={} schema={}",
                    app.name,
                    app.current.build,
                    app.state.schema()
                );
                list.push(App {
                    name: app.name,
                    instance: app.instance,
                    current: app.current,
                    previous: app.previous,
                    session: app.state,
                    previous_state: app.previous_state,
                    draft: None,
                    life: Lifecycle::register(),
                    fault: false,
                    saved: Some(journal),
                    window: None,
                });
            }
            Err(e) => crate::kprintln!("[rust_app] skipped slot {}: {}", slot, e),
        }
    }
    if !list.is_empty() {
        HAS_ANY.store(true, Ordering::Release);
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
    fn entry(&self) -> Entry {
        Entry {
            name: self.name.clone(),
            status: self.life.status(),
            kind: "Native",
            controls: self.current.program.labels().to_vec(),
            pinned: self.saved.is_some(),
        }
    }

    fn control(&mut self, cmd: Command<'_>) -> Result<(), String> {
        self.life.status().validate(cmd)?;
        match cmd {
            Command::Start | Command::Open => {
                self.current.verify(&self.session)?;
                self.life.start();
                if cmd == Command::Open {
                    self.life.attach();
                }
                dirty();
            }
            Command::Close { .. } => self.hide()?,
            Command::Invoke { control, input, .. } => self.invoke_control(control, input)?,
            Command::Stop { .. } => {
                if self.draft.is_some() {
                    return Err("finish the pending edit in the window".into());
                }
                let saved = self.session.snapshot(now());
                let frozen = Session::restore(&saved)?;
                if let Some(journal) = &mut self.saved {
                    journal.checkpoint(&mut Esp, self.current.build, saved)?;
                }
                self.session = frozen;
                self.window = None;
                self.life.stop();
                dirty();
            }
        }
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<(), String> {
        if let Some(journal) = &mut self.saved {
            journal.checkpoint(&mut Esp, self.current.build, self.session.snapshot(now()))?;
        }
        Ok(())
    }

    fn save(&mut self) -> Result<(), String> {
        if self.draft.is_some() {
            return Err("apply or revert the draft before saving".into());
        }
        if self.saved.is_some() {
            return self.checkpoint();
        }
        let mut slots = free();
        let slot = slots
            .last_mut()
            .ok_or("no writable app slot on EFI partition")?;
        slot.publish(
            &mut Esp,
            &self.name,
            self.instance,
            self.current.image(),
            self.previous.as_ref().map(|rev| Rollback {
                image: rev.image(),
                separate: self.previous_state.as_ref().map(|s| s.snapshot(now())),
            }),
            self.session.snapshot(now()),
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
        if self.previous_state.is_some() && self.draft.is_some() {
            return Err("finish the pending edit before rollback".into());
        }
        let state = self.previous_state.as_ref().unwrap_or(&self.session);
        let previous = self.previous.as_mut().ok_or("no previous build")?;
        previous.verify(state)?;
        if let Some(journal) = &mut self.saved {
            journal.checkpoint(&mut Esp, previous.build, state.snapshot(now()))?;
        }
        if let Some(other) = &mut self.previous_state {
            core::mem::swap(&mut self.session, other);
        }
        core::mem::swap(&mut self.current, previous);
        self.fault = false;
        self.show();
        Ok(())
    }

    fn hide(&mut self) -> Result<(), String> {
        self.checkpoint()?;
        #[cfg(feature = "wgpu-custom")]
        if let Some(surface) = self.life.status().surface {
            crate::wgpu_custom::revoke_surface_shaders(surface);
        }
        self.window = None;
        self.life.detach();
        dirty();
        Ok(())
    }

    fn write_report_into(&self, now_ms: u64, out: &mut String) {
        write_interactive_app_report_into(
            &InteractiveAppReportView {
                name: &self.name,
                instance: self.instance,
                build_id: self.current.build,
                surface: self.life.status().surface.unwrap_or(0),
                draft: self.draft.is_some(),
                session: &self.session,
                now_ms,
                metadata: self.current.program.metadata(),
                source: &self.current.program.source,
                fault: self.fault,
                saved: self.saved.is_some(),
                undo_build_id: self.previous.as_ref().map_or(0, |r| r.build),
            },
            out,
        );
    }

    fn report(&self) -> String {
        let mut out = String::with_capacity(
            160 + self.name.len()
                + self.current.program.metadata().len()
                + self.current.program.source.len(),
        );
        self.write_report_into(now(), &mut out);
        out
    }

    fn press(&mut self, index: usize, input: Option<&str>) -> Result<(), String> {
        self.current.verify(&self.session)?;
        let result = self
            .current
            .program
            .press(&self.session, now(), index, input, &mut |args, buffer| {
                self.current.invoke(args, buffer)
            })
            .and_then(|next| {
                if let Some(journal) = &mut self.saved {
                    journal.checkpoint(&mut Esp, self.current.build, next.snapshot(now()))?;
                }
                self.life.start();
                self.session = next;
                self.draft = None;
                Ok(())
            });
        self.fault = result.is_err();
        dirty();
        result
    }

    fn invoke_control(&mut self, button: &str, input: Option<&str>) -> Result<(), String> {
        let i = self
            .current
            .program
            .labels()
            .iter()
            .position(|s| s.eq_ignore_ascii_case(button))
            .ok_or("unknown control")?;
        if self.draft.is_some() {
            return Err("finish the pending edit in the window".into());
        }
        self.press(i, input)?;
        if self.session.input().is_some() && self.life.status().surface.is_some() {
            self.show();
        }
        Ok(())
    }

    fn show(&mut self) {
        self.life.detach();
        self.life.attach();
        dirty();
    }
}

static APPS: Mutex<Vec<App>> = Mutex::new(Vec::new());
static HAS_ANY: AtomicBool = AtomicBool::new(false);
static HAS_VISIBLE: AtomicBool = AtomicBool::new(false);
static DIRTY: AtomicBool = AtomicBool::new(false);
static REV: AtomicU64 = AtomicU64::new(0);
static LAST: AtomicU64 = AtomicU64::new(0);

fn sync_visible(list: &[App]) {
    HAS_ANY.store(!list.is_empty(), Ordering::Release);
    HAS_VISIBLE.store(
        list.iter().any(|a| a.life.status().surface.is_some()),
        Ordering::Release,
    );
}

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
    if HAS_VISIBLE.load(Ordering::Acquire) && t.saturating_sub(LAST.load(Ordering::Relaxed)) >= 50 {
        LAST.store(t, Ordering::Relaxed);
        changed |= apps()
            .iter()
            .any(|a| a.life.status().surface.is_some() && a.session.ticking(t));
    }
    if changed {
        REV.fetch_add(1, Ordering::Release);
    }
    changed
}

pub struct Candidate {
    name: String,
    program: Package,
    base: Option<(u64, Option<u64>)>,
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
    let text: alloc::borrow::Cow<'_, str> = if append {
        let app = old.ok_or("unknown app, use list")?;
        if source.trim().is_empty() {
            return Err("missing additional button".into());
        }
        let mut buf = String::with_capacity(app.current.program.source.len() + 1 + source.len());
        buf.push_str(&app.current.program.source);
        buf.push('\n');
        buf.push_str(source);
        alloc::borrow::Cow::Owned(buf)
    } else {
        alloc::borrow::Cow::Borrowed(source)
    };
    let label = counter
        .or_else(|| old.map(|a| a.current.program.metadata()))
        .unwrap_or("");
    let program = Package::parse(name, &text, label)?;
    if let Some(app) = old {
        program.check_upgrade(&app.session, app.draft.is_some())?;
    }
    Ok(Candidate {
        name: name.into(),
        program,
        base: old.map(|a| (a.current.build, a.life.status().run)),
    })
}

pub async fn install(
    id: u64,
    backend: cranos_runtime::builder::BuildBackend,
    candidate: Candidate,
) -> Result<String, String> {
    let source = candidate.program.rust();
    let linux_files = [(".cmd.sh", BUILD), ("app.rs", source.as_bytes())];
    let native_files = [("app.rs", source.as_bytes())];
    let files: &[(&str, &[u8])] = match backend {
        cranos_runtime::builder::BuildBackend::LinuxGuest => &linux_files,
        cranos_runtime::builder::BuildBackend::NativeProcess => &native_files,
    };
    let mut result =
        build_service::run_workspace(build_service::WorkspaceRequest::sandbox_app(backend, files))
            .await?;
    // The SVM runner has verified this guest's lease. Other applications
    // may still hold independent arena reservations.
    let bytes =
        take_named_output_bytes(&mut result.out_files, "app.elf").map_err(|_| "missing app.elf")?;
    if bytes.len() > ELF_MAX {
        return Err("app ELF exceeds 128 KiB".into());
    }
    let plan = elf_loader::parse_and_validate(&bytes)?;
    let labels = Arc::<[String]>::from(candidate.program.labels());
    let mut next = Revision {
        build: id,
        program: candidate.program,
        labels,
        bytes,
        plan,
        needs_preview: true,
    };
    let mut list = apps();
    let old = list.iter_mut().find(|a| a.name == candidate.name);
    if old.as_ref().map(|a| (a.current.build, a.life.status().run)) != candidate.base {
        return Err("app removed or changed during compilation".into());
    }
    let live = match old.as_ref() {
        Some(a) => next
            .program
            .upgrade(&a.session, a.draft.is_some(), &mut |args, buffer| {
                next.invoke(args, buffer)
            })?,
        None => next.program.initial(),
    };
    next.verify(&live)?;
    // No mutation before validation. Retain the actual state including all
    // button presses that arrived while rustc ran.
    let app = if let Some(app) = old {
        let separate = (live.schema() != app.session.schema()).then(|| app.session.clone());
        if let Some(journal) = &mut app.saved {
            journal.publish(
                &mut Esp,
                &app.name,
                app.instance,
                next.image(),
                Some(Rollback {
                    image: app.current.image(),
                    separate: separate.as_ref().map(|s| s.snapshot(now())),
                }),
                live.snapshot(now()),
            )?;
        }
        app.previous_state = separate;
        app.session = live;
        app.previous = Some(core::mem::replace(&mut app.current, next));
        app.fault = false;
        app
    } else {
        list.push(App {
            name: candidate.name,
            instance: id,
            current: next,
            previous: None,
            session: live,
            previous_state: None,
            draft: None,
            life: Lifecycle::register(),
            fault: false,
            saved: None,
            window: None,
        });
        list.last_mut().unwrap()
    };
    app.show();
    let report = app.report();
    let elf_bytes = app.current.bytes.len();
    sync_visible(&list);
    crate::kprintln!(
        "[rust_app] verified build={} bytes={} arena_bytes_after={}",
        id,
        elf_bytes,
        result.arena_bytes_after
    );
    Ok(report)
}

pub fn action_with_input(
    action: &str,
    name: &str,
    button: &str,
    input: Option<&str>,
) -> Result<String, String> {
    let mut list = apps();
    if action == "list" {
        let t = now();
        let mut out = String::with_capacity(2 + list.len() * 256);
        out.push('[');
        for (idx, app) in list.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            app.write_report_into(t, &mut out);
        }
        out.push(']');
        return Ok(out);
    }
    let pos = list
        .iter()
        .position(|a| a.name == name)
        .ok_or("unknown app, use list")?;
    if action == "remove" {
        if list[pos].draft.is_some() {
            return Err("finish the pending edit in the window".into());
        }
        list[pos].unpin()?;
        list.remove(pos);
        sync_visible(&list);
        dirty();
        let mut msg = String::with_capacity(8 + name.len());
        write_removed_app_msg_into(&mut msg, name);
        return Ok(msg);
    }
    let app = &mut list[pos];
    match action {
        "query" => {}
        "open" => app.control(Command::Open)?,
        "close" => app.hide()?,
        "save" | "pin" => app.save()?,
        "unpin" => app.unpin()?,
        "undo" => app.undo()?,
        "press" => app.invoke_control(button, input)?,
        _ => return Err("unknown rust_app action".into()),
    }
    let report = app.report();
    sync_visible(&list);
    Ok(report)
}

enum Control {
    Button(usize, Option<TextFieldState>),
    Hide,
    Save,
    Undo,
}
fn draft_changed(surface: u64, text: &str) {
    let mut list = apps();
    let Some(app) = list
        .iter_mut()
        .find(|app| app.life.status().surface == Some(surface))
    else {
        return;
    };
    if app.session.input() == Some(text) {
        app.draft = None;
    } else {
        assign_opt_string_reusing_capacity(&mut app.draft, text);
    }
    app.fault = false;
    dirty();
}

fn click(surface: u64, control: Control) {
    let mut list = apps();
    let Some(app) = list
        .iter_mut()
        .find(|a| a.life.status().surface == Some(surface))
    else {
        return;
    };
    let mut replace = None;
    let result = match control {
        Control::Button(i, editor) => {
            let input = editor.as_ref().map(|e| e.text());
            let result = app.press(i, input.as_deref());
            if result.is_ok()
                && let Some(editor) = editor
                && let Some(value) = app.session.input()
                && Some(value) != input.as_deref()
            {
                replace = Some((editor, String::from(value)));
            }
            result
        }
        Control::Hide => app.hide(),
        Control::Save => app.save(),
        Control::Undo => app.undo(),
    };
    app.fault = result.is_err();
    if let Err(e) = result {
        crate::kprintln!("[rust_app] {}: {}", app.name, e);
    }
    sync_visible(&list);
    // Updating the editor triggers its listener synchronously.
    drop(list);
    if let Some((editor, value)) = replace {
        editor.set_text(value);
    }
    dirty();
}

pub fn entries() -> Vec<Entry> {
    if !HAS_ANY.load(Ordering::Acquire) {
        return Vec::new();
    }
    let list = apps();
    let mut out = Vec::with_capacity(list.len());
    for app in list.iter() {
        out.push(app.entry());
    }
    out
}

fn launcher_items() -> StackOrSpillList<(u64, String, bool), SLOTS> {
    let mut out = StackOrSpillList::new();
    if !HAS_ANY.load(Ordering::Acquire) {
        return out;
    }
    let list = apps();
    for app in list.iter() {
        let status = app.life.status();
        out.push((status.handle, app.name.clone(), status.surface.is_some()));
    }
    out
}

pub fn dispatch(handle: u64, cmd: Command<'_>) -> Option<Result<Entry, String>> {
    let mut list = apps();
    let pos = list.iter().position(|a| a.life.status().handle == handle)?;
    let res = list[pos].control(cmd).map(|()| list[pos].entry());
    sync_visible(&list);
    Some(res)
}

pub fn window_state(handle: u64) -> Option<WindowState> {
    apps()
        .iter()
        .find(|a| a.life.status().handle == handle && a.life.status().surface.is_some())
        .and_then(|a| a.window)
}

/// Surface ID of the app window with this state.
pub fn surface_of(state: WindowState) -> Option<u64> {
    apps()
        .iter()
        .filter(|a| a.window == Some(state))
        .find_map(|a| a.life.status().surface)
}

fn bind_window(surface: u64, window: WindowState) {
    if let Some(app) = apps()
        .iter_mut()
        .find(|a| a.life.status().surface == Some(surface))
        && app.window != Some(window)
    {
        app.window = Some(window);
    }
}

#[composable(no_skip)]
pub fn Launcher(revision: u64) {
    let _ = revision;
    let mut items = launcher_items();
    if items.is_empty() {
        return;
    }
    items.drain_each(|(handle, name, active)| {
        let mut tag = String::with_capacity(28);
        write_app_open_tag_into(&mut tag, handle);
        ToggleButton(tag, name, active, move || {
            let _ = crate::applications::open(handle);
        });
    });
}

#[composable]
pub fn Windows(revision: u64, front: Option<WindowState>) {
    let _ = revision;
    if !HAS_VISIBLE.load(Ordering::Acquire) {
        return;
    }
    let mut views = StackOrSpillList::<_, SLOTS>::new();
    let now_ms = now();
    {
        let guard = apps();
        for (index, app) in guard.iter().enumerate() {
            let Some(surface) = app.life.status().surface else {
                continue;
            };
            let r = &app.current;
            let view = app.session.view(now_ms, r.program.metadata());
            let pending = app.draft.is_some();
            let draft = if matches!(view.content, Content::Input(_)) {
                app.draft.clone()
            } else {
                None
            };
            views.push((
                surface,
                index,
                app.name.clone(),
                r.build,
                Arc::clone(&r.labels),
                view,
                pending,
                draft,
                app.fault,
                app.saved.is_some(),
                app.previous.is_some(),
            ));
        }
    }
    views.drain_each(
        |(surface, index, name, build, labels, view, pending, draft, fault, saved, undo)| {
            cranpose::key(0x5255_5354_0000_0000u64 ^ surface, move || {
                let is_input = matches!(view.content, Content::Input(_));
                let height = if is_input { 308.0 } else { 228.0 };
                let place = first_place(88.0 + index as f32 * 36.0, 516.0, height);
                let window = rememberWindowStateAt(place.x, place.y, 516.0, height);
                bind_window(surface, window);
                let count = Rc::new(view.detail);
                let status = if fault {
                    "Action failed"
                } else if pending {
                    "Unsaved draft"
                } else {
                    view.status
                };
                let save_label = if is_input {
                    if saved { "Pinned" } else { "Pin" }
                } else if saved {
                    "Saved"
                } else {
                    "Save"
                };
                let active = view.active;
                let (editor, display) = match view.content {
                    Content::Input(text) => {
                        let initial = draft.unwrap_or(text);
                        let field = remember(move || {
                            let state = TextFieldState::new(initial);
                            state.add_listener(move |value| draft_changed(surface, &value.text));
                            state
                        })
                        .with(|v| *v);
                        (Some(field), None)
                    }
                    Content::Display(text) => (None, Some(Rc::new(text))),
                };
                let mut id = String::with_capacity(7 + name.len());
                write_rust_app_window_id_into(&mut id, &name);
                let mut detail = String::with_capacity(26);
                write_rust_app_build_detail_into(&mut detail, build);
                let frame = AppWindow {
                    id,
                    title: name,
                    detail,
                    state: window,
                    active: front == Some(window),
                    limits: None,
                    on_close: Action::new(move || click(surface, Control::Hide)),
                    on_resized: Rc::new(|_, _| {}),
                    inset: 128.0,
                };
                AppWindow(
                    frame,
                    Modifier::empty(),
                    move || {
                        if undo {
                            PushButton(
                                String::new(),
                                "Undo".into(),
                                ButtonKind::Normal,
                                true,
                                move || {
                                    click(surface, Control::Undo);
                                },
                            );
                        }
                        PushButton(
                            String::new(),
                            save_label.into(),
                            ButtonKind::Normal,
                            true,
                            move || {
                                click(surface, Control::Save);
                            },
                        );
                    },
                    move || {
                        let display = display.clone();
                        let (count, labels) = (Rc::clone(&count), Arc::clone(&labels));
                        Column(
                            Modifier::empty().fill_max_size().padding(space::L),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(space::M)),
                            move || {
                                let p = palette();
                                if let Some(editor) = editor {
                                    BasicTextField(
                                        editor,
                                        Modifier::empty()
                                            .test_tag("app:input")
                                            .fill_max_width()
                                            .height(124.0)
                                            .background(p.field)
                                            .rounded_corners(radius::CONTROL)
                                            .border(
                                                1.0,
                                                p.outline,
                                                RoundedCornerShape::uniform(radius::CONTROL),
                                            )
                                            .padding(10.0),
                                        text(p.label, 18.0),
                                    );
                                } else if let Some(display) = &display {
                                    Text(
                                        (**display).clone(),
                                        Modifier::empty(),
                                        text(p.label, 44.0),
                                    );
                                }
                                let count = Rc::clone(&count);
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween),
                                    move || {
                                        Text(
                                            status,
                                            Modifier::empty(),
                                            text(
                                                if active { p.green } else { p.label_secondary },
                                                size::BODY,
                                            ),
                                        );
                                        Text(
                                            (*count).clone(),
                                            Modifier::empty(),
                                            text(p.label, size::BODY),
                                        );
                                    },
                                );
                                let labels = Arc::clone(&labels);
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(10.0)),
                                    move || {
                                        for (i, label) in labels.iter().enumerate() {
                                            let kind = if i == 0 {
                                                ButtonKind::Primary
                                            } else {
                                                ButtonKind::Normal
                                            };
                                            PushButton(
                                                String::new(),
                                                label.clone(),
                                                kind,
                                                true,
                                                move || {
                                                    click(surface, Control::Button(i, editor));
                                                },
                                            );
                                        }
                                    },
                                );
                            },
                        );
                    },
                );
            });
        },
    );
}
