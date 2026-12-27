//! Launch installed processes. A detached process retains its private pages.
//! Its channel and image belong to one attachment only.
use crate::{
    app_window::{AppWindow, HEADER_H, Limits, first_place},
    applications::Entry,
    cpu, fat32,
    process::Process,
};
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::{
    kernel_audio_acpi_native_hotpath::clamp_native_window_size,
    kernel_dock_native_vr_storage_pass2_hotpath::{
        clamp_native_pointer_pos, native_window_place_step,
    },
    kernel_ui_registry_launcher_hotpath::StackOrSpillList,
    kernel_wifi_pci_naga_tls_hotpath::SmallItemList,
    lifecycle::{Command, Lifecycle},
    scheduler::FrameClock,
    surface::{BUTTON, Binding, Channel, KEY, MOTION, RESIZE, TICK},
    xapian_hwid_hotpath::{NativeMetricsJson, write_native_metrics_json},
};
use cranos_shell::{
    controls::{Action, IconButton},
    icons::Symbol,
};
use cranpose::{prelude::*, rememberWindowStateAt};
use cranpose_ui::{FocusRequester, ImageBitmap, KeyEvent};
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard};

mod documents;

static APPS: Mutex<Vec<App>> = Mutex::new(Vec::new());
static CURSOR: Mutex<cranos_runtime::scheduler::Cursor> =
    Mutex::new(cranos_runtime::scheduler::Cursor::new());
static REV: AtomicU64 = AtomicU64::new(0);
static DRAWN: AtomicU64 = AtomicU64::new(0);
static SAMPLED: AtomicBool = AtomicBool::new(false);
fn apps() -> MutexGuard<'static, Vec<App>> {
    APPS.lock().unwrap_or_else(|e| e.into_inner())
}
pub fn revision() -> u64 {
    REV.load(Ordering::Acquire)
}
fn dirty() {
    REV.fetch_add(1, Ordering::Release);
}

struct View {
    channel: Channel,
    clock: FrameClock,
    opened_ns: u64,
    open_to_frame_ns: Option<u64>,
    window: Option<WindowState>,
    focus_gen: u64,
    sampled: Option<(WindowState, u64)>,
    front: Option<ImageBitmap>,
    width: u32,
    height: u32,
    requested: Option<(u32, u32)>,
}
type Launch = core::pin::Pin<std::boxed::Box<dyn Future<Output = Result<Process, String>> + Send>>;

struct App {
    name: String,
    file: String,
    life: Lifecycle,
    loading: Option<Launch>,
    load_start: u64,
    load_ns: u64,
    load_polls: u64,
    process: Option<Process>,
    view: Option<View>,
    panel: Option<documents::Panel>,
    redraw: bool,
    selection_changed: bool,
    target: Option<Binding>,
    discarded: u64,
}

impl App {
    fn entry(&self) -> Entry {
        Entry {
            name: self.name.clone(),
            status: self.life.status(),
            kind: "Process",
            pinned: true,
            controls: Vec::new(),
        }
    }
    fn close(&mut self) {
        #[cfg(feature = "wgpu-custom")]
        if let Some(surface) = self.life.status().surface {
            crate::wgpu_custom::revoke_surface_shaders(surface);
        }
        self.panel = None;
        self.view = None;
        self.life.detach();
        dirty();
    }
    fn stop(&mut self) {
        let before = crate::process::allocated();
        self.close();
        self.life.stop();
        self.loading = None;
        self.process = None;
        self.target = None;
        self.discarded = 0;
        self.redraw = false;
        self.selection_changed = false;
        let after = crate::process::allocated();
        crate::kprintln!(
            "[process] {} stopped released={} live={}",
            self.file,
            before.saturating_sub(after),
            after
        );
    }
    fn ready(&self) -> bool {
        self.loading.is_some()
            || self.process.as_ref().is_some_and(|p| {
                p.busy()
                    || p.save.has_ended()
                    || self.redraw
                    || self.selection_changed
                    || self
                        .view
                        .as_ref()
                        .is_some_and(|v| v.channel.queued() > 0 || v.clock.ready(cpu::now_nanos()))
            })
    }
    fn advance(&mut self) -> Result<(), String> {
        if let Some(launch) = self.loading.as_mut() {
            use core::task::{Context, Poll, Waker};
            self.load_polls += 1;
            let result = launch
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()));
            self.load_ns = cpu::now_nanos().saturating_sub(self.load_start);
            if let Poll::Ready(result) = result {
                self.loading = None;
                self.process = Some(result?);
            }
            return Ok(());
        }
        let process = self.process.as_mut().ok_or("process stopped")?;
        if !process.busy() {
            let event = if core::mem::take(&mut self.redraw) {
                0
            } else if let Some(event) = process.save.event() {
                event
            } else if core::mem::take(&mut self.selection_changed) {
                cranos_runtime::files::SELECTION_CHANGED
            } else {
                let v = self.view.as_mut().ok_or("input without a window")?;
                if v.channel.queued() > 0 {
                    v.channel.poll(v.channel.id, cpu::now_nanos())
                } else {
                    (TICK as u64) << 48
                }
            };
            self.target = self.view.as_ref().map(|v| v.channel.id);
            process.submit(event);
        }
        let Some((width, height, mut pixels)) = process.advance()? else {
            return Ok(());
        };
        // A view can close and reopen while the user entry is suspended.
        // Finish updating its private state but discard the stale picture.
        let target = self.target.take();
        if let Some(view) = self.view.as_mut()
            && target == Some(view.channel.id)
        {
            let channel = &mut view.channel;
            if !channel.publish(channel.id, width, height, &mut pixels, cpu::now_nanos()) {
                return Err("frame rejected".into());
            }
            let frame = channel.take().ok_or("missing frame")?;
            view.front = Some(
                ImageBitmap::from_rgba8(width, height, frame.pixels)
                    .map_err(|_| "invalid RGBA frame")?,
            );
            view.clock
                .publish(frame.seq, cpu::now_nanos(), process.animate);
            view.width = width;
            view.height = height;
            dirty();
        } else if target.is_some() {
            self.discarded += 1;
        }
        Ok(())
    }
    fn control(&mut self, cmd: Command<'_>) -> Result<Entry, String> {
        self.life.status().validate(cmd)?;
        match cmd {
            Command::Start | Command::Open => {
                let starting = self.process.is_none() && self.loading.is_none();
                if starting {
                    self.load_start = cpu::now_nanos();
                    self.load_ns = 0;
                    self.load_polls = 0;
                    self.loading = Some(std::boxed::Box::pin(Process::launch(self.file.clone())));
                }
                let instance = self.life.start();
                let opening = cmd == Command::Open && self.view.is_none();
                if opening {
                    let surface = self.life.attach();
                    self.view = Some(View {
                        channel: Channel::new(Binding { instance, surface }),
                        clock: FrameClock::default(),
                        opened_ns: if starting {
                            self.load_start
                        } else {
                            cpu::now_nanos()
                        },
                        open_to_frame_ns: None,
                        window: None,
                        focus_gen: 1,
                        sampled: None,
                        front: None,
                        width: 0,
                        height: 0,
                        requested: None,
                    });
                } else if cmd == Command::Open
                    && let Some(view) = self.view.as_mut()
                {
                    view.focus_gen = view.focus_gen.wrapping_add(1);
                    dirty();
                }
                self.redraw |= starting || opening;
            }
            Command::Close { .. } => self.close(),
            Command::Stop { .. } => self.stop(),
            Command::Invoke { .. } => return Err("unknown control".into()),
        }
        Ok(self.entry())
    }
}

pub fn restore() {
    let Ok(data) = fat32::read_file("/esp/EFI/cranos/APPS.TXT", 4097) else {
        return;
    };
    if data.len() > 4096 {
        return;
    }
    let Ok(text) = core::str::from_utf8(&data) else {
        return;
    };
    let mut list = apps();
    for line in text.lines() {
        let Some((file, name)) = line.trim().split_once(' ') else {
            continue;
        };
        if !cranos_runtime::files::valid_filename(file)
            || name.is_empty()
            || name.len() > 32
            || name.chars().any(char::is_control)
            || list.iter().any(|app| app.file == file)
        {
            continue;
        }
        list.push(App {
            name: name.into(),
            file: file.into(),
            life: Lifecycle::register(),
            loading: None,
            load_start: 0,
            load_ns: 0,
            load_polls: 0,
            process: None,
            view: None,
            panel: None,
            redraw: false,
            selection_changed: false,
            target: None,
            discarded: 0,
        });
        if list.len() == 4 {
            break;
        }
    }
    crate::kprintln!("[process] registered {} applications", list.len());
}

pub fn entries() -> Vec<Entry> {
    let list = apps();
    let mut out = Vec::with_capacity(list.len());
    for app in list.iter() {
        out.push(app.entry());
    }
    out
}
pub fn metrics(handle: u64, run: u64) -> Result<String, String> {
    let list = apps();
    let app = list
        .iter()
        .find(|app| app.life.status().handle == handle)
        .ok_or("unknown process handle")?;
    if app.life.status().run != Some(run) {
        return Err("retired process".into());
    }
    let empty_stats = crate::process::Stats::default();
    let s = app.process.as_ref().map_or(&empty_stats, |p| &p.stats);
    let published = app.view.as_ref().map_or(0, |v| v.channel.frames);
    let open_to_frame_ns = app.view.as_ref().and_then(|v| v.open_to_frame_ns);
    let empty = FrameClock::default();
    let clock = app.view.as_ref().map_or(&empty, |v| &v.clock);
    let (width, height) = app.view.as_ref().map_or((0, 0), |v| (v.width, v.height));
    let mut out = String::with_capacity(384);
    write_native_metrics_json(
        &mut out,
        &NativeMetricsJson {
            width,
            height,
            turns: s.turns,
            first_turn_ns: s.first_turn_ns,
            last_turn_ns: s.last_turn_ns,
            yields: s.yields,
            frames: s.frames,
            published,
            presented: clock.presented,
            missed: clock.missed,
            max_gap_ns: clock.max_gap_ns,
            replaced: clock.replaced,
            discarded: app.discarded,
            pending: app.ready(),
            cpu_ns: s.cpu_ns,
            longest_ns: s.longest_ns,
            service_ns: s.service_ns,
            io_ns: s.io_ns,
            io_polls: s.io_polls,
            waiting_for_io: app.process.as_ref().is_some_and(Process::waiting_for_io),
            loading: app.loading.is_some(),
            load_ns: app.load_ns,
            open_to_frame_ns,
            load_polls: app.load_polls,
        },
    );
    Ok(out)
}

pub fn dispatch(handle: u64, cmd: Command<'_>) -> Option<Result<Entry, String>> {
    let mut list = apps();
    let app = list.iter_mut().find(|a| a.life.status().handle == handle)?;
    Some(app.control(cmd))
}

pub fn window_state(handle: u64) -> Option<WindowState> {
    apps()
        .iter()
        .find(|a| a.life.status().handle == handle)
        .and_then(|a| a.view.as_ref())
        .and_then(|v| v.window)
}

/// Surface ID of the app window with this state.
pub fn surface_of(state: WindowState) -> Option<u64> {
    apps()
        .iter()
        .filter_map(|a| a.view.as_ref())
        .find(|v| v.window == Some(state))
        .map(|v| v.channel.id.surface)
}

fn bind_window(id: Binding, window: WindowState) {
    if let Some(v) = apps()
        .iter_mut()
        .filter_map(|a| a.view.as_mut())
        .find(|v| v.channel.id == id)
        && v.window != Some(window)
    {
        v.window = Some(window);
    }
}

// Give the compositor a turn between user slices, including on startup.
pub fn poll() -> bool {
    let mut list = apps();
    documents::poll(&mut list);
    for process in list.iter_mut().filter_map(|app| app.process.as_mut()) {
        process.save.step();
    }
    let next = CURSOR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .next(list.len(), |i| list[i].ready());
    if let Some(index) = next {
        let app = &mut list[index];
        if let Err(err) = app.advance() {
            crate::kprintln!("[process] {} {}", app.file, err);
            app.stop();
        }
    }
    let rev = revision();
    DRAWN.swap(rev, Ordering::AcqRel) != rev
}

// Only a draw of this exact image in this view can acknowledge the frame.
// Another window can have the same title or cause unrelated desktop damage.
fn sampled(id: Binding, window: WindowState, seq: u64) {
    if let Some(v) = apps()
        .iter_mut()
        .filter_map(|a| a.view.as_mut())
        .find(|v| v.channel.id == id)
    {
        v.sampled = Some((window, seq));
        SAMPLED.store(true, Ordering::Release);
    }
}

/// Counts the sampled frames of the windows in `visible` as presented. The caller has put the
/// pixels of each visible window on the screen. A frame with the pixels of the frame before it
/// needs no new composition, so it is on the screen too.
pub fn shown(visible: impl Iterator<Item = WindowState>) {
    if !SAMPLED.swap(false, Ordering::AcqRel) {
        return;
    }
    let now = cpu::now_nanos();
    let mut visible_windows: SmallItemList<WindowState, 16> = SmallItemList::new();
    for w in visible {
        visible_windows.push(w);
    }
    for v in apps().iter_mut().filter_map(|a| a.view.as_mut()) {
        let Some((window, seq)) = v.sampled else {
            continue;
        };
        if !visible_windows.iter().any(|&w| w == window) {
            // The window is minimized or on another workspace.
            SAMPLED.store(true, Ordering::Release);
            continue;
        }
        v.sampled = None;
        v.clock.present(seq, now);
        if v.open_to_frame_ns.is_none() && v.clock.presented > 0 {
            v.open_to_frame_ns = now.checked_sub(v.opened_ns);
            crate::boot_trace::record_first_app_pixel();
        }
    }
}

fn send_key(id: Binding, key: &KeyEvent) -> bool {
    let Some((scalar, bits)) = cranos_window::encode(key) else {
        return false;
    };
    let mut list = apps();
    let Some(v) = list
        .iter_mut()
        .filter_map(|a| a.view.as_mut())
        .find(|v| v.channel.id == id)
    else {
        return false;
    };
    v.channel.push(id, KEY, scalar, bits, cpu::now_nanos())
}

fn resize(id: Binding, w: f32, h: f32) {
    let mut list = apps();
    let Some(v) = list
        .iter_mut()
        .filter_map(|a| a.view.as_mut())
        .find(|v| v.channel.id == id)
    else {
        return;
    };
    let size = clamp_native_window_size(w, h, HEADER_H);
    if v.requested.unwrap_or((v.width, v.height)) != size {
        v.requested = Some(size);
        v.channel.push(id, RESIZE, size.0, size.1, cpu::now_nanos());
        dirty();
    }
}

fn pointer(id: Binding, kind: PointerEventKind, pos: Point) {
    let mut list = apps();
    let Some(v) = list
        .iter_mut()
        .filter_map(|a| a.view.as_mut())
        .find(|v| v.channel.id == id)
    else {
        return;
    };
    let pressed = match kind {
        PointerEventKind::Down => Some(1),
        PointerEventKind::Up | PointerEventKind::Cancel => Some(0),
        PointerEventKind::Move => None,
        _ => return,
    };
    let Some((px, py)) = clamp_native_pointer_pos(pos.x, pos.y, v.width, v.height) else {
        return;
    };
    let now = cpu::now_nanos();
    v.channel.push(id, MOTION, px, py, now);
    if let Some(down) = pressed {
        v.channel.push(id, BUTTON, 272, down, now);
    }
}

struct NativeWindowSnapshot {
    index: usize,
    adaptive: bool,
    has_files: bool,
    handle: u64,
    name: String,
    id: Binding,
    focus_gen: u64,
    w: f32,
    h: f32,
    image: ImageBitmap,
    seq: u64,
}

#[derive(Clone)]
struct CachedNativeCallbacks {
    key: (u64, Binding),
    on_close: Action,
    on_resized: Rc<dyn Fn(f32, f32)>,
}

#[composable(no_skip)]
pub fn Windows(revision: u64, front: Option<WindowState>) {
    let _ = revision;
    let mut snapshots: StackOrSpillList<NativeWindowSnapshot, 8> = StackOrSpillList::new();
    {
        let list = apps();
        for (n, app) in list.iter().enumerate() {
            let (Some(process), Some(v)) = (app.process.as_ref(), app.view.as_ref()) else {
                continue;
            };
            let Some(front_img) = v.front.clone() else {
                continue;
            };
            let (width, height) = v.requested.unwrap_or((v.width, v.height));
            snapshots.push(NativeWindowSnapshot {
                index: n,
                adaptive: process.adaptive,
                has_files: process.services.files.is_ok(),
                handle: app.life.status().handle,
                name: app.name.clone(),
                id: v.channel.id,
                focus_gen: v.focus_gen,
                w: width as f32,
                h: height as f32,
                image: front_img,
                seq: v.channel.frames,
            });
        }
    }
    for snap in snapshots {
        let NativeWindowSnapshot {
            index,
            adaptive,
            has_files,
            handle,
            name,
            id,
            focus_gen,
            w,
            h,
            image,
            seq,
        } = snap;
        cranpose::key(0x5052_4f43_0000_0000u64 ^ id.surface, move || {
            let place = first_place(native_window_place_step(index), w, h + HEADER_H);
            let state = rememberWindowStateAt(place.x, place.y, w, h + HEADER_H);
            bind_window(id, state);
            let focus = remember(FocusRequester::new).with(Clone::clone);
            let last_focus = remember(|| Cell::new(0u64));
            if adaptive && last_focus.with(Cell::get) != focus_gen {
                last_focus.with(|c| c.set(focus_gen));
                let _ = focus.request_focus();
            }
            let cb_cache = remember(|| {
                std::cell::RefCell::new(CachedNativeCallbacks {
                    key: (handle, id),
                    on_close: Action::new(move || {
                        let _ = dispatch(
                            handle,
                            Command::Close {
                                run: id.instance,
                                surface: id.surface,
                            },
                        );
                    }),
                    on_resized: Rc::new(move |w, h| resize(id, w, h)),
                })
            });
            let (on_close, on_resized) = cb_cache.with(|cell| {
                let mut cb = cell.borrow_mut();
                if cb.key != (handle, id) {
                    cb.key = (handle, id);
                    cb.on_close = Action::new(move || {
                        let _ = dispatch(
                            handle,
                            Command::Close {
                                run: id.instance,
                                surface: id.surface,
                            },
                        );
                    });
                    cb.on_resized = Rc::new(move |w, h| resize(id, w, h));
                }
                (cb.on_close.clone(), Rc::clone(&cb.on_resized))
            });
            let window = AppWindow {
                id: name.clone(),
                title: name,
                detail: String::new(),
                state,
                active: front == Some(state),
                limits: adaptive.then_some(Limits {
                    min: Size::new(300., 120. + HEADER_H),
                    max: Size::new(1920., 1080. + HEADER_H),
                }),
                on_close,
                on_resized,
                inset: 96.,
            };
            AppWindow(
                window,
                Modifier::empty().on_preview_key_event(move |key| adaptive && send_key(id, key)),
                move || {
                    if has_files {
                        IconButton(
                            "app:files".into(),
                            "Files".into(),
                            Symbol::Folder,
                            false,
                            true,
                            move || documents::open(id),
                        );
                    }
                    IconButton(
                        "app:stop".into(),
                        "Stop".into(),
                        Symbol::Power,
                        false,
                        true,
                        move || {
                            let _ = dispatch(handle, Command::Stop { run: id.instance });
                        },
                    );
                },
                move || {
                    let pixels = image.clone();
                    let target = if adaptive {
                        Modifier::empty().focus_requester(&focus).focus_target()
                    } else {
                        Modifier::empty()
                    };
                    let click_focus = focus.clone();
                    Box(
                        target
                            .test_tag("app:view")
                            .size_points(w, h)
                            .clip_to_bounds()
                            .draw_behind(move |scope| {
                                scope.draw_image(pixels.clone());
                                sampled(id, state, seq);
                            })
                            .pointer_input(id.surface, move |scope| {
                                let focus = click_focus.clone();
                                async move {
                                    scope
                                        .await_pointer_event_scope(|events| async move {
                                            loop {
                                                let event = events.await_pointer_event().await;
                                                if adaptive && event.kind == PointerEventKind::Down
                                                {
                                                    let _ = focus.request_focus();
                                                }
                                                pointer(id, event.kind, event.position);
                                            }
                                        })
                                        .await;
                                }
                            }),
                        BoxSpec::default(),
                        || {},
                    );
                },
            );
        });
    }
    documents::Picker(revision, front);
}
