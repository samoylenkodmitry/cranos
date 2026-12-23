//! Launch installed processes. A detached process retains its private pages.
//! Its channel and image belong to one attachment only.
use crate::{
    applications::Entry,
    cpu,
    desktop_apps::{DeBtn, DeTagBtn, de_txt},
    fat32,
    process::Process,
};
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::{
    lifecycle::{Command, Lifecycle},
    scheduler::FrameClock,
    surface::{BUTTON, Binding, Channel, KEY, MOTION, RESIZE, TICK},
};
use cranpose::WindowResizeDirection;
use cranpose::{WindowConfig, WindowModifierExt, prelude::*, rememberWindowStateAt};
use cranpose_ui::{FocusRequester, ImageBitmap, KeyEvent};
use std::sync::{Mutex, MutexGuard};

mod documents;

static APPS: Mutex<Vec<App>> = Mutex::new(Vec::new());
static CURSOR: Mutex<cranos_runtime::scheduler::Cursor> =
    Mutex::new(cranos_runtime::scheduler::Cursor::new());
static REV: AtomicU64 = AtomicU64::new(0);
static DRAWN: AtomicU64 = AtomicU64::new(0);
/// A view drew a frame that does not count as presented yet.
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
    apps().iter().map(App::entry).collect()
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
    let open_to_frame_ns = app
        .view
        .as_ref()
        .and_then(|v| v.open_to_frame_ns)
        .map_or_else(|| String::from("null"), |ns| format!("{ns}"));
    let empty = FrameClock::default();
    let clock = app.view.as_ref().map_or(&empty, |v| &v.clock);
    let (width, height) = app.view.as_ref().map_or((0, 0), |v| (v.width, v.height));
    Ok(format!(
        r#"{{"width":{width},"height":{height},"turns":{},"first_turn_ns":{},"last_turn_ns":{},"yields":{},"frames":{},"published":{},"presented":{},"missed":{},"max_gap_ns":{},"replaced":{},"discarded":{},"pending":{},"cpu_ns":{},"longest_ns":{},"service_ns":{},"io_ns":{},"io_polls":{},"waiting_for_io":{},"loading":{},"load_ns":{},"open_to_frame_ns":{open_to_frame_ns},"load_polls":{}}}"#,
        s.turns,
        s.first_turn_ns,
        s.last_turn_ns,
        s.yields,
        s.frames,
        published,
        clock.presented,
        clock.missed,
        clock.max_gap_ns,
        clock.replaced,
        app.discarded,
        app.ready(),
        s.cpu_ns,
        s.longest_ns,
        s.service_ns,
        s.io_ns,
        s.io_polls,
        app.process.as_ref().is_some_and(Process::waiting_for_io),
        app.loading.is_some(),
        app.load_ns,
        app.load_polls
    ))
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
    let visible: Vec<WindowState> = visible.collect();
    for v in apps().iter_mut().filter_map(|a| a.view.as_mut()) {
        let Some((window, seq)) = v.sampled else {
            continue;
        };
        if !visible.contains(&window) {
            // The window is minimized or on another workspace.
            SAMPLED.store(true, Ordering::Release);
            continue;
        }
        v.sampled = None;
        v.clock.present(seq, now);
        if v.open_to_frame_ns.is_none() && v.clock.presented > 0 {
            v.open_to_frame_ns = now.checked_sub(v.opened_ns);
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
    let size = (
        (w.round() as u32).clamp(300, 1920),
        ((h - 46.).round() as u32).clamp(120, 1080),
    );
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
    let now = cpu::now_nanos();
    v.channel.push(
        id,
        MOTION,
        (pos.x as u32).min(v.width - 1),
        (pos.y as u32).min(v.height - 1),
        now,
    );
    if let Some(down) = pressed {
        v.channel.push(id, BUTTON, 272, down, now);
    }
}

#[composable(no_skip)]
pub fn Windows(revision: u64) {
    let _ = revision;
    let windows: Vec<_> = apps()
        .iter()
        .enumerate()
        .filter_map(|(n, app)| {
            let v = app.view.as_ref()?;
            let (width, height) = v.requested.unwrap_or((v.width, v.height));
            Some((
                n,
                app.process.as_ref()?.adaptive,
                app.process.as_ref()?.services.files.is_ok(),
                app.life.status().handle,
                app.name.clone(),
                v.channel.id,
                v.focus_gen,
                width as f32,
                height as f32,
                v.front.clone()?,
                v.channel.frames,
            ))
        })
        .collect();
    for (index, adaptive, has_files, handle, name, id, focus_gen, w, h, image, seq) in windows {
        cranpose::key(0x5052_4f43_0000_0000u64 ^ id.surface, move || {
            let pos = 100.0 + index as f32 * 50.;
            let state = rememberWindowStateAt(pos, pos, w, h + 46.);
            bind_window(id, state);
            let hide = move || {
                let _ = dispatch(
                    handle,
                    Command::Close {
                        run: id.instance,
                        surface: id.surface,
                    },
                );
            };
            let focus = remember(FocusRequester::new).with(Clone::clone);
            let last_focus = remember(|| Cell::new(0u64));
            if adaptive && last_focus.with(Cell::get) != focus_gen {
                last_focus.with(|c| c.set(focus_gen));
                let _ = focus.request_focus();
            }
            let cfg = WindowConfig::borderless_for_state(name.clone(), state)
                .with_shadow(true)
                .with_resizable(adaptive)
                .on_close_requested(hide);
            let cfg = if adaptive {
                cfg.with_min_size(300., 166.)
                    .with_max_size(1920., 1126.)
                    .on_resized(move |w, h| resize(id, w, h))
            } else {
                cfg
            };
            let title = name.clone();
            let bitmap = image.clone();
            let bg = Color::from_rgb_u8(14, 24, 41);
            let ink = Color::from_rgb_u8(234, 242, 255);
            Column(
                Modifier::empty()
                    .window(cfg)
                    .on_preview_key_event(move |key| adaptive && send_key(id, key))
                    .size_points(w, h + 46.)
                    .background(bg),
                ColumnSpec::default(),
                move || {
                    let title = title.clone();
                    Row(
                        Modifier::empty()
                            .size_points(w, 46.)
                            .padding_symmetric(10., 4.),
                        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            Text(
                                title.clone(),
                                Modifier::empty().weight(1.).window_drag_area(|| {}, || {}),
                                de_txt(ink, 17.),
                            );
                            if has_files {
                                DeTagBtn(
                                    "app:files".into(),
                                    "Files".into(),
                                    Color::from_rgb_u8(36, 84, 124),
                                    ink,
                                    move || documents::open(id),
                                );
                            }
                            DeTagBtn("window:close".into(), "Hide".into(), bg, ink, hide);
                            DeTagBtn("app:stop".into(), "Stop".into(), bg, ink, move || {
                                let _ = dispatch(handle, Command::Stop { run: id.instance });
                            });
                        },
                    );
                    let pixels = bitmap.clone();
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
                        move || {
                            if adaptive {
                                Box(
                                    Modifier::empty()
                                        .absolute_offset(w - 18., h - 18.)
                                        .size_points(18., 18.)
                                        .background(Color::from_rgb_u8(71, 94, 121))
                                        .window_resize_area(WindowResizeDirection::SouthEast),
                                    BoxSpec::default(),
                                    || {},
                                );
                            }
                        },
                    );
                },
            );
        });
    }
    documents::Picker(revision);
}
