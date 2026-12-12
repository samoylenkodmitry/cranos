//! Launch installed processes. A detached process retains its private pages.
//! Its channel and image belong to one attachment only.
use crate::{
    applications::Entry,
    cpu,
    desktop_apps::{DeBtn, de_txt},
    fat32,
    process::Process,
};
use core::sync::atomic::{AtomicU64, Ordering};
use cranos_runtime::{
    lifecycle::{Command, Lifecycle},
    process::IMAGE_LIMIT,
    surface::{BUTTON, Binding, Channel, MOTION},
};
use cranpose::{WindowConfig, WindowModifierExt, prelude::*, rememberWindowStateAt};
use cranpose_ui::ImageBitmap;
use std::sync::{Mutex, MutexGuard};

static APPS: Mutex<Vec<App>> = Mutex::new(Vec::new());
static REV: AtomicU64 = AtomicU64::new(0);
static DRAWN: AtomicU64 = AtomicU64::new(0);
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
    front: Option<ImageBitmap>,
    width: u32,
    height: u32,
}
struct App {
    name: String,
    file: String,
    life: Lifecycle,
    process: Option<Process>,
    view: Option<View>,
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
        self.view = None;
        self.life.detach();
        dirty();
    }
    fn stop(&mut self) {
        let before = crate::process::allocated();
        self.close();
        self.life.stop();
        self.process = None;
        let after = crate::process::allocated();
        crate::kprintln!(
            "[process] {} stopped released={} live={}",
            self.file,
            before.saturating_sub(after),
            after
        );
    }
    fn render(&mut self, event: u64) -> Result<(), String> {
        let (width, height, mut pixels) = self
            .process
            .as_mut()
            .ok_or("process stopped")?
            .frame(event)?;
        if let Some(view) = self.view.as_mut() {
            let channel = &mut view.channel;
            if !channel.publish(channel.id, width, height, &mut pixels) {
                return Err("frame rejected".into());
            }
            let frame = channel.take().ok_or("missing frame")?;
            view.front = Some(
                ImageBitmap::from_rgba8(width, height, frame.pixels)
                    .map_err(|_| "invalid RGBA frame")?,
            );
            view.width = width;
            view.height = height;
            dirty();
        }
        Ok(())
    }
    fn control(&mut self, cmd: Command<'_>) -> Result<Entry, String> {
        self.life.status().validate(cmd)?;
        match cmd {
            Command::Start | Command::Open => {
                let starting = self.process.is_none();
                if starting {
                    let path = format!("/esp/EFI/cranos/{}", self.file);
                    let data = fat32::read_file(&path, IMAGE_LIMIT + 1)?;
                    let process = Process::load(&data)?;
                    crate::kprintln!(
                        "[process] {} loaded bytes={} private={}",
                        self.file,
                        data.len(),
                        process.bytes()
                    );
                    self.process = Some(process);
                }
                let instance = self.life.start();
                let opening = cmd == Command::Open && self.view.is_none();
                if opening {
                    let surface = self.life.attach();
                    self.view = Some(View {
                        channel: Channel::new(Binding { instance, surface }),
                        front: None,
                        width: 0,
                        height: 0,
                    });
                }
                if (starting || opening)
                    && let Err(err) = self.render(0)
                {
                    crate::kprintln!("[process] {} {}", self.file, err);
                    self.stop();
                    return Err(err);
                }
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
        let Some(stem) = file.strip_suffix(".ELF") else {
            continue;
        };
        if stem.is_empty()
            || stem.len() > 8
            || !stem
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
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
            process: None,
            view: None,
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
pub fn dispatch(handle: u64, cmd: Command<'_>) -> Option<Result<Entry, String>> {
    let mut list = apps();
    let app = list.iter_mut().find(|a| a.life.status().handle == handle)?;
    Some(app.control(cmd))
}

// A busy producer can consume at most one queued event per desktop tick.
pub fn poll() -> bool {
    let mut list = apps();
    for app in list.iter_mut() {
        let Some(view) = &mut app.view else {
            continue;
        };
        let event = view.channel.poll(view.channel.id);
        if event != 0
            && let Err(err) = app.render(event)
        {
            crate::kprintln!("[process] {} {}", app.file, err);
            app.stop();
        }
    }
    let rev = revision();
    DRAWN.swap(rev, Ordering::AcqRel) != rev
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
            Some((
                n,
                app.life.status().handle,
                app.name.clone(),
                v.channel.id,
                v.width as f32,
                v.height as f32,
                v.front.clone()?,
            ))
        })
        .collect();
    for (index, handle, name, id, w, h, image) in windows {
        cranpose::key(0x5052_4f43_0000_0000u64 ^ id.surface, move || {
            let pos = 100.0 + index as f32 * 50.;
            let state = rememberWindowStateAt(pos, pos, w, h + 46.);
            let hide = move || {
                let _ = dispatch(
                    handle,
                    Command::Close {
                        run: id.instance,
                        surface: id.surface,
                    },
                );
            };
            let cfg = WindowConfig::borderless_for_state(name.clone(), state)
                .with_shadow(true)
                .with_resizable(false)
                .on_close_requested(hide);
            let title = name.clone();
            let bitmap = image.clone();
            let bg = Color::from_rgb_u8(14, 24, 41);
            let ink = Color::from_rgb_u8(234, 242, 255);
            Column(
                Modifier::empty()
                    .window(cfg)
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
                            DeBtn("Hide".into(), bg, ink, hide);
                            DeBtn("Stop".into(), bg, ink, move || {
                                let _ = dispatch(handle, Command::Stop { run: id.instance });
                            });
                        },
                    );
                    let pixels = bitmap.clone();
                    Box(
                        Modifier::empty()
                            .size_points(w, h)
                            .draw_behind(move |scope| {
                                scope.draw_image(pixels.clone());
                            })
                            .pointer_input(id.surface, move |scope| async move {
                                scope
                                    .await_pointer_event_scope(|events| async move {
                                        loop {
                                            let event = events.await_pointer_event().await;
                                            pointer(id, event.kind, event.position);
                                        }
                                    })
                                    .await;
                            }),
                        BoxSpec::default(),
                        || {},
                    );
                },
            );
        });
    }
}
