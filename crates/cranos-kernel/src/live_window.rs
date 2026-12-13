//! A single foreground Linux or remote surface. Only the desktop thread
//! consumes pixels. Dropping the producer retires its input and pending frame.
use crate::desktop::{AppId, DesktopState, TITLE_BAR_H};
use crate::desktop_apps::{DeBtn, de_txt};
use crate::input::{InputEvent, KeyCode};
use crate::{cpu, ui::UiShared};
use cranos_runtime::linux_app;
use cranos_runtime::render::{Backend, Stats};
use cranos_runtime::surface::{BUTTON, Binding, Channel, FOCUS, KEY, MOTION, RESIZE, WHEEL};
use cranpose::prelude::*;
use cranpose_ui::ImageBitmap;
use std::sync::{Mutex, MutexGuard, OnceLock};

static CATALOG: OnceLock<Vec<linux_app::Entry>> = OnceLock::new();

pub fn restore_catalog() {
    let Ok(data) = crate::fat32::read_file("/esp/EFI/cranos/LINUX.CFG", linux_app::MAX_BYTES + 1)
    else {
        return;
    };
    match linux_app::parse(&data) {
        Ok(entries) => {
            let _ = CATALOG.set(entries);
        }
        Err(reason) => crate::kprintln!("[guest] {reason}"),
    }
}

pub fn catalog() -> &'static [linux_app::Entry] {
    CATALOG.get().map(Vec::as_slice).unwrap_or_default()
}

static WINDOW: Mutex<Option<Window>> = Mutex::new(None);
static CLOSED: Mutex<Option<String>> = Mutex::new(None);

struct Window {
    channel: Channel,
    front: Option<ImageBitmap>,
    size: (u32, u32),
    viewport: (u32, u32),
    opening: bool,
    origin: Option<(u32, u32)>,
    focused: bool,
    modifiers: [bool; 3],
    idle_until: u64,
    active_until: u64,
    seq: u64,
    drawn: u64,
    presented: u64,
    input_ns: Option<u64>,
    latency_us: u64,
    input_frames: u64,
    last_tick: u64,
    max_tick_us: u64,
    gpu_imports: u64,
    cpu_imports: u64,
    import_us: u64,
    render: Option<(Backend, Stats)>,
}

fn window() -> MutexGuard<'static, Option<Window>> {
    WINDOW.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct Lease(pub Binding, Option<String>);

impl Lease {
    // Instance zero belongs to the CRNW connection. Build and application IDs are nonzero.
    pub fn attach(instance: u64, origin: Option<(u32, u32)>) -> Result<Self, &'static str> {
        let mut slot = window();
        if slot.is_some() {
            return Err("guest window busy");
        }
        let id = Binding {
            instance,
            surface: cranos_runtime::lifecycle::allocate_id(),
        };
        *slot = Some(Window {
            channel: Channel::new(id),
            front: None,
            size: (0, 0),
            viewport: (0, 0),
            opening: true,
            origin,
            focused: false,
            modifiers: [false; 3],
            idle_until: 0,
            active_until: 0,
            seq: 0,
            drawn: 0,
            presented: 0,
            input_ns: None,
            latency_us: 0,
            input_frames: 0,
            last_tick: cpu::now_nanos(),
            max_tick_us: 0,
            gpu_imports: 0,
            cpu_imports: 0,
            import_us: 0,
            render: None,
        });
        Ok(Self(id, None))
    }

    pub fn failed(&mut self, result: &str) {
        self.1 = Some(
            result
                .lines()
                .next()
                .unwrap_or("Linux stopped")
                .chars()
                .take(115)
                .collect(),
        );
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut slot = window();
        if slot.as_ref().is_some_and(|w| w.channel.id == self.0) {
            *slot = None;
            *CLOSED.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(self.1.take().unwrap_or_default());
        }
    }
}

pub fn surface() -> u64 {
    window().as_ref().map_or(0, |w| w.channel.id.surface)
}

pub fn close(surface: u64) {
    let id = window().as_ref().map(|w| w.channel.id);
    if let Some(id) = id
        && id.surface == surface
    {
        if id.instance == 0 {
            crate::remote_window::close_active(true);
        } else {
            crate::tools::close_guest(id.instance);
        }
    }
}

pub fn record_render(owner: Binding, backend: Backend, stats: Stats) {
    if let Some(w) = window().as_mut().filter(|w| w.channel.id == owner) {
        w.render = Some((backend, stats));
    }
}

/// This is surface format conversion only. The application owns rendering.
pub fn import_xrgb(id: Binding, width: u32, height: u32, pixels: &mut [u8]) {
    let mut slot = window();
    let Some(w) = slot.as_mut().filter(|w| w.channel.id == id) else { return };
    let start = cpu::now_nanos();
    let gpu = crate::nvgpu_ui::is_ready()
        && crate::vram_arbiter::can_submit_ui_gpu()
        && crate::nvgpu_exec::with_compute(|st| {
            st.import_xrgb(pixels, width, height, w.gpu_imports == 0)
        }).unwrap_or_else(|err| {
            crate::kprintln!("[surface] {err}, switching to CPU conversion");
            false
        });
    if gpu {
        w.gpu_imports += 1;
    } else {
        cranos_runtime::surface::convert_xrgb(pixels);
        w.cpu_imports += 1;
    }
    w.import_us = cpu::now_nanos().saturating_sub(start) / 1000;
}

pub fn publish(id: Binding, width: u32, height: u32, pixels: &mut Vec<u8>) -> bool {
    window()
        .as_mut()
        .is_some_and(|w| w.channel.publish(id, width, height, pixels))
}

pub fn rejected(id: Binding) {
    if let Some(w) = window().as_mut().filter(|w| w.channel.id == id) {
        w.channel.rejected += 1;
    }
}

pub fn poll(id: Binding) -> Option<u64> {
    let mut slot = window();
    let w = slot.as_mut().filter(|w| w.channel.id == id)?;
    let ev = w.channel.poll(id);
    // Polling an empty input queue only means the bridge is idle. Give
    // the X server and client time to handle a delivered event on this
    // single vCPU. A normal scheduler checkpoint still occurs every poll.
    let now = cpu::now_nanos();
    w.idle_until = cranos_runtime::surface::poll_deadline(
        &mut w.active_until, now, w.channel.frames, ev,
    );
    Some(ev)
}

pub fn sleeping() -> bool {
    window().as_ref().is_some_and(|w| {
        w.channel.id.instance != 0
            && w.channel.queued() == 0
            && cpu::now_nanos() < w.idle_until
            && !crate::net::guest::readable(w.channel.id)
    })
}

fn focused(d: &DesktopState) -> bool {
    d.is_focused(AppId::Guest) && !d.launcher_open && !d.power_menu_open && d.context_menu.is_none()
}

pub fn keyboard(d: &DesktopState, ev: InputEvent) -> bool {
    if !focused(d) {
        return false;
    }
    let (key, down, mut mods) = match ev {
        InputEvent::KeyDown { key, shift, ctrl, alt } => (key, true, [shift, ctrl, alt]),
        InputEvent::KeyUp { key } => (key, false, [false; 3]),
        _ => return false,
    };
    let code = match key {
        KeyCode::Escape => 1,
        KeyCode::Enter => 28,
        KeyCode::Backspace => 14,
        KeyCode::Tab => 15,
        KeyCode::Left => 105,
        KeyCode::Right => 106,
        KeyCode::Up => 103,
        KeyCode::Down => 108,
        KeyCode::Delete => 111,
        KeyCode::Home => 102,
        KeyCode::End => 107,
        KeyCode::PageUp => 104,
        KeyCode::PageDown => 109,
        KeyCode::Char(' ') => 57,
        KeyCode::Char(c) => {
            // Text injection supplies the character, including punctuation.
            // Physical keyboards also supply explicit modifier bits.
            let c = c.to_ascii_lowercase();
            let mut code = None;
            for (plain, shifted, base) in [
                ("1234567890-=", "!@#$%^&*()_+", 2),
                ("qwertyuiop[]", "QWERTYUIOP{}", 16),
                ("asdfghjkl;'`", "ASDFGHJKL:\"~", 30),
                ("\\", "|", 43),
                ("zxcvbnm,./", "ZXCVBNM<>?", 44),
            ] {
                if let Some(i) = plain.find(c) {
                    code = Some(base + i as u32);
                    break;
                }
                if let Some(i) = shifted.find(c) {
                    mods[0] = down;
                    code = Some(base + i as u32);
                    break;
                }
            }
            let Some(code) = code else { return false };
            code
        }
        _ => return false,
    };
    let mut slot = window();
    let Some(w) = slot.as_mut() else {
        return false;
    };
    if w.channel.id.instance == 0 {
        // CRNW input requires an explicit /remote/input command.
        return false;
    }
    let id = w.channel.id;
    let now = cpu::now_nanos();
    // Keep each modifier chord balanced even for remote taps with no
    // separate modifier transitions. Blur releases all keys in the guest.
    if !down {
        w.channel.push(id, KEY, code, 0, now);
    }
    for (i, modifier) in [42, 29, 56].into_iter().enumerate() {
        if mods[i] != w.modifiers[i] {
            w.channel.push(id, KEY, modifier, mods[i] as u32, now);
        }
    }
    w.modifiers = mods;
    if down {
        w.channel.push(id, KEY, code, 1, now);
    }
    true
}

fn pointer(id: Binding, kind: PointerEventKind, pos: Point, scroll: Point) {
    let mut slot = window();
    let Some(w) = slot.as_mut().filter(|w| w.channel.id == id) else {
        return;
    };
    if id.instance == 0 {
        return;
    }
    let (vw, vh) = w.viewport;
    let (fw, fh) = w.size;
    if vw == 0 || vh == 0 || fw == 0 || fh == 0 {
        return;
    }
    let x = ((pos.x * fw as f32 / vw as f32) as u32).min(fw - 1);
    let y = ((pos.y * fh as f32 / vh as f32) as u32).min(fh - 1);
    let now = cpu::now_nanos();
    let button = match kind {
        PointerEventKind::Down => Some(1),
        PointerEventKind::Up | PointerEventKind::Cancel => Some(0),
        PointerEventKind::Move | PointerEventKind::Scroll => None,
        _ => return,
    };
    w.channel.push(id, MOTION, x, y, now);
    if kind == PointerEventKind::Scroll {
        // X11 uses discrete up/down/left/right wheel button pairs.
        for (delta, positive, negative) in [(scroll.y, 4, 5), (scroll.x, 6, 7)] {
            if delta != 0.0 && delta.is_finite() {
                let count = (delta.abs() / crate::cranpose_host::WHEEL_PX_PER_NOTCH).round() as u32;
                let code = if delta > 0.0 { positive } else { negative };
                w.channel.push(id, WHEEL, code, count.clamp(1, 32), now);
            }
        }
    }
    if let Some(pressed) = button {
        w.channel.push(id, BUTTON, 272, pressed, now);
    }
}

/// Apply lifecycle transitions and consume only the latest complete frame.
pub fn sync(s: &mut UiShared) -> bool {
    let closed = CLOSED.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut slot = window();
    let Some(w) = slot.as_mut() else {
        let Some(message) = closed else {
            return false;
        };
        if !message.is_empty() {
            s.desktop.show_toast(message, cpu::now_nanos());
        }
        s.desktop.close(AppId::Guest);
        s.notify();
        return true;
    };
    let id = w.channel.id;
    let now = cpu::now_nanos();
    w.max_tick_us = w.max_tick_us.max(now.saturating_sub(w.last_tick) / 1000);
    w.last_tick = now;
    let mut changed = w.opening;
    let d = &mut s.desktop;
    if w.opening {
        d.open_or_focus(AppId::Guest);
        w.opening = false;
    }
    let focus = focused(d);
    if w.focused != focus {
        w.focused = focus;
        w.modifiers = [false; 3];
        if id.instance != 0 {
            w.channel.push(id, FOCUS, focus as u32, 0, now);
        }
    }
    if d.is_visible(AppId::Guest) {
        let host = d.windows[AppId::Guest.index()];
        let rect = if d.layout == crate::desktop::LayoutMode::Floating && !host.maximized {
            host.rect
        } else {
            d.visible_rects()
                .into_iter()
                .find(|(app, _)| *app == AppId::Guest)
                .map_or(host.rect, |(_, rect)| rect)
        };
        let size = (rect.w as u32, (rect.h - TITLE_BAR_H - 1.) as u32);
        if size != w.viewport {
            w.viewport = size;
            if id.instance != 0 {
                w.channel.push(id, RESIZE, size.0, size.1, now);
            }
        }
        if let Some(frame) = w.channel.take() {
            if let Ok(image) = ImageBitmap::from_rgba8(frame.width, frame.height, frame.pixels) {
                if let Some((x, y)) = w.origin.take() {
                    d.set_rect(
                        AppId::Guest,
                        x as f32,
                        y as f32,
                        frame.width as f32,
                        frame.height as f32 + TITLE_BAR_H + 1.,
                    );
                }
                w.size = (frame.width, frame.height);
                w.front = Some(image);
                w.seq = frame.seq;
                w.input_ns = w.input_ns.or(frame.input_ns);
                changed = true;
            } else {
                w.channel.rejected += 1;
            }
        }
    }
    drop(slot);
    if changed {
        s.notify();
    }
    changed
}

pub fn presented() {
    if let Some(w) = window().as_mut()
        && w.seq != w.presented
        && w.drawn == w.seq
        && w.focused
    {
        w.presented = w.seq;
        if let Some(t) = w.input_ns.take() {
            w.latency_us = cpu::now_nanos().saturating_sub(t) / 1000;
            w.input_frames += 1;
        }
    }
}

pub fn status_json() -> String {
    let slot = window();
    let Some(w) = slot.as_ref() else {
        return String::from(r#"{"active":false,"pending":false,"queued":0,"frame_bytes":0}"#);
    };
    let c = &w.channel;
    let render = match w.render {
        None => String::from("null"),
        Some((backend, stats)) => {
            let name = if backend == Backend::Hardware { "gpu" } else { "cpu" };
            format!(
                r#"{{"backend":"{}","clears":{},"readbacks":{},"fences":{},"errors":{}}}"#,
                name, stats.clears, stats.readbacks, stats.fences, stats.errors,
            )
        }
    };
    format!(
        concat!(
            r#"{{"active":true,"instance":{},"surface_id":{},"focused":{},"width":{},"height":{},"viewport":[{},{}],"#,
            r#""frames":{},"rejected":{},"presented":{},"pending":{},"frame_bytes":{},"queued":{},"consumed":{},"dropped":{},"#,
            r#""gpu_imports":{},"cpu_imports":{},"import_us":{},"render":{},"web":{},"input_frames":{},"input_to_present_us":{},"max_tick_us":{}}}"#
        ),
        c.id.instance,
        c.id.surface,
        w.focused,
        w.size.0,
        w.size.1,
        w.viewport.0,
        w.viewport.1,
        c.frames,
        c.rejected,
        w.presented,
        c.pending(),
        w.size.0 * w.size.1 * 4,
        c.queued(),
        c.consumed,
        c.dropped,
        w.gpu_imports,
        w.cpu_imports,
        w.import_us,
        render,
        crate::net::guest::status(),
        w.input_frames,
        w.latency_us,
        w.max_tick_us
    )
}

pub fn subtitle() -> String {
    match window().as_ref() {
        None => "Disposable Linux".into(),
        Some(w) if w.channel.id.instance == 0 => "Remote display".into(),
        Some(w) if w.front.is_none() => "Starting Linux".into(),
        Some(w) => format!("Linux    {} x {}", w.size.0, w.size.1),
    }
}

#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn GuestView(revision: u64, start: impl Fn(Option<usize>) + Clone + 'static) {
    let _ = revision;
    let view = window()
        .as_ref()
        .map(|w| (w.channel.id, w.seq, w.front.clone()));
    if let Some((id, seq, Some(image))) = view {
        Box(
            Modifier::empty()
                .fill_max_size()
                .draw_behind(move |scope| {
                    scope.draw_image(image.clone());
                    if let Some(w) = window().as_mut().filter(|w| w.channel.id == id) {
                        w.drawn = seq;
                    }
                })
                .pointer_input(id.surface, move |scope| async move {
                    scope
                        .await_pointer_event_scope(|events| async move {
                            loop {
                                let ev = events.await_pointer_event().await;
                                pointer(id, ev.kind, ev.position, ev.scroll_delta);
                            }
                        })
                        .await;
                }),
            BoxSpec::default(),
            || {},
        );
        return;
    }
    let ink = Color::from_rgb_u8(219, 236, 253);
    let busy = view.is_some();
    Column(
        Modifier::empty().padding(24.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(12.)),
        move || {
            let entries = catalog();
            let title = if busy {
                "Starting Linux"
            } else if entries.is_empty() {
                "Linux sketch pad"
            } else {
                "Linux applications"
            };
            Text(title.to_owned(), Modifier::empty(), de_txt(ink, 20.));
            let help = if busy {
                "The application will appear here. Close the window to cancel."
            } else if entries.is_empty() {
                "Drag to draw. Select a color below the canvas or press 1 to 8. The arrow keys move the cursor. Space paints. Escape exits."
            } else {
                "Each application starts a new guest. Closing its window discards the session."
            };
            Text(help.to_owned(), Modifier::empty(), de_txt(ink, 14.));
            if !busy {
                for (index, entry) in entries.iter().enumerate() {
                    let launch = start.clone();
                    DeBtn(
                        entry.label.clone(),
                        Color::from_rgb_u8(33, 88, 149),
                        ink,
                        move || launch(Some(index)),
                    );
                }
                if entries.is_empty() {
                    let sketch = start.clone();
                    DeBtn(
                        "Start Linux".into(),
                        Color::from_rgb_u8(33, 88, 149),
                        ink,
                        move || sketch(None),
                    );
                }
            }
        },
    );
}
