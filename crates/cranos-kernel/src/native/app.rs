use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use cranos_runtime::{
    lifecycle::{Command, Lifecycle},
    scheduler::{Cursor, FrameClock},
    surface::{Binding, Channel, TICK},
};
use cranpose::prelude::WindowState;
use cranpose_ui::ImageBitmap;

use super::documents;
use crate::{applications::Entry, cpu, process::Process};

static APPS: Mutex<Vec<App>> = Mutex::new(Vec::new());
pub(super) static CURSOR: Mutex<Cursor> = Mutex::new(Cursor::new());
static REV: AtomicU64 = AtomicU64::new(0);
pub(super) static DRAWN: AtomicU64 = AtomicU64::new(0);
pub(super) static SAMPLED: AtomicBool = AtomicBool::new(false);

pub(super) fn apps() -> MutexGuard<'static, Vec<App>> {
    APPS.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn revision() -> u64 {
    REV.load(Ordering::Acquire)
}

pub(super) fn dirty() {
    REV.fetch_add(1, Ordering::Release);
}

pub(super) struct View {
    pub(super) channel: Channel,
    pub(super) clock: FrameClock,
    pub(super) opened_ns: u64,
    pub(super) open_to_frame_ns: Option<u64>,
    pub(super) window: Option<WindowState>,
    pub(super) focus_gen: u64,
    pub(super) sampled: Option<(WindowState, u64)>,
    pub(super) front: Option<ImageBitmap>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) requested: Option<(u32, u32)>,
}

pub(super) type Launch =
    core::pin::Pin<std::boxed::Box<dyn Future<Output = Result<Process, String>> + Send>>;

pub(super) struct App {
    pub(super) name: String,
    pub(super) file: String,
    pub(super) life: Lifecycle,
    pub(super) loading: Option<Launch>,
    pub(super) load_start: u64,
    pub(super) load_ns: u64,
    pub(super) load_polls: u64,
    pub(super) process: Option<Process>,
    pub(super) view: Option<View>,
    pub(super) panel: Option<documents::Panel>,
    pub(super) redraw: bool,
    pub(super) selection_changed: bool,
    pub(super) target: Option<Binding>,
    pub(super) discarded: u64,
}

impl App {
    pub(super) fn entry(&self) -> Entry {
        Entry {
            name: self.name.clone(),
            status: self.life.status(),
            kind: "Process",
            pinned: true,
            controls: Vec::new(),
        }
    }

    pub(super) fn close(&mut self) {
        #[cfg(feature = "wgpu-custom")]
        if let Some(surface) = self.life.status().surface {
            crate::wgpu_custom::revoke_surface_shaders(surface);
        }
        self.panel = None;
        self.view = None;
        self.life.detach();
        dirty();
    }

    pub(super) fn stop(&mut self) {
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

    pub(super) fn ready(&self) -> bool {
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

    pub(super) fn advance(&mut self) -> Result<(), String> {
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

    pub(super) fn control(&mut self, cmd: Command<'_>) -> Result<Entry, String> {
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
