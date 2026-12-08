//! Bare-metal host integration for Cranpose `desktop-demo` (`apps/desktop-demo`)
//! running over `PixelsRenderer` + `TURING_DMA_COPY_A` (`0xC5B5`) presentation,
//! pure-Rust TLS 1.3 `HttpClient` (`web.rs`), and Intel HDA `AudioOutputBackend` (`hda.rs`).
//!
//! Activated when `cranos-kernel` is built with `--features desktop-demo`.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use cranpose::SystemTheme;
use cranpose::framebuffer::Framebuffer as CranposeFramebuffer;
use cranpose_audio::backend::{AudioOutputBackend, AudioSink, Renderer, set_platform_output};
use cranpose_services::{
    AudioError, BytesBody, HttpClient, HttpControl, HttpError, HttpFuture, HttpRequest,
    HttpResponse, http_body_ref, set_platform_http_client,
};
use desktop_app::{DEMO_FONTS, EmbeddedDemoApp, app::DemoTab};

const MAX_HTTP_BYTES: usize = 4 * 1024 * 1024;
const HTTP_TIMEOUT_MS: u64 = 12_000;

struct CranosHttpClient;

impl HttpClient for CranosHttpClient {
    fn send<'a>(
        &'a self,
        request: &'a HttpRequest,
        control: HttpControl,
    ) -> HttpFuture<'a, HttpResponse> {
        Box::pin(async move {
            if control.is_cancelled() {
                return Err(HttpError::Cancelled);
            }
            let url = request.url.clone();
            let fetched = crate::web::fetch_url(&url, MAX_HTTP_BYTES, HTTP_TIMEOUT_MS)
                .map_err(|message| HttpError::RequestFailed {
                    url: url.clone(),
                    message,
                })?;
            let total = fetched.body.len() as u64;
            let body = http_body_ref(BytesBody::new(fetched.body));
            let mut resp = HttpResponse::new(fetched.final_url, fetched.status, body)
                .with_content_length(Some(total));
            if !fetched.content_type.is_empty() {
                resp = resp.with_headers(vec![(
                    String::from("content-type"),
                    fetched.content_type,
                )]);
            }
            Ok(resp)
        })
    }
}

struct HdaAudioSink {
    running: AtomicBool,
}

impl AudioSink for HdaAudioSink {
    fn suspend(&self) {
        self.running.store(false, Ordering::Release);
        crate::hda::stop();
    }

    fn resume(&self) {
        self.running.store(true, Ordering::Release);
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire) && crate::hda::is_ready()
    }

    fn park(&self) {
        crate::hda::stop();
    }
}

struct ActiveHdaStream {
    renderer: Box<dyn Renderer>,
    buf: Vec<f32>,
    next_refill_ns: u64,
}

static mut ACTIVE_STREAM: Option<ActiveHdaStream> = None;

struct CranosAudioBackend;

impl AudioOutputBackend for CranosAudioBackend {
    fn open(&self, mut renderer: Box<dyn Renderer>) -> Result<Box<dyn AudioSink>, AudioError> {
        if !crate::hda::is_ready() {
            return Err(AudioError::Unsupported);
        }
        renderer.set_device_format(48_000.0, 2);
        // 40 ms stereo chunk = 1,920 frames = 3,840 f32 samples fed to Intel HDA DMA.
        let mut buf = vec![0.0f32; 1920 * 2];
        let _ = renderer.render(&mut buf);
        let _ = crate::hda::play_pcm_f32_stereo(&buf);
        unsafe {
            ACTIVE_STREAM = Some(ActiveHdaStream {
                renderer,
                buf,
                next_refill_ns: crate::cpu::now_nanos() + 36_000_000,
            });
        }
        Ok(Box::new(HdaAudioSink {
            running: AtomicBool::new(true),
        }))
    }
}

/// Installs bare-metal HTTP (TLS 1.3 via `web.rs`) and audio (`hda.rs`) platform backends.
pub fn install_platform_backends() {
    set_platform_http_client(Arc::new(CranosHttpClient));
    set_platform_output(Arc::new(CranosAudioBackend));
}

/// Cooperatively pumps active `cranpose-audio` synth output into Intel HDA DMA between frames.
pub fn poll_audio() {
    unsafe {
        let Some(stream) = (*(&raw mut ACTIVE_STREAM)).as_mut() else {
            return;
        };
        let now = crate::cpu::now_nanos();
        if now < stream.next_refill_ns {
            return;
        }
        stream.buf.fill(0.0);
        let status = stream.renderer.render(&mut stream.buf);
        if matches!(status, cranpose_audio::RenderStatus::Continue) {
            let _ = crate::hda::play_pcm_f32_stereo(&stream.buf);
            stream.next_refill_ns = now + 36_000_000;
        } else {
            stream.next_refill_ns = now + 100_000_000;
        }
    }
}

pub fn stop_audio() {
    unsafe {
        ACTIVE_STREAM = None;
    }
    crate::hda::stop();
}

/// Dispatches a bare-metal PS/2 or USB HID key event into the hosted `desktop-demo` instance.
pub fn dispatch_key(
    fb: &mut CranposeFramebuffer,
    key: crate::input::KeyCode,
    shift: bool,
    ctrl: bool,
    alt: bool,
) -> bool {
    use crate::input::KeyCode;
    use cranpose::framebuffer::{Key, KeyEvent, KeyEventType, Modifiers};

    let mods = Modifiers {
        shift,
        ctrl,
        alt,
        meta: false,
    };
    let (ckey, text) = match key {
        KeyCode::Char(c) => {
            let mut s = String::new();
            s.push(c);
            let k = match c.to_ascii_uppercase() {
                ' ' => Key::Spacebar,
                'A' => Key::A,
                'B' => Key::B,
                'C' => Key::C,
                'D' => Key::D,
                'E' => Key::E,
                'F' => Key::F,
                'G' => Key::G,
                'H' => Key::H,
                'I' => Key::I,
                'J' => Key::J,
                'K' => Key::K,
                'L' => Key::L,
                'M' => Key::M,
                'N' => Key::N,
                'O' => Key::O,
                'P' => Key::P,
                'Q' => Key::Q,
                'R' => Key::R,
                'S' => Key::S,
                'T' => Key::T,
                'U' => Key::U,
                'V' => Key::V,
                'W' => Key::W,
                'X' => Key::X,
                'Y' => Key::Y,
                'Z' => Key::Z,
                '0' => Key::Zero,
                '1' => Key::One,
                '2' => Key::Two,
                '3' => Key::Three,
                '4' => Key::Four,
                '5' => Key::Five,
                '6' => Key::Six,
                '7' => Key::Seven,
                '8' => Key::Eight,
                '9' => Key::Nine,
                _ => Key::Unknown,
            };
            (k, if ctrl || alt { String::new() } else { s })
        }
        KeyCode::Enter => (Key::Enter, String::new()),
        KeyCode::Backspace => (Key::Backspace, String::new()),
        KeyCode::Delete => (Key::Delete, String::new()),
        KeyCode::Tab => (Key::Tab, String::new()),
        KeyCode::Escape => (Key::Escape, String::new()),
        KeyCode::Left => (Key::DirectionLeft, String::new()),
        KeyCode::Right => (Key::DirectionRight, String::new()),
        KeyCode::Up => (Key::DirectionUp, String::new()),
        KeyCode::Down => (Key::DirectionDown, String::new()),
        KeyCode::Home => (Key::MoveHome, String::new()),
        KeyCode::End => (Key::MoveEnd, String::new()),
        KeyCode::PageUp => (Key::PageUp, String::new()),
        KeyCode::PageDown => (Key::PageDown, String::new()),
        _ => return false,
    };
    fb.key_event(&KeyEvent::new(ckey, text, mods, KeyEventType::KeyDown))
}

/// Parses a tab slug (e.g. `"liquid"`, `"counter"`, `"shaders"`, `"room"`, `"music"`).
pub fn parse_tab(slug: &str) -> Option<DemoTab> {
    let s = slug.trim();
    if s.is_empty() {
        return None;
    }
    for info in desktop_app::app::DEMO_TAB_INFO {
        if info.slug.eq_ignore_ascii_case(s) || info.label.eq_ignore_ascii_case(s) {
            return Some(info.tab);
        }
    }
    if s.eq_ignore_ascii_case("liquid") {
        return Some(DemoTab::Liquid);
    }
    if s.eq_ignore_ascii_case("video") {
        return Some(DemoTab::VideoPlayground);
    }
    None
}

/// Creates a live windowless `CranposeFramebuffer` hosting `desktop-app`'s `EmbeddedDemoApp`.
pub fn create_demo_framebuffer(
    width: u32,
    height: u32,
    scale: f32,
    tab_slug: Option<&str>,
) -> Result<CranposeFramebuffer, String> {
    install_platform_backends();
    let initial_tab = tab_slug.and_then(parse_tab);
    let mut fb = CranposeFramebuffer::new(
        width,
        height,
        scale,
        SystemTheme::Dark,
        DEMO_FONTS,
        move || EmbeddedDemoApp(initial_tab),
    )
    .map_err(|e| format!("create desktop-demo framebuffer failed: {e:?}"))?;
    fb.set_active(true);
    Ok(fb)
}
