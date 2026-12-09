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

fn build_key_event(
    key: crate::input::KeyCode,
    shift: bool,
    ctrl: bool,
    alt: bool,
) -> Option<cranpose::framebuffer::KeyEvent> {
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
        _ => return None,
    };
    Some(KeyEvent::new(ckey, text, mods, KeyEventType::KeyDown))
}

#[cfg(feature = "wgpu-custom")]
pub struct GpuDemoSession {
    view: cranpose::GuestView,
    target: crate::wgpu_custom::DoubleBufferedTarget,
    pending_flip: bool,
}

#[cfg(feature = "wgpu-custom")]
impl GpuDemoSession {
    fn open(width: u32, height: u32, scale: f32, tab_slug: Option<&str>) -> Result<Self, String> {
        if !crate::nvgpu_exec::is_compute_ready() {
            return Err(String::from("GPU not initialized (POST /gpu/init first)"));
        }
        install_platform_backends();
        let _ = crate::wgpu_custom::load_shader_pack_auto()?;
        crate::wgpu_custom::clear_last_render_err();
        let w = width.clamp(64, 1920);
        let h = height.clamp(64, 1080);
        let initial_tab = tab_slug.and_then(parse_tab);
        let (instance, adapter, device, queue) = crate::wgpu_custom::create_gpu_context()?;
        let format = wgpu::TextureFormat::Bgra8Unorm;
        let mut target = crate::wgpu_custom::DoubleBufferedTarget::new(&device, w, h, format);
        let gpu = cranpose::GpuContext { instance, adapter, device, queue };
        let mut settings = cranpose::AppSettings::default();
        settings.fonts = Some(DEMO_FONTS);
        settings.initial_width = w;
        settings.initial_height = h;
        let mut view = cranpose::GuestView::new(
            &settings,
            &gpu,
            format,
            w,
            h,
            scale,
            move || EmbeddedDemoApp(initial_tab),
        )
        .map_err(|e| format!("GuestView::new failed: {e:?}"))?;
        view.mark_dirty();
        let (tex, tv) = target.back();
        let _ = view.draw(tex, tv).map_err(|e| format!("GuestView::draw failed: {e:?}"))?;
        let _ = target.flip(true)?;
        Ok(Self { view, target, pending_flip: false })
    }

    pub fn tick(&mut self) -> bool {
        if self.pending_flip {
            if let Ok(Some(ps)) = self.target.flip_paced(true, true) {
                self.pending_flip = ps.skipped_busy;
                return !ps.skipped_busy;
            }
            return false;
        }
        let (tex, tv) = self.target.back();
        if let Ok(true) = self.view.draw(tex, tv)
            && let Ok(Some(ps)) = self.target.flip_paced(true, true)
        {
            self.pending_flip = ps.skipped_busy;
            return !ps.skipped_busy;
        }
        false
    }
}

/// Interactive bare-metal `desktop-demo` host backed by either CPU `PixelsRenderer` or Turing `0xC597`.
pub enum DemoSession {
    Cpu(CranposeFramebuffer),
    #[cfg(feature = "wgpu-custom")]
    Gpu(GpuDemoSession),
}

impl DemoSession {
    pub fn open(width: u32, height: u32, scale: f32, tab_slug: Option<&str>, gpu: bool) -> Result<Self, String> {
        if gpu {
            #[cfg(feature = "wgpu-custom")]
            {
                return GpuDemoSession::open(width, height, scale, tab_slug).map(Self::Gpu);
            }
            #[cfg(not(feature = "wgpu-custom"))]
            return Err(String::from("built without wgpu-custom feature"));
        }
        create_demo_framebuffer(width, height, scale, tab_slug).map(Self::Cpu)
    }

    pub fn is_gpu(&self) -> bool {
        match self {
            Self::Cpu(_) => false,
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(_) => true,
        }
    }

    pub fn mouse_move(&mut self, x: f32, y: f32) {
        match self {
            Self::Cpu(fb) => {
                fb.mouse_move(x, y);
            }
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(g) => {
                g.view.shell().set_cursor(x, y);
            }
        }
    }

    pub fn mouse_button(&mut self, button: cranpose::framebuffer::PointerButton, pressed: bool) {
        match self {
            Self::Cpu(fb) => {
                if pressed {
                    fb.mouse_button_pressed(button);
                } else {
                    fb.mouse_button_released(button);
                }
            }
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(g) => {
                if pressed {
                    g.view.shell().primary().mouse_button_pressed(button);
                } else {
                    g.view.shell().primary().mouse_button_released(button);
                }
            }
        }
    }

    pub fn mouse_scroll(&mut self, dx: f32, dy: f32) {
        match self {
            Self::Cpu(fb) => {
                fb.mouse_scroll(dx, dy);
            }
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(g) => {
                g.view.shell().pointer_scrolled(dx, dy);
            }
        }
    }

    pub fn dispatch_key(&mut self, key: crate::input::KeyCode, shift: bool, ctrl: bool, alt: bool) -> bool {
        let Some(ev) = build_key_event(key, shift, ctrl, alt) else {
            return false;
        };
        match self {
            Self::Cpu(fb) => fb.key_event(&ev),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(g) => g.view.shell().on_key_event(&ev),
        }
    }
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

#[cfg(feature = "wgpu-custom")]
struct WgpuDemoCapture {
    w: u32,
    h: u32,
    hw: bool,
    drew_frames: u32,
    flips: u64,
    present_us: u64,
    present_seq: u64,
    skipped_busy: bool,
    elapsed_ms: u64,
    pack_entries: usize,
    pack_source: &'static str,
    shaders: u64,
    naga_shaders: u64,
    pipelines: u64,
    render_passes: u64,
    draws: u64,
    pack_hits: u64,
    pack_misses: u64,
    misses: Vec<String>,
    render_err: String,
    bgra: Vec<u8>,
}

#[cfg(feature = "wgpu-custom")]
fn capture_wgpu_demo(
    tab_slug: Option<&str>,
    width: u32,
    height: u32,
    present_gop: bool,
) -> Result<WgpuDemoCapture, String> {
    install_platform_backends();
    let w = width.clamp(64, 1920);
    let h = height.clamp(64, 1080);
    let initial_tab = tab_slug.and_then(parse_tab);
    let (pack_entries, pack_source) = match crate::wgpu_custom::load_shader_pack_auto() {
        Ok(info) => info,
        Err(_) => (0, "none"),
    };
    crate::wgpu_custom::clear_pack_miss_log();
    crate::wgpu_custom::clear_last_render_err();
    let (hits0, misses0, naga0, _) = crate::wgpu_custom::shader_pack_telemetry();
    let (sh0, pipe0, pass0, draw0, _) = crate::wgpu_custom::stats_counters();

    let (instance, adapter, device, queue) = crate::wgpu_custom::create_gpu_context()?;
    let hw = crate::nvgpu_exec::is_compute_ready();
    let format = wgpu::TextureFormat::Bgra8Unorm;
    let mut target = crate::wgpu_custom::DoubleBufferedTarget::new(&device, w, h, format);
    let gpu = cranpose::GpuContext {
        instance,
        adapter,
        device,
        queue,
    };
    let mut settings = cranpose::AppSettings::default();
    settings.fonts = Some(DEMO_FONTS);
    settings.initial_width = w;
    settings.initial_height = h;
    let t0 = crate::cpu::now_nanos();
    let mut view = cranpose::GuestView::new(
        &settings,
        &gpu,
        format,
        w,
        h,
        1.0,
        move || EmbeddedDemoApp(initial_tab),
    )
    .map_err(|e| format!("GuestView::new failed: {e:?}"))?;

    let mut drew_frames = 0u32;
    let mut present_us = 0u64;
    let mut present_seq = 0u64;
    let mut skipped_busy = false;
    for _ in 0..2 {
        view.mark_dirty();
        let (tex, tv) = target.back();
        if view.draw(tex, tv).map_err(|e| format!("GuestView::draw failed: {e:?}"))? {
            drew_frames += 1;
            if let Some(ps) = target.flip(present_gop)? {
                present_us = ps.elapsed_us;
                present_seq = ps.present_seq;
                skipped_busy = ps.skipped_busy;
            }
        }
    }
    let elapsed_ms = crate::cpu::now_nanos().saturating_sub(t0) / 1_000_000;
    let bgra = target.readback_front_pixels();
    let (hits1, misses1, naga1, misses) = crate::wgpu_custom::shader_pack_telemetry();
    let (sh1, pipe1, pass1, draw1, render_err) = crate::wgpu_custom::stats_counters();
    Ok(WgpuDemoCapture {
        w,
        h,
        hw,
        drew_frames,
        flips: target.flips(),
        present_us,
        present_seq,
        skipped_busy,
        elapsed_ms,
        pack_entries,
        pack_source,
        shaders: sh1.saturating_sub(sh0),
        naga_shaders: naga1.saturating_sub(naga0),
        pipelines: pipe1.saturating_sub(pipe0),
        render_passes: pass1.saturating_sub(pass0),
        draws: draw1.saturating_sub(draw0),
        pack_hits: hits1.saturating_sub(hits0),
        pack_misses: misses1.saturating_sub(misses0),
        misses,
        render_err,
        bgra,
    })
}

/// Renders `desktop-app` through Cranpose's `GuestView` and encodes the front buffer as a 24-bit top-down BMP.
#[cfg(feature = "wgpu-custom")]
pub fn render_wgpu_demo_bmp(tab_slug: Option<&str>, width: u32, height: u32) -> Result<Vec<u8>, String> {
    let cap = capture_wgpu_demo(tab_slug, width, height, false)?;
    Ok(crate::fb::encode_topdown_bmp(cap.w, cap.h, &cap.bgra, true))
}

/// Renders `desktop-app`'s `EmbeddedDemoApp` through Cranpose's `GuestView` (`WgpuRenderer`)
/// backed by CranOS's `wgpu::custom` Turing (`0xC597`) stack, a `CRNP` v1 shader archive,
/// and a double-buffered offscreen target (`DoubleBufferedTarget`).
#[cfg(feature = "wgpu-custom")]
pub fn run_wgpu_demo_probe(
    tab_slug: Option<&str>,
    width: u32,
    height: u32,
    present_gop: bool,
) -> Result<String, String> {
    let cap = capture_wgpu_demo(tab_slug, width, height, present_gop)?;
    let mut non_zero_px = 0u64;
    for chunk in cap.bgra.chunks_exact(4) {
        if chunk[0] != 0 || chunk[1] != 0 || chunk[2] != 0 || chunk[3] != 0 {
            non_zero_px += 1;
        }
    }
    let corner = cap.bgra.get(0..4).unwrap_or(&[0; 4]);
    let center_off = ((cap.h as usize / 2) * cap.w as usize + (cap.w as usize / 2)) * 4;
    let center = cap.bgra.get(center_off..center_off + 4).unwrap_or(&[0; 4]);
    let hash = crate::nvgpu_3d::fnv1a64(&cap.bgra);
    let misses_json = cap
        .misses
        .iter()
        .map(|m| format!("\"{}\"", m.replace('"', "'")))
        .collect::<Vec<_>>()
        .join(",");
    let err_esc = cap.render_err.replace('\\', "\\\\").replace('"', "'");
    let ok = cap.drew_frames > 0 && cap.render_err.is_empty();
    Ok(format!(
        "{{\"ok\":{},\"hw_0xc597\":{},\"tab\":\"{}\",\"size\":\"{}x{}\",\"drew_frames\":{},\"flips\":{},\"present_gop\":{},\"present_us\":{},\"present_seq\":{},\"skipped_busy\":{},\"elapsed_ms\":{},\"pack_entries\":{},\"pack_source\":\"{}\",\"shaders\":{},\"naga_shaders\":{},\"pipelines\":{},\"render_passes\":{},\"draws\":{},\"pack_hits\":{},\"pack_misses\":{},\"misses\":[{}],\"non_zero_px\":{},\"corner\":[{},{},{},{}],\"center\":[{},{},{},{}],\"fnv1a64\":\"{:#018x}\",\"err\":\"{}\"}}\n",
        ok,
        cap.hw,
        tab_slug.unwrap_or("default").replace('"', ""),
        cap.w,
        cap.h,
        cap.drew_frames,
        cap.flips,
        present_gop,
        cap.present_us,
        cap.present_seq,
        cap.skipped_busy,
        cap.elapsed_ms,
        cap.pack_entries,
        cap.pack_source,
        cap.shaders,
        cap.naga_shaders,
        cap.pipelines,
        cap.render_passes,
        cap.draws,
        cap.pack_hits,
        cap.pack_misses,
        misses_json,
        non_zero_px,
        corner[0], corner[1], corner[2], corner[3],
        center[0], center[1], center[2], center[3],
        hash,
        err_esc,
    ))
}
