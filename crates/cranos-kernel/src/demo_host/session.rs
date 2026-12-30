use alloc::string::String;

use crate::cranpose_host::{CranposeHost, KeyEventType, Modifiers, PointerButton};
#[cfg(feature = "wgpu-custom")]
use crate::wgpu_host::CranposeWgpuHost;
use cranpose_services::SystemTheme;
use desktop_app::{DEMO_FONTS, EmbeddedDemoApp, app::DemoTab};

use super::backends::install_platform_backends;

#[cfg(feature = "wgpu-custom")]
fn open_gpu_demo(
    width: u32,
    height: u32,
    scale: f32,
    tab_slug: Option<&str>,
) -> Result<CranposeWgpuHost, String> {
    if !crate::nvgpu_exec::is_compute_ready() {
        return Err(String::from("GPU not initialized (POST /gpu/init first)"));
    }
    install_platform_backends();
    let _ = crate::wgpu_custom::load_shader_pack_auto()?;
    crate::wgpu_custom::clear_last_render_err();
    let w = width.clamp(64, 1920);
    let h = height.clamp(64, 1080);
    let initial_tab = tab_slug.and_then(parse_tab);
    let mut host = CranposeWgpuHost::new(w, h, scale, SystemTheme::Dark, DEMO_FONTS, move || {
        EmbeddedDemoApp(initial_tab);
    })?;
    host.mark_dirty();
    host.render_frame()?;
    let _ = host.flip(true)?;
    Ok(host)
}

/// Interactive bare-metal `desktop-demo` host backed by either CPU `CranposeHost`
/// (`AppShell<PixelsRenderer>`) or direct `CranposeWgpuHost` (`AppShell<WgpuRenderer>`).
pub enum DemoSession {
    Cpu(CranposeHost),
    #[cfg(feature = "wgpu-custom")]
    Gpu(CranposeWgpuHost),
}

impl DemoSession {
    pub fn open(
        width: u32,
        height: u32,
        scale: f32,
        tab_slug: Option<&str>,
        gpu: bool,
    ) -> Result<Self, String> {
        if gpu {
            #[cfg(feature = "wgpu-custom")]
            {
                return open_gpu_demo(width, height, scale, tab_slug).map(Self::Gpu);
            }
            #[cfg(not(feature = "wgpu-custom"))]
            return Err(String::from("built without wgpu-custom feature"));
        }
        Ok(Self::Cpu(create_demo_host(width, height, scale, tab_slug)))
    }

    pub fn is_gpu(&self) -> bool {
        match self {
            Self::Cpu(_) => false,
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(_) => true,
        }
    }

    pub fn modifiers(&self) -> Modifiers {
        match self {
            Self::Cpu(host) => host.modifiers(),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(host) => host.modifiers(),
        }
    }

    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        match self {
            Self::Cpu(host) => host.set_modifiers(modifiers),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(host) => host.set_modifiers(modifiers),
        }
    }

    pub fn pointer_move(&mut self, x: f32, y: f32) -> bool {
        match self {
            Self::Cpu(host) => host.pointer_move(x, y),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(host) => host.pointer_move(x, y),
        }
    }

    pub fn pointer_button(&mut self, button: PointerButton, pressed: bool) -> bool {
        match self {
            Self::Cpu(host) => host.pointer_button(button, pressed),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(host) => host.pointer_button(button, pressed),
        }
    }

    pub fn pointer_wheel(&mut self, dx: f32, dy: f32, uptime_ms: u64) -> bool {
        match self {
            Self::Cpu(host) => host.pointer_wheel(dx, dy, uptime_ms),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(host) => host.pointer_wheel(dx, dy, uptime_ms),
        }
    }

    pub fn key_event(
        &mut self,
        key: crate::input::KeyCode,
        shortcut: crate::input::KeyCode,
        event_type: KeyEventType,
    ) -> bool {
        match self {
            Self::Cpu(host) => host.key_event(key, shortcut, event_type),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(host) => host.key_event(key, shortcut, event_type),
        }
    }
}

pub(super) fn parse_tab(slug: &str) -> Option<DemoTab> {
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

fn create_demo_host(width: u32, height: u32, scale: f32, tab_slug: Option<&str>) -> CranposeHost {
    install_platform_backends();
    let initial_tab = tab_slug.and_then(parse_tab);
    CranposeHost::new(
        width,
        height,
        scale,
        SystemTheme::Dark,
        DEMO_FONTS,
        move || EmbeddedDemoApp(initial_tab),
    )
}
