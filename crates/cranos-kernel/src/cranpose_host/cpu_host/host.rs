use alloc::vec::Vec;

use cranpose::window_host::WindowHost;
use cranpose_app_shell::{AppShell, RootId, default_root_key};
use cranpose_core::NodeId;
use cranpose_foundation::PointerSource;
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::{PixelRect, PixelsRenderer};
use cranpose_services::{SystemTheme, set_platform_system_theme};
use cranpose_ui::Point;

use super::super::gpu_layers::{GpuShadows, ShadePainter};
use super::super::router::WindowRouter;
use super::surface::{CachedSurface, new_pixels_renderer};

/// CPU `PixelsRenderer` host that renders primary and `Modifier::window` surfaces
/// and composites union damage flicker-free into `fb::Framebuffer::shadow`.
pub struct CranposeHost {
    pub(super) shell: AppShell<PixelsRenderer>,
    pub(super) router: WindowRouter,
    pub(super) text_fonts: TextFonts,
    pub(super) width_px: u32,
    pub(super) height_px: u32,
    pub(super) primary: CachedSurface,
    pub(super) window_surfaces: Vec<(NodeId, CachedSurface)>,
    pub(super) gpu_shadows: GpuShadows,
    pub(super) areas_scratch: Vec<PixelRect>,
    pub(super) shade: ShadePainter,
    pub(super) needs_initial_paint: bool,
    pub(super) hidden: bool,
}

impl CranposeHost {
    #[inline(never)]
    pub fn new(
        width_px: u32,
        height_px: u32,
        scale: f32,
        theme: SystemTheme,
        fonts: &[&'static [u8]],
        content: impl FnMut() + 'static,
    ) -> Self {
        set_platform_system_theme(theme);
        let text_fonts = TextFonts::from_fonts_or_default(fonts);
        let window_host = WindowHost::new();
        let logical_w = width_px as f32 / scale;
        let logical_h = height_px as f32 / scale;
        let mut shell = window_host.in_scope(|| {
            AppShell::new_with_size_and_density(
                new_pixels_renderer(&text_fonts, false),
                default_root_key(),
                content,
                (width_px, height_px),
                (logical_w, logical_h),
                scale,
            )
        });
        {
            let mut primary = shell.primary();
            primary.set_pointer_source(PointerSource::Mouse);
            primary.set_screen_origin(Some(Point::ZERO));
            primary.set_cursor(logical_w * 0.5, logical_h * 0.5);
        }
        let mut router = WindowRouter::new(window_host, width_px, height_px, scale);
        let fonts_ref = &text_fonts;
        let sync = router.sync_windows(
            &mut shell,
            |s| s,
            |s, id, px_size, logical_size, transparent| {
                let renderer = new_pixels_renderer(fonts_ref, transparent);
                s.add_window_surface(id, renderer, px_size, logical_size);
            },
            |s, id| {
                let _ = s.remove_window_surface(id);
            },
        );
        let mut window_surfaces = Vec::with_capacity(router.windows.len());
        for w in &router.windows {
            let (cw, ch) = w.content_pixel_size(scale);
            let mut cached = CachedSurface::new(cw, ch);
            cached.set_corner(w.corner_px(scale));
            window_surfaces.push((w.id, cached));
        }
        if sync.layout_changed {
            router.in_scope(|| {
                let _ = shell.update_without_frame();
            });
        }
        Self {
            shell,
            router,
            text_fonts,
            width_px,
            height_px,
            primary: CachedSurface::new(width_px, height_px),
            window_surfaces,
            gpu_shadows: GpuShadows::default(),
            areas_scratch: Vec::new(),
            shade: ShadePainter::default(),
            needs_initial_paint: true,
            hidden: false,
        }
    }

    pub(super) fn cached_surface(
        &mut self,
        state: cranpose::WindowState,
    ) -> Option<&mut CachedSurface> {
        let id = self
            .router
            .windows
            .iter()
            .find(|w| w.window.state() == Some(state))?
            .id;
        self.window_surfaces
            .iter_mut()
            .find(|(window, _)| *window == id)
            .map(|(_, cached)| cached)
    }

    pub(super) fn sync_window_surfaces(&mut self) -> bool {
        let fonts = &self.text_fonts;
        let sync = self.router.sync_windows(
            &mut self.shell,
            |s| s,
            |s, id, px_size, logical_size, transparent| {
                let renderer = new_pixels_renderer(fonts, transparent);
                s.add_window_surface(id, renderer, px_size, logical_size);
            },
            |s, id| {
                let _ = s.remove_window_surface(id);
            },
        );
        if !sync.removed.is_empty() {
            self.window_surfaces
                .retain(|(id, _)| !sync.removed.contains(id));
        }
        for (id, transparent) in sync.transparency_changed {
            if let Some(mut surface) = self.shell.surface(RootId::Window(id)) {
                surface.with_renderer(|r| r.set_transparent_background(transparent));
            }
        }
        if sync.any_changed || self.window_surfaces.len() != self.router.windows.len() {
            let scale = self.router.scale;
            for w in &self.router.windows {
                let (cw, ch) = w.content_pixel_size(scale);
                let corner = w.corner_px(scale);
                if let Some((_, cached)) =
                    self.window_surfaces.iter_mut().find(|(id, _)| *id == w.id)
                {
                    cached.ensure_size(cw, ch);
                    cached.set_corner(corner);
                } else {
                    let mut cached = CachedSurface::new(cw, ch);
                    cached.set_corner(corner);
                    self.window_surfaces.push((w.id, cached));
                }
            }
        }
        sync.layout_changed
    }
}
