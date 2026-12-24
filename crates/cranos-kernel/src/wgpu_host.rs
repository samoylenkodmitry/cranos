//! Direct bare-metal GPU host pairing Cranpose's `AppShell<WgpuRenderer>` with
//! [`WindowRouter`] and CranOS's `wgpu::custom` backend, matching `desktop`,
//! `ios`, and `web` `WgpuRenderer` initialization directly.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Arc;

use cranpose::GpuContext;
use cranpose::window_host::WindowHost;
use cranpose_app_shell::{AppShell, RootId, default_root_key};
use cranpose_core::NodeId;
use cranpose_foundation::{PointerButton, PointerSource};
use cranpose_render_common::{Renderer, text_fonts::TextFonts};
use cranpose_render_wgpu::{GpuTarget, WgpuRenderer, WgpuTextSystem};
use cranpose_services::{SystemTheme, set_platform_system_theme};
use cranpose_ui::{KeyEventType, Modifiers, Point};

use crate::cranpose_host::WindowRouter;
use crate::input::KeyCode;
use crate::nvgpu_ui::PresentStats;
use crate::wgpu_custom::{DoubleBufferedTarget, composite_texture_over, create_gpu_context};

struct GpuWindowTarget {
    id: NodeId,
    width: u32,
    height: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl GpuWindowTarget {
    fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        id: NodeId,
        width: u32,
        height: u32,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cranos_window_surface"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            id,
            width: w,
            height: h,
            texture,
            view,
        }
    }
}

fn new_wgpu_renderer(
    gpu: &GpuContext,
    text_system: &WgpuTextSystem,
    format: wgpu::TextureFormat,
    scale: f32,
    transparent: bool,
) -> WgpuRenderer {
    let mut renderer = WgpuRenderer::with_text_system(text_system.clone());
    renderer.set_root_scale(scale);
    renderer.set_transparent_background(transparent);
    renderer.init_gpu(GpuTarget::on_adapter(
        &gpu.adapter,
        Arc::clone(&gpu.device),
        Arc::clone(&gpu.queue),
        format,
    ));
    renderer
}

/// Multi-window Cranpose GPU host backed directly by `AppShell<WgpuRenderer>` and `wgpu::custom`.
pub struct CranposeWgpuHost {
    shell: AppShell<WgpuRenderer>,
    router: WindowRouter,
    gpu: GpuContext,
    text_system: WgpuTextSystem,
    format: wgpu::TextureFormat,
    width_px: u32,
    height_px: u32,
    scale: f32,
    dirty: bool,
    target: DoubleBufferedTarget,
    win_targets: Vec<GpuWindowTarget>,
    pending_flip: bool,
}

impl CranposeWgpuHost {
    pub fn new(
        width_px: u32,
        height_px: u32,
        scale: f32,
        theme: SystemTheme,
        fonts: &[&'static [u8]],
        content: impl FnMut() + 'static,
    ) -> Result<Self, String> {
        set_platform_system_theme(theme);
        let w = width_px.clamp(1, 4096);
        let h = height_px.clamp(1, 4096);
        let (instance, adapter, device, queue) = create_gpu_context()?;
        let format = wgpu::TextureFormat::Bgra8Unorm;
        let target = DoubleBufferedTarget::new(&device, w, h, format);
        let gpu = GpuContext {
            instance,
            adapter,
            device,
            queue,
        };
        let text_system = WgpuTextSystem::from_text_fonts(TextFonts::from_fonts_or_default(fonts));
        let renderer = new_wgpu_renderer(&gpu, &text_system, format, scale, false);
        let logical_w = w as f32 / scale;
        let logical_h = h as f32 / scale;
        let window_host = WindowHost::new();
        let router = WindowRouter::new(window_host, w, h, scale);
        let provided = gpu.clone().provide(content);
        let mut shell = router.in_scope(|| {
            AppShell::new_with_size_and_density(
                renderer,
                default_root_key(),
                provided,
                (w, h),
                (logical_w, logical_h),
                scale,
            )
        });
        shell.use_system_clipboard();
        {
            let mut primary = shell.primary();
            primary.set_pointer_source(PointerSource::Mouse);
            primary.set_screen_origin(Some(Point::ZERO));
            primary.set_cursor(logical_w * 0.5, logical_h * 0.5);
        }
        let mut host = Self {
            shell,
            router,
            gpu,
            text_system,
            format,
            width_px: w,
            height_px: h,
            scale,
            dirty: true,
            target,
            win_targets: Vec::new(),
            pending_flip: false,
        };
        host.sync_window_surfaces();
        Ok(host)
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
        self.shell.mark_dirty();
    }

    pub fn modifiers(&self) -> Modifiers {
        self.router.modifiers()
    }

    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.router.set_modifiers(&mut self.shell, modifiers);
    }

    pub fn pointer_move(&mut self, lx: f32, ly: f32) -> bool {
        self.router.pointer_move(&mut self.shell, lx, ly)
    }

    pub fn pointer_button(&mut self, button: PointerButton, pressed: bool) -> bool {
        self.router.pointer_button(&mut self.shell, button, pressed)
    }

    pub fn pointer_wheel(&mut self, dx: f32, dy: f32, uptime_ms: u64) -> bool {
        self.router
            .pointer_wheel(&mut self.shell, dx, dy, uptime_ms)
    }

    pub fn key_event(&mut self, key: KeyCode, shortcut: KeyCode, event_type: KeyEventType) -> bool {
        self.router.key_event(&mut self.shell, key, shortcut, event_type)
    }

    pub fn sync_window_surfaces(&mut self) -> bool {
        let gpu = &self.gpu;
        let text_system = &self.text_system;
        let format = self.format;
        let scale = self.scale;
        let sync = self.router.sync_windows(
            &mut self.shell,
            |s| s,
            |s, id, px_size, logical_size, transparent| {
                let renderer = new_wgpu_renderer(gpu, text_system, format, scale, transparent);
                s.add_window_surface(id, renderer, px_size, logical_size);
            },
            |s, id| {
                let _ = s.remove_window_surface(id);
            },
        );
        if !sync.removed.is_empty() {
            self.win_targets.retain(|wt| !sync.removed.contains(&wt.id));
        }
        for (id, transparent) in sync.transparency_changed {
            if let Some(mut surface) = self.shell.surface(RootId::Window(id)) {
                surface.with_renderer(|r| r.set_transparent_background(transparent));
            }
        }
        sync.layout_changed
    }

    fn ensure_window_target(
        win_targets: &mut Vec<GpuWindowTarget>,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        id: NodeId,
        width: u32,
        height: u32,
    ) -> usize {
        if let Some(idx) = win_targets.iter().position(|wt| wt.id == id) {
            if win_targets[idx].width != width || win_targets[idx].height != height {
                win_targets[idx] = GpuWindowTarget::new(device, format, id, width, height);
            }
            idx
        } else {
            win_targets.push(GpuWindowTarget::new(device, format, id, width, height));
            win_targets.len() - 1
        }
    }

    pub fn render_at_nanos(&mut self, now_nanos: Option<u64>, force: bool) -> Result<bool, String> {
        let (width, height) = (self.width_px, self.height_px);
        let should_draw = self.router.in_scope(|| {
            self.shell.run_pending_tasks();
            match now_nanos {
                Some(ns) => {
                    let _ = self.shell.update_at_frame_time_nanos(ns);
                }
                None => {
                    let _ = self.shell.update();
                }
            }
            let owed = self.shell.take_frame_owed();
            self.dirty |= force || owed || self.shell.needs_redraw();
            self.dirty
        });
        if should_draw {
            let (tex, tv) = self.target.back();
            let _ = self
                .router
                .in_scope(|| self.shell.renderer().render(tex, tv, width, height))
                .map_err(|e| format!("WgpuRenderer::render failed: {e:?}"))?;
            self.dirty = false;
        }
        let changed = self.sync_window_surfaces();
        let visible = self.router.visible_windows();
        if !should_draw && !changed && visible.is_empty() {
            return Ok(false);
        }
        if !visible.is_empty() {
            self.router.in_scope(|| {
                let _ = self.shell.update_without_frame();
            });
            let (back_tex, _) = self.target.back();
            for win in visible {
                let idx = Self::ensure_window_target(
                    &mut self.win_targets,
                    &self.gpu.device,
                    self.format,
                    win.id,
                    win.content_w_px,
                    win.content_h_px,
                );
                let slot = &self.win_targets[idx];
                let rendered = self.router.in_scope(|| {
                    let Some(mut surface) = self.shell.surface(RootId::Window(win.id)) else {
                        return false;
                    };
                    surface
                        .renderer()
                        .render(&slot.texture, &slot.view, slot.width, slot.height)
                        .is_ok()
                });
                if rendered {
                    composite_texture_over(
                        back_tex,
                        &slot.texture,
                        win.content_x_px,
                        win.content_y_px,
                        win.transparent,
                    )?;
                    self.router.mark_presented(win.id);
                }
            }
        }
        Ok(true)
    }

    pub fn render_frame(&mut self) -> Result<bool, String> {
        self.render_at_nanos(None, false)
    }

    pub fn flip(&mut self, present_gop: bool) -> Result<Option<PresentStats>, String> {
        self.target.flip(present_gop)
    }

    #[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
    pub fn flips(&self) -> u64 {
        self.target.flips()
    }

    #[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
    pub fn readback_front_pixels(&self) -> Vec<u8> {
        self.target.readback_front_pixels()
    }

    pub fn tick(&mut self) -> bool {
        if self.pending_flip {
            match self.target.flip_paced(true, true) {
                Ok(Some(ps)) => {
                    self.pending_flip = ps.skipped_busy;
                    return !ps.skipped_busy;
                }
                Ok(None) => {
                    self.pending_flip = false;
                    return false;
                }
                Err(_) => {
                    // Keep `pending_flip = true` and visible front intact to retry next tick.
                    return false;
                }
            }
        }
        if let Ok(true) = self.render_frame() {
            match self.target.flip_paced(true, true) {
                Ok(Some(ps)) => {
                    self.pending_flip = ps.skipped_busy;
                    return !ps.skipped_busy;
                }
                Ok(None) => return false,
                Err(_) => {
                    self.pending_flip = true;
                    return false;
                }
            }
        }
        false
    }
}
