use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compositor::SWAPCHAIN_SLOTS;
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    wgpu_host_back_slot, wgpu_host_clamp_surface_dims,
};
use cranos_runtime::quad_compositor::{QuadDamageCompositor, QuadFramePlan, QuadLayerDesc};
use cranos_ui_host::hal::{SwapchainFramePacer, WgpuCompositeStats};
use cranpose::GpuContext;
use cranpose::window_host::WindowHost;
use cranpose_app_shell::{AppShell, RootId, default_root_key};
use cranpose_foundation::{PointerButton, PointerSource};
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_wgpu::{WgpuRenderer, WgpuTextSystem};
use cranpose_services::{SystemTheme, set_platform_system_theme};
use cranpose_ui::{KeyEventType, Modifiers, Point};

use crate::cranpose_host::WindowRouter;
use crate::input::KeyCode;
use crate::wgpu_custom::{DoubleBufferedTarget, create_gpu_context};

use super::pipelines::QuadCompositorPipelines;
use super::targets::{GpuWindowTarget, OffscreenTarget, new_wgpu_renderer};

/// Multi-window Cranpose GPU host backed directly by `AppShell<WgpuRenderer>` and `wgpu::custom`.
pub struct CranposeWgpuHost {
    pub(super) shell: AppShell<WgpuRenderer>,
    pub(super) router: WindowRouter,
    pub(super) gpu: GpuContext,
    pub(super) text_system: WgpuTextSystem,
    pub(super) format: wgpu::TextureFormat,
    pub(super) width_px: u32,
    pub(super) height_px: u32,
    pub(super) scale: f32,
    pub(super) dirty: bool,
    pub(super) target: DoubleBufferedTarget,
    pub(super) primary_target: Option<OffscreenTarget>,
    pub(super) win_targets: Vec<GpuWindowTarget>,
    pub(super) quad_pipelines: Option<Box<QuadCompositorPipelines>>,
    pub(super) damage: QuadDamageCompositor,
    pub(super) layer_inputs: Vec<QuadLayerDesc>,
    pub(super) plan_scratch: QuadFramePlan,
    pub(super) stats: WgpuCompositeStats,
    pub(super) pacer: SwapchainFramePacer,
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
        let (w, h) = wgpu_host_clamp_surface_dims(width_px, height_px);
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
            primary_target: None,
            win_targets: Vec::with_capacity(8),
            quad_pipelines: None,
            damage: QuadDamageCompositor::new(w, h),
            layer_inputs: Vec::with_capacity(8),
            plan_scratch: QuadFramePlan {
                draws: Vec::with_capacity(8),
                ..QuadFramePlan::default()
            },
            stats: WgpuCompositeStats::default(),
            pacer: SwapchainFramePacer::new(crate::nvgpu_ui::is_ready()),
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
        self.router
            .key_event(&mut self.shell, key, shortcut, event_type)
    }

    #[allow(dead_code)]
    pub fn composite_stats(&self) -> WgpuCompositeStats {
        self.stats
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
            if let Ok(idx) = self.win_targets.binary_search_by_key(&id.0, |wt| wt.id.0) {
                self.win_targets[idx].target.force_redraw = true;
            }
        }
        sync.layout_changed
    }

    #[inline]
    pub(super) fn current_back_slot(&self) -> usize {
        wgpu_host_back_slot(self.target.flips(), SWAPCHAIN_SLOTS)
    }
}
