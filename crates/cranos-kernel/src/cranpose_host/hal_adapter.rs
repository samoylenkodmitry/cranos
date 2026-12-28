//! Bare-metal [`CranosHal`] implementation adapting `fb::Framebuffer`, `gpu_compositor`,
//! `nvgpu_ui`, and `cpu::now_nanos` for `cranos_ui_host` compositing routines.

use cranos_runtime::focus_contract::HostWindowId;
use cranos_ui_host::hal::{CranosHal, GpuPresentOutcome, SurfaceLayerInput};

use crate::fb;

pub(super) struct KernelUiHal<'a> {
    pub(super) fb: &'a mut fb::Framebuffer,
}

impl<'a> KernelUiHal<'a> {
    #[inline]
    pub(super) fn new(fb: &'a mut fb::Framebuffer) -> Self {
        Self { fb }
    }
}

impl CranosHal for KernelUiHal<'_> {
    #[inline]
    fn now_nanos(&self) -> u64 {
        crate::cpu::now_nanos()
    }

    #[inline]
    fn composite_rgba_rect(
        &mut self,
        dst_x: i32,
        dst_y: i32,
        width: u32,
        height: u32,
        src_x: u32,
        src_y: u32,
        src_stride_px: u32,
        rgba: &[u8],
        blend: bool,
    ) {
        self.fb.composite_rgba_rect(
            dst_x,
            dst_y,
            width,
            height,
            src_x,
            src_y,
            src_stride_px,
            rgba,
            blend,
        );
    }

    #[inline]
    fn darken_shadow_row(&mut self, x: u32, y: u32, coverage: &[u8], strength: u32) {
        self.fb.darken_shadow_row(x, y, coverage, strength);
    }

    #[inline]
    fn fill_shadow_rect_alpha(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        r: u8,
        g: u8,
        b: u8,
        a: u8,
    ) {
        self.fb.fill_shadow_rect_alpha(x, y, w, h, r, g, b, a);
    }

    #[inline]
    fn draw_shadow_text(
        &mut self,
        x: i32,
        y: i32,
        clip_x0: i32,
        clip_y0: i32,
        clip_x1: i32,
        clip_y1: i32,
        text: &str,
        r: u8,
        g: u8,
        b: u8,
    ) {
        self.fb
            .draw_shadow_text(x, y, clip_x0, clip_y0, clip_x1, clip_y1, text, r, g, b);
    }

    #[inline]
    fn flush_shadow_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
        self.fb.flush_shadow_rect(x, y, width, height);
    }

    #[inline]
    fn hide_cursor(&mut self) {
        self.fb.hide_cursor();
    }

    #[inline]
    fn draw_cursor(&mut self, x: u32, y: u32) {
        self.fb.draw_cursor(x, y);
    }

    #[inline]
    fn draw_cursor_direct(&mut self, x: u32, y: u32, restore_shadow: bool) {
        self.fb.draw_cursor_direct(x, y, restore_shadow);
    }

    #[inline]
    fn is_live_cursor_active(&self) -> bool {
        fb::is_live_cursor_active()
    }

    #[inline]
    fn live_cursor_pos(&self) -> (u32, u32) {
        fb::live_cursor_pos()
    }

    #[inline]
    fn gpu_is_ready(&self) -> bool {
        crate::nvgpu_ui::is_ready()
    }

    #[inline]
    fn gpu_has_pending_retry(&self) -> bool {
        crate::gpu_compositor::has_pending_retry()
    }

    #[inline]
    fn gpu_prefers_gpu(&self) -> bool {
        crate::gpu_compositor::prefers_gpu()
    }

    #[inline]
    fn gpu_needs_cpu_full_redraw(&self) -> bool {
        crate::gpu_compositor::needs_cpu_full_redraw()
    }

    #[inline]
    fn gpu_take_cpu_full_redraw_needed(&mut self) -> bool {
        crate::gpu_compositor::take_cpu_full_redraw_needed()
    }

    fn gpu_compose_and_present(
        &mut self,
        width_px: u32,
        height_px: u32,
        primary_rgba: &[u8],
        primary_rev: u64,
        layers: &[SurfaceLayerInput<'_>],
        focused_host_id: Option<HostWindowId>,
        force_full: bool,
        pace_vsync: bool,
    ) -> GpuPresentOutcome {
        let mut converted = alloc::vec::Vec::with_capacity(layers.len());
        for layer in layers {
            converted.push(crate::gpu_compositor::DesktopLayerInput {
                host_id: layer.host_id,
                node_id: layer.node_id,
                dst_x: layer.dst_x,
                dst_y: layer.dst_y,
                width: layer.width,
                height: layer.height,
                content_rev: layer.content_rev,
                visible: layer.visible,
                translucent: layer.translucent,
                opacity: layer.opacity,
                backdrop_blur_radius: layer.backdrop_blur_radius,
                rgba: layer.rgba,
            });
        }
        match crate::gpu_compositor::compose_and_present(
            width_px,
            height_px,
            primary_rgba,
            primary_rev,
            &converted,
            focused_host_id,
            force_full,
            pace_vsync,
        ) {
            crate::gpu_compositor::GpuComposeOutcome::Presented { skipped_busy } => {
                GpuPresentOutcome::Presented { skipped_busy }
            }
            crate::gpu_compositor::GpuComposeOutcome::Idle => GpuPresentOutcome::Idle,
            crate::gpu_compositor::GpuComposeOutcome::UseCpuFallback => {
                GpuPresentOutcome::UseCpuFallback
            }
        }
    }

    #[inline]
    fn count_cpu_redrawn_px(&mut self, pixels: u64) {
        crate::gpu_compositor::count_cpu_redrawn_px(pixels);
    }

    #[inline]
    fn record_ui_frame_us(&mut self, us: u64) {
        crate::gpu_compositor::record_ui_frame_us(us);
    }

    #[inline]
    fn record_cpu_frame_us(&mut self, us: u64) {
        crate::gpu_compositor::record_cpu_frame_us(us);
    }
}
