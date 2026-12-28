//! CPU `PixelsRenderer` host (`CranposeHost`) composing primary and `Modifier::window` surfaces
//! through [`cranos_ui_host::compositor`] and [`KernelUiHal`].

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::desktop_host_openai_hotpath::ControlOwnerKind;
use cranos_runtime::kernel_cranpose_clip_search_hotpath::rgba_resize_zero_once;
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::{
    InlineList, format_control_owner_stack,
};
use cranos_shell::edge;
use cranos_ui_host::compositor::{
    composite_surface_strips_via_hal, flush_cpu_frame_via_hal, paint_window_decorations_via_hal,
};
use cranos_ui_host::geometry::{ScreenControl, plan_fast_blit_rect};
use cranos_ui_host::hal::CranosHal;
use cranpose::window_host::WindowHost;
use cranpose_app_shell::{AppShell, RootId, default_root_key};
use cranpose_core::NodeId;
use cranpose_foundation::{PointerButton, PointerSource};
use cranpose_render_common::{HitTestTarget, RenderScene, text_fonts::TextFonts};
use cranpose_render_pixels::{Picture, PixelRect, PixelsRenderer};
use cranpose_services::{SystemTheme, set_platform_system_theme};
use cranpose_ui::{KeyEventType, Modifiers, Point};

use super::controls::{ControlWindow, collect_controls};
use super::gpu_layers::{GpuShadows, LayerBuf, ShadePainter};
use super::hal_adapter::KernelUiHal;
use super::managed::{
    ActiveDrag, PressCallback, clip_rect, from_host_rect, intersect_rect, to_host_rect, union_rect,
};
use super::router::WindowRouter;
use crate::fb;
use crate::input::KeyCode;

pub(super) struct CachedSurface {
    picture: Picture,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) rgba: Vec<u8>,
    pub(super) content_rev: u64,
    pub(super) corners: edge::Corners,
    pub(super) seen: (i32, i32, i32, i32),
    copied_from: Option<u32>,
    wants_picture: bool,
}

impl CachedSurface {
    fn new(width: u32, height: u32) -> Self {
        Self {
            picture: Picture::default(),
            width,
            height,
            rgba: vec![0u8; width as usize * height as usize * 4],
            content_rev: 1,
            corners: edge::Corners::default(),
            seen: (0, 0, width as i32, height as i32),
            copied_from: None,
            wants_picture: false,
        }
    }

    fn use_scene(&mut self) {
        self.wants_picture = false;
        if self.copied_from.take().is_some() {
            self.picture = Picture::default();
        }
    }

    fn find_edge(&mut self, transparent: bool) -> bool {
        let seen = if transparent {
            edge::visible_part(&self.rgba, self.width, self.height)
        } else {
            (0, 0, self.width as i32, self.height as i32)
        };
        core::mem::replace(&mut self.seen, seen) != seen
    }

    fn set_corner(&mut self, radius: u32) {
        if self.corners.set(radius) {
            self.picture = Picture::default();
        }
    }

    fn ensure_size(&mut self, width: u32, height: u32) -> bool {
        if self.width == width && self.height == height {
            return false;
        }
        self.picture = Picture::default();
        self.wants_picture |= self.copied_from.take().is_some();
        self.width = width;
        self.height = height;
        rgba_resize_zero_once(&mut self.rgba, width as usize * height as usize * 4);
        self.content_rev = self.content_rev.wrapping_add(1).max(1);
        true
    }

    fn update_from_renderer(
        &mut self,
        renderer: &mut PixelsRenderer,
        scale: f32,
        areas: &mut Vec<PixelRect>,
    ) -> Option<PixelRect> {
        areas.clear();
        renderer.update_picture(&mut self.picture, self.width, self.height, scale, areas);
        let mut changed = None;
        for &(mut area) in areas.iter() {
            if let Some(row) = self.copied_from
                && area.y + area.height > row
            {
                area.height = row.saturating_sub(area.y);
                self.wants_picture = true;
            }
            if area.width == 0 || area.height == 0 {
                continue;
            }
            changed = union_rect(changed, area);
            renderer.draw_picture_area_in_frame(&self.picture, area, &mut self.rgba, self.width);
        }
        if changed.is_some() {
            self.corners.cut(&mut self.rgba, self.width, self.height);
            self.content_rev = self.content_rev.wrapping_add(1).max(1);
        }
        changed
    }
}

fn new_pixels_renderer(fonts: &TextFonts, transparent: bool) -> PixelsRenderer {
    let mut renderer = PixelsRenderer::with_text_fonts(fonts.clone());
    renderer.set_transparent_background(transparent);
    renderer
}

/// CPU `PixelsRenderer` host that renders primary and `Modifier::window` surfaces
/// and composites union damage flicker-free into `fb::Framebuffer::shadow`.
pub struct CranposeHost {
    shell: AppShell<PixelsRenderer>,
    router: WindowRouter,
    text_fonts: TextFonts,
    width_px: u32,
    height_px: u32,
    primary: CachedSurface,
    window_surfaces: Vec<(NodeId, CachedSurface)>,
    gpu_shadows: GpuShadows,
    areas_scratch: Vec<PixelRect>,
    shade: ShadePainter,
    needs_initial_paint: bool,
    hidden: bool,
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

    pub fn set_hidden(&mut self, hidden: bool) {
        self.hidden = hidden;
        self.needs_initial_paint = true;
    }

    pub fn set_work_area(&mut self, top: f32, bottom: f32) {
        self.router.set_work_area(top, bottom);
    }

    pub fn set_on_press(&mut self, callback: PressCallback) {
        self.router.set_on_press(callback);
    }

    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.router.set_modifiers(&mut self.shell, modifiers);
    }

    pub fn modifiers(&self) -> Modifiers {
        self.router.modifiers()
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

    pub fn raise_window_matching(
        &mut self,
        pred: impl FnMut(&str, Option<cranpose::WindowState>) -> bool,
    ) -> bool {
        self.router.raise_window_matching(&mut self.shell, pred)
    }

    pub fn raise_window_by_state(&mut self, state: cranpose::WindowState) -> bool {
        self.router.raise_window_by_state(&mut self.shell, state)
    }

    pub fn top_normal_window(&self) -> Option<(&str, Option<cranpose::WindowState>)> {
        self.router.top_normal_window()
    }

    pub fn active_window_state(&self) -> Option<cranpose::WindowState> {
        self.router
            .windows
            .iter()
            .find(|w| w.visible && self.router.active_root() == RootId::Window(w.id))
            .and_then(|w| w.window.state())
    }

    pub fn pressed_window_state(&self) -> Option<cranpose::WindowState> {
        let router = &self.router;
        let RootId::Window(id) = router
            .pressed_root
            .filter(|_| router.pressed_buttons != 0)?
        else {
            return None;
        };
        router
            .window_index(id)
            .and_then(|index| router.windows[index].window.state())
    }

    pub fn start_move_drag_by_state(&mut self, state: cranpose::WindowState) -> bool {
        let Some(win) = self
            .router
            .windows
            .iter()
            .rev()
            .find(|w| w.visible && w.window.state() == Some(state))
        else {
            return false;
        };
        let id = win.id;
        let grab_dx = self.router.cursor_x - win.outer_x;
        let grab_dy = self.router.cursor_y - win.outer_y;
        self.router.active_drag = Some(ActiveDrag::Move {
            id,
            grab_dx,
            grab_dy,
        });
        true
    }

    fn draw_area(&mut self, hw_fb: &mut fb::Framebuffer, d: PixelRect, scale: f32) {
        let (sw, sh) = (self.width_px, self.height_px);
        let active_root = self.router.active_root;
        let d_host = to_host_rect(d);
        hw_fb.composite_rgba_rect(
            d.x as i32,
            d.y as i32,
            d.width,
            d.height,
            d.x,
            d.y,
            self.primary.width,
            &self.primary.rgba,
            false,
        );

        for win in &self.router.windows {
            if !win.visible {
                continue;
            }
            let Some(wdmg) = win.damage_rect(scale, sw, sh) else {
                continue;
            };
            if intersect_rect(wdmg, d).is_none() {
                continue;
            }
            let ox = libm::roundf(win.outer_x * scale) as i32;
            let oy = libm::roundf(win.outer_y * scale) as i32;
            let (ow_f, oh_f) = win.outer_size();
            let ow = libm::roundf(ow_f * scale) as i32;
            let oh = libm::roundf(oh_f * scale) as i32;
            let cached_surface = self
                .window_surfaces
                .iter()
                .find(|(id, _)| *id == win.id)
                .map(|(_, cached)| cached);
            if win.shadow {
                let strength = edge::strength(active_root == RootId::Window(win.id), win.level);
                let seen = cached_surface
                    .filter(|_| !win.decorations)
                    .map(|cached| cached.seen);
                let (left, top, right, bottom) = seen.unwrap_or((0, 0, ow, oh));
                let body = (ox + left, oy + top, ox + right, oy + bottom);
                self.shade.paint(
                    hw_fb,
                    body,
                    win.corner_px(scale) as i32,
                    wdmg,
                    d,
                    scale,
                    strength,
                );
            }
            let mut hal = KernelUiHal::new(hw_fb);
            if win.decorations {
                let focused = active_root == RootId::Window(win.id);
                paint_window_decorations_via_hal(
                    &mut hal, ox, oy, ow, oh, scale, focused, &win.title, d_host,
                );
            }
            let (cx, cy) = win.content_origin();
            let cx_px = libm::roundf(cx * scale) as i32;
            let cy_px = libm::roundf(cy * scale) as i32;
            let Some(cached) = cached_surface else {
                continue;
            };
            let _ = composite_surface_strips_via_hal(
                &mut hal,
                cx_px,
                cy_px,
                cached.width,
                cached.height,
                cached.corners.radius(),
                win.transparent,
                &cached.rgba,
                d_host,
                sw,
                sh,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fast_blit_window_body_by_state(
        &mut self,
        state: cranpose::WindowState,
        body_top_px: u32,
        frame_w: u32,
        frame_h: u32,
        rgba: &[u8],
        hw_fb: &mut fb::Framebuffer,
        show_cursor: bool,
    ) -> bool {
        if self.hidden
            || (self.router.scale - 1.0).abs() >= 0.001
            || self.needs_initial_paint
            || self.router.z_dirty
            || self.router.active_drag.is_some()
            || !self.router.removed_damage.is_empty()
        {
            return false;
        }
        let expected_bytes = (frame_w as usize)
            .checked_mul(frame_h as usize)
            .and_then(|px| px.checked_mul(4));
        if expected_bytes != Some(rgba.len()) {
            return false;
        }
        let Some(idx) = self.router.windows.iter().position(|w| {
            w.visible
                && w.presented
                && !w.decorations
                && w.window.state() == Some(state)
                && self.router.active_root == RootId::Window(w.id)
        }) else {
            return false;
        };
        let win = &self.router.windows[idx];
        let (cw, ch) = win.content_pixel_size(1.0);
        let (cx, cy) = win.content_origin();
        let cx_px = libm::roundf(cx) as i32;
        let cy_px = libm::roundf(cy) as i32;
        let win_id = win.id;
        let Some(surf_idx) = self
            .window_surfaces
            .iter()
            .position(|(id, _)| *id == win_id)
        else {
            return false;
        };
        if self.window_surfaces[surf_idx].1.width != cw
            || self.window_surfaces[surf_idx].1.height != ch
        {
            return false;
        }
        let corner = self.window_surfaces[surf_idx].1.corners.radius();
        let mut above_rects = [None; 32];
        let mut above_len = 0usize;
        for above in &self.router.windows[idx + 1..] {
            if !above.visible {
                continue;
            }
            if let Some(admg) = above.damage_rect(1.0, self.width_px, self.height_px) {
                if above_len < above_rects.len() {
                    above_rects[above_len] = Some(to_host_rect(admg));
                    above_len += 1;
                } else {
                    return false;
                }
            }
        }
        let Some(fast_clip) = plan_fast_blit_rect(
            cx_px,
            cy_px,
            cw,
            ch,
            body_top_px,
            frame_w,
            frame_h,
            corner,
            self.width_px,
            self.height_px,
            &above_rects[..above_len],
        ) else {
            return false;
        };
        let body_screen = fast_clip.body_screen;
        let cached = &mut self.window_surfaces[surf_idx].1;
        let stride_bytes = (cw as usize) * 4;
        cached.rgba[body_top_px as usize * stride_bytes..].copy_from_slice(rgba);
        let line = cranos_shell::theme::palette().outline;
        cached
            .corners
            .line(&mut cached.rgba, cw, ch, body_top_px..ch, line);
        cached.corners.cut(&mut cached.rgba, cw, ch);
        cached.content_rev = cached.content_rev.wrapping_add(1).max(1);
        cached.copied_from = Some(body_top_px);

        if crate::nvgpu_ui::is_ready()
            && self
                .router
                .windows
                .iter()
                .all(|w| !w.visible || !w.decorations)
        {
            match self.try_present_gpu(hw_fb, false, show_cursor, false) {
                crate::gpu_compositor::GpuComposeOutcome::Presented { .. }
                | crate::gpu_compositor::GpuComposeOutcome::Idle => return true,
                crate::gpu_compositor::GpuComposeOutcome::UseCpuFallback => {}
            }
        }

        let cached = &self.window_surfaces[surf_idx].1;
        hw_fb.hide_cursor();
        let top = body_top_px.max(corner);
        let copy = |hw_fb: &mut fb::Framebuffer, x: u32, y: u32, w: u32, h: u32| {
            let (dst_x, dst_y) = (cx_px + x as i32, cy_px + y as i32);
            hw_fb.composite_rgba_rect(dst_x, dst_y, w, h, x, y, cw, &cached.rgba, false);
        };
        copy(hw_fb, 0, top, cw, ch - corner - top);
        copy(hw_fb, corner, ch - corner, cw - 2 * corner, corner);
        if body_top_px < corner {
            copy(
                hw_fb,
                corner,
                body_top_px,
                cw - 2 * corner,
                corner - body_top_px,
            );
        }
        for area in fast_clip.corner_redraws.into_iter().flatten() {
            self.draw_area(hw_fb, from_host_rect(area), 1.0);
        }
        hw_fb.flush_shadow_rect(
            body_screen.x,
            body_screen.y,
            body_screen.width,
            body_screen.height,
        );
        if show_cursor || fb::is_live_cursor_active() {
            let (cur_x, cur_y) = fb::live_cursor_pos();
            hw_fb.draw_cursor(cur_x, cur_y);
        }
        true
    }

    fn cached_surface(&mut self, state: cranpose::WindowState) -> Option<&mut CachedSurface> {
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

    pub fn wants_picture(&mut self, state: cranpose::WindowState) -> bool {
        self.cached_surface(state)
            .is_some_and(|cached| cached.wants_picture)
    }

    pub fn use_scene(&mut self, state: cranpose::WindowState) {
        if let Some(cached) = self.cached_surface(state) {
            cached.use_scene();
        }
    }

    pub fn window_count(&self) -> usize {
        self.router.windows.len()
    }

    pub fn active_root(&self) -> RootId {
        self.router.active_root()
    }

    pub fn hovered_root(&self) -> RootId {
        self.router.hovered_root()
    }

    pub fn debug_summary(&self) -> String {
        self.router.debug_summary()
    }

    pub fn hide_ring(&mut self) {
        let changed = {
            let _scope = self.shell.app_context().enter_scope();
            if cranpose_ui::set_keyboard_focus_visible(false) {
                cranpose_ui::request_render_invalidation();
                true
            } else {
                false
            }
        };
        if changed {
            self.shell.mark_dirty();
        }
    }

    pub fn controls(&mut self) -> Vec<ScreenControl> {
        let mut windows = InlineList::<ControlWindow<'_>, 16>::new();
        for w in self.router.windows.iter().rev().filter(|w| w.visible) {
            windows.push(ControlWindow::new(w));
        }
        let scale = self.router.scale;
        windows.push(ControlWindow {
            root: RootId::Primary,
            title: "",
            id: 0,
            owner: format_control_owner_stack(ControlOwnerKind::Shell),
            origin: (0.0, 0.0),
            size: (self.width_px as f32 / scale, self.height_px as f32 / scale),
        });

        let mut out = Vec::with_capacity(windows.len() * 16);
        let mut found = Vec::with_capacity(64);
        self.shell.set_semantics_enabled(true);
        let shell = &mut self.shell;
        let router = &self.router;
        windows.drain_each(|window| {
            router.window_host.in_scope(|| {
                let Some(mut surface) = shell.surface(window.root) else {
                    return;
                };
                found.clear();
                surface.with_semantics_tree(|tree| {
                    if let Some(tree) = tree {
                        let (w, h) = window.size;
                        collect_controls(tree.root(), &window, (0.0, 0.0, w, h), &mut found);
                    }
                });
                let origin = window.origin;
                for (node, mut c) in found.drain(..) {
                    let (cx, cy) = (c.x + c.w * 0.5, c.y + c.h * 0.5);
                    let on_top = router.hit_test(origin.0 + cx, origin.1 + cy) == window.root;
                    c.reachable = on_top
                        && (!c.clickable
                            || surface
                                .scene()
                                .hit_test(cx, cy)
                                .iter()
                                .any(|hit| hit.node_id() == node));
                    c.x += origin.0;
                    c.y += origin.1;
                    out.push(c);
                }
            });
        });
        self.shell.set_semantics_enabled(false);
        out
    }

    fn sync_window_surfaces(&mut self) -> bool {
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

    fn try_present_gpu(
        &mut self,
        hw_fb: &mut fb::Framebuffer,
        force_full: bool,
        show_cursor: bool,
        pace_vsync: bool,
    ) -> crate::gpu_compositor::GpuComposeOutcome {
        let scale = self.router.scale;
        let active_root = self.router.active_root;
        let mut focused_host_id = None;
        self.gpu_shadows
            .sync(&self.router.windows, &self.window_surfaces, scale);
        let mut layers = LayerBuf::with_capacity(self.router.windows.len() * 5);
        for win in &self.router.windows {
            let Some((_, cached)) = self.window_surfaces.iter().find(|(id, _)| *id == win.id)
            else {
                continue;
            };
            let host_id = win
                .window
                .state()
                .and_then(crate::live_window::v2_host_id_for_state)
                .unwrap_or(win.native_host_id);
            if win.visible && active_root == RootId::Window(win.id) {
                focused_host_id = Some(host_id);
            }
            let (cx, cy) = win.content_origin();
            let strength = edge::strength(active_root == RootId::Window(win.id), win.level);
            self.gpu_shadows
                .push(win, scale, strength as u8, &mut layers);
            layers.push(crate::gpu_compositor::DesktopLayerInput {
                host_id,
                node_id: win.native_host_id.0,
                dst_x: libm::roundf(cx * scale) as i32,
                dst_y: libm::roundf(cy * scale) as i32,
                width: cached.width,
                height: cached.height,
                content_rev: cached.content_rev,
                visible: win.visible,
                translucent: win.transparent || cached.corners.radius() > 0,
                opacity: 255,
                backdrop_blur_radius: 0,
                rgba: &cached.rgba,
            });
        }
        let had_cursor = show_cursor || fb::is_live_cursor_active();
        if had_cursor {
            hw_fb.hide_cursor();
        }
        let outcome = crate::gpu_compositor::compose_and_present(
            self.width_px,
            self.height_px,
            &self.primary.rgba,
            self.primary.content_rev,
            layers.as_slice(),
            focused_host_id,
            force_full,
            pace_vsync,
        );
        match outcome {
            crate::gpu_compositor::GpuComposeOutcome::Presented {
                skipped_busy: false,
            } => {
                self.windows_shown();
                if had_cursor {
                    let (cx, cy) = fb::live_cursor_pos();
                    hw_fb.draw_cursor_direct(cx, cy, false);
                }
            }
            crate::gpu_compositor::GpuComposeOutcome::Presented { skipped_busy: true }
            | crate::gpu_compositor::GpuComposeOutcome::Idle => {
                if had_cursor {
                    let (cx, cy) = fb::live_cursor_pos();
                    hw_fb.draw_cursor_direct(cx, cy, false);
                }
            }
            crate::gpu_compositor::GpuComposeOutcome::UseCpuFallback => {}
        }
        outcome
    }

    pub fn tick_and_present(
        &mut self,
        now_nanos: u64,
        hw_fb: &mut fb::Framebuffer,
        force_full: bool,
        show_cursor: bool,
    ) -> bool {
        if self.hidden {
            return false;
        }
        let frame_t0 = crate::cpu::now_nanos();
        let painted = self.tick_and_present_inner(now_nanos, hw_fb, force_full, show_cursor);
        if painted {
            crate::gpu_compositor::record_ui_frame_us(
                crate::cpu::now_nanos().saturating_sub(frame_t0) / 1000,
            );
        }
        painted
    }

    fn windows_shown(&self) {
        crate::native::shown(
            self.router
                .windows
                .iter()
                .filter(|win| win.visible)
                .filter_map(|win| win.window.state()),
        );
    }

    fn tick_and_present_inner(
        &mut self,
        now_nanos: u64,
        hw_fb: &mut fb::Framebuffer,
        force_full: bool,
        show_cursor: bool,
    ) -> bool {
        self.router.in_scope(|| {
            self.shell.run_pending_tasks();
            let _ = self.shell.update_at_frame_time_nanos(now_nanos);
        });
        if self.sync_window_surfaces() {
            self.router.in_scope(|| {
                let _ = self.shell.update_without_frame();
            });
            let _ = self.sync_window_surfaces();
        }

        let scale = self.router.scale;
        let (sw, sh) = (self.width_px, self.height_px);
        let mut damage = if force_full || self.needs_initial_paint {
            self.needs_initial_paint = false;
            Some(PixelRect {
                x: 0,
                y: 0,
                width: sw,
                height: sh,
            })
        } else {
            None
        };

        for gone in self.router.removed_damage.drain(..) {
            damage = union_rect(damage, gone);
        }

        let primary = &mut self.primary;
        let areas = &mut self.areas_scratch;
        if let Some(p_dirty) = self
            .shell
            .primary()
            .with_renderer(|r| primary.update_from_renderer(r, scale, areas))
        {
            damage = union_rect(damage, p_dirty);
        }

        let z_dirty = core::mem::take(&mut self.router.z_dirty);
        let active_root = self.router.active_root;
        for win in &mut self.router.windows {
            if !win.visible {
                continue;
            }
            let cur_dmg = win.damage_rect(scale, sw, sh);
            let active = active_root == RootId::Window(win.id);
            let faded = win.shadow && win.prev_active != active;
            win.prev_active = active;
            if win.prev_damage != cur_dmg || z_dirty || faded {
                if let Some(prev) = win.prev_damage {
                    damage = union_rect(damage, prev);
                }
                if let Some(cur) = cur_dmg {
                    damage = union_rect(damage, cur);
                }
                win.prev_damage = cur_dmg;
            }
            let (cw_px, ch_px) = win.content_pixel_size(scale);
            let Some((_, cached)) = self
                .window_surfaces
                .iter_mut()
                .find(|(id, _)| *id == win.id)
            else {
                continue;
            };
            let resized = cached.ensure_size(cw_px, ch_px);
            let w_dirty = self
                .shell
                .surface(RootId::Window(win.id))
                .and_then(|mut s| {
                    s.with_renderer(|r| cached.update_from_renderer(r, scale, areas))
                });
            let (cx, cy) = win.content_origin();
            let cx_px = libm::roundf(cx * scale) as i32;
            let cy_px = libm::roundf(cy * scale) as i32;
            let moved =
                (resized || w_dirty.is_some()) && win.shadow && cached.find_edge(win.transparent);
            if resized || moved {
                if let Some(cur) = cur_dmg {
                    damage = union_rect(damage, cur);
                }
            } else if let Some(wd) = w_dirty
                && let Some(screen_wd) = clip_rect(
                    cx_px + wd.x as i32,
                    cy_px + wd.y as i32,
                    cx_px + (wd.x + wd.width) as i32,
                    cy_px + (wd.y + wd.height) as i32,
                    sw,
                    sh,
                )
            {
                damage = union_rect(damage, screen_wd);
            }
            if !win.presented {
                win.window.set_presented(true);
                win.presented = true;
            }
        }

        let gpu_retry = crate::gpu_compositor::has_pending_retry();
        let cpu_takeover_pending =
            crate::gpu_compositor::needs_cpu_full_redraw() && !crate::gpu_compositor::prefers_gpu();
        if damage.is_none() && !gpu_retry && !cpu_takeover_pending {
            self.windows_shown();
            return false;
        }

        if crate::nvgpu_ui::is_ready()
            && self
                .router
                .windows
                .iter()
                .all(|w| !w.visible || !w.decorations)
        {
            match self.try_present_gpu(hw_fb, force_full, show_cursor, false) {
                crate::gpu_compositor::GpuComposeOutcome::Presented { skipped_busy } => {
                    return !skipped_busy;
                }
                crate::gpu_compositor::GpuComposeOutcome::Idle => return false,
                crate::gpu_compositor::GpuComposeOutcome::UseCpuFallback => {}
            }
        }

        let cpu_takeover_full = crate::gpu_compositor::take_cpu_full_redraw_needed();
        let Some(d) = (if cpu_takeover_full {
            Some(PixelRect {
                x: 0,
                y: 0,
                width: sw,
                height: sh,
            })
        } else {
            damage
        }) else {
            return false;
        };
        let d_host = to_host_rect(d);
        let cpu_t0 = {
            let mut hal = KernelUiHal::new(hw_fb);
            let t0 = hal.now_nanos();
            hal.count_cpu_redrawn_px(d_host.area_px());
            hal.hide_cursor();
            t0
        };
        self.draw_area(hw_fb, d, scale);
        self.windows_shown();
        let mut hal = KernelUiHal::new(hw_fb);
        flush_cpu_frame_via_hal(&mut hal, d_host, cpu_t0, show_cursor);
        true
    }
}
