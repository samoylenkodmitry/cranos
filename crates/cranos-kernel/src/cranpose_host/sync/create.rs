use alloc::string::String;

use cranos_ui_host::geometry::{ChromeInsets, MIN_SURFACE_DIM};
use cranpose::WindowFocus;
use cranpose::window_host::HostWindow;
use cranpose_app_shell::{AppShell, RootId};
use cranpose_core::NodeId;
use cranpose_foundation::PointerSource;
use cranpose_render_common::Renderer;
use cranpose_ui::{Point, Size};

use super::super::managed::{ManagedWindow, NEXT_NATIVE_HOST_WINDOW_ID, least_dim};
use super::super::router::WindowRouter;

impl WindowRouter {
    pub(super) fn create_managed_window<R: Renderer<Error: core::fmt::Debug>, H>(
        &mut self,
        req: HostWindow,
        host_ctx: &mut H,
        shell_of: &mut impl FnMut(&mut H) -> &mut AppShell<R>,
        open_surface: &mut impl FnMut(&mut H, NodeId, (u32, u32), (f32, f32), bool),
    ) {
        let id = req.id();
        let req_size = req.requested_size();
        let req_pos = req.requested_position();
        let (ox, oy) = match req_pos {
            Some(p) if req.is_host_relative() => (
                p.x.clamp(0.0, (self.screen_w - MIN_SURFACE_DIM).max(0.0)),
                p.y.clamp(0.0, (self.screen_h - MIN_SURFACE_DIM).max(0.0)),
            ),
            Some(p) => (p.x, p.y),
            None => {
                let step = (self.cascade_idx % 8) as f32;
                self.cascade_idx = self.cascade_idx.wrapping_add(1);
                (80.0 + step * 32.0, self.work_area_top + 18.0 + step * 28.0)
            }
        };
        let least = least_dim(&req);
        let req_title = String::from(req.title());
        let decorations = req.decorations();
        let transparent = req.transparent();
        let shadow = req.shadow();
        let resizable = req.resizable();
        let visible = req.visible();
        let level = req.level();
        let focus = req.focus();
        let revision = req.revision();
        let min_w = req.min_size().map_or(least, |s| s.width.max(least));
        let min_h = req.min_size().map_or(least, |s| s.height.max(least));
        let max_w = req.max_size().map_or(f32::INFINITY, |s| s.width);
        let max_h = req.max_size().map_or(f32::INFINITY, |s| s.height);
        let content_w = req_size.width.max(least).clamp(min_w, max_w.max(min_w));
        let content_h = req_size.height.max(least).clamp(min_h, max_h.max(min_h));
        let (l, t, r, b) = ChromeInsets::for_decorations(decorations).as_tuple();
        let (now, noh) = (content_w + l + r, content_h + t + b);
        let (cx, cy) = (ox + l, oy + t);
        let cw_px = libm::roundf(content_w * self.scale).max(1.0) as u32;
        let ch_px = libm::roundf(content_h * self.scale).max(1.0) as u32;
        self.window_host.in_scope(|| {
            if let Some(state) = req.state()
                && state.position_non_reactive().is_none()
            {
                state.set_position(Some(Point::new(ox, oy)));
            }
            req.set_layout_size(Size::new(content_w, content_h));
            req.set_frame_size(Size::new(now, noh));
            open_surface(
                host_ctx,
                id,
                (cw_px, ch_px),
                (content_w, content_h),
                transparent,
            );
            if let Some(mut surface) = shell_of(host_ctx).surface(RootId::Window(id)) {
                surface.set_pointer_source(PointerSource::Mouse);
                surface.set_screen_origin(Some(Point::new(cx, cy)));
            }
        });
        let managed = ManagedWindow {
            id,
            native_host_id: cranos_runtime::focus_contract::HostWindowId(
                NEXT_NATIVE_HOST_WINDOW_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed),
            ),
            window: req,
            revision,
            title: req_title,
            decorations,
            transparent,
            shadow,
            resizable,
            visible,
            level,
            focus,
            min_w,
            min_h,
            max_w,
            max_h,
            outer_x: ox,
            outer_y: oy,
            content_w,
            content_h,
            last_req_pos: req_pos.or(Some(Point::new(ox, oy))),
            last_req_size: req_size,
            host_position: Some((ox, oy)),
            host_size: None,
            prev_damage: None,
            prev_active: false,
            presented: false,
        };
        let pos = self.insert_order_index(level);
        self.windows.insert(pos, managed);
        if visible && focus != WindowFocus::Never {
            self.active_root = RootId::Window(id);
            let shell = shell_of(host_ctx);
            self.window_host
                .in_scope(|| shell.set_active_root(RootId::Window(id)));
        }
        self.z_dirty = true;
    }
}
