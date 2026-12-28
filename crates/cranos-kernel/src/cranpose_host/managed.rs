//! Managed declarative window metadata and pure geometry bridge onto `cranos_ui_host`.

use alloc::boxed::Box;
use alloc::string::String;

use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::CopyInlineList;
use cranos_shell::edge;
use cranos_ui_host::geometry::{
    ChromeInsets, MIN_SURFACE_DIM, PixelRect as HostPixelRect, ResizeEdge, WindowLayerLevel,
    approx_pt as host_approx_pt, approx_size as host_approx_size, clip_rect as host_clip_rect,
    compute_damage_rect, intersect_rect as host_intersect_rect, union_rect as host_union_rect,
};
use cranos_ui_host::window_stack::PointerButtonKind;
use cranpose::window_host::HostWindow;
use cranpose::{WindowFocus, WindowLevel, WindowResizeDirection};
use cranpose_app_shell::{AppShell, RootId};
use cranpose_core::NodeId;
use cranpose_foundation::PointerButton;
use cranpose_render_common::Renderer;
use cranpose_render_pixels::PixelRect;
use cranpose_ui::{Point, Size};

#[cfg_attr(
    not(all(feature = "desktop-demo", feature = "wgpu-custom")),
    allow(dead_code)
)]
#[derive(Clone, Copy)]
pub struct VisibleWindow {
    pub id: NodeId,
    pub content_x_px: i32,
    pub content_y_px: i32,
    pub content_w_px: u32,
    pub content_h_px: u32,
    pub transparent: bool,
}

/// Runs before the first press of the pointer goes to its target. The level belongs to the
/// window under the pointer. The desktop has none. The last value is the vertical position.
pub type PressCallback = Box<dyn FnMut(Option<WindowLevel>, PointerButton, f32)>;

#[derive(Clone, Copy)]
pub(super) enum ActiveDrag {
    Move {
        id: NodeId,
        grab_dx: f32,
        grab_dy: f32,
    },
    Resize {
        id: NodeId,
        dir: WindowResizeDirection,
        start_x: f32,
        start_y: f32,
        orig_outer_x: f32,
        orig_outer_y: f32,
        orig_content_w: f32,
        orig_content_h: f32,
    },
}

pub(super) static NEXT_NATIVE_HOST_WINDOW_ID: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(1u64 << 48);

pub(super) struct ManagedWindow {
    pub(super) id: NodeId,
    pub(super) native_host_id: cranos_runtime::focus_contract::HostWindowId,
    pub(super) window: HostWindow,
    pub(super) revision: u64,
    pub(super) title: String,
    pub(super) decorations: bool,
    pub(super) transparent: bool,
    pub(super) shadow: bool,
    pub(super) resizable: bool,
    pub(super) visible: bool,
    pub(super) level: WindowLevel,
    pub(super) focus: WindowFocus,
    pub(super) min_w: f32,
    pub(super) min_h: f32,
    pub(super) max_w: f32,
    pub(super) max_h: f32,
    pub(super) outer_x: f32,
    pub(super) outer_y: f32,
    pub(super) content_w: f32,
    pub(super) content_h: f32,
    pub(super) last_req_pos: Option<Point>,
    pub(super) last_req_size: Size,
    pub(super) host_position: Option<(f32, f32)>,
    pub(super) host_size: Option<(f32, f32)>,
    pub(super) prev_damage: Option<PixelRect>,
    pub(super) prev_active: bool,
    pub(super) presented: bool,
}

impl ManagedWindow {
    pub(super) fn chrome_insets(&self) -> (f32, f32, f32, f32) {
        ChromeInsets::for_decorations(self.decorations).as_tuple()
    }

    pub(super) fn corner_px(&self, scale: f32) -> u32 {
        let corner = edge::corner(self.shadow, self.level, self.content_h);
        libm::roundf(corner * scale) as u32
    }

    pub(super) fn outer_size(&self) -> (f32, f32) {
        let (l, t, r, b) = self.chrome_insets();
        (self.content_w + l + r, self.content_h + t + b)
    }

    pub(super) fn content_origin(&self) -> (f32, f32) {
        let (l, t, _, _) = self.chrome_insets();
        (self.outer_x + l, self.outer_y + t)
    }

    pub(super) fn content_pixel_size(&self, scale: f32) -> (u32, u32) {
        let w = libm::roundf(self.content_w * scale).max(1.0) as u32;
        let h = libm::roundf(self.content_h * scale).max(1.0) as u32;
        (w, h)
    }

    pub(super) fn contains_outer(&self, lx: f32, ly: f32) -> bool {
        let (ow, oh) = self.outer_size();
        lx >= self.outer_x && ly >= self.outer_y && lx < self.outer_x + ow && ly < self.outer_y + oh
    }

    pub(super) fn content_local(&self, lx: f32, ly: f32) -> Option<(f32, f32)> {
        let (cx, cy) = self.content_origin();
        let rx = lx - cx;
        let ry = ly - cy;
        if rx >= 0.0 && ry >= 0.0 && rx < self.content_w && ry < self.content_h {
            Some((rx, ry))
        } else {
            None
        }
    }

    pub(super) fn damage_rect(
        &self,
        scale: f32,
        screen_px_w: u32,
        screen_px_h: u32,
    ) -> Option<PixelRect> {
        let (ow, oh) = self.outer_size();
        compute_damage_rect(
            self.outer_x,
            self.outer_y,
            ow,
            oh,
            self.shadow,
            edge::LEFT,
            edge::TOP,
            edge::RIGHT,
            edge::BOTTOM,
            scale,
            screen_px_w,
            screen_px_h,
        )
        .map(from_host_rect)
    }

    pub(super) fn clamp_content_size(&self, w: f32, h: f32) -> (f32, f32) {
        let max_w = self.max_w.max(self.min_w);
        let max_h = self.max_h.max(self.min_h);
        (w.clamp(self.min_w, max_w), h.clamp(self.min_h, max_h))
    }

    pub(super) fn sync_bounds_from_host_window(&mut self, hw: &HostWindow) {
        let least = least_dim(hw);
        self.min_w = hw.min_size().map_or(least, |s| s.width.max(least));
        self.min_h = hw.min_size().map_or(least, |s| s.height.max(least));
        self.max_w = hw.max_size().map_or(f32::INFINITY, |s| s.width);
        self.max_h = hw.max_size().map_or(f32::INFINITY, |s| s.height);
    }
}

pub(super) fn least_dim(window: &HostWindow) -> f32 {
    if window.resizable() {
        MIN_SURFACE_DIM
    } else {
        1.0
    }
}

pub(super) fn to_resize_edge(dir: WindowResizeDirection) -> ResizeEdge {
    match dir {
        WindowResizeDirection::North => ResizeEdge::North,
        WindowResizeDirection::South => ResizeEdge::South,
        WindowResizeDirection::West => ResizeEdge::West,
        WindowResizeDirection::East => ResizeEdge::East,
        WindowResizeDirection::NorthWest => ResizeEdge::NorthWest,
        WindowResizeDirection::NorthEast => ResizeEdge::NorthEast,
        WindowResizeDirection::SouthWest => ResizeEdge::SouthWest,
        WindowResizeDirection::SouthEast => ResizeEdge::SouthEast,
    }
}

pub(super) fn from_resize_edge(dir: ResizeEdge) -> WindowResizeDirection {
    match dir {
        ResizeEdge::North => WindowResizeDirection::North,
        ResizeEdge::South => WindowResizeDirection::South,
        ResizeEdge::West => WindowResizeDirection::West,
        ResizeEdge::East => WindowResizeDirection::East,
        ResizeEdge::NorthWest => WindowResizeDirection::NorthWest,
        ResizeEdge::NorthEast => WindowResizeDirection::NorthEast,
        ResizeEdge::SouthWest => WindowResizeDirection::SouthWest,
        ResizeEdge::SouthEast => WindowResizeDirection::SouthEast,
    }
}

pub(super) fn level_rank(level: WindowLevel) -> u8 {
    match level {
        WindowLevel::Normal => WindowLayerLevel::Normal.rank(),
        WindowLevel::AlwaysOnTop => WindowLayerLevel::AlwaysOnTop.rank(),
        WindowLevel::Overlay => WindowLayerLevel::Overlay.rank(),
    }
}

#[inline]
pub(super) fn to_host_rect(r: PixelRect) -> HostPixelRect {
    HostPixelRect::new(r.x, r.y, r.width, r.height)
}

#[inline]
pub(super) fn from_host_rect(r: HostPixelRect) -> PixelRect {
    PixelRect {
        x: r.x,
        y: r.y,
        width: r.width,
        height: r.height,
    }
}

pub(super) fn clip_rect(
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    max_w: u32,
    max_h: u32,
) -> Option<PixelRect> {
    host_clip_rect(x0, y0, x1, y1, max_w, max_h).map(from_host_rect)
}

pub(super) fn union_rect(acc: Option<PixelRect>, next: PixelRect) -> Option<PixelRect> {
    host_union_rect(acc.map(to_host_rect), to_host_rect(next)).map(from_host_rect)
}

pub(super) fn intersect_rect(a: PixelRect, b: PixelRect) -> Option<PixelRect> {
    host_intersect_rect(to_host_rect(a), to_host_rect(b)).map(from_host_rect)
}

pub(super) fn approx_pt(a: Option<Point>, b: Option<(f32, f32)>) -> bool {
    host_approx_pt(a.map(|p| (p.x, p.y)), b)
}

pub(super) fn approx_size(a: Size, b: Option<(f32, f32)>) -> bool {
    host_approx_size(a.width, a.height, b)
}

pub(super) fn button_bit(button: PointerButton) -> u8 {
    match button {
        PointerButton::Primary => PointerButtonKind::Primary.bit(),
        PointerButton::Secondary => PointerButtonKind::Secondary.bit(),
        PointerButton::Middle => PointerButtonKind::Middle.bit(),
        _ => PointerButtonKind::Other.bit(),
    }
}

pub(super) fn sync_surface_screen_origin<R: Renderer<Error: core::fmt::Debug>>(
    shell: &mut AppShell<R>,
    win: &ManagedWindow,
) {
    let (cx, cy) = win.content_origin();
    if let Some(mut surface) = shell.surface(RootId::Window(win.id)) {
        surface.set_screen_origin(Some(Point::new(cx, cy)));
    }
}

pub struct SyncWindowChanges {
    pub removed: CopyInlineList<NodeId, 8>,
    pub transparency_changed: CopyInlineList<(NodeId, bool), 8>,
    pub layout_changed: bool,
    pub(crate) any_changed: bool,
}
