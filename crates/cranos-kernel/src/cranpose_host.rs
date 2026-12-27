//! Bare-metal CranOS window compositor over Cranpose's `AppShell` and `WindowHost`.
//!
//! Wires `AppShell`'s full multi-window contract directly: shared `TextFonts`,
//! `PixelsRenderer::set_transparent_background`, `surface.set_screen_origin`
//! (populating `PointerEvent::screen_position` for cross-window drag/tear-off),
//! initial `WindowState::position` seeding, `.with_visible(bool)` focus/hover
//! eviction, `PointerSource::Mouse`, `!has_active_pointer_gesture()` leave guards,
//! `pointer_released_at_position` on primary release, `AppShell::wheel_scrolled_at`
//! with held `Modifiers`, and `AppShell::on_key_event` for `KeyDown` and `KeyUp`.
//! CPU `CranposeHost` composites `PixelsRenderer` surfaces directly into
//! `fb::Framebuffer::shadow`; GPU `CranposeWgpuHost` reuses `WindowRouter` directly
//! over `AppShell<WgpuRenderer>`.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::fmt::Write as _;
use std::rc::Rc;

use cranpose::window_host::{HostWindow, WindowHost};
use cranpose::{WindowFocus, WindowLevel, WindowResizeDirection};
use cranpose_app_shell::{AppShell, RootId, WheelScroll, default_root_key};
use cranpose_core::NodeId;
pub use cranpose_foundation::PointerButton;
use cranpose_foundation::PointerSource;
use cranpose_render_common::{HitTestTarget, RenderScene, Renderer, text_fonts::TextFonts};
use cranpose_render_pixels::{Picture, PixelRect, PixelsRenderer};
use cranpose_services::{SystemTheme, set_platform_system_theme};
pub use cranpose_ui::{Key, KeyEvent, KeyEventType, Modifiers};
use cranpose_ui::{Point, PointerIcon, SemanticsNode, Size};

use cranos_runtime::desktop_host_openai_hotpath::ControlOwnerKind;
use cranos_runtime::kernel_cranpose_clip_search_hotpath::{
    DecorResizeDir, ResizeDragInput, WindowDebugSummaryItem, classify_decor_resize_edge,
    compute_resize_drag_rect, rgba_resize_zero_once, write_window_debug_summary_into,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    CranposeAsciiKey, PixelBox, clamp_window_drag_xy, clip_pixel_box, compute_window_damage_box,
    intersect_pixel_box, map_cranpose_char_key, union_pixel_box,
};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::{
    CopyInlineList, InlineList, StackFmtBuf, format_control_owner_stack,
};
use cranos_runtime::ui_frame_hotpath::clip_control_rect;
use cranos_shell::edge;

use crate::fb;
use crate::input::KeyCode;

pub const WHEEL_PX_PER_NOTCH: f32 = 40.0;

const DECOR_TITLE_H: f32 = 26.0;
const DECOR_BORDER: f32 = 1.0;
const DECOR_RESIZE_EDGE: f32 = 6.0;
const DECOR_CLOSE_W: f32 = 24.0;
/// Least width and height of a window that a person can resize.
const MIN_SURFACE_DIM: f32 = 32.0;

/// Geometry snapshot of one visible declarative window surface in back-to-front order.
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

/// One labelled element of a visible surface with its place on the screen, in desktop units.
/// Boot tests and remote clients find a control by name with it and then send real input.
pub struct ScreenControl {
    /// Window title. Empty for the desktop surface. Two windows can have the same title.
    pub window: String,
    /// Host window ID. It stays the same for the life of the window. 0 for the desktop surface.
    pub window_id: u64,
    /// `app:<surface>`, `guest:<host window>`, `desktop:<app>` or `shell`.
    pub owner: String,
    pub label: String,
    pub tag: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub clickable: bool,
    pub enabled: bool,
    pub selected: Option<bool>,
    pub toggled: Option<bool>,
    /// The element has the focus of the keyboard.
    pub focused: bool,
    /// A click at the center of the visible part reaches this element. Nothing covers it.
    pub reachable: bool,
}

/// Left, top, right and bottom edge of the part of a surface where a node can show.
type ClipBounds = (f32, f32, f32, f32);

/// Runs before the first press of the pointer goes to its target. The level belongs to the
/// window under the pointer. The desktop has none. The last value is the vertical position.
pub type PressCallback = Box<dyn FnMut(Option<WindowLevel>, PointerButton, f32)>;

/// The window that shows a control.
struct ControlWindow<'a> {
    root: RootId,
    title: &'a str,
    id: u64,
    owner: StackFmtBuf<48>,
    origin: (f32, f32),
    size: (f32, f32),
}

impl<'a> ControlWindow<'a> {
    fn new(win: &'a ManagedWindow) -> Self {
        let state = win.window.state();
        let guest = state.and_then(crate::live_window::v2_host_id_for_state);
        let owner_kind = if let Some(id) = guest {
            ControlOwnerKind::Guest(id.0)
        } else if let Some(surface) = state.and_then(crate::applications::surface_of) {
            ControlOwnerKind::App(surface)
        } else if let Some(app) = state.and_then(crate::desktop_apps::builtin_app_of) {
            ControlOwnerKind::Desktop(app.dock_label_lower())
        } else {
            ControlOwnerKind::Shell
        };
        Self {
            root: RootId::Window(win.id),
            title: &win.title,
            id: guest.unwrap_or(win.native_host_id).0,
            owner: format_control_owner_stack(owner_kind),
            origin: win.content_origin(),
            size: (win.content_w, win.content_h),
        }
    }
}

fn collect_controls(
    node: &SemanticsNode,
    window: &ControlWindow<'_>,
    clip: ClipBounds,
    out: &mut Vec<(NodeId, ScreenControl)>,
) {
    if node.hidden {
        return;
    }
    let b = node.bounds;
    let visible_box = (
        b.x.max(clip.0),
        b.y.max(clip.1),
        (b.x + b.width).min(clip.2),
        (b.y + b.height).min(clip.3),
    );
    let details = node.details();
    if let Some(visible) = clip_control_rect(b.x, b.y, b.width, b.height, clip) {
        let clickable = node.clickable;
        let label_cow = node.accessibility_label();
        let has_label = label_cow.as_deref().is_some_and(|l| !l.is_empty());
        let tag_opt = details.test_tag.as_deref().filter(|t| !t.is_empty());
        if clickable || has_label || tag_opt.is_some() {
            let label = label_cow.map(|l| l.into_owned()).unwrap_or_default();
            let tag = tag_opt.map(String::from).unwrap_or_default();
            out.push((
                node.node_id,
                ScreenControl {
                    window: String::from(window.title),
                    window_id: window.id,
                    owner: String::from(window.owner.as_str()),
                    label,
                    tag,
                    x: visible.0,
                    y: visible.1,
                    w: visible.2 - visible.0,
                    h: visible.3 - visible.1,
                    clickable,
                    enabled: node.enabled,
                    selected: node.selected,
                    toggled: node.toggled.map(|t| t == cranpose_ui::ToggleableState::On),
                    focused: node.focused,
                    reachable: false,
                },
            ));
        }
    }
    // A scroll container hides the rows outside its own box.
    let scrolls = details.vertical_scroll.is_some() || details.horizontal_scroll.is_some();
    let child_clip = if scrolls { visible_box } else { clip };
    for child in &node.children {
        collect_controls(child, window, child_clip, out);
    }
}

#[derive(Clone, Copy)]
enum ActiveDrag {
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

static NEXT_NATIVE_HOST_WINDOW_ID: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(1u64 << 48);

struct ManagedWindow {
    id: NodeId,
    native_host_id: cranos_runtime::focus_contract::HostWindowId,
    window: HostWindow,
    revision: u64,
    title: String,
    decorations: bool,
    transparent: bool,
    shadow: bool,
    resizable: bool,
    visible: bool,
    level: WindowLevel,
    focus: WindowFocus,
    min_w: f32,
    min_h: f32,
    max_w: f32,
    max_h: f32,
    outer_x: f32,
    outer_y: f32,
    content_w: f32,
    content_h: f32,
    last_req_pos: Option<Point>,
    last_req_size: Size,
    host_position: Option<(f32, f32)>,
    host_size: Option<(f32, f32)>,
    prev_damage: Option<PixelRect>,
    /// The shadow on the screen belongs to the active window.
    prev_active: bool,
    presented: bool,
}

impl ManagedWindow {
    fn chrome_insets(&self) -> (f32, f32, f32, f32) {
        if self.decorations {
            (DECOR_BORDER, DECOR_TITLE_H, DECOR_BORDER, DECOR_BORDER)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        }
    }

    fn corner_px(&self, scale: f32) -> u32 {
        let corner = edge::corner(self.shadow, self.level, self.content_h);
        libm::roundf(corner * scale) as u32
    }

    fn outer_size(&self) -> (f32, f32) {
        let (l, t, r, b) = self.chrome_insets();
        (self.content_w + l + r, self.content_h + t + b)
    }

    fn content_origin(&self) -> (f32, f32) {
        let (l, t, _, _) = self.chrome_insets();
        (self.outer_x + l, self.outer_y + t)
    }

    fn content_pixel_size(&self, scale: f32) -> (u32, u32) {
        let w = libm::roundf(self.content_w * scale).max(1.0) as u32;
        let h = libm::roundf(self.content_h * scale).max(1.0) as u32;
        (w, h)
    }

    fn contains_outer(&self, lx: f32, ly: f32) -> bool {
        let (ow, oh) = self.outer_size();
        lx >= self.outer_x && ly >= self.outer_y && lx < self.outer_x + ow && ly < self.outer_y + oh
    }

    fn content_local(&self, lx: f32, ly: f32) -> Option<(f32, f32)> {
        let (cx, cy) = self.content_origin();
        let rx = lx - cx;
        let ry = ly - cy;
        if rx >= 0.0 && ry >= 0.0 && rx < self.content_w && ry < self.content_h {
            Some((rx, ry))
        } else {
            None
        }
    }

    fn damage_rect(&self, scale: f32, screen_px_w: u32, screen_px_h: u32) -> Option<PixelRect> {
        let (ow, oh) = self.outer_size();
        compute_window_damage_box(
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
        .map(|b| PixelRect {
            x: b.x,
            y: b.y,
            width: b.width,
            height: b.height,
        })
    }

    fn decor_resize_dir(&self, lx: f32, ly: f32) -> Option<WindowResizeDirection> {
        if !self.decorations || !self.resizable {
            return None;
        }
        let (ow, oh) = self.outer_size();
        let rx = lx - self.outer_x;
        let ry = ly - self.outer_y;
        classify_decor_resize_edge(rx, ry, ow, oh, DECOR_RESIZE_EDGE).map(from_decor_resize_dir)
    }

    fn clamp_content_size(&self, w: f32, h: f32) -> (f32, f32) {
        let max_w = self.max_w.max(self.min_w);
        let max_h = self.max_h.max(self.min_h);
        (w.clamp(self.min_w, max_w), h.clamp(self.min_h, max_h))
    }

    fn sync_bounds_from_host_window(&mut self, hw: &HostWindow) {
        let least = least_dim(hw);
        self.min_w = hw.min_size().map_or(least, |s| s.width.max(least));
        self.min_h = hw.min_size().map_or(least, |s| s.height.max(least));
        self.max_w = hw.max_size().map_or(f32::INFINITY, |s| s.width);
        self.max_h = hw.max_size().map_or(f32::INFINITY, |s| s.height);
    }
}

/// Least width and height of `window`. A window with a fixed size, such as a label, keeps its size.
fn least_dim(window: &HostWindow) -> f32 {
    if window.resizable() {
        MIN_SURFACE_DIM
    } else {
        1.0
    }
}

fn to_decor_resize_dir(dir: WindowResizeDirection) -> DecorResizeDir {
    match dir {
        WindowResizeDirection::North => DecorResizeDir::North,
        WindowResizeDirection::South => DecorResizeDir::South,
        WindowResizeDirection::West => DecorResizeDir::West,
        WindowResizeDirection::East => DecorResizeDir::East,
        WindowResizeDirection::NorthWest => DecorResizeDir::NorthWest,
        WindowResizeDirection::NorthEast => DecorResizeDir::NorthEast,
        WindowResizeDirection::SouthWest => DecorResizeDir::SouthWest,
        WindowResizeDirection::SouthEast => DecorResizeDir::SouthEast,
    }
}

fn from_decor_resize_dir(dir: DecorResizeDir) -> WindowResizeDirection {
    match dir {
        DecorResizeDir::North => WindowResizeDirection::North,
        DecorResizeDir::South => WindowResizeDirection::South,
        DecorResizeDir::West => WindowResizeDirection::West,
        DecorResizeDir::East => WindowResizeDirection::East,
        DecorResizeDir::NorthWest => WindowResizeDirection::NorthWest,
        DecorResizeDir::NorthEast => WindowResizeDirection::NorthEast,
        DecorResizeDir::SouthWest => WindowResizeDirection::SouthWest,
        DecorResizeDir::SouthEast => WindowResizeDirection::SouthEast,
    }
}

fn level_rank(level: WindowLevel) -> u8 {
    match level {
        WindowLevel::Normal => 0,
        WindowLevel::AlwaysOnTop => 1,
        WindowLevel::Overlay => 2,
    }
}

fn clip_rect(x0: i32, y0: i32, x1: i32, y1: i32, max_w: u32, max_h: u32) -> Option<PixelRect> {
    clip_pixel_box(x0, y0, x1, y1, max_w, max_h).map(|b| PixelRect {
        x: b.x,
        y: b.y,
        width: b.width,
        height: b.height,
    })
}

fn union_rect(acc: Option<PixelRect>, next: PixelRect) -> Option<PixelRect> {
    let acc_box = acc.map(|a| PixelBox {
        x: a.x,
        y: a.y,
        width: a.width,
        height: a.height,
    });
    union_pixel_box(
        acc_box,
        PixelBox {
            x: next.x,
            y: next.y,
            width: next.width,
            height: next.height,
        },
    )
    .map(|b| PixelRect {
        x: b.x,
        y: b.y,
        width: b.width,
        height: b.height,
    })
}

fn intersect_rect(a: PixelRect, b: PixelRect) -> Option<PixelRect> {
    intersect_pixel_box(
        PixelBox {
            x: a.x,
            y: a.y,
            width: a.width,
            height: a.height,
        },
        PixelBox {
            x: b.x,
            y: b.y,
            width: b.width,
            height: b.height,
        },
    )
    .map(|r| PixelRect {
        x: r.x,
        y: r.y,
        width: r.width,
        height: r.height,
    })
}

fn approx_pt(a: Option<Point>, b: Option<(f32, f32)>) -> bool {
    match (a, b) {
        (Some(p), Some((x, y))) => (p.x - x).abs() < 0.25 && (p.y - y).abs() < 0.25,
        _ => false,
    }
}

fn approx_size(a: Size, b: Option<(f32, f32)>) -> bool {
    match b {
        Some((w, h)) => (a.width - w).abs() < 0.25 && (a.height - h).abs() < 0.25,
        None => false,
    }
}

fn button_bit(button: PointerButton) -> u8 {
    match button {
        PointerButton::Primary => 1 << 0,
        PointerButton::Secondary => 1 << 1,
        PointerButton::Middle => 1 << 2,
        _ => 1 << 3,
    }
}

fn sync_surface_screen_origin<R: Renderer<Error: core::fmt::Debug>>(
    shell: &mut AppShell<R>,
    win: &ManagedWindow,
) {
    let (cx, cy) = win.content_origin();
    if let Some(mut surface) = shell.surface(RootId::Window(win.id)) {
        surface.set_screen_origin(Some(Point::new(cx, cy)));
    }
}

/// Request returned by `WindowRouter::sync_windows` when opening or tearing down surfaces.
pub struct SyncWindowChanges {
    pub removed: CopyInlineList<NodeId, 8>,
    pub transparency_changed: CopyInlineList<(NodeId, bool), 8>,
    pub layout_changed: bool,
    pub(crate) any_changed: bool,
}

/// Renderer-agnostic declarative window manager and input router over `AppShell<R>`.
pub struct WindowRouter {
    window_host: WindowHost,
    windows: Vec<ManagedWindow>,
    screen_w: f32,
    screen_h: f32,
    work_area_top: f32,
    work_area_bottom: f32,
    scale: f32,
    cursor_x: f32,
    cursor_y: f32,
    hovered_root: RootId,
    active_root: RootId,
    pressed_root: Option<RootId>,
    pressed_buttons: u8,
    active_drag: Option<ActiveDrag>,
    drag_req: Rc<Cell<bool>>,
    resize_req: Rc<Cell<Option<WindowResizeDirection>>>,
    modifiers: Modifiers,
    pointer_icon: PointerIcon,
    removed_damage: Vec<PixelRect>,
    z_dirty: bool,
    surfaces_dirty: bool,
    cascade_idx: u32,
    on_press: Option<PressCallback>,
}

impl WindowRouter {
    pub fn new(window_host: WindowHost, width_px: u32, height_px: u32, scale: f32) -> Self {
        let screen_w = width_px as f32 / scale;
        let screen_h = height_px as f32 / scale;
        Self {
            window_host,
            windows: Vec::new(),
            screen_w,
            screen_h,
            work_area_top: 0.0,
            work_area_bottom: 0.0,
            scale,
            cursor_x: screen_w * 0.5,
            cursor_y: screen_h * 0.5,
            hovered_root: RootId::Primary,
            active_root: RootId::Primary,
            pressed_root: None,
            pressed_buttons: 0,
            active_drag: None,
            drag_req: Rc::new(Cell::new(false)),
            resize_req: Rc::new(Cell::new(None)),
            modifiers: Modifiers::default(),
            pointer_icon: PointerIcon::default(),
            removed_damage: Vec::new(),
            z_dirty: false,
            surfaces_dirty: true,
            cascade_idx: 0,
            on_press: None,
        }
    }

    pub fn set_work_area(&mut self, top: f32, bottom: f32) {
        self.work_area_top = top.max(0.0);
        self.work_area_bottom = bottom.max(0.0);
    }

    pub fn set_on_press(&mut self, callback: PressCallback) {
        self.on_press = Some(callback);
    }

    pub fn in_scope<T>(&self, f: impl FnOnce() -> T) -> T {
        self.window_host.in_scope(f)
    }

    pub fn modifiers(&self) -> Modifiers {
        self.modifiers
    }

    pub fn active_root(&self) -> RootId {
        self.active_root
    }

    pub fn hovered_root(&self) -> RootId {
        self.hovered_root
    }

    pub fn set_modifiers<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        modifiers: Modifiers,
    ) {
        if self.modifiers == modifiers {
            return;
        }
        self.modifiers = modifiers;
        self.window_host.in_scope(|| shell.set_modifiers(modifiers));
    }

    #[cfg_attr(
        not(all(feature = "desktop-demo", feature = "wgpu-custom")),
        allow(dead_code)
    )]
    pub fn visible_windows(&self) -> Vec<VisibleWindow> {
        let scale = self.scale;
        let mut out = Vec::with_capacity(self.windows.len());
        for w in &self.windows {
            if !w.visible {
                continue;
            }
            let (cx, cy) = w.content_origin();
            let (cw_px, ch_px) = w.content_pixel_size(scale);
            out.push(VisibleWindow {
                id: w.id,
                content_x_px: libm::roundf(cx * scale) as i32,
                content_y_px: libm::roundf(cy * scale) as i32,
                content_w_px: cw_px,
                content_h_px: ch_px,
                transparent: w.transparent,
            });
        }
        out
    }

    #[cfg_attr(
        not(all(feature = "desktop-demo", feature = "wgpu-custom")),
        allow(dead_code)
    )]
    pub fn mark_presented(&mut self, id: NodeId) {
        if let Some(idx) = self.window_index(id)
            && !self.windows[idx].presented
        {
            self.windows[idx].window.set_presented(true);
            self.windows[idx].presented = true;
        }
    }

    pub fn hit_test(&self, lx: f32, ly: f32) -> RootId {
        for win in self.windows.iter().rev() {
            if win.visible && win.contains_outer(lx, ly) {
                return RootId::Window(win.id);
            }
        }
        RootId::Primary
    }

    fn window_index(&self, id: NodeId) -> Option<usize> {
        self.windows.iter().position(|w| w.id == id)
    }

    fn root_exists(&self, root: RootId) -> bool {
        match root {
            RootId::Primary => true,
            RootId::Window(id) => self.windows.iter().any(|w| w.id == id && w.visible),
        }
    }

    fn detach_interaction<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        id: NodeId,
    ) {
        if self.hovered_root == RootId::Window(id) {
            self.hovered_root = RootId::Primary;
        }
        if self.pressed_root == Some(RootId::Window(id)) {
            self.pressed_root = None;
            self.pressed_buttons = 0;
        }
        if matches!(
            self.active_drag,
            Some(ActiveDrag::Move { id: did, .. } | ActiveDrag::Resize { id: did, .. })
                if did == id
        ) {
            self.active_drag = None;
        }
        if self.active_root == RootId::Window(id) {
            let next_active = self
                .windows
                .iter()
                .rev()
                .find(|w| w.id != id && w.visible && w.focus != WindowFocus::Never)
                .map_or(RootId::Primary, |w| RootId::Window(w.id));
            self.active_root = next_active;
            self.window_host
                .in_scope(|| shell.set_active_root(next_active));
            self.z_dirty = true;
        }
    }

    fn insert_order_index(&self, level: WindowLevel) -> usize {
        let rank = level_rank(level);
        self.windows
            .iter()
            .position(|w| level_rank(w.level) > rank)
            .unwrap_or(self.windows.len())
    }

    fn sort_by_level(&mut self) {
        self.windows.sort_by_key(|w| level_rank(w.level));
    }

    pub fn raise_window<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        id: NodeId,
    ) -> bool {
        let Some(idx) = self.window_index(id) else {
            return false;
        };
        let level = self.windows[idx].level;
        let focus = self.windows[idx].focus;
        let mut changed = false;
        let target_pos = {
            let rank = level_rank(level);
            self.windows
                .iter()
                .rposition(|w| level_rank(w.level) == rank)
                .unwrap_or(idx)
        };
        if idx != target_pos {
            let win = self.windows.remove(idx);
            self.windows.insert(target_pos, win);
            self.z_dirty = true;
            changed = true;
        }
        if focus != WindowFocus::Never && self.active_root != RootId::Window(id) {
            self.active_root = RootId::Window(id);
            self.window_host
                .in_scope(|| shell.set_active_root(RootId::Window(id)));
            self.z_dirty = true;
            changed = true;
        }
        changed
    }

    pub fn raise_window_matching<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        mut pred: impl FnMut(&str, Option<cranpose::WindowState>) -> bool,
    ) -> bool {
        let Some(id) = self
            .windows
            .iter()
            .find(|w| pred(&w.title, w.window.state()))
            .map(|w| w.id)
        else {
            return false;
        };
        self.raise_window(shell, id)
    }

    pub fn raise_window_by_state<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        state: cranpose::WindowState,
    ) -> bool {
        self.raise_window_matching(shell, |_, s| s == Some(state))
    }

    pub fn top_normal_window(&self) -> Option<(&str, Option<cranpose::WindowState>)> {
        self.windows
            .iter()
            .rev()
            .find(|w| w.visible && w.level == WindowLevel::Normal)
            .map(|w| (w.title.as_str(), w.window.state()))
    }

    fn leave_root<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        root: RootId,
    ) -> bool {
        self.window_host.in_scope(|| match shell.surface(root) {
            Some(mut surface) if !surface.has_active_pointer_gesture() => {
                surface.set_cursor(-1.0, -1.0)
            }
            _ => false,
        })
    }

    fn local_coords(
        &self,
        root: RootId,
        lx: f32,
        ly: f32,
        force_local: bool,
    ) -> Option<(f32, f32)> {
        match root {
            RootId::Primary => Some((lx, ly)),
            RootId::Window(id) => self.window_index(id).and_then(|idx| {
                let win = &self.windows[idx];
                if force_local {
                    let (cx, cy) = win.content_origin();
                    Some((lx - cx, ly - cy))
                } else {
                    win.content_local(lx, ly)
                }
            }),
        }
    }

    fn deliver_cursor<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        root: RootId,
        lx: f32,
        ly: f32,
        force_local: bool,
    ) -> bool {
        let (tx, ty) = self
            .local_coords(root, lx, ly, force_local)
            .unwrap_or((-1.0, -1.0));
        let mut new_icon = None;
        let dirty = self.window_host.in_scope(|| {
            let Some(mut surface) = shell.surface(root) else {
                return false;
            };
            surface.set_pointer_source(PointerSource::Mouse);
            let moved = surface.set_cursor(tx, ty);
            new_icon = surface.take_pointer_icon_change();
            moved
        });
        if let Some(icon) = new_icon {
            self.pointer_icon = icon;
        }
        dirty
    }

    fn clamp_drag_position(&self, idx: usize, x: f32, y: f32) -> (f32, f32) {
        let win = &self.windows[idx];
        let (ow, _) = win.outer_size();
        clamp_window_drag_xy(
            x,
            y,
            ow,
            win.decorations,
            win.level == WindowLevel::Normal,
            self.work_area_top,
            self.work_area_bottom,
            self.screen_w,
            self.screen_h,
            DECOR_TITLE_H,
        )
    }

    fn apply_active_drag<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        lx: f32,
        ly: f32,
    ) -> bool {
        let Some(drag) = self.active_drag else {
            return false;
        };
        match drag {
            ActiveDrag::Move {
                id,
                grab_dx,
                grab_dy,
            } => {
                let Some(idx) = self.window_index(id) else {
                    self.active_drag = None;
                    return false;
                };
                let (nx, ny) = self.clamp_drag_position(idx, lx - grab_dx, ly - grab_dy);
                self.windows[idx].outer_x = nx;
                self.windows[idx].outer_y = ny;
                self.windows[idx].host_position = Some((nx, ny));
                sync_surface_screen_origin(shell, &self.windows[idx]);
                let hw = &self.windows[idx].window;
                self.window_host.in_scope(|| hw.notify_moved(nx, ny));
                true
            }
            ActiveDrag::Resize {
                id,
                dir,
                start_x,
                start_y,
                orig_outer_x,
                orig_outer_y,
                orig_content_w,
                orig_content_h,
            } => {
                let Some(idx) = self.window_index(id) else {
                    self.active_drag = None;
                    return false;
                };
                let win = &self.windows[idx];
                let resized = compute_resize_drag_rect(ResizeDragInput {
                    dir: to_decor_resize_dir(dir),
                    dx: lx - start_x,
                    dy: ly - start_y,
                    orig_outer_x,
                    orig_outer_y,
                    orig_content_w,
                    orig_content_h,
                    min_w: win.min_w,
                    max_w: win.max_w,
                    min_h: win.min_h,
                    max_h: win.max_h,
                });
                let (ncw, nch) = (resized.content_w, resized.content_h);
                let (nx, ny) = self.clamp_drag_position(idx, resized.outer_x, resized.outer_y);
                let moved = (nx - self.windows[idx].outer_x).abs() >= 0.1
                    || (ny - self.windows[idx].outer_y).abs() >= 0.1;
                self.windows[idx].outer_x = nx;
                self.windows[idx].outer_y = ny;
                self.windows[idx].content_w = ncw;
                self.windows[idx].content_h = nch;
                self.windows[idx].host_position = Some((nx, ny));
                self.windows[idx].host_size = Some((ncw, nch));
                let (now, noh) = self.windows[idx].outer_size();
                let (cw_px, ch_px) = self.windows[idx].content_pixel_size(self.scale);
                let (cx, cy) = self.windows[idx].content_origin();
                self.surfaces_dirty = true;
                let hw = &self.windows[idx].window;
                self.window_host.in_scope(|| {
                    hw.set_frame_size(Size::new(now, noh));
                    if moved {
                        hw.notify_moved(nx, ny);
                    }
                    hw.notify_resized(ncw, nch);
                    if let Some(mut surface) = shell.surface(RootId::Window(id)) {
                        surface.set_screen_origin(Some(Point::new(cx, cy)));
                        surface.set_viewport(ncw, nch);
                        surface.set_buffer_size(cw_px, ch_px);
                    }
                });
                true
            }
        }
    }

    pub fn pointer_move<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        lx: f32,
        ly: f32,
    ) -> bool {
        self.cursor_x = lx;
        self.cursor_y = ly;
        if self.active_drag.is_some() {
            return self.apply_active_drag(shell, lx, ly);
        }
        let dragging_surface = self.pressed_buttons != 0;
        let target = if dragging_surface {
            self.pressed_root
                .filter(|&r| self.root_exists(r))
                .unwrap_or(RootId::Primary)
        } else {
            self.hit_test(lx, ly)
        };
        let mut dirty = false;
        if target != self.hovered_root {
            dirty |= self.leave_root(shell, self.hovered_root);
            self.hovered_root = target;
        }
        dirty |= self.deliver_cursor(shell, target, lx, ly, dragging_surface);
        dirty
    }

    pub fn pointer_button<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        button: PointerButton,
        pressed: bool,
    ) -> bool {
        let bit = button_bit(button);
        if pressed {
            // Multi-button capture: if a button is already held on an existing captured root,
            // preserve that original capture target through the last released button instead of
            // overwriting capture with another window under the cursor.
            let target = if self.pressed_buttons != 0
                && let Some(pr) = self.pressed_root
                && self.root_exists(pr)
            {
                pr
            } else {
                self.hit_test(self.cursor_x, self.cursor_y)
            };
            let first_press = self.pressed_buttons == 0;
            if target != self.hovered_root {
                let _ = self.leave_root(shell, self.hovered_root);
                self.hovered_root = target;
            }
            if first_press {
                match target {
                    RootId::Window(id) => {
                        self.raise_window(shell, id);
                    }
                    RootId::Primary => {
                        if self.active_root != RootId::Primary {
                            self.active_root = RootId::Primary;
                            self.window_host
                                .in_scope(|| shell.set_active_root(RootId::Primary));
                            self.z_dirty = true;
                        }
                    }
                }
                let level = match target {
                    RootId::Window(id) => self.window_index(id).map(|i| self.windows[i].level),
                    RootId::Primary => None,
                };
                if let Some(on_press) = &mut self.on_press {
                    on_press(level, button, self.cursor_y);
                }
            }
            if first_press
                && let RootId::Window(id) = target
                && button == PointerButton::Primary
                && let Some(idx) = self.window_index(id)
                && self.windows[idx].decorations
            {
                let (ow, _) = self.windows[idx].outer_size();
                let rx = self.cursor_x - self.windows[idx].outer_x;
                let ry = self.cursor_y - self.windows[idx].outer_y;
                if ry < DECOR_TITLE_H && rx >= ow - DECOR_CLOSE_W {
                    let hw = &self.windows[idx].window;
                    self.window_host.in_scope(|| hw.notify_close_requested());
                    return true;
                }
                if let Some(dir) = self.windows[idx].decor_resize_dir(self.cursor_x, self.cursor_y)
                {
                    let w = &self.windows[idx];
                    self.active_drag = Some(ActiveDrag::Resize {
                        id,
                        dir,
                        start_x: self.cursor_x,
                        start_y: self.cursor_y,
                        orig_outer_x: w.outer_x,
                        orig_outer_y: w.outer_y,
                        orig_content_w: w.content_w,
                        orig_content_h: w.content_h,
                    });
                    self.pressed_buttons |= bit;
                    self.pressed_root = Some(target);
                    return true;
                }
                if ry < DECOR_TITLE_H {
                    let w = &self.windows[idx];
                    self.active_drag = Some(ActiveDrag::Move {
                        id,
                        grab_dx: self.cursor_x - w.outer_x,
                        grab_dy: self.cursor_y - w.outer_y,
                    });
                    self.pressed_buttons |= bit;
                    self.pressed_root = Some(target);
                    return true;
                }
            }
            self.pressed_buttons |= bit;
            if first_press {
                self.pressed_root = Some(target);
            }
            let _ = self.deliver_cursor(shell, target, self.cursor_x, self.cursor_y, false);

            self.drag_req.set(false);
            self.resize_req.set(None);
            let allow_window_ops =
                matches!(target, RootId::Window(_)) && button == PointerButton::Primary;
            let host = &self.window_host;
            host.in_scope(|| {
                let mut dispatch = || {
                    if let Some(mut surface) = shell.surface(target) {
                        surface.set_pointer_source(PointerSource::Mouse);
                        let _ = surface.mouse_button_pressed(button);
                    }
                };
                if allow_window_ops {
                    let d = Rc::clone(&self.drag_req);
                    let r = Rc::clone(&self.resize_req);
                    host.with_interaction(
                        move || {
                            d.set(true);
                            true
                        },
                        move |dir| r.set(Some(dir)),
                        dispatch,
                    );
                } else {
                    dispatch();
                }
            });
            if let RootId::Window(id) = target
                && let Some(idx) = self.window_index(id)
            {
                let w = &self.windows[idx];
                if let Some(dir) = self.resize_req.get()
                    && w.resizable
                {
                    self.active_drag = Some(ActiveDrag::Resize {
                        id,
                        dir,
                        start_x: self.cursor_x,
                        start_y: self.cursor_y,
                        orig_outer_x: w.outer_x,
                        orig_outer_y: w.outer_y,
                        orig_content_w: w.content_w,
                        orig_content_h: w.content_h,
                    });
                } else if self.drag_req.get() {
                    self.active_drag = Some(ActiveDrag::Move {
                        id,
                        grab_dx: self.cursor_x - w.outer_x,
                        grab_dy: self.cursor_y - w.outer_y,
                    });
                }
            }
            true
        } else {
            self.pressed_buttons &= !bit;
            if button == PointerButton::Primary {
                self.active_drag = None;
            }
            let target = self
                .pressed_root
                .filter(|&r| self.root_exists(r))
                .unwrap_or_else(|| self.hit_test(self.cursor_x, self.cursor_y));
            if self.pressed_buttons == 0 {
                self.pressed_root = None;
            }
            let (tx, ty) = self
                .local_coords(target, self.cursor_x, self.cursor_y, true)
                .unwrap_or((-1.0, -1.0));
            self.window_host.in_scope(|| {
                if let Some(mut surface) = shell.surface(target) {
                    surface.set_pointer_source(PointerSource::Mouse);
                    if button == PointerButton::Primary {
                        let _ = surface.pointer_released_at_position(tx, ty);
                    } else {
                        let _ = surface.mouse_button_released(button);
                    }
                }
            });
            if self.pressed_buttons == 0 {
                let under = self.hit_test(self.cursor_x, self.cursor_y);
                if under != self.hovered_root {
                    let _ = self.leave_root(shell, self.hovered_root);
                    self.hovered_root = under;
                    let _ = self.deliver_cursor(shell, under, self.cursor_x, self.cursor_y, false);
                }
            }
            true
        }
    }

    /// Tells if the window shows the picture of a guest.
    fn is_guest(&self, root: RootId) -> bool {
        let RootId::Window(id) = root else {
            return false;
        };
        let state = self
            .window_index(id)
            .and_then(|index| self.windows[index].window.state());
        state.is_some_and(|state| {
            crate::live_window::v2_host_id_for_state(state).is_some()
                || crate::desktop_apps::is_builtin_window_state(crate::desktop::AppId::Guest, state)
        })
    }

    pub fn pointer_wheel<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        dx: f32,
        dy: f32,
        uptime_ms: u64,
    ) -> bool {
        let target = self.hit_test(self.cursor_x, self.cursor_y);
        let Some((tx, ty)) = self.local_coords(target, self.cursor_x, self.cursor_y, false) else {
            return false;
        };
        let mods = self.modifiers;
        let mut wheel = WheelScroll::new(Point::new(dx, dy), uptime_ms).with_modifiers(mods);
        // Ctrl makes a zoom of the wheel and Alt a turn to the side. A guest decides this itself.
        if self.is_guest(target) {
            wheel.modifiers = Modifiers::default();
        }
        self.window_host.in_scope(|| {
            shell.set_modifiers(mods);
            let Some(mut surface) = shell.surface(target) else {
                return false;
            };
            surface.set_pointer_source(PointerSource::Mouse);
            surface.wheel_scrolled_at(tx, ty, wheel)
        })
    }

    pub fn key_event<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        key: KeyCode,
        shortcut: KeyCode,
        event_type: KeyEventType,
    ) -> bool {
        let Some(ev) = build_key_event(key, shortcut, self.modifiers, event_type) else {
            return false;
        };
        let target = self.active_root();
        self.window_host.in_scope(|| {
            shell
                .surface(target)
                .is_some_and(|mut surface| surface.on_key_event(&ev))
        })
    }

    /// Reconciles `WindowHost` declarations against `AppShell`'s secondary surfaces.
    pub fn sync_windows<R: Renderer<Error: core::fmt::Debug>, H>(
        &mut self,
        host_ctx: &mut H,
        mut shell_of: impl FnMut(&mut H) -> &mut AppShell<R>,
        mut open_surface: impl FnMut(&mut H, NodeId, (u32, u32), (f32, f32), bool),
        mut close_surface: impl FnMut(&mut H, NodeId),
    ) -> SyncWindowChanges {
        if !self.window_host.has_windows() && self.windows.is_empty() {
            let any_changed = core::mem::take(&mut self.surfaces_dirty);
            return SyncWindowChanges {
                removed: CopyInlineList::new(NodeId(0)),
                transparency_changed: CopyInlineList::new((NodeId(0), false)),
                layout_changed: false,
                any_changed,
            };
        }
        let requests = self.window_host.windows();
        let mut removed = CopyInlineList::<NodeId, 8>::new(NodeId(0));
        let mut transparency_changed = CopyInlineList::<(NodeId, bool), 8>::new((NodeId(0), false));
        let mut layout_changed = false;
        let mut any_changed = core::mem::take(&mut self.surfaces_dirty);

        let mut i = 0;
        while i < self.windows.len() {
            let id = self.windows[i].id;
            if self.window_host.contains(id) {
                i += 1;
                continue;
            }
            let gone = self.windows.remove(i);
            gone.window.set_presented(false);
            if let Some(prev) = gone.prev_damage {
                self.removed_damage.push(prev);
            }
            self.detach_interaction(shell_of(host_ctx), id);
            self.window_host.in_scope(|| close_surface(host_ctx, id));
            removed.push(id);
            layout_changed = true;
            any_changed = true;
            self.z_dirty = true;
        }

        let mut level_changed = false;
        let mut reveal_ids = CopyInlineList::<NodeId, 8>::new(NodeId(0));
        for req in requests {
            let id = req.id();
            if let Some(idx) = self.window_index(id) {
                if req.revision() == self.windows[idx].revision {
                    continue;
                }
                any_changed = true;
                let prev_decor = self.windows[idx].decorations;
                let prev_transparent = self.windows[idx].transparent;
                let prev_level = self.windows[idx].level;
                let prev_vis = self.windows[idx].visible;
                let req_pos = req.requested_position();
                let req_size = req.requested_size();
                let is_dragging = matches!(
                    self.active_drag,
                    Some(ActiveDrag::Move { id: did, .. } | ActiveDrag::Resize { id: did, .. })
                        if did == id
                );

                let win = &mut self.windows[idx];
                win.revision = req.revision();
                let req_title = req.title();
                if win.title != req_title {
                    win.title.clear();
                    win.title.push_str(req_title);
                }
                win.decorations = req.decorations();
                win.transparent = req.transparent();
                win.shadow = req.shadow();
                win.resizable = req.resizable();
                win.visible = req.visible();
                win.level = req.level();
                win.focus = req.focus();
                win.sync_bounds_from_host_window(&req);

                let mut moved = prev_decor != win.decorations;
                if !is_dragging
                    && req_pos != win.last_req_pos
                    && !approx_pt(req_pos, win.host_position)
                    && let Some(p) = req_pos
                {
                    if (p.x - win.outer_x).abs() >= 0.1 || (p.y - win.outer_y).abs() >= 0.1 {
                        win.outer_x = p.x;
                        win.outer_y = p.y;
                        moved = true;
                    }
                    win.host_position = None;
                }
                let mut resized = prev_decor != win.decorations;
                if !is_dragging
                    && req_size != win.last_req_size
                    && !approx_size(req_size, win.host_size)
                {
                    let (cw, ch) = win.clamp_content_size(req_size.width, req_size.height);
                    if (cw - win.content_w).abs() >= 0.25 || (ch - win.content_h).abs() >= 0.25 {
                        win.content_w = cw;
                        win.content_h = ch;
                        resized = true;
                    }
                    win.host_size = None;
                }
                win.last_req_pos = req_pos;
                win.last_req_size = req_size;

                let (cx, cy) = win.content_origin();
                let (cw, ch) = (win.content_w, win.content_h);
                let (now, noh) = win.outer_size();
                let (cw_px, ch_px) = win.content_pixel_size(self.scale);
                let transparent = win.transparent;
                let now_vis = win.visible;
                let level_now = win.level;

                if prev_transparent != transparent {
                    transparency_changed.push((id, transparent));
                }
                if moved || resized {
                    let shell = shell_of(host_ctx);
                    self.window_host.in_scope(|| {
                        if resized {
                            req.set_layout_size(Size::new(cw, ch));
                            req.set_frame_size(Size::new(now, noh));
                        }
                        if let Some(mut surface) = shell.surface(RootId::Window(id)) {
                            surface.set_screen_origin(Some(Point::new(cx, cy)));
                            if resized {
                                surface.set_viewport(cw, ch);
                                surface.set_buffer_size(cw_px, ch_px);
                            }
                        }
                    });
                    layout_changed |= resized;
                }
                self.windows[idx].window = req;
                if prev_level != level_now {
                    level_changed = true;
                }
                if prev_vis && !now_vis {
                    if let Some(prev) = self.windows[idx].prev_damage.take() {
                        self.removed_damage.push(prev);
                    }
                    self.windows[idx].window.set_presented(false);
                    self.windows[idx].presented = false;
                    self.detach_interaction(shell_of(host_ctx), id);
                } else if !prev_vis && now_vis {
                    sync_surface_screen_origin(shell_of(host_ctx), &self.windows[idx]);
                    reveal_ids.push(id);
                }
                if prev_decor != self.windows[idx].decorations {
                    self.z_dirty = true;
                }
                continue;
            }

            any_changed = true;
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
            let (l, t, r, b) = if decorations {
                (DECOR_BORDER, DECOR_TITLE_H, DECOR_BORDER, DECOR_BORDER)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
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
            layout_changed = true;
            self.z_dirty = true;
        }

        if level_changed {
            self.sort_by_level();
            self.z_dirty = true;
        }
        for id in reveal_ids {
            self.raise_window(shell_of(host_ctx), id);
        }
        SyncWindowChanges {
            removed,
            transparency_changed,
            layout_changed,
            any_changed,
        }
    }

    pub fn debug_summary(&self) -> String {
        let mut active_buf = StackFmtBuf::<32>::new();
        let mut hovered_buf = StackFmtBuf::<32>::new();
        let mut icon_buf = StackFmtBuf::<32>::new();
        let _ = write!(active_buf, "{:?}", self.active_root);
        let _ = write!(hovered_buf, "{:?}", self.hovered_root);
        let _ = write!(icon_buf, "{:?}", self.pointer_icon);
        let mut out = String::with_capacity(64 + self.windows.len() * 48);
        if self.windows.len() <= 32 {
            let mut items = [WindowDebugSummaryItem {
                title: "",
                outer_x: 0.0,
                outer_y: 0.0,
                content_w: 0.0,
                content_h: 0.0,
                decorations: false,
                visible: false,
            }; 32];
            for (slot, w) in items.iter_mut().zip(self.windows.iter()) {
                *slot = WindowDebugSummaryItem {
                    title: &w.title,
                    outer_x: w.outer_x,
                    outer_y: w.outer_y,
                    content_w: w.content_w,
                    content_h: w.content_h,
                    decorations: w.decorations,
                    visible: w.visible,
                };
            }
            write_window_debug_summary_into(
                &mut out,
                active_buf.as_str(),
                hovered_buf.as_str(),
                icon_buf.as_str(),
                &items[..self.windows.len()],
            );
        } else {
            let items: Vec<WindowDebugSummaryItem<'_>> = self
                .windows
                .iter()
                .map(|w| WindowDebugSummaryItem {
                    title: &w.title,
                    outer_x: w.outer_x,
                    outer_y: w.outer_y,
                    content_w: w.content_w,
                    content_h: w.content_h,
                    decorations: w.decorations,
                    visible: w.visible,
                })
                .collect();
            write_window_debug_summary_into(
                &mut out,
                active_buf.as_str(),
                hovered_buf.as_str(),
                icon_buf.as_str(),
                &items,
            );
        }
        out
    }
}

struct CachedSurface {
    picture: Picture,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    content_rev: u64,
    corners: edge::Corners,
    /// Left, top, right and bottom end of the picture inside the window.
    seen: (i32, i32, i32, i32),
    /// The rows from this one on have a newer picture of a program than the scene. See
    /// [`CranposeHost::fast_blit_window_body_by_state`].
    copied_from: Option<u32>,
    /// These rows must be drawn again, so the scene needs the newest picture.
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

    /// The scene gets the newest picture. The next update draws the whole surface, because it can be the same
    /// picture as the last one of the scene.
    fn use_scene(&mut self) {
        self.wants_picture = false;
        if self.copied_from.take().is_some() {
            self.picture = Picture::default();
        }
    }

    /// Finds the picture in a window with a clear ground. Returns `true` when its edge moved.
    fn find_edge(&mut self, transparent: bool) -> bool {
        let seen = if transparent {
            edge::visible_part(&self.rgba, self.width, self.height)
        } else {
            (0, 0, self.width as i32, self.height as i32)
        };
        core::mem::replace(&mut self.seen, seen) != seen
    }

    /// Sets the corner radius. The next update draws the whole surface again.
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
    /// Another host covers the whole screen. This one keeps its state and draws nothing.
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

    /// `shortcut` is the same key with its Latin letter, see `KeyedEvent::shortcut`.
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

    /// Returns the typed [`cranpose::WindowState`] of the currently focused visible window.
    pub fn active_window_state(&self) -> Option<cranpose::WindowState> {
        self.router
            .windows
            .iter()
            .find(|w| w.visible && self.router.active_root() == RootId::Window(w.id))
            .and_then(|w| w.window.state())
    }

    /// State of the window that got the press of a button that is still down.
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

    /// Initiates an interactive floating move drag for the visible window matching typed
    /// [`cranpose::WindowState`] using the live cursor position (never matching by title string).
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

    /// Puts the pictures of the desktop and of its windows together in one area of the screen.
    fn draw_area(&mut self, hw_fb: &mut fb::Framebuffer, d: PixelRect, scale: f32) {
        let (sw, sh) = (self.width_px, self.height_px);
        let active_root = self.router.active_root;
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
            if win.decorations {
                let focused = active_root == RootId::Window(win.id);
                let th = libm::roundf(DECOR_TITLE_H * scale) as i32;
                let (tr, tg, tb) = if focused { (26, 38, 62) } else { (16, 24, 40) };
                let (br, bg, bb) = if focused {
                    (56, 189, 248)
                } else {
                    (48, 62, 88)
                };
                fill_clipped(hw_fb, ox, oy, ow, oh, d, br, bg, bb, 255);
                fill_clipped(hw_fb, ox + 1, oy + 1, ow - 2, th - 1, d, tr, tg, tb, 255);
                let close_w = libm::roundf(DECOR_CLOSE_W * scale) as i32;
                let close_x = ox + ow - close_w - 1;
                fill_clipped(
                    hw_fb,
                    close_x,
                    oy + 3,
                    close_w - 3,
                    th - 6,
                    d,
                    225,
                    29,
                    72,
                    235,
                );
                let dx0 = d.x as i32;
                let dy0 = d.y as i32;
                let dx1 = (d.x + d.width) as i32;
                let dy1 = (d.y + d.height) as i32;
                hw_fb.draw_shadow_text(
                    ox + 8,
                    oy + (th - 7) / 2,
                    dx0.max(ox + 4),
                    dy0.max(oy),
                    dx1.min(close_x - 4),
                    dy1.min(oy + th),
                    &win.title,
                    241,
                    245,
                    249,
                );
                hw_fb.draw_shadow_text(
                    close_x + (close_w - 8) / 2,
                    oy + (th - 7) / 2,
                    dx0.max(close_x),
                    dy0.max(oy),
                    dx1.min(ox + ow - 1),
                    dy1.min(oy + th),
                    "X",
                    255,
                    255,
                    255,
                );
            }
            let (cx, cy) = win.content_origin();
            let cx_px = libm::roundf(cx * scale) as i32;
            let cy_px = libm::roundf(cy * scale) as i32;
            let Some(cached) = cached_surface else {
                continue;
            };
            let Some(crect) = clip_rect(
                cx_px,
                cy_px,
                cx_px + cached.width as i32,
                cy_px + cached.height as i32,
                sw,
                sh,
            ) else {
                continue;
            };
            let Some(vis) = intersect_rect(crect, d) else {
                continue;
            };
            // Only the corner rows of an opaque window need the slower blend.
            let corner = cached.corners.radius() as i32;
            let bottom = cy_px + cached.height as i32;
            for (y0, y1, blend) in [
                (cy_px, cy_px + corner, true),
                (cy_px + corner, bottom - corner, win.transparent),
                (bottom - corner, bottom, true),
            ] {
                let (y0, y1) = (y0.max(vis.y as i32), y1.min((vis.y + vis.height) as i32));
                if y1 <= y0 {
                    continue;
                }
                hw_fb.composite_rgba_rect(
                    vis.x as i32,
                    y0,
                    vis.width,
                    (y1 - y0) as u32,
                    (vis.x as i32 - cx_px) as u32,
                    (y0 - cy_px) as u32,
                    cached.width,
                    &cached.rgba,
                    blend,
                );
            }
        }
    }

    /// Fast-blits a 1:1 RGBA8 body frame below `body_top_px` straight into the window's cached surface,
    /// `hw_fb.shadow`, and BAR1 VRAM when the active borderless window matching `state` is
    /// unobstructed, skipping `ImageBitmap` hashing and Cranpose recomposition (~0.4 ms vs ~18 ms).
    /// The scene keeps the older picture, see [`Self::wants_picture`].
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
        if cw != frame_w || ch != frame_h.saturating_add(body_top_px) {
            return false;
        }
        let (cx, cy) = win.content_origin();
        let cx_px = libm::roundf(cx) as i32;
        let cy_px = libm::roundf(cy) as i32;
        let body_y_px = cy_px.saturating_add(body_top_px as i32);
        let Some(body_screen) = clip_rect(
            cx_px,
            body_y_px,
            cx_px.saturating_add(frame_w as i32),
            body_y_px.saturating_add(frame_h as i32),
            self.width_px,
            self.height_px,
        ) else {
            return false;
        };
        for above in &self.router.windows[idx + 1..] {
            if !above.visible {
                continue;
            }
            if let Some(admg) = above.damage_rect(1.0, self.width_px, self.height_px)
                && intersect_rect(admg, body_screen).is_some()
            {
                return false;
            }
        }
        let win_id = win.id;
        let Some(surf_idx) = self
            .window_surfaces
            .iter()
            .position(|(id, _)| *id == win_id)
        else {
            return false;
        };
        let cached = &mut self.window_surfaces[surf_idx].1;
        if cached.width != cw || cached.height != ch {
            return false;
        }

        // The picture lies below the edge line and inside the round corners.
        let corner = cached.corners.radius();
        if cw < 2 * corner.max(1) || ch < 2 * corner.max(1) || frame_h <= corner {
            return false;
        }
        let stride_bytes = (cw as usize) * 4;
        cached.rgba[body_top_px as usize * stride_bytes..].copy_from_slice(rgba);
        let line = cranos_shell::theme::palette().outline;
        cached
            .corners
            .line(&mut cached.rgba, cw, ch, body_top_px..ch, line);
        cached.corners.cut(&mut cached.rgba, cw, ch);
        cached.content_rev = cached.content_rev.wrapping_add(1).max(1);
        cached.copied_from = Some(body_top_px);

        // When the RTX GPU compositor is active, present through its atomic 3-slot swapchain
        // instead of bypassing directly to BAR1 so capture leases & visible_seq stay consistent!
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
        // The desktop shows through the round corners.
        for (x, y) in [
            (0, 0),
            (cw - corner, 0),
            (0, ch - corner),
            (cw - corner, ch - corner),
        ] {
            let (x, y0) = (cx_px + x as i32, cy_px + y as i32);
            if y >= body_top_px
                && let Some(area) = clip_rect(
                    x,
                    y0,
                    x + corner as i32,
                    y0 + corner as i32,
                    self.width_px,
                    self.height_px,
                )
            {
                self.draw_area(hw_fb, area, 1.0);
            }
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

    /// The desktop must draw the picture of a program again, and its scene has an older one.
    pub fn wants_picture(&mut self, state: cranpose::WindowState) -> bool {
        self.cached_surface(state)
            .is_some_and(|cached| cached.wants_picture)
    }

    /// The next frame gets the newest picture of a program through the scene.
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

    /// Hides the ring of the keyboard focus, as a press of the left button does.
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

    /// Lists the labelled controls of the desktop and of each visible window, front to back.
    /// Cranpose builds the semantics tree for this call only. Frames do not pay for it.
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

    /// Composes, lays out, rasterizes and presents one frame. Returns `false` when nothing changed.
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

    /// Tells the native apps that the screen shows the current pixels of every visible window.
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

        // Fast zero-readback RTX GPU compositor path for daily desktop borderless windows!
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
        let cpu_t0 = crate::cpu::now_nanos();
        crate::gpu_compositor::count_cpu_redrawn_px(u64::from(d.width) * u64::from(d.height));

        hw_fb.hide_cursor();
        self.draw_area(hw_fb, d, scale);

        hw_fb.flush_shadow_rect(d.x, d.y, d.width, d.height);
        crate::gpu_compositor::record_cpu_frame_us(
            crate::cpu::now_nanos().saturating_sub(cpu_t0) / 1000,
        );
        self.windows_shown();
        if show_cursor || fb::is_live_cursor_active() {
            let (cx, cy) = fb::live_cursor_pos();
            hw_fb.draw_cursor(cx, cy);
        }
        true
    }
}

/// Shadow pictures of the windows for the GPU compositor. A window move needs no new picture.
#[derive(Default)]
struct GpuShadows {
    items: Vec<GpuShadow>,
    scratch: edge::ShadowScratch,
    /// Number of pictures drawn so far. The compositor uploads a picture with a new number.
    drawn: u64,
}

struct GpuShadow {
    window: NodeId,
    /// Place of the picture inside the window and corner radius.
    shape: ((i32, i32, i32, i32), u32),
    bands: [edge::ShadowBand; 4],
    rev: u64,
}

impl GpuShadows {
    // Draws the shadow of each new or resized window, reusing band RGBA buffers in place.
    fn sync(
        &mut self,
        windows: &[ManagedWindow],
        surfaces: &[(NodeId, CachedSurface)],
        scale: f32,
    ) {
        self.items
            .retain(|item| windows.iter().any(|win| win.id == item.window));
        for win in windows.iter().filter(|win| win.shadow && !win.decorations) {
            let Some((_, surface)) = surfaces.iter().find(|(id, _)| *id == win.id) else {
                continue;
            };
            let shape = (surface.seen, surface.corners.radius());
            let old = self.items.iter().position(|item| item.window == win.id);
            if old.is_some_and(|i| self.items[i].shape == shape) {
                continue;
            }
            self.drawn += 1;
            let ((left, top, right, bottom), corner) = shape;
            let size = ((right - left) as u32, (bottom - top) as u32);
            match old {
                Some(i) => {
                    let item = &mut self.items[i];
                    edge::shadow_bands_into(
                        size.0,
                        size.1,
                        corner,
                        scale,
                        &mut self.scratch,
                        &mut item.bands,
                    );
                    item.shape = shape;
                    item.rev = self.drawn;
                }
                None => {
                    let mut bands = core::array::from_fn(|_| edge::ShadowBand::default());
                    edge::shadow_bands_into(
                        size.0,
                        size.1,
                        corner,
                        scale,
                        &mut self.scratch,
                        &mut bands,
                    );
                    self.items.push(GpuShadow {
                        window: win.id,
                        shape,
                        bands,
                        rev: self.drawn,
                    });
                }
            }
        }
    }

    /// Adds the shadow layers of `win`. A window that lost its shadow keeps hidden layers,
    /// because the compositor never takes the ID of a removed layer again.
    fn push<'a>(&'a self, win: &ManagedWindow, scale: f32, opacity: u8, layers: &mut LayerBuf<'a>) {
        let Some(item) = self.items.iter().find(|item| item.window == win.id) else {
            return;
        };
        let (x, y) = win.content_origin();
        let (left, top, ..) = item.shape.0;
        let (x, y) = (
            libm::roundf(x * scale) as i32 + left,
            libm::roundf(y * scale) as i32 + top,
        );
        for (part, band) in item.bands.iter().enumerate() {
            let id = SHADOW_LAYER | win.native_host_id.0 << 2 | part as u64;
            layers.push(crate::gpu_compositor::DesktopLayerInput {
                host_id: cranos_runtime::focus_contract::HostWindowId(id),
                node_id: id,
                dst_x: x + band.x,
                dst_y: y + band.y,
                width: band.width,
                height: band.height,
                content_rev: item.rev,
                visible: win.visible && win.shadow,
                translucent: true,
                opacity,
                backdrop_blur_radius: 0,
                rgba: &band.rgba,
            });
        }
    }
}

/// Bit of a layer ID that no window has.
const SHADOW_LAYER: u64 = 1 << 62;

const INLINE_GPU_LAYERS: usize = 64;

enum LayerBuf<'a> {
    Inline {
        buf: [crate::gpu_compositor::DesktopLayerInput<'a>; INLINE_GPU_LAYERS],
        len: usize,
    },
    Spill(Vec<crate::gpu_compositor::DesktopLayerInput<'a>>),
}

impl<'a> LayerBuf<'a> {
    const fn empty_layer() -> crate::gpu_compositor::DesktopLayerInput<'static> {
        crate::gpu_compositor::DesktopLayerInput {
            host_id: cranos_runtime::focus_contract::HostWindowId(0),
            node_id: 0,
            dst_x: 0,
            dst_y: 0,
            width: 0,
            height: 0,
            content_rev: 0,
            visible: false,
            translucent: false,
            opacity: 0,
            backdrop_blur_radius: 0,
            rgba: &[],
        }
    }

    fn with_capacity(needed: usize) -> Self {
        if needed <= INLINE_GPU_LAYERS {
            Self::Inline {
                buf: [const { Self::empty_layer() }; INLINE_GPU_LAYERS],
                len: 0,
            }
        } else {
            Self::Spill(Vec::with_capacity(needed))
        }
    }

    fn push(&mut self, layer: crate::gpu_compositor::DesktopLayerInput<'a>) {
        match self {
            Self::Inline { buf, len } if *len < INLINE_GPU_LAYERS => {
                buf[*len] = layer;
                *len += 1;
            }
            Self::Inline { buf, len } => {
                let mut vec = Vec::with_capacity(*len + 8);
                for slot in buf.iter_mut().take(*len) {
                    vec.push(core::mem::replace(slot, Self::empty_layer()));
                }
                vec.push(layer);
                *self = Self::Spill(vec);
            }
            Self::Spill(vec) => vec.push(layer),
        }
    }

    fn as_slice(&self) -> &[crate::gpu_compositor::DesktopLayerInput<'a>] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Spill(vec) => vec.as_slice(),
        }
    }
}

/// Paints window shadows. It keeps the two density rows between frames.
#[derive(Default)]
struct ShadePainter {
    across: Vec<u8>,
    down: Vec<u8>,
}

impl ShadePainter {
    /// Darkens the pixels of `clip` around the window `body` (left, top, right, bottom).
    /// `reach` is the window with its shadow. The body stays free, except for its corners.
    #[allow(clippy::too_many_arguments)]
    fn paint(
        &mut self,
        hw_fb: &mut fb::Framebuffer,
        body: (i32, i32, i32, i32),
        corner: i32,
        reach: PixelRect,
        clip: PixelRect,
        scale: f32,
        strength: u32,
    ) {
        let Some(area) = intersect_rect(reach, clip) else {
            return;
        };
        let (left, top, right, bottom) = body;
        let (x0, x1) = (area.x as i32, (area.x + area.width) as i32);
        let (y0, y1) = (area.y as i32, (area.y + area.height) as i32);
        if x0 >= left && x1 <= right && y0 >= top + corner && y1 <= bottom - corner {
            return;
        }
        let drop = edge::drop_px(scale);
        edge::density(left, right, x0..x1, scale, &mut self.across);
        edge::density(top + drop, bottom + drop, y0..y1, scale, &mut self.down);
        for y in y0..y1 {
            let row = u32::from(self.down[(y - y0) as usize]) * strength / 255;
            if row == 0 {
                continue;
            }
            let mut dark = |from: i32, to: i32| {
                let (from, to) = (from.max(x0), to.min(x1));
                if from < to {
                    let cover = &self.across[(from - x0) as usize..(to - x0) as usize];
                    hw_fb.darken_shadow_row(from as u32, y as u32, cover, row);
                }
            };
            if y < top || y >= bottom {
                dark(x0, x1);
            } else {
                let inside = if y < top + corner || y >= bottom - corner {
                    corner
                } else {
                    0
                };
                dark(x0, left + inside);
                dark(right - inside, x1);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_clipped(
    hw_fb: &mut fb::Framebuffer,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    clip: PixelRect,
    r: u8,
    g: u8,
    b: u8,
    a: u8,
) {
    let x0 = x.max(clip.x as i32);
    let y0 = y.max(clip.y as i32);
    let x1 = x.saturating_add(w).min((clip.x + clip.width) as i32);
    let y1 = y.saturating_add(h).min((clip.y + clip.height) as i32);
    if x1 > x0 && y1 > y0 {
        hw_fb.fill_shadow_rect_alpha(x0, y0, x1 - x0, y1 - y0, r, g, b, a);
    }
}

/// Translates a bare-metal CranOS [`KeyCode`] into a Cranpose [`Key`] for both window input
/// and global `cranpose::menu_host::dispatch_shortcut` matching.
pub fn keycode_to_cranpose_key(key: KeyCode) -> Option<Key> {
    Some(match key {
        KeyCode::Char(c) => match map_cranpose_char_key(c) {
            CranposeAsciiKey::Unknown => Key::Unknown,
            CranposeAsciiKey::Spacebar => Key::Spacebar,
            CranposeAsciiKey::A => Key::A,
            CranposeAsciiKey::B => Key::B,
            CranposeAsciiKey::C => Key::C,
            CranposeAsciiKey::D => Key::D,
            CranposeAsciiKey::E => Key::E,
            CranposeAsciiKey::F => Key::F,
            CranposeAsciiKey::G => Key::G,
            CranposeAsciiKey::H => Key::H,
            CranposeAsciiKey::I => Key::I,
            CranposeAsciiKey::J => Key::J,
            CranposeAsciiKey::K => Key::K,
            CranposeAsciiKey::L => Key::L,
            CranposeAsciiKey::M => Key::M,
            CranposeAsciiKey::N => Key::N,
            CranposeAsciiKey::O => Key::O,
            CranposeAsciiKey::P => Key::P,
            CranposeAsciiKey::Q => Key::Q,
            CranposeAsciiKey::R => Key::R,
            CranposeAsciiKey::S => Key::S,
            CranposeAsciiKey::T => Key::T,
            CranposeAsciiKey::U => Key::U,
            CranposeAsciiKey::V => Key::V,
            CranposeAsciiKey::W => Key::W,
            CranposeAsciiKey::X => Key::X,
            CranposeAsciiKey::Y => Key::Y,
            CranposeAsciiKey::Z => Key::Z,
            CranposeAsciiKey::Zero => Key::Zero,
            CranposeAsciiKey::One => Key::One,
            CranposeAsciiKey::Two => Key::Two,
            CranposeAsciiKey::Three => Key::Three,
            CranposeAsciiKey::Four => Key::Four,
            CranposeAsciiKey::Five => Key::Five,
            CranposeAsciiKey::Six => Key::Six,
            CranposeAsciiKey::Seven => Key::Seven,
            CranposeAsciiKey::Eight => Key::Eight,
            CranposeAsciiKey::Nine => Key::Nine,
            CranposeAsciiKey::Comma => Key::Comma,
            CranposeAsciiKey::Period => Key::Period,
            CranposeAsciiKey::Slash => Key::Slash,
            CranposeAsciiKey::Minus => Key::Minus,
            CranposeAsciiKey::Equals => Key::Equals,
        },
        KeyCode::Enter => Key::Enter,
        KeyCode::Backspace => Key::Backspace,
        KeyCode::Delete => Key::Delete,
        KeyCode::Tab => Key::Tab,
        KeyCode::Escape => Key::Escape,
        KeyCode::Left => Key::DirectionLeft,
        KeyCode::Right => Key::DirectionRight,
        KeyCode::Up => Key::DirectionUp,
        KeyCode::Down => Key::DirectionDown,
        KeyCode::Home => Key::MoveHome,
        KeyCode::End => Key::MoveEnd,
        KeyCode::PageUp => Key::PageUp,
        KeyCode::PageDown => Key::PageDown,
        KeyCode::F1 => Key::F1,
        KeyCode::F2 => Key::F2,
        KeyCode::F3 => Key::F3,
        KeyCode::F4 => Key::F4,
        KeyCode::F5 => Key::F5,
        KeyCode::F6 => Key::F6,
        KeyCode::F7 => Key::F7,
        KeyCode::F8 => Key::F8,
        KeyCode::F9 => Key::F9,
        KeyCode::F10 => Key::F10,
        KeyCode::F11 => Key::F11,
        KeyCode::F12 => Key::F12,
        KeyCode::F13 => Key::F13,
        KeyCode::PrintScreen => Key::PrintScreen,
        KeyCode::Other => return None,
    })
}

/// A program types the character of `key` and compares `shortcut` with its shortcuts.
fn build_key_event(
    key: KeyCode,
    shortcut: KeyCode,
    mods: Modifiers,
    event_type: KeyEventType,
) -> Option<KeyEvent> {
    let suppress_text = event_type == KeyEventType::KeyUp || mods.ctrl || mods.alt || mods.meta;
    let ckey = keycode_to_cranpose_key(shortcut)?;
    let text = match key {
        KeyCode::Char(c) if !suppress_text => {
            let mut buf = [0u8; 4];
            String::from(c.encode_utf8(&mut buf))
        }
        _ => String::new(),
    };
    Some(KeyEvent::new(ckey, text, mods, event_type))
}
