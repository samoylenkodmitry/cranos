//! Pure platform-independent multi-window Z-order, focus, hover, multi-button pointer capture,
//! cascade placement, and drag/resize state machine.

use alloc::string::String;
use alloc::vec::Vec;

use crate::geometry::{
    ChromeHitPart, ChromeInsets, MIN_SURFACE_DIM, PixelRect, ResizeEdge, WindowFocusPolicy,
    WindowLayerLevel, clamp_drag_position, classify_chrome_hit, compute_damage_rect,
    compute_resize_drag,
};

/// Opaque window surface identifier inside [`WindowStack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StackWindowId(pub u64);

/// Pointer target root (primary desktop surface or a specific stacked window).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HitRoot {
    /// Primary desktop background/root surface.
    #[default]
    Primary,
    /// Managed floating/overlay window surface.
    Window(StackWindowId),
}

/// Mouse button kind tracked by pointer capture masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointerButtonKind {
    /// Left/primary button.
    Primary,
    /// Right/secondary button.
    Secondary,
    /// Middle/wheel button.
    Middle,
    /// Any auxiliary button.
    Other,
}

impl PointerButtonKind {
    /// Bitmask representing this pointer button inside `pressed_buttons`.
    #[inline]
    pub const fn bit(self) -> u8 {
        match self {
            Self::Primary => 1 << 0,
            Self::Secondary => 1 << 1,
            Self::Middle => 1 << 2,
            Self::Other => 1 << 3,
        }
    }
}

/// Active interactive move or resize drag state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowDragState {
    /// Translating a window by keeping cursor offset `(grab_dx, grab_dy)` from outer origin.
    Move {
        /// Target window identifier.
        id: StackWindowId,
        /// Pointer X offset from `outer_x` when drag began.
        grab_dx: f32,
        /// Pointer Y offset from `outer_y` when drag began.
        grab_dy: f32,
    },
    /// Resizing a window from an edge or corner.
    Resize {
        /// Target window identifier.
        id: StackWindowId,
        /// Edge/corner being dragged.
        dir: ResizeEdge,
        /// Initial pointer X in desktop coordinates.
        start_x: f32,
        /// Initial pointer Y in desktop coordinates.
        start_y: f32,
        /// Initial window outer X.
        orig_outer_x: f32,
        /// Initial window outer Y.
        orig_outer_y: f32,
        /// Initial content width.
        orig_content_w: f32,
        /// Initial content height.
        orig_content_h: f32,
    },
}

/// Pure geometry and policy state for one managed window inside [`WindowStack`].
#[derive(Clone, Debug, PartialEq)]
pub struct WindowSlot {
    /// Unique window identifier.
    pub id: StackWindowId,
    /// Window title string.
    pub title: String,
    /// Whether host-drawn titlebar/border chrome is enabled.
    pub decorations: bool,
    /// Whether content surface uses alpha transparency.
    pub transparent: bool,
    /// Whether a drop shadow is drawn around the window.
    pub shadow: bool,
    /// Whether edge/corner resizing is allowed.
    pub resizable: bool,
    /// Whether the window is currently visible.
    pub visible: bool,
    /// Z-order band (`Normal < AlwaysOnTop < Overlay`).
    pub level: WindowLayerLevel,
    /// Keyboard focus policy (`Focusable` vs `Never`).
    pub focus: WindowFocusPolicy,
    /// Minimum allowed content width.
    pub min_w: f32,
    /// Minimum allowed content height.
    pub min_h: f32,
    /// Maximum allowed content width.
    pub max_w: f32,
    /// Maximum allowed content height.
    pub max_h: f32,
    /// Outer left X in logical desktop units.
    pub outer_x: f32,
    /// Outer top Y in logical desktop units.
    pub outer_y: f32,
    /// Content width in logical desktop units.
    pub content_w: f32,
    /// Content height in logical desktop units.
    pub content_h: f32,
}

impl WindowSlot {
    /// Returns host chrome insets for this window.
    #[inline]
    pub const fn chrome_insets(&self) -> ChromeInsets {
        ChromeInsets::for_decorations(self.decorations)
    }

    /// Returns outer `(width, height)` including host chrome.
    #[inline]
    pub fn outer_size(&self) -> (f32, f32) {
        let c = self.chrome_insets();
        (
            self.content_w + c.left + c.right,
            self.content_h + c.top + c.bottom,
        )
    }

    /// Returns content top-left `(x, y)` in logical desktop units.
    #[inline]
    pub fn content_origin(&self) -> (f32, f32) {
        let c = self.chrome_insets();
        (self.outer_x + c.left, self.outer_y + c.top)
    }

    /// Returns physical pixel content `(width, height)` rounded at `scale` (clamped `>= 1`).
    #[inline]
    pub fn content_pixel_size(&self, scale: f32) -> (u32, u32) {
        let w = libm::roundf(self.content_w * scale).max(1.0) as u32;
        let h = libm::roundf(self.content_h * scale).max(1.0) as u32;
        (w, h)
    }

    /// Returns whether logical coordinate `(lx, ly)` lies inside this window's outer rectangle.
    #[inline]
    pub fn contains_outer(&self, lx: f32, ly: f32) -> bool {
        let (ow, oh) = self.outer_size();
        lx >= self.outer_x && ly >= self.outer_y && lx < self.outer_x + ow && ly < self.outer_y + oh
    }

    /// Translates desktop coordinates `(lx, ly)` to content-local coordinates when inside content.
    #[inline]
    pub fn content_local(&self, lx: f32, ly: f32) -> Option<(f32, f32)> {
        let (cx, cy) = self.content_origin();
        let rx = lx - cx;
        let ry = ly - cy;
        if rx >= 0.0 && ry >= 0.0 && rx < self.content_w && ry < self.content_h {
            Some((rx, ry))
        } else {
            None
        }
    }

    /// Computes screen-clipped damage rect for this window including optional shadow margins.
    #[allow(clippy::too_many_arguments)]
    pub fn damage_rect(
        &self,
        shadow_margins: (f32, f32, f32, f32),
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
            shadow_margins.0,
            shadow_margins.1,
            shadow_margins.2,
            shadow_margins.3,
            scale,
            screen_px_w,
            screen_px_h,
        )
    }

    /// Clamps requested content dimensions to `[min, max]`.
    #[inline]
    pub fn clamp_content_size(&self, w: f32, h: f32) -> (f32, f32) {
        let max_w = self.max_w.max(self.min_w);
        let max_h = self.max_h.max(self.min_h);
        (w.clamp(self.min_w, max_w), h.clamp(self.min_h, max_h))
    }
}

/// Outcome of routing a primary/secondary pointer press through [`WindowStack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointerPressResult {
    /// Target root receiving this press.
    pub target: HitRoot,
    /// Whether this was the first button pressed (`pressed_buttons` transitioned `0 -> nonzero`).
    pub first_press: bool,
    /// Chrome action triggered directly by host decorations, if any.
    pub chrome_hit: Option<ChromeHitPart>,
    /// Whether the close button was clicked (no drag started).
    pub close_requested: bool,
}

/// Renderer-agnostic multi-window Z-order, focus, hover, and pointer-capture state machine.
pub struct WindowStack {
    windows: Vec<WindowSlot>,
    screen_w: f32,
    screen_h: f32,
    work_area_top: f32,
    work_area_bottom: f32,
    scale: f32,
    cursor_x: f32,
    cursor_y: f32,
    hovered_root: HitRoot,
    active_root: HitRoot,
    pressed_root: Option<HitRoot>,
    pressed_buttons: u8,
    active_drag: Option<WindowDragState>,
    z_dirty: bool,
    cascade_idx: u32,
}

impl WindowStack {
    /// Creates an empty window stack for a display of physical size `(width_px, height_px)`.
    pub fn new(width_px: u32, height_px: u32, scale: f32) -> Self {
        let safe_scale = if scale > 0.0 { scale } else { 1.0 };
        let screen_w = width_px as f32 / safe_scale;
        let screen_h = height_px as f32 / safe_scale;
        Self {
            windows: Vec::new(),
            screen_w,
            screen_h,
            work_area_top: 0.0,
            work_area_bottom: 0.0,
            scale: safe_scale,
            cursor_x: screen_w * 0.5,
            cursor_y: screen_h * 0.5,
            hovered_root: HitRoot::Primary,
            active_root: HitRoot::Primary,
            pressed_root: None,
            pressed_buttons: 0,
            active_drag: None,
            z_dirty: false,
            cascade_idx: 0,
        }
    }

    /// Configures top and bottom reserved work-area insets (menu bar and dock).
    pub fn set_work_area(&mut self, top: f32, bottom: f32) {
        self.work_area_top = top.max(0.0);
        self.work_area_bottom = bottom.max(0.0);
    }

    /// Returns the currently focused root.
    #[inline]
    pub const fn active_root(&self) -> HitRoot {
        self.active_root
    }

    /// Returns the currently hovered root.
    #[inline]
    pub const fn hovered_root(&self) -> HitRoot {
        self.hovered_root
    }

    /// Returns the currently captured root while any pointer button is held.
    #[inline]
    pub const fn pressed_root(&self) -> Option<HitRoot> {
        if self.pressed_buttons != 0 {
            self.pressed_root
        } else {
            None
        }
    }

    /// Returns the active interactive move/resize drag state, if any.
    #[inline]
    pub const fn active_drag(&self) -> Option<WindowDragState> {
        self.active_drag
    }

    /// Returns the display scale factor.
    #[inline]
    pub const fn scale(&self) -> f32 {
        self.scale
    }

    /// Returns the live cursor position in logical desktop coordinates.
    #[inline]
    pub const fn cursor_pos(&self) -> (f32, f32) {
        (self.cursor_x, self.cursor_y)
    }

    /// Returns all managed windows in back-to-front Z-order.
    #[inline]
    pub fn windows(&self) -> &[WindowSlot] {
        &self.windows
    }

    /// Consumes and returns whether Z-order or focus changed since the last check.
    #[inline]
    pub fn take_z_dirty(&mut self) -> bool {
        core::mem::take(&mut self.z_dirty)
    }

    /// Looks up the index of a window by ID.
    #[inline]
    pub fn index_of(&self, id: StackWindowId) -> Option<usize> {
        self.windows.iter().position(|w| w.id == id)
    }

    /// Returns whether `root` currently exists and is visible.
    pub fn root_exists(&self, root: HitRoot) -> bool {
        match root {
            HitRoot::Primary => true,
            HitRoot::Window(id) => self.windows.iter().any(|w| w.id == id && w.visible),
        }
    }

    /// Computes the next default cascade origin `(x, y)` for an unpositioned window.
    pub fn next_cascade_origin(&mut self) -> (f32, f32) {
        let step = (self.cascade_idx % 8) as f32;
        self.cascade_idx = self.cascade_idx.wrapping_add(1);
        (80.0 + step * 32.0, self.work_area_top + 18.0 + step * 28.0)
    }

    /// Clamps a host-relative requested origin `(x, y)` inside visible screen bounds.
    pub fn clamp_host_relative_origin(&self, x: f32, y: f32) -> (f32, f32) {
        (
            x.clamp(0.0, (self.screen_w - MIN_SURFACE_DIM).max(0.0)),
            y.clamp(0.0, (self.screen_h - MIN_SURFACE_DIM).max(0.0)),
        )
    }

    /// Inserts a new window in level-ordered Z position, focusing it when visible & focusable.
    pub fn add_window(&mut self, slot: WindowSlot) {
        let id = slot.id;
        let visible = slot.visible;
        let focus = slot.focus;
        let rank = slot.level.rank();
        let pos = self
            .windows
            .iter()
            .position(|w| w.level.rank() > rank)
            .unwrap_or(self.windows.len());
        self.windows.insert(pos, slot);
        if visible && focus != WindowFocusPolicy::Never {
            self.active_root = HitRoot::Window(id);
        }
        self.z_dirty = true;
    }

    /// Removes a window and cleanly evicts hover, pointer capture, drag, and focus.
    pub fn remove_window(&mut self, id: StackWindowId) -> Option<WindowSlot> {
        let idx = self.index_of(id)?;
        let gone = self.windows.remove(idx);
        self.detach_interaction(id);
        self.z_dirty = true;
        Some(gone)
    }

    /// Changes visibility of a window, evicting interactions when hidden or raising when shown.
    pub fn set_window_visible(&mut self, id: StackWindowId, visible: bool) -> bool {
        let Some(idx) = self.index_of(id) else {
            return false;
        };
        let prev = self.windows[idx].visible;
        if prev == visible {
            return false;
        }
        self.windows[idx].visible = visible;
        if prev && !visible {
            self.detach_interaction(id);
        } else if !prev && visible {
            self.raise_window(id);
        }
        self.z_dirty = true;
        true
    }

    /// Evicts hover, pointer capture, drag, and active focus from `id`, falling back to the
    /// topmost remaining visible focusable window or [`HitRoot::Primary`].
    pub fn detach_interaction(&mut self, id: StackWindowId) {
        if self.hovered_root == HitRoot::Window(id) {
            self.hovered_root = HitRoot::Primary;
        }
        if self.pressed_root == Some(HitRoot::Window(id)) {
            self.pressed_root = None;
            self.pressed_buttons = 0;
        }
        if matches!(
            self.active_drag,
            Some(WindowDragState::Move { id: did, .. } | WindowDragState::Resize { id: did, .. })
                if did == id
        ) {
            self.active_drag = None;
        }
        if self.active_root == HitRoot::Window(id) {
            self.active_root = self
                .windows
                .iter()
                .rev()
                .find(|w| w.id != id && w.visible && w.focus != WindowFocusPolicy::Never)
                .map_or(HitRoot::Primary, |w| HitRoot::Window(w.id));
            self.z_dirty = true;
        }
    }

    /// Raises `id` to the top of its [`WindowLayerLevel`] band and focuses it if allowed.
    pub fn raise_window(&mut self, id: StackWindowId) -> bool {
        let Some(idx) = self.index_of(id) else {
            return false;
        };
        let rank = self.windows[idx].level.rank();
        let focus = self.windows[idx].focus;
        let mut changed = false;
        let target_pos = self
            .windows
            .iter()
            .rposition(|w| w.level.rank() == rank)
            .unwrap_or(idx);
        if idx != target_pos {
            let win = self.windows.remove(idx);
            self.windows.insert(target_pos, win);
            self.z_dirty = true;
            changed = true;
        }
        if focus != WindowFocusPolicy::Never && self.active_root != HitRoot::Window(id) {
            self.active_root = HitRoot::Window(id);
            self.z_dirty = true;
            changed = true;
        }
        changed
    }

    /// Re-sorts windows monotonically by [`WindowLayerLevel`].
    pub fn sort_by_level(&mut self) {
        self.windows.sort_by_key(|w| w.level.rank());
        self.z_dirty = true;
    }

    /// Returns the topmost visible [`HitRoot`] covering desktop coordinates `(lx, ly)`.
    pub fn hit_test(&self, lx: f32, ly: f32) -> HitRoot {
        for win in self.windows.iter().rev() {
            if win.visible && win.contains_outer(lx, ly) {
                return HitRoot::Window(win.id);
            }
        }
        HitRoot::Primary
    }

    /// Returns the topmost visible `Normal`-level window, if any.
    pub fn top_normal_window(&self) -> Option<&WindowSlot> {
        self.windows
            .iter()
            .rev()
            .find(|w| w.visible && w.level == WindowLayerLevel::Normal)
    }

    /// Translates desktop coordinates `(lx, ly)` into surface-local coordinates for `root`.
    pub fn local_coords(
        &self,
        root: HitRoot,
        lx: f32,
        ly: f32,
        force_local: bool,
    ) -> Option<(f32, f32)> {
        match root {
            HitRoot::Primary => Some((lx, ly)),
            HitRoot::Window(id) => self.index_of(id).and_then(|idx| {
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

    /// Routes a pointer move to `(lx, ly)`, updating active move/resize drags or hovered root.
    pub fn pointer_move(&mut self, lx: f32, ly: f32) -> HitRoot {
        self.cursor_x = lx;
        self.cursor_y = ly;
        if let Some(drag) = self.active_drag {
            self.apply_active_drag(drag, lx, ly);
            return self.hovered_root;
        }
        let target = if self.pressed_buttons != 0 {
            self.pressed_root
                .filter(|&r| self.root_exists(r))
                .unwrap_or(HitRoot::Primary)
        } else {
            self.hit_test(lx, ly)
        };
        self.hovered_root = target;
        target
    }

    /// Routes a pointer press, enforcing multi-button capture preservation and decorated chrome
    /// close/move/resize initiation.
    pub fn pointer_press(&mut self, button: PointerButtonKind) -> PointerPressResult {
        let bit = button.bit();
        let target = if self.pressed_buttons != 0
            && let Some(pr) = self.pressed_root
            && self.root_exists(pr)
        {
            pr
        } else {
            self.hit_test(self.cursor_x, self.cursor_y)
        };
        let first_press = self.pressed_buttons == 0;
        self.hovered_root = target;
        if first_press {
            match target {
                HitRoot::Window(id) => {
                    self.raise_window(id);
                }
                HitRoot::Primary => {
                    if self.active_root != HitRoot::Primary {
                        self.active_root = HitRoot::Primary;
                        self.z_dirty = true;
                    }
                }
            }
        }
        let mut chrome_hit = None;
        if first_press
            && button == PointerButtonKind::Primary
            && let HitRoot::Window(id) = target
            && let Some(idx) = self.index_of(id)
            && self.windows[idx].decorations
        {
            let w = &self.windows[idx];
            let (ow, oh) = w.outer_size();
            let part = classify_chrome_hit(
                (w.outer_x, w.outer_y, ow, oh),
                w.decorations,
                w.resizable,
                (self.cursor_x, self.cursor_y),
            );
            chrome_hit = Some(part);
            match part {
                ChromeHitPart::CloseButton => {
                    return PointerPressResult {
                        target,
                        first_press,
                        chrome_hit,
                        close_requested: true,
                    };
                }
                ChromeHitPart::Resize(dir) => {
                    self.active_drag = Some(WindowDragState::Resize {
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
                    return PointerPressResult {
                        target,
                        first_press,
                        chrome_hit,
                        close_requested: false,
                    };
                }
                ChromeHitPart::TitleBar => {
                    self.active_drag = Some(WindowDragState::Move {
                        id,
                        grab_dx: self.cursor_x - w.outer_x,
                        grab_dy: self.cursor_y - w.outer_y,
                    });
                    self.pressed_buttons |= bit;
                    self.pressed_root = Some(target);
                    return PointerPressResult {
                        target,
                        first_press,
                        chrome_hit,
                        close_requested: false,
                    };
                }
                ChromeHitPart::Content => {}
            }
        }
        self.pressed_buttons |= bit;
        if first_press {
            self.pressed_root = Some(target);
        }
        PointerPressResult {
            target,
            first_press,
            chrome_hit,
            close_requested: false,
        }
    }

    /// Routes a pointer button release, returning the captured target and clearing capture once
    /// the last button is released.
    pub fn pointer_release(&mut self, button: PointerButtonKind) -> HitRoot {
        let bit = button.bit();
        self.pressed_buttons &= !bit;
        if button == PointerButtonKind::Primary {
            self.active_drag = None;
        }
        let target = self
            .pressed_root
            .filter(|&r| self.root_exists(r))
            .unwrap_or_else(|| self.hit_test(self.cursor_x, self.cursor_y));
        if self.pressed_buttons == 0 {
            self.pressed_root = None;
            self.hovered_root = self.hit_test(self.cursor_x, self.cursor_y);
        }
        target
    }

    fn apply_active_drag(&mut self, drag: WindowDragState, lx: f32, ly: f32) {
        match drag {
            WindowDragState::Move {
                id,
                grab_dx,
                grab_dy,
            } => {
                let Some(idx) = self.index_of(id) else {
                    self.active_drag = None;
                    return;
                };
                let (ow, _) = self.windows[idx].outer_size();
                let (nx, ny) = clamp_drag_position(
                    lx - grab_dx,
                    ly - grab_dy,
                    ow,
                    self.windows[idx].decorations,
                    self.windows[idx].level == WindowLayerLevel::Normal,
                    self.work_area_top,
                    self.work_area_bottom,
                    self.screen_w,
                    self.screen_h,
                );
                self.windows[idx].outer_x = nx;
                self.windows[idx].outer_y = ny;
            }
            WindowDragState::Resize {
                id,
                dir,
                start_x,
                start_y,
                orig_outer_x,
                orig_outer_y,
                orig_content_w,
                orig_content_h,
            } => {
                let Some(idx) = self.index_of(id) else {
                    self.active_drag = None;
                    return;
                };
                let win = &self.windows[idx];
                let resized = compute_resize_drag(
                    dir,
                    lx - start_x,
                    ly - start_y,
                    orig_outer_x,
                    orig_outer_y,
                    orig_content_w,
                    orig_content_h,
                    win.min_w,
                    win.max_w,
                    win.min_h,
                    win.max_h,
                );
                let (ow, _) = (
                    resized.content_w + win.chrome_insets().left + win.chrome_insets().right,
                    resized.content_h + win.chrome_insets().top + win.chrome_insets().bottom,
                );
                let (nx, ny) = clamp_drag_position(
                    resized.outer_x,
                    resized.outer_y,
                    ow,
                    win.decorations,
                    win.level == WindowLayerLevel::Normal,
                    self.work_area_top,
                    self.work_area_bottom,
                    self.screen_w,
                    self.screen_h,
                );
                self.windows[idx].outer_x = nx;
                self.windows[idx].outer_y = ny;
                self.windows[idx].content_w = resized.content_w;
                self.windows[idx].content_h = resized.content_h;
            }
        }
    }
}
