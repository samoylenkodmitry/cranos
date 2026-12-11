//! Unified Cranpose host compositor for CranOS.
//!
//! Drives `cranpose_app_shell::AppShell` paired with `cranpose::window_host::WindowHost`
//! so `Modifier::window`, `Modifier::window_drag_area`, `Modifier::window_resize_area`,
//! mouse hover transitions across surfaces, modifier-aware mouse wheel routing, and
//! full keyboard press/release events share one code path across the CranOS desktop
//! shell and embedded `desktop-demo` sessions (CPU `PixelsRenderer` and `wgpu-custom`).

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use std::rc::Rc;

use cranpose::window_host::{HostWindow, WindowHost};
use cranpose::{WindowFocus, WindowLevel, WindowResizeDirection};
use cranpose_app_shell::{AppShell, RootId, WheelScroll, default_root_key};
use cranpose_core::NodeId;
pub use cranpose_foundation::PointerButton;
use cranpose_foundation::PointerSource;
use cranpose_render_common::Renderer;
use cranpose_render_pixels::{Picture, PixelRect, PixelsRenderer};
use cranpose_services::{SystemTheme, set_platform_system_theme};
pub use cranpose_ui::{Key, KeyEvent, KeyEventType, Modifiers};
use cranpose_ui::{Point, PointerIcon, Size};

use crate::fb;
use crate::input::KeyCode;

pub const WHEEL_PX_PER_NOTCH: f32 = 40.0;

const DECOR_TITLE_H: f32 = 26.0;
const DECOR_BORDER: f32 = 1.0;
const DECOR_RESIZE_EDGE: f32 = 6.0;
const DECOR_CLOSE_W: f32 = 24.0;
const MIN_SURFACE_DIM: f32 = 32.0;
const SHADOW_PAD_LEFT: i32 = 4;
const SHADOW_PAD_TOP: i32 = 2;
const SHADOW_PAD_RIGHT: i32 = 10;
const SHADOW_PAD_BOTTOM: i32 = 12;

/// Metadata supplied to the host press hook whenever a mouse button presses a surface.
pub struct RootPressInfo {
    pub root: RootId,
    pub title: Option<String>,
    pub level: Option<WindowLevel>,
    pub button: PointerButton,
    pub screen_y: f32,
}

/// Optional shell integration hooks layered atop generic `WindowHost` routing.
#[derive(Default)]
pub struct HostHooks {
    pub on_root_pressed: Option<Box<dyn FnMut(RootPressInfo)>>,
    pub on_drag_move: Option<Box<dyn FnMut(&str, f32, f32)>>,
    pub on_drag_end: Option<Box<dyn FnMut(&str, f32, f32)>>,
    pub clamp_move: Option<Box<dyn FnMut(&str, f32, f32, f32, f32) -> (f32, f32)>>,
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

struct ManagedWindow {
    id: NodeId,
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
        lx >= self.outer_x
            && ly >= self.outer_y
            && lx < self.outer_x + ow
            && ly < self.outer_y + oh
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
        let mut x0 = libm::floorf(self.outer_x * scale) as i32;
        let mut y0 = libm::floorf(self.outer_y * scale) as i32;
        let mut x1 = libm::ceilf((self.outer_x + ow) * scale) as i32;
        let mut y1 = libm::ceilf((self.outer_y + oh) * scale) as i32;
        if self.shadow {
            x0 -= SHADOW_PAD_LEFT;
            y0 -= SHADOW_PAD_TOP;
            x1 += SHADOW_PAD_RIGHT;
            y1 += SHADOW_PAD_BOTTOM;
        }
        clip_rect(x0, y0, x1, y1, screen_px_w, screen_px_h)
    }

    fn decor_resize_dir(&self, lx: f32, ly: f32) -> Option<WindowResizeDirection> {
        if !self.decorations || !self.resizable {
            return None;
        }
        let (ow, oh) = self.outer_size();
        let rx = lx - self.outer_x;
        let ry = ly - self.outer_y;
        let left = rx < DECOR_RESIZE_EDGE;
        let right = rx >= ow - DECOR_RESIZE_EDGE;
        let top = ry < DECOR_RESIZE_EDGE;
        let bottom = ry >= oh - DECOR_RESIZE_EDGE;
        match (top, bottom, left, right) {
            (true, _, true, _) => Some(WindowResizeDirection::NorthWest),
            (true, _, _, true) => Some(WindowResizeDirection::NorthEast),
            (_, true, true, _) => Some(WindowResizeDirection::SouthWest),
            (_, true, _, true) => Some(WindowResizeDirection::SouthEast),
            (true, _, _, _) => Some(WindowResizeDirection::North),
            (_, true, _, _) => Some(WindowResizeDirection::South),
            (_, _, true, _) => Some(WindowResizeDirection::West),
            (_, _, _, true) => Some(WindowResizeDirection::East),
            _ => None,
        }
    }

    fn clamp_content_size(&self, w: f32, h: f32) -> (f32, f32) {
        let min_w = self.min_w.max(MIN_SURFACE_DIM);
        let min_h = self.min_h.max(MIN_SURFACE_DIM);
        let max_w = self.max_w.max(min_w);
        let max_h = self.max_h.max(min_h);
        (w.clamp(min_w, max_w), h.clamp(min_h, max_h))
    }

    fn sync_bounds_from_host_window(&mut self, hw: &HostWindow) {
        self.min_w = hw.min_size().map_or(MIN_SURFACE_DIM, |s| s.width.max(MIN_SURFACE_DIM));
        self.min_h = hw.min_size().map_or(MIN_SURFACE_DIM, |s| s.height.max(MIN_SURFACE_DIM));
        self.max_w = hw.max_size().map_or(f32::INFINITY, |s| s.width);
        self.max_h = hw.max_size().map_or(f32::INFINITY, |s| s.height);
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
    let cx0 = x0.max(0).min(max_w as i32);
    let cy0 = y0.max(0).min(max_h as i32);
    let cx1 = x1.max(0).min(max_w as i32);
    let cy1 = y1.max(0).min(max_h as i32);
    if cx1 <= cx0 || cy1 <= cy0 {
        None
    } else {
        Some(PixelRect {
            x: cx0 as u32,
            y: cy0 as u32,
            width: (cx1 - cx0) as u32,
            height: (cy1 - cy0) as u32,
        })
    }
}

fn union_rect(acc: Option<PixelRect>, next: PixelRect) -> Option<PixelRect> {
    if next.width == 0 || next.height == 0 {
        return acc;
    }
    match acc {
        None => Some(next),
        Some(cur) => {
            let x0 = cur.x.min(next.x);
            let y0 = cur.y.min(next.y);
            let x1 = cur.x.saturating_add(cur.width).max(next.x.saturating_add(next.width));
            let y1 = cur.y.saturating_add(cur.height).max(next.y.saturating_add(next.height));
            Some(PixelRect {
                x: x0,
                y: y0,
                width: x1 - x0,
                height: y1 - y0,
            })
        }
    }
}

fn intersect_rect(a: PixelRect, b: PixelRect) -> Option<PixelRect> {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.x.saturating_add(a.width).min(b.x.saturating_add(b.width));
    let y1 = a.y.saturating_add(a.height).min(b.y.saturating_add(b.height));
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some(PixelRect {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        })
    }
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

/// Renderer-agnostic declarative window manager and input router over `AppShell<R>`.
pub struct WindowRouter {
    window_host: WindowHost,
    windows: Vec<ManagedWindow>,
    screen_w: f32,
    screen_h: f32,
    scale: f32,
    cursor_x: f32,
    cursor_y: f32,
    hovered_root: RootId,
    active_root: RootId,
    pressed_root: Option<RootId>,
    pressed_buttons: u8,
    active_drag: Option<ActiveDrag>,
    modifiers: Modifiers,
    pointer_icon: PointerIcon,
    removed_damage: Vec<PixelRect>,
    z_dirty: bool,
    cascade_idx: u32,
    hooks: HostHooks,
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
            scale,
            cursor_x: screen_w * 0.5,
            cursor_y: screen_h * 0.5,
            hovered_root: RootId::Primary,
            active_root: RootId::Primary,
            pressed_root: None,
            pressed_buttons: 0,
            active_drag: None,
            modifiers: Modifiers::default(),
            pointer_icon: PointerIcon::default(),
            removed_damage: Vec::new(),
            z_dirty: false,
            cascade_idx: 0,
            hooks: HostHooks::default(),
        }
    }

    pub fn set_hooks(&mut self, hooks: HostHooks) {
        self.hooks = hooks;
    }

    pub fn in_scope<T>(&self, f: impl FnOnce() -> T) -> T {
        self.window_host.in_scope(f)
    }

    pub fn modifiers(&self) -> Modifiers {
        self.modifiers
    }

    pub fn set_modifiers<R: Renderer<Error: core::fmt::Debug>>(&mut self, shell: &mut AppShell<R>, modifiers: Modifiers) {
        if self.modifiers == modifiers {
            return;
        }
        self.modifiers = modifiers;
        self.window_host.in_scope(|| shell.set_modifiers(modifiers));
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

    pub fn raise_window<R: Renderer<Error: core::fmt::Debug>>(&mut self, shell: &mut AppShell<R>, id: NodeId) -> bool {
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

    pub fn raise_window_by_title<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        title: &str,
    ) -> bool {
        let Some(id) = self.windows.iter().find(|w| w.title == title).map(|w| w.id) else {
            return false;
        };
        self.raise_window(shell, id)
    }

    fn leave_root<R: Renderer<Error: core::fmt::Debug>>(&mut self, shell: &mut AppShell<R>, root: RootId) -> bool {
        self.window_host.in_scope(|| match shell.surface(root) {
            Some(mut surface) => surface.set_cursor(-1.0, -1.0),
            None => false,
        })
    }

    fn deliver_cursor<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        root: RootId,
        lx: f32,
        ly: f32,
        force_local: bool,
    ) -> bool {
        let coords = match root {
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
        };
        let (tx, ty) = coords.unwrap_or((-1.0, -1.0));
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

    fn clamp_window_position(&mut self, idx: usize, x: f32, y: f32) -> (f32, f32) {
        let (ow, oh) = self.windows[idx].outer_size();
        if let Some(ref mut clamp_fn) = self.hooks.clamp_move {
            let title = self.windows[idx].title.clone();
            clamp_fn(&title, x, y, ow, oh)
        } else {
            (
                x.clamp(-ow + 64.0, (self.screen_w - 64.0).max(0.0)),
                y.clamp(0.0, (self.screen_h - DECOR_TITLE_H).max(0.0)),
            )
        }
    }

    fn apply_active_drag<R: Renderer<Error: core::fmt::Debug>>(&mut self, shell: &mut AppShell<R>, lx: f32, ly: f32) -> bool {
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
                let (nx, ny) = self.clamp_window_position(idx, lx - grab_dx, ly - grab_dy);
                let title = self.windows[idx].title.clone();
                let hw = self.windows[idx].window.clone();
                self.windows[idx].outer_x = nx;
                self.windows[idx].outer_y = ny;
                self.windows[idx].host_position = Some((nx, ny));
                self.window_host.in_scope(|| hw.notify_moved(nx, ny));
                if let Some(ref mut hook) = self.hooks.on_drag_move {
                    hook(&title, lx, ly);
                }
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
                let dx = lx - start_x;
                let dy = ly - start_y;
                let moves_west = matches!(
                    dir,
                    WindowResizeDirection::West
                        | WindowResizeDirection::NorthWest
                        | WindowResizeDirection::SouthWest
                );
                let moves_east = matches!(
                    dir,
                    WindowResizeDirection::East
                        | WindowResizeDirection::NorthEast
                        | WindowResizeDirection::SouthEast
                );
                let moves_north = matches!(
                    dir,
                    WindowResizeDirection::North
                        | WindowResizeDirection::NorthWest
                        | WindowResizeDirection::NorthEast
                );
                let moves_south = matches!(
                    dir,
                    WindowResizeDirection::South
                        | WindowResizeDirection::SouthWest
                        | WindowResizeDirection::SouthEast
                );
                let raw_w = if moves_east {
                    orig_content_w + dx
                } else if moves_west {
                    orig_content_w - dx
                } else {
                    orig_content_w
                };
                let raw_h = if moves_south {
                    orig_content_h + dy
                } else if moves_north {
                    orig_content_h - dy
                } else {
                    orig_content_h
                };
                let (ncw, nch) = self.windows[idx].clamp_content_size(raw_w, raw_h);
                let nx = if moves_west {
                    orig_outer_x + (orig_content_w - ncw)
                } else {
                    orig_outer_x
                };
                let ny = if moves_north {
                    orig_outer_y + (orig_content_h - nch)
                } else {
                    orig_outer_y
                };
                let (nx, ny) = self.clamp_window_position(idx, nx, ny);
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
                let hw = self.windows[idx].window.clone();
                self.window_host.in_scope(|| {
                    hw.set_frame_size(Size::new(now, noh));
                    if moved {
                        hw.notify_moved(nx, ny);
                    }
                    hw.notify_resized(ncw, nch);
                    if let Some(mut surface) = shell.surface(RootId::Window(id)) {
                        surface.set_viewport(ncw, nch);
                        surface.set_buffer_size(cw_px, ch_px);
                    }
                });
                true
            }
        }
    }

    pub fn pointer_move<R: Renderer<Error: core::fmt::Debug>>(&mut self, shell: &mut AppShell<R>, lx: f32, ly: f32) -> bool {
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
            let target = self.hit_test(self.cursor_x, self.cursor_y);
            if target != self.hovered_root {
                let _ = self.leave_root(shell, self.hovered_root);
                self.hovered_root = target;
            }
            let (title, level) = match target {
                RootId::Window(id) => {
                    self.raise_window(shell, id);
                    self.window_index(id)
                        .map(|i| (Some(self.windows[i].title.clone()), Some(self.windows[i].level)))
                        .unwrap_or((None, None))
                }
                _ => {
                    if self.active_root != RootId::Primary {
                        self.active_root = RootId::Primary;
                        self.window_host
                            .in_scope(|| shell.set_active_root(RootId::Primary));
                        self.z_dirty = true;
                    }
                    (None, None)
                }
            };
            if let Some(ref mut hook) = self.hooks.on_root_pressed {
                hook(RootPressInfo {
                    root: target,
                    title,
                    level,
                    button,
                    screen_y: self.cursor_y,
                });
            }
            if let RootId::Window(id) = target
                && button == PointerButton::Primary
                && let Some(idx) = self.window_index(id)
                && self.windows[idx].decorations
            {
                let (ow, _) = self.windows[idx].outer_size();
                let rx = self.cursor_x - self.windows[idx].outer_x;
                let ry = self.cursor_y - self.windows[idx].outer_y;
                if ry < DECOR_TITLE_H && rx >= ow - DECOR_CLOSE_W {
                    let hw = self.windows[idx].window.clone();
                    self.window_host.in_scope(|| hw.notify_close_requested());
                    return true;
                }
                if let Some(dir) = self.windows[idx].decor_resize_dir(self.cursor_x, self.cursor_y) {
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
            self.pressed_root = Some(target);
            let _ = self.deliver_cursor(shell, target, self.cursor_x, self.cursor_y, false);

            let drag_req = Rc::new(Cell::new(false));
            let resize_req = Rc::new(Cell::new(None::<WindowResizeDirection>));
            let allow_window_ops =
                matches!(target, RootId::Window(_)) && button == PointerButton::Primary;
            let host = self.window_host.clone();
            host.in_scope(|| {
                let mut dispatch = || {
                    if let Some(mut surface) = shell.surface(target) {
                        surface.set_pointer_source(PointerSource::Mouse);
                        let _ = surface.mouse_button_pressed(button);
                    }
                };
                if allow_window_ops {
                    let d = Rc::clone(&drag_req);
                    let r = Rc::clone(&resize_req);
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
                if let Some(dir) = resize_req.get()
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
                } else if drag_req.get() {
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
            if button == PointerButton::Primary
                && let Some(drag) = self.active_drag.take()
                && let ActiveDrag::Move { id, .. } = drag
                && let Some(idx) = self.window_index(id)
            {
                let title = self.windows[idx].title.clone();
                if let Some(ref mut hook) = self.hooks.on_drag_end {
                    hook(&title, self.cursor_x, self.cursor_y);
                }
            }
            let target = self
                .pressed_root
                .filter(|&r| self.root_exists(r))
                .unwrap_or_else(|| self.hit_test(self.cursor_x, self.cursor_y));
            if self.pressed_buttons == 0 {
                self.pressed_root = None;
            }
            self.window_host.in_scope(|| {
                if let Some(mut surface) = shell.surface(target) {
                    let _ = surface.mouse_button_released(button);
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

    pub fn pointer_wheel<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        dx: f32,
        dy: f32,
        uptime_ms: u64,
    ) -> bool {
        let target = self.hit_test(self.cursor_x, self.cursor_y);
        let Some((tx, ty)) = (match target {
            RootId::Primary => Some((self.cursor_x, self.cursor_y)),
            RootId::Window(id) => self
                .window_index(id)
                .and_then(|idx| self.windows[idx].content_local(self.cursor_x, self.cursor_y)),
        }) else {
            return false;
        };
        let mods = self.modifiers;
        let wheel = WheelScroll::new(Point::new(dx, dy), uptime_ms).with_modifiers(mods);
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
        event_type: KeyEventType,
    ) -> bool {
        let Some(ev) = build_key_event(key, self.modifiers, event_type) else {
            return false;
        };
        self.window_host.in_scope(|| shell.on_key_event(&ev))
    }

    /// Reconciles `WindowHost` declarations against `AppShell`'s secondary surfaces.
    /// Returns the removed window IDs and whether any surface was added or resized.
    pub fn sync_windows<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        mut make_renderer: impl FnMut() -> R,
    ) -> (Vec<NodeId>, bool) {
        let requests = self.window_host.windows();
        let mut removed_ids = Vec::new();
        let mut layout_changed = false;

        let mut i = 0;
        while i < self.windows.len() {
            let id = self.windows[i].id;
            if requests.iter().any(|req| req.id() == id) {
                i += 1;
                continue;
            }
            let gone = self.windows.remove(i);
            gone.window.set_presented(false);
            if let Some(prev) = gone.prev_damage {
                self.removed_damage.push(prev);
            }
            self.window_host.in_scope(|| {
                let _ = shell.remove_window_surface(id);
            });
            if self.hovered_root == RootId::Window(id) {
                self.hovered_root = RootId::Primary;
            }
            if self.pressed_root == Some(RootId::Window(id)) {
                self.pressed_root = None;
            }
            if matches!(
                self.active_drag,
                Some(ActiveDrag::Move { id: did, .. } | ActiveDrag::Resize { id: did, .. })
                    if did == id
            ) {
                self.active_drag = None;
            }
            if self.active_root == RootId::Window(id) {
                self.active_root = self
                    .windows
                    .iter()
                    .rev()
                    .find(|w| w.visible && w.focus != WindowFocus::Never)
                    .map_or(RootId::Primary, |w| RootId::Window(w.id));
                let next_active = self.active_root;
                self.window_host
                    .in_scope(|| shell.set_active_root(next_active));
            }
            removed_ids.push(id);
            layout_changed = true;
            self.z_dirty = true;
        }

        let mut level_changed = false;
        for req in requests {
            let id = req.id();
            if let Some(idx) = self.window_index(id) {
                if req.revision() == self.windows[idx].revision {
                    continue;
                }
                let prev_decor = self.windows[idx].decorations;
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
                win.window = req.clone();
                win.revision = req.revision();
                win.title = String::from(req.title());
                win.decorations = req.decorations();
                win.transparent = req.transparent();
                win.shadow = req.shadow();
                win.resizable = req.resizable();
                win.visible = req.visible();
                win.level = req.level();
                win.focus = req.focus();
                win.sync_bounds_from_host_window(&req);

                if !is_dragging
                    && req_pos != win.last_req_pos
                    && !approx_pt(req_pos, win.host_position)
                    && let Some(p) = req_pos
                {
                    win.outer_x = p.x;
                    win.outer_y = p.y;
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

                if resized {
                    let (cw, ch) = (win.content_w, win.content_h);
                    let (now, noh) = win.outer_size();
                    let (cw_px, ch_px) = win.content_pixel_size(self.scale);
                    let hw = win.window.clone();
                    self.window_host.in_scope(|| {
                        hw.set_layout_size(Size::new(cw, ch));
                        hw.set_frame_size(Size::new(now, noh));
                        if let Some(mut surface) = shell.surface(RootId::Window(id)) {
                            surface.set_viewport(cw, ch);
                            surface.set_buffer_size(cw_px, ch_px);
                        }
                    });
                    layout_changed = true;
                }
                if prev_level != self.windows[idx].level {
                    level_changed = true;
                }
                if prev_vis && !self.windows[idx].visible {
                    if let Some(prev) = self.windows[idx].prev_damage.take() {
                        self.removed_damage.push(prev);
                    }
                    self.windows[idx].window.set_presented(false);
                    self.windows[idx].presented = false;
                }
                if prev_decor != self.windows[idx].decorations {
                    self.z_dirty = true;
                }
                continue;
            }

            let req_size = req.requested_size();
            let req_pos = req.requested_position();
            let (ox, oy) = match req_pos {
                Some(p) => (p.x, p.y),
                None => {
                    let step = (self.cascade_idx % 8) as f32;
                    self.cascade_idx = self.cascade_idx.wrapping_add(1);
                    (80.0 + step * 32.0, 56.0 + step * 28.0)
                }
            };
            let mut managed = ManagedWindow {
                id,
                window: req.clone(),
                revision: req.revision(),
                title: String::from(req.title()),
                decorations: req.decorations(),
                transparent: req.transparent(),
                shadow: req.shadow(),
                resizable: req.resizable(),
                visible: req.visible(),
                level: req.level(),
                focus: req.focus(),
                min_w: MIN_SURFACE_DIM,
                min_h: MIN_SURFACE_DIM,
                max_w: f32::INFINITY,
                max_h: f32::INFINITY,
                outer_x: ox,
                outer_y: oy,
                content_w: req_size.width.max(MIN_SURFACE_DIM),
                content_h: req_size.height.max(MIN_SURFACE_DIM),
                last_req_pos: req_pos,
                last_req_size: req_size,
                host_position: None,
                host_size: None,
                prev_damage: None,
                presented: false,
            };
            managed.sync_bounds_from_host_window(&req);
            let (cw, ch) = managed.clamp_content_size(managed.content_w, managed.content_h);
            managed.content_w = cw;
            managed.content_h = ch;
            let (now, noh) = managed.outer_size();
            let (cw_px, ch_px) = managed.content_pixel_size(self.scale);
            let focus = managed.focus;
            let visible = managed.visible;
            let level = managed.level;
            let renderer = make_renderer();
            self.window_host.in_scope(|| {
                req.set_layout_size(Size::new(cw, ch));
                req.set_frame_size(Size::new(now, noh));
                shell.add_window_surface(id, renderer, (cw_px, ch_px), (cw, ch));
                if let Some(mut surface) = shell.surface(RootId::Window(id)) {
                    surface.set_pointer_source(PointerSource::Mouse);
                }
            });
            let pos = self.insert_order_index(level);
            self.windows.insert(pos, managed);
            if visible && focus != WindowFocus::Never {
                self.active_root = RootId::Window(id);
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
        (removed_ids, layout_changed)
    }

    pub fn debug_summary(&self) -> String {
        let mut out = format!(
            "active={:?} hovered={:?} icon={:?} count={} [",
            self.active_root,
            self.hovered_root,
            self.pointer_icon,
            self.windows.len()
        );
        for (i, w) in self.windows.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!(
                "{:?}@({:.0},{:.0},{:.0}x{:.0},d={},v={})",
                w.title, w.outer_x, w.outer_y, w.content_w, w.content_h, w.decorations as u8, w.visible as u8
            ));
        }
        out.push(']');
        out
    }
}

struct CachedSurface {
    picture: Picture,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl CachedSurface {
    fn new(width: u32, height: u32) -> Self {
        Self {
            picture: Picture::default(),
            width,
            height,
            rgba: vec![0u8; width as usize * height as usize * 4],
        }
    }

    fn ensure_size(&mut self, width: u32, height: u32) -> bool {
        if self.width == width && self.height == height {
            return false;
        }
        self.picture = Picture::default();
        self.width = width;
        self.height = height;
        self.rgba.resize(width as usize * height as usize * 4, 0);
        self.rgba.fill(0);
        true
    }

    fn update_from_renderer(
        &mut self,
        renderer: &mut PixelsRenderer,
        scale: f32,
        areas: &mut Vec<PixelRect>,
        patch: &mut Vec<u8>,
    ) -> Option<PixelRect> {
        areas.clear();
        renderer.update_picture(&mut self.picture, self.width, self.height, scale, areas);
        let mut changed = None;
        let stride = self.width as usize * 4;
        for &area in areas.iter() {
            if area.width == 0 || area.height == 0 {
                continue;
            }
            changed = union_rect(changed, area);
            if area.x == 0 && area.width == self.width {
                let start = area.y as usize * stride;
                let end = start + area.height as usize * stride;
                if end <= self.rgba.len() {
                    renderer.draw_picture_area(&self.picture, area, &mut self.rgba[start..end]);
                }
                continue;
            }
            let row_bytes = area.width as usize * 4;
            let need = row_bytes * area.height as usize;
            if patch.len() < need {
                patch.resize(need, 0);
            }
            renderer.draw_picture_area(&self.picture, area, &mut patch[..need]);
            for row in 0..area.height as usize {
                let dst_off = (area.y as usize + row) * stride + area.x as usize * 4;
                let src_off = row * row_bytes;
                if dst_off + row_bytes <= self.rgba.len() {
                    self.rgba[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&patch[src_off..src_off + row_bytes]);
                }
            }
        }
        changed
    }
}

/// CPU `PixelsRenderer` host that renders primary and `Modifier::window` surfaces
/// and composites union damage flicker-free into `fb::Framebuffer::shadow`.
pub struct CranposeHost {
    shell: AppShell<PixelsRenderer>,
    router: WindowRouter,
    fonts: &'static [&'static [u8]],
    width_px: u32,
    height_px: u32,
    primary: CachedSurface,
    window_surfaces: Vec<(NodeId, CachedSurface)>,
    areas_scratch: Vec<PixelRect>,
    patch_scratch: Vec<u8>,
    needs_initial_paint: bool,
}

impl CranposeHost {
    #[inline(never)]
    pub fn new(
        width_px: u32,
        height_px: u32,
        scale: f32,
        theme: SystemTheme,
        fonts: &'static [&'static [u8]],
        content: impl FnMut() + 'static,
    ) -> Self {
        set_platform_system_theme(theme);
        let window_host = WindowHost::new();
        let logical_w = width_px as f32 / scale;
        let logical_h = height_px as f32 / scale;
        let mut shell = window_host.in_scope(|| {
            AppShell::new_with_size_and_density(
                PixelsRenderer::with_fonts(fonts),
                default_root_key(),
                content,
                (width_px, height_px),
                (logical_w, logical_h),
                scale,
            )
        });
        shell.primary().set_pointer_source(PointerSource::Mouse);
        shell.primary().set_cursor(logical_w * 0.5, logical_h * 0.5);
        let mut router = WindowRouter::new(window_host, width_px, height_px, scale);
        let mut window_surfaces = Vec::new();
        let (_, changed) = router.sync_windows(&mut shell, || PixelsRenderer::with_fonts(fonts));
        for w in &router.windows {
            let (cw, ch) = w.content_pixel_size(scale);
            window_surfaces.push((w.id, CachedSurface::new(cw, ch)));
        }
        if changed {
            router.in_scope(|| {
                let _ = shell.update_without_frame();
            });
        }
        Self {
            shell,
            router,
            fonts,
            width_px,
            height_px,
            primary: CachedSurface::new(width_px, height_px),
            window_surfaces,
            areas_scratch: Vec::new(),
            patch_scratch: Vec::new(),
            needs_initial_paint: true,
        }
    }

    pub fn set_hooks(&mut self, hooks: HostHooks) {
        self.router.set_hooks(hooks);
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

    pub fn key_event(&mut self, key: KeyCode, event_type: KeyEventType) -> bool {
        self.router.key_event(&mut self.shell, key, event_type)
    }

    pub fn raise_window_by_title(&mut self, title: &str) -> bool {
        self.router.raise_window_by_title(&mut self.shell, title)
    }

    pub fn window_count(&self) -> usize {
        self.router.windows.len()
    }

    pub fn debug_summary(&self) -> String {
        self.router.debug_summary()
    }

    fn sync_window_surfaces(&mut self) -> bool {
        let fonts = self.fonts;
        let (removed, changed) = self
            .router
            .sync_windows(&mut self.shell, || PixelsRenderer::with_fonts(fonts));
        if !removed.is_empty() {
            self.window_surfaces.retain(|(id, _)| !removed.contains(id));
        }
        let scale = self.router.scale;
        for w in &self.router.windows {
            let (cw, ch) = w.content_pixel_size(scale);
            if let Some((_, cached)) = self.window_surfaces.iter_mut().find(|(id, _)| *id == w.id) {
                cached.ensure_size(cw, ch);
            } else {
                self.window_surfaces.push((w.id, CachedSurface::new(cw, ch)));
            }
        }
        changed
    }

    pub fn tick_and_present(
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
            // Handle windows declared during the secondary pass of a newly opened window.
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
        let patch = &mut self.patch_scratch;
        if let Some(p_dirty) = self
            .shell
            .primary()
            .with_renderer(|r| primary.update_from_renderer(r, scale, areas, patch))
        {
            damage = union_rect(damage, p_dirty);
        }

        let z_dirty = core::mem::take(&mut self.router.z_dirty);
        for win in &mut self.router.windows {
            if !win.visible {
                continue;
            }
            let cur_dmg = win.damage_rect(scale, sw, sh);
            if win.prev_damage != cur_dmg || z_dirty {
                if let Some(prev) = win.prev_damage {
                    damage = union_rect(damage, prev);
                }
                if let Some(cur) = cur_dmg {
                    damage = union_rect(damage, cur);
                }
                win.prev_damage = cur_dmg;
            }
            let (cw_px, ch_px) = win.content_pixel_size(scale);
            let Some((_, cached)) = self.window_surfaces.iter_mut().find(|(id, _)| *id == win.id)
            else {
                continue;
            };
            let resized = cached.ensure_size(cw_px, ch_px);
            let w_dirty = self.shell.surface(RootId::Window(win.id)).and_then(|mut s| {
                s.with_renderer(|r| cached.update_from_renderer(r, scale, areas, patch))
            });
            let (cx, cy) = win.content_origin();
            let cx_px = libm::roundf(cx * scale) as i32;
            let cy_px = libm::roundf(cy * scale) as i32;
            if resized {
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

        let Some(d) = damage else {
            return false;
        };

        hw_fb.hide_cursor();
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

        let active_root = self.router.active_root;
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
            if win.shadow {
                fill_clipped(hw_fb, ox, oy + 4, ow + 6, oh + 6, d, 0, 0, 0, 44);
                fill_clipped(hw_fb, ox + 4, oy + 8, ow, oh, d, 0, 0, 0, 88);
            }
            if win.decorations {
                let focused = active_root == RootId::Window(win.id);
                let th = libm::roundf(DECOR_TITLE_H * scale) as i32;
                let (tr, tg, tb) = if focused { (26, 38, 62) } else { (16, 24, 40) };
                let (br, bg, bb) = if focused { (56, 189, 248) } else { (48, 62, 88) };
                fill_clipped(hw_fb, ox, oy, ow, oh, d, br, bg, bb, 255);
                fill_clipped(hw_fb, ox + 1, oy + 1, ow - 2, th - 1, d, tr, tg, tb, 255);
                let close_w = libm::roundf(DECOR_CLOSE_W * scale) as i32;
                let close_x = ox + ow - close_w - 1;
                fill_clipped(hw_fb, close_x, oy + 3, close_w - 3, th - 6, d, 225, 29, 72, 235);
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
            let Some((_, cached)) = self.window_surfaces.iter().find(|(id, _)| *id == win.id)
            else {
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
            if let Some(vis) = intersect_rect(crect, d) {
                hw_fb.composite_rgba_rect(
                    vis.x as i32,
                    vis.y as i32,
                    vis.width,
                    vis.height,
                    (vis.x as i32 - cx_px) as u32,
                    (vis.y as i32 - cy_px) as u32,
                    cached.width,
                    &cached.rgba,
                    win.transparent,
                );
            }
        }

        hw_fb.flush_shadow_rect(d.x, d.y, d.width, d.height);
        if show_cursor || fb::is_live_cursor_active() {
            let (cx, cy) = fb::live_cursor_pos();
            hw_fb.draw_cursor(cx, cy);
        }
        true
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

/// Translates a CranOS kernel `KeyCode` + held `Modifiers` into a Cranpose `KeyEvent`.
pub fn build_key_event(
    key: KeyCode,
    mods: Modifiers,
    event_type: KeyEventType,
) -> Option<KeyEvent> {
    let suppress_text = event_type == KeyEventType::KeyUp || mods.ctrl || mods.alt || mods.meta;
    let (ckey, text) = match key {
        KeyCode::Char(c) => {
            let text = if suppress_text {
                String::new()
            } else {
                let mut s = String::new();
                s.push(c);
                s
            };
            let k = match c.to_ascii_uppercase() {
                ' ' => Key::Spacebar,
                'A' => Key::A,
                'B' => Key::B,
                'C' => Key::C,
                'D' => Key::D,
                'E' => Key::E,
                'F' => Key::F,
                'G' => Key::G,
                'H' => Key::H,
                'I' => Key::I,
                'J' => Key::J,
                'K' => Key::K,
                'L' => Key::L,
                'M' => Key::M,
                'N' => Key::N,
                'O' => Key::O,
                'P' => Key::P,
                'Q' => Key::Q,
                'R' => Key::R,
                'S' => Key::S,
                'T' => Key::T,
                'U' => Key::U,
                'V' => Key::V,
                'W' => Key::W,
                'X' => Key::X,
                'Y' => Key::Y,
                'Z' => Key::Z,
                '0' => Key::Zero,
                '1' => Key::One,
                '2' => Key::Two,
                '3' => Key::Three,
                '4' => Key::Four,
                '5' => Key::Five,
                '6' => Key::Six,
                '7' => Key::Seven,
                '8' => Key::Eight,
                '9' => Key::Nine,
                _ => Key::Unknown,
            };
            (k, text)
        }
        KeyCode::Enter => (Key::Enter, String::new()),
        KeyCode::Backspace => (Key::Backspace, String::new()),
        KeyCode::Delete => (Key::Delete, String::new()),
        KeyCode::Tab => (Key::Tab, String::new()),
        KeyCode::Escape => (Key::Escape, String::new()),
        KeyCode::Left => (Key::DirectionLeft, String::new()),
        KeyCode::Right => (Key::DirectionRight, String::new()),
        KeyCode::Up => (Key::DirectionUp, String::new()),
        KeyCode::Down => (Key::DirectionDown, String::new()),
        KeyCode::Home => (Key::MoveHome, String::new()),
        KeyCode::End => (Key::MoveEnd, String::new()),
        KeyCode::PageUp => (Key::PageUp, String::new()),
        KeyCode::PageDown => (Key::PageDown, String::new()),
        _ => return None,
    };
    Some(KeyEvent::new(ckey, text, mods, event_type))
}
