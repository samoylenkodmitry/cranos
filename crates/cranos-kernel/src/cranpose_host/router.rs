//! Renderer-agnostic declarative window manager and pointer/keyboard router over `AppShell<R>`.

use alloc::vec::Vec;
use core::cell::Cell;
use std::rc::Rc;

use cranos_ui_host::geometry::{
    ChromeHitPart, clamp_drag_position, classify_chrome_hit, compute_resize_drag,
};
use cranpose::window_host::WindowHost;
use cranpose::{WindowFocus, WindowLevel, WindowResizeDirection};
use cranpose_app_shell::{AppShell, RootId, WheelScroll};
use cranpose_core::NodeId;
use cranpose_foundation::{PointerButton, PointerSource};
use cranpose_render_common::Renderer;
use cranpose_render_pixels::PixelRect;
use cranpose_ui::{KeyEventType, Modifiers, Point, PointerIcon, Size};

use super::keys::build_key_event;
use super::managed::{
    ActiveDrag, ManagedWindow, PressCallback, VisibleWindow, button_bit, from_resize_edge,
    level_rank, sync_surface_screen_origin, to_resize_edge,
};
use crate::input::KeyCode;

/// Renderer-agnostic declarative window manager and input router over `AppShell<R>`.
pub struct WindowRouter {
    pub(super) window_host: WindowHost,
    pub(super) windows: Vec<ManagedWindow>,
    pub(super) screen_w: f32,
    pub(super) screen_h: f32,
    pub(super) work_area_top: f32,
    pub(super) work_area_bottom: f32,
    pub(super) scale: f32,
    pub(super) cursor_x: f32,
    pub(super) cursor_y: f32,
    pub(super) hovered_root: RootId,
    pub(super) active_root: RootId,
    pub(super) pressed_root: Option<RootId>,
    pub(super) pressed_buttons: u8,
    pub(super) active_drag: Option<ActiveDrag>,
    drag_req: Rc<Cell<bool>>,
    resize_req: Rc<Cell<Option<WindowResizeDirection>>>,
    modifiers: Modifiers,
    pub(super) pointer_icon: PointerIcon,
    pub(super) removed_damage: Vec<PixelRect>,
    pub(super) z_dirty: bool,
    pub(super) surfaces_dirty: bool,
    pub(super) cascade_idx: u32,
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

    pub(super) fn window_index(&self, id: NodeId) -> Option<usize> {
        self.windows.iter().position(|w| w.id == id)
    }

    fn root_exists(&self, root: RootId) -> bool {
        match root {
            RootId::Primary => true,
            RootId::Window(id) => self.windows.iter().any(|w| w.id == id && w.visible),
        }
    }

    pub(super) fn detach_interaction<R: Renderer<Error: core::fmt::Debug>>(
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

    pub(super) fn insert_order_index(&self, level: WindowLevel) -> usize {
        let rank = level_rank(level);
        self.windows
            .iter()
            .position(|w| level_rank(w.level) > rank)
            .unwrap_or(self.windows.len())
    }

    pub(super) fn sort_by_level(&mut self) {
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
        clamp_drag_position(
            x,
            y,
            ow,
            win.decorations,
            win.level == WindowLevel::Normal,
            self.work_area_top,
            self.work_area_bottom,
            self.screen_w,
            self.screen_h,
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
                let resized = compute_resize_drag(
                    to_resize_edge(dir),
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
                let (ow, oh) = self.windows[idx].outer_size();
                let w = &self.windows[idx];
                match classify_chrome_hit(
                    (w.outer_x, w.outer_y, ow, oh),
                    w.decorations,
                    w.resizable,
                    (self.cursor_x, self.cursor_y),
                ) {
                    ChromeHitPart::CloseButton => {
                        let hw = &w.window;
                        self.window_host.in_scope(|| hw.notify_close_requested());
                        return true;
                    }
                    ChromeHitPart::Resize(edge) => {
                        self.active_drag = Some(ActiveDrag::Resize {
                            id,
                            dir: from_resize_edge(edge),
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
                    ChromeHitPart::TitleBar => {
                        self.active_drag = Some(ActiveDrag::Move {
                            id,
                            grab_dx: self.cursor_x - w.outer_x,
                            grab_dy: self.cursor_y - w.outer_y,
                        });
                        self.pressed_buttons |= bit;
                        self.pressed_root = Some(target);
                        return true;
                    }
                    ChromeHitPart::Content => {}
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
}
