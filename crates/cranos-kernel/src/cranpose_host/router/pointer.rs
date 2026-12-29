use std::rc::Rc;

use cranos_ui_host::geometry::{ChromeHitPart, classify_chrome_hit};
use cranpose_app_shell::{AppShell, RootId};
use cranpose_foundation::{PointerButton, PointerSource};
use cranpose_render_common::Renderer;

use super::super::managed::{ActiveDrag, button_bit, from_resize_edge};
use super::state::WindowRouter;

impl WindowRouter {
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
            self.pointer_button_pressed(shell, button, bit)
        } else {
            self.pointer_button_released(shell, button, bit)
        }
    }

    fn pointer_button_pressed<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        button: PointerButton,
        bit: u8,
    ) -> bool {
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
    }

    fn pointer_button_released<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        button: PointerButton,
        bit: u8,
    ) -> bool {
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
