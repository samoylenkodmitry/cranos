use alloc::vec::Vec;
use core::cell::Cell;
use std::rc::Rc;

use cranpose::WindowResizeDirection;
use cranpose::window_host::WindowHost;
use cranpose_app_shell::{AppShell, RootId};
use cranpose_core::NodeId;
use cranpose_render_common::Renderer;
use cranpose_render_pixels::PixelRect;
use cranpose_ui::{Modifiers, PointerIcon};

use super::super::managed::{ActiveDrag, ManagedWindow, PressCallback, VisibleWindow};

/// Renderer-agnostic declarative window manager and input router over `AppShell<R>`.
pub struct WindowRouter {
    pub(in super::super) window_host: WindowHost,
    pub(in super::super) windows: Vec<ManagedWindow>,
    pub(in super::super) screen_w: f32,
    pub(in super::super) screen_h: f32,
    pub(in super::super) work_area_top: f32,
    pub(in super::super) work_area_bottom: f32,
    pub(in super::super) scale: f32,
    pub(in super::super) cursor_x: f32,
    pub(in super::super) cursor_y: f32,
    pub(in super::super) hovered_root: RootId,
    pub(in super::super) active_root: RootId,
    pub(in super::super) pressed_root: Option<RootId>,
    pub(in super::super) pressed_buttons: u8,
    pub(in super::super) active_drag: Option<ActiveDrag>,
    pub(super) drag_req: Rc<Cell<bool>>,
    pub(super) resize_req: Rc<Cell<Option<WindowResizeDirection>>>,
    pub(super) modifiers: Modifiers,
    pub(in super::super) pointer_icon: PointerIcon,
    pub(in super::super) removed_damage: Vec<PixelRect>,
    pub(in super::super) z_dirty: bool,
    pub(in super::super) surfaces_dirty: bool,
    pub(in super::super) cascade_idx: u32,
    pub(super) on_press: Option<PressCallback>,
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

    pub(in super::super) fn window_index(&self, id: NodeId) -> Option<usize> {
        self.windows.iter().position(|w| w.id == id)
    }

    pub(super) fn root_exists(&self, root: RootId) -> bool {
        match root {
            RootId::Primary => true,
            RootId::Window(id) => self.windows.iter().any(|w| w.id == id && w.visible),
        }
    }
}
