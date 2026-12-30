use alloc::string::String;
use alloc::sync::Arc;

use cranos_runtime::focus_contract::{HostWindowId, ModalScope, RunId, V2WindowEntry, WindowKind};
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::refresh_cached_display_title_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::V2FocusNode;
use cranos_runtime::surface::Binding;
use cranos_runtime::window_protocol_v2::opening_size;
use cranpose_ui::ImageBitmap;

use crate::desktop::{TITLE_BAR_H, TOP_BAR_H, WinRect};

pub(in crate::live_window) const USUAL_SIZE: (u32, u32) = (960, 680);

#[derive(Clone)]
pub(in crate::live_window) struct V2HostWindow {
    pub(in crate::live_window) host_id: HostWindowId,
    pub(in crate::live_window) binding: Binding,
    pub(in crate::live_window) local_win_id: u32,
    pub(in crate::live_window) parent_host_id: Option<HostWindowId>,
    pub(in crate::live_window) launch_id: u32,
    pub(in crate::live_window) kind: WindowKind,
    pub(in crate::live_window) modal_scope: ModalScope,
    pub(in crate::live_window) has_frame: bool,
    pub(in crate::live_window) resizable: bool,
    pub(in crate::live_window) min_size: (u32, u32),
    pub(in crate::live_window) grab_input: bool,
    pub(in crate::live_window) app_label: String,
    pub(in crate::live_window) title: String,
    pub(in crate::live_window) app_id: String,
    pub(in crate::live_window) cached_display_title: String,
    pub(in crate::live_window) cached_display_title_arc: Arc<str>,
    pub(in crate::live_window) cached_title_src: String,
    pub(in crate::live_window) cached_app_id_src: String,
    pub(in crate::live_window) cached_local_win_id: u32,
    pub(in crate::live_window) rect: WinRect,
    pub(in crate::live_window) saved_rect: Option<WinRect>,
    pub(in crate::live_window) maximized: bool,
    pub(in crate::live_window) fullscreen: bool,
    pub(in crate::live_window) pre_fullscreen_rect: Option<WinRect>,
    pub(in crate::live_window) pre_fullscreen_maximized: bool,
    pub(in crate::live_window) minimized: bool,
    pub(in crate::live_window) bitmap: Option<ImageBitmap>,
    pub(in crate::live_window) bitmap_seq: u64,
    pub(in crate::live_window) scene_seq: u64,
    pub(in crate::live_window) frame_geom_w: u32,
    pub(in crate::live_window) frame_geom_h: u32,
    pub(in crate::live_window) last_sent_resize: (u32, u32),
    pub(in crate::live_window) told_place: Option<((i32, i32), (u32, u32))>,
    pub(in crate::live_window) window_state: Option<cranpose::WindowState>,
}

impl V2HostWindow {
    pub(in crate::live_window) fn is_overlay(&self) -> bool {
        matches!(self.kind, WindowKind::Popup | WindowKind::Tooltip)
    }

    pub(in crate::live_window) fn bar(&self) -> f32 {
        if self.has_frame || self.is_overlay() || self.fullscreen {
            0.0
        } else {
            TITLE_BAR_H + 1.0
        }
    }

    pub(in crate::live_window) fn screen_pos(&self) -> (f32, f32) {
        if self.fullscreen {
            (0.0, 0.0)
        } else {
            (self.rect.x, TOP_BAR_H + self.rect.y)
        }
    }

    pub(in crate::live_window) fn picture_pos(&self) -> (f32, f32) {
        let (x, y) = self.screen_pos();
        (x, y - TOP_BAR_H + self.bar())
    }

    pub(in crate::live_window) fn least(&self) -> (f32, f32) {
        if self.is_overlay() {
            return (16.0, 16.0);
        }
        let (w, h) = (self.min_size.0 as f32, self.min_size.1 as f32);
        (
            w.max(if self.has_frame { 64.0 } else { 160.0 }),
            h.max(64.0) + self.bar(),
        )
    }

    pub(in crate::live_window) fn grow_to_least(&mut self) -> bool {
        let (w, h) = self.least();
        let grows = !self.is_overlay()
            && !self.maximized
            && !self.fullscreen
            && (self.rect.w < w || self.rect.h < h);
        if grows {
            (self.rect.w, self.rect.h) = (self.rect.w.max(w), self.rect.h.max(h));
        }
        grows
    }

    pub(in crate::live_window) fn set_min_size(
        &mut self,
        (w, h): (u32, u32),
        work_w: f32,
        work_h: f32,
    ) {
        self.min_size = (w.min(work_w as u32), h.min((work_h - self.bar()) as u32));
    }

    pub(in crate::live_window) fn place(
        &mut self,
        owner: Option<WinRect>,
        picture: (u32, u32),
        work_w: f32,
        work_h: f32,
    ) {
        let is_main = matches!(self.kind, WindowKind::Normal)
            && self.parent_host_id.is_none()
            && self.resizable;
        let size = if is_main {
            opening_size(picture, self.min_size, USUAL_SIZE)
        } else {
            picture
        };
        self.fit(size, work_w, work_h);
        let r = &mut self.rect;
        if let (WindowKind::Dialog, Some(owner)) = (self.kind, owner) {
            r.x = libm::roundf(owner.x + (owner.w - r.w) * 0.5);
            r.y = libm::roundf(owner.y + (owner.h - r.h) * 0.3);
        }
        r.x = r.x.min(work_w - r.w).max(0.0);
        r.y = r.y.min(work_h - r.h).max(0.0);
    }

    pub(in crate::live_window) fn fit(&mut self, picture: (u32, u32), work_w: f32, work_h: f32) {
        let least = self.least();
        self.rect.w = (picture.0 as f32).max(least.0).min(work_w);
        self.rect.h = (picture.1 as f32 + self.bar()).max(least.1).min(work_h);
    }

    pub(in crate::live_window) fn body(&self) -> (u32, u32) {
        (
            (self.rect.w as u32).clamp(64, 3840),
            ((self.rect.h - self.bar()).max(64.0) as u32).clamp(64, 2160),
        )
    }

    pub(in crate::live_window) fn refresh_display_title(&mut self) {
        refresh_cached_display_title_into(
            &mut self.cached_display_title,
            &mut self.cached_title_src,
            &mut self.cached_app_id_src,
            &mut self.cached_local_win_id,
            &self.title,
            &self.app_id,
            self.local_win_id,
        );
        if self.cached_display_title_arc.as_ref() != self.cached_display_title.as_str() {
            self.cached_display_title_arc = Arc::from(self.cached_display_title.as_str());
        }
    }

    pub(in crate::live_window) fn is_hidden(&self, recovery: Option<Binding>) -> bool {
        self.minimized || recovery == Some(self.binding)
    }

    #[inline]
    pub(in crate::live_window) fn focus_node(&self, recovery: Option<Binding>) -> V2FocusNode {
        V2FocusNode {
            host_id: self.host_id,
            session_id: self.binding.surface,
            run_id: RunId(u64::from(self.launch_id)),
            parent_host_id: self.parent_host_id,
            kind: self.kind,
            modal_scope: self.modal_scope,
            hidden: self.is_hidden(recovery),
        }
    }

    pub(in crate::live_window) fn entry(&self, recovery: Option<Binding>) -> V2WindowEntry {
        V2WindowEntry {
            host_id: self.host_id,
            session_id: self.binding.surface,
            run_id: RunId(u64::from(self.launch_id)),
            parent_host_id: self.parent_host_id,
            kind: self.kind,
            modal_scope: self.modal_scope,
            app_label: self.app_label.clone(),
            title: self.title.clone(),
            hidden: self.is_hidden(recovery),
        }
    }
}
