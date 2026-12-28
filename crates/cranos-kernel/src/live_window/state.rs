use super::*;
use crate::desktop::{TITLE_BAR_H, TOP_BAR_H, WinRect};
use crate::sync::SpinMutex;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, Ordering};
use cranos_runtime::focus_contract::{
    GrabDismissGate, HostWindowId, ModalScope, RunId, V2WindowEntry, WindowKind,
};
use cranos_runtime::guest_keyboard::GuestKeyboard;
use cranos_runtime::intent::KeptOpen;
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::refresh_cached_display_title_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{V2FocusNode, assign_str_reuse};
use cranos_runtime::render::{Backend, Stats};
use cranos_runtime::surface::{Binding, Channel};
use cranos_runtime::win_platform::FixedGuestFit;
use cranos_runtime::window_protocol_v2::{
    FrameV2, LogicalRect, MetaResultV2, Placeholder, WindowSurfaceTableV2, opening_size,
};
use cranpose::prelude::*;
use cranpose_ui::ImageBitmap;

pub(super) struct Windows {
    pub(super) items: Vec<Window>,
    pub(super) hidden: Vec<Window>,
    pub(super) menu: bool,
    pub(super) shown: Option<Binding>,
    pub(super) closed: Option<String>,
    pub(super) last_tick: u64,
}

pub(super) static HIDDEN: [AtomicU64; crate::tools::APP_SLOTS] =
    [const { AtomicU64::new(0) }; crate::tools::APP_SLOTS];

/// No person has seen this guest yet.
pub fn is_hidden(surface: u64) -> bool {
    surface != 0
        && HIDDEN
            .iter()
            .any(|hidden| hidden.load(Ordering::Acquire) == surface)
}

pub fn is_hidden_instance(instance: u64) -> bool {
    windows()
        .hidden
        .iter()
        .any(|w| w.channel.id.instance == instance)
}

pub(super) static WINDOWS: SpinMutex<Windows> = SpinMutex::new(Windows {
    items: Vec::new(),
    hidden: Vec::new(),
    menu: false,
    shown: None,
    closed: None,
    last_tick: 0,
});

pub(super) struct Window {
    pub(super) saved: bool,
    pub(super) app: Option<usize>,
    pub(super) channel: Channel,
    pub(super) front: Option<ImageBitmap>,
    pub(super) raw_rgba: Option<Vec<u8>>,
    pub(super) front_seq: u64,
    pub(super) size: (u32, u32),
    pub(super) viewport: (u32, u32),
    pub(super) viewport_ns: u64,
    pub(super) opening: bool,
    pub(super) leaves: bool,
    pub(super) origin: Option<(u32, u32)>,
    pub(super) focused: bool,
    pub(super) keys: GuestKeyboard,
    pub(super) idle_until: u64,
    pub(super) active_until: u64,
    pub(super) seq: u64,
    pub(super) drawn: u64,
    pub(super) presented: u64,
    pub(super) input_ns: Option<u64>,
    pub(super) latency_us: u64,
    pub(super) input_frames: u64,
    pub(super) max_tick_us: u64,
    pub(super) gpu_imports: u64,
    pub(super) cpu_imports: u64,
    pub(super) venus_imports: u64,
    pub(super) fast_blits: u64,
    pub(super) import_us: u64,
    pub(super) render: Option<(Backend, Stats)>,
    pub(super) inbox_supported: bool,
    pub(super) live_grants_supported: bool,
    pub(super) active_windows: u32,
    pub(super) front_launch: u32,
    pub(super) pending_move_drag: bool,
    pub(super) meta_dirty: bool,
    pub(super) shared_title: Option<String>,
    pub(super) profile_id: Option<String>,
    pub(super) profile_program: Option<String>,
    pub(super) fixed_mode: bool,
    pub(super) hides_screen: bool,
    pub(super) fixed_fit: FixedGuestFit,
    pub(super) pressed_buttons: u8,
    pub(super) open_inbox: VecDeque<OpenInboxItem>,
    pub(super) kept_open: Option<KeptOpen>,
    pub(super) links_supported: bool,
    pub(super) notices_supported: bool,
    pub(super) person_input: Option<PersonInput>,
    pub(super) v2: WindowSurfaceTableV2,
    pub(super) shown_launches: Vec<u32>,
    pub(super) pending_v2_move: Option<HostWindowId>,
    pub(super) pending_v2_state: Vec<MetaResultV2>,
    pub(super) v2_keys: GuestKeyboard,
    pub(super) alive_ns: u64,
    pub(super) adds_windows: bool,
    pub(super) asks: Asks,
    pub(super) restores: bool,
    pub(super) pings: bool,
    pub(super) answered: bool,
    pub(super) bare: bool,
    pub(super) woke_ns: Option<u64>,
    pub(super) ending: bool,
    pub(super) bridge_closes: bool,
    pub(super) ignores_end: bool,
    pub(super) pictures: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Asks {
    Nothing,
    EachWindow,
    AllAtOnce { windows: u32 },
}

#[derive(Clone)]
pub(super) struct V2HostWindow {
    pub(super) host_id: HostWindowId,
    pub(super) binding: Binding,
    pub(super) local_win_id: u32,
    pub(super) parent_host_id: Option<HostWindowId>,
    pub(super) launch_id: u32,
    pub(super) kind: WindowKind,
    pub(super) modal_scope: ModalScope,
    pub(super) has_frame: bool,
    pub(super) resizable: bool,
    pub(super) min_size: (u32, u32),
    pub(super) grab_input: bool,
    pub(super) app_label: String,
    pub(super) title: String,
    pub(super) app_id: String,
    pub(super) cached_display_title: String,
    pub(super) cached_display_title_arc: Arc<str>,
    pub(super) cached_title_src: String,
    pub(super) cached_app_id_src: String,
    pub(super) cached_local_win_id: u32,
    pub(super) rect: WinRect,
    pub(super) saved_rect: Option<WinRect>,
    pub(super) maximized: bool,
    pub(super) fullscreen: bool,
    pub(super) pre_fullscreen_rect: Option<WinRect>,
    pub(super) pre_fullscreen_maximized: bool,
    pub(super) minimized: bool,
    pub(super) bitmap: Option<ImageBitmap>,
    pub(super) bitmap_seq: u64,
    pub(super) scene_seq: u64,
    pub(super) frame_geom_w: u32,
    pub(super) frame_geom_h: u32,
    pub(super) last_sent_resize: (u32, u32),
    pub(super) told_place: Option<((i32, i32), (u32, u32))>,
    pub(super) window_state: Option<cranpose::WindowState>,
}

impl V2HostWindow {
    pub(super) fn is_overlay(&self) -> bool {
        matches!(self.kind, WindowKind::Popup | WindowKind::Tooltip)
    }

    pub(super) fn bar(&self) -> f32 {
        if self.has_frame || self.is_overlay() || self.fullscreen {
            0.0
        } else {
            TITLE_BAR_H + 1.0
        }
    }

    pub(super) fn screen_pos(&self) -> (f32, f32) {
        if self.fullscreen {
            (0.0, 0.0)
        } else {
            (self.rect.x, TOP_BAR_H + self.rect.y)
        }
    }

    pub(super) fn picture_pos(&self) -> (f32, f32) {
        let (x, y) = self.screen_pos();
        (x, y - TOP_BAR_H + self.bar())
    }

    pub(super) fn least(&self) -> (f32, f32) {
        if self.is_overlay() {
            return (16.0, 16.0);
        }
        let (w, h) = (self.min_size.0 as f32, self.min_size.1 as f32);
        (
            w.max(if self.has_frame { 64.0 } else { 160.0 }),
            h.max(64.0) + self.bar(),
        )
    }

    pub(super) fn grow_to_least(&mut self) -> bool {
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

    pub(super) fn set_min_size(&mut self, (w, h): (u32, u32), work_w: f32, work_h: f32) {
        self.min_size = (w.min(work_w as u32), h.min((work_h - self.bar()) as u32));
    }

    pub(super) fn place(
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

    pub(super) fn fit(&mut self, picture: (u32, u32), work_w: f32, work_h: f32) {
        let least = self.least();
        self.rect.w = (picture.0 as f32).max(least.0).min(work_w);
        self.rect.h = (picture.1 as f32 + self.bar()).max(least.1).min(work_h);
    }

    pub(super) fn body(&self) -> (u32, u32) {
        (
            (self.rect.w as u32).clamp(64, 3840),
            ((self.rect.h - self.bar()).max(64.0) as u32).clamp(64, 2160),
        )
    }
    pub(super) fn refresh_display_title(&mut self) {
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
}

pub(super) const USUAL_SIZE: (u32, u32) = (960, 680);

pub(super) struct V2HostWindowsState {
    pub(super) windows: Vec<V2HostWindow>,
    pub(super) away: Vec<V2HostWindow>,
    pub(super) focused: Option<HostWindowId>,
    pub(super) saved_recovery_focus: Option<HostWindowId>,
    pub(super) pending_raise: Option<HostWindowId>,
    pub(super) layout_rev: u64,
    pub(super) synced_layout_rev: u64,
}

pub(super) static V2_HOST_WINDOWS: SpinMutex<V2HostWindowsState> =
    SpinMutex::new(V2HostWindowsState {
        windows: Vec::new(),
        away: Vec::new(),
        focused: None,
        saved_recovery_focus: None,
        pending_raise: None,
        layout_rev: 1,
        synced_layout_rev: 1,
    });

pub fn has_v2_windows(binding: Binding) -> bool {
    V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .any(|w| w.binding == binding)
}

/// Returns the non-zero `launch_id`s of currently mapped v2 windows belonging strictly to `binding`.
pub fn v2_launch_ids_for_binding(binding: Binding) -> Vec<u32> {
    let st = V2_HOST_WINDOWS.lock();
    let mut ids = Vec::new();
    for w in &st.windows {
        if w.binding == binding && w.launch_id != 0 && !ids.contains(&w.launch_id) {
            ids.push(w.launch_id);
        }
    }
    ids
}

impl V2HostWindow {
    pub(super) fn is_hidden(&self, recovery: Option<Binding>) -> bool {
        self.minimized || recovery == Some(self.binding)
    }

    #[inline]
    pub(super) fn focus_node(&self, recovery: Option<Binding>) -> V2FocusNode {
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

    pub(super) fn entry(&self, recovery: Option<Binding>) -> V2WindowEntry {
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

pub(super) fn with_v2_focus_nodes<R>(
    windows: &[V2HostWindow],
    recovery: Option<Binding>,
    f: impl FnOnce(&[V2FocusNode]) -> R,
) -> R {
    const INLINE_MAX: usize = 32;
    if windows.len() <= INLINE_MAX {
        let mut stack = [V2FocusNode::EMPTY; INLINE_MAX];
        for (dst, src) in stack.iter_mut().zip(windows.iter()) {
            *dst = src.focus_node(recovery);
        }
        f(&stack[..windows.len()])
    } else {
        let mut heap = Vec::with_capacity(windows.len());
        heap.extend(windows.iter().map(|w| w.focus_node(recovery)));
        f(&heap)
    }
}

pub(super) fn fill_v2_focus_nodes_into(
    windows: &[V2HostWindow],
    recovery: Option<Binding>,
    out: &mut Vec<V2FocusNode>,
) {
    out.clear();
    out.extend(windows.iter().map(|w| w.focus_node(recovery)));
}

pub(super) fn fill_v2_window_entries_into(windows: &[V2HostWindow], out: &mut Vec<V2WindowEntry>) {
    for (i, w) in windows.iter().enumerate() {
        if let Some(slot) = out.get_mut(i) {
            slot.host_id = w.host_id;
            slot.session_id = w.binding.surface;
            slot.run_id = RunId(u64::from(w.launch_id));
            slot.parent_host_id = w.parent_host_id;
            slot.kind = w.kind;
            slot.modal_scope = w.modal_scope;
            assign_str_reuse(&mut slot.app_label, &w.app_label);
            assign_str_reuse(&mut slot.title, &w.title);
            slot.hidden = w.is_hidden(None);
        } else {
            out.push(w.entry(None));
        }
    }
    out.truncate(windows.len());
}

pub(super) static GRAB_DISMISS_GATE: SpinMutex<GrabDismissGate> =
    SpinMutex::new(GrabDismissGate::new());
pub(super) static GRAB_DISMISS_GATE_VR_TARGETED: SpinMutex<GrabDismissGate> =
    SpinMutex::new(GrabDismissGate::new());

/// Bit flags carried by `HC_SURFACE_META` (`0xC4A0_0021`).
/// Bit 0 comes from an older image, for a program with a title bar of its own. The desktop draws the
/// same title bar for each program, so it does not ask.
pub const SURFACE_META_START_MOVE: u64 = 1 << 1;
/// The guest knows the event `KEYBOARD`. It sends this at its start and after its saved memory returns.
pub const SURFACE_META_LAYOUTS: u64 = 1 << 2;
/// The guest knows the event `CLOSE`. The number of its windows is exact, also zero.
pub const SURFACE_META_ASKS: u64 = 1 << 3;
/// The display server shows each window once after the start from saved memory.
pub const SURFACE_META_RESTORES: u64 = 1 << 4;
/// The display program can ask its programs if they still answer. See [`cranos_runtime::silence`].
pub const SURFACE_META_PINGS: u64 = 1 << 5;
/// Each program has answered the last question.
pub const SURFACE_META_ANSWERED: u64 = 1 << 6;
/// The guest came back from its saved memory, or it goes on after a copy.
pub const SURFACE_META_WOKE: u64 = 1 << 7;
/// No program has a window with a frame, but one without a frame is there, for example a splash screen.
pub const SURFACE_META_BARE: u64 = 1 << 8;

/// Live metadata for the currently focused container window, consumed by the Global System Menu Bar.
#[derive(Clone, Debug)]
pub struct FocusedContainerInfo {
    pub binding: Binding,
    pub app_index: Option<usize>,
    pub label: String,
    pub image: String,
    pub saved: bool,
    pub active_windows: u32,
}

/// Snapshot of one live Wire ABI v2 guest window for multi-window compositing and CranVR.
#[derive(Clone, Debug)]
pub struct V2WindowSnapshot {
    pub binding: Binding,
    pub host_id: HostWindowId,
    pub local_win_id: u32,
    pub parent_host_id: Option<HostWindowId>,
    pub launch_id: u32,
    pub is_behind: bool,
    pub kind: WindowKind,
    pub modal_scope: ModalScope,
    pub has_frame: bool,
    pub resizable: bool,
    pub min_size: (u32, u32),
    /// Size of the newest picture when the program chose it.
    pub chosen_size: Option<(u32, u32)>,
    pub grab_input: bool,
    pub title: String,
    pub app_id: String,
    pub anchor: Option<LogicalRect>,
    pub placeholder: Option<Placeholder>,
    pub front: Option<Arc<FrameV2>>,
}
