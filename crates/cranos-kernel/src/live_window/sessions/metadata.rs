use cranos_runtime::focus_contract::{HostWindowId, WindowKind};
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::silence::Why;
use cranos_runtime::surface::{Binding, CLOSE};
use cranos_runtime::window_protocol_v2::{CLOSE_REQUEST, CLOSE_REQUEST_SESSION, SCALE_1X_MILLI};

use crate::cpu;

use super::super::*;
use super::windows_impl::windows;

/// Updates the number of windows, the program in front and the interactive move requests from `wl_headless` /
/// `x11`.
pub fn update_surface_meta(id: Binding, flags: u64, active_windows: u32, front_launch: u32) {
    let mut slot = windows();
    if let Some(w) = slot.find(id) {
        let wins = active_windows.max(1);
        if w.active_windows != wins {
            w.active_windows = wins;
            w.meta_dirty = true;
        }
        if w.front_launch != front_launch {
            w.front_launch = front_launch;
            w.meta_dirty = true;
        }
        if (flags & SURFACE_META_START_MOVE) != 0 {
            w.pending_move_drag = true;
        }
        if (flags & SURFACE_META_LAYOUTS) != 0 {
            w.keys.share();
            w.v2_keys.share();
            if w.focused {
                w.show_layouts(cpu::now_nanos());
            }
        }
        if (flags & SURFACE_META_ASKS) != 0 {
            w.asks = Asks::AllAtOnce {
                windows: active_windows,
            };
            w.bridge_closes = true;
        }
        w.restores |= (flags & SURFACE_META_RESTORES) != 0;
        w.answered |= (flags & SURFACE_META_ANSWERED) != 0;
        w.bare = (flags & SURFACE_META_BARE) != 0;
        if (flags & SURFACE_META_WOKE) != 0 {
            w.woke_ns = Some(cpu::now_nanos());
        }
        // A guest after a copy has told this before.
        let is_new = !w.pings && (flags & SURFACE_META_PINGS) != 0;
        w.pings |= is_new;
        drop(slot);
        if is_new && (flags & SURFACE_META_WOKE) != 0 {
            QUESTIONS.lock().ask(id, Why::Start);
        }
    }
}

/// The switch "Keep programs after a close" of the container of this guest. A person can change it while
/// the program runs.
pub fn keeps_memory(surface: u64) -> bool {
    let app = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .and_then(|w| w.app);
    let catalog = catalog();
    let entry = app
        .and_then(|app| catalog.get(app))
        .or_else(|| crate::zygote_bridge::member(&catalog, surface));
    entry.is_none_or(|entry| entry.keep_memory)
}

/// False for a guest whose own windows come back twice from saved memory.
pub fn comes_back_whole(surface: u64) -> bool {
    let slots = windows();
    let window = slots
        .items
        .iter()
        .chain(&slots.hidden)
        .find(|w| w.channel.id.surface == surface);
    window.is_some_and(|w| w.restores || w.asks != Asks::EachWindow)
}

/// Returns `true` and clears any pending `xdg_toplevel.move` drag request of the guest in the
/// common window.
pub fn take_move_drag_request() -> bool {
    let mut slot = windows();
    if let Some(w) = slot.common_mut()
        && w.pending_move_drag
    {
        w.pending_move_drag = false;
        return true;
    }
    false
}

/// The guest of `window`, or the guest in the common window, for the `Container` menu of the
/// menu bar.
pub fn container_info(window: Option<HostWindowId>) -> Option<FocusedContainerInfo> {
    let slot = windows();
    let w = match window {
        Some(host_id) => slot
            .items
            .iter()
            .find(|w| w.v2.by_host_id(host_id).is_some()),
        None => slot.shown_guest(),
    }?;
    let cat = catalog();
    let entry = w.app.and_then(|i| cat.get(i));
    Some(FocusedContainerInfo {
        binding: w.channel.id,
        app_index: w.app,
        label: w.label(&cat),
        image: entry.map_or_else(String::new, |e| String::from(e.image())),
        saved: w.saved,
        active_windows: w.active_windows.max(1),
    })
}

/// A guest with a window or with a place for one.
pub struct Running {
    pub id: Binding,
    pub name: String,
    /// An installed program. Otherwise the output of a build.
    pub app: bool,
    /// See [`ask_to_close`].
    pub asks_windows: bool,
    pub open: bool,
    /// More windows can follow at once. A program from its kept memory shows all its windows again.
    pub adds_windows: bool,
    /// See [`cranos_runtime::session_end::Program::ignores_end`].
    pub ignores_end: bool,
    pub alive_ns: u64,
    /// A number that changes with each new picture.
    pub picture: u64,
}

/// Binding, label, and frame counter of the active fixed-mode (UEFI / Windows) guest, if any.
pub fn fixed_mode_guest() -> Option<(Binding, String, u64)> {
    let slot = windows();
    let cat = catalog();
    slot.items
        .iter()
        .find(|w| w.channel.id.instance != 0 && w.fixed_mode)
        .map(|w| (w.channel.id, w.label(&cat), w.channel.frames))
}

/// Lists the guests that run programs. The Windows guest and a remote desktop are no part of it.
pub fn running() -> Vec<Running> {
    let slot = windows();
    let cat = catalog();
    slot.items
        .iter()
        .filter(|w| w.channel.id.instance != 0 && !w.fixed_mode)
        .map(|w| Running {
            id: w.channel.id,
            name: w.label(&cat),
            app: w.is_app_window(),
            asks_windows: w.asks != Asks::Nothing,
            open: w.is_open(),
            adds_windows: w.adds_windows,
            ignores_end: w.ignores_end,
            alive_ns: w.alive_ns,
            picture: w.pictures_drawn(),
        })
        .collect()
}

pub(in crate::live_window) fn windows_of(
    st: &V2HostWindowsState,
    id: Binding,
    launch: Option<u32>,
) -> impl Iterator<Item = &V2HostWindow> {
    st.windows
        .iter()
        .filter(move |w| w.binding == id && launch.is_none_or(|launch| w.launch_id == launch))
        .filter(|w| matches!(w.kind, WindowKind::Normal | WindowKind::Dialog))
}

/// A number that changes with each new window and each new picture of one program.
pub fn program_picture(id: Binding, launch: u32) -> u64 {
    windows_of(&V2_HOST_WINDOWS.lock(), id, Some(launch))
        .map(|w| w.host_id.0 + w.bitmap_seq)
        .sum()
}

/// The window with the question of a program: its last dialog, otherwise its last used window.
/// `None`: the program uses the common window.
pub fn front_window(id: Binding, launch: Option<u32>) -> Option<HostWindowId> {
    let st = V2_HOST_WINDOWS.lock();
    windows_of(&st, id, launch)
        .max_by_key(|w| w.kind == WindowKind::Dialog)
        .map(|w| w.host_id)
}

/// The place of a window with its title bar on the screen: left, top, width and height.
pub fn window_place(id: HostWindowId) -> Option<[f32; 4]> {
    let st = V2_HOST_WINDOWS.lock();
    let window = st.windows.iter().find(|w| w.host_id == id)?;
    let (x, y) = window.screen_pos();
    Some([x, y, window.rect.w, window.rect.h])
}

/// Asks each unblocked window of a guest to close without dismissing open confirmation dialogs.
/// The program can show a question and stay; any already-open child dialog is focused instead.
pub fn ask_to_close(id: Binding) {
    let mut slot = windows();
    let Some(w) = slot.find(id) else { return };
    if let Asks::AllAtOnce { .. } = w.asks {
        w.channel.push(id, CLOSE, 0, 0, cpu::now_nanos());
    }
    let mut ids: SmallCopyBatch<HostWindowId, 32> = SmallCopyBatch::new();
    let preserved_dialog = w.v2.session_close_targets(|host_id| {
        ids.push(host_id);
    });
    ids.for_each(|host_id| {
        w.v2.push_event(
            host_id,
            CLOSE_REQUEST,
            CLOSE_REQUEST_SESSION,
            0,
            SCALE_1X_MILLI,
            0,
        );
    });
    drop(slot);
    if let Some(dialog_id) = preserved_dialog {
        let _ = focus_v2_window(dialog_id);
    }
    wake_guests();
}

/// The display program of the guest ends at its next poll. The guest then ends its programs and saves.
/// Returns false for a guest without such a display program.
pub fn end_display(id: Binding) -> bool {
    let mut slot = windows();
    let Some(w) = slot.find(id) else { return false };
    match w.asks {
        Asks::Nothing => return false,
        Asks::EachWindow => w.ending = true,
        Asks::AllAtOnce { .. } => {
            w.channel.push(id, CLOSE, 1, 0, cpu::now_nanos());
        }
    }
    drop(slot);
    wake_guests();
    true
}

/// Lists all currently active running container sessions `(surface_id, label, is_foreground)`.
pub fn active_sessions_info() -> Vec<(u64, String)> {
    let cat = catalog();
    windows()
        .items
        .iter()
        .map(|w| (w.channel.id.surface, w.label(&cat)))
        .collect()
}

/// A program that a person started has no picture yet.
pub fn is_starting() -> bool {
    windows()
        .items
        .iter()
        .any(|w| w.is_app_window() && !w.fixed_mode && !w.leaves && !w.has_shown())
}

/// The last used guest.
pub fn surface() -> u64 {
    windows().items.last().map_or(0, |w| w.channel.id.surface)
}

/// The guest in the common window, also below the page with all containers.
pub fn common_binding() -> Option<Binding> {
    windows().common().map(|w| w.channel.id)
}

pub fn common_surface() -> u64 {
    common_binding().map_or(0, |id| id.surface)
}

/// Binding of the last used guest, if any.
pub fn active_binding() -> Option<Binding> {
    windows().items.last().map(|w| w.channel.id)
}
