use super::*;
use crate::cpu;
use crate::sync::SpinMutexGuard;
use alloc::collections::VecDeque;
use core::sync::atomic::Ordering;
use cranos_runtime::focus_contract::{HostWindowId, WindowKind};
use cranos_runtime::guest_keyboard::{Event, GuestKeyboard, GuestLayouts};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::window_of_session_nodes;
use cranos_runtime::linux_app;
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::silence::{self, Why};
use cranos_runtime::surface::{Binding, CLOSE, Channel, FOCUS, SHOW};
use cranos_runtime::vr_livewin_gpucomp_hotpath::write_numbered_label_into;
use cranos_runtime::win_platform::FixedGuestFit;
use cranos_runtime::window_protocol_v2::{
    CLOSE_REQUEST, CLOSE_REQUEST_SESSION, SCALE_1X_MILLI, WindowSurfaceTableV2,
};
use cranpose_ui::ImageBitmap;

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

impl Window {
    pub(super) fn label(&self, catalog: &[linux_app::Entry]) -> String {
        if self.channel.id.instance == 0 {
            return String::from("Remote display");
        }
        self.shared_title
            .clone()
            .or_else(|| {
                self.app
                    .and_then(|idx| catalog.get(idx))
                    .map(|e| e.label.clone())
            })
            .unwrap_or_else(|| {
                let mut s = String::with_capacity(24);
                write_numbered_label_into(&mut s, "Container #", self.channel.id.surface);
                s
            })
    }

    pub(super) fn pictures_drawn(&self) -> u64 {
        self.channel.frames + self.pictures
    }

    pub(super) fn has_shown(&self) -> bool {
        self.channel.frames > 0 || self.asked_windows().next().is_some()
    }

    pub(super) fn is_open(&self) -> bool {
        match self.asks {
            Asks::Nothing => self.channel.frames > 0,
            Asks::EachWindow => self.asked_windows().next().is_some(),
            Asks::AllAtOnce { windows } => windows > 0,
        }
    }

    pub(super) fn sight(&self) -> silence::Sight {
        silence::Sight {
            counted: self.asks != Asks::Nothing,
            open: self.is_open()
                || self.bare
                || self.v2.windows().iter().any(|window| window.is_open()),
            drew: self.pictures_drawn() > 0,
            back_ns: self
                .woke_ns
                .map(|woke| cpu::now_nanos().saturating_sub(woke)),
        }
    }

    pub(super) fn asked_windows(&self) -> impl Iterator<Item = HostWindowId> + '_ {
        self.v2
            .windows()
            .iter()
            .filter(|w| matches!(w.kind, WindowKind::Normal | WindowKind::Dialog))
            .map(|w| w.host_id)
    }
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

pub(super) fn windows_of(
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

pub(super) fn windows() -> SpinMutexGuard<'static, Windows> {
    WINDOWS.lock()
}

impl Windows {
    pub(super) fn place(&self, shares: bool, hidden: bool) -> Result<(), &'static str> {
        let alone = !hidden && self.items.iter().any(|w| !w.is_app_window() || !shares);
        cranos_runtime::guest_room::window_place(
            self.items.len() + self.hidden.len(),
            crate::tools::APP_SLOTS,
            alone,
        )
    }
}

/// Tells before the start of a guest if its window can open now.
pub fn place_for_guest() -> Result<(), &'static str> {
    windows().place(true, false)
}

impl Window {
    pub(super) fn is_app_window(&self) -> bool {
        self.app.is_some() || self.shared_title.is_some()
    }

    pub(super) fn uses_common_window(&self, recovery: Option<Binding>) -> bool {
        let without_window =
            !self.hides_screen && !self.v2.windows().iter().any(|window| window.is_open());
        without_window || recovery == Some(self.channel.id)
    }

    pub(super) fn note_person(&mut self, window: Option<HostWindowId>) {
        let launch_id = window
            .and_then(|w| self.v2.by_host_id(w))
            .map_or(0, |w| w.launch_id);
        self.person_input = Some(PersonInput {
            at_ns: cpu::now_nanos(),
            launch_id,
        });
    }

    pub(super) fn focus(&mut self, focused: bool, now: u64) {
        if self.focused == focused {
            return;
        }
        self.focused = focused;
        if focused {
            self.show_layouts(now);
        } else {
            self.keys.blur();
            self.pressed_buttons = 0;
        }
        let id = self.channel.id;
        if id.instance != 0 {
            self.channel.push(id, FOCUS, focused as u32, 0, now);
        }
    }

    pub(super) fn show_layouts(&mut self, now: u64) {
        let id = self.channel.id;
        if id.instance != 0
            && let Some((kind, a, b)) = self.keys.focus(&crate::input::layouts())
        {
            self.channel.push(id, kind, a, b, now);
        }
    }

    pub(super) fn hold_modifiers(&mut self, pointer: bool) -> bool {
        let (id, now) = (self.channel.id, cpu::now_nanos());
        let events = self.keys.hold(crate::input::held_modifiers(), pointer);
        for &(kind, a, b) in &events {
            self.channel.push(id, kind, a, b, now);
        }
        !events.is_empty()
    }

    pub(super) fn push_v2_keys(
        &mut self,
        host_id: HostWindowId,
        events: impl IntoIterator<Item = Event>,
    ) {
        for (kind, a, b) in events {
            let _ = self.v2.push_event(host_id, kind, a, b, SCALE_1X_MILLI, 0);
        }
    }
}

impl Windows {
    pub(super) fn publish_hidden(&self) {
        for (i, hidden) in HIDDEN.iter().enumerate() {
            hidden.store(
                self.hidden.get(i).map_or(0, |w| w.channel.id.surface),
                Ordering::Release,
            );
        }
    }

    pub(super) fn find(&mut self, id: Binding) -> Option<&mut Window> {
        self.items
            .iter_mut()
            .chain(&mut self.hidden)
            .find(|w| w.channel.id == id)
    }

    pub(super) fn focus_only(&mut self, id: Option<Binding>) {
        let now = cpu::now_nanos();
        for w in &mut self.items {
            w.focus(Some(w.channel.id) == id, now);
        }
    }

    pub(super) fn blur(&mut self) {
        self.focus_only(None);
    }

    pub(super) fn use_guest(&mut self, id: Binding) {
        if let Some(at) = self.items.iter().position(|w| w.channel.id == id) {
            let used = self.items.remove(at);
            self.items.push(used);
        }
    }

    pub(super) fn bring_to_front(&mut self, at: usize) {
        let mut next = self.items.remove(at);
        self.blur();
        next.leaves = false;
        next.opening = true;
        if next.uses_common_window(crate::win_agent_host::recovery_desktop_binding()) {
            self.menu = false;
        }
        self.items.push(next);
    }

    pub(super) fn commons(&self) -> impl DoubleEndedIterator<Item = &Window> {
        let recovery = crate::win_agent_host::recovery_desktop_binding();
        self.items
            .iter()
            .filter(move |w| w.uses_common_window(recovery) && !w.leaves)
    }

    pub(super) fn common(&self) -> Option<&Window> {
        self.commons().next_back()
    }

    pub(super) fn common_mut(&mut self) -> Option<&mut Window> {
        let id = self.common()?.channel.id;
        self.find(id)
    }

    pub(super) fn shown_guest(&self) -> Option<&Window> {
        self.common().filter(|_| !self.menu)
    }
}

/// Shows the guest `to`. A zero target toggles the page with all containers. `from` is the last
/// used guest or the one in the common window. A stale action cannot switch a replacement surface
/// or revive a cancelled instance.
pub fn select(from: u64, to: u64) -> bool {
    let target = {
        let mut slots = windows();
        let surface = |w: Option<&Window>| w.map_or(0, |w| w.channel.id.surface);
        if from != surface(slots.common()) && from != surface(slots.items.last()) {
            return false;
        }
        if slots.items.last().is_none_or(|w| !w.is_app_window()) {
            return false;
        }
        if to == 0 {
            slots.menu = !slots.menu;
            return true;
        }
        slots
            .items
            .iter()
            .find(|w| w.channel.id.surface == to)
            .map(|w| w.channel.id)
    };
    target.is_some_and(focus_live_surface)
}

/// Shows the page with all containers in the common window.
pub fn show_containers() {
    let mut slot = windows();
    slot.menu = !slot.items.is_empty();
}

/// The common window has a guest that can give its place to the page with all containers.
pub fn has_common_app() -> bool {
    windows().common().is_some_and(Window::is_app_window)
}

/// Brings an existing live guest surface (e.g. a shared Zygote group host) to the foreground, also
/// one that a person closed.
pub fn focus_surface(target_surface: u64) -> bool {
    let mut slots = windows();
    let Some(i) = slots
        .items
        .iter()
        .position(|w| w.channel.id.surface == target_surface)
    else {
        return false;
    };
    slots.bring_to_front(i);
    true
}

/// Brings a program that runs to the front: its own window, or its window in the picture that the programs of
/// a guest share. `launches` has the numbers of the program in a shared guest, see
/// [`crate::zygote_bridge::launches_of`]. The last one with a window wins. Each control for a running program
/// calls this function.
pub fn show_program(binding: Binding, launches: &[u32]) -> bool {
    if !focus_live_surface(binding) {
        return false;
    }
    for &launch in launches {
        if let Some(window) = front_window(binding, Some(launch)) {
            let _ = activate_v2_dock_task(window);
            continue;
        }
        show_in_guest(binding, launch);
    }
    true
}

/// The guest continues from its memory, and the person opened this launch in it.
pub fn continue_with(binding: Binding, launch: u32) {
    if let Some(w) = windows().find(binding) {
        w.v2.comes_first(launch);
    }
    show_in_guest(binding, launch);
}

/// Asks a guest to bring one of its programs to the front of the picture that they share.
pub fn show_in_guest(binding: Binding, launch: u32) {
    // The process is not known before the program starts. Its first window comes to the front itself.
    let Some(process) = crate::zygote_bridge::process_of(binding, launch) else {
        return;
    };
    if let Some(w) = windows().find(binding) {
        w.channel
            .push(binding, SHOW, process, launch, cpu::now_nanos());
    }
    wake_guests();
}

/// Shows the guest of this surface. See [`focus_live_surface`].
pub fn focus_session(surface: u64) -> bool {
    let binding = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .map(|w| w.channel.id);
    binding.is_some_and(focus_live_surface)
}

/// Metadata for one live Linux or remote window surface, keyed by its monotonic [`Binding`].
#[derive(Clone, Debug)]
pub struct LiveSurfaceInfo {
    pub binding: Binding,
    pub title: String,
    pub app_index: Option<usize>,
    pub saved: bool,
    pub size: (u32, u32),
}

/// Result of reading one isolated live window surface by its generation-checked [`Binding`].
pub enum LiveSurfaceCapture {
    Missing,
    Unchanged,
    Ready {
        seq: u64,
        width: u32,
        height: u32,
        bitmap: ImageBitmap,
    },
}

/// Lists all active live guest surfaces in front-to-back order (foreground first) with their
/// individual `Binding` identities so distinct apps are never conflated under `AppId::Guest`.
pub fn list_live_surfaces() -> Vec<LiveSurfaceInfo> {
    let slot = windows();
    if slot.items.is_empty() {
        return Vec::new();
    }
    let cat = slot
        .items
        .iter()
        .any(|w| w.channel.id.instance != 0)
        .then(catalog);
    slot.items
        .iter()
        .rev()
        .map(|w| {
            let title = if w.channel.id.instance == 0 {
                String::from("Remote display")
            } else {
                w.app
                    .and_then(|i| cat.as_deref()?.get(i))
                    .map_or_else(|| String::from("Linux"), |a| a.label.clone())
            };
            LiveSurfaceInfo {
                binding: w.channel.id,
                title,
                app_index: w.app,
                saved: w.saved,
                size: w.size,
            }
        })
        .collect()
}

/// Brings the live surface identified by `binding` to the foreground of the guest viewport. A
/// guest with windows of its own shows one of them, also when all of them are in the dock.
/// Returns `false` if the surface was closed or its binding is stale.
pub fn focus_live_surface(binding: Binding) -> bool {
    let mut slot = windows();
    let Some(i) = slot.items.iter().position(|w| w.channel.id == binding) else {
        return false;
    };
    slot.bring_to_front(i);
    drop(slot);
    if crate::win_agent_host::recovery_desktop_binding() != Some(binding) {
        let window = {
            let st = V2_HOST_WINDOWS.lock();
            with_v2_focus_nodes(&st.windows, None, |nodes| {
                window_of_session_nodes(nodes, binding.surface)
            })
        };
        if let Some(host_id) = window {
            let _ = activate_v2_dock_task(host_id);
        }
    }
    true
}

/// Returns an `Arc`-cloned isolated RGBA8 `ImageBitmap` for `binding` if its frame sequence
/// exceeds `after_seq`, preventing overlapping windows from leaking pixels into lifted VR panels.
pub fn capture_live_surface(binding: Binding, after_seq: u64) -> LiveSurfaceCapture {
    let stale_raw = {
        let slot = windows();
        let Some(w) = slot.items.iter().find(|w| w.channel.id == binding) else {
            return LiveSurfaceCapture::Missing;
        };
        if w.seq == 0 || w.size.0 == 0 || w.size.1 == 0 {
            return LiveSurfaceCapture::Unchanged;
        }
        if w.seq <= after_seq {
            return LiveSurfaceCapture::Unchanged;
        }
        if w.front_seq == w.seq
            && let Some(bitmap) = w.front.clone()
        {
            return LiveSurfaceCapture::Ready {
                seq: w.seq,
                width: w.size.0,
                height: w.size.1,
                bitmap,
            };
        }
        match w.raw_rgba.as_ref() {
            Some(raw) => Some((w.seq, w.size, raw.clone())),
            None => match w.front.clone() {
                Some(bitmap) => {
                    return LiveSurfaceCapture::Ready {
                        seq: w.seq,
                        width: w.size.0,
                        height: w.size.1,
                        bitmap,
                    };
                }
                None => return LiveSurfaceCapture::Unchanged,
            },
        }
    };
    let Some((seq, (width, height), raw)) = stale_raw else {
        return LiveSurfaceCapture::Unchanged;
    };
    let Ok(bitmap) = ImageBitmap::from_rgba8(width, height, raw) else {
        return LiveSurfaceCapture::Unchanged;
    };
    {
        let mut slot = windows();
        if let Some(w) = slot
            .items
            .iter_mut()
            .find(|w| w.channel.id == binding && w.seq == seq)
        {
            w.front = Some(bitmap.clone());
            w.front_seq = seq;
        }
    }
    LiveSurfaceCapture::Ready {
        seq,
        width,
        height,
        bitmap,
    }
}

pub struct Lease(pub Binding, Option<String>);

pub(super) struct OpenSpec {
    pub(super) instance: u64,
    pub(super) origin: Option<(u32, u32)>,
    pub(super) app: Option<usize>,
    pub(super) saved: bool,
    pub(super) shared_title: Option<String>,
    pub(super) profile_id: Option<String>,
    pub(super) profile_program: Option<String>,
    pub(super) fixed_mode: bool,
    pub(super) hides_screen: bool,
    pub(super) hidden: bool,
}

impl Lease {
    // Instance zero belongs to the CRNW connection. Build and application IDs are nonzero.
    pub fn attach(instance: u64, origin: Option<(u32, u32)>) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin,
            app: None,
            saved: false,
            shared_title: None,
            profile_id: None,
            profile_program: None,
            fixed_mode: false,
            hides_screen: false,
            hidden: false,
        })
    }

    pub fn application_for_profile(
        instance: u64,
        index: usize,
        saved: bool,
        profile_id: Option<String>,
    ) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: Some(index),
            saved,
            shared_title: None,
            profile_id,
            profile_program: None,
            fixed_mode: false,
            hides_screen: false,
            hidden: false,
        })
    }

    pub fn shared_group(instance: u64, title: String, saved: bool) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: None,
            saved,
            shared_title: Some(title),
            profile_id: None,
            profile_program: None,
            fixed_mode: false,
            hides_screen: false,
            hidden: false,
        })
    }

    /// Opens a shared guest window for a fixed-mode scanout guest (such as UEFI Bochs VBE)
    /// that cannot resize to match the host viewport and auto-fits `AppId::Guest` 1:1 instead.
    /// With `hides_screen` a person sees only the windows of its programs, and the screen for a repair.
    pub fn fixed_mode_group(
        instance: u64,
        title: String,
        hides_screen: bool,
    ) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: None,
            saved: false,
            shared_title: Some(title),
            profile_id: None,
            profile_program: None,
            fixed_mode: true,
            hides_screen,
            hidden: false,
        })
    }

    pub fn profile_app(
        instance: u64,
        title: String,
        profile_id: String,
        program: String,
        saved: bool,
    ) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: None,
            saved,
            shared_title: Some(title),
            profile_id: Some(profile_id),
            profile_program: Some(program),
            fixed_mode: false,
            hides_screen: false,
            hidden: false,
        })
    }

    /// Opens a guest that no person asked for. See [`reveal`].
    /// `title`: the name of a shared container. It is no catalog entry.
    pub fn hidden(
        instance: u64,
        index: usize,
        saved: bool,
        title: Option<String>,
    ) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: title.is_none().then_some(index),
            saved,
            shared_title: title,
            profile_id: None,
            profile_program: None,
            fixed_mode: false,
            hides_screen: false,
            hidden: true,
        })
    }

    pub(super) fn open(spec: OpenSpec) -> Result<Self, &'static str> {
        let OpenSpec {
            instance,
            origin,
            app,
            saved,
            shared_title,
            profile_id,
            profile_program,
            fixed_mode,
            hides_screen,
            hidden,
        } = spec;
        let mut slots = windows();
        slots.place(app.is_some() || shared_title.is_some(), hidden)?;
        if saved
            && let Some(candidate) = app
            && {
                let cat = catalog();
                slots.items.iter().any(|w| {
                    w.saved
                        && w.app.is_some_and(|running| {
                            linux_app::saved_home_conflict(&cat, running, candidate)
                        })
                })
            }
        {
            return Err("Saved session already running. Use Resume or Temporary.");
        }
        if !hidden {
            slots.blur();
            slots.menu = false;
        }
        let id = Binding {
            instance,
            surface: cranos_runtime::lifecycle::allocate_id(),
        };
        let (clip_label, clip_policy) = if let Some(idx) = app {
            let cat = catalog();
            cat.get(idx).map_or_else(
                || {
                    (
                        String::from("Container"),
                        cranos_runtime::clipboard::ClipboardPolicy::Manual,
                    )
                },
                |e| (e.label.clone(), e.clipboard_policy),
            )
        } else {
            (
                shared_title
                    .clone()
                    .unwrap_or_else(|| String::from("Container")),
                cranos_runtime::clipboard::ClipboardPolicy::Manual,
            )
        };
        // Windows and other systems with an own start have their own layout setting.
        let layouts = if fixed_mode {
            GuestLayouts::Own
        } else {
            GuestLayouts::Us
        };
        let fixed_fit = if slots.common().is_some() {
            FixedGuestFit::in_place()
        } else {
            FixedGuestFit::new()
        };
        let window = Window {
            saved,
            app,
            channel: Channel::new(id),
            front: None,
            raw_rgba: None,
            front_seq: 0,
            size: (0, 0),
            viewport: (0, 0),
            viewport_ns: 0,
            opening: true,
            leaves: false,
            origin,
            focused: false,
            keys: GuestKeyboard::new(layouts),
            idle_until: 0,
            active_until: 0,
            seq: 0,
            drawn: 0,
            presented: 0,
            input_ns: None,
            latency_us: 0,
            input_frames: 0,
            max_tick_us: 0,
            gpu_imports: 0,
            cpu_imports: 0,
            venus_imports: 0,
            fast_blits: 0,
            import_us: 0,
            render: None,
            inbox_supported: false,
            live_grants_supported: false,
            active_windows: 1,
            front_launch: 0,
            pending_move_drag: false,
            meta_dirty: false,
            shared_title,
            profile_id,
            profile_program,
            fixed_mode,
            hides_screen,
            fixed_fit,
            pressed_buttons: 0,
            open_inbox: VecDeque::new(),
            kept_open: None,
            links_supported: false,
            notices_supported: false,
            person_input: None,
            v2: WindowSurfaceTableV2::new(picture_budget(crate::fb::scale_120())),
            shown_launches: Vec::new(),
            pending_v2_move: None,
            pending_v2_state: Vec::new(),
            v2_keys: GuestKeyboard::new(layouts),
            alive_ns: cpu::now_nanos(),
            adds_windows: false,
            asks: Asks::Nothing,
            restores: false,
            pings: false,
            answered: false,
            bare: false,
            woke_ns: None,
            ending: false,
            bridge_closes: false,
            ignores_end: false,
            pictures: 0,
        };
        if hidden {
            slots.hidden.push(window);
            slots.publish_hidden();
            return Ok(Self(id, None));
        }
        slots.items.push(window);
        drop(slots);
        crate::clipboard::register_container(id, clip_label, clip_policy);
        Ok(Self(id, None))
    }

    /// Gives the window of a group host to one application.
    pub fn set_application(
        &self,
        index: Option<usize>,
        entry: &linux_app::Entry,
        profile_id: Option<String>,
    ) {
        let mut slots = windows();
        if let Some(w) = slots.items.iter_mut().find(|w| w.channel.id == self.0) {
            w.app = index;
            w.shared_title = index.is_none().then(|| entry.label.clone());
            w.profile_program = index.is_none().then(|| String::from(entry.program()));
            w.profile_id = profile_id;
        }
    }

    /// The guest ended with an error. `programs` ran in it.
    pub fn ended(&mut self, programs: Vec<(String, Option<linux_app::Entry>)>, reason: &str) {
        if let Some(text) = crate::ended_programs::guest_ended(self.0, programs, reason) {
            self.failed(&text);
        }
    }

    pub fn failed(&mut self, result: &str) {
        let first_line = result.lines().next().unwrap_or("Linux stopped");
        let end = first_line
            .char_indices()
            .nth(115)
            .map_or(first_line.len(), |(idx, _)| idx);
        self.1 = Some(String::from(&first_line[..end]));
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut slots = windows();
        slots.hidden.retain(|w| w.channel.id != self.0);
        slots.publish_hidden();
        crate::prepare::look_again();
        let Some(i) = slots.items.iter().position(|w| w.channel.id == self.0) else {
            return;
        };
        slots.items.remove(i);
        slots.closed = Some(self.1.take().unwrap_or_default());
        drop(slots);
        let _ = purge_v2_binding(self.0);
        crate::clipboard::unregister_container(self.0);
    }
}

/// A person wants a guest that started without one, for the program `entry`. Returns false when it ended before.
pub fn reveal(surface: u64, entry: &linux_app::Entry) -> bool {
    let mut slots = windows();
    let Some(at) = slots
        .hidden
        .iter()
        .position(|w| w.channel.id.surface == surface)
    else {
        return false;
    };
    let mut window = slots.hidden.remove(at);
    slots.publish_hidden();
    window.alive_ns = cpu::now_nanos();
    let (id, title) = (window.channel.id, window.shared_title.clone());
    slots.items.push(window);
    let last = slots.items.len() - 1;
    slots.bring_to_front(last);
    drop(slots);
    let label = title.unwrap_or_else(|| entry.label.clone());
    crate::clipboard::register_container(id, label, entry.clipboard_policy);
    true
}

/// The number of pictures of a guest without a person, 0 without an open window. `None`: it has ended, or
/// a person has it now.
pub fn hidden_pictures(surface: u64) -> Option<u64> {
    let slots = windows();
    let window = slots
        .hidden
        .iter()
        .find(|w| w.channel.id.surface == surface)?;
    Some(if window.is_open() {
        window.pictures_drawn()
    } else {
        0
    })
}

/// Tells the program of a hidden guest to end. Returns false when it takes no such request.
pub fn end_hidden(surface: u64) -> bool {
    let id = windows()
        .hidden
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .map(|w| w.channel.id);
    id.is_some_and(|id| crate::zygote_bridge::request_shutdown(id) || end_display(id))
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
