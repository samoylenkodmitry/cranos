use super::*;
use crate::desktop::WinRect;
use crate::sync::SpinMutex;
use crate::{cpu, ui::UiShared};
use alloc::sync::Arc;
use core::sync::atomic::Ordering;
use cranos_runtime::focus_contract::{
    HostWindowId, V2DockTask, V2WindowEntry, WindowKind, build_v2_dock_tasks,
    resolve_global_bar_app_label_str,
};
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::resolve_v2_display_title_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    V2FocusNode, assign_str_reuse, is_dock_eligible_node, join_comma_strs_into,
    purge_v2_session_windows_nodes, resolve_blocking_modal_nodes, small_batch_contains,
    window_group_nodes_small,
};
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::surface::{BUTTON, Binding, FOCUS, RESIZE};
use cranos_runtime::window_protocol_v2::{
    CroppedFrame, FrameV2, META_FLAG_HAS_FRAME, MetaResultV2, PollEventV2, PresentResultV2,
    PresentV2, SCALE_1X_MILLI, WindowMetaV2,
};
use cranpose::prelude::*;

pub(super) const MAX_SHOWN_LAUNCHES: usize = 256;

/// Processes a parsed [`WindowMetaV2`] descriptor for session `id` and returns the detailed
/// [`MetaResultV2`] (including both `host_id` and `host_token` on `OP_MAP`).
pub fn handle_meta_v2_result(id: Binding, meta: &WindowMetaV2) -> MetaResultV2 {
    if !meta.validate() {
        return MetaResultV2::Rejected;
    }
    let mut slot = windows();
    let Some(w) = slot.find(id) else {
        return MetaResultV2::Rejected;
    };
    let res = w.v2.handle_meta(meta, || {
        HostWindowId(NEXT_V2_HOST_WINDOW_ID.fetch_add(1, Ordering::Relaxed))
    });
    w.adds_windows |= matches!(res, MetaResultV2::Mapped { .. });
    if matches!(res, MetaResultV2::Mapped { .. })
        && w.shown_launches.len() < MAX_SHOWN_LAUNCHES
        && !w.shown_launches.contains(&meta.launch_id)
    {
        w.shown_launches.push(meta.launch_id);
    }
    match res {
        MetaResultV2::Mapped { .. }
        | MetaResultV2::Updated(_)
        | MetaResultV2::Unmapped(_)
        | MetaResultV2::StartResize { .. }
        | MetaResultV2::AckedConfigure { .. } => {
            w.active_windows = w.v2.windows().len().max(1) as u32;
            w.meta_dirty = true;
        }
        MetaResultV2::StartMove(host_id) => {
            w.pending_v2_move = Some(host_id);
        }
        MetaResultV2::Minimize(_)
        | MetaResultV2::SetMaximized { .. }
        | MetaResultV2::SetFullscreen { .. } => {
            // A program that repeats a request adds nothing to the list.
            w.pending_v2_state.retain(|r| *r != res);
            w.pending_v2_state.push(res);
            drop(slot);
            crate::smp::wake_bsp();
        }
        MetaResultV2::Rejected => {}
    }
    res
}

/// Processes a `HC_WINDOW_META_V2 (0xC4A0_0022)` descriptor for session `id`.
/// Returns the allocated `host_token` (> 0) on `OP_MAP`, `0` on other accepted ops,
/// or `u64::MAX` on rejection.
pub fn handle_meta_v2(id: Binding, raw: &[u8]) -> u64 {
    let Some(mut meta) = WindowMetaV2::from_bytes(raw) else {
        return u64::MAX;
    };
    // An older image sends this flag for a program with a title bar of its own. The desktop draws the
    // same title bar for each program.
    meta.flags &= !META_FLAG_HAS_FRAME;
    match handle_meta_v2_result(id, &meta) {
        MetaResultV2::Mapped { host_token, .. } => host_token,
        MetaResultV2::StartMove(_)
        | MetaResultV2::Updated(_)
        | MetaResultV2::Unmapped(_)
        | MetaResultV2::StartResize { .. }
        | MetaResultV2::AckedConfigure { .. }
        | MetaResultV2::Minimize(_)
        | MetaResultV2::SetMaximized { .. }
        | MetaResultV2::SetFullscreen { .. } => 0,
        MetaResultV2::Rejected => u64::MAX,
    }
}

/// Returns the highest `commit_seq` accepted so far for `(id, host_id)` (`0` if none yet).
pub fn v2_newest_commit_seq(id: Binding, host_id: HostWindowId) -> u64 {
    let mut slot = windows();
    slot.find(id)
        .and_then(|w| w.v2.by_host_id(host_id))
        .map_or(0, |s| s.newest_accepted_seq)
}

/// Configures whether `(id, host_id)` reports numbered resize replies and retires open or queued
/// resize requests from any earlier agent connection.
pub fn set_v2_window_numbered_resizes(id: Binding, host_id: HostWindowId, numbered: bool) -> bool {
    let mut slot = windows();
    slot.find(id)
        .is_some_and(|w| w.v2.set_window_numbered_resizes(host_id, numbered))
}

/// Retires an open resize request that was discarded before reaching the guest.
pub fn retire_v2_resize_request(id: Binding, host_id: HostWindowId, request: u32) -> bool {
    let mut slot = windows();
    slot.find(id)
        .is_some_and(|w| w.v2.retire_resize_request(host_id, request))
}

/// An event waits for this guest.
pub fn has_events(id: Binding) -> bool {
    windows()
        .find(id)
        .is_some_and(|w| w.channel.queued() > 0 || w.v2.has_pending_events())
}

/// Pops the next targeted `HC_WINDOW_POLL_V2 (0xC4A0_0023)` event for session `id`.
/// Returns `None` if the session has been retired so the guest exits cleanly.
pub fn poll_event_v2(id: Binding) -> Option<PollEventV2> {
    let mut slot = windows();
    let w = slot.find(id)?;
    w.alive_ns = cpu::now_nanos();
    w.adds_windows = false;
    w.asks = Asks::EachWindow;
    if w.ending && !w.v2.has_pending_events() {
        return Some(PollEventV2 {
            rax: u64::MAX,
            ..PollEventV2::EMPTY
        });
    }
    Some(w.v2.poll_event())
}

/// Commits a `HC_WINDOW_PRESENT_V2 (0xC4A0_0024)` frame into session `id`'s v2 table.
/// Returns `0` on accept, `1` on out-of-order drop, or `u64::MAX` on rejection.
pub fn present_v2(id: Binding, desc: &PresentV2, pixels: Vec<u8>) -> u64 {
    let mut slot = windows();
    let Some(w) = slot.find(id) else {
        return u64::MAX;
    };
    match w.v2.present(desc, pixels) {
        PresentResultV2::Accepted { .. } => {
            w.meta_dirty = true;
            w.pictures += 1;
            drop(slot);
            crate::smp::wake_bsp();
            0
        }
        PresentResultV2::DroppedOutOfOrder => 1,
        PresentResultV2::RejectedStaleToken
        | PresentResultV2::RejectedBudgetExceeded
        | PresentResultV2::RejectedInvalid => u64::MAX,
    }
}

pub(super) struct FrameToBuild {
    pub(super) host_id: HostWindowId,
    pub(super) commit_seq: u64,
    pub(super) geom_w: u32,
    pub(super) geom_h: u32,
    pub(super) picture: CroppedFrame,
    pub(super) bar: u32,
    pub(super) can_fb: bool,
    pub(super) chosen: bool,
}

pub(super) struct V2SyncScratch {
    pub(super) snaps: Vec<V2WindowSnapshot>,
    pub(super) ids: Vec<HostWindowId>,
    pub(super) closed: Vec<Binding>,
    pub(super) snap_labels: Vec<String>,
    pub(super) newly_mapped: Vec<HostWindowId>,
    pub(super) frames_to_build: Vec<FrameToBuild>,
    pub(super) focus_nodes: Vec<V2FocusNode>,
    pub(super) owner_chain: Vec<HostWindowId>,
}

impl V2SyncScratch {
    const fn new() -> Self {
        Self {
            snaps: Vec::new(),
            ids: Vec::new(),
            closed: Vec::new(),
            snap_labels: Vec::new(),
            newly_mapped: Vec::new(),
            frames_to_build: Vec::new(),
            focus_nodes: Vec::new(),
            owner_chain: Vec::new(),
        }
    }

    pub(super) fn take(&mut self) -> Self {
        core::mem::replace(self, Self::new())
    }

    pub(super) fn put(&mut self, mut returned: Self) {
        const MAX_CAP: usize = 64;
        for sn in &mut returned.snaps {
            sn.front = None;
        }
        returned.snaps.truncate(MAX_CAP);
        returned.ids.clear();
        returned.closed.clear();
        returned.snap_labels.truncate(MAX_CAP);
        returned.newly_mapped.clear();
        returned.frames_to_build.clear();
        returned.focus_nodes.clear();
        returned.owner_chain.clear();
        if returned.snaps.capacity() > MAX_CAP {
            returned.snaps.shrink_to(MAX_CAP);
        }
        if returned.ids.capacity() > MAX_CAP {
            returned.ids.shrink_to(MAX_CAP);
        }
        if returned.closed.capacity() > MAX_CAP {
            returned.closed.shrink_to(MAX_CAP);
        }
        if returned.snap_labels.capacity() > MAX_CAP {
            returned.snap_labels.shrink_to(MAX_CAP);
        }
        if returned.newly_mapped.capacity() > MAX_CAP {
            returned.newly_mapped.shrink_to(MAX_CAP);
        }
        if returned.frames_to_build.capacity() > MAX_CAP {
            returned.frames_to_build.shrink_to(MAX_CAP);
        }
        if returned.focus_nodes.capacity() > MAX_CAP {
            returned.focus_nodes.shrink_to(MAX_CAP);
        }
        if returned.owner_chain.capacity() > MAX_CAP {
            returned.owner_chain.shrink_to(MAX_CAP);
        }
        if self.snaps.capacity() <= returned.snaps.capacity() {
            *self = returned;
        }
    }
}

pub(super) static V2_SYNC_SCRATCH: SpinMutex<V2SyncScratch> = SpinMutex::new(V2SyncScratch::new());
pub(super) static V2_SNAPSHOT_IDS_SCRATCH: SpinMutex<Vec<HostWindowId>> =
    SpinMutex::new(Vec::new());

pub(super) fn v2_windows_snapshot_into(
    out: &mut Vec<V2WindowSnapshot>,
    ids: &mut Vec<HostWindowId>,
) {
    let mut write_idx = 0usize;
    let now = cpu::now_nanos();
    let mut slot = windows();
    for w in slot.items.iter_mut().filter(|w| !w.leaves) {
        let binding = w.channel.id;
        ids.clear();
        ids.extend(w.v2.windows().iter().map(|v| v.host_id));
        for &hid in ids.iter() {
            let front = w.v2.latch_front(hid);
            if !w.v2.opens(hid, now) {
                continue;
            }
            if let Some(v) = w.v2.by_host_id(hid) {
                if let Some(existing) = out.get_mut(write_idx) {
                    existing.binding = binding;
                    existing.host_id = v.host_id;
                    existing.local_win_id = v.local_win_id;
                    existing.parent_host_id = v.parent_host_id;
                    existing.launch_id = v.launch_id;
                    existing.is_behind = v.is_behind;
                    existing.kind = v.kind;
                    existing.modal_scope = v.modal_scope;
                    existing.has_frame = v.has_frame;
                    existing.resizable = v.resizable;
                    existing.min_size = v.min_size;
                    existing.chosen_size = v.chosen_size();
                    existing.grab_input = v.grab_input;
                    assign_str_reuse(&mut existing.title, &v.title);
                    assign_str_reuse(&mut existing.app_id, &v.app_id);
                    existing.anchor = v.anchor;
                    existing.placeholder = v.placeholder;
                    existing.front = front;
                } else {
                    out.push(V2WindowSnapshot {
                        binding,
                        host_id: v.host_id,
                        local_win_id: v.local_win_id,
                        parent_host_id: v.parent_host_id,
                        launch_id: v.launch_id,
                        is_behind: v.is_behind,
                        kind: v.kind,
                        modal_scope: v.modal_scope,
                        has_frame: v.has_frame,
                        resizable: v.resizable,
                        min_size: v.min_size,
                        chosen_size: v.chosen_size(),
                        grab_input: v.grab_input,
                        title: v.title.clone(),
                        app_id: v.app_id.clone(),
                        anchor: v.anchor,
                        placeholder: v.placeholder,
                        front,
                    });
                }
                write_idx += 1;
            }
        }
    }
    out.truncate(write_idx);
}

/// Latches pending frames and returns snapshots of every open Wire ABI v2 window across all
/// active guest sessions (for multi-window compositing and CranVR lifted windows). The windows of a
/// closed guest are not among them.
pub fn v2_windows_snapshot() -> Vec<V2WindowSnapshot> {
    let estimated: usize = windows()
        .items
        .iter()
        .filter(|w| !w.leaves)
        .map(|w| w.v2.windows().len())
        .sum();
    if estimated == 0 {
        return Vec::new();
    }
    let mut ids = core::mem::take(&mut *V2_SNAPSHOT_IDS_SCRATCH.lock());
    ids.clear();
    let mut out = Vec::with_capacity(estimated);
    v2_windows_snapshot_into(&mut out, &mut ids);
    ids.clear();
    if ids.capacity() <= 64 {
        let mut slot = V2_SNAPSHOT_IDS_SCRATCH.lock();
        if slot.capacity() < ids.capacity() {
            *slot = ids;
        }
    }
    out
}

/// Captures the immutable front `Arc<FrameV2>` of a specific v2 [`HostWindowId`] if newer than
/// `after_seq`. Returns `Ok(Some(frame))`, `Ok(None)` when unchanged, or `Err(())` if missing.
pub fn capture_v2_window(
    host_id: HostWindowId,
    after_seq: u64,
) -> Result<Option<Arc<FrameV2>>, ()> {
    let mut slot = windows();
    for w in &mut slot.items {
        if w.v2.by_host_id(host_id).is_some() {
            let Some(frame) = w.v2.latch_front(host_id) else {
                return Ok(None);
            };
            if after_seq != 0 && frame.commit_seq == after_seq {
                return Ok(None);
            }
            return Ok(Some(frame));
        }
    }
    Err(())
}

/// Focuses the owning guest session and pushes `POLL_V2(FOCUS)` directly to `host_id`.
pub fn focus_v2_window(host_id: HostWindowId) -> bool {
    let mut slot = windows();
    let Some(pos) = slot
        .items
        .iter()
        .position(|w| w.v2.by_host_id(host_id).is_some())
    else {
        return false;
    };
    let last = slot.items.len().saturating_sub(1);
    if pos != last {
        slot.blur();
        let target = slot.items.remove(pos);
        slot.items.push(target);
    }
    let ok = slot.items.last_mut().is_some_and(|w| {
        let layouts = w.v2_keys.focus(&crate::input::layouts());
        w.push_v2_keys(host_id, layouts);
        w.v2.push_event(
            host_id,
            FOCUS,
            1,
            0,
            SCALE_1X_MILLI,
            cranos_runtime::window_protocol_v2::STATE_ACTIVATED,
        )
    });
    drop(slot);
    if ok {
        wake_guests();
    }
    ok
}

/// Routes a targeted Wire ABI v2 event directly by opaque [`HostWindowId`].
pub fn push_v2_event_by_host_id(
    host_id: HostWindowId,
    kind: u16,
    a: u32,
    b: u32,
    state_flags: u64,
) -> bool {
    let mut slot = windows();
    for w in &mut slot.items {
        if w.v2.by_host_id(host_id).is_some() {
            if kind == BUTTON && b != 0 {
                w.note_person(Some(host_id));
            }
            if (kind, a) == (FOCUS, 0) {
                w.v2_keys.blur();
            }
            let ok =
                w.v2.push_event(host_id, kind, a, b, SCALE_1X_MILLI, state_flags);
            drop(slot);
            if ok {
                wake_guests();
            }
            return ok;
        }
    }
    false
}

/// Removes ONLY v2 host windows (top-level windows, dialogs, and popups) belonging to departing
/// `binding`, preserving every sibling guest session's windows, dialogs, and focus untouched.
pub fn purge_v2_binding(binding: Binding) -> bool {
    let recovery = crate::win_agent_host::recovery_desktop_binding();
    let (removed_any, prev_focused, next_focused) = {
        let mut st = V2_HOST_WINDOWS.lock();
        let (removed, next_foc) = with_v2_focus_nodes(&st.windows, recovery, |nodes| {
            purge_v2_session_windows_nodes::<32>(nodes, st.focused, binding.surface)
        });
        if removed.is_empty() {
            return false;
        }
        let prev_foc = st.focused;
        st.windows.retain(|w| w.binding != binding);
        if st
            .saved_recovery_focus
            .is_some_and(|hid| small_batch_contains(&removed, &hid))
        {
            st.saved_recovery_focus = None;
        }
        st.focused = next_foc;
        if st
            .pending_raise
            .is_some_and(|hid| small_batch_contains(&removed, &hid))
            || next_foc != prev_foc
        {
            st.pending_raise = next_foc;
        }
        st.layout_rev = st.layout_rev.wrapping_add(1);
        (true, prev_foc, next_foc)
    };
    if removed_any {
        if let Some(new_foc) = next_focused
            && Some(new_foc) != prev_focused
        {
            let _ = focus_v2_window(new_foc);
        }
        crate::smp::wake_bsp();
    }
    removed_any
}

/// The last used guest has windows of its own. The common window has nothing to show for it.
pub fn last_guest_has_own_windows() -> bool {
    let recovery = crate::win_agent_host::recovery_desktop_binding();
    windows()
        .items
        .last()
        .is_some_and(|w| !w.uses_common_window(recovery))
}

/// The common window shows a guest, not the page with all containers.
pub fn shows_guest() -> bool {
    windows().shown_guest().is_some()
}

/// The guest in the common window got windows of its own. The next [`sync`] closes this window, so
/// nothing takes the place of the guest until then.
pub fn common_window_ends() -> bool {
    let slot = windows();
    slot.shown.is_some() && !slot.menu && slot.common().is_none()
}

/// Program in a guest without windows of its own. All these guests share one window.
#[derive(Clone, PartialEq)]
pub struct CommonGuest {
    pub binding: Binding,
    /// Number of the program in a shared guest.
    pub launch: Option<u32>,
    pub label: String,
    /// Entry of the Linux catalog.
    pub entry: Option<usize>,
    /// The common window shows this guest with this program in front, or nobody knows which one is in front.
    pub shown: bool,
    /// A second click in the dock hides the window. CranOS must know that this program is in front.
    pub hides: bool,
}

/// Programs that use the common window, the guest in front last. A guest leaves the list when a
/// person closes it. It can need seconds for its end.
pub fn common_guests() -> Vec<CommonGuest> {
    let guests: Vec<_> = {
        let slot = windows();
        if slot.commons().next().is_none() {
            return Vec::new();
        }
        let catalog = catalog();
        let shown = slot.shown_guest().map(|w| w.channel.id);
        slot.commons()
            .map(|w| {
                (
                    w.channel.id,
                    w.label(&catalog),
                    w.app,
                    shown == Some(w.channel.id),
                    w.front_launch,
                )
            })
            .collect()
    };
    let catalog = catalog();
    let mut programs = Vec::with_capacity(guests.len());
    for (binding, label, entry, shown, front) in guests {
        let members = crate::zygote_bridge::programs_of(&catalog, binding);
        if members.is_empty() {
            programs.push(CommonGuest {
                binding,
                launch: None,
                label,
                entry,
                shown,
                hides: true,
            });
            continue;
        }
        let front = members
            .iter()
            .map(|member| member.0)
            .find(|&launch| launch == front);
        let hides = front.is_some() || members.len() == 1;
        programs.extend(
            members
                .into_iter()
                .map(|(launch, label, entry)| CommonGuest {
                    binding,
                    launch: Some(launch),
                    label,
                    entry,
                    shown: shown && front.is_none_or(|front| front == launch),
                    hides,
                }),
        );
    }
    programs
}

/// Name of what the common window of the guests shows. `None` stands for the page with all
/// containers.
pub fn common_window_name() -> Option<String> {
    let (binding, label, front) = {
        let slot = windows();
        let shown = slot.shown_guest()?;
        let catalog = catalog();
        (shown.channel.id, shown.label(&catalog), shown.front_launch)
    };
    let catalog = catalog();
    let programs = crate::zygote_bridge::programs_of(&catalog, binding);
    if programs.is_empty() {
        return Some(label);
    }
    if let Some(pos) = programs.iter().position(|program| program.0 == front) {
        return Some(programs.into_iter().nth(pos).map(|p| p.1).unwrap_or(label));
    }
    let mut joined = String::with_capacity(programs.len() * 16);
    join_comma_strs_into(&mut joined, programs.iter().map(|p| p.1.as_str()));
    Some(joined)
}

/// Drains any pending `META_OP_START_MOVE` drag request targeting a specific v2 [`HostWindowId`].
pub fn take_v2_move_drag_request() -> Option<HostWindowId> {
    let mut slot = windows();
    for w in &mut slot.items {
        if let Some(hid) = w.pending_v2_move.take() {
            return Some(hid);
        }
    }
    None
}

pub(super) fn apply_v2_state_requests(s: &mut UiShared) -> bool {
    let has_any = windows()
        .items
        .iter()
        .any(|w| !w.pending_v2_state.is_empty());
    if !has_any {
        return false;
    }
    let work_w = s.desktop.workspace_w();
    let work_h = s.desktop.workspace_h();
    let screen_w = s.desktop.screen_w;
    let screen_h = s.desktop.screen_h;
    let mut shown: SmallCopyBatch<HostWindowId, 32> = SmallCopyBatch::new();
    {
        let st = V2_HOST_WINDOWS.lock();
        for w in &st.windows {
            shown.push(w.host_id);
        }
    }
    let mut requests: SmallCopyBatch<MetaResultV2, 16> = SmallCopyBatch::new();
    for w in &mut windows().items {
        let v2 = &w.v2;
        w.pending_v2_state.retain(|request| {
            // The window is not open yet. It gets the request later.
            let waits = request.window().is_some_and(|id| {
                !small_batch_contains(&shown, &id) && v2.by_host_id(id).is_some()
            });
            if !waits {
                requests.push(*request);
            }
            waits
        });
    }
    let mut changed = false;
    requests.for_each(|request| match request {
        MetaResultV2::Minimize(host_id) => {
            minimize_v2_windows(Some(host_id));
            changed = true;
        }
        MetaResultV2::SetMaximized { host_id, on } => {
            if is_v2_window_fullscreen(host_id) {
                changed |= set_v2_window_fullscreen(host_id, false, screen_w, screen_h);
            }
            let differs = V2_HOST_WINDOWS
                .lock()
                .windows
                .iter()
                .any(|w| w.host_id == host_id && w.maximized != on);
            if differs {
                toggle_v2_window_maximize(host_id, work_w, work_h);
                changed = true;
            }
        }
        MetaResultV2::SetFullscreen { host_id, on }
            if set_v2_window_fullscreen(host_id, on, screen_w, screen_h) =>
        {
            if on {
                s.desktop.close_popovers();
            }
            changed = true;
        }
        _ => {}
    });
    changed
}

pub(super) fn resolve_v2_window_app_label_into(
    binding: Binding,
    launch_id: u32,
    wayland_app_id: &str,
    out: &mut String,
) {
    let launch_lbl = crate::zygote_bridge::app_label_for_launch(binding, launch_id)
        .or_else(|| crate::win_agent_host::app_label_for_launch(binding, launch_id));
    if let Some(lbl) = launch_lbl
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        assign_str_reuse(out, lbl);
        return;
    }
    let cat = catalog();
    let slot = windows();
    let session_lbl = slot
        .items
        .iter()
        .find(|w| w.channel.id == binding)
        .and_then(|w| {
            if let Some(idx) = w.app {
                cat.get(idx).map(|e| e.label.as_str())
            } else {
                w.shared_title.as_deref()
            }
        });
    let chosen = resolve_global_bar_app_label_str(None, session_lbl, Some(wayland_app_id));
    assign_str_reuse(out, chosen);
}

pub(super) fn resolve_v2_window_app_label(
    binding: Binding,
    launch_id: u32,
    wayland_app_id: &str,
) -> String {
    let mut out = String::new();
    resolve_v2_window_app_label_into(binding, launch_id, wayland_app_id, &mut out);
    out
}

/// Application name and session of a guest window, focused or not.
pub fn v2_app_label(hid: HostWindowId) -> Option<(String, Binding)> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let mut app_id_stack = [0u8; 96];
    let mut app_id_heap: Option<String> = None;
    let (binding, launch_id, app_id_len) = {
        let st = V2_HOST_WINDOWS.lock();
        let w = st.windows.iter().find(|w| w.host_id == hid)?;
        if rec_binding == Some(w.binding) {
            return None;
        }
        let bytes = w.app_id.as_bytes();
        let len = if bytes.len() <= app_id_stack.len() {
            app_id_stack[..bytes.len()].copy_from_slice(bytes);
            bytes.len()
        } else {
            app_id_heap = Some(w.app_id.clone());
            0
        };
        (w.binding, w.launch_id, len)
    };
    let app_id = match app_id_heap.as_deref() {
        Some(s) => s,
        None => core::str::from_utf8(&app_id_stack[..app_id_len]).unwrap_or(""),
    };
    Some((
        resolve_v2_window_app_label(binding, launch_id, app_id),
        binding,
    ))
}

pub(super) fn v2_program_windows_with_mode_nodes()
-> SmallCopyBatch<(HostWindowId, usize, bool, bool), 32> {
    let mut mapped: SmallCopyBatch<(HostWindowId, Binding, u32, bool), 32> = SmallCopyBatch::new();
    {
        let st = V2_HOST_WINDOWS.lock();
        with_v2_focus_nodes(&st.windows, None, |nodes| {
            for (w, node) in st.windows.iter().zip(nodes.iter()) {
                if is_dock_eligible_node(node) {
                    mapped.push((w.host_id, w.binding, w.launch_id, w.minimized));
                }
            }
        });
    }
    let mut sessions: SmallCopyBatch<(Binding, Option<usize>, bool), 16> = SmallCopyBatch::new();
    {
        let slot = windows();
        for w in &slot.items {
            sessions.push((w.channel.id, w.app, w.saved));
        }
    }
    let catalog = catalog();
    let mut out = SmallCopyBatch::new();
    mapped.for_each(|(host_id, binding, launch_id, minimized)| {
        let mut session = None;
        sessions.for_each(|(id, app, saved)| {
            if id == binding && session.is_none() {
                session = Some((app, saved));
            }
        });
        if let Some(index) = crate::zygote_bridge::entry_of_launch(&catalog, binding, launch_id)
            .or_else(|| session.and_then(|s| s.0))
        {
            let saved = session.is_some_and(|s| s.1);
            out.push((host_id, index, saved, minimized));
        }
    });
    out
}

/// Guest windows with the catalog entry of their program, the highest window last. In a shared
/// guest the launch names the program.
pub fn v2_program_windows() -> Vec<(HostWindowId, usize)> {
    let batch = v2_program_windows_with_mode_nodes();
    let mut out = Vec::with_capacity(batch.len());
    batch.for_each(|(host_id, index, _, _)| out.push((host_id, index)));
    out
}

/// Window that a person means with a running program in the requested persistence mode: its highest
/// one on the desktop, or the highest one in the dock when all of them are there.
pub fn window_of_program_mode(index: usize, saved: bool) -> Option<HostWindowId> {
    let batch = v2_program_windows_with_mode_nodes();
    let mut last_visible = None;
    let mut last_minimized = None;
    batch.for_each(|(host_id, idx, is_saved, minimized)| {
        if idx == index && is_saved == saved {
            if minimized {
                last_minimized = Some(host_id);
            } else {
                last_visible = Some(host_id);
            }
        }
    });
    last_visible.or(last_minimized)
}

/// Highest top-level guest window belonging to `binding` (on the desktop first, then minimized).
/// When `index` is `Some`, a shared-guest launch requires a positive catalog match (never raising
/// a sibling or unknown launch); a single-program binding falls back to its own `w.app` index.
pub fn window_of_binding(binding: Binding, index: Option<usize>) -> Option<HostWindowId> {
    let mut mapped: SmallCopyBatch<(HostWindowId, u32, bool), 32> = SmallCopyBatch::new();
    {
        let st = V2_HOST_WINDOWS.lock();
        with_v2_focus_nodes(&st.windows, None, |nodes| {
            for (w, node) in st.windows.iter().zip(nodes.iter()) {
                if is_dock_eligible_node(node) && w.binding == binding {
                    mapped.push((w.host_id, w.launch_id, w.minimized));
                }
            }
        });
    }
    let binding_app = windows()
        .items
        .iter()
        .find(|w| w.channel.id == binding)
        .and_then(|w| w.app);
    let cat = index.map(|_| catalog());
    let mut last_visible = None;
    let mut last_minimized = None;
    mapped.for_each(|(host_id, launch_id, minimized)| {
        let matches = index.is_none_or(|want| {
            let entries = cat.as_deref().unwrap_or(&[]);
            crate::zygote_bridge::entry_of_launch(entries, binding, launch_id).or(binding_app)
                == Some(want)
        });
        if matches {
            if minimized {
                last_minimized = Some(host_id);
            } else {
                last_visible = Some(host_id);
            }
        }
    });
    last_visible.or(last_minimized)
}

/// Returns live screen-space descriptors of all mapped Normal/Dialog v2 windows for CranVR.
pub fn v2_host_windows_for_bridge() -> Vec<(HostWindowId, Binding, String, WinRect)> {
    let st = V2_HOST_WINDOWS.lock();
    st.windows
        .iter()
        .filter(|w| matches!(w.kind, WindowKind::Normal | WindowKind::Dialog))
        .map(|w| {
            let lbl = if !w.cached_display_title.is_empty() {
                w.cached_display_title.clone()
            } else {
                let mut s = String::with_capacity(w.title.len().max(24));
                resolve_v2_display_title_into(&w.title, &w.app_id, w.local_win_id, &mut s);
                s
            };
            (w.host_id, w.binding, lbl, w.rect)
        })
        .collect()
}

pub(super) static V2_DOCK_ENTRIES_SCRATCH: SpinMutex<Vec<V2WindowEntry>> =
    SpinMutex::new(Vec::new());

/// Builds stable-ordered Dock task entries for ordinary top-level v2 windows.
pub fn v2_dock_tasks(max_chars: usize) -> Vec<V2DockTask> {
    let st = V2_HOST_WINDOWS.lock();
    if st.windows.is_empty() {
        return Vec::new();
    }
    let mut entries = V2_DOCK_ENTRIES_SCRATCH.lock();
    fill_v2_window_entries_into(&st.windows, &mut entries);
    build_v2_dock_tasks(&entries, st.focused, max_chars)
}

/// Resolves `host_id` through any active blocking modal chain without mutating state.
/// Returns `None` if `host_id` is no longer mapped.
pub fn resolve_v2_focus_target(host_id: HostWindowId) -> Option<HostWindowId> {
    let st = V2_HOST_WINDOWS.lock();
    if !st.windows.iter().any(|w| w.host_id == host_id) {
        return None;
    }
    Some(with_v2_focus_nodes(&st.windows, None, |nodes| {
        resolve_blocking_modal_nodes(nodes, host_id)
    }))
}

/// Activates a v2 Dock task button (or raises its active blocking modal dialog when blocked).
/// If the target window belongs to a Windows guest currently showing Recovery Desktop, exits
/// Recovery Desktop first so the floating v2 windows remount and receive focus cleanly.
/// Returns the effective [`HostWindowId`] that received focus and should be raised in Cranpose.
pub fn activate_v2_dock_task(host_id: HostWindowId) -> Option<HostWindowId> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let (eff, exit_recovery) = {
        let mut st = V2_HOST_WINDOWS.lock();
        let guest = st.windows.iter().find(|w| w.host_id == host_id)?.binding;
        restore_v2_windows_locked(&mut st, host_id);
        let eff = with_v2_focus_nodes(&st.windows, None, |nodes| {
            resolve_blocking_modal_nodes(nodes, host_id)
        });
        let hidden = rec_binding == Some(guest);
        if hidden {
            st.saved_recovery_focus = Some(eff);
        }
        st.pending_raise = Some(eff);
        (eff, hidden)
    };
    if exit_recovery {
        let _ = crate::win_agent_host::set_recovery_desktop(false);
    }
    set_v2_focus(Some(eff));
    Some(eff)
}

/// Brings the last used window of a program to the front. The program got a file or an address, and
/// the person wants to see it. Does nothing for a program without a window of its own.
pub fn raise_program(label: &str) {
    let last = V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .rev()
        .find(|w| matches!(w.kind, WindowKind::Normal) && w.app_label == label)
        .map(|w| w.host_id);
    if let Some(host_id) = last {
        let _ = activate_v2_dock_task(host_id);
    }
}

pub(super) fn restore_v2_windows_locked(st: &mut V2HostWindowsState, host_id: HostWindowId) {
    let back = with_v2_focus_nodes(&st.windows, None, |nodes| {
        window_group_nodes_small::<32>(nodes, host_id)
    });
    let mut changed = false;
    for w in st
        .windows
        .iter_mut()
        .filter(|w| w.minimized && small_batch_contains(&back, &w.host_id))
    {
        w.minimized = false;
        changed = true;
    }
    if changed {
        st.layout_rev = st.layout_rev.wrapping_add(1);
    }
}

/// Moves a guest window with its dialogs and menus into the dock. The window below it takes
/// the focus. `None` moves all guest windows.
pub fn minimize_v2_windows(only: Option<HostWindowId>) {
    let _ = dismiss_grabbing_v2_popups(None);
    let (lost_focus, exited_fs) = {
        let mut st = V2_HOST_WINDOWS.lock();
        let gone = only.map(|host| {
            with_v2_focus_nodes(&st.windows, None, |nodes| {
                window_group_nodes_small::<32>(nodes, host)
            })
        });
        let mut exited: SmallCopyBatch<(HostWindowId, u32, u32, u64), 16> = SmallCopyBatch::new();
        for w in &mut st.windows {
            if gone
                .as_ref()
                .is_none_or(|gone| small_batch_contains(gone, &w.host_id))
            {
                if w.fullscreen {
                    restore_window_from_fullscreen(w);
                    let (bw, bh) = w.body();
                    w.last_sent_resize = (bw, bh);
                    exited.push((w.host_id, bw, bh, v2_state_flags(w, false)));
                }
                w.minimized = true;
                // The next frame draws a new surface when the window comes back.
                w.window_state = None;
            }
        }
        let focused = st.focused;
        st.pending_raise = None;
        st.layout_rev = st.layout_rev.wrapping_add(1);
        (
            st.windows
                .iter()
                .any(|w| w.minimized && focused == Some(w.host_id)),
            exited,
        )
    };
    exited_fs.for_each(|(hid, bw, bh, flags)| {
        let _ = push_v2_event_by_host_id(hid, RESIZE, bw, bh, flags);
    });
    if lost_focus {
        set_v2_focus(None);
    }
}

/// Guest windows that are in the dock only.
pub fn v2_minimized() -> Vec<HostWindowId> {
    let st = V2_HOST_WINDOWS.lock();
    st.windows
        .iter()
        .filter(|w| w.minimized)
        .map(|w| w.host_id)
        .collect()
}

/// Consumes a pending programmatic Cranpose raise once the target window has a bound state.
pub fn take_v2_pending_raise() -> Option<(HostWindowId, cranpose::WindowState)> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let mut st = V2_HOST_WINDOWS.lock();
    let hid = st.pending_raise?;
    let Some(hw) = st.windows.iter().find(|w| w.host_id == hid) else {
        st.pending_raise = None;
        return None;
    };
    if rec_binding == Some(hw.binding) {
        return None;
    }
    let ws = hw.window_state?;
    st.pending_raise = None;
    Some((hid, ws))
}
