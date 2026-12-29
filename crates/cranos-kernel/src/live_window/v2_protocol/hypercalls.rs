use core::sync::atomic::Ordering;

use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::small_batch_contains;
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::surface::{BUTTON, Binding, FOCUS};
use cranos_runtime::window_protocol_v2::{
    META_FLAG_HAS_FRAME, MetaResultV2, PollEventV2, PresentResultV2, PresentV2, SCALE_1X_MILLI,
    WindowMetaV2,
};

use crate::{cpu, ui::UiShared};

use super::super::*;
use super::dock_focus::minimize_v2_windows;

const MAX_SHOWN_LAUNCHES: usize = 256;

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

/// Commits a `HC_WINDOW_PRESENT_V2 (0xC4A0_0024)` frame into session `id`'s v2 table by
/// swapping `pixels` with a recycled frame buffer in O(1).
/// Returns `0` on accept, `1` on out-of-order drop, or `u64::MAX` on rejection.
pub fn present_v2(id: Binding, desc: &PresentV2, pixels: &mut Vec<u8>) -> u64 {
    let mut slot = windows();
    let Some(w) = slot.find(id) else {
        return u64::MAX;
    };
    match w.v2.present_swap(desc, pixels) {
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

pub(in crate::live_window) fn apply_v2_state_requests(s: &mut UiShared) -> bool {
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
