use cranos_runtime::focus_contract::{
    HostWindowId, V2DockTask, V2WindowEntry, WindowKind, build_v2_dock_tasks,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    resolve_blocking_modal_nodes, small_batch_contains, window_group_nodes_small,
};
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::surface::RESIZE;

use crate::sync::SpinMutex;

use super::super::*;
use super::hypercalls::push_v2_event_by_host_id;

static V2_DOCK_ENTRIES_SCRATCH: SpinMutex<Vec<V2WindowEntry>> = SpinMutex::new(Vec::new());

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

fn restore_v2_windows_locked(st: &mut V2HostWindowsState, host_id: HostWindowId) {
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
