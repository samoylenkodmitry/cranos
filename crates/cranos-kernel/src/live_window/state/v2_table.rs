use alloc::vec::Vec;

use cranos_runtime::focus_contract::{GrabDismissGate, HostWindowId, RunId, V2WindowEntry};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{V2FocusNode, assign_str_reuse};
use cranos_runtime::surface::Binding;

use crate::sync::SpinMutex;

use super::v2_window::V2HostWindow;

pub(in crate::live_window) struct V2HostWindowsState {
    pub(in crate::live_window) windows: Vec<V2HostWindow>,
    pub(in crate::live_window) away: Vec<V2HostWindow>,
    pub(in crate::live_window) focused: Option<HostWindowId>,
    pub(in crate::live_window) saved_recovery_focus: Option<HostWindowId>,
    pub(in crate::live_window) pending_raise: Option<HostWindowId>,
    pub(in crate::live_window) layout_rev: u64,
    pub(in crate::live_window) synced_layout_rev: u64,
}

pub(in crate::live_window) static V2_HOST_WINDOWS: SpinMutex<V2HostWindowsState> =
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

pub(in crate::live_window) fn with_v2_focus_nodes<R>(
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

pub(in crate::live_window) fn fill_v2_focus_nodes_into(
    windows: &[V2HostWindow],
    recovery: Option<Binding>,
    out: &mut Vec<V2FocusNode>,
) {
    out.clear();
    out.extend(windows.iter().map(|w| w.focus_node(recovery)));
}

pub(in crate::live_window) fn fill_v2_window_entries_into(
    windows: &[V2HostWindow],
    out: &mut Vec<V2WindowEntry>,
) {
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

pub(in crate::live_window) static GRAB_DISMISS_GATE: SpinMutex<GrabDismissGate> =
    SpinMutex::new(GrabDismissGate::new());
pub(in crate::live_window) static GRAB_DISMISS_GATE_VR_TARGETED: SpinMutex<GrabDismissGate> =
    SpinMutex::new(GrabDismissGate::new());
