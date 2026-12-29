use alloc::sync::Arc;

use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    V2FocusNode, assign_str_reuse, purge_v2_session_windows_nodes, small_batch_contains,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::window_protocol_v2::{CroppedFrame, FrameV2};

use crate::cpu;
use crate::sync::SpinMutex;

use super::super::*;
use super::hypercalls::focus_v2_window;

pub(in crate::live_window) struct FrameToBuild {
    pub(in crate::live_window) host_id: HostWindowId,
    pub(in crate::live_window) commit_seq: u64,
    pub(in crate::live_window) geom_w: u32,
    pub(in crate::live_window) geom_h: u32,
    pub(in crate::live_window) picture: CroppedFrame,
    pub(in crate::live_window) bar: u32,
    pub(in crate::live_window) can_fb: bool,
    pub(in crate::live_window) chosen: bool,
}

pub(in crate::live_window) struct V2SyncScratch {
    pub(in crate::live_window) snaps: Vec<V2WindowSnapshot>,
    pub(in crate::live_window) ids: Vec<HostWindowId>,
    pub(in crate::live_window) closed: Vec<Binding>,
    pub(in crate::live_window) snap_labels: Vec<String>,
    pub(in crate::live_window) newly_mapped: Vec<HostWindowId>,
    pub(in crate::live_window) frames_to_build: Vec<FrameToBuild>,
    pub(in crate::live_window) focus_nodes: Vec<V2FocusNode>,
    pub(in crate::live_window) owner_chain: Vec<HostWindowId>,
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

    pub(in crate::live_window) fn take(&mut self) -> Self {
        core::mem::replace(self, Self::new())
    }

    pub(in crate::live_window) fn put(&mut self, mut returned: Self) {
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

pub(in crate::live_window) static V2_SYNC_SCRATCH: SpinMutex<V2SyncScratch> =
    SpinMutex::new(V2SyncScratch::new());
static V2_SNAPSHOT_IDS_SCRATCH: SpinMutex<Vec<HostWindowId>> = SpinMutex::new(Vec::new());

pub(in crate::live_window) fn v2_windows_snapshot_into(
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
