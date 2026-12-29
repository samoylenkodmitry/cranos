use alloc::string::String;

use cranos_runtime::focus_contract::{HostWindowId, put_windows_away};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    capture_focused_owner_chain_nodes_into, resolve_v2_focus_after_sync_nodes,
};
use cranos_runtime::surface::FOCUS;
use cranos_runtime::window_protocol_v2::LogicalRect;

use crate::live_window::{
    V2_HOST_WINDOWS, V2_SYNC_SCRATCH, V2HostWindow, V2HostWindowsState, apply_v2_state_requests,
    fill_v2_focus_nodes_into, focus_v2_window, push_v2_event_by_host_id,
    resolve_v2_window_app_label_into, take_v2_pending_raise, v2_windows_snapshot_into, windows,
};
use crate::ui::UiShared;

use super::frames::{FrameApplyCtx, apply_built_frames, tell_v2_places};
use super::reconcile::{ReconcileCtx, reconcile_snapshot_window};

pub(in crate::live_window) fn sync_v2_windows(
    s: &mut UiShared,
    hw_fb: &mut crate::fb::Framebuffer,
    ui: &mut crate::cranpose_host::CranposeHost,
    show_cursor: bool,
    allow_fast_blit: bool,
) -> bool {
    // Zero-allocation fast exit on desktop frames when no Wire ABI v2 windows or pending
    // v2 state/raise transitions exist anywhere.
    let any_session_v2 = windows()
        .items
        .iter()
        .any(|w| !w.v2.windows().is_empty() || !w.pending_v2_state.is_empty());
    if !any_session_v2 {
        let st = V2_HOST_WINDOWS.lock();
        if st.windows.is_empty()
            && st.away.is_empty()
            && st.pending_raise.is_none()
            && st.synced_layout_rev == st.layout_rev
        {
            return false;
        }
    }

    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let mut scratch = V2_SYNC_SCRATCH.lock().take();
    v2_windows_snapshot_into(&mut scratch.snaps, &mut scratch.ids);
    scratch.closed.clear();
    {
        let slot = windows();
        scratch
            .closed
            .extend(slot.items.iter().filter(|w| w.leaves).map(|w| w.channel.id));
    }
    // Resolve installed app labels before locking `V2_HOST_WINDOWS` to preserve lock ordering.
    for (i, sn) in scratch.snaps.iter().enumerate() {
        if let Some(lbl_slot) = scratch.snap_labels.get_mut(i) {
            resolve_v2_window_app_label_into(sn.binding, sn.launch_id, &sn.app_id, lbl_slot);
        } else {
            let mut lbl = String::with_capacity(24);
            resolve_v2_window_app_label_into(sn.binding, sn.launch_id, &sn.app_id, &mut lbl);
            scratch.snap_labels.push(lbl);
        }
    }
    scratch.snap_labels.truncate(scratch.snaps.len());
    let work_w = s.desktop.screen_w.max(640.0);
    let work_h = s.desktop.workspace_h().max(400.0);

    let work_rect = LogicalRect {
        x: 0,
        y: 0,
        w: work_w as u32,
        h: work_h as u32,
    };

    let mut changed = false;
    let mut newly_focused: Option<HostWindowId> = None;
    let mut focus_cleared = false;
    scratch.frames_to_build.clear();
    scratch.newly_mapped.clear();
    let focused_before;

    {
        let mut st = V2_HOST_WINDOWS.lock();
        if st.synced_layout_rev != st.layout_rev {
            st.synced_layout_rev = st.layout_rev;
            changed = true;
        }
        focused_before = st.focused;
        // Capture the focused owner chain BEFORE removing any unmapped windows so closing a
        // modal dialog (or a nested modal and its immediate owner together) restores focus to
        // the nearest surviving eligible owner without background modals stealing focus.
        fill_v2_focus_nodes_into(&st.windows, None, &mut scratch.focus_nodes);
        capture_focused_owner_chain_nodes_into(
            &scratch.focus_nodes,
            focused_before,
            &mut scratch.owner_chain,
        );

        let old_len = st.windows.len();
        let V2HostWindowsState { windows, away, .. } = &mut *st;
        let is_shown = |hw: &V2HostWindow| scratch.snaps.iter().any(|sn| sn.host_id == hw.host_id);
        let back = put_windows_away(windows, away, is_shown, |hw| {
            scratch.closed.contains(&hw.binding)
        });
        if st.windows.len() != old_len || back != 0 {
            changed = true;
        }

        for hw in st.windows.iter_mut().rev().take(back).rev() {
            hw.window_state = None;
            scratch.newly_mapped.push(hw.host_id);
        }
        let mut reconcile_ctx = ReconcileCtx {
            work_w,
            work_h,
            work_rect,
            rec_binding,
            allow_fast_blit,
            has_popover: s.desktop.has_popover(),
            ui,
            newly_mapped: &mut scratch.newly_mapped,
            frames_to_build: &mut scratch.frames_to_build,
            changed,
        };
        for (sn, app_label) in scratch.snaps.iter().zip(scratch.snap_labels.iter()) {
            reconcile_snapshot_window(&mut st, sn, app_label, &mut reconcile_ctx);
        }
        changed = reconcile_ctx.changed;

        fill_v2_focus_nodes_into(&st.windows, rec_binding, &mut scratch.focus_nodes);
        let next_focused = resolve_v2_focus_after_sync_nodes(
            &scratch.focus_nodes,
            focused_before,
            &scratch.owner_chain,
            &scratch.newly_mapped,
        );
        if next_focused != focused_before {
            st.focused = next_focused;
            if let Some(nf) = next_focused {
                if let Some(pos) = st.windows.iter().position(|w| w.host_id == nf) {
                    let w = st.windows.remove(pos);
                    st.windows.push(w);
                }
                st.pending_raise = Some(nf);
                newly_focused = Some(nf);
            } else {
                st.pending_raise = None;
                focus_cleared = true;
            }
            changed = true;
        }
        st.synced_layout_rev = st.layout_rev;
    }

    if let Some(new_foc) = newly_focused {
        if let Some(old_foc) = focused_before
            && old_foc != new_foc
        {
            let _ = push_v2_event_by_host_id(old_foc, FOCUS, 0, 0, 0);
        }
        let _ = focus_v2_window(new_foc);
    } else if focus_cleared && let Some(old_foc) = focused_before {
        let _ = push_v2_event_by_host_id(old_foc, FOCUS, 0, 0, 0);
    }

    changed |= apply_v2_state_requests(s);
    if let Some((_, ws)) = take_v2_pending_raise() {
        let _ = ui.raise_window_by_state(ws);
        changed = true;
    }

    changed |= apply_built_frames(
        &mut scratch.frames_to_build,
        &mut FrameApplyCtx {
            work_w,
            work_h,
            hw_fb,
            ui,
            show_cursor,
        },
    );
    V2_SYNC_SCRATCH.lock().put(scratch);
    tell_v2_places((work_w as u32, work_h as u32));

    changed
}
