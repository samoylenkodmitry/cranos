use alloc::vec::Vec;

use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranvr_host_core::locate_window;
use cranvr_proto::message::{DESKTOP_STREAM, HostMsg, window_stream};

use crate::desktop_bridge;

use super::super::super::helpers::{
    lifted_wire_list, populate_window_infos_into, primary_display_rect,
};
use super::super::super::state::{MAX_LIFTED_SLOTS, VrHostState, WINDOW_SYNC_INTERVAL_NS};

impl VrHostState {
    pub(super) fn sync_lifted_windows(
        &mut self,
        now_ns: u64,
        out_tcp: &mut Vec<u8>,
        closed_slots: &mut [usize; MAX_LIFTED_SLOTS],
    ) -> usize {
        let sess = self.session.as_mut().expect("checked");
        let mut closed_len = 0usize;
        if sess.lifted.is_empty()
            || now_ns.saturating_sub(sess.last_window_sync_ns) < WINDOW_SYNC_INTERVAL_NS
        {
            return 0;
        }
        let Some(grant) = sess.desktop_grant_id else {
            return 0;
        };
        let Ok(state) = desktop_bridge::state_snapshot(grant) else {
            return 0;
        };
        sess.last_window_sync_ns = now_ns;
        let disp = primary_display_rect(&state);
        let mut infos = core::mem::take(&mut self.window_infos_scratch);
        populate_window_infos_into(&state.windows, &mut infos);
        let mut changed = false;
        let mut idx = 0usize;
        while idx < sess.lifted.len() {
            let win_id = sess.lifted[idx].window_id;
            if let Some((win, _, clipped)) = locate_window(&infos, win_id, &[disp], DESKTOP_STREAM)
            {
                let entry = &mut sess.lifted[idx];
                if let Some(tw) = state.windows.iter().find(|w| w.window_id == win.id) {
                    entry.layout_gen = state.layout_gen;
                    entry.is_host_window = matches!(
                        tw.identity,
                        cranos_runtime::host_desktop::WindowIdentity::HostWindow(_)
                    );
                    entry.isolated_surface = tw.isolated_surface;
                }
                if entry.bounds_uv != clipped.bounds_uv
                    || entry.size_px != clipped.size_px
                    || entry.title != win.title
                {
                    entry.bounds_uv = clipped.bounds_uv;
                    entry.size_px = clipped.size_px;
                    entry.points = clipped.points;
                    assign_str_reusing_capacity(&mut entry.title, &win.title);
                    changed = true;
                }
                idx += 1;
            } else {
                let entry = sess.lifted.remove(idx);
                changed = true;
                if closed_len < closed_slots.len() {
                    closed_slots[closed_len] = entry.slot;
                    closed_len += 1;
                }
                let _ = sess.core.send_control(
                    &HostMsg::DisplayStream {
                        stream: window_stream(entry.slot as u8),
                        params: None,
                    },
                    out_tcp,
                );
            }
        }
        self.window_infos_scratch = infos;
        if changed {
            let _ = sess
                .core
                .send_control(&HostMsg::Windows(lifted_wire_list(&sess.lifted)), out_tcp);
        }
        closed_len
    }
}
