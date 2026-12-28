use alloc::string::String;

use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::vr_pick_free_slot;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::append_vr_lifted_slots_full_into;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranvr_host_core::{ClippedBounds, WindowInfo, locate_window, pick_at};
use cranvr_proto::message::{DESKTOP_STREAM, HostMsg, WindowRequest, WindowTarget, window_stream};

use crate::desktop_bridge;
use crate::vr_captures::RecordingTarget;

use super::super::helpers::{
    lifted_wire_list, populate_window_infos_into, primary_display_rect, tracked_window_flags,
};
use super::super::state::{Ipv4Outbox, LiftedEntry, MAX_LIFTED_SLOTS, VrHostState};

struct LiftWindowTarget<'a> {
    win: &'a WindowInfo,
    clipped: ClippedBounds,
    layout_gen: u64,
    is_host_window: bool,
    isolated_surface: bool,
}

impl VrHostState {
    pub(in crate::vr_host) fn handle_window_request(
        &mut self,
        req: WindowRequest,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) else {
            return;
        };
        let Ok(state) = desktop_bridge::state_snapshot(grant) else {
            return;
        };
        let disp = primary_display_rect(&state);

        match req {
            WindowRequest::Probe { stream, at } => {
                let mut infos = core::mem::take(&mut self.window_infos_scratch);
                populate_window_infos_into(&state.windows, &mut infos);
                let target = if stream == DESKTOP_STREAM {
                    pick_at(&infos, &disp, at).map(|(w, clipped)| WindowTarget {
                        stream,
                        at,
                        window_id: w.id,
                        title: w.title.clone(),
                        size_px: clipped.size_px,
                    })
                } else {
                    None
                };
                self.window_infos_scratch = infos;
                if self.session.is_some() {
                    let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                    out_tcp.clear();
                    let transport = {
                        let sess = self.session.as_mut().expect("checked");
                        let _ = sess
                            .core
                            .send_control(&HostMsg::WindowTarget(target), &mut out_tcp);
                        sess.transport
                    };
                    self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                    self.reclaim_tcp_scratch(out_tcp);
                }
            }
            WindowRequest::Lift { stream, at } => {
                if stream != DESKTOP_STREAM {
                    return;
                }
                let mut infos = core::mem::take(&mut self.window_infos_scratch);
                populate_window_infos_into(&state.windows, &mut infos);
                if let Some((win, clipped)) = pick_at(&infos, &disp, at) {
                    let (is_host_window, isolated_surface) =
                        tracked_window_flags(&state.windows, win.id);
                    let _ = self.lift_window_clipped(
                        LiftWindowTarget {
                            win,
                            clipped,
                            layout_gen: state.layout_gen,
                            is_host_window,
                            isolated_surface,
                        },
                        now_ns,
                        outbox,
                    );
                }
                self.window_infos_scratch = infos;
            }
            WindowRequest::Drop { window_id } => {
                self.drop_window_by_id(window_id, now_ns, outbox);
            }
            WindowRequest::Focus { window_id } => {
                let _ = desktop_bridge::focus_window(grant, window_id);
            }
        }
    }

    fn lift_window_clipped(
        &mut self,
        target: LiftWindowTarget<'_>,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Result<String, String> {
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let Some(sess) = self.session.as_mut() else {
            self.reclaim_tcp_scratch(out_tcp);
            return Err(String::from(
                "Connect a Quest headset to lift windows into VR.",
            ));
        };
        if let Some(existing) = sess
            .lifted
            .iter_mut()
            .find(|l| l.window_id == target.win.id)
        {
            assign_str_reusing_capacity(&mut existing.title, &target.win.title);
            existing.layout_gen = target.layout_gen;
            existing.is_host_window = target.is_host_window;
            existing.isolated_surface = target.isolated_surface;
            existing.bounds_uv = target.clipped.bounds_uv;
            existing.size_px = target.clipped.size_px;
            existing.points = target.clipped.points;
        } else {
            let crop_busy = matches!(
                sess.active_recording.as_ref().map(|r| r.target),
                Some(RecordingTarget::CropChannel { .. })
            );
            let max_slots = if crop_busy {
                MAX_LIFTED_SLOTS - 1
            } else {
                MAX_LIFTED_SLOTS
            };
            let mut occupied_mask = 0u32;
            for l in &sess.lifted {
                if l.slot < 32 {
                    occupied_mask |= 1u32 << l.slot;
                }
            }
            let Some(slot) = vr_pick_free_slot(occupied_mask, max_slots) else {
                self.reclaim_tcp_scratch(out_tcp);
                let mut msg = String::with_capacity(64);
                append_vr_lifted_slots_full_into(&mut msg, max_slots);
                return Err(msg);
            };
            sess.lifted.push(LiftedEntry {
                slot,
                window_id: target.win.id,
                layout_gen: target.layout_gen,
                is_host_window: target.is_host_window,
                isolated_surface: target.isolated_surface,
                title: target.win.title.clone(),
                bounds_uv: target.clipped.bounds_uv,
                size_px: target.clipped.size_px,
                points: target.clipped.points,
                wish: None,
            });
        }
        let msg = HostMsg::Windows(lifted_wire_list(&sess.lifted));
        let transport = sess.transport;
        let _ = sess.core.send_control(&msg, &mut out_tcp);
        self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
        self.reclaim_tcp_scratch(out_tcp);
        Ok(join3("Lifted ", &target.win.title, " into VR."))
    }

    pub(super) fn lift_window_by_id(
        &mut self,
        window_id: u32,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Result<String, String> {
        let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) else {
            return Err(String::from(
                "Connect a Quest headset to lift windows into VR.",
            ));
        };
        let Ok(state) = desktop_bridge::state_snapshot(grant) else {
            return Err(String::from("Desktop window state unavailable."));
        };
        let disp = primary_display_rect(&state);
        let mut infos = core::mem::take(&mut self.window_infos_scratch);
        populate_window_infos_into(&state.windows, &mut infos);
        let disps = [disp];
        let res = if let Some((win, _, clipped)) =
            locate_window(&infos, window_id, &disps, DESKTOP_STREAM)
        {
            let (is_host_window, isolated_surface) = tracked_window_flags(&state.windows, win.id);
            self.lift_window_clipped(
                LiftWindowTarget {
                    win,
                    clipped,
                    layout_gen: state.layout_gen,
                    is_host_window,
                    isolated_surface,
                },
                now_ns,
                outbox,
            )
        } else {
            Err(String::from("Window is not visible on the display."))
        };
        self.window_infos_scratch = infos;
        res
    }

    pub(super) fn drop_window_by_id(
        &mut self,
        window_id: u32,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        let mut dropped_slot = None;
        let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
        out_tcp.clear();
        let mut transport = None;
        if let Some(sess) = self.session.as_mut() {
            if let Some(pos) = sess.lifted.iter().position(|l| l.window_id == window_id) {
                let entry = sess.lifted.remove(pos);
                dropped_slot = Some(entry.slot);
                let _ = sess.core.send_control(
                    &HostMsg::DisplayStream {
                        stream: window_stream(entry.slot as u8),
                        params: None,
                    },
                    &mut out_tcp,
                );
            }
            let _ = sess.core.send_control(
                &HostMsg::Windows(lifted_wire_list(&sess.lifted)),
                &mut out_tcp,
            );
            transport = Some(sess.transport);
        }
        if let Some(slot) = dropped_slot {
            self.begin_channel_close(1 + slot);
        }
        if let Some(tr) = transport {
            self.emit_tcp_slice_to_peer(tr, &out_tcp, now_ns, outbox);
        }
        self.reclaim_tcp_scratch(out_tcp);
    }
}
