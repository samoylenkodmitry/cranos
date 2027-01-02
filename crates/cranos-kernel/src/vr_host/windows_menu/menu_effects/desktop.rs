use alloc::string::String;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::{format_debug_wrapped, u8_dec_stack};

use crate::desktop_bridge;
use crate::vr_host::state::{Ipv4Outbox, VrHostState};

impl VrHostState {
    pub(super) fn effect_lift_window(
        &mut self,
        win_id: u32,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Option<String> {
        match self.lift_window_by_id(win_id, now_ns, outbox) {
            Ok(msg) | Err(msg) => Some(msg),
        }
    }

    pub(super) fn effect_drop_window(
        &mut self,
        win_id: u32,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Option<String> {
        self.drop_window_by_id(win_id, now_ns, outbox);
        Some(String::from("Dropped window from VR."))
    }

    pub(super) fn effect_focus_window(&mut self, win_id: u32) -> Option<String> {
        let res = if let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) {
            desktop_bridge::focus_window(grant, win_id)
        } else {
            desktop_bridge::focus_local_window(win_id)
        };
        res.err()
            .map(|err| format_debug_wrapped("Focus failed (", &err, ")."))
    }

    pub(super) fn effect_toggle_desktop_layout(&mut self) -> Option<String> {
        let res = if let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) {
            desktop_bridge::run_catalog_action(grant, "cranos.layout", None)
        } else {
            desktop_bridge::run_local_catalog_action("cranos.layout", None)
        };
        res.ok()
    }

    pub(super) fn effect_switch_workspace(&mut self, ws: u8) -> Option<String> {
        let mut ws_buf = [0u8; 4];
        let subj = u8_dec_stack(ws, &mut ws_buf);
        let res = if let Some(grant) = self.session.as_ref().and_then(|s| s.desktop_grant_id) {
            desktop_bridge::run_catalog_action(grant, "cranos.workspace", Some(subj))
        } else {
            desktop_bridge::run_local_catalog_action("cranos.workspace", Some(subj))
        };
        res.ok()
    }
}
