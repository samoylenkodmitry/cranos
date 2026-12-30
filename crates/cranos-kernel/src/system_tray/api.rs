use alloc::string::String;

use cranos_runtime::desktop_services_hotpath::{
    write_hotkeys_json_into, write_tray_invocation_json_into, write_tray_status_json_into,
};
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    TrayActionPath, parse_tray_invoke_json, write_json_error_display_strict_into,
};
use cranos_runtime::system_tray::{TrayError, TrayId};

use super::state::{KernelSystemTrayState, SYSTEM_TRAY_STATE};
use super::sync::sync_from_live_desktop;

/// Returns live registered tray items, menus, recent invocations, and negotiated
/// CSD/SSD decoration states (`GET /desktop/tray`).
pub fn tray_status_json() -> String {
    sync_from_live_desktop();
    let mut guard = SYSTEM_TRAY_STATE.lock();
    let st = guard.get_or_insert_with(KernelSystemTrayState::new);
    let est = 320
        + st.trays.items().len() * 384
        + st.decorations.entries().len() * 384
        + st.trays.recent_invocations().len() * 192;
    let mut out = String::with_capacity(est);
    write_tray_status_json_into(&mut out, &st.trays, &st.decorations);
    out
}

/// Validates and dispatches a tray action (`POST /desktop/tray/invoke`).
pub fn invoke_tray_json(body: &str) -> (&'static str, String) {
    let mut json_scratch = String::new();
    let Ok(req) = parse_tray_invoke_json(body, &mut json_scratch) else {
        return (
            "400 Bad Request",
            String::from("{\"ok\":false,\"error\":\"invalid JSON body\"}\n"),
        );
    };
    let Some(raw_tray_id) = req.tray_id.filter(|id| *id > 0) else {
        return (
            "400 Bad Request",
            String::from("{\"ok\":false,\"error\":\"missing or zero tray_id\"}\n"),
        );
    };
    let primary = req.primary;
    let action_id = req.action_id.resolve(&json_scratch);
    if !primary && action_id.is_empty() {
        return (
            "400 Bad Request",
            String::from("{\"ok\":false,\"error\":\"missing action_id or primary=true\"}\n"),
        );
    }

    sync_from_live_desktop();

    let (result, native_owner) = {
        let mut guard = SYSTEM_TRAY_STATE.lock();
        let st = guard.get_or_insert_with(KernelSystemTrayState::new);
        let tray_id = TrayId(raw_tray_id);
        let res = if primary {
            st.trays.invoke_primary_action(tray_id)
        } else {
            st.trays.invoke_menu_action(tray_id, action_id)
        };
        let owner = st.native_tray_owner_for(tray_id);
        (res, owner)
    };

    match result {
        Ok(inv) => {
            // Invoke live Cranpose callbacks only after dropping SYSTEM_TRAY_STATE.
            let host_dispatched = if let Some(cranpose_owner) = native_owner {
                if inv.is_primary {
                    cranpose::menu_host::invoke_tray_action(cranpose_owner)
                } else if let Some(path) = TrayActionPath::parse(&inv.action_id) {
                    cranpose::menu_host::invoke_tray_entry(cranpose_owner, path.as_slice())
                } else {
                    false
                }
            } else {
                false
            };
            let mut out = String::with_capacity(256);
            out.push_str("{\"ok\":true,\"host_dispatched\":");
            out.push_str(if host_dispatched { "true" } else { "false" });
            out.push_str(",\"invocation\":");
            write_tray_invocation_json_into(&mut out, &inv);
            out.push_str("}\n");
            ("200 OK", out)
        }
        Err(err) => {
            let status = match err {
                TrayError::TrayNotFound(_) | TrayError::ActionNotFound(_) => "404 Not Found",
                TrayError::ActionDisabled(_) | TrayError::ForeignOwner => "403 Forbidden",
                _ => "400 Bad Request",
            };
            let mut out = String::with_capacity(64);
            write_json_error_display_strict_into(&mut out, &err);
            (status, out)
        }
    }
}

/// Returns the effective system + app-registered global hotkey table and conflict
/// diagnostics (`GET /desktop/hotkeys`).
pub fn hotkeys_json() -> String {
    sync_from_live_desktop();
    let mut guard = SYSTEM_TRAY_STATE.lock();
    let st = guard.get_or_insert_with(KernelSystemTrayState::new);

    let snapshot = st.hotkeys.snapshot();
    let conflicts = st.hotkeys.conflicts();
    let est = 96 + snapshot.len() * 256 + conflicts.len() * 224;
    let mut out = String::with_capacity(est);
    write_hotkeys_json_into(
        &mut out,
        &snapshot,
        &conflicts,
        st.hotkeys.user_overrides().len(),
    );
    out
}
