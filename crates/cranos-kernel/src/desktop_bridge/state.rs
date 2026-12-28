use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::desktop_host_openai_hotpath::truncate_utf8_chars_slice;
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::host_desktop::{
    BridgeStatus, CatalogItem, DesktopPixelFormat, HostDesktopPolicy, MAX_NOTIFY_BYTES,
    TrackedWindow, WindowIdentity,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    DesktopBridgeStatusView, write_desktop_bridge_status_json_into,
};
use cranos_runtime::surface::Binding;

use crate::desktop::{ALL_APPS, AppId};
use crate::fb;
use crate::live_window;
use crate::sync::SpinMutex;
use crate::ui::UiAction;

use super::input_inject::emit_input_actions;

const MAX_PENDING_ACTIONS: usize = 32;

/// Metadata for a captured bare-metal desktop or isolated window snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturedFrameMeta {
    pub content_seq: u64,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub pixel_format: DesktopPixelFormat,
    pub cursor_in_video: bool,
    pub byte_len: usize,
}

/// Snapshot of CranOS's bare-metal desktop geometry, windows, and app catalog.
#[derive(Clone, Debug)]
pub struct DesktopStateView {
    pub width: u32,
    pub height: u32,
    pub layout_gen: u64,
    pub windows: Vec<TrackedWindow>,
}

pub(super) enum PendingBridgeAction {
    FocusNative { app: AppId, open_gen: u64 },
    FocusLiveSurface(Binding),
    CloseLiveSurface(Binding),
    Ui(UiAction),
    Toast(String),
}

pub(super) struct BridgeState {
    pub(super) policy: HostDesktopPolicy,
    pub(super) catalog: Vec<CatalogItem>,
    pub(super) pending: Vec<PendingBridgeAction>,
    pub(super) snapshots_served: u64,
    pub(super) snapshots_unchanged: u64,
    pub(super) denied_calls: u64,
    pub(super) mouse_packets: u64,
    pub(super) mouse_button_downs: u64,
    pub(super) mouse_button_ups: u64,
    pub(super) last_buttons: u8,
}

impl BridgeState {
    const fn new() -> Self {
        Self {
            policy: HostDesktopPolicy::new(),
            catalog: Vec::new(),
            pending: Vec::new(),
            snapshots_served: 0,
            snapshots_unchanged: 0,
            denied_calls: 0,
            mouse_packets: 0,
            mouse_button_downs: 0,
            mouse_button_ups: 0,
            last_buttons: 0,
        }
    }

    pub(super) fn grants(&self, grant_id: u64) -> bool {
        !crate::lock_screen::is_shown() && self.policy.is_grant_valid(grant_id)
    }

    pub(super) fn push_pending(&mut self, action: PendingBridgeAction) {
        if self.pending.len() < MAX_PENDING_ACTIONS {
            self.pending.push(action);
            PENDING_HINT.store(true, Ordering::Release);
        }
    }
}

pub(super) static BRIDGE: SpinMutex<BridgeState> = SpinMutex::new(BridgeState::new());
pub(super) static GRANT_ACTIVE_HINT: AtomicBool = AtomicBool::new(false);
pub(super) static PENDING_HINT: AtomicBool = AtomicBool::new(false);

/// Grants bare-metal host desktop capture and input access under a fresh monotonic grant ID,
/// enabling double-buffered completed snapshot publication.
pub fn grant_host_desktop() -> u64 {
    let (grant_id, releases) = {
        let mut st = BRIDGE.lock();
        st.policy.grant()
    };
    emit_input_actions(&releases);
    GRANT_ACTIVE_HINT.store(true, Ordering::Release);
    fb::set_desktop_snapshot_enabled(true);
    fb::sync_initial_desktop_snapshot_on_bsp();
    crate::kprintln!("[desktop-bridge] granted bare-metal desktop session (grant_id={grant_id})");
    grant_id
}

/// Revokes host desktop capture and input access immediately, releasing any held mouse buttons
/// or modifier keys and disabling snapshot publication copies.
pub fn revoke_host_desktop() {
    let (was_active, releases) = {
        let mut st = BRIDGE.lock();
        let active = st.policy.is_active();
        let rel = st.policy.revoke();
        st.pending.clear();
        (active, rel)
    };
    GRANT_ACTIVE_HINT.store(false, Ordering::Release);
    fb::set_desktop_snapshot_enabled(false);
    emit_input_actions(&releases);
    if was_active {
        crate::kprintln!("[desktop-bridge] revoked bare-metal desktop session");
    }
}

/// Diagnostic JSON status for `/vr/desktop/status`.
pub fn status_json() -> String {
    let st = BRIDGE.lock();
    let grant = st.policy.active_grant().unwrap_or(0);
    let cursor = fb::cursor_snapshot();
    let view = DesktopBridgeStatusView {
        granted: grant != 0,
        grant_id: grant,
        content_seq: fb::content_seq(),
        cursor_seq: cursor.seq,
        windows: st.policy.windows().len(),
        snapshots_served: st.snapshots_served,
        snapshots_unchanged: st.snapshots_unchanged,
        denied_calls: st.denied_calls,
        mouse_packets: st.mouse_packets,
        mouse_button_downs: st.mouse_button_downs,
        mouse_button_ups: st.mouse_button_ups,
        last_buttons: st.last_buttons,
    };
    let mut out = String::with_capacity(280);
    write_desktop_bridge_status_json_into(&mut out, &view);
    out
}

/// Returns the current desktop state, windows, cursor, and app catalog for an active grant.
pub fn state_snapshot(grant_id: u64) -> Result<DesktopStateView, BridgeStatus> {
    let mut st = BRIDGE.lock();
    if !st.grants(grant_id) {
        st.denied_calls = st.denied_calls.wrapping_add(1);
        return Err(BridgeStatus::Denied);
    }
    let (width, height) = fb::screen_dims();
    Ok(DesktopStateView {
        width,
        height,
        layout_gen: st.policy.layout_gen(),
        windows: st.policy.windows().to_vec(),
    })
}

/// Focuses a generation-checked native CranOS or live guest window; rejects stale IDs.
pub fn focus_window(grant_id: u64, window_id: u32) -> Result<(), BridgeStatus> {
    let identity = {
        let mut st = BRIDGE.lock();
        if !st.grants(grant_id) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
            return Err(BridgeStatus::Denied);
        }
        st.policy
            .resolve_window(window_id)
            .map(|w| w.identity)
            .ok_or(BridgeStatus::StaleWindow)?
    };
    match identity {
        WindowIdentity::LiveSurface(binding) => {
            if live_window::focus_live_surface(binding) {
                BRIDGE
                    .lock()
                    .push_pending(PendingBridgeAction::Ui(UiAction::WinOpen(AppId::Guest)));
                Ok(())
            } else {
                Err(BridgeStatus::StaleWindow)
            }
        }
        WindowIdentity::HostWindow(host_id) => choose_guest_window(host_id),
        WindowIdentity::Native {
            app_index,
            open_gen,
        } => {
            let Some(&app) = ALL_APPS.get(app_index as usize) else {
                return Err(BridgeStatus::StaleWindow);
            };
            BRIDGE
                .lock()
                .push_pending(PendingBridgeAction::FocusNative { app, open_gen });
            Ok(())
        }
    }
}

fn choose_guest_window(host_id: HostWindowId) -> Result<(), BridgeStatus> {
    if live_window::resolve_v2_focus_target(host_id).is_none() {
        return Err(BridgeStatus::StaleWindow);
    }
    BRIDGE
        .lock()
        .push_pending(PendingBridgeAction::Ui(UiAction::FocusV2Window(host_id)));
    Ok(())
}

/// Returns an owned copy of the current desktop app & container catalog for local desktop UIs.
pub fn local_catalog() -> Vec<CatalogItem> {
    BRIDGE.lock().catalog.clone()
}

/// Returns an owned copy of currently tracked host windows for local VR menu & lift-out UIs.
pub fn local_windows() -> Vec<TrackedWindow> {
    BRIDGE.lock().policy.windows().to_vec()
}

/// Focuses a tracked window by ID from the local CranVR desktop UI (no external grant required).
pub fn focus_local_window(window_id: u32) -> Result<(), BridgeStatus> {
    let identity = {
        let st = BRIDGE.lock();
        st.policy
            .resolve_window(window_id)
            .map(|w| w.identity)
            .ok_or(BridgeStatus::StaleWindow)?
    };
    match identity {
        WindowIdentity::Native {
            app_index,
            open_gen,
        } => {
            let Some(&app) = ALL_APPS.get(app_index as usize) else {
                return Err(BridgeStatus::StaleWindow);
            };
            BRIDGE
                .lock()
                .push_pending(PendingBridgeAction::FocusNative { app, open_gen });
            Ok(())
        }
        WindowIdentity::LiveSurface(binding) => {
            if live_window::focus_live_surface(binding) {
                BRIDGE
                    .lock()
                    .push_pending(PendingBridgeAction::Ui(UiAction::WinOpen(AppId::Guest)));
                Ok(())
            } else {
                Err(BridgeStatus::StaleWindow)
            }
        }
        WindowIdentity::HostWindow(host_id) => choose_guest_window(host_id),
    }
}

/// Shows a short toast banner on the CranOS desktop (usable before a session grant exists,
/// such as displaying a 6-digit CranVR pairing approval code).
pub fn show_host_toast(message: &str) {
    if message.is_empty() {
        return;
    }
    let truncated = String::from(truncate_utf8_chars_slice(message, MAX_NOTIFY_BYTES));
    BRIDGE
        .lock()
        .push_pending(PendingBridgeAction::Toast(truncated));
}

/// Shows a short toast banner on the CranOS desktop.
#[expect(dead_code)]
pub fn notify(grant_id: u64, message: &str) -> Result<(), BridgeStatus> {
    if message.is_empty() || message.len() > MAX_NOTIFY_BYTES {
        return Err(BridgeStatus::Invalid);
    }
    let mut st = BRIDGE.lock();
    if !st.policy.is_grant_valid(grant_id) {
        st.denied_calls = st.denied_calls.wrapping_add(1);
        return Err(BridgeStatus::Denied);
    }
    st.push_pending(PendingBridgeAction::Toast(String::from(message)));
    Ok(())
}
