use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::focus_contract::{HostWindowId, is_v2_focus_eligible};

use crate::sync::SpinMutex;

use super::super::{V2_HOST_WINDOWS, shows_guest};

pub(in crate::live_window) static NEXT_V2_HOST_WINDOW_ID: AtomicU64 = AtomicU64::new(1000);
pub(in crate::live_window) static DEDICATED_GUEST_WINDOW_STATE: SpinMutex<
    Option<cranpose::WindowState>,
> = SpinMutex::new(None);
pub(in crate::live_window) static LAST_RECOVERY_UI_REV: AtomicU64 = AtomicU64::new(0);
pub(in crate::live_window) static PENDING_GUEST_RAISE: AtomicBool = AtomicBool::new(false);

/// Binds the Cranpose [`cranpose::WindowState`] of the legacy dedicated Guest window so focus,
/// move drags, and fast blits key strictly on typed identity instead of window titles.
pub fn bind_dedicated_guest_window_state(state: cranpose::WindowState) {
    *DEDICATED_GUEST_WINDOW_STATE.lock() = Some(state);
}

pub fn dedicated_guest_window_state() -> Option<cranpose::WindowState> {
    *DEDICATED_GUEST_WINDOW_STATE.lock()
}

pub fn is_dedicated_guest_window(state: cranpose::WindowState) -> bool {
    *DEDICATED_GUEST_WINDOW_STATE.lock() == Some(state)
}

/// Binds a Cranpose [`cranpose::WindowState`] directly to its authoritative v2 [`HostWindowId`].
pub fn bind_v2_window_state(host_id: HostWindowId, state: cranpose::WindowState) {
    let mut st = V2_HOST_WINDOWS.lock();
    let st = &mut *st;
    let Some(hw) = st.windows.iter_mut().find(|w| w.host_id == host_id) else {
        return;
    };
    let is_new = hw.window_state.replace(state) != Some(state);
    // Cranpose puts each new window in front. The window with the focus goes back above it.
    if is_new && is_v2_focus_eligible(hw.kind) && st.pending_raise.is_none() {
        st.pending_raise = st.focused.filter(|focused| *focused != host_id);
    }
}

/// Consumes a pending raise of the dedicated `AppId::Guest` window (for example, when explicit
/// Windows Recovery Desktop surfaces the GOP window) once its `WindowState` is mounted.
pub fn take_pending_guest_raise() -> Option<cranpose::WindowState> {
    if !PENDING_GUEST_RAISE.load(Ordering::Relaxed) || !shows_guest() {
        return None;
    }
    let ws = dedicated_guest_window_state()?;
    PENDING_GUEST_RAISE.store(false, Ordering::Relaxed);
    Some(ws)
}

/// Resolves the authoritative v2 [`HostWindowId`] for a mapped Cranpose [`cranpose::WindowState`].
pub fn v2_host_id_for_state(state: cranpose::WindowState) -> Option<HostWindowId> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let st = V2_HOST_WINDOWS.lock();
    st.windows
        .iter()
        .find(|w| rec_binding != Some(w.binding) && w.window_state == Some(state))
        .map(|w| w.host_id)
}

/// Resolves the bound Cranpose [`cranpose::WindowState`] for a mapped v2 [`HostWindowId`].
pub fn v2_window_state(host_id: HostWindowId) -> Option<cranpose::WindowState> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let st = V2_HOST_WINDOWS.lock();
    st.windows
        .iter()
        .find(|w| rec_binding != Some(w.binding) && w.host_id == host_id)
        .and_then(|w| w.window_state)
}
