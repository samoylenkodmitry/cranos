use super::super::*;
use cranos_runtime::focus_contract::{HostWindowId, WindowKind};
use cranos_runtime::guest_keyboard::{Event, GuestKey, GuestKeyboard};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::resolve_blocking_modal_nodes;
use cranos_runtime::surface::FOCUS;

/// Updates v2 shell focus to `next` (or blurs previous v2 focus when `next` is `None`),
/// always redirecting through any active blocking modal chain. A window in the dock never takes
/// the focus. [`activate_v2_dock_task`] brings it back first.
pub fn set_v2_focus(next: Option<HostWindowId>) {
    let (prev, effective_next) = {
        let mut st = V2_HOST_WINDOWS.lock();
        let resolved = next.and_then(|hid| {
            if !st.windows.iter().any(|w| w.host_id == hid) {
                return None;
            }
            Some(with_v2_focus_nodes(&st.windows, None, |nodes| {
                resolve_blocking_modal_nodes(nodes, hid)
            }))
        });
        if st
            .windows
            .iter()
            .any(|w| resolved == Some(w.host_id) && w.minimized)
        {
            return;
        }
        if st.focused == resolved {
            if let (Some(req), Some(eff)) = (next, resolved)
                && eff != req
            {
                st.pending_raise = Some(eff);
            }
            return;
        }
        let old = st.focused;
        if let Some(hid) = resolved {
            if let Some(pos) = st.windows.iter().position(|w| w.host_id == hid) {
                if !matches!(st.windows[pos].kind, WindowKind::Tooltip) {
                    let w = st.windows.remove(pos);
                    st.windows.push(w);
                    st.focused = Some(hid);
                    if next != Some(hid) {
                        st.pending_raise = Some(hid);
                    }
                } else {
                    return;
                }
            } else {
                st.focused = None;
            }
        } else {
            st.focused = None;
        }
        let touched_fs = st
            .windows
            .iter()
            .any(|w| w.fullscreen && (Some(w.host_id) == old || Some(w.host_id) == st.focused));
        if touched_fs {
            st.layout_rev = st.layout_rev.wrapping_add(1);
        }
        (old, st.focused)
    };
    if let Some(old_id) = prev
        && Some(old_id) != effective_next
    {
        let _ = push_v2_event_by_host_id(old_id, FOCUS, 0, 0, 0);
    }
    if let Some(new_id) = effective_next {
        let _ = focus_v2_window(new_id);
    }
}

/// Sends the release of a key to a specific v2 [`HostWindowId`]. The number is from [`GuestKey::id`].
pub fn release_v2_key(host_id: HostWindowId, key: u32) -> bool {
    v2_key(host_id, false, |keys| keys.release(key))
}

/// Routes the press of a key directly to v2 window `host_id`.
pub fn press_v2_key(host_id: HostWindowId, key: &GuestKey) -> bool {
    v2_key(host_id, true, |keys| keys.press(key))
}

pub(super) fn v2_key(
    host_id: HostWindowId,
    pressed: bool,
    change: impl FnOnce(&mut GuestKeyboard) -> Vec<Event>,
) -> bool {
    let mut slot = windows();
    let Some(w) = slot
        .items
        .iter_mut()
        .find(|w| w.v2.by_host_id(host_id).is_some())
    else {
        return false;
    };
    if pressed {
        w.note_person(Some(host_id));
    }
    let events = change(&mut w.v2_keys);
    let wake = !events.is_empty();
    w.push_v2_keys(host_id, events);
    drop(slot);
    if wake {
        wake_guests();
    }
    true
}

/// Tells the guest about a change of Shift, Ctrl or Alt, see [`GuestKeyboard::hold`]. During a `drag` the
/// guest in front gets each change.
pub fn change_modifiers(drag: bool) {
    let held = crate::input::held_modifiers();
    let focused = V2_HOST_WINDOWS.lock().focused;
    if let Some(host_id) = focused {
        v2_key(host_id, false, |keys| keys.hold(held, drag));
    }
    let mut wake = false;
    for w in &mut windows().items {
        wake |= w.hold_modifiers(drag && w.focused && focused.is_none());
    }
    if wake {
        wake_guests();
    }
}
