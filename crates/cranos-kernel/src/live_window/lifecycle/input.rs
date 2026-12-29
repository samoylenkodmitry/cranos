use crate::cpu;
use crate::desktop::{AppId, DesktopState};
use crate::live_window::{V2_HOST_WINDOWS, is_dedicated_guest_window, wake_guests, windows};
use cranos_runtime::guest_keyboard::{Event, GuestKey, GuestKeyboard, GuestLayouts};
use cranos_runtime::surface::{Binding, CTL};

pub(in crate::live_window) fn focused(d: &DesktopState) -> bool {
    d.is_focused(AppId::Guest) && !d.has_popover()
}

pub(in crate::live_window) fn in_front(ui: &crate::cranpose_host::CranposeHost) -> bool {
    let top = ui.top_normal_window().and_then(|(_, state)| state);
    top.is_some_and(is_dedicated_guest_window) && V2_HOST_WINDOWS.lock().pending_raise.is_none()
}

/// Sends an in-container control event (`CTL = 8`) to relaunch an app (`app_idx_1based = 0` for
/// primary or `1..=N` for sorted `/mnt/apps/*.sh`) or cycle windows (`cycle_window = true`).
pub fn send_container_ctl(binding: Binding, app_idx_1based: u32, cycle_window: bool) {
    let mut slot = windows();
    let Some(w) = slot.find(binding) else {
        return;
    };
    let now = cpu::now_nanos();
    w.channel
        .push(binding, CTL, app_idx_1based, u32::from(cycle_window), now);
    drop(slot);
    wake_guests();
}

/// Sends the press of a key to the guest in front.
pub fn press_guest_key(d: &DesktopState, key: &GuestKey) -> bool {
    focused(d) && guest_key(true, |keys| keys.press(key))
}

/// Sends the release of a key to the guest in front. The number is from [`GuestKey::id`].
pub fn release_guest_key(key: u32) -> bool {
    guest_key(false, |keys| keys.release(key))
}

fn guest_key(pressed: bool, change: impl FnOnce(&mut GuestKeyboard) -> Vec<Event>) -> bool {
    let mut slot = windows();
    if slot.menu {
        return false;
    }
    // CRNW input requires an explicit /remote/input command.
    let Some(w) = slot.common_mut().filter(|w| w.channel.id.instance != 0) else {
        return false;
    };
    if pressed {
        w.note_person(None);
    }
    let (id, now) = (w.channel.id, cpu::now_nanos());
    for (kind, a, b) in change(&mut w.keys) {
        w.channel.push(id, kind, a, b, now);
    }
    drop(slot);
    wake_guests();
    true
}

/// An open guest takes its keys in this way.
pub fn has_guest(layouts: GuestLayouts) -> bool {
    windows().items.iter().any(|w| {
        let shown = w.front.is_some() || !w.v2.windows().is_empty();
        shown && w.channel.id.instance != 0 && w.keys.kind() == layouts
    })
}
