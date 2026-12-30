use cranos_runtime::linux_app;

use crate::cpu;

use super::super::metadata::end_display;
use super::super::windows_impl::windows;

/// A person wants a guest that started without one, for the program `entry`. Returns false when it ended before.
pub fn reveal(surface: u64, entry: &linux_app::Entry) -> bool {
    let mut slots = windows();
    let Some(at) = slots
        .hidden
        .iter()
        .position(|w| w.channel.id.surface == surface)
    else {
        return false;
    };
    let mut window = slots.hidden.remove(at);
    slots.publish_hidden();
    window.alive_ns = cpu::now_nanos();
    let (id, title) = (window.channel.id, window.shared_title.clone());
    slots.items.push(window);
    let last = slots.items.len() - 1;
    slots.bring_to_front(last);
    drop(slots);
    let label = title.unwrap_or_else(|| entry.label.clone());
    crate::clipboard::register_container(id, label, entry.clipboard_policy);
    true
}

/// The number of pictures of a guest without a person, 0 without an open window. `None`: it has ended, or
/// a person has it now.
pub fn hidden_pictures(surface: u64) -> Option<u64> {
    let slots = windows();
    let window = slots
        .hidden
        .iter()
        .find(|w| w.channel.id.surface == surface)?;
    Some(if window.is_open() {
        window.pictures_drawn()
    } else {
        0
    })
}

/// Tells the program of a hidden guest to end. Returns false when it takes no such request.
pub fn end_hidden(surface: u64) -> bool {
    let id = windows()
        .hidden
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .map(|w| w.channel.id);
    id.is_some_and(|id| crate::zygote_bridge::request_shutdown(id) || end_display(id))
}
