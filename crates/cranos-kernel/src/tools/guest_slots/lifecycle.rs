use alloc::string::String;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::format_vm_exec_cancelled;

use crate::mem;

use super::slots::{APP_SLOTS, guests};

pub fn stop_build() {
    let mut guests = guests();
    if let Some(id) = guests.build.running_id() {
        guests.build.cancel(id, || cancelled(id));
    }
}

/// Ends the guests that prepare an image in the background. They hold nothing for the person.
pub fn stop_background_guests() {
    let mut shown = [0u64; APP_SLOTS];
    let mut shown_len = 0usize;
    for g in crate::live_window::running() {
        if shown_len < shown.len() {
            shown[shown_len] = g.id.instance;
            shown_len += 1;
        }
    }
    let shown = &shown[..shown_len];
    for slot in &mut guests().apps {
        // [`crate::prepare`] ends its guest in order.
        if let Some(id) = slot
            .running_id()
            .filter(|id| !shown.contains(id) && !crate::live_window::is_hidden_instance(*id))
        {
            slot.cancel(id, || ());
        }
    }
}

pub fn cancel_build(id: u64) {
    guests().build.cancel(id, || cancelled(id));
}

pub fn close_guest(id: u64, application: bool) {
    if application {
        for slot in &mut guests().apps {
            if slot.cancel(id, || ()) {
                break;
            }
        }
    } else {
        cancel_build(id);
    }
}

pub(in super::super) fn cancelled(id: u64) -> (String, String) {
    format_vm_exec_cancelled(id, mem::vm_arena_used_bytes())
}

/// The text for the person when `answer` of [`crate::tools::start_guest`] is an error.
pub fn start_error(entry: Option<usize>, answer: &str) -> Option<String> {
    let reason = answer.strip_prefix("error:")?;
    let cat = entry.map(|_| crate::live_window::catalog());
    let label = entry
        .and_then(|index| cat.as_deref()?.get(index))
        .map_or("", |e| e.label.as_str());
    let text = cranos_runtime::user_message::did_not_start(label, reason);
    crate::kprintln!("[guest-app] {text}");
    Some(text)
}
