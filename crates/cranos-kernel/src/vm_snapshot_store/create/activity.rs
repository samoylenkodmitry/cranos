use alloc::vec::Vec;

use cranos_runtime::snapshot_store_init::{CreateActivity, CreatePacer, GuestSample};

use super::state::set_activity;

#[cfg(not(test))]
pub(in super::super) fn guest_samples() -> Vec<GuestSample> {
    let running = crate::live_window::running();
    let mut out = Vec::with_capacity(running.len());
    for g in running {
        out.push(GuestSample {
            id: (g.id.surface, g.id.instance),
            open: g.open,
        });
    }
    out
}

#[cfg(test)]
pub(in super::super) fn guest_samples() -> Vec<GuestSample> {
    crate::guest_samples()
}

#[cfg(not(test))]
fn other_guest_running() -> bool {
    crate::svm_uefi::is_running() || crate::svm::has_active_vr_guest()
}

#[cfg(test)]
fn other_guest_running() -> bool {
    false
}

#[cfg(not(test))]
pub(in super::super) fn file_transfer_busy() -> bool {
    crate::file_ops::is_busy()
}

#[cfg(test)]
pub(in super::super) fn file_transfer_busy() -> bool {
    false
}

#[cfg(not(test))]
pub(super) fn session_is_ending() -> bool {
    crate::session_end::is_active()
}

#[cfg(test)]
pub(super) fn session_is_ending() -> bool {
    false
}

pub(in super::super) fn is_ending() -> bool {
    session_is_ending() || crate::storage_bridge::is_last_eject_active()
}

pub(super) fn sample_activity_into(
    pacer: &mut CreatePacer,
    now_ns: u64,
    guests: &mut Vec<GuestSample>,
) -> CreateActivity {
    guests.clear();
    guests.extend(guest_samples());
    let activity = pacer.classify(
        guests,
        other_guest_running(),
        file_transfer_busy(),
        session_is_ending(),
        now_ns,
    );
    set_activity(activity);
    activity
}
