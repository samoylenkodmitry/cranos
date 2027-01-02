use alloc::string::String;

use cranos_runtime::close_wait::{Order, SaveOrder, cannot_save_text};
use cranos_runtime::home_mark::Save;
use cranos_runtime::surface::Binding;
use cranos_runtime::vm_snapshot::{SNAP_ASKS_FOR_CARD, SNAPSHOT_GOES_ON, SNAPSHOT_KEEPS_CARD};

pub(super) fn order(save: Save) -> bool {
    give(
        save.surface,
        if save.exit_after {
            Order::SaveAndEnd
        } else {
            Order::Checkpoint
        },
    )
}

/// Tells the program to write its files and to end. CranOS keeps no copy of its memory.
pub fn write_files(surface: u64) -> bool {
    give(surface, Order::WriteAndEnd)
}

fn give(surface: u64, order: Order) -> bool {
    crate::svm_smp::give_order(surface, order) || crate::svm::give_order(surface, order)
}

pub fn save_order(surface: u64) -> Option<&'static SaveOrder> {
    crate::svm_smp::save_order(surface).or_else(|| crate::svm::save_order(surface))
}

fn has_place(surface: u64) -> bool {
    let takes = crate::kept_cards::takes_prepared();
    if !takes {
        crate::prepare::note_no_place(surface);
    }
    takes
}

/// Answers [`cranos_runtime::vm_snapshot::HC_SNAPSHOT_POLL`]. A guest asks for its order, or it reports
/// that it cannot save. Its programs then go on, and [`crate::live_window::poll_pending_closes`] asks
/// them to close. So a program can show its question about unsaved work.
pub fn guest_asks(
    id: Option<Binding>,
    order: Option<&SaveOrder>,
    reason: u64,
    process: u64,
) -> u64 {
    if let Some(id) = id {
        crate::live_window::note_snapshot_poll(id);
    }
    let Some(order) = order else { return 0 };
    if reason == SNAP_ASKS_FOR_CARD {
        // The card does not survive the end of the session.
        let stays = order.ends_with_copy()
            && !crate::session_end::is_active()
            && id.is_some_and(|id| {
                crate::gpu_bridge::parking::may_keep(id)
                    && (!crate::live_window::is_hidden(id.surface) || has_place(id.surface))
            });
        return if stays { SNAPSHOT_KEEPS_CARD } else { 0 };
    }
    if reason == 0 && id.is_some_and(|id| crate::zygote_bridge::saved(id).is_err()) {
        // The order waits until the table of the group has all its programs.
        return 0;
    }
    if reason == 0 || !order.refuse() {
        return order.take();
    }
    let label = id.map_or_else(String::new, crate::live_window::guest_label);
    crate::kprintln!("[close] {}", cannot_save_text(&label, process));
    SNAPSHOT_GOES_ON
}
