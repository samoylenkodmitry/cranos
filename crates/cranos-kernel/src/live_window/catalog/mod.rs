// Linux container catalog, Cranpose window-state bindings, and guest open-file inbox delivery.

mod delivery;
mod entries;
mod inbox;
mod window_state;

pub use delivery::{
    deliver_link_to_running, deliver_open_file_to_running, deliver_open_grant_to_running,
    grant_binding,
};
pub use entries::{
    ACTIVE_STRIP_H, catalog, containers_of, is_app_running, is_in_use, is_program_running,
    is_running, restore_catalog, running_binding_for_app, running_binding_for_app_and_profile,
    running_binding_for_app_mode, running_binding_for_profile, save_catalog_edit, saved_catalog,
    trusted_label,
};
pub(super) use inbox::{OpenInboxItem, wake_guests};
pub use inbox::{
    PersonInput, expect_kept_open, forget_kept_open, last_person_input, note_alive,
    note_snapshot_poll, open_notice, poll_open_inbox_meta, read_open_inbox_chunk, take_lost_open,
};
pub(super) use window_state::{
    DEDICATED_GUEST_WINDOW_STATE, LAST_RECOVERY_UI_REV, NEXT_V2_HOST_WINDOW_ID, PENDING_GUEST_RAISE,
};
pub use window_state::{
    bind_dedicated_guest_window_state, bind_v2_window_state, dedicated_guest_window_state,
    is_dedicated_guest_window, take_pending_guest_raise, v2_host_id_for_state, v2_window_state,
};
