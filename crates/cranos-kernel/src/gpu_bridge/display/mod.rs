mod diagnostics;
mod guest_io;
mod modeset;
mod scanout;

pub use diagnostics::{bar1_race_selftest_json, status_json};
pub use guest_io::{
    confirm_guest_npt_unmapped, copy_frame, last_venus_present_ns, pop_guest_completion_into,
    pop_guest_completion_into_vec, quarantine_guest_npt_unmap, submit_guest_cmd, take_last_error,
};
pub(super) use modeset::DISPLAY_INVENTORY_EPOCH;
pub use modeset::{
    display_inventory_epoch, display_outputs_snapshot, request_display_mode,
    request_display_refresh, take_display_mode_result,
};
pub use scanout::present_drm_displays_if_active;
pub(super) use scanout::reset_drm_scanout_state;
