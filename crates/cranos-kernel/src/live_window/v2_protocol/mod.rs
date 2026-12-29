mod common_window;
mod dock_focus;
mod hypercalls;
mod snapshot;

pub(super) use common_window::resolve_v2_window_app_label_into;
pub use common_window::{
    CommonGuest, common_guests, common_window_ends, common_window_name, last_guest_has_own_windows,
    shows_guest, v2_app_label, v2_host_windows_for_bridge, v2_program_windows, window_of_binding,
    window_of_program_mode,
};
pub use dock_focus::{
    activate_v2_dock_task, minimize_v2_windows, raise_program, resolve_v2_focus_target,
    take_v2_pending_raise, v2_dock_tasks, v2_minimized,
};
pub(super) use hypercalls::apply_v2_state_requests;
pub use hypercalls::{
    focus_v2_window, handle_meta_v2, handle_meta_v2_result, has_events, poll_event_v2, present_v2,
    push_v2_event_by_host_id, retire_v2_resize_request, set_v2_window_numbered_resizes,
    take_v2_move_drag_request, v2_newest_commit_seq,
};
pub(super) use snapshot::{FrameToBuild, V2_SYNC_SCRATCH, v2_windows_snapshot_into};
pub use snapshot::{capture_v2_window, purge_v2_binding, v2_windows_snapshot};
