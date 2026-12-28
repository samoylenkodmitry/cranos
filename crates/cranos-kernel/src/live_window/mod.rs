//! Independent Linux sessions share a foreground viewport. Only the desktop thread
//! consumes pixels. Dropping the producer retires its input and pending frame.

mod catalog;
mod lifecycle;
mod sessions;
mod state;
mod sync_ui;
mod v2_actions;
mod v2_protocol;
mod v2_ui;

#[allow(unused_imports)]
pub(self) use catalog::*;
#[allow(unused_imports)]
pub(self) use lifecycle::*;
#[allow(unused_imports)]
pub(self) use sessions::*;
#[allow(unused_imports)]
pub(self) use state::*;
#[allow(unused_imports)]
pub(self) use sync_ui::*;
#[allow(unused_imports)]
pub(self) use v2_actions::*;
#[allow(unused_imports)]
pub(self) use v2_protocol::*;
#[allow(unused_imports)]
pub(self) use v2_ui::*;

pub use catalog::{
    ACTIVE_STRIP_H, PersonInput, bind_dedicated_guest_window_state, bind_v2_window_state, catalog,
    containers_of, dedicated_guest_window_state, deliver_link_to_running,
    deliver_open_file_to_running, deliver_open_grant_to_running, expect_kept_open,
    forget_kept_open, grant_binding, is_app_running, is_dedicated_guest_window, is_in_use,
    is_program_running, is_running, last_person_input, note_alive, note_snapshot_poll, open_notice,
    poll_open_inbox_meta, read_open_inbox_chunk, restore_catalog, running_binding_for_app,
    running_binding_for_app_and_profile, running_binding_for_app_mode, running_binding_for_profile,
    save_catalog_edit, saved_catalog, take_lost_open, take_pending_guest_raise, trusted_label,
    v2_host_id_for_state, v2_window_state,
};
pub use lifecycle::{
    ask_program_to_close, close, close_and_show_next, close_binding, decide_silent, guest_label,
    has_guest, has_shown, import_xrgb, is_closing, mark, open_after_close, poll,
    poll_pending_closes, press_guest_key, publish, publish_cpu_xrgb, publish_venus, quit,
    quit_programs, record_render, rejected, release_guest_key, send_container_ctl, silent_programs,
    sleeping, use_guest,
};
pub use sessions::{
    Lease, LiveSurfaceCapture, LiveSurfaceInfo, Running, active_binding, active_sessions_info,
    ask_to_close, capture_live_surface, comes_back_whole, common_binding, common_surface,
    container_info, continue_with, end_display, end_hidden, fixed_mode_guest, focus_live_surface,
    focus_session, focus_surface, front_window, has_common_app, hidden_pictures, is_starting,
    keeps_memory, list_live_surfaces, place_for_guest, program_picture, reveal, running, select,
    show_containers, show_program, surface, take_move_drag_request, update_surface_meta,
    window_place,
};
pub use state::{
    FocusedContainerInfo, SURFACE_META_ANSWERED, SURFACE_META_ASKS, SURFACE_META_BARE,
    SURFACE_META_LAYOUTS, SURFACE_META_PINGS, SURFACE_META_RESTORES, SURFACE_META_START_MOVE,
    SURFACE_META_WOKE, V2WindowSnapshot, has_v2_windows, is_hidden, is_hidden_instance,
    v2_launch_ids_for_binding,
};
pub use sync_ui::{GuestView, presented, status_json, subtitle, sync};
pub use v2_actions::{
    can_keep_program, can_zoom, change_modifiers, close_v2_window, closes_program,
    dismiss_grabbing_v2_popups, exit_v2_fullscreen, has_focused_fullscreen_v2_window,
    has_fullscreen_v2_window, has_grabbing_v2_popup, intercept_grabbing_popup_mouse_button,
    is_v2_window_fullscreen, pointer_v2, pointer_v2_targeted_button, pointer_v2_targeted_motion,
    pointer_v2_targeted_wheel, press_v2_key, release_v2_key, request_v2_window_close, set_v2_focus,
    set_v2_window_fullscreen, sync_v2_window_moved, sync_v2_window_resized,
    toggle_v2_window_maximize, v2_desktop_state_json,
};
pub use v2_protocol::{
    CommonGuest, activate_v2_dock_task, capture_v2_window, common_guests, common_window_ends,
    common_window_name, focus_v2_window, handle_meta_v2, handle_meta_v2_result, has_events,
    last_guest_has_own_windows, minimize_v2_windows, poll_event_v2, present_v2, purge_v2_binding,
    push_v2_event_by_host_id, raise_program, resolve_v2_focus_target, retire_v2_resize_request,
    set_v2_window_numbered_resizes, shows_guest, take_v2_move_drag_request, take_v2_pending_raise,
    v2_app_label, v2_dock_tasks, v2_host_windows_for_bridge, v2_minimized, v2_newest_commit_seq,
    v2_program_windows, v2_windows_snapshot, window_of_binding, window_of_program_mode,
};
pub use v2_ui::V2Windows;
