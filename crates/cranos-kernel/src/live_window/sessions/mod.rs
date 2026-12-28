mod lease;
mod metadata;
mod surfaces;
mod windows_impl;

pub use lease::{Lease, end_hidden, hidden_pictures, reveal};
pub(super) use metadata::windows_of;
pub use metadata::{
    Running, active_binding, active_sessions_info, ask_to_close, comes_back_whole, common_binding,
    common_surface, container_info, end_display, fixed_mode_guest, front_window, is_starting,
    keeps_memory, program_picture, running, surface, take_move_drag_request, update_surface_meta,
    window_place,
};
pub use surfaces::{
    LiveSurfaceCapture, LiveSurfaceInfo, capture_live_surface, continue_with, focus_live_surface,
    focus_session, focus_surface, has_common_app, list_live_surfaces, select, show_containers,
    show_program,
};
pub use windows_impl::place_for_guest;
pub(super) use windows_impl::windows;
