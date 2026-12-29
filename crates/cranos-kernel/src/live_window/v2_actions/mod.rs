mod desktop_json;
mod focus_keys;
mod geometry;
mod pointer;

pub use desktop_json::v2_desktop_state_json;
pub use focus_keys::{change_modifiers, press_v2_key, release_v2_key, set_v2_focus};
pub use geometry::{
    can_keep_program, can_zoom, close_v2_window, closes_program, exit_v2_fullscreen,
    has_focused_fullscreen_v2_window, has_fullscreen_v2_window, is_v2_window_fullscreen,
    request_v2_window_close, set_v2_window_fullscreen, sync_v2_window_moved,
    sync_v2_window_resized, toggle_v2_window_maximize,
};
pub(super) use geometry::{restore_window_from_fullscreen, v2_state_flags};
pub use pointer::{
    dismiss_grabbing_v2_popups, has_grabbing_v2_popup, intercept_grabbing_popup_mouse_button,
    pointer_v2, pointer_v2_targeted_button, pointer_v2_targeted_motion, pointer_v2_targeted_wheel,
};
