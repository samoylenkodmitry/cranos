mod actions;
mod apps;
mod state;
mod tool;
mod tool_ops;
mod windows;

pub use actions::invoke_action_by_id;
#[cfg(feature = "wgpu-custom")]
pub(super) use apps::ensure_app_registered;
pub use apps::{active_app_name, select_app};
pub(super) use apps::{
    format_preview_err, reset_app_state, sanitize_name, sync_instance_snapshot, sync_live_snapshot,
    undo_app,
};
pub(super) use state::{
    APP_DIR_PREFIX, APP_EXT, HAS_ACTIVE_ANIMS, HAS_PERIODIC_TIMERS, MANAGER, NEEDS_RECOMPOSE,
    WINDOW_REV, now_ms, persist_to_ram,
};
pub use state::{has_active_animations, take_needs_recompose, view_revision};
pub use tool::{ToolCall, handle_tool};
pub(super) use windows::bind_window;
pub use windows::{dispatch, entries, surface_of, window_state};
