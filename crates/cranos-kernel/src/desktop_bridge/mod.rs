//! In-kernel bare-metal Host Desktop provider for CranOS's native CranVR host.
//!
//! Exposes CranOS's own desktop (`fb.rs` double-buffered completed snapshots), generation-checked
//! native + live-guest windows (`desktop/`, `live_window/`), safe input injection (`input.rs`),
//! catalog launch/close actions, and desktop toast notifications directly in-process to
//! `cranos-kernel`. No Linux VM or game guest receives host desktop capture or input authority.

mod bsp_sync;
mod capture;
mod catalog;
mod input_inject;
mod state;

pub use bsp_sync::sync_on_bsp;
pub use capture::{capture_display, capture_window};
pub use catalog::{run_catalog_action, run_local_catalog_action};
pub use input_inject::{
    inject_key, inject_key_text, inject_mouse, inject_window_pointer, release_inputs,
    release_window_pointer,
};
pub use state::{
    CapturedFrameMeta, DesktopStateView, focus_local_window, focus_window, grant_host_desktop,
    local_catalog, local_windows, revoke_host_desktop, show_host_toast, state_snapshot,
    status_json,
};
