// Live guest window state, Wire ABI v2 host window table, focus helpers, and public snapshot types.

mod surface_meta;
mod v2_table;
mod v2_window;
mod windows;

pub use surface_meta::{
    FocusedContainerInfo, SURFACE_META_ANSWERED, SURFACE_META_ASKS, SURFACE_META_BARE,
    SURFACE_META_LAYOUTS, SURFACE_META_PINGS, SURFACE_META_RESTORES, SURFACE_META_START_MOVE,
    SURFACE_META_WOKE, V2WindowSnapshot,
};
pub(super) use v2_table::{
    GRAB_DISMISS_GATE, GRAB_DISMISS_GATE_VR_TARGETED, V2_HOST_WINDOWS, V2HostWindowsState,
    fill_v2_focus_nodes_into, fill_v2_window_entries_into, with_v2_focus_nodes,
};
pub use v2_table::{has_v2_windows, v2_launch_ids_for_binding};
pub(super) use v2_window::{USUAL_SIZE, V2HostWindow};
pub(super) use windows::{Asks, HIDDEN, WINDOWS, Window, Windows};
pub use windows::{is_hidden, is_hidden_instance};
