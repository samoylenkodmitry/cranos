//! Bare-metal floating and tiling window manager state for the CranOS Desktop Environment.
//!
//! Manages 7 built-in applications (`Chat`, `Kiwix`, `Files`, `Web`, `Models`, `Triage`,
//! `Terminal`), Z-order focus, titlebar drag-to-move, double-click maximize/restore,
//! bottom-right corner resize, automatic master-stack tiling, popovers, and active text
//! input routing. Zero hotkey memorization required.

mod apps;
mod fs_browse;
mod json;
mod state;
mod terminal;
mod windows;

pub use cranos_ui_host::desktop::{
    ALL_APPS, APP_COUNT, AppId, DOCK_AREA_H, EDITOR_TEMPLATES, InputTarget, LayoutMode, MIN_WIN_H,
    MIN_WIN_W, SYSTEM_APPS, SnapZone, TITLE_BAR_H, TOOL_APPS, TOP_BAR_H, TerminalUiState, WinRect,
};

pub use apps::{EditorUiState, KiwixUiState, WebUiState};
pub(crate) use fs_browse::normalize_ext4_vol_path;
pub use fs_browse::{
    is_any_dir, list_any_dir, parent_dir, read_any_bytes, read_any_text, read_disk_bytes,
    sort_dir_entries,
};
pub use json::format_desktop_state_json;
pub use state::{ChoiceMenu, DesktopState};
pub use terminal::{exec_terminal, exec_terminal_later, is_async_terminal_command};
