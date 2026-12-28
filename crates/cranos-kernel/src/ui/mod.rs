//! Root of the desktop: state, actions, the windows of the built-in apps and the launcher.
//!
//! `shell_ui` has the menu bar, the menus, the Control Center, the notifications and the dock.

mod app;
mod fingerprint;
mod shared;
mod types;

pub use app::CranosApp;
pub use shared::{UiHandle, UiShared};
pub use types::{
    ChatMessage, ContainerEditorDraft, ModelLoadProgress, SystemSummary, UiAction, WifiUiSnapshot,
};
