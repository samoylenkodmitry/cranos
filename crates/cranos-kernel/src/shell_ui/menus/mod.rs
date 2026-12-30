//! Popover dispatcher and system, application, window, container, desktop, and host-app menus.

mod container;
mod edit;
mod host;
mod popovers;
mod system;
mod window;

pub use popovers::Popovers;
pub use system::{quit, quit_guest, shortcut, window_name};
