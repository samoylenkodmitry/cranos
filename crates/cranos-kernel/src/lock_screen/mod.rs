//! The lock screen: its files, its picture and its keys.
//!
//! [`cranos_runtime::lock`] holds the rules. The screen is a second user interface over the whole
//! picture, so the desktop draws nothing while it is open. Keys and clicks from the network stop before
//! the input queue.

mod cover;
mod state;
mod ui;

pub use cover::{Cover, covers_desktop};
pub use cranos_runtime::lock::Task;
pub use state::{has_password, is_locked, is_shown, lock, open, restore, work};
