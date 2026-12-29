//! Launch installed processes. A detached process retains its private pages.
//! Its channel and image belong to one attachment only.

mod app;
mod documents;
mod host;
mod windows;

pub use app::revision;
pub use host::{dispatch, entries, metrics, poll, restore, shown, surface_of, window_state};
pub use windows::Windows;
