//! Generated button apps. The Linux workspace is disposable. The active ELF
//! and clock belong to the desktop and survive a new build or model unload.

mod app;
mod build;
mod storage;
mod ui;

pub use build::{action_with_input, dispatch, entries, install, prepare};
pub use storage::{checkpoint, poll, restore, revision};
pub use ui::{Launcher, Windows, surface_of, window_state};
