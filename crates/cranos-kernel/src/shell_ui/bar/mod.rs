//! Top menu bar titles, status pills, and host system-tray icons.

mod indicators;
mod status;
mod titles;

pub(super) use indicators::{link_symbol, model_activity};
pub use titles::MenuBar;
pub(super) use titles::{bar_slots, slot_is_open};
