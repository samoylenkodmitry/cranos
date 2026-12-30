//! Desktop-only selection. The process ABI cannot name a source, receiver or
//! volume. Recheck both runs and the displayed choice before applying a click.

mod actions;
mod dialog;
mod panel;
mod picker;

pub(super) use panel::{Panel, open, poll};
pub(super) use picker::Picker;
