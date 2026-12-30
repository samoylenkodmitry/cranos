//! Session-end confirmation dialog and clipboard history approval panel.

mod clipboard;
mod end_dialog;

pub(super) use clipboard::ClipboardPanel;
pub(super) use end_dialog::{EndDialog, RESTART, end_symbol};
