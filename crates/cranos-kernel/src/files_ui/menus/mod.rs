// Context menus, Open With menu, clash answers, and Files window mutation commands.

mod commands;
mod context;
mod open_with;
mod wiring;

pub(super) use commands::{
    answers, ask_empty, duplicate, keep, move_to_trash, new_folder, paste, select_all, start_rename,
};
pub use context::{edit_menu, file_menu};
pub(super) use context::{item_menu, space_menu};
pub(super) use open_with::open_with;
pub(super) use wiring::{act, edit, open_menu};
