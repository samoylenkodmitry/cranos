//! Files window: state, history, selection and menus. `cranos_shell::files` draws it and
//! `crate::file_ops` changes the disks.

mod menus;
mod requests;
mod state;
mod view;

pub use menus::{edit_menu, file_menu};
pub use requests::{key, leave, navigate, poll, select, step, sticks_changed};
pub use state::{FilesSearch, FilesUiState, Step, disk_of, disks, load_first, volume_name};
pub use view::{Cursors, FilesView, title};
