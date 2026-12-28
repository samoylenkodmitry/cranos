//! Dock at the bottom of the screen: the programs that a person keeps there, the other running
//! programs and the minimized windows. The design crate `cranos-shell` draws it.

mod items;
mod menus;
mod plan;
mod program;
mod view;

pub use menus::{open_menu, program_options};
pub use program::{open_apps, program_names};
pub use view::DockArea;
