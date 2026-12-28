//! Desktop outside the windows: menu bar, menus, Control Center, clipboard, notifications, and
//! wallpaper, delegating layout metrics and popover geometry to `cranos_ui_host::shell_model`.

mod bar;
mod chrome;
mod control_center;
mod menus;
mod notifications;
mod panels;
mod wallpaper;

pub use bar::MenuBar;
pub use chrome::{Banner, MenuPopover, Popover, Shared, act, change, open_settings};
pub use cranos_ui_host::shell_model::{GAP, close_hint, quit_hint};
pub use menus::{Popovers, quit, quit_guest, shortcut, window_name};
pub use wallpaper::{
    Wallpaper, app_icon, guest_name, named_programs, program_icon, running_programs,
};
