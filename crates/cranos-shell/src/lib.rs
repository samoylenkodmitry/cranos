//! Look of the CranOS desktop: design values, icons, wallpaper and the shared controls.
//!
//! The crate holds no kernel state. A component gets plain values and callbacks. The kernel
//! and the host example `gallery` are its two consumers.

pub mod appearance;
pub mod calendar;
pub mod chrome;
pub mod controls;
pub mod document;
pub mod edge;
pub mod files;
pub mod icons;
pub mod launcher;
pub mod link;
pub mod menu;
pub mod notices;
pub mod picture;
pub mod services_ipc;
pub mod shell;
pub mod text_mouse;
pub mod text_page;
pub mod theme;
pub mod wallpaper;

/// Text faces of the desktop: regular, semibold and the face for code.
pub static FONTS: [&[u8]; 3] = [
    include_bytes!("../fonts/Inter-Regular.ttf"),
    include_bytes!("../fonts/Inter-SemiBold.ttf"),
    include_bytes!("../fonts/JetBrainsMonoNL-Regular.ttf"),
];
