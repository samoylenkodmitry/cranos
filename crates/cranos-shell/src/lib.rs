//! Look of the CranOS desktop: design values, icons, wallpaper and the shared controls.
//!
//! The crate holds no kernel state. A component gets plain values and callbacks. The kernel
//! and the host example `gallery` are its two consumers.

pub mod chrome;
pub mod controls;
pub mod edge;
pub mod files;
pub mod icons;
pub mod launcher;
pub mod menu;
pub mod shell;
pub mod theme;
pub mod wallpaper;

/// Text faces of the desktop, regular and semibold.
pub static FONTS: [&[u8]; 2] = [
    include_bytes!("../fonts/Inter-Regular.ttf"),
    include_bytes!("../fonts/Inter-SemiBold.ttf"),
];
