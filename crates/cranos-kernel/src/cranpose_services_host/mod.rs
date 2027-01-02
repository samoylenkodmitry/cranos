//! Platform backends for Cranpose's `cranpose_services` & embedded Cranpose apps (e.g. `cranshot`).
//!
//! Wires bare-metal CranOS display geometry, zero-copy in-memory framebuffer capture,
//! ESP-persisted key/value preferences (`/esp/CRANPREF.JSN`), document saving, and
//! image clipboard export so unmodified multiplatform Cranpose apps run natively in CranOS.

mod capture;
mod file_picker;
mod install;
mod preferences;
mod screen;

pub use capture::{
    capture_desktop_png_now, copy_image_to_clipboard, default_capture_filename, take_cached_capture,
};
pub use install::install;
pub use screen::{screen_pixels, screen_size, show_toast, take_toast, update_primary_screen};
