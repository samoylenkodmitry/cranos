use alloc::rc::Rc;
use alloc::sync::Arc;

use cranpose_services::{
    set_platform_file_picker, set_platform_preferences, set_platform_screen_capture,
    set_platform_screens,
};

use super::capture::CranosScreenCapture;
use super::file_picker::CranosFilePicker;
use super::preferences::CranosPreferences;
use super::screen::{CranosScreens, update_primary_screen};

/// Installs all CranOS platform backends for Cranpose apps (`Screens`, `ScreenCapture`,
/// `PreferencesStore`, `FilePicker`) and initializes any registered embedded apps.
pub fn install(logical_w: f32, logical_h: f32, scale: f32) {
    update_primary_screen(logical_w, logical_h, scale);
    set_platform_screens(Arc::new(CranosScreens));
    set_platform_screen_capture(Arc::new(CranosScreenCapture));
    set_platform_preferences(Arc::new(CranosPreferences::load()));
    set_platform_file_picker(Rc::new(CranosFilePicker));
    crate::cranpose_platform::install();
    crate::crandesk_app::register();
    crate::crangram_app::register();
    crate::embedded_apps::init_all();
}
