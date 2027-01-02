use alloc::string::String;
use alloc::vec::Vec;

use cranpose_services::{Screen, ScreenId, Screens};

use crate::sync::SpinMutex;

static LAST_SAVED_TOAST: SpinMutex<Option<String>> = SpinMutex::new(None);
static SCREEN_METRICS: SpinMutex<(f32, f32, f32)> = SpinMutex::new((1920.0, 1080.0, 1.0));

/// Updates the logical display dimensions and scale reported via `cranpose_services::screens()`.
pub fn update_primary_screen(logical_w: f32, logical_h: f32, scale: f32) {
    *SCREEN_METRICS.lock() = (logical_w.max(1.0), logical_h.max(1.0), scale.max(0.5));
}

/// Size of the primary screen in points.
pub fn screen_size() -> (f32, f32) {
    let (w, h, _) = *SCREEN_METRICS.lock();
    (w, h)
}

/// Size of the primary screen in pixels. The first composition runs before the framebuffer
/// is registered, so this comes from the metrics of `install`.
pub fn screen_pixels() -> (u32, u32) {
    let (w, h, scale) = *SCREEN_METRICS.lock();
    ((w * scale + 0.5) as u32, (h * scale + 0.5) as u32)
}

/// Shows a message on the desktop in one of the next passes.
pub fn show_toast(text: String) {
    *LAST_SAVED_TOAST.lock() = Some(text);
}

/// Returns and clears the message of [`show_toast`].
pub fn take_toast() -> Option<String> {
    LAST_SAVED_TOAST.lock().take()
}

pub(super) struct CranosScreens;

impl Screens for CranosScreens {
    fn screens(&self) -> Vec<Screen> {
        let (width, height, scale) = *SCREEN_METRICS.lock();
        alloc::vec![Screen {
            id: ScreenId::new(0),
            x: 0.0,
            y: 0.0,
            width,
            height,
            scale,
        }]
    }
}
