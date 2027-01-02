use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::host_desktop::DesktopPixelFormat;
use cranos_runtime::kernel_apps_bridge_hotpath::{
    set_rgbx_alpha_opaque_in_place, swizzle_bgrx_to_rgba_in_place, write_capture_filename_into,
};
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    write_prefixed_display_into, write_prefixed_str_into,
};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranpose_services::{
    ScreenCapture, ScreenCaptureConfig, ScreenCaptureError, ScreenCaptureEvent, ScreenCaptureState,
    publish_screen_capture_event,
};
use cranpose_ui::ImageBitmap;

use crate::sync::SpinMutex;
use crate::vr_captures::{self, Then};
use crate::{clipboard, fb};

const CAPTURE_URI_PREFIX: &str = "cranos://capture/";

static NEXT_CAPTURE_SEQ: AtomicU64 = AtomicU64::new(1);
static CAPTURE_CACHE: SpinMutex<Option<(String, ImageBitmap)>> = SpinMutex::new(None);

fn capture_framebuffer_rgba_bitmap() -> Result<ImageBitmap, String> {
    let (w, h, _stride, fmt, mut pixels) =
        fb::snapshot_shadow_bytes().ok_or_else(|| String::from("framebuffer unavailable"))?;
    // Convert BGRX8/RGBX8 shadow pixels into opaque RGBA8 in place.
    match fmt {
        DesktopPixelFormat::Bgrx8 => swizzle_bgrx_to_rgba_in_place(&mut pixels),
        DesktopPixelFormat::Rgbx8 => set_rgbx_alpha_opaque_in_place(&mut pixels),
    }
    ImageBitmap::from_rgba8(w, h, pixels).map_err(|e| {
        let mut msg = String::with_capacity(48);
        write_prefixed_display_into(&mut msg, "bitmap build failed: ", &e);
        msg
    })
}

pub(super) struct CranosScreenCapture;

impl ScreenCapture for CranosScreenCapture {
    fn state(&self) -> ScreenCaptureState {
        ScreenCaptureState::Idle
    }

    fn take_screenshot(&self, _config: ScreenCaptureConfig) -> Result<(), ScreenCaptureError> {
        let bitmap = capture_framebuffer_rgba_bitmap().map_err(ScreenCaptureError::Failed)?;
        let seq = NEXT_CAPTURE_SEQ.fetch_add(1, Ordering::AcqRel);
        let mut uri = String::with_capacity(CAPTURE_URI_PREFIX.len() + 20);
        write_prefixed_u64_into(&mut uri, CAPTURE_URI_PREFIX, seq);
        *CAPTURE_CACHE.lock() = Some((uri.clone(), bitmap));
        publish_screen_capture_event(ScreenCaptureEvent::ScreenshotReady { path: uri });
        Ok(())
    }

    fn start_recording(&self, _config: ScreenCaptureConfig) -> Result<(), ScreenCaptureError> {
        Err(ScreenCaptureError::Unsupported)
    }

    fn stop_recording(&self) -> Result<(), ScreenCaptureError> {
        Err(ScreenCaptureError::NotRecording)
    }
}

/// Takes a captured screenshot bitmap previously produced by [`CranosScreenCapture`].
pub fn take_cached_capture(uri: &str) -> Result<ImageBitmap, String> {
    if let Some((cached_uri, bmp)) = CAPTURE_CACHE.lock().take()
        && cached_uri == uri
    {
        return Ok(bmp);
    }
    let mut msg = String::with_capacity(27 + uri.len());
    write_prefixed_str_into(&mut msg, "capture image unavailable: ", uri);
    Err(msg)
}

/// Encodes an RGBA8 [`ImageBitmap`] as PNG and publishes it to the CranOS host clipboard.
pub fn copy_image_to_clipboard(source: &str, image: &ImageBitmap) -> Result<(), String> {
    let rgba = image.rgba8_pixels();
    let stride = (image.width() as usize).saturating_mul(4);
    let png = vr_captures::encode_desktop_screenshot_png(
        image.width(),
        image.height(),
        stride,
        DesktopPixelFormat::Rgbx8,
        &rgba,
    )?;
    clipboard::set_host_png(source, png).map_err(String::from)?;
    Ok(())
}

/// Name of a capture with the local date and time.
pub fn default_capture_filename(prefix: &str, ext: &str) -> String {
    let dt = crate::local_time::now().map(|d| (d.year, d.month, d.day, d.hour, d.minute, d.second));
    let mut out = String::with_capacity(prefix.len() + ext.len() + 26);
    write_capture_filename_into(&mut out, prefix, ext, dt);
    out
}

/// Captures the live desktop framebuffer directly to persistent storage (fallback when no
/// interactive screenshot app is embedded in the kernel binary). A message tells when it is saved.
pub fn capture_desktop_png_now() -> Result<(), String> {
    let (w, h, stride, fmt, pixels) =
        fb::snapshot_shadow_bytes().ok_or_else(|| String::from("framebuffer unavailable"))?;
    let png = vr_captures::encode_desktop_screenshot_png(w, h, stride, fmt, &pixels)?;
    let _ = clipboard::set_host_png("CranOS", png.clone());
    let then = Then::Toast("Saved screenshot");
    vr_captures::save_capture("cranos", "png", "image/png", "screenshot", png, then).map(|_| ())
}
