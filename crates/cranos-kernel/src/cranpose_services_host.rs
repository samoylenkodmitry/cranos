//! Platform backends for Cranpose's `cranpose_services` & embedded Cranpose apps (e.g. `cranshot`).
//!
//! Wires bare-metal CranOS display geometry, zero-copy in-memory framebuffer capture,
//! ESP-persisted key/value preferences (`/esp/CRANPREF.JSN`), document saving, and
//! image clipboard export so unmodified multiplatform Cranpose apps run natively in CranOS.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::host_desktop::DesktopPixelFormat;
use cranos_runtime::kernel_apps_bridge_hotpath::{
    set_rgbx_alpha_opaque_in_place, swizzle_bgrx_to_rgba_in_place, write_capture_filename_into,
    write_lowercase_ext_into, write_string_map_json_into,
};
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    write_prefixed_display_into, write_prefixed_str_into,
};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranpose_services::{
    ContentError, ContentFolderRef, ContentFuture, ContentHandle, ContentSink, ContentSinkRef,
    FilePicker, FilePickerError, FilePickerOptions, PickerFuture, PreferencesError,
    PreferencesStore, SaveDocumentRequest, Screen, ScreenCapture, ScreenCaptureConfig,
    ScreenCaptureError, ScreenCaptureEvent, ScreenCaptureState, ScreenId, Screens,
    publish_screen_capture_event, set_platform_file_picker, set_platform_preferences,
    set_platform_screen_capture, set_platform_screens,
};
use cranpose_ui::ImageBitmap;

use crate::sync::SpinMutex;
use crate::vr_captures::{self, Then};
use crate::{clipboard, fat32, fb};

const PREFS_ESP_PATH: &str = "/esp/CRANPREF.JSN";
const MAX_PREFS_BYTES: usize = 64 * 1024;
const CAPTURE_URI_PREFIX: &str = "cranos://capture/";

static NEXT_CAPTURE_SEQ: AtomicU64 = AtomicU64::new(1);
static CAPTURE_CACHE: SpinMutex<Option<(String, ImageBitmap)>> = SpinMutex::new(None);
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

struct CranosScreens;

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

struct CranosScreenCapture;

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

struct CranosPreferences {
    data: SpinMutex<BTreeMap<String, String>>,
}

impl CranosPreferences {
    fn load() -> Self {
        let map = fat32::read_file(PREFS_ESP_PATH, MAX_PREFS_BYTES)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<BTreeMap<String, String>>(&bytes).ok())
            .unwrap_or_default();
        Self {
            data: SpinMutex::new(map),
        }
    }

    fn persist_locked(map: &BTreeMap<String, String>) -> Result<(), PreferencesError> {
        let est: usize = 2 + map.iter().map(|(k, v)| k.len() + v.len() + 8).sum::<usize>();
        let mut out = String::with_capacity(est);
        write_string_map_json_into(&mut out, map);
        fat32::save(PREFS_ESP_PATH, out.as_bytes())
            .map_err(|e| PreferencesError::Io(e.to_string()))
    }
}

impl PreferencesStore for CranosPreferences {
    fn get(&self, key: &str) -> Option<String> {
        self.data.lock().get(key).cloned()
    }

    fn set(&self, key: &str, value: &str) -> Result<(), PreferencesError> {
        let mut map = self.data.lock();
        map.insert(String::from(key), String::from(value));
        let _ = Self::persist_locked(&map);
        Ok(())
    }

    fn update_many(
        &self,
        values: &BTreeMap<String, String>,
        removed: &[String],
    ) -> Result<(), PreferencesError> {
        let mut map = self.data.lock();
        for key in removed {
            map.remove(key);
        }
        for (k, v) in values {
            map.insert(k.clone(), v.clone());
        }
        let _ = Self::persist_locked(&map);
        Ok(())
    }

    fn remove(&self, key: &str) -> Result<(), PreferencesError> {
        let mut map = self.data.lock();
        map.remove(key);
        let _ = Self::persist_locked(&map);
        Ok(())
    }

    fn keys(&self) -> Vec<String> {
        self.data.lock().keys().cloned().collect()
    }

    fn clear(&self) -> Result<(), PreferencesError> {
        let mut map = self.data.lock();
        map.clear();
        let _ = Self::persist_locked(&map);
        Ok(())
    }
}

struct CranosCaptureSink {
    prefix: String,
    ext: String,
    mime: String,
    buf: RefCell<Vec<u8>>,
}

impl ContentSink for CranosCaptureSink {
    fn write_chunk(&self, bytes: Vec<u8>) -> ContentFuture<'_, Result<(), ContentError>> {
        let mut buf = self.buf.borrow_mut();
        if buf.is_empty() {
            *buf = bytes;
        } else {
            buf.extend_from_slice(&bytes);
        }
        Box::pin(async { Ok(()) })
    }

    fn finish(&self) -> ContentFuture<'_, Result<(), ContentError>> {
        let bytes = core::mem::take(&mut *self.buf.borrow_mut());
        let prefix = self.prefix.clone();
        let ext = self.ext.clone();
        let mime_static: &'static str = match self.mime.as_str() {
            "image/jpeg" | "image/jpg" => "image/jpeg",
            "image/webp" => "image/webp",
            "video/mp4" => "video/mp4",
            "video/x-matroska" => "video/x-matroska",
            "" | "image/png" => "image/png",
            _ => "application/octet-stream",
        };
        let is_video = mime_static == "video/mp4"
            || mime_static == "video/x-matroska"
            || ext.eq_ignore_ascii_case("mp4")
            || ext.eq_ignore_ascii_case("mkv");
        let kind = if is_video {
            "video"
        } else if prefix == "cranshot" {
            "cutout"
        } else {
            "screenshot"
        };
        let verb = if is_video { "Saved recording" } else { "Saved cut" };
        Box::pin(async move {
            vr_captures::save_capture(
                if prefix.is_empty() { "cranshot" } else { &prefix },
                if ext.is_empty() { if is_video { "mp4" } else { "png" } } else { &ext },
                mime_static,
                kind,
                bytes,
                Then::Toast(verb),
            )
            .map(|_| ())
            .map_err(ContentError::Io)
        })
    }
}

struct CranosFilePicker;

impl FilePicker for CranosFilePicker {
    fn pick_file(
        &self,
        _options: FilePickerOptions,
    ) -> PickerFuture<Result<Option<ContentHandle>, FilePickerError>> {
        Box::pin(async { Err(FilePickerError::UnsupportedPlatform) })
    }

    fn pick_folder(
        &self,
        _options: FilePickerOptions,
    ) -> PickerFuture<Result<Option<ContentFolderRef>, FilePickerError>> {
        Box::pin(async { Err(FilePickerError::UnsupportedPlatform) })
    }

    fn save_document(
        &self,
        request: SaveDocumentRequest,
    ) -> PickerFuture<Result<Option<ContentSinkRef>, FilePickerError>> {
        let mut ext = String::with_capacity(8);
        write_lowercase_ext_into(&mut ext, &request.file_name, "png");
        let sink: ContentSinkRef = Rc::new(CranosCaptureSink {
            prefix: String::from("cranshot"),
            ext,
            mime: request.mime_type,
            buf: RefCell::new(Vec::new()),
        });
        Box::pin(async move { Ok(Some(sink)) })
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
    clipboard::set_host_png(source, png).map_err(|e| e.to_string())?;
    Ok(())
}

/// Name of a capture with the local date and time.
pub fn default_capture_filename(prefix: &str, ext: &str) -> String {
    let dt = crate::local_time::now()
        .map(|d| (d.year, d.month, d.day, d.hour, d.minute, d.second));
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
