mod blend;

#[cfg(feature = "avx2")]
use self::blend::{blend_solid_row_avx2, composite_rgba_row_transparent_avx2, pack_rgba_px};
use self::blend::{
    blend_solid_row_scalar, composite_rgba_row_opaque_scalar,
    composite_rgba_row_transparent_scalar, unpack_rgb_px,
};
use alloc::vec::Vec;
use core::arch::asm;
#[cfg(feature = "avx2")]
use core::arch::x86_64::{
    __m256i, _mm256_loadu_si256, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256,
    _mm256_stream_si256,
};
use core::ops::Range;
#[cfg(feature = "avx2")]
use core::sync::atomic::AtomicU8;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};

use cranos_boot_info::{FramebufferInfo, PixelFormat};
#[cfg(feature = "avx2")]
use cranos_llm::quant::SimdCaps;
use cranos_runtime::bar1_console::{
    Bar1AccessState, Bar1ConsoleLifecycle, ConsoleGeometry, PANEL_SAMPLE_COUNT, PanelSnapshot,
    TU106_ZERO_FB_SHIFT_BYTES, bar1_pixel_word_offset, clip_bar1_row_words,
};
use cranos_runtime::fb_kvm_stream_hotpath::{
    FB_CURSOR_H, FB_CURSOR_MASK, FB_CURSOR_W, PixelRect, RfbPixelFormat, ShadowCursorOverlay,
    ShadowFrameView, encode_rect_rfb_into, encode_shadow_bmp_into, tile_hash_shadow,
};
use cranos_runtime::host_desktop::{CursorSnapshot, DesktopPixelFormat};
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::encode_topdown_bmp_into;
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    fb_clip_signed_rect_i32, fb_clip_signed_rect_i64, fb_darken_shadow_row_u32,
    fb_step_live_pointer, fb_ui_present_avg_us,
};

use crate::sync::SpinMutex;

#[cfg(feature = "avx2")]
static UI_AVX2_CACHE: AtomicU8 = AtomicU8::new(0);

#[inline]
unsafe fn sfence() {
    unsafe {
        asm!("sfence", options(nostack, preserves_flags));
    }
}
static SCALE_120: AtomicU64 = AtomicU64::new(120);

pub fn set_scale(scale: f32) {
    SCALE_120.store((scale * 120.0) as u64, Ordering::Release);
}

/// The scale of the desktop as the programs learn it, in parts of 120.
pub fn scale_120() -> u64 {
    SCALE_120.load(Ordering::Acquire)
}

static UI_LAST_US: AtomicU64 = AtomicU64::new(0);
static UI_TOTAL_US: AtomicU64 = AtomicU64::new(0);
static UI_GPU_BLITS: AtomicU64 = AtomicU64::new(0);
static UI_CPU_BLITS: AtomicU64 = AtomicU64::new(0);
static UI_TOTAL_BYTES: AtomicU64 = AtomicU64::new(0);
static BAR1_WRITES_ALLOWED: AtomicBool = AtomicBool::new(true);
static BAR1_VRAM_SHIFT_BYTES: AtomicU64 = AtomicU64::new(0);
static SERVICE_BAR1_GEN: AtomicU64 = AtomicU64::new(0);
static SERVICE_OWNS_DISPLAY: AtomicBool = AtomicBool::new(false);
static BAR1_TEARDOWN_SUSPENDED: AtomicBool = AtomicBool::new(false);

static DESKTOP_CONTENT_SEQ: AtomicU64 = AtomicU64::new(1);
static DESKTOP_CURSOR_SEQ: AtomicU64 = AtomicU64::new(0);
static DESKTOP_CURSOR_PACKED: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT_PUBLISH_ENABLED: AtomicBool = AtomicBool::new(false);
static PUBLISHED_SNAPSHOT_SEQ: AtomicU64 = AtomicU64::new(0);

struct PublishedSnapshot {
    content_seq: u64,
    width: u32,
    height: u32,
    is_bgrx: bool,
    pixels: Vec<u32>,
}

static PUBLISHED_SNAPSHOT: SpinMutex<PublishedSnapshot> = SpinMutex::new(PublishedSnapshot {
    content_seq: 0,
    width: 0,
    height: 0,
    is_bgrx: true,
    pixels: Vec::new(),
});

#[inline]
fn record_cursor_state(x: u32, y: u32, on: bool, moved: bool) {
    let packed = ((on as u64) << 63) | (((x & 0x7FFF_FFFF) as u64) << 32) | (y as u64);
    DESKTOP_CURSOR_PACKED.store(packed, Ordering::Release);
    if moved {
        DESKTOP_CURSOR_SEQ.fetch_add(1, Ordering::AcqRel);
    }
}

pub fn content_seq() -> u64 {
    DESKTOP_CONTENT_SEQ.load(Ordering::Acquire)
}

pub fn cursor_snapshot() -> CursorSnapshot {
    let seq = DESKTOP_CURSOR_SEQ.load(Ordering::Acquire);
    let packed = DESKTOP_CURSOR_PACKED.load(Ordering::Acquire);
    CursorSnapshot {
        on: (packed >> 63) != 0,
        x: ((packed >> 32) & 0x7FFF_FFFF) as u32,
        y: (packed & 0xFFFF_FFFF) as u32,
        seq,
    }
}

/// Enables or disables double-buffered completed desktop snapshot publication for the trusted
/// Host Desktop Bridge. When disabled, zero snapshot copies or allocations occur.
pub fn set_desktop_snapshot_enabled(enabled: bool) {
    SNAPSHOT_PUBLISH_ENABLED.store(enabled, Ordering::Release);
    if !enabled {
        PUBLISHED_SNAPSHOT_SEQ.store(0, Ordering::Release);
        let mut snap = PUBLISHED_SNAPSHOT.lock();
        snap.content_seq = 0;
        snap.width = 0;
        snap.height = 0;
        snap.pixels = Vec::new();
    }
}

/// Publishes the current `fb.shadow` on BSP if snapshot publication is enabled and no frame
/// has been published yet since enabling.
pub fn sync_initial_desktop_snapshot_on_bsp() {
    if !SNAPSHOT_PUBLISH_ENABLED.load(Ordering::Acquire) {
        return;
    }
    if PUBLISHED_SNAPSHOT_SEQ.load(Ordering::Acquire) >= DESKTOP_CONTENT_SEQ.load(Ordering::Acquire)
    {
        return;
    }
    if !crate::gpu_compositor::sync_front_to_shadow_if_needed() {
        return;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    fb.publish_shadow_snapshot(DESKTOP_CONTENT_SEQ.load(Ordering::Acquire));
}

pub enum SnapshotRead<T> {
    Unchanged,
    Unavailable,
    Ready(T),
}

/// Reads the latest tear-free completed desktop snapshot if its `content_seq` exceeds
/// `after_content_seq`. Safe to call from AP cores running `gpu-service`.
pub fn read_published_snapshot<T>(
    after_content_seq: u64,
    f: impl FnOnce(u64, u32, u32, DesktopPixelFormat, &[u32]) -> T,
) -> SnapshotRead<T> {
    if !SNAPSHOT_PUBLISH_ENABLED.load(Ordering::Acquire) {
        return SnapshotRead::Unavailable;
    }
    let latest = PUBLISHED_SNAPSHOT_SEQ.load(Ordering::Acquire);
    if latest == 0 {
        return SnapshotRead::Unavailable;
    }
    if latest <= after_content_seq {
        return SnapshotRead::Unchanged;
    }
    let snap = PUBLISHED_SNAPSHOT.lock();
    if snap.content_seq == 0 || snap.width == 0 || snap.height == 0 {
        return SnapshotRead::Unavailable;
    }
    if snap.content_seq <= after_content_seq {
        return SnapshotRead::Unchanged;
    }
    let fmt = if snap.is_bgrx {
        DesktopPixelFormat::Bgrx8
    } else {
        DesktopPixelFormat::Rgbx8
    };
    SnapshotRead::Ready(f(
        snap.content_seq,
        snap.width,
        snap.height,
        fmt,
        &snap.pixels,
    ))
}

mod bar1;
mod canvas;
mod framebuffer;
mod present;

#[allow(unused_imports)]
use bar1::*;
pub(crate) use bar1::{
    active_service_bar1_generation, bar1_console_diag, bar1_writes_allowed,
    begin_service_bar1_probe, cancel_disjoint_bar1_probe, console_geometry,
    is_bar1_teardown_suspended, on_service_bar1_changed, record_advertised_screen_info,
    restore_host_bar1_and_redraw, service_owns_physical_display, suspend_bar1_for_teardown,
    suspend_bar1_for_teardown_generation, try_verify_service_bar1_console,
};
#[allow(unused_imports)]
use canvas::*;
pub use canvas::{
    canvas_begin_doublebuf, canvas_begin_script, canvas_circle, canvas_clear, canvas_dims,
    canvas_end_script, canvas_fill_circle, canvas_fill_tri, canvas_grad_v, canvas_line,
    canvas_pixel, canvas_present, canvas_raycast, canvas_rect, canvas_set_cursor, canvas_text,
    canvas_tri, clear_shadow_for_lock, diag_panic_banner, diag_strip,
    flush_full_shadow_after_resume, is_live_cursor_active, live_cursor_pos,
    pump_live_mid_inference, pump_live_without_net, register_diag_fb, register_live_fb, set_dark,
    sync_live_cursor, take_canvas_dirty,
};
#[allow(unused_imports)]
use framebuffer::*;
pub use framebuffer::{
    Framebuffer, encode_rect_rfb, encode_screen_bmp, encode_topdown_bmp, screen_dims,
    screen_frame_seq, tile_hash,
};
#[allow(unused_imports)]
use present::*;
pub(crate) use present::{
    bench_cpu_present_bar1, for_each_cursor_pixel, live_fb_info, mark_live_content_completed,
    snapshot_shadow_bytes, with_shadow_bytes, write_shadow_pixels_no_seq,
    write_shadow_pixels_strided,
};
pub use present::{has_avx2, ui_present_stats};
