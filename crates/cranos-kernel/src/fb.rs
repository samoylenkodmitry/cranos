mod blend;

use alloc::vec::Vec;
use core::arch::asm;
#[cfg(feature = "avx2")]
use core::arch::x86_64::{
    __m256i, _mm256_loadu_si256, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256,
    _mm256_stream_si256,
};
#[cfg(feature = "avx2")]
use self::blend::{blend_solid_row_avx2, composite_rgba_row_transparent_avx2};
use self::blend::{
    blend_solid_row_scalar, composite_rgba_row_transparent_scalar, pack_rgba_px, unpack_rgb_px,
};
use core::ops::Range;
#[cfg(feature = "avx2")]
use core::sync::atomic::AtomicU8;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

use cranos_boot_info::{FramebufferInfo, PixelFormat};
#[cfg(feature = "avx2")]
use cranos_llm::quant::SimdCaps;
use cranos_runtime::bar1_console::{
    Bar1AccessState, Bar1ConsoleLifecycle, ConsoleGeometry, PANEL_SAMPLE_COUNT, PanelSnapshot,
    TU106_ZERO_FB_SHIFT_BYTES, bar1_pixel_word_offset, clip_bar1_row_words,
};
use cranos_runtime::host_desktop::{CursorSnapshot, DesktopPixelFormat};

use crate::sync::SpinMutex;

#[cfg(feature = "avx2")]
static UI_AVX2_CACHE: AtomicU8 = AtomicU8::new(0);

#[inline]
unsafe fn sfence() {
    unsafe {
        asm!("sfence", options(nostack, preserves_flags));
    }
}
static UI_LAST_US: AtomicU64 = AtomicU64::new(0);
static UI_TOTAL_US: AtomicU64 = AtomicU64::new(0);
static UI_GPU_BLITS: AtomicU64 = AtomicU64::new(0);
static UI_CPU_BLITS: AtomicU64 = AtomicU64::new(0);
static UI_TOTAL_BYTES: AtomicU64 = AtomicU64::new(0);
static BAR1_WRITES_ALLOWED: AtomicBool = AtomicBool::new(true);
static BAR1_VRAM_SHIFT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Monotonic sequence incremented ONLY when completed desktop pixels change (never on cursor moves).
static DESKTOP_CONTENT_SEQ: AtomicU64 = AtomicU64::new(1);
/// Monotonic sequence incremented on cursor position/visibility updates.
static DESKTOP_CURSOR_SEQ: AtomicU64 = AtomicU64::new(0);
/// Packed cursor state: bit 63 = drawn, bits 32..63 = x, bits 0..32 = y.
static DESKTOP_CURSOR_PACKED: AtomicU64 = AtomicU64::new(0);
/// True while an explicit host desktop capture grant is active; skips snapshot copies when false.
static SNAPSHOT_PUBLISH_ENABLED: AtomicBool = AtomicBool::new(false);
/// Latest completed snapshot `content_seq` published in `PUBLISHED_SNAPSHOT`.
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
    if PUBLISHED_SNAPSHOT_SEQ.load(Ordering::Acquire) >= DESKTOP_CONTENT_SEQ.load(Ordering::Acquire) {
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
    SnapshotRead::Ready(f(snap.content_seq, snap.width, snap.height, fmt, &snap.pixels))
}

#[inline]
fn bar1_vram_shift_bytes() -> u64 {
    BAR1_VRAM_SHIFT_BYTES.load(Ordering::Acquire)
}

struct Bar1ConsoleRuntime {
    lifecycle: Bar1ConsoleLifecycle,
    next_generation: u64,
    active_generation: u64,
    advertised_lfb_base: Option<u64>,
    reserved_bytes: u64,
    snapshot: Option<PanelSnapshot>,
}

static BAR1_CONSOLE: Mutex<Bar1ConsoleRuntime> = Mutex::new(Bar1ConsoleRuntime {
    lifecycle: Bar1ConsoleLifecycle::new(),
    next_generation: 0,
    active_generation: 0,
    advertised_lfb_base: None,
    reserved_bytes: 0,
    snapshot: None,
});

#[inline]
pub(crate) fn bar1_writes_allowed() -> bool {
    BAR1_WRITES_ALLOWED.load(Ordering::Acquire)
}

pub(crate) fn console_geometry() -> Option<ConsoleGeometry> {
    let info = live_fb_info()?;
    Some(ConsoleGeometry {
        phys_base: info.bar1_ptr,
        width: info.width,
        height: info.height,
        stride_pixels: info.stride,
        is_bgrx: info.is_bgrx,
    })
}

fn sync_bar1_atomics(lifecycle: &Bar1ConsoleLifecycle) {
    if lifecycle.host_bar1_allowed() {
        BAR1_VRAM_SHIFT_BYTES.store(lifecycle.vram_shift_bytes(), Ordering::Release);
        BAR1_WRITES_ALLOWED.store(true, Ordering::Release);
    } else {
        BAR1_WRITES_ALLOWED.store(false, Ordering::Release);
        BAR1_VRAM_SHIFT_BYTES.store(0, Ordering::Release);
    }
}

pub(crate) struct Bar1ConsoleDiag {
    pub writes_allowed: bool,
    pub shift_bytes: u64,
    pub top_shadow: Option<u32>,
    pub top_pixel: Option<u32>,
    pub mid_shadow: Option<u32>,
    pub mid_pixel: Option<u32>,
}

pub(crate) fn bar1_console_diag() -> Bar1ConsoleDiag {
    let writes_allowed = bar1_writes_allowed();
    let shift_bytes = bar1_vram_shift_bytes();
    if !writes_allowed {
        return Bar1ConsoleDiag {
            writes_allowed: false,
            shift_bytes: 0,
            top_shadow: None,
            top_pixel: None,
            mid_shadow: None,
            mid_pixel: None,
        };
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return Bar1ConsoleDiag {
            writes_allowed,
            shift_bytes,
            top_shadow: None,
            top_pixel: None,
            mid_shadow: None,
            mid_pixel: None,
        };
    }
    let fb = unsafe { &*ptr };
    let w = fb.width as usize;
    let h = fb.height as usize;
    if w == 0 || h == 0 || fb.shadow.len() != w * h {
        return Bar1ConsoleDiag {
            writes_allowed,
            shift_bytes,
            top_shadow: None,
            top_pixel: None,
            mid_shadow: None,
            mid_pixel: None,
        };
    }
    let tx = (w / 4).min(w - 1);
    let ty = 4usize.min(h - 1);
    let mx = (w / 4).min(w - 1);
    let my = (h / 2).min(h - 1);
    unsafe { sfence() };
    Bar1ConsoleDiag {
        writes_allowed,
        shift_bytes,
        top_shadow: Some(fb.shadow[ty * w + tx]),
        top_pixel: fb.bar1_pixel_ptr(tx, ty).map(|p| unsafe { p.read_volatile() }),
        mid_shadow: Some(fb.shadow[my * w + mx]),
        mid_pixel: fb.bar1_pixel_ptr(mx, my).map(|p| unsafe { p.read_volatile() }),
    }
}

pub(crate) fn begin_service_bar1_probe() -> Option<u64> {
    let was_host_owned = {
        let st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
        matches!(st.lifecycle.state(), Bar1AccessState::HostOwned)
    };
    if !was_host_owned {
        return None;
    }

    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if !ptr.is_null() && bar1_writes_allowed() {
        let fb = unsafe { &mut *ptr };
        if fb.cursor_drawn {
            fb.hide_cursor();
        }
    }

    let generation = {
        let mut st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
        let next_gen = st.next_generation.wrapping_add(1).max(1);
        if !st.lifecycle.begin_probe(next_gen) {
            return None;
        }
        st.next_generation = next_gen;
        st.active_generation = next_gen;
        st.advertised_lfb_base = None;
        st.reserved_bytes = 0;
        st.snapshot = None;
        sync_bar1_atomics(&st.lifecycle);
        next_gen
    };
    unsafe { sfence() };

    let mut snapshot = None;
    let mut reserved_bytes = 0u64;
    if !ptr.is_null() {
        let fb = unsafe { &*ptr };
        let geom = ConsoleGeometry {
            phys_base: fb.ptr as u64,
            width: fb.width,
            height: fb.height,
            stride_pixels: fb.stride,
            is_bgrx: fb.format == PixelFormat::Bgrx8,
        };
        reserved_bytes = geom.reserved_bytes().unwrap_or(0);
        if let Some(coords) = geom.sample_coords() {
            let mut pixels = [0u32; PANEL_SAMPLE_COUNT];
            let mut pre_minus_64k = [None; PANEL_SAMPLE_COUNT];
            let mut pre_plus_64k = [None; PANEL_SAMPLE_COUNT];
            let delta = TU106_ZERO_FB_SHIFT_BYTES as i64;
            let mut ok = true;
            for (slot, &(x, y)) in coords.iter().enumerate() {
                if let Some(idx) = geom.pixel_index(x, y) {
                    pixels[slot] = unsafe { fb.ptr.add(idx).read_volatile() };
                    if let Some(m_idx) = geom.shifted_visible_pixel_index(x, y, -delta) {
                        pre_minus_64k[slot] = Some(unsafe { fb.ptr.add(m_idx).read_volatile() });
                    }
                    if let Some(p_idx) = geom.shifted_visible_pixel_index(x, y, delta) {
                        pre_plus_64k[slot] = Some(unsafe { fb.ptr.add(p_idx).read_volatile() });
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                snapshot = Some(PanelSnapshot {
                    coords,
                    pixels,
                    pre_minus_64k,
                    pre_plus_64k,
                });
            }
        }
    }

    let mut st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
    if st.active_generation == generation {
        st.reserved_bytes = reserved_bytes;
        st.snapshot = snapshot;
    }
    Some(generation)
}

pub(crate) fn cancel_disjoint_bar1_probe(generation: u64) {
    let cancelled = {
        let mut st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
        let ok = st.lifecycle.cancel_disjoint_probe(generation);
        if ok {
            st.advertised_lfb_base = None;
            st.snapshot = None;
            sync_bar1_atomics(&st.lifecycle);
        }
        ok
    };
    if cancelled {
        redraw_full_shadow_to_bar1();
    }
}

pub(crate) fn record_advertised_screen_info(generation: u64, guest_bar1_base: u64, reserved_bytes: u64) {
    let mut st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
    if st.active_generation == generation {
        st.advertised_lfb_base = Some(guest_bar1_base);
        st.reserved_bytes = reserved_bytes;
    }
}

pub(crate) fn try_verify_service_bar1_console(raw_bar1: Option<(Range<u64>, u64)>) {
    let Some(geom) = console_geometry() else {
        return;
    };
    let (generation, advertised_lfb_base, reserved_bytes, snapshot) = {
        let st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
        let Bar1AccessState::ProbingSuspended { generation } = st.lifecycle.state() else {
            return;
        };
        (generation, st.advertised_lfb_base, st.reserved_bytes, st.snapshot)
    };
    let Some(snap) = snapshot else {
        return;
    };
    let Some((ref guest_range, host_base)) = raw_bar1 else {
        return;
    };
    let bar1_len = guest_range.end.saturating_sub(guest_range.start);
    if advertised_lfb_base != Some(guest_range.start)
        || host_base != geom.phys_base
        || reserved_bytes == 0
        || bar1_len < reserved_bytes
    {
        crate::kprintln!(
            "[fb] BAR1 console check skipped (gen={} advertised={:?} bar1={:#x}..{:#x} host={:#x} gop={:#x})",
            generation,
            advertised_lfb_base,
            guest_range.start,
            guest_range.end,
            host_base,
            geom.phys_base,
        );
        return;
    }

    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &*ptr };
    let mut exact_readback = [0u32; PANEL_SAMPLE_COUNT];
    let mut shifted_minus_64k = [None; PANEL_SAMPLE_COUNT];
    let neg_delta = -(TU106_ZERO_FB_SHIFT_BYTES as i64);
    for (slot, &(x, y)) in snap.coords.iter().enumerate() {
        let Some(idx) = geom.pixel_index(x, y) else {
            return;
        };
        exact_readback[slot] = unsafe { fb.ptr.add(idx).read_volatile() };
        if let Some(shifted_idx) = geom.shifted_visible_pixel_index(x, y, neg_delta) {
            shifted_minus_64k[slot] = Some(unsafe { fb.ptr.add(shifted_idx).read_volatile() });
        }
    }

    let check = snap.evaluate(&exact_readback, &shifted_minus_64k);
    let verified_mapping = {
        let mut st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
        let mapping = st.lifecycle.verify_service(
            generation,
            advertised_lfb_base,
            raw_bar1.clone(),
            geom.phys_base,
            reserved_bytes,
            check,
        );
        if mapping.is_some() {
            sync_bar1_atomics(&st.lifecycle);
        }
        mapping
    };
    if let Some(mapping) = verified_mapping {
        crate::kprintln!(
            "[fb] BAR1 console preserved (gen={} bar1={:#x} reserved={}B mapping={:?} exact={}/{} shifted_m64k={}/{} shifted_p64k={}/{} contrast=d{}/s{}); resuming live physical scanout",
            generation,
            host_base,
            reserved_bytes,
            mapping,
            check.exact_matches,
            PANEL_SAMPLE_COUNT,
            check.shifted_64k_matches,
            check.shifted_64k_eligible,
            check.shifted_p64k_matches,
            check.shifted_p64k_eligible,
            check.direct_contrast_pairs,
            check.shifted_contrast_pairs,
        );
        redraw_full_shadow_to_bar1();
        verify_post_redraw_bar1_pixel(
            "service",
            generation,
            (geom.width as usize) / 4,
            (geom.height as usize) / 2,
        );
    } else {
        crate::kprintln!(
            "[fb] BAR1 console check held (gen={} exact={}/{} direct_m64k={}/{} shifted_m64k={}/{} shifted_p64k={}/{} contrast=d{}/s{} non_uniform={} shifted_non_uniform={}); keeping direct host BAR1 suspended until FLR",
            generation,
            check.exact_matches,
            PANEL_SAMPLE_COUNT,
            check.direct_m64k_matches,
            check.direct_m64k_eligible,
            check.shifted_64k_matches,
            check.shifted_64k_eligible,
            check.shifted_p64k_matches,
            check.shifted_p64k_eligible,
            check.direct_contrast_pairs,
            check.shifted_contrast_pairs,
            check.non_uniform,
            check.shifted_non_uniform,
        );
        for slot in 0..PANEL_SAMPLE_COUNT {
            if snap.pixels[slot] != exact_readback[slot] || !check.non_uniform {
                let (x, y) = snap.coords[slot];
                crate::kprintln!(
                    "[fb]   sample[{}] ({},{}) pre={:#010x} post={:#010x} post_m64k={:010x?} pre_p64k={:010x?}",
                    slot,
                    x,
                    y,
                    snap.pixels[slot],
                    exact_readback[slot],
                    shifted_minus_64k[slot],
                    snap.pre_plus_64k[slot],
                );
                if !check.non_uniform && slot >= 2 {
                    break;
                }
            }
        }
    }
}

fn verify_post_redraw_bar1_pixel(tag: &str, generation: u64, x: usize, y: usize) {
    if !bar1_writes_allowed() {
        return;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &*ptr };
    let w = fb.width as usize;
    let h = fb.height as usize;
    if w == 0 || h == 0 || fb.shadow.len() != w * h {
        return;
    }
    let x = x.min(w - 1);
    let y = y.min(h - 1);
    let expected = fb.shadow[y * w + x];
    if let Some(p) = fb.bar1_pixel_ptr(x, y) {
        unsafe { sfence() };
        let got = unsafe { p.read_volatile() };
        crate::kprintln!(
            "[fb] post-redraw BAR1 verify ({} gen={} ({},{}) shadow={:#010x} bar1={:#010x} match={})",
            tag,
            generation,
            x,
            y,
            expected,
            got,
            got == expected,
        );
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn copy_packed_rows_to_bar1(
    fb: &Framebuffer,
    src_base: *const u32,
    x: usize,
    y: usize,
    copy_w: usize,
    copy_h: usize,
    src_stride: usize,
    avx2: bool,
) {
    let shift_bytes = bar1_vram_shift_bytes();
    let dst_stride = fb.stride as usize;
    for row in 0..copy_h {
        let Some(clip) = clip_bar1_row_words(x, y + row, copy_w, dst_stride, shift_bytes) else {
            continue;
        };
        let src_off = (y + row) * src_stride + x + clip.skip_pixels;
        let src_ptr = unsafe { src_base.add(src_off) };
        let dst_ptr = unsafe { fb.ptr.add(clip.bar1_word_offset) };
        #[cfg(feature = "avx2")]
        if avx2 {
            unsafe { stream_u32_row_avx2(src_ptr, dst_ptr, clip.len_pixels) };
        } else {
            unsafe { core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, clip.len_pixels) };
        }
        #[cfg(not(feature = "avx2"))]
        {
            let _ = avx2;
            unsafe { core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, clip.len_pixels) };
        }
    }
    #[cfg(feature = "avx2")]
    if avx2 {
        unsafe { sfence() };
    }
}

pub(crate) fn on_service_bar1_changed(raw_bar1: Option<(Range<u64>, u64)>) {
    let revoked = {
        let mut st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
        let r = st.lifecycle.on_service_bar1_change(raw_bar1);
        if r {
            sync_bar1_atomics(&st.lifecycle);
        }
        r
    };
    if revoked {
        let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
        if !ptr.is_null() {
            unsafe { (*ptr).cursor_drawn = false };
        }
        crate::kprintln!("[fb] BAR1 console access revoked after guest BAR1/MEM_SPACE change");
    }
}

pub(crate) fn active_service_bar1_generation() -> Option<u64> {
    let st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
    st.lifecycle.active_generation()
}

pub(crate) fn service_owns_physical_display() -> bool {
    let st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
    st.lifecycle.service_owns_physical_display()
}

pub(crate) fn suspend_bar1_for_teardown() {
    let suspended = {
        let mut st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
        let changed = st.lifecycle.begin_teardown();
        if changed {
            sync_bar1_atomics(&st.lifecycle);
        }
        changed
    };
    if suspended {
        let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
        if !ptr.is_null() {
            unsafe { (*ptr).cursor_drawn = false };
        }
    }
}

pub(crate) fn suspend_bar1_for_teardown_generation(generation: u64) {
    let suspended = {
        let mut st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
        let changed = st.lifecycle.begin_teardown_for(generation);
        if changed {
            sync_bar1_atomics(&st.lifecycle);
        }
        changed
    };
    if suspended {
        let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
        if !ptr.is_null() {
            unsafe { (*ptr).cursor_drawn = false };
        }
    }
}

pub(crate) fn restore_host_bar1_and_redraw(
    flr_ok: bool,
    quarantined: bool,
    bar1_aperture_ok: bool,
    bar1_block_diag: Option<u32>,
    restored_from: Option<u32>,
) {
    let restored = {
        let mut st = BAR1_CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
        let ok = st.lifecycle.restore_host(flr_ok, quarantined, bar1_aperture_ok);
        if ok {
            st.advertised_lfb_base = None;
            st.snapshot = None;
        }
        sync_bar1_atomics(&st.lifecycle);
        ok
    };
    let blk_val = bar1_block_diag.unwrap_or(0);
    let from_val = restored_from.unwrap_or(blk_val);
    if restored {
        crate::kprintln!(
            "[fb] host BAR1 restored (flr_ok={} bar1_blk={:#010x} from={:#010x}); redrawing desktop",
            flr_ok,
            blk_val,
            from_val,
        );
        redraw_full_shadow_to_bar1();
        if let Some(geom) = console_geometry() {
            verify_post_redraw_bar1_pixel("post-flr-top", 0, (geom.width as usize) / 4, 4);
            verify_post_redraw_bar1_pixel(
                "post-flr-mid",
                0,
                (geom.width as usize) / 4,
                (geom.height as usize) / 2,
            );
        }
    } else {
        crate::kprintln!(
            "[fb] keeping host BAR1 suspended after teardown (flr_ok={} quarantined={} aperture_ok={} bar1_blk={:#010x})",
            flr_ok,
            quarantined,
            bar1_aperture_ok,
            blk_val,
        );
    }
}

fn redraw_full_shadow_to_bar1() {
    if !bar1_writes_allowed() {
        return;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    fb.cursor_drawn = false;
    fb.flush_shadow_rect(0, 0, fb.width, fb.height);
    if is_live_cursor_active() {
        let (cx, cy) = live_cursor_pos();
        fb.draw_cursor(cx, cy);
    }
}

/// Snapshot of live desktop framebuffer present telemetry.
#[derive(Clone, Copy)]
pub struct UiPresentStats {
    pub mode: &'static str,
    pub last_us: u64,
    pub avg_us: u64,
    pub gpu_blits: u64,
    pub cpu_blits: u64,
    pub total_bytes: u64,
}

/// Physical addresses and geometry of the live UEFI GOP framebuffer and RAM shadow buffer.
#[derive(Clone, Copy)]
pub(crate) struct LiveFbInfo {
    pub bar1_ptr: u64,
    pub shadow_ptr: u64,
    pub shadow_len_px: usize,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub is_bgrx: bool,
}

#[inline]
pub fn has_avx2() -> bool {
    #[cfg(not(feature = "avx2"))]
    {
        false
    }
    #[cfg(feature = "avx2")]
    match UI_AVX2_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let ok = SimdCaps::detect().avx2;
            UI_AVX2_CACHE.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }
}

pub fn ui_present_stats() -> UiPresentStats {
    let gpu = UI_GPU_BLITS.load(Ordering::Relaxed);
    let cpu = UI_CPU_BLITS.load(Ordering::Relaxed);
    let total_blits = gpu.saturating_add(cpu);
    let total_us = UI_TOTAL_US.load(Ordering::Relaxed);
    let mode = if crate::gpu_compositor::is_gpu_active() {
        "RTX 2070 GPU Compositor"
    } else if crate::nvgpu_ui::is_ready() {
        "RTX 2070 DMA"
    } else if has_avx2() {
        "AVX2 WC"
    } else {
        "Scalar WC"
    };
    UiPresentStats {
        mode,
        last_us: UI_LAST_US.load(Ordering::Relaxed),
        avg_us: if total_blits > 0 { total_us / total_blits } else { 0 },
        gpu_blits: gpu,
        cpu_blits: cpu,
        total_bytes: UI_TOTAL_BYTES.load(Ordering::Relaxed),
    }
}

pub(crate) fn live_fb_info() -> Option<LiveFbInfo> {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    let fb = unsafe { &*ptr };
    Some(LiveFbInfo {
        bar1_ptr: fb.ptr as u64,
        shadow_ptr: fb.shadow.as_ptr() as u64,
        shadow_len_px: fb.shadow.len(),
        width: fb.width,
        height: fb.height,
        stride: fb.stride,
        is_bgrx: fb.format == PixelFormat::Bgrx8,
    })
}

/// Zero-copy read-only borrow of the live desktop RAM shadow buffer (`width * height * 4` bytes).
pub(crate) fn with_shadow_bytes<R>(f: impl FnOnce(u32, u32, usize, &[u8]) -> R) -> Option<R> {
    if !crate::gpu_compositor::sync_front_to_shadow_if_needed() {
        return None;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    let fb = unsafe { &*ptr };
    if fb.width == 0 || fb.height == 0 || fb.shadow.is_empty() {
        return None;
    }
    let px_count = (fb.width as usize).saturating_mul(fb.height as usize);
    if fb.shadow.len() < px_count {
        return None;
    }
    let stride_bytes = (fb.width as usize).saturating_mul(4);
    let total_bytes = stride_bytes.saturating_mul(fb.height as usize);
    // SAFETY: `fb.shadow` is a live `Vec<u32>` on x86_64 little-endian holding packed XRGB8888 pixels.
    let bytes = unsafe { core::slice::from_raw_parts(fb.shadow.as_ptr() as *const u8, total_bytes) };
    Some(f(fb.width, fb.height, stride_bytes, bytes))
}

/// Visits every visible cursor mask pixel `(x, y, packed_xrgb)` for software scanout overlays.
pub(crate) fn for_each_cursor_pixel(mut f: impl FnMut(u32, u32, u32)) {
    let snap = cursor_snapshot();
    if !snap.on {
        return;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &*ptr };
    let black = fb.pack_rgb(8, 12, 20);
    let white = fb.pack_rgb(248, 250, 252);
    for (row, mask_row) in CURSOR_MASK.iter().enumerate() {
        let py = snap.y.saturating_add(row as u32);
        if py >= fb.height {
            break;
        }
        for (col, &m) in mask_row.iter().enumerate() {
            if m == 0 {
                continue;
            }
            let px = snap.x.saturating_add(col as u32);
            if px >= fb.width {
                break;
            }
            f(px, py, if m == 1 { black } else { white });
        }
    }
}

/// Copies the live desktop RAM shadow buffer into a packed byte buffer for PNG capture.
pub(crate) fn snapshot_shadow_bytes() -> Option<(u32, u32, usize, DesktopPixelFormat, Vec<u8>)> {
    if !crate::gpu_compositor::sync_front_to_shadow_if_needed() {
        return None;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    let fb = unsafe { &*ptr };
    if fb.width == 0 || fb.height == 0 || fb.shadow.is_empty() {
        return None;
    }
    let stride_bytes = (fb.width as usize).saturating_mul(4);
    let total_bytes = stride_bytes.saturating_mul(fb.height as usize);
    let mut out = Vec::with_capacity(total_bytes);
    for &px in fb.shadow.iter().take((fb.width as usize).saturating_mul(fb.height as usize)) {
        out.extend_from_slice(&px.to_le_bytes());
    }
    let fmt = if fb.format == PixelFormat::Bgrx8 {
        DesktopPixelFormat::Bgrx8
    } else {
        DesktopPixelFormat::Rgbx8
    };
    Some((fb.width, fb.height, stride_bytes, fmt, out))
}

pub(crate) fn write_shadow_pixels(src: &[u32]) {
    write_shadow_pixels_no_seq(src);
    mark_live_content_completed();
}

pub(crate) fn write_shadow_pixels_no_seq(src: &[u32]) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let n = fb.shadow.len().min(src.len());
    fb.shadow[..n].copy_from_slice(&src[..n]);
}

pub(crate) fn mark_live_content_completed() {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    fb.frame_seq = fb.frame_seq.wrapping_add(1);
    let seq = DESKTOP_CONTENT_SEQ.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    if SNAPSHOT_PUBLISH_ENABLED.load(Ordering::Acquire) {
        if crate::gpu_compositor::sync_front_to_shadow_if_needed() {
            fb.publish_shadow_snapshot(seq);
        }
    } else if !fb.publish_staging.is_empty() {
        fb.publish_staging = Vec::new();
    }
}

#[cfg(feature = "avx2")]
#[inline]
unsafe fn clflush_line(addr: usize) {
    unsafe {
        asm!("clflush [{}]", in(reg) (addr & !63usize), options(nostack, preserves_flags));
    }
}

#[cfg(feature = "avx2")]
#[target_feature(enable = "avx2")]
unsafe fn convert_rgba_row_avx2(
    src: *const u8,
    dst: *mut u32,
    count: usize,
    bgrx: bool,
    stream: bool,
) {
    let mask: __m256i = if bgrx {
        _mm256_setr_epi8(
            2, 1, 0, -128, 6, 5, 4, -128, 10, 9, 8, -128, 14, 13, 12, -128,
            2, 1, 0, -128, 6, 5, 4, -128, 10, 9, 8, -128, 14, 13, 12, -128,
        )
    } else {
        _mm256_setr_epi8(
            0, 1, 2, -128, 4, 5, 6, -128, 8, 9, 10, -128, 12, 13, 14, -128,
            0, 1, 2, -128, 4, 5, 6, -128, 8, 9, 10, -128, 12, 13, 14, -128,
        )
    };
    let mut i = 0usize;
    if stream {
        while i < count && ((unsafe { dst.add(i) } as usize) & 31) != 0 {
            let s = unsafe { core::slice::from_raw_parts(src.add(i * 4), 4) };
            unsafe { dst.add(i).write(pack_rgba_px(s, bgrx)) };
            i += 1;
        }
        let head = i;
        while i + 8 <= count {
            let v = unsafe { _mm256_loadu_si256(src.add(i * 4) as *const __m256i) };
            let p = _mm256_shuffle_epi8(v, mask);
            unsafe { _mm256_stream_si256(dst.add(i) as *mut __m256i, p) };
            i += 8;
        }
        let tail_start = i;
        while i < count {
            let s = unsafe { core::slice::from_raw_parts(src.add(i * 4), 4) };
            unsafe { dst.add(i).write(pack_rgba_px(s, bgrx)) };
            i += 1;
        }
        if head > 0 {
            unsafe { clflush_line(dst as usize) };
        }
        if tail_start < count {
            unsafe { clflush_line(dst.add(count - 1) as usize) };
        }
    } else {
        while i + 8 <= count {
            let v = unsafe { _mm256_loadu_si256(src.add(i * 4) as *const __m256i) };
            let p = _mm256_shuffle_epi8(v, mask);
            unsafe { _mm256_storeu_si256(dst.add(i) as *mut __m256i, p) };
            i += 8;
        }
        while i < count {
            let s = unsafe { core::slice::from_raw_parts(src.add(i * 4), 4) };
            unsafe { dst.add(i).write(pack_rgba_px(s, bgrx)) };
            i += 1;
        }
    }
}

#[cfg(feature = "avx2")]
#[target_feature(enable = "avx2")]
unsafe fn stream_u32_row_avx2(src: *const u32, dst: *mut u32, count: usize) {
    let mut i = 0usize;
    while i < count && ((unsafe { dst.add(i) } as usize) & 31) != 0 {
        unsafe { dst.add(i).write(*src.add(i)) };
        i += 1;
    }
    while i + 8 <= count {
        let v = unsafe { _mm256_loadu_si256(src.add(i) as *const __m256i) };
        unsafe { _mm256_stream_si256(dst.add(i) as *mut __m256i, v) };
        i += 8;
    }
    while i < count {
        unsafe { dst.add(i).write(*src.add(i)) };
        i += 1;
    }
}

/// Measures paired full-screen `shadow -> BAR1` CPU present timings `(scalar_us, avx2_us)`.
pub(crate) fn bench_cpu_present_bar1(iters: usize) -> Option<(u64, u64)> {
    if !bar1_writes_allowed() || bar1_vram_shift_bytes() != 0 {
        return None;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    let fb = unsafe { &mut *ptr };
    let w = fb.width as usize;
    let h = fb.height as usize;
    let stride = fb.stride as usize;
    if w == 0 || h == 0 || fb.shadow.len() != w * h {
        return None;
    }
    let was_cursor = fb.cursor_drawn;
    let (cx, cy) = (fb.cursor_x, fb.cursor_y);
    if was_cursor {
        fb.hide_cursor();
    }
    let avx2 = has_avx2();
    let rounds = iters.max(1);
    let mut scalar_ns = 0u64;
    let mut avx2_ns = 0u64;

    let run_scalar = |fb: &Framebuffer| {
        for y in 0..h {
            let src = &fb.shadow[y * w..(y + 1) * w];
            let dst = unsafe { fb.ptr.add(y * stride) };
            for (x, &px) in src.iter().enumerate() {
                unsafe { dst.add(x).write_volatile(px) };
            }
        }
    };
    let run_avx2 = |fb: &Framebuffer| {
        for y in 0..h {
            let src = unsafe { fb.shadow.as_ptr().add(y * w) };
            let dst = unsafe { fb.ptr.add(y * stride) };
            #[cfg(feature = "avx2")]
            if avx2 {
                unsafe { stream_u32_row_avx2(src, dst, w) };
            } else {
                unsafe { core::ptr::copy_nonoverlapping(src, dst, w) };
            }
            #[cfg(not(feature = "avx2"))]
            {
                let _ = avx2;
                unsafe { core::ptr::copy_nonoverlapping(src, dst, w) };
            }
        }
        #[cfg(feature = "avx2")]
        if avx2 {
            unsafe { sfence() };
        }
    };

    // Warmup one pair, then alternate A/B rounds.
    run_scalar(fb);
    run_avx2(fb);
    for _ in 0..rounds {
        let t0 = crate::cpu::now_nanos();
        run_scalar(fb);
        scalar_ns = scalar_ns.saturating_add(crate::cpu::now_nanos().saturating_sub(t0));
        let t1 = crate::cpu::now_nanos();
        run_avx2(fb);
        avx2_ns = avx2_ns.saturating_add(crate::cpu::now_nanos().saturating_sub(t1));
    }
    if was_cursor {
        fb.draw_cursor(cx, cy);
    }
    Some((
        (scalar_ns / (rounds as u64 * 1000)).max(1),
        (avx2_ns / (rounds as u64 * 1000)).max(1),
    ))
}

static DIAG_FB_ADDR: AtomicU64 = AtomicU64::new(0);
static DIAG_FB_STRIDE: AtomicU32 = AtomicU32::new(0);
static DIAG_FB_WIDTH: AtomicU32 = AtomicU32::new(0);
static DIAG_FB_HEIGHT: AtomicU32 = AtomicU32::new(0);

static LIVE_FB_PTR: AtomicPtr<Framebuffer> = AtomicPtr::new(core::ptr::null_mut());
static LIVE_CURSOR_X: AtomicU32 = AtomicU32::new(0);
static LIVE_CURSOR_Y: AtomicU32 = AtomicU32::new(0);
static LIVE_CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);
static CANVAS_DIRTY: AtomicBool = AtomicBool::new(false);
static CANVAS_DOUBLEBUF: AtomicBool = AtomicBool::new(false);
static CANVAS_PRESENTED: AtomicBool = AtomicBool::new(false);
static CANVAS_SHOW_CURSOR: AtomicBool = AtomicBool::new(true);
static mut CANVAS_BACKBUF: Vec<u32> = Vec::new();

pub fn register_live_fb(fb: &mut Framebuffer, cx: u32, cy: u32) {
    LIVE_CURSOR_X.store(cx, Ordering::Relaxed);
    LIVE_CURSOR_Y.store(cy, Ordering::Relaxed);
    LIVE_FB_PTR.store(fb as *mut Framebuffer, Ordering::Release);
}

pub fn sync_live_cursor(cx: u32, cy: u32) {
    LIVE_CURSOR_X.store(cx, Ordering::Relaxed);
    LIVE_CURSOR_Y.store(cy, Ordering::Relaxed);
}

/// Returns the most up-to-date hardware cursor position (including mid-inference moves),
/// preventing `render_cranpose_frame` from redrawing the cursor back at a stale coordinate.
pub fn live_cursor_pos() -> (u32, u32) {
    (
        LIVE_CURSOR_X.load(Ordering::Relaxed),
        LIVE_CURSOR_Y.load(Ordering::Relaxed),
    )
}

pub fn is_live_cursor_active() -> bool {
    LIVE_CURSOR_ACTIVE.load(Ordering::Relaxed)
}

/// Called periodically on Core 0 right between transformer layers so USB mouse motion
/// updates the GOP hardware cursor smoothly (~60-120 Hz) and thermal/fan control tracks
/// die temperature every 200 ms even during long prefill or NVMe model loading.
pub fn pump_live_mid_inference() {
    pump_live_without_net_inner(true);
    crate::net::poll();
}

/// Same cooperative cursor, audio, and thermal pump without polling `net::poll()`,
/// safe to call from blocking NIC loops that already hold `NET_STATE`.
/// Passes `busy = false` so ordinary network/HTTP waits never promote idle cores out of `P2`.
pub fn pump_live_without_net() {
    pump_live_without_net_inner(false);
}

fn pump_live_without_net_inner(llm_busy: bool) {
    crate::xhci::poll_transfers_only();
    crate::ps2::poll();
    let (dx, dy, abs) = crate::input::take_live_pointer_delta();
    if dx != 0 || dy != 0 || abs.is_some() {
        let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
        if !ptr.is_null() {
            let fb = unsafe { &mut *ptr };
            let max_x = fb.width.saturating_sub(1);
            let max_y = fb.height.saturating_sub(1);
            let (nx, ny) = if let Some((ax, ay)) = abs {
                (
                    ((ax as u64 * max_x as u64) / 32767) as u32,
                    ((ay as u64 * max_y as u64) / 32767) as u32,
                )
            } else {
                let cx = LIVE_CURSOR_X.load(Ordering::Relaxed) as i32;
                let cy = LIVE_CURSOR_Y.load(Ordering::Relaxed) as i32;
                (
                    (cx + dx).clamp(0, max_x as i32) as u32,
                    (cy + dy).clamp(0, max_y as i32) as u32,
                )
            };
            LIVE_CURSOR_X.store(nx, Ordering::Relaxed);
            LIVE_CURSOR_Y.store(ny, Ordering::Relaxed);
            LIVE_CURSOR_ACTIVE.store(true, Ordering::Relaxed);
            fb.draw_cursor(nx, ny);
        }
    }
    crate::hda::poll();
    crate::power::tick(llm_busy);
    crate::tasks::sample();
}

pub fn register_diag_fb(info: &FramebufferInfo) {
    DIAG_FB_ADDR.store(info.phys_addr, Ordering::Relaxed);
    DIAG_FB_STRIDE.store(info.stride_pixels, Ordering::Relaxed);
    DIAG_FB_WIDTH.store(info.width, Ordering::Relaxed);
    DIAG_FB_HEIGHT.store(info.height, Ordering::Relaxed);
}

fn glyph_5x7(ch: u8) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        b'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        b'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        b'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        b'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        b'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        b'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        b'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        b'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        b'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        b'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        b'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        b'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        b'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        b'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        b'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        b'0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        b'3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        b'5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        b'6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        b':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        b';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        b',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        b'/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        b'\\' => [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01],
        b'|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        b'+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        b'*' => [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00],
        b'_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        b'(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        b')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        b'[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        b']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        b'{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        b'}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        b'<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        b'>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        b'=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        b'#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        b'%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        b'@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        b'$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        b'&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        b'^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        b'~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        b'`' => [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        b'"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        b'?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        b' ' => [0x00; 7],
        _ => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
    }
}

/// Paints a high-contrast panic banner directly onto the GOP framebuffer using a
/// built-in 5x7 bitmap font so panics remain readable on machines without serial output.
pub fn diag_panic_banner(msg: &str) {
    if !bar1_writes_allowed() || bar1_vram_shift_bytes() != 0 {
        return;
    }
    let base = DIAG_FB_ADDR.load(Ordering::Relaxed);
    let stride = DIAG_FB_STRIDE.load(Ordering::Relaxed) as usize;
    let width = DIAG_FB_WIDTH.load(Ordering::Relaxed) as usize;
    let height = DIAG_FB_HEIGHT.load(Ordering::Relaxed) as usize;
    if base == 0 || stride == 0 || width < 64 || height < 64 {
        return;
    }
    let ptr = base as *mut u32;
    let banner_h = height.min(260);
    for y in 0..banner_h {
        let bg = if y < 24 { 0x00F9_7316 } else { 0x001C_0A0A };
        for x in 0..width {
            unsafe { ptr.add(y * stride + x).write_volatile(bg) };
        }
    }
    let scale = 2usize;
    let char_w = 6 * scale;
    let char_h = 9 * scale;
    let mut cx = 16usize;
    let mut cy = 36usize;
    for b in msg.bytes() {
        if b == b'\n' || cx + char_w >= width.saturating_sub(16) {
            cx = 16;
            cy += char_h;
            if cy + char_h >= banner_h.saturating_sub(8) {
                break;
            }
            if b == b'\n' {
                continue;
            }
        }
        let rows = glyph_5x7(b);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5usize {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = cy + ry * scale + sy;
                            if px < width && py < banner_h {
                                unsafe { ptr.add(py * stride + px).write_volatile(0x00FF_FFFF) };
                            }
                        }
                    }
                }
            }
        }
        cx += char_w;
    }
}

pub fn take_canvas_dirty() -> bool {
    CANVAS_DIRTY.swap(false, Ordering::AcqRel)
}

pub fn canvas_begin_script() {
    CANVAS_DIRTY.store(false, Ordering::Release);
    CANVAS_DOUBLEBUF.store(false, Ordering::Release);
    CANVAS_PRESENTED.store(false, Ordering::Release);
    CANVAS_SHOW_CURSOR.store(true, Ordering::Release);
}

pub fn canvas_set_cursor(show: bool) {
    CANVAS_SHOW_CURSOR.store(show, Ordering::Release);
}

/// Enables tear-free RAM double-buffering for 60 FPS CranScript animations/games.
pub fn canvas_begin_doublebuf() {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &*ptr };
    let need = (fb.width as usize).saturating_mul(fb.height as usize);
    unsafe {
        let bb = &mut *(&raw mut CANVAS_BACKBUF);
        if bb.len() != need {
            bb.resize(need, 0);
        }
    }
    CANVAS_DOUBLEBUF.store(true, Ordering::Release);
}

/// Blits the completed RAM backbuffer to the PAT-WC GOP framebuffer in one sequential pass,
/// updates USB/PS2 pointer state, keeps the hardware cursor steady, and pumps HDA timers.
pub fn canvas_present() {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if !ptr.is_null() && CANVAS_DOUBLEBUF.load(Ordering::Acquire) {
        let fb = unsafe { &mut *ptr };
        let bar1_ok = bar1_writes_allowed();
        if bar1_ok {
            fb.hide_cursor();
        }
        let w = fb.width as usize;
        let h = fb.height as usize;
        unsafe {
            let bb = &*(&raw const CANVAS_BACKBUF);
            if bb.len() >= w * h {
                if bar1_ok {
                    copy_packed_rows_to_bar1(fb, bb.as_ptr(), 0, 0, w, h, w, false);
                }
                if fb.shadow.len() == w * h {
                    fb.shadow.copy_from_slice(&bb[..w * h]);
                    fb.mark_content_completed();
                }
            }
        }
        CANVAS_DIRTY.store(true, Ordering::Release);
        CANVAS_PRESENTED.store(true, Ordering::Release);
    }
    pump_live_mid_inference();
    if CANVAS_SHOW_CURSOR.load(Ordering::Acquire) && is_live_cursor_active() && !ptr.is_null() {
        let fb = unsafe { &mut *ptr };
        let (cx, cy) = live_cursor_pos();
        fb.draw_cursor(cx, cy);
    }
}

/// Finishes a CranScript canvas session: flushes an unpresented backbuffer if needed,
/// frees the temporary RAM backbuffer, and returns `(drew_canvas, was_interactive_loop)`.
pub fn canvas_end_script() -> (bool, bool) {
    let was_db = CANVAS_DOUBLEBUF.swap(false, Ordering::AcqRel);
    let presented = CANVAS_PRESENTED.swap(false, Ordering::AcqRel);
    let dirty = CANVAS_DIRTY.swap(false, Ordering::AcqRel);
    if was_db {
        if dirty && !presented {
            let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
            if !ptr.is_null() {
                let fb = unsafe { &mut *ptr };
                let bar1_ok = bar1_writes_allowed();
                if bar1_ok {
                    fb.hide_cursor();
                }
                let w = fb.width as usize;
                let h = fb.height as usize;
                unsafe {
                    let bb = &*(&raw const CANVAS_BACKBUF);
                    if bb.len() >= w * h {
                        if bar1_ok {
                            copy_packed_rows_to_bar1(fb, bb.as_ptr(), 0, 0, w, h, w, false);
                        }
                        if fb.shadow.len() == w * h {
                            fb.shadow.copy_from_slice(&bb[..w * h]);
                            fb.frame_seq = fb.frame_seq.wrapping_add(1);
                            fb.mark_content_completed();
                        }
                    }
                }
            }
        }
        unsafe {
            *(&raw mut CANVAS_BACKBUF) = Vec::new();
        }
    }
    (dirty || presented, presented)
}

pub fn canvas_dims() -> (u32, u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        (0, 0)
    } else {
        let fb = unsafe { &*ptr };
        (fb.width, fb.height)
    }
}

#[inline]
unsafe fn canvas_target(fb: &mut Framebuffer) -> (*mut u32, usize) {
    let w = fb.width as usize;
    let h = fb.height as usize;
    if CANVAS_DOUBLEBUF.load(Ordering::Relaxed) {
        let bb = unsafe { &mut *(&raw mut CANVAS_BACKBUF) };
        if bb.len() >= w * h {
            return (bb.as_mut_ptr(), w);
        }
    }
    if (!bar1_writes_allowed() || bar1_vram_shift_bytes() != 0) && fb.shadow.len() >= w * h {
        return (fb.shadow.as_mut_ptr(), w);
    }
    if fb.cursor_drawn {
        fb.hide_cursor();
    }
    (fb.ptr, fb.stride as usize)
}

pub fn canvas_clear(rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let px = fb.pack_rgb(((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8);
    let (dst, stride) = unsafe { canvas_target(fb) };
    let w = fb.width as usize;
    let h = fb.height as usize;
    if stride == w {
        let slice = unsafe { core::slice::from_raw_parts_mut(dst, w * h) };
        slice.fill(px);
    } else {
        for y in 0..h {
            let row = unsafe { core::slice::from_raw_parts_mut(dst.add(y * stride), w) };
            row.fill(px);
        }
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_pixel(x: i64, y: i64, rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || x < 0 || y < 0 {
        return;
    }
    let fb = unsafe { &mut *ptr };
    if (x as u32) >= fb.width || (y as u32) >= fb.height {
        return;
    }
    let px = fb.pack_rgb(((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8);
    let (dst, stride) = unsafe { canvas_target(fb) };
    unsafe { dst.add((y as usize) * stride + x as usize).write(px) };
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_rect(x: i64, y: i64, w: i64, h: i64, rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let x0 = x.max(0).min(fb.width as i64) as usize;
    let y0 = y.max(0).min(fb.height as i64) as usize;
    let x1 = (x + w).max(0).min(fb.width as i64) as usize;
    let y1 = (y + h).max(0).min(fb.height as i64) as usize;
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let px = fb.pack_rgb(((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8);
    let (dst, stride) = unsafe { canvas_target(fb) };
    let span = x1 - x0;
    for py in y0..y1 {
        let row = unsafe { core::slice::from_raw_parts_mut(dst.add(py * stride + x0), span) };
        row.fill(px);
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_grad_v(x: i64, y: i64, w: i64, h: i64, rgb_top: u32, rgb_bot: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || w <= 0 || h <= 0 {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let x0 = x.max(0).min(fb.width as i64) as usize;
    let y0 = y.max(0).min(fb.height as i64) as usize;
    let x1 = (x + w).max(0).min(fb.width as i64) as usize;
    let y1 = (y + h).max(0).min(fb.height as i64) as usize;
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let (dst, stride) = unsafe { canvas_target(fb) };
    let r0 = ((rgb_top >> 16) & 0xFF) as i32;
    let g0 = ((rgb_top >> 8) & 0xFF) as i32;
    let b0 = (rgb_top & 0xFF) as i32;
    let r1 = ((rgb_bot >> 16) & 0xFF) as i32;
    let g1 = ((rgb_bot >> 8) & 0xFF) as i32;
    let b1 = (rgb_bot & 0xFF) as i32;
    let den = (h - 1).max(1) as i32;
    let span = x1 - x0;
    for py in y0..y1 {
        let t = (py as i64 - y).clamp(0, h - 1) as i32;
        let r = (r0 + ((r1 - r0) * t) / den) as u8;
        let g = (g0 + ((g1 - g0) * t) / den) as u8;
        let b = (b0 + ((b1 - b0) * t) / den) as u8;
        let px = fb.pack_rgb(r, g, b);
        let row = unsafe { core::slice::from_raw_parts_mut(dst.add(py * stride + x0), span) };
        row.fill(px);
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_line(mut x0: i64, mut y0: i64, x1: i64, y1: i64, rgb: u32) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let w = fb.width as i64;
    let h = fb.height as i64;
    let px = fb.pack_rgb(((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8);
    let (dst, stride) = unsafe { canvas_target(fb) };
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut steps = 0usize;
    loop {
        if x0 >= 0 && y0 >= 0 && x0 < w && y0 < h {
            unsafe { dst.add((y0 as usize) * stride + x0 as usize).write(px) };
        }
        if (x0 == x1 && y0 == y1) || steps > 4096 {
            break;
        }
        steps += 1;
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_circle(cx: i64, cy: i64, r: i64, rgb: u32) {
    if r <= 0 {
        canvas_pixel(cx, cy, rgb);
        return;
    }
    let mut x = r;
    let mut y = 0i64;
    let mut err = 1 - r;
    while x >= y {
        canvas_pixel(cx + x, cy + y, rgb);
        canvas_pixel(cx + y, cy + x, rgb);
        canvas_pixel(cx - y, cy + x, rgb);
        canvas_pixel(cx - x, cy + y, rgb);
        canvas_pixel(cx - x, cy - y, rgb);
        canvas_pixel(cx - y, cy - x, rgb);
        canvas_pixel(cx + y, cy - x, rgb);
        canvas_pixel(cx + x, cy - y, rgb);
        y += 1;
        if err < 0 {
            err += 2 * y + 1;
        } else {
            x -= 1;
            err += 2 * (y - x) + 1;
        }
    }
}

pub fn canvas_fill_circle(cx: i64, cy: i64, r: i64, rgb: u32) {
    if r <= 0 {
        canvas_pixel(cx, cy, rgb);
        return;
    }
    let mut x = r;
    let mut y = 0i64;
    let mut err = 1 - r;
    while x >= y {
        canvas_rect(cx - x, cy + y, 2 * x + 1, 1, rgb);
        canvas_rect(cx - x, cy - y, 2 * x + 1, 1, rgb);
        canvas_rect(cx - y, cy + x, 2 * y + 1, 1, rgb);
        canvas_rect(cx - y, cy - x, 2 * y + 1, 1, rgb);
        y += 1;
        if err < 0 {
            err += 2 * y + 1;
        } else {
            x -= 1;
            err += 2 * (y - x) + 1;
        }
    }
}

pub fn canvas_tri(x0: i64, y0: i64, x1: i64, y1: i64, x2: i64, y2: i64, rgb: u32) {
    canvas_line(x0, y0, x1, y1, rgb);
    canvas_line(x1, y1, x2, y2, rgb);
    canvas_line(x2, y2, x0, y0, rgb);
}

/// Fast scanline-filled flat-shaded triangle rasterizer for bare-metal 3D meshes.
pub fn canvas_fill_tri(
    mut x0: i64,
    mut y0: i64,
    mut x1: i64,
    mut y1: i64,
    mut x2: i64,
    mut y2: i64,
    rgb: u32,
) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    if y0 > y1 {
        core::mem::swap(&mut x0, &mut x1);
        core::mem::swap(&mut y0, &mut y1);
    }
    if y1 > y2 {
        core::mem::swap(&mut x1, &mut x2);
        core::mem::swap(&mut y1, &mut y2);
    }
    if y0 > y1 {
        core::mem::swap(&mut x0, &mut x1);
        core::mem::swap(&mut y0, &mut y1);
    }
    if y0 == y2 {
        return;
    }
    let w = fb.width as i64;
    let h = fb.height as i64;
    let px = fb.pack_rgb(((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8);
    let (dst, stride) = unsafe { canvas_target(fb) };

    let total_h = (y2 - y0).max(1);
    let y_start = y0.max(0);
    let y_end = y2.min(h - 1);
    for y in y_start..=y_end {
        let second_half = y > y1 || y1 == y0;
        let seg_h = if second_half {
            (y2 - y1).max(1)
        } else {
            (y1 - y0).max(1)
        };
        let mut ax = x0 + ((x2 - x0) * (y - y0)) / total_h;
        let mut bx = if second_half {
            x1 + ((x2 - x1) * (y - y1)) / seg_h
        } else {
            x0 + ((x1 - x0) * (y - y0)) / seg_h
        };
        if ax > bx {
            core::mem::swap(&mut ax, &mut bx);
        }
        let lx = ax.max(0);
        let rx = bx.min(w - 1);
        if rx >= lx {
            let span = (rx - lx + 1) as usize;
            let row = unsafe {
                core::slice::from_raw_parts_mut(dst.add((y as usize) * stride + lx as usize), span)
            };
            row.fill(px);
        }
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

/// Native Ring-0 DDA 3D Raycaster rendering textured procedural walls, directional lighting,
/// distance fog, and sky/floor gradients directly into the canvas viewport at 60 FPS.
#[allow(clippy::too_many_arguments)]
pub fn canvas_raycast(
    px: f64,
    py: f64,
    angle: f64,
    map: &str,
    map_w: usize,
    map_h: usize,
    vx: i64,
    vy: i64,
    vw: i64,
    vh: i64,
) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() || map_w == 0 || map_h == 0 || vw <= 4 || vh <= 4 {
        return;
    }
    let bytes = map.as_bytes();
    if bytes.len() < map_w * map_h {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let x0 = vx.max(0).min(fb.width as i64) as usize;
    let y0 = vy.max(0).min(fb.height as i64) as usize;
    let x1 = (vx + vw).max(0).min(fb.width as i64) as usize;
    let y1 = (vy + vh).max(0).min(fb.height as i64) as usize;
    if x1 <= x0 + 2 || y1 <= y0 + 2 {
        return;
    }
    let view_w = x1 - x0;
    let view_h = y1 - y0;
    let half_h = view_h / 2;
    let (dst, stride) = unsafe { canvas_target(fb) };

    // 1. Paint smooth dark-cyber sky and perspective-shaded floor gradients
    for row in 0..view_h {
        let px_col = if row < half_h {
            let t = (row as i32 * 255) / (half_h.max(1) as i32);
            fb.pack_rgb((8 + t / 18) as u8, (14 + t / 12) as u8, (30 + t / 7) as u8)
        } else {
            let t = ((row - half_h) as i32 * 255) / (half_h.max(1) as i32);
            fb.pack_rgb((14 + t / 9) as u8, (18 + t / 8) as u8, (26 + t / 7) as u8)
        };
        let slice = unsafe {
            core::slice::from_raw_parts_mut(dst.add((y0 + row) * stride + x0), view_w)
        };
        slice.fill(px_col);
    }

    // 2. Cast 2-pixel-wide DDA columns across the viewport (~66 deg FOV)
    let dir_x = libm::cos(angle);
    let dir_y = libm::sin(angle);
    let plane_x = -dir_y * 0.66;
    let plane_y = dir_x * 0.66;
    let step_x_px = 2usize;

    let mut col = 0usize;
    while col < view_w {
        let cam_x = 2.0 * (col as f64) / (view_w as f64) - 1.0;
        let ray_dx = dir_x + plane_x * cam_x;
        let ray_dy = dir_y + plane_y * cam_x;

        let mut map_x = libm::floor(px) as i32;
        let mut map_y = libm::floor(py) as i32;
        let delta_x = if libm::fabs(ray_dx) < 1e-9 { 1e30 } else { libm::fabs(1.0 / ray_dx) };
        let delta_y = if libm::fabs(ray_dy) < 1e-9 { 1e30 } else { libm::fabs(1.0 / ray_dy) };

        let (step_x, mut side_dx) = if ray_dx < 0.0 {
            (-1i32, (px - map_x as f64) * delta_x)
        } else {
            (1i32, (map_x as f64 + 1.0 - px) * delta_x)
        };
        let (step_y, mut side_dy) = if ray_dy < 0.0 {
            (-1i32, (py - map_y as f64) * delta_y)
        } else {
            (1i32, (map_y as f64 + 1.0 - py) * delta_y)
        };

        let mut hit = 0u8;
        let mut side = false;
        for _ in 0..48 {
            if side_dx < side_dy {
                side_dx += delta_x;
                map_x += step_x;
                side = false;
            } else {
                side_dy += delta_y;
                map_y += step_y;
                side = true;
            }
            if map_x < 0 || map_y < 0 || (map_x as usize) >= map_w || (map_y as usize) >= map_h {
                hit = b'1';
                break;
            }
            let cell = bytes[(map_y as usize) * map_w + (map_x as usize)];
            if cell != b'.' && cell != b' ' && cell != b'0' {
                hit = cell;
                break;
            }
        }

        if hit != 0 {
            let perp = if side {
                (side_dy - delta_y).max(0.08)
            } else {
                (side_dx - delta_x).max(0.08)
            };
            let line_h = ((view_h as f64) / perp) as i64;
            let draw_start = (half_h as i64 - line_h / 2).max(0) as usize;
            let draw_end = (half_h as i64 + line_h / 2).min(view_h as i64 - 1) as usize;

            // Compute fractional wall texture U coordinate [0..1)
            let wall_x_raw = if side { px + perp * ray_dx } else { py + perp * ray_dy };
            let wall_u = wall_x_raw - libm::floor(wall_x_raw);
            let tex_u = ((wall_u * 16.0) as usize) & 15;

            let (br, bg, bb) = match hit {
                b'1' | b'#' => (58.0, 128.0, 198.0),  // Steel cyber-blue brick
                b'2' | b'@' => (34.0, 211.0, 238.0),  // Neon cyan wall
                b'3' | b'+' => (245.0, 158.0, 11.0),  // Amber gold vault
                b'4' | b'$' => (34.0, 197.0, 94.0),   // Emerald exit portal
                b'5' | b'*' => (244.0, 63.0, 94.0),   // Crimson core
                _ => (167.0, 139.0, 250.0),           // Violet pillar
            };
            let side_mul = if side { 0.72 } else { 1.0 };
            let fog = (1.0 / (1.0 + perp * 0.20)).clamp(0.16, 1.0) * side_mul;

            let wall_top = half_h as i64 - line_h / 2;
            let lh_f = (line_h.max(1)) as f64;
            let col_w = step_x_px.min(view_w - col);
            for y in draw_start..=draw_end {
                let v = ((y as i64 - wall_top) as f64) / lh_f;
                let tex_v = ((v * 16.0) as usize) & 15;
                // Procedural cyber-brick / neon panel pattern
                let trim = if tex_v == 0 || tex_v == 15 {
                    1.22
                } else if (tex_v & 3) == 0 || ((tex_u + ((tex_v >> 2) & 1) * 4) & 7) == 0 {
                    0.76
                } else {
                    1.0
                };
                let shade = fog * trim;
                let r = (br * shade).clamp(0.0, 255.0) as u8;
                let g = (bg * shade).clamp(0.0, 255.0) as u8;
                let b = (bb * shade).clamp(0.0, 255.0) as u8;
                let pxc = fb.pack_rgb(r, g, b);
                unsafe {
                    let p = dst.add((y0 + y) * stride + x0 + col);
                    p.write(pxc);
                    if col_w > 1 {
                        p.add(1).write(pxc);
                    }
                }
            }
        }
        col += step_x_px;
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

pub fn canvas_text(x: i64, y: i64, text: &str, rgb: u32, scale: i64) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let sc = scale.clamp(1, 8) as usize;
    let px = fb.pack_rgb(((rgb >> 16) & 0xFF) as u8, ((rgb >> 8) & 0xFF) as u8, (rgb & 0xFF) as u8);
    let (dst, stride) = unsafe { canvas_target(fb) };
    let width = fb.width;
    let height = fb.height;
    let mut cx = x;
    let mut cy = y;
    for b in text.bytes() {
        if b == b'\n' {
            cx = x;
            cy += (9 * sc) as i64;
            continue;
        }
        let rows = glyph_5x7(b);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5usize {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..sc {
                        for sx in 0..sc {
                            let gx = cx + (rx * sc + sx) as i64;
                            let gy = cy + (ry * sc + sy) as i64;
                            if gx >= 0
                                && gy >= 0
                                && (gx as u32) < width
                                && (gy as u32) < height
                            {
                                unsafe {
                                    dst.add((gy as usize) * stride + gx as usize).write(px);
                                }
                            }
                        }
                    }
                }
            }
        }
        cx += (6 * sc) as i64;
    }
    CANVAS_DIRTY.store(true, Ordering::Release);
}

/// Draws a thin colored strip at the top of the GOP framebuffer for early boot
/// checkpoints or fatal exception visibility when no serial console is attached.
pub fn diag_strip(fraction_of_8: u32, color_xrgb: u32, height: u32) {
    if !bar1_writes_allowed() || bar1_vram_shift_bytes() != 0 {
        return;
    }
    let base = DIAG_FB_ADDR.load(Ordering::Relaxed);
    let stride = DIAG_FB_STRIDE.load(Ordering::Relaxed) as usize;
    let width = DIAG_FB_WIDTH.load(Ordering::Relaxed) as usize;
    if base == 0 || stride == 0 || width == 0 {
        return;
    }
    let fill_w = (width * (fraction_of_8.min(8) as usize)) / 8;
    let ptr = base as *mut u32;
    for y in 0..height as usize {
        for x in 0..fill_w {
            unsafe { ptr.add(y * stride + x).write_volatile(color_xrgb) };
        }
    }
}

const CURSOR_W: usize = 12;
const CURSOR_H: usize = 16;

// 1 = black outline, 2 = white fill, 0 = transparent
const CURSOR_MASK: [[u8; CURSOR_W]; CURSOR_H] = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0, 0],
    [1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0],
    [1, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 0],
    [1, 2, 2, 1, 2, 2, 1, 0, 0, 0, 0, 0],
    [1, 2, 1, 0, 1, 2, 2, 1, 0, 0, 0, 0],
    [1, 1, 0, 0, 1, 2, 2, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 2, 2, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
];

pub struct Framebuffer {
    ptr: *mut u32,
    shadow: Vec<u32>,
    publish_staging: Vec<u32>,
    blur_a: Vec<u32>,
    blur_b: Vec<u32>,
    blur_col_r: Vec<u32>,
    blur_col_g: Vec<u32>,
    blur_col_b: Vec<u32>,
    frame_seq: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: PixelFormat,
    cursor_drawn: bool,
    cursor_x: u32,
    cursor_y: u32,
    saved_under: [u32; CURSOR_W * CURSOR_H],
}

impl Framebuffer {
    pub fn new(info: FramebufferInfo) -> Self {
        let px_count = (info.width as usize).saturating_mul(info.height as usize);
        Self {
            ptr: info.phys_addr as *mut u32,
            shadow: alloc::vec![0u32; px_count],
            publish_staging: Vec::new(),
            blur_a: Vec::new(),
            blur_b: Vec::new(),
            blur_col_r: Vec::new(),
            blur_col_g: Vec::new(),
            blur_col_b: Vec::new(),
            frame_seq: 1,
            width: info.width,
            height: info.height,
            stride: info.stride_pixels,
            format: info.format,
            cursor_drawn: false,
            cursor_x: info.width / 2,
            cursor_y: info.height / 2,
            saved_under: [0; CURSOR_W * CURSOR_H],
        }
    }

    fn mark_content_completed(&mut self) {
        self.frame_seq = self.frame_seq.wrapping_add(1);
        let seq = DESKTOP_CONTENT_SEQ.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        if SNAPSHOT_PUBLISH_ENABLED.load(Ordering::Acquire) {
            self.publish_shadow_snapshot(seq);
        } else if !self.publish_staging.is_empty() {
            self.publish_staging = Vec::new();
        }
    }

    fn publish_shadow_snapshot(&mut self, seq: u64) {
        let px_count = (self.width as usize).saturating_mul(self.height as usize);
        if px_count == 0 || self.shadow.len() != px_count {
            return;
        }
        // Copy off-lock into BSP-owned staging buffer, then swap into `PUBLISHED_SNAPSHOT` under a
        // brief lock so AP readers never observe a half-copied desktop frame.
        if self.publish_staging.len() != px_count {
            self.publish_staging.resize(px_count, 0);
        }
        self.publish_staging.copy_from_slice(&self.shadow);
        {
            let mut snap = PUBLISHED_SNAPSHOT.lock();
            core::mem::swap(&mut snap.pixels, &mut self.publish_staging);
            snap.width = self.width;
            snap.height = self.height;
            snap.is_bgrx = self.format == PixelFormat::Bgrx8;
            snap.content_seq = seq;
        }
        PUBLISHED_SNAPSHOT_SEQ.store(seq, Ordering::Release);
    }

    #[inline]
    pub fn shadow_rgb(&self, x: u32, y: u32) -> (u8, u8, u8) {
        let fb_w = self.width as usize;
        let idx = (y as usize).saturating_mul(fb_w).saturating_add(x as usize);
        let px = self.shadow.get(idx).copied().unwrap_or(0);
        unpack_rgb_px(px, self.format == PixelFormat::Bgrx8)
    }

    #[inline]
    pub fn pack_rgb(&self, r: u8, g: u8, b: u8) -> u32 {
        match self.format {
            PixelFormat::Bgrx8 => (b as u32) | ((g as u32) << 8) | ((r as u32) << 16),
            PixelFormat::Rgbx8 => (r as u32) | ((g as u32) << 8) | ((b as u32) << 16),
        }
    }

    #[inline]
    fn unpack_rgb(&self, px: u32) -> (u8, u8, u8) {
        match self.format {
            PixelFormat::Bgrx8 => (((px >> 16) & 0xFF) as u8, ((px >> 8) & 0xFF) as u8, (px & 0xFF) as u8),
            PixelFormat::Rgbx8 => ((px & 0xFF) as u8, ((px >> 8) & 0xFF) as u8, ((px >> 16) & 0xFF) as u8),
        }
    }

    #[inline]
    fn sample_with_cursor(&self, x: usize, y: usize) -> (u8, u8, u8) {
        if self.cursor_drawn {
            let cx = self.cursor_x as usize;
            let cy = self.cursor_y as usize;
            if x >= cx && y >= cy {
                let rx = x - cx;
                let ry = y - cy;
                if rx < CURSOR_W && ry < CURSOR_H {
                    let m = CURSOR_MASK[ry][rx];
                    if m == 1 {
                        return (8, 12, 20);
                    } else if m == 2 {
                        return (248, 250, 252);
                    }
                }
            }
        }
        let idx = y * (self.width as usize) + x;
        let px = self.shadow.get(idx).copied().unwrap_or(0);
        self.unpack_rgb(px)
    }

    #[inline]
    fn bar1_pixel_ptr(&self, x: usize, y: usize) -> Option<*mut u32> {
        let shift_bytes = bar1_vram_shift_bytes();
        bar1_pixel_word_offset(x, y, self.stride as usize, shift_bytes)
            .map(|adj| unsafe { self.ptr.add(adj) })
    }

    pub fn hide_cursor(&mut self) {
        if !self.cursor_drawn {
            return;
        }
        if !bar1_writes_allowed() {
            self.cursor_drawn = false;
            return;
        }
        let cx = self.cursor_x as usize;
        let cy = self.cursor_y as usize;
        for row in 0..CURSOR_H {
            let y = cy + row;
            if y >= self.height as usize {
                break;
            }
            for col in 0..CURSOR_W {
                let x = cx + col;
                if x >= self.width as usize {
                    break;
                }
                if CURSOR_MASK[row][col] != 0
                    && let Some(p) = self.bar1_pixel_ptr(x, y)
                {
                    let px = self.saved_under[row * CURSOR_W + col];
                    unsafe { p.write_volatile(px) };
                }
            }
        }
        unsafe { sfence() };
        self.cursor_drawn = false;
    }

    #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
    pub fn reset_cursor_drawn(&mut self) {
        self.cursor_drawn = false;
    }

    pub fn draw_cursor_direct(&mut self, x: u32, y: u32, after_flip: bool) {
        if after_flip {
            self.cursor_drawn = false;
        }
        self.draw_cursor_inner(x, y, false);
    }

    pub fn draw_cursor(&mut self, x: u32, y: u32) {
        self.draw_cursor_inner(x, y, true);
    }

    fn draw_cursor_inner(&mut self, x: u32, y: u32, use_shadow: bool) {
        let clamped_x = x.min(self.width.saturating_sub(1));
        let clamped_y = y.min(self.height.saturating_sub(1));
        if !bar1_writes_allowed() {
            let moved = self.cursor_x != clamped_x || self.cursor_y != clamped_y;
            self.cursor_x = clamped_x;
            self.cursor_y = clamped_y;
            self.cursor_drawn = false;
            record_cursor_state(clamped_x, clamped_y, true, moved);
            if moved {
                self.frame_seq = self.frame_seq.wrapping_add(1);
            }
            return;
        }
        if self.cursor_drawn && self.cursor_x == clamped_x && self.cursor_y == clamped_y {
            record_cursor_state(clamped_x, clamped_y, true, false);
            return;
        }
        self.hide_cursor();
        self.cursor_x = clamped_x;
        self.cursor_y = clamped_y;
        let cx = self.cursor_x as usize;
        let cy = self.cursor_y as usize;
        let black = self.pack_rgb(8, 12, 20);
        let white = self.pack_rgb(248, 250, 252);
        let has_shadow =
            use_shadow && self.shadow.len() == (self.width as usize) * (self.height as usize);

        for row in 0..CURSOR_H {
            let py = cy + row;
            if py >= self.height as usize {
                break;
            }
            for col in 0..CURSOR_W {
                let px = cx + col;
                if px >= self.width as usize {
                    break;
                }
                let m = CURSOR_MASK[row][col];
                if m != 0
                    && let Some(p) = self.bar1_pixel_ptr(px, py)
                {
                    self.saved_under[row * CURSOR_W + col] = if has_shadow {
                        self.shadow[py * (self.width as usize) + px]
                    } else {
                        unsafe { p.read() }
                    };
                    unsafe {
                        p.write_volatile(if m == 1 { black } else { white });
                    }
                }
            }
        }
        unsafe { sfence() };
        self.cursor_drawn = true;
        record_cursor_state(self.cursor_x, self.cursor_y, true, true);
        self.frame_seq = self.frame_seq.wrapping_add(1);
    }

    /// Straight-alpha blends a solid rectangle into the RAM shadow buffer without flushing VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_shadow_rect_alpha(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        r: u8,
        g: u8,
        b: u8,
        a: u8,
    ) {
        if w <= 0 || h <= 0 || a == 0 {
            return;
        }
        let fb_w = self.width as usize;
        if self.shadow.len() != fb_w * (self.height as usize) {
            return;
        }
        let x0 = x.max(0).min(self.width as i32) as usize;
        let y0 = y.max(0).min(self.height as i32) as usize;
        let x1 = x.saturating_add(w).max(0).min(self.width as i32) as usize;
        let y1 = y.saturating_add(h).max(0).min(self.height as i32) as usize;
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        if a == 255 {
            let packed = self.pack_rgb(r, g, b);
            for row in y0..y1 {
                let start = row * fb_w + x0;
                self.shadow[start..row * fb_w + x1].fill(packed);
            }
            return;
        }
        let bgrx = self.format == PixelFormat::Bgrx8;
        #[cfg(feature = "avx2")]
        let avx2 = has_avx2();
        #[cfg(feature = "avx2")]
        let copy_w = x1 - x0;
        for row in y0..y1 {
            let start = row * fb_w + x0;
            #[cfg(feature = "avx2")]
            if avx2 {
                unsafe {
                    blend_solid_row_avx2(
                        self.shadow.as_mut_ptr().add(start),
                        copy_w,
                        r,
                        g,
                        b,
                        a,
                        bgrx,
                    );
                }
            } else {
                blend_solid_row_scalar(&mut self.shadow[start..row * fb_w + x1], r, g, b, a, bgrx);
            }
            #[cfg(not(feature = "avx2"))]
            blend_solid_row_scalar(&mut self.shadow[start..row * fb_w + x1], r, g, b, a, bgrx);
        }
    }

    /// Draws single-scale 5x7 ASCII text clipped to `clip` inside the RAM shadow buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_shadow_text(
        &mut self,
        x: i32,
        y: i32,
        clip_x0: i32,
        clip_y0: i32,
        clip_x1: i32,
        clip_y1: i32,
        text: &str,
        r: u8,
        g: u8,
        b: u8,
    ) {
        let fb_w = self.width as usize;
        if self.shadow.len() != fb_w * (self.height as usize) {
            return;
        }
        let cx0 = clip_x0.max(0).min(self.width as i32);
        let cy0 = clip_y0.max(0).min(self.height as i32);
        let cx1 = clip_x1.max(0).min(self.width as i32);
        let cy1 = clip_y1.max(0).min(self.height as i32);
        if cx1 <= cx0 || cy1 <= cy0 {
            return;
        }
        let packed = self.pack_rgb(r, g, b);
        let mut pen_x = x;
        for ch in text.bytes() {
            if pen_x >= cx1 {
                break;
            }
            if pen_x + 5 > cx0 {
                let rows = glyph_5x7(ch);
                for (ry, bits) in rows.iter().enumerate() {
                    let py = y + ry as i32;
                    if py < cy0 || py >= cy1 {
                        continue;
                    }
                    let row_off = (py as usize) * fb_w;
                    for rx in 0..5i32 {
                        if (bits & (1 << (4 - rx))) != 0 {
                            let px = pen_x + rx;
                            if px >= cx0 && px < cx1 {
                                self.shadow[row_off + px as usize] = packed;
                            }
                        }
                    }
                }
            }
            pen_x += 6;
        }
    }

    /// Composites a sub-rectangle of row-major straight-alpha RGBA8 pixels into `self.shadow`.
    #[allow(clippy::too_many_arguments)]
    /// Applies a fast 2-pass separable box blur to `self.shadow` behind any translucent pixels
    /// (`0 < alpha < 255`) of a composited glass window/popover surface.
    ///
    /// Opaque pixels (`alpha == 255`, e.g. Linux container viewports) and fully transparent pixels
    /// (`alpha == 0`, outside rounded glass corners) are left untouched with zero per-frame allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn frost_shadow_behind_rgba_rect(
        &mut self,
        dst_x: i32,
        dst_y: i32,
        w: u32,
        h: u32,
        src_x: u32,
        src_y: u32,
        src_stride_px: u32,
        rgba: &[u8],
        radius: u32,
    ) {
        if w == 0 || h == 0 || radius == 0 {
            return;
        }
        let fb_w = self.width as usize;
        let fb_h = self.height as usize;
        if self.shadow.len() != fb_w * fb_h {
            return;
        }
        let x0 = dst_x.max(0).min(self.width as i32);
        let y0 = dst_y.max(0).min(self.height as i32);
        let x1 = dst_x.saturating_add(w as i32).max(0).min(self.width as i32);
        let y1 = dst_y.saturating_add(h as i32).max(0).min(self.height as i32);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let skip_x = (x0 - dst_x) as usize;
        let skip_y = (y0 - dst_y) as usize;
        let copy_w = (x1 - x0) as usize;
        let copy_h = (y1 - y0) as usize;
        let stride_bytes = (src_stride_px as usize) * 4;

        // Fast check: skip blur completely if no pixel in the damaged rect is translucent.
        let mut any_translucent = false;
        'scan: for row in 0..copy_h {
            let sy = src_y as usize + skip_y + row;
            let row_off = sy.saturating_mul(stride_bytes) + (src_x as usize + skip_x) * 4;
            if row_off + copy_w * 4 > rgba.len() {
                break;
            }
            let slice = &rgba[row_off..row_off + copy_w * 4];
            for px in slice.chunks_exact(4) {
                let a = px[3];
                if a > 0 && a < 255 {
                    any_translucent = true;
                    break 'scan;
                }
            }
        }
        if !any_translucent {
            return;
        }

        // Fast 4x4 box-downsampled, L1/L2-resident row-major 2-pass blur + bilinear upsample.
        // 16x fewer pixels and zero column-major cache misses (~1 ms vs ~50 ms on large windows),
        // producing smoother Gaussian-like frosted glass without throttling bare-metal LLM decode.
        const DS: usize = 4;
        let r_full = (radius as usize).min(24);
        let pad = (r_full * 2).max(DS * 2);
        let bx0 = (x0 as usize).saturating_sub(pad);
        let by0 = (y0 as usize).saturating_sub(pad);
        let bx1 = (x1 as usize + pad).min(fb_w);
        let by1 = (y1 as usize + pad).min(fb_h);
        let bw = bx1 - bx0;
        let bh = by1 - by0;
        if bw == 0 || bh == 0 {
            return;
        }
        let dw = bw.div_ceil(DS);
        let dh = bh.div_ceil(DS);
        let d_total = dw * dh;
        if self.blur_a.len() < d_total {
            self.blur_a.resize(d_total, 0);
        }
        if self.blur_b.len() < d_total {
            self.blur_b.resize(d_total, 0);
        }
        if self.blur_col_r.len() < dw {
            self.blur_col_r.resize(dw, 0);
            self.blur_col_g.resize(dw, 0);
            self.blur_col_b.resize(dw, 0);
        }

        // 1. 4x4 box downsample shadow[by0..by1, bx0..bx1] -> blur_a[dh * dw].
        for dy in 0..dh {
            let sy0 = by0 + dy * DS;
            let sy1 = (sy0 + DS).min(by1);
            let rows = (sy1 - sy0) as u32;
            let dst_row = &mut self.blur_a[dy * dw..(dy + 1) * dw];
            for dx in 0..dw {
                let sx0 = bx0 + dx * DS;
                let sx1 = (sx0 + DS).min(bx1);
                let cols = (sx1 - sx0) as u32;
                let mut c0 = 0u32;
                let mut c1 = 0u32;
                let mut c2 = 0u32;
                for sy in sy0..sy1 {
                    let row_base = sy * fb_w + sx0;
                    for &p in &self.shadow[row_base..row_base + cols as usize] {
                        c0 += p & 0xFF;
                        c1 += (p >> 8) & 0xFF;
                        c2 += (p >> 16) & 0xFF;
                    }
                }
                let cnt = rows * cols;
                let half = cnt >> 1;
                dst_row[dx] = ((c0 + half) / cnt)
                    | (((c1 + half) / cnt) << 8)
                    | (((c2 + half) / cnt) << 16);
            }
        }

        // 2. Two passes of row-major O(1) separable sliding box blur on the compact dw*dh grid.
        let dr = (r_full / DS).clamp(1, 5);
        let diam = (dr * 2 + 1) as u32;
        let inv = ((1u32 << 16) + diam / 2) / diam;
        let a = &mut self.blur_a[..d_total];
        let b = &mut self.blur_b[..d_total];
        let col_r = &mut self.blur_col_r[..dw];
        let col_g = &mut self.blur_col_g[..dw];
        let col_b = &mut self.blur_col_b[..dw];

        for _pass in 0..2 {
            // Horizontal pass: a -> b
            for y in 0..dh {
                let row_a = &a[y * dw..(y + 1) * dw];
                let row_b = &mut b[y * dw..(y + 1) * dw];
                let first = row_a[0];
                let mut s0 = (first & 0xFF) * (dr as u32 + 1);
                let mut s1 = ((first >> 8) & 0xFF) * (dr as u32 + 1);
                let mut s2 = ((first >> 16) & 0xFF) * (dr as u32 + 1);
                for k in 1..=dr {
                    let p = row_a[k.min(dw - 1)];
                    s0 += p & 0xFF;
                    s1 += (p >> 8) & 0xFF;
                    s2 += (p >> 16) & 0xFF;
                }
                for x in 0..dw {
                    let c0 = ((s0 * inv) >> 16).min(255);
                    let c1 = ((s1 * inv) >> 16).min(255);
                    let c2 = ((s2 * inv) >> 16).min(255);
                    row_b[x] = c0 | (c1 << 8) | (c2 << 16);
                    let p_out = row_a[x.saturating_sub(dr)];
                    let p_in = row_a[(x + dr + 1).min(dw - 1)];
                    s0 = s0 + (p_in & 0xFF) - (p_out & 0xFF);
                    s1 = s1 + ((p_in >> 8) & 0xFF) - ((p_out >> 8) & 0xFF);
                    s2 = s2 + ((p_in >> 16) & 0xFF) - ((p_out >> 16) & 0xFF);
                }
            }
            // Row-major vertical pass: b -> a (100% sequential L1 access).
            let r_init = dr as u32 + 1;
            for x in 0..dw {
                let p0 = b[x];
                col_r[x] = (p0 & 0xFF) * r_init;
                col_g[x] = ((p0 >> 8) & 0xFF) * r_init;
                col_b[x] = ((p0 >> 16) & 0xFF) * r_init;
            }
            for k in 1..=dr {
                let src = &b[k.min(dh - 1) * dw..(k.min(dh - 1) + 1) * dw];
                for x in 0..dw {
                    let p = src[x];
                    col_r[x] += p & 0xFF;
                    col_g[x] += (p >> 8) & 0xFF;
                    col_b[x] += (p >> 16) & 0xFF;
                }
            }
            for y in 0..dh {
                let dst = &mut a[y * dw..(y + 1) * dw];
                let out_y = y.saturating_sub(dr);
                let in_y = (y + dr + 1).min(dh - 1);
                let row_out = &b[out_y * dw..(out_y + 1) * dw];
                let row_in = &b[in_y * dw..(in_y + 1) * dw];
                for x in 0..dw {
                    let c0 = ((col_r[x] * inv) >> 16).min(255);
                    let c1 = ((col_g[x] * inv) >> 16).min(255);
                    let c2 = ((col_b[x] * inv) >> 16).min(255);
                    dst[x] = c0 | (c1 << 8) | (c2 << 16);
                    let po = row_out[x];
                    let pi = row_in[x];
                    col_r[x] = col_r[x] + (pi & 0xFF) - (po & 0xFF);
                    col_g[x] = col_g[x] + ((pi >> 8) & 0xFF) - ((po >> 8) & 0xFF);
                    col_b[x] = col_b[x] + ((pi >> 16) & 0xFF) - ((po >> 16) & 0xFF);
                }
            }
        }

        // 3. Bilinear upsample back into shadow ONLY where the window surface is translucent.
        let off_x = x0 as usize - bx0;
        let off_y = y0 as usize - by0;
        let max_dx = dw - 1;
        let max_dy = dh - 1;
        for row in 0..copy_h {
            let sy = src_y as usize + skip_y + row;
            let row_off = sy.saturating_mul(stride_bytes) + (src_x as usize + skip_x) * 4;
            if row_off + copy_w * 4 > rgba.len() {
                break;
            }
            let src_slice = &rgba[row_off..row_off + copy_w * 4];
            let fy_q = (off_y + row) * 2;
            let dy0 = (fy_q / (DS * 2)).min(max_dy);
            let dy1 = (dy0 + 1).min(max_dy);
            let wy = (fy_q % (DS * 2)) as u32;
            let iwy = (DS * 2) as u32 - wy;
            let brow0 = &self.blur_a[dy0 * dw..(dy0 + 1) * dw];
            let brow1 = &self.blur_a[dy1 * dw..(dy1 + 1) * dw];
            let sh_off = (y0 as usize + row) * fb_w + (x0 as usize);
            let sh_row = &mut self.shadow[sh_off..sh_off + copy_w];
            for col in 0..copy_w {
                let alpha = src_slice[col * 4 + 3];
                if alpha > 0 && alpha < 255 {
                    let fx_q = (off_x + col) * 2;
                    let dx0 = (fx_q / (DS * 2)).min(max_dx);
                    let dx1 = (dx0 + 1).min(max_dx);
                    let wx = (fx_q % (DS * 2)) as u32;
                    let iwx = (DS * 2) as u32 - wx;
                    let w00 = iwx * iwy;
                    let w10 = wx * iwy;
                    let w01 = iwx * wy;
                    let w11 = wx * wy;
                    let p00 = brow0[dx0];
                    let p10 = brow0[dx1];
                    let p01 = brow1[dx0];
                    let p11 = brow1[dx1];
                    let c0 = (((p00 & 0xFF) * w00
                        + (p10 & 0xFF) * w10
                        + (p01 & 0xFF) * w01
                        + (p11 & 0xFF) * w11
                        + 32)
                        >> 6)
                        .min(255);
                    let c1 = ((((p00 >> 8) & 0xFF) * w00
                        + ((p10 >> 8) & 0xFF) * w10
                        + ((p01 >> 8) & 0xFF) * w01
                        + ((p11 >> 8) & 0xFF) * w11
                        + 32)
                        >> 6)
                        .min(255);
                    let c2 = ((((p00 >> 16) & 0xFF) * w00
                        + ((p10 >> 16) & 0xFF) * w10
                        + ((p01 >> 16) & 0xFF) * w01
                        + ((p11 >> 16) & 0xFF) * w11
                        + 32)
                        >> 6)
                        .min(255);
                    sh_row[col] = c0 | (c1 << 8) | (c2 << 16);
                }
            }
        }
    }

    pub fn composite_rgba_rect(
        &mut self,
        dst_x: i32,
        dst_y: i32,
        w: u32,
        h: u32,
        src_x: u32,
        src_y: u32,
        src_stride_px: u32,
        rgba: &[u8],
        transparent: bool,
    ) {
        if w == 0 || h == 0 {
            return;
        }
        let fb_w = self.width as usize;
        if self.shadow.len() != fb_w * (self.height as usize) {
            return;
        }
        let x0 = dst_x.max(0).min(self.width as i32);
        let y0 = dst_y.max(0).min(self.height as i32);
        let x1 = dst_x.saturating_add(w as i32).max(0).min(self.width as i32);
        let y1 = dst_y.saturating_add(h as i32).max(0).min(self.height as i32);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let skip_x = (x0 - dst_x) as usize;
        let skip_y = (y0 - dst_y) as usize;
        let copy_w = (x1 - x0) as usize;
        let copy_h = (y1 - y0) as usize;
        let stride_bytes = (src_stride_px as usize) * 4;
        let bgrx = self.format == PixelFormat::Bgrx8;
        #[cfg(feature = "avx2")]
        let avx2 = has_avx2();
        for row in 0..copy_h {
            let sy = src_y as usize + skip_y + row;
            let sx = src_x as usize + skip_x;
            let src_off = sy * stride_bytes + sx * 4;
            if src_off + copy_w * 4 > rgba.len() {
                break;
            }
            let sh_off = (y0 as usize + row) * fb_w + x0 as usize;
            if !transparent {
                #[cfg(feature = "avx2")]
                if avx2 {
                    unsafe {
                        convert_rgba_row_avx2(
                            rgba.as_ptr().add(src_off),
                            self.shadow.as_mut_ptr().add(sh_off),
                            copy_w,
                            bgrx,
                            false,
                        );
                    }
                    continue;
                }
                let src_row = &rgba[src_off..src_off + copy_w * 4];
                for col in 0..copy_w {
                    self.shadow[sh_off + col] = pack_rgba_px(&src_row[col * 4..], bgrx);
                }
            } else {
                #[cfg(feature = "avx2")]
                if avx2 {
                    unsafe {
                        composite_rgba_row_transparent_avx2(
                            rgba.as_ptr().add(src_off),
                            self.shadow.as_mut_ptr().add(sh_off),
                            copy_w,
                            bgrx,
                        );
                    }
                    continue;
                }
                composite_rgba_row_transparent_scalar(
                    &rgba[src_off..src_off + copy_w * 4],
                    &mut self.shadow[sh_off..sh_off + copy_w],
                    bgrx,
                );
            }
        }
    }

    /// Presents a pre-composited rectangle from `self.shadow` to GOP VRAM via RTX DMA or AVX2 WC.
    pub fn flush_shadow_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        if w == 0 || h == 0 || x >= self.width || y >= self.height {
            return;
        }
        let fb_w = self.width as usize;
        if self.shadow.len() != fb_w * (self.height as usize) {
            return;
        }
        if !bar1_writes_allowed() {
            self.mark_content_completed();
            return;
        }
        let copy_w = w.min(self.width - x) as usize;
        let copy_h = h.min(self.height - y) as usize;
        let rect_bytes = copy_w * copy_h * 4;
        let avx2 = has_avx2();
        let shift_bytes = bar1_vram_shift_bytes();
        let try_gpu =
            shift_bytes == 0 && rect_bytes >= crate::nvgpu_ui::GPU_DMA_MIN_BYTES && crate::nvgpu_ui::is_ready();
        let t0 = crate::cpu::now_nanos();
        let mut presented_gpu = false;
        if try_gpu {
            for row in 0..copy_h {
                let sh_ptr = unsafe { self.shadow.as_ptr().add((y as usize + row) * fb_w + x as usize) };
                crate::nvgpu::flush_dma_pub(sh_ptr as u64, copy_w * 4);
            }
            if crate::nvgpu_ui::try_present_rect(x, y, copy_w as u32, copy_h as u32) {
                presented_gpu = true;
            }
        }
        if !presented_gpu {
            unsafe {
                copy_packed_rows_to_bar1(
                    self,
                    self.shadow.as_ptr(),
                    x as usize,
                    y as usize,
                    copy_w,
                    copy_h,
                    fb_w,
                    avx2,
                );
            }
        }
        let dt_us = crate::cpu::now_nanos().saturating_sub(t0) / 1000;
        UI_LAST_US.store(dt_us, Ordering::Relaxed);
        UI_TOTAL_US.fetch_add(dt_us, Ordering::Relaxed);
        UI_TOTAL_BYTES.fetch_add(rect_bytes as u64, Ordering::Relaxed);
        if presented_gpu {
            UI_GPU_BLITS.fetch_add(1, Ordering::Relaxed);
        } else {
            UI_CPU_BLITS.fetch_add(1, Ordering::Relaxed);
        }
        self.mark_content_completed();
    }
}

pub fn screen_dims() -> (u32, u32) {
    canvas_dims()
}

pub fn screen_frame_seq() -> u64 {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        0
    } else {
        unsafe { (*ptr).frame_seq }
    }
}

/// Encodes a tightly packed `width x height` 32-bit `BGRA8` or `RGBA8` buffer into a
/// top-down 24-bit BGR BMP image.
pub fn encode_topdown_bmp(width: u32, height: u32, pixels: &[u8], is_bgra: bool) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let row_stride = (w * 3 + 3) & !3;
    let img_bytes = row_stride * h;
    let file_size = 54 + img_bytes;
    let mut bmp = alloc::vec![0u8; file_size];
    bmp[0..2].copy_from_slice(b"BM");
    bmp[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&(width as i32).to_le_bytes());
    bmp[22..26].copy_from_slice(&(-(height as i32)).to_le_bytes());
    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
    bmp[34..38].copy_from_slice(&(img_bytes as u32).to_le_bytes());
    let src_row = w * 4;
    for y in 0..h {
        let s = y * src_row;
        let d = 54 + y * row_stride;
        for x in 0..w {
            let sp = s + x * 4;
            let dp = d + x * 3;
            if sp + 3 <= pixels.len() {
                if is_bgra {
                    bmp[dp..dp + 3].copy_from_slice(&pixels[sp..sp + 3]);
                } else {
                    bmp[dp] = pixels[sp + 2];
                    bmp[dp + 1] = pixels[sp + 1];
                    bmp[dp + 2] = pixels[sp];
                }
            }
        }
    }
    bmp
}

/// Encodes the current RAM shadow framebuffer (with cursor composited) into a standard
/// bottom-up 24-bit BGR BMP image at `scale` (1 = full native, 2 = half-res, 4 = quarter-res).
pub fn encode_screen_bmp(scale: u32) -> Option<Vec<u8>> {
    if !crate::gpu_compositor::sync_front_to_shadow_if_needed() {
        return None;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    let fb = unsafe { &*ptr };
    if fb.width == 0 || fb.height == 0 || fb.shadow.len() != (fb.width as usize) * (fb.height as usize) {
        return None;
    }
    let sc = match scale {
        1 => 1usize,
        4 => 4usize,
        _ => 2usize,
    };
    let out_w = (fb.width as usize / sc).max(1);
    let out_h = (fb.height as usize / sc).max(1);
    let row_bytes = (out_w * 3 + 3) & !3;
    let pixel_bytes = row_bytes * out_h;
    let file_size = 54 + pixel_bytes;

    let mut bmp = Vec::with_capacity(file_size);
    // BITMAPFILEHEADER (14 bytes)
    bmp.extend_from_slice(b"BM");
    bmp.extend_from_slice(&(file_size as u32).to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&54u32.to_le_bytes());
    // BITMAPINFOHEADER (40 bytes)
    bmp.extend_from_slice(&40u32.to_le_bytes());
    bmp.extend_from_slice(&(out_w as i32).to_le_bytes());
    bmp.extend_from_slice(&(out_h as i32).to_le_bytes());
    bmp.extend_from_slice(&1u16.to_le_bytes()); // planes
    bmp.extend_from_slice(&24u16.to_le_bytes()); // 24bpp BGR
    bmp.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    bmp.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
    bmp.extend_from_slice(&2835u32.to_le_bytes());
    bmp.extend_from_slice(&2835u32.to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());

    let pad = row_bytes - out_w * 3;
    let area = (sc * sc) as u32;
    let half = area / 2;
    for oy in (0..out_h).rev() {
        let sy = oy * sc;
        for ox in 0..out_w {
            let sx = ox * sc;
            let (r, g, b) = if sc == 1 {
                fb.sample_with_cursor(sx, sy)
            } else {
                let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
                for dy in 0..sc {
                    for dx in 0..sc {
                        let (pr, pg, pb) = fb.sample_with_cursor(sx + dx, sy + dy);
                        sr += pr as u32;
                        sg += pg as u32;
                        sb += pb as u32;
                    }
                }
                (
                    ((sr + half) / area) as u8,
                    ((sg + half) / area) as u8,
                    ((sb + half) / area) as u8,
                )
            };
            bmp.push(b);
            bmp.push(g);
            bmp.push(r);
        }
        for _ in 0..pad {
            bmp.push(0);
        }
    }
    Some(bmp)
}

/// Computes a fast content hash over a tile `(tx, ty, tw, th)` in the RAM shadow framebuffer,
/// incorporating cursor overlap so VNC incremental updates transmit only changed tiles.
pub fn tile_hash(tx: u32, ty: u32, tw: u32, th: u32) -> u64 {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return 0;
    }
    let fb = unsafe { &*ptr };
    let w = fb.width as usize;
    let h = fb.height as usize;
    if fb.shadow.len() != w * h {
        return 0;
    }
    let x0 = (tx as usize).min(w);
    let y0 = (ty as usize).min(h);
    let x1 = (tx as usize + tw as usize).min(w);
    let y1 = (ty as usize + th as usize).min(h);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for y in y0..y1 {
        let row = &fb.shadow[y * w + x0..y * w + x1];
        for &px in row {
            hash ^= px as u64;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    if fb.cursor_drawn {
        let cx = fb.cursor_x as usize;
        let cy = fb.cursor_y as usize;
        if cx < x1 && cx + CURSOR_W > x0 && cy < y1 && cy + CURSOR_H > y0 {
            hash ^= ((cx as u64) << 32) | (cy as u64) | 0xA5A5_0000_0000_0000;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    hash
}

/// Encodes a framebuffer rectangle directly into the VNC client's negotiated RFB PixelFormat.
#[allow(clippy::too_many_arguments)]
pub fn encode_rect_rfb(
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    bpp: u8,
    r_max: u16,
    g_max: u16,
    b_max: u16,
    r_shift: u8,
    g_shift: u8,
    b_shift: u8,
    big_endian: bool,
    out: &mut Vec<u8>,
) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &*ptr };
    let fw = fb.width as usize;
    let fh = fb.height as usize;
    if fb.shadow.len() != fw * fh {
        return;
    }
    let x0 = (x as usize).min(fw);
    let y0 = (y as usize).min(fh);
    let x1 = (x as usize + w as usize).min(fw);
    let y1 = (y as usize + h as usize).min(fh);

    // Fast path: 32bpp little-endian BGRX (r=16, g=8, b=0, max=255)
    let fast_bgrx = bpp == 32 && !big_endian && r_max == 255 && g_max == 255 && b_max == 255 && r_shift == 16 && g_shift == 8 && b_shift == 0;
    let bytes_per_px = (bpp as usize / 8).max(1);
    out.reserve((x1 - x0) * (y1 - y0) * bytes_per_px);

    for py in y0..y1 {
        for px in x0..x1 {
            let (r, g, b) = fb.sample_with_cursor(px, py);
            if fast_bgrx {
                out.push(b);
                out.push(g);
                out.push(r);
                out.push(0);
            } else {
                let rv = ((r as u32 * r_max as u32 + 127) / 255) << (r_shift & 31);
                let gv = ((g as u32 * g_max as u32 + 127) / 255) << (g_shift & 31);
                let bv = ((b as u32 * b_max as u32 + 127) / 255) << (b_shift & 31);
                let val = rv | gv | bv;
                match bpp {
                    32 => {
                        let bs = if big_endian { val.to_be_bytes() } else { val.to_le_bytes() };
                        out.extend_from_slice(&bs);
                    }
                    16 => {
                        let v16 = val as u16;
                        let bs = if big_endian { v16.to_be_bytes() } else { v16.to_le_bytes() };
                        out.extend_from_slice(&bs);
                    }
                    _ => out.push(val as u8),
                }
            }
        }
    }
}
