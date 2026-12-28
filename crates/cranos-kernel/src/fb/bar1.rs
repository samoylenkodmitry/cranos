use super::*;

#[inline]
pub(super) fn bar1_vram_shift_bytes() -> u64 {
    BAR1_VRAM_SHIFT_BYTES.load(Ordering::Acquire)
}

pub(super) struct Bar1ConsoleRuntime {
    pub(super) lifecycle: Bar1ConsoleLifecycle,
    pub(super) next_generation: u64,
    pub(super) active_generation: u64,
    pub(super) advertised_lfb_base: Option<u64>,
    pub(super) reserved_bytes: u64,
    pub(super) snapshot: Option<PanelSnapshot>,
}

// Leaf spinlock (never acquires another lock, never logs or performs I/O while held) so
// `gpu_bridge` can transition service `stopping` and `Bar1AccessState::TeardownSuspended`
// atomically under `GPU_SERVICE -> BAR1_CONSOLE` lock order without any out-of-order window.
pub(super) static BAR1_CONSOLE: crate::sync::SpinMutex<Bar1ConsoleRuntime> =
    crate::sync::SpinMutex::new(Bar1ConsoleRuntime {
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

pub(super) fn sync_bar1_atomics(lifecycle: &Bar1ConsoleLifecycle) {
    if lifecycle.host_bar1_allowed() {
        BAR1_VRAM_SHIFT_BYTES.store(lifecycle.vram_shift_bytes(), Ordering::Release);
        BAR1_WRITES_ALLOWED.store(true, Ordering::Release);
    } else {
        BAR1_WRITES_ALLOWED.store(false, Ordering::Release);
        BAR1_VRAM_SHIFT_BYTES.store(0, Ordering::Release);
    }
    SERVICE_BAR1_GEN.store(
        lifecycle.active_generation().unwrap_or(0),
        Ordering::Release,
    );
    SERVICE_OWNS_DISPLAY.store(lifecycle.service_owns_physical_display(), Ordering::Release);
    BAR1_TEARDOWN_SUSPENDED.store(lifecycle.is_teardown_suspended(), Ordering::Release);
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
        top_pixel: fb
            .bar1_pixel_ptr(tx, ty)
            .map(|p| unsafe { p.read_volatile() }),
        mid_shadow: Some(fb.shadow[my * w + mx]),
        mid_pixel: fb
            .bar1_pixel_ptr(mx, my)
            .map(|p| unsafe { p.read_volatile() }),
    }
}

pub(crate) fn begin_service_bar1_probe() -> Option<u64> {
    let was_host_owned = {
        let st = BAR1_CONSOLE.lock();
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
        let mut st = BAR1_CONSOLE.lock();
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

    let mut st = BAR1_CONSOLE.lock();
    if st.active_generation == generation {
        st.reserved_bytes = reserved_bytes;
        st.snapshot = snapshot;
    }
    Some(generation)
}

pub(crate) fn cancel_disjoint_bar1_probe(generation: u64) {
    let cancelled = {
        let mut st = BAR1_CONSOLE.lock();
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

pub(crate) fn record_advertised_screen_info(
    generation: u64,
    guest_bar1_base: u64,
    reserved_bytes: u64,
) {
    let mut st = BAR1_CONSOLE.lock();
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
        let st = BAR1_CONSOLE.lock();
        let Bar1AccessState::ProbingSuspended { generation } = st.lifecycle.state() else {
            return;
        };
        (
            generation,
            st.advertised_lfb_base,
            st.reserved_bytes,
            st.snapshot,
        )
    };
    let Some(snap) = snapshot else {
        return;
    };
    let Some((guest_start, guest_end, host_base)) =
        raw_bar1.as_ref().map(|(r, h)| (r.start, r.end, *h))
    else {
        return;
    };
    let bar1_len = guest_end.saturating_sub(guest_start);
    if advertised_lfb_base != Some(guest_start)
        || host_base != geom.phys_base
        || reserved_bytes == 0
        || bar1_len < reserved_bytes
    {
        crate::kprintln!(
            "[fb] BAR1 console check skipped (gen={} advertised={:?} bar1={:#x}..{:#x} host={:#x} gop={:#x})",
            generation,
            advertised_lfb_base,
            guest_start,
            guest_end,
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
        let mut st = BAR1_CONSOLE.lock();
        let mapping = st.lifecycle.verify_service(
            generation,
            advertised_lfb_base,
            raw_bar1,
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

pub(super) fn verify_post_redraw_bar1_pixel(tag: &str, generation: u64, x: usize, y: usize) {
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
pub(super) unsafe fn copy_packed_rows_to_bar1(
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
        let mut st = BAR1_CONSOLE.lock();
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

#[inline]
pub(crate) fn active_service_bar1_generation() -> Option<u64> {
    match SERVICE_BAR1_GEN.load(Ordering::Acquire) {
        0 => None,
        g => Some(g),
    }
}

#[inline]
pub(crate) fn service_owns_physical_display() -> bool {
    SERVICE_OWNS_DISPLAY.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn is_bar1_teardown_suspended() -> bool {
    BAR1_TEARDOWN_SUSPENDED.load(Ordering::Acquire)
}

pub(crate) fn suspend_bar1_for_teardown() {
    let suspended = {
        let mut st = BAR1_CONSOLE.lock();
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
        let mut st = BAR1_CONSOLE.lock();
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
        let mut st = BAR1_CONSOLE.lock();
        let ok = st
            .lifecycle
            .restore_host(flr_ok, quarantined, bar1_aperture_ok);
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

pub(super) fn redraw_full_shadow_to_bar1() {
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
