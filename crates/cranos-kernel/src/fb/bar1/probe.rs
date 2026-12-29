use super::super::*;
use super::blit::redraw_full_shadow_to_bar1;
use super::diag::verify_post_redraw_bar1_pixel;
use super::state::{BAR1_CONSOLE, bar1_writes_allowed, console_geometry, sync_bar1_atomics};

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
