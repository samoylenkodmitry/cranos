use super::super::*;
use super::blit::redraw_full_shadow_to_bar1;
use super::diag::verify_post_redraw_bar1_pixel;
use super::state::{BAR1_CONSOLE, console_geometry, sync_bar1_atomics};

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
