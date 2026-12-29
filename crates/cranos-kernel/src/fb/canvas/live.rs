use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::fb_step_live_pointer;

use super::super::Framebuffer;

pub(in crate::fb) static LIVE_FB_PTR: AtomicPtr<Framebuffer> =
    AtomicPtr::new(core::ptr::null_mut());
static LIVE_CURSOR_X: AtomicU32 = AtomicU32::new(0);
static LIVE_CURSOR_Y: AtomicU32 = AtomicU32::new(0);
static LIVE_CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(in crate::fb) static DARK: AtomicBool = AtomicBool::new(false);

pub fn register_live_fb(fb: &mut Framebuffer, cx: u32, cy: u32) {
    LIVE_CURSOR_X.store(cx, Ordering::Relaxed);
    LIVE_CURSOR_Y.store(cy, Ordering::Relaxed);
    LIVE_FB_PTR.store(fb as *mut Framebuffer, Ordering::Release);
}

/// Clears the host shadow framebuffer and GOP BAR1 display to black when ACPI S3 locks an
/// uncovered desktop before suspending, so neither sleep VRAM nor the initial post-resume shadow
/// flush can reveal unlocked desktop pixels.
pub fn clear_shadow_for_lock() {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    fb.shadow.fill(0);
    fb.cursor_drawn = false;
    fb.flush_shadow_rect(0, 0, fb.width, fb.height);
    fb.mark_content_completed();
}

/// Re-blits the full host shadow framebuffer to GOP BAR1 VRAM after ACPI S3 resume so the
/// desktop image reappears immediately even if display VRAM was cleared across sleep.
pub fn flush_full_shadow_after_resume(pml4_phys: u64) {
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &mut *ptr };
    let fb_phys = fb.ptr as u64;
    let fb_bytes = (fb.stride as u64)
        .saturating_mul(fb.height as u64)
        .saturating_mul(4);
    if fb_phys != 0 && fb_bytes > 0 {
        crate::cpu::set_identity_range_cache_attr(
            pml4_phys,
            fb_phys,
            fb_bytes,
            crate::cpu::PAT_WC_BITS,
        );
    }
    let blank_uncovered_lock =
        crate::lock_screen::is_locked() && !crate::lock_screen::covers_desktop();
    if blank_uncovered_lock {
        fb.shadow.fill(0);
    }
    fb.cursor_drawn = false;
    fb.flush_shadow_rect(0, 0, fb.width, fb.height);
    if blank_uncovered_lock {
        fb.mark_content_completed();
    }
}

pub fn set_dark(dark: bool) {
    DARK.store(dark, Ordering::Release);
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
            let (nx, ny) = fb_step_live_pointer(
                LIVE_CURSOR_X.load(Ordering::Relaxed),
                LIVE_CURSOR_Y.load(Ordering::Relaxed),
                dx,
                dy,
                abs,
                fb.width,
                fb.height,
            );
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
