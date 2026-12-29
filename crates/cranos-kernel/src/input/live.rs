use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};

use cranos_runtime::kernel_naga_net_input_pal_hotpath::unpack_live_abs_pointer;

use super::ring::with_queue;

pub(super) static LIVE_DX: AtomicI32 = AtomicI32::new(0);
pub(super) static LIVE_DY: AtomicI32 = AtomicI32::new(0);
pub(super) static LIVE_ABS: AtomicU32 = AtomicU32::new(0);
pub(super) static LIVE_MOUSE_BTNS: AtomicU32 = AtomicU32::new(0);
pub(super) static LIVE_CANCEL_REQUESTED: AtomicBool = AtomicBool::new(false);
pub(super) static META_PRESSED: AtomicBool = AtomicBool::new(false);
pub(super) static CAPS_LOCK: AtomicBool = AtomicBool::new(false);

pub fn meta_pressed() -> bool {
    META_PRESSED.load(Ordering::Acquire)
}

/// Drains accumulated pointer deltas for immediate mid-inference hardware cursor updates
/// while keeping the full event queue intact for Cranpose hit-testing and clicks.
pub fn take_live_pointer_delta() -> (i32, i32, Option<(u16, u16)>) {
    let dx = LIVE_DX.swap(0, Ordering::Relaxed);
    let dy = LIVE_DY.swap(0, Ordering::Relaxed);
    let abs = unpack_live_abs_pointer(LIVE_ABS.swap(0, Ordering::Relaxed));
    (dx, dy, abs)
}

pub fn live_mouse_buttons() -> u32 {
    LIVE_MOUSE_BTNS.load(Ordering::Relaxed)
}

pub fn request_live_cancel() {
    LIVE_CANCEL_REQUESTED.store(true, Ordering::Release);
}

pub fn live_cancel_requested() -> bool {
    LIVE_CANCEL_REQUESTED.load(Ordering::Acquire)
}

pub fn take_live_cancel() -> bool {
    if !LIVE_CANCEL_REQUESTED.load(Ordering::Acquire) {
        return false;
    }
    with_queue(|queue| {
        if LIVE_CANCEL_REQUESTED.swap(false, Ordering::AcqRel) {
            queue.mark_pending_cancels_consumed();
            true
        } else {
            false
        }
    })
}

pub fn acknowledge_live_cancel() {
    let _ = take_live_cancel();
}

pub fn clear_live_cancel() {
    LIVE_CANCEL_REQUESTED.store(false, Ordering::Release);
}
