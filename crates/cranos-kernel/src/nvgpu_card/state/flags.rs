use core::sync::atomic::{AtomicBool, Ordering};

use crate::cpu;

pub(in super::super) static SHARED_CARD_UNSUPPORTED: AtomicBool = AtomicBool::new(false);
static COMPUTE_PAUSED: AtomicBool = AtomicBool::new(false);

pub fn is_shared_card_unsupported() -> bool {
    SHARED_CARD_UNSUPPORTED.load(Ordering::Acquire)
}

pub fn clear_shared_card_unsupported() {
    SHARED_CARD_UNSUPPORTED.store(false, Ordering::Release);
}

pub fn is_compute_paused() -> bool {
    COMPUTE_PAUSED.load(Ordering::Acquire)
}

pub fn set_compute_paused(paused: bool) {
    COMPUTE_PAUSED.store(paused, Ordering::Release);
}

pub(in super::super) fn pump_wait_tick(last_pump: &mut u64) {
    let now = cpu::now_nanos();
    if now.saturating_sub(*last_pump) >= 4_000_000 {
        crate::fb::pump_live_without_net();
        crate::input::poll_serial();
        *last_pump = now;
    }
    crate::tools::tick_gpu_service_once();
    core::hint::spin_loop();
}
