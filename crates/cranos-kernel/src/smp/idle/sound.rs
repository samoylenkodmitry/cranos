use core::sync::atomic::Ordering;

use cranos_runtime::audio::spare_core;

use crate::smp::dispatch::DISPATCH;
use crate::smp::lapic::{LAPIC_TICKS_PER_MS, ap_lapic_ticks_per_ms, arm_ap_oneshot_timer_ticks};

use super::sleep::{AP_IN_CC6, enter_deep_idle_sti, wake_sleeping_ap};
use super::slots::current_physical_slot;

const SOUND_SLOT: usize = 1;

pub(in crate::smp) fn cares_for_sound(slot: usize) -> bool {
    slot == SOUND_SLOT
        && LAPIC_TICKS_PER_MS.load(Ordering::Acquire) != 0
        && crate::hda::stream::needs_spare_core()
}

/// Each worker of a long job calls this between two pieces of its share. The desktop core waits for the
/// job and no core is idle, so the physical sound core looks after the sound.
pub fn between_pieces(_worker: usize) {
    if cares_for_sound(current_physical_slot()) {
        crate::hda::stream::spare_core_looks(false);
    }
}

pub(in crate::smp) fn sound_turn(last_epoch: u64) {
    crate::hda::stream::spare_core_looks(true);
    let turn = (spare_core::TURN_NS / 1_000_000) as u32;
    arm_ap_oneshot_timer_ticks(ap_lapic_ticks_per_ms().saturating_mul(turn));
    // New work sends an interrupt to a core that sleeps.
    AP_IN_CC6[SOUND_SLOT].store(true, Ordering::SeqCst);
    if DISPATCH.epoch.load(Ordering::SeqCst) == last_epoch {
        enter_deep_idle_sti();
    }
    AP_IN_CC6[SOUND_SLOT].store(false, Ordering::Release);
}

/// The sound starts. The core that looks after the device can be in a sleep without an end.
pub fn wake_sound_core() {
    // A write to this line ends a sleep in MWAIT.
    DISPATCH.epoch.fetch_add(0, Ordering::SeqCst);
    wake_sleeping_ap(SOUND_SLOT);
}
