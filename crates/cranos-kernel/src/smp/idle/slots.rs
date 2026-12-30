use core::cell::Cell;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::smp::dispatch::MAX_WORKERS;

use super::amd::{
    AMD_IDLE_MAX_PSTATE, HWCR_CPB_DIS, MSR_AMD_HWCR, MSR_AMD_PSTATE_CTL, MSR_AMD_PSTATE_STS,
};

#[repr(align(64))]
pub(in crate::smp) struct CoreIdleSlot {
    pub(in crate::smp) apic_id: AtomicU32,
    pub(super) flags: AtomicU32,
    pub(super) sleep_entry_tsc: AtomicU64,
    pub(super) sleep_returns: AtomicU64,
    pub(super) sleep_tsc: AtomicU64,
    pub(super) last_hw_state: AtomicU32,
}

pub(super) const CORE_IDLE_ONLINE_BIT: u32 = 1 << 0;
pub(super) const CORE_IDLE_PRIMARY_BIT: u32 = 1 << 1;

impl CoreIdleSlot {
    const fn new() -> Self {
        Self {
            apic_id: AtomicU32::new(u32::MAX),
            flags: AtomicU32::new(0),
            sleep_entry_tsc: AtomicU64::new(0),
            sleep_returns: AtomicU64::new(0),
            sleep_tsc: AtomicU64::new(0),
            last_hw_state: AtomicU32::new(0),
        }
    }

    pub(in crate::smp) fn mark_online(&self, primary: bool) {
        let bits = CORE_IDLE_ONLINE_BIT | if primary { CORE_IDLE_PRIMARY_BIT } else { 0 };
        self.flags.store(bits, Ordering::Release);
    }
}

pub(in crate::smp) static CORE_IDLE: [CoreIdleSlot; MAX_WORKERS] =
    [const { CoreIdleSlot::new() }; MAX_WORKERS];
pub(in crate::smp) static NEXT_LOGICAL_SLOT: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    static PHYSICAL_SLOT: Cell<usize> = const { Cell::new(0) };
    static LOGICAL_SLOT: Cell<usize> = const { Cell::new(0) };
}

pub(in crate::smp) fn set_local_slots(physical_slot: usize, logical_slot: usize) {
    PHYSICAL_SLOT.with(|c| c.set(physical_slot));
    LOGICAL_SLOT.with(|c| c.set(logical_slot));
}

/// Returns the physical core slot (`0` on BSP, `1..phys` on pooled APs) of the calling processor.
#[inline]
pub fn current_physical_slot() -> usize {
    PHYSICAL_SLOT.with(Cell::get)
}

// Reads AMD Zen hardware P-state control/status (0xC001_0062, 0xC001_0063) and HWCR.CpbDis
// (0xC001_0015 bit 25) locally on the calling thread and stores the packed state in
// CORE_IDLE[logical_slot].
pub fn record_local_hw_clock_state() {
    if !crate::power::has_amd_pstates() && AMD_IDLE_MAX_PSTATE.load(Ordering::Relaxed) == u32::MAX {
        return;
    }
    let Some(ctl) = crate::idt::safe_rdmsr_local(MSR_AMD_PSTATE_CTL) else {
        return;
    };
    let Some(sts) = crate::idt::safe_rdmsr_local(MSR_AMD_PSTATE_STS) else {
        return;
    };
    let Some(hwcr) = crate::idt::safe_rdmsr_local(MSR_AMD_HWCR) else {
        return;
    };
    let packed = cranos_runtime::core_idle::pack_hw_clock_state(
        (ctl & 0x7) as u8,
        (sts & 0x7) as u8,
        (hwcr & HWCR_CPB_DIS) != 0,
    );
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        CORE_IDLE[slot]
            .last_hw_state
            .store(packed, Ordering::Relaxed);
    }
}

#[inline]
pub(in crate::smp) fn record_sleep_enter(entry_tsc: u64) {
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        CORE_IDLE[slot]
            .sleep_entry_tsc
            .store(entry_tsc.max(1), Ordering::Release);
    }
}

#[inline]
pub(in crate::smp) fn clear_sleep_enter() {
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        CORE_IDLE[slot].sleep_entry_tsc.store(0, Ordering::Release);
    }
}

#[inline]
pub(in crate::smp) fn record_sleep_return(elapsed_tsc: u64) {
    let slot = LOGICAL_SLOT.with(Cell::get);
    if slot < MAX_WORKERS {
        let entry = &CORE_IDLE[slot];
        entry.sleep_entry_tsc.store(0, Ordering::Release);
        entry.sleep_returns.fetch_add(1, Ordering::Relaxed);
        entry.sleep_tsc.fetch_add(elapsed_tsc, Ordering::Relaxed);
    }
    record_local_hw_clock_state();
}
