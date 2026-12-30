use core::sync::atomic::Ordering;

use cranos_runtime::core_idle::{
    CoreIdleSample, append_core_idle_field_to_json_object, tsc_ticks_to_us, unpack_hw_clock_state,
};

use crate::cpu;
use crate::smp::dispatch::MAX_WORKERS;
use crate::smp::lifecycle::online_cores;

use super::slots::{CORE_IDLE, CORE_IDLE_ONLINE_BIT, CORE_IDLE_PRIMARY_BIT};

/// Appends the per-logical-thread `"core_idle"` telemetry array into a `/vm/status` JSON object.
pub fn append_core_idle_field_to_vm_status_json(out: &mut alloc::string::String) {
    let tsc_hz = cpu::tsc_hz();
    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let total = online_cores().min(MAX_WORKERS);
    let mut samples = [CoreIdleSample {
        id: 0,
        apic_id: 0,
        primary: true,
        asleep_now: false,
        current_sleep_us: 0,
        sleep_returns: 0,
        sleep_us: 0,
        hw_clock: None,
    }; MAX_WORKERS];
    let mut count = 0usize;
    for (idx, slot) in CORE_IDLE.iter().take(total).enumerate() {
        let flags = slot.flags.load(Ordering::Acquire);
        if (flags & CORE_IDLE_ONLINE_BIT) == 0 && idx > 0 {
            continue;
        }
        let apic_id = slot.apic_id.load(Ordering::Relaxed);
        let entry_tsc = slot.sleep_entry_tsc.load(Ordering::Acquire);
        let asleep_now = entry_tsc != 0;
        let current_sleep_us = if asleep_now {
            tsc_ticks_to_us(now_tsc.saturating_sub(entry_tsc), tsc_hz)
        } else {
            0
        };
        samples[count] = CoreIdleSample {
            id: idx as u8,
            apic_id: if apic_id == u32::MAX { 0 } else { apic_id },
            primary: (flags & CORE_IDLE_PRIMARY_BIT) != 0 || idx == 0,
            asleep_now,
            current_sleep_us,
            sleep_returns: slot.sleep_returns.load(Ordering::Relaxed),
            sleep_us: tsc_ticks_to_us(slot.sleep_tsc.load(Ordering::Relaxed), tsc_hz),
            hw_clock: unpack_hw_clock_state(slot.last_hw_state.load(Ordering::Relaxed)),
        };
        count += 1;
    }
    append_core_idle_field_to_json_object(out, &samples[..count]);
}
