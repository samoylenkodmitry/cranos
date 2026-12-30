use core::sync::atomic::Ordering;

use crate::cpu;

use super::super::dispatch::{MAX_WORKERS, cpu_relax};
use super::super::idle::enter_deep_idle_sti;
use super::state::{
    IA32_X2APIC_EOI_MSR, LAPIC_EOI, LAPIC_MMIO, LAPIC_READY, LAPIC_TIMER_READY, LAPIC_TIMER_VECTOR,
    LAPIC_X2APIC, PRIMARY_APIC_IDS, bsp_apic_id, current_lapic,
};

/// Sends End-Of-Interrupt to the calling core's Local APIC (invoked from `idt::isr_lapic_eoi`).
#[unsafe(no_mangle)]
pub extern "C" fn lapic_eoi() {
    if !LAPIC_READY.load(Ordering::Acquire) {
        return;
    }
    unsafe {
        if LAPIC_X2APIC.load(Ordering::Relaxed) {
            cpu::wrmsr(IA32_X2APIC_EOI_MSR, 0);
        } else {
            let mmio = LAPIC_MMIO.load(Ordering::Relaxed);
            if mmio != 0 {
                ((mmio as usize + LAPIC_EOI) as *mut u32).write_volatile(0);
            }
        }
    }
}

/// Puts Core 0 (BSP) into hardware CC6 deep sleep (or C1/C1E HLT) until the next
/// 4 ms LAPIC timer tick or IPI when idle. Falls back to `pause` if LAPIC timer is unavailable.
#[inline]
pub fn idle_wait_tick() {
    if LAPIC_TIMER_READY.load(Ordering::Acquire) {
        enter_deep_idle_sti();
    } else {
        cpu_relax();
    }
}

/// Sends a fixed edge-triggered IPI (`AP_SVM_WAKE_VECTOR`) to `apic_id` from BSP or any AP core.
#[inline]
pub fn wake_ap(apic_id: u32) {
    send_interrupt(apic_id, crate::idt::AP_SVM_WAKE_VECTOR);
}

#[inline]
fn send_interrupt(apic_id: u32, vector: u8) {
    if let Some(lapic) = current_lapic() {
        lapic.send_ipi(apic_id, u32::from(vector) | 0x4000);
    }
}

/// Sends the interrupt of a device to a pooled core. The self test uses it.
pub fn interrupt_core(slot: usize, vector: u8) {
    send_interrupt(PRIMARY_APIC_IDS[slot].load(Ordering::Acquire), vector);
}

/// Sends a fixed edge-triggered IPI (`AP_SVM_WAKE_VECTOR`) to Core 0 (BSP) so BSP wakes
/// immediately out of `idle_wait_tick()` (`HLT`) when an AP enqueues host proxy work.
#[inline]
pub fn wake_bsp() {
    wake_ap(bsp_apic_id());
}

pub(in super::super) fn wake_all_primary_aps(phys: usize) {
    for apic in &PRIMARY_APIC_IDS[1..phys.min(MAX_WORKERS)] {
        let apic_id = apic.load(Ordering::Acquire);
        if apic_id != u32::MAX {
            wake_ap(apic_id);
        }
    }
}

/// Stops BSP's LAPIC periodic timer and masks all local LVT interrupt lines before switching CR3.
pub fn stop_bsp_lapic_for_warm_handoff() {
    LAPIC_TIMER_READY.store(false, Ordering::Release);
    if let Some(lapic) = current_lapic() {
        lapic.stop_timer(LAPIC_TIMER_VECTOR);
        lapic.mask_non_timer_lvts();
    }
    lapic_eoi();
}
