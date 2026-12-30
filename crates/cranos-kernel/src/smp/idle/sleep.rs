use core::arch::asm;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::smp::dispatch::MAX_WORKERS;
use crate::smp::lapic::{PRIMARY_APIC_IDS, current_lapic, wake_ap};

use super::amd::AMD_CC6_IO_PORT;
use super::slots::{record_local_hw_clock_state, record_sleep_enter, record_sleep_return};

pub(in crate::smp) static USE_MWAIT_IDLE: AtomicBool = AtomicBool::new(false);
pub(in crate::smp) static AP_IN_CC6: [AtomicBool; MAX_WORKERS] =
    [const { AtomicBool::new(false) }; MAX_WORKERS];
pub(in crate::smp) const AP_IDLE_SPINS: u32 = 16_000;

/// Enters hardware AMD CC6 deep sleep (I/O C2 trigger port) when available on bare metal,
/// otherwise falls back to architectural `sti; hlt; cli`.
///
/// The `sti` interrupt shadow guarantees the immediately following `in al, dx` or `hlt`
/// executes atomically before any pending maskable interrupt fires, preventing missed wakeups.
#[inline]
pub fn enter_deep_idle_sti() {
    let port = AMD_CC6_IO_PORT.load(Ordering::Acquire);
    let t0 = unsafe { core::arch::x86_64::_rdtsc() };
    record_sleep_enter(t0);
    if port != 0 {
        unsafe {
            asm!(
                "sti",
                "in al, dx",
                "in al, 0x80",
                "cli",
                in("dx") port,
                out("al") _,
                options(nomem, nostack),
            );
        }
    } else {
        unsafe { asm!("sti; hlt; cli", options(nomem, nostack)) };
    }
    let dt = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0);
    record_sleep_return(dt);
}

pub(in crate::smp) fn park_forever_deep() -> ! {
    if let Some(lapic) = current_lapic() {
        lapic.mask_non_timer_lvts();
        lapic.stop_timer(crate::idt::AP_SVM_WAKE_VECTOR as u32);
    }
    record_local_hw_clock_state();
    let port = AMD_CC6_IO_PORT.load(Ordering::Acquire);
    loop {
        let t0 = unsafe { core::arch::x86_64::_rdtsc() };
        record_sleep_enter(t0);
        if port != 0 {
            unsafe {
                asm!(
                    "cli",
                    "in al, dx",
                    "in al, 0x80",
                    in("dx") port,
                    out("al") _,
                    options(nomem, nostack),
                );
            }
        } else {
            unsafe { asm!("cli; hlt", options(nomem, nostack)) };
        }
        let dt = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0);
        record_sleep_return(dt);
    }
}

/// Only an interrupt ends the sleep of a core on this computer. A processor with CC6 works this way. A
/// processor without MWAIT has only `hlt`, and each emulator hides MWAIT.
pub fn sleeps_until_interrupt() -> bool {
    AMD_CC6_IO_PORT.load(Ordering::Acquire) != 0 || !USE_MWAIT_IDLE.load(Ordering::Acquire)
}

/// Returns true while this core sleeps until an interrupt.
pub fn sleeps(slot: usize) -> bool {
    slot < MAX_WORKERS && AP_IN_CC6[slot].load(Ordering::SeqCst)
}

pub(in crate::smp) fn wake_sleeping_ap(slot: usize) {
    if sleeps(slot) {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id != u32::MAX {
            wake_ap(apic_id);
        }
    }
}
