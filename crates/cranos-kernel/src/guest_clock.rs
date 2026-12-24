//! The time stamp counter of a guest that comes back from a saved memory.
//!
//! Linux takes the rate of the counter once, at its start. The memory of a guest can come from a boot
//! in which CranOS measured another rate. The processor then scales the counter for this guest, so
//! its clocks and its sound stay right.

use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::clock_rate::{ONE, guest_ratio, scale};

use crate::kprintln;
use crate::svm::{VMCB_TSC_OFFSET, rd_u64, wr_u64, wrmsr};

const MSR_TSC_RATIO: u32 = 0xC000_0104;
/// The processor leaves these bytes of a guest's control block to the host. Zero stands for a guest
/// that started in this boot.
const RATIO: usize = 0x3E0;
const RATE: usize = 0x3E8;

static WARNED: AtomicBool = AtomicBool::new(false);

/// Lets the counter go on at `saved_tsc`, with the rate `saved_hz` that the guest knows.
///
/// # Safety
/// `vmcb` is the control block of a guest that does not run.
pub unsafe fn resume(vmcb: u64, saved_tsc: u64, saved_hz: u64, now_tsc: u64) {
    let hz = crate::cpu::tsc_hz();
    let mut ratio = guest_ratio(saved_hz, hz);
    if ratio != ONE && !can_scale() {
        if !WARNED.swap(true, Ordering::Relaxed) {
            kprintln!("[clock] this processor cannot scale the TSC of a guest. It knows {saved_hz} Hz, now {hz} Hz");
        }
        ratio = ONE;
    }
    unsafe {
        wr_u64(vmcb, RATIO, if ratio == ONE { 0 } else { ratio });
        wr_u64(vmcb, RATE, saved_hz);
        wr_u64(vmcb, VMCB_TSC_OFFSET, saved_tsc.wrapping_sub(scale(now_tsc, ratio)));
    }
}

/// Converts a reading of the host to the counter of the guest.
///
/// # Safety
/// `vmcb` is the control block of a guest.
pub unsafe fn guest_tsc(vmcb: u64, host_tsc: u64) -> u64 {
    let ratio = match unsafe { rd_u64(vmcb, RATIO) } {
        0 => ONE,
        ratio => ratio,
    };
    scale(host_tsc, ratio).wrapping_add(unsafe { rd_u64(vmcb, VMCB_TSC_OFFSET) })
}

/// Returns the rate that the guest knows.
///
/// # Safety
/// `vmcb` is the control block of a guest.
pub unsafe fn guest_hz(vmcb: u64) -> u64 {
    match unsafe { rd_u64(vmcb, RATE) } {
        0 => crate::cpu::tsc_hz(),
        hz => hz,
    }
}

/// Runs a guest with its own rate. A guest from this boot costs one read of its control block.
///
/// # Safety
/// `vmcb` is the control block of the guest that `run` enters on this processor.
#[inline]
pub unsafe fn with_rate(vmcb: u64, run: impl FnOnce()) {
    let ratio = unsafe { rd_u64(vmcb, RATIO) };
    if ratio == 0 {
        return run();
    }
    unsafe { wrmsr(MSR_TSC_RATIO, ratio) };
    run();
    unsafe { wrmsr(MSR_TSC_RATIO, ONE) };
}

fn can_scale() -> bool {
    crate::ring0::cpuid_read(0x8000_000A, 0).3 & (1 << 4) != 0
}
