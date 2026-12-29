use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::cpu;
use crate::kprintln;

use super::bringup;
use super::dispatch::{MAX_WORKERS, cpu_relax};
use super::idle::enter_deep_idle_sti;

const IA32_APIC_BASE_MSR: u32 = 0x1B;
const IA32_X2APIC_ID_MSR: u32 = 0x802;
const IA32_X2APIC_EOI_MSR: u32 = 0x80B;
const IA32_X2APIC_SIVR_MSR: u32 = 0x80F;
const IA32_X2APIC_ICR_MSR: u32 = 0x830;
const IA32_X2APIC_LVT_TIMER_MSR: u32 = 0x832;
const IA32_X2APIC_LVT_THERMAL_MSR: u32 = 0x833;
const IA32_X2APIC_LVT_PERF_MSR: u32 = 0x834;
const IA32_X2APIC_LVT_LINT0_MSR: u32 = 0x835;
const IA32_X2APIC_LVT_LINT1_MSR: u32 = 0x836;
const IA32_X2APIC_LVT_ERR_MSR: u32 = 0x837;
const IA32_X2APIC_TIMER_INIT_MSR: u32 = 0x838;
const IA32_X2APIC_TIMER_CUR_MSR: u32 = 0x839;
const IA32_X2APIC_TIMER_DCR_MSR: u32 = 0x83E;

const LAPIC_ID: usize = 0x020;
const LAPIC_EOI: usize = 0x0B0;
const LAPIC_SVR: usize = 0x0F0;
const LAPIC_ICR_LO: usize = 0x300;
const LAPIC_ICR_HI: usize = 0x310;
const LAPIC_LVT_TIMER: usize = 0x320;
const LAPIC_LVT_THERMAL: usize = 0x330;
const LAPIC_LVT_PERF: usize = 0x340;
const LAPIC_LVT_LINT0: usize = 0x350;
const LAPIC_LVT_LINT1: usize = 0x360;
const LAPIC_LVT_ERR: usize = 0x370;
const LAPIC_TIMER_INIT: usize = 0x380;
const LAPIC_TIMER_CUR: usize = 0x390;
const LAPIC_TIMER_DCR: usize = 0x3E0;
pub(super) const LAPIC_TIMER_VECTOR: u32 = 0x40;

pub(super) static LAPIC_READY: AtomicBool = AtomicBool::new(false);
pub(super) static LAPIC_X2APIC: AtomicBool = AtomicBool::new(false);
pub(super) static LAPIC_MMIO: AtomicU64 = AtomicU64::new(0);
pub(super) static LAPIC_TIMER_READY: AtomicBool = AtomicBool::new(false);
pub(super) static LAPIC_TICKS_PER_MS: AtomicU32 = AtomicU32::new(0);
pub(super) static BSP_APIC_ID: AtomicU32 = AtomicU32::new(0);
pub(super) static PRIMARY_APIC_IDS: [AtomicU32; MAX_WORKERS] =
    [const { AtomicU32::new(u32::MAX) }; MAX_WORKERS];
pub(super) static PRIMARY_L3_IDS: [AtomicU32; MAX_WORKERS] =
    [const { AtomicU32::new(0) }; MAX_WORKERS];
pub(super) static ALL_AP_APIC_IDS: [AtomicU32; MAX_WORKERS] =
    [const { AtomicU32::new(u32::MAX) }; MAX_WORKERS];
pub(super) static ALL_AP_COUNT: AtomicUsize = AtomicUsize::new(0);

pub(super) struct Lapic {
    pub(super) mmio: u64,
    pub(super) x2apic: bool,
}

impl Lapic {
    pub(super) fn new(mmio_phys: u64, pml4_phys: u64) -> Self {
        let base_msr = unsafe { cpu::rdmsr(IA32_APIC_BASE_MSR) };
        let x2apic = (base_msr & (1 << 10)) != 0;
        let mmio = if mmio_phys != 0 {
            mmio_phys
        } else {
            base_msr & 0xFFFF_F000
        };
        if !x2apic {
            cpu::set_identity_range_cache_attr(pml4_phys, mmio, 4096, cpu::PAT_UC_BITS);
        }
        Self { mmio, x2apic }
    }

    pub(super) fn enable(&self) {
        unsafe {
            if self.x2apic {
                let svr = cpu::rdmsr(IA32_X2APIC_SIVR_MSR);
                cpu::wrmsr(IA32_X2APIC_SIVR_MSR, svr | 0x1FF);
            } else {
                let ptr = (self.mmio as usize + LAPIC_SVR) as *mut u32;
                let v = ptr.read_volatile();
                ptr.write_volatile(v | 0x1FF);
            }
        }
    }

    pub(super) fn current_id(&self) -> u32 {
        unsafe {
            if self.x2apic {
                cpu::rdmsr(IA32_X2APIC_ID_MSR) as u32
            } else {
                let ptr = (self.mmio as usize + LAPIC_ID) as *const u32;
                ptr.read_volatile() >> 24
            }
        }
    }

    pub(super) fn send_ipi(&self, dest_apic_id: u32, icr_lo: u32) {
        unsafe {
            if self.x2apic {
                let val = ((dest_apic_id as u64) << 32) | (icr_lo as u64);
                cpu::wrmsr(IA32_X2APIC_ICR_MSR, val);
            } else {
                let hi = (self.mmio as usize + LAPIC_ICR_HI) as *mut u32;
                let lo = (self.mmio as usize + LAPIC_ICR_LO) as *mut u32;
                while (lo.read_volatile() & (1 << 12)) != 0 {
                    core::hint::spin_loop();
                }
                hi.write_volatile(dest_apic_id << 24);
                lo.write_volatile(icr_lo);
                while (lo.read_volatile() & (1 << 12)) != 0 {
                    core::hint::spin_loop();
                }
            }
        }
    }

    fn write_reg(&self, mmio_off: usize, x2_msr: u32, val: u32) {
        unsafe {
            if self.x2apic {
                cpu::wrmsr(x2_msr, val as u64);
            } else {
                let ptr = (self.mmio as usize + mmio_off) as *mut u32;
                ptr.write_volatile(val);
            }
        }
    }

    fn read_reg(&self, mmio_off: usize, x2_msr: u32) -> u32 {
        unsafe {
            if self.x2apic {
                cpu::rdmsr(x2_msr) as u32
            } else {
                let ptr = (self.mmio as usize + mmio_off) as *const u32;
                ptr.read_volatile()
            }
        }
    }

    pub(super) fn mask_non_timer_lvts(&self) {
        const MASKED: u32 = 1 << 16;
        self.write_reg(LAPIC_LVT_THERMAL, IA32_X2APIC_LVT_THERMAL_MSR, MASKED);
        self.write_reg(LAPIC_LVT_PERF, IA32_X2APIC_LVT_PERF_MSR, MASKED);
        self.write_reg(LAPIC_LVT_LINT0, IA32_X2APIC_LVT_LINT0_MSR, MASKED);
        self.write_reg(LAPIC_LVT_LINT1, IA32_X2APIC_LVT_LINT1_MSR, MASKED);
        self.write_reg(LAPIC_LVT_ERR, IA32_X2APIC_LVT_ERR_MSR, MASKED);
    }

    pub(super) fn begin_oneshot_calibration(&self) -> Option<u64> {
        self.mask_non_timer_lvts();
        // Divide by 16
        self.write_reg(LAPIC_TIMER_DCR, IA32_X2APIC_TIMER_DCR_MSR, 0x3);
        if cpu::hypervisor_lapic_div16_hz().is_some() {
            return None;
        }
        // Masked one-shot calibration window against calibrated TSC.
        self.write_reg(
            LAPIC_LVT_TIMER,
            IA32_X2APIC_LVT_TIMER_MSR,
            (1 << 16) | LAPIC_TIMER_VECTOR,
        );
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, u32::MAX);
        Some(cpu::now_nanos())
    }

    pub(super) fn finish_periodic_timer_hz(&self, hz: u32, cal_start_ns: Option<u64>) -> bool {
        if hz == 0 {
            return false;
        }
        let ticks_per_sec = if let Some(hv_hz) = cpu::hypervisor_lapic_div16_hz() {
            hv_hz
        } else {
            let sample_window = |started_ns: u64| -> bringup::LapicCalibration {
                let rem_us = bringup::remaining_wait_us(
                    started_ns,
                    cpu::now_nanos(),
                    bringup::LAPIC_MIN_CAL_US,
                );
                if rem_us > 0 {
                    cpu::busy_wait_us(rem_us);
                }
                let cur = self.read_reg(LAPIC_TIMER_CUR, IA32_X2APIC_TIMER_CUR_MSR);
                let elapsed_ns = cpu::now_nanos().saturating_sub(started_ns);
                self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, 0);
                bringup::lapic_ticks_per_sec_from_window(cur, elapsed_ns)
            };

            let first = match cal_start_ns {
                Some(started_ns) => sample_window(started_ns),
                None => bringup::LapicCalibration::Underflowed,
            };
            let result = match first {
                bringup::LapicCalibration::Hz(hz) => bringup::LapicCalibration::Hz(hz),
                bringup::LapicCalibration::TooFewTicks => bringup::LapicCalibration::TooFewTicks,
                bringup::LapicCalibration::Underflowed => {
                    // Counter underflowed or was not pre-armed: run a fresh 2 ms window.
                    self.write_reg(LAPIC_TIMER_DCR, IA32_X2APIC_TIMER_DCR_MSR, 0x3);
                    self.write_reg(
                        LAPIC_LVT_TIMER,
                        IA32_X2APIC_LVT_TIMER_MSR,
                        (1 << 16) | LAPIC_TIMER_VECTOR,
                    );
                    self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, u32::MAX);
                    sample_window(cpu::now_nanos())
                }
            };
            match result {
                bringup::LapicCalibration::Hz(hz) => hz,
                bringup::LapicCalibration::Underflowed | bringup::LapicCalibration::TooFewTicks => {
                    return false;
                }
            }
        };
        let ticks_per_ms = (ticks_per_sec / 1000).clamp(500, u32::MAX as u64) as u32;
        LAPIC_TICKS_PER_MS.store(ticks_per_ms, Ordering::Release);
        let period_ticks = (ticks_per_sec / (hz as u64)).clamp(500, u32::MAX as u64) as u32;
        // Periodic mode (bit 17 = 1), unmasked (bit 16 = 0), vector 0x40
        self.write_reg(
            LAPIC_LVT_TIMER,
            IA32_X2APIC_LVT_TIMER_MSR,
            (1 << 17) | LAPIC_TIMER_VECTOR,
        );
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, period_ticks);
        true
    }

    pub(super) fn start_periodic_timer_ticks(&self, vector: u32, period_ticks: u32) {
        if period_ticks == 0 {
            return;
        }
        self.mask_non_timer_lvts();
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, 0);
        self.write_reg(LAPIC_TIMER_DCR, IA32_X2APIC_TIMER_DCR_MSR, 0x3);
        self.write_reg(
            LAPIC_LVT_TIMER,
            IA32_X2APIC_LVT_TIMER_MSR,
            (1 << 17) | vector,
        );
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, period_ticks);
    }

    fn start_oneshot_timer_ticks(&self, vector: u32, ticks: u32) {
        if ticks == 0 {
            return;
        }
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, 0);
        self.write_reg(LAPIC_TIMER_DCR, IA32_X2APIC_TIMER_DCR_MSR, 0x3);
        self.write_reg(LAPIC_LVT_TIMER, IA32_X2APIC_LVT_TIMER_MSR, vector);
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, ticks);
    }

    pub(super) fn stop_timer(&self, vector: u32) {
        self.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, 0);
        self.write_reg(
            LAPIC_LVT_TIMER,
            IA32_X2APIC_LVT_TIMER_MSR,
            (1 << 16) | vector,
        );
    }
}

/// The desktop core calls this when the clock changes from the rate `first` to `hz`. The timers of all
/// cores were measured with the first rate.
pub fn correct_timers(first: u64, hz: u64) {
    let before = LAPIC_TICKS_PER_MS.load(Ordering::Acquire);
    if before == 0 || cpu::hypervisor_lapic_div16_hz().is_some() {
        return;
    }
    let right = |ticks: u32| {
        (ticks as u128 * hz as u128 / first.max(1) as u128).clamp(500, u32::MAX as u128) as u32
    };
    LAPIC_TICKS_PER_MS.store(right(before), Ordering::Release);
    kprintln!(
        "[smp] the timers of the cores have {} ticks in 1 ms, before {before}",
        right(before)
    );
    if let Some(lapic) =
        current_lapic().filter(|lapic| lapic_timer_ready() && lapic.current_id() == bsp_apic_id())
    {
        let period = lapic.read_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR);
        lapic.write_reg(LAPIC_TIMER_INIT, IA32_X2APIC_TIMER_INIT_MSR, right(period));
    }
}

pub fn ap_lapic_ticks_per_ms() -> u32 {
    LAPIC_TICKS_PER_MS.load(Ordering::Acquire)
}

pub fn arm_ap_oneshot_timer_ticks(ticks: u32) {
    if let Some(lapic) = current_lapic() {
        lapic.start_oneshot_timer_ticks(crate::idt::AP_SVM_WAKE_VECTOR as u32, ticks.max(1));
    }
}

/// Returns `true` while the calling AP's Local APIC oneshot timer is still counting down.
pub fn ap_oneshot_timer_running() -> bool {
    current_lapic()
        .is_some_and(|lapic| lapic.read_reg(LAPIC_TIMER_CUR, IA32_X2APIC_TIMER_CUR_MSR) != 0)
}

pub fn restore_ap_periodic_timer() {
    if let Some(lapic) = current_lapic() {
        lapic.start_periodic_timer_ticks(
            crate::idt::AP_SVM_WAKE_VECTOR as u32,
            LAPIC_TICKS_PER_MS.load(Ordering::Acquire),
        );
    }
}

pub(super) fn current_lapic() -> Option<Lapic> {
    if !LAPIC_READY.load(Ordering::Acquire) {
        return None;
    }
    Some(Lapic {
        mmio: LAPIC_MMIO.load(Ordering::Relaxed),
        x2apic: LAPIC_X2APIC.load(Ordering::Relaxed),
    })
}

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

pub fn lapic_timer_ready() -> bool {
    LAPIC_TIMER_READY.load(Ordering::Acquire)
}

/// Returns the Local APIC ID of the boot processor (Core 0) for physical MSI/MSI-X targeting.
pub fn bsp_apic_id() -> u32 {
    BSP_APIC_ID.load(Ordering::Acquire)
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

pub(super) fn wake_all_primary_aps(phys: usize) {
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
