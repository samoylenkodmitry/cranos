use core::sync::atomic::Ordering;

use crate::cpu;
use crate::kprintln;

use super::super::bringup;
use super::regs::Lapic;
use super::state::{
    IA32_X2APIC_LVT_TIMER_MSR, IA32_X2APIC_TIMER_CUR_MSR, IA32_X2APIC_TIMER_DCR_MSR,
    IA32_X2APIC_TIMER_INIT_MSR, LAPIC_LVT_TIMER, LAPIC_TICKS_PER_MS, LAPIC_TIMER_CUR,
    LAPIC_TIMER_DCR, LAPIC_TIMER_INIT, LAPIC_TIMER_VECTOR, bsp_apic_id, current_lapic,
    lapic_timer_ready,
};

impl Lapic {
    pub(in super::super) fn begin_oneshot_calibration(&self) -> Option<u64> {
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

    pub(in super::super) fn finish_periodic_timer_hz(
        &self,
        hz: u32,
        cal_start_ns: Option<u64>,
    ) -> bool {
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

    pub(in super::super) fn start_periodic_timer_ticks(&self, vector: u32, period_ticks: u32) {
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

    pub(in super::super) fn stop_timer(&self, vector: u32) {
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
