use core::sync::atomic::Ordering;

use cranos_runtime::power_policy::{
    CLEVO_ALL_CHANNELS_MASK, CLEVO_EC_FBUF, CLEVO_EC_FCMD, CLEVO_EC_FDAT, ClevoEcIo,
    clevo_restore_auto_fans_with, clevo_write_fan_duties_with,
};

use super::super::state::{CLEVO_MANUAL_MASK, HAS_CLEVO_EC, LAST_WRITTEN_CPU, LAST_WRITTEN_GPU};
use super::io::{ec_read_ram, ec_write_ram};
use crate::cpu;

// Clevo NH5xAx EC81 RAM mailbox offsets (ssdt4.dsl OperationRegion EC81)
const CLEVO_EC_FBF1: u8 = 0xFB;
const CLEVO_EC_CMD_READ_INFO: u8 = 0xC0;

pub(in crate::power) fn read_clevo_ec_gpu_temp_c() -> Option<u8> {
    if !HAS_CLEVO_EC.load(Ordering::Acquire) {
        return None;
    }
    if !ec_write_ram(CLEVO_EC_FDAT, 0x00) || !ec_write_ram(CLEVO_EC_FCMD, CLEVO_EC_CMD_READ_INFO) {
        return None;
    }
    cpu::busy_wait_us(150);
    let b0 = ec_read_ram(CLEVO_EC_FDAT);
    let b1 = ec_read_ram(CLEVO_EC_FBUF);
    let b2 = ec_read_ram(CLEVO_EC_FBF1);
    let _ = ec_write_ram(CLEVO_EC_FCMD, 0x00);

    // In Clevo NH5xAx `0x64` (`Fan2Info`), (FDAT, FBUF) carry GPU remote/local temperatures
    // and FBF1 carries the duty byte. Taking the max plausible temperature across (b0, b1)
    // is order-independent and fail-safe if remote/local positions vary across EC revisions.
    let mut best = 0u8;
    for opt in [b0, b1] {
        if let Some(v) = opt
            && (25..=110).contains(&v)
            && v > best
        {
            best = v;
        }
    }
    if best == 0
        && let Some(v) = b2
        && (35..=105).contains(&v)
        && v.abs_diff(LAST_WRITTEN_GPU.load(Ordering::Relaxed)) > 3
    {
        best = v;
    }
    if best >= 25 { Some(best) } else { None }
}

struct KernelClevoEcIo;

impl ClevoEcIo for KernelClevoEcIo {
    fn write_ram(&mut self, offset: u8, val: u8) -> bool {
        ec_write_ram(offset, val)
    }

    fn delay_us(&mut self, us: u64) {
        cpu::busy_wait_us(us);
    }
}

pub(in crate::power) fn clevo_write_fan_duties(cpu_duty: u8, gpu_duty: u8) -> bool {
    if !HAS_CLEVO_EC.load(Ordering::Acquire) {
        return false;
    }
    let mut io = KernelClevoEcIo;
    if !clevo_write_fan_duties_with(&CLEVO_MANUAL_MASK, cpu_duty, gpu_duty, &mut io) {
        LAST_WRITTEN_CPU.store(0, Ordering::Release);
        LAST_WRITTEN_GPU.store(0, Ordering::Release);
        return false;
    }
    LAST_WRITTEN_CPU.store(cpu_duty, Ordering::Release);
    LAST_WRITTEN_GPU.store(gpu_duty, Ordering::Release);
    true
}

/// Immediately restores all manual Clevo EC fan channels back to firmware automatic control
/// (exact ACPI WMBB 0x69 / payload 0x0f rollback). Keeps un-restored channel bits armed on
/// partial EC failures so subsequent calls retry until all channels return to automatic control.
/// Safe to call from reboot/panic/exception.
pub fn restore_auto_fans() {
    if !HAS_CLEVO_EC.load(Ordering::Acquire) {
        return;
    }
    if (CLEVO_MANUAL_MASK.load(Ordering::Acquire) & CLEVO_ALL_CHANNELS_MASK) == 0 {
        return;
    }
    LAST_WRITTEN_CPU.store(0, Ordering::Release);
    LAST_WRITTEN_GPU.store(0, Ordering::Release);
    let mut io = KernelClevoEcIo;
    let _ = clevo_restore_auto_fans_with(&CLEVO_MANUAL_MASK, &mut io);
}
