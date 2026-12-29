use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::kernel_cfg_winbase_hotpath::{
    UefiProcessorsStatusView, format_too_few_cores_reason, windows_processor_count_for_cores,
};
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::format_uefi_processors_status_json_into_stack;
use cranos_runtime::windows_container::MOST_PROCESSORS;

use super::super::stored;
use super::super::windows_base;
use crate::cpu;

#[repr(align(64))]
pub(super) struct LockWaitCounters {
    pub(super) waits: AtomicU64,
    pub(super) wait_ticks: AtomicU64,
    pub(super) longest_ticks: AtomicU64,
}

impl LockWaitCounters {
    const fn new() -> Self {
        Self {
            waits: AtomicU64::new(0),
            wait_ticks: AtomicU64::new(0),
            longest_ticks: AtomicU64::new(0),
        }
    }

    pub(super) fn reset(&self) {
        self.waits.store(0, Ordering::Relaxed);
        self.wait_ticks.store(0, Ordering::Relaxed);
        self.longest_ticks.store(0, Ordering::Relaxed);
    }

    pub(super) fn record(&self, ticks: u64) {
        self.waits.fetch_add(1, Ordering::Relaxed);
        self.wait_ticks.fetch_add(ticks, Ordering::Relaxed);
        self.longest_ticks.fetch_max(ticks, Ordering::Relaxed);
    }
}

pub(super) static LOCK_WAIT_COUNTERS: LockWaitCounters = LockWaitCounters::new();

/// The processors of the one stored Windows for all programs.
pub struct Setting {
    /// The choice of the person.
    pub wanted: usize,
    /// What the next Windows gets.
    pub next: usize,
    pub stored: Option<usize>,
    /// Why the next Windows gets fewer than the wanted ones.
    pub too_few: Option<String>,
}

pub fn setting() -> Setting {
    let wanted = crate::system_config::windows_processors();
    let aps = crate::smp::guest_aps();
    let next = windows_processor_count_for_cores(wanted, aps);
    let too_few = format_too_few_cores_reason(wanted, aps);
    Setting {
        wanted,
        next,
        stored: stored::processors(),
        too_few,
    }
}

#[inline]
pub(in crate::svm_uefi) fn poll_core_policy() -> (usize, usize, usize) {
    let wanted = crate::system_config::windows_processors();
    let aps = crate::smp::guest_aps();
    (wanted, aps, windows_processor_count_for_cores(wanted, aps))
}

pub(in crate::svm_uefi) fn count_for_firmware(own: Option<usize>) -> usize {
    own.map_or_else(
        || poll_core_policy().2,
        |count| count.clamp(1, MOST_PROCESSORS),
    )
}

pub(in crate::svm_uefi) fn with_status_json<R>(
    running: Option<usize>,
    f: impl FnOnce(&str) -> R,
) -> R {
    let ticks_per_us = (cpu::tsc_hz() / 1_000_000).max(1);
    let (setting, guest_aps, next) = poll_core_policy();
    let stored = stored::processors();
    let lock_waits = LOCK_WAIT_COUNTERS.waits.load(Ordering::Relaxed);
    let lock_wait_us = LOCK_WAIT_COUNTERS.wait_ticks.load(Ordering::Relaxed) / ticks_per_us;
    let longest_lock_wait_us =
        LOCK_WAIT_COUNTERS.longest_ticks.load(Ordering::Relaxed) / ticks_per_us;
    let mut buf = [0u8; 384];
    let res = windows_base::with_last_end(|preparation| {
        format_uefi_processors_status_json_into_stack(
            &mut buf,
            &UefiProcessorsStatusView {
                count: running,
                stored,
                setting,
                next,
                guest_aps,
                preparation,
                lock_waits,
                lock_wait_us,
                longest_lock_wait_us,
            },
        )
    });
    match res {
        Ok(len) => f(core::str::from_utf8(&buf[..len]).unwrap_or("")),
        Err(heap) => f(&heap),
    }
}
