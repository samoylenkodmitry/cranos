use cranos_runtime::futex::{FutexTable, Timespec};

use crate::cpu;

static KERNEL_FUTEX: FutexTable<128> = FutexTable::new();

pub(crate) fn futex_active_waiters() -> usize {
    KERNEL_FUTEX.active_waiters()
}

pub(crate) fn futex_waiting_on(address: *const u32) -> usize {
    KERNEL_FUTEX.waiting_on(address)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_futex_wait(
    address: *mut u32,
    expected: u32,
    timeout: *const Timespec,
    flags: u32,
) -> i32 {
    let ts = if timeout.is_null() {
        None
    } else {
        Some(unsafe { timeout.read() })
    };
    unsafe { KERNEL_FUTEX.wait(address.cast_const(), expected, ts, flags, cpu::now_nanos) }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_futex_wake(address: *mut u32, count: i32) -> i32 {
    KERNEL_FUTEX.wake(address.cast_const(), count)
}
