use core::arch::asm;
#[cfg(target_os = "hermit")]
use core::ffi::c_char;

use cranos_runtime::futex::Timespec;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    PAL_CLOCK_REALTIME, PAL_EFAULT, pal_clock_timespec, pal_nanosleep_total_ns,
};

use crate::cpu;
#[cfg(target_os = "hermit")]
use crate::sync::SpinMutex;

const EFAULT: i32 = PAL_EFAULT;
pub(super) const ENOSYS: i32 = 38;

#[cfg(target_os = "hermit")]
static KERNEL_STD_ENTRY: SpinMutex<Option<fn() -> !>> = SpinMutex::new(None);

#[cfg(target_os = "hermit")]
pub(crate) fn enter_std_runtime(entry: fn() -> !) -> ! {
    *KERNEL_STD_ENTRY.lock() = Some(entry);
    unsafe extern "C" {
        fn runtime_entry(argc: i32, argv: *const *const c_char, env: *const *const c_char) -> !;
    }
    // SAFETY: Heap allocator and BSP `%fs:` TLS are active before this call.
    // `std`'s Hermit `runtime_entry` initializes `std::sys::env::hermit::ENV`
    // (avoiding panics on any `std::env::var` / `std::env::vars` call) and
    // transfers control into our `extern "C" fn main` below.
    unsafe { runtime_entry(0, core::ptr::null(), core::ptr::null()) }
}

#[cfg(target_os = "hermit")]
#[unsafe(no_mangle)]
pub extern "C" fn main(_argc: isize, _argv: *const *const c_char) -> i32 {
    if let Some(entry) = KERNEL_STD_ENTRY.lock().take() {
        entry();
    }
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cranos_clock_nanos() -> u64 {
    cpu::now_nanos()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_clock_gettime(clockid: i32, tp: *mut Timespec) -> i32 {
    if tp.is_null() {
        return -EFAULT;
    }
    let since_boot = cpu::now_nanos();
    // An unknown time stays the time since the boot.
    let unix = (clockid == PAL_CLOCK_REALTIME)
        .then(crate::local_time::unix_now_ns)
        .flatten();
    let (tv_sec, tv_nsec) = match pal_clock_timespec(clockid, since_boot, unix) {
        Ok(parts) => parts,
        Err(err) => return err,
    };
    unsafe {
        tp.write(Timespec { tv_sec, tv_nsec });
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_yield() {
    core::hint::spin_loop();
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_usleep(usecs: u64) {
    if usecs > 0 {
        cpu::busy_wait_us(usecs);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_nanosleep(req: *const Timespec) -> i32 {
    if req.is_null() {
        return -EFAULT;
    }
    let ts = unsafe { req.read() };
    let total_ns = match pal_nanosleep_total_ns(ts.tv_sec, ts.tv_nsec) {
        Ok(ns) => ns,
        Err(err) => return err,
    };
    let start = cpu::now_nanos();
    while cpu::now_nanos().saturating_sub(start) < total_ns {
        core::hint::spin_loop();
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_available_parallelism() -> usize {
    crate::smp::physical_cores().max(1)
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_abort() -> ! {
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_exit(_status: i32) -> ! {
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_spawn2(
    _func: extern "C" fn(usize),
    _arg: usize,
    _prio: u8,
    _stack_size: usize,
    _core_id: isize,
) -> u32 {
    // Returning Tid 0 causes std::thread::spawn to drop ThreadInit cleanly and return Err.
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_join(_tid: u32) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_getpid() -> i32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_getpagesize() -> i32 {
    4096
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_get_errno() -> i32 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_errno() -> i32 {
    0
}
