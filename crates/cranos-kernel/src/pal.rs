//! Bare-metal Platform Abstraction Layer (PAL) hooks for Rust `std` (`hermit-abi-0.5.3`),
//! `cranos-web-time`, and `getrandom` without any host libc or Linux runtime.
//!
//! Every exported `sys_*` symbol matches the exact C ABI in rustup's vendored
//! `hermit-abi-0.5.3/src/lib.rs` and avoids allocator or logging recursion.

use core::alloc::GlobalAlloc;
use core::arch::asm;
use core::ffi::{c_char, c_void};

use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::entropy::{self, Pool};
use cranos_runtime::futex::{FutexTable, Timespec};
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    PAL_CLOCK_REALTIME, PAL_EBADF, PAL_EFAULT, PalAllocPlan, PalWritevStep, mix_pal_event_time,
    pal_clock_timespec, pal_nanosleep_total_ns, plan_pal_alloc, plan_pal_writev_entry,
    validate_pal_entropy_request, validate_pal_read_fd, validate_pal_write_fd,
    validate_pal_writev_head,
};

use crate::cpu;
use crate::serial;
use crate::sync::SpinMutex;

const EBADF: i32 = PAL_EBADF;
const EFAULT: i32 = PAL_EFAULT;
const ENOSYS: i32 = 38;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IoVec {
    pub iov_base: *mut c_void,
    pub iov_len: usize,
}

static KERNEL_FUTEX: FutexTable<128> = FutexTable::new();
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

pub(crate) fn futex_active_waiters() -> usize {
    KERNEL_FUTEX.active_waiters()
}

pub(crate) fn futex_waiting_on(address: *const u32) -> usize {
    KERNEL_FUTEX.waiting_on(address)
}

#[unsafe(no_mangle)]
pub extern "C" fn cranos_clock_nanos() -> u64 {
    cpu::now_nanos()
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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_write(fd: i32, buf: *const u8, len: usize) -> isize {
    let count = match validate_pal_write_fd(fd, len, buf.is_null()) {
        Ok(0) => return 0,
        Ok(n) => n,
        Err(err) => return err,
    };
    let bytes = unsafe { core::slice::from_raw_parts(buf, count) };
    serial::write_bytes(bytes);
    count as isize
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_writev(fd: i32, iov: *const IoVec, iovcnt: usize) -> isize {
    let count = match validate_pal_writev_head(fd, iovcnt, iov.is_null()) {
        Ok(0) => return 0,
        Ok(n) => n,
        Err(err) => return err,
    };
    let mut total = 0usize;
    for i in 0..count {
        let entry = unsafe { iov.add(i).read() };
        match plan_pal_writev_entry(entry.iov_len, entry.iov_base.is_null(), total) {
            PalWritevStep::Skip => continue,
            PalWritevStep::Stop => break,
            PalWritevStep::Fault(res) => return res,
            PalWritevStep::Take(take) => {
                let bytes =
                    unsafe { core::slice::from_raw_parts(entry.iov_base.cast::<u8>(), take) };
                serial::write_bytes(bytes);
                total += take;
            }
        }
    }
    total as isize
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_read(fd: i32, buf: *mut u8, len: usize) -> isize {
    match validate_pal_read_fd(fd, len, buf.is_null()) {
        Ok(()) => 0,
        Err(err) => err,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_readv(fd: i32, iov: *const IoVec, iovcnt: usize) -> isize {
    match validate_pal_read_fd(fd, iovcnt, iov.is_null()) {
        Ok(()) => 0,
        Err(err) => err,
    }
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
pub unsafe extern "C" fn sys_malloc(size: usize, align: usize) -> *mut u8 {
    match plan_pal_alloc(size, align) {
        PalAllocPlan::ZeroSize(a) => a as *mut u8,
        PalAllocPlan::Valid(layout) => unsafe { crate::mem::ALLOCATOR.alloc(layout) },
        PalAllocPlan::Invalid => core::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_alloc(size: usize, align: usize) -> *mut u8 {
    unsafe { sys_malloc(size, align) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_alloc_zeroed(size: usize, align: usize) -> *mut u8 {
    match plan_pal_alloc(size, align) {
        PalAllocPlan::ZeroSize(a) => a as *mut u8,
        PalAllocPlan::Valid(layout) => unsafe { crate::mem::ALLOCATOR.alloc_zeroed(layout) },
        PalAllocPlan::Invalid => core::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_realloc(
    ptr: *mut u8,
    size: usize,
    align: usize,
    new_size: usize,
) -> *mut u8 {
    if new_size == 0 {
        if !ptr.is_null() && size > 0 {
            unsafe { sys_free(ptr, size, align) };
        }
        return align.max(1) as *mut u8;
    }
    if ptr.is_null() || size == 0 {
        return unsafe { sys_malloc(new_size, align) };
    }
    match plan_pal_alloc(size, align) {
        PalAllocPlan::Valid(old_layout) => unsafe {
            crate::mem::ALLOCATOR.realloc(ptr, old_layout, new_size)
        },
        PalAllocPlan::ZeroSize(_) | PalAllocPlan::Invalid => core::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_free(ptr: *mut u8, size: usize, align: usize) {
    if ptr.is_null() {
        return;
    }
    if let PalAllocPlan::Valid(layout) = plan_pal_alloc(size, align) {
        unsafe { crate::mem::ALLOCATOR.dealloc(ptr, layout) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_dealloc(ptr: *mut u8, size: usize, align: usize) {
    unsafe { sys_free(ptr, size, align) };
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

#[unsafe(no_mangle)]
pub extern "C" fn sys_open(_name: *const c_char, _flags: i32, _mode: i32) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_close(_fd: i32) -> i32 {
    -EBADF
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_stat(_name: *const c_char, _stat: *mut c_void) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_lstat(_name: *const c_char, _stat: *mut c_void) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_fstat(_fd: i32, _stat: *mut c_void) -> i32 {
    -EBADF
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_lseek(_fd: i32, _offset: isize, _whence: i32) -> isize {
    -(EBADF as isize)
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_fsync(_fd: i32) -> i32 {
    -EBADF
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_unlink(_name: *const c_char) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_rmdir(_name: *const c_char) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_mkdir(_name: *const i8, _mode: u32) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_getdents64(_fd: i32, _dirp: *mut c_void, _count: usize) -> i64 {
    -(EBADF as i64)
}

pub(crate) fn cpu_has_rdrand() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    match CACHED.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    let supported = (core::arch::x86_64::__cpuid(1).ecx & (1u32 << 30)) != 0;
    CACHED.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
    supported
}

#[inline]
fn try_rdrand_u64_hw() -> Option<u64> {
    for _ in 0..16 {
        let val: u64;
        let ok: u8;
        unsafe {
            core::arch::asm!(
                "rdrand {val}",
                "setc {ok}",
                val = out(reg) val,
                ok = out(reg_byte) ok,
                options(nomem, nostack),
            );
        }
        if ok != 0 {
            return Some(val);
        }
    }
    None
}

pub(crate) fn try_rdrand_u64() -> Option<u64> {
    if !cpu_has_rdrand() {
        return None;
    }
    try_rdrand_u64_hw()
}

static POOL: SpinMutex<Pool> = SpinMutex::new(Pool::new());
static EVENTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn seed_random(firmware: &[u8]) {
    POOL.lock().add_firmware(firmware);
}

pub(crate) fn event_time() {
    let time = unsafe { core::arch::x86_64::_rdtsc() };
    let _ = EVENTS.try_update(Ordering::Relaxed, Ordering::Relaxed, |old| {
        Some(mix_pal_event_time(old, time))
    });
}

pub(crate) fn fill_random(out: &mut [u8]) -> Result<(), &'static str> {
    let mut words: entropy::Words = [0; 8];
    let has_words = cpu_has_rdrand()
        && words
            .iter_mut()
            .all(|word| try_rdrand_u64_hw().map(|new| *word = new).is_some());
    let times = [
        unsafe { core::arch::x86_64::_rdtsc() },
        cpu::now_nanos(),
        EVENTS.load(Ordering::Relaxed),
    ];
    POOL.lock().draw(has_words.then_some(&words), &times, out)
}

unsafe fn fill_entropy_bytes(dest: *mut u8, len: usize) {
    if !dest.is_null() {
        // SAFETY: the caller gives memory of this length.
        let _ = fill_random(unsafe { core::slice::from_raw_parts_mut(dest, len) });
    }
}

pub(crate) fn random<const N: usize>() -> [u8; N] {
    let mut bytes = [0; N];
    let _ = fill_random(&mut bytes);
    bytes
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_read_entropy(buf: *mut u8, len: usize, flags: u32) -> isize {
    let count = match validate_pal_entropy_request(len, flags, buf.is_null()) {
        Ok(0) => return 0,
        Ok(n) => n,
        Err(err) => return err,
    };
    unsafe { fill_entropy_bytes(buf, count) };
    count as isize
}

/// Bare-metal `getrandom 0.4` custom backend activated via `--cfg getrandom_backend="custom"`.
#[unsafe(no_mangle)]
pub unsafe extern "Rust" fn __getrandom_v03_custom(
    dest: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    unsafe { fill_entropy_bytes(dest, len) };
    Ok(())
}
