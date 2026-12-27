use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

pub static CLOCK: AtomicU64 = AtomicU64::new(1);
static HEADLESS: AtomicBool = AtomicBool::new(false);
static RDRAND_CAP: AtomicU8 = AtomicU8::new(0);

/// Enables `INT 0x81` hosted worker syscalls for Rust `std` PAL hooks.
/// GUI binaries leave this disabled so legacy `INT 0x80` framing stays unchanged.
#[allow(dead_code)]
pub fn enable_headless() {
    HEADLESS.store(true, Ordering::Release);
}

#[inline(always)]
unsafe fn worker_syscall(nr: u64, a0: u64, a1: u64, a2: u64, a3: u64) -> i64 {
    let ret: i64;
    unsafe {
        core::arch::asm!(
            "int 0x81",
            inlateout("rax") nr => ret,
            in("rdi") a0,
            in("rsi") a1,
            in("rdx") a2,
            in("r10") a3,
            clobber_abi("C"),
        );
    }
    ret
}

#[unsafe(no_mangle)]
pub extern "C" fn cranos_clock_nanos() -> u64 {
    if HEADLESS.load(Ordering::Acquire) {
        unsafe { worker_syscall(cranos_runtime::worker::SYS_CLOCK_NANOS, 0, 0, 0, 0) as u64 }
    } else {
        CLOCK.load(Ordering::Relaxed)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_write(fd: u32, ptr: *const u8, len: usize) {
    if HEADLESS.load(Ordering::Acquire) && !ptr.is_null() && len > 0 {
        let _ = unsafe {
            worker_syscall(
                cranos_runtime::worker::SYS_WRITE,
                u64::from(fd),
                ptr as u64,
                len as u64,
                0,
            )
        };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_read(fd: u32, ptr: *mut u8, len: usize) -> usize {
    if !HEADLESS.load(Ordering::Acquire) || ptr.is_null() || len == 0 {
        return 0;
    }
    let ret = unsafe {
        worker_syscall(
            cranos_runtime::worker::SYS_READ,
            u64::from(fd),
            ptr as u64,
            len as u64,
            0,
        )
    };
    if ret > 0 { ret as usize } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_log(ptr: *const u8, len: usize) {
    sys_write(2, ptr, len);
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_panic(ptr: *const u8, len: usize) -> ! {
    sys_write(2, ptr, len);
    if HEADLESS.load(Ordering::Acquire) {
        let _ = unsafe { worker_syscall(cranos_runtime::worker::SYS_EXIT, 101, 0, 0, 0) };
    }
    sys_halt()
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_halt() -> ! {
    if HEADLESS.load(Ordering::Acquire) {
        let _ = unsafe { worker_syscall(cranos_runtime::worker::SYS_EXIT, 0, 0, 0, 0) };
    }
    unsafe { core::arch::asm!("ud2", options(noreturn)) }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_rand(dst: *mut u32, words: usize) {
    if unsafe { __getrandom_v03_custom(dst.cast(), words * 4) }.is_err() {
        sys_halt()
    }
}
fn try_rdrand_u64() -> Option<u64> {
    for _ in 0..10 {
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

#[inline]
fn has_rdrand() -> bool {
    match RDRAND_CAP.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let ok = (core::arch::x86_64::__cpuid(1).ecx & (1 << 30)) != 0;
            RDRAND_CAP.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "Rust" fn __getrandom_v03_custom(
    dst: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    if !has_rdrand() {
        return Err(getrandom::Error::UNSUPPORTED);
    }
    let slice = unsafe { core::slice::from_raw_parts_mut(dst, len) };
    let (chunks, rem) = slice.as_chunks_mut::<8>();
    for chunk in chunks {
        let Some(word) = try_rdrand_u64() else {
            return Err(getrandom::Error::UNSUPPORTED);
        };
        *chunk = word.to_ne_bytes();
    }
    if !rem.is_empty() {
        let Some(word) = try_rdrand_u64() else {
            return Err(getrandom::Error::UNSUPPORTED);
        };
        rem.copy_from_slice(&word.to_ne_bytes()[..rem.len()]);
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_alloc_aligned(nbytes: usize, align: usize) -> *mut u8 {
    let align = align.max(8).next_power_of_two();
    let Ok(layout) = Layout::from_size_align(nbytes.max(1), align) else {
        return core::ptr::null_mut();
    };
    unsafe { crate::mem::ALLOCATOR.alloc(layout) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_alloc_words(nwords: usize) -> *mut u32 {
    unsafe { sys_alloc_aligned(nwords.saturating_mul(4), 4).cast::<u32>() }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_getenv(
    recv_buf: *mut u32,
    words: usize,
    varname: *const u8,
    varname_len: usize,
) -> usize {
    if !HEADLESS.load(Ordering::Acquire) || varname.is_null() {
        return usize::MAX;
    }
    let cap = if recv_buf.is_null() {
        0
    } else {
        words.saturating_mul(4)
    };
    let ret = unsafe {
        worker_syscall(
            cranos_runtime::worker::SYS_GETENV,
            varname as u64,
            varname_len as u64,
            recv_buf as u64,
            cap as u64,
        )
    };
    if ret >= 0 { ret as usize } else { usize::MAX }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_argc() -> usize {
    if !HEADLESS.load(Ordering::Acquire) {
        return 0;
    }
    let ret = unsafe { worker_syscall(cranos_runtime::worker::SYS_ARGC, 0, 0, 0, 0) };
    if ret > 0 { ret as usize } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_argv(out_words: *mut u32, out_nwords: usize, arg_index: usize) -> usize {
    if !HEADLESS.load(Ordering::Acquire) {
        return 0;
    }
    let cap = if out_words.is_null() {
        0
    } else {
        out_nwords.saturating_mul(4)
    };
    let ret = unsafe {
        worker_syscall(
            cranos_runtime::worker::SYS_ARGV,
            arg_index as u64,
            out_words as u64,
            cap as u64,
            0,
        )
    };
    if ret >= 0 { ret as usize } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_cycle_count() -> usize {
    unsafe { core::arch::x86_64::_rdtsc() as usize }
}
