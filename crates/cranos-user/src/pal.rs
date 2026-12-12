use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU64, Ordering};
pub static CLOCK: AtomicU64 = AtomicU64::new(1);
#[unsafe(no_mangle)]
pub extern "C" fn cranos_clock_nanos() -> u64 {
    CLOCK.load(Ordering::Relaxed)
}
#[unsafe(no_mangle)]
pub extern "C" fn sys_write(_: u32, _: *const u8, _: usize) {}
#[unsafe(no_mangle)]
pub extern "C" fn sys_read(_: u32, _: *mut u8, _: usize) -> usize {
    0
}
#[unsafe(no_mangle)]
pub extern "C" fn sys_log(_: *const u8, _: usize) {}
#[unsafe(no_mangle)]
pub extern "C" fn sys_panic(_: *const u8, _: usize) -> ! {
    sys_halt()
}
#[unsafe(no_mangle)]
pub extern "C" fn sys_halt() -> ! {
    unsafe { core::arch::asm!("ud2", options(noreturn)) }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_rand(dst: *mut u32, words: usize) {
    if unsafe { __getrandom_v03_custom(dst.cast(), words * 4) }.is_err() {
        sys_halt()
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "Rust" fn __getrandom_v03_custom(
    dst: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    use core::arch::x86_64::*;
    if (__cpuid(1).ecx & (1 << 30)) == 0 {
        return Err(getrandom::Error::UNSUPPORTED);
    }
    for chunk in unsafe { core::slice::from_raw_parts_mut(dst, len) }.chunks_mut(8) {
        let mut word = 0u64;
        if !(0..10).any(|_| unsafe { _rdrand64_step(&mut word) } == 1) {
            return Err(getrandom::Error::UNSUPPORTED);
        }
        chunk.copy_from_slice(&word.to_ne_bytes()[..chunk.len()]);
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
    _recv_buf: *mut u32,
    _words: usize,
    _varname: *const u8,
    _varname_len: usize,
) -> usize {
    usize::MAX
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_argc() -> usize {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_argv(_out_words: *mut u32, _out_nwords: usize, _arg_index: usize) -> usize {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_cycle_count() -> usize {
    unsafe { core::arch::x86_64::_rdtsc() as usize }
}
