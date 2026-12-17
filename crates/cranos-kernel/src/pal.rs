//! Bare-metal Platform Abstraction Layer (PAL) hooks for Rust `std`,
//! `cranos-web-time`, and standard C `libm` math symbols required by LLVM
//! codegen without any host libc or Linux runtime.

use core::alloc::{GlobalAlloc, Layout};
use core::arch::asm;

use crate::cpu;
use crate::kprintln;
use crate::serial;

#[unsafe(no_mangle)]
pub extern "C" fn cranos_clock_nanos() -> u64 {
    cpu::now_nanos()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_write(_fd: u32, write_buf: *const u8, nbytes: usize) {
    if write_buf.is_null() || nbytes == 0 {
        return;
    }
    let bytes = unsafe { core::slice::from_raw_parts(write_buf, nbytes) };
    if let Ok(s) = core::str::from_utf8(bytes) {
        serial::print_fmt(format_args!("{}", s));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_read(_fd: u32, _recv_buf: *mut u8, _nrequested: usize) -> usize {
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_log(msg_ptr: *const u8, len: usize) {
    unsafe { sys_write(2, msg_ptr, len) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_panic(msg_ptr: *const u8, len: usize) -> ! {
    kprintln!("\n=== CRANOS PANIC ===");
    unsafe { sys_write(2, msg_ptr, len) };
    kprintln!("");
    loop {
        unsafe { asm!("cli; hlt") };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_halt() {
    loop {
        unsafe { asm!("cli; hlt") };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_rand(recv_buf: *mut u32, words: usize) {
    if recv_buf.is_null() {
        return;
    }
    let mut state = unsafe { core::arch::x86_64::_rdtsc() } ^ 0x9E37_79B9_7F4A_7C15;
    for i in 0..words {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        unsafe {
            recv_buf.add(i).write(state as u32);
        }
    }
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

pub(crate) fn try_rdrand_u64() -> Option<u64> {
    if !cpu_has_rdrand() {
        return None;
    }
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

/// Bare-metal `getrandom 0.4` custom backend activated via `--cfg getrandom_backend="custom"`.
/// Pulls hardware entropy from x86_64 `RDRAND` when supported by CPUID, mixed with `RDTSC` and an
/// atomic counter (falling back to SplitMix64 on virtual CPUs without `RDRAND`).
#[unsafe(no_mangle)]
pub unsafe extern "Rust" fn __getrandom_v03_custom(
    dest: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    use core::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0xA076_1D64_78BD_642F);
    if dest.is_null() || len == 0 {
        return Ok(());
    }
    let tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let ctr = COUNTER.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    let mut z = tsc ^ ctr ^ try_rdrand_u64().unwrap_or(0);
    let mut off = 0usize;
    while off < len {
        let word = if let Some(hw) = try_rdrand_u64() {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            hw ^ z.rotate_left(17)
        } else {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        let bytes = word.to_le_bytes();
        let take = (len - off).min(8);
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), dest.add(off), take);
        }
        off += take;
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
