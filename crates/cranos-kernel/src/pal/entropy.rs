use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::entropy::{self, Pool};
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    mix_pal_event_time, validate_pal_entropy_request,
};

use crate::cpu;
use crate::sync::SpinMutex;

fn cpu_has_rdrand() -> bool {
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
