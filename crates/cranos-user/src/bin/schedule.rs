//! A finite computation with an accumulator in a volatile SIMD register.
//! Any lost register during resumption must invalidate the frame.
#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;
use cranos_runtime::process::{VERSION, frame_reply};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
unsafe extern "C" fn _start(
    version: u64,
    now: u64,
    _event: u64,
    first: u64,
    pixels: *mut u8,
    cap: usize,
) -> u64 {
    if version != VERSION || cap < 256 * 128 * 4 {
        return 0;
    }
    if first != 0 {
        unsafe { mem::init() };
        // Keep the first program busy while the second executable loads.
        // Group the dependent adds so the loop takes 240 million instructions
        // under QEMU's instruction clock, within the 350 ms startup budget.
        const ADDS: u64 = 8;
        let rounds = 24_000_000u64;
        let step = now | 1;
        let sum: u64;
        unsafe {
            core::arch::asm!(
                "movq xmm10,{step}",
                "pxor xmm11,xmm11",
                "2:",
                ".rept {adds}",
                "paddq xmm11,xmm10",
                ".endr",
                "dec {count}",
                "jnz 2b",
                "movq {sum},xmm11",
                step=in(reg)step,
                adds=const ADDS,
                count=inout(reg)rounds=>_,
                sum=lateout(reg)sum,
                out("xmm10")_,out("xmm11")_,
                options(nostack,nomem)
            );
        }
        if sum != step.wrapping_mul(rounds * ADDS) {
            return 0;
        }
    }
    let color = if first != 0 {
        [12, 170, 96, 255]
    } else {
        [23, 92, 182, 255]
    };
    let buf = unsafe { core::slice::from_raw_parts_mut(pixels, 256 * 128 * 4) };
    for pixel in buf.chunks_exact_mut(4) {
        pixel.copy_from_slice(&color);
    }
    frame_reply(256, 128)
}
