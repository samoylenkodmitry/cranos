//! Draw a moving stripe. This process requires no input or drawing toolkit.
#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;

use core::sync::atomic::{AtomicUsize, Ordering};
use cranos_runtime::process::{VERSION, animation_reply};
use cranos_runtime::surface::TICK;

static STEP: AtomicUsize = AtomicUsize::new(0);

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
unsafe extern "C" fn _start(
    version: u64,
    _now: u64,
    event: u64,
    first: u64,
    pixels: *mut u8,
    capacity: usize,
) -> u64 {
    const ROW: usize = 320 * 4;
    const SIZE: usize = ROW * 160;
    if version != VERSION || capacity < SIZE || pixels.is_null() {
        return 0;
    }
    if first != 0 {
        unsafe { mem::init() };
    }
    if event >> 48 == TICK as u64 {
        STEP.fetch_add(1, Ordering::Relaxed);
    }
    let x = (STEP.load(Ordering::Relaxed) % 97) * 3 * 4;
    let image = unsafe { core::slice::from_raw_parts_mut(pixels, SIZE) };
    for row in image.chunks_exact_mut(ROW) {
        for pixel in row.chunks_exact_mut(4) {
            pixel.copy_from_slice(&[21, 62, 91, 255]);
        }
        row[x..x + 24 * 4].fill(255);
    }
    animation_reply(320, 160)
}
