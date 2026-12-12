//! Regression fixture. Draw one complete frame and hang on the first event.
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
    _now: u64,
    event: u64,
    first: u64,
    pixels: *mut u8,
    capacity: usize,
) -> u64 {
    if version != VERSION || capacity < 256 * 128 * 4 {
        return 0;
    }
    if first != 0 {
        unsafe { mem::init() };
    }
    if event != 0 {
        loop {
            core::hint::spin_loop()
        }
    }
    unsafe {
        core::ptr::write_bytes(pixels, 255, 256 * 128 * 4);
    }
    frame_reply(256, 128)
}
