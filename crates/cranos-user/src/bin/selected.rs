//! A process that can display the selected file but never opens a private
//! name. Purple after revocation means bytes reached this run at least once.
#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;

use core::sync::atomic::{AtomicU32, Ordering};
use cranos_runtime::files::*;
use cranos_runtime::process::{VERSION, frame_reply};

static COLOR: AtomicU32 = AtomicU32::new(0);
const VALUE: &[u8] = "Новый файл".as_bytes();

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
    if version != VERSION || capacity < 256 * 128 * 4 || pixels.is_null() {
        return 0;
    }
    if first != 0 {
        unsafe { mem::init() };
    }
    let buf = unsafe { core::slice::from_raw_parts_mut(pixels, 256 * 128 * 4) };
    let before = COLOR.load(Ordering::Relaxed);
    if first != 0 || event == SELECTION_CHANGED {
        // The name field is output-only. Input must never select another key.
        buf[..FRAME].fill(0);
        buf[..5].copy_from_slice(b"other");
        return READ_SELECTED;
    }
    let color = match event {
        DENIED if before == 0 || before == 0xff0000ff => 0xff0000ff,
        DENIED => 0xffff00ff,
        e if e == OK | VALUE.len() as u64
            && &buf[..5] == b"state"
            && buf[5..KEY].iter().all(|&x| x == 0)
            && &buf[KEY..KEY + VALUE.len()] == VALUE =>
        {
            0xff00ff00
        }
        _ => before,
    };
    if color == 0 {
        return 0;
    }
    COLOR.store(color, Ordering::Relaxed);
    let bytes = color.to_le_bytes();
    for p in buf.as_chunks_mut::<4>().0 {
        *p = bytes;
    }
    frame_reply(256, 128)
}
