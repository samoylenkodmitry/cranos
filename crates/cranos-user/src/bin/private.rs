//! Test fixture for the private file service. Each color is an observable
//! result from a separate process. This executable has no storage selector.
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
    if version != VERSION || capacity < 256 * 128 * 4 {
        return 0;
    }
    let buf = unsafe { core::slice::from_raw_parts_mut(pixels, 256 * 128 * 4) };
    if first != 0 {
        unsafe { mem::init() };
        buf[..KEY].fill(0);
        buf[..5].copy_from_slice(b"state");
        return READ;
    }
    if event == SELECTION_CHANGED {
        return READ_SELECTED;
    }
    let color = match event {
        MISSING => {
            buf[KEY..KEY + VALUE.len()].copy_from_slice(VALUE);
            return WRITE | VALUE.len() as u64;
        }
        OK => 0xffff0000,          // blue, new
        DENIED => 0xff0000ff,      // red
        UNAVAILABLE => 0xff00ffff, // yellow
        IO => 0xffff00ff,          // magenta, failed read or commit
        e if e == OK | VALUE.len() as u64 && &buf[KEY..KEY + VALUE.len()] == VALUE => 0xff00ff00, // green, restored
        _ => COLOR.load(Ordering::Relaxed),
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
