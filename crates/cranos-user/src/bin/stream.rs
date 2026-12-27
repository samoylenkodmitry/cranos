//! Two installations of the same probe produce distinct tones. The installation
//! with storage writes a file after one second and changes pitch on restart. Its tone goes on during the save.
#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;

use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use cranos_runtime::{
    audio, files,
    process::{VERSION, animation_reply},
    service,
};

static PERIOD: AtomicUsize = AtomicUsize::new(0);
static ACCEPTED: AtomicUsize = AtomicUsize::new(0);
const READ: usize = 1;
const WRITE: usize = 2;
const SUBMIT: usize = 3;
static PENDING: AtomicUsize = AtomicUsize::new(0);

fn name(buf: &mut [u8]) {
    buf[..files::KEY].fill(0);
    buf[..4].copy_from_slice(b"tone");
}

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
    const SIZE: usize = 256 * 128 * 4;
    if version != VERSION || capacity < SIZE || pixels.is_null() {
        return 0;
    }
    let buf = unsafe { core::slice::from_raw_parts_mut(pixels, SIZE) };
    if first != 0 {
        unsafe { mem::init() };
        name(buf);
        PENDING.store(READ, Relaxed);
        return files::READ;
    }
    if files::saved(event).is_some_and(|result| result != service::OK) {
        return 0;
    }
    match PENDING.swap(0, Relaxed) {
        READ => {
            let period = match event {
                service::MISSING => 100,                                  // 480 Hz
                service::DENIED => 50,                                    // 960 Hz
                e if e == service::OK | 1 && buf[files::KEY] == 40 => 40, // 1200 Hz
                _ => return 0,
            };
            PERIOD.store(period, Relaxed);
        }
        SUBMIT => {
            if event == service::OK {
                if ACCEPTED.fetch_add(1, Relaxed) == 19 && PERIOD.load(Relaxed) == 100 {
                    name(buf);
                    buf[files::KEY] = 40;
                    PENDING.store(WRITE, Relaxed);
                    return files::WRITE_LATER | 1;
                }
            } else if event != audio::BUSY {
                return 0;
            }
        }
        WRITE if event != service::OK => return 0,
        WRITE => {}
        _ => {
            let period = PERIOD.load(Relaxed);
            let half = period / 2;
            let [hi0, hi1] = 4000i16.to_le_bytes();
            let [lo0, lo1] = (-4000i16).to_le_bytes();
            let hi = [hi0, hi1, hi0, hi1];
            let lo = [lo0, lo1, lo0, lo1];
            let frames = audio::mixer::CHUNK_FRAMES;
            for (i, frame) in buf[..frames * audio::FRAME_BYTES]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .enumerate()
            {
                *frame = if i % period < half { hi } else { lo };
            }
            PENDING.store(SUBMIT, Relaxed);
            return audio::STREAM | frames as u64;
        }
    }
    buf.fill(0xff);
    animation_reply(256, 128)
}
