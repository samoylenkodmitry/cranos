//! Service test with the unmodified MusicPlayer from the Cranpose desktop app.
//! A click alternates the pitch. The process remembers it when granted files.
#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;

use cranos_runtime::{
    audio, files,
    process::{VERSION, frame_reply},
    service, surface,
};
use cranpose_audio::backend::AudioSink;
use desktop_app::app::music::{MusicOutput, MusicPlayer, Voicing};
use std::{
    cell::RefCell,
    rc::Rc,
    sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::Relaxed},
};

struct RenderTarget;
impl AudioSink for RenderTarget {}

fn play(out: &mut [u8], key: u8, frames: usize) -> u64 {
    let target = Rc::new(RefCell::new(None));
    let device = Rc::clone(&target);
    let player = MusicPlayer::new(MusicOutput::new(move |mut renderer| {
        renderer.set_device_format(audio::RATE as f32, 2);
        *device.borrow_mut() = Some(renderer);
        Ok(Box::new(RenderTarget))
    }));
    player.key_down(key, 110, Voicing::DEFAULT);
    let mut renderer = target.take().unwrap();
    let mut samples = [0f32; 960];
    for chunk in out[..frames * 4].chunks_mut(samples.len() * 2) {
        let n = chunk.len() / 2;
        let _ = renderer.render(&mut samples[..n]);
        for (dst, sample) in chunk.as_chunks_mut::<2>().0.iter_mut().zip(&samples[..n]) {
            *dst = ((sample.clamp(-1., 1.) * 32767.) as i16).to_le_bytes();
        }
    }
    audio::PLAY | frames as u64
}

const LOAD: u8 = 1;
const SAVE: u8 = 2;
const PLAYING: u8 = 3;
const SAVE_AGAIN: u8 = 4;
static PENDING: AtomicU8 = AtomicU8::new(0);
static NOTE: AtomicU8 = AtomicU8::new(69);
static COLOR: AtomicU32 = AtomicU32::new(0);
/// The pitch changed during a save, so it needs one more.
static CHANGED: AtomicBool = AtomicBool::new(false);
fn name(buf: &mut [u8]) {
    buf[..files::KEY].fill(0);
    buf[..5].copy_from_slice(b"pitch");
}
fn save(buf: &mut [u8]) -> u64 {
    name(buf);
    buf[files::KEY] = NOTE.load(Relaxed);
    files::WRITE_LATER | 1
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
unsafe extern "C" fn _start(
    version: u64,
    now: u64,
    event: u64,
    first: u64,
    pixels: *mut u8,
    capacity: usize,
) -> u64 {
    if version != VERSION || capacity < audio::MAX_FRAMES * 4 {
        return 0;
    }
    let buf = unsafe { core::slice::from_raw_parts_mut(pixels, audio::MAX_FRAMES * 4) };
    pal::CLOCK.store(now, Relaxed);
    if first != 0 {
        unsafe { mem::init() };
        name(buf);
        PENDING.store(LOAD, Relaxed);
        return files::READ;
    }
    let saved = files::saved(event);
    match PENDING.swap(0, Relaxed) {
        LOAD => {
            if event == service::OK | 1 && matches!(buf[files::KEY], 69 | 81) {
                NOTE.store(buf[files::KEY], Relaxed);
            }
            PENDING.store(PLAYING, Relaxed);
            return play(buf, NOTE.load(Relaxed), audio::MAX_FRAMES);
        }
        SAVE => {
            CHANGED.store(event == files::BUSY, Relaxed);
            PENDING.store(PLAYING, Relaxed);
            return play(buf, NOTE.load(Relaxed), 12_000);
        }
        PLAYING => {
            COLOR.store(
                match event {
                    service::OK => 0xff00ff00,
                    service::DENIED => 0xff0000ff,
                    service::UNAVAILABLE => 0xff00ffff,
                    audio::BUSY => 0xffff0000,
                    _ => return 0,
                },
                Relaxed,
            );
        }
        _ if event >> 48 == surface::BUTTON as u64 && event & 0xffffff == 1 => {
            let key = if NOTE.load(Relaxed) == 69 { 81 } else { 69 };
            NOTE.store(key, Relaxed);
            PENDING.store(SAVE, Relaxed);
            return save(buf);
        }
        _ if saved.is_some() && CHANGED.swap(false, Relaxed) => {
            PENDING.store(SAVE_AGAIN, Relaxed);
            return save(buf);
        }
        _ if saved.is_some_and(|result| result != service::OK) => COLOR.store(0xff0000ff, Relaxed),
        _ => {}
    }
    let color = COLOR.load(Relaxed).to_le_bytes();
    for pixel in buf[..256 * 128 * 4].as_chunks_mut::<4>().0 {
        *pixel = color;
    }
    frame_reply(256, 128)
}
