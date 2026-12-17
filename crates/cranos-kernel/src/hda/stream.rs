//! Producers only enqueue samples. The desktop poll owns the descriptor and LPIB.
use super::{ASYNC_STOP_NS, HDA_STATE, HdaController, OutputError, PCM_BUF_BYTES};
use crate::sync::SpinMutex;
use core::sync::atomic::{AtomicBool, Ordering, fence};
use cranos_runtime::{
    audio::{
        FRAME_BYTES, PACKET_BYTES, RATE,
        mixer::{Cursor, Mixer, Source},
    },
    surface::Binding,
};

const SIZE: usize = PCM_BUF_BYTES / FRAME_BYTES;
const LAP_NS: u64 = SIZE as u64 * 1_000_000_000 / RATE as u64;
pub(super) static RUNNING: AtomicBool = AtomicBool::new(false);
struct Playback {
    mixer: Mixer,
    cursor: Cursor,
    last_ns: u64,
    idle_since: Option<u64>,
    flush: bool,
}

static PLAYBACK: SpinMutex<Playback> = SpinMutex::new(Playback {
    mixer: Mixer::new(),
    cursor: Cursor {
        position: 0,
        queued: 0,
    },
    last_ns: 0,
    idle_since: None,
    flush: false,
});

fn device() -> Option<&'static HdaController> {
    if !super::is_ready() {
        return None;
    }
    unsafe { (*(&raw const HDA_STATE)).as_ref() }.filter(|c| c.dma_verified)
}

pub struct Guest(Binding);
impl Guest {
    pub fn open(id: Binding) -> Option<Self> {
        device()?;
        PLAYBACK
            .lock()
            .mixer
            .open(Source::Guest(id))
            .then(|| Self(id))
    }
}

impl Drop for Guest {
    fn drop(&mut self) {
        close(Source::Guest(self.0));
    }
}

// Copy from an already translated guest page. Another vCPU can write the page
// during the copy. No Rust reference to guest RAM escapes the hypercall.
pub unsafe fn packet(id: Binding, host: u64, len: usize) -> Option<u64> {
    if len == 0 || len > PACKET_BYTES || len % FRAME_BYTES != 0 {
        return None;
    }
    let mut buf = [0u8; PACKET_BYTES];
    for (i, byte) in buf[..len].iter_mut().enumerate() {
        *byte = unsafe { (host as *const u8).add(i).read_volatile() };
    }
    PLAYBACK
        .lock()
        .mixer
        .write(Source::Guest(id), &buf[..len])
        .map(|n| n as u64)
}

pub(super) fn submit(id: u64, pcm: &[u8]) -> Result<(), OutputError> {
    device().ok_or(OutputError::Unavailable)?;
    if id == 0 || ASYNC_STOP_NS.load(Ordering::Acquire) != 0 {
        return Err(OutputError::Busy);
    }
    let mut state = PLAYBACK.lock();
    let owner = Source::Process(id);
    let written = if let Some(n) = state.mixer.write(owner, pcm) {
        Some(n)
    } else if state.mixer.open(owner) {
        state.mixer.write(owner, pcm)
    } else {
        return Err(OutputError::Busy);
    };
    match written {
        Some(0) => Err(OutputError::Busy),
        Some(_) => Ok(()),
        None => Err(OutputError::Invalid),
    }
}

pub(super) fn release(id: u64) {
    close(Source::Process(id));
}

fn close(owner: Source) {
    let mut state = PLAYBACK.lock();
    if state.mixer.close(owner) && state.mixer.is_empty() {
        state.flush = true;
    }
}

pub(super) fn underruns() -> u64 {
    PLAYBACK.lock().mixer.underruns
}

pub(super) fn poll() {
    let Some(mut state) = PLAYBACK.try_lock() else {
        return;
    };
    let running = RUNNING.load(Ordering::Acquire);
    let pending = state.mixer.pending();
    if !running && pending == 0 {
        return;
    }
    let Some(c) = device() else { return };
    let now = crate::cpu::now_nanos();
    let dst = c.pcm_phys as *mut [i16; 2];
    if running && now.saturating_sub(state.last_ns) < LAP_NS {
        let position = c.read_lpib() as usize / FRAME_BYTES;
        if position >= SIZE {
            c.stop_stream();
            return;
        }
        let old = state.cursor.position;
        let played = state.cursor.advance(position, SIZE);
        if state.cursor.queued == 0 {
            state.mixer.starved();
        }
        let first = played.min(SIZE - old);
        unsafe {
            dst.add(old).write_bytes(0, first);
            dst.write_bytes(0, played - first);
        }
    } else {
        if running {
            state.mixer.starved();
        }
        if !c.stop_stream() {
            return;
        }
        unsafe { dst.write_bytes(0, SIZE) };
        state.cursor = Cursor::default();
    }
    state.last_ns = now;
    if state.flush {
        // The last source closed. Erase even the frames already committed to
        // DMA, including the case where a new source opened between polls.
        unsafe { dst.write_bytes(0, SIZE) };
        state.cursor.queued = 0;
        state.flush = false;
    }
    // Keep the clock running briefly across gaps for clients with bursty
    // output. The cleared buffer plays silence. Park an idle controller.
    if pending == 0 && state.cursor.queued == 0 {
        let since = *state.idle_since.get_or_insert(now);
        if now.saturating_sub(since) >= 200_000_000 {
            c.stop_stream();
        }
        return;
    }
    state.idle_since = None;
    let (offset, frames) = state.cursor.refill(SIZE, pending);
    let first = frames.min(SIZE - offset);
    for (start, count) in [(offset, first), (0, frames - first)] {
        if count != 0 {
            let out = unsafe { core::slice::from_raw_parts_mut(dst.add(start), count) };
            state.mixer.render(out);
        }
    }
    fence(Ordering::SeqCst);
    if !RUNNING.load(Ordering::Acquire) && frames > 0 && c.reset_and_start_stream(PCM_BUF_BYTES) {
        RUNNING.store(true, Ordering::Release);
    }
}
