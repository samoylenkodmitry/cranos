//! Unified CranOS audio stream mixer poll.
//!
//! Producers (native apps and container guests via `vmmcall 0xC4A0_0011`) only enqueue 48 kHz
//! stereo S16LE samples. The desktop poll mixes once with master/per-source gain & mute and
//! fans out cleanly to local Intel HDA speakers and/or CranVR headset audio.
use super::{ASYNC_STOP_NS, HDA_STATE, HdaController, OutputError, PCM_BUF_BYTES};
use crate::sync::SpinMutex;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering, fence};
use cranos_runtime::{
    audio::{
        FRAME_BYTES, PACKET_BYTES, RATE,
        mixer::{ActiveSource, Cursor, Mixer, Source},
    },
    surface::Binding,
};

const SIZE: usize = PCM_BUF_BYTES / FRAME_BYTES;
const LAP_NS: u64 = SIZE as u64 * 1_000_000_000 / RATE as u64;
const VR_PACKET_FRAMES: usize = PACKET_BYTES / FRAME_BYTES; // 240 frames = 5 ms @ 48 kHz
const VR_PACKET_NS: u64 = 5_000_000;

pub(super) static RUNNING: AtomicBool = AtomicBool::new(false);

struct Playback {
    mixer: Mixer,
    cursor: Cursor,
    last_ns: u64,
    last_vr_ns: u64,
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
    last_vr_ns: 0,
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
        // Always open a mixer slot so container audio works on local speakers, CranVR headset,
        // or headless hosts where a headset connects mid-session.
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

pub(crate) fn underruns() -> u64 {
    PLAYBACK.lock().mixer.underruns
}

pub(crate) fn active_sources() -> Vec<ActiveSource> {
    PLAYBACK.lock().mixer.active_sources()
}

fn emit_headset_frames(frames: &[[i16; 2]], now_ns: u64) {
    let mut off = 0usize;
    while off < frames.len() {
        let take = (frames.len() - off).min(VR_PACKET_FRAMES);
        let mut pkt = [0u8; PACKET_BYTES];
        for (i, &[l, r]) in frames[off..off + take].iter().enumerate() {
            let lb = l.to_le_bytes();
            let rb = r.to_le_bytes();
            pkt[i * 4] = lb[0];
            pkt[i * 4 + 1] = lb[1];
            pkt[i * 4 + 2] = rb[0];
            pkt[i * 4 + 3] = rb[1];
        }
        crate::vr_runtime::push_mixed_audio_s16le(&pkt[..take * FRAME_BYTES], now_ns);
        off += take;
    }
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
    let cfg = crate::audio::config();
    let (to_speakers, to_headset) =
        cfg.output_sink.resolve(crate::vr_runtime::is_connected(), device().is_some());
    let now = crate::cpu::now_nanos();

    // If neither speakers nor headset should play (or muted), drain queued frames silently so
    // producers don't stall and park HDA DMA cleanly.
    if (!to_speakers && !to_headset) || cfg.muted || cfg.volume_pct == 0 {
        if running && let Some(c) = device() {
            let _ = c.stop_stream();
        }
        if pending > 0 && now.saturating_sub(state.last_vr_ns) >= VR_PACKET_NS {
            let drain = pending.min(VR_PACKET_FRAMES * 4);
            let mut rem = drain;
            let mut discard = [[0i16; 2]; VR_PACKET_FRAMES];
            while rem > 0 {
                let n = rem.min(VR_PACKET_FRAMES);
                let _ = state.mixer.render_scaled(&mut discard[..n], 0, true);
                rem -= n;
            }
            state.last_vr_ns = now;
            crate::audio::record_mix_telemetry(0, 0, 0);
        }
        return;
    }

    // Headset-only path (no local speakers active or no HDA hardware): pace mixed 5 ms frames
    // directly into CranVR without touching HDA DMA.
    if !to_speakers {
        if running && let Some(c) = device() {
            let _ = c.stop_stream();
        }
        if pending == 0 {
            return;
        }
        let elapsed = if state.last_vr_ns == 0 {
            VR_PACKET_NS
        } else {
            now.saturating_sub(state.last_vr_ns)
        };
        let packets_due = ((elapsed / VR_PACKET_NS) as usize).min(4);
        if packets_due == 0 {
            return;
        }
        let mut chunk = [[0i16; 2]; VR_PACKET_FRAMES];
        let mut peak = 0u16;
        let mut vr_frames = 0u64;
        for _ in 0..packets_due {
            let avail = state.mixer.pending();
            if avail == 0 {
                break;
            }
            let take = avail.min(VR_PACKET_FRAMES);
            let p = state.mixer.render_scaled(&mut chunk[..take], cfg.volume_pct, cfg.muted);
            peak = peak.max(p);
            emit_headset_frames(&chunk[..take], now);
            vr_frames += take as u64;
        }
        state.last_vr_ns = now;
        if vr_frames > 0 {
            crate::audio::record_mix_telemetry(peak, 0, vr_frames);
        }
        return;
    }

    let Some(c) = device() else { return };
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
    let mut peak = 0u16;
    let mut vr_frames = 0u64;
    for (start, count) in [(offset, first), (0, frames - first)] {
        if count != 0 {
            let out = unsafe { core::slice::from_raw_parts_mut(dst.add(start), count) };
            // Software mixer scales when mirroring to headset or adjusting master gain; HDA DAC
            // hardware amp also mirrors master volume for clean noise floor.
            let p = state.mixer.render_scaled(out, cfg.volume_pct, cfg.muted);
            peak = peak.max(p);
            if to_headset {
                emit_headset_frames(out, now);
                vr_frames += count as u64;
            }
        }
    }
    if frames > 0 {
        crate::audio::record_mix_telemetry(peak, frames as u64, vr_frames);
    }
    fence(Ordering::SeqCst);
    if !RUNNING.load(Ordering::Acquire) && frames > 0 && c.reset_and_start_stream(PCM_BUF_BYTES) {
        RUNNING.store(true, Ordering::Release);
    }
}
