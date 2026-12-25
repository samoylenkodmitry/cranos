//! Unified CranOS audio stream mixer poll.
//!
//! Producers (native apps and container guests via `vmmcall 0xC4A0_0011`) only enqueue 48 kHz
//! stereo S16LE samples. One render feeds the local Intel HDA speakers and the CranVR headset.
//! The desktop core starts, stops and restores the device. Each guest packet also moves the
//! clock and refills the DMA buffer, because a long task can block the desktop core. An idle core
//! does the same for native programs while sound plays.
use super::{ASYNC_STOP_NS, DEVICE, OutputError, PCM_BUF_BYTES};
use crate::sync::SpinMutex;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering, fence};
use cranos_runtime::{
    audio::{
        FRAME_BYTES, PACKET_BYTES, RATE,
        gaps::{Causes, Gap, KEPT},
        mixer::{ActiveSource, CHUNK_FRAMES, Source},
        player::{Action, Frame, Player, Route},
        spare_core::{Counts, SpareCore},
    },
    surface::Binding,
};

const PACKET_NS: u64 = (PACKET_BYTES / FRAME_BYTES) as u64 * 1_000_000_000 / RATE as u64;
/// Reserved synthetic [`Source::Process`] ID for VR game PCM received over the VR bus.
pub(crate) const VR_GAME_SOURCE_ID: u64 = u64::MAX;
/// Reserved synthetic [`Source::Process`] ID for mixed system chimes when streams are active.
pub(crate) const CHIME_SOURCE_ID: u64 = u64::MAX - 1;

pub(super) static RUNNING: AtomicBool = AtomicBool::new(false);
// Lock order: the player, then the device or the audio settings. Never hold PLAYER across VR_RUNTIME.
static PLAYER: SpinMutex<Player> = SpinMutex::new(Player::new());
static SPARE: SpareCore = SpareCore::new();

pub struct Guest(Binding);
impl Guest {
    pub fn open(id: Binding) -> Option<Self> {
        // Always open a mixer slot so container audio works on local speakers, CranVR headset,
        // or headless hosts where a headset connects mid-session.
        PLAYER.lock().open(Source::Guest(id)).then(|| Self(id))
    }
}

impl Drop for Guest {
    fn drop(&mut self) {
        PLAYER.lock().close(Source::Guest(self.0));
    }
}

// Copy from an already translated guest page. Another vCPU can write the page
// during the copy. No Rust reference to guest RAM escapes the hypercall.
pub unsafe fn packet(id: Binding, host: u64, len: usize) -> Option<u64> {
    if len == 0 || len > PACKET_BYTES || len % FRAME_BYTES != 0 {
        return None;
    }
    if crate::live_window::is_hidden(id.surface) {
        return Some(len as u64);
    }
    let mut buf = [0u8; PACKET_BYTES];
    for (i, byte) in buf[..len].iter_mut().enumerate() {
        *byte = unsafe { (host as *const u8).add(i).read_volatile() };
    }
    let mut player = PLAYER.lock();
    // The step has the time of the packet. A packet that finds a gap is therefore late.
    let now = crate::cpu::now_nanos();
    let owner = Source::Guest(id);
    let written = player.mixer.write_or_drop(now, owner, &buf[..len])?;
    service(&mut player, crate::audio::route(), now, false);
    SPARE.packet(crate::cpu::now_nanos().saturating_sub(now));
    Some(written as u64)
}

pub(super) fn submit(id: u64, pcm: &[u8]) -> Result<(), OutputError> {
    if id == 0 || ASYNC_STOP_NS.load(Ordering::Acquire) != 0 {
        return Err(OutputError::Busy);
    }
    let mut player = PLAYER.lock();
    let now = crate::cpu::now_nanos();
    let owner = Source::Process(id);
    let written = if let Some(n) = player.mixer.write(now, owner, pcm) {
        Some(n)
    } else if player.open(owner) {
        player.mixer.write(now, owner, pcm)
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
    PLAYER.lock().close(Source::Process(id));
}

pub struct Status {
    pub sources: Vec<ActiveSource>,
    pub underruns: u64,
    pub causes: Causes,
    pub dropped_frames: u64,
    pub start_ahead: Option<i64>,
    pub peak: u16,
}

pub fn status() -> Status {
    let player = PLAYER.lock();
    Status {
        sources: player.mixer.active_sources(),
        underruns: player.mixer.underruns,
        causes: player.mixer.causes,
        dropped_frames: player.mixer.dropped_frames,
        start_ahead: player.start_ahead,
        peak: player.peak,
    }
}

/// The last gaps. The oldest one comes first.
pub fn gaps() -> Vec<Gap> {
    let mut gaps = Vec::with_capacity(KEPT);
    gaps.extend(PLAYER.lock().mixer.gaps.iter());
    gaps
}

pub fn spare_core() -> Counts {
    SPARE.counts()
}

/// Returns true while the idle core must look after the device. It ends with the stream and at once
/// with [`super::shutdown`].
pub fn needs_spare_core() -> bool {
    RUNNING.load(Ordering::SeqCst) && super::is_ready()
}

/// The idle core looks at the clock after a sleep, between two pieces of its share of a job and after
/// this share. It never waits for a lock.
pub fn spare_core_looks(woke_up: bool) {
    let refill = || {
        let mut player = PLAYER.try_lock()?;
        let now = crate::cpu::now_nanos();
        let route = crate::audio::try_route()?;
        service(&mut player, route, now, false).then(|| crate::cpu::now_nanos().saturating_sub(now))
    };
    let now = crate::cpu::now_nanos();
    if woke_up {
        SPARE.turn(now, refill);
    } else {
        SPARE.look(now, refill);
    }
}

pub(super) fn poll() {
    let batch = {
        let Some(mut player) = PLAYER.try_lock() else {
            return;
        };
        service(&mut player, crate::audio::route(), crate::cpu::now_nanos(), true);
        drain_headset_batch(&mut player)
    };
    flush_headset_batch(&batch, crate::cpu::now_nanos());
}

/// Advances only the headset branch of the mixer while a synchronous HDA clip holds the speaker DMA.
pub(super) fn poll_headset_only() {
    let route = crate::audio::route();
    if !route.headset {
        return;
    }
    let headset_route = Route {
        speakers: false,
        ..route
    };
    let batch = {
        let Some(mut player) = PLAYER.try_lock() else {
            return;
        };
        player.step(crate::cpu::now_nanos(), headset_route, None, &mut []);
        drain_headset_batch(&mut player)
    };
    flush_headset_batch(&batch, crate::cpu::now_nanos());
}

/// Routes VR game 48 kHz S16LE stereo PCM through the unified Audio Hub so Speakers, Headset,
/// and Both modes fan out and mix concurrently with container/native streams and gain settings.
pub(crate) fn submit_vr_audio(now_ns: u64, pcm: &[u8]) {
    if pcm.is_empty() || !pcm.len().is_multiple_of(FRAME_BYTES) {
        return;
    }
    let max_chunk = CHUNK_FRAMES * FRAME_BYTES;
    let route = crate::audio::route();
    let batch = {
        let mut player = PLAYER.lock();
        let owner = Source::Process(VR_GAME_SOURCE_ID);
        for chunk in pcm.chunks(max_chunk) {
            if player.mixer.write_or_drop(now_ns, owner, chunk).is_none() && player.open(owner) {
                let _ = player.mixer.write_or_drop(now_ns, owner, chunk);
            }
        }
        service(&mut player, route, now_ns, false);
        drain_headset_batch(&mut player)
    };
    flush_headset_batch(&batch, now_ns);
}

/// Releases the synthetic VR game audio source when the VR application detaches.
pub(crate) fn release_vr_audio() {
    PLAYER.lock().close(Source::Process(VR_GAME_SOURCE_ID));
}

/// Mixes a short system chime into the running stream instead of interrupting active DMA.
pub(super) fn submit_chime(pcm: &[u8]) -> bool {
    if pcm.is_empty() || !pcm.len().is_multiple_of(FRAME_BYTES) {
        return false;
    }
    let now_ns = crate::cpu::now_nanos();
    let max_chunk = CHUNK_FRAMES * FRAME_BYTES;
    let route = crate::audio::route();
    let batch = {
        let mut player = PLAYER.lock();
        let owner = Source::Process(CHIME_SOURCE_ID);
        player.mixer.close(owner);
        if !player.open(owner) {
            return false;
        }
        for chunk in pcm.chunks(max_chunk) {
            if player.mixer.write(now_ns, owner, chunk).is_none() {
                return false;
            }
        }
        service(&mut player, route, now_ns, false);
        drain_headset_batch(&mut player)
    };
    flush_headset_batch(&batch, now_ns);
    true
}

pub(crate) fn set_source_gain(owner: Source, gain_pct: u8, muted: bool) -> bool {
    PLAYER.lock().mixer.set_source_gain(owner, gain_pct, muted)
}

pub(crate) fn set_container_gain(surface: u64, gain_pct: u8, muted: bool) -> bool {
    let mut player = PLAYER.lock();
    let owners: Vec<Source> = player
        .mixer
        .active_sources()
        .into_iter()
        .filter_map(|s| match s.owner {
            Source::Guest(b) if b.surface == surface => Some(s.owner),
            _ => None,
        })
        .collect();
    if owners.is_empty() {
        return false;
    }
    for owner in owners {
        let _ = player.mixer.set_source_gain(owner, gain_pct, muted);
    }
    true
}

fn drain_headset_batch(player: &mut Player) -> Vec<(usize, [u8; PACKET_BYTES])> {
    let mut batch = Vec::new();
    let mut packet = [0u8; PACKET_BYTES];
    loop {
        let len = player.headset_packet(&mut packet);
        if len == 0 {
            break;
        }
        batch.push((len, packet));
    }
    batch
}

fn flush_headset_batch(batch: &[(usize, [u8; PACKET_BYTES])], now_ns: u64) {
    if batch.is_empty() {
        return;
    }
    let count = batch.len();
    let start_ns = now_ns.saturating_sub((count.saturating_sub(1) as u64) * PACKET_NS);
    for (idx, (len, packet)) in batch.iter().enumerate() {
        let ts = start_ns + (idx as u64) * PACKET_NS;
        crate::vr_runtime::push_mixed_audio_s16le(&packet[..*len], ts);
    }
}

/// Move the playback clock. Only the desktop core changes the state of the device.
/// Returns false when another core holds the device.
fn service(player: &mut Player, route: Route, now: u64, desktop: bool) -> bool {
    let Some(mut device) = DEVICE.try_lock() else {
        return false;
    };
    let Some(c) = device.as_mut().filter(|c| c.dma_verified) else {
        if desktop {
            player.step(now, route, None, &mut []);
        }
        return true;
    };
    let running = RUNNING.load(Ordering::Acquire);
    let position = if running { c.position() } else { None };
    // SAFETY: the device lock gives this core the only reference to the DMA buffer.
    let buffer = unsafe {
        core::slice::from_raw_parts_mut(c.pcm_phys as *mut Frame, PCM_BUF_BYTES / FRAME_BYTES)
    };
    if position.is_some() {
        SPARE.steps(now);
    }
    if !desktop {
        if position.is_some() && route.speakers {
            player.step(now, route, position, buffer);
            fence(Ordering::SeqCst);
        }
        return true;
    }
    if running && position.is_none() {
        c.lose("the stream stopped");
        return true;
    }
    let action = player.step(now, route, position, buffer);
    fence(Ordering::SeqCst);
    match action {
        Action::Keep if running => c.retry.playing(now),
        Action::Keep => {}
        Action::Start => {
            if c.reset_and_start_stream(PCM_BUF_BYTES) {
                SPARE.starts(crate::cpu::now_nanos());
                RUNNING.store(true, Ordering::SeqCst);
                crate::smp::wake_sound_core();
            } else {
                c.lose("the stream did not start");
            }
        }
        Action::Stop => {
            c.stop_stream();
        }
        Action::Lost => c.lose("the position stands still"),
    }
    true
}
