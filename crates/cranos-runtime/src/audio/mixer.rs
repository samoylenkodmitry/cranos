#![forbid(unsafe_code)]
//! Fixed-format output. A handle names one lifetime, never a reusable slot.
use super::{
    FRAME_BYTES, PACKET_BYTES, RATE,
    gaps::{Cause, Causes, GapSource, Gaps, Moment},
};
use crate::{guest_memory, surface::Binding};
use alloc::collections::VecDeque;
use alloc::vec::Vec;

// Maximum number of active sources captured in one `Gap` snapshot.
pub(super) const SLOTS: usize = guest_memory::SLOTS + 4;
/// Maximum concurrent audio sources mixed dynamically across growable guest slots.
pub const MAX_SLOTS: usize = guest_memory::MAX_DYNAMIC_SLOTS + 4;
pub const CAPACITY: usize = PACKET_BYTES * 32;
pub const CHUNK_FRAMES: usize = RATE / 20;
pub const LEAD: usize = RATE / 20;
/// A new or interrupted source waits for this many frames. The period of a
/// Linux guest is five ms, yet its timer delivers up to 16 ms at once.
pub const RESERVE: usize = RATE / 50;
// A shorter sound starts after this time.
const RESERVE_NS: u64 = 60_000_000;
/// Wait for a late source until the device has less than this many frames left.
pub const LOW: usize = RATE / 50;
pub const GUARD: usize = RATE / 200;
// A source that is silent for this many frames leaves the mix until its next sound. An idle program can
// then stop its packets, and this is no underrun. The device can stop too.
const QUIET: usize = RATE;
// The mixer adds the sources in blocks of this many frames.
const BLOCK: usize = 64;

// A volume as a factor for `scaled`. The product of two 16-bit numbers is fast without a division.
fn factor(pct: u8, muted: bool) -> i16 {
    if muted {
        0
    } else {
        (i32::from(pct.min(100)) * (1 << 14) / 100) as i16
    }
}

#[cfg(test)]
fn scaled(sample: i16, factor: i16) -> i32 {
    (i32::from(sample) * i32::from(factor)) >> 14
}

// The number of zero bytes before the first other byte.
#[inline]
fn silent(bytes: &[u8]) -> usize {
    let (chunks, _) = bytes.as_chunks::<64>();
    let mut zero_chunks = 0usize;
    for chunk in chunks {
        let (words, _) = chunk.as_chunks::<8>();
        let a = u64::from_ne_bytes(words[0]) | u64::from_ne_bytes(words[1]);
        let b = u64::from_ne_bytes(words[2]) | u64::from_ne_bytes(words[3]);
        let c = u64::from_ne_bytes(words[4]) | u64::from_ne_bytes(words[5]);
        let d = u64::from_ne_bytes(words[6]) | u64::from_ne_bytes(words[7]);
        if (a | b | c | d) != 0 {
            break;
        }
        zero_chunks += 1;
    }
    let offset = zero_chunks * 64;
    offset
        + bytes[offset..]
            .iter()
            .take_while(|&&byte| byte == 0)
            .count()
}

#[inline]
fn is_all_zero(bytes: &[u8]) -> bool {
    if let Some((first, _)) = bytes.split_first_chunk::<8>()
        && u64::from_ne_bytes(*first) != 0
    {
        return false;
    }
    silent(bytes) == bytes.len()
}

#[inline]
fn mix_pcm_block(
    bytes: &[u8],
    count: usize,
    gain_pct: u8,
    muted: bool,
    quiet: &mut usize,
    started: &mut bool,
    sums: &mut [[i32; 2]],
) {
    let all_silent = is_all_zero(bytes);
    *quiet = if all_silent { *quiet + count } else { 0 };
    *started &= *quiet < QUIET;
    if all_silent || muted || gain_pct == 0 {
        return;
    }
    let (pairs, _) = bytes.as_chunks::<2>();
    let dst = sums.as_flattened_mut();
    if gain_pct >= 100 {
        // Unmuted unity gain (16384 == 1 << 14) matches `(s * 16384) >> 14 == s` bit-for-bit.
        for (sum, &pair) in dst.iter_mut().zip(pairs) {
            *sum += i32::from(i16::from_le_bytes(pair));
        }
    } else {
        let gain = i32::from(factor(gain_pct, false));
        for (sum, &pair) in dst.iter_mut().zip(pairs) {
            *sum += (i32::from(i16::from_le_bytes(pair)) * gain) >> 14;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Guest(Binding),
    Process(u64),
}

struct Queue {
    owner: Source,
    samples: VecDeque<u8>,
    started: bool,
    // The silent frames in the mix since the last sound.
    quiet: usize,
    waits_since: Option<u64>,
    // The time of the last packet.
    packet_ns: Option<u64>,
    // The time of the packet that filled the empty queue.
    filled_ns: u64,
    // The time between that packet and the one before it.
    pause_ns: Option<u64>,
    gain_pct: u8,
    muted: bool,
    underruns: u64,
    causes: Causes,
    dropped: u64,
}

impl Queue {
    fn frames(&self) -> usize {
        self.samples.len() / FRAME_BYTES
    }

    // Adds the next samples to `sums`. A queue that ends before the last frame leaves the mix. A source
    // that is silent for long leaves it too.
    fn add_to(&mut self, sums: &mut [[i32; 2]]) {
        let count = self.frames().min(sums.len());
        self.started = count == sums.len();
        if count == 0 {
            self.started &= self.quiet < QUIET;
            return;
        }
        let need = count * FRAME_BYTES;
        let (front, back) = self.samples.as_slices();
        if front.len() >= need {
            mix_pcm_block(
                &front[..need],
                count,
                self.gain_pct,
                self.muted,
                &mut self.quiet,
                &mut self.started,
                sums,
            );
        } else {
            let mut wrap = [0u8; BLOCK * FRAME_BYTES];
            let first = front.len();
            wrap[..first].copy_from_slice(front);
            wrap[first..need].copy_from_slice(&back[..need - first]);
            mix_pcm_block(
                &wrap[..need],
                count,
                self.gain_pct,
                self.muted,
                &mut self.quiet,
                &mut self.started,
                sums,
            );
        }
        self.samples.drain(..need);
    }

    fn arrive(&mut self, now: u64) {
        if self.samples.is_empty() {
            self.pause_ns = self.packet_ns.map(|last| now.saturating_sub(last));
            self.filled_ns = now;
        }
        self.packet_ns = Some(now);
    }

    // The source had samples at this time. A packet that came later is late.
    fn was_ready(&self, time: u64) -> bool {
        !self.samples.is_empty() && self.filled_ns <= time
    }

    fn describe(&self, moment: &Moment, cause: Option<Cause>) -> GapSource {
        let new = |step: u64| !self.samples.is_empty() && self.filled_ns > moment.now - step;
        GapSource {
            owner: self.owner,
            cause,
            queued_frames: self.frames(),
            since_packet_ns: self.packet_ns.map(|last| moment.now.saturating_sub(last)),
            pause_ns: self
                .pause_ns
                .filter(|_| moment.since_step_ns.is_some_and(new)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveSource {
    pub owner: Source,
    pub gain_pct: u8,
    pub muted: bool,
    pub queued_frames: usize,
    pub underruns: u64,
    pub causes: Causes,
    pub dropped_frames: u64,
}

pub struct Mixer {
    streams: Vec<Option<Queue>>,
    // The player sets the clocks at each step. A gap keeps a copy of them.
    pub(super) moment: Moment,
    pub underruns: u64,
    /// The sum of the causes equals the underruns.
    pub causes: Causes,
    pub gaps: Gaps,
    pub dropped_frames: u64,
    /// Cumulative stereo frames mixed from active sources into output sinks.
    pub frames_mixed: u64,
}

impl Default for Mixer {
    fn default() -> Self {
        Self::new()
    }
}

impl Mixer {
    pub const fn new() -> Self {
        Self {
            streams: Vec::new(),
            moment: Moment::without_device(0),
            underruns: 0,
            causes: Causes::NONE,
            gaps: Gaps::new(),
            dropped_frames: 0,
            frames_mixed: 0,
        }
    }

    pub fn open(&mut self, owner: Source) -> bool {
        if self.streams.iter().flatten().any(|q| q.owner == owner) {
            return false;
        }
        let queue = Queue {
            owner,
            samples: VecDeque::with_capacity(CAPACITY),
            started: false,
            quiet: 0,
            waits_since: None,
            packet_ns: None,
            filled_ns: 0,
            pause_ns: None,
            gain_pct: 100,
            muted: false,
            underruns: 0,
            causes: Causes::NONE,
            dropped: 0,
        };
        if let Some(slot) = self.streams.iter_mut().find(|q| q.is_none()) {
            *slot = Some(queue);
            return true;
        }
        if self.streams.len() >= MAX_SLOTS {
            return false;
        }
        self.streams.push(Some(queue));
        true
    }

    pub fn set_source_gain(&mut self, owner: Source, gain_pct: u8, muted: bool) -> bool {
        if let Some(q) = self.streams.iter_mut().flatten().find(|q| q.owner == owner) {
            q.gain_pct = gain_pct.min(100);
            q.muted = muted;
            return true;
        }
        false
    }

    /// Returns the number of currently open stream slots without allocating.
    pub fn active_source_count(&self) -> usize {
        self.streams.iter().filter(|slot| slot.is_some()).count()
    }

    /// Resets admission state on all open sources so the next speaker start accumulates
    /// [`RESERVE`] frames before starting hardware DMA.
    pub fn reset_started(&mut self) {
        for q in self.streams.iter_mut().flatten() {
            q.started = false;
            q.waits_since = None;
        }
    }

    pub fn active_sources(&self) -> alloc::vec::Vec<ActiveSource> {
        let count = self.streams.iter().filter(|slot| slot.is_some()).count();
        let mut out = alloc::vec::Vec::with_capacity(count);
        for q in self.streams.iter().flatten() {
            out.push(ActiveSource {
                owner: q.owner,
                gain_pct: q.gain_pct,
                muted: q.muted,
                queued_frames: q.frames(),
                underruns: q.underruns,
                causes: q.causes,
                dropped_frames: q.dropped,
            });
        }
        out
    }

    pub fn close(&mut self, owner: Source) -> bool {
        for slot in &mut self.streams {
            if slot.as_ref().is_some_and(|q| q.owner == owner) {
                *slot = None;
                return true;
            }
        }
        false
    }

    /// None means invalid or revoked. A full queue rejects the whole chunk.
    pub fn write(&mut self, now: u64, owner: Source, pcm: &[u8]) -> Option<usize> {
        if pcm.is_empty()
            || !pcm.len().is_multiple_of(FRAME_BYTES)
            || pcm.len() > CHUNK_FRAMES * FRAME_BYTES
        {
            return None;
        }
        let q = self
            .streams
            .iter_mut()
            .flatten()
            .find(|q| q.owner == owner)?;
        q.arrive(now);
        if pcm.len() > CAPACITY - q.samples.len() {
            return Some(0);
        }
        q.samples.extend(pcm);
        Some(pcm.len())
    }

    /// A guest cannot wait for space, so it loses a chunk that the full queue rejects.
    pub fn write_or_drop(&mut self, now: u64, owner: Source, pcm: &[u8]) -> Option<usize> {
        let written = self.write(now, owner, pcm)?;
        if written == 0
            && let Some(q) = self.streams.iter_mut().flatten().find(|q| q.owner == owner)
        {
            let frames = (pcm.len() / FRAME_BYTES) as u64;
            q.dropped += frames;
            self.dropped_frames += frames;
        }
        Some(written)
    }

    /// Let each waiting source with enough frames into the mix.
    ///
    /// The silence before the first sound does not count. A Linux guest sends
    /// some of it and then pauses until its program supplies samples.
    pub fn admit(&mut self, now: u64, reserve: usize) {
        for q in self.streams.iter_mut().flatten().filter(|q| !q.started) {
            let (front, back) = q.samples.as_slices();
            let mut zeros = silent(front);
            if zeros == front.len() {
                zeros += silent(back);
            }
            q.samples.drain(..zeros / FRAME_BYTES * FRAME_BYTES);
            if q.samples.is_empty() {
                q.waits_since = None;
                continue;
            }
            let since = *q.waits_since.get_or_insert(now);
            q.started = q.frames() >= reserve || now.saturating_sub(since) >= RESERVE_NS;
            if q.started {
                q.waits_since = None;
            }
        }
    }

    fn playing(&self) -> impl Iterator<Item = usize> {
        self.streams
            .iter()
            .flatten()
            .filter(|q| q.started)
            .map(Queue::frames)
    }

    /// The frames of the fullest playing source.
    pub fn pending(&self) -> usize {
        self.playing().max().unwrap_or(0)
    }

    /// The frames that every playing source can supply now.
    pub fn ready(&self) -> usize {
        self.playing().min().unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.streams.iter().all(Option::is_none)
    }

    /// Count one gap per active producer, not one per silent frame or poll.
    ///
    /// The device ran empty at the time `empty_ns`. The packet that wakes the
    /// player is already in its queue, so only its time shows a late source.
    pub fn starved(&mut self, empty_ns: u64) {
        let ready = |q: &Queue| q.started && q.was_ready(empty_ns);
        let others = self.streams.iter().flatten().any(ready);
        self.interrupt(|q| {
            Some(if ready(q) {
                Cause::DeviceEmpty
            } else if others {
                Cause::LateInMix
            } else {
                Cause::LateAlone
            })
        });
        for q in self.streams.iter_mut().flatten() {
            q.started = false;
        }
    }

    // Count an underrun of each playing source with a cause. Keep the state of up to `SLOTS` sources.
    fn interrupt(&mut self, cause: impl Fn(&Queue) -> Option<Cause>) {
        let mut sources = [None; SLOTS];
        let mut recorded = 0usize;
        let mut gap = false;
        for q in self.streams.iter_mut().flatten() {
            let cause = if q.started { cause(q) } else { None };
            if let Some(cause) = cause {
                gap = true;
                self.underruns += 1;
                self.causes.add(cause);
                q.underruns += 1;
                q.causes.add(cause);
            }
            if recorded < sources.len() {
                sources[recorded] = Some(q.describe(&self.moment, cause));
                recorded += 1;
            }
        }
        if gap {
            self.gaps.push(self.moment, sources);
        }
    }

    /// Drop frames that no output plays. This is not an underrun.
    pub fn discard(&mut self, frames: usize) {
        for q in self.streams.iter_mut().flatten().filter(|q| q.started) {
            q.samples
                .drain(..(frames * FRAME_BYTES).min(q.samples.len()));
            q.started = !q.samples.is_empty();
        }
    }

    /// Each output sample saturates once, after addition in a wider accumulator.
    pub fn render(&mut self, frames: &mut [[i16; 2]]) {
        let _ = self.render_scaled(frames, 100, false);
    }

    /// Mixes active streams with per-source and master volume/mute scaling, returning the peak
    /// absolute output sample (`0..=32767`) for UI level telemetry.
    pub fn render_scaled(
        &mut self,
        frames: &mut [[i16; 2]],
        master_vol_pct: u8,
        master_muted: bool,
    ) -> u16 {
        let vol = if master_muted {
            0
        } else {
            master_vol_pct.min(100)
        };
        self.render_routes(Some((frames, vol)), None)
    }

    /// Mixes active streams once and fans scaled stereo output out to any active sink buffer
    /// (`speakers` and/or `headset`), returning the peak sample amplitude across rendered sinks.
    pub fn render_routes(
        &mut self,
        mut speakers: Option<(&mut [[i16; 2]], u8)>,
        mut headset: Option<(&mut [[i16; 2]], u8)>,
    ) -> u16 {
        let spk_len = speakers.as_ref().map_or(0, |(b, _)| b.len());
        let vr_len = headset.as_ref().map_or(0, |(b, _)| b.len());
        let n_frames = spk_len.max(vr_len);
        if n_frames == 0 {
            return 0;
        }
        let late = |q: &Queue| q.started && q.frames() < n_frames;
        if self.streams.iter().flatten().any(late) {
            self.interrupt(|q| late(q).then_some(Cause::LateInMix));
        }
        let any_started = self.streams.iter().flatten().any(|q| q.started);
        if any_started {
            self.frames_mixed = self.frames_mixed.saturating_add(n_frames as u64);
        }

        let mut peak = 0u16;
        let mut offset = 0usize;
        while offset < n_frames {
            let chunk = (n_frames - offset).min(BLOCK);
            let mut sums = [[0i32; 2]; BLOCK];
            let sums = &mut sums[..chunk];
            for q in self.streams.iter_mut().flatten().filter(|q| q.started) {
                q.add_to(sums);
            }
            if let Some((buf, vol)) = speakers.as_mut()
                && offset < buf.len()
            {
                let end = (offset + chunk).min(buf.len());
                scale_mix_into(
                    &mut buf[offset..end],
                    &sums[..end - offset],
                    *vol,
                    &mut peak,
                );
            }
            if let Some((buf, vol)) = headset.as_mut()
                && offset < buf.len()
            {
                let end = (offset + chunk).min(buf.len());
                scale_mix_into(
                    &mut buf[offset..end],
                    &sums[..end - offset],
                    *vol,
                    &mut peak,
                );
            }
            offset += chunk;
        }
        peak
    }
}

fn scale_mix_into(dst: &mut [[i16; 2]], sums: &[[i32; 2]], vol_pct: u8, peak: &mut u16) {
    let vol = vol_pct.min(100);
    if vol == 0 {
        dst.fill([0, 0]);
        return;
    }
    let mut local_peak = *peak;
    if vol == 100 {
        for (out, &x) in dst.as_flattened_mut().iter_mut().zip(sums.as_flattened()) {
            let clamped = x.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            local_peak = local_peak.max(clamped.unsigned_abs());
            *out = clamped;
        }
    } else {
        // Exact division-free truncation-toward-zero / 100 for every i32 product p = x * master
        // using M = ceil(2^37 / 100) = 1_374_389_535 (`((p * M) >> 32) >> 5 - (p >> 31)`).
        let master = i32::from(vol);
        for (out, &x) in dst.as_flattened_mut().iter_mut().zip(sums.as_flattened()) {
            let p = x * master;
            let hi = ((i64::from(p) * 1_374_389_535) >> 32) as i32;
            let scaled = (hi >> 5) - (p >> 31);
            let clamped = scaled.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            local_peak = local_peak.max(clamped.unsigned_abs());
            *out = clamped;
        }
    }
    *peak = local_peak;
}

/// Positions in stereo frames. The controller consumes a cyclic buffer. Clear
/// played samples before reusing the region. A late poll must skip the FIFO.
#[derive(Default)]
pub struct Cursor {
    pub position: usize,
    pub queued: usize,
}

impl Cursor {
    pub fn advance(&mut self, position: usize, size: usize) -> usize {
        let played = (position + size - self.position) % size;
        self.position = position;
        self.queued = self.queued.saturating_sub(played);
        played
    }

    /// Return the offset and the count of the next frames to render.
    ///
    /// The fullest source has `pending` frames. Every source has `ready` frames.
    pub fn refill(&mut self, size: usize, pending: usize, ready: usize) -> (usize, usize) {
        // A Linux writer supplies only five ms at a time. Leave room for
        // dispatch jitter before the first period, then follow the link clock.
        let (start, frames) = if self.queued == 0 {
            let frames = ready.min(LEAD - GUARD);
            (LEAD - frames, frames)
        } else {
            // One source can be full while another one waits for its next period. Its
            // silence would enter the buffer early. Use the frames ahead of the link first.
            let start = self.queued.max(GUARD);
            let wanted = ready.max(LOW.saturating_sub(self.queued));
            (start, pending.min(LEAD.saturating_sub(start)).min(wanted))
        };
        if frames != 0 {
            self.queued = start + frames;
        }
        ((self.position + start) % size, frames)
    }
}

#[cfg(test)]
#[path = "tests/mixer.rs"]
mod tests;
