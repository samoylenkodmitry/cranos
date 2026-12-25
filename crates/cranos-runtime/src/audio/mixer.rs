//! Fixed-format output. A handle names one lifetime, never a reusable slot.
use super::{
    FRAME_BYTES, PACKET_BYTES, RATE,
    gaps::{Cause, Causes, GapSource, Gaps, Moment},
};
use crate::{guest_memory, surface::Binding};
use alloc::collections::VecDeque;

pub(super) const SLOTS: usize = guest_memory::SLOTS + 4;
pub const CAPACITY: usize = PACKET_BYTES * 32;
pub const CHUNK_FRAMES: usize = RATE / 20;
pub const LEAD: usize = RATE / 20;
/// A new or interrupted source waits for this many frames. The period of a
/// Linux guest is five ms, yet its timer delivers up to 16 ms at once.
pub const RESERVE: usize = RATE / 50;
/// A shorter sound starts after this time.
const RESERVE_NS: u64 = 60_000_000;
/// Wait for a late source until the device has less than this many frames left.
pub const LOW: usize = RATE / 50;
pub const GUARD: usize = RATE / 200;
/// A source that is silent for this many frames leaves the mix until its next sound. An idle program can
/// then stop its packets, and this is no underrun. The device can stop too.
const QUIET: usize = RATE;
/// The mixer adds the sources in blocks of this many frames.
const BLOCK: usize = 64;

/// A volume as a factor for `scaled`. The product of two 16-bit numbers is fast without a division.
fn factor(pct: u8, muted: bool) -> i16 {
    if muted { 0 } else { (i32::from(pct.min(100)) * (1 << 14) / 100) as i16 }
}

fn scaled(sample: i16, factor: i16) -> i32 {
    (i32::from(sample) * i32::from(factor)) >> 14
}

/// The number of zero bytes before the first other byte.
fn silent(bytes: &[u8]) -> usize {
    let quiet = |block: &&[u8]| block.iter().fold(0, |all, byte| all | byte) == 0;
    let blocks = bytes.chunks_exact(BLOCK).take_while(quiet).count() * BLOCK;
    blocks + bytes[blocks..].iter().take_while(|byte| **byte == 0).count()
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
    /// The silent frames in the mix since the last sound.
    quiet: usize,
    waits_since: Option<u64>,
    /// The time of the last packet.
    packet_ns: Option<u64>,
    /// The time of the packet that filled the empty queue.
    filled_ns: u64,
    /// The time between that packet and the one before it.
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

    /// Adds the next samples to `sums`. A queue that ends before the last frame leaves the mix. A source
    /// that is silent for long leaves it too.
    fn add_to(&mut self, sums: &mut [[i32; 2]]) {
        let mut bytes = [0; BLOCK * FRAME_BYTES];
        let count = self.frames().min(sums.len());
        self.started = count == sums.len();
        let bytes = &mut bytes[..count * FRAME_BYTES];
        let (front, back) = self.samples.as_slices();
        let first = front.len().min(bytes.len());
        bytes[..first].copy_from_slice(&front[..first]);
        let rest = bytes.len() - first;
        bytes[first..].copy_from_slice(&back[..rest]);
        self.samples.drain(..bytes.len());
        self.quiet = if silent(bytes) == bytes.len() { self.quiet + count } else { 0 };
        self.started &= self.quiet < QUIET;
        let gain = factor(self.gain_pct, self.muted);
        // One loop over both channels. The compiler adds several samples at once.
        for (sum, sample) in sums.as_flattened_mut().iter_mut().zip(bytes.chunks_exact(2)) {
            *sum += scaled(i16::from_le_bytes([sample[0], sample[1]]), gain);
        }
    }

    fn arrive(&mut self, now: u64) {
        if self.samples.is_empty() {
            self.pause_ns = self.packet_ns.map(|last| now.saturating_sub(last));
            self.filled_ns = now;
        }
        self.packet_ns = Some(now);
    }

    /// The source had samples at this time. A packet that came later is late.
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
    streams: [Option<Queue>; SLOTS],
    /// The player sets the clocks at each step. A gap keeps a copy of them.
    pub(super) moment: Moment,
    pub underruns: u64,
    /// The sum of the causes equals the underruns.
    pub causes: Causes,
    pub gaps: Gaps,
    pub dropped_frames: u64,
}

impl Mixer {
    pub const fn new() -> Self {
        Self {
            streams: [const { None }; SLOTS],
            moment: Moment::without_device(0),
            underruns: 0,
            causes: Causes::NONE,
            gaps: Gaps::new(),
            dropped_frames: 0,
        }
    }

    pub fn open(&mut self, owner: Source) -> bool {
        if self.streams.iter().flatten().any(|q| q.owner == owner) {
            return false;
        }
        let Some(slot) = self.streams.iter_mut().find(|q| q.is_none()) else {
            return false;
        };
        *slot = Some(Queue {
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
        });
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

    pub fn active_sources(&self) -> alloc::vec::Vec<ActiveSource> {
        self.streams
            .iter()
            .flatten()
            .map(|q| ActiveSource {
                owner: q.owner,
                gain_pct: q.gain_pct,
                muted: q.muted,
                queued_frames: q.frames(),
                underruns: q.underruns,
                causes: q.causes,
                dropped_frames: q.dropped,
            })
            .collect()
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
        if pcm.is_empty() || pcm.len() % FRAME_BYTES != 0 || pcm.len() > CHUNK_FRAMES * FRAME_BYTES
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
        self.streams.iter().flatten().filter(|q| q.started).map(Queue::frames)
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

    /// Count an underrun of each playing source with a cause. Keep the state of all sources.
    fn interrupt(&mut self, cause: impl Fn(&Queue) -> Option<Cause>) {
        let mut sources = [None; SLOTS];
        let mut gap = false;
        for (source, q) in sources.iter_mut().zip(self.streams.iter_mut().flatten()) {
            let cause = if q.started { cause(q) } else { None };
            if let Some(cause) = cause {
                gap = true;
                self.underruns += 1;
                self.causes.add(cause);
                q.underruns += 1;
                q.causes.add(cause);
            }
            *source = Some(q.describe(&self.moment, cause));
        }
        if gap {
            self.gaps.push(self.moment, sources);
        }
    }

    /// Drop frames that no output plays. This is not an underrun.
    pub fn discard(&mut self, frames: usize) {
        for q in self.streams.iter_mut().flatten().filter(|q| q.started) {
            q.samples.drain(..(frames * FRAME_BYTES).min(q.samples.len()));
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
        let vol = if master_muted { 0 } else { master_vol_pct.min(100) };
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
                scale_mix_into(&mut buf[offset..end], &sums[..end - offset], *vol, &mut peak);
            }
            if let Some((buf, vol)) = headset.as_mut()
                && offset < buf.len()
            {
                let end = (offset + chunk).min(buf.len());
                scale_mix_into(&mut buf[offset..end], &sums[..end - offset], *vol, &mut peak);
            }
            offset += chunk;
        }
        peak
    }
}

fn scale_mix_into(dst: &mut [[i16; 2]], sums: &[[i32; 2]], vol_pct: u8, peak: &mut u16) {
    let master = i32::from(vol_pct.min(100));
    for (frame, sum) in dst.iter_mut().zip(sums) {
        *frame = sum.map(|x| {
            // The sum of all sources can need more than 16 bits before this volume.
            let x = if master == 100 { x } else { x * master / 100 };
            let clamped = x.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            *peak = (*peak).max(clamped.unsigned_abs());
            clamped
        });
    }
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
mod tests {
    use super::*;
    use alloc::vec;

    fn guest(surface: u64) -> Source {
        Source::Guest(Binding {
            instance: 1,
            surface,
        })
    }

    fn stereo(l: i16, r: i16) -> [u8; 4] {
        let [a, b] = l.to_le_bytes();
        let [c, d] = r.to_le_bytes();
        [a, b, c, d]
    }

    #[test]
    fn mixed_streams_clip_once_and_cancel_independently() {
        let mut m = Mixer::new();
        let native = Source::Process(1);
        for source in [native, guest(1), guest(2)] {
            assert!(m.open(source));
            assert!(!m.open(source));
        }
        let pcm = stereo(30_000, -30_000);
        assert_eq!(m.write(0, native, &pcm.repeat(3)), Some(12));
        assert_eq!(m.write(0, guest(1), &pcm.repeat(2)), Some(8));
        assert_eq!(m.write(0, guest(2), &stereo(-31_000, 31_000)), Some(4));
        let mut frames = [[0; 2]; 2];
        m.admit(0, 0);
        m.render(&mut frames);
        assert_eq!(frames, [[29_000, -29_000], [i16::MAX, i16::MIN]]);
        assert_eq!(m.underruns, 1);
        m.close(guest(1));
        m.close(guest(2));
        assert!(m.open(guest(3)));
        assert_eq!(m.write(0, guest(1), &pcm), None);
        m.close(guest(1));
        assert_eq!(m.write(0, guest(3), &stereo(1, -2)), Some(4));
        m.admit(0, 0);
        m.render(&mut frames);
        assert_eq!(frames, [[30_001, -30_002], [0, 0]]);
        assert_eq!(m.underruns, 3);
        m.render(&mut frames);
        assert_eq!(m.underruns, 3);
    }

    #[test]
    fn queue_is_bounded_and_drops_backlog_on_close() {
        let mut m = Mixer::new();
        for i in 0..SLOTS as u64 {
            assert!(m.open(guest(i)));
        }
        assert!(!m.open(guest(100)));
        for n in [0, 1, 5, CHUNK_FRAMES * FRAME_BYTES + 4] {
            assert_eq!(m.write(0, guest(0), &vec![1; n]), None);
        }
        let bytes = [1; PACKET_BYTES];
        for _ in 0..CAPACITY / PACKET_BYTES {
            assert_eq!(m.write(0, guest(0), &bytes), Some(bytes.len()));
        }
        m.admit(0, 0);
        m.render(&mut [[0; 2]; 1]);
        assert_eq!(m.write(0, guest(0), &bytes), Some(0));
        assert_eq!(m.dropped_frames, 0);
        assert_eq!(m.write_or_drop(0, guest(0), &bytes), Some(0));
        assert_eq!(m.dropped_frames, (PACKET_BYTES / FRAME_BYTES) as u64);
        assert_eq!(m.active_sources()[0].dropped_frames, m.dropped_frames);
        assert_eq!(m.pending(), CAPACITY / FRAME_BYTES - 1);
        m.close(guest(0));
        assert!(m.open(guest(100)));
        assert_eq!(m.pending(), 0);
        assert_eq!(m.write(0, guest(100), &bytes), Some(PACKET_BYTES));
        m.admit(0, 0);
        m.render(&mut [[0; 2]; PACKET_BYTES / FRAME_BYTES]);
        m.starved(0);
        m.starved(0);
        assert_eq!(m.underruns, 1);
    }

    #[test]
    fn first_guest_period_has_room_for_dispatch_jitter() {
        let size = super::super::PLAYBACK_BYTES / FRAME_BYTES;
        let mut cursor = Cursor::default();
        let period = PACKET_BYTES / FRAME_BYTES;
        assert_eq!(cursor.refill(size, period, period), (LEAD - period, period));
        cursor.advance(period * 2, size);
        assert_eq!(cursor.refill(size, period, period), (LEAD, period));
    }

    #[test]
    fn a_source_joins_with_a_reserve_or_after_a_delay() {
        let mut m = Mixer::new();
        assert!(m.open(guest(0)) && m.open(guest(1)));
        let period = [1; PACKET_BYTES];
        m.write(0, guest(0), &[0; PACKET_BYTES]);
        for _ in 0..RESERVE * FRAME_BYTES / PACKET_BYTES - 1 {
            m.write(0, guest(0), &period);
        }
        m.admit(1, RESERVE);
        assert_eq!((m.pending(), m.ready()), (0, 0));
        m.write(0, guest(0), &period);
        m.write(0, guest(1), &period);
        m.admit(2, RESERVE);
        assert_eq!((m.pending(), m.ready()), (RESERVE, RESERVE));
        m.admit(2 + RESERVE_NS, RESERVE);
        assert_eq!(m.ready(), PACKET_BYTES / FRAME_BYTES);
        m.render(&mut [[0; 2]; RESERVE]);
        // The interrupted source waits again.
        m.write(0, guest(1), &period);
        m.admit(3 + RESERVE_NS, RESERVE);
        assert_eq!(m.underruns, 1);
        assert_eq!((m.pending(), m.active_sources()[1].underruns), (0, 1));
    }

    #[test]
    fn blocks_keep_each_frame_across_the_end_of_a_queue_and_of_its_memory() {
        let frame = |i: usize| [(i * 37 % 20_011) as i16 - 9_000, 5_000 - (i * 53 % 9_001) as i16];
        let pcm = |frames: core::ops::Range<usize>| -> alloc::vec::Vec<u8> {
            frames.map(|i| frame(i)).flat_map(|[l, r]| stereo(l, r)).collect()
        };
        let mut m = Mixer::new();
        for id in [1, 2] {
            assert!(m.open(Source::Process(id)));
        }
        m.set_source_gain(Source::Process(2), 30, false);
        let mut at = 1;
        for round in 0..40 {
            // The second source ends inside a block.
            let (long, short) = (BLOCK * 7 + 5, BLOCK * 3 + round);
            m.write(0, Source::Process(1), &pcm(at..at + long));
            m.write(0, Source::Process(2), &pcm(at..at + short));
            m.admit(0, 0);
            let mut out = vec![[0; 2]; long];
            m.render_scaled(&mut out, 80, false);
            for (i, out) in out.iter().enumerate() {
                let wanted = frame(at + i).map(|x| {
                    let second = if i < short { i32::from(x) * 30 / 100 } else { 0 };
                    ((i32::from(x) + second) * 80 / 100) as i16
                });
                // The factor of a volume has 14 bits, so the last bit can differ.
                let near = out.iter().zip(wanted).all(|(a, b)| a.abs_diff(b) <= 1);
                assert!(near, "frame {i} of round {round}: {out:?}, not {wanted:?}");
            }
            assert_eq!(m.causes.late_in_mix, round as u64 + 1);
            at += long;
        }
        assert!(at * FRAME_BYTES > CAPACITY);
    }

    #[test]
    fn a_volume_keeps_the_sample_or_its_part() {
        for sample in [i16::MIN, -12_345, -1, 0, 1, 777, i16::MAX] {
            assert_eq!(scaled(sample, factor(100, false)), i32::from(sample));
            assert_eq!(scaled(sample, factor(0, false)), 0);
            assert_eq!(scaled(sample, factor(100, true)), 0);
            for pct in 1..100 {
                let wanted = f64::from(sample) * f64::from(pct) / 100.0;
                assert!((f64::from(scaled(sample, factor(pct, false))) - wanted).abs() < 3.0);
            }
        }
    }

    #[test]
    fn silence_ends_at_the_first_sound_in_any_block() {
        for (length, at) in [(0, 0), (5, 5), (64, 64), (200, 200), (200, 0), (200, 63), (200, 64), (200, 199)] {
            let mut bytes = vec![0; length];
            if at < length {
                bytes[at] = 1;
            }
            assert_eq!(silent(&bytes), at, "{at} of {length}");
        }
    }

    #[test]
    fn a_full_source_waits_for_a_late_one_until_the_low_mark() {
        let size = super::super::PLAYBACK_BYTES / FRAME_BYTES;
        let mut cursor = Cursor {
            position: 0,
            queued: LEAD - 480,
        };
        assert_eq!(cursor.refill(size, 7000, 0).1, 0);
        assert_eq!(cursor.refill(size, 7000, 240), (LEAD - 480, 240));
        cursor.queued = LOW - 100;
        assert_eq!(cursor.refill(size, 7000, 0), (LOW - 100, 100));
        cursor.queued = LOW - 100;
        assert_eq!(cursor.refill(size, 7000, 7000), (LOW - 100, LEAD - LOW + 100));
    }

    #[test]
    fn dma_cursor_skips_consumed_frames_across_wrap_and_late_poll() {
        let size = super::super::PLAYBACK_BYTES / FRAME_BYTES;
        let mut c = Cursor {
            position: size - 100,
            queued: 400,
        };
        assert_eq!(c.advance(100, size), 200);
        assert_eq!(c.refill(size, 20, 20), (100 + GUARD, 20));
        assert_eq!(c.advance(4200, size), 4100);
        assert_eq!(c.queued, 0);
        assert_eq!(c.refill(size, size, size), (4200 + GUARD, LEAD - GUARD));
        assert_eq!(c.refill(size, 1000, 1000).1, 0);
    }
}
