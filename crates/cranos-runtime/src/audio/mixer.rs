//! Fixed-format output. A handle names one lifetime, never a reusable slot.
use super::{FRAME_BYTES, PACKET_BYTES, RATE};
use crate::{guest_memory, surface::Binding};
use alloc::collections::VecDeque;

const SLOTS: usize = guest_memory::SLOTS + 4;
const CAPACITY: usize = PACKET_BYTES * 32;
pub const CHUNK_FRAMES: usize = RATE / 20;
pub const LEAD: usize = RATE / 20;
const GUARD: usize = RATE / 200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Guest(Binding),
    Process(u64),
}

struct Queue {
    owner: Source,
    samples: VecDeque<u8>,
    started: bool,
    gain_pct: u8,
    muted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveSource {
    pub owner: Source,
    pub gain_pct: u8,
    pub muted: bool,
    pub queued_frames: usize,
}

pub struct Mixer {
    streams: [Option<Queue>; SLOTS],
    pub underruns: u64,
}

impl Mixer {
    pub const fn new() -> Self {
        Self {
            streams: [const { None }; SLOTS],
            underruns: 0,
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
            gain_pct: 100,
            muted: false,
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
                queued_frames: q.samples.len() / FRAME_BYTES,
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
    pub fn write(&mut self, owner: Source, pcm: &[u8]) -> Option<usize> {
        if pcm.is_empty() || pcm.len() % FRAME_BYTES != 0 || pcm.len() > CHUNK_FRAMES * FRAME_BYTES
        {
            return None;
        }
        let q = self
            .streams
            .iter_mut()
            .flatten()
            .find(|q| q.owner == owner)?;
        if pcm.len() > CAPACITY - q.samples.len() {
            return Some(0);
        }
        q.samples.extend(pcm);
        Some(pcm.len())
    }

    pub fn pending(&self) -> usize {
        self.streams
            .iter()
            .flatten()
            .map(|q| q.samples.len() / FRAME_BYTES)
            .max()
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.streams.iter().all(Option::is_none)
    }

    /// Count one gap per active producer, not one per silent frame or poll.
    pub fn starved(&mut self) {
        for q in self.streams.iter_mut().flatten() {
            if q.started {
                q.started = false;
                self.underruns += 1;
            }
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
        let master = if master_muted {
            0i32
        } else {
            master_vol_pct.min(100) as i32
        };
        let mut peak = 0u16;
        for frame in frames {
            let mut sum = [0i32; 2];
            for q in self.streams.iter_mut().flatten() {
                if q.samples.is_empty() {
                    if q.started {
                        self.underruns += 1;
                        q.started = false;
                    }
                    continue;
                }
                q.started = true;
                let src_gain = if q.muted { 0i32 } else { q.gain_pct as i32 };
                for channel in &mut sum {
                    let s = i16::from_le_bytes([
                        q.samples.pop_front().unwrap(),
                        q.samples.pop_front().unwrap(),
                    ]) as i32;
                    *channel += if src_gain == 100 { s } else { (s * src_gain) / 100 };
                }
            }
            let out = sum.map(|x| {
                let scaled = if master == 100 {
                    x
                } else if master == 0 {
                    0
                } else {
                    (x * master) / 100
                };
                let clamped = scaled.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                peak = peak.max(clamped.unsigned_abs());
                clamped
            });
            *frame = out;
        }
        peak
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

    pub fn refill(&mut self, size: usize, pending: usize) -> (usize, usize) {
        // A Linux writer supplies only five ms at a time. Leave room for
        // dispatch jitter before the first period, then follow the link clock.
        let start = if self.queued == 0 {
            LEAD.saturating_sub(pending).max(GUARD)
        } else {
            self.queued.max(GUARD)
        };
        let frames = pending.min(LEAD.saturating_sub(start));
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
        assert_eq!(m.write(native, &pcm.repeat(3)), Some(12));
        assert_eq!(m.write(guest(1), &pcm.repeat(2)), Some(8));
        assert_eq!(m.write(guest(2), &stereo(-31_000, 31_000)), Some(4));
        let mut frames = [[0; 2]; 2];
        m.render(&mut frames);
        assert_eq!(frames, [[29_000, -29_000], [i16::MAX, i16::MIN]]);
        assert_eq!(m.underruns, 1);
        m.close(guest(1));
        m.close(guest(2));
        assert!(m.open(guest(3)));
        assert_eq!(m.write(guest(1), &pcm), None);
        m.close(guest(1));
        assert_eq!(m.write(guest(3), &stereo(1, -2)), Some(4));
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
            assert_eq!(m.write(guest(0), &vec![1; n]), None);
        }
        let bytes = [1; PACKET_BYTES];
        for _ in 0..CAPACITY / PACKET_BYTES {
            assert_eq!(m.write(guest(0), &bytes), Some(bytes.len()));
        }
        m.render(&mut [[0; 2]; 1]);
        assert_eq!(m.write(guest(0), &bytes), Some(0));
        assert_eq!(m.pending(), CAPACITY / FRAME_BYTES - 1);
        m.close(guest(0));
        assert!(m.open(guest(100)));
        assert_eq!(m.pending(), 0);
        assert_eq!(m.write(guest(100), &bytes), Some(PACKET_BYTES));
        m.render(&mut [[0; 2]; PACKET_BYTES / FRAME_BYTES]);
        m.starved();
        m.starved();
        assert_eq!(m.underruns, 1);
    }

    #[test]
    fn first_guest_period_has_room_for_dispatch_jitter() {
        let size = super::super::PLAYBACK_BYTES / FRAME_BYTES;
        let mut cursor = Cursor::default();
        let period = PACKET_BYTES / FRAME_BYTES;
        assert_eq!(cursor.refill(size, period), (LEAD - period, period));
        cursor.advance(period * 2, size);
        assert_eq!(cursor.refill(size, period), (LEAD, period));
    }

    #[test]
    fn dma_cursor_skips_consumed_frames_across_wrap_and_late_poll() {
        let size = super::super::PLAYBACK_BYTES / FRAME_BYTES;
        let mut c = Cursor {
            position: size - 100,
            queued: 400,
        };
        assert_eq!(c.advance(100, size), 200);
        assert_eq!(c.refill(size, 20), (100 + GUARD, 20));
        assert_eq!(c.advance(4200, size), 4100);
        assert_eq!(c.queued, 0);
        assert_eq!(c.refill(size, size), (4200 + GUARD, LEAD - GUARD));
        assert_eq!(c.refill(size, 1000).1, 0);
    }
}
