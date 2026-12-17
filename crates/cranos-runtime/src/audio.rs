//! A process can submit clips or streams without exposing its memory to DMA.
use crate::service::{INVALID, Identity, Result};
use alloc::vec::Vec;

pub mod mixer;
pub const STREAM: u64 = 0x4352_4155_0003_0000;
pub const PLAY: u64 = 0x4352_4155_0001_0000;
pub const STOP: u64 = 0x4352_4155_0002_0000;
pub const BUSY: u64 = 0x4653_0008_0000_0000;
pub const RATE: usize = 48_000;
pub const MAX_FRAMES: usize = 60_000;
pub const FRAME_BYTES: usize = 4;

pub fn permitted(policy: &str, file: &str, bytes: &[u8]) -> bool {
    if policy.len() > 4096 {
        return false;
    }
    let mut entries = Vec::<Identity>::new();
    for row in policy.lines() {
        let mut columns = row.split_ascii_whitespace();
        let (Some(name), Some(digest), None) = (columns.next(), columns.next(), columns.next())
        else {
            return false;
        };
        let Some(entry) = Identity::parse(name, digest) else {
            return false;
        };
        if entries.iter().any(|e| e.file == name) {
            return false;
        }
        entries.push(entry);
    }
    entries.iter().any(|e| e.matches(file, bytes))
}

pub fn pcm(frames: usize, buffer: &[u8]) -> Result<&[u8]> {
    if !(1..=MAX_FRAMES).contains(&frames) {
        return Err(INVALID);
    }
    buffer.get(..frames * FRAME_BYTES).ok_or(INVALID)
}

/// One HDA playback buffer. Process requests still use the smaller MAX_FRAMES limit.
pub const PLAYBACK_BYTES: usize = 512 * 1024;
/// Five milliseconds of interleaved stereo S16LE.
pub const PACKET_BYTES: usize = RATE / 200 * FRAME_BYTES;
const PACKET_NS: u64 = 5_000_000;
const MAX_DUE_PACKETS: usize = 4;

/// Mirror one successful playback. Keep the original sample clock even if
/// the consumer misses a poll or the last packet is shorter than five ms.
#[derive(Default)]
pub struct Loopback {
    samples: Vec<u8>,
    start_ns: u64,
    cursor: usize,
    pub skipped_frames: u64,
}

impl Loopback {
    pub const fn new() -> Self {
        Self {
            samples: Vec::new(),
            start_ns: 0,
            cursor: 0,
            skipped_frames: 0,
        }
    }

    pub fn stop(&mut self) {
        self.samples.clear();
        self.cursor = 0;
    }

    pub fn start(&mut self, pcm: &[u8], now_ns: u64) {
        self.stop();
        if pcm.len() <= PLAYBACK_BYTES && pcm.len().is_multiple_of(FRAME_BYTES) {
            self.samples.extend_from_slice(pcm);
            self.start_ns = now_ns;
        }
    }

    pub fn poll(&mut self, now_ns: u64, mut emit: impl FnMut(u64, &[u8])) {
        if self.samples.is_empty() || now_ns < self.start_ns {
            return;
        }
        let elapsed = now_ns - self.start_ns;
        let due = elapsed / PACKET_NS + 1;
        // Keep at most one poll budget of recent audio. Replaying the
        // backlog after a stall would move sound behind local playback.
        let first = due.saturating_sub(MAX_DUE_PACKETS as u64);
        let oldest = (first * PACKET_BYTES as u64).min(self.samples.len() as u64) as usize;
        if self.cursor < oldest {
            self.skipped_frames = self
                .skipped_frames
                .saturating_add(((oldest - self.cursor) / FRAME_BYTES) as u64);
            self.cursor = oldest;
        }
        while self.cursor < self.samples.len() {
            let packet = (self.cursor / PACKET_BYTES) as u64;
            if packet >= due {
                break;
            }
            let end = (self.cursor + PACKET_BYTES).min(self.samples.len());
            emit(
                self.start_ns + packet * PACKET_NS,
                &self.samples[self.cursor..end],
            );
            self.cursor = end;
        }
        if self.cursor == self.samples.len() {
            self.stop();
        }
    }
}
