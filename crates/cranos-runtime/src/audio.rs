//! A process can submit finite playback without exposing its memory to DMA.
use crate::service::{INVALID, Identity, Result};
use alloc::vec::Vec;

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
