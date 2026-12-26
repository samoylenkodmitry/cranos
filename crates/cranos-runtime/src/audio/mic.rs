#![forbid(unsafe_code)]
//! Bounded 48 kHz S16LE microphone capture ring fed by CranVR headset mic or local HDA ADC.
use alloc::collections::VecDeque;

/// Maximum buffered capture bytes (~250 ms of 48 kHz stereo S16LE or ~500 ms mono).
pub const MIC_CAPACITY_BYTES: usize = 48_000;

/// Bounded capture queue with drop-oldest overflow protection and peak amplitude tracking.
pub struct MicBuffer {
    bytes: VecDeque<u8>,
    pub packets_in: u64,
    pub dropped_bytes: u64,
    pub peak: u16,
}

impl MicBuffer {
    pub const fn new() -> Self {
        Self {
            bytes: VecDeque::new(),
            packets_in: 0,
            dropped_bytes: 0,
            peak: 0,
        }
    }

    pub fn push_pcm(&mut self, pcm: &[u8]) {
        if pcm.is_empty() {
            return;
        }
        let mut peak = 0u16;
        let (pairs, _) = pcm.as_chunks::<2>();
        for &pair in pairs {
            let s = i16::from_le_bytes(pair);
            peak = peak.max(s.unsigned_abs());
        }
        self.peak = peak;
        self.packets_in = self.packets_in.wrapping_add(1);
        if self.bytes.capacity() < MIC_CAPACITY_BYTES {
            self.bytes.reserve(MIC_CAPACITY_BYTES - self.bytes.len());
        }
        let src = if pcm.len() > MIC_CAPACITY_BYTES {
            let drop = pcm.len() - MIC_CAPACITY_BYTES;
            self.dropped_bytes = self.dropped_bytes.saturating_add(drop as u64);
            &pcm[drop..]
        } else {
            pcm
        };
        let overflow = self
            .bytes
            .len()
            .saturating_add(src.len())
            .saturating_sub(MIC_CAPACITY_BYTES);
        if overflow > 0 {
            let _ = self.bytes.drain(..overflow);
            self.dropped_bytes = self.dropped_bytes.saturating_add(overflow as u64);
        }
        self.bytes.extend(src);
    }

    pub fn read_pcm(&mut self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.bytes.len()) & !1;
        let (front, back) = self.bytes.as_slices();
        let first = front.len().min(n);
        dst[..first].copy_from_slice(&front[..first]);
        if first < n {
            dst[first..n].copy_from_slice(&back[..n - first]);
        }
        self.bytes.drain(..n);
        n
    }

    pub fn buffered_bytes(&self) -> usize {
        self.bytes.len()
    }

    pub fn clear(&mut self) {
        self.bytes.clear();
        self.peak = 0;
    }
}

impl Default for MicBuffer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "tests/mic.rs"]
mod tests;
