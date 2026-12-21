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
        for chunk in pcm.chunks_exact(2) {
            let s = i16::from_le_bytes([chunk[0], chunk[1]]);
            peak = peak.max(s.unsigned_abs());
        }
        self.peak = peak;
        self.packets_in = self.packets_in.wrapping_add(1);
        let src = if pcm.len() > MIC_CAPACITY_BYTES {
            let drop = pcm.len() - MIC_CAPACITY_BYTES;
            self.dropped_bytes = self.dropped_bytes.saturating_add(drop as u64);
            &pcm[drop..]
        } else {
            pcm
        };
        let overflow = self.bytes.len().saturating_add(src.len()).saturating_sub(MIC_CAPACITY_BYTES);
        if overflow > 0 {
            let _ = self.bytes.drain(..overflow);
            self.dropped_bytes = self.dropped_bytes.saturating_add(overflow as u64);
        }
        self.bytes.extend(src);
    }

    pub fn read_pcm(&mut self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.bytes.len()) & !1;
        for b in &mut dst[..n] {
            *b = self.bytes.pop_front().unwrap_or(0);
        }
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
mod tests {
    use super::*;

    #[test]
    fn mic_buffer_tracks_peak_and_drops_oldest_on_overflow() {
        let mut mic = MicBuffer::new();
        let s1 = 12_345i16.to_le_bytes();
        let s2 = (-20_000i16).to_le_bytes();
        mic.push_pcm(&[s1[0], s1[1], s2[0], s2[1]]);
        assert_eq!(mic.peak, 20_000);
        assert_eq!(mic.packets_in, 1);

        let mut out = [0u8; 4];
        assert_eq!(mic.read_pcm(&mut out), 4);
        assert_eq!(i16::from_le_bytes([out[0], out[1]]), 12_345);
        assert_eq!(i16::from_le_bytes([out[2], out[3]]), -20_000);

        let big = alloc::vec![0x11u8; MIC_CAPACITY_BYTES + 128];
        mic.push_pcm(&big);
        assert_eq!(mic.buffered_bytes(), MIC_CAPACITY_BYTES);
        assert_eq!(mic.dropped_bytes, 128);
    }
}
