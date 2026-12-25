//! Format, channel, and sample-rate normalization into CranOS's canonical 48 kHz stereo S16LE bus.
//!
//! Ensures producers delivering mono, surround (4/6/8 ch), S32LE, F32LE, U8, or non-48 kHz rates
//! never drop audio on format or rate mismatches when entering CranOS's Audio Hub.

use super::{FRAME_BYTES, RATE};
use alloc::vec::Vec;

/// Supported incoming PCM sample encodings normalized into 16-bit signed little-endian stereo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    S16Le,
    S32Le,
    F32Le,
    U8,
}

impl SampleFormat {
    /// Bytes per individual channel sample.
    pub const fn sample_bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::S16Le => 2,
            Self::S32Le | Self::F32Le => 4,
        }
    }
}

/// Stream format descriptor accepted by [`PcmNormalizer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcmSpec {
    pub sample_rate_hz: u32,
    pub channels: u8,
    pub format: SampleFormat,
}

impl PcmSpec {
    /// CranOS Audio Hub's native 48 kHz 16-bit interleaved stereo format.
    pub const CANONICAL: Self = Self {
        sample_rate_hz: RATE as u32,
        channels: 2,
        format: SampleFormat::S16Le,
    };

    /// Constructs a stream format descriptor.
    pub const fn new(sample_rate_hz: u32, channels: u8, format: SampleFormat) -> Self {
        Self {
            sample_rate_hz,
            channels,
            format,
        }
    }

    /// Validates that rate is within `8000..=384000` Hz and channels is within `1..=8`.
    pub const fn is_valid(self) -> bool {
        self.sample_rate_hz >= 8_000
            && self.sample_rate_hz <= 384_000
            && self.channels >= 1
            && self.channels <= 8
    }

    /// Bytes per interleaved source frame across all channels.
    pub const fn frame_bytes(self) -> usize {
        self.channels as usize * self.format.sample_bytes()
    }
}

/// Stateful PCM normalizer converting arbitrary valid audio streams into 48 kHz S16LE stereo.
///
/// Maintains a 32.32 fixed-point phase accumulator and boundary frame across calls so continuous
/// multi-chunk streams resample with zero click artifacts and zero rate/channel mismatch drops.
#[derive(Clone, Debug)]
pub struct PcmNormalizer {
    spec: PcmSpec,
    step_q32: u64,
    phase_q32: u64,
    prev: [i16; 2],
    has_prev: bool,
}

impl PcmNormalizer {
    /// Creates a normalizer for `spec`, returning `None` if rate or channel count is invalid.
    pub const fn new(spec: PcmSpec) -> Option<Self> {
        if !spec.is_valid() {
            return None;
        }
        let step_q32 = ((spec.sample_rate_hz as u64) << 32) / (RATE as u64);
        Some(Self {
            spec,
            step_q32,
            phase_q32: 0,
            prev: [0, 0],
            has_prev: false,
        })
    }

    /// Converts interleaved `input` bytes cleanly to 48 kHz stereo `S16_LE` bytes appended to `out`.
    /// Returns `None` if `input` is non-empty and not aligned to complete source frames.
    pub fn push(&mut self, input: &[u8], out: &mut Vec<u8>) -> Option<usize> {
        let fb = self.spec.frame_bytes();
        if fb == 0 || !input.len().is_multiple_of(fb) {
            return None;
        }
        if input.is_empty() {
            return Some(0);
        }
        if self.spec.sample_rate_hz == RATE as u32
            && self.spec.channels == 2
            && self.spec.format == SampleFormat::S16Le
        {
            out.extend_from_slice(input);
            return Some(input.len());
        }

        let in_frames = input.len() / fb;
        let est_out =
            ((in_frames as u64) * (RATE as u64)).div_ceil(self.spec.sample_rate_hz as u64) + 2;
        out.reserve(est_out as usize * FRAME_BYTES);
        let start_len = out.len();

        if !self.has_prev {
            self.prev = decode_stereo_frame(input, 0, self.spec);
            self.has_prev = true;
            self.phase_q32 = 0;
        }

        while self.phase_q32 < ((in_frames as u64) << 32) {
            let idx = (self.phase_q32 >> 32) as usize;
            let frac_q16 = ((self.phase_q32 & 0xFFFF_FFFF) >> 16) as i32;
            let a = if idx == 0 {
                self.prev
            } else {
                decode_stereo_frame(input, (idx - 1) * fb, self.spec)
            };
            let b = decode_stereo_frame(input, idx * fb, self.spec);
            let left = interpolate_i16(a[0], b[0], frac_q16);
            let right = interpolate_i16(a[1], b[1], frac_q16);
            out.extend_from_slice(&left.to_le_bytes());
            out.extend_from_slice(&right.to_le_bytes());
            self.phase_q32 += self.step_q32;
        }

        self.prev = decode_stereo_frame(input, (in_frames - 1) * fb, self.spec);
        self.phase_q32 -= (in_frames as u64) << 32;
        Some(out.len() - start_len)
    }

    /// Resets resampling filter history (for example after stream close/restart).
    pub fn reset(&mut self) {
        self.phase_q32 = 0;
        self.prev = [0, 0];
        self.has_prev = false;
    }
}

fn interpolate_i16(a: i16, b: i16, frac_q16: i32) -> i16 {
    let diff = i32::from(b) - i32::from(a);
    let val = i32::from(a) + ((diff * frac_q16) >> 16);
    val.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

fn read_sample_i32(bytes: &[u8], offset: usize, format: SampleFormat) -> i32 {
    match format {
        SampleFormat::U8 => (i32::from(bytes[offset]) - 128) << 8,
        SampleFormat::S16Le => i32::from(i16::from_le_bytes([bytes[offset], bytes[offset + 1]])),
        SampleFormat::S32Le => {
            i32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) >> 16
        }
        SampleFormat::F32Le => {
            let f = f32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]);
            if !f.is_finite() {
                0
            } else {
                (f.clamp(-1.0, 1.0) * 32767.0) as i32
            }
        }
    }
}

fn decode_stereo_frame(bytes: &[u8], base: usize, spec: PcmSpec) -> [i16; 2] {
    let sb = spec.format.sample_bytes();
    let ch = spec.channels as usize;
    let s = |c: usize| read_sample_i32(bytes, base + c * sb, spec.format);
    let (l, r) = match ch {
        1 => {
            let m = s(0);
            (m, m)
        }
        2 => (s(0), s(1)),
        3 => {
            let c = (s(2) * 181) >> 8;
            (s(0) + c, s(1) + c)
        }
        4 => ((s(0) + ((s(2) * 181) >> 8)), (s(1) + ((s(3) * 181) >> 8))),
        5 | 6 => {
            // Standard 5.1 layout: FL, FR, FC, LFE, SL, SR
            let fc = (s(2) * 181) >> 8;
            let sl = if ch >= 5 { (s(4) * 181) >> 8 } else { 0 };
            let sr = if ch >= 6 { (s(5) * 181) >> 8 } else { sl };
            (s(0) + fc + sl, s(1) + fc + sr)
        }
        _ => {
            // 7.1 surround: FL, FR, FC, LFE, BL, BR, SL, SR
            let fc = (s(2) * 181) >> 8;
            let bl = (s(4) * 181) >> 8;
            let br = (s(5) * 181) >> 8;
            let sl = if ch >= 7 { (s(6) * 181) >> 8 } else { 0 };
            let sr = if ch >= 8 { (s(7) * 181) >> 8 } else { 0 };
            (s(0) + fc + bl + sl, s(1) + fc + br + sr)
        }
    };
    [
        l.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        r.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
    ]
}
