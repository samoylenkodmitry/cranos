#![forbid(unsafe_code)]
//! Format, channel, and sample-rate normalization into CranOS's canonical 48 kHz stereo S16LE bus.
//!
//! Ensures producers delivering mono, surround (4/6/8 ch), S32LE, F32LE, U8, or non-48 kHz rates
//! never drop audio on format or rate mismatches when entering CranOS's Audio Hub.

use super::{FRAME_BYTES, RATE};
use alloc::vec::Vec;

const STAGE_FRAMES: usize = 64;
const STAGE_BYTES: usize = STAGE_FRAMES * FRAME_BYTES;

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

macro_rules! dispatch_decoder {
    ($self:ident, $spec:expr, $method:ident ($($arg:expr),*)) => {{
        let spec = $spec;
        match (spec.format, spec.channels) {
            (SampleFormat::S16Le, 1) => $self.$method($($arg,)* decode_s16_mono),
            (SampleFormat::S16Le, 2) => $self.$method($($arg,)* decode_s16_stereo),
            (SampleFormat::S32Le, 2) => $self.$method($($arg,)* decode_s32_stereo),
            (SampleFormat::F32Le, 2) => $self.$method($($arg,)* decode_f32_stereo),
            (SampleFormat::U8, 2) => $self.$method($($arg,)* decode_u8_stereo),
            (SampleFormat::S32Le, 1) => $self.$method($($arg,)* decode_s32_mono),
            (SampleFormat::F32Le, 1) => $self.$method($($arg,)* decode_f32_mono),
            _ => $self.$method($($arg,)* |b, o| decode_stereo_frame(b, o, spec)),
        }
    }};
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
        let start_len = out.len();

        if !self.has_prev {
            self.prev = decode_stereo_frame(input, 0, self.spec);
            self.has_prev = true;
            self.phase_q32 = 0;
        }

        if (self.step_q32 & 0xFFFF_FFFF) == 0 && (self.phase_q32 & 0xFFFF_FFFF) == 0 {
            let stride = (self.step_q32 >> 32) as usize;
            let start_idx = (self.phase_q32 >> 32) as usize;
            if stride == 1 && start_idx == 0 {
                out.reserve(in_frames * FRAME_BYTES);
                dispatch_decoder!(self, self.spec, emit_same_rate(input, fb, in_frames, out));
                return Some(out.len() - start_len);
            }
            if stride >= 1 {
                if start_idx < in_frames {
                    let count = 1 + (in_frames - 1 - start_idx) / stride;
                    out.reserve(count * FRAME_BYTES);
                    dispatch_decoder!(
                        self,
                        self.spec,
                        emit_integer_stride(input, fb, in_frames, stride, out)
                    );
                } else {
                    self.phase_q32 -= (in_frames as u64) << 32;
                    self.prev = decode_stereo_frame(input, (in_frames - 1) * fb, self.spec);
                }
                return Some(out.len() - start_len);
            }
        }

        let limit = (in_frames as u64) << 32;
        if self.phase_q32 < limit {
            let exact_frames = 1 + ((limit - 1 - self.phase_q32) / self.step_q32) as usize;
            out.reserve(exact_frames * FRAME_BYTES);
            dispatch_decoder!(self, self.spec, resample_with(input, fb, limit, out));
        }

        self.prev = decode_stereo_frame(input, (in_frames - 1) * fb, self.spec);
        self.phase_q32 -= limit;
        Some(out.len() - start_len)
    }

    #[inline]
    fn emit_same_rate<F>(
        &mut self,
        input: &[u8],
        fb: usize,
        in_frames: usize,
        out: &mut Vec<u8>,
        decode: F,
    ) where
        F: Fn(&[u8], usize) -> [i16; 2],
    {
        let mut stage = [[0u8; FRAME_BYTES]; STAGE_FRAMES];
        stage[0] = encode_stereo_le(self.prev);

        let rem_frames = in_frames - 1;
        let first_fill = rem_frames.min(STAGE_FRAMES - 1);
        encode_same_rate_slice(
            &mut stage[1..1 + first_fill],
            &input[..first_fill * fb],
            fb,
            &decode,
        );
        out.extend_from_slice(stage[..1 + first_fill].as_flattened());

        let rest = &input[first_fill * fb..rem_frames * fb];
        let mut blocks = rest.chunks_exact(STAGE_FRAMES * fb);
        for block in &mut blocks {
            encode_same_rate_slice(&mut stage, block, fb, &decode);
            out.extend_from_slice(stage.as_flattened());
        }
        let tail_bytes = blocks.remainder();
        if !tail_bytes.is_empty() {
            let tail_frames = tail_bytes.len() / fb;
            encode_same_rate_slice(&mut stage[..tail_frames], tail_bytes, fb, &decode);
            out.extend_from_slice(stage[..tail_frames].as_flattened());
        }
        self.prev = decode(input, rem_frames * fb);
    }

    #[inline]
    fn emit_integer_stride<F>(
        &mut self,
        input: &[u8],
        fb: usize,
        in_frames: usize,
        stride: usize,
        out: &mut Vec<u8>,
        decode: F,
    ) where
        F: Fn(&[u8], usize) -> [i16; 2],
    {
        let mut stage = [[0u8; FRAME_BYTES]; STAGE_FRAMES];
        let mut stage_pos = 0usize;
        let mut idx = (self.phase_q32 >> 32) as usize;
        if idx == 0 {
            stage[0] = encode_stereo_le(self.prev);
            stage_pos = 1;
            idx = stride;
        }
        let step_bytes = stride * fb;
        let mut off = idx.saturating_sub(1) * fb;
        let end_off = (in_frames - 1) * fb;
        while off < end_off {
            stage[stage_pos] = encode_stereo_le(decode(input, off));
            stage_pos += 1;
            if stage_pos == STAGE_FRAMES {
                out.extend_from_slice(stage.as_flattened());
                stage_pos = 0;
            }
            off += step_bytes;
            idx += stride;
        }
        if stage_pos != 0 {
            out.extend_from_slice(stage[..stage_pos].as_flattened());
        }
        self.phase_q32 = ((idx - in_frames) as u64) << 32;
        self.prev = decode(input, (in_frames - 1) * fb);
    }

    #[inline]
    fn resample_with<F>(
        &mut self,
        input: &[u8],
        fb: usize,
        limit: u64,
        out: &mut Vec<u8>,
        decode: F,
    ) where
        F: Fn(&[u8], usize) -> [i16; 2],
    {
        let mut stage = [0u8; STAGE_BYTES];
        let mut stage_pos = 0usize;
        let mut phase = self.phase_q32;
        let step = self.step_q32;
        let prev = self.prev;
        let mut cached_idx = usize::MAX;
        let mut a = [0i16; 2];
        let mut b = [0i16; 2];
        while phase < limit {
            let idx = (phase >> 32) as usize;
            let frac_q16 = ((phase & 0xFFFF_FFFF) >> 16) as i32;
            if idx != cached_idx {
                if cached_idx != usize::MAX && idx == cached_idx + 1 {
                    a = b;
                } else {
                    a = if idx == 0 {
                        prev
                    } else {
                        decode(input, (idx - 1) * fb)
                    };
                }
                b = decode(input, idx * fb);
                cached_idx = idx;
            }
            let frame = [
                interpolate_i16(a[0], b[0], frac_q16),
                interpolate_i16(a[1], b[1], frac_q16),
            ];
            write_stage_frame(&mut stage, &mut stage_pos, frame, out);
            phase += step;
        }
        if stage_pos != 0 {
            out.extend_from_slice(&stage[..stage_pos]);
        }
        self.phase_q32 = phase;
    }

    /// Resets resampling filter history (for example after stream close/restart).
    pub fn reset(&mut self) {
        self.phase_q32 = 0;
        self.prev = [0, 0];
        self.has_prev = false;
    }
}

#[inline]
fn encode_stereo_le(frame: [i16; 2]) -> [u8; FRAME_BYTES] {
    let l = frame[0].to_le_bytes();
    let r = frame[1].to_le_bytes();
    [l[0], l[1], r[0], r[1]]
}

#[inline]
fn encode_same_rate_slice<F>(dst: &mut [[u8; FRAME_BYTES]], src: &[u8], fb: usize, decode: &F)
where
    F: Fn(&[u8], usize) -> [i16; 2],
{
    for (out_frame, in_frame) in dst.iter_mut().zip(src.chunks_exact(fb)) {
        *out_frame = encode_stereo_le(decode(in_frame, 0));
    }
}

#[inline]
fn write_stage_frame(
    stage: &mut [u8; STAGE_BYTES],
    pos: &mut usize,
    frame: [i16; 2],
    out: &mut Vec<u8>,
) {
    let encoded = encode_stereo_le(frame);
    stage[*pos..*pos + FRAME_BYTES].copy_from_slice(&encoded);
    *pos += FRAME_BYTES;
    if *pos == STAGE_BYTES {
        out.extend_from_slice(stage);
        *pos = 0;
    }
}

#[inline]
fn interpolate_i16(a: i16, b: i16, frac_q16: i32) -> i16 {
    let diff = i64::from(b) - i64::from(a);
    let val = i64::from(a) + ((diff * i64::from(frac_q16)) >> 16);
    val.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
}

#[inline]
fn decode_s16_mono(bytes: &[u8], offset: usize) -> [i16; 2] {
    let s = i16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
    [s, s]
}

#[inline]
fn decode_s16_stereo(bytes: &[u8], offset: usize) -> [i16; 2] {
    [
        i16::from_le_bytes([bytes[offset], bytes[offset + 1]]),
        i16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]),
    ]
}

#[inline]
fn decode_u8_stereo(bytes: &[u8], offset: usize) -> [i16; 2] {
    [
        ((i32::from(bytes[offset]) - 128) << 8) as i16,
        ((i32::from(bytes[offset + 1]) - 128) << 8) as i16,
    ]
}

#[inline]
fn decode_s32_mono(bytes: &[u8], offset: usize) -> [i16; 2] {
    let s = (i32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]) >> 16) as i16;
    [s, s]
}

#[inline]
fn decode_s32_stereo(bytes: &[u8], offset: usize) -> [i16; 2] {
    let l = i32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]) >> 16;
    let r = i32::from_le_bytes([
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ]) >> 16;
    [l as i16, r as i16]
}

#[inline]
fn decode_f32_sample(bytes: &[u8], offset: usize) -> i16 {
    let f = f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]);
    if !f.is_finite() {
        0
    } else {
        (f.clamp(-1.0, 1.0) * 32767.0) as i32 as i16
    }
}

#[inline]
fn decode_f32_mono(bytes: &[u8], offset: usize) -> [i16; 2] {
    let s = decode_f32_sample(bytes, offset);
    [s, s]
}

#[inline]
fn decode_f32_stereo(bytes: &[u8], offset: usize) -> [i16; 2] {
    [
        decode_f32_sample(bytes, offset),
        decode_f32_sample(bytes, offset + 4),
    ]
}

#[inline]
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
        SampleFormat::F32Le => i32::from(decode_f32_sample(bytes, offset)),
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
        l.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
        r.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
    ]
}
