//! A process can submit clips or streams without exposing its memory to DMA.
use crate::service::{INVALID, Result, hex, valid_filename};
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

pub mod gaps;
pub mod mic;
pub mod mixer;
pub mod pcm_format;
pub mod player;
pub mod retry;
pub mod spare_core;

/// Target audio output route managed centrally by CranOS (shared by native apps, containers, and CranVR).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputSink {
    /// Route to CranVR headset when connected, otherwise local Intel HDA speakers/headphones.
    #[default]
    Auto,
    /// Local Intel HDA speakers / headphones only.
    Speakers,
    /// CranVR headset audio stream only.
    Headset,
    /// Mirror mixed stereo PCM to both local Intel HDA and connected CranVR headset simultaneously.
    Both,
}

impl OutputSink {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Speakers => "speakers",
            Self::Headset => "headset",
            Self::Both => "both",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Speakers => "Speakers",
            Self::Headset => "Headset",
            Self::Both => "Both",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Speakers => "Spk",
            Self::Headset => "VR",
            Self::Both => "Spk+VR",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "auto" => Some(Self::Auto),
            "speakers" | "host" | "local" | "hda" => Some(Self::Speakers),
            "headset" | "vr" | "quest" => Some(Self::Headset),
            "both" | "mirror" => Some(Self::Both),
            _ => None,
        }
    }

    /// Resolves `(send_to_speakers, send_to_headset)` given live hardware readiness.
    pub const fn resolve(self, headset_connected: bool, hda_ready: bool) -> (bool, bool) {
        match self {
            Self::Auto => {
                if headset_connected {
                    (false, true)
                } else {
                    (hda_ready, false)
                }
            }
            Self::Speakers => (hda_ready, false),
            Self::Headset => (false, headset_connected),
            Self::Both => (hda_ready, headset_connected),
        }
    }
}

/// Active microphone input source managed by CranOS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MicSource {
    /// Automatically accept headset microphone when connected.
    #[default]
    Auto,
    /// CranVR headset microphone only.
    Headset,
    /// Microphone disabled.
    Off,
}

impl MicSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Headset => "headset",
            Self::Off => "off",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Headset => "Headset Mic",
            Self::Off => "Off",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "auto" => Some(Self::Auto),
            "headset" | "vr" | "quest" => Some(Self::Headset),
            "off" | "none" => Some(Self::Off),
            _ => None,
        }
    }
}

/// Persistent system-wide CranOS audio settings stored in `/esp/CRANCFG.DAT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioConfig {
    pub volume_pct: u8,
    pub muted: bool,
    pub output_sink: OutputSink,
    pub mic_enabled: bool,
    pub mic_source: MicSource,
    /// Per-sink gain percentage (`0..=100`) applied to local HDA speakers.
    pub speakers_volume_pct: u8,
    /// Independent mute flag for local HDA speakers.
    pub speakers_muted: bool,
    /// Per-sink gain percentage (`0..=100`) applied to the CranVR headset stream.
    pub headset_volume_pct: u8,
    /// Independent mute flag for the CranVR headset stream.
    pub headset_muted: bool,
}

impl AudioConfig {
    pub const fn default_const() -> Self {
        Self {
            volume_pct: 80,
            muted: false,
            output_sink: OutputSink::Auto,
            mic_enabled: true,
            mic_source: MicSource::Auto,
            speakers_volume_pct: 100,
            speakers_muted: false,
            headset_volume_pct: 100,
            headset_muted: false,
        }
    }

    pub fn validate(&self) -> core::result::Result<(), &'static str> {
        if self.volume_pct > 100 || self.speakers_volume_pct > 100 || self.headset_volume_pct > 100
        {
            return Err("audio volume_pct must be 0..=100");
        }
        Ok(())
    }

    /// Effective linear gain (`0..=100`) delivered to local HDA speakers.
    pub const fn effective_speakers_volume_pct(&self) -> u8 {
        if self.muted || self.speakers_muted {
            return 0;
        }
        scaled_pct(self.volume_pct, self.speakers_volume_pct)
    }

    /// Effective linear gain (`0..=100`) delivered to the CranVR headset stream.
    pub const fn effective_headset_volume_pct(&self) -> u8 {
        if self.muted || self.headset_muted {
            return 0;
        }
        scaled_pct(self.volume_pct, self.headset_volume_pct)
    }

    /// Resolves `(send_to_speakers, send_to_headset)` honoring output mode, mute, and per-sink gain.
    pub const fn sink_route(&self, headset_connected: bool, speakers_work: bool) -> (bool, bool) {
        let (spk, vr) = self.output_sink.resolve(headset_connected, speakers_work);
        (
            spk && self.effective_speakers_volume_pct() > 0,
            vr && self.effective_headset_volume_pct() > 0,
        )
    }
}

const fn scaled_pct(master: u8, sink: u8) -> u8 {
    let m = if master > 100 { 100 } else { master } as u16;
    let s = if sink > 100 { 100 } else { sink } as u16;
    if m == 0 || s == 0 {
        0
    } else {
        let v = (m * s + 50) / 100;
        if v == 0 {
            1
        } else if v > 100 {
            100
        } else {
            v as u8
        }
    }
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self::default_const()
    }
}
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
    // Every valid row needs at least a 5-char `A.ELF`, whitespace, and 64-hex-digit digest (70 B),
    // so a 4096-byte policy contains at most 58 valid entries; stack tracking avoids heap allocs.
    let mut seen = [""; 64];
    let mut matched_hash: Option<[u8; 32]> = None;
    for (count, row) in policy.lines().enumerate() {
        let mut columns = row.split_ascii_whitespace();
        let (Some(name), Some(digest), None) = (columns.next(), columns.next(), columns.next())
        else {
            return false;
        };
        if count >= seen.len()
            || !valid_filename(name)
            || digest.len() != 64
            || !digest.bytes().all(|b| b.is_ascii_hexdigit())
            || seen[..count].contains(&name)
        {
            return false;
        }
        seen[count] = name;
        if name == file {
            let Some(hash) = hex::<32>(digest) else {
                return false;
            };
            matched_hash = Some(hash);
        }
    }
    matched_hash.is_some_and(|expected| Sha256::digest(bytes)[..] == expected)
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

    /// Pre-allocates playback buffer capacity up to [`PLAYBACK_BYTES`] so repeated
    /// clips avoid heap reallocations.
    pub fn reserve_playback(&mut self, bytes: usize) {
        let want = bytes.min(PLAYBACK_BYTES);
        self.samples
            .reserve(want.saturating_sub(self.samples.len()));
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
