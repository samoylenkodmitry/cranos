#![forbid(unsafe_code)]
//! Opt-in guest VR control channel. CVRB v1 carries tracking independently
//! of the synchronous GPU queue. The transport supplies the client grant.
//! The little-endian header is "CVRB", version u16, kind u16, length u32.
//! Only the host handles pairing and network packets.
use crate::gpu_service::{ClientGrant, HOST_CARD_GEN};
use alloc::{collections::VecDeque, string::String, vec::Vec};

pub const HEADER_BYTES: usize = 12;
pub const MAX_PAYLOAD: usize = 16 * 1024;
pub const MAX_AUDIO_BYTES: usize = 1200;
/// Default unfoveated per-eye width (matches Mac CranVR Quest 3 default and stays below
/// the 4096 px hardware stereo width ceiling of Turing NVENC and Quest 3 HEVC decoding).
pub const DEFAULT_UNFOVEATED_EYE_WIDTH: u32 = 1680;
/// Maximum side-by-side stereo width accepted by Turing NVENC (`cranos_nvenc_worker`).
pub const MAX_NVENC_STEREO_WIDTH: u32 = 4096;
/// Maximum per-eye width for a side-by-side stereo NVENC stream.
pub const MAX_NVENC_EYE_WIDTH: u32 = MAX_NVENC_STEREO_WIDTH / 2;
/// Maximum per-eye height accepted by Turing NVENC (`cranos_nvenc_worker`).
pub const MAX_NVENC_EYE_HEIGHT: u32 = 4096;
const MAX_MESSAGES: usize = 32;
const MAX_CLIENTS: usize = 8;
const VERSION: u16 = 1;

/// Computes an even per-eye width for unfoveated stereo NVENC streams without upscaling
/// smaller headsets or exceeding the 4096 px stereo width/height hardware ceiling.
pub const fn unfoveated_eye_width(native_eye: [u32; 2]) -> u32 {
    let native_w = if native_eye[0] < 64 {
        64
    } else {
        native_eye[0]
    };
    let native_h = if native_eye[1] < 64 {
        64
    } else {
        native_eye[1]
    };
    let mut w = if native_w < DEFAULT_UNFOVEATED_EYE_WIDTH {
        native_w
    } else {
        DEFAULT_UNFOVEATED_EYE_WIDTH
    };
    if w > MAX_NVENC_EYE_WIDTH {
        w = MAX_NVENC_EYE_WIDTH;
    }
    if (w as u64) * (native_h as u64) > (MAX_NVENC_EYE_HEIGHT as u64) * (native_w as u64) {
        w = (((MAX_NVENC_EYE_HEIGHT as u64) * (native_w as u64)) / (native_h as u64)) as u32;
    }
    let even = w & !1;
    if even < 64 { 64 } else { even }
}

/// Returns `true` when a negotiated per-eye `[width, height]` is even and fits within
/// Turing NVENC's `64..=4096` side-by-side stereo width and height limits so headset and
/// VR-bus guests always observe identical extents.
pub const fn is_valid_nvenc_eye_size(eye_size: [u32; 2]) -> bool {
    let [w, h] = eye_size;
    w >= 64
        && w <= MAX_NVENC_EYE_WIDTH
        && h >= 64
        && h <= MAX_NVENC_EYE_HEIGHT
        && (w & 1) == 0
        && (h & 1) == 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BusError {
    InvalidFrame,
    InvalidState,
    UnknownClient,
    DuplicateClient,
    Capacity,
}
impl core::fmt::Display for BusError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "VR bus: {self:?}")
    }
}
impl core::error::Error for BusError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Codec {
    Hevc,
    H264,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AudioFormat {
    Pcm16,
    Opus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionState {
    pub connected: bool,
    pub eye_w: u32,
    pub eye_h: u32,
    pub fps: u32,
    pub codec: Codec,
    pub focus: bool,
    pub max_bitrate_mbps: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameAttach {
    pub name: String,
    pub eye_w: u32,
    pub eye_h: u32,
    pub fps: u32,
    pub codec: Codec,
}

#[derive(Debug, PartialEq)]
pub enum GuestEvent {
    Hello,
    GameAttach(GameAttach),
    GameDetach,
    DecoderConfig(Vec<u8>),
    GameAudio {
        format: AudioFormat,
        sequence: u32,
        data: Vec<u8>,
    },
    Haptic {
        hand: u8,
        duration_s: f32,
        freq: f32,
        amplitude: f32,
    },
    GameScreen(Vec<u8>),
    MicWanted(bool),
    TrackingWish(u32),
}

/// Borrowed zero-copy event decoded from a guest CVRB frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GuestEventRef<'a> {
    Hello,
    GameAttach {
        name: &'a str,
        eye_w: u32,
        eye_h: u32,
        fps: u32,
        codec: Codec,
    },
    GameDetach,
    DecoderConfig(&'a [u8]),
    GameAudio {
        format: AudioFormat,
        sequence: u32,
        data: &'a [u8],
    },
    Haptic {
        hand: u8,
        duration_s: f32,
        freq: f32,
        amplitude: f32,
    },
    GameScreen(&'a [u8]),
    MicWanted(bool),
    TrackingWish(u32),
}

impl<'a> GuestEventRef<'a> {
    /// Materializes an owned [`GuestEvent`] from this borrowed event.
    pub fn to_owned(self) -> GuestEvent {
        match self {
            Self::Hello => GuestEvent::Hello,
            Self::GameAttach {
                name,
                eye_w,
                eye_h,
                fps,
                codec,
            } => GuestEvent::GameAttach(GameAttach {
                name: name.into(),
                eye_w,
                eye_h,
                fps,
                codec,
            }),
            Self::GameDetach => GuestEvent::GameDetach,
            Self::DecoderConfig(b) => GuestEvent::DecoderConfig(b.to_vec()),
            Self::GameAudio {
                format,
                sequence,
                data,
            } => GuestEvent::GameAudio {
                format,
                sequence,
                data: data.to_vec(),
            },
            Self::Haptic {
                hand,
                duration_s,
                freq,
                amplitude,
            } => GuestEvent::Haptic {
                hand,
                duration_s,
                freq,
                amplitude,
            },
            Self::GameScreen(b) => GuestEvent::GameScreen(b.to_vec()),
            Self::MicWanted(v) => GuestEvent::MicWanted(v),
            Self::TrackingWish(v) => GuestEvent::TrackingWish(v),
        }
    }

    fn decode_payload(k: u16, b: &'a [u8]) -> Result<Self, BusError> {
        let is = |kind: Kind| k == kind as u16;
        match b.len() {
            0 if is(Kind::Hello) => Ok(Self::Hello),
            0 if is(Kind::GameDetach) => Ok(Self::GameDetach),
            n if is(Kind::GameAttach) && (14..=141).contains(&n) => {
                let name = core::str::from_utf8(&b[13..]).map_err(|_| BusError::InvalidFrame)?;
                let (eye_w, eye_h, fps) = (word(b), word(&b[4..]), word(&b[8..]));
                if !valid_name(name) || !valid_video(eye_w, eye_h, fps) {
                    return Err(BusError::InvalidFrame);
                }
                Ok(Self::GameAttach {
                    name,
                    eye_w,
                    eye_h,
                    fps,
                    codec: codec(b[12])?,
                })
            }
            n if is(Kind::DecoderConfig) && n > 0 => Ok(Self::DecoderConfig(b)),
            _ if is(Kind::GameScreen) => Ok(Self::GameScreen(b)),
            n if is(Kind::GameAudio) && n >= 5 => {
                let format = match b[4] {
                    0 => AudioFormat::Pcm16,
                    1 => AudioFormat::Opus,
                    _ => return Err(BusError::InvalidFrame),
                };
                if !valid_audio(format, &b[5..]) {
                    return Err(BusError::InvalidFrame);
                }
                Ok(Self::GameAudio {
                    format,
                    sequence: word(b),
                    data: &b[5..],
                })
            }
            13 if is(Kind::Haptic) => {
                let hand = b[0];
                let duration_s = f32::from_bits(word(&b[1..]));
                let freq = f32::from_bits(word(&b[5..]));
                let amplitude = f32::from_bits(word(&b[9..]));
                if !valid_haptic(hand, duration_s, freq, amplitude) {
                    return Err(BusError::InvalidFrame);
                }
                Ok(Self::Haptic {
                    hand,
                    duration_s,
                    freq,
                    amplitude,
                })
            }
            1 if is(Kind::MicWanted) && b[0] <= 1 => Ok(Self::MicWanted(b[0] != 0)),
            4 if is(Kind::TrackingWish) => Ok(Self::TrackingWish(word(b))),
            _ => Err(BusError::InvalidFrame),
        }
    }
}

/// Tracking, InputHold, Views and Recenter carry the corresponding CranVR
/// postcard payload. MicAudio carries mono 48 kHz PCM16.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Message<'a> {
    Hello,
    HelloAck,
    SessionState(SessionState),
    Tracking(&'a [u8]),
    InputHold(&'a [u8]),
    Views(&'a [u8]),
    Recenter(&'a [u8]),
    Floor(f32),
    RequestIdr,
    MicAudio(&'a [u8]),
    GameAttach(&'a GameAttach),
    GameDetach,
    DecoderConfig(&'a [u8]),
    GameAudio {
        format: AudioFormat,
        sequence: u32,
        data: &'a [u8],
    },
    Haptic {
        hand: u8,
        duration_s: f32,
        freq: f32,
        amplitude: f32,
    },
    GameScreen(&'a [u8]),
    MicWanted(bool),
    TrackingWish(u32),
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
enum Kind {
    Hello = 1,
    GameAttach,
    GameDetach,
    DecoderConfig,
    GameAudio,
    Haptic,
    GameScreen,
    MicWanted,
    TrackingWish,
    HelloAck = 0x101,
    SessionState,
    Tracking,
    InputHold,
    Views,
    Recenter,
    Floor,
    RequestIdr,
    MicAudio,
}

fn word(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn codec(b: u8) -> Result<Codec, BusError> {
    match b {
        0 => Ok(Codec::Hevc),
        1 => Ok(Codec::H264),
        _ => Err(BusError::InvalidFrame),
    }
}
fn valid_video(w: u32, h: u32, fps: u32) -> bool {
    (32..=4096).contains(&w)
        && (64..=8192).contains(&h)
        && h.is_multiple_of(2)
        && (1..=360).contains(&fps)
}
fn valid_audio(format: AudioFormat, data: &[u8]) -> bool {
    !data.is_empty()
        && data.len() <= MAX_AUDIO_BYTES
        && (format == AudioFormat::Opus || data.len().is_multiple_of(4))
}
fn valid_haptic(hand: u8, d: f32, f: f32, a: f32) -> bool {
    hand < 2
        && (0.0..=10.0).contains(&d)
        && (0.0..=20000.0).contains(&f)
        && (0.0..=1.0).contains(&a)
}
fn valid_name(name: &str) -> bool {
    (1..=128).contains(&name.len()) && !name.chars().any(char::is_control)
}

/// Total byte count, including the header, after the first 12 bytes arrive.
pub fn frame_len(header: &[u8]) -> Result<usize, BusError> {
    if header.len() < HEADER_BYTES
        || &header[..4] != b"CVRB"
        || header[4..6] != VERSION.to_le_bytes()
    {
        return Err(BusError::InvalidFrame);
    }
    let n = word(&header[8..]) as usize;
    if n > MAX_PAYLOAD {
        return Err(BusError::Capacity);
    }
    Ok(HEADER_BYTES + n)
}
fn split(frame: &[u8]) -> Result<(u16, &[u8]), BusError> {
    if frame_len(frame)? != frame.len() {
        return Err(BusError::InvalidFrame);
    }
    Ok((
        u16::from_le_bytes([frame[6], frame[7]]),
        &frame[HEADER_BYTES..],
    ))
}
impl<'a> Message<'a> {
    fn kind(&self) -> Kind {
        match self {
            Self::Hello => Kind::Hello,
            Self::HelloAck => Kind::HelloAck,
            Self::SessionState(_) => Kind::SessionState,
            Self::Tracking(_) => Kind::Tracking,
            Self::InputHold(_) => Kind::InputHold,
            Self::Views(_) => Kind::Views,
            Self::Recenter(_) => Kind::Recenter,
            Self::Floor(_) => Kind::Floor,
            Self::RequestIdr => Kind::RequestIdr,
            Self::MicAudio(_) => Kind::MicAudio,
            Self::GameAttach(_) => Kind::GameAttach,
            Self::GameDetach => Kind::GameDetach,
            Self::DecoderConfig(_) => Kind::DecoderConfig,
            Self::GameAudio { .. } => Kind::GameAudio,
            Self::Haptic { .. } => Kind::Haptic,
            Self::GameScreen(_) => Kind::GameScreen,
            Self::MicWanted(_) => Kind::MicWanted,
            Self::TrackingWish(_) => Kind::TrackingWish,
        }
    }

    /// Validates the message and returns its exact encoded wire byte length (header + payload).
    pub fn encoded_len(&self) -> Result<usize, BusError> {
        let payload = match *self {
            Self::Hello | Self::HelloAck | Self::RequestIdr | Self::GameDetach => 0,
            Self::SessionState(s)
                if !s.connected
                    || (valid_video(s.eye_w, s.eye_h, s.fps)
                        && (1..=500).contains(&s.max_bitrate_mbps)) =>
            {
                20
            }
            Self::Tracking(b)
            | Self::InputHold(b)
            | Self::Views(b)
            | Self::Recenter(b)
            | Self::DecoderConfig(b)
                if !b.is_empty() && b.len() <= MAX_PAYLOAD =>
            {
                b.len()
            }
            Self::GameScreen(b) if b.len() <= MAX_PAYLOAD => b.len(),
            Self::Floor(y) if y.is_finite() => 4,
            Self::MicAudio(b)
                if !b.is_empty() && b.len() <= MAX_AUDIO_BYTES && b.len().is_multiple_of(2) =>
            {
                b.len()
            }
            Self::GameAttach(g) if valid_video(g.eye_w, g.eye_h, g.fps) && valid_name(&g.name) => {
                13 + g.name.len()
            }
            Self::GameAudio {
                format,
                sequence: _,
                data,
            } if valid_audio(format, data) => 5 + data.len(),
            Self::Haptic {
                hand,
                duration_s,
                freq,
                amplitude,
            } if valid_haptic(hand, duration_s, freq, amplitude) => 13,
            Self::MicWanted(_) => 1,
            Self::TrackingWish(_) => 4,
            _ => return Err(BusError::InvalidFrame),
        };
        Ok(HEADER_BYTES + payload)
    }

    fn write_payload_into(&self, payload_dst: &mut [u8]) {
        match *self {
            Self::Hello | Self::HelloAck | Self::RequestIdr | Self::GameDetach => {}
            Self::SessionState(s) => {
                payload_dst[0] = s.connected.into();
                payload_dst[1] = s.focus.into();
                payload_dst[2] = s.codec as u8;
                payload_dst[3] = 0;
                payload_dst[4..8].copy_from_slice(&s.eye_w.to_le_bytes());
                payload_dst[8..12].copy_from_slice(&s.eye_h.to_le_bytes());
                payload_dst[12..16].copy_from_slice(&s.fps.to_le_bytes());
                payload_dst[16..20].copy_from_slice(&s.max_bitrate_mbps.to_le_bytes());
            }
            Self::Tracking(b)
            | Self::InputHold(b)
            | Self::Views(b)
            | Self::Recenter(b)
            | Self::DecoderConfig(b)
            | Self::GameScreen(b)
            | Self::MicAudio(b) => payload_dst.copy_from_slice(b),
            Self::Floor(y) => payload_dst.copy_from_slice(&y.to_le_bytes()),
            Self::GameAttach(g) => {
                payload_dst[0..4].copy_from_slice(&g.eye_w.to_le_bytes());
                payload_dst[4..8].copy_from_slice(&g.eye_h.to_le_bytes());
                payload_dst[8..12].copy_from_slice(&g.fps.to_le_bytes());
                payload_dst[12] = g.codec as u8;
                payload_dst[13..].copy_from_slice(g.name.as_bytes());
            }
            Self::GameAudio {
                format,
                sequence,
                data,
            } => {
                payload_dst[0..4].copy_from_slice(&sequence.to_le_bytes());
                payload_dst[4] = format as u8;
                payload_dst[5..].copy_from_slice(data);
            }
            Self::Haptic {
                hand,
                duration_s,
                freq,
                amplitude,
            } => {
                payload_dst[0] = hand;
                payload_dst[1..5].copy_from_slice(&duration_s.to_le_bytes());
                payload_dst[5..9].copy_from_slice(&freq.to_le_bytes());
                payload_dst[9..13].copy_from_slice(&amplitude.to_le_bytes());
            }
            Self::MicWanted(b) => payload_dst[0] = b.into(),
            Self::TrackingWish(v) => payload_dst.copy_from_slice(&v.to_le_bytes()),
        }
    }

    fn append_payload(&self, out: &mut Vec<u8>) {
        match *self {
            Self::Hello | Self::HelloAck | Self::RequestIdr | Self::GameDetach => {}
            Self::SessionState(_) => {
                let mut buf = [0u8; 20];
                self.write_payload_into(&mut buf);
                out.extend_from_slice(&buf);
            }
            Self::Tracking(b)
            | Self::InputHold(b)
            | Self::Views(b)
            | Self::Recenter(b)
            | Self::DecoderConfig(b)
            | Self::GameScreen(b)
            | Self::MicAudio(b) => out.extend_from_slice(b),
            Self::Floor(y) => out.extend_from_slice(&y.to_le_bytes()),
            Self::GameAttach(g) => {
                let mut fixed = [0u8; 13];
                fixed[0..4].copy_from_slice(&g.eye_w.to_le_bytes());
                fixed[4..8].copy_from_slice(&g.eye_h.to_le_bytes());
                fixed[8..12].copy_from_slice(&g.fps.to_le_bytes());
                fixed[12] = g.codec as u8;
                out.extend_from_slice(&fixed);
                out.extend_from_slice(g.name.as_bytes());
            }
            Self::GameAudio {
                format,
                sequence,
                data,
            } => {
                let mut fixed = [0u8; 5];
                fixed[0..4].copy_from_slice(&sequence.to_le_bytes());
                fixed[4] = format as u8;
                out.extend_from_slice(&fixed);
                out.extend_from_slice(data);
            }
            Self::Haptic { .. } => {
                let mut buf = [0u8; 13];
                self.write_payload_into(&mut buf);
                out.extend_from_slice(&buf);
            }
            Self::MicWanted(b) => out.push(b.into()),
            Self::TrackingWish(v) => out.extend_from_slice(&v.to_le_bytes()),
        }
    }

    /// Encodes the message directly into a caller-provided slice with zero heap allocations,
    /// returning the exact number of bytes written.
    pub fn encode_into_slice(&self, dst: &mut [u8]) -> Result<usize, BusError> {
        let total = self.encoded_len()?;
        if dst.len() < total {
            return Err(BusError::Capacity);
        }
        let header = build_header(self.kind(), total - HEADER_BYTES);
        dst[..HEADER_BYTES].copy_from_slice(&header);
        self.write_payload_into(&mut dst[HEADER_BYTES..total]);
        Ok(total)
    }

    /// Replaces the buffer contents and reuses its allocation.
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), BusError> {
        out.clear();
        let total = self.encoded_len()?;
        self.encode_validated(total, out);
        Ok(())
    }

    fn encode_validated(&self, total: usize, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(total);
        let header = build_header(self.kind(), total - HEADER_BYTES);
        out.extend_from_slice(&header);
        self.append_payload(out);
    }

    pub fn decode_host(frame: &'a [u8]) -> Result<Self, BusError> {
        let (k, b) = split(frame)?;
        let is = |kind: Kind| k == kind as u16;
        match b.len() {
            0 if is(Kind::HelloAck) => Ok(Self::HelloAck),
            0 if is(Kind::RequestIdr) => Ok(Self::RequestIdr),
            0 => Err(BusError::InvalidFrame),
            20 if is(Kind::SessionState) && b[0] <= 1 && b[1] <= 1 && b[3] == 0 => {
                let s = SessionState {
                    connected: b[0] != 0,
                    focus: b[1] != 0,
                    codec: codec(b[2])?,
                    eye_w: word(&b[4..]),
                    eye_h: word(&b[8..]),
                    fps: word(&b[12..]),
                    max_bitrate_mbps: word(&b[16..]),
                };
                if s.connected
                    && (!valid_video(s.eye_w, s.eye_h, s.fps)
                        || !(1..=500).contains(&s.max_bitrate_mbps))
                {
                    return Err(BusError::InvalidFrame);
                }
                Ok(Self::SessionState(s))
            }
            4 if is(Kind::Floor) && f32::from_bits(word(b)).is_finite() => {
                Ok(Self::Floor(f32::from_bits(word(b))))
            }
            _ if is(Kind::Tracking) => Ok(Self::Tracking(b)),
            _ if is(Kind::InputHold) => Ok(Self::InputHold(b)),
            _ if is(Kind::Views) => Ok(Self::Views(b)),
            _ if is(Kind::Recenter) => Ok(Self::Recenter(b)),
            n if is(Kind::MicAudio) && n <= MAX_AUDIO_BYTES && n.is_multiple_of(2) => {
                Ok(Self::MicAudio(b))
            }
            _ => Err(BusError::InvalidFrame),
        }
    }
}

impl GuestEvent {
    fn decode_payload(k: u16, b: &[u8]) -> Result<Self, BusError> {
        GuestEventRef::decode_payload(k, b).map(GuestEventRef::to_owned)
    }
}

fn build_header(kind: Kind, payload_len: usize) -> [u8; HEADER_BYTES] {
    let ver = VERSION.to_le_bytes();
    let k = (kind as u16).to_le_bytes();
    let n = (payload_len as u32).to_le_bytes();
    [
        b'C', b'V', b'R', b'B', ver[0], ver[1], k[0], k[1], n[0], n[1], n[2], n[3],
    ]
}

struct Outgoing {
    kind: Kind,
    bytes: Vec<u8>,
    sent: usize,
}

struct Peer {
    grant: ClientGrant,
    ready: bool,
    attached: bool,
    rx: Vec<u8>,
    events: VecDeque<GuestEvent>,
    tx: VecDeque<Outgoing>,
    spare_pool: Vec<Vec<u8>>,
}

impl Peer {
    fn take_spare_for(&mut self, min_cap: usize) -> Vec<u8> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, buf) in self.spare_pool.iter().enumerate() {
            let cap = buf.capacity();
            if cap >= min_cap && best.is_none_or(|(_, best_cap)| cap < best_cap) {
                best = Some((idx, cap));
                if cap == min_cap {
                    break;
                }
            }
        }
        if let Some((pos, _)) = best {
            self.spare_pool.swap_remove(pos)
        } else {
            self.spare_pool.pop().unwrap_or_default()
        }
    }

    fn recycle_buf(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() > 0 && self.spare_pool.len() < MAX_MESSAGES {
            buf.clear();
            self.spare_pool.push(buf);
        }
    }

    fn retain_tx(&mut self, mut keep: impl FnMut(&Outgoing) -> bool) {
        let len = self.tx.len();
        for _ in 0..len {
            if let Some(item) = self.tx.pop_front() {
                if keep(&item) {
                    self.tx.push_back(item);
                } else {
                    self.recycle_buf(item.bytes);
                }
            }
        }
    }

    // A partially transmitted frame must finish before the next header.
    fn reset(&mut self) {
        self.rx.clear();
        self.retain_tx(|p| p.sent != 0);
        let detach = self.attached
            || self
                .events
                .iter()
                .any(|e| matches!(e, GuestEvent::GameDetach));
        self.events.clear();
        if detach {
            self.events.push_back(GuestEvent::GameDetach);
        }
        self.ready = false;
        self.attached = false;
    }

    fn queue(&mut self, msg: Message<'_>) -> Result<(), BusError> {
        let kind = msg.kind();
        let total = msg.encoded_len()?;
        let mut buf = self.take_spare_for(total);
        msg.encode_validated(total, &mut buf);
        if matches!(
            kind,
            Kind::Tracking | Kind::InputHold | Kind::Views | Kind::RequestIdr
        ) && let Some(pos) = self.tx.iter().position(|p| p.sent == 0 && p.kind == kind)
            && let Some(old) = self.tx.remove(pos)
        {
            self.recycle_buf(old.bytes);
        }
        if matches!(
            msg,
            Message::SessionState(SessionState {
                connected: false,
                ..
            })
        ) {
            self.retain_tx(|p| p.sent != 0 || p.kind == Kind::HelloAck);
        }
        if self.tx.len() == MAX_MESSAGES {
            let oldest = self
                .tx
                .iter()
                .position(|p| p.sent == 0 && p.kind == Kind::MicAudio);
            if let Some(i) = oldest {
                if let Some(evicted) = self.tx.remove(i) {
                    self.recycle_buf(evicted.bytes);
                }
            } else {
                self.recycle_buf(buf);
                return Err(BusError::Capacity);
            }
        }
        self.tx.push_back(Outgoing {
            kind,
            bytes: buf,
            sent: 0,
        });
        Ok(())
    }

    fn apply_event_transition(&mut self, ev: GuestEventRef<'_>) -> Result<bool, BusError> {
        match ev {
            GuestEventRef::Hello => {
                self.reset();
                self.queue(Message::HelloAck)?;
                self.ready = true;
                return Ok(true);
            }
            _ if !self.ready => return Err(BusError::InvalidState),
            GuestEventRef::GameAttach { .. } if !self.attached => {
                self.attached = true;
                return Ok(true);
            }
            GuestEventRef::GameAttach { .. } => return Err(BusError::InvalidState),
            _ if !self.attached => return Err(BusError::InvalidState),
            GuestEventRef::GameDetach => {
                self.events.retain(|e| {
                    matches!(
                        e,
                        GuestEvent::Hello | GuestEvent::GameAttach(_) | GuestEvent::GameDetach
                    )
                });
                self.retain_tx(|p| {
                    p.sent != 0 || matches!(p.kind, Kind::SessionState | Kind::HelloAck)
                });
                self.attached = false;
                return Ok(true);
            }
            _ => {}
        }
        Ok(false)
    }

    fn receive(&mut self, event: GuestEvent) -> Result<(), BusError> {
        let ev_ref = match &event {
            GuestEvent::Hello => GuestEventRef::Hello,
            GuestEvent::GameAttach(g) => GuestEventRef::GameAttach {
                name: &g.name,
                eye_w: g.eye_w,
                eye_h: g.eye_h,
                fps: g.fps,
                codec: g.codec,
            },
            GuestEvent::GameDetach => GuestEventRef::GameDetach,
            GuestEvent::DecoderConfig(b) => GuestEventRef::DecoderConfig(b),
            GuestEvent::GameAudio {
                format,
                sequence,
                data,
            } => GuestEventRef::GameAudio {
                format: *format,
                sequence: *sequence,
                data,
            },
            GuestEvent::Haptic {
                hand,
                duration_s,
                freq,
                amplitude,
            } => GuestEventRef::Haptic {
                hand: *hand,
                duration_s: *duration_s,
                freq: *freq,
                amplitude: *amplitude,
            },
            GuestEvent::GameScreen(b) => GuestEventRef::GameScreen(b),
            GuestEvent::MicWanted(v) => GuestEventRef::MicWanted(*v),
            GuestEvent::TrackingWish(v) => GuestEventRef::TrackingWish(*v),
        };
        let _ = self.apply_event_transition(ev_ref)?;
        if self.events.len() == MAX_MESSAGES {
            if let Some(i) = self
                .events
                .iter()
                .position(|e| matches!(e, GuestEvent::GameAudio { .. }))
            {
                self.events.remove(i);
            } else if matches!(event, GuestEvent::GameAudio { .. }) {
                return Ok(());
            } else {
                return Err(BusError::Capacity);
            }
        }
        self.events.push_back(event);
        Ok(())
    }

    fn push(&mut self, mut input: &[u8]) -> Result<(), BusError> {
        // Fast path: when no partial frame is buffered in `self.rx`, decode complete frames
        // directly from `input` with zero copy and zero `self.rx` heap allocation.
        if self.rx.is_empty() {
            while input.len() >= HEADER_BYTES {
                let flen = frame_len(input)?;
                if input.len() < flen {
                    break;
                }
                let kind = u16::from_le_bytes([input[6], input[7]]);
                let event = GuestEvent::decode_payload(kind, &input[HEADER_BYTES..flen])?;
                input = &input[flen..];
                self.receive(event)?;
            }
            if input.is_empty() {
                return Ok(());
            }
        }
        while !input.is_empty() {
            let need = if self.rx.len() < HEADER_BYTES {
                HEADER_BYTES
            } else {
                frame_len(&self.rx)?
            };
            let n = (need - self.rx.len()).min(input.len());
            self.rx.extend_from_slice(&input[..n]);
            input = &input[n..];
            if self.rx.len() >= HEADER_BYTES && self.rx.len() == frame_len(&self.rx)? {
                let kind = u16::from_le_bytes([self.rx[6], self.rx[7]]);
                let event = GuestEvent::decode_payload(kind, &self.rx[HEADER_BYTES..])?;
                self.rx.clear();
                self.receive(event)?;
            }
        }
        Ok(())
    }

    fn push_with(
        &mut self,
        mut input: &[u8],
        on_event: &mut impl FnMut(GuestEventRef<'_>),
    ) -> Result<(), BusError> {
        if self.rx.is_empty() {
            while input.len() >= HEADER_BYTES {
                let flen = frame_len(input)?;
                if input.len() < flen {
                    break;
                }
                let kind = u16::from_le_bytes([input[6], input[7]]);
                let ev = GuestEventRef::decode_payload(kind, &input[HEADER_BYTES..flen])?;
                input = &input[flen..];
                let _ = self.apply_event_transition(ev)?;
                on_event(ev);
            }
            if input.is_empty() {
                return Ok(());
            }
        }
        while !input.is_empty() {
            let need = if self.rx.len() < HEADER_BYTES {
                HEADER_BYTES
            } else {
                frame_len(&self.rx)?
            };
            let n = (need - self.rx.len()).min(input.len());
            self.rx.extend_from_slice(&input[..n]);
            input = &input[n..];
            if self.rx.len() >= HEADER_BYTES && self.rx.len() == frame_len(&self.rx)? {
                let mut rx_buf = core::mem::take(&mut self.rx);
                let kind = u16::from_le_bytes([rx_buf[6], rx_buf[7]]);
                let res = match GuestEventRef::decode_payload(kind, &rx_buf[HEADER_BYTES..]) {
                    Ok(ev) => match self.apply_event_transition(ev) {
                        Ok(_) => {
                            on_event(ev);
                            Ok(())
                        }
                        Err(e) => Err(e),
                    },
                    Err(e) => Err(e),
                };
                rx_buf.clear();
                self.rx = rx_buf;
                res?;
            }
        }
        Ok(())
    }
}

/// The host registers grants from its GPU service. No frame chooses a grant.
#[derive(Default)]
pub struct VrBus {
    peers: Vec<Peer>,
}
impl VrBus {
    pub const fn new() -> Self {
        Self { peers: Vec::new() }
    }
    /// Pre-allocates peer table capacity so client registration avoids reallocating in hot paths.
    pub fn reserve_clients(&mut self, cap: usize) {
        self.peers
            .reserve(cap.min(MAX_CLIENTS).saturating_sub(self.peers.len()));
    }
    fn peer(&mut self, grant: ClientGrant) -> Result<&mut Peer, BusError> {
        self.peers
            .iter_mut()
            .find(|c| c.grant == grant)
            .ok_or(BusError::UnknownClient)
    }
    pub fn register_client(&mut self, grant: ClientGrant) -> Result<(), BusError> {
        if grant.service_generation == 0
            || !(1..u64::from(HOST_CARD_GEN)).contains(&grant.client_generation)
        {
            return Err(BusError::UnknownClient);
        }
        if self
            .peers
            .iter()
            .any(|c| c.grant.client_generation == grant.client_generation)
        {
            return Err(BusError::DuplicateClient);
        }
        if self.peers.len() >= MAX_CLIENTS {
            return Err(BusError::Capacity);
        }
        self.peers.push(Peer {
            grant,
            ready: false,
            attached: false,
            rx: Vec::new(),
            events: VecDeque::with_capacity(MAX_MESSAGES),
            tx: VecDeque::with_capacity(MAX_MESSAGES),
            spare_pool: Vec::with_capacity(MAX_MESSAGES),
        });
        Ok(())
    }
    pub fn close_client(&mut self, grant: ClientGrant) {
        self.peers.retain(|c| c.grant != grant)
    }
    pub fn is_attached(&self, grant: ClientGrant) -> bool {
        self.peers.iter().any(|c| c.grant == grant && c.attached)
    }
    /// A frame error cancels this attachment. A fresh Hello starts a new session.
    pub fn push_guest_rx(&mut self, grant: ClientGrant, bytes: &[u8]) -> Result<(), BusError> {
        let c = self.peer(grant)?;
        c.push(bytes).inspect_err(|_| c.reset())
    }
    /// Decodes incoming guest VR bus frames straight into `on_event` as zero-copy
    /// [`GuestEventRef`] values without queuing heap-allocated payload copies.
    pub fn push_guest_rx_with(
        &mut self,
        grant: ClientGrant,
        bytes: &[u8],
        mut on_event: impl FnMut(GuestEventRef<'_>),
    ) -> Result<(), BusError> {
        let c = self.peer(grant)?;
        c.push_with(bytes, &mut on_event).inspect_err(|_| c.reset())
    }
    pub fn pop_event(&mut self, grant: ClientGrant) -> Option<GuestEvent> {
        self.peer(grant).ok()?.events.pop_front()
    }
    pub fn send(&mut self, grant: ClientGrant, msg: Message<'_>) -> Result<(), BusError> {
        let c = self.peer(grant)?;
        if !c.ready || (msg.kind() as u16) <= Kind::HelloAck as u16 {
            return Err(BusError::InvalidState);
        }
        c.queue(msg)
    }
    pub fn has_guest_tx(&self, grant: ClientGrant) -> bool {
        self.peers
            .iter()
            .any(|c| c.grant == grant && !c.tx.is_empty())
    }
    pub fn has_any_guest_tx(&self) -> bool {
        self.peers.iter().any(|c| !c.tx.is_empty())
    }
    pub fn drain_guest_tx_into(&mut self, grant: ClientGrant, dst: &mut [u8]) -> usize {
        let Ok(c) = self.peer(grant) else { return 0 };
        let mut used = 0;
        while used < dst.len() {
            let Some(p) = c.tx.front_mut() else { break };
            let n = (dst.len() - used).min(p.bytes.len() - p.sent);
            dst[used..used + n].copy_from_slice(&p.bytes[p.sent..p.sent + n]);
            p.sent += n;
            used += n;
            if p.sent == p.bytes.len()
                && let Some(done) = c.tx.pop_front()
            {
                c.recycle_buf(done.bytes);
            }
        }
        used
    }
}
