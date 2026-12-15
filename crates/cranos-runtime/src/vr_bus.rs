//! Opt-in guest VR control channel. CVRB v1 carries tracking independently
//! of the synchronous GPU queue. The transport supplies the client grant.
//! The little-endian header is "CVRB", version u16, kind u16, length u32.
//! Only the host handles pairing and network packets.
use crate::gpu_service::{ClientGrant, HOST_NVENC_GEN_MIN};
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

    /// Replaces the buffer contents and reuses its allocation.
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), BusError> {
        out.clear();
        out.extend_from_slice(b"CVRB");
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(self.kind() as u16).to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        match *self {
            Self::Hello | Self::HelloAck | Self::RequestIdr | Self::GameDetach => {}
            Self::SessionState(s)
                if !s.connected
                    || (valid_video(s.eye_w, s.eye_h, s.fps)
                        && (1..=500).contains(&s.max_bitrate_mbps)) =>
            {
                out.extend_from_slice(&[s.connected.into(), s.focus.into(), s.codec as u8, 0]);
                for v in [s.eye_w, s.eye_h, s.fps, s.max_bitrate_mbps] {
                    out.extend_from_slice(&v.to_le_bytes())
                }
            }
            Self::Tracking(b)
            | Self::InputHold(b)
            | Self::Views(b)
            | Self::Recenter(b)
            | Self::DecoderConfig(b)
                if !b.is_empty() && b.len() <= MAX_PAYLOAD =>
            {
                out.extend_from_slice(b)
            }
            Self::GameScreen(b) if b.len() <= MAX_PAYLOAD => out.extend_from_slice(b),
            Self::Floor(y) if y.is_finite() => out.extend_from_slice(&y.to_le_bytes()),
            Self::MicAudio(b)
                if !b.is_empty() && b.len() <= MAX_AUDIO_BYTES && b.len().is_multiple_of(2) =>
            {
                out.extend_from_slice(b)
            }
            Self::GameAttach(g) if valid_video(g.eye_w, g.eye_h, g.fps) && valid_name(&g.name) => {
                for v in [g.eye_w, g.eye_h, g.fps] {
                    out.extend_from_slice(&v.to_le_bytes())
                }
                out.push(g.codec as u8);
                out.extend_from_slice(g.name.as_bytes());
            }
            Self::GameAudio {
                format,
                sequence,
                data,
            } if valid_audio(format, data) => {
                out.extend_from_slice(&sequence.to_le_bytes());
                out.push(format as u8);
                out.extend_from_slice(data);
            }
            Self::Haptic {
                hand,
                duration_s,
                freq,
                amplitude,
            } if valid_haptic(hand, duration_s, freq, amplitude) => {
                out.push(hand);
                for v in [duration_s, freq, amplitude] {
                    out.extend_from_slice(&v.to_le_bytes())
                }
            }
            Self::MicWanted(b) => out.push(b.into()),
            Self::TrackingWish(v) => out.extend_from_slice(&v.to_le_bytes()),
            _ => {
                out.clear();
                return Err(BusError::InvalidFrame);
            }
        }
        let n = (out.len() - HEADER_BYTES) as u32;
        out[8..12].copy_from_slice(&n.to_le_bytes());
        Ok(())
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
    fn decode(frame: &[u8]) -> Result<Self, BusError> {
        let (k, b) = split(frame)?;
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
                Ok(Self::GameAttach(GameAttach {
                    name: name.into(),
                    eye_w,
                    eye_h,
                    fps,
                    codec: codec(b[12])?,
                }))
            }
            n if is(Kind::DecoderConfig) && n > 0 => Ok(Self::DecoderConfig(b.to_vec())),
            _ if is(Kind::GameScreen) => Ok(Self::GameScreen(b.to_vec())),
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
                    data: b[5..].to_vec(),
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
    spare: Vec<u8>,
}

impl Peer {
    // A partially transmitted frame must finish before the next header.
    fn reset(&mut self) {
        self.rx.clear();
        self.tx.retain(|p| p.sent != 0);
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
        msg.encode(&mut self.spare)?;
        let mut recycle = Vec::new();
        if matches!(
            kind,
            Kind::Tracking | Kind::InputHold | Kind::Views | Kind::RequestIdr
        ) && let Some(pos) = self.tx.iter().position(|p| p.sent == 0 && p.kind == kind)
        {
            recycle = self.tx.remove(pos).unwrap().bytes;
        }
        if matches!(
            msg,
            Message::SessionState(SessionState {
                connected: false,
                ..
            })
        ) {
            self.tx.retain(|p| p.sent != 0 || p.kind == Kind::HelloAck);
        }
        if self.tx.len() == MAX_MESSAGES {
            let oldest = self
                .tx
                .iter()
                .position(|p| p.sent == 0 && p.kind == Kind::MicAudio);
            if let Some(i) = oldest {
                self.tx.remove(i);
            } else {
                return Err(BusError::Capacity);
            }
        }
        self.tx.push_back(Outgoing {
            kind,
            bytes: core::mem::replace(&mut self.spare, recycle),
            sent: 0,
        });
        Ok(())
    }

    fn receive(&mut self, event: GuestEvent) -> Result<(), BusError> {
        match event {
            GuestEvent::Hello => {
                self.reset();
                self.queue(Message::HelloAck)?;
                self.ready = true;
            }
            _ if !self.ready => return Err(BusError::InvalidState),
            GuestEvent::GameAttach(_) if !self.attached => self.attached = true,
            GuestEvent::GameAttach(_) => return Err(BusError::InvalidState),
            _ if !self.attached => return Err(BusError::InvalidState),
            GuestEvent::GameDetach => {
                self.events.retain(|e| {
                    matches!(
                        e,
                        GuestEvent::Hello | GuestEvent::GameAttach(_) | GuestEvent::GameDetach
                    )
                });
                self.tx.retain(|p| {
                    p.sent != 0 || matches!(p.kind, Kind::SessionState | Kind::HelloAck)
                });
            }
            _ => {}
        }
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
        if matches!(event, GuestEvent::GameDetach) {
            self.attached = false;
        }
        self.events.push_back(event);
        Ok(())
    }

    fn push(&mut self, mut input: &[u8]) -> Result<(), BusError> {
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
                let event = GuestEvent::decode(&self.rx)?;
                self.rx.clear();
                self.receive(event)?;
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
    fn peer(&mut self, grant: ClientGrant) -> Result<&mut Peer, BusError> {
        self.peers
            .iter_mut()
            .find(|c| c.grant == grant)
            .ok_or(BusError::UnknownClient)
    }
    pub fn register_client(&mut self, grant: ClientGrant) -> Result<(), BusError> {
        if grant.service_generation == 0
            || !(1..u64::from(HOST_NVENC_GEN_MIN)).contains(&grant.client_generation)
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
            events: VecDeque::new(),
            tx: VecDeque::new(),
            spare: Vec::new(),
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
            if p.sent == p.bytes.len() {
                c.spare = c.tx.pop_front().unwrap().bytes;
            }
        }
        used
    }
}
