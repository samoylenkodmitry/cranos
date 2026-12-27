#![forbid(unsafe_code)]
//! Pure `no_std` + `alloc` CranDesk v1 wire protocol, peer-gossip discovery, postcard
//! control/input codec, and dirty-tile LZ4 reassembler/decoder for bare-metal CranOS.
//!
//! Wire-compatible byte-for-byte with `crandesk-proto` v1 (`CRDK`) so CranOS natively
//! discovers, authenticates, views (`CodecMode::Tiles`), and controls macOS, Linux,
//! Android (standalone & ADB shell host), and iOS (ReplayKit + BT HID) targets with zero
//! Linux VM or hardware video decoder requirement.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

pub const CRANDESK_PORT: u16 = 9970;
pub const MAGIC: [u8; 4] = *b"CRDK";
pub const PROTOCOL_VERSION: u16 = 1;
pub const PREAMBLE_LEN: usize = 6;

// Discovery packet kinds (`crandesk-proto::discovery`).
pub const KIND_DISC_QUERY: u8 = 1;
pub const KIND_DISC_ANSWER: u8 = 2;
pub const KIND_DISC_PEERS_QUERY: u8 = 3;
pub const KIND_DISC_PEERS_ANSWER: u8 = 4;
pub const QUERY_LEN: usize = 224;
pub const MAX_NAME: usize = 40;
pub const MAX_CANDIDATES: usize = 8;
pub const MAX_PEER_HINTS: usize = 24;

// Sealed UDP datagram payload kinds (`crandesk-proto::wire`).
pub const KIND_PROBE: u8 = 0x10;
pub const KIND_PROBE_ACK: u8 = 0x11;
pub const KIND_INPUT: u8 = 0x12;
pub const KIND_CURSOR: u8 = 0x13;
pub const KIND_TILE: u8 = 0x14;
pub const KIND_VIDEO: u8 = 0x15;
pub const KIND_FEEDBACK: u8 = 0x16;

pub const PROBE_LEN: usize = 24;
pub const PROBE_ACK_LEN: usize = 32;
pub const CURSOR_POS_LEN: usize = 32;
pub const TILE_HEADER_LEN: usize = 48;
pub const FEEDBACK_LEN: usize = 8;

pub const TILE_FLAG_FRAME_END: u8 = 1 << 0;
pub const TILE_FLAG_KEYFRAME: u8 = 1 << 1;
pub const TILE_FLAG_CURSOR_BAKED: u8 = 1 << 2;

// Capability bits (`crandesk-proto::caps`).
pub const CAP_HOST: u32 = 1 << 0;
pub const CAP_VIEWER: u32 = 1 << 1;
pub const CAP_TILES: u32 = 1 << 2;
pub const CAP_CURSOR: u32 = 1 << 5;
pub const CAP_INPUT: u32 = 1 << 6;
pub const CRANOS_CAPS: u32 = CAP_HOST | CAP_VIEWER | CAP_TILES | CAP_CURSOR | CAP_INPUT;

// Maximum dimensions accepted by bare-metal CranOS tile viewer (bounds kernel heap).
pub const MAX_FRAME_WIDTH: u32 = 3840;
pub const MAX_FRAME_HEIGHT: u32 = 2560;
const MAX_TILE_PAYLOAD_BYTES: usize = 2 * 1024 * 1024;
const MAX_PARTIAL_TILES: usize = 256;

/// Handshake TCP preamble (`"CRDK"` + version `1u16` LE).
pub const fn make_preamble() -> [u8; PREAMBLE_LEN] {
    [
        MAGIC[0],
        MAGIC[1],
        MAGIC[2],
        MAGIC[3],
        (PROTOCOL_VERSION & 0xFF) as u8,
        (PROTOCOL_VERSION >> 8) as u8,
    ]
}

pub fn validate_preamble(bytes: &[u8]) -> Result<(), &'static str> {
    if bytes.len() < PREAMBLE_LEN || bytes[0..4] != MAGIC {
        return Err("not a CranDesk peer");
    }
    let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
    if ver != PROTOCOL_VERSION {
        return Err("CranDesk protocol version mismatch");
    }
    Ok(())
}

// ============================================================================
// Discovery + Cross-Subnet / Tailscale Peer Gossip (`CRDK` UDP :9970)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PathKind {
    Thunderbolt = 0,
    Lan = 1,
    Wifi = 2,
    Tailscale = 3,
    Other = 4,
}

impl PathKind {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Thunderbolt,
            1 => Self::Lan,
            2 => Self::Wifi,
            3 => Self::Tailscale,
            _ => Self::Other,
        }
    }

    pub fn classify_ipv4(ip: [u8; 4]) -> Self {
        if ip[0] == 100 && (64..=127).contains(&ip[1]) {
            Self::Tailscale
        } else if ip[0] == 169 && ip[1] == 254 {
            Self::Thunderbolt
        } else if ip[0] == 10
            || (ip[0] == 172 && (16..=31).contains(&ip[1]))
            || (ip[0] == 192 && ip[1] == 168)
        {
            Self::Lan
        } else {
            Self::Other
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Thunderbolt => "TB",
            Self::Lan => "LAN",
            Self::Wifi => "Wi-Fi",
            Self::Tailscale => "TS",
            Self::Other => "IP",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidateV4 {
    pub ip: [u8; 4],
    pub port: u16,
    pub kind: PathKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveryAnswer {
    pub port: u16,
    pub fingerprint: [u8; 8],
    pub caps: u32,
    pub name: String,
    pub candidates_v4: Vec<CandidateV4>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerHintV4 {
    pub ip: [u8; 4],
    pub port: u16,
}

pub fn encode_discovery_query(nonce: u64) -> [u8; QUERY_LEN] {
    let mut buf = [0u8; QUERY_LEN];
    buf[0..4].copy_from_slice(&MAGIC);
    buf[4] = KIND_DISC_QUERY;
    buf[5..7].copy_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    buf[7..15].copy_from_slice(&nonce.to_le_bytes());
    buf
}

pub fn encode_peers_query(nonce: u64) -> [u8; QUERY_LEN] {
    let mut buf = [0u8; QUERY_LEN];
    buf[0..4].copy_from_slice(&MAGIC);
    buf[4] = KIND_DISC_PEERS_QUERY;
    buf[5..7].copy_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    buf[7..15].copy_from_slice(&nonce.to_le_bytes());
    buf
}

/// Encodes `KIND_DISC_ANSWER` directly into caller buffer `out` with zero heap allocations once
/// `out` has capacity.
pub fn encode_discovery_answer_into(
    nonce: u64,
    local_ip: [u8; 4],
    port: u16,
    fingerprint: [u8; 8],
    name: &str,
    out: &mut Vec<u8>,
) {
    let name_bytes = &name.as_bytes()[..name.len().min(MAX_NAME)];
    out.clear();
    out.reserve(38 + name_bytes.len());
    let mut hdr = [0u8; 30];
    hdr[0..4].copy_from_slice(&MAGIC);
    hdr[4] = KIND_DISC_ANSWER;
    hdr[5..7].copy_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    hdr[7..15].copy_from_slice(&nonce.to_le_bytes());
    hdr[15..17].copy_from_slice(&port.to_le_bytes());
    hdr[17..25].copy_from_slice(&fingerprint);
    hdr[25..29].copy_from_slice(&CRANOS_CAPS.to_le_bytes());
    hdr[29] = name_bytes.len() as u8;
    out.extend_from_slice(&hdr);
    out.extend_from_slice(name_bytes);
    let mut tail = [0u8; 8];
    tail[0] = 1;
    tail[1] = PathKind::Lan as u8;
    tail[2..4].copy_from_slice(&port.to_le_bytes());
    tail[4] = 4;
    tail[5..8].copy_from_slice(&local_ip[0..3]);
    out.extend_from_slice(&tail);
    out.push(local_ip[3]);
}

pub fn encode_discovery_answer(
    nonce: u64,
    local_ip: [u8; 4],
    port: u16,
    fingerprint: [u8; 8],
    name: &str,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    encode_discovery_answer_into(nonce, local_ip, port, fingerprint, name, &mut out);
    out
}

/// Decodes a `KIND_DISC_ANSWER` packet directly into `out`, reusing existing `name` and
/// `candidates_v4` capacities for zero steady-state allocations.
pub fn decode_discovery_answer_into(
    bytes: &[u8],
    expected_nonce: u64,
    out: &mut DiscoveryAnswer,
) -> bool {
    if bytes.len() < 31 || bytes[0..4] != MAGIC || bytes[4] != KIND_DISC_ANSWER {
        return false;
    }
    let Ok(nonce_arr) = bytes[7..15].try_into() else {
        return false;
    };
    let nonce = u64::from_le_bytes(nonce_arr);
    if expected_nonce != 0 && nonce != expected_nonce {
        return false;
    }
    let port = u16::from_le_bytes([bytes[15], bytes[16]]);
    let Ok(fingerprint) = bytes[17..25].try_into() else {
        return false;
    };
    let Ok(caps_arr) = bytes[25..29].try_into() else {
        return false;
    };
    let caps = u32::from_le_bytes(caps_arr);
    let name_len = bytes[29] as usize;
    if name_len > MAX_NAME || 30 + name_len > bytes.len() {
        return false;
    }
    let Ok(name) = core::str::from_utf8(&bytes[30..30 + name_len]) else {
        return false;
    };
    out.port = port;
    out.fingerprint = fingerprint;
    out.caps = caps;
    out.name.clear();
    out.name.push_str(name);
    out.candidates_v4.clear();

    let mut at = 30 + name_len;
    if at < bytes.len() {
        let count = (bytes[at] as usize).min(MAX_CANDIDATES);
        at += 1;
        for _ in 0..count {
            if at + 4 > bytes.len() {
                break;
            }
            let kind = PathKind::from_u8(bytes[at]);
            let cport = u16::from_le_bytes([bytes[at + 1], bytes[at + 2]]);
            let fam = bytes[at + 3];
            at += 4;
            match fam {
                4 => {
                    if at + 4 > bytes.len() {
                        break;
                    }
                    let ip = [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]];
                    at += 4;
                    if ip[0] != 127 && ip != [0, 0, 0, 0] {
                        out.candidates_v4.push(CandidateV4 {
                            ip,
                            port: cport,
                            kind,
                        });
                    }
                }
                6 => {
                    if at + 16 > bytes.len() {
                        break;
                    }
                    at += 16;
                }
                _ => break,
            }
        }
    }
    true
}

pub fn decode_discovery_answer(bytes: &[u8], expected_nonce: u64) -> Option<DiscoveryAnswer> {
    let mut out = DiscoveryAnswer {
        port: 0,
        fingerprint: [0; 8],
        caps: 0,
        name: String::new(),
        candidates_v4: Vec::with_capacity(4),
    };
    decode_discovery_answer_into(bytes, expected_nonce, &mut out).then_some(out)
}

/// Decodes `KIND_DISC_PEERS_ANSWER` into caller vector `out` with zero heap allocations once `out`
/// has capacity.
pub fn decode_peers_answer_into(
    bytes: &[u8],
    expected_nonce: u64,
    out: &mut Vec<PeerHintV4>,
) -> bool {
    if bytes.len() < 16 || bytes[0..4] != MAGIC || bytes[4] != KIND_DISC_PEERS_ANSWER {
        return false;
    }
    let Ok(nonce_arr) = bytes[7..15].try_into() else {
        return false;
    };
    let nonce = u64::from_le_bytes(nonce_arr);
    if expected_nonce != 0 && nonce != expected_nonce {
        return false;
    }
    out.clear();
    let count = (bytes[15] as usize).min(MAX_PEER_HINTS);
    let mut at = 16;
    for _ in 0..count {
        if at + 3 > bytes.len() {
            break;
        }
        let fam = bytes[at];
        let port = u16::from_le_bytes([bytes[at + 1], bytes[at + 2]]);
        at += 3;
        match fam {
            4 => {
                if at + 4 > bytes.len() {
                    break;
                }
                let ip = [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]];
                at += 4;
                if ip[0] != 127 && ip != [0, 0, 0, 0] {
                    out.push(PeerHintV4 { ip, port });
                }
            }
            6 => {
                if at + 16 > bytes.len() {
                    break;
                }
                at += 16;
            }
            _ => break,
        }
    }
    true
}

pub fn decode_peers_answer(bytes: &[u8], expected_nonce: u64) -> Option<Vec<PeerHintV4>> {
    let mut out = Vec::with_capacity(4);
    decode_peers_answer_into(bytes, expected_nonce, &mut out).then_some(out)
}

// ============================================================================
// Postcard Varint Helpers + `ControlMsg` / `InputAction` Wire Codec
// ============================================================================

fn push_varint_u64(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn push_varint_u32(out: &mut Vec<u8>, v: u32) {
    push_varint_u64(out, v as u64);
}

fn push_varint_u16(out: &mut Vec<u8>, v: u16) {
    push_varint_u64(out, v as u64);
}

fn push_varint_i32(out: &mut Vec<u8>, v: i32) {
    let zz = ((v << 1) ^ (v >> 31)) as u32;
    push_varint_u32(out, zz);
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_varint_u64(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

struct PostcardReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PostcardReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_u8(&mut self) -> Option<u8> {
        let b = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn read_bool(&mut self) -> Option<bool> {
        match self.read_u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn read_bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let sl = self.buf.get(self.pos..end)?;
        self.pos = end;
        Some(sl)
    }

    fn read_varint_u64(&mut self) -> Option<u64> {
        let mut out = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.read_u8()?;
            out |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Some(out);
            }
            shift += 7;
        }
        None
    }

    fn read_varint_u32(&mut self) -> Option<u32> {
        u32::try_from(self.read_varint_u64()?).ok()
    }

    fn read_varint_u16(&mut self) -> Option<u16> {
        u16::try_from(self.read_varint_u64()?).ok()
    }

    fn read_str(&mut self) -> Option<String> {
        let len = usize::try_from(self.read_varint_u64()?).ok()?;
        let bytes = self.read_bytes(len)?;
        core::str::from_utf8(bytes).ok().map(String::from)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CodecMode {
    Auto = 0,
    Tiles = 1,
    H264 = 2,
    Hevc = 3,
}

impl CodecMode {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Auto),
            1 => Some(Self::Tiles),
            2 => Some(Self::H264),
            3 => Some(Self::Hevc),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayInfo {
    pub index: u8,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub refresh_hz: u32,
    pub scale_milli: u32,
    pub primary: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MouseButton {
    Left = 0,
    Right = 1,
    Middle = 2,
    Back = 3,
    Forward = 4,
}

/// Wire key variants matching `crandesk_proto::message::Key` enum order (`0..=36`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireKey {
    Char(u8),
    Enter,
    Escape,
    Backspace,
    Tab,
    Space,
    Delete,
    Home,
    End,
    PageUp,
    PageDown,
    Left,
    Right,
    Up,
    Down,
    ShiftLeft,
    ShiftRight,
    ControlLeft,
    ControlRight,
    AltLeft,
    AltRight,
    MetaLeft,
    MetaRight,
    CapsLock,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    Raw(u32),
}

impl WireKey {
    fn encode_postcard(self, out: &mut Vec<u8>) {
        match self {
            Self::Char(c) => {
                push_varint_u32(out, 0);
                out.push(c);
            }
            Self::Enter => push_varint_u32(out, 1),
            Self::Escape => push_varint_u32(out, 2),
            Self::Backspace => push_varint_u32(out, 3),
            Self::Tab => push_varint_u32(out, 4),
            Self::Space => push_varint_u32(out, 5),
            Self::Delete => push_varint_u32(out, 6),
            Self::Home => push_varint_u32(out, 7),
            Self::End => push_varint_u32(out, 8),
            Self::PageUp => push_varint_u32(out, 9),
            Self::PageDown => push_varint_u32(out, 10),
            Self::Left => push_varint_u32(out, 11),
            Self::Right => push_varint_u32(out, 12),
            Self::Up => push_varint_u32(out, 13),
            Self::Down => push_varint_u32(out, 14),
            Self::ShiftLeft => push_varint_u32(out, 15),
            Self::ShiftRight => push_varint_u32(out, 16),
            Self::ControlLeft => push_varint_u32(out, 17),
            Self::ControlRight => push_varint_u32(out, 18),
            Self::AltLeft => push_varint_u32(out, 19),
            Self::AltRight => push_varint_u32(out, 20),
            Self::MetaLeft => push_varint_u32(out, 21),
            Self::MetaRight => push_varint_u32(out, 22),
            Self::CapsLock => push_varint_u32(out, 23),
            Self::F1 => push_varint_u32(out, 24),
            Self::F2 => push_varint_u32(out, 25),
            Self::F3 => push_varint_u32(out, 26),
            Self::F4 => push_varint_u32(out, 27),
            Self::F5 => push_varint_u32(out, 28),
            Self::F6 => push_varint_u32(out, 29),
            Self::F7 => push_varint_u32(out, 30),
            Self::F8 => push_varint_u32(out, 31),
            Self::F9 => push_varint_u32(out, 32),
            Self::F10 => push_varint_u32(out, 33),
            Self::F11 => push_varint_u32(out, 34),
            Self::F12 => push_varint_u32(out, 35),
            Self::Raw(code) => {
                push_varint_u32(out, 36);
                push_varint_u32(out, code);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum InputAction {
    PointerMoveAbs {
        x: f32,
        y: f32,
    },
    PointerMoveRel {
        dx: i32,
        dy: i32,
    },
    PointerButton {
        button: MouseButton,
        pressed: bool,
        x: f32,
        y: f32,
    },
    Scroll {
        dx: f32,
        dy: f32,
    },
    Key {
        key: WireKey,
        pressed: bool,
        modifiers: u8,
    },
    Text {
        text: String,
    },
    PointerDragStart {
        button: MouseButton,
        x: f32,
        y: f32,
    },
}

impl InputAction {
    pub fn encode_postcard(&self, out: &mut Vec<u8>) {
        match self {
            Self::PointerMoveAbs { x, y } => {
                push_varint_u32(out, 0);
                out.extend_from_slice(&x.to_le_bytes());
                out.extend_from_slice(&y.to_le_bytes());
            }
            Self::PointerMoveRel { dx, dy } => {
                push_varint_u32(out, 1);
                push_varint_i32(out, *dx);
                push_varint_i32(out, *dy);
            }
            Self::PointerButton {
                button,
                pressed,
                x,
                y,
            } => {
                push_varint_u32(out, 2);
                push_varint_u32(out, *button as u32);
                out.push(u8::from(*pressed));
                out.extend_from_slice(&x.to_le_bytes());
                out.extend_from_slice(&y.to_le_bytes());
            }
            Self::Scroll { dx, dy } => {
                push_varint_u32(out, 3);
                out.extend_from_slice(&dx.to_le_bytes());
                out.extend_from_slice(&dy.to_le_bytes());
            }
            Self::Key {
                key,
                pressed,
                modifiers,
            } => {
                push_varint_u32(out, 4);
                key.encode_postcard(out);
                out.push(u8::from(*pressed));
                out.push(*modifiers);
            }
            Self::Text { text } => {
                push_varint_u32(out, 5);
                push_str(out, text);
            }
            Self::PointerDragStart { button, x, y } => {
                push_varint_u32(out, 6);
                push_varint_u32(out, *button as u32);
                out.extend_from_slice(&x.to_le_bytes());
                out.extend_from_slice(&y.to_le_bytes());
            }
        }
    }
}

/// Encodes `ControlMsg::ClientHello` directly into `out` with zero allocations once `out` has capacity.
#[expect(clippy::too_many_arguments)]
pub fn encode_client_hello_into(
    client_name: &str,
    caps: u32,
    candidates: &[CandidateV4],
    preferred_codec: CodecMode,
    max_fps: u32,
    bitrate_bps: u64,
    client_nonce: &[u8; 32],
    out: &mut Vec<u8>,
) {
    out.clear();
    out.reserve(64 + client_name.len() + candidates.len() * 12);
    push_varint_u32(out, 0); // ControlMsg::ClientHello
    push_str(out, client_name);
    push_varint_u32(out, caps);
    push_varint_u64(out, candidates.len() as u64);
    for c in candidates {
        push_varint_u32(out, 0); // IpAddr::V4
        out.extend_from_slice(&c.ip);
        push_varint_u16(out, c.port);
        push_varint_u32(out, c.kind as u32);
    }
    push_varint_u32(out, preferred_codec as u32);
    push_varint_u32(out, max_fps);
    push_varint_u64(out, bitrate_bps);
    out.extend_from_slice(client_nonce);
}

/// Encodes `ControlMsg::ClientHello` matching `crandesk-proto` postcard layout.
pub fn encode_client_hello(
    client_name: &str,
    caps: u32,
    candidates: &[CandidateV4],
    preferred_codec: CodecMode,
    max_fps: u32,
    bitrate_bps: u64,
    client_nonce: &[u8; 32],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(96);
    encode_client_hello_into(
        client_name,
        caps,
        candidates,
        preferred_codec,
        max_fps,
        bitrate_bps,
        client_nonce,
        &mut out,
    );
    out
}

pub fn encode_request_keyframe() -> Vec<u8> {
    vec![7u8] // ControlMsg::RequestKeyFrame
}

/// Encodes `ControlMsg::ReliableInput` directly into `out` without allocating once `out` has capacity.
pub fn encode_reliable_input_into(
    seq: u32,
    t_input_ns: u64,
    action: &InputAction,
    out: &mut Vec<u8>,
) {
    out.clear();
    out.reserve(32);
    push_varint_u32(out, 9);
    push_varint_u32(out, seq);
    push_varint_u64(out, t_input_ns);
    action.encode_postcard(out);
}

pub fn encode_reliable_input(seq: u32, t_input_ns: u64, action: &InputAction) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    encode_reliable_input_into(seq, t_input_ns, action, &mut out);
    out
}

/// Encodes `ControlMsg::Pong` directly into `out`.
pub fn encode_pong_into(seq: u32, t0_ns: u64, t1_ns: u64, t2_ns: u64, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(36);
    push_varint_u32(out, 12);
    push_varint_u32(out, seq);
    push_varint_u64(out, t0_ns);
    push_varint_u64(out, t1_ns);
    push_varint_u64(out, t2_ns);
}

pub fn encode_pong(seq: u32, t0_ns: u64, t1_ns: u64, t2_ns: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(36);
    encode_pong_into(seq, t0_ns, t1_ns, t2_ns, &mut out);
    out
}

pub fn encode_bye() -> Vec<u8> {
    vec![13u8] // ControlMsg::Bye
}

/// Encodes `ControlMsg::ViewportSize` directly into `out`.
pub fn encode_viewport_size_into(width_px: u32, height_px: u32, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(12);
    push_varint_u32(out, 18);
    push_varint_u32(out, width_px);
    push_varint_u32(out, height_px);
}

pub fn encode_viewport_size(width_px: u32, height_px: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(12);
    encode_viewport_size_into(width_px, height_px, &mut out);
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostControlEvent {
    HostWelcome {
        host_name: String,
        caps: u32,
        displays: Vec<DisplayInfo>,
        active_display: u8,
        active_codec: CodecMode,
        requires_approval: bool,
    },
    SessionReady {
        approval_required: bool,
    },
    Rejected {
        reason: String,
    },
    Displays(Vec<DisplayInfo>),
    Ping {
        seq: u32,
        t0_ns: u64,
    },
    Bye,
    Other(u32),
}

fn read_display_info(r: &mut PostcardReader<'_>) -> Option<DisplayInfo> {
    let index = r.read_u8()?;
    let name = r.read_str()?;
    let width = r.read_varint_u32()?;
    let height = r.read_varint_u32()?;
    let refresh_hz = r.read_varint_u32()?;
    let scale_milli = r.read_varint_u32()?;
    let primary = r.read_bool()?;
    Some(DisplayInfo {
        index,
        name,
        width,
        height,
        refresh_hz,
        scale_milli,
        primary,
    })
}

fn skip_candidate(r: &mut PostcardReader<'_>) -> Option<()> {
    let ip_var = r.read_varint_u32()?;
    match ip_var {
        0 => {
            r.read_bytes(4)?;
        }
        1 => {
            r.read_bytes(16)?;
        }
        _ => return None,
    }
    let _port = r.read_varint_u16()?;
    let _kind = r.read_varint_u32()?;
    Some(())
}

/// Decodes a `ControlMsg` sent by a CranDesk host over the sealed TCP control channel.
pub fn decode_host_control(bytes: &[u8]) -> Option<HostControlEvent> {
    let mut r = PostcardReader::new(bytes);
    let variant = r.read_varint_u32()?;
    match variant {
        1 => {
            let host_name = r.read_str()?;
            let caps = r.read_varint_u32()?;
            let disp_len = usize::try_from(r.read_varint_u64()?).ok()?.min(16);
            let mut displays = Vec::with_capacity(disp_len);
            for _ in 0..disp_len {
                displays.push(read_display_info(&mut r)?);
            }
            let active_display = r.read_u8()?;
            let cand_len = usize::try_from(r.read_varint_u64()?).ok()?.min(64);
            for _ in 0..cand_len {
                skip_candidate(&mut r)?;
            }
            let active_codec = CodecMode::from_u32(r.read_varint_u32()?)?;
            let requires_approval = r.read_bool()?;
            let _approval_commit = r.read_bytes(32)?;
            Some(HostControlEvent::HostWelcome {
                host_name,
                caps,
                displays,
                active_display,
                active_codec,
                requires_approval,
            })
        }
        2 => {
            let approval_required = r.read_bool()?;
            Some(HostControlEvent::SessionReady { approval_required })
        }
        3 => {
            let reason = r.read_str()?;
            Some(HostControlEvent::Rejected { reason })
        }
        5 => {
            let disp_len = usize::try_from(r.read_varint_u64()?).ok()?.min(16);
            let mut displays = Vec::with_capacity(disp_len);
            for _ in 0..disp_len {
                displays.push(read_display_info(&mut r)?);
            }
            Some(HostControlEvent::Displays(displays))
        }
        11 => {
            let seq = r.read_varint_u32()?;
            let t0_ns = r.read_varint_u64()?;
            Some(HostControlEvent::Ping { seq, t0_ns })
        }
        13 => Some(HostControlEvent::Bye),
        other => Some(HostControlEvent::Other(other)),
    }
}

// ============================================================================
// Fast UDP Media/Input Datagrams & Dirty-Tile LZ4 Decoder
// ============================================================================

pub fn encode_probe(seq: u32, path_tag: u16, t0_ns: u64) -> [u8; PROBE_LEN] {
    let mut out = [0u8; PROBE_LEN];
    out[0] = KIND_PROBE;
    out[2..4].copy_from_slice(&path_tag.to_le_bytes());
    out[4..8].copy_from_slice(&seq.to_le_bytes());
    out[8..16].copy_from_slice(&t0_ns.to_le_bytes());
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeAck {
    pub seq: u32,
    pub path_tag: u16,
    pub t0_ns: u64,
    pub t1_ns: u64,
    pub t2_ns: u64,
}

pub fn decode_probe_ack(buf: &[u8]) -> Option<ProbeAck> {
    if buf.len() < PROBE_ACK_LEN || buf[0] != KIND_PROBE_ACK {
        return None;
    }
    Some(ProbeAck {
        path_tag: u16::from_le_bytes([buf[2], buf[3]]),
        seq: u32::from_le_bytes(buf[4..8].try_into().ok()?),
        t0_ns: u64::from_le_bytes(buf[8..16].try_into().ok()?),
        t1_ns: u64::from_le_bytes(buf[16..24].try_into().ok()?),
        t2_ns: u64::from_le_bytes(buf[24..32].try_into().ok()?),
    })
}

/// Encodes a UDP `KIND_INPUT` datagram directly into caller buffer `out` with zero heap
/// allocations once `out` has capacity.
pub fn encode_input_datagram_into(
    seq: u32,
    t_input_ns: u64,
    action: &InputAction,
    out: &mut Vec<u8>,
) {
    out.clear();
    out.reserve(32);
    let mut hdr = [0u8; 13];
    hdr[0] = KIND_INPUT;
    hdr[1..5].copy_from_slice(&seq.to_le_bytes());
    hdr[5..13].copy_from_slice(&t_input_ns.to_le_bytes());
    out.extend_from_slice(&hdr);
    action.encode_postcard(out);
}

pub fn encode_input_datagram(seq: u32, t_input_ns: u64, action: &InputAction) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    encode_input_datagram_into(seq, t_input_ns, action, &mut out);
    out
}

pub fn encode_feedback(
    last_complete_frame: u32,
    request_keyframe: bool,
    lost_packets: u16,
) -> [u8; FEEDBACK_LEN] {
    let mut out = [0u8; FEEDBACK_LEN];
    out[0] = KIND_FEEDBACK;
    out[1] = u8::from(request_keyframe);
    out[2..4].copy_from_slice(&lost_packets.to_le_bytes());
    out[4..8].copy_from_slice(&last_complete_frame.to_le_bytes());
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CursorPos {
    pub seq: u32,
    pub visible: bool,
    pub x: i32,
    pub y: i32,
}

pub fn decode_cursor_pos(buf: &[u8]) -> Option<CursorPos> {
    if buf.len() < CURSOR_POS_LEN || buf[0] != KIND_CURSOR {
        return None;
    }
    Some(CursorPos {
        visible: buf[1] != 0,
        seq: u32::from_le_bytes(buf[4..8].try_into().ok()?),
        x: i32::from_le_bytes(buf[24..28].try_into().ok()?),
        y: i32::from_le_bytes(buf[28..32].try_into().ok()?),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TileEncoding {
    RawBgra = 0,
    Lz4Bgra = 1,
    RawRgba = 2,
    Lz4Rgba = 3,
}

impl TileEncoding {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::RawBgra),
            1 => Some(Self::Lz4Bgra),
            2 => Some(Self::RawRgba),
            3 => Some(Self::Lz4Rgba),
            _ => None,
        }
    }

    pub fn is_lz4(self) -> bool {
        matches!(self, Self::Lz4Bgra | Self::Lz4Rgba)
    }

    pub fn is_bgra(self) -> bool {
        matches!(self, Self::RawBgra | Self::Lz4Bgra)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileHeader {
    pub flags: u8,
    pub encoding: TileEncoding,
    pub frame_seq: u32,
    pub frame_w: u16,
    pub frame_h: u16,
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
    pub total_len: u32,
    pub frag_offset: u32,
}

impl TileHeader {
    pub fn decode(buf: &[u8]) -> Option<Self> {
        if buf.len() < TILE_HEADER_LEN || buf[0] != KIND_TILE {
            return None;
        }
        let encoding = TileEncoding::from_u8(buf[2])?;
        Some(Self {
            flags: buf[1],
            encoding,
            frame_seq: u32::from_le_bytes(buf[4..8].try_into().ok()?),
            frame_w: u16::from_le_bytes([buf[8], buf[9]]),
            frame_h: u16::from_le_bytes([buf[10], buf[11]]),
            x: u16::from_le_bytes([buf[12], buf[13]]),
            y: u16::from_le_bytes([buf[14], buf[15]]),
            w: u16::from_le_bytes([buf[16], buf[17]]),
            h: u16::from_le_bytes([buf[18], buf[19]]),
            total_len: u32::from_le_bytes(buf[20..24].try_into().ok()?),
            frag_offset: u32::from_le_bytes(buf[24..28].try_into().ok()?),
        })
    }
}

struct PartialTile {
    data: Vec<u8>,
    received: usize,
    seen: Vec<(usize, usize)>,
}

const MAX_SPARE_PARTIALS: usize = 8;

fn recycle_partial_into(spare: &mut Vec<PartialTile>, mut p: PartialTile) {
    if spare.len() < MAX_SPARE_PARTIALS && p.data.capacity() <= MAX_TILE_PAYLOAD_BYTES {
        p.data.clear();
        p.seen.clear();
        p.received = 0;
        spare.push(p);
    }
}

/// Reassembles fragmented `KIND_TILE` UDP datagrams and decodes LZ4/raw dirty tiles
/// straight into an RGBA8 framebuffer suitable for Cranpose `ImageBitmap::from_rgba8`.
pub struct TileReceiver {
    partials: Vec<((u32, u16, u16), PartialTile)>,
    spare_partials: Vec<PartialTile>,
    max_frame_seq: u32,
    scratch: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Default for TileReceiver {
    fn default() -> Self {
        Self::new()
    }
}

impl TileReceiver {
    pub fn new() -> Self {
        Self {
            partials: Vec::new(),
            spare_partials: Vec::new(),
            max_frame_seq: 0,
            scratch: Vec::new(),
            width: 0,
            height: 0,
            rgba: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        while let Some((_, p)) = self.partials.pop() {
            recycle_partial_into(&mut self.spare_partials, p);
        }
        self.max_frame_seq = 0;
        self.width = 0;
        self.height = 0;
        self.rgba.clear();
    }

    /// Processes one decrypted `KIND_TILE` datagram. Returns `Ok(Some(frame_end))` when a tile
    /// has been applied to `self.rgba` (`true` if `TILE_FLAG_FRAME_END` was set).
    pub fn push_tile_datagram(&mut self, pkt: &[u8]) -> Result<Option<bool>, &'static str> {
        let hdr = TileHeader::decode(pkt).ok_or("malformed tile header")?;
        let fw = hdr.frame_w as u32;
        let fh = hdr.frame_h as u32;
        if fw == 0 || fh == 0 || fw > MAX_FRAME_WIDTH || fh > MAX_FRAME_HEIGHT {
            return Err("tile frame dimensions out of bounds");
        }
        let frag = &pkt[TILE_HEADER_LEN..];
        let total = hdr.total_len as usize;
        let offset = hdr.frag_offset as usize;
        if offset.checked_add(frag.len()).is_none_or(|e| e > total)
            || total > MAX_TILE_PAYLOAD_BYTES
        {
            return Err("tile fragment out of bounds");
        }

        if hdr.frame_seq > self.max_frame_seq {
            self.max_frame_seq = hdr.frame_seq;
            let min_keep = hdr.frame_seq.saturating_sub(8);
            let cut = self.partials.partition_point(|&(k, _)| k.0 < min_keep);
            if cut > 0 {
                for (_, stale) in self.partials.drain(..cut) {
                    recycle_partial_into(&mut self.spare_partials, stale);
                }
            }
        }

        if offset == 0 && frag.len() == total {
            self.apply_tile(&hdr, frag)?;
            return Ok(Some((hdr.flags & TILE_FLAG_FRAME_END) != 0));
        }

        let key = (hdr.frame_seq, hdr.x, hdr.y);
        let idx = match self.partials.binary_search_by_key(&key, |&(k, _)| k) {
            Ok(idx) => idx,
            Err(mut pos) => {
                if self.partials.len() >= MAX_PARTIAL_TILES {
                    let (_, evicted) = self.partials.remove(0);
                    recycle_partial_into(&mut self.spare_partials, evicted);
                    pos = pos.saturating_sub(1);
                }
                let mut tile = self.spare_partials.pop().unwrap_or_else(|| PartialTile {
                    data: Vec::new(),
                    received: 0,
                    seen: Vec::with_capacity(8),
                });
                tile.data.clear();
                tile.data.resize(total, 0);
                tile.received = 0;
                tile.seen.clear();
                self.partials.insert(pos, (key, tile));
                pos
            }
        };

        let entry = &mut self.partials[idx].1;
        if entry.data.len() != total {
            let (_, bad) = self.partials.remove(idx);
            recycle_partial_into(&mut self.spare_partials, bad);
            return Err("tile fragment size mismatch");
        }
        let end = offset + frag.len();
        if !entry.seen.iter().any(|&(s, e)| s <= offset && end <= e) {
            entry.data[offset..end].copy_from_slice(frag);
            entry.seen.push((offset, end));
            entry.received += frag.len();
        }
        if entry.received >= total {
            let (_, done) = self.partials.remove(idx);
            let res = self.apply_tile(&hdr, &done.data);
            recycle_partial_into(&mut self.spare_partials, done);
            res?;
            return Ok(Some((hdr.flags & TILE_FLAG_FRAME_END) != 0));
        }
        Ok(None)
    }

    fn apply_tile(&mut self, hdr: &TileHeader, payload: &[u8]) -> Result<(), &'static str> {
        let fw = hdr.frame_w as u32;
        let fh = hdr.frame_h as u32;
        let fb_bytes = (fw as usize)
            .checked_mul(fh as usize)
            .and_then(|p| p.checked_mul(4))
            .ok_or("framebuffer overflow")?;
        if self.width != fw || self.height != fh || self.rgba.len() != fb_bytes {
            self.width = fw;
            self.height = fh;
            self.rgba.clear();
            self.rgba.resize(fb_bytes, 0);
        }
        let tw = hdr.w as usize;
        let th = hdr.h as usize;
        if (hdr.x as u32)
            .checked_add(hdr.w as u32)
            .is_none_or(|x1| x1 > fw)
            || (hdr.y as u32)
                .checked_add(hdr.h as u32)
                .is_none_or(|y1| y1 > fh)
        {
            return Err("tile rect out of framebuffer bounds");
        }
        let expected = tw
            .checked_mul(th)
            .and_then(|p| p.checked_mul(4))
            .ok_or("tile pixel overflow")?;
        let raw: &[u8] = if hdr.encoding.is_lz4() {
            if self.scratch.len() < expected {
                self.scratch.resize(expected, 0);
            }
            let n = lz4_flex::block::decompress_into(payload, &mut self.scratch[..expected])
                .map_err(|_| "lz4 tile decompress failed")?;
            if n != expected {
                return Err("lz4 tile decoded length mismatch");
            }
            &self.scratch[..expected]
        } else {
            if payload.len() != expected {
                return Err("raw tile length mismatch");
            }
            payload
        };

        let dst_stride = fw as usize * 4;
        let row_bytes = tw * 4;
        let is_bgra = hdr.encoding.is_bgra();
        if tw as u32 == fw && hdr.x == 0 {
            let dst_off = hdr.y as usize * dst_stride;
            let dst_slice = &mut self.rgba[dst_off..dst_off + expected];
            if is_bgra {
                swizzle_bgra_opaque(raw, dst_slice);
            } else {
                copy_rgba_opaque(raw, dst_slice);
            }
            return Ok(());
        }
        for row in 0..th {
            let dy = hdr.y as usize + row;
            let dst_off = dy * dst_stride + hdr.x as usize * 4;
            let src_off = row * row_bytes;
            let src_row = &raw[src_off..src_off + row_bytes];
            let dst_row = &mut self.rgba[dst_off..dst_off + row_bytes];
            if is_bgra {
                swizzle_bgra_opaque(src_row, dst_row);
            } else {
                copy_rgba_opaque(src_row, dst_row);
            }
        }
        Ok(())
    }
}

fn swizzle_bgra_opaque(src: &[u8], dst: &mut [u8]) {
    let (src_px, _) = src.as_chunks::<4>();
    let (dst_px, _) = dst.as_chunks_mut::<4>();
    for (s, d) in src_px.iter().zip(dst_px.iter_mut()) {
        *d = [s[2], s[1], s[0], 255];
    }
}

fn copy_rgba_opaque(src: &[u8], dst: &mut [u8]) {
    dst.copy_from_slice(src);
    let (dst_px, _) = dst.as_chunks_mut::<4>();
    for d in dst_px {
        d[3] = 255;
    }
}

// ============================================================================
// Bare-Metal USB ADB Android Variant 2 Launcher Helpers
// ============================================================================

/// Builds the Android shell command that launches CranDesk's privileged Variant 2 host
/// (`CranDeskShellMain` via `app_process`), pre-trusting CranOS's Ed25519 public key so no
/// approval prompt is required, and prints the device's LAN IPv4 address for direct connect.
pub fn build_android_shell_host_cmd(cranos_pubkey_hex: &str, port: u16) -> String {
    const PREFIX: &str = "APK=$(pm path dev.crandesk.app | head -n1 | cut -d: -f2); \
         if [ -z \"$APK\" ]; then echo NO_APK; exit 1; fi; \
         MODEL=$(getprop ro.product.model | tr -cd 'A-Za-z0-9 _-' | head -c 32); \
         [ -z \"$MODEL\" ] && MODEL=Android; \
         pkill -f '[C]ranDeskShellMain' 2>/dev/null || true; \
         CLASSPATH=\"$APK\" nohup app_process / dev.crandesk.app.CranDeskShellMain \
           --port ";
    const MID: &str = " --name \"$MODEL\" --trust-key ";
    const SUFFIX: &str = " \
           >/data/local/tmp/crandesk-host.log 2>&1 </dev/null & \
         sleep 1; \
         IP=$(ip -4 route get 1.1.1.1 2>/dev/null | sed -n 's/.*src \\([0-9.]*\\).*/\\1/p' | head -n1); \
         [ -z \"$IP\" ] && IP=$(ip -4 addr show wlan0 2>/dev/null | sed -n 's/.*inet \\([0-9.]*\\)\\/.*/\\1/p' | head -n1); \
         echo \"CRANDESK_ANDROID_OK:$MODEL:$IP\"";
    let mut out = String::with_capacity(
        PREFIX.len() + 5 + MID.len() + cranos_pubkey_hex.len() + SUFFIX.len(),
    );
    out.push_str(PREFIX);
    crate::openai_sse::push_u64_dec(&mut out, u64::from(port));
    out.push_str(MID);
    out.push_str(cranos_pubkey_hex);
    out.push_str(SUFFIX);
    out
}

/// Zero-allocation parser for `CRANDESK_ANDROID_OK:<model>:<ipv4>` borrowing the model slice.
pub fn parse_android_shell_launch_output_ref(
    out: &str,
) -> Result<(&str, Option<[u8; 4]>), &'static str> {
    if out.contains("NO_APK") {
        return Err("CranDesk APK (dev.crandesk.app) is not installed on the USB Android device");
    }
    for line in out.lines().rev() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("CRANDESK_ANDROID_OK:") {
            let mut parts = rest.splitn(2, ':');
            let model = parts.next().unwrap_or("Android").trim();
            let ip_str = parts.next().unwrap_or("").trim();
            let ip = parse_ipv4_str(ip_str);
            return Ok((if model.is_empty() { "Android" } else { model }, ip));
        }
    }
    Err("Android CranDesk host launcher did not confirm startup")
}

/// Parses the `CRANDESK_ANDROID_OK:<model>:<ipv4>` marker emitted by
/// [`build_android_shell_host_cmd`].
pub fn parse_android_shell_launch_output(out: &str) -> Result<(String, Option<[u8; 4]>), String> {
    parse_android_shell_launch_output_ref(out)
        .map(|(m, ip)| (String::from(m), ip))
        .map_err(String::from)
}

pub fn parse_ipv4_str(s: &str) -> Option<[u8; 4]> {
    let mut parts = s.trim().split('.');
    let a = parts.next()?.parse::<u8>().ok()?;
    let b = parts.next()?.parse::<u8>().ok()?;
    let c = parts.next()?.parse::<u8>().ok()?;
    let d = parts.next()?.parse::<u8>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some([a, b, c, d])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_answer_and_peers_gossip_roundtrip() {
        let fp = [1, 2, 3, 4, 5, 6, 7, 8];
        let ans_bytes = encode_discovery_answer(0xDEAD_BEEF, [192, 168, 1, 20], 9970, fp, "CranOS");
        let ans = decode_discovery_answer(&ans_bytes, 0xDEAD_BEEF).expect("decode answer");
        assert_eq!(ans.name, "CranOS");
        assert_eq!(ans.port, 9970);
        assert_eq!(ans.fingerprint, fp);
        assert_eq!(ans.candidates_v4.len(), 1);
        assert_eq!(ans.candidates_v4[0].ip, [192, 168, 1, 20]);
        assert!(decode_discovery_answer(&ans_bytes, 0x1234).is_none());

        // Construct a CRDK PeersAnswer with 1 IPv4 + 1 IPv6 + 1 loopback (filtered).
        let mut peers_pkt = Vec::new();
        peers_pkt.extend_from_slice(&MAGIC);
        peers_pkt.push(KIND_DISC_PEERS_ANSWER);
        peers_pkt.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
        peers_pkt.extend_from_slice(&42u64.to_le_bytes());
        peers_pkt.push(3); // count
        peers_pkt.push(4);
        peers_pkt.extend_from_slice(&9970u16.to_le_bytes());
        peers_pkt.extend_from_slice(&[100, 64, 0, 10]);
        peers_pkt.push(6);
        peers_pkt.extend_from_slice(&9970u16.to_le_bytes());
        peers_pkt.extend_from_slice(&[0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        peers_pkt.push(4);
        peers_pkt.extend_from_slice(&9970u16.to_le_bytes());
        peers_pkt.extend_from_slice(&[127, 0, 0, 1]);

        let hints = decode_peers_answer(&peers_pkt, 42).expect("decode peers");
        assert_eq!(
            hints,
            vec![PeerHintV4 {
                ip: [100, 64, 0, 10],
                port: 9970
            }]
        );
    }

    #[test]
    fn lz4_tile_fragment_reassembly_swizzles_bgra_to_rgba() {
        // Build a 4x4 BGRA tile (blue=10, green=20, red=30, alpha=0 -> RGBA 30,20,10,255).
        let mut raw_bgra = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            raw_bgra.extend_from_slice(&[10, 20, 30, 0]);
        }
        let compressed = lz4_flex::block::compress(&raw_bgra);
        let split = compressed.len() / 2;

        let make_pkt = |offset: usize, slice: &[u8], flags: u8| {
            let mut pkt = vec![0u8; TILE_HEADER_LEN + slice.len()];
            pkt[0] = KIND_TILE;
            pkt[1] = flags;
            pkt[2] = TileEncoding::Lz4Bgra as u8;
            pkt[4..8].copy_from_slice(&1u32.to_le_bytes());
            pkt[8..10].copy_from_slice(&8u16.to_le_bytes());
            pkt[10..12].copy_from_slice(&8u16.to_le_bytes());
            pkt[12..14].copy_from_slice(&4u16.to_le_bytes()); // x=4
            pkt[14..16].copy_from_slice(&4u16.to_le_bytes()); // y=4
            pkt[16..18].copy_from_slice(&4u16.to_le_bytes()); // w=4
            pkt[18..20].copy_from_slice(&4u16.to_le_bytes()); // h=4
            pkt[20..24].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
            pkt[24..28].copy_from_slice(&(offset as u32).to_le_bytes());
            pkt[TILE_HEADER_LEN..].copy_from_slice(slice);
            pkt
        };

        let mut rx = TileReceiver::new();
        assert_eq!(
            rx.push_tile_datagram(&make_pkt(0, &compressed[..split], 0)),
            Ok(None)
        );
        assert_eq!(
            rx.push_tile_datagram(&make_pkt(split, &compressed[split..], TILE_FLAG_FRAME_END)),
            Ok(Some(true))
        );
        assert_eq!((rx.width, rx.height), (8, 8));
        // Pixel (4, 4) should be RGBA (30, 20, 10, 255); pixel (0, 0) untouched (0, 0, 0, 0).
        assert_eq!(&rx.rgba[0..4], &[0, 0, 0, 0]);
        let off = (4 * 8 + 4) * 4;
        assert_eq!(&rx.rgba[off..off + 4], &[30, 20, 10, 255]);
    }

    #[test]
    fn postcard_control_and_input_encoding_and_decoding() {
        // ClientHello with 1 LAN candidate + CodecMode::Tiles.
        let nonce = [0xABu8; 32];
        let cand = [CandidateV4 {
            ip: [192, 168, 1, 99],
            port: 9970,
            kind: PathKind::Lan,
        }];
        let hello = encode_client_hello(
            "CranOS",
            CRANOS_CAPS,
            &cand,
            CodecMode::Tiles,
            60,
            20_000_000,
            &nonce,
        );
        assert_eq!(hello[0], 0); // ControlMsg::ClientHello
        assert_eq!(&hello[1..8], b"\x06CranOS");
        assert_eq!(&hello[hello.len() - 32..], &nonce);

        // HostWelcome decode roundtrip.
        let mut welcome = Vec::new();
        push_varint_u32(&mut welcome, 1); // HostWelcome
        push_str(&mut welcome, "Android Phone");
        push_varint_u32(&mut welcome, CAP_HOST | CAP_TILES);
        push_varint_u64(&mut welcome, 1); // 1 display
        welcome.push(0); // index
        push_str(&mut welcome, "Main");
        push_varint_u32(&mut welcome, 1280);
        push_varint_u32(&mut welcome, 2856);
        push_varint_u32(&mut welcome, 60);
        push_varint_u32(&mut welcome, 1000);
        welcome.push(1); // primary
        welcome.push(0); // active_display
        push_varint_u64(&mut welcome, 1); // 1 candidate
        push_varint_u32(&mut welcome, 0); // IpAddr::V4
        welcome.extend_from_slice(&[192, 168, 1, 11]);
        push_varint_u16(&mut welcome, 9970);
        push_varint_u32(&mut welcome, 2); // Wifi
        push_varint_u32(&mut welcome, CodecMode::Tiles as u32);
        welcome.push(0); // requires_approval = false
        welcome.extend_from_slice(&[0x55u8; 32]); // approval_commit

        let parsed = decode_host_control(&welcome).expect("decode HostWelcome");
        match parsed {
            HostControlEvent::HostWelcome {
                host_name,
                displays,
                active_codec,
                requires_approval,
                ..
            } => {
                assert_eq!(host_name, "Android Phone");
                assert_eq!(displays.len(), 1);
                assert_eq!((displays[0].width, displays[0].height), (1280, 2856));
                assert_eq!(active_codec, CodecMode::Tiles);
                assert!(!requires_approval);
            }
            other => panic!("unexpected: {other:?}"),
        }

        // SessionReady & Rejected.
        assert_eq!(
            decode_host_control(&[2, 0]),
            Some(HostControlEvent::SessionReady {
                approval_required: false
            })
        );
        let mut rej = vec![3];
        push_str(&mut rej, "denied");
        assert_eq!(
            decode_host_control(&rej),
            Some(HostControlEvent::Rejected {
                reason: String::from("denied")
            })
        );

        // Input datagram framing.
        let pkt = encode_input_datagram(
            7,
            123456,
            &InputAction::Key {
                key: WireKey::Char(b'a'),
                pressed: true,
                modifiers: 1,
            },
        );
        assert_eq!(pkt[0], KIND_INPUT);
        assert_eq!(u32::from_le_bytes(pkt[1..5].try_into().unwrap()), 7);
        assert_eq!(&pkt[13..], &[4, 0, b'a', 1, 1]);
    }

    #[test]
    fn android_adb_shell_launcher_parses_success_and_missing_apk() {
        let cmd = build_android_shell_host_cmd("deadbeef", 9970);
        assert!(cmd.contains("CranDeskShellMain"));
        assert!(cmd.contains("--trust-key deadbeef"));

        let (model, ip) = parse_android_shell_launch_output(
            "some warning\nCRANDESK_ANDROID_OK:Android Phone:192.168.1.77\n",
        )
        .expect("parse ok");
        assert_eq!(model, "Android Phone");
        assert_eq!(ip, Some([192, 168, 1, 77]));

        let err = parse_android_shell_launch_output("NO_APK\n").unwrap_err();
        assert!(err.contains("dev.crandesk.app"));
    }
}
