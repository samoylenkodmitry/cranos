//! Framed binary wire protocol shared with `cranos-runtime::win_agent_proto` and
//! `cranos-runtime::window_protocol_v2` (zero external dependencies).
#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub const AGENT_STREAM_MAGIC: [u8; 8] = *b"CRNW2\x00\x01\x00";
pub const AGENT_PROTO_VERSION: u16 = 1;
pub const WM_V2_VERSION: u32 = 2;
pub const FRAME_HDR_BYTES: usize = 8;
pub const WIN_FRAME_PREFIX_BYTES: usize = 32;
pub const WIN_FRAME_V2_PREFIX_BYTES: usize = 36;
pub const WIN_FRAME_HEADER_BYTES: usize = FRAME_HDR_BYTES + WIN_FRAME_PREFIX_BYTES;
pub const WIN_FRAME_V2_HEADER_BYTES: usize = FRAME_HDR_BYTES + WIN_FRAME_V2_PREFIX_BYTES;
pub const MAX_QUEUED_TX_FRAME_BYTES: usize = 16 * 1024 * 1024 + WIN_FRAME_V2_HEADER_BYTES;
pub const MAX_CONTROL_PAYLOAD: usize = 64 * 1024;
pub const MAX_PIXEL_PAYLOAD: usize = 16 * 1024 * 1024;
/// Maximum pixel payload bytes that keep both `MSG_WIN_FRAME` (`32 + data.len()`) and
/// `MSG_WIN_FRAME_V2` (`36 + data.len()`) within `MAX_PIXEL_PAYLOAD`.
pub const MAX_WIN_FRAME_DATA_BYTES: usize = MAX_PIXEL_PAYLOAD - WIN_FRAME_V2_PREFIX_BYTES;

pub const CAP_TRUSTED_GUEST_SESSION: u32 = 1 << 0;
pub const CAP_MULTIWINDOW_V2: u32 = 1 << 1;
pub const CAP_LAUNCH_APP: u32 = 1 << 2;
pub const CAP_MODAL_SCOPE: u32 = 1 << 3;
pub const CAP_CONTINUITY: u32 = 1 << 4;
pub const CAP_RLE_BGRA: u32 = 1 << 5;
pub const CAP_FRAME_REQUEST: u32 = 1 << 7;
pub const FIRST_PROOF_AGENT_CAPS: u32 = CAP_TRUSTED_GUEST_SESSION
    | CAP_MULTIWINDOW_V2
    | CAP_LAUNCH_APP
    | CAP_MODAL_SCOPE
    | CAP_CONTINUITY
    | CAP_RLE_BGRA
    | CAP_FRAME_REQUEST;

pub const MSG_HELLO: u16 = 1;
pub const MSG_HELLO_ACK: u16 = 2;
pub const MSG_SESSION_STATE: u16 = 3;
pub const MSG_WIN_META: u16 = 4;
pub const MSG_WIN_MAPPED: u16 = 5;
pub const MSG_WIN_FRAME: u16 = 6;
pub const MSG_WIN_EVENT: u16 = 7;
pub const MSG_LAUNCH_APP: u16 = 8;
pub const MSG_LAUNCH_RESULT: u16 = 9;
pub const MSG_RUN_EXITED: u16 = 10;
pub const MSG_HEARTBEAT: u16 = 11;
pub const MSG_HEARTBEAT_ACK: u16 = 12;
pub const MSG_WIN_FRAME_V2: u16 = 13;
pub const MSG_LOOK: u16 = 14;

/// Bit offset of the 32-bit resize request number inside `WinEvent.state_flags` (`r10`).
pub const REQUEST_SHIFT: u32 = 32;

pub const META_OP_MAP: u32 = 1;
pub const META_OP_UPDATE: u32 = 2;
pub const META_OP_UNMAP: u32 = 3;

pub const WIN_KIND_NORMAL: u32 = 0;
pub const WIN_KIND_DIALOG: u32 = 1;

pub const MODAL_SCOPE_NONE: u32 = 0;
pub const MODAL_SCOPE_WINDOW: u32 = 1;

pub const META_FLAG_CSD: u32 = 1 << 0;
pub const META_FLAG_RESIZABLE: u32 = 1 << 1;

// Wire ABI v2 event kinds matching `cranos_runtime::surface` + `window_protocol_v2` EXACTLY:
// MOTION=1, BUTTON=2, KEY=3, WHEEL=4, RESIZE=5, FOCUS=6, CLOSE_REQUEST=9, POINTER_LEAVE=10
pub const EV_MOTION: u16 = 1;
pub const EV_BUTTON: u16 = 2;
pub const EV_KEY: u16 = 3;
pub const EV_WHEEL: u16 = 4;
pub const EV_RESIZE: u16 = 5;
pub const EV_FOCUS: u16 = 6;
pub const EV_CLOSE_REQUEST: u16 = 9;
pub const EV_POINTER_LEAVE: u16 = 10;

pub const WIN32_MOUSEEVENTF_WHEEL: u32 = 0x0800;
pub const WIN32_MOUSEEVENTF_HWHEEL: u32 = 0x1000;

/// Translates CranOS `WHEEL` event `(a, b)` into Win32 `(MOUSEEVENTF_WHEEL|HWHEEL, delta)`.
///
/// Matches `live_window::pointer_v2_targeted_wheel` & `wl_headless.c`:
/// - `a = 4`: vertical scroll up (`+120 * count`)
/// - `a = 5`: vertical scroll down (`-120 * count`)
/// - `a = 6`: horizontal scroll left (`-120 * count`)
/// - `a = 7`: horizontal scroll right (`+120 * count`)
pub fn translate_wheel_event(a: u32, b: u32) -> Option<(u32, i32)> {
    let count = b.clamp(1, 32) as i32;
    match a {
        4 => Some((WIN32_MOUSEEVENTF_WHEEL, count * 120)),
        5 => Some((WIN32_MOUSEEVENTF_WHEEL, -count * 120)),
        6 => Some((WIN32_MOUSEEVENTF_HWHEEL, -count * 120)),
        7 => Some((WIN32_MOUSEEVENTF_HWHEEL, count * 120)),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GuestSessionState {
    AwaitingSignIn = 0,
    DesktopReadyUnlocked = 1,
    Locked = 2,
    SigningOut = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameEncoding {
    RawBgra = 0,
    RleBgra = 1,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowContinuityProof {
    pub hwnd: u64,
    pub pid: u32,
    pub process_create_time_100ns: u64,
    pub win_token_prop: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowMetaV2 {
    pub op: u32,
    pub local_win_id: u32,
    pub parent_local_id: u32,
    pub launch_id: u32,
    pub kind: u32,
    pub modal_scope: u32,
    pub flags: u32,
    pub host_token: u64,
    pub title: [u8; 64],
    pub app_id: [u8; 48],
}

impl WindowMetaV2 {
    pub fn encode_200(&self) -> [u8; 200] {
        let mut out = [0u8; 200];
        out[0..4].copy_from_slice(&WM_V2_VERSION.to_le_bytes());
        out[4..8].copy_from_slice(&self.op.to_le_bytes());
        out[8..12].copy_from_slice(&self.local_win_id.to_le_bytes());
        out[12..16].copy_from_slice(&self.parent_local_id.to_le_bytes());
        out[16..20].copy_from_slice(&self.launch_id.to_le_bytes());
        out[20..24].copy_from_slice(&self.kind.to_le_bytes());
        out[24..28].copy_from_slice(&self.modal_scope.to_le_bytes());
        out[28..32].copy_from_slice(&self.flags.to_le_bytes());
        out[64..72].copy_from_slice(&self.host_token.to_le_bytes());
        out[80..144].copy_from_slice(&self.title);
        out[144..192].copy_from_slice(&self.app_id);
        out
    }
}

pub fn copy_c_utf8<const N: usize>(s: &str) -> [u8; N] {
    let mut out = [0u8; N];
    let bytes = s.as_bytes();
    let max = bytes.len().min(N.saturating_sub(1));
    let mut len = max;
    while len > 0 && !s.is_char_boundary(len) {
        len -= 1;
    }
    out[..len].copy_from_slice(&bytes[..len]);
    out
}

#[inline]
fn write_proof(out: &mut [u8; 32], p: WindowContinuityProof) {
    out[0..8].copy_from_slice(&p.hwnd.to_le_bytes());
    out[8..12].copy_from_slice(&p.pid.to_le_bytes());
    out[12..16].copy_from_slice(&0u32.to_le_bytes());
    out[16..24].copy_from_slice(&p.process_create_time_100ns.to_le_bytes());
    out[24..32].copy_from_slice(&p.win_token_prop.to_le_bytes());
}

#[inline]
fn push_proof(out: &mut Vec<u8>, p: WindowContinuityProof) {
    let mut buf = [0u8; 32];
    write_proof(&mut buf, p);
    out.extend_from_slice(&buf);
}

#[inline]
fn push_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u16::MAX as usize);
    out.extend_from_slice(&(len as u16).to_le_bytes());
    out.extend_from_slice(&bytes[..len]);
}

#[inline]
fn write_frame_hdr(dst: &mut [u8], msg_type: u16, payload_len: usize) {
    dst[0..2].copy_from_slice(&msg_type.to_le_bytes());
    dst[2..4].copy_from_slice(&0u16.to_le_bytes());
    dst[4..8].copy_from_slice(&(payload_len as u32).to_le_bytes());
}

/// Encodes a `MSG_HELLO` control frame directly into `out` in a single pass without intermediate
/// payload allocation.
pub fn encode_hello_into(
    out: &mut Vec<u8>,
    win_session_id: u32,
    user_sid_hash: u64,
    agent_boot_nonce: u64,
    live_windows: &[(u64, WindowContinuityProof)],
    completed_receipts: &[u64],
) {
    out.clear();
    let wcnt = live_windows.len().min(128);
    let rcnt = completed_receipts.len().min(256);
    let payload_len = 32 + wcnt * 40 + rcnt * 8;
    let total = FRAME_HDR_BYTES + payload_len;
    if out.capacity() < total {
        out.reserve(total);
    }
    let mut hdr = [0u8; FRAME_HDR_BYTES + 32];
    write_frame_hdr(&mut hdr[..FRAME_HDR_BYTES], MSG_HELLO, payload_len);
    hdr[8..10].copy_from_slice(&AGENT_PROTO_VERSION.to_le_bytes());
    hdr[10..12].copy_from_slice(&0u16.to_le_bytes());
    hdr[12..16].copy_from_slice(&FIRST_PROOF_AGENT_CAPS.to_le_bytes());
    hdr[16..20].copy_from_slice(&win_session_id.to_le_bytes());
    hdr[20..22].copy_from_slice(&(wcnt as u16).to_le_bytes());
    hdr[22..24].copy_from_slice(&(rcnt as u16).to_le_bytes());
    hdr[24..32].copy_from_slice(&user_sid_hash.to_le_bytes());
    hdr[32..40].copy_from_slice(&agent_boot_nonce.to_le_bytes());
    out.extend_from_slice(&hdr);
    for &(run_id, proof) in live_windows.iter().take(128) {
        out.extend_from_slice(&run_id.to_le_bytes());
        push_proof(out, proof);
    }
    for &req_id in completed_receipts.iter().take(256) {
        out.extend_from_slice(&req_id.to_le_bytes());
    }
}

pub fn encode_hello(
    win_session_id: u32,
    user_sid_hash: u64,
    agent_boot_nonce: u64,
    live_windows: &[(u64, WindowContinuityProof)],
    completed_receipts: &[u64],
) -> Vec<u8> {
    let mut out = Vec::new();
    encode_hello_into(
        &mut out,
        win_session_id,
        user_sid_hash,
        agent_boot_nonce,
        live_windows,
        completed_receipts,
    );
    out
}

/// Encodes `MSG_SESSION_STATE` into a stack-resident 24-byte frame with zero heap allocation.
#[inline]
pub fn encode_session_state_bytes(
    state: GuestSessionState,
    win_session_id: u32,
    user_sid_hash: u64,
) -> [u8; FRAME_HDR_BYTES + 16] {
    let mut out = [0u8; FRAME_HDR_BYTES + 16];
    write_frame_hdr(&mut out, MSG_SESSION_STATE, 16);
    out[8] = state as u8;
    out[12..16].copy_from_slice(&win_session_id.to_le_bytes());
    out[16..24].copy_from_slice(&user_sid_hash.to_le_bytes());
    out
}

pub fn encode_session_state(
    state: GuestSessionState,
    win_session_id: u32,
    user_sid_hash: u64,
) -> Vec<u8> {
    encode_session_state_bytes(state, win_session_id, user_sid_hash).to_vec()
}

/// Encodes `MSG_WIN_META` into a stack-resident 240-byte frame with zero heap allocation.
#[inline]
pub fn encode_win_meta_bytes(
    meta: &WindowMetaV2,
    proof: WindowContinuityProof,
) -> [u8; FRAME_HDR_BYTES + 232] {
    let mut out = [0u8; FRAME_HDR_BYTES + 232];
    write_frame_hdr(&mut out, MSG_WIN_META, 232);
    out[8..208].copy_from_slice(&meta.encode_200());
    let mut proof_bytes = [0u8; 32];
    write_proof(&mut proof_bytes, proof);
    out[208..240].copy_from_slice(&proof_bytes);
    out
}

pub fn encode_win_meta(meta: &WindowMetaV2, proof: WindowContinuityProof) -> Vec<u8> {
    encode_win_meta_bytes(meta, proof).to_vec()
}

/// Stack-allocated outbound pixel-frame header supporting both legacy `MSG_WIN_FRAME` (40 bytes)
/// and request-numbered `MSG_WIN_FRAME_V2` (44 bytes) without per-frame heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinFrameHeader {
    bytes: [u8; WIN_FRAME_V2_HEADER_BYTES],
    len: u8,
}

impl WinFrameHeader {
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }

    pub const fn len(&self) -> usize {
        self.len as usize
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl From<[u8; WIN_FRAME_HEADER_BYTES]> for WinFrameHeader {
    fn from(hdr: [u8; WIN_FRAME_HEADER_BYTES]) -> Self {
        let mut bytes = [0u8; WIN_FRAME_V2_HEADER_BYTES];
        bytes[..WIN_FRAME_HEADER_BYTES].copy_from_slice(&hdr);
        Self {
            bytes,
            len: WIN_FRAME_HEADER_BYTES as u8,
        }
    }
}

impl From<[u8; WIN_FRAME_V2_HEADER_BYTES]> for WinFrameHeader {
    fn from(bytes: [u8; WIN_FRAME_V2_HEADER_BYTES]) -> Self {
        Self {
            bytes,
            len: WIN_FRAME_V2_HEADER_BYTES as u8,
        }
    }
}

pub fn encode_win_frame_header(
    local_win_id: u32,
    host_token: u64,
    commit_seq: u64,
    width: u32,
    height: u32,
    encoding: FrameEncoding,
    data_len: usize,
) -> [u8; WIN_FRAME_HEADER_BYTES] {
    let mut hdr = [0u8; WIN_FRAME_HEADER_BYTES];
    let payload_len = (WIN_FRAME_PREFIX_BYTES + data_len) as u32;
    hdr[0..2].copy_from_slice(&MSG_WIN_FRAME.to_le_bytes());
    hdr[2..4].copy_from_slice(&0u16.to_le_bytes());
    hdr[4..8].copy_from_slice(&payload_len.to_le_bytes());
    hdr[8..12].copy_from_slice(&local_win_id.to_le_bytes());
    hdr[12] = encoding as u8;
    hdr[16..24].copy_from_slice(&host_token.to_le_bytes());
    hdr[24..32].copy_from_slice(&commit_seq.to_le_bytes());
    hdr[32..36].copy_from_slice(&width.to_le_bytes());
    hdr[36..40].copy_from_slice(&height.to_le_bytes());
    hdr
}

#[allow(clippy::too_many_arguments)]
pub fn encode_win_frame_v2_header(
    local_win_id: u32,
    host_token: u64,
    commit_seq: u64,
    width: u32,
    height: u32,
    encoding: FrameEncoding,
    request: u32,
    data_len: usize,
) -> [u8; WIN_FRAME_V2_HEADER_BYTES] {
    let mut hdr = [0u8; WIN_FRAME_V2_HEADER_BYTES];
    let payload_len = (WIN_FRAME_V2_PREFIX_BYTES + data_len) as u32;
    hdr[0..2].copy_from_slice(&MSG_WIN_FRAME_V2.to_le_bytes());
    hdr[2..4].copy_from_slice(&0u16.to_le_bytes());
    hdr[4..8].copy_from_slice(&payload_len.to_le_bytes());
    hdr[8..12].copy_from_slice(&local_win_id.to_le_bytes());
    hdr[12] = encoding as u8;
    hdr[16..24].copy_from_slice(&host_token.to_le_bytes());
    hdr[24..32].copy_from_slice(&commit_seq.to_le_bytes());
    hdr[32..36].copy_from_slice(&width.to_le_bytes());
    hdr[36..40].copy_from_slice(&height.to_le_bytes());
    hdr[40..44].copy_from_slice(&request.to_le_bytes());
    hdr
}

#[allow(clippy::too_many_arguments)]
pub fn encode_win_frame_header_for_caps(
    local_win_id: u32,
    host_token: u64,
    commit_seq: u64,
    width: u32,
    height: u32,
    encoding: FrameEncoding,
    request: u32,
    host_caps: u32,
    data_len: usize,
) -> WinFrameHeader {
    if (host_caps & CAP_FRAME_REQUEST) != 0 {
        WinFrameHeader::from(encode_win_frame_v2_header(
            local_win_id,
            host_token,
            commit_seq,
            width,
            height,
            encoding,
            request,
            data_len,
        ))
    } else {
        WinFrameHeader::from(encode_win_frame_header(
            local_win_id,
            host_token,
            commit_seq,
            width,
            height,
            encoding,
            data_len,
        ))
    }
}

pub fn encode_win_frame(
    local_win_id: u32,
    host_token: u64,
    commit_seq: u64,
    width: u32,
    height: u32,
    encoding: FrameEncoding,
    data: &[u8],
) -> Vec<u8> {
    let hdr = encode_win_frame_header(
        local_win_id,
        host_token,
        commit_seq,
        width,
        height,
        encoding,
        data.len(),
    );
    let mut out = Vec::with_capacity(WIN_FRAME_HEADER_BYTES + data.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(data);
    out
}

#[allow(clippy::too_many_arguments)]
pub fn encode_win_frame_v2(
    local_win_id: u32,
    host_token: u64,
    commit_seq: u64,
    width: u32,
    height: u32,
    encoding: FrameEncoding,
    request: u32,
    data: &[u8],
) -> Vec<u8> {
    let hdr = encode_win_frame_v2_header(
        local_win_id,
        host_token,
        commit_seq,
        width,
        height,
        encoding,
        request,
        data.len(),
    );
    let mut out = Vec::with_capacity(WIN_FRAME_V2_HEADER_BYTES + data.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(data);
    out
}

/// Encodes `MSG_LAUNCH_RESULT` (started) into a stack-resident 32-byte frame.
#[inline]
pub fn encode_launch_started_bytes(
    req_id: u64,
    run_id: u64,
    pid: u32,
) -> [u8; FRAME_HDR_BYTES + 24] {
    let mut out = [0u8; FRAME_HDR_BYTES + 24];
    write_frame_hdr(&mut out, MSG_LAUNCH_RESULT, 24);
    out[8..16].copy_from_slice(&req_id.to_le_bytes());
    out[16..24].copy_from_slice(&run_id.to_le_bytes());
    out[24] = 0;
    out[28..32].copy_from_slice(&pid.to_le_bytes());
    out
}

pub fn encode_launch_started(req_id: u64, run_id: u64, pid: u32) -> Vec<u8> {
    encode_launch_started_bytes(req_id, run_id, pid).to_vec()
}

/// Encodes `MSG_LAUNCH_RESULT` (failed) directly into `out` with zero intermediate payload `Vec`.
pub fn encode_launch_failed_into(
    out: &mut Vec<u8>,
    req_id: u64,
    run_id: u64,
    code: u32,
    message: &str,
) {
    out.clear();
    let msg_len = message.len().min(u16::MAX as usize);
    let payload_len = 26 + msg_len;
    let total = FRAME_HDR_BYTES + payload_len;
    if out.capacity() < total {
        out.reserve(total);
    }
    let mut hdr = [0u8; FRAME_HDR_BYTES + 24];
    write_frame_hdr(&mut hdr[..FRAME_HDR_BYTES], MSG_LAUNCH_RESULT, payload_len);
    hdr[8..16].copy_from_slice(&req_id.to_le_bytes());
    hdr[16..24].copy_from_slice(&run_id.to_le_bytes());
    hdr[24] = 2;
    hdr[28..32].copy_from_slice(&code.to_le_bytes());
    out.extend_from_slice(&hdr);
    push_str(out, message);
}

pub fn encode_launch_failed(req_id: u64, run_id: u64, code: u32, message: &str) -> Vec<u8> {
    let mut out = Vec::new();
    encode_launch_failed_into(&mut out, req_id, run_id, code, message);
    out
}

/// Encodes `MSG_RUN_EXITED` into a stack-resident 20-byte frame.
#[inline]
pub fn encode_run_exited_bytes(run_id: u64, exit_code: i32) -> [u8; FRAME_HDR_BYTES + 12] {
    let mut out = [0u8; FRAME_HDR_BYTES + 12];
    write_frame_hdr(&mut out, MSG_RUN_EXITED, 12);
    out[8..16].copy_from_slice(&run_id.to_le_bytes());
    out[16..20].copy_from_slice(&exit_code.to_le_bytes());
    out
}

pub fn encode_run_exited(run_id: u64, exit_code: i32) -> Vec<u8> {
    encode_run_exited_bytes(run_id, exit_code).to_vec()
}

/// Encodes a clock heartbeat frame into a stack-resident 16-byte buffer.
#[inline]
pub fn encode_clock_bytes(millis: u64) -> [u8; FRAME_HDR_BYTES + 8] {
    let mut out = [0u8; FRAME_HDR_BYTES + 8];
    write_frame_hdr(&mut out, MSG_HEARTBEAT, 8);
    out[8..16].copy_from_slice(&millis.to_le_bytes());
    out
}

/// Tells the clock of this Windows in milliseconds since 1970.
pub fn encode_clock(millis: u64) -> Vec<u8> {
    encode_clock_bytes(millis).to_vec()
}

/// Encodes a heartbeat acknowledgement frame into a stack-resident 16-byte buffer.
#[inline]
pub fn encode_heartbeat_ack_bytes(millis: u64) -> [u8; FRAME_HDR_BYTES + 8] {
    let mut out = [0u8; FRAME_HDR_BYTES + 8];
    write_frame_hdr(&mut out, MSG_HEARTBEAT_ACK, 8);
    out[8..16].copy_from_slice(&millis.to_le_bytes());
    out
}

pub fn encode_heartbeat_ack(millis: u64) -> Vec<u8> {
    encode_heartbeat_ack_bytes(millis).to_vec()
}

/// Bounded zero-bounds-check RLE encoder writing directly into `out`, returning `false` as soon
/// as encoded output would exceed `max_bytes`.
#[inline]
pub fn encode_rle_bgra_bounded_into(bgra: &[u8], max_bytes: usize, out: &mut Vec<u8>) -> bool {
    out.clear();
    let (pixels, rem) = bgra.as_chunks::<4>();
    if !rem.is_empty() || pixels.is_empty() || max_bytes < 5 {
        return false;
    }
    let want = (bgra.len() / 8 + 16).min(max_bytes);
    if out.capacity() < want {
        out.reserve(want);
    }
    let mut i = 0usize;
    let total = pixels.len();
    while i < total {
        let px = pixels[i];
        let px_word = u32::from_ne_bytes(px);
        let limit = (i + 256).min(total);
        let mut run = 1usize;
        for &next in &pixels[i + 1..limit] {
            if u32::from_ne_bytes(next) != px_word {
                break;
            }
            run += 1;
        }
        if out.len() + 5 > max_bytes {
            out.clear();
            return false;
        }
        out.extend_from_slice(&[(run - 1) as u8, px[0], px[1], px[2], px[3]]);
        i += run;
    }
    true
}

/// Encodes tightly packed BGRA8 pixels directly into `out` reusing capacity.
#[inline]
pub fn encode_rle_bgra_into(bgra: &[u8], out: &mut Vec<u8>) {
    let _ = encode_rle_bgra_bounded_into(bgra, usize::MAX, out);
}

fn encode_rle_bgra_bounded(bgra: &[u8], max_bytes: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    encode_rle_bgra_bounded_into(bgra, max_bytes, &mut out).then_some(out)
}

/// Encodes tightly packed BGRA8 pixels into bounded 5-byte RLE spans `[count-1, B, G, R, A]`.
pub fn encode_rle_bgra(bgra: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    encode_rle_bgra_into(bgra, &mut out);
    out
}

/// Returns the deterministic transmitted raster dimensions `(wire_w, wire_h)` for a given raw
/// Win32 window capture size `(raw_w, raw_h)`.
///
/// Depends strictly on `(raw_w, raw_h)` — NEVER on pixel compressibility — so switching between
/// solid and noisy/alternating content never changes window geometry or shifts pointer offsets.
/// Any window whose raw BGRA buffer fits inside `MAX_WIN_FRAME_DATA_BYTES` (16 MiB - 32) stays
/// 1:1 exact; larger windows halve via `div_ceil(2)` until raw bytes fit within the cap.
pub fn wire_raster_dims(raw_w: u32, raw_h: u32) -> Option<(u32, u32)> {
    if raw_w == 0 || raw_h == 0 {
        return None;
    }
    let mut w = raw_w;
    let mut h = raw_h;
    for _ in 0..4 {
        let bytes = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
        if bytes <= MAX_WIN_FRAME_DATA_BYTES {
            return Some((w, h));
        }
        w = w.div_ceil(2).max(1);
        h = h.div_ceil(2).max(1);
    }
    None
}

/// 2×2 box-average downsampler writing directly into `out` reusing capacity, with a branchless
/// division-free `(a + b + c + d + 2) >> 2` interior loop and exact rounding on odd edges.
pub fn downsample_bgra_box2x2_into(
    width: u32,
    height: u32,
    src: &[u8],
    out: &mut Vec<u8>,
) -> (u32, u32) {
    out.clear();
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return (0, 0);
    }
    let Some(expected) = w.checked_mul(h).and_then(|px| px.checked_mul(4)) else {
        return (0, 0);
    };
    if src.len() < expected {
        return (0, 0);
    }
    let nw = width.div_ceil(2).max(1) as usize;
    let nh = height.div_ceil(2).max(1) as usize;
    let stride = w * 4;
    let out_bytes = nw * nh * 4;
    if out.capacity() < out_bytes {
        out.reserve(out_bytes);
    }

    let even_w_pairs = w / 2;
    let odd_w = w & 1 == 1;
    let even_h_pairs = h / 2;
    let odd_h = h & 1 == 1;
    let even_row_bytes = even_w_pairs * 8;

    for oy in 0..even_h_pairs {
        let r0_start = (oy * 2) * stride;
        let r1_start = r0_start + stride;
        let (r0_pairs, _) = src[r0_start..r0_start + even_row_bytes].as_chunks::<8>();
        let (r1_pairs, _) = src[r1_start..r1_start + even_row_bytes].as_chunks::<8>();
        for (&a, &b) in r0_pairs.iter().zip(r1_pairs.iter()) {
            let b0 = ((u32::from(a[0]) + u32::from(a[4]) + u32::from(b[0]) + u32::from(b[4]) + 2)
                >> 2) as u8;
            let b1 = ((u32::from(a[1]) + u32::from(a[5]) + u32::from(b[1]) + u32::from(b[5]) + 2)
                >> 2) as u8;
            let b2 = ((u32::from(a[2]) + u32::from(a[6]) + u32::from(b[2]) + u32::from(b[6]) + 2)
                >> 2) as u8;
            let b3 = ((u32::from(a[3]) + u32::from(a[7]) + u32::from(b[3]) + u32::from(b[7]) + 2)
                >> 2) as u8;
            out.extend_from_slice(&[b0, b1, b2, b3]);
        }
        if odd_w {
            let p0 = &src[r0_start + even_row_bytes..r0_start + stride];
            let p1 = &src[r1_start + even_row_bytes..r1_start + stride];
            let b0 = ((u32::from(p0[0]) + u32::from(p1[0]) + 1) >> 1) as u8;
            let b1 = ((u32::from(p0[1]) + u32::from(p1[1]) + 1) >> 1) as u8;
            let b2 = ((u32::from(p0[2]) + u32::from(p1[2]) + 1) >> 1) as u8;
            let b3 = ((u32::from(p0[3]) + u32::from(p1[3]) + 1) >> 1) as u8;
            out.extend_from_slice(&[b0, b1, b2, b3]);
        }
    }

    if odd_h {
        let r0_start = (even_h_pairs * 2) * stride;
        let (r0_pairs, _) = src[r0_start..r0_start + even_row_bytes].as_chunks::<8>();
        for &a in r0_pairs {
            let b0 = ((u32::from(a[0]) + u32::from(a[4]) + 1) >> 1) as u8;
            let b1 = ((u32::from(a[1]) + u32::from(a[5]) + 1) >> 1) as u8;
            let b2 = ((u32::from(a[2]) + u32::from(a[6]) + 1) >> 1) as u8;
            let b3 = ((u32::from(a[3]) + u32::from(a[7]) + 1) >> 1) as u8;
            out.extend_from_slice(&[b0, b1, b2, b3]);
        }
        if odd_w {
            out.extend_from_slice(&src[r0_start + even_row_bytes..r0_start + stride]);
        }
    }

    (nw as u32, nh as u32)
}

/// 2×2 box-average downsampler (rounding half-up, handling odd trailing columns/rows by averaging
/// only in-bounds source pixels so 1-px hairlines and alternating lines are retained).
pub fn downsample_bgra_box2x2(width: u32, height: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut out = Vec::new();
    let (nw, nh) = downsample_bgra_box2x2_into(width, height, src, &mut out);
    (nw, nh, out)
}

/// Selects a deterministic, bounded wire frame guaranteed to satisfy
/// `WIN_FRAME_PREFIX_BYTES + data.len() <= MAX_PIXEL_PAYLOAD` while keeping transmitted raster
/// dimensions invariant across solid vs noisy pixel content.
pub fn select_wire_frame(
    width: u32,
    height: u32,
    bgra: &[u8],
) -> Option<(u32, u32, FrameEncoding, Vec<u8>)> {
    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    if width == 0 || height == 0 || bgra.len() != expected {
        return None;
    }
    let (target_w, target_h) = wire_raster_dims(width, height)?;
    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur_buf: Option<Vec<u8>> = None;
    while cur_w > target_w || cur_h > target_h {
        let src: &[u8] = cur_buf.as_deref().unwrap_or(bgra);
        let (nw, nh, next) = downsample_bgra_box2x2(cur_w, cur_h, src);
        cur_w = nw;
        cur_h = nh;
        cur_buf = Some(next);
    }
    let src: &[u8] = cur_buf.as_deref().unwrap_or(bgra);
    let max_rle = src.len().saturating_sub(1).min(MAX_WIN_FRAME_DATA_BYTES);
    if let Some(rle) = encode_rle_bgra_bounded(src, max_rle) {
        return Some((cur_w, cur_h, FrameEncoding::RleBgra, rle));
    }
    if src.len() <= MAX_WIN_FRAME_DATA_BYTES {
        let owned = cur_buf.unwrap_or_else(|| bgra.to_vec());
        return Some((cur_w, cur_h, FrameEncoding::RawBgra, owned));
    }
    None
}

fn scale_axis_inclusive(v: u32, src_len: u32, dst_len: u32) -> i32 {
    if src_len <= 1 || dst_len <= 1 || v == 0 {
        return 0;
    }
    if v >= src_len - 1 {
        return (dst_len - 1) as i32;
    }
    let scaled = (u64::from(v) * u64::from(dst_len) + u64::from(src_len) / 2) / u64::from(src_len);
    scaled.min(u64::from(dst_len - 1)) as i32
}

/// Maps a host `MOTION (ev_x, ev_y)` coordinate in transmitted frame space `(sent_w, sent_h)`
/// back into the live Win32 window rectangle `(win_w, win_h)`, preserving edges and centers
/// accurately on both even and odd dimensions (and staying exact 1:1 when unscaled).
pub fn map_motion_to_window_offset(
    ev_x: u32,
    ev_y: u32,
    sent_w: u32,
    sent_h: u32,
    win_w: i32,
    win_h: i32,
) -> (i32, i32) {
    if win_w <= 0 || win_h <= 0 {
        return (0, 0);
    }
    let dst_w = win_w as u32;
    let dst_h = win_h as u32;
    if sent_w == 0 || sent_h == 0 || (sent_w == dst_w && sent_h == dst_h) {
        return (
            ev_x.min(dst_w.saturating_sub(1)) as i32,
            ev_y.min(dst_h.saturating_sub(1)) as i32,
        );
    }
    (
        scale_axis_inclusive(ev_x, sent_w, dst_w),
        scale_axis_inclusive(ev_y, sent_h, dst_h),
    )
}

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Word-chunked 64-bit pixel-buffer hash seeded with `(width, height, byte_len)` for fast
/// unchanged-frame detection (~8× faster than byte-wise FNV-1a at `opt-level = "z"` while
/// distinguishing equal-area aspect-ratio resizes like `800×600` vs `600×800` with identical bytes).
pub fn hash_bgra_frame(width: u32, height: u32, bytes: &[u8]) -> u64 {
    let dims = (u64::from(width) << 32) | u64::from(height);
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ dims;
    h = h.wrapping_mul(0x0100_0000_01b3) ^ (bytes.len() as u64);
    h = h.wrapping_mul(0x0100_0000_01b3);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &c in chunks {
        let word = u64::from_le_bytes(c);
        h ^= word;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in rem {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

/// Exact raw-capture frame identity `(raw_width, raw_height, content_hash)` used to skip
/// unchanged captures without suppressing equal-area resizes or downsampled repeats.
pub type FrameSignature = (u32, u32, u64);

/// Worker-encoded frame ready for zero-copy enqueue into [`OutboundTxQueue`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedFrame {
    pub raw_width: u32,
    pub raw_height: u32,
    pub wire_width: u32,
    pub wire_height: u32,
    pub hash: u64,
    pub encoding: FrameEncoding,
    pub data: Vec<u8>,
}

impl EncodedFrame {
    pub const fn signature(&self) -> FrameSignature {
        (self.raw_width, self.raw_height, self.hash)
    }
}

/// Hashes raw BGRA pixels with `(width, height)`, skips unchanged captures with zero allocation
/// when `last_sig == Some((width, height, hash))`, and runs deterministic wire encoding otherwise.
pub fn encode_changed_frame(
    width: u32,
    height: u32,
    bgra: &[u8],
    last_sig: Option<FrameSignature>,
) -> Option<EncodedFrame> {
    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    if width == 0 || height == 0 || bgra.len() != expected {
        return None;
    }
    let hash = hash_bgra_frame(width, height, bgra);
    if last_sig == Some((width, height, hash)) {
        return None;
    }
    let (wire_width, wire_height, encoding, data) = select_wire_frame(width, height, bgra)?;
    Some(EncodedFrame {
        raw_width: width,
        raw_height: height,
        wire_width,
        wire_height,
        hash,
        encoding,
        data,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostFrame {
    /// A message that this agent does not know.
    Unknown,
    HelloAck {
        agent_gen: u64,
        caps: u32,
    },
    WinMapped {
        local_win_id: u32,
        host_id: u64,
        host_token: u64,
        min_commit_seq: u64,
    },
    WinEvent {
        kind: u16,
        a: u32,
        b: u32,
        local_win_id: u32,
        host_token: u64,
        scale_milli: u64,
        state_flags: u64,
    },
    LaunchApp {
        req_id: u64,
        run_id: u64,
        exe_path: String,
        args: Vec<String>,
        working_dir: String,
    },
    Heartbeat {
        millis: u64,
    },
    HeartbeatAck {
        millis: u64,
    },
    /// The desktop is dark or light. It comes before the first program and at each change.
    Look {
        dark: bool,
    },
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.buf.len() {
            return None;
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Some(s)
    }
    fn u16(&mut self) -> Option<u16> {
        let b = self.take(2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Option<u64> {
        let b = self.take(8)?;
        Some(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn string(&mut self) -> Option<String> {
        let len = usize::from(self.u16()?);
        let bytes = self.take(len)?;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }
    fn is_eof(&self) -> bool {
        self.pos == self.buf.len()
    }
}

pub struct HostFrameDecoder {
    buf: Vec<u8>,
    read_off: usize,
}

impl HostFrameDecoder {
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            read_off: 0,
        }
    }

    pub fn push(&mut self, chunk: &[u8]) {
        if self.read_off > 0 && self.read_off == self.buf.len() {
            self.buf.clear();
            self.read_off = 0;
        }
        self.buf.extend_from_slice(chunk);
    }

    /// The next message, or `None` until the rest of it is there. A message of an unknown type is
    /// [`HostFrame::Unknown`], because a newer CranOS can send one to an older agent.
    pub fn pop(&mut self) -> Result<Option<HostFrame>, &'static str> {
        let avail = self.buf.len().saturating_sub(self.read_off);
        if avail < FRAME_HDR_BYTES {
            return Ok(None);
        }
        let hdr = &self.buf[self.read_off..self.read_off + FRAME_HDR_BYTES];
        let msg_type = u16::from_le_bytes([hdr[0], hdr[1]]);
        let flags = u16::from_le_bytes([hdr[2], hdr[3]]);
        let payload_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        if flags != 0 || payload_len > MAX_CONTROL_PAYLOAD {
            return Err("invalid host frame header");
        }
        let total = FRAME_HDR_BYTES + payload_len;
        if avail < total {
            return Ok(None);
        }
        let payload = &self.buf[self.read_off + FRAME_HDR_BYTES..self.read_off + total];
        let mut c = Cursor::new(payload);
        let frame = match msg_type {
            MSG_HELLO_ACK => {
                let agent_gen = c.u64().ok_or("bad hello_ack")?;
                let caps = c.u32().ok_or("bad hello_ack")?;
                if !c.is_eof() {
                    return Err("trailing hello_ack bytes");
                }
                HostFrame::HelloAck { agent_gen, caps }
            }
            MSG_WIN_MAPPED => {
                let local_win_id = c.u32().ok_or("bad win_mapped")?;
                let _pad = c.u32().ok_or("bad win_mapped")?;
                let host_id = c.u64().ok_or("bad win_mapped")?;
                let host_token = c.u64().ok_or("bad win_mapped")?;
                let min_commit_seq = c.u64().ok_or("bad win_mapped")?;
                if !c.is_eof() {
                    return Err("trailing win_mapped bytes");
                }
                HostFrame::WinMapped {
                    local_win_id,
                    host_id,
                    host_token,
                    min_commit_seq,
                }
            }
            MSG_WIN_EVENT => {
                let kind = c.u16().ok_or("bad win_event")?;
                let _pad = c.u16().ok_or("bad win_event")?;
                let a = c.u32().ok_or("bad win_event")?;
                let b = c.u32().ok_or("bad win_event")?;
                let local_win_id = c.u32().ok_or("bad win_event")?;
                let host_token = c.u64().ok_or("bad win_event")?;
                let scale_milli = c.u64().ok_or("bad win_event")?;
                let state_flags = c.u64().ok_or("bad win_event")?;
                if !c.is_eof() {
                    return Err("trailing win_event bytes");
                }
                HostFrame::WinEvent {
                    kind,
                    a,
                    b,
                    local_win_id,
                    host_token,
                    scale_milli,
                    state_flags,
                }
            }
            MSG_LAUNCH_APP => {
                let req_id = c.u64().ok_or("bad launch_app")?;
                let run_id = c.u64().ok_or("bad launch_app")?;
                let exe_path = c.string().ok_or("bad launch_app")?;
                let working_dir = c.string().ok_or("bad launch_app")?;
                let argc = usize::from(c.u16().ok_or("bad launch_app")?);
                if argc > 64 {
                    return Err("too many launch args");
                }
                let mut args = Vec::with_capacity(argc);
                for _ in 0..argc {
                    args.push(c.string().ok_or("bad launch_app arg")?);
                }
                if !c.is_eof() {
                    return Err("trailing launch_app bytes");
                }
                HostFrame::LaunchApp {
                    req_id,
                    run_id,
                    exe_path,
                    args,
                    working_dir,
                }
            }
            MSG_HEARTBEAT => {
                let millis = c.u64().ok_or("bad heartbeat")?;
                HostFrame::Heartbeat { millis }
            }
            MSG_HEARTBEAT_ACK => {
                let millis = c.u64().ok_or("bad heartbeat_ack")?;
                HostFrame::HeartbeatAck { millis }
            }
            MSG_LOOK => {
                let dark = c.take(1).ok_or("bad look")?[0] == 1;
                HostFrame::Look { dark }
            }
            _ => HostFrame::Unknown,
        };
        self.read_off += total;
        if self.read_off == self.buf.len() {
            self.buf.clear();
            self.read_off = 0;
        } else if self.read_off >= 32 * 1024 {
            self.buf.drain(..self.read_off);
            self.read_off = 0;
        }
        Ok(Some(frame))
    }
}

/// Returns `true` when an incoming targeted `EV_KEY` key-down should re-assert Win32 foreground
/// focus on `target_hwnd` before synthesizing `SendInput(KEYBDINPUT)`.
///
/// Preserves transient owned popups/flyouts (`fg_owner_hwnd == target_hwnd`) while recovering from
/// Windows's cross-process foreground lock or post-modal focus handoff lag when another top-level
/// window (or desktop) holds Win32 foreground.
pub fn should_refocus_before_key(
    target_hwnd: u64,
    fg_hwnd: u64,
    fg_owner_hwnd: u64,
    pressed: bool,
) -> bool {
    pressed && target_hwnd != 0 && fg_hwnd != target_hwnd && fg_owner_hwnd != target_hwnd
}

pub const DEFAULT_AGENT_ADDR: &str = "10.77.0.1:47701";
pub const DEFAULT_MAX_LOG_BYTES: usize = 256 * 1024;
pub const DEFAULT_MOD_RELEASE_DWELL_MS: u64 = 0;
pub const MAX_MOD_RELEASE_DWELL_MS: u64 = 250;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentCliOptions {
    pub addr: String,
    pub include_unmanaged: bool,
    pub attach_console: bool,
    /// Windows starts this process as a service, see `clock`.
    pub service: bool,
    pub log_path: Option<String>,
    pub mod_release_dwell_ms: u64,
}

impl Default for AgentCliOptions {
    fn default() -> Self {
        Self {
            addr: String::from(DEFAULT_AGENT_ADDR),
            include_unmanaged: false,
            attach_console: false,
            service: false,
            log_path: None,
            mod_release_dwell_ms: DEFAULT_MOD_RELEASE_DWELL_MS,
        }
    }
}

/// Parses `cranos-win-agent.exe` CLI flags (`--addr`, `--include-unmanaged`, `--console`, `--service`, `--log`,
/// `--mod-release-dwell-ms`).
pub fn parse_cli_args<I, S>(args: I) -> AgentCliOptions
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut opts = AgentCliOptions::default();
    let mut iter = args.into_iter();
    while let Some(raw) = iter.next() {
        let arg = raw.as_ref();
        if arg == "--addr" {
            if let Some(v) = iter.next() {
                let s = v.as_ref().trim();
                if !s.is_empty() {
                    opts.addr = String::from(s);
                }
            }
        } else if let Some(v) = arg.strip_prefix("--addr=") {
            let s = v.trim();
            if !s.is_empty() {
                opts.addr = String::from(s);
            }
        } else if arg == "--include-unmanaged" {
            opts.include_unmanaged = true;
        } else if arg == "--console" {
            opts.attach_console = true;
        } else if arg == "--service" {
            opts.service = true;
        } else if arg == "--log" {
            if let Some(v) = iter.next() {
                let s = v.as_ref().trim();
                if !s.is_empty() {
                    opts.log_path = Some(String::from(s));
                }
            }
        } else if let Some(v) = arg.strip_prefix("--log=") {
            let s = v.trim();
            if !s.is_empty() {
                opts.log_path = Some(String::from(s));
            }
        } else if arg == "--mod-release-dwell-ms" {
            if let Some(v) = iter.next()
                && let Ok(ms) = v.as_ref().trim().parse::<u64>()
            {
                opts.mod_release_dwell_ms = ms.min(MAX_MOD_RELEASE_DWELL_MS);
            }
        } else if let Some(v) = arg.strip_prefix("--mod-release-dwell-ms=")
            && let Ok(ms) = v.trim().parse::<u64>()
        {
            opts.mod_release_dwell_ms = ms.min(MAX_MOD_RELEASE_DWELL_MS);
        }
    }
    opts
}

pub const MAX_QUEUED_WIN_EVENTS: usize = 4096;
pub const DEFAULT_EVENT_BATCH_LIMIT: usize = 32;

/// Returns `true` when `evdev_code` is a Linux evdev modifier key (Shift, Ctrl, Alt, Meta).
pub const fn is_modifier_evdev_key(evdev_code: u32) -> bool {
    modifier_bit(evdev_code) != 0
}

#[inline]
const fn modifier_bit(evdev_code: u32) -> u8 {
    match evdev_code {
        42 => 1 << 0,
        54 => 1 << 1,
        29 => 1 << 2,
        97 => 1 << 3,
        56 => 1 << 4,
        100 => 1 << 5,
        125 => 1 << 6,
        126 => 1 << 7,
        _ => 0,
    }
}

/// Encodes a compile-time ASCII byte literal into a NUL-terminated UTF-16 array with zero heap
/// allocation.
#[inline]
pub const fn ascii_to_utf16_nul<const N: usize>(ascii: &[u8]) -> [u16; N] {
    let mut out = [0u16; N];
    let mut i = 0usize;
    while i < ascii.len() && i + 1 < N {
        out[i] = ascii[i] as u16;
        i += 1;
    }
    out
}

/// Compares a UTF-16 code-unit slice against an ASCII byte slice case-insensitively with zero
/// heap allocation.
#[inline]
pub fn utf16_eq_ignore_ascii_case(wide: &[u16], ascii: &[u8]) -> bool {
    if wide.len() != ascii.len() {
        return false;
    }
    for (&u, &b) in wide.iter().zip(ascii.iter()) {
        if u > 0x7F || !(u as u8).eq_ignore_ascii_case(&b) {
            return false;
        }
    }
    true
}

/// Compares a UTF-16 code-unit slice against an exact ASCII byte slice with zero heap allocation.
#[inline]
pub fn utf16_eq_ascii(wide: &[u16], ascii: &[u8]) -> bool {
    if wide.len() != ascii.len() {
        return false;
    }
    for (&u, &b) in wide.iter().zip(ascii.iter()) {
        if u != u16::from(b) {
            return false;
        }
    }
    true
}

/// Returns `true` when `wide` matches one of the Windows shell chrome window classes excluded
/// from CranOS window enumeration, performing zero heap allocations.
#[inline]
pub fn is_ignored_shell_class_utf16(wide: &[u16]) -> bool {
    const IGNORED: [&[u8]; 8] = [
        b"Progman",
        b"WorkerW",
        b"Shell_TrayWnd",
        b"Shell_SecondaryTrayWnd",
        b"DV2ControlHost",
        b"Windows.UI.Core.CoreWindow",
        b"EdgeUiInputTopWndClass",
        b"CranOsWinAgentSessionMon",
    ];
    for name in IGNORED {
        if utf16_eq_ascii(wide, name) {
            return true;
        }
    }
    false
}

/// Returns the filename suffix of a UTF-16 Windows/POSIX path without allocating the full path.
#[inline]
pub fn utf16_basename_slice(path: &[u16]) -> &[u16] {
    let mut idx = path.len();
    while idx > 0 {
        idx -= 1;
        if path[idx] == u16::from(b'\\') || path[idx] == u16::from(b'/') {
            return &path[idx + 1..];
        }
    }
    path
}

/// Formats `[{elapsed_ms:>8}ms] {msg}` directly into `out` without `core::fmt`.
#[inline]
pub fn format_log_line_into(out: &mut String, elapsed_ms: u128, msg: &str) {
    out.clear();
    let mut digits = [0u8; 39];
    let mut di = digits.len();
    let mut v = elapsed_ms;
    if v == 0 {
        di -= 1;
        digits[di] = b'0';
    } else {
        while v > 0 {
            di -= 1;
            digits[di] = b'0' + (v % 10) as u8;
            v /= 10;
        }
    }
    let dlen = digits.len() - di;
    let pad = 8usize.saturating_sub(dlen);
    let need = 5 + pad + dlen + msg.len();
    if out.capacity() < need {
        out.reserve(need);
    }
    out.push('[');
    for _ in 0..pad {
        out.push(' ');
    }
    if let Ok(num) = core::str::from_utf8(&digits[di..]) {
        out.push_str(num);
    }
    out.push_str("ms] ");
    out.push_str(msg);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueuedWinEvent {
    pub kind: u16,
    pub a: u32,
    pub b: u32,
    pub local_win_id: u32,
    pub host_token: u64,
    pub state_flags: u64,
}

impl QueuedWinEvent {
    pub const fn resize_request(&self) -> u32 {
        (self.state_flags >> REQUEST_SHIFT) as u32
    }
}

/// Per-window resize-request acknowledgement tracker for `CAP_FRAME_REQUEST`.
///
/// Tracks the newest non-zero resize request already applied via `SetWindowPos` on the active
/// connection (`applied`) and whether a post-apply capture carrying that exact request number has
/// been accepted into [`OutboundTxQueue`] (`acked`). Keeping `applied` persistent after enqueue
/// guarantees that if a later changed frame replaces an unsent forced reply in `OutboundTxQueue`
/// under TX backpressure, the replacement frame still carries `applied` to the receiver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResizeAckTracker {
    applied: u32,
    acked: u32,
}

impl ResizeAckTracker {
    pub const fn new() -> Self {
        Self {
            applied: 0,
            acked: 0,
        }
    }

    /// Resets state on disconnect, session lock, or surviving-window reconnect (`WinMapped`),
    /// matching the host retiring open resize requests on those transitions.
    pub fn reset(&mut self) {
        self.applied = 0;
        self.acked = 0;
    }

    /// Records that an `EV_RESIZE` carrying `state_flags` has just been applied to the Win32
    /// window. Zero request numbers (focus corrections or old hosts) never erase a newer applied
    /// request.
    pub fn record_applied_state_flags(&mut self, state_flags: u64) {
        let req = (state_flags >> REQUEST_SHIFT) as u32;
        if req != 0 {
            self.applied = req;
            if self.acked == req {
                self.acked = 0;
            }
        }
    }

    /// Request number to snapshot at capture submission time (strictly AFTER `SetWindowPos`).
    pub const fn applied_request(&self) -> u32 {
        self.applied
    }

    /// Returns `true` while an applied resize still needs a post-apply frame accepted by TX.
    pub const fn needs_ack(&self) -> bool {
        self.applied != 0 && self.acked != self.applied
    }

    /// Returns `true` when a completed capture stamped with `captured_request` MUST NOT be skipped
    /// as unchanged because it answers the still-unacknowledged applied resize.
    pub const fn should_force_send(&self, captured_request: u32) -> bool {
        self.needs_ack() && captured_request == self.applied
    }

    /// Marks the applied resize acknowledged ONLY when `captured_request` matches `self.applied`
    /// and [`OutboundTxQueue::enqueue_win_frame`] accepted the frame.
    pub fn record_enqueued(&mut self, captured_request: u32) {
        if captured_request != 0 && captured_request == self.applied {
            self.acked = captured_request;
        }
    }
}

/// Ordered inbound event queue that:
/// 1. Preserves strict FIFO order across pointer, focus, close, and keyboard events.
/// 2. Coalesces adjacent zero-gap redundant `[Modifier UP, same Modifier DOWN]` pairs on the exact
///    same `(local_win_id, host_token)` (turning rapid per-character Shift flaps into held spans).
/// 3. Splits modifier-state transitions across 4 ms event-loop ticks whenever non-modifier keys
///    were already dispatched in the same tick, preventing `Shift UP` / `Ctrl UP` / `Shift DOWN`
///    from racing ahead of WinUI / RichEdit message queues reading live modifier state.
#[derive(Clone, Debug, Default)]
pub struct WinEventQueue {
    queue: VecDeque<QueuedWinEvent>,
    /// Tracks `(local_win_id, evdev_mod_code)` currently held in Win32 via `SendInput` so an
    /// unexpected window unmap or TCP disconnect mid-burst never leaves a modifier stuck down.
    dispatched_mods: Vec<(u32, u32)>,
    /// Timestamp of the last dispatched non-modifier key `(local_win_id, host_token, when)` used
    /// to anchor an optional non-blocking modifier-release dwell without extending on repeated
    /// polls.
    last_non_mod_key_dispatch: Option<(u32, u64, Instant)>,
}

impl WinEventQueue {
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            dispatched_mods: Vec::new(),
            last_non_mod_key_dispatch: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Records the outcome of an actually-attempted `SendInput` for a key event on
    /// `(local_win_id, host_token)` at completion timestamp `completed_at`.
    /// - Failed or skipped dispatches (`!succeeded`) never alter held modifier state and never
    ///   arm or extend `last_non_mod_key_dispatch`.
    /// - Successful modifier presses/releases update `dispatched_mods` (and a successful release
    ///   clears any pending dwell anchor for that target).
    /// - Successful non-modifier key dispatches anchor `last_non_mod_key_dispatch` to
    ///   `completed_at` so any opt-in modifier-release dwell measures real post-`SendInput` hold
    ///   time rather than batch dequeue time.
    pub fn record_key_dispatch_at(
        &mut self,
        local_win_id: u32,
        host_token: u64,
        evdev_code: u32,
        pressed: bool,
        succeeded: bool,
        completed_at: Instant,
    ) {
        if !succeeded {
            return;
        }
        if is_modifier_evdev_key(evdev_code) {
            self.record_modifier_dispatch(local_win_id, evdev_code, pressed, true);
            if !pressed
                && self
                    .last_non_mod_key_dispatch
                    .is_some_and(|(w, t, _)| (w, t) == (local_win_id, host_token))
            {
                self.last_non_mod_key_dispatch = None;
            }
        } else {
            self.last_non_mod_key_dispatch = Some((local_win_id, host_token, completed_at));
        }
    }

    /// Records the outcome of an actually-attempted `SendInput` for a modifier key on
    /// `local_win_id`. Only a confirmed successful `SendInput` updates the held modifier set:
    /// - Successful key-down (`pressed && succeeded`) adds `(local_win_id, evdev_code)`.
    /// - Successful key-up (`!pressed && succeeded`) clears `(local_win_id, evdev_code)`.
    /// - Failed key-up (`!pressed && !succeeded`) intentionally preserves the held bit so a
    ///   subsequent window unmap, session lock, or disconnect still releases the stuck modifier.
    pub fn record_modifier_dispatch(
        &mut self,
        local_win_id: u32,
        evdev_code: u32,
        pressed: bool,
        succeeded: bool,
    ) {
        if !succeeded || !is_modifier_evdev_key(evdev_code) {
            return;
        }
        if pressed {
            if !self.dispatched_mods.contains(&(local_win_id, evdev_code)) {
                self.dispatched_mods.push((local_win_id, evdev_code));
            }
        } else {
            self.dispatched_mods
                .retain(|&(wid, c)| !(wid == local_win_id && c == evdev_code));
        }
    }

    /// Clears all queued events on disconnect or session lock and writes deduplicated modifier
    /// key-up evdev codes into `out` reusing capacity.
    pub fn take_all_modifier_releases_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        self.last_non_mod_key_dispatch = None;
        if self.dispatched_mods.is_empty() && self.queue.is_empty() {
            return;
        }
        let mut out_mask = 0u8;
        for (_, code) in self.dispatched_mods.drain(..) {
            let bit = modifier_bit(code);
            if bit != 0 && (out_mask & bit) == 0 {
                out_mask |= bit;
                out.push(code);
            }
        }
        let mut undispatched_downs: Vec<(u32, u32)> = Vec::new();
        for ev in self.queue.drain(..) {
            let bit = if ev.kind == EV_KEY {
                modifier_bit(ev.a)
            } else {
                0
            };
            if bit != 0 {
                if ev.b != 0 {
                    if !undispatched_downs.contains(&(ev.local_win_id, ev.a)) {
                        undispatched_downs.push((ev.local_win_id, ev.a));
                    }
                } else if !undispatched_downs.contains(&(ev.local_win_id, ev.a)) {
                    if (out_mask & bit) == 0 {
                        out_mask |= bit;
                        out.push(ev.a);
                    }
                } else {
                    undispatched_downs.retain(|&(w, c)| !(w == ev.local_win_id && c == ev.a));
                }
            }
        }
    }

    /// Clears all queued events on disconnect or session lock and returns deduplicated modifier
    /// key-up evdev codes for all currently-held dispatched modifiers (plus any queued bare
    /// releases not preceded by an undispatched press in the same queue).
    pub fn take_all_modifier_releases(&mut self) -> Vec<u32> {
        let mut releases = Vec::new();
        self.take_all_modifier_releases_into(&mut releases);
        releases
    }

    /// Removes queued events for an unmapped window and writes deduplicated modifier key-up
    /// evdev codes into `out` with zero temporary heap allocation.
    pub fn take_window_modifier_releases_into(&mut self, local_win_id: u32, out: &mut Vec<u32>) {
        out.clear();
        if self
            .last_non_mod_key_dispatch
            .is_some_and(|(wid, _, _)| wid == local_win_id)
        {
            self.last_non_mod_key_dispatch = None;
        }
        let mut cand_mask = 0u8;
        let mut surviving_mask = 0u8;
        self.dispatched_mods.retain(|&(wid, code)| {
            let bit = modifier_bit(code);
            if wid == local_win_id {
                if bit != 0 && (cand_mask & bit) == 0 {
                    cand_mask |= bit;
                    out.push(code);
                }
                false
            } else {
                surviving_mask |= bit;
                true
            }
        });
        let mut undispatched_mask = 0u8;
        self.queue.retain(|ev| {
            if ev.local_win_id == local_win_id {
                let bit = if ev.kind == EV_KEY {
                    modifier_bit(ev.a)
                } else {
                    0
                };
                if bit != 0 {
                    if ev.b != 0 {
                        undispatched_mask |= bit;
                    } else if (undispatched_mask & bit) == 0 {
                        if (cand_mask & bit) == 0 {
                            cand_mask |= bit;
                            out.push(ev.a);
                        }
                    } else {
                        undispatched_mask &= !bit;
                    }
                }
                false
            } else {
                true
            }
        });
        if surviving_mask != 0 {
            out.retain(|&code| (surviving_mask & modifier_bit(code)) == 0);
        }
    }

    /// Removes queued events for an unmapped window and returns deduplicated modifier key-up
    /// evdev codes (held for that window or bare-queued for it, excluding modifiers still held by
    /// a surviving window) so global Win32 modifier state never sticks when a window closes.
    pub fn take_window_modifier_releases(&mut self, local_win_id: u32) -> Vec<u32> {
        let mut candidates = Vec::new();
        self.take_window_modifier_releases_into(local_win_id, &mut candidates);
        candidates
    }

    pub fn push(&mut self, mut ev: QueuedWinEvent) {
        // Coalesce adjacent redundant `[Mod UP, same Mod DOWN]` on the same window.
        if ev.kind == EV_KEY
            && ev.b != 0
            && is_modifier_evdev_key(ev.a)
            && let Some(back) = self.queue.back()
            && back.kind == EV_KEY
            && back.a == ev.a
            && back.b == 0
            && back.local_win_id == ev.local_win_id
            && back.host_token == ev.host_token
        {
            self.queue.pop_back();
            return;
        }
        // Coalesce consecutive pointer moves on the same window.
        if ev.kind == EV_MOTION
            && let Some(back) = self.queue.back_mut()
            && back.kind == EV_MOTION
            && back.local_win_id == ev.local_win_id
            && back.host_token == ev.host_token
        {
            *back = ev;
            return;
        }
        // Keep at most one pending resize per `(local_win_id, host_token)` at any queue position.
        if ev.kind == EV_RESIZE
            && let Some(pos) = self.queue.iter().position(|e| {
                e.kind == EV_RESIZE
                    && e.local_win_id == ev.local_win_id
                    && e.host_token == ev.host_token
            })
            && let Some(old) = self.queue.remove(pos)
            && ev.resize_request() == 0
            && old.resize_request() != 0
        {
            ev.state_flags =
                (ev.state_flags & 0xFFFF_FFFF) | (u64::from(old.resize_request()) << REQUEST_SHIFT);
        }
        if self.queue.len() >= MAX_QUEUED_WIN_EVENTS {
            if let Some(pos) = self.queue.iter().position(|e| e.kind == EV_MOTION) {
                self.queue.remove(pos);
            } else if let Some(pos) = self.queue.iter().position(|e| {
                e.kind != EV_RESIZE && !(e.kind == EV_KEY && e.b == 0 && is_modifier_evdev_key(e.a))
            }) {
                self.queue.remove(pos);
            } else {
                self.queue.pop_front();
            }
        }
        self.queue.push_back(ev);
    }

    /// Pops one tick's ordered batch (at most `max_events`) with zero extra modifier-release dwell.
    pub fn pop_tick_batch(&mut self, max_events: usize) -> Vec<QueuedWinEvent> {
        self.pop_tick_batch_at(max_events, Instant::now(), Duration::ZERO)
    }

    /// Pops one tick's ordered batch (at most `max_events`) into reusable `out` at timestamp `now`,
    /// performing zero steady-state heap allocation.
    pub fn pop_tick_batch_into(
        &mut self,
        max_events: usize,
        now: Instant,
        mod_release_dwell: Duration,
        out: &mut Vec<QueuedWinEvent>,
    ) {
        out.clear();
        if !mod_release_dwell.is_zero()
            && let Some((last_win, last_tok, last_at)) = self.last_non_mod_key_dispatch
            && let Some(&front) = self.queue.front()
        {
            let front_is_same_mod_up = front.kind == EV_KEY
                && front.b == 0
                && is_modifier_evdev_key(front.a)
                && (front.local_win_id, front.host_token) == (last_win, last_tok);
            if front_is_same_mod_up {
                let elapsed = now.saturating_duration_since(last_at);
                if elapsed < mod_release_dwell {
                    let needs_immediate_flush = self
                        .queue
                        .iter()
                        .skip_while(|e| {
                            e.kind == EV_KEY
                                && e.b == 0
                                && is_modifier_evdev_key(e.a)
                                && (e.local_win_id, e.host_token) == (last_win, last_tok)
                        })
                        .any(|e| {
                            e.kind != EV_KEY
                                || (e.local_win_id, e.host_token) != (last_win, last_tok)
                        });
                    if !needs_immediate_flush {
                        return;
                    }
                }
                self.last_non_mod_key_dispatch = None;
            }
        }

        let limit = max_events.max(1);
        let mut dispatched_non_mod_key = false;
        let mut dispatched_any_key = false;
        let mut dispatched_non_key = false;
        let mut key_target: Option<(u32, u64)> = None;

        while out.len() < limit {
            let Some(&next) = self.queue.front() else {
                break;
            };
            if next.kind == EV_KEY {
                if dispatched_non_key {
                    break;
                }
                let target = (next.local_win_id, next.host_token);
                if let Some(prev_target) = key_target
                    && prev_target != target
                {
                    break;
                }
                let is_mod = is_modifier_evdev_key(next.a);
                if is_mod && dispatched_non_mod_key {
                    break;
                }
                let ev = self.queue.pop_front().unwrap();
                key_target = Some(target);
                dispatched_any_key = true;
                if !is_mod {
                    dispatched_non_mod_key = true;
                } else if ev.b == 0
                    && self
                        .last_non_mod_key_dispatch
                        .is_some_and(|(w, t, _)| (w, t) == target)
                {
                    self.last_non_mod_key_dispatch = None;
                }
                out.push(ev);
            } else {
                if dispatched_any_key {
                    break;
                }
                dispatched_non_key = true;
                self.last_non_mod_key_dispatch = None;
                out.push(self.queue.pop_front().unwrap());
            }
        }
    }

    /// Pops one tick's ordered batch (at most `max_events`) at timestamp `now`, honoring an
    /// optional non-blocking `mod_release_dwell` anchored strictly at the last non-modifier key
    /// dispatch on the same `(local_win_id, host_token)`.
    pub fn pop_tick_batch_at(
        &mut self,
        max_events: usize,
        now: Instant,
        mod_release_dwell: Duration,
    ) -> Vec<QueuedWinEvent> {
        let mut out = Vec::new();
        self.pop_tick_batch_into(max_events, now, mod_release_dwell, &mut out);
        out
    }
}

/// Appends `line` (ensuring a trailing `\n`) directly onto `buf` in-place while bounding byte
/// length `<= max_bytes` without allocating a second `String`.
pub fn append_bounded_log_into(buf: &mut String, line: &str, max_bytes: usize) {
    if max_bytes == 0 {
        buf.clear();
        return;
    }
    if !buf.is_empty() && !buf.ends_with('\n') {
        buf.push('\n');
    }
    buf.push_str(line);
    if !line.ends_with('\n') {
        buf.push('\n');
    }
    if buf.len() <= max_bytes {
        return;
    }
    let excess = buf.len() - max_bytes;
    let mut cut = excess;
    while cut < buf.len() && !buf.is_char_boundary(cut) {
        cut += 1;
    }
    let drop_prefix = if let Some(nl_rel) = buf[cut..].find('\n') {
        let after_nl = cut + nl_rel + 1;
        if after_nl < buf.len() { after_nl } else { cut }
    } else {
        cut
    };
    buf.drain(..drop_prefix);
}

/// Appends `line` (ensuring a trailing `\n`) to `existing` while keeping the resulting byte count
/// `<= max_bytes` by trimming whole leading lines (or tail UTF-8 bytes when a single line exceeds
/// `max_bytes`).
pub fn append_bounded_log(existing: &str, line: &str, max_bytes: usize) -> String {
    if max_bytes == 0 {
        return String::new();
    }
    let mut combined = String::with_capacity(existing.len() + line.len() + 2);
    combined.push_str(existing);
    append_bounded_log_into(&mut combined, line, max_bytes);
    combined
}

const INLINE_CONTROL_CAP: usize = 48;

enum ControlBuf {
    Inline {
        bytes: [u8; INLINE_CONTROL_CAP],
        len: u8,
    },
    Heap(Vec<u8>),
}

impl ControlBuf {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { bytes, len } => &bytes[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Heap(v) => v.len(),
        }
    }
}

enum TxPayload {
    Control(ControlBuf),
    WinFrame {
        header: WinFrameHeader,
        data: Vec<u8>,
    },
}

impl TxPayload {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Control(buf) => buf.len(),
            Self::WinFrame { header, data } => header.len() + data.len(),
        }
    }

    #[inline]
    fn remaining_slice(&self, offset: usize) -> &[u8] {
        match self {
            Self::Control(buf) => &buf.as_slice()[offset..],
            Self::WinFrame { header, data } => {
                let hdr_len = header.len();
                if offset < hdr_len {
                    &header.as_slice()[offset..]
                } else {
                    &data[offset - hdr_len..]
                }
            }
        }
    }
}

/// Cursor-indexed non-blocking outbound wire queue with control-frame priority and bounded
/// per-window latest-only pixel frame replacement.
///
/// - Eliminates `O(N)` `Vec::drain(..n)` shifts on partial TCP writes (`O(1)` offset advance).
/// - Streams pixel frames zero-copy from their 40- or 44-byte wire header + worker-encoded payload.
/// - Stores control frames `<= 48` bytes inline without heap allocation (`push_control_slice`).
/// - Never splits or drops an already-started `in_flight` TCP frame (preserving wire framing
///   across session lock, window unmap, and backpressure).
/// - Keeps at most one unsent pixel frame per `local_win_id` (updated in place to preserve FIFO
///   fairness across sibling windows) within `max_queued_frame_bytes`.
pub struct OutboundTxQueue {
    in_flight: Option<(TxPayload, usize)>,
    control: VecDeque<ControlBuf>,
    frames: VecDeque<(u32, WinFrameHeader, Vec<u8>)>,
    queued_frame_bytes: usize,
    max_queued_frame_bytes: usize,
}

impl OutboundTxQueue {
    pub fn new() -> Self {
        Self::with_max_frame_bytes(MAX_QUEUED_TX_FRAME_BYTES)
    }

    pub fn with_max_frame_bytes(max_queued_frame_bytes: usize) -> Self {
        Self {
            in_flight: None,
            control: VecDeque::new(),
            frames: VecDeque::new(),
            queued_frame_bytes: 0,
            max_queued_frame_bytes,
        }
    }

    /// Enqueues a control frame from a slice, storing frames `<= 48` bytes inline with zero heap
    /// allocation (e.g., stream magic, heartbeats, clock sync, session state, run exit, launch ack).
    #[inline]
    pub fn push_control_slice(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if bytes.len() <= INLINE_CONTROL_CAP {
            let mut inline = [0u8; INLINE_CONTROL_CAP];
            inline[..bytes.len()].copy_from_slice(bytes);
            self.control.push_back(ControlBuf::Inline {
                bytes: inline,
                len: bytes.len() as u8,
            });
        } else {
            self.control.push_back(ControlBuf::Heap(bytes.to_vec()));
        }
    }

    pub fn push_control(&mut self, bytes: Vec<u8>) {
        if !bytes.is_empty() {
            self.control.push_back(ControlBuf::Heap(bytes));
        }
    }

    /// Enqueues a worker-encoded pixel frame for `local_win_id`, replacing any older unsent frame
    /// for the same window in place so sibling windows are never starved and stale pixel memory
    /// stays bounded. Returns `false` if accepting the frame would exceed `max_queued_frame_bytes`
    /// (leaving any previously queued frame intact so callers retain their old `last_frame_hash`).
    pub fn enqueue_win_frame(
        &mut self,
        local_win_id: u32,
        header: impl Into<WinFrameHeader>,
        data: Vec<u8>,
    ) -> bool {
        let header = header.into();
        let new_len = header.len() + data.len();
        if let Some(slot) = self
            .frames
            .iter_mut()
            .find(|(id, _, _)| *id == local_win_id)
        {
            let old_len = slot.1.len() + slot.2.len();
            let projected = self.queued_frame_bytes - old_len + new_len;
            if projected > self.max_queued_frame_bytes {
                return false;
            }
            slot.1 = header;
            slot.2 = data;
            self.queued_frame_bytes = projected;
            return true;
        }
        if self.queued_frame_bytes.saturating_add(new_len) > self.max_queued_frame_bytes {
            return false;
        }
        self.frames.push_back((local_win_id, header, data));
        self.queued_frame_bytes += new_len;
        true
    }

    /// Drops any unsent queued pixel frame for `local_win_id` (e.g., on window unmap) without
    /// disturbing sibling windows or any already-started `in_flight` TCP frame.
    pub fn drop_window_frames(&mut self, local_win_id: u32) -> usize {
        let before = self.frames.len();
        let mut dropped_bytes = 0usize;
        self.frames.retain(|(id, hdr, data)| {
            if *id == local_win_id {
                dropped_bytes += hdr.len() + data.len();
                false
            } else {
                true
            }
        });
        self.queued_frame_bytes = self.queued_frame_bytes.saturating_sub(dropped_bytes);
        before - self.frames.len()
    }

    /// Drops all unsent queued pixel frames (e.g., on session lock) while preserving control
    /// frames and any already-started `in_flight` wire boundary.
    pub fn clear_frames(&mut self) -> usize {
        let count = self.frames.len();
        self.frames.clear();
        self.queued_frame_bytes = 0;
        count
    }

    pub fn has_queued_frame_for(&self, local_win_id: u32) -> bool {
        self.frames.iter().any(|(id, _, _)| *id == local_win_id)
    }

    pub fn queued_frame_bytes(&self) -> usize {
        self.queued_frame_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.in_flight.is_none() && self.control.is_empty() && self.frames.is_empty()
    }

    /// Writes up to `max_bytes` non-blockingly into `writer`, draining priority control frames
    /// ahead of queued pixel frames once any `in_flight` frame completes.
    ///
    /// Invariant: an item moves into `in_flight` ONLY after `writer.write` accepts at least one
    /// byte (`1 <= offset < len`). An immediate zero-progress `WouldBlock` leaves queued frames in
    /// `self.frames` with their `local_win_id` and byte accounting intact so lock, unmap, in-place
    /// replacement, cap enforcement, and control priority still apply until byte 0 hits the wire.
    pub fn flush_nonblocking<W: std::io::Write>(
        &mut self,
        writer: &mut W,
        max_bytes: usize,
    ) -> std::io::Result<usize> {
        enum Attempt {
            Wrote(usize),
            WouldBlock,
            Interrupted,
        }
        fn try_write<W: std::io::Write>(writer: &mut W, buf: &[u8]) -> std::io::Result<Attempt> {
            match writer.write(buf) {
                Ok(0) => Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "peer closed during write",
                )),
                Ok(n) => Ok(Attempt::Wrote(n)),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(Attempt::WouldBlock),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => Ok(Attempt::Interrupted),
                Err(e) => Err(e),
            }
        }

        let mut written = 0usize;
        while written < max_bytes {
            let budget = max_bytes - written;
            if let Some((payload, offset)) = self.in_flight.as_mut() {
                let slice = payload.remaining_slice(*offset);
                match try_write(writer, &slice[..slice.len().min(budget)])? {
                    Attempt::Wrote(n) => {
                        *offset += n;
                        written += n;
                        if *offset >= payload.len() {
                            self.in_flight = None;
                        }
                    }
                    Attempt::WouldBlock => break,
                    Attempt::Interrupted => continue,
                }
                continue;
            }

            if let Some(front) = self.control.front() {
                let slice = front.as_slice();
                match try_write(writer, &slice[..slice.len().min(budget)])? {
                    Attempt::Wrote(n) => {
                        let ctrl = self.control.pop_front().unwrap();
                        written += n;
                        if n < ctrl.len() {
                            self.in_flight = Some((TxPayload::Control(ctrl), n));
                        }
                    }
                    Attempt::WouldBlock => break,
                    Attempt::Interrupted => continue,
                }
                continue;
            }

            if let Some((_, header, _)) = self.frames.front() {
                let hdr_slice = header.as_slice();
                match try_write(writer, &hdr_slice[..hdr_slice.len().min(budget)])? {
                    Attempt::Wrote(n) => {
                        let (_id, header, data) = self.frames.pop_front().unwrap();
                        let total_len = header.len() + data.len();
                        self.queued_frame_bytes = self.queued_frame_bytes.saturating_sub(total_len);
                        written += n;
                        if n < total_len {
                            self.in_flight = Some((TxPayload::WinFrame { header, data }, n));
                        }
                    }
                    Attempt::WouldBlock => break,
                    Attempt::Interrupted => continue,
                }
                continue;
            }

            break;
        }
        Ok(written)
    }
}

impl Default for OutboundTxQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for HostFrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}
