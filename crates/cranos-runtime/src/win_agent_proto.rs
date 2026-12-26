//! Framed binary wire protocol shared between the CranOS Windows integration host and the
//! driverless interactive-user-session guest agent (`cranos-win-agent.exe`).
//!
//! Security & scope boundary:
//! - Carries NO secrets from SMBIOS (which Windows exposes to arbitrary applications).
//! - Explicitly models the first proof as a trusted guest session with host file grants
//!   disabled (`CAP_HOST_FILE_GRANTS` clear) until agent identity and session handoff are
//!   independently verified.
//! - Rejects non-matching stream preambles (such as HTTP/WebSocket probes) on the very first
//!   mismatching byte so the transport resets the socket immediately.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::win_lifecycle::{PendingAppLaunch, WindowContinuityProof};
use crate::window_protocol_v2::WindowMetaV2;

/// Fixed 8-byte stream magic sent first by the guest agent (`"CRNW2\0\x01\0"`).
pub const AGENT_STREAM_MAGIC: [u8; 8] = *b"CRNW2\x00\x01\x00";

/// Protocol version carried in `Hello`.
pub const AGENT_PROTO_VERSION: u16 = 1;

/// Fixed 8-byte per-frame header size (`msg_type: u16, flags: u16, payload_len: u32`).
pub const FRAME_HDR_BYTES: usize = 8;

/// Maximum payload size for control frames (`Hello`, `WinMeta`, `LaunchApp`, `WinEvent`, etc.).
pub const MAX_CONTROL_PAYLOAD: usize = 64 * 1024;

/// Maximum payload size for pixel frames (`WinFrame`, 16 MiB cap).
pub const MAX_PIXEL_PAYLOAD: usize = 16 * 1024 * 1024;

/// Maximum frame dimensions accepted on the wire.
pub const MAX_AGENT_FRAME_W: u32 = 3840;
pub const MAX_AGENT_FRAME_H: u32 = 2160;

/// Maximum window records carried inside a single `Hello` snapshot.
pub const MAX_HELLO_WINDOWS: usize = 128;

/// Maximum completion receipts carried inside a single `Hello` snapshot.
pub const MAX_HELLO_RECEIPTS: usize = 256;

/// Capability flags negotiated in `Hello` / `HelloAck`.
pub const CAP_TRUSTED_GUEST_SESSION: u32 = 1 << 0;
pub const CAP_MULTIWINDOW_V2: u32 = 1 << 1;
pub const CAP_LAUNCH_APP: u32 = 1 << 2;
pub const CAP_MODAL_SCOPE: u32 = 1 << 3;
pub const CAP_CONTINUITY: u32 = 1 << 4;
pub const CAP_RLE_BGRA: u32 = 1 << 5;
/// Reserved capability bit for host file grants — MUST stay clear in the first proof.
pub const CAP_HOST_FILE_GRANTS: u32 = 1 << 6;
/// Guest carries `request: u32` inside `MSG_WIN_FRAME_V2` headers so `WindowSurfaceTableV2`
/// tracks numbered resize completion on Windows windows just like Wayland `AckConfigure`.
pub const CAP_FRAME_REQUEST: u32 = 1 << 7;

/// Default capability set supported by the first vertical Windows proof (no host file grants).
pub const FIRST_PROOF_HOST_CAPS: u32 = CAP_TRUSTED_GUEST_SESSION
    | CAP_MULTIWINDOW_V2
    | CAP_LAUNCH_APP
    | CAP_MODAL_SCOPE
    | CAP_CONTINUITY
    | CAP_RLE_BGRA
    | CAP_FRAME_REQUEST;

/// Wire message type IDs.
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

/// Interactive Windows user-session state reported positively by the guest agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GuestSessionState {
    AwaitingSignIn = 0,
    DesktopReadyUnlocked = 1,
    Locked = 2,
    SigningOut = 3,
}

impl GuestSessionState {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::AwaitingSignIn),
            1 => Some(Self::DesktopReadyUnlocked),
            2 => Some(Self::Locked),
            3 => Some(Self::SigningOut),
            _ => None,
        }
    }
}

/// Pixel encoding inside [`AgentFrame::WinFrame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameEncoding {
    /// Tightly packed 32-bit BGRA8 pixels (`width * height * 4` bytes).
    RawBgra = 0,
    /// Run-length encoded BGRA8 spans: `[run_len_minus_1: u8][B, G, R, A]` (up to 256 px/run).
    RleBgra = 1,
}

impl FrameEncoding {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::RawBgra),
            1 => Some(Self::RleBgra),
            _ => None,
        }
    }
}

/// Correlated outcome of a host `LaunchApp` request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaunchOutcome {
    Started { pid: u32 },
    Adopted { existing_run_id: u64 },
    Failed { code: u32, message: String },
}

/// One framed protocol message exchanged over the VM-private TCP stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AgentFrame {
    Hello {
        proto_ver: u16,
        caps: u32,
        win_session_id: u32,
        user_sid_hash: u64,
        agent_boot_nonce: u64,
        live_windows: Vec<(u64, WindowContinuityProof)>,
        completed_receipts: Vec<u64>,
    },
    HelloAck {
        agent_gen: u64,
        caps: u32,
    },
    SessionState {
        state: GuestSessionState,
        win_session_id: u32,
        user_sid_hash: u64,
    },
    WinMeta {
        meta: WindowMetaV2,
        proof: WindowContinuityProof,
    },
    WinMapped {
        local_win_id: u32,
        host_id: u64,
        host_token: u64,
        /// Highest `commit_seq` already accepted by the host for this surviving surface (`0` on
        /// fresh map). Reconnecting/restarted agents resume strictly at `min_commit_seq + 1`.
        min_commit_seq: u64,
    },
    WinFrame {
        local_win_id: u32,
        host_token: u64,
        commit_seq: u64,
        width: u32,
        height: u32,
        encoding: FrameEncoding,
        /// Resize request number answered by this frame (`0` for legacy `MSG_WIN_FRAME` or before
        /// any numbered resize has been applied on this connection).
        request: u32,
        data: Vec<u8>,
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
    LaunchResult {
        req_id: u64,
        run_id: u64,
        outcome: LaunchOutcome,
    },
    RunExited {
        run_id: u64,
        exit_code: i32,
    },
    Heartbeat {
        millis: u64,
    },
    HeartbeatAck {
        millis: u64,
    },
    /// The desktop is dark or light. CranOS sends it before the first program and at each change.
    Look {
        dark: bool,
    },
}

/// Errors reported by [`AgentStreamDecoder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamError {
    /// Leading stream bytes do not match [`AGENT_STREAM_MAGIC`] (e.g. HTTP probe).
    BadMagic,
    /// Unknown wire message type ID.
    UnknownMsgType(u16),
    /// Frame payload exceeded the hard cap for its message type.
    PayloadTooLarge,
    /// Malformed payload encoding or invalid field values.
    MalformedPayload,
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u16::MAX as usize);
    out.extend_from_slice(&(len as u16).to_le_bytes());
    out.extend_from_slice(&bytes[..len]);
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

    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn u16(&mut self) -> Option<u16> {
        let b = self.take(2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Option<i32> {
        let b = self.take(4)?;
        Some(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Option<u64> {
        let b = self.take(8)?;
        Some(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string_into(&mut self, out: &mut String) -> Option<()> {
        let len = usize::from(self.u16()?);
        let bytes = self.take(len)?;
        out.clear();
        if let Ok(s) = core::str::from_utf8(bytes) {
            out.push_str(s);
        } else {
            out.push_str(&String::from_utf8_lossy(bytes));
        }
        Some(())
    }

    fn string(&mut self) -> Option<String> {
        let mut out = String::new();
        self.string_into(&mut out)?;
        Some(out)
    }

    fn proof(&mut self) -> Option<WindowContinuityProof> {
        let hwnd = self.u64()?;
        let pid = self.u32()?;
        let _pad = self.u32()?;
        let process_create_time_100ns = self.u64()?;
        let win_token_prop = self.u64()?;
        Some(WindowContinuityProof {
            hwnd,
            pid,
            process_create_time_100ns,
            win_token_prop,
        })
    }

    fn rest(&mut self) -> &'a [u8] {
        let s = &self.buf[self.pos..];
        self.pos = self.buf.len();
        s
    }

    fn is_eof(&self) -> bool {
        self.pos == self.buf.len()
    }
}

fn push_proof(out: &mut Vec<u8>, p: WindowContinuityProof) {
    out.extend_from_slice(&p.hwnd.to_le_bytes());
    out.extend_from_slice(&p.pid.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&p.process_create_time_100ns.to_le_bytes());
    out.extend_from_slice(&p.win_token_prop.to_le_bytes());
}

impl From<&PendingAppLaunch> for AgentFrame {
    fn from(launch: &PendingAppLaunch) -> Self {
        Self::LaunchApp {
            req_id: launch.req_id.0,
            run_id: launch.run_id.0,
            exe_path: launch.exe_path.clone(),
            args: launch.args.clone(),
            working_dir: launch.working_dir.clone(),
        }
    }
}

impl AgentFrame {
    /// Returns the encoded payload byte length (excluding [`FRAME_HDR_BYTES`]).
    pub fn encoded_payload_len(&self) -> usize {
        self.wire_meta().1
    }

    /// Returns the total encoded wire frame byte length (including [`FRAME_HDR_BYTES`]).
    pub fn encoded_len(&self) -> usize {
        FRAME_HDR_BYTES + self.encoded_payload_len()
    }

    fn wire_meta(&self) -> (u16, usize) {
        match self {
            Self::Hello {
                live_windows,
                completed_receipts,
                ..
            } => {
                let win_count = live_windows.len().min(MAX_HELLO_WINDOWS);
                let rec_count = completed_receipts.len().min(MAX_HELLO_RECEIPTS);
                (MSG_HELLO, 32 + win_count * 40 + rec_count * 8)
            }
            Self::HelloAck { .. } => (MSG_HELLO_ACK, 12),
            Self::SessionState { .. } => (MSG_SESSION_STATE, 16),
            Self::WinMeta { .. } => (MSG_WIN_META, WindowMetaV2::WIRE_BYTES + 32),
            Self::WinMapped { .. } => (MSG_WIN_MAPPED, 32),
            Self::WinFrame { request, data, .. } => {
                if *request != 0 {
                    (MSG_WIN_FRAME_V2, 36 + data.len())
                } else {
                    (MSG_WIN_FRAME, 32 + data.len())
                }
            }
            Self::WinEvent { .. } => (MSG_WIN_EVENT, 40),
            Self::LaunchApp {
                exe_path,
                args,
                working_dir,
                ..
            } => {
                let args_len: usize = args
                    .iter()
                    .take(64)
                    .map(|a| 2 + a.len().min(u16::MAX as usize))
                    .sum();
                let payload_len = 16
                    + 2
                    + exe_path.len().min(u16::MAX as usize)
                    + 2
                    + working_dir.len().min(u16::MAX as usize)
                    + 2
                    + args_len;
                (MSG_LAUNCH_APP, payload_len)
            }
            Self::LaunchResult { outcome, .. } => {
                let extra = match outcome {
                    LaunchOutcome::Started { .. } => 8,
                    LaunchOutcome::Adopted { .. } => 12,
                    LaunchOutcome::Failed { message, .. } => {
                        10 + message.len().min(u16::MAX as usize)
                    }
                };
                (MSG_LAUNCH_RESULT, 16 + extra)
            }
            Self::RunExited { .. } => (MSG_RUN_EXITED, 12),
            Self::Heartbeat { .. } => (MSG_HEARTBEAT, 8),
            Self::HeartbeatAck { .. } => (MSG_HEARTBEAT_ACK, 8),
            Self::Look { .. } => (MSG_LOOK, 1),
        }
    }

    /// Encodes one length-prefixed frame directly into caller-owned `out` (`out.clear()` first),
    /// performing zero intermediate allocations.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        let (msg_type, payload_len) = self.wire_meta();
        out.clear();
        out.reserve(FRAME_HDR_BYTES + payload_len);
        out.extend_from_slice(&msg_type.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(payload_len as u32).to_le_bytes());

        match self {
            Self::Hello {
                proto_ver,
                caps,
                win_session_id,
                user_sid_hash,
                agent_boot_nonce,
                live_windows,
                completed_receipts,
            } => {
                out.extend_from_slice(&proto_ver.to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(&caps.to_le_bytes());
                out.extend_from_slice(&win_session_id.to_le_bytes());
                out.extend_from_slice(
                    &(live_windows.len().min(MAX_HELLO_WINDOWS) as u16).to_le_bytes(),
                );
                out.extend_from_slice(
                    &(completed_receipts.len().min(MAX_HELLO_RECEIPTS) as u16).to_le_bytes(),
                );
                out.extend_from_slice(&user_sid_hash.to_le_bytes());
                out.extend_from_slice(&agent_boot_nonce.to_le_bytes());
                for &(run_id, proof) in live_windows.iter().take(MAX_HELLO_WINDOWS) {
                    out.extend_from_slice(&run_id.to_le_bytes());
                    push_proof(out, proof);
                }
                for &req_id in completed_receipts.iter().take(MAX_HELLO_RECEIPTS) {
                    out.extend_from_slice(&req_id.to_le_bytes());
                }
            }
            Self::HelloAck { agent_gen, caps } => {
                out.extend_from_slice(&agent_gen.to_le_bytes());
                out.extend_from_slice(&caps.to_le_bytes());
            }
            Self::SessionState {
                state,
                win_session_id,
                user_sid_hash,
            } => {
                out.push(*state as u8);
                out.extend_from_slice(&[0u8; 3]);
                out.extend_from_slice(&win_session_id.to_le_bytes());
                out.extend_from_slice(&user_sid_hash.to_le_bytes());
            }
            Self::WinMeta { meta, proof } => {
                out.extend_from_slice(&meta.to_bytes());
                push_proof(out, *proof);
            }
            Self::WinMapped {
                local_win_id,
                host_id,
                host_token,
                min_commit_seq,
            } => {
                out.extend_from_slice(&local_win_id.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&host_id.to_le_bytes());
                out.extend_from_slice(&host_token.to_le_bytes());
                out.extend_from_slice(&min_commit_seq.to_le_bytes());
            }
            Self::WinFrame {
                local_win_id,
                host_token,
                commit_seq,
                width,
                height,
                encoding,
                request,
                data,
            } => {
                out.extend_from_slice(&local_win_id.to_le_bytes());
                out.push(*encoding as u8);
                out.extend_from_slice(&[0u8; 3]);
                out.extend_from_slice(&host_token.to_le_bytes());
                out.extend_from_slice(&commit_seq.to_le_bytes());
                out.extend_from_slice(&width.to_le_bytes());
                out.extend_from_slice(&height.to_le_bytes());
                if *request != 0 {
                    out.extend_from_slice(&request.to_le_bytes());
                }
                out.extend_from_slice(data);
            }
            Self::WinEvent {
                kind,
                a,
                b,
                local_win_id,
                host_token,
                scale_milli,
                state_flags,
            } => {
                out.extend_from_slice(&kind.to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(&a.to_le_bytes());
                out.extend_from_slice(&b.to_le_bytes());
                out.extend_from_slice(&local_win_id.to_le_bytes());
                out.extend_from_slice(&host_token.to_le_bytes());
                out.extend_from_slice(&scale_milli.to_le_bytes());
                out.extend_from_slice(&state_flags.to_le_bytes());
            }
            Self::LaunchApp {
                req_id,
                run_id,
                exe_path,
                args,
                working_dir,
            } => {
                out.extend_from_slice(&req_id.to_le_bytes());
                out.extend_from_slice(&run_id.to_le_bytes());
                push_str(out, exe_path);
                push_str(out, working_dir);
                let argc = args.len().min(64) as u16;
                out.extend_from_slice(&argc.to_le_bytes());
                for arg in args.iter().take(64) {
                    push_str(out, arg);
                }
            }
            Self::LaunchResult {
                req_id,
                run_id,
                outcome,
            } => {
                out.extend_from_slice(&req_id.to_le_bytes());
                out.extend_from_slice(&run_id.to_le_bytes());
                match outcome {
                    LaunchOutcome::Started { pid } => {
                        out.push(0);
                        out.extend_from_slice(&[0u8; 3]);
                        out.extend_from_slice(&pid.to_le_bytes());
                    }
                    LaunchOutcome::Adopted { existing_run_id } => {
                        out.push(1);
                        out.extend_from_slice(&[0u8; 3]);
                        out.extend_from_slice(&existing_run_id.to_le_bytes());
                    }
                    LaunchOutcome::Failed { code, message } => {
                        out.push(2);
                        out.extend_from_slice(&[0u8; 3]);
                        out.extend_from_slice(&code.to_le_bytes());
                        push_str(out, message);
                    }
                }
            }
            Self::RunExited { run_id, exit_code } => {
                out.extend_from_slice(&run_id.to_le_bytes());
                out.extend_from_slice(&exit_code.to_le_bytes());
            }
            Self::Heartbeat { millis } | Self::HeartbeatAck { millis } => {
                out.extend_from_slice(&millis.to_le_bytes());
            }
            Self::Look { dark } => {
                out.push(u8::from(*dark));
            }
        }
    }

    /// Encodes one length-prefixed frame (without the leading 8-byte stream magic).
    pub fn encode(&self) -> Vec<u8> {
        let mut frame = Vec::with_capacity(self.encoded_len());
        self.encode_into(&mut frame);
        frame
    }

    /// Decodes a validated `(msg_type, payload)` pair in-place into `out`, reusing owned buffers
    /// when `out` matches the incoming frame variant.
    pub fn decode_into(msg_type: u16, payload: &[u8], out: &mut Self) -> Result<(), StreamError> {
        let mut c = Cursor::new(payload);
        match msg_type {
            MSG_HELLO => {
                let proto_ver = c.u16().ok_or(StreamError::MalformedPayload)?;
                let _pad = c.u16().ok_or(StreamError::MalformedPayload)?;
                let caps = c.u32().ok_or(StreamError::MalformedPayload)?;
                let win_session_id = c.u32().ok_or(StreamError::MalformedPayload)?;
                let win_count = usize::from(c.u16().ok_or(StreamError::MalformedPayload)?);
                let rec_count = usize::from(c.u16().ok_or(StreamError::MalformedPayload)?);
                let user_sid_hash = c.u64().ok_or(StreamError::MalformedPayload)?;
                let agent_boot_nonce = c.u64().ok_or(StreamError::MalformedPayload)?;
                if win_count > MAX_HELLO_WINDOWS || rec_count > MAX_HELLO_RECEIPTS {
                    return Err(StreamError::MalformedPayload);
                }
                let need = win_count * 40 + rec_count * 8;
                if c.buf.len().saturating_sub(c.pos) != need {
                    return Err(StreamError::MalformedPayload);
                }
                let (mut live_windows, mut completed_receipts) = match out {
                    Self::Hello {
                        live_windows,
                        completed_receipts,
                        ..
                    } => (
                        core::mem::take(live_windows),
                        core::mem::take(completed_receipts),
                    ),
                    _ => (Vec::new(), Vec::new()),
                };
                live_windows.clear();
                live_windows.reserve(win_count);
                for _ in 0..win_count {
                    let run_id = c.u64().ok_or(StreamError::MalformedPayload)?;
                    let proof = c.proof().ok_or(StreamError::MalformedPayload)?;
                    live_windows.push((run_id, proof));
                }
                completed_receipts.clear();
                completed_receipts.reserve(rec_count);
                for _ in 0..rec_count {
                    completed_receipts.push(c.u64().ok_or(StreamError::MalformedPayload)?);
                }
                *out = Self::Hello {
                    proto_ver,
                    caps,
                    win_session_id,
                    user_sid_hash,
                    agent_boot_nonce,
                    live_windows,
                    completed_receipts,
                };
                Ok(())
            }
            MSG_HELLO_ACK => {
                let agent_gen = c.u64().ok_or(StreamError::MalformedPayload)?;
                let caps = c.u32().ok_or(StreamError::MalformedPayload)?;
                if !c.is_eof() {
                    return Err(StreamError::MalformedPayload);
                }
                *out = Self::HelloAck { agent_gen, caps };
                Ok(())
            }
            MSG_SESSION_STATE => {
                let st_u8 = c.u8().ok_or(StreamError::MalformedPayload)?;
                let state =
                    GuestSessionState::from_u8(st_u8).ok_or(StreamError::MalformedPayload)?;
                let _pad = c.take(3).ok_or(StreamError::MalformedPayload)?;
                let win_session_id = c.u32().ok_or(StreamError::MalformedPayload)?;
                let user_sid_hash = c.u64().ok_or(StreamError::MalformedPayload)?;
                if !c.is_eof() {
                    return Err(StreamError::MalformedPayload);
                }
                *out = Self::SessionState {
                    state,
                    win_session_id,
                    user_sid_hash,
                };
                Ok(())
            }
            MSG_WIN_META => {
                let meta_raw = c
                    .take(WindowMetaV2::WIRE_BYTES)
                    .ok_or(StreamError::MalformedPayload)?;
                let meta =
                    WindowMetaV2::from_bytes(meta_raw).ok_or(StreamError::MalformedPayload)?;
                let proof = c.proof().ok_or(StreamError::MalformedPayload)?;
                if !c.is_eof() {
                    return Err(StreamError::MalformedPayload);
                }
                *out = Self::WinMeta { meta, proof };
                Ok(())
            }
            MSG_WIN_MAPPED => {
                let local_win_id = c.u32().ok_or(StreamError::MalformedPayload)?;
                let _pad = c.u32().ok_or(StreamError::MalformedPayload)?;
                let host_id = c.u64().ok_or(StreamError::MalformedPayload)?;
                let host_token = c.u64().ok_or(StreamError::MalformedPayload)?;
                let min_commit_seq = c.u64().ok_or(StreamError::MalformedPayload)?;
                if !c.is_eof() {
                    return Err(StreamError::MalformedPayload);
                }
                *out = Self::WinMapped {
                    local_win_id,
                    host_id,
                    host_token,
                    min_commit_seq,
                };
                Ok(())
            }
            MSG_WIN_FRAME | MSG_WIN_FRAME_V2 => {
                let local_win_id = c.u32().ok_or(StreamError::MalformedPayload)?;
                let enc_u8 = c.u8().ok_or(StreamError::MalformedPayload)?;
                let encoding =
                    FrameEncoding::from_u8(enc_u8).ok_or(StreamError::MalformedPayload)?;
                let _pad = c.take(3).ok_or(StreamError::MalformedPayload)?;
                let host_token = c.u64().ok_or(StreamError::MalformedPayload)?;
                let commit_seq = c.u64().ok_or(StreamError::MalformedPayload)?;
                let width = c.u32().ok_or(StreamError::MalformedPayload)?;
                let height = c.u32().ok_or(StreamError::MalformedPayload)?;
                let request = if msg_type == MSG_WIN_FRAME_V2 {
                    c.u32().ok_or(StreamError::MalformedPayload)?
                } else {
                    0
                };
                if local_win_id == 0
                    || host_token == 0
                    || commit_seq == 0
                    || width == 0
                    || width > MAX_AGENT_FRAME_W
                    || height == 0
                    || height > MAX_AGENT_FRAME_H
                {
                    return Err(StreamError::MalformedPayload);
                }
                let src = c.rest();
                let mut data = match out {
                    Self::WinFrame { data, .. } => core::mem::take(data),
                    _ => Vec::new(),
                };
                data.clear();
                data.extend_from_slice(src);
                *out = Self::WinFrame {
                    local_win_id,
                    host_token,
                    commit_seq,
                    width,
                    height,
                    encoding,
                    request,
                    data,
                };
                Ok(())
            }
            MSG_WIN_EVENT => {
                let kind = c.u16().ok_or(StreamError::MalformedPayload)?;
                let _pad = c.u16().ok_or(StreamError::MalformedPayload)?;
                let a = c.u32().ok_or(StreamError::MalformedPayload)?;
                let b = c.u32().ok_or(StreamError::MalformedPayload)?;
                let local_win_id = c.u32().ok_or(StreamError::MalformedPayload)?;
                let host_token = c.u64().ok_or(StreamError::MalformedPayload)?;
                let scale_milli = c.u64().ok_or(StreamError::MalformedPayload)?;
                let state_flags = c.u64().ok_or(StreamError::MalformedPayload)?;
                if !c.is_eof() {
                    return Err(StreamError::MalformedPayload);
                }
                *out = Self::WinEvent {
                    kind,
                    a,
                    b,
                    local_win_id,
                    host_token,
                    scale_milli,
                    state_flags,
                };
                Ok(())
            }
            MSG_LAUNCH_APP => {
                let req_id = c.u64().ok_or(StreamError::MalformedPayload)?;
                let run_id = c.u64().ok_or(StreamError::MalformedPayload)?;
                let exe_path = c.string().ok_or(StreamError::MalformedPayload)?;
                let working_dir = c.string().ok_or(StreamError::MalformedPayload)?;
                let argc = usize::from(c.u16().ok_or(StreamError::MalformedPayload)?);
                if argc > 64 {
                    return Err(StreamError::MalformedPayload);
                }
                let mut args = Vec::with_capacity(argc);
                for _ in 0..argc {
                    args.push(c.string().ok_or(StreamError::MalformedPayload)?);
                }
                if !c.is_eof() {
                    return Err(StreamError::MalformedPayload);
                }
                *out = Self::LaunchApp {
                    req_id,
                    run_id,
                    exe_path,
                    args,
                    working_dir,
                };
                Ok(())
            }
            MSG_LAUNCH_RESULT => {
                let req_id = c.u64().ok_or(StreamError::MalformedPayload)?;
                let run_id = c.u64().ok_or(StreamError::MalformedPayload)?;
                let tag = c.u8().ok_or(StreamError::MalformedPayload)?;
                let _pad = c.take(3).ok_or(StreamError::MalformedPayload)?;
                let outcome = match tag {
                    0 => {
                        let pid = c.u32().ok_or(StreamError::MalformedPayload)?;
                        LaunchOutcome::Started { pid }
                    }
                    1 => {
                        let existing_run_id = c.u64().ok_or(StreamError::MalformedPayload)?;
                        LaunchOutcome::Adopted { existing_run_id }
                    }
                    2 => {
                        let code = c.u32().ok_or(StreamError::MalformedPayload)?;
                        let message = c.string().ok_or(StreamError::MalformedPayload)?;
                        LaunchOutcome::Failed { code, message }
                    }
                    _ => return Err(StreamError::MalformedPayload),
                };
                if !c.is_eof() {
                    return Err(StreamError::MalformedPayload);
                }
                *out = Self::LaunchResult {
                    req_id,
                    run_id,
                    outcome,
                };
                Ok(())
            }
            MSG_RUN_EXITED => {
                let run_id = c.u64().ok_or(StreamError::MalformedPayload)?;
                let exit_code = c.i32().ok_or(StreamError::MalformedPayload)?;
                if !c.is_eof() {
                    return Err(StreamError::MalformedPayload);
                }
                *out = Self::RunExited { run_id, exit_code };
                Ok(())
            }
            MSG_HEARTBEAT => {
                let millis = c.u64().ok_or(StreamError::MalformedPayload)?;
                if !c.is_eof() {
                    return Err(StreamError::MalformedPayload);
                }
                *out = Self::Heartbeat { millis };
                Ok(())
            }
            MSG_HEARTBEAT_ACK => {
                let millis = c.u64().ok_or(StreamError::MalformedPayload)?;
                if !c.is_eof() {
                    return Err(StreamError::MalformedPayload);
                }
                *out = Self::HeartbeatAck { millis };
                Ok(())
            }
            other => Err(StreamError::UnknownMsgType(other)),
        }
    }

    /// Decodes a validated `(msg_type, payload)` pair.
    pub fn decode(msg_type: u16, payload: &[u8]) -> Result<Self, StreamError> {
        let mut frame = Self::Heartbeat { millis: 0 };
        Self::decode_into(msg_type, payload, &mut frame)?;
        Ok(frame)
    }
}

/// Encodes tightly packed BGRA8 pixels into caller-owned `out` as 5-byte RLE spans
/// `[count-1, B, G, R, A]` (`out.clear()` first), returning `false` on non-multiple-of-4 input.
pub fn encode_rle_bgra_into(bgra: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    if !bgra.len().is_multiple_of(4) {
        return false;
    }
    let pixels = bgra.as_chunks::<4>().0;
    out.reserve(pixels.len() / 2 + 16);
    let mut i = 0usize;
    while i < pixels.len() {
        let px = pixels[i];
        let max_run = (pixels.len() - i).min(256);
        let mut run = 1usize;
        while run < max_run && pixels[i + run] == px {
            run += 1;
        }
        out.extend_from_slice(&[(run - 1) as u8, px[0], px[1], px[2], px[3]]);
        i += run;
    }
    true
}

/// Encodes tightly packed BGRA8 pixels into bounded 5-byte RLE spans `[count-1, B, G, R, A]`.
pub fn encode_rle_bgra(bgra: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let _ = encode_rle_bgra_into(bgra, &mut out);
    out
}

/// Decodes a `WinFrame` payload (`RawBgra` or `RleBgra`) directly into caller-owned `out` as
/// tightly packed opaque RGBA8 pixels (`width * height * 4` bytes).
pub fn decode_frame_to_rgba8_into(
    width: u32,
    height: u32,
    encoding: FrameEncoding,
    data: &[u8],
    out: &mut Vec<u8>,
) -> Option<()> {
    if width == 0 || height == 0 || width > MAX_AGENT_FRAME_W || height > MAX_AGENT_FRAME_H {
        return None;
    }
    let expected_pixels = (width as usize).checked_mul(height as usize)?;
    let expected_bytes = expected_pixels.checked_mul(4)?;
    if expected_bytes > MAX_PIXEL_PAYLOAD * 2 {
        return None;
    }
    match encoding {
        FrameEncoding::RawBgra => {
            if data.len() != expected_bytes {
                return None;
            }
            out.clear();
            out.reserve(expected_bytes);
            let (batches, rem) = data.as_chunks::<4>().0.as_chunks::<16>();
            for batch in batches {
                let mut tmp = [0u8; 64];
                for (dst, src) in tmp.as_chunks_mut::<4>().0.iter_mut().zip(batch.iter()) {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                    dst[3] = 0xFF;
                }
                out.extend_from_slice(&tmp);
            }
            for src in rem {
                out.extend_from_slice(&[src[2], src[1], src[0], 0xFF]);
            }
            Some(())
        }
        FrameEncoding::RleBgra => {
            if !data.len().is_multiple_of(5) {
                return None;
            }
            let spans = data.as_chunks::<5>().0;
            let mut total_pixels = 0usize;
            for span in spans {
                total_pixels = total_pixels.checked_add(usize::from(span[0]) + 1)?;
            }
            if total_pixels != expected_pixels {
                return None;
            }
            out.clear();
            out.reserve(expected_bytes);
            for span in spans {
                let mut run = usize::from(span[0]) + 1;
                let px = [span[3], span[2], span[1], 0xFF];
                if run < 4 {
                    for _ in 0..run {
                        out.extend_from_slice(&px);
                    }
                } else {
                    let mut block = [0u8; 64];
                    for dst in block.as_chunks_mut::<4>().0 {
                        *dst = px;
                    }
                    while run >= 16 {
                        out.extend_from_slice(&block);
                        run -= 16;
                    }
                    if run > 0 {
                        out.extend_from_slice(&block[..run * 4]);
                    }
                }
            }
            Some(())
        }
    }
}

/// Decodes a `WinFrame` payload (`RawBgra` or `RleBgra`) into tightly packed opaque RGBA8
/// pixels (`width * height * 4` bytes) suitable for `live_window::present_v2`.
pub fn decode_frame_to_rgba8(
    width: u32,
    height: u32,
    encoding: FrameEncoding,
    data: &[u8],
) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    decode_frame_to_rgba8_into(width, height, encoding, data, &mut out)?;
    Some(out)
}

fn max_payload_for(msg_type: u16) -> Result<usize, StreamError> {
    match msg_type {
        MSG_WIN_FRAME | MSG_WIN_FRAME_V2 => Ok(MAX_PIXEL_PAYLOAD),
        MSG_HELLO | MSG_HELLO_ACK | MSG_SESSION_STATE | MSG_WIN_META | MSG_WIN_MAPPED
        | MSG_WIN_EVENT | MSG_LAUNCH_APP | MSG_LAUNCH_RESULT | MSG_RUN_EXITED | MSG_HEARTBEAT
        | MSG_HEARTBEAT_ACK => Ok(MAX_CONTROL_PAYLOAD),
        other => Err(StreamError::UnknownMsgType(other)),
    }
}

/// Incremental TCP stream decoder validating the 8-byte stream magic on byte 0 and
/// reassembling frames across arbitrary splits and coalesced bursts.
#[derive(Clone, Debug)]
pub struct AgentStreamDecoder {
    require_magic: bool,
    magic_matched: usize,
    buf: Vec<u8>,
    read_off: usize,
}

impl AgentStreamDecoder {
    /// Creates a decoder that requires [`AGENT_STREAM_MAGIC`] at the start of the byte stream
    /// (host side receiving from guest agent).
    pub fn new_host() -> Self {
        Self {
            require_magic: true,
            magic_matched: 0,
            buf: Vec::new(),
            read_off: 0,
        }
    }

    /// Creates a decoder for the guest side (no leading magic required on host->guest replies).
    pub fn new_client() -> Self {
        Self {
            require_magic: false,
            magic_matched: AGENT_STREAM_MAGIC.len(),
            buf: Vec::new(),
            read_off: 0,
        }
    }

    pub fn reset(&mut self) {
        self.magic_matched = if self.require_magic {
            0
        } else {
            AGENT_STREAM_MAGIC.len()
        };
        self.buf.clear();
        self.read_off = 0;
    }

    /// Appends raw TCP bytes and validates the leading stream magic immediately.
    pub fn push_bytes(&mut self, mut chunk: &[u8]) -> Result<(), StreamError> {
        if self.magic_matched < AGENT_STREAM_MAGIC.len() {
            while !chunk.is_empty() && self.magic_matched < AGENT_STREAM_MAGIC.len() {
                if chunk[0] != AGENT_STREAM_MAGIC[self.magic_matched] {
                    return Err(StreamError::BadMagic);
                }
                self.magic_matched += 1;
                chunk = &chunk[1..];
            }
        }
        if !chunk.is_empty() {
            if self.read_off > 0 {
                if self.read_off == self.buf.len() {
                    self.buf.clear();
                    self.read_off = 0;
                } else if self.buf.capacity() - self.buf.len() < chunk.len() {
                    let rem = self.buf.len() - self.read_off;
                    self.buf.copy_within(self.read_off.., 0);
                    self.buf.truncate(rem);
                    self.read_off = 0;
                }
            }
            if self.buffered_bytes().saturating_add(chunk.len())
                > MAX_PIXEL_PAYLOAD + FRAME_HDR_BYTES + 64 * 1024
            {
                return Err(StreamError::PayloadTooLarge);
            }
            self.buf.extend_from_slice(chunk);
        }
        Ok(())
    }

    pub fn buffered_bytes(&self) -> usize {
        self.buf.len().saturating_sub(self.read_off)
    }

    fn next_frame_meta(&self) -> Result<Option<(u16, usize)>, StreamError> {
        if self.magic_matched < AGENT_STREAM_MAGIC.len() {
            return Ok(None);
        }
        let avail = self.buf.len().saturating_sub(self.read_off);
        if avail < FRAME_HDR_BYTES {
            return Ok(None);
        }
        let hdr = &self.buf[self.read_off..self.read_off + FRAME_HDR_BYTES];
        let msg_type = u16::from_le_bytes([hdr[0], hdr[1]]);
        let flags = u16::from_le_bytes([hdr[2], hdr[3]]);
        let payload_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        if flags != 0 {
            return Err(StreamError::MalformedPayload);
        }
        let max_len = max_payload_for(msg_type)?;
        if payload_len > max_len {
            return Err(StreamError::PayloadTooLarge);
        }
        let total = FRAME_HDR_BYTES + payload_len;
        if avail < total {
            return Ok(None);
        }
        Ok(Some((msg_type, payload_len)))
    }

    fn advance_read_cursor(&mut self, consumed: usize) {
        self.read_off += consumed;
        if self.read_off == self.buf.len() {
            self.buf.clear();
            self.read_off = 0;
        } else if self.read_off >= 64 * 1024 {
            let rem = self.buf.len() - self.read_off;
            self.buf.copy_within(self.read_off.., 0);
            self.buf.truncate(rem);
            self.read_off = 0;
        }
    }

    /// Pops at most one complete frame into caller-owned `out`, reusing `WinFrame`/`Hello`
    /// allocations across steady-state frames. Returns `Ok(false)` when no full frame is buffered.
    pub fn pop_frame_into(&mut self, out: &mut AgentFrame) -> Result<bool, StreamError> {
        let Some((msg_type, payload_len)) = self.next_frame_meta()? else {
            return Ok(false);
        };
        let total = FRAME_HDR_BYTES + payload_len;
        let payload = &self.buf[self.read_off + FRAME_HDR_BYTES..self.read_off + total];
        AgentFrame::decode_into(msg_type, payload, out)?;
        self.advance_read_cursor(total);
        Ok(true)
    }

    /// Pops at most one complete decoded frame from the stream buffer.
    pub fn pop_frame(&mut self) -> Result<Option<AgentFrame>, StreamError> {
        let Some((msg_type, payload_len)) = self.next_frame_meta()? else {
            return Ok(None);
        };
        let total = FRAME_HDR_BYTES + payload_len;
        let payload = &self.buf[self.read_off + FRAME_HDR_BYTES..self.read_off + total];
        let frame = AgentFrame::decode(msg_type, payload)?;
        self.advance_read_cursor(total);
        Ok(Some(frame))
    }
}
