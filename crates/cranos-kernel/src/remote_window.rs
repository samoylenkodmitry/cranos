//! On-demand LAN remote window client (`CRNW` v1 over [`crate::net::NetTcpStream`]).
//!
//! Connects to a companion host streamer (such as `scripts/mac_window_stream.py` on an
//! Apple Silicon Mac), pulls bounded `BGRA8`/`RGBA8` window frames into a single reused
//! buffer, forwards pointer and keyboard input events, presents frames through the Cranpose
//! guest window, and releases 100% of frame memory on close.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::cpu;
use crate::live_window::{self, Lease};
use crate::net::{NetTcpStream, format_ip};

const REQ_MAGIC: [u8; 4] = *b"CRNW";
const FRAME_MAGIC: [u8; 4] = *b"CRNF";
const PROTO_VERSION: u8 = 1;
const FMT_BGRA8: u8 = 1;
const FMT_RGBA8: u8 = 2;

const CMD_PULL_FRAME: u8 = 1;
const CMD_POINTER_MOVE: u8 = 2;
const CMD_POINTER_BUTTON: u8 = 3;
const CMD_KEY_EVENT: u8 = 4;
const CMD_CLOSE: u8 = 5;

const MAX_WIDTH: u32 = 1920;
const MAX_HEIGHT: u32 = 1080;
const HEADER_BYTES: usize = 20;
const IO_TIMEOUT_MS: u64 = 4_000;

/// Deferred control operation executed on the main loop outside `NetStack`'s active borrow.
pub enum RemoteWindowCmd {
    /// Connects to a `CRNW` v1 server at `ip:port` and sets the screen placement origin.
    Connect { ip: [u8; 4], port: u16, x: u32, y: u32 },
    /// Requests one frame and optionally blits it to the active framebuffer.
    Pull { present: bool },
    /// Sends a pointer move (`2`), pointer button (`3`), or key (`4`) event.
    Input { kind: u8, flags: u16, a: i32, b: i32 },
    /// Notifies the host, closes the TCP stream, and frees the retained frame buffer.
    Disconnect,
}

struct Session {
    stream: NetTcpStream,
    ip: [u8; 4],
    port: u16,
    dst_x: u32,
    dst_y: u32,
    width: u32,
    height: u32,
    seq: u32,
    frames: u64,
    events_sent: u64,
    last_pull_us: u64,
    frame_rgba: Vec<u8>,
    display: Option<Lease>,
}

static mut SESSION: Option<Session> = None;

fn encode_packet(kind: u8, flags: u16, a: i32, b: i32) -> [u8; 16] {
    let mut pkt = [0u8; 16];
    pkt[0..4].copy_from_slice(&REQ_MAGIC);
    pkt[4] = PROTO_VERSION;
    pkt[5] = kind;
    pkt[6..8].copy_from_slice(&flags.to_le_bytes());
    pkt[8..12].copy_from_slice(&a.to_le_bytes());
    pkt[12..16].copy_from_slice(&b.to_le_bytes());
    pkt
}

fn read_exact(stream: &mut NetTcpStream, dst: &mut [u8], timeout_ms: u64) -> Result<(), String> {
    let mut got = 0usize;
    let deadline = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
    while got < dst.len() {
        let now = cpu::now_nanos();
        if now >= deadline {
            return Err(String::from("remote window read timed out"));
        }
        let rem_ms = ((deadline - now) / 1_000_000).max(200);
        let n = stream.read(&mut dst[got..], rem_ms)?;
        if n == 0 {
            return Err(String::from("remote window peer closed connection"));
        }
        got += n;
    }
    Ok(())
}

/// Parses an input kind from either a numeric opcode (`2`..=`4`) or a lowercase alias.
pub fn parse_input_kind(raw: &str) -> Option<u8> {
    match raw {
        "2" | "move" | "pointer_move" => Some(CMD_POINTER_MOVE),
        "3" | "button" | "pointer_button" => Some(CMD_POINTER_BUTTON),
        "4" | "key" | "key_event" => Some(CMD_KEY_EVENT),
        _ => None,
    }
}

pub fn close_active(notify_peer: bool) {
    let prev = unsafe { (*(&raw mut SESSION)).take() };
    if let Some(mut s) = prev {
        if notify_peer {
            let pkt = encode_packet(CMD_CLOSE, 0, 0, 0);
            let _ = s.stream.write_all(&pkt);
        }
        s.stream.close();
    }
}

fn connect(ip: [u8; 4], port: u16, x: u32, y: u32) -> Result<String, String> {
    if port == 0 {
        return Err(String::from("remote window port must be non-zero"));
    }
    close_active(true);
    let stream = NetTcpStream::connect(ip, port, IO_TIMEOUT_MS)?;
    unsafe {
        SESSION = Some(Session {
            stream,
            ip,
            port,
            dst_x: x,
            dst_y: y,
            width: 0,
            height: 0,
            seq: 0,
            frames: 0,
            events_sent: 0,
            last_pull_us: 0,
            frame_rgba: Vec::new(),
            display: None,
        });
    }
    Ok(status_json())
}

fn pull(present: bool) -> Result<String, String> {
    let s = unsafe { (*(&raw mut SESSION)).as_mut() }
        .ok_or_else(|| String::from("no active remote window session"))?;
    let t0 = cpu::now_nanos();
    let req = encode_packet(CMD_PULL_FRAME, 0, 0, 0);
    if let Err(err) = s.stream.write_all(&req) {
        close_active(false);
        return Err(err);
    }
    let mut hdr = [0u8; HEADER_BYTES];
    if let Err(err) = read_exact(&mut s.stream, &mut hdr, IO_TIMEOUT_MS) {
        close_active(false);
        return Err(err);
    }
    if hdr[0..4] != FRAME_MAGIC || hdr[4] != PROTO_VERSION {
        close_active(false);
        return Err(String::from("invalid CRNF frame header"));
    }
    let fmt = hdr[5];
    if fmt != FMT_BGRA8 && fmt != FMT_RGBA8 {
        close_active(false);
        return Err(format!("unsupported remote pixel format {fmt}"));
    }
    let w = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let h = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    let seq = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
    let expected = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(4));
    if w == 0 || w > MAX_WIDTH || h == 0 || h > MAX_HEIGHT || expected.is_none() {
        close_active(false);
        return Err(format!("remote frame dimensions out of range ({w}x{h})"));
    }
    let payload_len = expected.unwrap();
    let mut len_buf = [0u8; 4];
    if let Err(err) = read_exact(&mut s.stream, &mut len_buf, IO_TIMEOUT_MS) {
        close_active(false);
        return Err(err);
    }
    let wire_len = u32::from_le_bytes(len_buf) as usize;
    if wire_len != payload_len {
        close_active(false);
        return Err(format!(
            "remote frame length mismatch (got {wire_len}, expected {payload_len})"
        ));
    }
    s.frame_rgba.resize(payload_len, 0);
    if let Err(err) = read_exact(&mut s.stream, &mut s.frame_rgba[..payload_len], IO_TIMEOUT_MS) {
        close_active(false);
        return Err(err);
    }
    if fmt == FMT_BGRA8 {
        for px in s.frame_rgba.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
    }
    s.width = w;
    s.height = h;
    s.seq = seq;
    s.frames = s.frames.saturating_add(1);
    s.last_pull_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
    if present {
        if s.display.is_none() {
            s.display = Some(Lease::attach(0, Some((s.dst_x, s.dst_y)))?);
        }
        let id = s.display.as_ref().unwrap().0;
        if !live_window::publish(id, w, h, &mut s.frame_rgba.clone()) {
            return Err("remote surface retired".into());
        }
    }
    let corner = s.frame_rgba.get(0..4).unwrap_or(&[0; 4]);
    let center_off = ((h as usize / 2) * w as usize + (w as usize / 2)) * 4;
    let center = s.frame_rgba.get(center_off..center_off + 4).unwrap_or(&[0; 4]);
    let hash = crate::nvgpu_3d::fnv1a64(&s.frame_rgba);
    Ok(format!(
        "{{\"ok\":true,\"connected\":true,\"width\":{},\"height\":{},\"seq\":{},\"frames\":{},\"presented\":{},\"pull_us\":{},\"buffer_bytes\":{},\"corner\":[{},{},{},{}],\"center\":[{},{},{},{}],\"fnv1a64\":\"{:#018x}\"}}\n",
        w,
        h,
        seq,
        s.frames,
        present,
        s.last_pull_us,
        s.frame_rgba.len(),
        corner[0], corner[1], corner[2], corner[3],
        center[0], center[1], center[2], center[3],
        hash,
    ))
}

fn send_input(kind: u8, flags: u16, a: i32, b: i32) -> Result<String, String> {
    if !matches!(kind, CMD_POINTER_MOVE | CMD_POINTER_BUTTON | CMD_KEY_EVENT) {
        return Err(String::from("remote input kind must be 2, 3, or 4"));
    }
    let s = unsafe { (*(&raw mut SESSION)).as_mut() }
        .ok_or_else(|| String::from("no active remote window session"))?;
    let pkt = encode_packet(kind, flags, a, b);
    if let Err(err) = s.stream.write_all(&pkt) {
        close_active(false);
        return Err(err);
    }
    s.events_sent = s.events_sent.saturating_add(1);
    Ok(format!(
        "{{\"ok\":true,\"kind\":{},\"flags\":{},\"a\":{},\"b\":{},\"events_sent\":{}}}\n",
        kind, flags, a, b, s.events_sent
    ))
}

/// Runs a queued [`RemoteWindowCmd`] outside `NetStack`'s borrow.
pub fn execute(cmd: RemoteWindowCmd) -> Result<String, String> {
    match cmd {
        RemoteWindowCmd::Connect { ip, port, x, y } => connect(ip, port, x, y),
        RemoteWindowCmd::Pull { present } => pull(present),
        RemoteWindowCmd::Input { kind, flags, a, b } => send_input(kind, flags, a, b),
        RemoteWindowCmd::Disconnect => {
            close_active(true);
            Ok(status_json())
        }
    }
}

/// Encodes the most recently received remote frame as a 24-bit top-down BGR BMP image.
pub fn screenshot_bmp() -> Option<Vec<u8>> {
    let s = unsafe { (*(&raw const SESSION)).as_ref() }?;
    if s.width == 0 || s.height == 0 || s.frame_rgba.len() < (s.width as usize) * (s.height as usize) * 4 {
        return None;
    }
    Some(crate::fb::encode_topdown_bmp(s.width, s.height, &s.frame_rgba, false))
}

/// Returns JSON status of the active remote window streaming session.
pub fn status_json() -> String {
    match unsafe { (*(&raw const SESSION)).as_ref() } {
        Some(s) => format!(
            "{{\"ok\":true,\"connected\":true,\"host\":\"{}\",\"port\":{},\"x\":{},\"y\":{},\"width\":{},\"height\":{},\"seq\":{},\"frames\":{},\"events_sent\":{},\"last_pull_us\":{},\"buffer_bytes\":{}}}\n",
            format_ip(s.ip),
            s.port,
            s.dst_x,
            s.dst_y,
            s.width,
            s.height,
            s.seq,
            s.frames,
            s.events_sent,
            s.last_pull_us,
            s.frame_rgba.len(),
        ),
        None => String::from(
            "{\"ok\":true,\"connected\":false,\"host\":\"\",\"port\":0,\"width\":0,\"height\":0,\"seq\":0,\"frames\":0,\"events_sent\":0,\"last_pull_us\":0,\"buffer_bytes\":0}\n",
        ),
    }
}
