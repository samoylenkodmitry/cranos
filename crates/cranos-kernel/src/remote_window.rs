//! On-demand LAN remote window client (`CRNW` v1 over [`crate::net::NetTcpStream`]).
//!
//! Connects to a companion host streamer (such as `scripts/mac_window_stream.py` on an
//! Apple Silicon Mac), pulls bounded `BGRA8`/`RGBA8` window frames into a single reused
//! buffer, forwards pointer and keyboard input events, presents frames through the Cranpose
//! guest window, and releases 100% of frame memory on close.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::fb_kvm_stream_hotpath::{
    CrnfHeaderError, RemoteWindowPullView, RemoteWindowStatusView, bgra_to_rgba_in_place,
    encode_crnw_packet, parse_crnf_header, write_remote_window_input_json,
    write_remote_window_pull_json, write_remote_window_status_json,
};

use crate::cpu;
use crate::live_window::{self, Lease};
use crate::net::NetTcpStream;

const CMD_PULL_FRAME: u8 = 1;
const CMD_POINTER_MOVE: u8 = 2;
const CMD_POINTER_BUTTON: u8 = 3;
const CMD_KEY_EVENT: u8 = 4;
const CMD_CLOSE: u8 = 5;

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
    present_rgba: Vec<u8>,
    display: Option<Lease>,
}

static mut SESSION: Option<Session> = None;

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
            let pkt = encode_crnw_packet(CMD_CLOSE, 0, 0, 0);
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
            present_rgba: Vec::new(),
            display: None,
        });
    }
    Ok(status_json())
}

fn pull(present: bool) -> Result<String, String> {
    let s = unsafe { (*(&raw mut SESSION)).as_mut() }
        .ok_or_else(|| String::from("no active remote window session"))?;
    let t0 = cpu::now_nanos();
    let req = encode_crnw_packet(CMD_PULL_FRAME, 0, 0, 0);
    if let Err(err) = s.stream.write_all(&req) {
        close_active(false);
        return Err(err);
    }
    let mut hdr = [0u8; HEADER_BYTES];
    if let Err(err) = read_exact(&mut s.stream, &mut hdr, IO_TIMEOUT_MS) {
        close_active(false);
        return Err(err);
    }
    let parsed = match parse_crnf_header(&hdr) {
        Ok(h) => h,
        Err(CrnfHeaderError::InvalidHeader) => {
            close_active(false);
            return Err(String::from("invalid CRNF frame header"));
        }
        Err(CrnfHeaderError::UnsupportedFormat(fmt)) => {
            close_active(false);
            return Err(format!("unsupported remote pixel format {fmt}"));
        }
        Err(CrnfHeaderError::DimensionsOutOfRange { width, height }) => {
            close_active(false);
            return Err(format!(
                "remote frame dimensions out of range ({width}x{height})"
            ));
        }
    };
    let w = parsed.width;
    let h = parsed.height;
    let seq = parsed.seq;
    let payload_len = parsed.payload_bytes;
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
    if parsed.is_bgra {
        bgra_to_rgba_in_place(&mut s.frame_rgba);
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
        s.present_rgba.clear();
        s.present_rgba.extend_from_slice(&s.frame_rgba);
        if !live_window::publish(id, w, h, &mut s.present_rgba) {
            return Err("remote surface retired".into());
        }
    }
    let corner_sl = s.frame_rgba.get(0..4).unwrap_or(&[0; 4]);
    let corner = [corner_sl[0], corner_sl[1], corner_sl[2], corner_sl[3]];
    let center_off = ((h as usize / 2) * w as usize + (w as usize / 2)) * 4;
    let center_sl = s
        .frame_rgba
        .get(center_off..center_off + 4)
        .unwrap_or(&[0; 4]);
    let center = [center_sl[0], center_sl[1], center_sl[2], center_sl[3]];
    let hash = crate::nvgpu_3d::fnv1a64(&s.frame_rgba);
    let mut out = String::new();
    write_remote_window_pull_json(
        &mut out,
        &RemoteWindowPullView {
            width: w,
            height: h,
            seq,
            frames: s.frames,
            presented: present,
            pull_us: s.last_pull_us,
            buffer_bytes: s.frame_rgba.len(),
            corner,
            center,
            fnv1a64: hash,
        },
    );
    Ok(out)
}

fn send_input(kind: u8, flags: u16, a: i32, b: i32) -> Result<String, String> {
    if !matches!(kind, CMD_POINTER_MOVE | CMD_POINTER_BUTTON | CMD_KEY_EVENT) {
        return Err(String::from("remote input kind must be 2, 3, or 4"));
    }
    let s = unsafe { (*(&raw mut SESSION)).as_mut() }
        .ok_or_else(|| String::from("no active remote window session"))?;
    let pkt = encode_crnw_packet(kind, flags, a, b);
    if let Err(err) = s.stream.write_all(&pkt) {
        close_active(false);
        return Err(err);
    }
    s.events_sent = s.events_sent.saturating_add(1);
    let mut out = String::new();
    write_remote_window_input_json(&mut out, kind, flags, a, b, s.events_sent);
    Ok(out)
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
    let mut out = String::new();
    let view = unsafe { (*(&raw const SESSION)).as_ref() }.map(|s| RemoteWindowStatusView {
        ip: s.ip,
        port: s.port,
        dst_x: s.dst_x,
        dst_y: s.dst_y,
        width: s.width,
        height: s.height,
        seq: s.seq,
        frames: s.frames,
        events_sent: s.events_sent,
        last_pull_us: s.last_pull_us,
        buffer_bytes: s.frame_rgba.len(),
    });
    write_remote_window_status_json(&mut out, view.as_ref());
    out
}
