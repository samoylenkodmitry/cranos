//! On-demand LAN remote window client (`CRNW` v1 over [`crate::net::NetTcpStream`]).
//!
//! Connects to a companion host streamer (such as `scripts/mac_window_stream.py` on an
//! Apple Silicon Mac), pulls bounded `BGRA8`/`RGBA8` window frames into a single reused
//! buffer, forwards pointer and keyboard input events, presents frames through the Cranpose
//! guest window, and releases 100% of frame memory on close.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::fb_kvm_stream_hotpath::{
    CrnfHeaderError, RemoteWindowPullView, RemoteWindowStatusView, bgra_to_rgba_in_place,
    encode_crnw_packet, parse_crnf_header, write_remote_window_input_json,
    write_remote_window_pull_json, write_remote_window_status_json,
};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    remaining_timeout_ms, remote_window_has_complete_frame, remote_window_parse_input_kind,
    remote_window_sample_corner_center, write_remote_dims_err_into,
    write_remote_len_mismatch_err_into, write_remote_unsupported_fmt_err_into,
};
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    remote_window_copy_rgba_into, remote_window_elapsed_us, remote_window_is_valid_input_kind,
    remote_window_validate_frame_payload,
};

use crate::cpu;
use crate::live_window::{self, Lease};
use crate::net::NetTcpStream;
use crate::sync::SpinMutex;

const CMD_PULL_FRAME: u8 = 1;
const CMD_CLOSE: u8 = 5;

const HEADER_BYTES: usize = 20;
const IO_TIMEOUT_MS: u64 = 4_000;

/// Deferred control operation executed on the main loop outside `NetStack`'s active borrow.
pub enum RemoteWindowCmd {
    /// Connects to a `CRNW` v1 server at `ip:port` and sets the screen placement origin.
    Connect {
        ip: [u8; 4],
        port: u16,
        x: u32,
        y: u32,
    },
    /// Requests one frame and optionally blits it to the active framebuffer.
    Pull { present: bool },
    /// Sends a pointer move (`2`), pointer button (`3`), or key (`4`) event.
    Input {
        kind: u8,
        flags: u16,
        a: i32,
        b: i32,
    },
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

static SESSION: SpinMutex<Option<Session>> = SpinMutex::new(None);

fn read_exact(stream: &mut NetTcpStream, dst: &mut [u8], timeout_ms: u64) -> Result<(), String> {
    let mut got = 0usize;
    let deadline = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
    while got < dst.len() {
        let Some(rem_ms) = remaining_timeout_ms(deadline, cpu::now_nanos(), 200) else {
            return Err(String::from("remote window read timed out"));
        };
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
    remote_window_parse_input_kind(raw)
}

fn close_session(mut s: Session, notify_peer: bool) {
    if notify_peer {
        let pkt = encode_crnw_packet(CMD_CLOSE, 0, 0, 0);
        let _ = s.stream.write_all(&pkt);
    }
    s.stream.close();
}

pub fn close_active(notify_peer: bool) {
    let prev = SESSION.lock().take();
    if let Some(s) = prev {
        close_session(s, notify_peer);
    }
}

fn connect(ip: [u8; 4], port: u16, x: u32, y: u32) -> Result<String, String> {
    if port == 0 {
        return Err(String::from("remote window port must be non-zero"));
    }
    close_active(true);
    let stream = NetTcpStream::connect(ip, port, IO_TIMEOUT_MS)?;
    *SESSION.lock() = Some(Session {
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
    Ok(status_json())
}

fn pull(present: bool) -> Result<String, String> {
    let mut s = SESSION
        .lock()
        .take()
        .ok_or_else(|| String::from("no active remote window session"))?;
    let t0 = cpu::now_nanos();
    let req = encode_crnw_packet(CMD_PULL_FRAME, 0, 0, 0);
    if let Err(err) = s.stream.write_all(&req) {
        close_session(s, false);
        return Err(err);
    }
    let mut hdr = [0u8; HEADER_BYTES];
    if let Err(err) = read_exact(&mut s.stream, &mut hdr, IO_TIMEOUT_MS) {
        close_session(s, false);
        return Err(err);
    }
    let parsed = match parse_crnf_header(&hdr) {
        Ok(h) => h,
        Err(CrnfHeaderError::InvalidHeader) => {
            close_session(s, false);
            return Err(String::from("invalid CRNF frame header"));
        }
        Err(CrnfHeaderError::UnsupportedFormat(fmt)) => {
            close_session(s, false);
            let mut msg = String::with_capacity(48);
            write_remote_unsupported_fmt_err_into(&mut msg, u32::from(fmt));
            return Err(msg);
        }
        Err(CrnfHeaderError::DimensionsOutOfRange { width, height }) => {
            close_session(s, false);
            let mut msg = String::with_capacity(64);
            write_remote_dims_err_into(&mut msg, width, height);
            return Err(msg);
        }
    };
    let w = parsed.width;
    let h = parsed.height;
    let seq = parsed.seq;
    let payload_len = parsed.payload_bytes;
    let mut len_buf = [0u8; 4];
    if let Err(err) = read_exact(&mut s.stream, &mut len_buf, IO_TIMEOUT_MS) {
        close_session(s, false);
        return Err(err);
    }
    let wire_len = u32::from_le_bytes(len_buf) as usize;
    if !remote_window_validate_frame_payload(wire_len, payload_len) {
        close_session(s, false);
        let mut msg = String::with_capacity(72);
        write_remote_len_mismatch_err_into(&mut msg, wire_len, payload_len);
        return Err(msg);
    }
    s.frame_rgba.resize(payload_len, 0);
    if let Err(err) = read_exact(
        &mut s.stream,
        &mut s.frame_rgba[..payload_len],
        IO_TIMEOUT_MS,
    ) {
        close_session(s, false);
        return Err(err);
    }
    if parsed.is_bgra {
        bgra_to_rgba_in_place(&mut s.frame_rgba);
    }
    s.width = w;
    s.height = h;
    s.seq = seq;
    s.frames = s.frames.saturating_add(1);
    s.last_pull_us = remote_window_elapsed_us(t0, cpu::now_nanos());
    if present {
        if s.display.is_none() {
            match Lease::attach(0, Some((s.dst_x, s.dst_y))) {
                Ok(lease) => s.display = Some(lease),
                Err(err) => {
                    *SESSION.lock() = Some(s);
                    return Err(String::from(err));
                }
            }
        }
        let id = s.display.as_ref().unwrap().0;
        remote_window_copy_rgba_into(&mut s.present_rgba, &s.frame_rgba);
        if !live_window::publish(id, w, h, &mut s.present_rgba) {
            *SESSION.lock() = Some(s);
            return Err("remote surface retired".into());
        }
    }
    let (corner, center) = remote_window_sample_corner_center(&s.frame_rgba, w, h);
    let hash = crate::nvgpu_3d::fnv1a64(&s.frame_rgba);
    let mut out = String::with_capacity(256);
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
    *SESSION.lock() = Some(s);
    Ok(out)
}

fn send_input(kind: u8, flags: u16, a: i32, b: i32) -> Result<String, String> {
    if !remote_window_is_valid_input_kind(kind) {
        return Err(String::from("remote input kind must be 2, 3, or 4"));
    }
    let mut s = SESSION
        .lock()
        .take()
        .ok_or_else(|| String::from("no active remote window session"))?;
    let pkt = encode_crnw_packet(kind, flags, a, b);
    if let Err(err) = s.stream.write_all(&pkt) {
        close_session(s, false);
        return Err(err);
    }
    s.events_sent = s.events_sent.saturating_add(1);
    let mut out = String::with_capacity(128);
    write_remote_window_input_json(&mut out, kind, flags, a, b, s.events_sent);
    *SESSION.lock() = Some(s);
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
    let guard = SESSION.lock();
    let s = guard.as_ref()?;
    if !remote_window_has_complete_frame(s.width, s.height, s.frame_rgba.len()) {
        return None;
    }
    Some(crate::fb::encode_topdown_bmp(
        s.width,
        s.height,
        &s.frame_rgba,
        false,
    ))
}

/// Returns JSON status of the active remote window streaming session.
pub fn status_json() -> String {
    let mut out = String::with_capacity(256);
    let guard = SESSION.lock();
    let view = guard.as_ref().map(|s| RemoteWindowStatusView {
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
