//! Pure-safe (`#![forbid(unsafe_code)]`, `#![no_std]`) zero-allocation hot-path helpers shared
//! between `cranos-kernel` and host integration tests across eight subsystems:
//! 1. Canonical Naga IR structural hashing primitives (`wgpu_naga_hash.rs`)
//! 2. Windows multi-window agent stack-encoded wire frames and launch formatting (`win_agent_host.rs`)
//! 3. HTTP/1.1 framing, RFC 9112 keep-alive, TCP SYN options, RX overlap/gap slicing, and NewReno
//!    recovery state transitions (`net/listener.rs`)
//! 4. Guest network status JSON streaming and VR port-grant conflict detection (`net/guest.rs`)
//! 5. O(1) USB HID named-key tables, zero-alloc hotkey tokens, pointer packing, and COM1 serial
//!    key decoding (`input.rs`)
//! 6. xHCI USB mass storage TRB/endpoint context encoding, completion decoding, and retry policy
//!    (`xhci/storage.rs`)
//! 7. Cranpose platform blob-path validation/formatting, stereo PCM i16-to-f32 conversion, and
//!    wall-clock millisecond conversion (`cranpose_platform.rs`)
//! 8. Bare-metal PAL fd/iovec/timespec/nanosleep/layout/entropy validation (`pal.rs`)

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::alloc::Layout;

use crate::futex::EINVAL;
use crate::guest_net::VrPeerGrant;
use crate::shader_handles::CanonicalHasher;
use crate::usb_storage::Fault;
use crate::win_agent_proto::{
    FRAME_HDR_BYTES, MSG_HEARTBEAT, MSG_HEARTBEAT_ACK, MSG_HELLO_ACK, MSG_LAUNCH_APP, MSG_LOOK,
    MSG_WIN_EVENT, MSG_WIN_MAPPED,
};
use crate::window_protocol_v2::{MetaOpV2, WM_V2_VERSION, WindowMetaV2};

// ---------------------------------------------------------------------------
// 1. Canonical Naga IR structural hashing primitives (`wgpu_naga_hash.rs`)
// ---------------------------------------------------------------------------

/// Canonical quiet-NaN bit pattern used for IEEE 754 `f16` literals in `CRNP_NAGA_V1` digests.
pub const NAGA_CANONICAL_F16_NAN: u16 = 0x7E00;

/// Mixes a Naga `Scalar { kind, width }` pair into `h` using the `CRNP_NAGA_V1` encoding.
#[inline]
pub fn write_naga_scalar(h: &mut CanonicalHasher, kind_tag: u8, width: u8) {
    h.write_tag(kind_tag);
    h.write_u8(width);
}

/// Mixes an optional 1-byte tag (`0` when `None`, `1` + tag when `Some`) into `h`.
#[inline]
pub fn write_naga_opt_u8(h: &mut CanonicalHasher, value: Option<u8>) {
    match value {
        Some(v) => {
            h.write_u8(1);
            h.write_u8(v);
        }
        None => h.write_u8(0),
    }
}

/// Mixes an optional `u16` (`0` when `None`, `1` + little-endian `u16` when `Some`) into `h`.
#[inline]
pub fn write_naga_opt_u16(h: &mut CanonicalHasher, value: Option<u16>) {
    match value {
        Some(v) => {
            h.write_u8(1);
            h.write_u16(v);
        }
        None => h.write_u8(0),
    }
}

/// Mixes an optional `u32` (`0` when `None`, `1` + little-endian `u32` when `Some`) into `h`.
#[inline]
pub fn write_naga_opt_u32(h: &mut CanonicalHasher, value: Option<u32>) {
    match value {
        Some(v) => {
            h.write_u8(1);
            h.write_u32(v);
        }
        None => h.write_u8(0),
    }
}

/// Mixes an optional Naga `ResourceBinding { group, binding }` into `h`.
#[inline]
pub fn write_naga_opt_resource_binding(h: &mut CanonicalHasher, binding: Option<(u32, u32)>) {
    match binding {
        Some((group, binding)) => {
            h.write_u8(1);
            h.write_u32(group);
            h.write_u32(binding);
        }
        None => h.write_u8(0),
    }
}

/// Mixes a Naga `Binding::Location` record into `h` with exact `CRNP_NAGA_V1` framing.
#[inline]
pub fn write_naga_location_binding(
    h: &mut CanonicalHasher,
    location: u32,
    interpolation_tag: Option<u8>,
    sampling_tag: Option<u8>,
    blend_src: Option<u32>,
    per_primitive: bool,
) {
    h.write_u8(2);
    h.write_u32(location);
    write_naga_opt_u8(h, interpolation_tag);
    write_naga_opt_u8(h, sampling_tag);
    write_naga_opt_u32(h, blend_src);
    h.write_bool(per_primitive);
}

/// Mixes a canonicalized IEEE 754 `f16` bit pattern into `h` (normalizing all NaNs to `0x7E00`
/// while preserving signed zero).
#[inline]
pub fn write_naga_f16_bits(h: &mut CanonicalHasher, is_nan: bool, raw_bits: u16) {
    h.write_tag(3);
    let bits = if is_nan {
        NAGA_CANONICAL_F16_NAN
    } else {
        raw_bits
    };
    h.write_u16(bits);
}

/// Mixes a Naga `Constant` arena entry `(handle, name, ty, init)` into `h`.
#[inline]
pub fn write_naga_constant(
    h: &mut CanonicalHasher,
    handle: usize,
    name: Option<&str>,
    ty: usize,
    init: usize,
) {
    h.write_handle(handle);
    h.write_opt_str(name);
    h.write_handle(ty);
    h.write_handle(init);
}

/// Mixes a Naga `LocalVariable` arena entry `(handle, name, ty, init)` into `h`.
#[inline]
pub fn write_naga_local_var(
    h: &mut CanonicalHasher,
    handle: usize,
    name: Option<&str>,
    ty: usize,
    init: Option<usize>,
) {
    h.write_handle(handle);
    h.write_opt_str(name);
    h.write_handle(ty);
    h.write_opt_handle(init);
}

/// Mixes a Naga `EntryPoint` workgroup size triple and optional override handles into `h`.
#[inline]
pub fn write_naga_workgroup_size(
    h: &mut CanonicalHasher,
    workgroup_size: [u32; 3],
    overrides: Option<[Option<usize>; 3]>,
) {
    for w in workgroup_size {
        h.write_u32(w);
    }
    match overrides {
        Some(arr) => {
            h.write_u8(1);
            for item in arr {
                h.write_opt_handle(item);
            }
        }
        None => h.write_u8(0),
    }
}

/// Mixes a Naga `EntryPoint` mesh stage descriptor into `h`.
#[inline]
pub fn write_naga_mesh_stage_info(h: &mut CanonicalHasher, info: Option<NagaMeshStageDigest>) {
    match info {
        Some(mesh) => {
            h.write_u8(1);
            h.write_tag(mesh.topology_tag);
            h.write_u32(mesh.max_vertices);
            h.write_opt_handle(mesh.max_vertices_override);
            h.write_u32(mesh.max_primitives);
            h.write_opt_handle(mesh.max_primitives_override);
            h.write_handle(mesh.vertex_output_type);
            h.write_handle(mesh.primitive_output_type);
            h.write_handle(mesh.output_variable);
        }
        None => h.write_u8(0),
    }
}

/// Normalized handle/count payload for a Naga `MeshStageInfo` descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NagaMeshStageDigest {
    pub topology_tag: u8,
    pub max_vertices: u32,
    pub max_vertices_override: Option<usize>,
    pub max_primitives: u32,
    pub max_primitives_override: Option<usize>,
    pub vertex_output_type: usize,
    pub primitive_output_type: usize,
    pub output_variable: usize,
}

// ---------------------------------------------------------------------------
// 2. Windows Agent stack wire-frame encoders & launch helpers (`win_agent_host.rs`)
// ---------------------------------------------------------------------------

/// Encoded byte length of a `WinEvent` wire frame (`8B` header + `40B` payload).
pub const WIN_EVENT_WIRE_BYTES: usize = FRAME_HDR_BYTES + 40;
/// Encoded byte length of a `Heartbeat` or `HeartbeatAck` wire frame (`8B` header + `8B` payload).
pub const HEARTBEAT_WIRE_BYTES: usize = FRAME_HDR_BYTES + 8;
/// Encoded byte length of a `HelloAck` wire frame (`8B` header + `12B` payload).
pub const HELLO_ACK_WIRE_BYTES: usize = FRAME_HDR_BYTES + 12;
/// Encoded byte length of a `WinMapped` wire frame (`8B` header + `32B` payload).
pub const WIN_MAPPED_WIRE_BYTES: usize = FRAME_HDR_BYTES + 32;
/// Encoded byte length of a `Look` wire frame (`8B` header + `1B` payload).
pub const LOOK_WIRE_BYTES: usize = FRAME_HDR_BYTES + 1;

#[inline]
const fn write_u16_le<const N: usize>(buf: &mut [u8; N], off: usize, val: u16) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
}

#[inline]
const fn write_u32_le<const N: usize>(buf: &mut [u8; N], off: usize, val: u32) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

#[inline]
const fn write_u64_le<const N: usize>(buf: &mut [u8; N], off: usize, val: u64) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
    buf[off + 4] = b[4];
    buf[off + 5] = b[5];
    buf[off + 6] = b[6];
    buf[off + 7] = b[7];
}

/// Stack-encodes a `MSG_WIN_EVENT` wire frame without heap allocation.
#[inline]
pub const fn encode_win_event_frame(
    kind: u16,
    a: u32,
    b: u32,
    local_win_id: u32,
    host_token: u64,
    scale_milli: u64,
    state_flags: u64,
) -> [u8; WIN_EVENT_WIRE_BYTES] {
    let mut out = [0u8; WIN_EVENT_WIRE_BYTES];
    write_u16_le(&mut out, 0, MSG_WIN_EVENT);
    write_u32_le(&mut out, 4, 40);
    write_u16_le(&mut out, 8, kind);
    write_u32_le(&mut out, 12, a);
    write_u32_le(&mut out, 16, b);
    write_u32_le(&mut out, 20, local_win_id);
    write_u64_le(&mut out, 24, host_token);
    write_u64_le(&mut out, 32, scale_milli);
    write_u64_le(&mut out, 40, state_flags);
    out
}

/// Stack-encodes a `MSG_HEARTBEAT` wire frame without heap allocation.
#[inline]
pub const fn encode_heartbeat_frame(millis: u64) -> [u8; HEARTBEAT_WIRE_BYTES] {
    let mut out = [0u8; HEARTBEAT_WIRE_BYTES];
    write_u16_le(&mut out, 0, MSG_HEARTBEAT);
    write_u32_le(&mut out, 4, 8);
    write_u64_le(&mut out, 8, millis);
    out
}

/// Stack-encodes a `MSG_HEARTBEAT_ACK` wire frame without heap allocation.
#[inline]
pub const fn encode_heartbeat_ack_frame(millis: u64) -> [u8; HEARTBEAT_WIRE_BYTES] {
    let mut out = [0u8; HEARTBEAT_WIRE_BYTES];
    write_u16_le(&mut out, 0, MSG_HEARTBEAT_ACK);
    write_u32_le(&mut out, 4, 8);
    write_u64_le(&mut out, 8, millis);
    out
}

/// Stack-encodes a `MSG_HELLO_ACK` wire frame without heap allocation.
#[inline]
pub const fn encode_hello_ack_frame(agent_gen: u64, caps: u32) -> [u8; HELLO_ACK_WIRE_BYTES] {
    let mut out = [0u8; HELLO_ACK_WIRE_BYTES];
    write_u16_le(&mut out, 0, MSG_HELLO_ACK);
    write_u32_le(&mut out, 4, 12);
    write_u64_le(&mut out, 8, agent_gen);
    write_u32_le(&mut out, 16, caps);
    out
}

/// Stack-encodes a `MSG_WIN_MAPPED` wire frame without heap allocation.
#[inline]
pub const fn encode_win_mapped_frame(
    local_win_id: u32,
    host_id: u64,
    host_token: u64,
    min_commit_seq: u64,
) -> [u8; WIN_MAPPED_WIRE_BYTES] {
    let mut out = [0u8; WIN_MAPPED_WIRE_BYTES];
    write_u16_le(&mut out, 0, MSG_WIN_MAPPED);
    write_u32_le(&mut out, 4, 32);
    write_u32_le(&mut out, 8, local_win_id);
    write_u64_le(&mut out, 16, host_id);
    write_u64_le(&mut out, 24, host_token);
    write_u64_le(&mut out, 32, min_commit_seq);
    out
}

/// Stack-encodes a `MSG_LOOK` wire frame without heap allocation.
#[inline]
pub const fn encode_look_frame(dark: bool) -> [u8; LOOK_WIRE_BYTES] {
    let mut out = [0u8; LOOK_WIRE_BYTES];
    write_u16_le(&mut out, 0, MSG_LOOK);
    write_u32_le(&mut out, 4, 1);
    out[8] = if dark { 1 } else { 0 };
    out
}

#[inline]
fn push_len_prefixed_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u16::MAX as usize);
    out.extend_from_slice(&(len as u16).to_le_bytes());
    out.extend_from_slice(&bytes[..len]);
}

/// Encodes a `MSG_LAUNCH_APP` wire frame directly from borrowed launch fields into reusable `out`,
/// avoiding cloning `exe_path`, `working_dir`, and `args` into a temporary `AgentFrame`.
pub fn encode_launch_app_into(
    req_id: u64,
    run_id: u64,
    exe_path: &str,
    args: &[String],
    working_dir: &str,
    out: &mut Vec<u8>,
) {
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
    out.clear();
    out.reserve(FRAME_HDR_BYTES + payload_len);
    out.extend_from_slice(&MSG_LAUNCH_APP.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(payload_len as u32).to_le_bytes());
    out.extend_from_slice(&req_id.to_le_bytes());
    out.extend_from_slice(&run_id.to_le_bytes());
    push_len_prefixed_str(out, exe_path);
    push_len_prefixed_str(out, working_dir);
    let argc = args.len().min(64) as u16;
    out.extend_from_slice(&argc.to_le_bytes());
    for arg in args.iter().take(64) {
        push_len_prefixed_str(out, arg);
    }
}

#[inline]
fn push_u64_decimal(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

/// Formats a Windows launch failure string (`"code={code}: {message}"`) into reusable `out`.
pub fn write_launch_error_into(out: &mut String, code: u32, message: &str) {
    out.clear();
    out.reserve(18 + message.len());
    out.push_str("code=");
    push_u64_decimal(out, u64::from(code));
    out.push_str(": ");
    out.push_str(message);
}

/// Derives the borrowed display label for a Windows app launch without extra allocation when
/// `label` is blank.
#[inline]
pub fn derive_win_app_label<'a>(label: &'a str, exe_path: &'a str) -> &'a str {
    if !label.trim().is_empty() {
        return label;
    }
    let file = exe_path.rsplit(['\\', '/']).next().unwrap_or(exe_path);
    file.strip_suffix(".exe").unwrap_or(file)
}

/// Builds a Wire ABI v2 `Unmap` metadata packet for `(local_win_id, host_token)`.
#[inline]
pub const fn build_unmap_meta_v2(local_win_id: u32, host_token: u64) -> WindowMetaV2 {
    WindowMetaV2 {
        version: WM_V2_VERSION,
        op: MetaOpV2::Unmap as u32,
        local_win_id,
        parent_local_id: 0,
        launch_id: 0,
        kind: 0,
        modal_scope: 0,
        flags: 0,
        min_w: 0,
        min_h: 0,
        max_w: 0,
        max_h: 0,
        anchor_x: 0,
        anchor_y: 0,
        anchor_w: 0,
        anchor_h: 0,
        host_token,
        configure_serial: 0,
        title: [0u8; 64],
        app_id: [0u8; 48],
        reserved: [0u8; 8],
    }
}

// ---------------------------------------------------------------------------
// 3. HTTP/1.1 framing, keep-alive & TCP listener primitives (`net/listener.rs`)
// ---------------------------------------------------------------------------

/// Maximum retained capacity for reused `ApiConn` RX/TX buffers after a connection closes or
/// reuses a slot on `SYN`.
pub const API_CONN_RETAIN_CAP: usize = 65_536;

/// Parsed HTTP/1.1 request framing boundaries extracted in a single pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HttpHeadFraming {
    pub header_end: usize,
    pub content_length: usize,
    pub total_len: usize,
    pub keep_alive: bool,
}

/// Parsed TCP `SYN` option values (`MSS` and optional RFC 7323 window scale).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TcpSynOptions {
    pub peer_mss: usize,
    pub peer_wscale: Option<u8>,
}

/// Result of aligning an inbound TCP segment payload to `RCV.NXT` (`peer_seq`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TcpRxFresh<'a> {
    pub fresh: &'a [u8],
    pub is_overlap: bool,
    pub is_gap: bool,
}

/// Finds the first index of `"\r\n\r\n"` in `buf` using a proven exact 4-byte skip scan.
#[inline]
pub fn find_http_header_end(buf: &[u8]) -> Option<usize> {
    if buf.len() < 4 {
        return None;
    }
    let limit = buf.len() - 3;
    let mut i = 0usize;
    while i < limit {
        let b3 = buf[i + 3];
        if b3 == b'\n' {
            if buf[i] == b'\r' && buf[i + 1] == b'\n' && buf[i + 2] == b'\r' {
                return Some(i);
            }
            i += 2;
        } else if b3 == b'\r' {
            i += 1;
        } else {
            i += 4;
        }
    }
    None
}

/// Parses an HTTP request header block for `Content-Length` and returns the total byte length of
/// the first complete request in `rx_buf`, or `None` if incomplete or overflowing.
pub fn parse_complete_http_request_len(rx_buf: &[u8]) -> Option<usize> {
    let end = find_http_header_end(rx_buf)?;
    let headers = core::str::from_utf8(&rx_buf[..end]).unwrap_or("");
    let mut len = 0usize;
    for line in headers.lines().skip(1) {
        if let Some((key, value)) = line.split_once(':')
            && key.trim().eq_ignore_ascii_case("content-length")
        {
            len = value.trim().parse::<usize>().unwrap_or(0);
        }
    }
    let total = end.checked_add(4)?.checked_add(len)?;
    (rx_buf.len() >= total).then_some(total)
}

/// Determines whether an HTTP request header block requests a persistent connection (RFC 9112 §9.3).
pub fn http_request_wants_keep_alive(headers: &str) -> bool {
    let first_line = headers.lines().next().unwrap_or("");
    let version = first_line.split_whitespace().nth(2).unwrap_or("");
    let is_http11 = version.eq_ignore_ascii_case("HTTP/1.1");
    let is_http10 = version.eq_ignore_ascii_case("HTTP/1.0");
    if !is_http11 && !is_http10 {
        return false;
    }
    let mut saw_close = false;
    let mut saw_keep_alive = false;
    for line in headers.lines().skip(1) {
        if let Some((key, value)) = line.split_once(':') {
            let k = key.trim();
            if k.eq_ignore_ascii_case("transfer-encoding") {
                return false;
            }
            if k.eq_ignore_ascii_case("connection") {
                for tok in value.split(',') {
                    let t = tok.trim();
                    if t.eq_ignore_ascii_case("close") {
                        saw_close = true;
                    } else if t.eq_ignore_ascii_case("keep-alive") {
                        saw_keep_alive = true;
                    }
                }
            }
        }
    }
    if saw_close {
        false
    } else if is_http11 {
        true
    } else {
        saw_keep_alive
    }
}

/// Parses HTTP header end, `Content-Length`, total request length, and RFC 9112 keep-alive in a
/// single pass over `rx_buf`, returning `None` until a full request is buffered.
pub fn parse_http_head(rx_buf: &[u8]) -> Option<HttpHeadFraming> {
    let header_end = find_http_header_end(rx_buf)?;
    let headers = core::str::from_utf8(&rx_buf[..header_end]).unwrap_or("");
    let mut lines = headers.lines();
    let first_line = lines.next().unwrap_or("");
    let version = first_line.split_whitespace().nth(2).unwrap_or("");
    let is_http11 = version.eq_ignore_ascii_case("HTTP/1.1");
    let is_http10 = version.eq_ignore_ascii_case("HTTP/1.0");
    let mut content_length = 0usize;
    let mut saw_transfer_encoding = false;
    let mut saw_close = false;
    let mut saw_keep_alive = false;
    for line in lines {
        if let Some((key, value)) = line.split_once(':') {
            let k = key.trim();
            if k.eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse::<usize>().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("transfer-encoding") {
                saw_transfer_encoding = true;
            } else if k.eq_ignore_ascii_case("connection") {
                for tok in value.split(',') {
                    let t = tok.trim();
                    if t.eq_ignore_ascii_case("close") {
                        saw_close = true;
                    } else if t.eq_ignore_ascii_case("keep-alive") {
                        saw_keep_alive = true;
                    }
                }
            }
        }
    }
    let total_len = header_end.checked_add(4)?.checked_add(content_length)?;
    if rx_buf.len() < total_len {
        return None;
    }
    let keep_alive = if (!is_http11 && !is_http10) || saw_transfer_encoding || saw_close {
        false
    } else if is_http11 {
        true
    } else {
        saw_keep_alive
    };
    Some(HttpHeadFraming {
        header_end,
        content_length,
        total_len,
        keep_alive,
    })
}

/// Parses TCP `SYN` option bytes for MSS (kind 2, clamped to `536..=default_mss`) and RFC 7323
/// Window Scale (kind 3, capped at `14`). Stops fail-closed on malformed option lengths.
pub fn parse_tcp_syn_options(opts: &[u8], default_mss: usize) -> TcpSynOptions {
    let mut peer_mss = default_mss;
    let mut peer_wscale = None;
    let mut o = 0usize;
    while o < opts.len() {
        match opts[o] {
            0 => break,
            1 => o += 1,
            kind => {
                if o + 1 >= opts.len() {
                    break;
                }
                let olen = usize::from(opts[o + 1]);
                if olen < 2 || o + olen > opts.len() {
                    break;
                }
                if kind == 2 && olen == 4 {
                    let m = usize::from(u16::from_be_bytes([opts[o + 2], opts[o + 3]]));
                    peer_mss = m.clamp(536, default_mss.max(536));
                } else if kind == 3 && olen == 3 {
                    peer_wscale = Some(opts[o + 2].min(14));
                }
                o += olen;
            }
        }
    }
    TcpSynOptions {
        peer_mss,
        peer_wscale,
    }
}

/// Computes the fresh suffix at `peer_seq` (`RCV.NXT`) from an inbound TCP segment payload,
/// classifying retransmitted overlaps and sequence gaps across 32-bit wraparound.
#[inline]
pub fn slice_tcp_rx_fresh(peer_seq: u32, seg_seq: u32, payload: &[u8]) -> TcpRxFresh<'_> {
    let skip = peer_seq.wrapping_sub(seg_seq);
    let fresh = payload.get(skip as usize..).unwrap_or_default();
    let is_overlap = skip > 0 && !fresh.is_empty();
    let is_gap = !is_overlap && (skip as i32) < 0;
    TcpRxFresh {
        fresh,
        is_overlap,
        is_gap,
    }
}

/// Bounds retained buffer capacity on a cleared `Vec<u8>` without releasing steady-state capacity.
#[inline]
pub fn clear_with_bounded_retention(buf: &mut Vec<u8>, max_retain: usize) {
    buf.clear();
    if buf.capacity() > max_retain {
        buf.shrink_to(max_retain);
    }
}

// ---------------------------------------------------------------------------
// 4. Guest network status JSON & VR grant conflict checks (`net/guest.rs`)
// ---------------------------------------------------------------------------

/// Snapshot of one bound guest network router's counters for lock-free JSON formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestNetCounters {
    pub sent: u64,
    pub received: u64,
    pub denied: u64,
    pub dropped: u64,
    pub peak_queued: usize,
}

/// Snapshot of a guest network slot's state captured under the `ACTIVE` spinlock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestNetStatusSnapshot {
    Missing,
    Pending,
    Bound(GuestNetCounters),
}

/// Streams a guest network status JSON object directly into `out` without `format!` churn.
pub fn write_guest_net_status_json_into(status: GuestNetStatusSnapshot, out: &mut String) {
    out.clear();
    match status {
        GuestNetStatusSnapshot::Missing => out.push_str("null"),
        GuestNetStatusSnapshot::Pending => out.push_str(
            r#"{"pending":true,"sent":0,"received":0,"denied":0,"dropped":0,"peak_queued":0}"#,
        ),
        GuestNetStatusSnapshot::Bound(c) => {
            out.reserve(96);
            out.push_str(r#"{"sent":"#);
            push_u64_decimal(out, c.sent);
            out.push_str(r#","received":"#);
            push_u64_decimal(out, c.received);
            out.push_str(r#","denied":"#);
            push_u64_decimal(out, c.denied);
            out.push_str(r#","dropped":"#);
            push_u64_decimal(out, c.dropped);
            out.push_str(r#","peak_queued":"#);
            push_u64_decimal(out, c.peak_queued as u64);
            out.push('}');
        }
    }
}

/// Returns `true` when two LAN VR peer port grants collide on their TCP control port or overlap
/// on their bounded UDP media port ranges.
#[inline]
pub const fn vr_grants_conflict(a: VrPeerGrant, b: VrPeerGrant) -> bool {
    if a.tcp_port == b.tcp_port {
        return true;
    }
    if let (Some(ua), Some(ub)) = (a.udp_ports, b.udp_ports)
        && ua.first() <= ub.last()
        && ub.first() <= ua.last()
    {
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// 5. O(1) HID named keys, zero-alloc hotkeys, pointer packing & COM1 (`input.rs`)
// ---------------------------------------------------------------------------

/// Non-character keyboard keys recognized by CranOS's input queue and hotkey router.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NamedKeyTag {
    Enter = 0,
    Backspace = 1,
    Delete = 2,
    Tab = 3,
    Escape = 4,
    Left = 5,
    Right = 6,
    Up = 7,
    Down = 8,
    Home = 9,
    End = 10,
    PageUp = 11,
    PageDown = 12,
    F1 = 13,
    F2 = 14,
    F3 = 15,
    F4 = 16,
    F5 = 17,
    F6 = 18,
    F7 = 19,
    F8 = 20,
    F9 = 21,
    F10 = 22,
    F11 = 23,
    F12 = 24,
    F13 = 25,
    PrintScreen = 26,
}

const USB_NAMED_MIN: u8 = 0x28;
const USB_NAMED_MAX: u8 = 0x68;
const USB_NAMED_SPAN: usize = (USB_NAMED_MAX - USB_NAMED_MIN) as usize + 1;

const USB_USAGE_TO_NAMED: [Option<NamedKeyTag>; USB_NAMED_SPAN] = {
    let mut table = [None; USB_NAMED_SPAN];
    table[(0x28 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::Enter);
    table[(0x29 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::Escape);
    table[(0x2A - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::Backspace);
    table[(0x2B - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::Tab);
    table[(0x3A - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F1);
    table[(0x3B - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F2);
    table[(0x3C - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F3);
    table[(0x3D - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F4);
    table[(0x3E - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F5);
    table[(0x3F - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F6);
    table[(0x40 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F7);
    table[(0x41 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F8);
    table[(0x42 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F9);
    table[(0x43 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F10);
    table[(0x44 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F11);
    table[(0x45 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F12);
    table[(0x46 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::PrintScreen);
    table[(0x4A - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::Home);
    table[(0x4B - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::PageUp);
    table[(0x4C - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::Delete);
    table[(0x4D - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::End);
    table[(0x4E - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::PageDown);
    table[(0x4F - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::Right);
    table[(0x50 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::Left);
    table[(0x51 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::Down);
    table[(0x52 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::Up);
    table[(0x58 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::Enter);
    table[(0x68 - USB_NAMED_MIN) as usize] = Some(NamedKeyTag::F13);
    table
};

const NAMED_TO_USB_USAGE: [u8; 27] = [
    0x28, 0x2A, 0x4C, 0x2B, 0x29, 0x50, 0x4F, 0x52, 0x51, 0x4A, 0x4D, 0x4B, 0x4E, 0x3A, 0x3B, 0x3C,
    0x3D, 0x3E, 0x3F, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x68, 0x46,
];

const NAMED_HOTKEY_TOKENS: [&str; 27] = [
    "enter",
    "backspace",
    "delete",
    "tab",
    "escape",
    "left",
    "right",
    "up",
    "down",
    "home",
    "end",
    "pageup",
    "pagedown",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f8",
    "f9",
    "f10",
    "f11",
    "f12",
    "f13",
    "printscreen",
];

const ASCII_ALNUM_LOWER: &str = "0123456789abcdefghijklmnopqrstuvwxyz";

/// O(1) lookup from USB HID keyboard usage code to [`NamedKeyTag`].
#[inline]
pub const fn named_key_from_usb_usage(usage: u8) -> Option<NamedKeyTag> {
    if usage < USB_NAMED_MIN || usage > USB_NAMED_MAX {
        return None;
    }
    USB_USAGE_TO_NAMED[(usage - USB_NAMED_MIN) as usize]
}

/// O(1) reverse lookup from [`NamedKeyTag`] to its canonical primary USB HID usage code.
#[inline]
pub const fn usb_usage_from_named_key(tag: NamedKeyTag) -> u8 {
    NAMED_TO_USB_USAGE[tag as usize]
}

/// Returns the static normalized hotkey token for a [`NamedKeyTag`] with zero allocation.
#[inline]
pub const fn hotkey_token_for_named(tag: NamedKeyTag) -> &'static str {
    NAMED_HOTKEY_TOKENS[tag as usize]
}

/// Returns the static normalized hotkey token for a character (`' '` or ASCII alphanumeric) with
/// zero allocation, or `None` for all other characters.
#[inline]
pub fn hotkey_token_for_char(ch: char) -> Option<&'static str> {
    if ch == ' ' {
        return Some("space");
    }
    let idx = match ch {
        '0'..='9' => (ch as u8 - b'0') as usize,
        'a'..='z' => 10 + (ch as u8 - b'a') as usize,
        'A'..='Z' => 10 + (ch as u8 - b'A') as usize,
        _ => return None,
    };
    Some(&ASCII_ALNUM_LOWER[idx..idx + 1])
}

/// Returns `true` when `c` requires holding Shift on a US QWERTY keyboard.
#[inline]
pub const fn char_implies_us_shift(c: char) -> bool {
    matches!(
        c,
        'A'..='Z'
            | '!'
            | '@'
            | '#'
            | '$'
            | '%'
            | '^'
            | '&'
            | '*'
            | '('
            | ')'
            | '_'
            | '+'
            | '{'
            | '}'
            | ':'
            | '"'
            | '~'
            | '|'
            | '<'
            | '>'
            | '?'
    )
}

/// Packs normalized absolute pointer coordinates (`0..=32767`) with a valid flag in bit 31.
#[inline]
pub const fn pack_live_abs_pointer(x: u16, y: u16) -> u32 {
    (1u32 << 31) | (((x & 0x7FFF) as u32) << 15) | ((y & 0x7FFF) as u32)
}

/// Unpacks an atomic live absolute pointer word produced by [`pack_live_abs_pointer`].
#[inline]
pub const fn unpack_live_abs_pointer(raw: u32) -> Option<(u16, u16)> {
    if (raw & (1u32 << 31)) != 0 {
        Some((((raw >> 15) & 0x7FFF) as u16, (raw & 0x7FFF) as u16))
    } else {
        None
    }
}

/// Decoded COM1 serial input key target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SerialKeyTarget {
    Char(char),
    Named(NamedKeyTag),
}

/// Decoded COM1 serial byte action (`ctrl_alt` is `true` for `0x14` Ctrl+T terminal trigger).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SerialInputAction {
    pub key: SerialKeyTarget,
    pub ctrl_alt: bool,
}

/// Decodes one byte read from COM1 serial into a CranOS desktop key tap.
#[inline]
pub const fn decode_com1_serial_byte(b: u8) -> Option<SerialInputAction> {
    match b {
        b'\r' | b'\n' => Some(SerialInputAction {
            key: SerialKeyTarget::Named(NamedKeyTag::Enter),
            ctrl_alt: false,
        }),
        0x08 | 0x7F => Some(SerialInputAction {
            key: SerialKeyTarget::Named(NamedKeyTag::Backspace),
            ctrl_alt: false,
        }),
        b'\t' => Some(SerialInputAction {
            key: SerialKeyTarget::Named(NamedKeyTag::Tab),
            ctrl_alt: false,
        }),
        0x14 => Some(SerialInputAction {
            key: SerialKeyTarget::Char('t'),
            ctrl_alt: true,
        }),
        0x1B => Some(SerialInputAction {
            key: SerialKeyTarget::Named(NamedKeyTag::Escape),
            ctrl_alt: false,
        }),
        0x20..=0x7E => Some(SerialInputAction {
            key: SerialKeyTarget::Char(b as char),
            ctrl_alt: false,
        }),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// 6. xHCI USB mass storage TRB / endpoint context helpers (`xhci/storage.rs`)
// ---------------------------------------------------------------------------

/// Classification of an xHCI Transfer Event TRB against one USB mass storage stick's active wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XhciTransferMatch {
    /// Event belongs to a different USB device slot.
    OtherSlot,
    /// Event belongs to this slot but not the awaited endpoint/TRB, or is the intermediate TRB of
    /// a multi-TRB control transfer that succeeded.
    ConsumedNoAnswer,
    /// Transfer completed successfully with the exact number of transferred bytes.
    Completed(usize),
    /// Transfer stalled after moving the reported number of bytes.
    Stalled(usize),
    /// Transfer failed with a non-stall xHCI completion code.
    ErrorCode(u32),
}

/// Decodes an xHCI Transfer Event TRB (`control`, `status`, `param`) for a USB mass storage stick.
#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn decode_xhci_transfer_event(
    control: u32,
    status: u32,
    param: u64,
    expected_slot: u8,
    expected_dci: Option<(u8, u64, u64, usize)>,
) -> XhciTransferMatch {
    let slot = (control >> 24) as u8;
    if slot != expected_slot {
        return XhciTransferMatch::OtherSlot;
    }
    let from = ((control >> 16) as u8) & 0x1F;
    let Some((dci, first, last, len)) = expected_dci else {
        return XhciTransferMatch::ConsumedNoAnswer;
    };
    if dci != from || (param != first && param != last) {
        return XhciTransferMatch::ConsumedNoAnswer;
    }
    let moved = len.saturating_sub((status & 0xFF_FFFF) as usize);
    match status >> 24 {
        1 | 13 if param != last => XhciTransferMatch::ConsumedNoAnswer,
        1 | 13 => XhciTransferMatch::Completed(moved),
        6 => XhciTransferMatch::Stalled(moved),
        code => XhciTransferMatch::ErrorCode(code),
    }
}

/// Decodes an xHCI Command Completion Event TRB (`status`, `param`) against an awaited command TRB.
#[inline]
pub const fn decode_xhci_command_event(
    status: u32,
    param: u64,
    expected_trb: u64,
) -> Option<Result<usize, u32>> {
    if param != expected_trb {
        return None;
    }
    let code = status >> 24;
    if code == 1 {
        Some(Ok(0))
    } else {
        Some(Err(code))
    }
}

/// Encodes Input Control Context `(drop_flags, add_flags, max_dci)` for a bulk IN/OUT pair.
#[inline]
pub const fn build_xhci_bulk_input_flags(
    in_dci: u8,
    out_dci: u8,
    drop_existing: bool,
) -> (u32, u32, u32) {
    let flags = (1u32 << (in_dci & 31)) | (1u32 << (out_dci & 31));
    let drop_flags = if drop_existing { flags } else { 0 };
    let add_flags = flags | 1;
    let max_dci = if in_dci >= out_dci {
        in_dci as u32
    } else {
        out_dci as u32
    };
    (drop_flags, add_flags, max_dci)
}

/// Updates Slot Context DW0 `Context Entries` (bits `31:27`) to be at least `entries`.
#[inline]
pub const fn update_xhci_slot_ctx_entries(slot_dw0: u32, entries: u32) -> u32 {
    let current = slot_dw0 >> 27;
    let next = if current >= entries { current } else { entries };
    (slot_dw0 & !(0x1F << 27)) | ((next & 0x1F) << 27)
}

/// Encodes xHCI Bulk Endpoint Context DW1..DW4 (`ep_type`: `6` for Bulk IN, `2` for Bulk OUT).
#[inline]
pub const fn build_xhci_bulk_ep_context(
    ep_type: u32,
    packet: u16,
    burst: u8,
    tr_deq_phys: u64,
) -> [u32; 4] {
    let dw1 = (3u32 << 1) | (ep_type << 3) | ((burst as u32) << 8) | ((packet as u32) << 16);
    let dw2 = tr_deq_phys as u32;
    let dw3 = (tr_deq_phys >> 32) as u32;
    let dw4 = 3072u32;
    [dw1, dw2, dw3, dw4]
}

/// Encodes the TRB control word for an xHCI Normal bulk transfer TRB.
#[inline]
pub const fn build_xhci_bulk_trb_control(trb_type_normal: u32, is_in: bool) -> u32 {
    let flags = if is_in { (1 << 5) | (1 << 2) } else { 1 << 5 };
    (trb_type_normal << 10) | flags
}

/// Encodes the TRB control word for an xHCI endpoint-scoped command (`Stop`, `Reset`, `SetTrDeq`).
#[inline]
pub const fn build_xhci_ep_cmd_control(trb_type: u32, slot: u8, dci: u8) -> u32 {
    (trb_type << 10) | ((dci as u32) << 16) | ((slot as u32) << 24)
}

/// Next retry action when opening a USB mass storage stick fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StickOpenRetry {
    Retry { tries: u8, next_ns: u64 },
    GiveUp,
}

/// Computes the next open retry schedule for a USB mass storage stick after `fault`.
#[inline]
pub const fn decide_stick_open_retry(
    tries: u8,
    max_tries: u8,
    now_ns: u64,
    next_card_ns: u64,
    next_try_ns: u64,
    fault: Fault,
) -> StickOpenRetry {
    match fault {
        Fault::Changed => StickOpenRetry::Retry {
            tries: 0,
            next_ns: now_ns.saturating_add(next_card_ns),
        },
        _ if tries.saturating_add(1) < max_tries => StickOpenRetry::Retry {
            tries: tries + 1,
            next_ns: now_ns.saturating_add(next_try_ns),
        },
        _ => StickOpenRetry::GiveUp,
    }
}

// ---------------------------------------------------------------------------
// 7. Cranpose platform bridge helpers (`cranpose_platform.rs`)
// ---------------------------------------------------------------------------

const INV_I16_SCALE: f32 = 1.0 / 32_768.0;

/// Validates a FAT32 LFN blob-store path segment (`1..=255` ASCII `[A-Za-z0-9._-]`, no leading `.`
/// and no `..`), failing closed in O(1) on empty or oversized inputs.
#[inline]
pub fn is_valid_blob_segment(segment: &str) -> bool {
    let bytes = segment.as_bytes();
    if bytes.is_empty() || bytes.len() > 255 || bytes[0] == b'.' {
        return false;
    }
    let mut prev_dot = false;
    for &b in bytes {
        if !(b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')) {
            return false;
        }
        if b == b'.' {
            if prev_dot {
                return false;
            }
            prev_dot = true;
        } else {
            prev_dot = false;
        }
    }
    true
}

/// Formats `"{root}/{namespace}"` into `out` after validating `namespace`, returning `false` on
/// invalid segment without touching `out`.
pub fn write_blob_namespace_dir_into(root: &str, namespace: &str, out: &mut String) -> bool {
    if !is_valid_blob_segment(namespace) {
        return false;
    }
    out.clear();
    out.reserve(root.len() + 1 + namespace.len());
    out.push_str(root);
    out.push('/');
    out.push_str(namespace);
    true
}

/// Formats `"{root}/{namespace}/{key}"` into `out` after validating both segments, returning
/// `false` on invalid input without touching `out`.
pub fn write_blob_path_into(root: &str, namespace: &str, key: &str, out: &mut String) -> bool {
    if !is_valid_blob_segment(namespace) || !is_valid_blob_segment(key) {
        return false;
    }
    out.clear();
    out.reserve(root.len() + 2 + namespace.len() + key.len());
    out.push_str(root);
    out.push('/');
    out.push_str(namespace);
    out.push('/');
    out.push_str(key);
    true
}

/// Converts stereo little-endian signed 16-bit PCM bytes into normalized `f32` samples in `out`,
/// preserving stereo pair alignment and returning the sample count written.
pub fn pcm_i16le_stereo_to_f32(pcm: &[u8], out: &mut [f32]) -> usize {
    let samples = ((pcm.len() / 2).min(out.len())) & !1;
    let pairs = pcm[..samples * 2].as_chunks::<2>().0;
    for (dst, &[lo, hi]) in out[..samples].iter_mut().zip(pairs) {
        *dst = f32::from(i16::from_le_bytes([lo, hi])) * INV_I16_SCALE;
    }
    samples
}

/// Converts optional Unix wall-clock nanoseconds (clamping negatives to `0`) into milliseconds,
/// falling back to `fallback_secs * 1000`.
#[inline]
pub const fn unix_ns_to_ms_clamped(unix_ns: Option<i64>, fallback_secs: u64) -> u64 {
    match unix_ns {
        Some(ns) => {
            let ms = ns / 1_000_000;
            if ms < 0 { 0 } else { ms as u64 }
        }
        None => fallback_secs.saturating_mul(1_000),
    }
}

// ---------------------------------------------------------------------------
// 8. Bare-metal PAL ABI validation & conversion helpers (`pal.rs`)
// ---------------------------------------------------------------------------

/// POSIX `EBADF` returned by `sys_read`/`sys_write` on unsupported descriptors.
pub const PAL_EBADF: i32 = 9;
/// POSIX `EFAULT` returned by PAL syscalls on null pointers.
pub const PAL_EFAULT: i32 = 14;
/// POSIX `CLOCK_REALTIME` identifier (`hermit-abi-0.5.3`).
pub const PAL_CLOCK_REALTIME: i32 = 1;
/// POSIX `CLOCK_MONOTONIC` identifier (`hermit-abi-0.5.3`).
pub const PAL_CLOCK_MONOTONIC: i32 = 4;
/// Standard input file descriptor.
pub const PAL_STDIN_FILENO: i32 = 0;
/// Standard output file descriptor.
pub const PAL_STDOUT_FILENO: i32 = 1;
/// Standard error file descriptor.
pub const PAL_STDERR_FILENO: i32 = 2;
/// Maximum `iovec` entries processed by `sys_writev`.
pub const PAL_IOV_MAX: usize = 1024;

/// Validation action for one `IoVec` element in `sys_writev`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PalWritevStep {
    Skip,
    Take(usize),
    Stop,
    Fault(isize),
}

/// Allocator plan returned by [`plan_pal_alloc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PalAllocPlan {
    ZeroSize(usize),
    Valid(Layout),
    Invalid,
}

/// Validates a `sys_write` call and returns the clamped byte count to write.
#[inline]
pub const fn validate_pal_write_fd(fd: i32, len: usize, is_null: bool) -> Result<usize, isize> {
    if fd != PAL_STDOUT_FILENO && fd != PAL_STDERR_FILENO {
        return Err(-(PAL_EBADF as isize));
    }
    if len == 0 {
        return Ok(0);
    }
    if is_null {
        return Err(-(PAL_EFAULT as isize));
    }
    let max = isize::MAX as usize;
    Ok(if len < max { len } else { max })
}

/// Validates a `sys_read` or `sys_readv` call on `STDIN_FILENO`.
#[inline]
pub const fn validate_pal_read_fd(fd: i32, count: usize, is_null: bool) -> Result<(), isize> {
    if fd != PAL_STDIN_FILENO {
        return Err(-(PAL_EBADF as isize));
    }
    if count > 0 && is_null {
        return Err(-(PAL_EFAULT as isize));
    }
    Ok(())
}

/// Validates a `sys_writev` header and returns the clamped `iovec` entry count (`0..=PAL_IOV_MAX`).
#[inline]
pub const fn validate_pal_writev_head(
    fd: i32,
    iovcnt: usize,
    is_null: bool,
) -> Result<usize, isize> {
    if fd != PAL_STDOUT_FILENO && fd != PAL_STDERR_FILENO {
        return Err(-(PAL_EBADF as isize));
    }
    if iovcnt == 0 {
        return Ok(0);
    }
    if is_null {
        return Err(-(PAL_EFAULT as isize));
    }
    Ok(if iovcnt < PAL_IOV_MAX {
        iovcnt
    } else {
        PAL_IOV_MAX
    })
}

/// Validates one `IoVec` entry during `sys_writev` given the bytes already written (`total`).
#[inline]
pub const fn plan_pal_writev_entry(iov_len: usize, is_null: bool, total: usize) -> PalWritevStep {
    if iov_len == 0 {
        return PalWritevStep::Skip;
    }
    if is_null {
        return if total > 0 {
            PalWritevStep::Fault(total as isize)
        } else {
            PalWritevStep::Fault(-(PAL_EFAULT as isize))
        };
    }
    let avail = (isize::MAX as usize).saturating_sub(total);
    let take = if iov_len < avail { iov_len } else { avail };
    if take == 0 {
        PalWritevStep::Stop
    } else {
        PalWritevStep::Take(take)
    }
}

/// Validates `clockid` and converts monotonic/realtime nanoseconds into `(tv_sec, tv_nsec)`.
#[inline]
pub const fn pal_clock_timespec(
    clockid: i32,
    since_boot_ns: u64,
    unix_now_ns: Option<i64>,
) -> Result<(i64, i32), i32> {
    if clockid != PAL_CLOCK_MONOTONIC && clockid != PAL_CLOCK_REALTIME {
        return Err(-EINVAL);
    }
    let ns = if clockid == PAL_CLOCK_REALTIME {
        match unix_now_ns {
            Some(v) if v >= 0 => v as u64,
            _ => since_boot_ns,
        }
    } else {
        since_boot_ns
    };
    Ok(((ns / 1_000_000_000) as i64, (ns % 1_000_000_000) as i32))
}

/// Validates a `Timespec` for `sys_nanosleep` and computes total sleep nanoseconds (saturating).
#[inline]
pub const fn pal_nanosleep_total_ns(tv_sec: i64, tv_nsec: i32) -> Result<u64, i32> {
    if tv_sec < 0 || tv_nsec < 0 || tv_nsec >= 1_000_000_000 {
        return Err(-EINVAL);
    }
    Ok((tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(tv_nsec as u64))
}

/// Validates `(size, align)` for `sys_malloc` / `sys_alloc_zeroed` / `sys_realloc`.
#[inline]
pub fn plan_pal_alloc(size: usize, align: usize) -> PalAllocPlan {
    let align = align.max(1);
    if size == 0 {
        return PalAllocPlan::ZeroSize(align);
    }
    match Layout::from_size_align(size, align) {
        Ok(layout) => PalAllocPlan::Valid(layout),
        Err(_) => PalAllocPlan::Invalid,
    }
}

/// Validates `sys_read_entropy(buf, len, flags)` and returns the clamped byte count.
#[inline]
pub const fn validate_pal_entropy_request(
    len: usize,
    flags: u32,
    is_null: bool,
) -> Result<usize, isize> {
    if flags != 0 {
        return Err(-(EINVAL as isize));
    }
    if len == 0 {
        return Ok(0);
    }
    if is_null {
        return Err(-(PAL_EFAULT as isize));
    }
    let max = isize::MAX as usize;
    Ok(if len < max { len } else { max })
}

/// Mixes a hardware timestamp into the PAL's rolling event-time entropy word.
#[inline]
pub const fn mix_pal_event_time(old: u64, rdtsc: u64) -> u64 {
    old.rotate_left(11) ^ rdtsc
}
