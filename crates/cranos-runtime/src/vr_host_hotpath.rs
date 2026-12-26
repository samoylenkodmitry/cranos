#![forbid(unsafe_code)]

//! Zero-allocation bare-metal CranVR host hot-path primitives:
//! - flat packed [`UdpPacketArena`] and bounded [`ByteBufPool`] eliminating per-packet heap churn,
//! - SWAR 8-byte Annex-B H.264/HEVC start-code scanner and single-pass parameter-set inspector,
//! - division-free bit-exact Bresenham 32 bpp video downsampler,
//! - zero-allocation VDF & ASCII case-insensitive matchers for Steam VR game discovery,
//! - streaming RFC 8259 JSON serializers for VR workspace, capture store, and 1 Hz menu status,
//! - fail-closed pose/quaternion and spatial frame validation.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::capture_storage::{CaptureStore, MAX_CAPTURE_STORE_BYTES, SavedCaptureNote};
use crate::vr_spatial_workspace::{
    DualControllerArbiter, MAX_SPATIAL_PANELS, PanelSource, SpatialPanel, VrSpatialWorkspace,
};

/// Maximum single-frame dimension accepted by VR downsampling and capture helpers.
pub const MAX_VR_FRAME_DIM: u32 = 8192;

/// Contiguous byte arena staging a burst of outgoing UDP datagrams without per-packet heap
/// allocations (`Vec<Vec<u8>>`).
#[derive(Clone, Debug, Default)]
pub struct UdpPacketArena {
    data: Vec<u8>,
    spans: Vec<(usize, usize)>,
}

impl UdpPacketArena {
    /// Creates an empty packet arena with zero initial allocation.
    pub const fn new() -> Self {
        Self {
            data: Vec::new(),
            spans: Vec::new(),
        }
    }

    /// Creates an empty packet arena with pre-reserved byte and packet capacities.
    pub fn with_capacity(byte_cap: usize, packet_cap: usize) -> Self {
        Self {
            data: Vec::with_capacity(byte_cap),
            spans: Vec::with_capacity(packet_cap),
        }
    }

    /// Clears all staged packets while retaining allocated backing capacity.
    pub fn clear(&mut self) {
        self.data.clear();
        self.spans.clear();
    }

    /// Clears staged packets and shrinks backing capacity if an outlier burst exceeded the limits.
    pub fn clear_bounded(&mut self, max_byte_cap: usize, max_packet_cap: usize) {
        self.data.clear();
        if self.data.capacity() > max_byte_cap {
            self.data.shrink_to(max_byte_cap);
        }
        self.spans.clear();
        if self.spans.capacity() > max_packet_cap {
            self.spans.shrink_to(max_packet_cap);
        }
    }

    /// Appends one UDP datagram payload into the arena.
    pub fn push(&mut self, payload: &[u8]) {
        let offset = self.data.len();
        self.data.extend_from_slice(payload);
        self.spans.push((offset, payload.len()));
    }

    /// Number of staged datagrams.
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    /// Returns `true` when no datagrams are staged.
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Total payload bytes across all staged datagrams.
    pub fn total_bytes(&self) -> usize {
        self.data.len()
    }

    /// Returns the `index`-th staged datagram payload slice.
    pub fn get(&self, index: usize) -> Option<&[u8]> {
        let &(offset, len) = self.spans.get(index)?;
        self.data.get(offset..offset.checked_add(len)?)
    }

    /// Iterates over all staged datagram payloads in insertion order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[u8]> + '_ {
        self.spans
            .iter()
            .map(|&(offset, len)| &self.data[offset..offset + len])
    }

    /// Invokes `f` with stack-allocated chunks of up to `N` payload slices, performing zero heap
    /// allocations.
    pub fn for_each_slice_chunk<const N: usize>(&self, mut f: impl FnMut(&[&[u8]])) {
        if N == 0 || self.spans.is_empty() {
            return;
        }
        let mut buf: [&[u8]; N] = [&[]; N];
        let mut pos = 0usize;
        while pos < self.spans.len() {
            let take = (self.spans.len() - pos).min(N);
            for (slot, &(offset, len)) in buf[..take].iter_mut().zip(&self.spans[pos..pos + take]) {
                *slot = &self.data[offset..offset + len];
            }
            f(&buf[..take]);
            pos += take;
        }
    }
}

/// Bounded recycling pool for owned `Vec<u8>` packet and audio PCM buffers.
#[derive(Clone, Debug)]
pub struct ByteBufPool {
    free: Vec<Vec<u8>>,
    max_pooled: usize,
    max_buf_cap: usize,
}

impl ByteBufPool {
    /// Creates an empty pool retaining up to `max_pooled` buffers each up to `max_buf_cap` bytes.
    pub const fn new(max_pooled: usize, max_buf_cap: usize) -> Self {
        Self {
            free: Vec::new(),
            max_pooled,
            max_buf_cap,
        }
    }

    /// Takes a cleared buffer from the pool, or creates an empty `Vec<u8>` if the pool is empty.
    pub fn take_empty(&mut self) -> Vec<u8> {
        match self.free.pop() {
            Some(mut buf) => {
                buf.clear();
                buf
            }
            None => Vec::new(),
        }
    }

    /// Takes a pooled buffer (or allocates one) and copies `src` into it.
    pub fn take_copy(&mut self, src: &[u8]) -> Vec<u8> {
        let mut buf = self.take_empty();
        buf.extend_from_slice(src);
        buf
    }

    /// Returns a buffer to the pool for reuse, dropping oversized or excess buffers.
    pub fn recycle(&mut self, mut buf: Vec<u8>) {
        buf.clear();
        if buf.capacity() > 0
            && buf.capacity() <= self.max_buf_cap
            && self.free.len() < self.max_pooled
        {
            self.free.push(buf);
        }
    }

    /// Number of buffers currently cached in the pool.
    pub fn pooled_count(&self) -> usize {
        self.free.len()
    }
}

/// Video bitstream codec supported by [`inspect_annex_b_bitstream`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnnexBCodec {
    /// ITU-T H.265 / HEVC Annex-B bitstream (VPS/SPS/PPS = 32..=34, IRAP = 19..=21).
    Hevc,
    /// ITU-T H.264 / AVC Annex-B bitstream (SPS/PPS = 7 | 8, IDR = 5).
    H264,
}

/// Result of scanning an Annex-B encoded video frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnnexBScan {
    /// `true` when the bitstream contains an IDR/IRAP keyframe NAL unit.
    pub keyframe: bool,
    /// `true` when extracted parameter sets changed compared to the cached bytes.
    pub params_changed: bool,
}

/// Finds the next Annex-B 3-byte (`00 00 01`) or 4-byte (`00 00 00 01`) start code in `data` at
/// or after `from`, returning `(start_offset, start_code_len)`.
pub fn find_annex_b_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let len = data.len();
    if from.saturating_add(3) > len {
        return None;
    }
    let tail = &data[from..];
    let (chunks, _) = tail.as_chunks::<8>();
    for (chunk_idx, &chunk) in chunks.iter().enumerate() {
        let w = u64::from_le_bytes(chunk);
        // Bit 7 of each byte lane is set iff that byte equals 0x00.
        let z = w.wrapping_sub(0x0101_0101_0101_0101) & !w & 0x8080_8080_8080_8080;
        // Candidate start iff an adjacent `00 00` pair begins in lanes 0..=6 or lane 7 is `00`
        // (which may pair with `data[base + 8] == 0x00`).
        let cand = z & ((z >> 8) | 0x8000_0000_0000_0000);
        if cand == 0 {
            continue;
        }
        let base = from + chunk_idx * 8;
        let first_k = (cand.trailing_zeros() / 8) as usize;
        let mut p = base + first_k;
        let end = (base + 8).min(len - 2);
        while p < end {
            if data[p] == 0 && data[p + 1] == 0 {
                if data[p + 2] == 1 {
                    return Some((p, 3));
                }
                if p + 4 <= len && data[p + 2] == 0 && data[p + 3] == 1 {
                    return Some((p, 4));
                }
            }
            p += 1;
        }
    }
    let mut i = from + chunks.len() * 8;
    while i + 3 <= len {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                return Some((i, 3));
            }
            if i + 4 <= len && data[i + 2] == 0 && data[i + 3] == 1 {
                return Some((i, 4));
            }
        }
        i += 1;
    }
    None
}

/// Extracts Annex-B parameter sets (VPS/SPS/PPS for HEVC; SPS/PPS for H.264) and detects IDR/IRAP
/// keyframes in a single forward pass with zero steady-state heap allocations on P-frames.
pub fn inspect_annex_b_bitstream(
    codec: AnnexBCodec,
    bitstream: &[u8],
    current_params: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
) -> AnnexBScan {
    scratch.clear();
    let mut keyframe = false;
    let mut cur = find_annex_b_start_code(bitstream, 0);
    while let Some((start, sc_len)) = cur {
        let body_start = start + sc_len;
        let next_sc = find_annex_b_start_code(bitstream, body_start);
        let next = next_sc.map_or(bitstream.len(), |(s, _)| s);
        if body_start < next {
            let first = bitstream[body_start];
            match codec {
                AnnexBCodec::Hevc => {
                    let nt = (first >> 1) & 0x3F;
                    if matches!(nt, 32..=34) {
                        scratch.extend_from_slice(&[0, 0, 0, 1]);
                        scratch.extend_from_slice(&bitstream[body_start..next]);
                    } else if matches!(nt, 19..=21) {
                        keyframe = true;
                    }
                }
                AnnexBCodec::H264 => {
                    let nt = first & 0x1F;
                    if matches!(nt, 7 | 8) {
                        scratch.extend_from_slice(&[0, 0, 0, 1]);
                        scratch.extend_from_slice(&bitstream[body_start..next]);
                    } else if nt == 5 {
                        keyframe = true;
                    }
                }
            }
        }
        cur = next_sc;
    }

    let params_changed = if !scratch.is_empty() && scratch.as_slice() != current_params.as_slice() {
        current_params.clear();
        current_params.extend_from_slice(scratch);
        true
    } else {
        false
    };
    AnnexBScan {
        keyframe,
        params_changed,
    }
}

/// Nearest-neighbor 32 bpp pixel rescaler using division-free Bresenham stepping, bit-exact to
/// `sx = (dx * sw) / dw`, `sy = (dy * sh) / dh` for every dimension and stride.
///
/// Reuses `dst` capacity with zero steady-state allocations. Truncated source rows or zero target
/// dimensions fail safely without panicking.
pub fn downsample_32bpp_into(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_stride: usize,
    dst_w: u32,
    dst_h: u32,
    dst: &mut Vec<u8>,
) {
    if dst_w == 0 || dst_h == 0 || dst_w > MAX_VR_FRAME_DIM || dst_h > MAX_VR_FRAME_DIM {
        return;
    }
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let Some(row_dst_bytes) = dw.checked_mul(4) else {
        return;
    };
    let Some(need) = row_dst_bytes.checked_mul(dh) else {
        return;
    };
    if dst.len() < need {
        dst.resize(need, 0);
    }

    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;
    let x_step = sw / dw;
    let x_rem = sw % dw;
    let y_step = sh / dh;
    let y_rem = sh % dh;

    // Exact maximum `sx = ((dw - 1) * sw) / dw` without intermediate overflow.
    let max_sx =
        ((u128::from((dw - 1) as u64) * u128::from(sw as u64)) / u128::from(dw as u64)) as usize;
    let max_src_row_bytes = max_sx.checked_add(1).and_then(|n| n.checked_mul(4));
    // Exact 32.32 fixed-point step `K = ceil((sw << 32) / dw)` satisfies
    // `((dx * K) >> 32) == (dx * sw) / dw` for all `0 <= dx < dw <= 65536` and `sw <= 65536`
    // because `(dw - 1)^2 < 2^32`.
    let fixed_k = if sw <= 65_536 && dw <= 65_536 {
        Some(((sw as u64) << 32).div_ceil(dw as u64))
    } else {
        None
    };

    let mut sy = 0usize;
    let mut y_err = 0usize;
    for dy in 0..dh {
        let drow = dy * row_dst_bytes;
        let dst_row = &mut dst[drow..drow + row_dst_bytes];
        let srow = sy.checked_mul(src_stride);
        if let (Some(srow), Some(row_need)) = (srow, max_src_row_bytes)
            && let Some(end) = srow.checked_add(row_need)
            && end <= src.len()
        {
            if sw == dw {
                dst_row.copy_from_slice(&src[srow..srow + row_dst_bytes]);
            } else if sw == dw * 2 {
                let src_px = src[srow..end].as_chunks::<4>().0;
                let dst_px = dst_row.as_chunks_mut::<4>().0;
                for (d, pair) in dst_px.iter_mut().zip(src_px.as_chunks::<2>().0) {
                    *d = pair[0];
                }
                if let (Some(last_d), Some(&last_s)) = (dst_px.last_mut(), src_px.last()) {
                    *last_d = last_s;
                }
            } else if let Some(k) = fixed_k {
                let src_px = src[srow..end].as_chunks::<4>().0;
                let dst_px = dst_row.as_chunks_mut::<4>().0;
                let k2 = k.wrapping_mul(2);
                let k3 = k.wrapping_mul(3);
                let k4 = k.wrapping_mul(4);
                let (dst_quads, dst_rem) = dst_px.as_chunks_mut::<4>();
                let mut acc = 0u64;
                for quad in dst_quads {
                    let i0 = (acc >> 32) as usize;
                    let i1 = (acc.wrapping_add(k) >> 32) as usize;
                    let i2 = (acc.wrapping_add(k2) >> 32) as usize;
                    let i3 = (acc.wrapping_add(k3) >> 32) as usize;
                    quad[0] = src_px[i0];
                    quad[1] = src_px[i1];
                    quad[2] = src_px[i2];
                    quad[3] = src_px[i3];
                    acc = acc.wrapping_add(k4);
                }
                for d in dst_rem {
                    *d = src_px[(acc >> 32) as usize];
                    acc = acc.wrapping_add(k);
                }
            } else {
                let src_px = src[srow..end].as_chunks::<4>().0;
                let dst_px = dst_row.as_chunks_mut::<4>().0;
                let mut sx = 0usize;
                let mut x_err = 0usize;
                for d in dst_px {
                    if let Some(&px) = src_px.get(sx) {
                        *d = px;
                    }
                    sx += x_step;
                    x_err += x_rem;
                    if x_err >= dw {
                        x_err -= dw;
                        sx += 1;
                    }
                }
            }
        } else if let Some(srow) = srow {
            // Truncated-source fallback: copy only pixels whose 4 bytes lie within `src`.
            let dst_px = dst_row.as_chunks_mut::<4>().0;
            let mut sx = 0usize;
            let mut x_err = 0usize;
            for d in dst_px {
                if let Some(si) = sx.checked_mul(4).and_then(|off| srow.checked_add(off))
                    && let Some(end) = si.checked_add(4)
                    && end <= src.len()
                {
                    d.copy_from_slice(&src[si..end]);
                }
                sx += x_step;
                x_err += x_rem;
                if x_err >= dw {
                    x_err -= dw;
                    sx += 1;
                }
            }
        }

        sy += y_step;
        y_err += y_rem;
        if y_err >= dh {
            y_err -= dh;
            sy += 1;
        }
    }
}

/// Parses `"key" "value"` pairs from a Valve ACF/VDF manifest without heap allocation.
pub fn parse_vdf_value_borrowed<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    for raw_line in text.lines() {
        let mut parts = raw_line.split('"');
        let Some(_lead) = parts.next() else { continue };
        let Some(k) = parts.next() else { continue };
        let Some(_sep) = parts.next() else { continue };
        let Some(v) = parts.next() else { continue };
        if k.eq_ignore_ascii_case(key) {
            return Some(v);
        }
    }
    None
}

/// Returns `true` when `haystack` contains `needle` under ASCII case-folding with zero allocations.
pub fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let nb = needle.as_bytes();
    haystack
        .as_bytes()
        .windows(nb.len())
        .any(|w| w.eq_ignore_ascii_case(nb))
}

/// Returns `true` when `s` starts with `prefix` under ASCII case-folding with zero allocations.
pub fn starts_with_ascii_ignore_case(s: &str, prefix: &str) -> bool {
    let pb = prefix.as_bytes();
    s.as_bytes()
        .get(..pb.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(pb))
}

/// Returns `true` when `s` ends with `suffix` under ASCII case-folding with zero allocations.
pub fn ends_with_ascii_ignore_case(s: &str, suffix: &str) -> bool {
    let sb = suffix.as_bytes();
    let len = s.len();
    len >= sb.len() && s.as_bytes()[len - sb.len()..].eq_ignore_ascii_case(sb)
}

// Appends `value` into `out` replacing any `\n` bytes with ASCII spaces (zero temporary `String`).
fn write_single_line(out: &mut String, value: &str) {
    let mut start = 0usize;
    for (idx, b) in value.bytes().enumerate() {
        if b == b'\n' {
            if idx > start {
                out.push_str(&value[start..idx]);
            }
            out.push(' ');
            start = idx + 1;
        }
    }
    if start < value.len() {
        out.push_str(&value[start..]);
    }
}

/// Streams a `cranvr_launch.env` payload into `out` with zero intermediate `String` allocations.
#[expect(clippy::too_many_arguments)]
pub fn write_vr_launch_env(
    out: &mut String,
    app_id: &str,
    name: &str,
    install_dir: &str,
    exe_rel: &str,
    eye_per_pass: bool,
    args: Option<&str>,
    dll_overrides: Option<&str>,
    render_scale: Option<u8>,
    openvr_key: Option<&str>,
) {
    out.clear();
    out.push_str("CRANVR_LAUNCH_APPID=");
    write_single_line(out, app_id);
    out.push_str("\nCRANVR_LAUNCH_NAME=");
    write_single_line(out, name);
    out.push_str("\nCRANVR_LAUNCH_INSTALLDIR=");
    write_single_line(out, install_dir);
    out.push_str("\nCRANVR_LAUNCH_EXE=");
    write_single_line(out, exe_rel);
    out.push_str("\nCRANVR_EYE_PER_PASS=");
    out.push(if eye_per_pass { '1' } else { '0' });
    out.push('\n');

    if let Some(trimmed) = args.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str("CRANVR_LAUNCH_ARGS=");
        write_single_line(out, trimmed);
        out.push('\n');
    }
    if let Some(trimmed) = dll_overrides.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str("CRANVR_DLL_OVERRIDES=");
        write_single_line(out, trimmed);
        out.push('\n');
    }
    if let Some(scale) = render_scale {
        let _ = writeln!(out, "CRANVR_RENDER_SCALE={scale}");
    }
    if let Some(key) = openvr_key {
        out.push_str("CRANVR_OPENVR=");
        out.push_str(key);
        out.push('\n');
    }
}

/// Validates and unit-normalizes a wire quaternion `[x, y, z, w]`, rejecting `NaN`, `±Inf`, and
/// degenerate near-zero norms fail-closed.
pub fn sanitize_wire_quat(q: [f32; 4]) -> Option<[f32; 4]> {
    if !q.iter().all(|c| c.is_finite()) {
        return None;
    }
    let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return None;
    }
    let inv = 1.0 / libm::sqrtf(norm_sq);
    if !inv.is_finite() {
        return None;
    }
    let out = [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
    out.iter().all(|c| c.is_finite()).then_some(out)
}

/// Validates wire 3D position + quaternion pose fields, rejecting non-finite coordinates,
/// out-of-range coordinates (`|coord| > max_abs_m`), and invalid quaternions.
pub fn validate_wire_pose(
    position: [f32; 3],
    orientation: [f32; 4],
    max_abs_m: f32,
) -> Option<([f32; 3], [f32; 4])> {
    if !max_abs_m.is_finite() || max_abs_m <= 0.0 {
        return None;
    }
    if !position
        .iter()
        .all(|c| c.is_finite() && libm::fabsf(*c) <= max_abs_m)
    {
        return None;
    }
    let unit_q = sanitize_wire_quat(orientation)?;
    Some((position, unit_q))
}

/// Validates spatial panel batch counts and dimensions against VR workspace limits.
pub fn validate_spatial_frame_dims(width: u32, height: u32, panel_count: usize) -> bool {
    width >= 2
        && height >= 2
        && width <= MAX_VR_FRAME_DIM
        && height <= MAX_VR_FRAME_DIM
        && panel_count <= MAX_SPATIAL_PANELS
}

/// Writes an RFC 8259 quoted JSON string into `out` using bulk unescaped slice pushes.
pub fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    write_json_escaped_inner(out, s);
    out.push('"');
}

/// Writes an optional JSON string (`"..."` or `null`) into `out`.
pub fn write_json_opt_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => write_json_str(out, v),
        None => out.push_str("null"),
    }
}

/// Writes a finite `f32` as a JSON floating-point number (matching `serde_json`'s `.0` suffix on
/// integer-valued floats and `null` on `NaN`/`±Inf`).
pub fn write_json_f32(out: &mut String, v: f32) {
    if !v.is_finite() {
        out.push_str("null");
        return;
    }
    let start = out.len();
    let _ = write!(out, "{v}");
    if !out.as_bytes()[start..]
        .iter()
        .any(|&b| b == b'.' || b == b'e' || b == b'E')
    {
        out.push_str(".0");
    }
}

/// Writes an optional `f32` as a JSON number or `null`.
pub fn write_json_opt_f32(out: &mut String, v: Option<f32>) {
    match v {
        Some(n) => write_json_f32(out, n),
        None => out.push_str("null"),
    }
}

/// Writes an optional `u32` as a JSON integer or `null`.
pub fn write_json_opt_u32(out: &mut String, v: Option<u32>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

/// Writes an optional `u64` as a JSON integer or `null`.
pub fn write_json_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

/// Formats a link-local IPv6 host address (`fe80::xxxx:xxxx:xxxx:xxxx`) into `out` without
/// allocating a temporary `String`.
pub fn write_ipv6_link_local(out: &mut String, ip: [u8; 16]) {
    let _ = write!(
        out,
        "{:02x}{:02x}::{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}",
        ip[0], ip[1], ip[8], ip[9], ip[10], ip[11], ip[12], ip[13], ip[14], ip[15]
    );
}

/// Appends one [`SpatialPanel`] JSON object (alphabetical keys matching `serde_json::json!`) into
/// `out` with zero intermediate allocations.
pub fn write_spatial_panel_json(out: &mut String, panel: &SpatialPanel) {
    let (source_kind, window_id, container_key) = match &panel.source {
        PanelSource::HostDesktop => ("host_desktop", None, None),
        PanelSource::LiftedWindow {
            window_id,
            container_key,
        } => ("lifted_window", Some(*window_id), container_key.as_deref()),
    };
    out.push_str("{\"container_key\":");
    write_json_opt_str(out, container_key);
    let _ = write!(
        out,
        ",\"focused\":{},\"host_id\":{},\"panel_id\":{},\"panel_key\":",
        panel.focused, panel.host_id.0, panel.id.0
    );
    write_json_str(out, &panel.panel_key);
    out.push_str(",\"physical_size_m\":[");
    write_json_f32(out, panel.physical_size_m[0]);
    out.push(',');
    write_json_f32(out, panel.physical_size_m[1]);
    out.push_str("],\"pose\":{\"curvature_rad\":");
    write_json_f32(out, panel.pose.curvature_rad);
    out.push_str(",\"orientation\":[");
    write_json_f32(out, panel.pose.orientation.x);
    out.push(',');
    write_json_f32(out, panel.pose.orientation.y);
    out.push(',');
    write_json_f32(out, panel.pose.orientation.z);
    out.push(',');
    write_json_f32(out, panel.pose.orientation.w);
    out.push_str("],\"position\":[");
    write_json_f32(out, panel.pose.position.x);
    out.push(',');
    write_json_f32(out, panel.pose.position.y);
    out.push(',');
    write_json_f32(out, panel.pose.position.z);
    out.push_str("],\"scale\":");
    write_json_f32(out, panel.pose.scale);
    let _ = write!(
        out,
        "}},\"revision\":{},\"size_px\":[{},{}],\"source\":",
        panel.revision, panel.size_px[0], panel.size_px[1]
    );
    write_json_str(out, source_kind);
    out.push_str(",\"title\":");
    write_json_str(out, &panel.title);
    let _ = write!(out, ",\"visible\":{},\"window_id\":", panel.visible);
    write_json_opt_u32(out, window_id);
    out.push('}');
}

/// Streams the complete `/vr/workspace` snapshot JSON (with trailing newline) directly into `out`.
pub fn write_spatial_workspace_json(
    out: &mut String,
    workspace: &VrSpatialWorkspace,
    arbiter: &DualControllerArbiter,
) {
    out.clear();
    let lifted_count = workspace
        .panels()
        .iter()
        .filter(|p| matches!(p.source, PanelSource::LiftedWindow { .. }))
        .count();

    out.push_str("{\"active_pointer_hand\":");
    write_json_str(out, arbiter.active_hand().as_str());
    out.push_str(",\"eye_height_m\":");
    write_json_f32(out, workspace.eye_height_m());
    out.push_str(",\"eye_profile\":");
    write_json_str(out, workspace.eye_profile().kind_str());
    out.push_str(",\"grabbed_panel_id\":");
    write_json_opt_u64(out, arbiter.grabbed_panel().map(|id| id.0));
    out.push_str(",\"hosts\":[");
    for (idx, h) in workspace.hosts().iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"connected\":{},\"desktop_size_px\":[{},{}],\"host_id\":{},\"host_key\":",
            h.connected, h.desktop_size_px[0], h.desktop_size_px[1], h.id.0
        );
        write_json_str(out, &h.host_key);
        out.push_str(",\"label\":");
        write_json_str(out, &h.label);
        out.push_str(",\"transport\":");
        write_json_str(out, h.transport.as_str());
        out.push('}');
    }
    let _ = write!(
        out,
        "],\"lifted_window_count\":{lifted_count},\"ok\":true,\"panels\":["
    );
    for (idx, p) in workspace.panels().iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        write_spatial_panel_json(out, p);
    }
    let _ = writeln!(out, "],\"revision\":{}}}", workspace.revision());
}

/// Streams the `200 OK` JSON response for `POST /vr/workspace/lift` (with trailing newline).
pub fn write_spatial_lift_ok_json(out: &mut String, panel: Option<&SpatialPanel>, revision: u64) {
    out.clear();
    out.push_str("{\"ok\":true,\"panel\":");
    match panel {
        Some(p) => write_spatial_panel_json(out, p),
        None => out.push_str("null"),
    }
    let _ = writeln!(out, ",\"revision\":{revision}}}");
}

/// Streams the `200 OK` JSON response for `POST /vr/workspace/dock` (with trailing newline).
pub fn write_spatial_dock_ok_json(out: &mut String, docked_panel_id: u64, revision: u64) {
    out.clear();
    let _ = writeln!(
        out,
        "{{\"docked_panel_id\":{docked_panel_id},\"ok\":true,\"revision\":{revision}}}"
    );
}

/// Streams the `GET /vr/captures` JSON listing directly into `out` with zero intermediate
/// `serde_json::Value` trees or per-entry URL `String` allocations.
pub fn write_capture_list_json(out: &mut String, store: &CaptureStore, storage_root: Option<&str>) {
    out.clear();
    let entries = store.entries();
    out.push_str("{\"captures\":[");
    for (idx, e) in entries.iter().enumerate() {
        if idx != 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"bytes\":{},\"content_type\":", e.size_bytes);
        write_json_str(out, e.content_type);
        let _ = write!(out, ",\"created_ns\":{},\"kind\":", e.created_ns);
        write_json_str(out, e.kind);
        out.push_str(",\"name\":");
        write_json_str(out, &e.name);
        out.push_str(",\"path\":");
        write_json_opt_str(out, e.persisted_path.as_deref());
        out.push_str(",\"persist_error\":");
        write_json_opt_str(out, e.persist_error.as_deref());
        let _ = write!(out, ",\"persisted\":{},\"url\":", e.is_persisted());
        write_capture_url_json(out, &e.name);
        out.push_str(",\"work_state\":");
        write_json_str(out, e.work_state().as_str());
        out.push('}');
    }
    let _ = write!(
        out,
        "],\"count\":{},\"limit_bytes\":{},\"ram_only_count\":{},\"storage_root\":",
        entries.len(),
        MAX_CAPTURE_STORE_BYTES,
        store.ram_only_count()
    );
    write_json_opt_str(out, storage_root);
    let _ = write!(
        out,
        ",\"total_bytes\":{},\"work_state\":",
        store.ram_bytes()
    );
    write_json_str(out, store.work_state().as_str());
    out.push('}');
}

/// Streams the HTTP completion JSON body (with trailing newline) for a single capture save.
pub fn write_capture_answer_json(out: &mut String, saved: &SavedCaptureNote, verb: &str) {
    out.clear();
    let _ = write!(out, "{{\"bytes\":{},\"name\":", saved.bytes);
    write_json_str(out, &saved.name);
    out.push_str(",\"note\":");
    write_saved_note_json(out, saved, verb);
    out.push_str(",\"ok\":true,\"path\":");
    write_json_opt_str(out, saved.persisted_path.as_deref());
    out.push_str(",\"persist_error\":");
    write_json_opt_str(out, saved.persist_error.as_deref());
    let _ = write!(
        out,
        ",\"persisted\":{},\"url\":",
        saved.persisted_path.is_some()
    );
    write_capture_url_json(out, &saved.name);
    out.push_str("}\n");
}

/// Streams the HTTP completion JSON body (with trailing newline) for `POST /vr/captures/retry`.
pub fn write_capture_retry_all_json(
    out: &mut String,
    persisted: usize,
    failed: usize,
    storage_root: Option<&str>,
) {
    out.clear();
    let _ = write!(
        out,
        "{{\"failed\":{failed},\"ok\":{},\"persisted\":{persisted},\"storage_root\":",
        failed == 0
    );
    write_json_opt_str(out, storage_root);
    out.push_str("}\n");
}

fn write_capture_url_json(out: &mut String, name: &str) {
    out.push_str("\"/vr/captures/");
    write_json_escaped_inner(out, name);
    out.push('"');
}

fn write_saved_note_json(out: &mut String, saved: &SavedCaptureNote, verb: &str) {
    out.push('"');
    if let Some(ref path) = saved.persisted_path {
        write_json_escaped_inner(out, verb);
        out.push_str(": ");
        write_json_escaped_inner(out, path);
    } else if let Some(ref err) = saved.persist_error {
        out.push_str("RAM only (");
        write_json_escaped_inner(out, err);
        out.push_str("): ");
        write_json_escaped_inner(out, &saved.name);
    } else {
        out.push_str("RAM only: ");
        write_json_escaped_inner(out, &saved.name);
    }
    out.push('"');
}

fn write_json_escaped_inner(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            0x08 => Some("\\b"),
            0x0C => Some("\\f"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x00..=0x1F => None,
            _ => continue,
        };
        if i > start {
            out.push_str(&s[start..i]);
        }
        if let Some(lit) = esc {
            out.push_str(lit);
        } else {
            let _ = write!(out, "\\u{b:04x}");
        }
        start = i + 1;
    }
    if start < s.len() {
        out.push_str(&s[start..]);
    }
}

/// Live 1 Hz headset menu telemetry fields serialized by [`write_menu_status_json`].
#[derive(Clone, Copy, Debug)]
pub struct MenuStatusFields<'a> {
    /// Active headset refresh rate in Hz.
    pub refresh: f32,
    /// Measured outgoing video stream FPS.
    pub fps: f32,
    /// Active VR game input FPS (`0.0` when no game is running).
    pub game_fps: f32,
    /// Mean pose-to-display latency in milliseconds while a game is running.
    pub latency_ms: Option<f32>,
    /// Measured outgoing video bitrate in Mbps.
    pub mbps: f32,
    /// Configured target bitrate in Mbps, if negotiated.
    pub mbps_set: Option<f32>,
    /// Active VR game display name, if running.
    pub game: Option<&'a str>,
}

/// Streams the 1 Hz `HostMsg::MenuStatus` JSON payload directly into `out` with zero intermediate
/// `serde_json::Value` allocations.
pub fn write_menu_status_json(out: &mut String, status: &MenuStatusFields<'_>) {
    out.clear();
    out.push_str("{\"fps\":");
    write_json_f32(out, status.fps);
    out.push_str(",\"game\":");
    write_json_opt_str(out, status.game);
    out.push_str(",\"game_fps\":");
    write_json_f32(out, status.game_fps);
    out.push_str(",\"latency_ms\":");
    write_json_opt_f32(out, status.latency_ms);
    out.push_str(",\"mbps\":");
    write_json_f32(out, status.mbps);
    out.push_str(",\"mbps_set\":");
    write_json_opt_f32(out, status.mbps_set);
    out.push_str(",\"refresh\":");
    write_json_f32(out, status.refresh);
    out.push('}');
}
