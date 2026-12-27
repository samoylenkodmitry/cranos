#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]`, zero-DOM JSON parsers/streamers and 60/120 Hz zero-allocation helpers
//! for `vr_host.rs`, `compose_rt.rs`, `live_window.rs`, `shell_ui.rs`, and `files_ui.rs`.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::openai_sse::{push_json_escape_strict, push_u64_dec};

/// Maximum JSON nesting depth accepted by [`parse_vr_menu_request_json`].
pub const MAX_VR_MENU_JSON_DEPTH: usize = 64;

/// Returned when a VR menu request payload violates RFC 8259 JSON syntax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrMenuJsonSyntaxErr;

/// Parsed `cranvr_common::menu::Request` borrowing directly from unescaped JSON slices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedVrMenuRequest<'a> {
    /// Sets setting `id` (optionally scoped to `subject`) to `value`.
    Set {
        /// Setting identifier.
        id: Cow<'a, str>,
        /// Optional game or entity subject.
        subject: Option<Cow<'a, str>>,
        /// Target setting value string.
        value: Cow<'a, str>,
    },
    /// Invokes action `id` (optionally scoped to `subject`).
    Run {
        /// Action identifier.
        id: Cow<'a, str>,
        /// Optional game or entity subject.
        subject: Option<Cow<'a, str>>,
    },
}

#[derive(Clone, Copy)]
struct RawStr<'a> {
    inner: &'a str,
    escaped: bool,
}

impl<'a> RawStr<'a> {
    #[inline]
    fn eq_decoded(self, target: &str) -> bool {
        if !self.escaped {
            return self.inner == target;
        }
        decoded_eq(self.inner, target)
    }

    #[inline]
    fn to_cow(self) -> Cow<'a, str> {
        if !self.escaped {
            Cow::Borrowed(self.inner)
        } else {
            let mut out = String::with_capacity(self.inner.len());
            decode_escaped_into(self.inner, &mut out);
            Cow::Owned(out)
        }
    }
}

#[inline]
fn hex_nibble(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some(u16::from(b - b'0')),
        b'a'..=b'f' => Some(u16::from(b - b'a' + 10)),
        b'A'..=b'F' => Some(u16::from(b - b'A' + 10)),
        _ => None,
    }
}

#[inline]
fn parse_hex4(bytes: &[u8], pos: &mut usize) -> Option<u16> {
    if *pos + 4 > bytes.len() {
        return None;
    }
    let h0 = hex_nibble(bytes[*pos])?;
    let h1 = hex_nibble(bytes[*pos + 1])?;
    let h2 = hex_nibble(bytes[*pos + 2])?;
    let h3 = hex_nibble(bytes[*pos + 3])?;
    *pos += 4;
    Some((h0 << 12) | (h1 << 8) | (h2 << 4) | h3)
}

#[inline]
fn decode_escape(bytes: &[u8], pos: &mut usize) -> char {
    let esc = bytes[*pos];
    *pos += 1;
    match esc {
        b'"' => '"',
        b'\\' => '\\',
        b'/' => '/',
        b'b' => '\x08',
        b'f' => '\x0C',
        b'n' => '\n',
        b'r' => '\r',
        b't' => '\t',
        b'u' => {
            let u1 = parse_hex4(bytes, pos).unwrap_or(0);
            if (0xD800..=0xDBFF).contains(&u1) {
                *pos += 2;
                let u2 = parse_hex4(bytes, pos).unwrap_or(0);
                let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                char::from_u32(cp).unwrap_or('\u{FFFD}')
            } else {
                char::from_u32(u1 as u32).unwrap_or('\u{FFFD}')
            }
        }
        _ => esc as char,
    }
}

fn decode_escaped_into(inner: &str, out: &mut String) {
    let bytes = inner.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let start = pos;
        while pos < bytes.len() && bytes[pos] != b'\\' {
            pos += 1;
        }
        if pos > start {
            out.push_str(&inner[start..pos]);
        }
        if pos < bytes.len() {
            pos += 1;
            out.push(decode_escape(bytes, &mut pos));
        }
    }
}

fn decoded_eq(inner: &str, target: &str) -> bool {
    let bytes = inner.as_bytes();
    let mut pos = 0usize;
    let mut target_chars = target.chars();
    while pos < bytes.len() {
        let ch = if bytes[pos] == b'\\' {
            pos += 1;
            decode_escape(bytes, &mut pos)
        } else {
            let Some(c) = inner[pos..].chars().next() else {
                return false;
            };
            pos += c.len_utf8();
            c
        };
        if target_chars.next() != Some(ch) {
            return false;
        }
    }
    target_chars.next().is_none()
}

struct Cursor<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    #[inline]
    const fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn consume_lit(&mut self, lit: &[u8]) -> Result<(), VrMenuJsonSyntaxErr> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(VrMenuJsonSyntaxErr)
        }
    }

    fn scan_string(&mut self) -> Result<RawStr<'a>, VrMenuJsonSyntaxErr> {
        if self.peek() != Some(b'"') {
            return Err(VrMenuJsonSyntaxErr);
        }
        let inner_start = self.pos + 1;
        let tail = &self.bytes[inner_start..];
        let mut scan = 0usize;
        while scan < tail.len() {
            let b = tail[scan];
            if b == b'"' {
                self.pos = inner_start + scan + 1;
                return Ok(RawStr {
                    inner: &self.input[inner_start..inner_start + scan],
                    escaped: false,
                });
            }
            if b == b'\\' {
                break;
            }
            if b < 0x20 {
                return Err(VrMenuJsonSyntaxErr);
            }
            scan += 1;
        }
        if scan >= tail.len() {
            return Err(VrMenuJsonSyntaxErr);
        }
        self.pos = inner_start + scan;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let end = self.pos;
                self.pos += 1;
                return Ok(RawStr {
                    inner: &self.input[inner_start..end],
                    escaped: true,
                });
            }
            if b < 0x20 {
                return Err(VrMenuJsonSyntaxErr);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or(VrMenuJsonSyntaxErr)?;
                self.pos += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        let u1 =
                            parse_hex4(self.bytes, &mut self.pos).ok_or(VrMenuJsonSyntaxErr)?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(VrMenuJsonSyntaxErr);
                            }
                            self.pos += 2;
                            let u2 =
                                parse_hex4(self.bytes, &mut self.pos).ok_or(VrMenuJsonSyntaxErr)?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err(VrMenuJsonSyntaxErr);
                            }
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return Err(VrMenuJsonSyntaxErr);
                        }
                    }
                    _ => return Err(VrMenuJsonSyntaxErr),
                }
                continue;
            }
            self.pos += 1;
        }
        Err(VrMenuJsonSyntaxErr)
    }

    fn scan_number(&mut self) -> Result<(), VrMenuJsonSyntaxErr> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    return Err(VrMenuJsonSyntaxErr);
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(VrMenuJsonSyntaxErr),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(VrMenuJsonSyntaxErr);
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(VrMenuJsonSyntaxErr);
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        Ok(())
    }

    fn skip_value(&mut self, depth: usize) -> Result<Option<RawStr<'a>>, VrMenuJsonSyntaxErr> {
        self.skip_ws();
        let b = self.peek().ok_or(VrMenuJsonSyntaxErr)?;
        match b {
            b'"' => Ok(Some(self.scan_string()?)),
            b't' => {
                self.consume_lit(b"true")?;
                Ok(None)
            }
            b'f' => {
                self.consume_lit(b"false")?;
                Ok(None)
            }
            b'n' => {
                self.consume_lit(b"null")?;
                Ok(None)
            }
            b'-' | b'0'..=b'9' => {
                self.scan_number()?;
                Ok(None)
            }
            b'[' => {
                if depth >= MAX_VR_MENU_JSON_DEPTH {
                    return Err(VrMenuJsonSyntaxErr);
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(None);
                }
                loop {
                    let _ = self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(None);
                        }
                        _ => return Err(VrMenuJsonSyntaxErr),
                    }
                }
            }
            b'{' => {
                if depth >= MAX_VR_MENU_JSON_DEPTH {
                    return Err(VrMenuJsonSyntaxErr);
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(None);
                }
                loop {
                    self.skip_ws();
                    let _ = self.scan_string()?;
                    self.skip_ws();
                    if self.peek() != Some(b':') {
                        return Err(VrMenuJsonSyntaxErr);
                    }
                    self.pos += 1;
                    let _ = self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(None);
                        }
                        _ => return Err(VrMenuJsonSyntaxErr),
                    }
                }
            }
            _ => Err(VrMenuJsonSyntaxErr),
        }
    }

    #[inline]
    fn finish(&mut self) -> Result<(), VrMenuJsonSyntaxErr> {
        self.skip_ws();
        if self.pos == self.bytes.len() {
            Ok(())
        } else {
            Err(VrMenuJsonSyntaxErr)
        }
    }
}

/// Strictly parses a `cranvr_common::menu::Request` JSON payload with zero heap allocations on
/// unescaped inputs, matching `serde_json::from_str::<Value>` + `Request::from_json` semantics.
///
/// Returns `Err(VrMenuJsonSyntaxErr)` on invalid RFC 8259 JSON syntax, `Ok(None)` on valid JSON
/// that is not a recognized `set`/`run` menu request, and `Ok(Some(_))` on valid requests.
pub fn parse_vr_menu_request_json<'a>(
    raw: &'a str,
) -> Result<Option<ParsedVrMenuRequest<'a>>, VrMenuJsonSyntaxErr> {
    let mut cursor = Cursor::new(raw);
    cursor.skip_ws();
    if cursor.peek() != Some(b'{') {
        let _ = cursor.skip_value(0)?;
        cursor.finish()?;
        return Ok(None);
    }
    cursor.pos += 1;
    cursor.skip_ws();

    let mut action: Option<RawStr<'a>> = None;
    let mut id: Option<RawStr<'a>> = None;
    let mut subject: Option<RawStr<'a>> = None;
    let mut value: Option<RawStr<'a>> = None;

    if cursor.peek() == Some(b'}') {
        cursor.pos += 1;
        cursor.finish()?;
        return Ok(None);
    }
    loop {
        cursor.skip_ws();
        let key = cursor.scan_string()?;
        cursor.skip_ws();
        if cursor.peek() != Some(b':') {
            return Err(VrMenuJsonSyntaxErr);
        }
        cursor.pos += 1;
        let str_val = cursor.skip_value(1)?;
        let slot = if !key.escaped {
            match key.inner {
                "action" => 1,
                "id" => 2,
                "subject" => 3,
                "value" => 4,
                _ => 0,
            }
        } else if key.eq_decoded("action") {
            1
        } else if key.eq_decoded("id") {
            2
        } else if key.eq_decoded("subject") {
            3
        } else if key.eq_decoded("value") {
            4
        } else {
            0
        };
        match slot {
            1 => action = str_val,
            2 => id = str_val,
            3 => subject = str_val,
            4 => value = str_val,
            _ => {}
        }
        cursor.skip_ws();
        match cursor.peek() {
            Some(b',') => cursor.pos += 1,
            Some(b'}') => {
                cursor.pos += 1;
                break;
            }
            _ => return Err(VrMenuJsonSyntaxErr),
        }
    }
    cursor.finish()?;

    let (Some(act), Some(id_raw)) = (action, id) else {
        return Ok(None);
    };
    if act.eq_decoded("set") {
        let Some(val_raw) = value else {
            return Ok(None);
        };
        Ok(Some(ParsedVrMenuRequest::Set {
            id: id_raw.to_cow(),
            subject: subject.map(RawStr::to_cow),
            value: val_raw.to_cow(),
        }))
    } else if act.eq_decoded("run") {
        Ok(Some(ParsedVrMenuRequest::Run {
            id: id_raw.to_cow(),
            subject: subject.map(RawStr::to_cow),
        }))
    } else {
        Ok(None)
    }
}

#[inline]
fn push_quoted_str(out: &mut String, s: &str) {
    out.push('"');
    push_json_escape_strict(out, s);
    out.push('"');
}

/// Appends a `cranvr_common::menu::Request` JSON object directly into `out` without clearing
/// existing contents or building a `serde_json::Value` DOM.
#[inline]
pub fn append_vr_menu_request_json_into(
    out: &mut String,
    action: &str,
    id: &str,
    subject: Option<&str>,
    value: Option<&str>,
) {
    out.push_str("{\"action\":");
    push_quoted_str(out, action);
    out.push_str(",\"id\":");
    push_quoted_str(out, id);
    if let Some(sub) = subject {
        out.push_str(",\"subject\":");
        push_quoted_str(out, sub);
    }
    if let Some(val) = value {
        out.push_str(",\"value\":");
        push_quoted_str(out, val);
    }
    out.push('}');
}

/// Clears `out` and writes a `cranvr_common::menu::Request` JSON object.
#[inline]
pub fn write_vr_menu_request_json_into(
    out: &mut String,
    action: &str,
    id: &str,
    subject: Option<&str>,
    value: Option<&str>,
) {
    out.clear();
    append_vr_menu_request_json_into(out, action, id, subject, value);
}

#[inline]
fn push_json_f64(out: &mut String, v: f64) {
    if !v.is_finite() {
        out.push_str("null");
        return;
    }
    let abs = if v < 0.0 { -v } else { v };
    if abs == 0.0 {
        if v.is_sign_negative() {
            out.push_str("-0.0");
        } else {
            out.push_str("0.0");
        }
        return;
    }
    if (1e-4..1e12).contains(&abs) {
        // Fast zero-fmt path for normal benchmark millisecond / fps / kilobyte measurements:
        // round to 6 fractional digits, trim trailing zeroes while preserving `.0`.
        let scaled = libm::round(abs * 1_000_000.0) as u64;
        let whole = scaled / 1_000_000;
        let mut frac = (scaled % 1_000_000) as u32;
        if v.is_sign_negative() {
            out.push('-');
        }
        push_u64_dec(out, whole);
        out.push('.');
        if frac == 0 {
            out.push('0');
        } else {
            let mut buf = [b'0'; 6];
            for idx in (0..6).rev() {
                buf[idx] = b'0' + (frac % 10) as u8;
                frac /= 10;
            }
            let mut end = 6usize;
            while end > 1 && buf[end - 1] == b'0' {
                end -= 1;
            }
            if let Ok(s) = core::str::from_utf8(&buf[..end]) {
                out.push_str(s);
            }
        }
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

/// Borrowed view of one `cranvr_host_core::recommend::ProfileScore` entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VrBenchProfileScoreView<'a> {
    /// Profile identifier.
    pub id: &'a str,
    /// Codec label (e.g., `"hevc"`).
    pub codec: &'a str,
    /// Foveation level label.
    pub foveation: &'a str,
    /// Per-eye render width in pixels.
    pub eye_width: u32,
    /// Per-eye render height in pixels.
    pub eye_height: u32,
    /// Encoded bitstream width in pixels.
    pub encoded_width: u32,
    /// Encoded bitstream height in pixels.
    pub encoded_height: u32,
    /// Whether 10-bit HEVC color was enabled.
    pub ten_bit: bool,
    /// Encoder slice count.
    pub slices: u8,
    /// Render time in milliseconds.
    pub render_ms: f64,
    /// Total GPU frame time in milliseconds.
    pub gpu_ms: f64,
    /// Median encode latency in milliseconds.
    pub encode_ms: f64,
    /// 95th-percentile encode latency in milliseconds.
    pub encode_p95_ms: f64,
    /// Sustainable maximum frame rate in FPS.
    pub max_fps: f64,
    /// Average encoded frame size in kilobytes.
    pub avg_kb: f64,
}

/// Appends a `cranvr_host_core::recommend::BenchmarkReport` JSON object directly into `out`
/// without clearing existing contents or allocating a `serde_json` serializer tree.
pub fn append_vr_benchmark_report_json_into<'a>(
    out: &mut String,
    gpu: &str,
    profiles: impl Iterator<Item = VrBenchProfileScoreView<'a>>,
) {
    out.push_str("{\"gpu\":");
    push_quoted_str(out, gpu);
    out.push_str(",\"profiles\":[");
    for (idx, p) in profiles.enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_quoted_str(out, p.id);
        out.push_str(",\"codec\":");
        push_quoted_str(out, p.codec);
        out.push_str(",\"foveation\":");
        push_quoted_str(out, p.foveation);
        out.push_str(",\"eye_width\":");
        push_u64_dec(out, u64::from(p.eye_width));
        out.push_str(",\"eye_height\":");
        push_u64_dec(out, u64::from(p.eye_height));
        out.push_str(",\"encoded_width\":");
        push_u64_dec(out, u64::from(p.encoded_width));
        out.push_str(",\"encoded_height\":");
        push_u64_dec(out, u64::from(p.encoded_height));
        out.push_str(",\"ten_bit\":");
        out.push_str(if p.ten_bit { "true" } else { "false" });
        out.push_str(",\"slices\":");
        push_u64_dec(out, u64::from(p.slices));
        out.push_str(",\"render_ms\":");
        push_json_f64(out, p.render_ms);
        out.push_str(",\"gpu_ms\":");
        push_json_f64(out, p.gpu_ms);
        out.push_str(",\"encode_ms\":");
        push_json_f64(out, p.encode_ms);
        out.push_str(",\"encode_p95_ms\":");
        push_json_f64(out, p.encode_p95_ms);
        out.push_str(",\"max_fps\":");
        push_json_f64(out, p.max_fps);
        out.push_str(",\"avg_kb\":");
        push_json_f64(out, p.avg_kb);
        out.push('}');
    }
    out.push_str("]}");
}

/// Clears `out` and writes a `cranvr_host_core::recommend::BenchmarkReport` JSON object.
#[inline]
pub fn write_vr_benchmark_report_json_into<'a>(
    out: &mut String,
    gpu: &str,
    profiles: impl Iterator<Item = VrBenchProfileScoreView<'a>>,
) {
    out.clear();
    append_vr_benchmark_report_json_into(out, gpu, profiles);
}

/// Formats `"cell:<key>"` directly into a 96-byte stack buffer with zero heap allocation,
/// returning `None` only when `key.len() > 91`.
#[inline]
pub fn format_compose_cell_key_stack<'a>(key: &str, buf: &'a mut [u8; 96]) -> Option<&'a str> {
    const PREFIX: &[u8] = b"cell:";
    let total = PREFIX.len().checked_add(key.len())?;
    if total > buf.len() {
        return None;
    }
    buf[..PREFIX.len()].copy_from_slice(PREFIX);
    buf[PREFIX.len()..total].copy_from_slice(key.as_bytes());
    core::str::from_utf8(&buf[..total]).ok()
}

/// Replaces the contents of `dst` with `src` while reusing `dst`'s existing heap allocation when
/// capacity already fits.
#[inline]
pub fn assign_vec_u8_reusing_capacity(dst: &mut Vec<u8>, src: &[u8]) {
    dst.clear();
    dst.extend_from_slice(src);
}
