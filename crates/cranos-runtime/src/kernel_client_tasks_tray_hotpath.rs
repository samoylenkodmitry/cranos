#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]` zero-allocation hot-path helpers for bare-metal kernel client
//! networking (`net/client`), task telemetry formatting (`tasks`), Xapian ranked search (`xapian`),
//! VR spatial workspace JSON (`vr_spatial_workspace`), program preparation candidate selection
//! (`prepare`), launcher command labels (`launcher`), Cranpose service errors
//! (`cranpose_services_host`), USB serial detach/error handling (`usb_serial`), document queue &
//! secret paths (`documents`), system tray JSON/path/sync (`system_tray`), clipboard status
//! iteration (`clipboard`), and NVMe bulk queue planning (`nvme/bulk`).

use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt::{self, Write as _};

use crate::clipboard::{ClipboardHistory, ClipboardPolicy, ContainerClipboardGate};
use crate::desktop_services_hotpath::write_clipboard_status_json_into;
use crate::openai_sse::{push_json_escape_loose, push_json_escape_strict, push_u64_dec};
use crate::program_note::ProgramNote;
use crate::surface::Binding;

/// Maximum buffered out-of-order TCP segments per client connection.
pub const TCP_OOO_MAX_SEGS: usize = 32;

/// Maximum forward sequence window accepted for out-of-order TCP segments.
pub const TCP_OOO_MAX_WINDOW: usize = 131_072;

/// Maximum depth supported for a `"path:a.b.c"` tray submenu action identifier.
pub const MAX_TRAY_PATH_SEGMENTS: usize = 16;

const MAX_JSON_DEPTH: usize = 32;
const COMPACT_RX_THRESHOLD: usize = 16_384;
const XAPIAN_SPARSE_LIMIT: usize = 256;
const STACK_CLIPBOARD_CONTAINERS: usize = 16;

static DUMMY_CLIPBOARD_GATE: ContainerClipboardGate =
    ContainerClipboardGate::new(ClipboardPolicy::Manual);

struct JsonEscapeLooseWriter<'a>(&'a mut String);

impl fmt::Write for JsonEscapeLooseWriter<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        push_json_escape_loose(self.0, s);
        Ok(())
    }
}

struct JsonEscapeStrictWriter<'a>(&'a mut String);

impl fmt::Write for JsonEscapeStrictWriter<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        push_json_escape_strict(self.0, s);
        Ok(())
    }
}

/// Formats `{"ok":false,"error":"<escaped Display>"}\n` using loose JSON escaping directly into
/// `out` without allocating an intermediate formatted string.
#[inline]
pub fn write_json_error_display_loose_into(out: &mut String, err: &dyn fmt::Display) {
    out.clear();
    out.push_str("{\"ok\":false,\"error\":\"");
    let _ = write!(JsonEscapeLooseWriter(out), "{err}");
    out.push_str("\"}\n");
}

/// Formats `{"ok":false,"error":"<escaped Display>"}\n` using strict RFC 8259 JSON escaping
/// directly into `out` without allocating an intermediate formatted string.
#[inline]
pub fn write_json_error_display_strict_into(out: &mut String, err: &dyn fmt::Display) {
    out.clear();
    out.push_str("{\"ok\":false,\"error\":\"");
    let _ = write!(JsonEscapeStrictWriter(out), "{err}");
    out.push_str("\"}\n");
}

/// Formats `{"ok":false,"error":"<escaped Debug>"}\n` using strict RFC 8259 JSON escaping
/// directly into `out` without allocating an intermediate formatted string.
#[inline]
pub fn write_json_error_debug_strict_into(out: &mut String, err: &dyn fmt::Debug) {
    out.clear();
    out.push_str("{\"ok\":false,\"error\":\"");
    let _ = write!(JsonEscapeStrictWriter(out), "{err:?}");
    out.push_str("\"}\n");
}

/// Writes `prefix` followed by `err`'s [`fmt::Display`] output directly into `out`.
#[inline]
pub fn write_prefixed_display_into(out: &mut String, prefix: &str, err: &dyn fmt::Display) {
    out.clear();
    out.push_str(prefix);
    let _ = write!(out, "{err}");
}

/// Writes `prefix` followed by `suffix` directly into `out`.
#[inline]
pub fn write_prefixed_str_into(out: &mut String, prefix: &str, suffix: &str) {
    out.clear();
    out.push_str(prefix);
    out.push_str(suffix);
}

/// Formats the fallback VR spatial panel title `"Window <window_id>"` directly into `out`.
#[inline]
pub fn write_window_fallback_title_into(out: &mut String, window_id: u32) {
    out.clear();
    out.push_str("Window ");
    push_u64_dec(out, u64::from(window_id));
}

/// Borrowed or scratch-backed JSON string slice parsed without per-field heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonStrSlice<'a> {
    /// Zero-copy slice borrowed directly from the JSON input when no escapes were present.
    Borrowed(&'a str),
    /// Byte range within the caller-supplied unescape scratch buffer.
    Escaped {
        /// Inclusive start offset in `scratch`.
        start: usize,
        /// Exclusive end offset in `scratch`.
        end: usize,
    },
}

impl<'a> JsonStrSlice<'a> {
    /// Empty borrowed string slice.
    pub const EMPTY: Self = Self::Borrowed("");

    /// Resolves this string against the caller's `scratch` buffer.
    #[inline]
    pub fn resolve<'s>(&self, scratch: &'s str) -> &'s str
    where
        'a: 's,
    {
        match *self {
            Self::Borrowed(s) => s,
            Self::Escaped { start, end } => scratch.get(start..end).unwrap_or(""),
        }
    }
}

/// Parsed fields of a `POST /desktop/tray/invoke` JSON body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrayInvokeRequest<'a> {
    /// Positive or zero unsigned integer `tray_id`, if supplied as a JSON unsigned integer.
    pub tray_id: Option<u64>,
    /// Whether `primary` was explicitly set to JSON `true`.
    pub primary: bool,
    /// Value of `action_id` when supplied as a JSON string, else empty.
    pub action_id: JsonStrSlice<'a>,
}

/// Parsed fields of a `POST /vr/workspace/lift` JSON body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialLiftRequest<'a> {
    /// Unsigned integer `window_id`, if present.
    pub window_id: Option<u64>,
    /// Optional `host_key` string field.
    pub host_key: Option<JsonStrSlice<'a>>,
    /// Optional `title` string field.
    pub title: Option<JsonStrSlice<'a>>,
    /// Optional `container_key` string field.
    pub container_key: Option<JsonStrSlice<'a>>,
    /// Optional unsigned integer `width`.
    pub width: Option<u64>,
    /// Optional unsigned integer `height`.
    pub height: Option<u64>,
    /// Optional numeric `curvature_rad`.
    pub curvature_rad: Option<f64>,
}

/// Parsed fields of a `POST /vr/workspace/dock` JSON body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialDockRequest<'a> {
    /// Optional unsigned integer `panel_id`.
    pub panel_id: Option<u64>,
    /// Optional unsigned integer `window_id`.
    pub window_id: Option<u64>,
    /// Optional `host_key` string field.
    pub host_key: Option<JsonStrSlice<'a>>,
}

enum JsonNumKind {
    U64(u64),
    F64(f64),
}

impl JsonNumKind {
    #[inline]
    fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::F64(_) => None,
        }
    }

    #[inline]
    fn as_f64(&self) -> f64 {
        match *self {
            Self::U64(v) => v as f64,
            Self::F64(v) => v,
        }
    }
}

struct JsonScanner<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonScanner<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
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

    fn parse_hex4(&mut self) -> Result<u16, &'static str> {
        if self.pos + 4 > self.bytes.len() {
            return Err("invalid JSON body");
        }
        let mut val = 0u16;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err("invalid JSON body"),
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Ok(val)
    }

    fn decode_escape_char(&mut self) -> Result<char, &'static str> {
        let Some(esc) = self.peek() else {
            return Err("invalid JSON body");
        };
        self.pos += 1;
        match esc {
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'/' => Ok('/'),
            b'b' => Ok('\u{0008}'),
            b'f' => Ok('\u{000C}'),
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'u' => {
                let first = self.parse_hex4()?;
                if (0xD800..=0xDBFF).contains(&first) {
                    if self.pos + 2 > self.bytes.len()
                        || self.bytes[self.pos] != b'\\'
                        || self.bytes[self.pos + 1] != b'u'
                    {
                        return Err("invalid JSON body");
                    }
                    self.pos += 2;
                    let second = self.parse_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&second) {
                        return Err("invalid JSON body");
                    }
                    let cp =
                        0x10000 + ((u32::from(first - 0xD800) << 10) | u32::from(second - 0xDC00));
                    char::from_u32(cp).ok_or("invalid JSON body")
                } else if (0xDC00..=0xDFFF).contains(&first) {
                    Err("invalid JSON body")
                } else {
                    char::from_u32(u32::from(first)).ok_or("invalid JSON body")
                }
            }
            _ => Err("invalid JSON body"),
        }
    }

    fn parse_string_slice(
        &mut self,
        scratch: Option<&mut String>,
    ) -> Result<JsonStrSlice<'a>, &'static str> {
        if self.peek() != Some(b'"') {
            return Err("invalid JSON body");
        }
        self.pos += 1;
        let start_pos = self.pos;
        let mut has_escape = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let raw = &self.src[start_pos..self.pos];
                self.pos += 1;
                return Ok(JsonStrSlice::Borrowed(raw));
            }
            if b < 0x20 {
                return Err("invalid JSON body");
            }
            if b == b'\\' {
                has_escape = true;
                break;
            }
            self.pos += 1;
        }
        if !has_escape {
            return Err("invalid JSON body");
        }
        let mut out_opt = scratch;
        let out_start = out_opt.as_ref().map_or(0, |s| s.len());
        if let Some(buf) = out_opt.as_deref_mut() {
            buf.push_str(&self.src[start_pos..self.pos]);
        }
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                let end = out_opt.as_ref().map_or(0, |s| s.len());
                return Ok(JsonStrSlice::Escaped {
                    start: out_start,
                    end,
                });
            }
            if b < 0x20 {
                return Err("invalid JSON body");
            }
            if b == b'\\' {
                self.pos += 1;
                let ch = self.decode_escape_char()?;
                if let Some(buf) = out_opt.as_deref_mut() {
                    buf.push(ch);
                }
            } else {
                let chunk_start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                if let Some(buf) = out_opt.as_deref_mut() {
                    buf.push_str(&self.src[chunk_start..self.pos]);
                }
            }
        }
        Err("invalid JSON body")
    }

    fn parse_key_into_stack<'k>(
        &mut self,
        key_buf: &'k mut [u8; 64],
    ) -> Result<&'k str, &'static str>
    where
        'a: 'k,
    {
        if self.peek() != Some(b'"') {
            return Err("invalid JSON body");
        }
        self.pos += 1;
        let start_pos = self.pos;
        let mut has_escape = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let raw = &self.src[start_pos..self.pos];
                self.pos += 1;
                return Ok(raw);
            }
            if b < 0x20 {
                return Err("invalid JSON body");
            }
            if b == b'\\' {
                has_escape = true;
                break;
            }
            self.pos += 1;
        }
        if !has_escape {
            return Err("invalid JSON body");
        }
        let mut len = 0usize;
        let mut overflow = false;
        let prefix = &self.bytes[start_pos..self.pos];
        if prefix.len() <= key_buf.len() {
            key_buf[..prefix.len()].copy_from_slice(prefix);
            len = prefix.len();
        } else {
            overflow = true;
        }
        let mut enc = [0u8; 4];
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                if overflow {
                    return Ok("");
                }
                return core::str::from_utf8(&key_buf[..len]).map_err(|_| "invalid JSON body");
            }
            if b < 0x20 {
                return Err("invalid JSON body");
            }
            if b == b'\\' {
                self.pos += 1;
                let ch = self.decode_escape_char()?;
                let s = ch.encode_utf8(&mut enc).as_bytes();
                if !overflow && len + s.len() <= key_buf.len() {
                    key_buf[len..len + s.len()].copy_from_slice(s);
                    len += s.len();
                } else {
                    overflow = true;
                }
            } else {
                let chunk_start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let chunk = &self.bytes[chunk_start..self.pos];
                if !overflow && len + chunk.len() <= key_buf.len() {
                    key_buf[len..len + chunk.len()].copy_from_slice(chunk);
                    len += chunk.len();
                } else {
                    overflow = true;
                }
            }
        }
        Err("invalid JSON body")
    }

    fn parse_number(&mut self) -> Result<JsonNumKind, &'static str> {
        let start = self.pos;
        let mut negative = false;
        if self.peek() == Some(b'-') {
            negative = true;
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err("invalid JSON body");
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid JSON body"),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid JSON body");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid JSON body");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = &self.src[start..self.pos];
        if !negative
            && !is_float
            && let Ok(u) = raw.parse::<u64>()
        {
            return Ok(JsonNumKind::U64(u));
        }
        let f = raw.parse::<f64>().map_err(|_| "invalid JSON body")?;
        if !f.is_finite() {
            return Err("invalid JSON body");
        }
        Ok(JsonNumKind::F64(f))
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), &'static str> {
        if depth > MAX_JSON_DEPTH {
            return Err("invalid JSON body");
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string_slice(None)?;
                Ok(())
            }
            Some(b'-' | b'0'..=b'9') => {
                let _ = self.parse_number()?;
                Ok(())
            }
            Some(b't') => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err("invalid JSON body")
                }
            }
            Some(b'f') => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(())
                } else {
                    Err("invalid JSON body")
                }
            }
            Some(b'n') => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err("invalid JSON body")
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err("invalid JSON body"),
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    let _ = self.parse_string_slice(None)?;
                    self.skip_ws();
                    if self.peek() != Some(b':') {
                        return Err("invalid JSON body");
                    }
                    self.pos += 1;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err("invalid JSON body"),
                    }
                }
            }
            _ => Err("invalid JSON body"),
        }
    }

    fn scan_root_object<F>(&mut self, mut on_field: F) -> Result<(), &'static str>
    where
        F: FnMut(&str, &mut Self) -> Result<(), &'static str>,
    {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            self.skip_value(0)?;
            self.skip_ws();
            return if self.pos == self.bytes.len() {
                Ok(())
            } else {
                Err("invalid JSON body")
            };
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.skip_ws();
            return if self.pos == self.bytes.len() {
                Ok(())
            } else {
                Err("invalid JSON body")
            };
        }
        let mut key_buf = [0u8; 64];
        loop {
            self.skip_ws();
            let key = self.parse_key_into_stack(&mut key_buf)?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("invalid JSON body");
            }
            self.pos += 1;
            self.skip_ws();
            on_field(key, self)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("invalid JSON body"),
            }
        }
        self.skip_ws();
        if self.pos == self.bytes.len() {
            Ok(())
        } else {
            Err("invalid JSON body")
        }
    }

    fn parse_opt_u64(&mut self) -> Result<Option<u64>, &'static str> {
        match self.peek() {
            Some(b'-' | b'0'..=b'9') => Ok(self.parse_number()?.as_u64()),
            _ => {
                self.skip_value(1)?;
                Ok(None)
            }
        }
    }

    fn parse_opt_f64(&mut self) -> Result<Option<f64>, &'static str> {
        match self.peek() {
            Some(b'-' | b'0'..=b'9') => Ok(Some(self.parse_number()?.as_f64())),
            _ => {
                self.skip_value(1)?;
                Ok(None)
            }
        }
    }

    fn parse_opt_bool(&mut self) -> Result<Option<bool>, &'static str> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(Some(true))
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(Some(false))
        } else {
            self.skip_value(1)?;
            Ok(None)
        }
    }

    fn parse_opt_str(
        &mut self,
        scratch: &mut String,
    ) -> Result<Option<JsonStrSlice<'a>>, &'static str> {
        if self.peek() == Some(b'"') {
            Ok(Some(self.parse_string_slice(Some(scratch))?))
        } else {
            self.skip_value(1)?;
            Ok(None)
        }
    }
}

/// Validates RFC 8259 JSON and extracts `POST /desktop/tray/invoke` fields without allocating a
/// JSON DOM tree.
pub fn parse_tray_invoke_json<'a>(
    body: &'a str,
    scratch: &mut String,
) -> Result<TrayInvokeRequest<'a>, &'static str> {
    scratch.clear();
    let mut req = TrayInvokeRequest {
        tray_id: None,
        primary: false,
        action_id: JsonStrSlice::EMPTY,
    };
    let mut scanner = JsonScanner::new(body);
    scanner.scan_root_object(|key, sc| match key {
        "tray_id" => {
            req.tray_id = sc.parse_opt_u64()?;
            Ok(())
        }
        "primary" => {
            req.primary = sc.parse_opt_bool()?.unwrap_or(false);
            Ok(())
        }
        "action_id" => {
            req.action_id = sc.parse_opt_str(scratch)?.unwrap_or(JsonStrSlice::EMPTY);
            Ok(())
        }
        _ => sc.skip_value(1),
    })?;
    Ok(req)
}

/// Validates RFC 8259 JSON and extracts `POST /vr/workspace/lift` fields without allocating a
/// JSON DOM tree.
pub fn parse_spatial_lift_json<'a>(
    body: &'a str,
    scratch: &mut String,
) -> Result<SpatialLiftRequest<'a>, &'static str> {
    scratch.clear();
    let mut req = SpatialLiftRequest {
        window_id: None,
        host_key: None,
        title: None,
        container_key: None,
        width: None,
        height: None,
        curvature_rad: None,
    };
    let mut scanner = JsonScanner::new(body);
    scanner.scan_root_object(|key, sc| match key {
        "window_id" => {
            req.window_id = sc.parse_opt_u64()?;
            Ok(())
        }
        "host_key" => {
            req.host_key = sc.parse_opt_str(scratch)?;
            Ok(())
        }
        "title" => {
            req.title = sc.parse_opt_str(scratch)?;
            Ok(())
        }
        "container_key" => {
            req.container_key = sc.parse_opt_str(scratch)?;
            Ok(())
        }
        "width" => {
            req.width = sc.parse_opt_u64()?;
            Ok(())
        }
        "height" => {
            req.height = sc.parse_opt_u64()?;
            Ok(())
        }
        "curvature_rad" => {
            req.curvature_rad = sc.parse_opt_f64()?;
            Ok(())
        }
        _ => sc.skip_value(1),
    })?;
    Ok(req)
}

/// Validates RFC 8259 JSON and extracts `POST /vr/workspace/dock` fields without allocating a
/// JSON DOM tree.
pub fn parse_spatial_dock_json<'a>(
    body: &'a str,
    scratch: &mut String,
) -> Result<SpatialDockRequest<'a>, &'static str> {
    scratch.clear();
    let mut req = SpatialDockRequest {
        panel_id: None,
        window_id: None,
        host_key: None,
    };
    let mut scanner = JsonScanner::new(body);
    scanner.scan_root_object(|key, sc| match key {
        "panel_id" => {
            req.panel_id = sc.parse_opt_u64()?;
            Ok(())
        }
        "window_id" => {
            req.window_id = sc.parse_opt_u64()?;
            Ok(())
        }
        "host_key" => {
            req.host_key = sc.parse_opt_str(scratch)?;
            Ok(())
        }
        _ => sc.skip_value(1),
    })?;
    Ok(req)
}

#[derive(Clone, Copy, Default)]
struct TcpOooSeg {
    seq: u32,
    start: u32,
    len: u32,
}

/// Flat-arena out-of-order TCP segment buffer that reuses one backing `Vec<u8>` across bursts so
/// steady-state packet reordering incurs zero per-segment heap allocations.
#[derive(Default)]
pub struct TcpOooQueue {
    segs: [TcpOooSeg; TCP_OOO_MAX_SEGS],
    count: usize,
    arena: Vec<u8>,
}

impl TcpOooQueue {
    /// Creates an empty queue with zero upfront heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            segs: [TcpOooSeg {
                seq: 0,
                start: 0,
                len: 0,
            }; TCP_OOO_MAX_SEGS],
            count: 0,
            arena: Vec::new(),
        }
    }

    /// Number of currently buffered out-of-order segments.
    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` when no out-of-order segments are buffered.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Drops all buffered segments while preserving arena capacity for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.count = 0;
        self.arena.clear();
    }

    fn compact_arena(&mut self) {
        if self.count == 0 {
            self.arena.clear();
            return;
        }
        let mut order = [0usize; TCP_OOO_MAX_SEGS];
        for (i, slot) in order[..self.count].iter_mut().enumerate() {
            *slot = i;
        }
        order[..self.count].sort_unstable_by_key(|&idx| self.segs[idx].start);
        let mut write_pos = 0usize;
        for &idx in &order[..self.count] {
            let start = self.segs[idx].start as usize;
            let len = self.segs[idx].len as usize;
            if start != write_pos {
                self.arena.copy_within(start..start + len, write_pos);
                self.segs[idx].start = write_pos as u32;
            }
            write_pos += len;
        }
        self.arena.truncate(write_pos);
    }

    /// Buffers an out-of-order segment if it falls inside the allowed receive and OOO windows.
    /// Returns `true` when the segment was accepted (or is a duplicate already queued in window)
    /// so the caller should transmit an ACK.
    pub fn insert(
        &mut self,
        rseq: u32,
        peer_seq: u32,
        data: &[u8],
        unread: usize,
        max_rx_bytes: usize,
    ) -> bool {
        if data.is_empty() {
            return false;
        }
        let diff = rseq.wrapping_sub(peer_seq) as i32;
        if diff <= 0
            || (diff as usize) >= TCP_OOO_MAX_WINDOW
            || self.count >= TCP_OOO_MAX_SEGS
            || unread
                .saturating_add(diff as usize)
                .saturating_add(data.len())
                > max_rx_bytes
        {
            return false;
        }
        if self.segs[..self.count].iter().any(|s| s.seq == rseq) {
            return true;
        }
        if self.arena.len().saturating_add(data.len()) > TCP_OOO_MAX_WINDOW * 2 {
            self.compact_arena();
        }
        let Some(start) = u32::try_from(self.arena.len()).ok() else {
            return false;
        };
        let Some(len) = u32::try_from(data.len()).ok() else {
            return false;
        };
        self.arena.extend_from_slice(data);
        self.segs[self.count] = TcpOooSeg {
            seq: rseq,
            start,
            len,
        };
        self.count += 1;
        true
    }

    /// Drains all buffered segments that are now contiguous with or overlap `*peer_seq` into
    /// `rx_buf`, advancing `*peer_seq` and returning total bytes appended to `rx_buf`.
    pub fn drain_into(
        &mut self,
        peer_seq: &mut u32,
        rx_buf: &mut Vec<u8>,
        rx_pos: &mut usize,
        max_rx_bytes: usize,
    ) -> usize {
        let mut total_pushed = 0usize;
        loop {
            let mut progressed = false;
            let mut i = 0usize;
            while i < self.count {
                let seg = self.segs[i];
                let diff = seg.seq.wrapping_sub(*peer_seq) as i32;
                if diff <= 0 {
                    self.count -= 1;
                    self.segs[i] = self.segs[self.count];
                    let overlap = (-diff) as usize;
                    let seg_len = seg.len as usize;
                    if overlap < seg_len {
                        let start = seg.start as usize + overlap;
                        let end = seg.start as usize + seg_len;
                        let tail = &self.arena[start..end];
                        total_pushed += push_rx_bounded(rx_buf, rx_pos, tail, max_rx_bytes);
                        *peer_seq = peer_seq.wrapping_add(tail.len() as u32);
                        progressed = true;
                    }
                } else {
                    i += 1;
                }
            }
            if !progressed {
                break;
            }
        }
        if self.count == 0 {
            self.arena.clear();
        }
        total_pushed
    }
}

/// Appends up to the bounded receive window into `rx_buf`, compacting consumed prefix bytes in
/// place so long-lived streams avoid repeated heap reallocation.
#[inline]
pub fn push_rx_bounded(
    rx_buf: &mut Vec<u8>,
    rx_pos: &mut usize,
    bytes: &[u8],
    max_rx_bytes: usize,
) -> usize {
    let unread = rx_buf.len().saturating_sub(*rx_pos);
    let avail = max_rx_bytes.saturating_sub(unread);
    if avail == 0 {
        return 0;
    }
    if *rx_pos >= COMPACT_RX_THRESHOLD && *rx_pos >= rx_buf.len() / 2 {
        rx_buf.copy_within(*rx_pos.., 0);
        rx_buf.truncate(unread);
        *rx_pos = 0;
    }
    let take = bytes.len().min(avail);
    rx_buf.extend_from_slice(&bytes[..take]);
    take
}

/// Parses the TCP Maximum Segment Size (option kind 2) from a raw TCP header slice without
/// allocating, clamping the result to `536..=default_mss`.
#[inline]
pub fn parse_tcp_mss_opt(tcp: &[u8], default_mss: usize) -> usize {
    if tcp.len() < 20 {
        return default_mss;
    }
    let mut peer_mss = default_mss;
    let doff = ((tcp[12] >> 4) as usize) * 4;
    if doff > 20 && doff <= tcp.len() {
        let opts = &tcp[20..doff];
        let mut o = 0usize;
        while o < opts.len() {
            match opts[o] {
                0 => break,
                1 => o += 1,
                k if o + 1 < opts.len() => {
                    let ol = opts[o + 1] as usize;
                    if ol < 2 || o + ol > opts.len() {
                        break;
                    }
                    if k == 2 && ol == 4 {
                        let m = u16::from_be_bytes([opts[o + 2], opts[o + 3]]) as usize;
                        peer_mss = m.clamp(536, default_mss);
                    }
                    o += ol;
                }
                _ => break,
            }
        }
    }
    peer_mss
}

/// Summary fields formatted for task action invocation receipts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskInvokeSummary<'a> {
    /// Action identifier.
    pub action_id: u64,
    /// Task name.
    pub task: &'a str,
    /// Application instance identifier.
    pub instance: u64,
    /// Whether an existing sensor sampler was reused.
    pub reused_sampler: bool,
    /// Whether the task window is currently visible.
    pub visible: bool,
}

/// Formats `"removed <name>"` directly into `out`.
#[inline]
pub fn write_task_removed_into(out: &mut String, name: &str) {
    out.clear();
    out.push_str("removed ");
    out.push_str(name);
}

/// Formats `"published action_id=<id> key=<key>"` directly into `out`.
#[inline]
pub fn write_task_published_action_into(out: &mut String, action_id: u64, key: &str) {
    out.clear();
    out.push_str("published action_id=");
    push_u64_dec(out, action_id);
    out.push_str(" key=");
    out.push_str(key);
}

/// Formats a task invocation summary string directly into `out`.
#[inline]
pub fn write_task_invoke_action_into(out: &mut String, info: TaskInvokeSummary<'_>) {
    out.clear();
    out.push_str("action_id=");
    push_u64_dec(out, info.action_id);
    out.push_str(" task=");
    out.push_str(info.task);
    out.push_str(" instance=");
    push_u64_dec(out, info.instance);
    out.push_str(" reused_sampler=");
    out.push_str(if info.reused_sampler { "true" } else { "false" });
    out.push_str(" visible=");
    out.push_str(if info.visible { "true" } else { "false" });
}

/// Formats `"task:<handle>"` directly into `out`.
#[inline]
pub fn write_task_toggle_tag_into(out: &mut String, handle: u64) {
    out.clear();
    out.push_str("task:");
    push_u64_dec(out, handle);
}

/// Formats `"<sensor_key>, mean of <mean>"` directly into `out`.
#[inline]
pub fn write_task_window_detail_into(out: &mut String, sensor_key: &str, mean: usize) {
    out.clear();
    out.push_str(sensor_key);
    out.push_str(", mean of ");
    push_u64_dec(out, mean as u64);
}

#[derive(Clone, Copy)]
struct XapianTermEntry {
    term_start: usize,
    term_len: usize,
    tf: u64,
    tag_start: usize,
    tag_len: usize,
}

/// Contiguous byte arena storing resolved Xapian query terms and their first posting-list tags
/// without allocating a separate `Vec<u8>` per query token.
#[derive(Default)]
pub struct XapianTermArena {
    terms: Vec<u8>,
    tags: Vec<u8>,
    entries: Vec<XapianTermEntry>,
}

impl XapianTermArena {
    /// Creates an arena pre-sized for `token_cap` query terms.
    #[inline]
    pub fn with_capacity(token_cap: usize) -> Self {
        Self {
            terms: Vec::with_capacity(token_cap.saturating_mul(16)),
            tags: Vec::with_capacity(token_cap.saturating_mul(128)),
            entries: Vec::with_capacity(token_cap),
        }
    }

    /// Clears all entries while retaining backing byte buffers for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.terms.clear();
        self.tags.clear();
        self.entries.clear();
    }

    /// Number of resolved terms currently held.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no terms were resolved.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Appends one resolved `(term, tf, first_tag)` entry into the contiguous arena.
    #[inline]
    pub fn push(&mut self, term: &[u8], tf: u64, first_tag: &[u8]) {
        let term_start = self.terms.len();
        self.terms.extend_from_slice(term);
        let tag_start = self.tags.len();
        self.tags.extend_from_slice(first_tag);
        self.entries.push(XapianTermEntry {
            term_start,
            term_len: term.len(),
            tf,
            tag_start,
            tag_len: first_tag.len(),
        });
    }

    /// Sorts resolved terms ascending by term frequency (rarest term first), matching `sort_by_key`.
    #[inline]
    pub fn sort_by_tf(&mut self) {
        self.entries.sort_by_key(|e| e.tf);
    }

    /// Returns the `(term_bytes, tf, first_tag_bytes)` tuple at `index`.
    #[inline]
    pub fn entry(&self, index: usize) -> Option<(&[u8], u64, &[u8])> {
        let e = self.entries.get(index)?;
        Some((
            &self.terms[e.term_start..e.term_start + e.term_len],
            e.tf,
            &self.tags[e.tag_start..e.tag_start + e.tag_len],
        ))
    }
}

#[inline]
fn xapian_term_weight(idf: f32, wdf: u16) -> f32 {
    idf * (1.0 + libm::log1p(f64::from(wdf)) as f32)
}

#[inline]
fn cmp_xapian_ranked(a: &(u32, u8, f32), b: &(u32, u8, f32)) -> Ordering {
    b.1.cmp(&a.1)
        .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal))
        .then_with(|| a.0.cmp(&b.0))
}

#[inline]
fn gallop_seek_docid(entries: &[(u32, u8, f32)], mut idx: usize, target: u32) -> usize {
    let len = entries.len();
    if idx >= len || entries[idx].0 >= target {
        return idx;
    }
    let mut step = 1usize;
    while idx + step < len && entries[idx + step].0 < target {
        idx += step;
        step <<= 1;
    }
    let lo = idx + 1;
    let hi = (idx + step + 1).min(len);
    lo + entries[lo..hi].partition_point(|e| e.0 < target)
}

/// Flat cache-contiguous Xapian multi-term score accumulator and top-K selector replacing per-doc
/// `BTreeMap` node allocations with sorted linear/galloping merges and partial selection.
#[derive(Default)]
pub struct XapianScoreTable {
    entries: Vec<(u32, u8, f32)>,
    sparse_scratch: Vec<(u32, u8, f32)>,
    merge_scratch: Vec<(u32, u8, f32)>,
}

impl XapianScoreTable {
    /// Creates a table pre-sized for `cap` document scores.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
            sparse_scratch: Vec::with_capacity(XAPIAN_SPARSE_LIMIT.min(cap)),
            merge_scratch: Vec::new(),
        }
    }

    /// Clears accumulated scores while preserving buffer capacities for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
        self.sparse_scratch.clear();
        self.merge_scratch.clear();
    }

    /// Number of distinct scored documents currently held.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no documents have been scored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Seeds the score table from the rarest term's postings with bit-exact `BTreeMap::insert`
    /// semantics (overwriting on duplicate `did`).
    pub fn seed_term(&mut self, posts: &[(u32, u16)], idf: f32) {
        self.entries.clear();
        if posts.is_empty() {
            return;
        }
        let mut prev_did: Option<u32> = None;
        for &(did, wdf) in posts {
            let s = xapian_term_weight(idf, wdf);
            if prev_did.is_none_or(|p| did > p) {
                self.entries.push((did, 1, s));
                prev_did = Some(did);
            } else {
                match self.entries.binary_search_by_key(&did, |e| e.0) {
                    Ok(at) => self.entries[at] = (did, 1, s),
                    Err(at) => self.entries.insert(at, (did, 1, s)),
                }
                prev_did = self.entries.last().map(|e| e.0);
            }
        }
    }

    /// Accumulates a secondary query term into the sorted table using galloping merge lookup and
    /// applies the exact sparse-intersection fallback (`!matched_any || len < limit * 2`) over the
    /// first 256 postings.
    pub fn accumulate_term(&mut self, posts: &[(u32, u16)], idf: f32, limit: usize) {
        if posts.is_empty() {
            return;
        }
        let mut matched_any = false;
        let mut idx = 0usize;
        let mut prev_did: Option<u32> = None;
        for &(did, wdf) in posts {
            if prev_did.is_some_and(|p| did < p) {
                idx = self.entries.partition_point(|e| e.0 < did);
            } else {
                idx = gallop_seek_docid(&self.entries, idx, did);
            }
            if idx < self.entries.len() && self.entries[idx].0 == did {
                let entry = &mut self.entries[idx];
                entry.1 = entry.1.saturating_add(1);
                entry.2 += xapian_term_weight(idf, wdf);
                matched_any = true;
            }
            prev_did = Some(did);
        }

        if !matched_any || self.entries.len() < limit.saturating_mul(2) {
            self.sparse_scratch.clear();
            let mut idx = 0usize;
            let mut prev_did: Option<u32> = None;
            let mut sparse_strictly_sorted = true;
            let mut last_sparse_did: Option<u32> = None;

            for &(did, wdf) in posts.iter().take(XAPIAN_SPARSE_LIMIT) {
                if prev_did.is_some_and(|p| did < p) {
                    idx = self.entries.partition_point(|e| e.0 < did);
                } else {
                    idx = gallop_seek_docid(&self.entries, idx, did);
                }
                prev_did = Some(did);
                if idx < self.entries.len() && self.entries[idx].0 == did {
                    continue;
                }
                if last_sparse_did.is_some_and(|last| did <= last) {
                    sparse_strictly_sorted = false;
                }
                last_sparse_did = Some(did);
                self.sparse_scratch
                    .push((did, 1, xapian_term_weight(idf, wdf)));
            }

            if self.sparse_scratch.is_empty() {
                return;
            }
            if !sparse_strictly_sorted {
                // Stable sort + dedup preserves first occurrence, matching `entry().or_insert_with`.
                self.sparse_scratch.sort_by_key(|e| e.0);
                self.sparse_scratch.dedup_by_key(|e| e.0);
            }

            self.merge_scratch.clear();
            let total = self.entries.len() + self.sparse_scratch.len();
            if self.merge_scratch.capacity() < total {
                self.merge_scratch.reserve(total - self.merge_scratch.len());
            }
            let (mut i, mut j) = (0usize, 0usize);
            while i < self.entries.len() && j < self.sparse_scratch.len() {
                if self.entries[i].0 < self.sparse_scratch[j].0 {
                    self.merge_scratch.push(self.entries[i]);
                    i += 1;
                } else {
                    self.merge_scratch.push(self.sparse_scratch[j]);
                    j += 1;
                }
            }
            if i < self.entries.len() {
                self.merge_scratch.extend_from_slice(&self.entries[i..]);
            }
            if j < self.sparse_scratch.len() {
                self.merge_scratch
                    .extend_from_slice(&self.sparse_scratch[j..]);
            }
            core::mem::swap(&mut self.entries, &mut self.merge_scratch);
        }
    }

    /// Partially selects and sorts the top `inspect_cap` entries descending by
    /// `(matched_terms, base_score)` with ascending `doc_id` tie-breaking.
    pub fn rank_top_k(&mut self, inspect_cap: usize) -> &[(u32, u8, f32)] {
        if inspect_cap == 0 || self.entries.is_empty() {
            return &[];
        }
        let take = inspect_cap.min(self.entries.len());
        if take < self.entries.len() {
            self.entries
                .select_nth_unstable_by(take - 1, cmp_xapian_ranked);
        }
        self.entries[..take].sort_unstable_by(cmp_xapian_ranked);
        &self.entries[..take]
    }
}

/// Applies the Xapian ZIM path-preference adjustment (`-80.0` for user profiles unless queried,
/// `+15.0` for StackExchange questions).
#[inline]
pub fn adjust_xapian_path_score(cnt: u8, base_score: f32, path: &str, want_users: bool) -> f32 {
    let mut adj = f32::from(cnt) * 100.0 + base_score;
    if !want_users && (path.starts_with("C/users/") || path.starts_with("A/users/")) {
        adj -= 80.0;
    } else if path.starts_with("C/questions/") || path.starts_with("A/question/") {
        adj += 15.0;
    }
    adj
}

/// Selects the highest-priority preparation candidate index in a single allocation-free pass,
/// preserving exact tie-breaking parity with `cranos_runtime::prepare::order(...).first()`.
#[inline]
pub fn select_first_prepare_candidate<'a, I>(
    programs: I,
    notes: &[ProgramNote],
    build: u32,
) -> Option<usize>
where
    I: IntoIterator<Item = (&'a str, u64)>,
{
    let mut best: Option<(usize, u32)> = None;
    for (at, (own, version)) in programs.into_iter().enumerate() {
        let Some(note) = notes.iter().find(|n| n.key == own) else {
            continue;
        };
        if !note.is_wanted() || note.refuses(version, build) {
            continue;
        }
        let used = note.used;
        if best.is_none_or(|(_, best_used)| used > best_used) {
            best = Some((at, used));
        }
    }
    best.map(|(at, _)| at)
}

/// Built-in launcher query-forwarding command variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LauncherCommandKind {
    /// Web browser search command.
    Web,
    /// Files search command.
    Files,
    /// Local AI chat prompt command.
    Chat,
}

/// Formats a launcher command title (`Search the web for “<q>”`, `Search files for “<q>”`, or
/// `Ask “<q>”`) directly into `out`.
#[inline]
pub fn write_launcher_command_label_into(out: &mut String, kind: LauncherCommandKind, query: &str) {
    out.clear();
    let prefix = match kind {
        LauncherCommandKind::Web => "Search the web for \u{201c}",
        LauncherCommandKind::Files => "Search files for \u{201c}",
        LauncherCommandKind::Chat => "Ask \u{201c}",
    };
    out.reserve(prefix.len() + query.len() + 3);
    out.push_str(prefix);
    out.push_str(query);
    out.push('\u{201d}');
}

/// Small stack-backed deduplicated `u64` set that only spills to a heap `Vec<u64>` when more
/// than `N` unique identifiers are inserted.
pub struct StackU64Set<const N: usize> {
    inline: [u64; N],
    len: usize,
    overflow: Vec<u64>,
}

impl<const N: usize> Default for StackU64Set<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> StackU64Set<N> {
    /// Creates an empty set with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [0; N],
            len: 0,
            overflow: Vec::new(),
        }
    }

    /// Total number of unique identifiers stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.len + self.overflow.len()
    }

    /// Returns `true` when empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0 && self.overflow.is_empty()
    }

    /// Clears all identifiers while retaining any overflow capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.overflow.clear();
    }

    /// Returns `true` if `id` is present in the set.
    #[inline]
    pub fn contains(&self, id: u64) -> bool {
        self.inline[..self.len].contains(&id) || self.overflow.contains(&id)
    }

    /// Inserts `id` if not already present, returning `true` when newly added.
    #[inline]
    pub fn insert_unique(&mut self, id: u64) -> bool {
        if self.contains(id) {
            return false;
        }
        if self.len < N {
            self.inline[self.len] = id;
            self.len += 1;
        } else {
            self.overflow.push(id);
        }
        true
    }

    /// Iterates over all stored identifiers in insertion order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.inline[..self.len]
            .iter()
            .chain(self.overflow.iter())
            .copied()
    }
}

/// Fixed-capacity stack representation of a parsed `"path:a.b.c"` tray submenu path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrayActionPath {
    segs: [usize; MAX_TRAY_PATH_SEGMENTS],
    len: usize,
}

impl TrayActionPath {
    /// Parses `"path:0.2.1"` without heap allocation. Returns `None` for malformed, empty, or
    /// over-deep (`> MAX_TRAY_PATH_SEGMENTS`) paths.
    #[inline]
    pub fn parse(action_id: &str) -> Option<Self> {
        let rest = action_id.strip_prefix("path:")?;
        if rest.is_empty() {
            return None;
        }
        let mut segs = [0usize; MAX_TRAY_PATH_SEGMENTS];
        let mut len = 0usize;
        for part in rest.split('.') {
            if len >= MAX_TRAY_PATH_SEGMENTS {
                return None;
            }
            segs[len] = part.parse::<usize>().ok()?;
            len += 1;
        }
        Some(Self { segs, len })
    }

    /// Returns the parsed path indices slice.
    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.segs[..self.len]
    }
}

/// Formats a Cranpose tray shortcut hint (`"Ctrl+Alt+Shift+Super+<key>"`) directly into `out`.
#[inline]
pub fn write_cranpose_shortcut_hint_into(
    out: &mut String,
    ctrl: bool,
    alt: bool,
    shift: bool,
    meta: bool,
    key_token: &str,
) {
    out.clear();
    if ctrl {
        out.push_str("Ctrl+");
    }
    if alt {
        out.push_str("Alt+");
    }
    if shift {
        out.push_str("Shift+");
    }
    if meta {
        out.push_str("Super+");
    }
    out.push_str(key_token);
}

/// Formats `"/esp/EFI/cranos/<secret_file_name>"` directly into a 64-byte stack buffer without
/// heap allocation. Returns `None` if the combined path exceeds 64 bytes.
#[inline]
pub fn format_esp_secret_path_stack<'a>(
    secret_file_name: &str,
    buf: &'a mut [u8; 64],
) -> Option<&'a str> {
    const PREFIX: &[u8] = b"/esp/EFI/cranos/";
    let total = PREFIX.len().checked_add(secret_file_name.len())?;
    if total > buf.len() {
        return None;
    }
    buf[..PREFIX.len()].copy_from_slice(PREFIX);
    buf[PREFIX.len()..total].copy_from_slice(secret_file_name.as_bytes());
    core::str::from_utf8(&buf[..total]).ok()
}

/// Computes exact byte capacity required for `join_folder_child_bytes_into(folder, name, ...)`.
#[inline]
pub const fn document_rpc_path_capacity(folder: &str, name: &str) -> usize {
    folder.len().saturating_add(name.len()).saturating_add(1)
}

/// Stack-backed [`Binding`] queue that avoids heap allocations for up to `N` queued notifications
/// while spilling transparently to a `Vec<Binding>` if bursts exceed `N`.
pub struct StackBindingQueue<const N: usize> {
    inline: [Binding; N],
    len: usize,
    overflow: Vec<Binding>,
}

impl<const N: usize> Default for StackBindingQueue<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> StackBindingQueue<N> {
    /// Creates an empty queue with zero heap allocation (usable in `static` initializers).
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [Binding {
                instance: 0,
                surface: 0,
            }; N],
            len: 0,
            overflow: Vec::new(),
        }
    }

    /// Returns `true` when empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0 && self.overflow.is_empty()
    }

    /// Total number of queued bindings.
    #[inline]
    pub fn len(&self) -> usize {
        self.len + self.overflow.len()
    }

    /// Enqueues a [`Binding`] in FIFO order.
    #[inline]
    pub fn push(&mut self, binding: Binding) {
        if self.len < N && self.overflow.is_empty() {
            self.inline[self.len] = binding;
            self.len += 1;
        } else {
            self.overflow.push(binding);
        }
    }

    /// Moves all queued items out, resetting `self` to empty with zero allocation when `overflow`
    /// is empty.
    #[inline]
    pub fn take_all(&mut self) -> Self {
        let taken = Self {
            inline: self.inline,
            len: self.len,
            overflow: core::mem::take(&mut self.overflow),
        };
        self.len = 0;
        taken
    }

    /// Iterates over queued bindings in FIFO order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = Binding> + '_ {
        self.inline[..self.len]
            .iter()
            .chain(self.overflow.iter())
            .copied()
    }
}

/// Streams clipboard status JSON directly into `out` from an iterator of container descriptors,
/// using a 16-entry stack slice to avoid intermediate `Vec` allocation for up to 16 containers.
pub fn write_clipboard_status_json_iter_into<'a, I>(
    out: &mut String,
    preview_scratch: &mut String,
    history: &ClipboardHistory,
    containers: I,
) where
    I: IntoIterator<Item = (u64, &'a str, &'a ContainerClipboardGate)>,
{
    out.clear();
    let mut stack = [(0u64, "", &DUMMY_CLIPBOARD_GATE); STACK_CLIPBOARD_CONTAINERS];
    let mut stack_len = 0usize;
    let mut spill: Option<Vec<(u64, &'a str, &'a ContainerClipboardGate)>> = None;

    for item in containers {
        if let Some(vec) = spill.as_mut() {
            vec.push(item);
        } else if stack_len < STACK_CLIPBOARD_CONTAINERS {
            stack[stack_len] = item;
            stack_len += 1;
        } else {
            let mut vec = Vec::with_capacity(STACK_CLIPBOARD_CONTAINERS * 2);
            vec.extend_from_slice(&stack);
            vec.push(item);
            spill = Some(vec);
        }
    }

    if let Some(vec) = spill.as_ref() {
        write_clipboard_status_json_into(out, preview_scratch, history, vec);
    } else {
        write_clipboard_status_json_into(out, preview_scratch, history, &stack[..stack_len]);
    }
}

/// Computes NVMe PRP2 field for a contiguous DMA buffer of `len` bytes (`0` for 1 page,
/// `data_phys + page_size` for 2 pages, or `list_phys` for 3+ pages).
#[inline]
pub const fn nvme_bulk_prp2(data_phys: u64, list_phys: u64, len: usize, page_size: usize) -> u64 {
    if page_size == 0 || len == 0 {
        return 0;
    }
    match len.div_ceil(page_size) {
        1 => 0,
        2 => data_phys.wrapping_add(page_size as u64),
        _ => list_phys,
    }
}

/// Computes NVMe `(cdw10, cdw11, cdw12)` (`lba_lo`, `lba_hi`, `nlb_minus_1`) for a sector-aligned
/// transfer, returning `None` for zero sector size, misaligned byte offset/length, or zero blocks.
#[inline]
pub const fn nvme_bulk_lba_nlb(at: u64, len: usize, sector: usize) -> Option<(u32, u32, u32)> {
    if sector == 0 || len == 0 || !at.is_multiple_of(sector as u64) || !len.is_multiple_of(sector) {
        return None;
    }
    let blocks = len / sector;
    if blocks == 0 || blocks > (u16::MAX as usize) + 1 {
        return None;
    }
    let lba = at / (sector as u64);
    Some((lba as u32, (lba >> 32) as u32, (blocks - 1) as u32))
}

/// Scans `Arc` strong counts in a single pass, returning the index of the first idle buffer
/// (`count == 1`) only if strictly fewer than `max_used` buffers are currently in use
/// (`count > 1`).
#[inline]
pub fn nvme_bulk_select_write_slot(strong_counts: &[usize], max_used: usize) -> Option<usize> {
    let mut used = 0usize;
    let mut first_free: Option<usize> = None;
    for (idx, &count) in strong_counts.iter().enumerate() {
        if count > 1 {
            used += 1;
            if used >= max_used {
                return None;
            }
        } else if count == 1 && first_free.is_none() {
            first_free = Some(idx);
        }
    }
    first_free
}

/// Finds the first index matching `target_cid` in an in-flight NVMe bulk command ID slice.
#[inline]
pub fn nvme_bulk_find_cid_index(cids: &[u16], target_cid: u16) -> Option<usize> {
    cids.iter().position(|&cid| cid == target_cid)
}
