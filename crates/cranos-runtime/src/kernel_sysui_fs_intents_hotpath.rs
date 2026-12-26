#![forbid(unsafe_code)]
//! Zero-allocation streaming JSON parsers, exFAT/ISO9660 directory scanners, ELF/snapshot
//! formatters, and 60 Hz UI label/timezone helpers for `cranos-kernel`.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::container_mount_policy::{
    AccessOp, BindMountRule, ContainerId, MAX_ID_BYTES, MountAccess, MountPolicyError,
    PortalLifetime, PortalScope, VolumeId,
};
use crate::fs_hotpath::decode_utf16_units_fast;
use crate::intent::{IntentTarget, IntentVerb, MediaType};
use crate::openai_sse::{push_json_escape_loose, push_u64_dec};
use crate::time_zone::Zone;

const MAX_JSON_DEPTH: usize = 32;

// ============================================================================
// 1. Shared Zero-DOM Streaming JSON Cursor (RFC 8259 Validated)
// ============================================================================

/// Zero-copy string value parsed from JSON without DOM allocations.
#[derive(Clone, Debug)]
pub enum JsonText<'a> {
    /// Unescaped slice borrowed directly from the input JSON string.
    Borrowed(&'a str),
    /// Unescaped short string decoded into a fixed inline stack buffer.
    Stack { buf: [u8; 64], len: usize },
    /// Unescaped long string decoded onto the heap.
    Heap(String),
}

impl PartialEq for JsonText<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for JsonText<'_> {}

impl<'a> JsonText<'a> {
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Borrowed(s) => s,
            Self::Stack { buf, len } => core::str::from_utf8(&buf[..*len]).unwrap_or(""),
            Self::Heap(s) => s.as_str(),
        }
    }

    #[inline]
    pub fn into_string(self) -> String {
        match self {
            Self::Borrowed(s) => String::from(s),
            Self::Stack { buf, len } => {
                String::from(core::str::from_utf8(&buf[..len]).unwrap_or(""))
            }
            Self::Heap(s) => s,
        }
    }
}

struct JsonCursor<'a> {
    raw: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    #[inline]
    fn new(raw: &'a str) -> Self {
        Self {
            raw,
            bytes: raw.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn next(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_hex4(&mut self) -> Result<u16, &'static str> {
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.next().ok_or("eof in unicode escape")?;
            let nibble = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err("bad hex in unicode escape"),
            };
            val = (val << 4) | u16::from(nibble);
        }
        Ok(val)
    }

    fn parse_str(&mut self) -> Result<JsonText<'a>, &'static str> {
        if self.next() != Some(b'"') {
            return Err("expected string");
        }
        let fast_start = self.pos;
        let mut scan = fast_start;
        while let Some(&b) = self.bytes.get(scan) {
            if b == b'"' {
                self.pos = scan + 1;
                return Ok(JsonText::Borrowed(&self.raw[fast_start..scan]));
            }
            if b == b'\\' {
                break;
            }
            if b < 0x20 {
                return Err("unescaped control char");
            }
            scan += 1;
        }
        if self.bytes.get(scan) != Some(&b'\\') {
            return Err("unterminated string");
        }

        let mut stack_buf = [0u8; 64];
        let mut stack_len = 0usize;
        let mut heap: Option<String> = None;

        let push_bytes = |s: &[u8],
                          stack_buf: &mut [u8; 64],
                          stack_len: &mut usize,
                          heap: &mut Option<String>| {
            if let Some(h) = heap.as_mut() {
                if let Ok(part) = core::str::from_utf8(s) {
                    h.push_str(part);
                }
            } else if *stack_len + s.len() <= stack_buf.len() {
                stack_buf[*stack_len..*stack_len + s.len()].copy_from_slice(s);
                *stack_len += s.len();
            } else {
                let mut h = String::with_capacity(*stack_len + s.len() + 32);
                if let Ok(prev) = core::str::from_utf8(&stack_buf[..*stack_len]) {
                    h.push_str(prev);
                }
                if let Ok(part) = core::str::from_utf8(s) {
                    h.push_str(part);
                }
                *heap = Some(h);
            }
        };

        if scan > fast_start {
            push_bytes(
                &self.bytes[fast_start..scan],
                &mut stack_buf,
                &mut stack_len,
                &mut heap,
            );
        }
        self.pos = scan;
        loop {
            let chunk_start = self.pos;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b == b'"' || b == b'\\' {
                    break;
                }
                if b < 0x20 {
                    return Err("unescaped control char");
                }
                self.pos += 1;
            }
            if self.pos > chunk_start {
                push_bytes(
                    &self.bytes[chunk_start..self.pos],
                    &mut stack_buf,
                    &mut stack_len,
                    &mut heap,
                );
            }
            match self.next() {
                Some(b'"') => {
                    return Ok(match heap {
                        Some(h) => JsonText::Heap(h),
                        None => JsonText::Stack {
                            buf: stack_buf,
                            len: stack_len,
                        },
                    });
                }
                Some(b'\\') => {
                    let esc = self.next().ok_or("eof in escape")?;
                    let ch = match esc {
                        b'"' => b'"',
                        b'\\' => b'\\',
                        b'/' => b'/',
                        b'b' => 0x08,
                        b'f' => 0x0C,
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                    return Err("lone leading surrogate");
                                }
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err("invalid trailing surrogate");
                                }
                                let cp = 0x1_0000u32
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(lo) - 0xDC00));
                                char::from_u32(cp).ok_or("invalid unicode codepoint")?
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err("lone trailing surrogate");
                            } else {
                                char::from_u32(u32::from(code))
                                    .ok_or("invalid unicode codepoint")?
                            };
                            let mut enc = [0u8; 4];
                            let s = ch.encode_utf8(&mut enc);
                            push_bytes(s.as_bytes(), &mut stack_buf, &mut stack_len, &mut heap);
                            continue;
                        }
                        _ => return Err("unknown escape"),
                    };
                    push_bytes(&[ch], &mut stack_buf, &mut stack_len, &mut heap);
                }
                _ => return Err("unterminated string"),
            }
        }
    }

    fn skip_number(&mut self) -> Result<Option<u64>, &'static str> {
        let start = self.pos;
        let mut negative = false;
        if self.peek() == Some(b'-') {
            negative = true;
            self.pos += 1;
        }
        let digits_start = self.pos;
        match self.next() {
            Some(b'0') => {}
            Some(b'1'..=b'9') => {
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid number"),
        }
        let digits_end = self.pos;
        let mut has_frac_or_exp = false;
        if self.peek() == Some(b'.') {
            has_frac_or_exp = true;
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err("invalid fraction");
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            has_frac_or_exp = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err("invalid exponent");
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if self.pos == start {
            return Err("empty number");
        }
        if !negative && !has_frac_or_exp {
            Ok(self.raw[digits_start..digits_end].parse::<u64>().ok())
        } else {
            Ok(None)
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<JsonScalar<'a>, &'static str> {
        if depth > MAX_JSON_DEPTH {
            return Err("nesting limit exceeded");
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let s = self.parse_str()?;
                Ok(JsonScalar::Str(s))
            }
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(JsonScalar::Bool(true))
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(JsonScalar::Bool(false))
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(JsonScalar::Null)
            }
            Some(b'-' | b'0'..=b'9') => Ok(JsonScalar::Number(self.skip_number()?)),
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(JsonScalar::Array);
                }
                loop {
                    let _ = self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.next() {
                        Some(b',') => continue,
                        Some(b']') => return Ok(JsonScalar::Array),
                        _ => return Err("expected ',' or ']'"),
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(JsonScalar::Object);
                }
                loop {
                    self.skip_ws();
                    let _ = self.parse_str()?;
                    self.skip_ws();
                    if self.next() != Some(b':') {
                        return Err("expected ':'");
                    }
                    let _ = self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.next() {
                        Some(b',') => continue,
                        Some(b'}') => return Ok(JsonScalar::Object),
                        _ => return Err("expected ',' or '}'"),
                    }
                }
            }
            _ => Err("unexpected token"),
        }
    }
}

enum JsonScalar<'a> {
    Null,
    Bool(bool),
    Number(Option<u64>),
    Str(JsonText<'a>),
    Array,
    Object,
}

fn parse_json_object_root<'a>(
    raw: &'a str,
    on_entry: impl FnMut(&str, &mut JsonCursor<'a>) -> Result<(), &'static str>,
) -> Result<bool, &'static str> {
    let mut cursor = JsonCursor::new(raw);
    cursor.skip_ws();
    if cursor.peek() != Some(b'{') {
        let _ = cursor.skip_value(0)?;
        cursor.skip_ws();
        if cursor.pos != cursor.bytes.len() {
            return Err("trailing characters");
        }
        return Ok(false);
    }
    parse_cursor_object(&mut cursor, on_entry)?;
    cursor.skip_ws();
    if cursor.pos != cursor.bytes.len() {
        return Err("trailing characters");
    }
    Ok(true)
}

fn parse_cursor_object<'a>(
    cursor: &mut JsonCursor<'a>,
    mut on_entry: impl FnMut(&str, &mut JsonCursor<'a>) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    if cursor.next() != Some(b'{') {
        return Err("expected '{'");
    }
    cursor.skip_ws();
    if cursor.peek() == Some(b'}') {
        cursor.pos += 1;
        return Ok(());
    }
    loop {
        cursor.skip_ws();
        if cursor.peek() != Some(b'"') {
            return Err("expected object key");
        }
        let key = cursor.parse_str()?;
        cursor.skip_ws();
        if cursor.next() != Some(b':') {
            return Err("expected ':'");
        }
        cursor.skip_ws();
        on_entry(key.as_str(), cursor)?;
        cursor.skip_ws();
        match cursor.next() {
            Some(b',') => continue,
            Some(b'}') => return Ok(()),
            _ => return Err("expected ',' or '}'"),
        }
    }
}

// ============================================================================
// 2. Zero-DOM Streaming Intent JSON Parsers
// ============================================================================

/// Target action encoded in a `POST /intents/default` JSON payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntentDefaultTarget {
    /// Clears the explicit override back to default handler resolution.
    Clear,
    /// Pins a specific native or container handler target.
    Set(IntentTarget),
}

/// Validated `POST /intents/default` request parsed without a JSON DOM allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntentDefaultReq {
    /// Resolved MIME type.
    pub media: MediaType,
    /// Resolved verb (`IntentVerb::default_for(media)` when absent or non-string).
    pub verb: IntentVerb,
    /// Clear or pin action.
    pub target: IntentDefaultTarget,
}

#[derive(Clone, Debug)]
enum TriValue<'a> {
    Absent,
    Null,
    Str(JsonText<'a>),
    Other,
}

impl<'a> TriValue<'a> {
    fn from_scalar(s: JsonScalar<'a>) -> Self {
        match s {
            JsonScalar::Null => Self::Null,
            JsonScalar::Str(txt) => Self::Str(txt),
            _ => Self::Other,
        }
    }
}

fn format_colon_err(prefix: &str, val: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + 2 + val.len());
    out.push_str(prefix);
    out.push_str(": ");
    out.push_str(val);
    out
}

/// Parses and validates a `POST /intents/default` JSON payload with zero DOM allocations.
pub fn parse_intent_default_json(body: &str) -> Result<IntentDefaultReq, String> {
    let mut media_val: TriValue<'_> = TriValue::Absent;
    let mut verb_val: TriValue<'_> = TriValue::Absent;
    let mut target_val: TriValue<'_> = TriValue::Absent;

    let is_obj = parse_json_object_root(body, |key, cursor| {
        let scalar = cursor.skip_value(1)?;
        match key {
            "media" => media_val = TriValue::from_scalar(scalar),
            "verb" => verb_val = TriValue::from_scalar(scalar),
            "target" => target_val = TriValue::from_scalar(scalar),
            _ => {}
        }
        Ok(())
    })
    .map_err(|_| String::from("invalid JSON payload"))?;

    if !is_obj {
        return Err(String::from("expected JSON object"));
    }
    let TriValue::Str(media_txt) = media_val else {
        return Err(String::from("missing 'media' MIME type"));
    };
    let media_str = media_txt.as_str();
    let media = MediaType::parse_mime(media_str)
        .ok_or_else(|| format_colon_err("unknown MIME type", media_str))?;
    let verb = match verb_val {
        TriValue::Str(v_txt) => {
            let v = v_txt.as_str();
            IntentVerb::parse(v).ok_or_else(|| format_colon_err("unknown verb", v))?
        }
        _ => IntentVerb::default_for(media),
    };
    let target = match target_val {
        TriValue::Absent => return Err(String::from("missing 'target' field")),
        TriValue::Null => IntentDefaultTarget::Clear,
        TriValue::Str(t_txt) if matches!(t_txt.as_str(), "default" | "clear" | "") => {
            IntentDefaultTarget::Clear
        }
        TriValue::Str(t_txt) => {
            let parsed = IntentTarget::parse(t_txt.as_str()).map_err(String::from)?;
            IntentDefaultTarget::Set(parsed)
        }
        TriValue::Other => return Err(String::from("invalid 'target' string")),
    };
    Ok(IntentDefaultReq {
        media,
        verb,
        target,
    })
}

/// Validated `POST /files/open` request parsed with zero DOM allocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntentDispatchReq<'a> {
    /// Target host/VFS path slice or unescaped stack/heap string.
    pub path: JsonText<'a>,
    /// Optional explicit verb override.
    pub verb: Option<IntentVerb>,
    /// Optional explicit handler target override.
    pub target: Option<IntentTarget>,
}

/// Parses and validates a `POST /files/open` JSON payload with zero DOM allocations.
pub fn parse_intent_dispatch_json(body: &str) -> Result<IntentDispatchReq<'_>, String> {
    let mut path_val: TriValue<'_> = TriValue::Absent;
    let mut verb_val: TriValue<'_> = TriValue::Absent;
    let mut target_val: TriValue<'_> = TriValue::Absent;

    let is_obj = parse_json_object_root(body, |key, cursor| {
        let scalar = cursor.skip_value(1)?;
        match key {
            "path" => path_val = TriValue::from_scalar(scalar),
            "verb" => verb_val = TriValue::from_scalar(scalar),
            "target" => target_val = TriValue::from_scalar(scalar),
            _ => {}
        }
        Ok(())
    })
    .map_err(|_| String::from("invalid JSON payload"))?;

    if !is_obj {
        return Err(String::from("expected JSON object"));
    }
    let TriValue::Str(path) = path_val else {
        return Err(String::from("missing 'path' field"));
    };
    let verb = match verb_val {
        TriValue::Str(v_txt) => {
            let v = v_txt.as_str();
            Some(IntentVerb::parse(v).ok_or_else(|| format_colon_err("unknown verb", v))?)
        }
        _ => None,
    };
    let target = match target_val {
        TriValue::Str(t_txt) => Some(IntentTarget::parse(t_txt.as_str()).map_err(String::from)?),
        _ => None,
    };
    Ok(IntentDispatchReq { path, verb, target })
}

// ============================================================================
// 3. Zero-DOM Container Mount Policy JSON Parsers & Formatters
// ============================================================================

#[derive(Clone, Debug)]
enum TriBool {
    Absent,
    Null,
    Bool(bool),
    Other,
}

impl TriBool {
    fn from_scalar(s: JsonScalar<'_>) -> Self {
        match s {
            JsonScalar::Null => Self::Null,
            JsonScalar::Bool(b) => Self::Bool(b),
            _ => Self::Other,
        }
    }

    fn resolve(&self, field: &str) -> Result<Option<bool>, String> {
        match self {
            Self::Absent | Self::Null => Ok(None),
            Self::Bool(b) => Ok(Some(*b)),
            Self::Other => {
                let mut out = String::with_capacity(24 + field.len());
                out.push_str("field '");
                out.push_str(field);
                out.push_str("' must be boolean");
                Err(out)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum TriU64 {
    Absent,
    Val(u64),
    Invalid,
}

impl TriU64 {
    fn from_scalar(s: JsonScalar<'_>) -> Self {
        match s {
            JsonScalar::Number(Some(n)) => Self::Val(n),
            _ => Self::Invalid,
        }
    }
}

fn format_missing_str_err(field: &str) -> String {
    let mut out = String::with_capacity(30 + field.len());
    out.push_str("missing or non-string field '");
    out.push_str(field);
    out.push('\'');
    out
}

fn format_display_err<E: fmt::Display>(err: E) -> String {
    let mut out = String::with_capacity(48);
    let _ = write!(out, "{err}");
    out
}

fn validate_container_id(raw: &str) -> Result<(), String> {
    if raw.is_empty()
        || raw.len() > MAX_ID_BYTES
        || raw.starts_with('.')
        || raw.contains("..")
        || !raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(String::from("invalid container id"));
    }
    Ok(())
}

/// Validated `POST /containers/mounts/check` payload parsed without JSON DOM allocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MountCheckReq<'a> {
    /// Target container identifier.
    pub container: JsonText<'a>,
    /// Guest path requested by the container.
    pub guest_path: JsonText<'a>,
    /// Filesystem operation being authorized.
    pub op: AccessOp,
    /// Caller timestamp in milliseconds.
    pub now_ms: u64,
    /// Optional resolved symlink target path.
    pub symlink_target: Option<JsonText<'a>>,
}

/// Parses and validates `POST /containers/mounts/check` JSON with zero DOM allocations.
pub fn parse_mount_check_json(
    body: &str,
    default_now_ms: impl FnOnce() -> u64,
) -> Result<MountCheckReq<'_>, String> {
    let mut container_val: TriValue<'_> = TriValue::Absent;
    let mut guest_path_val: TriValue<'_> = TriValue::Absent;
    let mut op_val: TriValue<'_> = TriValue::Absent;
    let mut now_val = TriU64::Absent;
    let mut sym_val: TriValue<'_> = TriValue::Absent;

    let _ = parse_json_object_root(body, |key, cursor| {
        let scalar = cursor.skip_value(1)?;
        match key {
            "container" => container_val = TriValue::from_scalar(scalar),
            "guest_path" => guest_path_val = TriValue::from_scalar(scalar),
            "op" => op_val = TriValue::from_scalar(scalar),
            "now_ms" => now_val = TriU64::from_scalar(scalar),
            "symlink_target" => sym_val = TriValue::from_scalar(scalar),
            _ => {}
        }
        Ok(())
    })
    .map_err(|_| String::from("invalid JSON"))?;

    let TriValue::Str(container) = container_val else {
        return Err(format_missing_str_err("container"));
    };
    validate_container_id(container.as_str())?;
    let TriValue::Str(guest_path) = guest_path_val else {
        return Err(format_missing_str_err("guest_path"));
    };
    let op = match op_val {
        TriValue::Str(s) => AccessOp::parse(s.as_str()).map_err(format_display_err)?,
        _ => AccessOp::Read,
    };
    let now_ms = match now_val {
        TriU64::Absent => default_now_ms(),
        TriU64::Val(n) => n,
        TriU64::Invalid => return Err(String::from("now_ms must be unsigned integer")),
    };
    let symlink_target = match sym_val {
        TriValue::Absent | TriValue::Null => None,
        TriValue::Str(s) => Some(s),
        TriValue::Other => return Err(String::from("symlink_target must be string or null")),
    };
    Ok(MountCheckReq {
        container,
        guest_path,
        op,
        now_ms,
        symlink_target,
    })
}

/// Validated `POST /containers/mounts/revoke` payload parsed without JSON DOM allocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MountRevokeReq<'a> {
    /// Revoke a single active portal grant by numeric ID.
    GrantId(crate::container_mount_policy::PortalGrantId),
    /// Revoke all session-scoped portal grants upon container exit.
    ContainerExit(JsonText<'a>),
}

/// Parses and validates `POST /containers/mounts/revoke` JSON with zero DOM allocations.
pub fn parse_mount_revoke_json(body: &str) -> Result<MountRevokeReq<'_>, String> {
    let mut grant_id_opt: Option<u64> = None;
    let mut exit_bool = false;
    let mut container_val: TriValue<'_> = TriValue::Absent;

    let _ = parse_json_object_root(body, |key, cursor| {
        let scalar = cursor.skip_value(1)?;
        match key {
            "grant_id" => {
                grant_id_opt = match scalar {
                    JsonScalar::Number(n) => n,
                    _ => None,
                };
            }
            "exit" => {
                exit_bool = matches!(scalar, JsonScalar::Bool(true));
            }
            "container" => container_val = TriValue::from_scalar(scalar),
            _ => {}
        }
        Ok(())
    })
    .map_err(|_| String::from("invalid JSON"))?;

    if let Some(raw_id) = grant_id_opt {
        let gid = crate::container_mount_policy::PortalGrantId::new(raw_id)
            .map_err(format_display_err)?;
        return Ok(MountRevokeReq::GrantId(gid));
    }
    if exit_bool && let TriValue::Str(raw_c) = container_val {
        validate_container_id(raw_c.as_str())?;
        return Ok(MountRevokeReq::ContainerExit(raw_c));
    }
    Err(String::from(
        "expected grant_id or container with exit=true",
    ))
}

/// Parsed `POST /containers/mounts/grant` request constructed without a JSON `Value` DOM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MountGrantReq {
    /// Target container identifier.
    pub container: ContainerId,
    /// Request timestamp in milliseconds.
    pub now_ms: u64,
    /// Optional updated container isolation specification.
    pub spec: Option<crate::container_mount_policy::ContainerIsolationSpec>,
    /// Whether an unregistered container should be auto-registered with minimal isolation.
    pub auto_register_if_missing: bool,
    /// Optional scoped portal grant request.
    pub portal: Option<crate::container_mount_policy::PortalGrantRequest>,
}

fn parse_bind_rule_object(raw_obj: &str) -> Result<BindMountRule, String> {
    let mut volume_val: TriValue<'_> = TriValue::Absent;
    let mut host_subpath_val: TriValue<'_> = TriValue::Absent;
    let mut guest_mount_val: TriValue<'_> = TriValue::Absent;
    let mut access_val: TriValue<'_> = TriValue::Absent;
    let mut follow_val = TriBool::Absent;

    let mut cursor = JsonCursor::new(raw_obj);
    cursor.skip_ws();
    if cursor.peek() != Some(b'{') {
        return Err(format_missing_str_err("volume"));
    }
    parse_cursor_object(&mut cursor, |key, cur| {
        let scalar = cur.skip_value(1)?;
        match key {
            "volume" => volume_val = TriValue::from_scalar(scalar),
            "host_subpath" => host_subpath_val = TriValue::from_scalar(scalar),
            "guest_mount_path" => guest_mount_val = TriValue::from_scalar(scalar),
            "access" => access_val = TriValue::from_scalar(scalar),
            "follow_symlinks" => follow_val = TriBool::from_scalar(scalar),
            _ => {}
        }
        Ok(())
    })
    .map_err(|_| String::from("invalid JSON"))?;

    let volume = match volume_val {
        TriValue::Str(s) => VolumeId::new(s.as_str()).map_err(format_display_err)?,
        _ => return Err(format_missing_str_err("volume")),
    };
    let TriValue::Str(host_subpath) = host_subpath_val else {
        return Err(format_missing_str_err("host_subpath"));
    };
    let TriValue::Str(guest_mount_path) = guest_mount_val else {
        return Err(format_missing_str_err("guest_mount_path"));
    };
    let access = match access_val {
        TriValue::Str(s) => MountAccess::parse(s.as_str()).map_err(format_display_err)?,
        _ => return Err(format_missing_str_err("access")),
    };
    let follow_symlinks_within_root = follow_val.resolve("follow_symlinks")?.unwrap_or(false);
    Ok(BindMountRule {
        volume,
        host_subpath: host_subpath.into_string(),
        guest_mount_path: guest_mount_path.into_string(),
        access,
        follow_symlinks_within_root,
    })
}

fn parse_mounts_array(raw_arr: &str, out: &mut Vec<BindMountRule>) -> Result<(), String> {
    let mut cursor = JsonCursor::new(raw_arr);
    cursor.skip_ws();
    if cursor.peek() != Some(b'[') {
        return Err(String::from("mounts must be a JSON array"));
    }
    cursor.pos += 1;
    cursor.skip_ws();
    if cursor.peek() == Some(b']') {
        return Ok(());
    }
    loop {
        cursor.skip_ws();
        let item_start = cursor.pos;
        let _ = cursor
            .skip_value(1)
            .map_err(|_| String::from("invalid JSON"))?;
        let item_end = cursor.pos;
        out.push(parse_bind_rule_object(&raw_arr[item_start..item_end])?);
        cursor.skip_ws();
        match cursor.next() {
            Some(b',') => continue,
            Some(b']') => return Ok(()),
            _ => return Err(String::from("invalid JSON")),
        }
    }
}

/// Parses and validates `POST /containers/mounts/grant` JSON with zero `serde_json::Value` DOM
/// allocations, preserving all validation ordering and error strings bit-for-bit.
pub fn parse_mount_grant_json(
    body: &str,
    default_now_ms: impl FnOnce() -> u64,
) -> Result<MountGrantReq, String> {
    let mut container_val: TriValue<'_> = TriValue::Absent;
    let mut mounts_raw: Option<&str> = None;
    let mut shared_group_val: TriValue<'_> = TriValue::Absent;
    let mut allow_network = TriBool::Absent;
    let mut allow_gpu = TriBool::Absent;
    let mut allow_audio = TriBool::Absent;
    let mut allow_usb = TriBool::Absent;
    let mut persist_home = TriBool::Absent;
    let mut register_bool: Option<bool> = None;
    let mut now_val = TriU64::Absent;

    let mut has_host_path = false;
    let mut has_volume = false;
    let mut volume_val: TriValue<'_> = TriValue::Absent;
    let mut host_path_val: TriValue<'_> = TriValue::Absent;
    let mut scope_val: TriValue<'_> = TriValue::Absent;
    let mut access_val: TriValue<'_> = TriValue::Absent;
    let mut ttl_val = TriU64::Absent;
    let mut lifetime_val: TriValue<'_> = TriValue::Absent;

    let _ = parse_json_object_root(body, |key, cursor| {
        if key == "mounts" {
            let val_start = cursor.pos;
            let _ = cursor.skip_value(1)?;
            let val_end = cursor.pos;
            mounts_raw = Some(&cursor.raw[val_start..val_end]);
            return Ok(());
        }
        let scalar = cursor.skip_value(1)?;
        match key {
            "container" => container_val = TriValue::from_scalar(scalar),
            "shared_group" => shared_group_val = TriValue::from_scalar(scalar),
            "allow_network" => allow_network = TriBool::from_scalar(scalar),
            "allow_gpu" => allow_gpu = TriBool::from_scalar(scalar),
            "allow_audio" => allow_audio = TriBool::from_scalar(scalar),
            "allow_usb" => allow_usb = TriBool::from_scalar(scalar),
            "persist_home" => persist_home = TriBool::from_scalar(scalar),
            "register" => {
                register_bool = match scalar {
                    JsonScalar::Bool(b) => Some(b),
                    _ => None,
                };
            }
            "now_ms" => now_val = TriU64::from_scalar(scalar),
            "volume" => {
                has_volume = true;
                volume_val = TriValue::from_scalar(scalar);
            }
            "host_path" => {
                has_host_path = true;
                host_path_val = TriValue::from_scalar(scalar);
            }
            "scope" => scope_val = TriValue::from_scalar(scalar),
            "access" => access_val = TriValue::from_scalar(scalar),
            "ttl_ms" => ttl_val = TriU64::from_scalar(scalar),
            "lifetime" => lifetime_val = TriValue::from_scalar(scalar),
            _ => {}
        }
        Ok(())
    })
    .map_err(|_| String::from("invalid JSON"))?;

    let cid = match container_val {
        TriValue::Str(s) => ContainerId::new(s.as_str()).map_err(format_display_err)?,
        _ => return Err(format_missing_str_err("container")),
    };

    let has_spec_fields = mounts_raw.is_some()
        || !matches!(shared_group_val, TriValue::Absent)
        || !matches!(allow_network, TriBool::Absent)
        || !matches!(allow_gpu, TriBool::Absent)
        || !matches!(allow_audio, TriBool::Absent)
        || !matches!(allow_usb, TriBool::Absent)
        || !matches!(persist_home, TriBool::Absent)
        || register_bool == Some(true);

    let has_portal_fields = has_host_path || has_volume;
    if !has_spec_fields && !has_portal_fields {
        return Err(String::from(
            "expected container mount specification or portal grant fields",
        ));
    }

    let now_ms = match now_val {
        TriU64::Absent => default_now_ms(),
        TriU64::Val(n) => n,
        TriU64::Invalid => return Err(String::from("now_ms must be unsigned integer")),
    };

    let spec = if has_spec_fields {
        let mut s = crate::container_mount_policy::ContainerIsolationSpec::minimal(cid.clone());
        match shared_group_val {
            TriValue::Absent | TriValue::Null => {}
            TriValue::Str(g) => s.shared_group = Some(g.into_string()),
            TriValue::Other => {
                return Err(String::from("shared_group must be string or null"));
            }
        }
        for (name, field, dst) in [
            ("allow_network", &allow_network, &mut s.allow_network),
            ("allow_gpu", &allow_gpu, &mut s.allow_gpu),
            ("allow_audio", &allow_audio, &mut s.allow_audio),
            ("allow_usb", &allow_usb, &mut s.allow_usb),
            ("persist_home", &persist_home, &mut s.persist_home),
        ] {
            if let Some(flag) = field.resolve(name)? {
                *dst = flag;
            }
        }
        if let Some(raw_arr) = mounts_raw {
            parse_mounts_array(raw_arr, &mut s.mounts)?;
        }
        Some(s)
    } else {
        None
    };

    let portal = if has_portal_fields {
        let volume = match volume_val {
            TriValue::Str(s) => VolumeId::new(s.as_str()).map_err(format_display_err)?,
            _ => return Err(format_missing_str_err("volume")),
        };
        let TriValue::Str(host_path) = host_path_val else {
            return Err(format_missing_str_err("host_path"));
        };
        let scope = match scope_val {
            TriValue::Str(s) => PortalScope::parse(s.as_str()).map_err(format_display_err)?,
            _ => return Err(format_missing_str_err("scope")),
        };
        let access = match access_val {
            TriValue::Str(s) => MountAccess::parse(s.as_str()).map_err(format_display_err)?,
            _ => return Err(format_missing_str_err("access")),
        };
        let lifetime = match ttl_val {
            TriU64::Val(ttl) => PortalLifetime::TtlMs(ttl),
            TriU64::Invalid => return Err(String::from("ttl_ms must be unsigned integer")),
            TriU64::Absent => match lifetime_val {
                TriValue::Str(s) => match s.as_str() {
                    "until_exit" => PortalLifetime::UntilContainerExit,
                    "persistent" => PortalLifetime::Persistent,
                    _ => {
                        return Err(String::from(
                            "expected lifetime 'until_exit' or 'persistent'",
                        ));
                    }
                },
                _ => PortalLifetime::UntilContainerExit,
            },
        };
        Some(crate::container_mount_policy::PortalGrantRequest {
            container_id: cid.clone(),
            volume,
            host_path: host_path.into_string(),
            scope,
            access,
            lifetime,
            now_ms,
        })
    } else {
        None
    };

    Ok(MountGrantReq {
        container: cid,
        now_ms,
        spec,
        auto_register_if_missing: register_bool != Some(false),
        portal,
    })
}

/// Appends a single-portal revocation acknowledgement JSON payload (with trailing `\n`).
#[inline]
pub fn write_mount_revoke_grant_ok_json(grant_id: u64, out: &mut String) {
    out.push_str("{\"ok\":true,\"revoked_grant_id\":");
    push_u64_dec(out, grant_id);
    out.push_str("}\n");
}

struct LooseJsonFmtWriter<'a>(&'a mut String);

impl core::fmt::Write for LooseJsonFmtWriter<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        push_json_escape_loose(self.0, s);
        Ok(())
    }
}

/// Formats `{"ok":false,"error":"..."}\n` directly from a `MountPolicyError` without an
/// intermediate `String` allocation.
pub fn write_mount_policy_error_json(err: &MountPolicyError, out: &mut String) {
    out.push_str("{\"ok\":false,\"error\":\"");
    let _ = write!(LooseJsonFmtWriter(out), "{err}");
    out.push_str("\"}\n");
}

// ============================================================================
// 4. Zero-Alloc exFAT & ISO-9660 Streaming Directory Helpers
// ============================================================================

#[inline]
fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn le64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Returns `true` when `haystack` ends with `suffix` comparing ASCII letters case-insensitively
/// with zero heap allocations.
#[inline]
pub fn ends_with_ascii_case(haystack: &str, suffix: &[u8]) -> bool {
    let hb = haystack.as_bytes();
    hb.len() >= suffix.len() && hb[hb.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

/// Returns `true` when `name` matches `cranos*.iso` ASCII case-insensitively with zero allocations.
#[inline]
pub fn is_cranos_iso_filename(name: &str) -> bool {
    let b = name.as_bytes();
    b.len() >= 10
        && b[..6].eq_ignore_ascii_case(b"cranos")
        && b[b.len() - 4..].eq_ignore_ascii_case(b".iso")
}

/// Formats `"{prefix}{index}"` into a fresh exact-capacity `String` without `core::fmt`.
#[inline]
pub fn format_vol_prefixed(prefix: &str, index: usize) -> String {
    let mut out = String::with_capacity(prefix.len() + 20);
    out.push_str(prefix);
    push_u64_dec(&mut out, index as u64);
    out
}

/// Formats `"{:>4}: {line}\n"` into `out` without `core::fmt::Write`.
#[inline]
pub fn write_numbered_line_into(out: &mut String, line_no: usize, line: &str) {
    let mut digits = [b' '; 24];
    let mut v = line_no as u64;
    let mut pos = digits.len();
    loop {
        pos -= 1;
        digits[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let count = digits.len() - pos;
    let pad = 4usize.saturating_sub(count);
    for _ in 0..pad {
        out.push(' ');
    }
    if let Ok(s) = core::str::from_utf8(&digits[pos..]) {
        out.push_str(s);
    }
    out.push_str(": ");
    out.push_str(line);
    out.push('\n');
}

/// Streaming cross-cluster exFAT directory collector replacing multi-megabyte `raw: Vec<u8>`
/// directory reads with a single cluster scratch buffer while matching `read_dir_clusters`
/// entry-for-entry across `0x83` volume labels and `0x85 -> 0xC0 -> 0xC1*` filename sets.
#[derive(Clone, Debug)]
pub struct ExfatDirListScanner {
    pending_sec_total: u8,
    pending_sec_seen: u8,
    pending_is_dir: bool,
    pending_c0_valid: bool,
    pending_c1_stopped: bool,
    pending_name_expected: u8,
    pending_name_len: u8,
    pending_first_cluster: u32,
    pending_size: u64,
    units: [u16; 255],
    label: Option<String>,
}

impl Default for ExfatDirListScanner {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ExfatDirListScanner {
    /// Creates a fresh streaming exFAT directory collector.
    #[inline]
    pub const fn new() -> Self {
        Self {
            pending_sec_total: 0,
            pending_sec_seen: 0,
            pending_is_dir: false,
            pending_c0_valid: false,
            pending_c1_stopped: false,
            pending_name_expected: 0,
            pending_name_len: 0,
            pending_first_cluster: 0,
            pending_size: 0,
            units: [0; 255],
            label: None,
        }
    }

    /// Consumes one 32-byte-aligned exFAT directory cluster slice, invoking `on_entry` for each
    /// complete file/directory descriptor set and returning `true` when end-of-directory (`0x00`)
    /// is encountered.
    pub fn scan_cluster(
        &mut self,
        cbuf: &[u8],
        mut on_entry: impl FnMut(String, bool, u64, u32),
    ) -> bool {
        let (slots, _) = cbuf.as_chunks::<32>();
        for e in slots {
            if self.pending_sec_total > 0 {
                self.pending_sec_seen += 1;
                if self.pending_sec_seen == 1 {
                    if e[0] == 0xC0 {
                        self.pending_c0_valid = true;
                        self.pending_name_expected = e[3];
                        self.pending_first_cluster = le32(e, 20);
                        self.pending_size = le64(e, 24);
                    }
                } else if self.pending_c0_valid && !self.pending_c1_stopped {
                    if e[0] == 0xC1 {
                        let expected = usize::from(self.pending_name_expected).min(255);
                        let mut cur = usize::from(self.pending_name_len);
                        for k in 0..15 {
                            if cur >= expected {
                                break;
                            }
                            self.units[cur] = le16(e, 2 + k * 2);
                            cur += 1;
                        }
                        self.pending_name_len = cur as u8;
                    } else {
                        self.pending_c1_stopped = true;
                    }
                }
                if self.pending_sec_seen == self.pending_sec_total {
                    if self.pending_c0_valid && self.pending_name_len > 0 {
                        let name = decode_utf16_units_fast(
                            &self.units[..usize::from(self.pending_name_len)],
                        );
                        on_entry(
                            name,
                            self.pending_is_dir,
                            self.pending_size,
                            self.pending_first_cluster,
                        );
                    }
                    self.pending_sec_total = 0;
                    self.pending_sec_seen = 0;
                    self.pending_c0_valid = false;
                    self.pending_c1_stopped = false;
                    self.pending_name_len = 0;
                }
                continue;
            }

            let etype = e[0];
            if etype == 0x00 {
                return true;
            }
            if etype == 0x83 {
                let n = usize::from(e[1]).min(11);
                let mut lbuf = [0u16; 11];
                for (k, u) in lbuf.iter_mut().take(n).enumerate() {
                    *u = le16(e, 2 + k * 2);
                }
                self.label = Some(decode_utf16_units_fast(&lbuf[..n]));
                continue;
            }
            if etype == 0x85 && e[1] >= 2 {
                self.pending_sec_total = e[1];
                self.pending_sec_seen = 0;
                self.pending_is_dir = (le16(e, 4) & 0x10) != 0;
                self.pending_c0_valid = false;
                self.pending_c1_stopped = false;
                self.pending_name_expected = 0;
                self.pending_name_len = 0;
            }
        }
        false
    }

    /// Returns the last `0x83` volume label seen, or an empty `String` when absent.
    #[inline]
    pub fn take_label(&mut self) -> String {
        self.label.take().unwrap_or_default()
    }
}

/// Decodes an ISO-9660 ASCII/UTF-8 raw filename identifier, stripping `;version` and trailing `.`
/// without allocating an intermediate `Cow`.
#[inline]
pub fn decode_iso9660_ascii_id(raw: &[u8]) -> String {
    let semi = raw.iter().position(|&b| b == b';').unwrap_or(raw.len());
    let mut base = &raw[..semi];
    while base.last() == Some(&b'.') {
        base = &base[..base.len() - 1];
    }
    if base.is_empty() {
        return String::new();
    }
    match core::str::from_utf8(base) {
        Ok(s) => String::from(s),
        Err(_) => String::from_utf8_lossy(base).into_owned(),
    }
}

/// Converts a Rock Ridge `NM` name byte slice into a `String` without cloning valid UTF-8 `Cow`s.
#[inline]
pub fn decode_rr_name_bytes(bytes: &[u8]) -> String {
    match core::str::from_utf8(bytes) {
        Ok(s) => String::from(s),
        Err(_) => String::from_utf8_lossy(bytes).into_owned(),
    }
}

// ============================================================================
// 5. ELF Store & Live VM Snapshot / CoW Benchmark Formatters
// ============================================================================

/// Formats `elf_store::install_verified` success JSON into `out`.
#[inline]
pub fn write_elf_store_install_ok_json(
    name: &str,
    bytes: usize,
    verified_rax: u64,
    modules: usize,
    store_bytes: usize,
    out: &mut String,
) {
    out.clear();
    out.reserve(96 + name.len());
    out.push_str("{\"ok\":true,\"name\":\"");
    out.push_str(name);
    out.push_str("\",\"bytes\":");
    push_u64_dec(out, bytes as u64);
    out.push_str(",\"verified_rax\":");
    push_u64_dec(out, verified_rax);
    out.push_str(",\"modules\":");
    push_u64_dec(out, modules as u64);
    out.push_str(",\"store_bytes\":");
    push_u64_dec(out, store_bytes as u64);
    out.push_str("}\n");
}

/// Formats `elf_store::run_module` success JSON into `out`.
#[inline]
pub fn write_elf_store_run_ok_json(
    name: &str,
    rax: u64,
    code_bytes: usize,
    elapsed_ns: u64,
    out: &mut String,
) {
    out.clear();
    out.reserve(96 + name.len());
    out.push_str("{\"ok\":true,\"name\":\"");
    out.push_str(name);
    out.push_str("\",\"rax\":");
    push_u64_dec(out, rax);
    out.push_str(",\"code_bytes\":");
    push_u64_dec(out, code_bytes as u64);
    out.push_str(",\"elapsed_ns\":");
    push_u64_dec(out, elapsed_ns);
    out.push_str("}\n");
}

/// Formats `elf_store::remove_module` success JSON into `out`.
#[inline]
pub fn write_elf_store_remove_ok_json(name: &str, modules: usize, out: &mut String) {
    out.clear();
    out.reserve(48 + name.len());
    out.push_str("{\"ok\":true,\"removed\":\"");
    out.push_str(name);
    out.push_str("\",\"modules\":");
    push_u64_dec(out, modules as u64);
    out.push_str("}\n");
}

/// Single CoW clone summary serialized by [`write_cow_snapshot_bench_json_into`].
#[derive(Clone, Copy, Debug)]
pub struct CowBenchCloneView {
    pub id: u8,
    pub write_chunk: Option<u32>,
    pub fork_us: u64,
    pub run_us: u64,
    pub exit_code: u64,
    pub guest_eax: u32,
    pub expected_eax: u32,
    pub cow_faults: u64,
    pub demand_faults: u64,
    pub mutated_word: u32,
    pub snapshot_intact: bool,
    pub ok: bool,
}

/// Parallel CoW race sub-report serialized by [`write_cow_snapshot_bench_json_into`].
#[derive(Clone, Copy, Debug)]
pub struct CowBenchParallelView {
    pub workers: usize,
    pub barrier_timeouts: u64,
    pub diff_ok: bool,
    pub same_cow_wins: u64,
    pub same_cow_losses: u64,
    pub same_cow_exact_frame: bool,
    pub span_detected: bool,
    pub span_cleared: bool,
    pub span_private_kept: bool,
    pub same_demand_wins: u64,
    pub same_demand_losses: u64,
    pub same_demand_exact_frame: bool,
    pub cleanup_exact: bool,
    pub ok: bool,
}

/// Aggregate CoW benchmark report serialized by [`write_cow_snapshot_bench_json_into`].
#[derive(Clone, Copy, Debug)]
pub struct CowBenchSummaryView<'a> {
    pub ok: bool,
    pub chunks: usize,
    pub manifest_bytes: usize,
    pub capture_us: u64,
    pub flush_by_asid: bool,
    pub sparse_before_bytes: usize,
    pub sparse_with_snap_bytes: usize,
    pub sparse_after_bytes: usize,
    pub snap_frames_exact: bool,
    pub cleanup_exact: bool,
    pub parallel: CowBenchParallelView,
    pub clones: &'a [CowBenchCloneView; 3],
}

/// Formats `vm_snapshot_host::run_cow_snapshot_hardware_bench` JSON directly into `out`.
pub fn write_cow_snapshot_bench_json_into(v: &CowBenchSummaryView<'_>, out: &mut String) {
    out.clear();
    out.reserve(1024);
    let _ = write!(
        out,
        "{{\"ok\":{},\"snapshot\":\"bench-cow-32m\",\"ram_mib\":64,\"active_mib\":32,\"chunks\":{},\"manifest_bytes\":{},\"capture_us\":{},\"flush_by_asid\":{},\"sparse_before_bytes\":{},\"sparse_with_snap_bytes\":{},\"sparse_after_bytes\":{},\"snap_frames_exact\":{},\"cleanup_exact\":{},\"parallel_cow\":{{\"workers\":{},\"barrier_timeouts\":{},\"diff_ok\":{},\"same_cow_wins\":{},\"same_cow_losses\":{},\"same_cow_exact_frame\":{},\"span_detected\":{},\"span_cleared\":{},\"span_private_kept\":{},\"same_demand_wins\":{},\"same_demand_losses\":{},\"same_demand_exact_frame\":{},\"cleanup_exact\":{},\"ok\":{}}},\"clones\":[",
        v.ok,
        v.chunks,
        v.manifest_bytes,
        v.capture_us,
        v.flush_by_asid,
        v.sparse_before_bytes,
        v.sparse_with_snap_bytes,
        v.sparse_after_bytes,
        v.snap_frames_exact,
        v.cleanup_exact,
        v.parallel.workers,
        v.parallel.barrier_timeouts,
        v.parallel.diff_ok,
        v.parallel.same_cow_wins,
        v.parallel.same_cow_losses,
        v.parallel.same_cow_exact_frame,
        v.parallel.span_detected,
        v.parallel.span_cleared,
        v.parallel.span_private_kept,
        v.parallel.same_demand_wins,
        v.parallel.same_demand_losses,
        v.parallel.same_demand_exact_frame,
        v.parallel.cleanup_exact,
        v.parallel.ok,
    );
    for (idx, c) in v.clones.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_u64_dec(out, u64::from(c.id));
        out.push_str(",\"write_chunk\":");
        match c.write_chunk {
            Some(ch) => push_u64_dec(out, u64::from(ch)),
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"fork_us\":{},\"run_us\":{},\"exit_code\":\"{:#x}\",\"guest_eax\":\"{:#010x}\",\"expected_eax\":\"{:#010x}\",\"cow_faults\":{},\"demand_faults\":{},\"mutated_word\":\"{:#010x}\",\"snapshot_intact\":{},\"ok\":{}}}",
            c.fork_us,
            c.run_us,
            c.exit_code,
            c.guest_eax,
            c.expected_eax,
            c.cow_faults,
            c.demand_faults,
            c.mutated_word,
            c.snapshot_intact,
            c.ok,
        );
    }
    out.push_str("]}\n");
}

// ============================================================================
// 6. 60 Hz System Settings Formatting & Stack Deduplication Helpers
// ============================================================================

/// Joins two string slices into one exact-capacity `String` without `core::fmt`.
#[inline]
pub fn join2(a: &str, b: &str) -> String {
    let mut out = String::with_capacity(a.len() + b.len());
    out.push_str(a);
    out.push_str(b);
    out
}

/// Joins three string slices into one exact-capacity `String` without `core::fmt`.
#[inline]
pub fn join3(a: &str, b: &str, c: &str) -> String {
    let mut out = String::with_capacity(a.len() + b.len() + c.len());
    out.push_str(a);
    out.push_str(b);
    out.push_str(c);
    out
}

/// Formats `"{prefix}{n}"` into a fresh exact-capacity `String` without `core::fmt`.
#[inline]
pub fn join_u64(prefix: &str, n: u64) -> String {
    let mut out = String::with_capacity(prefix.len() + 20);
    out.push_str(prefix);
    push_u64_dec(&mut out, n);
    out
}

/// Formats `"{prefix} ({count}{suffix})"` cleanly without `core::fmt`.
#[inline]
pub fn format_paren_count(prefix: &str, count: usize, suffix: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + 24 + suffix.len());
    out.push_str(prefix);
    out.push_str(" (");
    push_u64_dec(&mut out, count as u64);
    out.push_str(suffix);
    out.push(')');
    out
}

/// Formats `"{pct} %"` into a caller stack buffer without heap allocation.
#[inline]
pub fn format_pct_space_stack(pct: u8, buf: &mut [u8; 8]) -> &str {
    let mut digits = [0u8; 3];
    let mut v = pct;
    let mut dpos = 3usize;
    loop {
        dpos -= 1;
        digits[dpos] = b'0' + (v % 10);
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let dlen = 3 - dpos;
    buf[..dlen].copy_from_slice(&digits[dpos..]);
    buf[dlen] = b' ';
    buf[dlen + 1] = b'%';
    core::str::from_utf8(&buf[..dlen + 2]).unwrap_or("0 %")
}

/// Formats `n` UTF-8 bullet characters `'•'` with exact preallocation.
#[inline]
pub fn format_bullets(n: usize) -> String {
    const CHUNK: &str = "••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••••";
    if n == 0 {
        return String::new();
    }
    if n <= 64 {
        return String::from(&CHUNK[..n * 3]);
    }
    let mut out = String::with_capacity(n * 3);
    let mut rem = n;
    while rem >= 64 {
        out.push_str(CHUNK);
        rem -= 64;
    }
    if rem > 0 {
        out.push_str(&CHUNK[..rem * 3]);
    }
    out
}

/// Collects sorted, deduplicated non-UTC time-zone region names into caller stack slice `out`,
/// returning `(count, overflow_regions)` (0 heap allocations for up to 32 regions).
#[inline]
pub fn collect_unique_zone_regions(
    stack_out: &mut [&'static str; 32],
    overflow: &mut Vec<&'static str>,
) -> usize {
    overflow.clear();
    let mut len = 0usize;
    for zone in Zone::all() {
        if zone == Zone::UTC {
            continue;
        }
        let region = zone.region();
        if !overflow.is_empty() {
            if let Err(idx) = overflow.binary_search(&region) {
                overflow.insert(idx, region);
            }
            continue;
        }
        if let Err(idx) = stack_out[..len].binary_search(&region) {
            if len < stack_out.len() {
                stack_out.copy_within(idx..len, idx + 1);
                stack_out[idx] = region;
                len += 1;
            } else {
                overflow.extend_from_slice(&stack_out[..len]);
                overflow.insert(idx, region);
            }
        }
    }
    if overflow.is_empty() {
        len
    } else {
        overflow.len()
    }
}
