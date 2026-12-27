#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]`, zero-DOM and zero-allocation hot-path helpers for bare-metal
//! `cranos-kernel` application registry, installer, launcher, interactive app, OpenZIM, and
//! autonomous development loop subsystems (`app_installer.rs`, `app_registry.rs`, `interactive.rs`,
//! `launcher.rs`, `zim.rs`, and `dev_loop.rs`).

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use crate::dev_loop::{AutonomyPolicy, DevReceipt};
use crate::openai_sse::{push_json_escape_loose, push_u64_dec};
use crate::system_config::BuiltinBootApp;
use crate::tool_json_hotpath::{
    push_hex_u8, push_hex_u16, write_autonomy_policy_json_into, write_dev_receipt_json_into,
    write_hex32_lower_into,
};
use crate::zim_core;

const MAX_JSON_DEPTH: usize = 64;
const INLINE_JSON_FIELDS: usize = 16;

// ============================================================================
// 1. Strict Zero-DOM RFC 8259 JSON Object Scanner (`dev_loop.rs` & `app_installer.rs`)
// ============================================================================

/// Error returned by [`parse_json_object`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonError {
    /// Input is not valid RFC 8259 JSON (or exceeds nesting depth limit).
    InvalidJson,
    /// Input is valid JSON, but its root value is not a JSON object `{...}`.
    NotAnObject,
}

/// Error returned by [`JsonObject::visit_string_array`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonArrayVisitError {
    /// The field exists, but its JSON value is not an array `[...]`.
    NotAnArray,
    /// One of the array elements is not a JSON string.
    NonStringElement,
}

/// Error returned by [`JsonObject::visit_patch_files_object`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsonPatchFilesError<'a> {
    /// The field is absent or its JSON value is not an object `{...}`.
    NotAnObject,
    /// An entry value in the object is neither a JSON string nor `null`.
    InvalidValue {
        /// Decoded key name of the invalid entry.
        key: Cow<'a, str>,
    },
}

const KEY_HAS_ESCAPE: u8 = 1 << 0;
const VAL_HAS_ESCAPE: u8 = 1 << 1;

#[derive(Clone, Copy, Debug, Default)]
struct JsonFieldSpan {
    key_raw_start: u32,
    key_raw_end: u32,
    val_start: u32,
    val_end: u32,
    flags: u8,
}

impl JsonFieldSpan {
    #[inline]
    fn key_has_escape(self) -> bool {
        (self.flags & KEY_HAS_ESCAPE) != 0
    }

    #[inline]
    fn val_has_escape(self) -> bool {
        (self.flags & VAL_HAS_ESCAPE) != 0
    }
}

/// Validated zero-DOM index of top-level fields in a JSON object `{...}`.
///
/// Stores up to 16 top-level fields inline on the stack with zero heap allocations and spills to a
/// `Vec` only for wider objects. All lookups enforce last-key-wins semantics matching `serde_json`.
#[derive(Clone, Debug)]
pub struct JsonObject<'a> {
    src: &'a str,
    inline: [JsonFieldSpan; INLINE_JSON_FIELDS],
    inline_len: usize,
    spill: Vec<JsonFieldSpan>,
}

#[inline]
fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

#[inline]
fn parse_hex4(bytes: &[u8], start: usize) -> Option<u16> {
    if start + 4 > bytes.len() {
        return None;
    }
    let mut val = 0u16;
    for &b in &bytes[start..start + 4] {
        let digit = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        val = (val << 4) | u16::from(digit);
    }
    Some(val)
}

// Validates a JSON string starting at `bytes[start] == b'"'`.
// Returns `(end_exclusive, has_escape)`.
fn scan_json_string(bytes: &[u8], start: usize) -> Option<(usize, bool)> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    let mut has_escape = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some((i + 1, has_escape));
        }
        if b < 0x20 {
            return None;
        }
        if b == b'\\' {
            has_escape = true;
            i += 1;
            let esc = *bytes.get(i)?;
            match esc {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    i += 1;
                }
                b'u' => {
                    let hi = parse_hex4(bytes, i + 1)?;
                    i += 5;
                    if (0xD800..=0xDBFF).contains(&hi) {
                        if bytes.get(i) != Some(&b'\\') || bytes.get(i + 1) != Some(&b'u') {
                            return None;
                        }
                        let lo = parse_hex4(bytes, i + 2)?;
                        if !(0xDC00..=0xDFFF).contains(&lo) {
                            return None;
                        }
                        i += 6;
                    } else if (0xDC00..=0xDFFF).contains(&hi) {
                        return None;
                    }
                }
                _ => return None,
            }
        } else {
            i += 1;
        }
    }
    None
}

// Validates an RFC 8259 JSON number starting at `start`. Returns `end_exclusive`.
fn scan_json_number(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    if bytes.get(i) == Some(&b'-') {
        i += 1;
    }
    match *bytes.get(i)? {
        b'0' => {
            i += 1;
        }
        b'1'..=b'9' => {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        _ => return None,
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return None;
        }
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(bytes.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let exp_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return None;
        }
    }
    Some(i)
}

// Validates any RFC 8259 JSON value starting at `start` (skipping leading ws is caller's job).
// Returns `(end_exclusive, has_escape_if_string)`.
fn scan_json_value(bytes: &[u8], start: usize, depth: usize) -> Option<(usize, bool)> {
    if depth > MAX_JSON_DEPTH {
        return None;
    }
    let first = *bytes.get(start)?;
    match first {
        b'"' => scan_json_string(bytes, start),
        b'{' => {
            let mut i = skip_ws(bytes, start + 1);
            if bytes.get(i) == Some(&b'}') {
                return Some((i + 1, false));
            }
            loop {
                let (k_end, _) = scan_json_string(bytes, i)?;
                i = skip_ws(bytes, k_end);
                if bytes.get(i) != Some(&b':') {
                    return None;
                }
                i = skip_ws(bytes, i + 1);
                let (v_end, _) = scan_json_value(bytes, i, depth + 1)?;
                i = skip_ws(bytes, v_end);
                match bytes.get(i) {
                    Some(&b',') => i = skip_ws(bytes, i + 1),
                    Some(&b'}') => return Some((i + 1, false)),
                    _ => return None,
                }
            }
        }
        b'[' => {
            let mut i = skip_ws(bytes, start + 1);
            if bytes.get(i) == Some(&b']') {
                return Some((i + 1, false));
            }
            loop {
                let (v_end, _) = scan_json_value(bytes, i, depth + 1)?;
                i = skip_ws(bytes, v_end);
                match bytes.get(i) {
                    Some(&b',') => i = skip_ws(bytes, i + 1),
                    Some(&b']') => return Some((i + 1, false)),
                    _ => return None,
                }
            }
        }
        b't' => (bytes.get(start..start + 4) == Some(b"true")).then_some((start + 4, false)),
        b'f' => (bytes.get(start..start + 5) == Some(b"false")).then_some((start + 5, false)),
        b'n' => (bytes.get(start..start + 4) == Some(b"null")).then_some((start + 4, false)),
        b'-' | b'0'..=b'9' => scan_json_number(bytes, start).map(|end| (end, false)),
        _ => None,
    }
}

// Appends the unescaped contents of a validated JSON string literal `raw` (including outer quotes)
// into `out`.
fn append_unescaped_json_string_into(raw: &str, out: &mut String) {
    let inner = &raw[1..raw.len() - 1];
    let bytes = inner.as_bytes();
    out.reserve(bytes.len());
    let mut i = 0usize;
    let mut chunk_start = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            i += 1;
            continue;
        }
        if i > chunk_start {
            out.push_str(&inner[chunk_start..i]);
        }
        i += 1;
        match bytes[i] {
            b'"' => {
                out.push('"');
                i += 1;
            }
            b'\\' => {
                out.push('\\');
                i += 1;
            }
            b'/' => {
                out.push('/');
                i += 1;
            }
            b'b' => {
                out.push('\x08');
                i += 1;
            }
            b'f' => {
                out.push('\x0c');
                i += 1;
            }
            b'n' => {
                out.push('\n');
                i += 1;
            }
            b'r' => {
                out.push('\r');
                i += 1;
            }
            b't' => {
                out.push('\t');
                i += 1;
            }
            b'u' => {
                if let Some(hi) = parse_hex4(bytes, i + 1) {
                    i += 5;
                    if (0xD800..=0xDBFF).contains(&hi) {
                        if let Some(lo) = parse_hex4(bytes, i + 2) {
                            let cp = 0x10000
                                + ((u32::from(hi) - 0xD800) << 10)
                                + (u32::from(lo) - 0xDC00);
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                            i += 6;
                        }
                    } else if let Some(ch) = char::from_u32(u32::from(hi)) {
                        out.push(ch);
                    }
                }
            }
            _ => {
                i += 1;
            }
        }
        chunk_start = i;
    }
    if chunk_start < inner.len() {
        out.push_str(&inner[chunk_start..]);
    }
}

#[inline]
fn decode_json_string_cow(raw: &str, has_escape: bool) -> Cow<'_, str> {
    if !has_escape {
        Cow::Borrowed(&raw[1..raw.len() - 1])
    } else {
        let mut s = String::with_capacity(raw.len().saturating_sub(2));
        append_unescaped_json_string_into(raw, &mut s);
        Cow::Owned(s)
    }
}

// Compares a validated JSON string literal `raw` (including quotes) against `want` without
// allocating even when `raw` contains escape sequences.
fn json_string_equals(raw: &str, has_escape: bool, want: &str) -> bool {
    if !has_escape {
        return &raw[1..raw.len() - 1] == want;
    }
    let inner = &raw[1..raw.len() - 1];
    let bytes = inner.as_bytes();
    let want_bytes = want.as_bytes();
    let mut i = 0usize;
    let mut w = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            if want_bytes.get(w) != Some(&bytes[i]) {
                return false;
            }
            i += 1;
            w += 1;
            continue;
        }
        i += 1;
        let ch = match bytes[i] {
            b'"' => {
                i += 1;
                '"'
            }
            b'\\' => {
                i += 1;
                '\\'
            }
            b'/' => {
                i += 1;
                '/'
            }
            b'b' => {
                i += 1;
                '\x08'
            }
            b'f' => {
                i += 1;
                '\x0c'
            }
            b'n' => {
                i += 1;
                '\n'
            }
            b'r' => {
                i += 1;
                '\r'
            }
            b't' => {
                i += 1;
                '\t'
            }
            b'u' => {
                let Some(hi) = parse_hex4(bytes, i + 1) else {
                    return false;
                };
                i += 5;
                let scalar = if (0xD800..=0xDBFF).contains(&hi) {
                    let Some(lo) = parse_hex4(bytes, i + 2) else {
                        return false;
                    };
                    i += 6;
                    0x10000 + ((u32::from(hi) - 0xD800) << 10) + (u32::from(lo) - 0xDC00)
                } else {
                    u32::from(hi)
                };
                let Some(c) = char::from_u32(scalar) else {
                    return false;
                };
                c
            }
            _ => return false,
        };
        let mut utf8 = [0u8; 4];
        let enc = ch.encode_utf8(&mut utf8).as_bytes();
        if want_bytes.get(w..w + enc.len()) != Some(enc) {
            return false;
        }
        w += enc.len();
    }
    w == want_bytes.len()
}

/// Strictly validates `input` as RFC 8259 JSON and indexes top-level fields of the root object
/// without allocating a JSON DOM tree.
pub fn parse_json_object(input: &str) -> Result<JsonObject<'_>, JsonError> {
    if input.len() > u32::MAX as usize {
        return Err(JsonError::InvalidJson);
    }
    let bytes = input.as_bytes();
    let start = skip_ws(bytes, 0);
    let Some(&first) = bytes.get(start) else {
        return Err(JsonError::InvalidJson);
    };
    if first != b'{' {
        let (end, _) = scan_json_value(bytes, start, 0).ok_or(JsonError::InvalidJson)?;
        if skip_ws(bytes, end) != bytes.len() {
            return Err(JsonError::InvalidJson);
        }
        return Err(JsonError::NotAnObject);
    }

    let mut obj = JsonObject {
        src: input,
        inline: [JsonFieldSpan::default(); INLINE_JSON_FIELDS],
        inline_len: 0,
        spill: Vec::new(),
    };
    let mut i = skip_ws(bytes, start + 1);
    if bytes.get(i) == Some(&b'}') {
        if skip_ws(bytes, i + 1) != bytes.len() {
            return Err(JsonError::InvalidJson);
        }
        return Ok(obj);
    }
    loop {
        let key_raw_start = i;
        let (key_raw_end, key_has_escape) =
            scan_json_string(bytes, key_raw_start).ok_or(JsonError::InvalidJson)?;
        i = skip_ws(bytes, key_raw_end);
        if bytes.get(i) != Some(&b':') {
            return Err(JsonError::InvalidJson);
        }
        let val_start = skip_ws(bytes, i + 1);
        let (val_end, val_has_escape) =
            scan_json_value(bytes, val_start, 1).ok_or(JsonError::InvalidJson)?;
        let span = JsonFieldSpan {
            key_raw_start: key_raw_start as u32,
            key_raw_end: key_raw_end as u32,
            val_start: val_start as u32,
            val_end: val_end as u32,
            flags: (u8::from(key_has_escape) * KEY_HAS_ESCAPE)
                | (u8::from(val_has_escape) * VAL_HAS_ESCAPE),
        };
        if obj.spill.is_empty() && obj.inline_len < INLINE_JSON_FIELDS {
            obj.inline[obj.inline_len] = span;
            obj.inline_len += 1;
        } else {
            obj.spill.push(span);
        }
        i = skip_ws(bytes, val_end);
        match bytes.get(i) {
            Some(&b',') => i = skip_ws(bytes, i + 1),
            Some(&b'}') => {
                if skip_ws(bytes, i + 1) != bytes.len() {
                    return Err(JsonError::InvalidJson);
                }
                return Ok(obj);
            }
            _ => return Err(JsonError::InvalidJson),
        }
    }
}

impl<'a> JsonObject<'a> {
    #[inline]
    fn find_field(&self, field: &str) -> Option<JsonFieldSpan> {
        for span in self.spill.iter().rev() {
            let raw_k = &self.src[span.key_raw_start as usize..span.key_raw_end as usize];
            if json_string_equals(raw_k, span.key_has_escape(), field) {
                return Some(*span);
            }
        }
        for span in self.inline[..self.inline_len].iter().rev() {
            let raw_k = &self.src[span.key_raw_start as usize..span.key_raw_end as usize];
            if json_string_equals(raw_k, span.key_has_escape(), field) {
                return Some(*span);
            }
        }
        None
    }

    /// Number of top-level key/value entries indexed in this JSON object.
    #[inline]
    pub fn len(&self) -> usize {
        self.inline_len + self.spill.len()
    }

    /// Returns `true` when the JSON object has no fields (`{}`).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.spill.is_empty()
    }

    /// Returns `true` if top-level `field` is present (with any JSON value, including `null`).
    #[inline]
    pub fn contains_key(&self, field: &str) -> bool {
        self.find_field(field).is_some()
    }

    /// Returns the raw validated JSON value slice for `field` (last-key-wins).
    #[inline]
    pub fn get_raw(&self, field: &str) -> Option<&'a str> {
        self.find_field(field)
            .map(|s| &self.src[s.val_start as usize..s.val_end as usize])
    }

    /// Reads `field` as a JSON string, borrowing directly when unescaped.
    ///
    /// Returns `None` when absent, `Some(Ok(s))` when a string, or `Some(Err(()))` when present
    /// with a non-string JSON type.
    #[inline]
    pub fn get_str(&self, field: &str) -> Option<Result<Cow<'a, str>, ()>> {
        let span = self.find_field(field)?;
        let raw = &self.src[span.val_start as usize..span.val_end as usize];
        if raw.as_bytes().first() != Some(&b'"') {
            return Some(Err(()));
        }
        Some(Ok(decode_json_string_cow(raw, span.val_has_escape())))
    }

    /// Reads `field` as a JSON string, borrowing from `self` when unescaped or decoding into
    /// reusable `scratch` with zero heap allocation once warmed.
    #[inline]
    pub fn get_str_into<'b>(
        &'b self,
        field: &str,
        scratch: &'b mut String,
    ) -> Option<Result<&'b str, ()>>
    where
        'a: 'b,
    {
        let span = self.find_field(field)?;
        let raw = &self.src[span.val_start as usize..span.val_end as usize];
        if raw.as_bytes().first() != Some(&b'"') {
            return Some(Err(()));
        }
        if !span.val_has_escape() {
            return Some(Ok(&raw[1..raw.len() - 1]));
        }
        scratch.clear();
        append_unescaped_json_string_into(raw, scratch);
        Some(Ok(scratch.as_str()))
    }

    /// Reads `field` as a strict unsigned JSON integer (`u64`), matching `serde_json::Value::as_u64`.
    #[inline]
    pub fn get_u64(&self, field: &str) -> Option<Result<u64, ()>> {
        let span = self.find_field(field)?;
        let raw = &self.src[span.val_start as usize..span.val_end as usize];
        let bytes = raw.as_bytes();
        if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
            return Some(Err(()));
        }
        let mut val = 0u64;
        for &b in bytes {
            val = match val
                .checked_mul(10)
                .and_then(|v| v.checked_add(u64::from(b - b'0')))
            {
                Some(v) => v,
                None => return Some(Err(())),
            };
        }
        Some(Ok(val))
    }

    /// Reads `field` as a strict JSON boolean (`true` or `false`).
    #[inline]
    pub fn get_bool(&self, field: &str) -> Option<Result<bool, ()>> {
        let span = self.find_field(field)?;
        let raw = &self.src[span.val_start as usize..span.val_end as usize];
        match raw {
            "true" => Some(Ok(true)),
            "false" => Some(Ok(false)),
            _ => Some(Err(())),
        }
    }

    /// Visits every string element of array field `field` in document order.
    ///
    /// Returns `Ok(false)` if `field` is absent, `Ok(true)` if present and every element was a
    /// string, or an error if `field` is not an array or contains any non-string element.
    pub fn visit_string_array(
        &self,
        field: &str,
        mut visit: impl FnMut(Cow<'a, str>),
    ) -> Result<bool, JsonArrayVisitError> {
        let Some(span) = self.find_field(field) else {
            return Ok(false);
        };
        let raw = &self.src[span.val_start as usize..span.val_end as usize];
        let bytes = raw.as_bytes();
        if bytes.first() != Some(&b'[') {
            return Err(JsonArrayVisitError::NotAnArray);
        }
        let mut i = skip_ws(bytes, 1);
        if bytes.get(i) == Some(&b']') {
            return Ok(true);
        }
        loop {
            let (end, has_escape) =
                scan_json_string(bytes, i).ok_or(JsonArrayVisitError::NonStringElement)?;
            visit(decode_json_string_cow(&raw[i..end], has_escape));
            i = skip_ws(bytes, end);
            match bytes.get(i) {
                Some(&b',') => i = skip_ws(bytes, i + 1),
                Some(&b']') => return Ok(true),
                _ => return Err(JsonArrayVisitError::NotAnArray),
            }
        }
    }

    /// Visits every `(key, Option<string>)` entry of an object field (such as `source.patch`'s
    /// `"files"` map), enforcing that every value is either a JSON string or `null`.
    pub fn visit_patch_files_object(
        &self,
        field: &str,
        mut visit: impl FnMut(Cow<'a, str>, Option<Cow<'a, str>>),
    ) -> Result<usize, JsonPatchFilesError<'a>> {
        let Some(span) = self.find_field(field) else {
            return Err(JsonPatchFilesError::NotAnObject);
        };
        let raw = &self.src[span.val_start as usize..span.val_end as usize];
        let bytes = raw.as_bytes();
        if bytes.first() != Some(&b'{') {
            return Err(JsonPatchFilesError::NotAnObject);
        }
        let mut i = skip_ws(bytes, 1);
        if bytes.get(i) == Some(&b'}') {
            return Ok(0);
        }
        let mut count = 0usize;
        loop {
            let k_start = i;
            let (k_end, k_esc) =
                scan_json_string(bytes, k_start).ok_or(JsonPatchFilesError::NotAnObject)?;
            let key = decode_json_string_cow(&raw[k_start..k_end], k_esc);
            i = skip_ws(bytes, k_end);
            if bytes.get(i) != Some(&b':') {
                return Err(JsonPatchFilesError::NotAnObject);
            }
            let v_start = skip_ws(bytes, i + 1);
            let v_end = match bytes.get(v_start) {
                Some(&b'n') if bytes.get(v_start..v_start + 4) == Some(b"null") => {
                    visit(key, None);
                    v_start + 4
                }
                Some(&b'"') => {
                    let (end, v_esc) =
                        scan_json_string(bytes, v_start).ok_or(JsonPatchFilesError::NotAnObject)?;
                    visit(key, Some(decode_json_string_cow(&raw[v_start..end], v_esc)));
                    end
                }
                _ => return Err(JsonPatchFilesError::InvalidValue { key }),
            };
            count += 1;
            i = skip_ws(bytes, v_end);
            match bytes.get(i) {
                Some(&b',') => i = skip_ws(bytes, i + 1),
                Some(&b'}') => return Ok(count),
                _ => return Err(JsonPatchFilesError::NotAnObject),
            }
        }
    }

    /// Appends this JSON object into `out` without clearing `out`, stripping any top-level
    /// `"source_sha256"` field and appending the authoritative `"source_sha256"` hex digest if
    /// provided.
    pub fn append_with_source_sha256_into(
        &self,
        authoritative_src: Option<&[u8; 32]>,
        out: &mut String,
    ) {
        out.reserve(self.src.len() + if authoritative_src.is_some() { 84 } else { 2 });
        out.push('{');
        let mut first = true;
        for span in self.inline[..self.inline_len]
            .iter()
            .chain(self.spill.iter())
        {
            let raw_k = &self.src[span.key_raw_start as usize..span.key_raw_end as usize];
            if json_string_equals(raw_k, span.key_has_escape(), "source_sha256") {
                continue;
            }
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str(raw_k);
            out.push(':');
            out.push_str(&self.src[span.val_start as usize..span.val_end as usize]);
        }
        if let Some(src) = authoritative_src {
            if !first {
                out.push(',');
            }
            out.push_str("\"source_sha256\":\"");
            write_hex32_lower_into(out, src);
            out.push('"');
        }
        out.push('}');
    }

    /// Clears `out` and writes this JSON object with any top-level `"source_sha256"` replaced by
    /// `authoritative_src`.
    #[inline]
    pub fn write_with_source_sha256_into(
        &self,
        authoritative_src: Option<&[u8; 32]>,
        out: &mut String,
    ) {
        out.clear();
        self.append_with_source_sha256_into(authoritative_src, out);
    }
}

/// Zero-DOM parsed view of an `/apps/install` JSON request payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstallerRequestSpec<'a> {
    /// Requested Arch/AUR package name.
    pub package: Cow<'a, str>,
    /// Optional raw source selector (`"official"`, `"aur"`, etc.).
    pub source: Option<Cow<'a, str>>,
    /// Optional non-empty target container profile ID.
    pub target_container: Option<Cow<'a, str>>,
    /// Enable network access in a new container (default `true`).
    pub web: bool,
    /// Enable GPU acceleration in a new container (default `true`).
    pub gpu: bool,
    /// Enable audio in a new container (default `true`).
    pub audio: bool,
    /// Enable persistent home volume in a new container (default `true`).
    pub persistent_home: bool,
    /// Enable automatic clipboard sync (default `false`).
    pub auto_clipboard: bool,
}

/// Parses an `/apps/install` JSON payload without building a `serde_json::Value` DOM, preserving
/// exact validation and default semantics.
pub fn parse_installer_request_json(
    payload: &str,
) -> Result<InstallerRequestSpec<'_>, &'static str> {
    let obj = match parse_json_object(payload) {
        Ok(obj) => obj,
        Err(JsonError::InvalidJson) => return Err("invalid JSON"),
        Err(JsonError::NotAnObject) => return Err("missing package name"),
    };
    let package = match obj.get_str("package") {
        Some(Ok(pkg)) => pkg,
        _ => return Err("missing package name"),
    };
    let source = match obj.get_str("source") {
        Some(Ok(src)) => Some(src),
        _ => None,
    };
    let target_container = match obj.get_str("target_container") {
        Some(Ok(t)) if !t.is_empty() => Some(t),
        _ => None,
    };
    let bool_or = |field: &str, default: bool| match obj.get_bool(field) {
        Some(Ok(v)) => v,
        _ => default,
    };
    Ok(InstallerRequestSpec {
        package,
        source,
        target_container,
        web: bool_or("web", true),
        gpu: bool_or("gpu", true),
        audio: bool_or("audio", true),
        persistent_home: bool_or("persistent_home", true),
        auto_clipboard: bool_or("auto_clipboard", false),
    })
}

// ============================================================================
// 2. `dev_loop.rs` Zero-Alloc JSON & Detail Streamers
// ============================================================================

/// Borrowed inputs for formatting `GET /dev/status`.
#[derive(Clone, Copy, Debug)]
pub struct DevStatusJsonView<'a> {
    /// Error message when durable receipt storage is suspended fail-closed.
    pub store_error: Option<&'a str>,
    /// Whether `DevLedger::verify_chain()` succeeded.
    pub chain_valid: bool,
    /// Current SHA-256 chain head digest.
    pub chain_head_hash: &'a [u8; 32],
    /// Chain anchor receipt ID.
    pub chain_anchor_id: u64,
    /// Durable ledger generation counter.
    pub generation: u64,
    /// Active ESP storage bank (`0` or `1`), if any.
    pub active_bank: Option<usize>,
    /// Number of stored receipts.
    pub receipts_count: usize,
    /// Number of immutable source snapshots in memory.
    pub snapshots_count: usize,
    /// Whether a `build.submit` job is active.
    pub build_busy: bool,
    /// Whether a `test.run` job is active.
    pub test_busy: bool,
    /// Bytes currently allocated to isolated worker processes.
    pub allocated_bytes: usize,
    /// Current user-authorized autonomy policy.
    pub policy: AutonomyPolicy,
}

/// Appends the `GET /dev/status` JSON line into `out` without clearing `out`.
pub fn append_dev_status_json_into(out: &mut String, view: &DevStatusJsonView<'_>) {
    out.reserve(512 + view.store_error.map_or(0, str::len));
    out.push_str("{\"ok\":true,\"store_available\":");
    out.push_str(if view.store_error.is_none() {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"store_error\":");
    match view.store_error {
        Some(err) => {
            out.push('"');
            push_json_escape_loose(out, err);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"chain_valid\":");
    out.push_str(if view.chain_valid { "true" } else { "false" });
    out.push_str(",\"chain_head_hash\":\"");
    write_hex32_lower_into(out, view.chain_head_hash);
    out.push_str("\",\"chain_anchor_id\":");
    push_u64_dec(out, view.chain_anchor_id);
    out.push_str(",\"generation\":");
    push_u64_dec(out, view.generation);
    out.push_str(",\"active_bank\":");
    match view.active_bank {
        Some(b) => push_u64_dec(out, b as u64),
        None => out.push_str("null"),
    }
    out.push_str(",\"receipts_count\":");
    push_u64_dec(out, view.receipts_count as u64);
    out.push_str(",\"snapshots_count\":");
    push_u64_dec(out, view.snapshots_count as u64);
    out.push_str(",\"build_busy\":");
    out.push_str(if view.build_busy { "true" } else { "false" });
    out.push_str(",\"test_busy\":");
    out.push_str(if view.test_busy { "true" } else { "false" });
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, view.allocated_bytes as u64);
    out.push_str(",\"policy\":");
    write_autonomy_policy_json_into(out, view.policy);
    out.push_str("}\n");
}

/// Clears `out` and writes the `GET /dev/status` JSON line.
#[inline]
pub fn write_dev_status_json_into(out: &mut String, view: &DevStatusJsonView<'_>) {
    out.clear();
    append_dev_status_json_into(out, view);
}

/// Borrowed inputs for formatting `GET /dev/receipts`.
#[derive(Clone, Copy, Debug)]
pub struct DevReceiptsJsonView<'a> {
    /// Whether `DevLedger::verify_chain()` succeeded.
    pub chain_valid: bool,
    /// Chain anchor receipt ID.
    pub chain_anchor_id: u64,
    /// Chain anchor SHA-256 digest.
    pub chain_anchor_hash: &'a [u8; 32],
    /// Current SHA-256 chain head digest.
    pub chain_head_hash: &'a [u8; 32],
    /// Durable ledger generation counter.
    pub generation: u64,
    /// Ordered slice of persisted receipts.
    pub receipts: &'a [DevReceipt],
}

/// Appends the `GET /dev/receipts` JSON line into `out` without clearing `out`.
pub fn append_dev_receipts_json_into(out: &mut String, view: &DevReceiptsJsonView<'_>) {
    out.reserve(256 + view.receipts.len() * 512);
    out.push_str("{\"ok\":true,\"chain_valid\":");
    out.push_str(if view.chain_valid { "true" } else { "false" });
    out.push_str(",\"chain_anchor_id\":");
    push_u64_dec(out, view.chain_anchor_id);
    out.push_str(",\"chain_anchor_hash\":\"");
    write_hex32_lower_into(out, view.chain_anchor_hash);
    out.push_str("\",\"chain_head_hash\":\"");
    write_hex32_lower_into(out, view.chain_head_hash);
    out.push_str("\",\"generation\":");
    push_u64_dec(out, view.generation);
    out.push_str(",\"receipts\":[");
    for (i, r) in view.receipts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_dev_receipt_json_into(out, r);
    }
    out.push_str("]}\n");
}

/// Clears `out` and writes the `GET /dev/receipts` JSON line.
#[inline]
pub fn write_dev_receipts_json_into(out: &mut String, view: &DevReceiptsJsonView<'_>) {
    out.clear();
    append_dev_receipts_json_into(out, view);
}

/// Borrowed PCI device entry for `hardware.inspect` JSON formatting.
#[derive(Clone, Copy, Debug)]
pub struct DevPciDeviceView<'a> {
    /// PCI bus number.
    pub bus: u8,
    /// PCI device number.
    pub dev: u8,
    /// PCI function number.
    pub func: u8,
    /// PCI vendor ID.
    pub vendor: u16,
    /// PCI device ID.
    pub device: u16,
    /// PCI base class code.
    pub class: u8,
    /// PCI subclass code.
    pub subclass: u8,
    /// PCI programming interface.
    pub prog_if: u8,
    /// Human-readable PCI class name.
    pub class_name: &'a str,
}

/// Borrowed USB device entry for `hardware.inspect` JSON formatting.
#[derive(Clone, Copy, Debug)]
pub struct DevUsbDeviceView {
    /// USB vendor ID.
    pub vendor: u16,
    /// USB product ID.
    pub product: u16,
    /// Root hub port number.
    pub port: u8,
    /// Negotiated USB speed code.
    pub speed: u8,
    /// USB device class.
    pub dev_class: u8,
    /// USB device subclass.
    pub dev_subclass: u8,
    /// USB device protocol.
    pub dev_proto: u8,
}

/// Borrowed mediated generic USB interface entry for `hardware.inspect` JSON formatting.
#[derive(Clone, Copy, Debug)]
pub struct DevMediatedUsbView {
    /// Kernel-assigned USB interface instance ID.
    pub instance_id: u64,
    /// USB vendor ID.
    pub vendor_id: u16,
    /// USB product ID.
    pub product_id: u16,
    /// USB interface number.
    pub interface: u8,
    /// USB interface class.
    pub class: u8,
    /// USB interface subclass.
    pub subclass: u8,
    /// USB interface protocol.
    pub protocol: u8,
}

/// Scalar header fields for `hardware.inspect` JSON formatting.
#[derive(Clone, Copy, Debug)]
pub struct DevHardwareInspectHeader<'a> {
    /// Durable kernel receipt ID recorded for the inspection.
    pub receipt_id: u64,
    /// Whether IOMMU hardware is present.
    pub iommu_hw_present: bool,
    /// Whether PCI DMA isolation is active via the IOMMU.
    pub iommu_pci_isolatable: bool,
    /// Active kernel boot slot label (e.g., `"slot_a"`).
    pub active_boot_slot: &'a str,
}

/// Appends the `hardware.inspect` JSON response line into `out` without clearing `out`.
pub fn append_dev_hardware_inspect_json_into<'a, P, U, M>(
    out: &mut String,
    header: &DevHardwareInspectHeader<'_>,
    pci: P,
    usb: U,
    mediated_usb: M,
) where
    P: IntoIterator<Item = DevPciDeviceView<'a>>,
    U: IntoIterator<Item = DevUsbDeviceView>,
    M: IntoIterator<Item = DevMediatedUsbView>,
{
    let pci_iter = pci.into_iter();
    let usb_iter = usb.into_iter();
    let med_iter = mediated_usb.into_iter();
    out.reserve(
        256 + header.active_boot_slot.len()
            + pci_iter.size_hint().0 * 112
            + usb_iter.size_hint().0 * 88
            + med_iter.size_hint().0 * 96,
    );
    out.push_str("{\"ok\":true,\"op\":\"hardware.inspect\",\"receipt_id\":");
    push_u64_dec(out, header.receipt_id);
    out.push_str(",\"receipt_persisted\":true,\"iommu_hw_present\":");
    out.push_str(if header.iommu_hw_present {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"iommu_pci_isolatable\":");
    out.push_str(if header.iommu_pci_isolatable {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"active_boot_slot\":\"");
    out.push_str(header.active_boot_slot);
    out.push_str("\",\"pci\":[");
    for (i, d) in pci_iter.enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"bdf\":\"");
        push_hex_u8(out, d.bus);
        out.push(':');
        push_hex_u8(out, d.dev);
        out.push('.');
        push_u64_dec(out, u64::from(d.func));
        out.push_str("\",\"id\":\"");
        push_hex_u16(out, d.vendor);
        out.push(':');
        push_hex_u16(out, d.device);
        out.push_str("\",\"class\":\"");
        push_hex_u8(out, d.class);
        out.push(':');
        push_hex_u8(out, d.subclass);
        out.push(':');
        push_hex_u8(out, d.prog_if);
        out.push_str("\",\"name\":\"");
        push_json_escape_loose(out, d.class_name);
        out.push_str("\"}");
    }
    out.push_str("],\"usb\":[");
    for (i, u) in usb_iter.enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":\"");
        push_hex_u16(out, u.vendor);
        out.push(':');
        push_hex_u16(out, u.product);
        out.push_str("\",\"port\":");
        push_u64_dec(out, u64::from(u.port));
        out.push_str(",\"speed\":");
        push_u64_dec(out, u64::from(u.speed));
        out.push_str(",\"class\":\"");
        push_hex_u8(out, u.dev_class);
        out.push(':');
        push_hex_u8(out, u.dev_subclass);
        out.push(':');
        push_hex_u8(out, u.dev_proto);
        out.push_str("\"}");
    }
    out.push_str("],\"mediated_usb\":[");
    for (i, g) in med_iter.enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"instance_id\":");
        push_u64_dec(out, g.instance_id);
        out.push_str(",\"id\":\"");
        push_hex_u16(out, g.vendor_id);
        out.push(':');
        push_hex_u16(out, g.product_id);
        out.push_str("\",\"iface\":");
        push_u64_dec(out, u64::from(g.interface));
        out.push_str(",\"class\":\"");
        push_hex_u8(out, g.class);
        out.push(':');
        push_hex_u8(out, g.subclass);
        out.push(':');
        push_hex_u8(out, g.protocol);
        out.push_str("\"}");
    }
    out.push_str("]}\n");
}

/// Clears `out` and writes the `hardware.inspect` JSON response line.
#[inline]
pub fn write_dev_hardware_inspect_json_into<'a, P, U, M>(
    out: &mut String,
    header: &DevHardwareInspectHeader<'_>,
    pci: P,
    usb: U,
    mediated_usb: M,
) where
    P: IntoIterator<Item = DevPciDeviceView<'a>>,
    U: IntoIterator<Item = DevUsbDeviceView>,
    M: IntoIterator<Item = DevMediatedUsbView>,
{
    out.clear();
    append_dev_hardware_inspect_json_into(out, header, pci, usb, mediated_usb);
}

/// Borrowed snapshot search hit for `source.search` JSON formatting.
#[derive(Clone, Copy, Debug)]
pub struct DevSnapshotHitView<'a> {
    /// Snapshot identifier.
    pub snapshot_id: u64,
    /// Relative file path inside the snapshot.
    pub path: &'a str,
    /// 1-based line number of the match.
    pub line: usize,
    /// Matched line excerpt.
    pub excerpt: &'a str,
}

/// Borrowed offline documentation hit for `source.search` JSON formatting.
#[derive(Clone, Copy, Debug)]
pub struct DevDocHitView<'a> {
    /// ZIM archive filename.
    pub archive: &'a str,
    /// Document display title.
    pub title: &'a str,
    /// Document path inside the archive.
    pub path: &'a str,
}

/// Appends the `source.search` JSON response line into `out` without clearing `out`.
pub fn append_dev_source_search_json_into<'a, S, D>(
    out: &mut String,
    receipt_id: u64,
    query: &str,
    snapshot_hits: S,
    doc_hits: D,
) where
    S: IntoIterator<Item = DevSnapshotHitView<'a>>,
    D: IntoIterator<Item = DevDocHitView<'a>>,
{
    let snap_iter = snapshot_hits.into_iter();
    let doc_iter = doc_hits.into_iter();
    out.reserve(192 + query.len() + snap_iter.size_hint().0 * 140 + doc_iter.size_hint().0 * 120);
    out.push_str("{\"ok\":true,\"op\":\"source.search\",\"receipt_id\":");
    push_u64_dec(out, receipt_id);
    out.push_str(",\"receipt_persisted\":true,\"query\":\"");
    push_json_escape_loose(out, query);
    out.push_str("\",\"snapshot_hits\":[");
    for (i, h) in snap_iter.enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"snapshot_id\":");
        push_u64_dec(out, h.snapshot_id);
        out.push_str(",\"path\":\"");
        push_json_escape_loose(out, h.path);
        out.push_str("\",\"line\":");
        push_u64_dec(out, h.line as u64);
        out.push_str(",\"excerpt\":\"");
        push_json_escape_loose(out, h.excerpt);
        out.push_str("\"}");
    }
    out.push_str("],\"doc_hits\":[");
    for (i, h) in doc_iter.enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"archive\":\"");
        push_json_escape_loose(out, h.archive);
        out.push_str("\",\"title\":\"");
        push_json_escape_loose(out, h.title);
        out.push_str("\",\"path\":\"");
        push_json_escape_loose(out, h.path);
        out.push_str("\"}");
    }
    out.push_str("]}\n");
}

/// Clears `out` and writes the `source.search` JSON response line.
#[inline]
pub fn write_dev_source_search_json_into<'a, S, D>(
    out: &mut String,
    receipt_id: u64,
    query: &str,
    snapshot_hits: S,
    doc_hits: D,
) where
    S: IntoIterator<Item = DevSnapshotHitView<'a>>,
    D: IntoIterator<Item = DevDocHitView<'a>>,
{
    out.clear();
    append_dev_source_search_json_into(out, receipt_id, query, snapshot_hits, doc_hits);
}

/// Appends the `source.patch` JSON response line into `out` without clearing `out`.
pub fn append_dev_source_patch_json_into<'a, F>(
    out: &mut String,
    receipt_id: u64,
    snapshot_id: u64,
    parent_id: Option<u64>,
    source_sha256: &[u8; 32],
    files: F,
) where
    F: IntoIterator<Item = &'a str>,
{
    let file_iter = files.into_iter();
    out.reserve(224 + file_iter.size_hint().0 * 32);
    out.push_str("{\"ok\":true,\"op\":\"source.patch\",\"receipt_id\":");
    push_u64_dec(out, receipt_id);
    out.push_str(",\"receipt_persisted\":true,\"snapshot_id\":");
    push_u64_dec(out, snapshot_id);
    out.push_str(",\"parent_id\":");
    match parent_id {
        Some(p) => push_u64_dec(out, p),
        None => out.push_str("null"),
    }
    out.push_str(",\"source_sha256\":\"");
    write_hex32_lower_into(out, source_sha256);
    out.push_str("\",\"files\":[");
    for (i, k) in file_iter.enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        push_json_escape_loose(out, k);
        out.push('"');
    }
    out.push_str("]}\n");
}

/// Clears `out` and writes the `source.patch` JSON response line.
#[inline]
pub fn write_dev_source_patch_json_into<'a, F>(
    out: &mut String,
    receipt_id: u64,
    snapshot_id: u64,
    parent_id: Option<u64>,
    source_sha256: &[u8; 32],
    files: F,
) where
    F: IntoIterator<Item = &'a str>,
{
    out.clear();
    append_dev_source_patch_json_into(
        out,
        receipt_id,
        snapshot_id,
        parent_id,
        source_sha256,
        files,
    );
}

/// Appends `"{kind} {id} cancelled"` into `out` without clearing `out`.
#[inline]
pub fn append_dev_cancel_detail_into(out: &mut String, kind: &str, id: u64) {
    out.reserve(kind.len() + 31);
    out.push_str(kind);
    out.push(' ');
    push_u64_dec(out, id);
    out.push_str(" cancelled");
}

/// Clears `out` and writes `"{kind} {id} cancelled"`.
#[inline]
pub fn write_dev_cancel_detail_into(out: &mut String, kind: &str, id: u64) {
    out.clear();
    append_dev_cancel_detail_into(out, kind, id);
}

/// Appends `"field '{field}': {reason}"` into `out` without clearing `out`.
#[inline]
pub fn append_dev_field_colon_err_into(out: &mut String, field: &str, reason: &str) {
    out.reserve(10 + field.len() + reason.len());
    out.push_str("field '");
    out.push_str(field);
    out.push_str("': ");
    out.push_str(reason);
}

/// Clears `out` and writes `"field '{field}': {reason}"`.
#[inline]
pub fn write_dev_field_colon_err_into(out: &mut String, field: &str, reason: &str) {
    out.clear();
    append_dev_field_colon_err_into(out, field, reason);
}

// ============================================================================
// 3. `app_registry.rs` Single-Pass Steam ACF Extractor & Static Native IDs
// ============================================================================

/// Returns the static `"native_<id>"` registry identifier for a built-in boot application without
/// runtime string formatting.
#[inline]
pub const fn native_builtin_app_id(app: BuiltinBootApp) -> &'static str {
    match app {
        BuiltinBootApp::Chat => "native_chat",
        BuiltinBootApp::Kiwix => "native_kiwix",
        BuiltinBootApp::Files => "native_files",
        BuiltinBootApp::Editor => "native_editor",
        BuiltinBootApp::Web => "native_web",
        BuiltinBootApp::Models => "native_models",
        BuiltinBootApp::Triage => "native_triage",
        BuiltinBootApp::Terminal => "native_terminal",
        BuiltinBootApp::ComposeApp => "native_compose",
        BuiltinBootApp::CranVr => "native_cranvr",
        BuiltinBootApp::Installer => "native_installer",
    }
}

#[inline]
fn find_byte_from(bytes: &[u8], start: usize, needle: u8) -> Option<usize> {
    bytes
        .get(start..)?
        .iter()
        .position(|&b| b == needle)
        .map(|p| start + p)
}

/// Extracts both `"name"` and `"installdir"` from raw Steam `.acf` VDF manifest bytes in a single
/// linear scan without converting the whole manifest through `String::from_utf8_lossy`.
///
/// Matches `parse_vdf_value_borrowed` line splitting and ASCII case-insensitive key rules.
/// Returns `true` when both fields were found and written into `name_out` and `install_dir_out`.
pub fn extract_steam_acf_fields_into(
    bytes: &[u8],
    name_out: &mut String,
    install_dir_out: &mut String,
) -> bool {
    name_out.clear();
    install_dir_out.clear();
    let mut name_slice: Option<&[u8]> = None;
    let mut dir_slice: Option<&[u8]> = None;
    let mut pos = 0usize;
    while pos < bytes.len() {
        let nl = find_byte_from(bytes, pos, b'\n').unwrap_or(bytes.len());
        let mut line = &bytes[pos..nl];
        if line.last() == Some(&b'\r') {
            line = &line[..line.len() - 1];
        }
        pos = nl.saturating_add(1);
        if let Some(q1) = find_byte_from(line, 0, b'"')
            && let Some(q2) = find_byte_from(line, q1 + 1, b'"')
            && let Some(q3) = find_byte_from(line, q2 + 1, b'"')
            && let Some(q4) = find_byte_from(line, q3 + 1, b'"')
        {
            let key = &line[q1 + 1..q2];
            let val = &line[q3 + 1..q4];
            if name_slice.is_none() && key.eq_ignore_ascii_case(b"name") {
                name_slice = Some(val);
            } else if dir_slice.is_none() && key.eq_ignore_ascii_case(b"installdir") {
                dir_slice = Some(val);
            }
            if name_slice.is_some() && dir_slice.is_some() {
                break;
            }
        }
    }
    let (Some(name), Some(dir)) = (name_slice, dir_slice) else {
        return false;
    };
    name_out.reserve(name.len());
    zim_core::push_utf8_lossy(name_out, name);
    install_dir_out.reserve(dir.len());
    zim_core::push_utf8_lossy(install_dir_out, dir);
    true
}

// ============================================================================
// 4. `launcher.rs` Zero-Alloc Grid/List Navigation & Query Mutation Hash
// ============================================================================

/// Directional navigation step matching `cranos_shell::launcher::Step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LauncherStep {
    /// Move selection left (previous tile or list item).
    Left,
    /// Move selection right (next tile or list item).
    Right,
    /// Move selection up one grid row (or previous list item).
    Up,
    /// Move selection down one grid row (or next list item).
    Down,
}

/// Computes the next selected index in a sectioned launcher icon grid without allocating items or
/// `Board` rows, matching `cranos_shell::launcher::Board::grid(&items).step(from, step)` exactly.
pub fn step_launcher_grid(
    section_counts: &[usize],
    columns: usize,
    from: Option<usize>,
    step: LauncherStep,
) -> Option<usize> {
    if columns == 0 {
        return None;
    }
    let mut total = 0usize;
    for &c in section_counts {
        total = total.checked_add(c)?;
    }
    if total == 0 {
        return None;
    }
    let Some(at) = from else {
        return Some(0);
    };
    if at >= total {
        return None;
    }
    let last = total - 1;
    match step {
        LauncherStep::Left => Some(at.saturating_sub(1)),
        LauncherStep::Right => Some((at + 1).min(last)),
        LauncherStep::Up | LauncherStep::Down => {
            let mut prev_row: Option<(usize, usize)> = None;
            let mut cur_row: Option<(usize, usize)> = None;
            let mut next_row: Option<(usize, usize)> = None;
            let mut sec_start = 0usize;
            for &count in section_counts {
                if count == 0 {
                    continue;
                }
                let sec_end = sec_start + count;
                let mut row_start = sec_start;
                while row_start < sec_end {
                    let row_end = (row_start + columns).min(sec_end);
                    if cur_row.is_some() {
                        next_row = Some((row_start, row_end));
                        break;
                    }
                    if at >= row_start && at < row_end {
                        cur_row = Some((row_start, row_end));
                    } else {
                        prev_row = Some((row_start, row_end));
                    }
                    row_start = row_end;
                }
                if next_row.is_some() {
                    break;
                }
                sec_start = sec_end;
            }
            let (cur_start, _) = cur_row?;
            let col = at - cur_start;
            let target = match step {
                LauncherStep::Up => prev_row,
                LauncherStep::Down => next_row,
                _ => None,
            };
            Some(target.map_or(at, |(start, end)| (start + col).min(end - 1)))
        }
    }
}

/// Computes the next selected index in a flat launcher search results list without allocation.
#[inline]
pub fn step_launcher_list(count: usize, from: Option<usize>, step: LauncherStep) -> Option<usize> {
    if count == 0 {
        return None;
    }
    let Some(at) = from else {
        return Some(0);
    };
    if at >= count {
        return None;
    }
    Some(match step {
        LauncherStep::Left | LauncherStep::Up => at.saturating_sub(1),
        LauncherStep::Right | LauncherStep::Down => (at + 1).min(count - 1),
    })
}

/// Computes a fast 64-bit FNV-1a digest over `bytes` for zero-alloc mutation detection.
#[inline]
pub fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

// ============================================================================
// 5. `interactive.rs` Zero-Alloc Draft Reuse & Zero-Copy Named Output Move
// ============================================================================

/// Assigns `value` into `slot`, reusing any existing `String` heap capacity when `Some`.
#[inline]
pub fn assign_opt_string_reusing_capacity(slot: &mut Option<String>, value: &str) {
    match slot {
        Some(existing) => {
            existing.clear();
            existing.push_str(value);
        }
        None => *slot = Some(String::from(value)),
    }
}

/// Validates and moves a named workspace output artifact out of `files` without cloning its bytes.
///
/// Enforces the exact same control-file rejection and error messages as
/// [`crate::builder::select_named_output`].
pub fn take_named_output_bytes(
    files: &mut Vec<(String, Vec<u8>)>,
    name: &str,
) -> Result<Vec<u8>, &'static str> {
    if crate::builder::is_control_output(name) {
        return Err("control file is not a build artifact");
    }
    let pos = files
        .iter()
        .position(|(path, _)| path == name)
        .ok_or("declared builder output missing")?;
    Ok(files.swap_remove(pos).1)
}

// ============================================================================
// 6. `zim.rs` Zero-Alloc Path Builders, Capacity Hints & Zero-Copy UTF-8 Borrow
// ============================================================================

/// Appends `"vol{vol_idx}:{rel_dir}"` into `out` without clearing `out`.
#[inline]
pub fn append_zim_ext4_dir_into(out: &mut String, vol_idx: usize, rel_dir: &str) {
    out.reserve(24 + rel_dir.len());
    out.push_str("vol");
    push_u64_dec(out, vol_idx as u64);
    out.push(':');
    out.push_str(rel_dir);
}

/// Clears `out` and writes `"vol{vol_idx}:{rel_dir}"`.
#[inline]
pub fn write_zim_ext4_dir_into(out: &mut String, vol_idx: usize, rel_dir: &str) {
    out.clear();
    append_zim_ext4_dir_into(out, vol_idx, rel_dir);
}

/// Appends `"vol{vol_idx}:/{name}"` (when `rel_dir == "/"`) or `"vol{vol_idx}:{rel_dir}/{name}"`
/// into `out` without clearing `out`.
#[inline]
pub fn append_zim_ext4_file_into(out: &mut String, vol_idx: usize, rel_dir: &str, name: &str) {
    out.reserve(26 + rel_dir.len() + name.len());
    out.push_str("vol");
    push_u64_dec(out, vol_idx as u64);
    if rel_dir == "/" {
        out.push_str(":/");
    } else {
        out.push(':');
        out.push_str(rel_dir);
        out.push('/');
    }
    out.push_str(name);
}

/// Clears `out` and writes the full ext4 volume file path for a `.zim` entry.
#[inline]
pub fn write_zim_ext4_file_into(out: &mut String, vol_idx: usize, rel_dir: &str, name: &str) {
    out.clear();
    append_zim_ext4_file_into(out, vol_idx, rel_dir, name);
}

/// Appends `"/ntfs{vol_idx}{sub}"` into `out` without clearing `out`.
#[inline]
pub fn append_zim_ntfs_dir_into(out: &mut String, vol_idx: usize, sub: &str) {
    out.reserve(26 + sub.len());
    out.push_str("/ntfs");
    push_u64_dec(out, vol_idx as u64);
    out.push_str(sub);
}

/// Clears `out` and writes `"/ntfs{vol_idx}{sub}"`.
#[inline]
pub fn write_zim_ntfs_dir_into(out: &mut String, vol_idx: usize, sub: &str) {
    out.clear();
    append_zim_ntfs_dir_into(out, vol_idx, sub);
}

/// Appends `"{trimmed_dir}/{name}"` into `out` without clearing `out`.
#[inline]
pub fn append_zim_ntfs_file_into(out: &mut String, trimmed_dir: &str, name: &str) {
    out.reserve(trimmed_dir.len() + 1 + name.len());
    out.push_str(trimmed_dir);
    out.push('/');
    out.push_str(name);
}

/// Clears `out` and writes `"{trimmed_dir}/{name}"`.
#[inline]
pub fn write_zim_ntfs_file_into(out: &mut String, trimmed_dir: &str, name: &str) {
    out.clear();
    append_zim_ntfs_file_into(out, trimmed_dir, name);
}

/// Appends `"/home/{user}{sub}"` into `out` without clearing `out`.
#[inline]
pub fn append_zim_home_sub_into(out: &mut String, user: &str, sub: &str) {
    out.reserve(6 + user.len() + sub.len());
    out.push_str("/home/");
    out.push_str(user);
    out.push_str(sub);
}

/// Clears `out` and writes `"/home/{user}{sub}"`.
#[inline]
pub fn write_zim_home_sub_into(out: &mut String, user: &str, sub: &str) {
    out.clear();
    append_zim_home_sub_into(out, user, sub);
}

/// Borrows `raw` as `&str` with zero allocation and zero copy when valid UTF-8, or decodes
/// lossily into reusable `scratch` only when invalid UTF-8 bytes are encountered.
#[inline]
pub fn borrow_or_decode_utf8_lossy<'a>(raw: &'a [u8], scratch: &'a mut String) -> &'a str {
    if let Ok(valid) = core::str::from_utf8(raw) {
        return valid;
    }
    scratch.clear();
    scratch.reserve(raw.len());
    zim_core::push_utf8_lossy(scratch, raw);
    scratch.as_str()
}

/// Pre-sizing hint (in bytes) for `zim::format_catalog_json` to avoid repeated reallocations.
#[inline]
pub const fn zim_catalog_json_capacity(archive_count: usize) -> usize {
    64 + archive_count.saturating_mul(320)
}

/// Pre-sizing hint (in bytes) for `zim::format_catalog_text` to avoid repeated reallocations.
#[inline]
pub const fn zim_catalog_text_capacity(archive_count: usize) -> usize {
    64 + archive_count.saturating_mul(192)
}

/// Pre-sizing hint (in bytes) for `zim::format_hits_json` to avoid repeated reallocations.
#[inline]
pub const fn zim_hits_json_capacity(
    query_len: usize,
    archive_len: usize,
    hit_count: usize,
) -> usize {
    128 + query_len
        .saturating_add(archive_len)
        .saturating_add(hit_count.saturating_mul(192))
}

/// Pre-sizing hint (in bytes) for `zim::format_hits_text` to avoid repeated reallocations.
#[inline]
pub const fn zim_hits_text_capacity(
    query_len: usize,
    archive_len: usize,
    hit_count: usize,
) -> usize {
    96 + query_len
        .saturating_add(archive_len)
        .saturating_add(hit_count.saturating_mul(128))
}

/// Pre-sizing hint (in bytes) for `zim::format_article_json` to avoid repeated reallocations.
#[inline]
pub const fn zim_article_json_capacity(
    archive_len: usize,
    path_len: usize,
    title_len: usize,
    mime_len: usize,
    content_len: usize,
) -> usize {
    192 + archive_len
        .saturating_add(path_len)
        .saturating_add(title_len)
        .saturating_add(mime_len)
        .saturating_add(content_len)
        .saturating_add(content_len >> 3)
}
