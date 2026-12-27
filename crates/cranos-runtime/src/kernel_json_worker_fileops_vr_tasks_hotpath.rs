#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]`, zero-DOM RFC 8259 JSON parsers, streamers, and 60 Hz task helpers for
//! `worker.rs`, `toolchain.rs`, `file_ops.rs`, `vr_menu.rs`, `cranpose_services_host.rs`, and
//! `tasks.rs`.
//!
//! Replaces `serde_json::Value` DOM trees (`BTreeMap` + heap `Value` nodes) with single-pass
//! zero-allocation RFC 8259 scanning and prefix-preserving JSON writers.

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::file_ops::Place;
use crate::openai_sse::{push_json_escape_strict, push_u64_dec};
use crate::service::valid_filename;
use crate::toolchain::{Id as ToolchainId, digest as toolchain_digest};
use crate::worker::{DEFAULT_MEMORY_LIMIT, is_valid_rel_path};

/// Maximum JSON container nesting depth accepted by the strict RFC 8259 scanner.
pub const MAX_JSON_DEPTH: usize = 64;

/// Default worker execution time budget in nanoseconds (`15 s`).
pub const DEFAULT_WORKER_TIME_BUDGET_NS: u64 = 15_000_000_000;

/// Strict RFC 8259 JSON scan and parse error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonError {
    /// Input ended before the JSON token or container closed.
    UnexpectedEof,
    /// Non-whitespace bytes appeared after the root JSON value.
    TrailingData,
    /// Unexpected byte or malformed structural token.
    InvalidSyntax,
    /// Unterminated string or unescaped ASCII control character (`< 0x20`).
    InvalidString,
    /// Unknown backslash escape or invalid `\uXXXX` hexadecimal sequence.
    InvalidEscape,
    /// Unpaired UTF-16 high or low surrogate escape (`\uD800`..=`\uDFFF`).
    InvalidSurrogate,
    /// Number token violates RFC 8259 grammar (leading zero, missing digits, etc.).
    InvalidNumber,
    /// Object/array nesting exceeded [`MAX_JSON_DEPTH`].
    MaxDepthExceeded,
    /// Input bytes are not valid UTF-8.
    InvalidUtf8,
    /// Root JSON value was not an object where an object is required.
    ExpectedObject,
    /// Object member value was not a JSON string where a string is required.
    ExpectedString,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RawJsonStr<'a> {
    inner: &'a str,
    escaped: bool,
}

impl<'a> RawJsonStr<'a> {
    #[inline]
    fn eq_decoded(self, target: &str) -> bool {
        if !self.escaped {
            return self.inner == target;
        }
        decoded_str_eq(self.inner, target)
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

    #[inline]
    fn decode_into(self, out: &mut String) {
        out.clear();
        if !self.escaped {
            out.push_str(self.inner);
        } else {
            decode_escaped_into(self.inner, out);
        }
    }

    #[inline]
    fn to_owned_string(self) -> String {
        if !self.escaped {
            String::from(self.inner)
        } else {
            let mut out = String::with_capacity(self.inner.len());
            decode_escaped_into(self.inner, &mut out);
            out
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
fn decode_one_escape(bytes: &[u8], pos: &mut usize) -> char {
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
            out.push(decode_one_escape(bytes, &mut pos));
        }
    }
}

fn decoded_str_eq(inner: &str, target: &str) -> bool {
    let bytes = inner.as_bytes();
    let mut pos = 0usize;
    let mut target_chars = target.chars();
    while pos < bytes.len() {
        let ch = if bytes[pos] == b'\\' {
            pos += 1;
            decode_one_escape(bytes, &mut pos)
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

#[inline]
fn parse_json_u64(raw: &str) -> Option<u64> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse::<u64>().ok()
}

#[derive(Clone, Copy)]
enum ScannedVal<'a> {
    Null,
    Bool(bool),
    Num(&'a str),
    Str(RawJsonStr<'a>),
    Arr { raw: &'a str, len: usize },
    Obj,
}

struct JsonCursor<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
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
    fn finish(&mut self) -> Result<(), JsonError> {
        self.skip_ws();
        if self.pos == self.bytes.len() {
            Ok(())
        } else {
            Err(JsonError::TrailingData)
        }
    }

    #[inline]
    fn consume_lit(&mut self, lit: &[u8]) -> Result<(), JsonError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else if self.pos + lit.len() > self.bytes.len() {
            Err(JsonError::UnexpectedEof)
        } else {
            Err(JsonError::InvalidSyntax)
        }
    }

    fn scan_string(&mut self) -> Result<RawJsonStr<'a>, JsonError> {
        let rest = self.bytes.get(self.pos..).unwrap_or(&[]);
        let Some(&first) = rest.first() else {
            return Err(JsonError::UnexpectedEof);
        };
        if first != b'"' {
            return Err(JsonError::InvalidSyntax);
        }
        let inner_start = self.pos + 1;
        let tail = &self.bytes[inner_start..];
        let mut scan = 0usize;
        while scan < tail.len() {
            let b = tail[scan];
            if b == b'"' {
                self.pos = inner_start + scan + 1;
                return Ok(RawJsonStr {
                    inner: &self.input[inner_start..inner_start + scan],
                    escaped: false,
                });
            }
            if b == b'\\' {
                break;
            }
            if b < 0x20 {
                return Err(JsonError::InvalidString);
            }
            scan += 1;
        }
        if scan >= tail.len() {
            return Err(JsonError::UnexpectedEof);
        }
        self.pos = inner_start + scan;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let inner_end = self.pos;
                self.pos += 1;
                return Ok(RawJsonStr {
                    inner: &self.input[inner_start..inner_end],
                    escaped: true,
                });
            }
            if b < 0x20 {
                return Err(JsonError::InvalidString);
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err(JsonError::UnexpectedEof);
                };
                self.pos += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        let u1 = parse_hex4(self.bytes, &mut self.pos)
                            .ok_or(JsonError::InvalidEscape)?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(JsonError::InvalidSurrogate);
                            }
                            self.pos += 2;
                            let u2 = parse_hex4(self.bytes, &mut self.pos)
                                .ok_or(JsonError::InvalidEscape)?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err(JsonError::InvalidSurrogate);
                            }
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return Err(JsonError::InvalidSurrogate);
                        }
                    }
                    _ => return Err(JsonError::InvalidEscape),
                }
                continue;
            }
            self.pos += 1;
        }
        Err(JsonError::UnexpectedEof)
    }

    fn scan_number(&mut self) -> Result<&'a str, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    return Err(JsonError::InvalidNumber);
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(JsonError::InvalidNumber),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(JsonError::InvalidNumber);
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
                return Err(JsonError::InvalidNumber);
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        Ok(&self.input[start..self.pos])
    }

    fn scan_value(&mut self, depth: usize) -> Result<ScannedVal<'a>, JsonError> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(JsonError::UnexpectedEof);
        };
        match b {
            b'"' => Ok(ScannedVal::Str(self.scan_string()?)),
            b't' => {
                self.consume_lit(b"true")?;
                Ok(ScannedVal::Bool(true))
            }
            b'f' => {
                self.consume_lit(b"false")?;
                Ok(ScannedVal::Bool(false))
            }
            b'n' => {
                self.consume_lit(b"null")?;
                Ok(ScannedVal::Null)
            }
            b'-' | b'0'..=b'9' => Ok(ScannedVal::Num(self.scan_number()?)),
            b'[' => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(JsonError::MaxDepthExceeded);
                }
                let start = self.pos;
                let mut len = 0usize;
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(ScannedVal::Arr {
                        raw: &self.input[start..self.pos],
                        len: 0,
                    });
                }
                loop {
                    let _ = self.scan_value(depth + 1)?;
                    len += 1;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(ScannedVal::Arr {
                                raw: &self.input[start..self.pos],
                                len,
                            });
                        }
                        None => return Err(JsonError::UnexpectedEof),
                        Some(_) => return Err(JsonError::InvalidSyntax),
                    }
                }
            }
            b'{' => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(JsonError::MaxDepthExceeded);
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(ScannedVal::Obj);
                }
                loop {
                    self.skip_ws();
                    let _ = self.scan_string()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b':') => self.pos += 1,
                        None => return Err(JsonError::UnexpectedEof),
                        Some(_) => return Err(JsonError::InvalidSyntax),
                    }
                    let _ = self.scan_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(ScannedVal::Obj);
                        }
                        None => return Err(JsonError::UnexpectedEof),
                        Some(_) => return Err(JsonError::InvalidSyntax),
                    }
                }
            }
            _ => Err(JsonError::InvalidSyntax),
        }
    }

    fn visit_object(
        &mut self,
        depth: usize,
        mut on_member: impl FnMut(RawJsonStr<'a>, ScannedVal<'a>, &'a str) -> Result<(), JsonError>,
    ) -> Result<(), JsonError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(match self.peek() {
                None => JsonError::UnexpectedEof,
                Some(_) => JsonError::ExpectedObject,
            });
        }
        if depth >= MAX_JSON_DEPTH {
            return Err(JsonError::MaxDepthExceeded);
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            let key = self.scan_string()?;
            self.skip_ws();
            match self.peek() {
                Some(b':') => self.pos += 1,
                None => return Err(JsonError::UnexpectedEof),
                Some(_) => return Err(JsonError::InvalidSyntax),
            }
            self.skip_ws();
            let val_start = self.pos;
            let val = self.scan_value(depth + 1)?;
            let val_raw = &self.input[val_start..self.pos];
            on_member(key, val, val_raw)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                None => return Err(JsonError::UnexpectedEof),
                Some(_) => return Err(JsonError::InvalidSyntax),
            }
        }
    }

    fn visit_array(
        &mut self,
        depth: usize,
        mut on_elem: impl FnMut(usize, ScannedVal<'a>, &'a str) -> Result<(), JsonError>,
    ) -> Result<usize, JsonError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return Err(match self.peek() {
                None => JsonError::UnexpectedEof,
                Some(_) => JsonError::InvalidSyntax,
            });
        }
        if depth >= MAX_JSON_DEPTH {
            return Err(JsonError::MaxDepthExceeded);
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(0);
        }
        let mut idx = 0usize;
        loop {
            self.skip_ws();
            let val_start = self.pos;
            let val = self.scan_value(depth + 1)?;
            let val_raw = &self.input[val_start..self.pos];
            on_elem(idx, val, val_raw)?;
            idx += 1;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(idx);
                }
                None => return Err(JsonError::UnexpectedEof),
                Some(_) => return Err(JsonError::InvalidSyntax),
            }
        }
    }
}

/// Visits every `(key, value)` entry in a flat UTF-8 JSON object whose values are all strings.
///
/// Unescaped keys and values borrow directly from `bytes` with zero heap allocations. Rejects
/// non-UTF-8 bytes, non-object roots, non-string values, malformed RFC 8259 syntax, and trailing
/// data fail-closed.
#[inline]
pub fn visit_string_map_json<'a>(
    bytes: &'a [u8],
    mut on_entry: impl FnMut(Cow<'a, str>, Cow<'a, str>),
) -> Result<(), JsonError> {
    let text = core::str::from_utf8(bytes).map_err(|_| JsonError::InvalidUtf8)?;
    let mut cursor = JsonCursor::new(text);
    cursor.visit_object(0, |key, val, _| {
        let ScannedVal::Str(v) = val else {
            return Err(JsonError::ExpectedString);
        };
        on_entry(key.to_cow(), v.to_cow());
        Ok(())
    })?;
    cursor.finish()
}

/// Parses a flat UTF-8 JSON object of string-to-string pairs directly into `out` without building
/// a `serde_json::Value` DOM.
///
/// Clears `out` before populating and clears `out` on any parse error so callers never observe
/// partial state.
pub fn parse_string_map_json_into(
    bytes: &[u8],
    out: &mut BTreeMap<String, String>,
) -> Result<(), JsonError> {
    out.clear();
    let res = (|| {
        let text = core::str::from_utf8(bytes).map_err(|_| JsonError::InvalidUtf8)?;
        let mut cursor = JsonCursor::new(text);
        let mut key_scratch = String::new();
        cursor.visit_object(0, |key, val, _| {
            let ScannedVal::Str(v) = val else {
                return Err(JsonError::ExpectedString);
            };
            if !key.escaped {
                if let Some(existing) = out.get_mut(key.inner) {
                    v.decode_into(existing);
                } else {
                    out.insert(String::from(key.inner), v.to_owned_string());
                }
            } else {
                key.decode_into(&mut key_scratch);
                if let Some(existing) = out.get_mut(key_scratch.as_str()) {
                    v.decode_into(existing);
                } else {
                    out.insert(String::from(key_scratch.as_str()), v.to_owned_string());
                }
            }
            Ok(())
        })?;
        cursor.finish()
    })();
    if res.is_err() {
        out.clear();
    }
    res
}

/// Parsed and validated toolchain selection extracted from a worker JSON request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolchainSelection {
    /// Verified 32-byte SHA-256 manifest digest.
    pub pin: ToolchainId,
    /// Validated 40-character hexadecimal `rustc` commit hash.
    pub commit: String,
    /// Non-empty list (`1..=1024`) of requested toolchain paths.
    pub files: Vec<String>,
}

/// Validates a JSON toolchain selection object in a single zero-DOM pass, invoking `on_file` for
/// each file path and returning `(pin, commit, file_count)`.
///
/// For unescaped inputs this executes with zero heap allocations while matching
/// `toolchain::Selection::parse` error messages and last-key-wins semantics byte-for-byte.
pub fn validate_toolchain_selection_json<'a>(
    raw: &'a str,
    mut on_file: impl FnMut(Cow<'a, str>),
) -> Result<(ToolchainId, Cow<'a, str>, usize), &'static str> {
    let mut cursor = JsonCursor::new(raw);
    cursor.skip_ws();
    if cursor.peek() != Some(b'{') {
        cursor
            .scan_value(0)
            .and_then(|_| cursor.finish())
            .map_err(|_| "missing manifest SHA-256")?;
        return Err("missing manifest SHA-256");
    }
    let mut sha256: Option<RawJsonStr<'a>> = None;
    let mut commit: Option<RawJsonStr<'a>> = None;
    let mut files_arr: Option<(&'a str, usize)> = None;
    cursor
        .visit_object(0, |key, val, _| {
            let matched = if !key.escaped {
                match key.inner {
                    "sha256" => 1,
                    "commit" => 2,
                    "files" => 3,
                    _ => 0,
                }
            } else if key.eq_decoded("sha256") {
                1
            } else if key.eq_decoded("commit") {
                2
            } else if key.eq_decoded("files") {
                3
            } else {
                0
            };
            match matched {
                1 => {
                    sha256 = match val {
                        ScannedVal::Str(s) => Some(s),
                        _ => None,
                    };
                }
                2 => {
                    commit = match val {
                        ScannedVal::Str(s) => Some(s),
                        _ => None,
                    };
                }
                3 => {
                    files_arr = match val {
                        ScannedVal::Arr { raw, len } => Some((raw, len)),
                        _ => None,
                    };
                }
                _ => {}
            }
            Ok(())
        })
        .and_then(|()| cursor.finish())
        .map_err(|_| "missing manifest SHA-256")?;

    let sha_raw = sha256.ok_or("missing manifest SHA-256")?;
    let sha_cow = sha_raw.to_cow();
    let pin = toolchain_digest(sha_cow.as_ref())?;

    let commit_raw = commit.ok_or("invalid rustc commit")?;
    let commit_cow = commit_raw.to_cow();
    if commit_cow.len() != 40 || !commit_cow.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid rustc commit");
    }

    let (arr_raw, arr_len) = files_arr
        .filter(|&(_, len)| len > 0 && len <= 1024)
        .ok_or("invalid toolchain selection")?;
    let mut arr_cursor = JsonCursor::new(arr_raw);
    let mut elem_err: Option<&'static str> = None;
    let _ = arr_cursor.visit_array(0, |_, val, _| {
        if elem_err.is_some() {
            return Ok(());
        }
        match val {
            ScannedVal::Str(s) => on_file(s.to_cow()),
            _ => elem_err = Some("invalid toolchain path"),
        }
        Ok(())
    });
    if let Some(err) = elem_err {
        return Err(err);
    }
    Ok((pin, commit_cow, arr_len))
}

/// Parses and validates a JSON toolchain selection object into [`ParsedToolchainSelection`].
pub fn parse_toolchain_selection_json(raw: &str) -> Result<ParsedToolchainSelection, &'static str> {
    let mut files = Vec::new();
    let (pin, commit_cow, count) = validate_toolchain_selection_json(raw, |path| {
        files.push(path.into_owned());
    })?;
    debug_assert_eq!(files.len(), count);
    Ok(ParsedToolchainSelection {
        pin,
        commit: commit_cow.into_owned(),
        files,
    })
}

/// Resolved executable source for a headless Ring-3 worker request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkerSourceSpec<'a> {
    /// Executable fetched from a prior build artifact (`build_id`, `artifact`).
    Artifact {
        /// Positive build identifier.
        build_id: u64,
        /// Non-empty build artifact name.
        artifact: Cow<'a, str>,
    },
    /// Toolchain binary (`"bin/ld"` or `"bin/rustc"`) granted from the active build volume.
    Tool(&'static str),
    /// Standalone worker ELF file stored under `/esp/EFI/cranos/`.
    Esp(Cow<'a, str>),
}

/// Zero-allocation parsed view over a `POST /worker/start` JSON payload.
#[derive(Clone, Copy, Debug)]
pub struct WorkerRequestSpans<'a> {
    /// `true` when the root JSON value is an object.
    pub is_object: bool,
    /// Raw JSON slice of the last `"toolchain"` member when present.
    pub toolchain_raw: Option<&'a str>,
    /// Raw JSON slice of the last `"args"` array member when present and an array.
    pub args_raw: Option<(&'a str, usize)>,
    /// Raw JSON slice of the last `"env"` array member when present and an array.
    pub env_raw: Option<(&'a str, usize)>,
    /// Raw JSON slice of the last `"inline_files"` array member when present and an array.
    pub inline_files_raw: Option<(&'a str, usize)>,
    /// Clamped synthetic `input.bin` byte count (`0..=16 MiB`).
    pub input_bytes: usize,
    /// Whether to seed the worker ELF at `bin/worker.elf` inside its workspace.
    pub seed_self: bool,
    /// Clamped memory limit (`1 MiB..=768 MiB`, default [`DEFAULT_MEMORY_LIMIT`]).
    pub memory_limit: usize,
    /// Clamped execution time budget in nanoseconds (`50 ms..=120 s`).
    pub time_budget_ns: u64,
    has_build_id: bool,
    build_id: Option<u64>,
    has_artifact: bool,
    artifact: Option<RawJsonStr<'a>>,
    has_elf: bool,
    elf: Option<RawJsonStr<'a>>,
}

/// Scans and strictly validates a `POST /worker/start` JSON request with zero heap allocations.
pub fn scan_worker_start_json<'a>(body: &'a str) -> Result<WorkerRequestSpans<'a>, &'static str> {
    let mut cursor = JsonCursor::new(body);
    cursor.skip_ws();
    let mut spans = WorkerRequestSpans {
        is_object: false,
        toolchain_raw: None,
        args_raw: None,
        env_raw: None,
        inline_files_raw: None,
        input_bytes: 0,
        seed_self: false,
        memory_limit: DEFAULT_MEMORY_LIMIT,
        time_budget_ns: DEFAULT_WORKER_TIME_BUDGET_NS,
        has_build_id: false,
        build_id: None,
        has_artifact: false,
        artifact: None,
        has_elf: false,
        elf: None,
    };
    if cursor.peek() != Some(b'{') {
        cursor
            .scan_value(0)
            .and_then(|_| cursor.finish())
            .map_err(|_| "invalid worker JSON payload")?;
        return Ok(spans);
    }
    spans.is_object = true;
    cursor
        .visit_object(0, |key, val, val_raw| {
            let matched = if !key.escaped {
                match key.inner {
                    "toolchain" => 1,
                    "args" => 2,
                    "env" => 3,
                    "inline_files" => 4,
                    "input_bytes" => 5,
                    "seed_self" => 6,
                    "memory_limit" => 7,
                    "time_budget_ms" => 8,
                    "build_id" => 9,
                    "artifact" => 10,
                    "elf" => 11,
                    _ => 0,
                }
            } else if key.eq_decoded("toolchain") {
                1
            } else if key.eq_decoded("args") {
                2
            } else if key.eq_decoded("env") {
                3
            } else if key.eq_decoded("inline_files") {
                4
            } else if key.eq_decoded("input_bytes") {
                5
            } else if key.eq_decoded("seed_self") {
                6
            } else if key.eq_decoded("memory_limit") {
                7
            } else if key.eq_decoded("time_budget_ms") {
                8
            } else if key.eq_decoded("build_id") {
                9
            } else if key.eq_decoded("artifact") {
                10
            } else if key.eq_decoded("elf") {
                11
            } else {
                0
            };
            match matched {
                1 => spans.toolchain_raw = Some(val_raw),
                2 => {
                    spans.args_raw = match val {
                        ScannedVal::Arr { raw, len } => Some((raw, len)),
                        _ => None,
                    };
                }
                3 => {
                    spans.env_raw = match val {
                        ScannedVal::Arr { raw, len } => Some((raw, len)),
                        _ => None,
                    };
                }
                4 => {
                    spans.inline_files_raw = match val {
                        ScannedVal::Arr { raw, len } => Some((raw, len)),
                        _ => None,
                    };
                }
                5 => {
                    spans.input_bytes = match val {
                        ScannedVal::Num(n) => {
                            parse_json_u64(n).unwrap_or(0).min(16 * 1024 * 1024) as usize
                        }
                        _ => 0,
                    };
                }
                6 => spans.seed_self = matches!(val, ScannedVal::Bool(true)),
                7 => {
                    spans.memory_limit = match val {
                        ScannedVal::Num(n) => parse_json_u64(n).map_or(DEFAULT_MEMORY_LIMIT, |v| {
                            usize::try_from(v)
                                .unwrap_or(usize::MAX)
                                .clamp(1 << 20, 768 << 20)
                        }),
                        _ => DEFAULT_MEMORY_LIMIT,
                    };
                }
                8 => {
                    spans.time_budget_ns = match val {
                        ScannedVal::Num(n) => parse_json_u64(n)
                            .map_or(DEFAULT_WORKER_TIME_BUDGET_NS, |ms| {
                                ms.clamp(50, 120_000) * 1_000_000
                            }),
                        _ => DEFAULT_WORKER_TIME_BUDGET_NS,
                    };
                }
                9 => {
                    spans.has_build_id = true;
                    spans.build_id = match val {
                        ScannedVal::Num(n) => parse_json_u64(n),
                        _ => None,
                    };
                }
                10 => {
                    spans.has_artifact = true;
                    spans.artifact = match val {
                        ScannedVal::Str(s) => Some(s),
                        _ => None,
                    };
                }
                11 => {
                    spans.has_elf = true;
                    spans.elf = match val {
                        ScannedVal::Str(s) => Some(s),
                        _ => None,
                    };
                }
                _ => {}
            }
            Ok(())
        })
        .and_then(|()| cursor.finish())
        .map_err(|_| "invalid worker JSON payload")?;
    Ok(spans)
}

impl<'a> WorkerRequestSpans<'a> {
    /// Resolves the worker executable source without allocating for unescaped names.
    pub fn resolve_source(
        &self,
        has_toolchain: bool,
    ) -> Result<WorkerSourceSpec<'a>, &'static str> {
        if !self.is_object {
            return Err("expected worker request object");
        }
        if self.has_build_id || self.has_artifact {
            if self.has_elf {
                return Err("worker request mixes elf and build artifact");
            }
            let build_id = self
                .build_id
                .filter(|&id| id > 0)
                .ok_or("expected positive worker build_id")?;
            let artifact = self
                .artifact
                .map(RawJsonStr::to_cow)
                .filter(|name| !name.is_empty())
                .ok_or("expected worker artifact name")?;
            return Ok(WorkerSourceSpec::Artifact { build_id, artifact });
        }
        let name = if !self.has_elf {
            Cow::Borrowed("WORKER.ELF")
        } else {
            self.elf
                .map(RawJsonStr::to_cow)
                .ok_or("invalid worker ELF filename")?
        };
        if has_toolchain {
            match name.as_ref() {
                "bin/ld" => return Ok(WorkerSourceSpec::Tool("bin/ld")),
                "bin/rustc" => return Ok(WorkerSourceSpec::Tool("bin/rustc")),
                _ => {}
            }
        }
        if valid_filename(name.as_ref()) {
            Ok(WorkerSourceSpec::Esp(name))
        } else {
            Err("invalid worker ELF filename")
        }
    }

    /// Appends every string element from `"args"` into `out` (skipping non-string items).
    pub fn decode_args_into(&self, out: &mut Vec<String>) {
        out.clear();
        let Some((raw, len)) = self.args_raw else {
            return;
        };
        out.reserve(len);
        let mut cursor = JsonCursor::new(raw);
        let _ = cursor.visit_array(0, |_, val, _| {
            if let ScannedVal::Str(s) = val {
                out.push(s.to_owned_string());
            }
            Ok(())
        });
    }

    /// Appends every `[key, val]` string pair from `"env"` into `out`.
    pub fn decode_env_into(&self, out: &mut Vec<(String, String)>) {
        out.clear();
        let Some((raw, len)) = self.env_raw else {
            return;
        };
        out.reserve(len);
        let mut cursor = JsonCursor::new(raw);
        let _ = cursor.visit_array(0, |_, val, _| {
            if let ScannedVal::Arr { raw: pair_raw, .. } = val {
                let mut pair_cursor = JsonCursor::new(pair_raw);
                let mut k: Option<RawJsonStr<'a>> = None;
                let mut v: Option<RawJsonStr<'a>> = None;
                let _ = pair_cursor.visit_array(0, |idx, elem, _| {
                    if idx == 0 {
                        if let ScannedVal::Str(s) = elem {
                            k = Some(s);
                        }
                    } else if idx == 1
                        && let ScannedVal::Str(s) = elem
                    {
                        v = Some(s);
                    }
                    Ok(())
                });
                if let (Some(k), Some(v)) = (k, v) {
                    out.push((k.to_owned_string(), v.to_owned_string()));
                }
            }
            Ok(())
        });
    }

    /// Decodes and validates every `[path, utf8_text]` entry from `"inline_files"` into `out`.
    pub fn decode_inline_files_into(
        &self,
        out: &mut Vec<(String, Vec<u8>)>,
    ) -> Result<(), &'static str> {
        out.clear();
        let Some((raw, len)) = self.inline_files_raw else {
            return Ok(());
        };
        out.reserve(len);
        let mut cursor = JsonCursor::new(raw);
        let mut decode_err: Option<&'static str> = None;
        let _ = cursor.visit_array(0, |_, val, _| {
            if decode_err.is_some() {
                return Ok(());
            }
            let ScannedVal::Arr { raw: pair_raw, .. } = val else {
                decode_err = Some("inline_files entries must be [path, utf8_text]");
                return Ok(());
            };
            let mut pair_cursor = JsonCursor::new(pair_raw);
            let mut ws_path: Option<RawJsonStr<'a>> = None;
            let mut content: Option<RawJsonStr<'a>> = None;
            let _ = pair_cursor.visit_array(0, |idx, elem, _| {
                if idx == 0 {
                    if let ScannedVal::Str(s) = elem {
                        ws_path = Some(s);
                    }
                } else if idx == 1
                    && let ScannedVal::Str(s) = elem
                {
                    content = Some(s);
                }
                Ok(())
            });
            let Some(ws_raw) = ws_path else {
                decode_err = Some("invalid inline_files path");
                return Ok(());
            };
            let Some(content_raw) = content else {
                decode_err = Some("invalid inline_files content");
                return Ok(());
            };
            let path_str = ws_raw.to_owned_string();
            if !is_valid_rel_path(&path_str) {
                decode_err = Some("invalid inline_files workspace path");
                return Ok(());
            }
            let data = content_raw.to_owned_string().into_bytes();
            out.push((path_str, data));
            Ok(())
        });
        if let Some(err) = decode_err {
            out.clear();
            return Err(err);
        }
        Ok(())
    }
}

/// Zero-allocation parsed view over a `file_ops::api` JSON request payload.
#[derive(Clone, Copy, Debug)]
pub struct FileOpsApiSpans<'a> {
    op: Option<RawJsonStr<'a>>,
    id: Option<u64>,
    paths_arr: Option<(&'a str, usize)>,
    path: Option<RawJsonStr<'a>>,
    name: Option<RawJsonStr<'a>>,
    confirm: bool,
    to: Option<RawJsonStr<'a>>,
    clash: Option<RawJsonStr<'a>>,
}

/// Scans and strictly validates a `file_ops::api` JSON payload with zero heap allocations.
pub fn scan_file_ops_api_json<'a>(payload: &'a str) -> Result<FileOpsApiSpans<'a>, &'static str> {
    let mut cursor = JsonCursor::new(payload);
    cursor.skip_ws();
    let mut spans = FileOpsApiSpans {
        op: None,
        id: None,
        paths_arr: None,
        path: None,
        name: None,
        confirm: false,
        to: None,
        clash: None,
    };
    if cursor.peek() != Some(b'{') {
        cursor
            .scan_value(0)
            .and_then(|_| cursor.finish())
            .map_err(|_| "The request is not JSON")?;
        return Ok(spans);
    }
    cursor
        .visit_object(0, |key, val, _| {
            let matched = if !key.escaped {
                match key.inner {
                    "op" => 1,
                    "id" => 2,
                    "paths" => 3,
                    "path" => 4,
                    "name" => 5,
                    "confirm" => 6,
                    "to" => 7,
                    "clash" => 8,
                    _ => 0,
                }
            } else if key.eq_decoded("op") {
                1
            } else if key.eq_decoded("id") {
                2
            } else if key.eq_decoded("paths") {
                3
            } else if key.eq_decoded("path") {
                4
            } else if key.eq_decoded("name") {
                5
            } else if key.eq_decoded("confirm") {
                6
            } else if key.eq_decoded("to") {
                7
            } else if key.eq_decoded("clash") {
                8
            } else {
                0
            };
            match matched {
                1 => {
                    spans.op = match val {
                        ScannedVal::Str(s) => Some(s),
                        _ => None,
                    };
                }
                2 => {
                    spans.id = match val {
                        ScannedVal::Num(n) => parse_json_u64(n),
                        _ => None,
                    };
                }
                3 => {
                    spans.paths_arr = match val {
                        ScannedVal::Arr { raw, len } => Some((raw, len)),
                        _ => None,
                    };
                }
                4 => {
                    spans.path = match val {
                        ScannedVal::Str(s) => Some(s),
                        _ => None,
                    };
                }
                5 => {
                    spans.name = match val {
                        ScannedVal::Str(s) => Some(s),
                        _ => None,
                    };
                }
                6 => spans.confirm = matches!(val, ScannedVal::Bool(true)),
                7 => {
                    spans.to = match val {
                        ScannedVal::Str(s) => Some(s),
                        _ => None,
                    };
                }
                8 => {
                    spans.clash = match val {
                        ScannedVal::Str(s) => Some(s),
                        _ => None,
                    };
                }
                _ => {}
            }
            Ok(())
        })
        .and_then(|()| cursor.finish())
        .map_err(|_| "The request is not JSON")?;
    Ok(spans)
}

impl<'a> FileOpsApiSpans<'a> {
    /// Returns the `"op"` string (empty slice when absent or non-string).
    #[inline]
    pub fn op_cow(&self) -> Cow<'a, str> {
        self.op.map_or(Cow::Borrowed(""), RawJsonStr::to_cow)
    }

    /// Returns the unsigned `"id"` field when present and a valid `u64`.
    #[inline]
    pub const fn id(&self) -> Option<u64> {
        self.id
    }

    /// Upper bound on path count (`paths.len() + usize::from(path.is_some())`).
    #[inline]
    pub const fn paths_capacity_hint(&self) -> usize {
        let arr_len = match self.paths_arr {
            Some((_, len)) => len,
            None => 0,
        };
        arr_len + if self.path.is_some() { 1 } else { 0 }
    }

    /// Returns whether `"confirm"` was explicitly `true`.
    #[inline]
    pub const fn confirm(&self) -> bool {
        self.confirm
    }

    /// Decodes `"name"` into an optional owned `String`.
    #[inline]
    pub fn name_owned(&self) -> Option<String> {
        self.name.map(RawJsonStr::to_owned_string)
    }

    /// Decodes `"to"` into an optional owned `String`.
    #[inline]
    pub fn to_owned(&self) -> Option<String> {
        self.to.map(RawJsonStr::to_owned_string)
    }

    /// Decodes `"clash"` into an optional owned `String`.
    #[inline]
    pub fn clash_owned(&self) -> Option<String> {
        self.clash.map(RawJsonStr::to_owned_string)
    }

    /// Visits every string path from `"paths"` followed by `"path"`, stopping early when `visit`
    /// returns `false`. Returns `true` if at least one string path was encountered.
    pub fn for_each_path(&self, mut visit: impl FnMut(Cow<'a, str>) -> bool) -> bool {
        let mut saw_any = false;
        let mut stopped = false;
        if let Some((raw, _)) = self.paths_arr {
            let mut cursor = JsonCursor::new(raw);
            let _ = cursor.visit_array(0, |_, val, _| {
                if !stopped && let ScannedVal::Str(s) = val {
                    saw_any = true;
                    if !visit(s.to_cow()) {
                        stopped = true;
                    }
                }
                Ok(())
            });
        }
        if !stopped && let Some(p) = self.path {
            saw_any = true;
            let _ = visit(p.to_cow());
        }
        saw_any
    }

    /// Collects all string paths from `"paths"` followed by `"path"` into `out`.
    pub fn collect_paths_into(&self, out: &mut Vec<String>) {
        out.clear();
        out.reserve(self.paths_capacity_hint());
        let _ = self.for_each_path(|path| {
            out.push(path.into_owned());
            true
        });
    }
}

#[inline]
fn push_quoted_str(out: &mut String, s: &str) {
    out.push('"');
    push_json_escape_strict(out, s);
    out.push('"');
}

#[inline]
fn push_opt_quoted_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(text) => push_quoted_str(out, text),
        None => out.push_str("null"),
    }
}

#[inline]
fn push_bool(out: &mut String, b: bool) {
    out.push_str(if b { "true" } else { "false" });
}

fn push_place_shown_escaped(out: &mut String, place: &Place) {
    let vol = place.vol();
    let linux = vol
        .strip_prefix("vol")
        .is_some_and(|number| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
        || vol == "vol";
    out.push('"');
    if linux {
        push_json_escape_strict(out, vol);
        out.push(':');
    } else {
        out.push('/');
        push_json_escape_strict(out, vol);
    }
    push_json_escape_strict(out, place.path());
    out.push('"');
}

/// Appends `{"ok":true}` directly into `out` without clearing existing contents.
#[inline]
pub fn append_file_ops_ok_json_into(out: &mut String) {
    out.push_str("{\"ok\":true}");
}

/// Clears `out` and writes `{"ok":true}`.
#[inline]
pub fn write_file_ops_ok_json_into(out: &mut String) {
    out.clear();
    append_file_ops_ok_json_into(out);
}

/// Appends `{"ok":true,"id":<id>}` directly into `out` without clearing existing contents.
#[inline]
pub fn append_file_ops_started_json_into(out: &mut String, id: u64) {
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push('}');
}

/// Clears `out` and writes `{"ok":true,"id":<id>}`.
#[inline]
pub fn write_file_ops_started_json_into(out: &mut String, id: u64) {
    out.clear();
    append_file_ops_started_json_into(out, id);
}

/// Appends the `file_ops::api` `"access"` JSON response directly into `out`.
#[inline]
pub fn append_file_ops_access_json_into(
    out: &mut String,
    writable: bool,
    reason: Option<&str>,
    checked: bool,
) {
    out.push_str("{\"ok\":true,\"writable\":");
    push_bool(out, writable);
    out.push_str(",\"reason\":");
    push_opt_quoted_str(out, reason);
    out.push_str(",\"checked\":");
    push_bool(out, checked);
    out.push('}');
}

/// Clears `out` and writes the `file_ops::api` `"access"` JSON response.
#[inline]
pub fn write_file_ops_access_json_into(
    out: &mut String,
    writable: bool,
    reason: Option<&str>,
    checked: bool,
) {
    out.clear();
    append_file_ops_access_json_into(out, writable, reason, checked);
}

/// Appends `{"ok":true,"id":<id>,"state":"waits"}` directly into `out`.
#[inline]
pub fn append_file_ops_status_waits_json_into(out: &mut String, id: u64) {
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"state\":\"waits\"}");
}

/// Clears `out` and writes `{"ok":true,"id":<id>,"state":"waits"}`.
#[inline]
pub fn write_file_ops_status_waits_json_into(out: &mut String, id: u64) {
    out.clear();
    append_file_ops_status_waits_json_into(out, id);
}

/// Appends the `"failed"` status JSON object directly into `out`.
#[inline]
pub fn append_file_ops_status_failed_json_into(out: &mut String, id: u64, message: &str) {
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"state\":\"failed\",\"message\":");
    push_quoted_str(out, message);
    out.push('}');
}

/// Clears `out` and writes the `"failed"` status JSON object.
#[inline]
pub fn write_file_ops_status_failed_json_into(out: &mut String, id: u64, message: &str) {
    out.clear();
    append_file_ops_status_failed_json_into(out, id, message);
}

/// Appends the `"runs"` progress status JSON object directly into `out`.
#[inline]
pub fn append_file_ops_status_runs_json_into(
    out: &mut String,
    id: u64,
    done: u64,
    item: &str,
    bytes: u64,
    all_bytes: u64,
) {
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"state\":\"runs\",\"done\":");
    push_u64_dec(out, done);
    out.push_str(",\"item\":");
    push_quoted_str(out, item);
    out.push_str(",\"bytes\":");
    push_u64_dec(out, bytes);
    out.push_str(",\"all_bytes\":");
    push_u64_dec(out, all_bytes);
    out.push('}');
}

/// Clears `out` and writes the `"runs"` progress status JSON object.
#[inline]
pub fn write_file_ops_status_runs_json_into(
    out: &mut String,
    id: u64,
    done: u64,
    item: &str,
    bytes: u64,
    all_bytes: u64,
) {
    out.clear();
    append_file_ops_status_runs_json_into(out, id, done, item, bytes, all_bytes);
}

/// Appends the `"done"` or `"asks"` completion status JSON object directly into `out`, streaming
/// each [`Place`] without allocating intermediate path strings.
pub fn append_file_ops_status_done_json_into(
    out: &mut String,
    id: u64,
    message: &str,
    places: &[Place],
    asks: &[String],
) {
    let state = if asks.is_empty() { "done" } else { "asks" };
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"state\":\"");
    out.push_str(state);
    out.push_str("\",\"message\":");
    push_quoted_str(out, message);
    out.push_str(",\"places\":[");
    for (idx, place) in places.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_place_shown_escaped(out, place);
    }
    out.push_str("],\"asks\":[");
    for (idx, ask) in asks.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_quoted_str(out, ask);
    }
    out.push_str("]}");
}

/// Clears `out` and writes the `"done"` or `"asks"` completion status JSON object.
#[inline]
pub fn write_file_ops_status_done_json_into(
    out: &mut String,
    id: u64,
    message: &str,
    places: &[Place],
    asks: &[String],
) {
    out.clear();
    append_file_ops_status_done_json_into(out, id, message, places, asks);
}

/// Borrowed view of one VR controller's serialized action keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrHandControlsView {
    /// Serialized action key for `trigger`.
    pub trigger: &'static str,
    /// Serialized action key for `grip`.
    pub grip: &'static str,
    /// Serialized action key for `primary`.
    pub primary: &'static str,
    /// Serialized action key for `secondary`.
    pub secondary: &'static str,
    /// Serialized action key for `stick_click`.
    pub stick_click: &'static str,
    /// Serialized action key for `stick_vertical`.
    pub stick_vertical: &'static str,
    /// Serialized action key for `stick_horizontal`.
    pub stick_horizontal: &'static str,
    /// Serialized action key for `menu`.
    pub menu: &'static str,
}

/// Borrowed view of top-level VR controller settings in `vr-menu.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrMenuControlsView {
    /// Left controller mapping.
    pub left: VrHandControlsView,
    /// Right controller mapping.
    pub right: VrHandControlsView,
    /// Serialized `models_in_game` key.
    pub models_in_game: &'static str,
    /// Serialized `menu_hand` key.
    pub menu_hand: &'static str,
}

/// Borrowed view of top-level headset preferences in `vr-menu.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrMenuHeadsetView<'a> {
    /// Optional headset room name.
    pub room: Option<&'a str>,
    /// Optional headset audio boost percentage (`100..=300`).
    pub volume: Option<u32>,
    /// Optional headset UI mode (`"3d"` or `"flat"`).
    pub interface: Option<&'a str>,
    /// Optional headset 3D theme (`"cyan"` or `"amber"`).
    pub theme: Option<&'a str>,
    /// Optional headset super-resolution level.
    pub super_resolution: Option<&'a str>,
}

/// Borrowed option pair `(value, label)` inside a VR menu `Choice` item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrMenuOptView<'a> {
    /// Option value sent back in a menu request.
    pub value: &'a str,
    /// Human-readable option label.
    pub label: &'a str,
}

/// Borrowed press target of a VR menu button.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VrMenuPressView<'a> {
    /// Runs action `id` (optionally scoped to `subject`).
    Run {
        /// Action identifier.
        id: &'a str,
        /// Optional subject string.
        subject: Option<&'a str>,
    },
    /// Navigates to page `page`.
    Open {
        /// Destination page identifier.
        page: &'a str,
    },
}

/// Borrowed button inside a VR menu `Buttons` row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrMenuButtonView<'a> {
    /// Button display label.
    pub label: &'a str,
    /// Action taken when pressed.
    pub press: VrMenuPressView<'a>,
    /// Serialized style tag (`"normal"`, `"primary"`, or `"danger"`).
    pub style: &'static str,
    /// Optional replacement label shown while `busy` is true.
    pub running: &'a str,
    /// Whether the button action is currently running.
    pub busy: bool,
}

fn push_hand_controls_json(out: &mut String, hand: &VrHandControlsView) {
    out.push_str("{\"trigger\":");
    push_quoted_str(out, hand.trigger);
    out.push_str(",\"grip\":");
    push_quoted_str(out, hand.grip);
    out.push_str(",\"primary\":");
    push_quoted_str(out, hand.primary);
    out.push_str(",\"secondary\":");
    push_quoted_str(out, hand.secondary);
    out.push_str(",\"stick_click\":");
    push_quoted_str(out, hand.stick_click);
    out.push_str(",\"stick_vertical\":");
    push_quoted_str(out, hand.stick_vertical);
    out.push_str(",\"stick_horizontal\":");
    push_quoted_str(out, hand.stick_horizontal);
    out.push_str(",\"menu\":");
    push_quoted_str(out, hand.menu);
    out.push('}');
}

/// Zero-DOM streaming serializer for `vr-menu.json` matching `cranvr_host_core::pages::vr_menu_json`
/// and `cranvr_common::menu` field-for-field without building a `serde_json::Value` tree.
pub struct VrMenuJsonWriter<'a> {
    out: &'a mut String,
    page_count: usize,
    item_count: usize,
}

impl<'a> VrMenuJsonWriter<'a> {
    /// Appends the `vr-menu.json` header (`controls`, `headset`, optional non-empty `notice`,
    /// and `"pages":[`) directly into `out` without clearing existing contents.
    pub fn begin(
        out: &'a mut String,
        controls: &VrMenuControlsView,
        headset: &VrMenuHeadsetView<'_>,
        notice: Option<&str>,
    ) -> Self {
        out.push_str("{\"controls\":{\"left\":");
        push_hand_controls_json(out, &controls.left);
        out.push_str(",\"right\":");
        push_hand_controls_json(out, &controls.right);
        out.push_str(",\"models_in_game\":");
        push_quoted_str(out, controls.models_in_game);
        out.push_str(",\"menu_hand\":");
        push_quoted_str(out, controls.menu_hand);
        out.push_str("},\"headset\":{\"interface\":");
        push_opt_quoted_str(out, headset.interface);
        out.push_str(",\"room\":");
        push_opt_quoted_str(out, headset.room);
        out.push_str(",\"super_resolution\":");
        push_opt_quoted_str(out, headset.super_resolution);
        out.push_str(",\"theme\":");
        push_opt_quoted_str(out, headset.theme);
        out.push_str(",\"volume\":");
        match headset.volume {
            Some(v) => push_u64_dec(out, u64::from(v)),
            None => out.push_str("null"),
        }
        out.push('}');
        if let Some(text) = notice
            && !text.is_empty()
        {
            out.push_str(",\"notice\":");
            push_quoted_str(out, text);
        }
        out.push_str(",\"pages\":[");
        Self {
            out,
            page_count: 0,
            item_count: 0,
        }
    }

    /// Starts a new page object and opens its `"items":[` array.
    pub fn begin_page(&mut self, id: &str, title: &str, short: &str, listed: bool) {
        if self.page_count > 0 {
            self.out.push(',');
        }
        self.page_count += 1;
        self.item_count = 0;
        self.out.push_str("{\"id\":");
        push_quoted_str(self.out, id);
        self.out.push_str(",\"title\":");
        push_quoted_str(self.out, title);
        self.out.push_str(",\"short\":");
        push_quoted_str(self.out, short);
        self.out.push_str(",\"listed\":");
        push_bool(self.out, listed);
        self.out.push_str(",\"items\":[");
    }

    #[inline]
    fn begin_item(&mut self) {
        if self.item_count > 0 {
            self.out.push(',');
        }
        self.item_count += 1;
    }

    /// Writes an `Item::Heading` object.
    #[inline]
    pub fn push_heading(&mut self, text: &str) {
        self.begin_item();
        self.out.push_str("{\"kind\":\"heading\",\"text\":");
        push_quoted_str(self.out, text);
        self.out.push('}');
    }

    /// Writes an `Item::Text` object.
    #[inline]
    pub fn push_text(&mut self, text: &str, tone: &'static str) {
        self.begin_item();
        self.out.push_str("{\"kind\":\"text\",\"text\":");
        push_quoted_str(self.out, text);
        self.out.push_str(",\"tone\":");
        push_quoted_str(self.out, tone);
        self.out.push('}');
    }

    /// Writes an `Item::Choice` object, applying all `skip_serializing_if` omissions.
    #[expect(clippy::too_many_arguments)]
    pub fn push_choice<'b>(
        &mut self,
        id: &str,
        subject: Option<&str>,
        label: &str,
        options: impl Iterator<Item = VrMenuOptView<'b>>,
        value: &str,
        hint: &str,
        restarts: bool,
        non_default_shape: Option<&'static str>,
    ) {
        self.begin_item();
        self.out.push_str("{\"kind\":\"choice\",\"id\":");
        push_quoted_str(self.out, id);
        if let Some(sub) = subject {
            self.out.push_str(",\"subject\":");
            push_quoted_str(self.out, sub);
        }
        self.out.push_str(",\"label\":");
        push_quoted_str(self.out, label);
        self.out.push_str(",\"options\":[");
        for (idx, opt) in options.enumerate() {
            if idx > 0 {
                self.out.push(',');
            }
            self.out.push_str("{\"value\":");
            push_quoted_str(self.out, opt.value);
            self.out.push_str(",\"label\":");
            push_quoted_str(self.out, opt.label);
            self.out.push('}');
        }
        self.out.push_str("],\"value\":");
        push_quoted_str(self.out, value);
        if !hint.is_empty() {
            self.out.push_str(",\"hint\":");
            push_quoted_str(self.out, hint);
        }
        if restarts {
            self.out.push_str(",\"restarts\":true");
        }
        if let Some(shape) = non_default_shape {
            self.out.push_str(",\"shape\":");
            push_quoted_str(self.out, shape);
        }
        self.out.push('}');
    }

    /// Writes an `Item::Toggle` object, applying all `skip_serializing_if` omissions.
    pub fn push_toggle(
        &mut self,
        id: &str,
        subject: Option<&str>,
        label: &str,
        on: bool,
        hint: &str,
        restarts: bool,
    ) {
        self.begin_item();
        self.out.push_str("{\"kind\":\"toggle\",\"id\":");
        push_quoted_str(self.out, id);
        if let Some(sub) = subject {
            self.out.push_str(",\"subject\":");
            push_quoted_str(self.out, sub);
        }
        self.out.push_str(",\"label\":");
        push_quoted_str(self.out, label);
        self.out.push_str(",\"on\":");
        push_bool(self.out, on);
        if !hint.is_empty() {
            self.out.push_str(",\"hint\":");
            push_quoted_str(self.out, hint);
        }
        if restarts {
            self.out.push_str(",\"restarts\":true");
        }
        self.out.push('}');
    }

    /// Writes an `Item::Field` object, applying all `skip_serializing_if` omissions.
    pub fn push_field(
        &mut self,
        id: &str,
        subject: Option<&str>,
        label: &str,
        value: &str,
        hint: &str,
    ) {
        self.begin_item();
        self.out.push_str("{\"kind\":\"field\",\"id\":");
        push_quoted_str(self.out, id);
        if let Some(sub) = subject {
            self.out.push_str(",\"subject\":");
            push_quoted_str(self.out, sub);
        }
        self.out.push_str(",\"label\":");
        push_quoted_str(self.out, label);
        if !value.is_empty() {
            self.out.push_str(",\"value\":");
            push_quoted_str(self.out, value);
        }
        if !hint.is_empty() {
            self.out.push_str(",\"hint\":");
            push_quoted_str(self.out, hint);
        }
        self.out.push('}');
    }

    /// Writes an `Item::Buttons` row object, applying all `skip_serializing_if` omissions.
    pub fn push_buttons<'b>(
        &mut self,
        title: &str,
        detail: &str,
        buttons: impl Iterator<Item = VrMenuButtonView<'b>>,
        hint: &str,
    ) {
        self.begin_item();
        self.out.push_str("{\"kind\":\"buttons\"");
        if !title.is_empty() {
            self.out.push_str(",\"title\":");
            push_quoted_str(self.out, title);
        }
        if !detail.is_empty() {
            self.out.push_str(",\"detail\":");
            push_quoted_str(self.out, detail);
        }
        self.out.push_str(",\"buttons\":[");
        for (idx, btn) in buttons.enumerate() {
            if idx > 0 {
                self.out.push(',');
            }
            self.out.push_str("{\"label\":");
            push_quoted_str(self.out, btn.label);
            self.out.push_str(",\"press\":");
            match btn.press {
                VrMenuPressView::Run { id, subject } => {
                    self.out.push_str("{\"does\":\"run\",\"id\":");
                    push_quoted_str(self.out, id);
                    if let Some(sub) = subject {
                        self.out.push_str(",\"subject\":");
                        push_quoted_str(self.out, sub);
                    }
                    self.out.push('}');
                }
                VrMenuPressView::Open { page } => {
                    self.out.push_str("{\"does\":\"open\",\"page\":");
                    push_quoted_str(self.out, page);
                    self.out.push('}');
                }
            }
            self.out.push_str(",\"style\":");
            push_quoted_str(self.out, btn.style);
            if !btn.running.is_empty() {
                self.out.push_str(",\"running\":");
                push_quoted_str(self.out, btn.running);
            }
            if btn.busy {
                self.out.push_str(",\"busy\":true");
            }
            self.out.push('}');
        }
        self.out.push(']');
        if !hint.is_empty() {
            self.out.push_str(",\"hint\":");
            push_quoted_str(self.out, hint);
        }
        self.out.push('}');
    }

    /// Closes the current page's `"items"` array and object.
    #[inline]
    pub fn end_page(&mut self) {
        self.out.push_str("]}");
    }

    /// Closes the `"pages"` array and root `vr-menu.json` object.
    #[inline]
    pub fn finish(self) {
        self.out.push_str("]}");
    }
}

/// Inline stack-backed UTF-8 task name (up to 64 bytes with zero heap allocation, spilling to
/// `String` only for longer names).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StackTaskName {
    /// Stack-resident UTF-8 bytes in `buf[..len as usize]`.
    Inline {
        /// UTF-8 byte storage.
        buf: [u8; 64],
        /// Valid byte count inside `buf`.
        len: u8,
    },
    /// Heap fallback when the task name exceeds 64 bytes.
    Spill(String),
}

impl StackTaskName {
    /// Copies `name` inline when `name.len() <= 64`, or allocates a `String` otherwise.
    #[inline]
    pub fn from_str_inline(name: &str) -> Self {
        let bytes = name.as_bytes();
        if bytes.len() <= 64 {
            let mut buf = [0u8; 64];
            buf[..bytes.len()].copy_from_slice(bytes);
            Self::Inline {
                buf,
                len: bytes.len() as u8,
            }
        } else {
            Self::Spill(String::from(name))
        }
    }

    /// Borrows the stored task name as `&str`.
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Inline { buf, len } => {
                core::str::from_utf8(&buf[..usize::from(*len)]).unwrap_or("")
            }
            Self::Spill(s) => s.as_str(),
        }
    }
}
