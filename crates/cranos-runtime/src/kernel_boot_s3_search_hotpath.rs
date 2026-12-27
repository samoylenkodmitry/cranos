#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path helpers for bare-metal kernel boot, S3 sleep,
//! warm handoff, RAM search indexing, USB sticks, session teardown, snapshot store
//! creation, and network task coordination.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::desktop_services_hotpath::find_ascii_ci_pos;
use crate::dev_loop::hex_decode_32;
use crate::toolchain_bootstrap::{
    BootstrapChain, BootstrapStage, DifferentialCase, DifferentialCorpus, StageProvenance,
};
use crate::warm_handoff::PAGE_SIZE;

const DEC_PAIRS: [&str; 100] = [
    "00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14", "15",
    "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",
    "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47",
    "48", "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "60", "61", "62", "63",
    "64", "65", "66", "67", "68", "69", "70", "71", "72", "73", "74", "75", "76", "77", "78", "79",
    "80", "81", "82", "83", "84", "85", "86", "87", "88", "89", "90", "91", "92", "93", "94", "95",
    "96", "97", "98", "99",
];

const HEX_PAIRS: [&str; 256] = [
    "00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "0a", "0b", "0c", "0d", "0e", "0f",
    "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "1a", "1b", "1c", "1d", "1e", "1f",
    "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "2a", "2b", "2c", "2d", "2e", "2f",
    "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "3a", "3b", "3c", "3d", "3e", "3f",
    "40", "41", "42", "43", "44", "45", "46", "47", "48", "49", "4a", "4b", "4c", "4d", "4e", "4f",
    "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "5a", "5b", "5c", "5d", "5e", "5f",
    "60", "61", "62", "63", "64", "65", "66", "67", "68", "69", "6a", "6b", "6c", "6d", "6e", "6f",
    "70", "71", "72", "73", "74", "75", "76", "77", "78", "79", "7a", "7b", "7c", "7d", "7e", "7f",
    "80", "81", "82", "83", "84", "85", "86", "87", "88", "89", "8a", "8b", "8c", "8d", "8e", "8f",
    "90", "91", "92", "93", "94", "95", "96", "97", "98", "99", "9a", "9b", "9c", "9d", "9e", "9f",
    "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "aa", "ab", "ac", "ad", "ae", "af",
    "b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9", "ba", "bb", "bc", "bd", "be", "bf",
    "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "ca", "cb", "cc", "cd", "ce", "cf",
    "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "da", "db", "dc", "dd", "de", "df",
    "e0", "e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "ea", "eb", "ec", "ed", "ee", "ef",
    "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "fa", "fb", "fc", "fd", "fe", "ff",
];

const HEX_BYTES: &[u8; 16] = b"0123456789abcdef";

const MAX_JSON_DEPTH: usize = 64;

/// Appends an unsigned 64-bit integer in base-10 ASCII to `out` without `core::fmt`.
#[inline]
pub fn push_u64_dec(out: &mut String, mut n: u64) {
    if n < 10 {
        out.push((b'0' + n as u8) as char);
        return;
    }
    if n < 100 {
        out.push_str(DEC_PAIRS[n as usize]);
        return;
    }
    let mut pairs = [0u8; 10];
    let mut count = 0usize;
    while n >= 100 {
        pairs[count] = (n % 100) as u8;
        n /= 100;
        count += 1;
    }
    if n < 10 {
        out.push((b'0' + n as u8) as char);
    } else {
        out.push_str(DEC_PAIRS[n as usize]);
    }
    while count > 0 {
        count -= 1;
        out.push_str(DEC_PAIRS[pairs[count] as usize]);
    }
}

/// Appends a signed 64-bit integer in base-10 ASCII to `out` without `core::fmt`.
#[inline]
pub fn push_i64_dec(out: &mut String, n: i64) {
    if n < 0 {
        out.push('-');
        push_u64_dec(out, n.unsigned_abs());
    } else {
        push_u64_dec(out, n as u64);
    }
}

/// Appends a 32-byte digest as 64 lowercase hex characters without `core::fmt`.
#[inline]
pub fn push_hex_32(out: &mut String, hash: &[u8; 32]) {
    for &b in hash {
        out.push_str(HEX_PAIRS[b as usize]);
    }
}

/// Replaces `out` with `prefix` followed by `suffix` without `core::fmt`.
#[inline]
pub fn write_prefixed_str_into(out: &mut String, prefix: &str, suffix: &str) {
    out.clear();
    out.push_str(prefix);
    out.push_str(suffix);
}

/// Formats `prefix` + `suffix` in a single pre-sized allocation without `core::fmt`.
#[inline]
pub fn format_prefixed_str(prefix: &str, suffix: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + suffix.len());
    out.push_str(prefix);
    out.push_str(suffix);
    out
}

// ---------------------------------------------------------------------------
// Strict zero-DOM RFC 8259 JSON scanner (shared by sticks, boot_budget, bootstrap)
// ---------------------------------------------------------------------------

struct JsonScanner<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonScanner<'a> {
    #[inline]
    const fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn scan_string_raw(&mut self) -> Result<&'a str, &'static str> {
        let start = self.pos;
        if self.peek() != Some(b'"') {
            return Err("expected string");
        }
        self.pos += 1;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(&self.src[start..self.pos]);
            }
            if b < 0x20 {
                return Err("unescaped control character in string");
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err("unterminated escape sequence");
                };
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        self.pos += 1;
                    }
                    b'u' => {
                        self.pos += 1;
                        let code = self.read_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("unpaired high surrogate in string");
                            }
                            self.pos += 2;
                            let low = self.read_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid low surrogate in string");
                            }
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err("unpaired low surrogate in string");
                        }
                    }
                    _ => return Err("invalid escape character in string"),
                }
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated string")
    }

    fn read_hex4(&mut self) -> Result<u16, &'static str> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated unicode escape");
        }
        let mut v = 0u16;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err("invalid hex digit in unicode escape"),
            };
            v = (v << 4) | d;
        }
        self.pos += 4;
        Ok(v)
    }

    fn scan_number_raw(&mut self) -> Result<&'a str, &'static str> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid number"),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("missing fractional digits in number");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("missing exponent digits in number");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(&self.src[start..self.pos])
    }

    fn scan_value_raw(&mut self, depth: usize) -> Result<&'a str, &'static str> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded");
        }
        self.skip_ws();
        let start = self.pos;
        let Some(b) = self.peek() else {
            return Err("unexpected end of JSON input");
        };
        match b {
            b'"' => self.scan_string_raw(),
            b'-' | b'0'..=b'9' => self.scan_number_raw(),
            b't' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Ok(&self.src[start..self.pos])
                } else {
                    Err("invalid literal")
                }
            }
            b'f' => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Ok(&self.src[start..self.pos])
                } else {
                    Err("invalid literal")
                }
            }
            b'n' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(&self.src[start..self.pos])
                } else {
                    Err("invalid literal")
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(&self.src[start..self.pos]);
                }
                loop {
                    let _ = self.scan_value_raw(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                        }
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(&self.src[start..self.pos]);
                        }
                        _ => return Err("expected ',' or ']' in array"),
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(&self.src[start..self.pos]);
                }
                loop {
                    self.skip_ws();
                    let _ = self.scan_string_raw()?;
                    self.skip_ws();
                    if self.peek() != Some(b':') {
                        return Err("expected ':' after object key");
                    }
                    self.pos += 1;
                    let _ = self.scan_value_raw(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                        }
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(&self.src[start..self.pos]);
                        }
                        _ => return Err("expected ',' or '}' in object"),
                    }
                }
            }
            _ => Err("unexpected token in JSON"),
        }
    }

    fn for_each_object_entry(
        &mut self,
        depth: usize,
        mut on_entry: impl FnMut(Cow<'a, str>, &'a str),
    ) -> Result<(), &'static str> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded");
        }
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err("expected JSON object");
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            let raw_key = self.scan_string_raw()?;
            let key = decode_json_string_raw(raw_key)?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected ':' after object key");
            }
            self.pos += 1;
            let raw_val = self.scan_value_raw(depth + 1)?;
            on_entry(key, raw_val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err("expected ',' or '}' in object"),
            }
        }
    }
}

#[inline]
fn decode_json_string_raw(raw: &str) -> Result<Cow<'_, str>, &'static str> {
    let bytes = raw.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'"' || bytes[bytes.len() - 1] != b'"' {
        return Err("not a JSON string");
    }
    let inner = &raw[1..raw.len() - 1];
    let ib = inner.as_bytes();
    if !ib.contains(&b'\\') {
        return Ok(Cow::Borrowed(inner));
    }
    let mut out = String::with_capacity(inner.len());
    let mut i = 0usize;
    let mut run_start = 0usize;
    while i < ib.len() {
        if ib[i] != b'\\' {
            i += 1;
            continue;
        }
        if run_start < i {
            out.push_str(&inner[run_start..i]);
        }
        i += 1;
        let Some(&esc) = ib.get(i) else {
            return Err("unterminated escape");
        };
        match esc {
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
                out.push('\u{0008}');
                i += 1;
            }
            b'f' => {
                out.push('\u{000C}');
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
                i += 1;
                let code = parse_hex4_slice(ib, i)?;
                i += 4;
                if (0xD800..=0xDBFF).contains(&code) {
                    if ib.get(i..i + 2) != Some(b"\\u") {
                        return Err("unpaired high surrogate");
                    }
                    i += 2;
                    let low = parse_hex4_slice(ib, i)?;
                    i += 4;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err("invalid low surrogate");
                    }
                    let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                    let ch = char::from_u32(cp).ok_or("invalid unicode scalar")?;
                    out.push(ch);
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    return Err("unpaired low surrogate");
                } else {
                    let ch = char::from_u32(code as u32).ok_or("invalid unicode scalar")?;
                    out.push(ch);
                }
            }
            _ => return Err("invalid escape"),
        }
        run_start = i;
    }
    if run_start < ib.len() {
        out.push_str(&inner[run_start..]);
    }
    Ok(Cow::Owned(out))
}

#[inline]
fn parse_hex4_slice(bytes: &[u8], off: usize) -> Result<u16, &'static str> {
    if off + 4 > bytes.len() {
        return Err("truncated unicode escape");
    }
    let mut v = 0u16;
    for &b in &bytes[off..off + 4] {
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u16,
            b'a'..=b'f' => (b - b'a' + 10) as u16,
            b'A'..=b'F' => (b - b'A' + 10) as u16,
            _ => return Err("invalid hex digit"),
        };
        v = (v << 4) | d;
    }
    Ok(v)
}

#[inline]
fn parse_raw_json_u64(raw: &str) -> Option<u64> {
    let b = raw.as_bytes();
    if b.is_empty() || b[0] == b'-' || b.contains(&b'.') || b.contains(&b'e') || b.contains(&b'E') {
        return None;
    }
    raw.parse::<u64>().ok()
}

#[inline]
fn parse_raw_json_i64(raw: &str) -> Option<i64> {
    let b = raw.as_bytes();
    if b.is_empty() || b.contains(&b'.') || b.contains(&b'e') || b.contains(&b'E') {
        return None;
    }
    raw.parse::<i64>().ok()
}

// ---------------------------------------------------------------------------
// 1. toolchain_bootstrap.rs: zero-DOM JSON parsers & error builders
// ---------------------------------------------------------------------------

/// Structured parse error emitted by zero-DOM bootstrap HTTP request parsers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootstrapParseErr {
    /// Machine-readable error code (`"invalid_json"`, `"invalid_field"`, `"invalid_request"`).
    pub code: &'static str,
    /// Human-readable error message matching `toolchain_bootstrap.rs` byte-for-byte.
    pub message: String,
}

impl BootstrapParseErr {
    #[inline]
    fn new(code: &'static str, message: String) -> Self {
        Self { code, message }
    }

    #[inline]
    fn static_msg(code: &'static str, message: &'static str) -> Self {
        Self {
            code,
            message: String::from(message),
        }
    }
}

/// Parsed payload for `POST /build/bootstrap/verify`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedBootstrapVerifyRequest {
    /// Optional factory recovery seed record (`"recovery"`).
    pub recovery: Option<StageProvenance>,
    /// Optional full A -> B -> C + differential chain.
    pub chain: Option<BootstrapChain>,
}

/// Formats a `"bootstrap ledger store unavailable: {reason}"` error without `core::fmt`.
#[inline]
pub fn format_bootstrap_store_unavailable(reason: &str) -> String {
    format_prefixed_str("bootstrap ledger store unavailable: ", reason)
}

fn format_invalid_field_msg(field: &str, suffix: &str) -> String {
    let mut out = String::with_capacity(9 + field.len() + suffix.len());
    out.push_str("field '");
    out.push_str(field);
    out.push('\'');
    out.push_str(suffix);
    out
}

fn validate_top_level_object<'a>(
    body: &'a str,
    allow_empty: bool,
    on_entry: impl FnMut(Cow<'a, str>, &'a str),
) -> Result<(), BootstrapParseErr> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        if allow_empty {
            return Ok(());
        }
        return Err(BootstrapParseErr::static_msg(
            "invalid_json",
            "request body is empty",
        ));
    }
    let mut probe = JsonScanner::new(trimmed);
    let first = probe.peek();
    if first != Some(b'{') {
        // Distinguish invalid JSON from valid non-object JSON (matches serde_json order).
        probe
            .scan_value_raw(0)
            .and_then(|_| {
                probe.skip_ws();
                if probe.is_eof() {
                    Ok(())
                } else {
                    Err("trailing characters")
                }
            })
            .map_err(|e| {
                BootstrapParseErr::new(
                    "invalid_json",
                    format_prefixed_str("invalid JSON body: ", e),
                )
            })?;
        return Err(BootstrapParseErr::static_msg(
            "invalid_json",
            "request body must be a JSON object",
        ));
    }
    let mut scanner = JsonScanner::new(trimmed);
    scanner.for_each_object_entry(0, on_entry).map_err(|e| {
        BootstrapParseErr::new(
            "invalid_json",
            format_prefixed_str("invalid JSON body: ", e),
        )
    })?;
    scanner.skip_ws();
    if !scanner.is_eof() {
        return Err(BootstrapParseErr::new(
            "invalid_json",
            String::from("invalid JSON body: trailing characters"),
        ));
    }
    Ok(())
}

fn parse_req_hash32(raw: Option<&str>, field: &str) -> Result<[u8; 32], BootstrapParseErr> {
    let Some(token) = raw else {
        return Err(BootstrapParseErr::new(
            "invalid_field",
            format_invalid_field_msg(field, " must be a 64-character hex SHA-256 string"),
        ));
    };
    let Ok(s) = decode_json_string_raw(token) else {
        return Err(BootstrapParseErr::new(
            "invalid_field",
            format_invalid_field_msg(field, " must be a 64-character hex SHA-256 string"),
        ));
    };
    hex_decode_32(&s).map_err(|e| {
        let mut msg = String::with_capacity(11 + field.len() + e.len());
        msg.push_str("field '");
        msg.push_str(field);
        msg.push_str("': ");
        msg.push_str(e);
        BootstrapParseErr::new("invalid_field", msg)
    })
}

fn parse_opt_hash32(raw: Option<&str>, field: &str) -> Result<Option<[u8; 32]>, BootstrapParseErr> {
    match raw {
        None | Some("null") => Ok(None),
        Some(token) if token.starts_with('"') => {
            let s = decode_json_string_raw(token).map_err(|e| {
                BootstrapParseErr::new("invalid_field", format_invalid_field_msg(field, e))
            })?;
            hex_decode_32(&s).map(Some).map_err(|e| {
                let mut msg = String::with_capacity(11 + field.len() + e.len());
                msg.push_str("field '");
                msg.push_str(field);
                msg.push_str("': ");
                msg.push_str(e);
                BootstrapParseErr::new("invalid_field", msg)
            })
        }
        Some(_) => Err(BootstrapParseErr::new(
            "invalid_field",
            format_invalid_field_msg(field, " must be a 64-character hex SHA-256 string or null"),
        )),
    }
}

fn parse_req_string(
    raw: Option<&str>,
    field: &str,
    allow_empty: bool,
) -> Result<String, BootstrapParseErr> {
    if let Some(token) = raw
        && let Ok(s) = decode_json_string_raw(token)
        && (allow_empty || !s.trim().is_empty())
    {
        return Ok(s.into_owned());
    }
    Err(BootstrapParseErr::new(
        "invalid_field",
        format_invalid_field_msg(field, " must be a valid string"),
    ))
}

fn parse_req_i32(raw: Option<&str>, field: &str) -> Result<i32, BootstrapParseErr> {
    raw.and_then(parse_raw_json_i64)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| {
            BootstrapParseErr::new(
                "invalid_field",
                format_invalid_field_msg(field, " must be a 32-bit integer"),
            )
        })
}

fn parse_stage_inline(
    scanner: &mut JsonScanner<'_>,
    default_stage: BootstrapStage,
) -> Result<Result<StageProvenance, BootstrapParseErr>, &'static str> {
    scanner.skip_ws();
    if scanner.peek() != Some(b'{') {
        let _ = scanner.scan_value_raw(1)?;
        return Ok(Err(BootstrapParseErr::static_msg(
            "invalid_field",
            "stage record must be a JSON object",
        )));
    }
    let mut stage_raw: Option<&str> = None;
    let mut compiler_raw: Option<&str> = None;
    let mut parent_raw: Option<&str> = None;
    let mut linker_raw: Option<&str> = None;
    let mut sysroot_raw: Option<&str> = None;
    let mut source_raw: Option<&str> = None;
    let mut target_raw: Option<&str> = None;
    let mut flags_raw: Option<&str> = None;
    let mut artifact_raw: Option<&str> = None;
    let mut kernel_raw: Option<&str> = None;

    scanner.for_each_object_entry(1, |k, v| match k.as_ref() {
        "stage" => stage_raw = Some(v),
        "compiler_sha256" => compiler_raw = Some(v),
        "parent_compiler_sha256" => parent_raw = Some(v),
        "linker_sha256" => linker_raw = Some(v),
        "sysroot_manifest_sha256" => sysroot_raw = Some(v),
        "source_closure_sha256" => source_raw = Some(v),
        "target_triple" => target_raw = Some(v),
        "deterministic_flags" => flags_raw = Some(v),
        "built_artifact_sha256" => artifact_raw = Some(v),
        "built_kernel_sha256" => kernel_raw = Some(v),
        _ => {}
    })?;

    Ok((|| {
        let stage = match stage_raw {
            None => default_stage,
            Some(token) if token.starts_with('"') => {
                let s = decode_json_string_raw(token).map_err(|_| {
                    BootstrapParseErr::static_msg(
                        "invalid_field",
                        "field 'stage' must be 'stage_a', 'stage_b', or 'stage_c'",
                    )
                })?;
                match s.as_ref() {
                    "stage_a" => BootstrapStage::StageA,
                    "stage_b" => BootstrapStage::StageB,
                    "stage_c" => BootstrapStage::StageC,
                    other => {
                        let mut msg = String::with_capacity(16 + other.len());
                        msg.push_str("unknown stage '");
                        msg.push_str(other);
                        msg.push('\'');
                        return Err(BootstrapParseErr::new("invalid_field", msg));
                    }
                }
            }
            Some(_) => {
                return Err(BootstrapParseErr::static_msg(
                    "invalid_field",
                    "field 'stage' must be 'stage_a', 'stage_b', or 'stage_c'",
                ));
            }
        };

        Ok(StageProvenance {
            stage,
            compiler_sha256: parse_req_hash32(compiler_raw, "compiler_sha256")?,
            parent_compiler_sha256: parse_opt_hash32(parent_raw, "parent_compiler_sha256")?,
            linker_sha256: parse_req_hash32(linker_raw, "linker_sha256")?,
            sysroot_manifest_sha256: parse_req_hash32(sysroot_raw, "sysroot_manifest_sha256")?,
            source_closure_sha256: parse_req_hash32(source_raw, "source_closure_sha256")?,
            target_triple: parse_req_string(target_raw, "target_triple", false)?,
            deterministic_flags: match flags_raw {
                None => String::new(),
                Some(_) => parse_req_string(flags_raw, "deterministic_flags", true)?,
            },
            built_artifact_sha256: parse_req_hash32(artifact_raw, "built_artifact_sha256")?,
            built_kernel_sha256: parse_opt_hash32(kernel_raw, "built_kernel_sha256")?,
        })
    })())
}

struct ParsedDiffCaseFields {
    name: String,
    reference_output_sha256: [u8; 32],
    candidate_output_sha256: [u8; 32],
    reference_exit_code: i32,
    candidate_exit_code: i32,
}

enum ParsedDiffCaseSlot {
    NonObject,
    Case {
        explicit_ref: Option<Result<[u8; 32], BootstrapParseErr>>,
        fields: Result<ParsedDiffCaseFields, BootstrapParseErr>,
    },
}

fn parse_diff_case_inline(
    scanner: &mut JsonScanner<'_>,
) -> Result<ParsedDiffCaseSlot, &'static str> {
    scanner.skip_ws();
    if scanner.peek() != Some(b'{') {
        let _ = scanner.scan_value_raw(3)?;
        return Ok(ParsedDiffCaseSlot::NonObject);
    }
    let mut c_ref_raw: Option<&str> = None;
    let mut c_name_raw: Option<&str> = None;
    let mut c_ref_out_raw: Option<&str> = None;
    let mut c_cand_out_raw: Option<&str> = None;
    let mut c_ref_exit_raw: Option<&str> = None;
    let mut c_cand_exit_raw: Option<&str> = None;

    scanner.for_each_object_entry(3, |k, v| match k.as_ref() {
        "reference_rustc_sha256" => c_ref_raw = Some(v),
        "name" => c_name_raw = Some(v),
        "reference_output_sha256" => c_ref_out_raw = Some(v),
        "candidate_output_sha256" => c_cand_out_raw = Some(v),
        "reference_exit_code" => c_ref_exit_raw = Some(v),
        "candidate_exit_code" => c_cand_exit_raw = Some(v),
        _ => {}
    })?;

    let explicit_ref = c_ref_raw.map(|tok| parse_req_hash32(Some(tok), "reference_rustc_sha256"));
    let fields = (|| {
        Ok(ParsedDiffCaseFields {
            name: parse_req_string(c_name_raw, "name", false)?,
            reference_output_sha256: parse_req_hash32(c_ref_out_raw, "reference_output_sha256")?,
            candidate_output_sha256: parse_req_hash32(c_cand_out_raw, "candidate_output_sha256")?,
            reference_exit_code: parse_req_i32(c_ref_exit_raw, "reference_exit_code")?,
            candidate_exit_code: parse_req_i32(c_cand_exit_raw, "candidate_exit_code")?,
        })
    })();
    Ok(ParsedDiffCaseSlot::Case {
        explicit_ref,
        fields,
    })
}

fn parse_differential_inline(
    scanner: &mut JsonScanner<'_>,
) -> Result<Result<DifferentialCorpus, BootstrapParseErr>, &'static str> {
    scanner.skip_ws();
    if scanner.peek() != Some(b'{') {
        let _ = scanner.scan_value_raw(1)?;
        return Ok(Err(BootstrapParseErr::static_msg(
            "invalid_field",
            "field 'differential' must be a JSON object",
        )));
    }
    scanner.pos += 1;
    scanner.skip_ws();

    let mut ref_rustc_raw: Option<&str> = None;
    let mut cases_slots: Option<Vec<ParsedDiffCaseSlot>> = None;
    let mut cases_not_array = false;

    if scanner.peek() == Some(b'}') {
        scanner.pos += 1;
    } else {
        loop {
            scanner.skip_ws();
            let raw_key = scanner.scan_string_raw()?;
            let key = decode_json_string_raw(raw_key)?;
            scanner.skip_ws();
            if scanner.peek() != Some(b':') {
                return Err("expected ':' after object key");
            }
            scanner.pos += 1;
            scanner.skip_ws();
            match key.as_ref() {
                "reference_rustc_sha256" => {
                    ref_rustc_raw = Some(scanner.scan_value_raw(2)?);
                }
                "cases" => {
                    if scanner.peek() != Some(b'[') {
                        let _ = scanner.scan_value_raw(2)?;
                        cases_slots = None;
                        cases_not_array = true;
                    } else {
                        scanner.pos += 1;
                        scanner.skip_ws();
                        let mut slots = Vec::with_capacity(8);
                        if scanner.peek() == Some(b']') {
                            scanner.pos += 1;
                        } else {
                            loop {
                                slots.push(parse_diff_case_inline(scanner)?);
                                scanner.skip_ws();
                                match scanner.peek() {
                                    Some(b',') => scanner.pos += 1,
                                    Some(b']') => {
                                        scanner.pos += 1;
                                        break;
                                    }
                                    _ => return Err("expected ',' or ']' in array"),
                                }
                            }
                        }
                        cases_slots = Some(slots);
                        cases_not_array = false;
                    }
                }
                _ => {
                    let _ = scanner.scan_value_raw(2)?;
                }
            }
            scanner.skip_ws();
            match scanner.peek() {
                Some(b',') => scanner.pos += 1,
                Some(b'}') => {
                    scanner.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or '}' in object"),
            }
        }
    }

    Ok((|| {
        let reference_rustc_sha256 = parse_req_hash32(ref_rustc_raw, "reference_rustc_sha256")?;
        let Some(slots) = cases_slots.filter(|_| !cases_not_array) else {
            return Err(BootstrapParseErr::static_msg(
                "invalid_field",
                "field 'differential.cases' must be an array",
            ));
        };
        let mut cases = Vec::with_capacity(slots.len());
        for slot in slots {
            match slot {
                ParsedDiffCaseSlot::NonObject => {
                    return Err(BootstrapParseErr::static_msg(
                        "invalid_field",
                        "each differential case must be a JSON object",
                    ));
                }
                ParsedDiffCaseSlot::Case {
                    explicit_ref,
                    fields,
                } => {
                    let case_ref = match explicit_ref {
                        None => reference_rustc_sha256,
                        Some(res) => res?,
                    };
                    let f = fields?;
                    cases.push(DifferentialCase {
                        name: f.name,
                        reference_rustc_sha256: case_ref,
                        reference_output_sha256: f.reference_output_sha256,
                        candidate_output_sha256: f.candidate_output_sha256,
                        reference_exit_code: f.reference_exit_code,
                        candidate_exit_code: f.candidate_exit_code,
                    });
                }
            }
        }
        Ok(DifferentialCorpus {
            reference_rustc_sha256,
            cases,
        })
    })())
}

/// Parses `POST /build/bootstrap/verify` JSON in a single pass without allocating a
/// `serde_json::Value` DOM or re-scanning nested objects.
pub fn parse_bootstrap_verify_request(
    body: &str,
) -> Result<ParsedBootstrapVerifyRequest, BootstrapParseErr> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(BootstrapParseErr::static_msg(
            "invalid_json",
            "request body is empty",
        ));
    }
    let mut probe = JsonScanner::new(trimmed);
    if probe.peek() != Some(b'{') {
        probe
            .scan_value_raw(0)
            .and_then(|_| {
                probe.skip_ws();
                if probe.is_eof() {
                    Ok(())
                } else {
                    Err("trailing characters")
                }
            })
            .map_err(|e| {
                BootstrapParseErr::new(
                    "invalid_json",
                    format_prefixed_str("invalid JSON body: ", e),
                )
            })?;
        return Err(BootstrapParseErr::static_msg(
            "invalid_json",
            "request body must be a JSON object",
        ));
    }

    let mut recovery_res: Option<Result<StageProvenance, BootstrapParseErr>> = None;
    let mut stage_a_res: Option<Result<StageProvenance, BootstrapParseErr>> = None;
    let mut stage_b_res: Option<Result<StageProvenance, BootstrapParseErr>> = None;
    let mut stage_c_res: Option<Result<StageProvenance, BootstrapParseErr>> = None;
    let mut diff_res: Option<Result<DifferentialCorpus, BootstrapParseErr>> = None;

    let mut scanner = JsonScanner::new(trimmed);
    let syntax_res: Result<(), &'static str> = (|| {
        scanner.pos += 1;
        scanner.skip_ws();
        if scanner.peek() == Some(b'}') {
            scanner.pos += 1;
        } else {
            loop {
                scanner.skip_ws();
                let raw_key = scanner.scan_string_raw()?;
                let key = decode_json_string_raw(raw_key)?;
                scanner.skip_ws();
                if scanner.peek() != Some(b':') {
                    return Err("expected ':' after object key");
                }
                scanner.pos += 1;
                match key.as_ref() {
                    "recovery" => {
                        recovery_res =
                            Some(parse_stage_inline(&mut scanner, BootstrapStage::StageA)?);
                    }
                    "stage_a" => {
                        stage_a_res =
                            Some(parse_stage_inline(&mut scanner, BootstrapStage::StageA)?);
                    }
                    "stage_b" => {
                        stage_b_res =
                            Some(parse_stage_inline(&mut scanner, BootstrapStage::StageB)?);
                    }
                    "stage_c" => {
                        stage_c_res =
                            Some(parse_stage_inline(&mut scanner, BootstrapStage::StageC)?);
                    }
                    "differential" => {
                        diff_res = Some(parse_differential_inline(&mut scanner)?);
                    }
                    _ => {
                        let _ = scanner.scan_value_raw(1)?;
                    }
                }
                scanner.skip_ws();
                match scanner.peek() {
                    Some(b',') => scanner.pos += 1,
                    Some(b'}') => {
                        scanner.pos += 1;
                        break;
                    }
                    _ => return Err("expected ',' or '}' in object"),
                }
            }
        }
        scanner.skip_ws();
        if !scanner.is_eof() {
            return Err("trailing characters");
        }
        Ok(())
    })();
    syntax_res.map_err(|e| {
        BootstrapParseErr::new(
            "invalid_json",
            format_prefixed_str("invalid JSON body: ", e),
        )
    })?;

    let recovery = match recovery_res {
        Some(r) => Some(r?),
        None => None,
    };
    let has_chain = stage_a_res.is_some()
        || stage_b_res.is_some()
        || stage_c_res.is_some()
        || diff_res.is_some();

    if !has_chain {
        if recovery.is_none() {
            return Err(BootstrapParseErr::static_msg(
                "invalid_request",
                "provide either 'recovery' seed or full ('stage_a', 'stage_b', 'stage_c', 'differential') chain",
            ));
        }
        return Ok(ParsedBootstrapVerifyRequest {
            recovery,
            chain: None,
        });
    }

    let stage_a = stage_a_res.ok_or_else(|| {
        BootstrapParseErr::static_msg("invalid_field", "missing 'stage_a' object")
    })??;
    let stage_b = stage_b_res.ok_or_else(|| {
        BootstrapParseErr::static_msg("invalid_field", "missing 'stage_b' object")
    })??;
    let stage_c = stage_c_res.ok_or_else(|| {
        BootstrapParseErr::static_msg("invalid_field", "missing 'stage_c' object")
    })??;
    let differential = diff_res.ok_or_else(|| {
        BootstrapParseErr::static_msg("invalid_field", "missing 'differential' object")
    })??;

    Ok(ParsedBootstrapVerifyRequest {
        recovery,
        chain: Some(BootstrapChain {
            stage_a,
            stage_b,
            stage_c,
            differential,
        }),
    })
}

/// Parses `POST /build/bootstrap/promote` JSON directly without allocating a `serde_json::Value` DOM.
pub fn parse_bootstrap_promote_request(body: &str) -> Result<[u8; 32], BootstrapParseErr> {
    let mut hash_raw: Option<&str> = None;
    validate_top_level_object(body, false, |k, v| {
        if k.as_ref() == "provenance_hash" {
            hash_raw = Some(v);
        }
    })?;
    parse_req_hash32(hash_raw, "provenance_hash")
}

/// Parses `POST /build/bootstrap/rollback` JSON directly without allocating a `serde_json::Value` DOM.
pub fn parse_bootstrap_rollback_request(
    body: &str,
) -> Result<(&'static str, Cow<'_, str>), BootstrapParseErr> {
    let mut target_raw: Option<&str> = None;
    let mut reason_raw: Option<&str> = None;
    validate_top_level_object(body, true, |k, v| match k.as_ref() {
        "target" => target_raw = Some(v),
        "reason" => reason_raw = Some(v),
        _ => {}
    })?;

    let target: &'static str = match target_raw {
        None => "auto",
        Some(token) if token.starts_with('"') => match decode_json_string_raw(token) {
            Ok(s) if s.as_ref() == "auto" => "auto",
            Ok(s) if s.as_ref() == "recovery" => "recovery",
            _ => {
                return Err(BootstrapParseErr::static_msg(
                    "invalid_field",
                    "field 'target' must be 'auto' or 'recovery'",
                ));
            }
        },
        Some(_) => {
            return Err(BootstrapParseErr::static_msg(
                "invalid_field",
                "field 'target' must be 'auto' or 'recovery'",
            ));
        }
    };

    let reason: Cow<'_, str> = match reason_raw {
        None => Cow::Borrowed("operator requested rollback"),
        Some(token) if token.starts_with('"') => decode_json_string_raw(token).map_err(|_| {
            BootstrapParseErr::static_msg("invalid_field", "field 'reason' must be a string")
        })?,
        Some(_) => {
            return Err(BootstrapParseErr::static_msg(
                "invalid_field",
                "field 'reason' must be a string",
            ));
        }
    };

    Ok((target, reason))
}

// ---------------------------------------------------------------------------
// 2. boot_slots.rs: zero-core::fmt path, notice, and digest mismatch builders
// ---------------------------------------------------------------------------

/// Selects which digest mismatch wording to emit for `boot_slots.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootSlotDigestMismatchKind {
    /// Requested digest mismatched staged slot image digest.
    SlotImage,
    /// Explicit path ELF digest mismatched expected digest.
    TargetElf,
}

/// Writes `"/esp{esp_index}/EFI/cranos/{name}"` into `out` without `core::fmt`.
#[inline]
pub fn write_esp_cranos_path_into(out: &mut String, esp_index: usize, name: &str) {
    out.clear();
    out.push_str("/esp");
    push_u64_dec(out, esp_index as u64);
    out.push_str("/EFI/cranos/");
    out.push_str(name);
}

/// Writes the ESP readback-verified write confirmation note into `out` without `core::fmt`.
#[inline]
pub fn write_boot_slot_write_note_into(out: &mut String, len: usize, name: &str) {
    out.clear();
    out.push_str("wrote ");
    push_u64_dec(out, len as u64);
    out.push_str(" bytes to ESP 'EFI/cranos/");
    out.push_str(name);
    out.push_str("' with readback verified");
}

/// Writes a SHA-256 digest mismatch error into `out` in one pass with zero intermediate hex `String`s.
#[inline]
pub fn write_boot_slot_digest_mismatch_into(
    out: &mut String,
    kind: BootSlotDigestMismatchKind,
    expected: &[u8; 32],
    actual: &[u8; 32],
) {
    out.clear();
    match kind {
        BootSlotDigestMismatchKind::SlotImage => {
            out.push_str("requested sha256 ");
            push_hex_32(out, expected);
            out.push_str(" does not match slot image digest ");
            push_hex_32(out, actual);
        }
        BootSlotDigestMismatchKind::TargetElf => {
            out.push_str("target ELF SHA-256 mismatch (expected ");
            push_hex_32(out, expected);
            out.push_str(", got ");
            push_hex_32(out, actual);
            out.push(')');
        }
    }
}

/// Writes `"[tool boot_slots({action}) -> ok|error]"` into `out` without `core::fmt`.
#[inline]
pub fn write_boot_slot_tool_display_into(out: &mut String, action: &str, ok: bool) {
    out.clear();
    out.push_str("[tool boot_slots(");
    out.push_str(action);
    out.push_str(if ok { ") -> ok]" } else { ") -> error]" });
}

/// Writes `"unknown action '{action}'"` into `out` without `core::fmt`.
#[inline]
pub fn write_boot_slot_unknown_action_into(out: &mut String, action: &str) {
    out.clear();
    out.push_str("unknown action '");
    out.push_str(action);
    out.push('\'');
}

// ---------------------------------------------------------------------------
// 3. boot_budget.rs: zero-DOM / zero-reserialization compare request extractor
// ---------------------------------------------------------------------------

/// Zero-copy extracted fields from `POST /boot/budget/compare` JSON request body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootCompareRequest<'a> {
    /// Raw JSON token for `"max_regression_pct"`, if present.
    pub raw_max_regression_pct: Option<&'a str>,
    /// Raw JSON token for `"max_regression_us"`, if present.
    pub raw_max_regression_us: Option<&'a str>,
    /// Non-empty trimmed `"profile"` string field, if present.
    pub profile: Option<Cow<'a, str>>,
    /// Zero-copy raw JSON slice of `"baseline"`, if present.
    pub baseline_raw: Option<&'a str>,
    /// Zero-copy raw JSON slice of `"candidate"`, if present.
    pub candidate_raw: Option<&'a str>,
}

/// Extracts `POST /boot/budget/compare` top-level fields in a single zero-DOM pass without
/// `serde_json::Value` allocation or re-serialization of `baseline` / `candidate`.
pub fn parse_boot_compare_request(body: &str) -> Result<BootCompareRequest<'_>, String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Err(String::from(
            "empty body; expected baseline /boot/trace JSON or {\"baseline\": ...}",
        ));
    }
    let mut probe = JsonScanner::new(trimmed);
    if probe.peek() != Some(b'{') {
        probe
            .scan_value_raw(0)
            .and_then(|_| {
                probe.skip_ws();
                if probe.is_eof() {
                    Ok(())
                } else {
                    Err("trailing characters")
                }
            })
            .map_err(|e| format_prefixed_str("invalid JSON request: ", e))?;
        return Err(String::from("JSON body must be an object"));
    }

    let mut raw_pct: Option<&str> = None;
    let mut raw_us: Option<&str> = None;
    let mut raw_profile: Option<&str> = None;
    let mut baseline_raw: Option<&str> = None;
    let mut candidate_raw: Option<&str> = None;

    let mut scanner = JsonScanner::new(trimmed);
    scanner
        .for_each_object_entry(0, |k, v| match k.as_ref() {
            "max_regression_pct" => raw_pct = Some(v),
            "max_regression_us" => raw_us = Some(v),
            "profile" => raw_profile = Some(v),
            "baseline" => baseline_raw = Some(v),
            "candidate" => candidate_raw = Some(v),
            _ => {}
        })
        .map_err(|e| format_prefixed_str("invalid JSON request: ", e))?;
    scanner.skip_ws();
    if !scanner.is_eof() {
        return Err(String::from("invalid JSON request: trailing characters"));
    }

    let profile = match raw_profile {
        Some(tok) if tok.starts_with('"') => decode_json_string_raw(tok)
            .ok()
            .filter(|s| !s.trim().is_empty()),
        _ => None,
    };

    Ok(BootCompareRequest {
        raw_max_regression_pct: raw_pct,
        raw_max_regression_us: raw_us,
        profile,
        baseline_raw,
        candidate_raw,
    })
}

/// Validates an optional raw JSON unsigned integer field for `boot_budget::compare_json`.
#[inline]
pub fn parse_boot_compare_opt_u64(raw: Option<&str>, key: &str) -> Result<Option<u64>, String> {
    let Some(token) = raw else {
        return Ok(None);
    };
    if token == "null" {
        return Ok(None);
    }
    parse_raw_json_u64(token).map(Some).ok_or_else(|| {
        let mut msg = String::with_capacity(34 + key.len());
        msg.push('\'');
        msg.push_str(key);
        msg.push_str("' must be an unsigned integer");
        msg
    })
}

// ---------------------------------------------------------------------------
// 4. s3_sleep.rs: stack-backed low-memory regions, blocker list, and refusal formatter
// ---------------------------------------------------------------------------

/// Stack-backed `< 1 MiB` region list (32 inline entries) with lazy heap spill for
/// zero-allocation `s3_sleep::find_low_trampoline_page`.
pub struct InlineLowRegions {
    inline: [(u64, u64, bool); 32],
    inline_len: usize,
    spill: Vec<(u64, u64, bool)>,
}

impl InlineLowRegions {
    /// Creates an empty inline region list with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [(0, 0, false); 32],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Appends one `(start, len, usable)` entry, spilling to heap only beyond 32 entries.
    #[inline]
    pub fn push(&mut self, region: (u64, u64, bool)) {
        if self.spill.is_empty() && self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = region;
            self.inline_len += 1;
        } else {
            if self.spill.is_empty() {
                self.spill.reserve(self.inline_len + 16);
                self.spill
                    .extend_from_slice(&self.inline[..self.inline_len]);
            }
            self.spill.push(region);
        }
    }

    /// Returns the recorded low-memory region slice.
    #[inline]
    pub fn as_slice(&self) -> &[(u64, u64, bool)] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.spill
        }
    }

    /// Resets the list while preserving any existing spill capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }
}

impl Default for InlineLowRegions {
    fn default() -> Self {
        Self::new()
    }
}

/// Fixed-capacity stack list of active ACPI S3 blockers (maximum 8 distinct blockers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3BlockerList {
    items: [&'static str; 8],
    len: usize,
}

impl S3BlockerList {
    /// Creates an empty blocker list with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            items: [""; 8],
            len: 0,
        }
    }

    /// Appends a static blocker name if capacity remains.
    #[inline]
    pub fn push(&mut self, name: &'static str) {
        if self.len < self.items.len() {
            self.items[self.len] = name;
            self.len += 1;
        }
    }

    /// Returns `true` when no blockers are active.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the active blocker slice.
    #[inline]
    pub fn as_slice(&self) -> &[&'static str] {
        &self.items[..self.len]
    }

    /// Materializes a `Vec` only when an owned API boundary requires it.
    #[inline]
    pub fn to_vec(&self) -> Vec<&'static str> {
        self.as_slice().to_vec()
    }
}

impl Default for S3BlockerList {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 5. warm_handoff.rs: stack SHA-256 hex, checked page layout, zero-fmt errors
// ---------------------------------------------------------------------------

/// Fixed 64-byte stack ASCII hex representation of a SHA-256 digest (zero heap allocation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackSha256Hex {
    buf: [u8; 64],
}

impl StackSha256Hex {
    /// Encodes a 32-byte digest into lowercase ASCII hex directly on the stack.
    #[inline]
    pub const fn from_digest(hash: &[u8; 32]) -> Self {
        let mut buf = [0u8; 64];
        let mut i = 0usize;
        while i < 32 {
            let b = hash[i];
            buf[i * 2] = HEX_BYTES[(b >> 4) as usize];
            buf[i * 2 + 1] = HEX_BYTES[(b & 0xF) as usize];
            i += 1;
        }
        Self { buf }
    }

    /// Returns the full 64-character lowercase hex digest as `&str`.
    #[inline]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf).unwrap_or("")
    }

    /// Returns the 16-character prefix used in kernel handoff logs.
    #[inline]
    pub fn prefix16(&self) -> &str {
        core::str::from_utf8(&self.buf[..16]).unwrap_or("")
    }
}

/// Checked page-count layout for `< 4 GiB` warm-handoff BootInfo and page tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandoffMetaPtLayout {
    pub regions_pages: usize,
    pub id_pd_pages: usize,
    pub kernel_pt_pages: usize,
    pub pt_pages: usize,
    pub total_pages: usize,
    pub total_bytes: usize,
}

/// Computes the `< 4 GiB` warm-handoff metadata + page-table block size using checked arithmetic.
#[inline]
pub fn plan_handoff_meta_pt_layout(
    max_phys: u64,
    image_size: u64,
    max_boot_regions: usize,
    region_size: usize,
    has_1gib: bool,
) -> Option<HandoffMetaPtLayout> {
    if image_size > crate::warm_handoff::MAX_IMAGE_MEMSZ {
        return None;
    }
    let page = PAGE_SIZE as usize;
    let region_bytes = max_boot_regions.checked_mul(region_size)?;
    let regions_pages = region_bytes.div_ceil(page);
    let id_pd_pages = if has_1gib {
        0usize
    } else {
        let clamped_phys = max_phys.max(64 * 1024 * 1024 * 1024);
        let gib = clamped_phys
            .saturating_add((1u64 << 30) - 1)
            .wrapping_shr(30)
            .clamp(1, 128);
        gib as usize
    };
    let img_pages = usize::try_from(image_size / PAGE_SIZE).ok()?;
    let kernel_pt_pages = img_pages.div_ceil(512).checked_add(8)?;
    let pt_pages = 16usize
        .checked_add(id_pd_pages)?
        .checked_add(kernel_pt_pages.checked_mul(2)?)?;
    let total_pages = 1usize
        .checked_add(regions_pages)?
        .checked_add(1)?
        .checked_add(pt_pages)?;
    let total_bytes = total_pages.checked_mul(page)?;
    Some(HandoffMetaPtLayout {
        regions_pages,
        id_pd_pages,
        kernel_pt_pages,
        pt_pages,
        total_pages,
        total_bytes,
    })
}

/// Writes `"out of memory allocating {kib} KiB for warm handoff"` into `out` without `core::fmt`.
#[inline]
pub fn write_warm_oom_error_into(out: &mut String, kib: usize) {
    out.clear();
    out.push_str("out of memory allocating ");
    push_u64_dec(out, kib as u64);
    out.push_str(" KiB for warm handoff");
}

/// Writes `"invalid warm-handoff trampoline size {code_len}"` into `out` without `core::fmt`.
#[inline]
pub fn write_warm_trampoline_size_error_into(out: &mut String, code_len: usize) {
    out.clear();
    out.push_str("invalid warm-handoff trampoline size ");
    push_u64_dec(out, code_len as u64);
}

// ---------------------------------------------------------------------------
// 6. search_index.rs: reusable doc trigram/term extractor, query terms & sparse BM25
// ---------------------------------------------------------------------------

/// Reusable scratch buffers carried across documents during RAM search index construction so
/// steady-state indexing performs zero per-token `String` or per-document `BTreeMap` allocations.
#[derive(Default)]
pub struct DocIndexScratch {
    trigrams: Vec<u32>,
    word_bytes: Vec<u8>,
    word_spans: Vec<(u32, u16)>,
}

impl DocIndexScratch {
    /// Creates an empty document indexing scratch set.
    #[inline]
    pub const fn new() -> Self {
        Self {
            trigrams: Vec::new(),
            word_bytes: Vec::new(),
            word_spans: Vec::new(),
        }
    }

    /// Returns the unique sorted ASCII trigrams produced by [`Self::extract_trigrams`].
    #[inline]
    pub fn trigrams(&self) -> &[u32] {
        &self.trigrams
    }

    /// Extracts sorted, deduplicated lowercased printable-ASCII trigrams into the reused buffer.
    #[inline]
    pub fn extract_trigrams(&mut self, text: &str) -> &[u32] {
        self.trigrams.clear();
        let bytes = text.as_bytes();
        if bytes.len() >= 3 {
            let need = bytes.len().min(4096);
            if self.trigrams.capacity() < need {
                self.trigrams.reserve(need - self.trigrams.len());
            }
            for w in bytes.windows(3) {
                if w[0] >= 0x20
                    && w[1] >= 0x20
                    && w[2] >= 0x20
                    && w[0] < 0x7F
                    && w[1] < 0x7F
                    && w[2] < 0x7F
                {
                    let a = w[0].to_ascii_lowercase() as u32;
                    let b = w[1].to_ascii_lowercase() as u32;
                    let c = w[2].to_ascii_lowercase() as u32;
                    self.trigrams.push((a << 16) | (b << 8) | c);
                }
            }
            self.trigrams.sort_unstable();
            self.trigrams.dedup();
        }
        &self.trigrams
    }

    /// Tokenizes `text` into lowercased `[A-Za-z0-9_]` words (`2..=48` bytes), computes saturating
    /// `u16` per-document term frequencies in reused flat buffers (zero per-token `String` or
    /// `BTreeMap` allocations), and invokes `on_term(term, tf)` in sorted term order. Returns
    /// total token count (`tok_count`).
    #[inline]
    pub fn extract_terms(&mut self, text: &str, mut on_term: impl FnMut(&str, u16)) -> u32 {
        self.word_bytes.clear();
        self.word_spans.clear();
        let bytes = text.as_bytes();
        let mut tok_count = 0u32;
        let mut i = 0usize;
        while i < bytes.len() {
            if is_search_word_byte(bytes[i]) {
                let start = i;
                while i < bytes.len() && is_search_word_byte(bytes[i]) {
                    i += 1;
                }
                let len = i - start;
                if (2..=48).contains(&len) {
                    tok_count = tok_count.saturating_add(1);
                    let off = self.word_bytes.len();
                    if let Ok(off_u32) = u32::try_from(off) {
                        for &b in &bytes[start..i] {
                            self.word_bytes.push(b.to_ascii_lowercase());
                        }
                        self.word_spans.push((off_u32, len as u16));
                    }
                }
            } else {
                i += 1;
            }
        }

        let wb = &self.word_bytes;
        self.word_spans.sort_unstable_by(|&(s1, l1), &(s2, l2)| {
            wb[s1 as usize..s1 as usize + l1 as usize]
                .cmp(&wb[s2 as usize..s2 as usize + l2 as usize])
        });

        let mut idx = 0usize;
        let total_spans = self.word_spans.len();
        while idx < total_spans {
            let (s0, l0) = self.word_spans[idx];
            let slice0 = &wb[s0 as usize..s0 as usize + l0 as usize];
            let mut tf = 1u16;
            idx += 1;
            while idx < total_spans {
                let (s1, l1) = self.word_spans[idx];
                if &wb[s1 as usize..s1 as usize + l1 as usize] == slice0 {
                    tf = tf.saturating_add(1);
                    idx += 1;
                } else {
                    break;
                }
            }
            if let Ok(term) = core::str::from_utf8(slice0) {
                on_term(term, tf);
            }
        }
        tok_count
    }
}

#[inline]
const fn is_search_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Stack-first lowercased, sorted, deduplicated query-term tokenizer (up to 32 inline terms /
/// 512 bytes with zero heap allocation, spilling lazily on huge queries).
pub struct QueryTermsBuf {
    inline_bytes: [u8; 512],
    inline_bytes_len: usize,
    inline_spans: [(u16, u16); 32],
    inline_count: usize,
    spill: Vec<String>,
}

impl QueryTermsBuf {
    /// Tokenizes `needle` into unique sorted lowercased `[A-Za-z0-9_]` terms (`2..=48` bytes).
    #[inline]
    pub fn tokenize(needle: &str) -> Self {
        let mut out = Self {
            inline_bytes: [0u8; 512],
            inline_bytes_len: 0,
            inline_spans: [(0, 0); 32],
            inline_count: 0,
            spill: Vec::new(),
        };
        let bytes = needle.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if is_search_word_byte(bytes[i]) {
                let start = i;
                while i < bytes.len() && is_search_word_byte(bytes[i]) {
                    i += 1;
                }
                let len = i - start;
                if (2..=48).contains(&len) {
                    if out.spill.is_empty()
                        && out.inline_count < out.inline_spans.len()
                        && out.inline_bytes_len + len <= out.inline_bytes.len()
                    {
                        let off = out.inline_bytes_len;
                        for (k, &b) in bytes[start..i].iter().enumerate() {
                            out.inline_bytes[off + k] = b.to_ascii_lowercase();
                        }
                        out.inline_spans[out.inline_count] = (off as u16, len as u16);
                        out.inline_count += 1;
                        out.inline_bytes_len += len;
                    } else {
                        if out.spill.is_empty() {
                            out.spill.reserve(out.inline_count + 8);
                            for idx in 0..out.inline_count {
                                let (off, l) = out.inline_spans[idx];
                                if let Ok(s) = core::str::from_utf8(
                                    &out.inline_bytes[off as usize..off as usize + l as usize],
                                ) {
                                    out.spill.push(String::from(s));
                                }
                            }
                            out.inline_count = 0;
                        }
                        let mut tok = String::with_capacity(len);
                        for &b in &bytes[start..i] {
                            tok.push(b.to_ascii_lowercase() as char);
                        }
                        out.spill.push(tok);
                    }
                }
            } else {
                i += 1;
            }
        }

        if out.spill.is_empty() {
            let count = out.inline_count;
            let buf = &out.inline_bytes;
            out.inline_spans[..count].sort_unstable_by(|&(s1, l1), &(s2, l2)| {
                buf[s1 as usize..s1 as usize + l1 as usize]
                    .cmp(&buf[s2 as usize..s2 as usize + l2 as usize])
            });
            let mut w = 0usize;
            for r in 0..count {
                let (sr, lr) = out.inline_spans[r];
                if w > 0 {
                    let (sp, lp) = out.inline_spans[w - 1];
                    if buf[sp as usize..sp as usize + lp as usize]
                        == buf[sr as usize..sr as usize + lr as usize]
                    {
                        continue;
                    }
                }
                out.inline_spans[w] = (sr, lr);
                w += 1;
            }
            out.inline_count = w;
        } else {
            out.spill.sort();
            out.spill.dedup();
        }
        out
    }

    /// Returns `true` when the query produced no indexable word terms.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inline_count == 0 && self.spill.is_empty()
    }

    /// Returns the number of unique sorted query terms.
    #[inline]
    pub fn len(&self) -> usize {
        if self.spill.is_empty() {
            self.inline_count
        } else {
            self.spill.len()
        }
    }

    /// Returns term `idx`, if in bounds.
    #[inline]
    pub fn get(&self, idx: usize) -> Option<&str> {
        if self.spill.is_empty() {
            let &(off, len) = self
                .inline_spans
                .get(idx)
                .filter(|_| idx < self.inline_count)?;
            core::str::from_utf8(&self.inline_bytes[off as usize..off as usize + len as usize]).ok()
        } else {
            self.spill.get(idx).map(String::as_str)
        }
    }

    /// Invokes `f` for each unique sorted query term.
    #[inline]
    pub fn for_each(&self, mut f: impl FnMut(&str)) {
        for idx in 0..self.len() {
            if let Some(t) = self.get(idx) {
                f(t);
            }
        }
    }
}

/// Finds the highest-matching line in `text` for exact `needle` or BM25 `terms` (zero heap
/// allocation, bit-identical to `desktop_services_hotpath::find_best_matching_line`).
#[inline]
pub fn find_best_matching_line_terms<'a>(
    text: &'a str,
    needle: &str,
    terms: &QueryTermsBuf,
) -> (usize, &'a str) {
    if !needle.is_empty()
        && let Some(hit) = crate::desktop_services_hotpath::first_matching_line(text, needle)
    {
        return hit;
    }
    if terms.is_empty() {
        return (1, text.lines().next().unwrap_or("").trim());
    }
    let mut best_line = 1usize;
    let mut best_hits = 0usize;
    let mut best_text = "";
    for (i, line) in text.lines().enumerate() {
        let lb = line.as_bytes();
        let mut h = 0usize;
        terms.for_each(|t| {
            if find_ascii_ci_pos(lb, t.as_bytes()).is_some() {
                h += 1;
            }
        });
        if h > best_hits {
            best_hits = h;
            best_line = i + 1;
            best_text = line.trim();
        }
    }
    if best_text.is_empty() {
        best_text = text.lines().next().unwrap_or("").trim();
    }
    (best_line, best_text)
}

/// Stack-first trigram posting list slice collector (up to 64 slices inline, lazy spill) for
/// zero-alloc substring prefiltering in `search_index::query`.
pub struct InlinePostingLists<'a> {
    inline: [&'a [u32]; 64],
    inline_len: usize,
    spill: Vec<&'a [u32]>,
}

impl<'a> InlinePostingLists<'a> {
    /// Creates an empty posting-list slice collector with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [&[]; 64],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Appends one sorted posting slice.
    #[inline]
    pub fn push(&mut self, list: &'a [u32]) {
        if self.spill.is_empty() && self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = list;
            self.inline_len += 1;
        } else {
            if self.spill.is_empty() {
                self.spill.reserve(self.inline_len + 16);
                self.spill
                    .extend_from_slice(&self.inline[..self.inline_len]);
            }
            self.spill.push(list);
        }
    }

    /// Sorts slices by ascending length and returns the sorted slice view.
    #[inline]
    pub fn sort_and_as_slice(&mut self) -> &[&'a [u32]] {
        if self.spill.is_empty() {
            self.inline[..self.inline_len].sort_unstable_by_key(|l| l.len());
            &self.inline[..self.inline_len]
        } else {
            self.spill.sort_unstable_by_key(|l| l.len());
            &self.spill
        }
    }
}

impl Default for InlinePostingLists<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// Accumulates Okapi BM25 scores (`k1 = 1.2`, `b = 0.75`) across sorted `(doc_id, tf)` posting
/// lists into `out_ranked` without allocating a `vec![0.0; n_docs]` array for sparse queries,
/// preserving bit-exact IEEE-754 summation order across terms.
pub fn score_bm25_into(
    n_docs: usize,
    avg_dl: f64,
    term_postings: &[(f64, &[(u32, u16)])],
    doc_tok_count: impl Fn(usize) -> u32,
    out_ranked: &mut Vec<(u32, f64)>,
    merge_scratch: &mut Vec<(u32, f64)>,
) {
    const K1: f64 = 1.2;
    const B: f64 = 0.75;
    out_ranked.clear();
    if n_docs == 0 || term_postings.is_empty() {
        return;
    }

    // Fast path 1: single term — direct pass, zero auxiliary arrays.
    if term_postings.len() == 1 {
        let (idf, postings) = term_postings[0];
        out_ranked.reserve(postings.len());
        for &(doc_id, tf_u) in postings {
            let tf = tf_u as f64;
            let dl = doc_tok_count(doc_id as usize) as f64;
            let denom = tf + K1 * (1.0 - B + B * (dl / avg_dl));
            out_ranked.push((doc_id, idf * (tf * (K1 + 1.0)) / denom));
        }
        return;
    }

    let total_postings: usize = term_postings.iter().map(|(_, p)| p.len()).sum();
    // Fast path 2: sparse multi-term sorted 2-pointer merge (avoids N_docs zeroed buffer).
    if total_postings.saturating_mul(4) < n_docs {
        let (idf0, p0) = term_postings[0];
        out_ranked.reserve(p0.len());
        for &(doc_id, tf_u) in p0 {
            let tf = tf_u as f64;
            let dl = doc_tok_count(doc_id as usize) as f64;
            let denom = tf + K1 * (1.0 - B + B * (dl / avg_dl));
            out_ranked.push((doc_id, idf0 * (tf * (K1 + 1.0)) / denom));
        }
        for &(idf, postings) in &term_postings[1..] {
            if postings.is_empty() {
                continue;
            }
            merge_scratch.clear();
            let cap_need = out_ranked.len() + postings.len();
            if merge_scratch.capacity() < cap_need {
                merge_scratch.reserve(cap_need - merge_scratch.len());
            }
            let (mut i, mut j) = (0usize, 0usize);
            while i < out_ranked.len() && j < postings.len() {
                let (d_a, s_a) = out_ranked[i];
                let (d_b, tf_u) = postings[j];
                if d_a < d_b {
                    merge_scratch.push((d_a, s_a));
                    i += 1;
                } else {
                    let tf = tf_u as f64;
                    let dl = doc_tok_count(d_b as usize) as f64;
                    let denom = tf + K1 * (1.0 - B + B * (dl / avg_dl));
                    let contrib = idf * (tf * (K1 + 1.0)) / denom;
                    if d_a == d_b {
                        merge_scratch.push((d_a, s_a + contrib));
                        i += 1;
                        j += 1;
                    } else {
                        merge_scratch.push((d_b, contrib));
                        j += 1;
                    }
                }
            }
            if i < out_ranked.len() {
                merge_scratch.extend_from_slice(&out_ranked[i..]);
            }
            while j < postings.len() {
                let (d_b, tf_u) = postings[j];
                let tf = tf_u as f64;
                let dl = doc_tok_count(d_b as usize) as f64;
                let denom = tf + K1 * (1.0 - B + B * (dl / avg_dl));
                merge_scratch.push((d_b, idf * (tf * (K1 + 1.0)) / denom));
                j += 1;
            }
            core::mem::swap(out_ranked, merge_scratch);
        }
        return;
    }

    // Dense fallback when postings cover >= 25% of corpus.
    let mut scores = vec![0.0f64; n_docs];
    let mut touched = Vec::with_capacity(total_postings.min(n_docs));
    for &(idf, postings) in term_postings {
        for &(doc_id, tf_u) in postings {
            let d = doc_id as usize;
            let tf = tf_u as f64;
            let dl = doc_tok_count(d) as f64;
            let denom = tf + K1 * (1.0 - B + B * (dl / avg_dl));
            if scores[d] == 0.0 {
                touched.push(doc_id);
            }
            scores[d] += idf * (tf * (K1 + 1.0)) / denom;
        }
    }
    out_ranked.reserve(touched.len());
    for did in touched {
        out_ranked.push((did, scores[did as usize]));
    }
}

/// Borrowed view of one search hit for formatting plain-text search results.
#[derive(Clone, Copy, Debug)]
pub struct SearchHitTextView<'a> {
    pub path: &'a str,
    pub line: usize,
    pub score: f32,
    pub snippet: &'a str,
}

/// Streams `search_index::format_hits_text` directly into `out` (byte-identical to original).
#[inline]
pub fn write_search_hits_text_into(
    out: &mut String,
    q: &str,
    mode: &str,
    query_us: u64,
    hits: &[SearchHitTextView<'_>],
) {
    out.clear();
    if hits.is_empty() {
        out.push_str("search_index('");
        out.push_str(q);
        out.push_str("', ");
        out.push_str(mode);
        out.push_str(", ");
        push_u64_dec(out, query_us);
        out.push_str("us): 0 hits");
        return;
    }
    out.push_str("search_index('");
    out.push_str(q);
    out.push_str("', ");
    out.push_str(mode);
    out.push_str(", ");
    push_u64_dec(out, hits.len() as u64);
    out.push_str(" hits in ");
    push_u64_dec(out, query_us);
    out.push_str("us):\n");
    for (i, h) in hits.iter().enumerate() {
        push_u64_dec(out, (i + 1) as u64);
        out.push_str(". ");
        out.push_str(h.path);
        out.push(':');
        push_u64_dec(out, h.line as u64);
        out.push_str(" (score=");
        let _ = write!(out, "{:.2}", h.score);
        out.push_str(") ");
        out.push_str(h.snippet);
        out.push('\n');
    }
}

// ---------------------------------------------------------------------------
// 7. sticks.rs: zero-DOM JSON API parser & notice builders
// ---------------------------------------------------------------------------

/// Parsed operation from `POST /sticks` desktop API payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SticksApiOp {
    Open,
    Eject,
}

/// Parsed zero-DOM request from `sticks::api`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SticksApiRequest<'a> {
    pub op: SticksApiOp,
    pub vol: Cow<'a, str>,
}

/// Parses `sticks::api` JSON directly without allocating a `serde_json::Value` DOM, preserving
/// exact error precedence against `vol_exists`.
pub fn parse_sticks_api_request<'a>(
    payload: &'a str,
    mut vol_exists: impl FnMut(&str) -> bool,
) -> Result<SticksApiRequest<'a>, &'static str> {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return Err("The request is not JSON");
    }
    let mut probe = JsonScanner::new(trimmed);
    if probe.peek() != Some(b'{') {
        probe
            .scan_value_raw(0)
            .and_then(|_| {
                probe.skip_ws();
                if probe.is_eof() {
                    Ok(())
                } else {
                    Err("trailing")
                }
            })
            .map_err(|_| "The request is not JSON")?;
        return Err("CranOS has no such stick");
    }

    let mut vol_raw: Option<&'a str> = None;
    let mut op_raw: Option<&'a str> = None;
    let mut scanner = JsonScanner::new(trimmed);
    scanner
        .for_each_object_entry(0, |k, v| match k.as_ref() {
            "vol" => vol_raw = Some(v),
            "op" => op_raw = Some(v),
            _ => {}
        })
        .map_err(|_| "The request is not JSON")?;
    scanner.skip_ws();
    if !scanner.is_eof() {
        return Err("The request is not JSON");
    }

    let vol = match vol_raw {
        Some(tok) if tok.starts_with('"') => decode_json_string_raw(tok)
            .ok()
            .filter(|v| vol_exists(v.as_ref()))
            .ok_or("CranOS has no such stick")?,
        _ => return Err("CranOS has no such stick"),
    };

    let op = match op_raw {
        Some(tok) if tok.starts_with('"') => match decode_json_string_raw(tok).ok().as_deref() {
            Some("open") => SticksApiOp::Open,
            Some("eject") => SticksApiOp::Eject,
            _ => return Err("op is open or eject"),
        },
        _ => return Err("op is open or eject"),
    };

    Ok(SticksApiRequest { op, vol })
}

/// Kind of desktop notice message emitted by `sticks.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StickNotice<'a> {
    Unreadable { product: &'a str },
    NoVolume { product: &'a str },
    EjectOk { title: &'a str },
    EjectErr { title: &'a str, why: &'a str },
}

/// Formats a `sticks.rs` desktop notice into `out` without `core::fmt`.
#[inline]
pub fn write_stick_notice_into(out: &mut String, notice: StickNotice<'_>) {
    out.clear();
    match notice {
        StickNotice::Unreadable { product } => {
            out.push_str("CranOS cannot read the USB stick ");
            out.push_str(product);
            out.push('.');
        }
        StickNotice::NoVolume { product } => {
            out.push_str("The USB stick ");
            out.push_str(product);
            out.push_str(" has no volume that CranOS can open.");
        }
        StickNotice::EjectOk { title } => {
            out.push_str("You can pull out ");
            out.push_str(title);
            out.push_str(" now.");
        }
        StickNotice::EjectErr { title, why } => {
            out.push_str(title);
            out.push_str(": ");
            out.push_str(why);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. session_end.rs: zero-core::fmt name/path builders
// ---------------------------------------------------------------------------

/// Writes `"/{volume}{path}"` into `out` without `core::fmt`.
#[inline]
pub fn write_service_home_path_into(out: &mut String, volume: &str, path: &str) {
    out.clear();
    out.push('/');
    out.push_str(volume);
    out.push_str(path);
}

/// Writes `"{base_key}+{group}"` into `out` without `core::fmt`.
#[inline]
pub fn write_group_container_key_into(out: &mut String, base_key: &str, group: &str) {
    out.clear();
    out.push_str(base_key);
    out.push('+');
    out.push_str(group);
}

/// Formats a shared-guest container title directly into `out` without intermediate `join()` `String`s:
/// - `[]` -> leaves `out` empty and returns `false`
/// - `[a]` -> `"a"`
/// - `[a, b, c]` -> `"The container of a, b and c"`
#[inline]
pub fn write_shared_container_name_into(out: &mut String, names: &[String]) -> bool {
    out.clear();
    let Some((last, head)) = names.split_last() else {
        return false;
    };
    if head.is_empty() {
        out.push_str(last);
        return true;
    }
    out.push_str("The container of ");
    for (idx, name) in head.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(name);
    }
    out.push_str(" and ");
    out.push_str(last);
    true
}

/// Writes `"The install of {package}"` into `out` without `core::fmt`.
#[inline]
pub fn write_install_program_name_into(out: &mut String, package: &str) {
    out.clear();
    out.push_str("The install of ");
    out.push_str(package);
}

// ---------------------------------------------------------------------------
// 9. vm_snapshot_store/create.rs: zero-overhead VFS RPC payload builders
// ---------------------------------------------------------------------------

/// Builds the `OP_STATFS` volume root payload (`"/{vol}"`) in one exact-sized `Vec`.
#[inline]
pub fn build_vfs_vol_root_payload(vol: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + vol.len());
    out.push(b'/');
    out.extend_from_slice(vol.as_bytes());
    out
}

/// Builds the `OP_RENAME` concatenated source+destination payload in one exact-sized `Vec`.
#[inline]
pub fn build_vfs_rename_payload(src: &str, dst: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() + dst.len());
    out.extend_from_slice(src.as_bytes());
    out.extend_from_slice(dst.as_bytes());
    out
}

/// Builds an `OP_WRITE` zero-block payload (`path_bytes || [0; zero_len]`) without redundantly
/// zeroing the prefix bytes before copying `path_bytes`.
#[inline]
pub fn build_vfs_zero_write_payload(path_bytes: &[u8], zero_len: usize) -> Vec<u8> {
    let total = path_bytes.len().saturating_add(zero_len);
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(path_bytes);
    out.resize(total, 0);
    out
}

// ---------------------------------------------------------------------------
// 10. net_tasks.rs: zero-alloc in-place UI status & SNTP message builders
// ---------------------------------------------------------------------------

/// Replaces `out` with `"Loading {url}..."` reusing existing capacity (zero `core::fmt`).
#[inline]
pub fn write_web_loading_status_into(out: &mut String, url: &str) {
    out.clear();
    out.push_str("Loading ");
    out.push_str(url);
    out.push_str("...");
}

/// Replaces `out` with `"Searching '{query}'..."` reusing existing capacity (zero `core::fmt`).
#[inline]
pub fn write_web_searching_status_into(out: &mut String, query: &str) {
    out.clear();
    out.push_str("Searching '");
    out.push_str(query);
    out.push_str("'...");
}

/// Replaces `out` with `"Loaded in {ms} ms"` (for 2xx) or `"The site answered with the error {code}"`,
/// reusing existing capacity (zero `core::fmt`).
#[inline]
pub fn write_web_loaded_status_into(out: &mut String, code: u16, ms: u64) {
    out.clear();
    if (200..300).contains(&code) {
        out.push_str("Loaded in ");
        push_u64_dec(out, ms);
        out.push_str(" ms");
    } else {
        out.push_str("The site answered with the error ");
        push_u64_dec(out, u64::from(code));
    }
}

/// Replaces `out` with `"{count} result(s) in {ms} ms"` reusing existing capacity (zero `core::fmt`).
#[inline]
pub fn write_web_search_done_status_into(out: &mut String, count: usize, ms: u64) {
    out.clear();
    push_u64_dec(out, count as u64);
    out.push_str(if count == 1 {
        " result in "
    } else {
        " results in "
    });
    push_u64_dec(out, ms);
    out.push_str(" ms");
}

/// Writes `"Found {count} package(s)"` into `out` without intermediate `counted()` allocation.
#[inline]
pub fn write_installer_found_toast_into(out: &mut String, count: usize) {
    out.clear();
    out.push_str("Found ");
    push_u64_dec(out, count as u64);
    out.push_str(if count == 1 { " package" } else { " packages" });
}

/// Writes `"App Installer cannot search for this: {err}"` into `out` without `core::fmt`.
#[inline]
pub fn write_installer_error_toast_into(out: &mut String, err: &str) {
    out.clear();
    out.push_str("App Installer cannot search for this: ");
    out.push_str(err);
}

/// Writes an SNTP `Verdict::Far` or `Verdict::Old` diagnostic message into `out` without `core::fmt`.
#[inline]
pub fn write_sntp_verdict_error_into(out: &mut String, server: &str, unix_secs: i64, is_far: bool) {
    out.clear();
    out.push_str(server);
    out.push_str(" gives unix=");
    push_i64_dec(out, unix_secs);
    out.push_str(if is_far {
        ", far from the present time, and no second answer agrees"
    } else {
        ", before the build of this CranOS"
    });
}
