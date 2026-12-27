#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path JSON scanners, formatters, and stream appenders for
//! bare-metal `cranos-kernel` subsystems (`driver_host.rs`, `driver_service.rs`,
//! `build_service.rs`, `dev_loop.rs`, and `intents.rs`).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{Debug, Display, Write as _};

use crate::dev_loop::AutonomyPolicyPatch;
use crate::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverLaunchMode, SIM_REG_COUNT,
    SimFaultMode,
};
use crate::kernel_sysui_fs_intents_hotpath::join3;
use crate::openai_sse::{push_i32_dec, push_u64_dec};
use crate::tool_json_hotpath::write_opt_hex32_json_into;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const MAX_JSON_DEPTH: usize = 32;

#[inline]
fn push_usize_dec(out: &mut String, v: usize) {
    push_u64_dec(out, v as u64);
}

#[inline]
fn push_opt_u64_debug(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            out.push_str("Some(");
            push_u64_dec(out, n);
            out.push(')');
        }
        None => out.push_str("None"),
    }
}

#[inline]
fn push_hex_u8_padded(out: &mut String, v: u8) {
    let buf = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64_prefixed(out: &mut String, mut v: u64) {
    out.push_str("0x");
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut pos = buf.len();
    while v > 0 {
        pos -= 1;
        buf[pos] = HEX_LOWER[(v & 0x0F) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn sim_fault_mode_debug(mode: SimFaultMode) -> &'static str {
    match mode {
        SimFaultMode::None => "None",
        SimFaultMode::BusyTimeout => "BusyTimeout",
        SimFaultMode::CorruptStatus => "CorruptStatus",
        SimFaultMode::Disconnected => "Disconnected",
    }
}

// ============================================================================
// 1. Append, In-Place & Zero-Alloc Encoding Helpers
// ============================================================================

/// Encodes a 32-byte digest into caller-supplied stack buffer `buf` as 64 lowercase hex chars.
#[inline]
pub fn encode_hex32_lower_stack<'a>(digest: &[u8; 32], buf: &'a mut [u8; 64]) -> &'a str {
    for (i, &b) in digest.iter().enumerate() {
        buf[i * 2] = HEX_LOWER[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX_LOWER[(b & 0x0F) as usize];
    }
    core::str::from_utf8(buf).unwrap_or("")
}

/// Appends 64 lowercase ASCII hex bytes representing `digest` directly onto `out` without clearing.
#[inline]
pub fn push_hex32_lower_bytes(out: &mut Vec<u8>, digest: &[u8; 32]) {
    let mut buf = [0u8; 64];
    let s = encode_hex32_lower_stack(digest, &mut buf);
    out.extend_from_slice(s.as_bytes());
}

/// Formats `val` into an exact-capacity decimal `String` without `core::fmt` allocations.
#[inline]
pub fn format_u32_dec(val: u32) -> String {
    let mut out = String::with_capacity(10);
    push_u64_dec(&mut out, u64::from(val));
    out
}

/// Replaces `dst` contents with `text`, preserving existing heap buffer capacity when sufficient.
#[inline]
pub fn assign_str_reusing_capacity(dst: &mut String, text: &str) {
    dst.clear();
    dst.push_str(text);
}

/// Appends `" archive_peak_kib=<p> archive_reclaimed_kib=<r>"` onto `out` without clearing.
#[inline]
pub fn append_archive_budget_provenance_into(
    out: &mut String,
    peak_archive_bytes: usize,
    reclaimed_archive_bytes: usize,
) {
    out.reserve(64);
    out.push_str(" archive_peak_kib=");
    push_usize_dec(out, peak_archive_bytes.div_ceil(1024));
    out.push_str(" archive_reclaimed_kib=");
    push_usize_dec(out, reclaimed_archive_bytes.div_ceil(1024));
}

/// Appends `,"receipt_id":<id>,"receipt_persisted":true}\n` onto `out` without clearing.
#[inline]
pub fn append_receipt_id_suffix_into(out: &mut String, receipt_id: u64) {
    out.reserve(44);
    out.push_str(",\"receipt_id\":");
    push_u64_dec(out, receipt_id);
    out.push_str(",\"receipt_persisted\":true}\n");
}

/// Injects `"receipt_id"` and `"receipt_persisted":true` into a JSON object response in place.
///
/// Preserves existing heap capacity and matches `dev_loop::inject_receipt_id` byte-for-byte.
pub fn inject_receipt_id_in_place(resp: &mut String, receipt_id: u64) {
    let lead = resp.len() - resp.trim_start().len();
    if lead > 0 {
        resp.drain(..lead);
    }
    let trimmed_len = resp.trim_end().len();
    resp.truncate(trimmed_len);
    if resp.ends_with('}') {
        resp.pop();
        append_receipt_id_suffix_into(resp, receipt_id);
    } else {
        resp.push('\n');
    }
}

/// Appends `"{prefix}{err}"` using `Display` directly onto `out` without clearing.
#[inline]
pub fn append_prefixed_display_into<E: Display>(out: &mut String, prefix: &str, err: E) {
    out.reserve(prefix.len() + 32);
    out.push_str(prefix);
    let _ = out.write_fmt(format_args!("{err}"));
}

/// Formats `"{prefix}{err}"` using `Display` into a pre-sized `String`.
#[inline]
pub fn format_prefixed_display<E: Display>(prefix: &str, err: E) -> String {
    let mut out = String::with_capacity(prefix.len() + 32);
    append_prefixed_display_into(&mut out, prefix, err);
    out
}

/// Appends `"{prefix}{err:?}"` using `Debug` directly onto `out` without clearing.
#[inline]
pub fn append_prefixed_debug_into<E: Debug>(out: &mut String, prefix: &str, err: &E) {
    out.reserve(prefix.len() + 28);
    out.push_str(prefix);
    let _ = out.write_fmt(format_args!("{err:?}"));
}

/// Formats `"{prefix}{err:?}"` using `Debug` into a pre-sized `String`.
#[inline]
pub fn format_prefixed_debug<E: Debug>(prefix: &str, err: &E) -> String {
    let mut out = String::with_capacity(prefix.len() + 28);
    append_prefixed_debug_into(&mut out, prefix, err);
    out
}

// ============================================================================
// 2. Zero-DOM RFC 8259 JSON Scanner & Scanners for Driver / DevLoop Endpoints
// ============================================================================

#[derive(Clone, Copy)]
enum JsonText<'a> {
    Borrowed(&'a str),
    Scratch(usize, usize),
}

impl<'a> JsonText<'a> {
    #[inline]
    fn resolve(self, scratch: &'a str) -> &'a str {
        match self {
            Self::Borrowed(s) => s,
            Self::Scratch(start, end) => &scratch[start..end],
        }
    }
}

#[derive(Clone, Copy)]
enum StackMatchText<'a> {
    Borrowed(&'a str),
    Stack([u8; 64], usize),
    Overflow,
}

impl<'a> StackMatchText<'a> {
    #[inline]
    fn eq_str(&self, expected: &str) -> bool {
        match self {
            Self::Borrowed(s) => *s == expected,
            Self::Stack(buf, len) => core::str::from_utf8(&buf[..*len]) == Ok(expected),
            Self::Overflow => false,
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
    fn consume(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn consume_literal(&mut self, lit: &[u8]) -> Result<(), ()> {
        if self
            .bytes
            .get(self.pos..self.pos + lit.len())
            .is_some_and(|s| s == lit)
        {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(())
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ()> {
        let slice = self.bytes.get(self.pos..self.pos + 4).ok_or(())?;
        let mut acc = 0u16;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(()),
            };
            acc = (acc << 4) | u16::from(d);
        }
        self.pos += 4;
        Ok(acc)
    }

    fn decode_escape_char(&mut self) -> Result<char, ()> {
        let esc = self.peek().ok_or(())?;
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
                let code = self.parse_hex4()?;
                if (0xD800..=0xDBFF).contains(&code) {
                    if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                        return Err(());
                    }
                    self.pos += 2;
                    let low = self.parse_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err(());
                    }
                    let cp = 0x1_0000u32
                        + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                    char::from_u32(cp).ok_or(())
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    Err(())
                } else {
                    char::from_u32(u32::from(code)).ok_or(())
                }
            }
            _ => Err(()),
        }
    }

    fn parse_string_into(&mut self, scratch: &mut String) -> Result<JsonText<'a>, ()> {
        if !self.consume(b'"') {
            return Err(());
        }
        let body_start = self.pos;
        let mut i = body_start;
        while let Some(&b) = self.bytes.get(i) {
            if b < 0x20 {
                return Err(());
            }
            if b == b'"' {
                self.pos = i + 1;
                return Ok(JsonText::Borrowed(&self.raw[body_start..i]));
            }
            if b == b'\\' {
                break;
            }
            i += 1;
        }
        if i >= self.bytes.len() {
            return Err(());
        }
        let out_start = scratch.len();
        scratch.push_str(&self.raw[body_start..i]);
        self.pos = i;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b < 0x20 {
                return Err(());
            }
            if b == b'"' {
                self.pos += 1;
                return Ok(JsonText::Scratch(out_start, scratch.len()));
            }
            if b == b'\\' {
                self.pos += 1;
                let ch = self.decode_escape_char()?;
                scratch.push(ch);
                continue;
            }
            let chunk_start = self.pos;
            while let Some(&c) = self.bytes.get(self.pos) {
                if c < 0x20 {
                    return Err(());
                }
                if c == b'"' || c == b'\\' {
                    break;
                }
                self.pos += 1;
            }
            scratch.push_str(&self.raw[chunk_start..self.pos]);
        }
        Err(())
    }

    fn parse_string_stack(&mut self) -> Result<StackMatchText<'a>, ()> {
        if !self.consume(b'"') {
            return Err(());
        }
        let body_start = self.pos;
        let mut i = body_start;
        while let Some(&b) = self.bytes.get(i) {
            if b < 0x20 {
                return Err(());
            }
            if b == b'"' {
                self.pos = i + 1;
                return Ok(StackMatchText::Borrowed(&self.raw[body_start..i]));
            }
            if b == b'\\' {
                break;
            }
            i += 1;
        }
        if i >= self.bytes.len() {
            return Err(());
        }
        let mut buf = [0u8; 64];
        let mut len = 0usize;
        let mut overflow = false;
        let prefix = &self.bytes[body_start..i];
        if prefix.len() <= buf.len() {
            buf[..prefix.len()].copy_from_slice(prefix);
            len = prefix.len();
        } else {
            overflow = true;
        }
        self.pos = i;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b < 0x20 {
                return Err(());
            }
            if b == b'"' {
                self.pos += 1;
                return Ok(if overflow {
                    StackMatchText::Overflow
                } else {
                    StackMatchText::Stack(buf, len)
                });
            }
            if b == b'\\' {
                self.pos += 1;
                let ch = self.decode_escape_char()?;
                let mut enc = [0u8; 4];
                let bytes = ch.encode_utf8(&mut enc).as_bytes();
                if !overflow && len + bytes.len() <= buf.len() {
                    buf[len..len + bytes.len()].copy_from_slice(bytes);
                    len += bytes.len();
                } else {
                    overflow = true;
                }
                continue;
            }
            let chunk_start = self.pos;
            while let Some(&c) = self.bytes.get(self.pos) {
                if c < 0x20 {
                    return Err(());
                }
                if c == b'"' || c == b'\\' {
                    break;
                }
                self.pos += 1;
            }
            let chunk = &self.bytes[chunk_start..self.pos];
            if !overflow && len + chunk.len() <= buf.len() {
                buf[len..len + chunk.len()].copy_from_slice(chunk);
                len += chunk.len();
            } else {
                overflow = true;
            }
        }
        Err(())
    }

    fn scan_number(&mut self) -> Result<Option<u64>, ()> {
        let start = self.pos;
        let mut negative = false;
        if self.consume(b'-') {
            negative = true;
        }
        let int_start = self.pos;
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(());
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(()),
        }
        let int_end = self.pos;
        let mut has_frac_or_exp = false;
        if self.consume(b'.') {
            has_frac_or_exp = true;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            has_frac_or_exp = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if self.pos == start || negative || has_frac_or_exp {
            return Ok(None);
        }
        Ok(self.raw[int_start..int_end].parse::<u64>().ok())
    }

    fn skip_string(&mut self) -> Result<(), ()> {
        let _ = self.parse_string_stack()?;
        Ok(())
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), ()> {
        if depth > MAX_JSON_DEPTH {
            return Err(());
        }
        self.skip_ws();
        match self.peek().ok_or(())? {
            b'"' => self.skip_string(),
            b'n' => self.consume_literal(b"null"),
            b't' => self.consume_literal(b"true"),
            b'f' => self.consume_literal(b"false"),
            b'-' | b'0'..=b'9' => {
                let _ = self.scan_number()?;
                Ok(())
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.consume(b']') {
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    if self.consume(b']') {
                        return Ok(());
                    }
                    if !self.consume(b',') {
                        return Err(());
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.consume(b'}') {
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    self.skip_string()?;
                    self.skip_ws();
                    if !self.consume(b':') {
                        return Err(());
                    }
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    if self.consume(b'}') {
                        return Ok(());
                    }
                    if !self.consume(b',') {
                        return Err(());
                    }
                }
            }
            _ => Err(()),
        }
    }
}

#[derive(Clone, Copy)]
enum OptStrField<'a> {
    Absent,
    Null,
    Str(JsonText<'a>),
    WrongType,
}

#[derive(Clone, Copy)]
enum OptU64Field {
    Absent,
    Null,
    U64(u64),
    WrongType,
}

#[derive(Clone, Copy)]
enum OptBoolField {
    Absent,
    Null,
    Bool(bool),
    WrongType,
}

enum JsonFieldValue<'a> {
    Null,
    Bool(bool),
    Number(Option<u64>),
    Str(JsonText<'a>),
    Other,
}

fn into_opt_str_field(v: JsonFieldValue<'_>) -> OptStrField<'_> {
    match v {
        JsonFieldValue::Null => OptStrField::Null,
        JsonFieldValue::Str(s) => OptStrField::Str(s),
        _ => OptStrField::WrongType,
    }
}

fn into_opt_u64_field(v: JsonFieldValue<'_>) -> OptU64Field {
    match v {
        JsonFieldValue::Null => OptU64Field::Null,
        JsonFieldValue::Number(Some(n)) => OptU64Field::U64(n),
        _ => OptU64Field::WrongType,
    }
}

fn into_opt_bool_field(v: JsonFieldValue<'_>) -> OptBoolField {
    match v {
        JsonFieldValue::Null => OptBoolField::Null,
        JsonFieldValue::Bool(b) => OptBoolField::Bool(b),
        _ => OptBoolField::WrongType,
    }
}

fn parse_scalar_value<'a>(
    cur: &mut JsonCursor<'a>,
    scratch: &mut String,
    depth: usize,
) -> Result<JsonFieldValue<'a>, ()> {
    cur.skip_ws();
    match cur.peek().ok_or(())? {
        b'"' => cur.parse_string_into(scratch).map(JsonFieldValue::Str),
        b'n' => {
            cur.consume_literal(b"null")?;
            Ok(JsonFieldValue::Null)
        }
        b't' => {
            cur.consume_literal(b"true")?;
            Ok(JsonFieldValue::Bool(true))
        }
        b'f' => {
            cur.consume_literal(b"false")?;
            Ok(JsonFieldValue::Bool(false))
        }
        b'-' | b'0'..=b'9' => cur.scan_number().map(JsonFieldValue::Number),
        b'{' | b'[' => {
            cur.skip_value(depth)?;
            Ok(JsonFieldValue::Other)
        }
        _ => Err(()),
    }
}

fn scan_object_entries<'a>(
    cur: &mut JsonCursor<'a>,
    scratch: &mut String,
    depth: usize,
    mut on_entry: impl FnMut(&mut JsonCursor<'a>, JsonText<'a>, &mut String) -> Result<(), ()>,
) -> Result<(), ()> {
    if depth > MAX_JSON_DEPTH || !cur.consume(b'{') {
        return Err(());
    }
    cur.skip_ws();
    if cur.consume(b'}') {
        return Ok(());
    }
    loop {
        cur.skip_ws();
        let key = cur.parse_string_into(scratch)?;
        cur.skip_ws();
        if !cur.consume(b':') {
            return Err(());
        }
        cur.skip_ws();
        on_entry(cur, key, scratch)?;
        cur.skip_ws();
        if cur.consume(b'}') {
            return Ok(());
        }
        if !cur.consume(b',') {
            return Err(());
        }
    }
}

fn scan_top_level_object<'a>(
    body: &'a str,
    scratch: &mut String,
    invalid_err: &'static str,
    non_object_err: &'static str,
    on_entry: impl FnMut(&mut JsonCursor<'a>, JsonText<'a>, &mut String) -> Result<(), ()>,
) -> Result<(), String> {
    scratch.clear();
    let mut cur = JsonCursor::new(body);
    cur.skip_ws();
    if cur.peek() != Some(b'{') {
        cur.skip_value(0).map_err(|()| String::from(invalid_err))?;
        cur.skip_ws();
        if cur.pos != cur.bytes.len() {
            return Err(String::from(invalid_err));
        }
        return Err(String::from(non_object_err));
    }
    scan_object_entries(&mut cur, scratch, 0, on_entry).map_err(|()| String::from(invalid_err))?;
    cur.skip_ws();
    if cur.pos != cur.bytes.len() {
        return Err(String::from(invalid_err));
    }
    Ok(())
}

/// Returns `true` when `body` is a valid JSON object whose `"op"` selects an async kernel slot
/// operation (`kernel.trial`, `kernel.promote`, or `rollback` with `"target":"kernel"`).
///
/// Performs **zero heap allocations** for all well-formed and malformed inputs.
pub fn is_async_kernel_op_json(body: &str) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum OpKind {
        None,
        AsyncKernel,
        Rollback,
        Other,
    }

    let mut cur = JsonCursor::new(body);
    cur.skip_ws();
    if !cur.consume(b'{') {
        return false;
    }
    cur.skip_ws();
    if cur.consume(b'}') {
        return false;
    }

    let mut op = OpKind::None;
    let mut target_is_kernel = false;
    loop {
        cur.skip_ws();
        let Ok(key) = cur.parse_string_stack() else {
            return false;
        };
        cur.skip_ws();
        if !cur.consume(b':') {
            return false;
        }
        cur.skip_ws();
        let is_op = key.eq_str("op");
        let is_target = key.eq_str("target");
        if (is_op || is_target) && cur.peek() == Some(b'"') {
            let Ok(val) = cur.parse_string_stack() else {
                return false;
            };
            if is_op {
                op = if val.eq_str("kernel.trial") || val.eq_str("kernel.promote") {
                    OpKind::AsyncKernel
                } else if val.eq_str("rollback") {
                    OpKind::Rollback
                } else {
                    OpKind::Other
                };
            } else {
                target_is_kernel = val.eq_str("kernel");
            }
        } else {
            if is_op {
                op = OpKind::Other;
            } else if is_target {
                target_is_kernel = false;
            }
            if cur.skip_value(1).is_err() {
                return false;
            }
        }
        cur.skip_ws();
        if cur.consume(b'}') {
            break;
        }
        if !cur.consume(b',') {
            return false;
        }
    }
    cur.skip_ws();
    if cur.pos != cur.bytes.len() {
        return false;
    }
    match op {
        OpKind::AsyncKernel => true,
        OpKind::Rollback => target_is_kernel,
        OpKind::None | OpKind::Other => false,
    }
}

/// Parses and validates `POST /dev/policy` JSON into [`AutonomyPolicyPatch`] using a caller-owned
/// `scratch` buffer (zero steady-state heap allocations even with escaped JSON keys).
pub fn parse_autonomy_policy_patch_json_with_scratch(
    body: &str,
    scratch: &mut String,
) -> Result<AutonomyPolicyPatch, (u16, String)> {
    let mut patch = AutonomyPolicyPatch::default();
    let mut err: Option<(u16, String)> = None;
    scan_top_level_object(
        body,
        scratch,
        "invalid policy JSON",
        "policy payload must be a JSON object",
        |cur, key, scratch| {
            let val = parse_scalar_value(cur, scratch, 1)?;
            if err.is_some() {
                return Ok(());
            }
            let key_str = key.resolve(scratch);
            let JsonFieldValue::Bool(b) = val else {
                err = Some((400, join3("policy field '", key_str, "' must be a boolean")));
                return Ok(());
            };
            match key_str {
                "allow_llm_build_and_test" => patch.allow_llm_build_and_test = Some(b),
                "allow_llm_driver_trial" => patch.allow_llm_driver_trial = Some(b),
                "allow_llm_driver_install" => patch.allow_llm_driver_install = Some(b),
                "allow_llm_pci_driver_install" => patch.allow_llm_pci_driver_install = Some(b),
                "allow_llm_kernel_trial" => patch.allow_llm_kernel_trial = Some(b),
                "allow_llm_kernel_promote" => patch.allow_llm_kernel_promote = Some(b),
                "allow_llm_rollback" => patch.allow_llm_rollback = Some(b),
                _ => {
                    err = Some((400, join3("unknown autonomy policy field '", key_str, "'")));
                }
            }
            Ok(())
        },
    )
    .map_err(|msg| (400u16, msg))?;
    if let Some(e) = err {
        return Err(e);
    }
    Ok(patch)
}

/// Parses and validates `POST /dev/policy` JSON into [`AutonomyPolicyPatch`] without constructing
/// a `serde_json::Value` DOM.
pub fn parse_autonomy_policy_patch_json(body: &str) -> Result<AutonomyPolicyPatch, (u16, String)> {
    let mut scratch = String::new();
    parse_autonomy_policy_patch_json_with_scratch(body, &mut scratch)
}

/// Borrowed parsed fields for `dev_loop::cancel_json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevCancelReq<'a> {
    /// Target job kind (`"build"` or `"test"`).
    pub kind: &'a str,
    /// Optional explicit positive job identifier.
    pub id: Option<u64>,
}

/// Parses and validates `POST /dev/cancel` JSON without constructing a `serde_json::Value` DOM.
pub fn parse_dev_cancel_json<'a>(
    body: &'a str,
    scratch: &'a mut String,
) -> Result<DevCancelReq<'a>, (u16, String)> {
    let mut kind = OptStrField::Absent;
    let mut id_val = OptU64Field::Absent;
    scan_top_level_object(
        body,
        scratch,
        "invalid cancel JSON",
        "cancel payload must be a JSON object",
        |cur, key, scratch| {
            let val = parse_scalar_value(cur, scratch, 1)?;
            match key.resolve(scratch) {
                "kind" => kind = into_opt_str_field(val),
                "id" => id_val = into_opt_u64_field(val),
                _ => {}
            }
            Ok(())
        },
    )
    .map_err(|msg| (400u16, msg))?;

    let kind_str = match kind {
        OptStrField::Absent => {
            return Err((
                400,
                String::from("cancel requires 'kind' ('build' or 'test')"),
            ));
        }
        OptStrField::Str(t) => {
            let s = t.resolve(scratch);
            if s.trim().is_empty() {
                return Err((400, String::from("field 'kind' must be a non-empty string")));
            }
            s
        }
        OptStrField::Null | OptStrField::WrongType => {
            return Err((400, String::from("field 'kind' must be a non-empty string")));
        }
    };
    let id = match id_val {
        OptU64Field::Absent => None,
        OptU64Field::U64(n) if n >= 1 => Some(n),
        OptU64Field::Null | OptU64Field::U64(_) | OptU64Field::WrongType => {
            return Err((400, String::from("field 'id' must be a positive integer")));
        }
    };
    Ok(DevCancelReq { kind: kind_str, id })
}

/// Borrowed parsed request for `driver_service::start_json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverServiceStartReq<'a> {
    /// Installed driver service name.
    pub name: &'a str,
    /// Optional explicit argument list (`args`).
    pub args: Option<Vec<String>>,
}

fn parse_string_array_opt<'a>(
    cur: &mut JsonCursor<'a>,
    scratch: &mut String,
    key: &str,
) -> Result<Result<Option<Vec<String>>, String>, ()> {
    cur.skip_ws();
    match cur.peek().ok_or(())? {
        b'n' => {
            cur.consume_literal(b"null")?;
            Ok(Ok(None))
        }
        b'[' => {
            cur.pos += 1;
            cur.skip_ws();
            let mut items = Vec::new();
            let mut item_err = false;
            if !cur.consume(b']') {
                loop {
                    cur.skip_ws();
                    match cur.peek().ok_or(())? {
                        b'"' => {
                            let s = cur.parse_string_into(scratch)?;
                            if !item_err {
                                items.push(String::from(s.resolve(scratch)));
                            }
                        }
                        _ => {
                            cur.skip_value(2)?;
                            item_err = true;
                        }
                    }
                    cur.skip_ws();
                    if cur.consume(b']') {
                        break;
                    }
                    if !cur.consume(b',') {
                        return Err(());
                    }
                }
            }
            if item_err {
                Ok(Err(join3("'", key, "' entries must be strings")))
            } else {
                Ok(Ok(Some(items)))
            }
        }
        _ => {
            cur.skip_value(1)?;
            Ok(Err(join3("'", key, "' must be an array of strings")))
        }
    }
}

/// Parses `driver_service::start_json` without constructing a `serde_json::Value` DOM.
pub fn parse_driver_service_start_request<'a>(
    body: &'a str,
    scratch: &'a mut String,
) -> Result<DriverServiceStartReq<'a>, String> {
    let mut name = OptStrField::Absent;
    let mut args: Option<Result<Option<Vec<String>>, String>> = None;
    scan_top_level_object(
        body,
        scratch,
        "invalid service_start JSON",
        "service_start payload must be a JSON object",
        |cur, key, scratch| {
            match key.resolve(scratch) {
                "name" => {
                    let val = parse_scalar_value(cur, scratch, 1)?;
                    name = into_opt_str_field(val);
                }
                "args" => {
                    args = Some(parse_string_array_opt(cur, scratch, "args")?);
                }
                _ => cur.skip_value(1)?,
            }
            Ok(())
        },
    )?;

    let name_str = match name {
        OptStrField::Str(s) => s.resolve(scratch),
        _ => return Err(String::from("'name' string required")),
    };
    let parsed_args = match args {
        None => None,
        Some(res) => res?,
    };
    Ok(DriverServiceStartReq {
        name: name_str,
        args: parsed_args,
    })
}

/// Parsed fields for `driver_host::trial_json` built directly via a single-pass JSON scanner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedDriverTrial {
    /// Driver package name.
    pub name: String,
    /// Driver ABI version (`DRIVER_ABI_VERSION` default).
    pub abi_version: u64,
    /// Monotonic driver revision (`1` default).
    pub revision: u32,
    /// Optional rollback target revision.
    pub rollback_revision: Option<u32>,
    /// Target hardware match descriptor.
    pub device: DeviceMatch,
    /// Declared least-privilege capabilities.
    pub capabilities: Vec<DriverCapability>,
    /// Total DMA buffer budget in bytes.
    pub dma_budget_bytes: usize,
    /// Execution mode (`OneShot` default or `Service`).
    pub launch_mode: DriverLaunchMode,
    /// Optional ESP binary filename override.
    pub elf: Option<String>,
    /// Optional dev build ID artifact source.
    pub build_id: Option<u64>,
    /// Optional artifact name inside build output.
    pub artifact: Option<String>,
    /// Optional expected ELF SHA-256 hex digest.
    pub elf_sha256: Option<String>,
    /// Optional source tree SHA-256 hex digest.
    pub source_sha256: Option<String>,
    /// Optional explicit Ring-3 process arguments.
    pub args: Option<Vec<String>>,
    /// Fault injection rounds (`0` for single trial).
    pub fault_rounds: u32,
    /// Nanosecond execution time budget.
    pub time_budget_ns: u64,
}

fn check_req_str<'a>(
    field: OptStrField<'a>,
    scratch: &'a str,
    key: &str,
) -> Result<&'a str, String> {
    match field {
        OptStrField::Str(s) => Ok(s.resolve(scratch)),
        _ => Err(join3("'", key, "' string required")),
    }
}

fn check_opt_str<'a>(
    field: OptStrField<'a>,
    scratch: &'a str,
    key: &str,
) -> Result<Option<&'a str>, String> {
    match field {
        OptStrField::Absent | OptStrField::Null => Ok(None),
        OptStrField::Str(s) => Ok(Some(s.resolve(scratch))),
        OptStrField::WrongType => Err(join3("'", key, "' must be a string")),
    }
}

fn check_opt_u64_absent(field: OptU64Field, key: &str) -> Result<Option<u64>, String> {
    match field {
        OptU64Field::Absent => Ok(None),
        OptU64Field::U64(n) => Ok(Some(n)),
        OptU64Field::Null | OptU64Field::WrongType => {
            Err(join3("'", key, "' must be an unsigned integer"))
        }
    }
}

fn check_opt_u64_nullable(field: OptU64Field, key: &str) -> Result<Option<u64>, String> {
    match field {
        OptU64Field::Absent | OptU64Field::Null => Ok(None),
        OptU64Field::U64(n) => Ok(Some(n)),
        OptU64Field::WrongType => Err(join3("'", key, "' must be an unsigned integer")),
    }
}

/// Formats `"'{key}' out of u32 range ({val})"` without `alloc::format!`.
#[inline]
pub fn format_u32_range_err(key: &str, val: u64) -> String {
    format_range_err(key, "u32", val)
}

fn format_range_err(key: &str, ty: &str, val: u64) -> String {
    let mut out = String::with_capacity(28 + key.len() + ty.len());
    out.push('\'');
    out.push_str(key);
    out.push_str("' out of ");
    out.push_str(ty);
    out.push_str(" range (");
    push_u64_dec(&mut out, val);
    out.push(')');
    out
}

fn check_opt_u8(field: OptU64Field, key: &str, default: u8) -> Result<u8, String> {
    match check_opt_u64_absent(field, key)? {
        None => Ok(default),
        Some(n) => u8::try_from(n).map_err(|_| format_range_err(key, "u8", n)),
    }
}

fn check_req_u16(field: OptU64Field, key: &str) -> Result<u16, String> {
    let n = match field {
        OptU64Field::U64(n) => n,
        _ => return Err(join3("'", key, "' unsigned integer required")),
    };
    u16::try_from(n).map_err(|_| format_range_err(key, "u16", n))
}

fn check_opt_u16(field: OptU64Field, key: &str, default: u16) -> Result<u16, String> {
    match check_opt_u64_absent(field, key)? {
        None => Ok(default),
        Some(n) => u16::try_from(n).map_err(|_| format_range_err(key, "u16", n)),
    }
}

fn check_opt_u32(field: OptU64Field, key: &str, default: u32) -> Result<u32, String> {
    match check_opt_u64_absent(field, key)? {
        None => Ok(default),
        Some(n) => u32::try_from(n).map_err(|_| format_range_err(key, "u32", n)),
    }
}

fn check_opt_u32_none(field: OptU64Field, key: &str) -> Result<Option<u32>, String> {
    match check_opt_u64_nullable(field, key)? {
        None => Ok(None),
        Some(n) => u32::try_from(n)
            .map(Some)
            .map_err(|_| format_range_err(key, "u32", n)),
    }
}

fn check_opt_usize(field: OptU64Field, key: &str, default: usize) -> Result<usize, String> {
    match check_opt_u64_absent(field, key)? {
        None => Ok(default),
        Some(n) => usize::try_from(n).map_err(|_| format_range_err(key, "usize", n)),
    }
}

fn check_opt_bool(field: OptBoolField, key: &str, default: bool) -> Result<bool, String> {
    match field {
        OptBoolField::Absent => Ok(default),
        OptBoolField::Bool(b) => Ok(b),
        OptBoolField::Null | OptBoolField::WrongType => Err(join3("'", key, "' must be a boolean")),
    }
}

fn parse_device_subobject<'a>(
    cur: &mut JsonCursor<'a>,
    scratch: &mut String,
) -> Result<Result<DeviceMatch, String>, ()> {
    cur.skip_ws();
    if cur.peek() != Some(b'{') {
        cur.skip_value(1)?;
        return Ok(Err(String::from("'device' must be a JSON object")));
    }
    let mark = scratch.len();
    let mut kind = OptStrField::Absent;
    let mut device_id = OptU64Field::Absent;
    let mut vendor_id = OptU64Field::Absent;
    let mut product_id = OptU64Field::Absent;
    let mut interface = OptU64Field::Absent;
    scan_object_entries(cur, scratch, 1, |cur, key, scratch| {
        let val = parse_scalar_value(cur, scratch, 2)?;
        match key.resolve(scratch) {
            "kind" => kind = into_opt_str_field(val),
            "device_id" => device_id = into_opt_u64_field(val),
            "vendor_id" => vendor_id = into_opt_u64_field(val),
            "product_id" => product_id = into_opt_u64_field(val),
            "interface" => interface = into_opt_u64_field(val),
            _ => {}
        }
        Ok(())
    })?;

    let res = (|| {
        let kind_str = check_req_str(kind, scratch, "kind")?;
        match kind_str {
            "sim" => Ok(DeviceMatch::Sim {
                device_id: check_opt_u32(device_id, "device_id", 1)?,
            }),
            "usb_hid" => Ok(DeviceMatch::UsbHid {
                vendor_id: check_req_u16(vendor_id, "vendor_id")?,
                product_id: check_req_u16(product_id, "product_id")?,
                interface: check_opt_u8(interface, "interface", 0)?,
            }),
            "usb_interface" => Ok(DeviceMatch::UsbInterface {
                vendor_id: check_req_u16(vendor_id, "vendor_id")?,
                product_id: check_req_u16(product_id, "product_id")?,
                interface: check_opt_u8(interface, "interface", 0)?,
            }),
            "pci" => Ok(DeviceMatch::Pci {
                vendor_id: check_req_u16(vendor_id, "vendor_id")?,
                device_id: check_req_u16(device_id, "device_id")?,
            }),
            _ => Err(join3("unsupported device.kind '", kind_str, "'")),
        }
    })();
    scratch.truncate(mark);
    Ok(res)
}

fn parse_capability_subobject<'a>(
    cur: &mut JsonCursor<'a>,
    scratch: &mut String,
) -> Result<Result<DriverCapability, String>, ()> {
    cur.skip_ws();
    if cur.peek() != Some(b'{') {
        cur.skip_value(2)?;
        return Ok(Err(String::from("each capability must be a JSON object")));
    }
    let mark = scratch.len();
    let mut kind = OptStrField::Absent;
    let mut device_id = OptU64Field::Absent;
    let mut max_regs = OptU64Field::Absent;
    let mut allow_write = OptBoolField::Absent;
    let mut vendor_id = OptU64Field::Absent;
    let mut product_id = OptU64Field::Absent;
    let mut interface = OptU64Field::Absent;
    let mut allow_control = OptBoolField::Absent;
    let mut allow_bulk = OptBoolField::Absent;
    let mut bus = OptU64Field::Absent;
    let mut dev = OptU64Field::Absent;
    let mut func = OptU64Field::Absent;
    let mut max_dma_bytes = OptU64Field::Absent;
    let mut iommu_required = OptBoolField::Absent;
    let mut bar_index = OptU64Field::Absent;
    let mut max_bytes = OptU64Field::Absent;

    scan_object_entries(cur, scratch, 2, |cur, key, scratch| {
        let val = parse_scalar_value(cur, scratch, 3)?;
        match key.resolve(scratch) {
            "kind" => kind = into_opt_str_field(val),
            "device_id" => device_id = into_opt_u64_field(val),
            "max_regs" => max_regs = into_opt_u64_field(val),
            "allow_write" => allow_write = into_opt_bool_field(val),
            "vendor_id" => vendor_id = into_opt_u64_field(val),
            "product_id" => product_id = into_opt_u64_field(val),
            "interface" => interface = into_opt_u64_field(val),
            "allow_control" => allow_control = into_opt_bool_field(val),
            "allow_bulk" => allow_bulk = into_opt_bool_field(val),
            "bus" => bus = into_opt_u64_field(val),
            "dev" => dev = into_opt_u64_field(val),
            "func" => func = into_opt_u64_field(val),
            "max_dma_bytes" => max_dma_bytes = into_opt_u64_field(val),
            "iommu_required" => iommu_required = into_opt_bool_field(val),
            "bar_index" => bar_index = into_opt_u64_field(val),
            "max_bytes" => max_bytes = into_opt_u64_field(val),
            _ => {}
        }
        Ok(())
    })?;

    let res = (|| {
        let kind_str = check_req_str(kind, scratch, "kind")?;
        match kind_str {
            "sim_device" => Ok(DriverCapability::SimDevice {
                device_id: check_opt_u32(device_id, "device_id", 1)?,
                max_regs: check_opt_u16(max_regs, "max_regs", SIM_REG_COUNT)?,
                allow_write: check_opt_bool(allow_write, "allow_write", true)?,
            }),
            "usb_hid" => Ok(DriverCapability::UsbHid {
                vendor_id: check_req_u16(vendor_id, "vendor_id")?,
                product_id: check_req_u16(product_id, "product_id")?,
                interface: check_opt_u8(interface, "interface", 0)?,
            }),
            "usb_interface" => Ok(DriverCapability::UsbInterface {
                vendor_id: check_req_u16(vendor_id, "vendor_id")?,
                product_id: check_req_u16(product_id, "product_id")?,
                interface: check_opt_u8(interface, "interface", 0)?,
                allow_control: check_opt_bool(allow_control, "allow_control", true)?,
                allow_bulk: check_opt_bool(allow_bulk, "allow_bulk", true)?,
            }),
            "pci_dma" => Ok(DriverCapability::PciDma {
                bus: check_opt_u8(bus, "bus", 0)?,
                dev: check_opt_u8(dev, "dev", 0)?,
                func: check_opt_u8(func, "func", 0)?,
                max_dma_bytes: check_opt_usize(max_dma_bytes, "max_dma_bytes", 4096)?,
                iommu_required: check_opt_bool(iommu_required, "iommu_required", true)?,
            }),
            "pci_mmio" => Ok(DriverCapability::PciMmio {
                bus: check_opt_u8(bus, "bus", 0)?,
                dev: check_opt_u8(dev, "dev", 0)?,
                func: check_opt_u8(func, "func", 0)?,
                bar_index: check_opt_u8(bar_index, "bar_index", 0)?,
                max_bytes: check_opt_usize(max_bytes, "max_bytes", 4096)?,
                allow_write: check_opt_bool(allow_write, "allow_write", false)?,
            }),
            "pci_irq" => Ok(DriverCapability::PciIrq {
                bus: check_opt_u8(bus, "bus", 0)?,
                dev: check_opt_u8(dev, "dev", 0)?,
                func: check_opt_u8(func, "func", 0)?,
            }),
            "irq_notify" => Ok(DriverCapability::IrqNotify {
                device_id: check_opt_u32(device_id, "device_id", 1)?,
            }),
            _ => Err(join3("unsupported capability.kind '", kind_str, "'")),
        }
    })();
    scratch.truncate(mark);
    Ok(res)
}

fn parse_capabilities_array<'a>(
    cur: &mut JsonCursor<'a>,
    scratch: &mut String,
) -> Result<Result<Vec<DriverCapability>, String>, ()> {
    cur.skip_ws();
    if !cur.consume(b'[') {
        cur.skip_value(1)?;
        return Ok(Err(String::from("capabilities array required")));
    }
    cur.skip_ws();
    let mut caps = Vec::new();
    let mut first_err: Option<String> = None;
    if cur.consume(b']') {
        return Ok(Ok(caps));
    }
    loop {
        cur.skip_ws();
        let item_res = parse_capability_subobject(cur, scratch)?;
        if first_err.is_none() {
            match item_res {
                Ok(cap) => caps.push(cap),
                Err(e) => first_err = Some(e),
            }
        }
        cur.skip_ws();
        if cur.consume(b']') {
            break;
        }
        if !cur.consume(b',') {
            return Err(());
        }
    }
    match first_err {
        Some(e) => Ok(Err(e)),
        None => Ok(Ok(caps)),
    }
}

/// Parses `driver_host::trial_json` in a single pass with zero `serde_json::Value` DOM trees,
/// preserving exact validation order and error messages.
pub fn parse_driver_trial_request(
    body: &str,
    default_time_budget_ns: u64,
) -> Result<ParsedDriverTrial, String> {
    let mut scratch = String::new();
    let mut name = OptStrField::Absent;
    let mut abi_version = OptU64Field::Absent;
    let mut revision = OptU64Field::Absent;
    let mut rollback_revision = OptU64Field::Absent;
    let mut device: Option<Result<DeviceMatch, String>> = None;
    let mut capabilities: Option<Result<Vec<DriverCapability>, String>> = None;
    let mut dma_budget_bytes = OptU64Field::Absent;
    let mut launch_mode = OptStrField::Absent;
    let mut elf = OptStrField::Absent;
    let mut build_id = OptU64Field::Absent;
    let mut artifact = OptStrField::Absent;
    let mut elf_sha256 = OptStrField::Absent;
    let mut source_sha256 = OptStrField::Absent;
    let mut args: Option<Result<Option<Vec<String>>, String>> = None;
    let mut fault_rounds = OptU64Field::Absent;
    let mut time_budget_ms = OptU64Field::Absent;

    scan_top_level_object(
        body,
        &mut scratch,
        "invalid driver trial JSON",
        "driver trial payload must be a JSON object",
        |cur, key, scratch| {
            match key.resolve(scratch) {
                "device" => {
                    device = Some(parse_device_subobject(cur, scratch)?);
                }
                "capabilities" => {
                    capabilities = Some(parse_capabilities_array(cur, scratch)?);
                }
                "args" => {
                    args = Some(parse_string_array_opt(cur, scratch, "args")?);
                }
                "name" => name = into_opt_str_field(parse_scalar_value(cur, scratch, 1)?),
                "abi_version" => {
                    abi_version = into_opt_u64_field(parse_scalar_value(cur, scratch, 1)?);
                }
                "revision" => {
                    revision = into_opt_u64_field(parse_scalar_value(cur, scratch, 1)?);
                }
                "rollback_revision" => {
                    rollback_revision = into_opt_u64_field(parse_scalar_value(cur, scratch, 1)?);
                }
                "dma_budget_bytes" => {
                    dma_budget_bytes = into_opt_u64_field(parse_scalar_value(cur, scratch, 1)?);
                }
                "launch_mode" => {
                    launch_mode = into_opt_str_field(parse_scalar_value(cur, scratch, 1)?);
                }
                "elf" => elf = into_opt_str_field(parse_scalar_value(cur, scratch, 1)?),
                "build_id" => {
                    build_id = into_opt_u64_field(parse_scalar_value(cur, scratch, 1)?);
                }
                "artifact" => {
                    artifact = into_opt_str_field(parse_scalar_value(cur, scratch, 1)?);
                }
                "elf_sha256" => {
                    elf_sha256 = into_opt_str_field(parse_scalar_value(cur, scratch, 1)?);
                }
                "source_sha256" => {
                    source_sha256 = into_opt_str_field(parse_scalar_value(cur, scratch, 1)?);
                }
                "fault_rounds" => {
                    fault_rounds = into_opt_u64_field(parse_scalar_value(cur, scratch, 1)?);
                }
                "time_budget_ms" => {
                    time_budget_ms = into_opt_u64_field(parse_scalar_value(cur, scratch, 1)?);
                }
                _ => cur.skip_value(1)?,
            }
            Ok(())
        },
    )?;

    let name = String::from(check_req_str(name, &scratch, "name")?);
    let abi_version =
        check_opt_u64_absent(abi_version, "abi_version")?.unwrap_or(DRIVER_ABI_VERSION);
    let revision = check_opt_u32(revision, "revision", 1)?;
    let rollback_revision = check_opt_u32_none(rollback_revision, "rollback_revision")?;
    let device = device.ok_or_else(|| String::from("device object required"))??;
    let capabilities =
        capabilities.ok_or_else(|| String::from("capabilities array required"))??;
    let dma_budget_bytes = check_opt_usize(dma_budget_bytes, "dma_budget_bytes", 0)?;
    let launch_mode = match check_opt_str(launch_mode, &scratch, "launch_mode")? {
        None => DriverLaunchMode::OneShot,
        Some(raw) => DriverLaunchMode::from_str(raw).ok_or_else(|| {
            join3(
                "unsupported 'launch_mode' '",
                raw,
                "' (expected 'one_shot' or 'service')",
            )
        })?,
    };
    let elf = check_opt_str(elf, &scratch, "elf")?.map(String::from);
    let build_id = check_opt_u64_nullable(build_id, "build_id")?;
    let artifact = check_opt_str(artifact, &scratch, "artifact")?.map(String::from);
    let elf_sha256 = check_opt_str(elf_sha256, &scratch, "elf_sha256")?.map(String::from);
    let source_sha256 = check_opt_str(source_sha256, &scratch, "source_sha256")?.map(String::from);
    let args = match args {
        None => None,
        Some(res) => res?,
    };
    let fault_rounds = check_opt_u32(fault_rounds, "fault_rounds", 0)?;
    let time_budget_ns = match check_opt_u64_absent(time_budget_ms, "time_budget_ms")? {
        None => default_time_budget_ns,
        Some(ms) => ms.clamp(50, 60_000) * 1_000_000,
    };

    Ok(ParsedDriverTrial {
        name,
        abi_version,
        revision,
        rollback_revision,
        device,
        capabilities,
        dma_budget_bytes,
        launch_mode,
        elf,
        build_id,
        artifact,
        elf_sha256,
        source_sha256,
        args,
        fault_rounds,
        time_budget_ns,
    })
}

// ============================================================================
// 3. Zero-Fmt Status, Diagnostic & Error Formatters (`intents`, `driver_*`, `build`, `dev_loop`)
// ============================================================================

/// Formats `"opened {grant_path} (zero-copy grant) in running {label}. {status}"`.
#[inline]
pub fn format_intent_opened_grant(grant_path: &str, label: &str, status: &str) -> String {
    let mut out = String::with_capacity(38 + grant_path.len() + label.len() + status.len());
    out.push_str("opened ");
    out.push_str(grant_path);
    out.push_str(" (zero-copy grant) in running ");
    out.push_str(label);
    out.push_str(". ");
    out.push_str(status);
    out
}

/// Formats `"launched {label} ({launch}) with live zero-copy grant for {host_path}. {status}"`.
#[inline]
pub fn format_intent_launched_grant(
    label: &str,
    launch: &str,
    host_path: &str,
    status: &str,
) -> String {
    let mut out =
        String::with_capacity(48 + label.len() + launch.len() + host_path.len() + status.len());
    out.push_str("launched ");
    out.push_str(label);
    out.push_str(" (");
    out.push_str(launch);
    out.push_str(") with live zero-copy grant for ");
    out.push_str(host_path);
    out.push_str(". ");
    out.push_str(status);
    out
}

/// Formats the legacy MiB handoff cap error message for `intents.rs`.
#[inline]
pub fn format_intent_legacy_cap_err(max_mib: usize) -> String {
    let mut out = String::with_capacity(116);
    out.push_str("file exceeds ");
    push_usize_dec(&mut out, max_mib);
    out.push_str(
        " MiB legacy handoff cap (update container image with /mnt/vfs_ro for unlimited zero-copy opens)",
    );
    out
}

/// Formats `"opened /tmp/{rel} in running {label}"`.
#[inline]
pub fn format_intent_opened_tmp(rel: &str, label: &str) -> String {
    let mut out = String::with_capacity(24 + rel.len() + label.len());
    out.push_str("opened /tmp/");
    out.push_str(rel);
    out.push_str(" in running ");
    out.push_str(label);
    out
}

/// Formats `"launched {label} ({launch}) with /tmp/{rel}"`.
#[inline]
pub fn format_intent_launched_tmp(label: &str, launch: &str, rel: &str) -> String {
    let mut out = String::with_capacity(24 + label.len() + launch.len() + rel.len());
    out.push_str("launched ");
    out.push_str(label);
    out.push_str(" (");
    out.push_str(launch);
    out.push_str(") with /tmp/");
    out.push_str(rel);
    out
}

/// Formats `"maximum persistent driver services ({max}) reached"`.
#[inline]
pub fn format_max_driver_services_err(max: usize) -> String {
    let mut out = String::with_capacity(56);
    out.push_str("maximum persistent driver services (");
    push_usize_dec(&mut out, max);
    out.push_str(") reached");
    out
}

/// Formats USB interface claim conflict errors for both `driver_service` and `driver_host`.
#[inline]
pub fn format_usb_iface_claimed_err(inst: u64, iface: u8, service_name: Option<&str>) -> String {
    let extra = service_name.map_or(32, |n| 40 + n.len());
    let mut out = String::with_capacity(64 + extra);
    out.push_str("USB interface (instance=");
    push_u64_dec(&mut out, inst);
    out.push_str(", iface=");
    push_u64_dec(&mut out, u64::from(iface));
    match service_name {
        Some(name) => {
            out.push_str(") already claimed by active driver service '");
            out.push_str(name);
            out.push('\'');
        }
        None => out.push_str(") currently claimed by an active driver trial"),
    }
    out
}

/// Formats `"{prefix}{path}{middle}{err}"` without `alloc::format!`.
#[inline]
pub fn format_path_status_err(prefix: &str, path: &str, middle: &str, err: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + path.len() + middle.len() + err.len());
    out.push_str(prefix);
    out.push_str(path);
    out.push_str(middle);
    out.push_str(err);
    out
}

/// Formats `"restarted attempt {restarts}/{max_restarts} (instance={inst})"`.
#[inline]
pub fn format_driver_service_restarted_detail(
    restarts: u32,
    max_restarts: u32,
    inst: u64,
) -> String {
    let mut out = String::with_capacity(64);
    out.push_str("restarted attempt ");
    push_u64_dec(&mut out, u64::from(restarts));
    out.push('/');
    push_u64_dec(&mut out, u64::from(max_restarts));
    out.push_str(" (instance=");
    push_u64_dec(&mut out, inst);
    out.push(')');
    out
}

/// Formats `"service crashed (fault vector {v})"` or `"service exited (code {exit_code})"`.
#[inline]
pub fn format_driver_service_terminated_reason(
    exit_code: i32,
    fault_vector: Option<u64>,
) -> String {
    let mut out = String::with_capacity(44);
    match fault_vector {
        Some(v) => {
            out.push_str("service crashed (fault vector ");
            push_u64_dec(&mut out, v);
            out.push(')');
        }
        None => {
            out.push_str("service exited (code ");
            push_i32_dec(&mut out, exit_code);
            out.push(')');
        }
    }
    out
}

/// Formats `"driver service '{name}' is not running (state={state})"`.
#[inline]
pub fn format_driver_service_not_running_state(name: &str, state: &str) -> String {
    let mut out = String::with_capacity(40 + name.len() + state.len());
    out.push_str("driver service '");
    out.push_str(name);
    out.push_str("' is not running (state=");
    out.push_str(state);
    out.push(')');
    out
}

/// Formats driver DMA buffer layout/allocation failure without `alloc::format!`.
#[inline]
pub fn format_dma_alloc_err(layout_failed: bool, bytes: usize) -> String {
    let mut out = String::with_capacity(72);
    if layout_failed {
        out.push_str("invalid driver DMA buffer layout (");
        push_usize_dec(&mut out, bytes);
        out.push_str(" B)");
    } else {
        out.push_str("failed to allocate ");
        push_usize_dec(&mut out, bytes);
        out.push_str(" B 4 KiB-aligned driver DMA buffer");
    }
    out
}

/// Parameterized variant for PCI BAR attach/validation errors in `driver_host::PciDriverBinding`.
#[derive(Clone, Copy, Debug)]
pub enum PciBarErrKind<'a> {
    /// Effective BAR aperture smaller than 4 bytes.
    TooSmall(usize),
    /// BAR aperture overlaps kernel-managed MSI-X table/PBA.
    MsixOverlap(usize),
    /// `ring0::map_mmio_uc` error with physical base and reason string.
    MapFailed {
        /// Physical base address of the BAR.
        phys_base: u64,
        /// Kernel mapping error string.
        err: &'a str,
    },
    /// Duplicate or invalid BAR slot insertion.
    Duplicate,
}

#[inline]
fn push_pci_bdf(out: &mut String, bus: u8, dev: u8, func: u8) {
    push_hex_u8_padded(out, bus);
    out.push(':');
    push_hex_u8_padded(out, dev);
    out.push('.');
    push_u64_dec(out, u64::from(func));
}

/// Appends any PCI BAR attach error with uniform `PCI BB:DD.F` / `map PCI BB:DD.F` formatting
/// directly onto `out` without clearing.
pub fn append_pci_bar_err_into(
    out: &mut String,
    kind: PciBarErrKind<'_>,
    bus: u8,
    dev: u8,
    func: u8,
    bar_index: u8,
) {
    let extra = match kind {
        PciBarErrKind::MapFailed { err, .. } => err.len(),
        _ => 0,
    };
    out.reserve(96 + extra);
    match kind {
        PciBarErrKind::TooSmall(effective_len) => {
            out.push_str("PCI ");
            push_pci_bdf(out, bus, dev, func);
            out.push_str(" BAR");
            push_u64_dec(out, u64::from(bar_index));
            out.push_str(" effective length ");
            push_usize_dec(out, effective_len);
            out.push_str(" too small");
        }
        PciBarErrKind::MsixOverlap(effective_len) => {
            out.push_str("PCI ");
            push_pci_bdf(out, bus, dev, func);
            out.push_str(" PciMmio BAR");
            push_u64_dec(out, u64::from(bar_index));
            out.push_str(" (");
            push_hex_u64_prefixed(out, effective_len as u64);
            out.push_str(" B) overlaps kernel-managed MSI-X table/PBA");
        }
        PciBarErrKind::MapFailed { phys_base, err } => {
            out.push_str("map PCI ");
            push_pci_bdf(out, bus, dev, func);
            out.push_str(" BAR");
            push_u64_dec(out, u64::from(bar_index));
            out.push_str(" @");
            push_hex_u64_prefixed(out, phys_base);
            out.push_str(": ");
            out.push_str(err);
        }
        PciBarErrKind::Duplicate => {
            out.push_str("duplicate or invalid PCI ");
            push_pci_bdf(out, bus, dev, func);
            out.push_str(" BAR");
            push_u64_dec(out, u64::from(bar_index));
        }
    }
}

/// Formats any PCI BAR attach error with uniform `PCI BB:DD.F` / `map PCI BB:DD.F` formatting.
pub fn format_pci_bar_err(
    kind: PciBarErrKind<'_>,
    bus: u8,
    dev: u8,
    func: u8,
    bar_index: u8,
) -> String {
    let extra = match kind {
        PciBarErrKind::MapFailed { err, .. } => err.len(),
        _ => 0,
    };
    let mut out = String::with_capacity(96 + extra);
    append_pci_bar_err_into(&mut out, kind, bus, dev, func, bar_index);
    out
}

/// Formats `"one-shot boot probe exit={exit_code} fault={fault_vector:?} leaked={leaked}"`.
#[inline]
pub fn format_boot_probe_fail_detail(
    exit_code: i32,
    fault_vector: Option<u64>,
    leaked_bytes: usize,
) -> String {
    let mut out = String::with_capacity(64);
    out.push_str("one-shot boot probe exit=");
    push_i32_dec(&mut out, exit_code);
    out.push_str(" fault=");
    push_opt_u64_debug(&mut out, fault_vector);
    out.push_str(" leaked=");
    push_usize_dec(&mut out, leaked_bytes);
    out
}

/// Formats `"'fault_rounds' ({fault_rounds}) exceeds max ({max})"`.
#[inline]
pub fn format_fault_rounds_exceeded_err(fault_rounds: u32, max: u32) -> String {
    let mut out = String::with_capacity(48);
    out.push_str("'fault_rounds' (");
    push_u64_dec(&mut out, u64::from(fault_rounds));
    out.push_str(") exceeds max (");
    push_u64_dec(&mut out, u64::from(max));
    out.push(')');
    out
}

/// Diagnostic failure variants emitted during `driver_host::run_fault_recovery_trial`.
#[derive(Clone, Copy, Debug)]
pub enum FaultRoundFailure<'a> {
    /// Driver execution returned an error during `"fault"` or `"restart"` phase.
    RunFailed {
        /// Zero-based recovery round index.
        round: u32,
        /// Phase name (`"fault"` or `"restart"`).
        phase: &'a str,
        /// Inner error string.
        err: &'a str,
    },
    /// Active grants or guest bytes leaked on fault detach.
    DetachLeak {
        /// Zero-based recovery round index.
        round: u32,
        /// Remaining grant count.
        active_grants: usize,
        /// Leaked Ring-3 bytes.
        leaked_bytes: usize,
    },
    /// Expected Ring-3 `#UD` crash vector `Some(6)` did not occur.
    ExpectedUdCrash {
        /// Zero-based recovery round index.
        round: u32,
        /// Actual fault vector returned.
        got: Option<u64>,
    },
    /// Faulted run unexpectedly exited 0 without detecting `mode`.
    FaultUndetected {
        /// Zero-based recovery round index.
        round: u32,
        /// Injected `SimFaultMode`.
        mode: SimFaultMode,
    },
    /// Recovery restart run failed invariants.
    RestartInvariantFailed {
        /// Zero-based recovery round index.
        round: u32,
        /// Restart Ring-3 exit code.
        rc: i32,
        /// Restart fault vector, if any.
        fault: Option<u64>,
        /// Active grants remaining.
        grants: usize,
        /// Leaked Ring-3 bytes.
        leaked_bytes: usize,
    },
}

/// Appends any `run_fault_recovery_trial` failure string directly onto `out` without clearing.
pub fn append_fault_round_failure_into(out: &mut String, fail: FaultRoundFailure<'_>) {
    let extra = match fail {
        FaultRoundFailure::RunFailed { phase, err, .. } => phase.len() + err.len(),
        _ => 0,
    };
    out.reserve(96 + extra);
    match fail {
        FaultRoundFailure::RunFailed { round, phase, err } => {
            out.push_str("round ");
            push_u64_dec(out, u64::from(round));
            out.push(' ');
            out.push_str(phase);
            out.push_str(" run failed: ");
            out.push_str(err);
        }
        FaultRoundFailure::DetachLeak {
            round,
            active_grants,
            leaked_bytes,
        } => {
            out.push_str("round ");
            push_u64_dec(out, u64::from(round));
            out.push_str(" detach leak: grants=");
            push_usize_dec(out, active_grants);
            out.push_str(" leaked_bytes=");
            push_usize_dec(out, leaked_bytes);
        }
        FaultRoundFailure::ExpectedUdCrash { round, got } => {
            out.push_str("round ");
            push_u64_dec(out, u64::from(round));
            out.push_str(" expected #UD (6) crash, got ");
            push_opt_u64_debug(out, got);
        }
        FaultRoundFailure::FaultUndetected { round, mode } => {
            out.push_str("round ");
            push_u64_dec(out, u64::from(round));
            out.push_str(" (");
            out.push_str(sim_fault_mode_debug(mode));
            out.push_str(") driver did not detect injected device fault");
        }
        FaultRoundFailure::RestartInvariantFailed {
            round,
            rc,
            fault,
            grants,
            leaked_bytes,
        } => {
            out.push_str("round ");
            push_u64_dec(out, u64::from(round));
            out.push_str(" restart failed: rc=");
            push_i32_dec(out, rc);
            out.push_str(" fault=");
            push_opt_u64_debug(out, fault);
            out.push_str(" grants=");
            push_usize_dec(out, grants);
            out.push_str(" leaked_bytes=");
            push_usize_dec(out, leaked_bytes);
        }
    }
}

/// Formats any `run_fault_recovery_trial` failure string into a single exact `String`.
pub fn format_fault_round_failure(fail: FaultRoundFailure<'_>) -> String {
    let extra = match fail {
        FaultRoundFailure::RunFailed { phase, err, .. } => phase.len() + err.len(),
        _ => 0,
    };
    let mut out = String::with_capacity(96 + extra);
    append_fault_round_failure_into(&mut out, fail);
    out
}

/// Formats `"trial receipt revision mismatch for '{name}': passed rev {passed}, requested rev {req}"`.
#[inline]
pub fn format_trial_rev_mismatch_err(name: &str, passed: u32, requested: u32) -> String {
    let mut out = String::with_capacity(80 + name.len());
    out.push_str("trial receipt revision mismatch for '");
    out.push_str(name);
    out.push_str("': passed rev ");
    push_u64_dec(&mut out, u64::from(passed));
    out.push_str(", requested rev ");
    push_u64_dec(&mut out, u64::from(requested));
    out
}

/// Writes `POST /driver/trial` queued JSON line from raw `[u8; 32]` digest without intermediate
/// hex `String` cloning.
pub fn write_driver_trial_queued_json_from_sha_into(
    out: &mut String,
    id: u64,
    elf_sha256: &[u8; 32],
    allocated_bytes: usize,
) {
    let mut hex = [0u8; 64];
    let hex_str = encode_hex32_lower_stack(elf_sha256, &mut hex);
    crate::ui_apps_drvhost_hotpath::write_driver_trial_queued_json_into(
        out,
        id,
        hex_str,
        allocated_bytes,
    );
}

/// Formats `"{base} arena_bytes_after={arena_bytes_after}"` without `alloc::format!`.
#[inline]
pub fn format_native_unavailable_err(base: &str, arena_bytes_after: usize) -> String {
    let mut out = String::with_capacity(32 + base.len());
    out.push_str(base);
    out.push_str(" arena_bytes_after=");
    push_usize_dec(&mut out, arena_bytes_after);
    out
}

/// Formats `"{prefix}{errno})"` (e.g. `"macro worker input failed (errno=-22)"`).
#[inline]
pub fn format_errno_err(prefix: &str, errno: i64) -> String {
    let mut out = String::with_capacity(prefix.len() + 24);
    out.push_str(prefix);
    out.push_str(" (errno=");
    crate::tool_json_hotpath::write_i64_dec_into(&mut out, errno);
    out.push(')');
    out
}

/// Formats `"{prefix}{path}{middle} (errno={errno})"`.
#[inline]
pub fn format_path_errno_err(prefix: &str, path: &str, middle: &str, errno: i64) -> String {
    let mut out = String::with_capacity(prefix.len() + path.len() + middle.len() + 24);
    out.push_str(prefix);
    out.push_str(path);
    out.push_str(middle);
    out.push_str(" (errno=");
    crate::tool_json_hotpath::write_i64_dec_into(&mut out, errno);
    out.push(')');
    out
}

/// Borrowed diagnostic snapshot for isolated proc-macro worker failure formatting.
#[derive(Clone, Copy, Debug)]
pub struct MacroWorkerExecErrView<'a> {
    /// Worker exit code.
    pub exit_code: i32,
    /// Build unit index.
    pub unit_idx: usize,
    /// Macro worker path identifier.
    pub macro_worker: &'a str,
    /// Optional Ring-3 fault vector (`None` for macro reply validation failure).
    pub fault_vector: Option<u64>,
    /// Whether `fault=<opt>` should be emitted (true on worker exec fail, false on reply fail).
    pub include_fault: bool,
    /// Current allocated worker heap bytes.
    pub worker_allocated_after: usize,
    /// Current VM arena used bytes.
    pub arena_bytes_after: usize,
    /// Detail message appended after newline.
    pub detail: &'a str,
}

/// Appends proc-macro worker execution or invalid-reply failure messages directly onto `out`.
pub fn append_macro_worker_err_into(out: &mut String, v: &MacroWorkerExecErrView<'_>) {
    out.reserve(144 + v.macro_worker.len() + v.detail.len());
    out.push_str("exit_status=");
    push_i32_dec(out, v.exit_code);
    out.push_str(" backend=native unit=");
    push_usize_dec(out, v.unit_idx);
    out.push_str(" macro=");
    out.push_str(v.macro_worker);
    if v.include_fault {
        out.push_str(" fault=");
        push_opt_u64_debug(out, v.fault_vector);
    }
    out.push_str(" worker_allocated_after=");
    push_usize_dec(out, v.worker_allocated_after);
    out.push_str(" arena_bytes_after=");
    push_usize_dec(out, v.arena_bytes_after);
    out.push('\n');
    out.push_str(v.detail);
}

/// Formats proc-macro worker execution or invalid-reply failure messages into a single `String`.
pub fn format_macro_worker_err(v: &MacroWorkerExecErrView<'_>) -> String {
    let mut out = String::with_capacity(144 + v.macro_worker.len() + v.detail.len());
    append_macro_worker_err_into(&mut out, v);
    out
}

/// Formats `"{prefix}{unit_idx}{middle}{err}"` without `alloc::format!`.
#[inline]
pub fn format_native_unit_step_err(
    prefix: &str,
    unit_idx: usize,
    middle: &str,
    err: &str,
) -> String {
    let mut out = String::with_capacity(24 + prefix.len() + middle.len() + err.len());
    out.push_str(prefix);
    push_usize_dec(&mut out, unit_idx);
    out.push_str(middle);
    out.push_str(err);
    out
}

/// Formats `"native rustc failed exit={exit_code} fault={fault:?} rip={rip:#x}"`.
#[inline]
pub fn format_native_rustc_crash_err(exit_code: i32, fault: Option<u64>, rip: u64) -> String {
    let mut out = String::with_capacity(80);
    out.push_str("native rustc failed exit=");
    push_i32_dec(&mut out, exit_code);
    out.push_str(" fault=");
    push_opt_u64_debug(&mut out, fault);
    out.push_str(" rip=");
    push_hex_u64_prefixed(&mut out, rip);
    out
}

/// Borrowed diagnostic snapshot for native `rustc` unit compilation failure formatting.
#[derive(Clone, Copy, Debug)]
pub struct NativeRustcUnitErrView<'a> {
    /// Effective compiler exit status.
    pub exit_code: i32,
    /// Build unit index.
    pub unit_idx: usize,
    /// Execution slices consumed.
    pub rustc_slices: u64,
    /// Peak Ring-3 memory footprint in bytes.
    pub rustc_peak_bytes: usize,
    /// Allocated worker bytes after unit.
    pub worker_allocated_after: usize,
    /// VM arena bytes in use.
    pub arena_bytes_after: usize,
    /// Frozen build provenance string (empty or leading-space prefixed).
    pub provenance: &'a str,
    /// Compiler stderr/crash detail appended after newline.
    pub detail: &'a str,
}

/// Appends native `rustc` unit compilation failure diagnostic directly onto `out` without clearing.
pub fn append_native_rustc_unit_err_into(out: &mut String, v: &NativeRustcUnitErrView<'_>) {
    out.reserve(144 + v.provenance.len() + v.detail.len());
    out.push_str("exit_status=");
    push_i32_dec(out, v.exit_code);
    out.push_str(" backend=native unit=");
    push_usize_dec(out, v.unit_idx);
    out.push_str(" rustc_slices=");
    push_u64_dec(out, v.rustc_slices);
    out.push_str(" rustc_peak_mib=");
    push_usize_dec(out, v.rustc_peak_bytes >> 20);
    out.push_str(" worker_allocated_after=");
    push_usize_dec(out, v.worker_allocated_after);
    out.push_str(" arena_bytes_after=");
    push_usize_dec(out, v.arena_bytes_after);
    out.push_str(v.provenance);
    out.push('\n');
    out.push_str(v.detail);
}

/// Formats native `rustc` unit compilation failure diagnostic into a single `String`.
pub fn format_native_rustc_unit_err(v: &NativeRustcUnitErrView<'_>) -> String {
    let mut out = String::with_capacity(144 + v.provenance.len() + v.detail.len());
    append_native_rustc_unit_err_into(&mut out, v);
    out
}

/// Linker output validation failure kinds in `build_service::run_native_workspace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeLinkerOutputErrKind {
    /// Budget validation rejected `out/<name>`.
    Rejected,
    /// Candidate kernel ELF validation rejected `out/<name>`.
    InvalidKernel,
    /// Linker exited 0 without producing valid ELF `out/<name>`.
    Missing,
}

/// Formats `"exit_status={exit_code} {metrics}\nnative linker failed (fault={fault:?}): {log}"`.
pub fn format_native_linker_fault_err(
    exit_code: i32,
    metrics: &str,
    fault: Option<u64>,
    log: &str,
) -> String {
    let mut out = String::with_capacity(72 + metrics.len() + log.len());
    out.push_str("exit_status=");
    push_i32_dec(&mut out, exit_code);
    out.push(' ');
    out.push_str(metrics);
    out.push_str("\nnative linker failed (fault=");
    push_opt_u64_debug(&mut out, fault);
    out.push_str("): ");
    out.push_str(log);
    out
}

/// Formats native linker output validation failure without `alloc::format!`.
pub fn format_native_linker_output_err(
    kind: NativeLinkerOutputErrKind,
    metrics: &str,
    expected_name: &str,
    detail: &str,
) -> String {
    let mid = match kind {
        NativeLinkerOutputErrKind::Rejected => "\nnative linker output out/",
        NativeLinkerOutputErrKind::InvalidKernel => {
            "\nnative linker produced invalid kernel ELF out/"
        }
        NativeLinkerOutputErrKind::Missing => "\nnative linker did not produce valid ELF out/",
    };
    let tail = match kind {
        NativeLinkerOutputErrKind::Rejected => " rejected: ",
        NativeLinkerOutputErrKind::InvalidKernel | NativeLinkerOutputErrKind::Missing => ": ",
    };
    let mut out = String::with_capacity(
        32 + metrics.len() + mid.len() + expected_name.len() + tail.len() + detail.len(),
    );
    out.push_str("exit_status=1 ");
    out.push_str(metrics);
    out.push_str(mid);
    out.push_str(expected_name);
    out.push_str(tail);
    out.push_str(detail);
    out
}

/// Formats `"{kind} {running_id} does not match requested id"` for `dev_loop::cancel_json`.
#[inline]
pub fn format_dev_id_mismatch_err(kind: &str, running_id: u64) -> String {
    let mut out = String::with_capacity(48 + kind.len());
    out.push_str(kind);
    out.push(' ');
    push_u64_dec(&mut out, running_id);
    out.push_str(" does not match requested id");
    out
}

/// Formats `"unknown build_id {id}"` for `dev_loop::handle_build_status`.
#[inline]
pub fn format_unknown_build_id_err(id: u64) -> String {
    let mut out = String::with_capacity(32);
    out.push_str("unknown build_id ");
    push_u64_dec(&mut out, id);
    out
}

/// Formats `"worker exited code={exit_code} fault={fault:?}"` for `dev_loop::handle_test_run`.
#[inline]
pub fn format_worker_exited_err(exit_code: i32, fault: Option<u64>) -> String {
    let mut out = String::with_capacity(48);
    out.push_str("worker exited code=");
    push_i32_dec(&mut out, exit_code);
    out.push_str(" fault=");
    push_opt_u64_debug(&mut out, fault);
    out
}

/// Formats `"driver '{name}' rev {pending_rev} has no durable passing driver.trial receipt"`.
#[inline]
pub fn format_no_passing_driver_trial_receipt_err(name: &str, pending_rev: u32) -> String {
    let mut out = String::with_capacity(64 + name.len());
    out.push_str("driver '");
    out.push_str(name);
    out.push_str("' rev ");
    push_u64_dec(&mut out, u64::from(pending_rev));
    out.push_str(" has no durable passing driver.trial receipt");
    out
}

/// Helper re-export keeping `opt_hex32` json formatting ergonomic without extra imports.
#[inline]
pub fn append_opt_hex32_json_into(out: &mut String, digest: Option<&[u8; 32]>) {
    write_opt_hex32_json_into(out, digest);
}
