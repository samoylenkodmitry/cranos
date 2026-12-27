#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation bare-metal hot-path helpers shared by `vr_host`,
//! `driver_host`, `driver_service`, `build_service`, and `crandesk_app`:
//! - single-pass zero-DOM RFC 8259 JSON extractors for `driver_service`, `driver_host`,
//!   and `vr_host` control/config endpoints,
//! - streaming CranVR `RecommendState`, notice, error, and log formatters (`vr_host`),
//! - single-pass single-buffer ELF64 relocatable object builder, compiler log capper,
//!   and VM/native build metrics formatters (`build_service`),
//! - ring receipt detail formatters without `core::fmt::Arguments` allocations (`driver_*`),
//! - reusable packet staging and steady-state string-capacity utilities (`crandesk_app`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::openai_sse::push_u64_dec;
use crate::vr_host_hotpath::{write_json_f32, write_json_str};
use crate::vr_livewin_gpucomp_hotpath::write_hex_lower_into;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const MAX_JSON_DEPTH: usize = 32;

#[inline]
fn push_usize_dec(out: &mut String, v: usize) {
    push_u64_dec(out, v as u64);
}

#[inline]
fn push_hex_u64_prefixed(out: &mut String, mut v: u64) {
    out.push_str("0x");
    let mut buf = [0u8; 16];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = HEX_LOWER[(v & 0xF) as usize];
        v >>= 4;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

/// Encodes `bytes` directly into a single pre-sized lowercase hex `String`.
#[inline]
pub fn hex_encode_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    write_hex_lower_into(&mut out, bytes);
    out
}

/// Copies `text` into `dst` preserving existing heap capacity when large enough.
#[inline]
pub fn assign_str_reusing_capacity(dst: &mut String, text: &str) {
    dst.clear();
    dst.push_str(text);
}

// ============================================================================
// 1. Single-Pass Zero-DOM RFC 8259 JSON Scanner & Request Extractors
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
                let esc = self.peek().ok_or(())?;
                self.pos += 1;
                match esc {
                    b'"' => scratch.push('"'),
                    b'\\' => scratch.push('\\'),
                    b'/' => scratch.push('/'),
                    b'b' => scratch.push('\u{0008}'),
                    b'f' => scratch.push('\u{000C}'),
                    b'n' => scratch.push('\n'),
                    b'r' => scratch.push('\r'),
                    b't' => scratch.push('\t'),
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
                            let ch = char::from_u32(cp).ok_or(())?;
                            scratch.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(());
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or(())?;
                            scratch.push(ch);
                        }
                    }
                    _ => return Err(()),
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
            scratch.push_str(&self.raw[chunk_start..self.pos]);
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
        if !self.consume(b'"') {
            return Err(());
        }
        while let Some(&b) = self.bytes.get(self.pos) {
            if b < 0x20 {
                return Err(());
            }
            self.pos += 1;
            if b == b'"' {
                return Ok(());
            }
            if b == b'\\' {
                let esc = self.peek().ok_or(())?;
                self.pos += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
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
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(());
                        }
                    }
                    _ => return Err(()),
                }
            }
        }
        Err(())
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
enum OptBoolOrStrField<'a> {
    Absent,
    Null,
    Bool(bool),
    Str(JsonText<'a>),
    WrongType,
}

enum JsonFieldValue<'a> {
    Null,
    Bool(bool),
    Number(Option<u64>),
    Str(JsonText<'a>),
    Other,
}

fn parse_field_value<'a>(
    cur: &mut JsonCursor<'a>,
    scratch: &mut String,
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
            cur.skip_value(1)?;
            Ok(JsonFieldValue::Other)
        }
        _ => Err(()),
    }
}

fn scan_json_object<'a>(
    body: &'a str,
    scratch: &mut String,
    invalid_err: &'static str,
    non_object_err: &'static str,
    mut on_field: impl FnMut(&str, JsonFieldValue<'a>, &str),
) -> Result<bool, String> {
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
    cur.pos += 1;
    cur.skip_ws();
    if cur.consume(b'}') {
        cur.skip_ws();
        if cur.pos != cur.bytes.len() {
            return Err(String::from(invalid_err));
        }
        return Ok(true);
    }
    loop {
        cur.skip_ws();
        let key = cur
            .parse_string_into(scratch)
            .map_err(|()| String::from(invalid_err))?;
        cur.skip_ws();
        if !cur.consume(b':') {
            return Err(String::from(invalid_err));
        }
        let val = parse_field_value(&mut cur, scratch).map_err(|()| String::from(invalid_err))?;
        on_field(key.resolve(scratch), val, scratch);
        cur.skip_ws();
        if cur.consume(b'}') {
            cur.skip_ws();
            if cur.pos != cur.bytes.len() {
                return Err(String::from(invalid_err));
            }
            return Ok(false);
        }
        if !cur.consume(b',') {
            return Err(String::from(invalid_err));
        }
    }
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

fn err_quoted_suffix(key: &str, suffix: &str) -> String {
    let mut out = String::with_capacity(2 + key.len() + suffix.len());
    out.push('\'');
    out.push_str(key);
    out.push('\'');
    out.push_str(suffix);
    out
}

fn err_u32_range(key: &str, n: u64) -> String {
    let mut out = String::with_capacity(42 + key.len());
    out.push('\'');
    out.push_str(key);
    out.push_str("' out of u32 range (");
    push_u64_dec(&mut out, n);
    out.push(')');
    out
}

fn req_str_from<'a>(
    field: OptStrField<'a>,
    scratch: &'a str,
    key: &str,
) -> Result<&'a str, String> {
    match field {
        OptStrField::Str(s) => Ok(s.resolve(scratch)),
        _ => Err(err_quoted_suffix(key, " string required")),
    }
}

fn opt_str_from<'a>(
    field: OptStrField<'a>,
    scratch: &'a str,
    key: &str,
) -> Result<Option<&'a str>, String> {
    match field {
        OptStrField::Absent | OptStrField::Null => Ok(None),
        OptStrField::Str(s) => Ok(Some(s.resolve(scratch))),
        OptStrField::WrongType => Err(err_quoted_suffix(key, " must be a string")),
    }
}

fn opt_u64_absent_from(field: OptU64Field, key: &str) -> Result<Option<u64>, String> {
    match field {
        OptU64Field::Absent => Ok(None),
        OptU64Field::U64(n) => Ok(Some(n)),
        OptU64Field::Null | OptU64Field::WrongType => {
            Err(err_quoted_suffix(key, " must be an unsigned integer"))
        }
    }
}

fn opt_u32_nullable_from(field: OptU64Field, key: &str) -> Result<Option<u32>, String> {
    match field {
        OptU64Field::Absent | OptU64Field::Null => Ok(None),
        OptU64Field::U64(n) => u32::try_from(n)
            .map(Some)
            .map_err(|_| err_u32_range(key, n)),
        OptU64Field::WrongType => Err(err_quoted_suffix(key, " must be an unsigned integer")),
    }
}

/// Borrowed parsed fields for `driver_service::call_json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverServiceCallReq<'a> {
    /// Target driver service name.
    pub name: &'a str,
    /// Optional UTF-8 text payload.
    pub payload: Option<&'a str>,
    /// Optional hex-encoded binary payload.
    pub payload_hex: Option<&'a str>,
}

/// Parses `driver_service::call_json` payload into `scratch` without constructing a `serde_json::Value` DOM.
pub fn parse_driver_service_call_request<'a>(
    body: &'a str,
    scratch: &'a mut String,
) -> Result<DriverServiceCallReq<'a>, String> {
    let mut name = OptStrField::Absent;
    let mut payload = OptStrField::Absent;
    let mut payload_hex = OptStrField::Absent;
    let _ = scan_json_object(
        body,
        scratch,
        "invalid service_call JSON",
        "service_call payload must be a JSON object",
        |k, v, _| match k {
            "name" => name = into_opt_str_field(v),
            "payload" => payload = into_opt_str_field(v),
            "payload_hex" => payload_hex = into_opt_str_field(v),
            _ => {}
        },
    )?;
    let name = req_str_from(name, scratch, "name")?;
    let payload = opt_str_from(payload, scratch, "payload")?;
    let payload_hex = opt_str_from(payload_hex, scratch, "payload_hex")?;
    Ok(DriverServiceCallReq {
        name,
        payload,
        payload_hex,
    })
}

/// Borrowed parsed fields for `driver_service::cancel_call_json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverServiceCancelReq<'a> {
    /// Target driver service name.
    pub name: &'a str,
    /// Request identifier (`id` or `req_id`).
    pub req_id: u64,
}

/// Parses `driver_service::cancel_call_json` payload into `scratch` with zero JSON DOM allocation.
pub fn parse_driver_service_cancel_request<'a>(
    body: &'a str,
    scratch: &'a mut String,
) -> Result<DriverServiceCancelReq<'a>, String> {
    let mut name = OptStrField::Absent;
    let mut id = OptU64Field::Absent;
    let mut req_id = OptU64Field::Absent;
    let _ = scan_json_object(
        body,
        scratch,
        "invalid service_cancel_call JSON",
        "service_cancel_call payload must be a JSON object",
        |k, v, _| match k {
            "name" => name = into_opt_str_field(v),
            "id" => id = into_opt_u64_field(v),
            "req_id" => req_id = into_opt_u64_field(v),
            _ => {}
        },
    )?;
    let name = req_str_from(name, scratch, "name")?;
    let resolved_id = opt_u64_absent_from(id, "id")?
        .or(opt_u64_absent_from(req_id, "req_id")?)
        .ok_or_else(|| String::from("'id' or 'req_id' required"))?;
    Ok(DriverServiceCancelReq {
        name,
        req_id: resolved_id,
    })
}

/// Parses single-`name` JSON requests (`service_stop`, `rollback`, `uninstall`) without a JSON DOM.
pub fn parse_named_driver_request<'a>(
    body: &'a str,
    scratch: &'a mut String,
    invalid_err: &'static str,
    non_object_err: &'static str,
) -> Result<&'a str, String> {
    let mut name = OptStrField::Absent;
    let _ = scan_json_object(body, scratch, invalid_err, non_object_err, |k, v, _| {
        if k == "name" {
            name = into_opt_str_field(v);
        }
    })?;
    req_str_from(name, scratch, "name")
}

/// Borrowed parsed fields for `driver_host::install_json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverInstallReq<'a> {
    /// Installed driver name.
    pub name: &'a str,
    /// Optional expected manifest revision.
    pub expected_rev: Option<u32>,
    /// Optional expected ELF SHA-256 hex digest.
    pub expected_elf_sha256: Option<&'a str>,
    /// Optional expected source tree SHA-256 hex digest.
    pub expected_source_sha256: Option<&'a str>,
}

/// Parses `driver_host::install_json` payload without constructing a `serde_json::Value` DOM.
pub fn parse_driver_install_request<'a>(
    body: &'a str,
    scratch: &'a mut String,
) -> Result<DriverInstallReq<'a>, String> {
    let mut name = OptStrField::Absent;
    let mut rev = OptU64Field::Absent;
    let mut elf_sha = OptStrField::Absent;
    let mut src_sha = OptStrField::Absent;
    let _ = scan_json_object(
        body,
        scratch,
        "invalid install JSON",
        "install payload must be a JSON object",
        |k, v, _| match k {
            "name" => name = into_opt_str_field(v),
            "revision" => rev = into_opt_u64_field(v),
            "elf_sha256" => elf_sha = into_opt_str_field(v),
            "source_sha256" => src_sha = into_opt_str_field(v),
            _ => {}
        },
    )?;
    let name = req_str_from(name, scratch, "name")?;
    let expected_rev = opt_u32_nullable_from(rev, "revision")?;
    let expected_elf_sha256 = opt_str_from(elf_sha, scratch, "elf_sha256")?;
    let expected_source_sha256 = opt_str_from(src_sha, scratch, "source_sha256")?;
    Ok(DriverInstallReq {
        name,
        expected_rev,
        expected_elf_sha256,
        expected_source_sha256,
    })
}

/// Borrowed parsed fields for `driver_host::fault_json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverFaultReq<'a> {
    /// Target simulated device ID (default `1`).
    pub device_id: u32,
    /// Optional explicit `"fault_action"` string.
    pub fault_action: Option<&'a str>,
    /// Optional fallback `"action"` string.
    pub action: Option<&'a str>,
    /// Optional fault `"mode"` string.
    pub mode: Option<&'a str>,
}

/// Parses `driver_host::fault_json` payload without constructing a `serde_json::Value` DOM.
pub fn parse_driver_fault_request<'a>(
    body: &'a str,
    scratch: &'a mut String,
) -> Result<DriverFaultReq<'a>, String> {
    let mut device_id = OptU64Field::Absent;
    let mut fault_action = OptStrField::Absent;
    let mut action = OptStrField::Absent;
    let mut mode = OptStrField::Absent;
    let _ = scan_json_object(
        body,
        scratch,
        "invalid fault JSON",
        "fault payload must be a JSON object",
        |k, v, _| match k {
            "device_id" => device_id = into_opt_u64_field(v),
            "fault_action" => fault_action = into_opt_str_field(v),
            "action" => action = into_opt_str_field(v),
            "mode" => mode = into_opt_str_field(v),
            _ => {}
        },
    )?;
    let device_id = match opt_u64_absent_from(device_id, "device_id")? {
        None => 1,
        Some(n) => u32::try_from(n).map_err(|_| err_u32_range("device_id", n))?,
    };
    let fault_action = opt_str_from(fault_action, scratch, "fault_action")?;
    let action = opt_str_from(action, scratch, "action")?;
    let mode = opt_str_from(mode, scratch, "mode")?;
    Ok(DriverFaultReq {
        device_id,
        fault_action,
        action,
        mode,
    })
}

#[inline]
fn u64_decimal_str(v: u64, buf: &mut [u8; 20]) -> &str {
    let mut n = v;
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    core::str::from_utf8(&buf[pos..]).unwrap_or("")
}

/// Parses and validates `POST /vr/stream` JSON patch directly into [`StreamPreferences`] with
/// zero `serde_json::Value` DOM or per-field numeric string heap allocations.
pub fn apply_vr_stream_config_json(
    payload: &str,
    scratch: &mut String,
    prefs: &mut crate::vr_presentation::StreamPreferences,
) -> Result<(), String> {
    let mut scale_pct = OptU64Field::Absent;
    let mut scale_str = OptStrField::Absent;
    let mut scale_invalid = false;

    let mut fps = OptU64Field::Absent;
    let mut fps_str = OptStrField::Absent;
    let mut fps_invalid = false;

    let mut mbps_is_null = false;
    let mut mbps_num = OptU64Field::Absent;
    let mut mbps_str = OptStrField::Absent;
    let mut mbps_invalid = false;

    let mut codec_str = OptStrField::Absent;
    let mut predict_val = OptBoolOrStrField::Absent;
    let mut unknown_key = false;

    let empty = scan_json_object(
        payload,
        scratch,
        "Expected JSON object body.",
        "Expected JSON object body.",
        |k, v, _| match k {
            "scale_pct" => {
                scale_pct = OptU64Field::Absent;
                scale_str = OptStrField::Absent;
                scale_invalid = false;
                match v {
                    JsonFieldValue::Number(Some(n)) => scale_pct = OptU64Field::U64(n),
                    JsonFieldValue::Str(s) => scale_str = OptStrField::Str(s),
                    _ => scale_invalid = true,
                }
            }
            "fps" => {
                fps = OptU64Field::Absent;
                fps_str = OptStrField::Absent;
                fps_invalid = false;
                match v {
                    JsonFieldValue::Number(Some(n)) => fps = OptU64Field::U64(n),
                    JsonFieldValue::Str(s) => fps_str = OptStrField::Str(s),
                    _ => fps_invalid = true,
                }
            }
            "bitrate_mbps" => {
                mbps_is_null = false;
                mbps_num = OptU64Field::Absent;
                mbps_str = OptStrField::Absent;
                mbps_invalid = false;
                match v {
                    JsonFieldValue::Null => mbps_is_null = true,
                    JsonFieldValue::Number(Some(n)) => mbps_num = OptU64Field::U64(n),
                    JsonFieldValue::Str(s) => mbps_str = OptStrField::Str(s),
                    _ => mbps_invalid = true,
                }
            }
            "codec" => {
                codec_str = match v {
                    JsonFieldValue::Str(s) => OptStrField::Str(s),
                    _ => OptStrField::WrongType,
                };
            }
            "predict_poses" => {
                predict_val = match v {
                    JsonFieldValue::Bool(b) => OptBoolOrStrField::Bool(b),
                    JsonFieldValue::Str(s) => OptBoolOrStrField::Str(s),
                    JsonFieldValue::Null => OptBoolOrStrField::Null,
                    _ => OptBoolOrStrField::WrongType,
                };
            }
            _ => {
                unknown_key = true;
            }
        },
    )?;
    if empty {
        return Err(String::from(
            "Expected at least one stream setting (scale_pct, fps, bitrate_mbps, codec, predict_poses).",
        ));
    }
    if unknown_key {
        const PREFIX: &str = "Unknown stream setting: ";
        let mut msg = String::with_capacity(PREFIX.len() + 32);
        msg.push_str(PREFIX);
        let mut found_unknown = false;
        let _ = scan_json_object(
            payload,
            scratch,
            "Expected JSON object body.",
            "Expected JSON object body.",
            |k, _, _| {
                if !matches!(
                    k,
                    "scale_pct" | "fps" | "bitrate_mbps" | "codec" | "predict_poses"
                ) && (!found_unknown || k < &msg[PREFIX.len()..])
                {
                    msg.truncate(PREFIX.len());
                    msg.push_str(k);
                    found_unknown = true;
                }
            },
        );
        return Err(msg);
    }

    let mut num_buf = [0u8; 20];
    if scale_invalid {
        return Err(String::from("invalid scale_pct"));
    }
    match (scale_pct, scale_str) {
        (OptU64Field::U64(n), _) => {
            let _ = prefs
                .apply_setting("stream.scale", u64_decimal_str(n, &mut num_buf))
                .map_err(String::from)?;
        }
        (_, OptStrField::Str(s)) => {
            let _ = prefs
                .apply_setting("stream.scale", s.resolve(scratch))
                .map_err(String::from)?;
        }
        _ => {}
    }

    if fps_invalid {
        return Err(String::from("invalid fps"));
    }
    match (fps, fps_str) {
        (OptU64Field::U64(n), _) => {
            let _ = prefs
                .apply_setting("stream.fps", u64_decimal_str(n, &mut num_buf))
                .map_err(String::from)?;
        }
        (_, OptStrField::Str(s)) => {
            let _ = prefs
                .apply_setting("stream.fps", s.resolve(scratch))
                .map_err(String::from)?;
        }
        _ => {}
    }

    if mbps_invalid {
        return Err(String::from("invalid bitrate_mbps"));
    }
    if mbps_is_null {
        let _ = prefs
            .apply_setting("stream.mbps", "auto")
            .map_err(String::from)?;
    } else if let OptU64Field::U64(n) = mbps_num {
        let _ = prefs
            .apply_setting("stream.mbps", u64_decimal_str(n, &mut num_buf))
            .map_err(String::from)?;
    } else if let OptStrField::Str(s) = mbps_str {
        let _ = prefs
            .apply_setting("stream.mbps", s.resolve(scratch))
            .map_err(String::from)?;
    }

    match codec_str {
        OptStrField::Absent => {}
        OptStrField::Str(s) => {
            let _ = prefs
                .apply_setting("stream.codec", s.resolve(scratch))
                .map_err(String::from)?;
        }
        OptStrField::Null | OptStrField::WrongType => return Err(String::from("invalid codec")),
    }

    match predict_val {
        OptBoolOrStrField::Absent => {}
        OptBoolOrStrField::Bool(b) => {
            let _ = prefs
                .apply_setting("stream.predict", if b { "on" } else { "off" })
                .map_err(String::from)?;
        }
        OptBoolOrStrField::Str(s) => {
            let _ = prefs
                .apply_setting("stream.predict", s.resolve(scratch))
                .map_err(String::from)?;
        }
        OptBoolOrStrField::Null | OptBoolOrStrField::WrongType => {
            return Err(String::from("invalid predict_poses"));
        }
    }
    Ok(())
}

// ============================================================================
// 2. Streaming CranVR RecommendState JSON & Host Status/Notice Formatters
// ============================================================================

/// Borrowed view of one CranVR recommendation preset matching `cranvr-host-core::recommend::Preset`.
#[derive(Clone, Copy, Debug)]
pub struct VrRecommendPresetView<'a> {
    /// Human-readable preset title.
    pub title: &'a str,
    /// Human-readable preset summary.
    pub summary: &'a str,
    /// Target refresh rate in Hz.
    pub fps: u32,
    /// Negotiated stream codec label (`stream_codec.name()`).
    pub stream_codec: &'a str,
    /// Fixed foveation preset label (`foveation_level.name()`).
    pub foveation_level: &'a str,
    /// Target stream bitrate in Mbps.
    pub mbps: u32,
    /// Whether 10-bit HEVC encoding is enabled.
    pub ten_bit: bool,
    /// Per-game render resolution scale multiplier.
    pub game_scale: f32,
    /// Recommended MSAA cap.
    pub game_msaa_limit: u32,
}

/// Borrowed view of `cranvr-host-core::recommend::RecommendState`.
#[derive(Clone, Copy, Debug)]
pub enum VrRecommendStateView<'a> {
    /// Benchmark not yet started.
    Idle,
    /// Benchmark currently running.
    Running,
    /// Benchmark failed with message.
    Failed(&'a str),
    /// Benchmark completed with both presets and summary measurements.
    Ready {
        /// Human-readable measurement summary.
        measurements: &'a str,
        /// Low-latency preset ("Reaction").
        reaction: VrRecommendPresetView<'a>,
        /// High-resolution preset ("Clarity").
        clarity: VrRecommendPresetView<'a>,
    },
}

fn write_vr_preset_json_into(out: &mut String, p: &VrRecommendPresetView<'_>) {
    out.push_str("{\"foveation_level\":");
    write_json_str(out, p.foveation_level);
    out.push_str(",\"fps\":");
    push_u64_dec(out, u64::from(p.fps));
    out.push_str(",\"game_msaa_limit\":");
    push_u64_dec(out, u64::from(p.game_msaa_limit));
    out.push_str(",\"game_scale\":");
    write_json_f32(out, p.game_scale);
    out.push_str(",\"mbps\":");
    push_u64_dec(out, u64::from(p.mbps));
    out.push_str(",\"stream_codec\":");
    write_json_str(out, p.stream_codec);
    out.push_str(",\"summary\":");
    write_json_str(out, p.summary);
    out.push_str(",\"ten_bit\":");
    out.push_str(if p.ten_bit { "true" } else { "false" });
    out.push_str(",\"title\":");
    write_json_str(out, p.title);
    out.push('}');
}

/// Streams canonical `RecommendState` JSON (alphabetical `serde_json::json!` key order) directly
/// into `out` without allocating a `serde_json::Value` DOM.
pub fn write_vr_recommend_state_json_into(out: &mut String, state: &VrRecommendStateView<'_>) {
    match state {
        VrRecommendStateView::Idle => out.push_str("{\"state\":\"idle\"}"),
        VrRecommendStateView::Running => out.push_str("{\"state\":\"running\"}"),
        VrRecommendStateView::Failed(err) => {
            out.push_str("{\"error\":");
            write_json_str(out, err);
            out.push_str(",\"state\":\"failed\"}");
        }
        VrRecommendStateView::Ready {
            measurements,
            reaction,
            clarity,
        } => {
            out.push_str("{\"clarity\":");
            write_vr_preset_json_into(out, clarity);
            out.push_str(",\"measurements\":");
            write_json_str(out, measurements);
            out.push_str(",\"reaction\":");
            write_vr_preset_json_into(out, reaction);
            out.push_str(",\"state\":\"ready\"}");
        }
    }
}

/// Appends the `vr_host::ensure_init` readiness log banner directly into `out`.
pub fn write_vr_ready_log_into(
    out: &mut String,
    proto_version: u32,
    fingerprint_bytes: &[u8; 8],
    paired_count: usize,
) {
    out.reserve(64);
    out.push_str("CranVR bare-metal host ready (proto v");
    push_u64_dec(out, u64::from(proto_version));
    out.push_str(", fp=");
    write_hex_lower_into(out, fingerprint_bytes);
    out.push_str(", paired=");
    push_usize_dec(out, paired_count);
    out.push(')');
}

/// Appends `"CranVR Virtual Desktop (<client>)"` directly into `out`.
pub fn write_vr_virtual_display_label_into(out: &mut String, client_name: Option<&str>) {
    let client = client_name.unwrap_or("Quest");
    out.reserve(26 + client.len());
    out.push_str("CranVR Virtual Desktop (");
    out.push_str(client);
    out.push(')');
}

/// Appends the stream update confirmation notice for `apply_stream_prefs` directly into `out`.
pub fn write_vr_stream_notice_into(
    out: &mut String,
    deferred_for_running_game: bool,
    eye_w: u32,
    eye_h: u32,
    refresh_hz: u32,
    bitrate_mbps: u64,
    codec_upper: &str,
) {
    out.reserve(96);
    if deferred_for_running_game {
        out.push_str("Stream updated (");
        push_u64_dec(out, u64::from(refresh_hz));
        out.push_str(" Hz, ");
        push_u64_dec(out, bitrate_mbps);
        out.push_str(" Mbps ");
        out.push_str(codec_upper);
        out.push_str("; ");
        push_u64_dec(out, u64::from(eye_w));
        out.push('x');
        push_u64_dec(out, u64::from(eye_h));
        out.push_str(" per eye applies on next VR app launch).");
    } else {
        out.push_str("Stream updated: ");
        push_u64_dec(out, u64::from(eye_w));
        out.push('x');
        push_u64_dec(out, u64::from(eye_h));
        out.push_str(" per eye @ ");
        push_u64_dec(out, u64::from(refresh_hz));
        out.push_str(" Hz, ");
        push_u64_dec(out, bitrate_mbps);
        out.push_str(" Mbps ");
        out.push_str(codec_upper);
        out.push('.');
    }
}

// ============================================================================
// 3. Single-Pass Probe ELF64 Builder & Native/Linux Build Metrics (`build_service`)
// ============================================================================

/// Appends a single-pass relocatable x86-64 `ET_REL` ELF object into `out`,
/// performing zero intermediate section heap allocations (`shstrtab`, `strtab`, `symtab`, `rela`).
pub fn build_probe_elf64_rel_into(
    text: &[u8],
    rodata: &[u8],
    sym_defs: &[(&str, u8, u16, u64, u64)],
    relas: &[(u64, u32, u32, i64)],
    out: &mut Vec<u8>,
) {
    const SHSTRTAB: &[u8] = b"\0.shstrtab\0.strtab\0.text\0.rodata\0.symtab\0.rela.text\0";
    const N_SHSTR: u32 = 1;
    const N_STR: u32 = 11;
    const N_TEXT: u32 = 19;
    const N_RODATA: u32 = 25;
    const N_SYM: u32 = 33;
    const N_RELA: u32 = 41;

    let mut strtab_len = 1usize;
    for &(name, _, _, _, _) in sym_defs {
        strtab_len += name.len() + 1;
    }
    let symtab_len = 24 + sym_defs.len() * 24;
    let rela_len = relas.len() * 24;

    let align_up = |v: usize, align: usize| -> usize {
        let rem = v % align;
        if rem == 0 { v } else { v + (align - rem) }
    };

    let off_shstr = 64usize;
    let off_str = off_shstr + SHSTRTAB.len();
    let off_text = align_up(off_str + strtab_len, 16);
    let off_rodata = align_up(off_text + text.len(), 8);
    let off_sym = align_up(off_rodata + rodata.len(), 8);
    let off_rela = align_up(off_sym + symtab_len, 8);
    let shoff = align_up(off_rela + rela_len, 8);
    let total_len = shoff + 7 * 64;

    out.clear();
    out.reserve(total_len);
    out.resize(64, 0);

    // .shstrtab [1]
    out.extend_from_slice(SHSTRTAB);

    // .strtab [2]
    out.push(0);
    for &(name, _, _, _, _) in sym_defs {
        out.extend_from_slice(name.as_bytes());
        out.push(0);
    }

    // .text [3]
    out.resize(off_text, 0);
    out.extend_from_slice(text);

    // .rodata [4]
    out.resize(off_rodata, 0);
    out.extend_from_slice(rodata);

    // .symtab [5]
    out.resize(off_sym, 0);
    out.resize(off_sym + 24, 0); // STN_UNDEF
    let mut name_off = 1u32;
    for &(name, info, shndx, value, size) in sym_defs {
        let mut ent = [0u8; 24];
        ent[0..4].copy_from_slice(&name_off.to_le_bytes());
        ent[4] = info;
        ent[6..8].copy_from_slice(&shndx.to_le_bytes());
        ent[8..16].copy_from_slice(&value.to_le_bytes());
        ent[16..24].copy_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&ent);
        name_off += (name.len() + 1) as u32;
    }

    // .rela.text [6]
    out.resize(off_rela, 0);
    for &(r_offset, sym_idx, r_type, r_addend) in relas {
        let r_info = ((sym_idx as u64) << 32) | (r_type as u64);
        out.extend_from_slice(&r_offset.to_le_bytes());
        out.extend_from_slice(&r_info.to_le_bytes());
        out.extend_from_slice(&r_addend.to_le_bytes());
    }

    // Section Headers
    out.resize(shoff, 0);
    let push_shdr = |buf: &mut Vec<u8>,
                     sh_name: u32,
                     sh_type: u32,
                     sh_flags: u64,
                     sh_offset: u64,
                     sh_size: u64,
                     sh_link: u32,
                     sh_info: u32,
                     sh_addralign: u64,
                     sh_entsize: u64| {
        let mut sh = [0u8; 64];
        sh[0..4].copy_from_slice(&sh_name.to_le_bytes());
        sh[4..8].copy_from_slice(&sh_type.to_le_bytes());
        sh[8..16].copy_from_slice(&sh_flags.to_le_bytes());
        sh[24..32].copy_from_slice(&sh_offset.to_le_bytes());
        sh[32..40].copy_from_slice(&sh_size.to_le_bytes());
        sh[40..44].copy_from_slice(&sh_link.to_le_bytes());
        sh[44..48].copy_from_slice(&sh_info.to_le_bytes());
        sh[48..56].copy_from_slice(&sh_addralign.to_le_bytes());
        sh[56..64].copy_from_slice(&sh_entsize.to_le_bytes());
        buf.extend_from_slice(&sh);
    };
    push_shdr(out, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    push_shdr(
        out,
        N_SHSTR,
        3,
        0,
        off_shstr as u64,
        SHSTRTAB.len() as u64,
        0,
        0,
        1,
        0,
    );
    push_shdr(
        out,
        N_STR,
        3,
        0,
        off_str as u64,
        strtab_len as u64,
        0,
        0,
        1,
        0,
    );
    push_shdr(
        out,
        N_TEXT,
        1,
        0x6,
        off_text as u64,
        text.len() as u64,
        0,
        0,
        16,
        0,
    );
    push_shdr(
        out,
        N_RODATA,
        1,
        0x2,
        off_rodata as u64,
        rodata.len() as u64,
        0,
        0,
        8,
        0,
    );
    push_shdr(
        out,
        N_SYM,
        2,
        0,
        off_sym as u64,
        symtab_len as u64,
        2,
        1,
        8,
        24,
    );
    push_shdr(
        out,
        N_RELA,
        4,
        0,
        off_rela as u64,
        rela_len as u64,
        5,
        3,
        8,
        24,
    );

    out[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    out[4] = 2;
    out[5] = 1;
    out[6] = 1;
    out[16..18].copy_from_slice(&1u16.to_le_bytes());
    out[18..20].copy_from_slice(&62u16.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[58..60].copy_from_slice(&64u16.to_le_bytes());
    out[60..62].copy_from_slice(&7u16.to_le_bytes());
    out[62..64].copy_from_slice(&1u16.to_le_bytes());
}

/// Formats Linux guest VM execution metrics directly into `out` without `format!` allocations.
pub fn write_linux_vm_metrics_into(
    exit_code: u64,
    total_exits: u64,
    blk_reads: u64,
    arena_bytes_after: usize,
    out: &mut String,
) {
    out.reserve(96);
    out.push_str("vm_exit=");
    push_hex_u64_prefixed(out, exit_code);
    out.push_str(" exits=");
    push_u64_dec(out, total_exits);
    out.push_str(" blk_reads=");
    push_u64_dec(out, blk_reads);
    out.push_str(" arena_bytes_after=");
    push_usize_dec(out, arena_bytes_after);
}

/// Formats native compiler/linker execution metrics directly into `out`.
#[expect(
    clippy::too_many_arguments,
    reason = "flat metrics view without wrapper"
)]
pub fn write_native_build_metrics_into(
    layout: &str,
    rustc_slices: u64,
    rustc_peak_bytes: usize,
    ld_slices: u64,
    ld_peak_bytes: usize,
    worker_allocated_after: usize,
    arena_bytes_after: usize,
    provenance: &str,
    out: &mut String,
) {
    out.reserve(128 + layout.len() + provenance.len());
    out.push_str("backend=native layout=");
    out.push_str(layout);
    out.push_str(" rustc_slices=");
    push_u64_dec(out, rustc_slices);
    out.push_str(" rustc_peak_mib=");
    push_usize_dec(out, rustc_peak_bytes >> 20);
    out.push_str(" ld_slices=");
    push_u64_dec(out, ld_slices);
    out.push_str(" ld_peak_mib=");
    push_usize_dec(out, ld_peak_bytes >> 20);
    out.push_str(" worker_allocated_after=");
    push_usize_dec(out, worker_allocated_after);
    out.push_str(" arena_bytes_after=");
    push_usize_dec(out, arena_bytes_after);
    out.push_str(provenance);
}

/// Streams lossy UTF-8 stdout/stderr compiler chunks into `dst` capped at `max_bytes`,
/// performing zero intermediate `Cow<str>`/`String` heap allocations even on non-UTF-8 output.
pub fn append_capped_compiler_log_into(dst: &mut String, raw: &[u8], max_bytes: usize) {
    if raw.is_empty() {
        return;
    }
    let remaining = max_bytes.saturating_sub(dst.len());
    if remaining <= 1 {
        return;
    }
    // Check quickly for trailing ASCII whitespace without scanning the whole buffer cleanly.
    let mut trimmed_end = raw.len();
    while trimmed_end > 0 && raw[trimmed_end - 1].is_ascii_whitespace() {
        trimmed_end -= 1;
    }
    let trimmed = &raw[..trimmed_end];
    if trimmed.is_empty() {
        return;
    }
    let max_end = max_bytes - 1;
    let start_len = dst.len();
    for chunk in trimmed.utf8_chunks() {
        let avail = max_end.saturating_sub(dst.len());
        if avail == 0 {
            break;
        }
        let valid = chunk.valid();
        if !valid.is_empty() {
            let take = valid.floor_char_boundary(avail);
            if take == 0 && valid.len() > avail {
                break;
            }
            dst.push_str(&valid[..take]);
            if take < valid.len() {
                break;
            }
        }
        if !chunk.invalid().is_empty() {
            let rep = '\u{FFFD}';
            let cur_avail = max_end.saturating_sub(dst.len());
            if cur_avail < rep.len_utf8() {
                break;
            }
            dst.push(rep);
        }
    }
    // Trim any Unicode whitespace exposed right before the newline, matching `.trim_end()`.
    let added = &dst[start_len..];
    let trim_len = added.trim_end().len();
    if trim_len == 0 {
        dst.truncate(start_len);
    } else {
        dst.truncate(start_len + trim_len);
        dst.push('\n');
    }
}

// ============================================================================
// 4. Ring-3 Driver Service & Host Receipt Formatters
// ============================================================================

/// Appends a bounded service stop receipt detail directly onto `out` without clearing.
pub fn append_driver_service_stop_detail_into(
    out: &mut String,
    was_running: bool,
    cancelled_queued: bool,
    total_revoked: u64,
    active_grants_after: usize,
    leaked_bytes: usize,
    final_state: &str,
) {
    out.reserve(112 + final_state.len());
    out.push_str("stopped (was_running=");
    out.push_str(if was_running { "true" } else { "false" });
    out.push_str(" cancelled_queued=");
    out.push_str(if cancelled_queued { "true" } else { "false" });
    out.push_str(" revoked=");
    push_u64_dec(out, total_revoked);
    out.push_str(" active_grants=");
    push_usize_dec(out, active_grants_after);
    out.push_str(" leaked=");
    push_usize_dec(out, leaked_bytes);
    out.push_str(" state=");
    out.push_str(final_state);
    out.push(')');
}

/// Builds a bounded service stop receipt detail string in a single exact allocation.
pub fn format_driver_service_stop_detail(
    was_running: bool,
    cancelled_queued: bool,
    total_revoked: u64,
    active_grants_after: usize,
    leaked_bytes: usize,
    final_state: &str,
) -> String {
    let mut out = String::with_capacity(112 + final_state.len());
    append_driver_service_stop_detail_into(
        &mut out,
        was_running,
        cancelled_queued,
        total_revoked,
        active_grants_after,
        leaked_bytes,
        final_state,
    );
    out
}

/// Appends a bounded service termination/fault receipt detail directly onto `out` without clearing.
pub fn append_driver_service_fault_detail_into(
    out: &mut String,
    reason: &str,
    total_revoked: u64,
    active_grants_after: usize,
    leaked_bytes: usize,
    state: &str,
) {
    out.reserve(80 + reason.len() + state.len());
    out.push_str(reason);
    out.push_str("; revoked=");
    push_u64_dec(out, total_revoked);
    out.push_str(" active_grants=");
    push_usize_dec(out, active_grants_after);
    out.push_str(" leaked=");
    push_usize_dec(out, leaked_bytes);
    out.push_str(" state=");
    out.push_str(state);
}

/// Builds a bounded service termination/fault receipt detail string in a single exact allocation.
pub fn format_driver_service_fault_detail(
    reason: &str,
    total_revoked: u64,
    active_grants_after: usize,
    leaked_bytes: usize,
    state: &str,
) -> String {
    let mut out = String::with_capacity(80 + reason.len() + state.len());
    append_driver_service_fault_detail_into(
        &mut out,
        reason,
        total_revoked,
        active_grants_after,
        leaked_bytes,
        state,
    );
    out
}

/// Appends a bounded fault-recovery pass summary directly onto `out` without clearing.
pub fn append_fault_recovery_pass_detail_into(
    out: &mut String,
    completed: u32,
    fault_rounds: u32,
    crash_recoveries: u32,
    sim_resets: u64,
    total_revoked: u64,
) {
    out.reserve(96);
    out.push_str("recovered ");
    push_u64_dec(out, u64::from(completed));
    out.push('/');
    push_u64_dec(out, u64::from(fault_rounds));
    out.push_str(" faults (");
    push_u64_dec(out, u64::from(crash_recoveries));
    out.push_str(" Ring-3 #UD crashes), resets=");
    push_u64_dec(out, sim_resets);
    out.push_str(", revoked=");
    push_u64_dec(out, total_revoked);
}

/// Formats a bounded fault-recovery pass summary into a single pre-sized `String`.
pub fn format_fault_recovery_pass_detail(
    completed: u32,
    fault_rounds: u32,
    crash_recoveries: u32,
    sim_resets: u64,
    total_revoked: u64,
) -> String {
    let mut out = String::with_capacity(96);
    append_fault_recovery_pass_detail_into(
        &mut out,
        completed,
        fault_rounds,
        crash_recoveries,
        sim_resets,
        total_revoked,
    );
    out
}

/// Appends a hardware IOMMU quarantine boot receipt detail directly onto `out` without clearing.
pub fn append_driver_iommu_quarantine_detail_into(
    out: &mut String,
    iommu_evt_count: u32,
    total_revoked: u64,
    leaked_bytes: usize,
) {
    out.reserve(88);
    out.push_str("quarantined on hardware IOMMU fault (evts=");
    push_u64_dec(out, u64::from(iommu_evt_count));
    out.push_str(" revoked=");
    push_u64_dec(out, total_revoked);
    out.push_str(" leaked=");
    push_usize_dec(out, leaked_bytes);
    out.push(')');
}

/// Formats a truncated boot receipt detail without intermediate formatting strings.
pub fn format_driver_iommu_quarantine_detail(
    iommu_evt_count: u32,
    total_revoked: u64,
    leaked_bytes: usize,
) -> String {
    let mut out = String::with_capacity(88);
    append_driver_iommu_quarantine_detail_into(
        &mut out,
        iommu_evt_count,
        total_revoked,
        leaked_bytes,
    );
    out
}

/// Appends an instance ID tag (`"<prefix> (instance=<id>)"`) directly onto `out` without clearing.
pub fn append_service_instance_detail_into(out: &mut String, prefix: &str, instance_id: u64) {
    out.reserve(prefix.len() + 34);
    out.push_str(prefix);
    out.push_str(" (instance=");
    push_u64_dec(out, instance_id);
    out.push(')');
}

/// Formats an instance ID tag (`"<prefix> (instance=<id>)"`) into a single pre-sized `String`.
pub fn format_service_instance_detail(prefix: &str, instance_id: u64) -> String {
    let mut out = String::with_capacity(prefix.len() + 34);
    append_service_instance_detail_into(&mut out, prefix, instance_id);
    out
}

/// Appends a sanitized, UTF-8-safely truncated kernel log line onto `out` without clearing
/// or allocating intermediate truncated `String` buffers.
pub fn append_sanitized_log_line_into(out: &mut String, raw: &str, max_bytes: usize) {
    let trimmed = &raw[..raw.floor_char_boundary(max_bytes)];
    out.reserve(trimmed.len());
    let bytes = trimmed.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if (0x20..=0x7E).contains(&b) {
            i += 1;
            continue;
        }
        if start < i {
            out.push_str(&trimmed[start..i]);
        }
        out.push(' ');
        if b < 0x80 {
            i += 1;
        } else {
            i += trimmed[i..].chars().next().map_or(1, char::len_utf8);
        }
        start = i;
    }
    if start < bytes.len() {
        out.push_str(&trimmed[start..]);
    }
}

/// Sanitizes error strings for kernel logging and truncates to `max_bytes` UTF-8 safely in a
/// single exact allocation.
pub fn format_sanitized_log_line(raw: &str, max_bytes: usize) -> String {
    let trimmed = &raw[..raw.floor_char_boundary(max_bytes)];
    let mut out = String::with_capacity(trimmed.len());
    append_sanitized_log_line_into(&mut out, trimmed, trimmed.len());
    out
}

/// Formats a window title into `dst` (matching `cranvr_host_core::format_title`), reusing
/// existing `dst` capacity across 5 Hz lifted-window tracking polls.
pub fn write_vr_window_title_into(
    dst: &mut String,
    window_name: Option<&str>,
    owner_name: Option<&str>,
    window_id: u32,
) {
    const MAX_TITLE_CHARS: usize = 48;
    dst.clear();
    let raw = window_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| owner_name.map(str::trim).filter(|s| !s.is_empty()));
    match raw {
        Some(text) => {
            for ch in text.chars().take(MAX_TITLE_CHARS) {
                dst.push(ch);
            }
        }
        None => {
            dst.push_str("Window ");
            push_u64_dec(dst, u64::from(window_id));
        }
    }
}

/// Appends a signed floor-offset notice (`"Standing floor offset: +40 mm"`) onto `out` without clearing.
pub fn append_vr_floor_offset_notice_into(out: &mut String, mm: i16) {
    out.reserve(36);
    out.push_str("Standing floor offset: ");
    out.push(if mm < 0 { '-' } else { '+' });
    push_u64_dec(out, i64::from(mm).unsigned_abs());
    out.push_str(" mm");
}

/// Formats a signed offset with explicit `+` or `-` prefix (`+40 mm` / `-120 mm`).
pub fn format_vr_floor_offset_notice(mm: i16) -> String {
    let mut out = String::with_capacity(36);
    append_vr_floor_offset_notice_into(&mut out, mm);
    out
}
