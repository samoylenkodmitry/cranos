#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path JSON field extraction, ASCII case-insensitive matching,
//! dev-loop receipt/policy JSON formatting, and CranScript numeric/display helpers.

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use core::fmt::Write as _;

use crate::dev_loop::{AutonomyPolicy, DevReceipt};
use crate::openai_sse::{push_json_escape_loose, push_u64_dec};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

struct StackBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackBuf<N> {
    #[inline]
    const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    #[inline]
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl<const N: usize> core::fmt::Write for StackBuf<N> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let new_len = self.len.checked_add(bytes.len()).ok_or(core::fmt::Error)?;
        if new_len > N {
            return Err(core::fmt::Error);
        }
        self.buf[self.len..new_len].copy_from_slice(bytes);
        self.len = new_len;
        Ok(())
    }
}

#[inline]
fn find_quoted_key_bytes(haystack: &[u8], key: &[u8], start: usize) -> Option<usize> {
    let pat_len = key.len().checked_add(2)?;
    if start > haystack.len() || haystack.len() - start < pat_len {
        return None;
    }
    let last_start = haystack.len() - pat_len;
    let mut i = start;
    while i <= last_start {
        if haystack[i] == b'"'
            && haystack[i + 1 + key.len()] == b'"'
            && &haystack[i + 1..i + 1 + key.len()] == key
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn find_json_value_start(json: &str, key: &str) -> Option<usize> {
    let bytes = json.as_bytes();
    let key_bytes = key.as_bytes();
    let pat_len = key_bytes.len().checked_add(2)?;
    let mut search_from = 0usize;
    while let Some(pos) = find_quoted_key_bytes(bytes, key_bytes, search_from) {
        let mut i = pos + pat_len;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b':' {
            search_from = i;
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        return Some(i);
    }
    None
}

fn decode_escaped_json_string(
    json: &str,
    start: usize,
    first_backslash: usize,
    out: &mut String,
) -> Option<()> {
    let bytes = json.as_bytes();
    out.push_str(&json[start..first_backslash]);
    let mut i = first_backslash;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            match b {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'u' => {
                    let hex = |s| u16::from_str_radix(json.get(s..s + 4)?, 16).ok();
                    let high = hex(i + 1)?;
                    i += 4;
                    let scalar = if (0xD800..=0xDBFF).contains(&high) {
                        if json.get(i + 1..i + 3)? != "\\u" {
                            return None;
                        }
                        let low = hex(i + 3)?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return None;
                        }
                        i += 6;
                        0x10000 + ((u32::from(high) - 0xD800) << 10) + (u32::from(low) - 0xDC00)
                    } else {
                        u32::from(high)
                    };
                    out.push(char::from_u32(scalar)?);
                }
                _ => out.push(b as char),
            }
            escaped = false;
            i += 1;
            continue;
        }
        if b == b'\\' {
            escaped = true;
            i += 1;
            continue;
        }
        if b == b'"' {
            return Some(());
        }
        let span_start = i;
        while i < bytes.len() && bytes[i] != b'\\' && bytes[i] != b'"' {
            i += 1;
        }
        out.push_str(&json[span_start..i]);
    }
    Some(())
}

/// Extracts a string, JSON array literal, or primitive value for `"key"` from a JSON object.
///
/// Borrows directly from `json` with zero heap allocations whenever the value is an unescaped
/// quoted string, array literal, or primitive token.
pub fn extract_json_str_cow<'a>(json: &'a str, key: &str) -> Option<Cow<'a, str>> {
    let bytes = json.as_bytes();
    let mut i = find_json_value_start(json, key)?;
    if bytes[i] == b'"' {
        i += 1;
        let start = i;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'"' {
                return Some(Cow::Borrowed(&json[start..i]));
            }
            if b == b'\\' {
                let mut out = String::with_capacity(bytes.len().saturating_sub(start).min(256));
                decode_escaped_json_string(json, start, i, &mut out)?;
                return Some(Cow::Owned(out));
            }
            i += 1;
        }
        Some(Cow::Borrowed(&json[start..]))
    } else if bytes[i] == b'[' {
        let start = i;
        let mut depth = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'[' => depth += 1,
                b']' => {
                    depth = depth.saturating_sub(1);
                    i += 1;
                    if depth == 0 {
                        break;
                    }
                    continue;
                }
                _ => {}
            }
            i += 1;
        }
        if i > start {
            Some(Cow::Borrowed(&json[start..i]))
        } else {
            None
        }
    } else {
        let start = i;
        while i < bytes.len()
            && !matches!(bytes[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
        {
            i += 1;
        }
        if i > start {
            Some(Cow::Borrowed(&json[start..i]))
        } else {
            None
        }
    }
}

/// Extracts `"key"` from `json` directly into a reusable caller buffer `out`.
///
/// Returns `true` if the field was found and decoded, leaving `out` untouched on `false`.
pub fn extract_json_str_into(out: &mut String, json: &str, key: &str) -> bool {
    let bytes = json.as_bytes();
    let Some(mut i) = find_json_value_start(json, key) else {
        return false;
    };
    if bytes[i] == b'"' {
        i += 1;
        let start = i;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'"' {
                out.clear();
                out.push_str(&json[start..i]);
                return true;
            }
            if b == b'\\' {
                let prev_len = out.len();
                out.clear();
                if decode_escaped_json_string(json, start, i, out).is_some() {
                    return true;
                }
                out.truncate(prev_len);
                return false;
            }
            i += 1;
        }
        out.clear();
        out.push_str(&json[start..]);
        true
    } else if let Some(val) = extract_json_str_cow(json, key) {
        out.clear();
        out.push_str(&val);
        true
    } else {
        false
    }
}

/// Extracts an unsigned 64-bit integer (`decimal`, `0x` hex, or `0b` binary) for `"key"` with
/// zero heap allocations.
pub fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
    let raw = extract_json_str_cow(json, key)?;
    let t = raw.trim();
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(h, 16).ok()
    } else if let Some(b) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        u64::from_str_radix(b, 2).ok()
    } else {
        t.parse::<u64>().ok()
    }
}

/// Extracts a `usize` field for `"key"` with zero heap allocations.
#[inline]
pub fn extract_json_usize(json: &str, key: &str) -> Option<usize> {
    extract_json_u64(json, key).map(|v| v as usize)
}

/// Extracts a boolean field (`true`/`1` or `false`/`0`) for `"key"` with zero heap allocations.
pub fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let s = extract_json_str_cow(json, key)?;
    if s.eq_ignore_ascii_case("true") || s.as_ref() == "1" {
        Some(true)
    } else if s.eq_ignore_ascii_case("false") || s.as_ref() == "0" {
        Some(false)
    } else {
        None
    }
}

/// Parses an optional `0x`/`0X`-prefixed or raw 16-bit hexadecimal string with zero allocations.
#[inline]
pub fn parse_hex16_trimmed(raw: &str) -> Option<u16> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u16::from_str_radix(hex, 16).ok()
}

/// Parses a `"vvvv:dddd"` PCI/USB subsystem ID pair with zero heap allocations.
#[inline]
pub fn parse_subsys_hex(raw: &str) -> Option<(u16, u16)> {
    let (v, d) = raw.trim().split_once(':')?;
    Some((parse_hex16_trimmed(v)?, parse_hex16_trimmed(d)?))
}

/// Zero-allocation ASCII case-insensitive substring check, mathematically equivalent to
/// `haystack.to_ascii_lowercase().contains(&needle.to_ascii_lowercase())`.
pub fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    let first = n[0].to_ascii_lowercase();
    let last_start = h.len() - n.len();
    let mut i = 0usize;
    while i <= last_start {
        if h[i].to_ascii_lowercase() == first && h[i + 1..i + n.len()].eq_ignore_ascii_case(&n[1..])
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Appends a 2-digit lowercase hex byte directly into `out`.
#[inline]
pub fn push_hex_u8(out: &mut String, v: u8) {
    let buf = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

/// Appends a 4-digit lowercase hex `u16` directly into `out`.
#[inline]
pub fn push_hex_u16(out: &mut String, v: u16) {
    let buf = [
        HEX_LOWER[((v >> 12) & 0x0F) as usize],
        HEX_LOWER[((v >> 8) & 0x0F) as usize],
        HEX_LOWER[((v >> 4) & 0x0F) as usize],
        HEX_LOWER[(v & 0x0F) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

/// Appends a 64-character lowercase hex SHA-256 digest directly into `out` with zero allocations.
pub fn write_hex32_lower_into(out: &mut String, bytes: &[u8; 32]) {
    let mut buf = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        buf[i * 2] = HEX_LOWER[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX_LOWER[(b & 0x0F) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

/// Appends either `"\"<64-hex>\""` or `"null"` directly into `out` with zero allocations.
#[inline]
pub fn write_opt_hex32_json_into(out: &mut String, bytes: Option<&[u8; 32]>) {
    match bytes {
        Some(dig) => {
            out.push('"');
            write_hex32_lower_into(out, dig);
            out.push('"');
        }
        None => out.push_str("null"),
    }
}

#[inline]
fn push_bool_json(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

/// Appends an `AutonomyPolicy` JSON object directly into `out` with zero allocations.
pub fn write_autonomy_policy_json_into(out: &mut String, p: AutonomyPolicy) {
    out.push_str("{\"allow_llm_build_and_test\":");
    push_bool_json(out, p.allow_llm_build_and_test);
    out.push_str(",\"allow_llm_driver_trial\":");
    push_bool_json(out, p.allow_llm_driver_trial);
    out.push_str(",\"allow_llm_driver_install\":");
    push_bool_json(out, p.allow_llm_driver_install);
    out.push_str(",\"allow_llm_pci_driver_install\":");
    push_bool_json(out, p.allow_llm_pci_driver_install);
    out.push_str(",\"allow_llm_kernel_trial\":");
    push_bool_json(out, p.allow_llm_kernel_trial);
    out.push_str(",\"allow_llm_kernel_promote\":");
    push_bool_json(out, p.allow_llm_kernel_promote);
    out.push_str(",\"allow_llm_rollback\":");
    push_bool_json(out, p.allow_llm_rollback);
    out.push_str(",\"revision\":");
    push_u64_dec(out, p.revision);
    out.push('}');
}

/// Appends one `DevReceipt` JSON object directly into `out` with zero intermediate allocations.
pub fn write_dev_receipt_json_into(out: &mut String, r: &DevReceipt) {
    out.push_str("{\"id\":");
    push_u64_dec(out, r.id);
    out.push_str(",\"timestamp_ns\":");
    push_u64_dec(out, r.timestamp_ns);
    out.push_str(",\"op\":\"");
    out.push_str(r.op.as_str());
    out.push_str("\",\"caller\":\"");
    out.push_str(r.caller.as_str());
    out.push_str("\",\"ok\":");
    push_bool_json(out, r.ok);
    out.push_str(",\"policy_denied\":");
    push_bool_json(out, r.policy_denied);
    out.push_str(",\"subject\":\"");
    push_json_escape_loose(out, &r.subject);
    out.push_str("\",\"input_sha256\":");
    write_opt_hex32_json_into(out, r.input_sha256.as_ref());
    out.push_str(",\"artifact_sha256\":");
    write_opt_hex32_json_into(out, r.artifact_sha256.as_ref());
    out.push_str(",\"parent_receipt_id\":");
    match r.parent_receipt_id {
        Some(v) => push_u64_dec(out, v),
        None => out.push_str("null"),
    }
    out.push_str(",\"detail\":\"");
    push_json_escape_loose(out, &r.detail);
    out.push_str("\",\"prev_hash\":\"");
    write_hex32_lower_into(out, &r.prev_hash);
    out.push_str("\",\"entry_hash\":\"");
    write_hex32_lower_into(out, &r.entry_hash);
    out.push_str("\"}");
}

/// Appends one custom CranScript tool JSON schema directly into `out` with zero intermediate
/// allocations.
pub fn write_custom_tool_schema_into(out: &mut String, name: &str, description: &str) {
    out.push_str("{\"description\":\"");
    push_json_escape_loose(out, description);
    out.push_str("\",\"name\":\"");
    push_json_escape_loose(out, name);
    out.push_str("\",\"parameters\":{\"properties\":{\"arg\":{\"type\":\"string\"}},\"type\":\"object\"},\"type\":\"function\"}");
}

/// Formats `"Uploading weights to graphics card ({done}/{total})..."` in place inside `out`.
pub fn write_gpu_upload_progress_into(out: &mut String, done: usize, total: usize) {
    out.clear();
    out.push_str("Uploading weights to graphics card (");
    push_u64_dec(out, done as u64);
    out.push('/');
    push_u64_dec(out, total as u64);
    out.push_str(")...");
}

/// Parses an unsigned integer literal with optional `'_'` separators using a stack buffer (zero
/// heap allocations for literals up to 96 non-underscore digits).
pub fn parse_underscored_u64_radix(raw: &str, radix: u32) -> Option<u64> {
    if !raw.as_bytes().contains(&b'_') {
        return u64::from_str_radix(raw, radix).ok();
    }
    let mut stack = [0u8; 96];
    let mut len = 0usize;
    for &b in raw.as_bytes() {
        if b == b'_' {
            continue;
        }
        if len >= stack.len() {
            let clean: String = raw.chars().filter(|&ch| ch != '_').collect();
            return u64::from_str_radix(&clean, radix).ok();
        }
        stack[len] = b;
        len += 1;
    }
    let s = core::str::from_utf8(&stack[..len]).ok()?;
    u64::from_str_radix(s, radix).ok()
}

/// Parses a decimal integer literal with optional `'_'` separators matching CranScript's
/// `i64`-then-`u64` fallback semantics with zero heap allocations.
pub fn parse_underscored_i64_or_u64(raw: &str) -> Option<i64> {
    let parse_str = |s: &str| {
        s.parse::<i64>()
            .or_else(|_| s.parse::<u64>().map(|u| u as i64))
            .ok()
    };
    if !raw.as_bytes().contains(&b'_') {
        return parse_str(raw);
    }
    let mut stack = [0u8; 96];
    let mut len = 0usize;
    for &b in raw.as_bytes() {
        if b == b'_' {
            continue;
        }
        if len >= stack.len() {
            let clean: String = raw.chars().filter(|&ch| ch != '_').collect();
            return parse_str(&clean);
        }
        stack[len] = b;
        len += 1;
    }
    let s = core::str::from_utf8(&stack[..len]).ok()?;
    parse_str(s)
}

/// Parses a floating-point literal with optional `'_'` separators with zero heap allocations.
pub fn parse_underscored_f64(raw: &str) -> Option<f64> {
    if !raw.as_bytes().contains(&b'_') {
        return raw.parse::<f64>().ok();
    }
    let mut stack = [0u8; 96];
    let mut len = 0usize;
    for &b in raw.as_bytes() {
        if b == b'_' {
            continue;
        }
        if len >= stack.len() {
            let clean: String = raw.chars().filter(|&ch| ch != '_').collect();
            return clean.parse::<f64>().ok();
        }
        stack[len] = b;
        len += 1;
    }
    let s = core::str::from_utf8(&stack[..len]).ok()?;
    s.parse::<f64>().ok()
}

/// Appends a signed 64-bit decimal integer directly into `out` with zero heap allocations.
#[inline]
pub fn write_i64_dec_into(out: &mut String, v: i64) {
    if v < 0 {
        out.push('-');
        push_u64_dec(out, v.unsigned_abs());
    } else {
        push_u64_dec(out, v as u64);
    }
}

/// Appends a CranScript display float (`format!("{:.6}", v)` trimmed of trailing `'0'` and `'.'`)
/// directly into `out` with zero heap allocations for normal-magnitude numbers.
pub fn write_cranscript_float_into(out: &mut String, v: f64) {
    let mut sb = StackBuf::<64>::new();
    if write!(&mut sb, "{v:.6}").is_ok() {
        let trimmed = sb.as_str().trim_end_matches('0').trim_end_matches('.');
        out.push_str(trimmed);
    } else {
        let fallback = format!("{v:.6}");
        out.push_str(fallback.trim_end_matches('0').trim_end_matches('.'));
    }
}
