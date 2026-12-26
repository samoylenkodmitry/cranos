#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path helpers and JSON/report streamers for `tools.rs`,
//! `dev_loop.rs`, `cranscript.rs`, and `model_loader.rs`.

use alloc::string::String;

use crate::dev_loop::AutonomyPolicy;
use crate::openai_sse::{push_i32_dec, push_json_escape_loose, push_u64_dec};
use crate::tool_json_hotpath::{
    contains_ascii_case_insensitive, push_hex_u8, push_hex_u16, write_autonomy_policy_json_into,
    write_cranscript_float_into, write_hex32_lower_into, write_i64_dec_into,
    write_opt_hex32_json_into,
};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const MAX_JSON_DEPTH: usize = 48;

#[inline]
fn push_bool_json(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_opt_json_str_loose(out: &mut String, val: Option<&str>) {
    match val {
        Some(s) => {
            out.push('"');
            push_json_escape_loose(out, s);
            out.push('"');
        }
        None => out.push_str("null"),
    }
}

#[inline]
fn push_opt_u64_json(out: &mut String, val: Option<u64>) {
    match val {
        Some(v) => push_u64_dec(out, v),
        None => out.push_str("null"),
    }
}

#[inline]
fn push_u64_hex_lower(out: &mut String, mut val: u64, min_digits: usize, prefix_0x: bool) {
    if prefix_0x {
        out.push_str("0x");
    }
    let mut buf = [b'0'; 16];
    let mut i = buf.len();
    if val == 0 {
        i -= 1;
    } else {
        while val > 0 {
            i -= 1;
            buf[i] = HEX_LOWER[(val & 0xF) as usize];
            val >>= 4;
        }
    }
    let min_start = buf.len().saturating_sub(min_digits.min(16));
    let start = i.min(min_start);
    if let Ok(s) = core::str::from_utf8(&buf[start..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_u64_hex_upper_prefixed(out: &mut String, mut val: u64) {
    out.push_str("0x");
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    while val > 0 {
        i -= 1;
        buf[i] = HEX_UPPER[(val & 0xF) as usize];
        val >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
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
fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() {
        match bytes[*pos] {
            b' ' | b'\n' | b'\r' | b'\t' => *pos += 1,
            _ => break,
        }
    }
}

fn decode_strict_json_string(
    input: &str,
    bytes: &[u8],
    pos: &mut usize,
    mut out: Option<&mut String>,
) -> bool {
    if bytes.get(*pos) != Some(&b'"') {
        return false;
    }
    *pos += 1;
    let fast_start = *pos;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            if let Some(dst) = out.as_mut() {
                dst.push_str(&input[fast_start..*pos]);
            }
            *pos += 1;
            return true;
        }
        if b == b'\\' {
            break;
        }
        if b < 0x20 {
            return false;
        }
        *pos += 1;
    }
    if *pos >= bytes.len() {
        return false;
    }
    if let Some(dst) = out.as_mut()
        && *pos > fast_start
    {
        dst.push_str(&input[fast_start..*pos]);
    }
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            *pos += 1;
            return true;
        }
        if b < 0x20 {
            return false;
        }
        if b == b'\\' {
            *pos += 1;
            let Some(&esc) = bytes.get(*pos) else {
                return false;
            };
            *pos += 1;
            let ch = match esc {
                b'"' => '"',
                b'\\' => '\\',
                b'/' => '/',
                b'b' => '\x08',
                b'f' => '\x0C',
                b'n' => '\n',
                b'r' => '\r',
                b't' => '\t',
                b'u' => {
                    let Some(u1) = parse_hex4(bytes, pos) else {
                        return false;
                    };
                    if (0xD800..=0xDBFF).contains(&u1) {
                        if bytes.get(*pos..*pos + 2) != Some(b"\\u") {
                            return false;
                        }
                        *pos += 2;
                        let Some(u2) = parse_hex4(bytes, pos) else {
                            return false;
                        };
                        if !(0xDC00..=0xDFFF).contains(&u2) {
                            return false;
                        }
                        let cp =
                            0x10000 + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
                        let Some(c) = char::from_u32(cp) else {
                            return false;
                        };
                        c
                    } else if (0xDC00..=0xDFFF).contains(&u1) {
                        return false;
                    } else {
                        let Some(c) = char::from_u32(u32::from(u1)) else {
                            return false;
                        };
                        c
                    }
                }
                _ => return false,
            };
            if let Some(dst) = out.as_mut() {
                dst.push(ch);
            }
            continue;
        }
        let span_start = *pos;
        while *pos < bytes.len() && bytes[*pos] != b'"' && bytes[*pos] != b'\\' {
            if bytes[*pos] < 0x20 {
                return false;
            }
            *pos += 1;
        }
        if let Some(dst) = out.as_mut() {
            dst.push_str(&input[span_start..*pos]);
        }
    }
    false
}

fn validate_strict_json_number(bytes: &[u8], pos: &mut usize) -> bool {
    if bytes.get(*pos) == Some(&b'-') {
        *pos += 1;
    }
    match bytes.get(*pos) {
        Some(&b'0') => *pos += 1,
        Some(b'1'..=b'9') => {
            *pos += 1;
            while bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
                *pos += 1;
            }
        }
        _ => return false,
    }
    if bytes.get(*pos) == Some(&b'.') {
        *pos += 1;
        if !bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
            return false;
        }
        while bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
            *pos += 1;
        }
    }
    if matches!(bytes.get(*pos), Some(b'e' | b'E')) {
        *pos += 1;
        if matches!(bytes.get(*pos), Some(b'+' | b'-')) {
            *pos += 1;
        }
        if !bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
            return false;
        }
        while bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
            *pos += 1;
        }
    }
    true
}

fn skip_strict_json_value(input: &str, bytes: &[u8], pos: &mut usize, depth: usize) -> bool {
    if depth > MAX_JSON_DEPTH {
        return false;
    }
    skip_ws(bytes, pos);
    let Some(&b) = bytes.get(*pos) else {
        return false;
    };
    match b {
        b'"' => decode_strict_json_string(input, bytes, pos, None),
        b'{' => {
            *pos += 1;
            skip_ws(bytes, pos);
            if bytes.get(*pos) == Some(&b'}') {
                *pos += 1;
                return true;
            }
            loop {
                skip_ws(bytes, pos);
                if !decode_strict_json_string(input, bytes, pos, None) {
                    return false;
                }
                skip_ws(bytes, pos);
                if bytes.get(*pos) != Some(&b':') {
                    return false;
                }
                *pos += 1;
                if !skip_strict_json_value(input, bytes, pos, depth + 1) {
                    return false;
                }
                skip_ws(bytes, pos);
                match bytes.get(*pos) {
                    Some(&b',') => *pos += 1,
                    Some(&b'}') => {
                        *pos += 1;
                        return true;
                    }
                    _ => return false,
                }
            }
        }
        b'[' => {
            *pos += 1;
            skip_ws(bytes, pos);
            if bytes.get(*pos) == Some(&b']') {
                *pos += 1;
                return true;
            }
            loop {
                if !skip_strict_json_value(input, bytes, pos, depth + 1) {
                    return false;
                }
                skip_ws(bytes, pos);
                match bytes.get(*pos) {
                    Some(&b',') => *pos += 1,
                    Some(&b']') => {
                        *pos += 1;
                        return true;
                    }
                    _ => return false,
                }
            }
        }
        b't' => {
            if bytes.get(*pos..*pos + 4) == Some(b"true") {
                *pos += 4;
                true
            } else {
                false
            }
        }
        b'f' => {
            if bytes.get(*pos..*pos + 5) == Some(b"false") {
                *pos += 5;
                true
            } else {
                false
            }
        }
        b'n' => {
            if bytes.get(*pos..*pos + 4) == Some(b"null") {
                *pos += 4;
                true
            } else {
                false
            }
        }
        b'-' | b'0'..=b'9' => validate_strict_json_number(bytes, pos),
        _ => false,
    }
}

fn match_json_key(
    input: &str,
    bytes: &[u8],
    pos: &mut usize,
    target_key: &str,
    key_scratch: &mut String,
) -> Option<bool> {
    if bytes.get(*pos) != Some(&b'"') {
        return None;
    }
    let start = *pos + 1;
    let mut scan = start;
    let mut has_escape = false;
    while scan < bytes.len() {
        let b = bytes[scan];
        if b == b'"' {
            break;
        }
        if b == b'\\' {
            has_escape = true;
            break;
        }
        if b < 0x20 {
            return None;
        }
        scan += 1;
    }
    if !has_escape {
        if bytes.get(scan) != Some(&b'"') {
            return None;
        }
        *pos = scan + 1;
        return Some(&input[start..scan] == target_key);
    }
    key_scratch.clear();
    if !decode_strict_json_string(input, bytes, pos, Some(key_scratch)) {
        return None;
    }
    Some(key_scratch.as_str() == target_key)
}

/// Validates a strict RFC 8259 JSON object payload and extracts an optional string field `key`
/// directly into `out` with zero intermediate DOM allocations.
///
/// Returns `Ok(true)` when `key` is present as a JSON string (decoded into `out`), `Ok(false)`
/// when `key` is absent, and an error matching `tools::extract_optional_str_field` on malformed
/// JSON, non-object roots, or non-string field values.
pub fn parse_optional_json_str_field_into(
    json: &str,
    key: &str,
    out: &mut String,
    key_scratch: &mut String,
) -> Result<bool, &'static str> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum MatchKind {
        Absent,
        Str,
        NonStr,
    }

    let bytes = json.as_bytes();
    let mut pos = 0usize;
    skip_ws(bytes, &mut pos);
    let Some(&first) = bytes.get(pos) else {
        return Err("invalid JSON payload");
    };
    if first != b'{' {
        if skip_strict_json_value(json, bytes, &mut pos, 0) {
            skip_ws(bytes, &mut pos);
            if pos == bytes.len() {
                return Err("expected JSON object");
            }
        }
        return Err("invalid JSON payload");
    }

    pos += 1;
    skip_ws(bytes, &mut pos);
    let mut found = MatchKind::Absent;
    if bytes.get(pos) == Some(&b'}') {
        pos += 1;
    } else {
        loop {
            skip_ws(bytes, &mut pos);
            let Some(is_match) = match_json_key(json, bytes, &mut pos, key, key_scratch) else {
                return Err("invalid JSON payload");
            };
            skip_ws(bytes, &mut pos);
            if bytes.get(pos) != Some(&b':') {
                return Err("invalid JSON payload");
            }
            pos += 1;
            skip_ws(bytes, &mut pos);
            if is_match {
                if bytes.get(pos) == Some(&b'"') {
                    out.clear();
                    if !decode_strict_json_string(json, bytes, &mut pos, Some(out)) {
                        return Err("invalid JSON payload");
                    }
                    found = MatchKind::Str;
                } else {
                    if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                        return Err("invalid JSON payload");
                    }
                    found = MatchKind::NonStr;
                }
            } else if !skip_strict_json_value(json, bytes, &mut pos, 1) {
                return Err("invalid JSON payload");
            }
            skip_ws(bytes, &mut pos);
            match bytes.get(pos) {
                Some(&b',') => pos += 1,
                Some(&b'}') => {
                    pos += 1;
                    break;
                }
                _ => return Err("invalid JSON payload"),
            }
        }
    }
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err("invalid JSON payload");
    }
    match found {
        MatchKind::Absent => Ok(false),
        MatchKind::Str => Ok(true),
        MatchKind::NonStr => Err("field must be a string"),
    }
}

/// Appends formatted 16-byte ACPI hex dump rows (`{:04x}: bb bb ...\n`) directly into `out` with
/// zero intermediate allocations.
pub fn write_hex_dump_rows_into(out: &mut String, bytes: &[u8], start_offset: usize) {
    for (row, chunk) in bytes.chunks(16).enumerate() {
        let addr = start_offset.saturating_add(row.saturating_mul(16));
        push_u64_hex_lower(out, addr as u64, 4, false);
        out.push_str(": ");
        for &b in chunk {
            push_hex_u8(out, b);
            out.push(' ');
        }
        out.push('\n');
    }
}

/// Appends one indented directory entry line (`  [DIR]  .../\n` or `  [FILE] ... (...)\n`) into
/// `out` with zero intermediate allocations.
#[inline]
pub fn write_dir_entry_line_into(
    out: &mut String,
    name: &str,
    is_dir: bool,
    size: u64,
    mib_threshold: bool,
) {
    if is_dir {
        out.push_str("  [DIR]  ");
        out.push_str(name);
        out.push_str("/\n");
    } else if mib_threshold && size >= 1024 * 1024 {
        out.push_str("  [FILE] ");
        out.push_str(name);
        out.push_str(" (");
        push_u64_dec(out, size / (1024 * 1024));
        out.push_str(" MiB)\n");
    } else {
        out.push_str("  [FILE] ");
        out.push_str(name);
        out.push_str(" (");
        push_u64_dec(out, size);
        out.push_str(" B)\n");
    }
}

/// Appends one indented `/ram` directory entry line (`  [RAM]  {path} ({size} B)\n`) into `out`.
#[inline]
pub fn write_ram_entry_line_into(out: &mut String, path: &str, size: usize) {
    out.push_str("  [RAM]  ");
    out.push_str(path);
    out.push_str(" (");
    push_u64_dec(out, size as u64);
    out.push_str(" B)\n");
}

/// Appends a directory omission footer (`  ... ({omitted} more omitted)\n`) directly into `out`.
#[inline]
pub fn write_omitted_footer_into(out: &mut String, omitted: usize) {
    out.push_str("  ... (");
    push_u64_dec(out, omitted as u64);
    out.push_str(" more omitted)\n");
}

/// Appends one formatted PCI device line for `tools::pci_list` directly into `out`.
#[allow(clippy::too_many_arguments)]
pub fn write_pci_device_line_into(
    out: &mut String,
    bus: u8,
    dev: u8,
    func: u8,
    vendor: u16,
    device: u16,
    label: Option<&str>,
    class_name: &str,
    bar0: u64,
) {
    out.push_str("  ");
    push_hex_u8(out, bus);
    out.push(':');
    push_hex_u8(out, dev);
    out.push('.');
    push_u64_dec(out, u64::from(func));
    out.push(' ');
    push_hex_u16(out, vendor);
    out.push(':');
    push_hex_u16(out, device);
    if let Some(name) = label {
        out.push_str(" (");
        out.push_str(name);
        out.push(')');
    }
    out.push_str(" [");
    out.push_str(class_name);
    out.push_str("] BAR0=");
    push_u64_hex_lower(out, bar0, 1, true);
    out.push('\n');
}

/// Returns the human-readable USB speed label for an xHCI slot speed code.
#[inline]
pub const fn usb_speed_label(speed: u8) -> &'static str {
    match speed {
        1 => "FS-12M",
        2 => "LS-1.5M",
        3 => "HS-480M",
        4 => "SS-5G",
        5 => "SSP-10G",
        _ => "?",
    }
}

/// Appends one formatted USB device header line for `tools::usb_list` directly into `out`.
#[allow(clippy::too_many_arguments)]
pub fn write_usb_device_line_into(
    out: &mut String,
    ctrl_bus: u8,
    ctrl_dev: u8,
    ctrl_func: u8,
    port_str: &str,
    speed: u8,
    bcd_usb: u16,
    vendor: u16,
    product: u16,
    name: Option<&str>,
    class_label: Option<&str>,
    dev_class: u8,
    dev_subclass: u8,
    dev_proto: u8,
) {
    out.push_str("  xhci ");
    push_hex_u8(out, ctrl_bus);
    out.push(':');
    push_hex_u8(out, ctrl_dev);
    out.push('.');
    push_u64_dec(out, u64::from(ctrl_func));
    out.push_str(" port=");
    out.push_str(port_str);
    out.push(' ');
    out.push_str(usb_speed_label(speed));
    out.push_str(" usb=");
    push_u64_hex_lower(out, u64::from(bcd_usb >> 8), 1, false);
    out.push('.');
    push_hex_u8(out, (bcd_usb & 0xFF) as u8);
    out.push(' ');
    push_hex_u16(out, vendor);
    out.push(':');
    push_hex_u16(out, product);
    if let Some(n) = name {
        out.push_str(" (");
        out.push_str(n);
        out.push(')');
    }
    out.push_str(" dev=[");
    if let Some(lbl) = class_label {
        out.push_str(lbl);
    } else {
        push_hex_u8(out, dev_class);
        out.push('.');
        push_hex_u8(out, dev_subclass);
        out.push('.');
        push_hex_u8(out, dev_proto);
    }
    out.push_str("]\n");
}

/// Appends the formatted `    interfaces: ...\n` line for one USB device directly into `out`.
pub fn write_usb_interfaces_line_into(
    out: &mut String,
    interfaces: &[(u8, u8, u8, u8)],
    mut lookup_class: impl FnMut(u8, u8, &mut String) -> bool,
    scratch: &mut String,
) {
    if interfaces.is_empty() {
        return;
    }
    out.push_str("    interfaces: ");
    for (i, &(num, c, s, p)) in interfaces.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str("if");
        push_u64_dec(out, u64::from(num));
        out.push('=');
        push_hex_u8(out, c);
        out.push('.');
        push_hex_u8(out, s);
        out.push('.');
        push_hex_u8(out, p);
        scratch.clear();
        if lookup_class(c, s, scratch) {
            out.push(' ');
            out.push_str(scratch);
        }
    }
    out.push('\n');
}

/// Appends the formatted `    endpoints: ...\n` line for one USB device directly into `out`.
pub fn write_usb_endpoints_line_into(out: &mut String, endpoints: &[(u8, u8, u16, u8)]) {
    if endpoints.is_empty() {
        return;
    }
    out.push_str("    endpoints: ");
    for (i, &(addr, attrs, mps, iv)) in endpoints.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str("0x");
        push_hex_u8(out, addr);
        out.push('(');
        out.push_str(if (addr & 0x80) != 0 { "IN" } else { "OUT" });
        out.push('/');
        out.push_str(match attrs & 0x3 {
            0 => "ctrl",
            1 => "iso",
            2 => "bulk",
            _ => "intr",
        });
        out.push_str(" mps=");
        push_u64_dec(out, u64::from(mps));
        out.push_str(" iv=");
        push_u64_dec(out, u64::from(iv));
        out.push(')');
    }
    out.push('\n');
}

/// Formats a calculator result matching `tools::format_calc_result` byte-for-byte into `out`.
pub fn write_calc_result_into(out: &mut String, v: f64) {
    out.clear();
    let rounded = libm::round(v);
    if libm::fabs(v - rounded) < 1e-9 && libm::fabs(rounded) < 1e15 {
        let iv = rounded as i64;
        write_i64_dec_into(out, iv);
        if (16..=0xFFFF_FFFF).contains(&iv) {
            out.push_str(" (");
            push_u64_hex_upper_prefixed(out, iv as u64);
            out.push(')');
        }
    } else {
        write_cranscript_float_into(out, v);
    }
}

/// Formats a CranScript tool execution body directly into `out`.
pub fn write_script_outcome_body_into(
    out: &mut String,
    output: &str,
    return_val: &str,
    steps: usize,
    elapsed_us: u64,
    drew_canvas: bool,
) {
    out.clear();
    if !output.is_empty() {
        out.push_str(output);
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str("return=");
    out.push_str(return_val);
    out.push_str(" | steps=");
    push_u64_dec(out, steps as u64);
    out.push_str(" | time=");
    push_u64_dec(out, elapsed_us);
    out.push_str("us");
    if drew_canvas {
        out.push_str(" | drew_framebuffer=true");
    }
}

/// Formats a CranScript tool display summary directly into `out`.
pub fn write_script_outcome_display_into(
    out: &mut String,
    label: &str,
    return_val: &str,
    steps: usize,
    elapsed_us: u64,
    drew_canvas: bool,
) {
    out.clear();
    out.push_str("[tool ");
    out.push_str(label);
    out.push_str(" -> ret=");
    out.push_str(return_val);
    out.push_str(" (");
    push_u64_dec(out, steps as u64);
    out.push_str(" steps, ");
    push_u64_dec(out, elapsed_us);
    out.push_str("us");
    if drew_canvas {
        out.push_str(", drew canvas");
    }
    out.push_str(")]");
}

/// Parsed action for `tools::execute_tool("esp_rescue")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EspRescueAction {
    /// Inspect UEFI boot entries.
    BootEntries,
    /// List directory entries on ESP.
    List,
    /// Read file on ESP.
    Read,
    /// Write or repair file on ESP.
    Write,
}

/// Parses an `esp_rescue` action string case-insensitively with zero allocations.
pub fn parse_esp_rescue_action(raw: &str) -> Option<EspRescueAction> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("boot_entries")
        || s.eq_ignore_ascii_case("boot")
        || s.eq_ignore_ascii_case("uefi")
    {
        Some(EspRescueAction::BootEntries)
    } else if s.eq_ignore_ascii_case("list") || s.eq_ignore_ascii_case("ls") {
        Some(EspRescueAction::List)
    } else if s.eq_ignore_ascii_case("read") || s.eq_ignore_ascii_case("cat") {
        Some(EspRescueAction::Read)
    } else if s.eq_ignore_ascii_case("write") || s.eq_ignore_ascii_case("repair") {
        Some(EspRescueAction::Write)
    } else {
        None
    }
}

/// Parsed action for `tools::execute_tool("wifi")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WifiToolAction {
    /// Read live Wi-Fi status JSON.
    Status,
    /// Trigger AP scan.
    Scan,
    /// Connect to saved or open SSID.
    Connect,
    /// Disconnect current link.
    Disconnect,
    /// Forget saved profile.
    Forget,
}

/// Parses a `wifi` tool action string case-insensitively with zero allocations.
pub fn parse_wifi_tool_action(raw: &str) -> Option<WifiToolAction> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("status") {
        Some(WifiToolAction::Status)
    } else if s.eq_ignore_ascii_case("scan") {
        Some(WifiToolAction::Scan)
    } else if s.eq_ignore_ascii_case("connect") {
        Some(WifiToolAction::Connect)
    } else if s.eq_ignore_ascii_case("disconnect") {
        Some(WifiToolAction::Disconnect)
    } else if s.eq_ignore_ascii_case("forget") {
        Some(WifiToolAction::Forget)
    } else {
        None
    }
}

/// Parsed action for `tools::execute_tool("nvme_smart")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvmeSmartAction {
    /// Read NVMe error log pages.
    ErrorLog,
    /// Start short device self-test.
    SelfTestShort,
    /// Start extended device self-test.
    SelfTestExt,
    /// Read device self-test log.
    SelfTestLog,
    /// Default SMART + GPT summary.
    Smart,
}

/// Parses an `nvme_smart` tool action string case-insensitively with zero allocations.
pub fn parse_nvme_smart_action(raw: &str) -> NvmeSmartAction {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("error_log")
        || s.eq_ignore_ascii_case("errors")
        || s.eq_ignore_ascii_case("errlog")
    {
        NvmeSmartAction::ErrorLog
    } else if s.eq_ignore_ascii_case("self_test_short") || s.eq_ignore_ascii_case("short_test") {
        NvmeSmartAction::SelfTestShort
    } else if s.eq_ignore_ascii_case("self_test_ext") || s.eq_ignore_ascii_case("extended_test") {
        NvmeSmartAction::SelfTestExt
    } else if s.eq_ignore_ascii_case("self_test_log") || s.eq_ignore_ascii_case("test_log") {
        NvmeSmartAction::SelfTestLog
    } else {
        NvmeSmartAction::Smart
    }
}

/// Parsed action for `tools::execute_tool("net_diag")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetDiagAction {
    /// Network interface and route summary.
    Info,
    /// DHCP lease refresh.
    Dhcp,
    /// ICMP echo probe.
    Ping,
    /// LAN ARP scan.
    ArpScan,
    /// TCP port scan.
    PortScan,
    /// Wire packet summary sniff.
    Sniff,
    /// Binary libpcap capture.
    Pcap,
    /// Wake-on-LAN magic packet.
    Wol,
    /// Rogue DHCP server audit.
    DhcpAudit,
    /// HTTP GET probe.
    HttpGet,
}

/// Parses a `net_diag` tool action string case-insensitively with zero allocations.
pub fn parse_net_diag_action(raw: &str) -> Option<NetDiagAction> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("info") || s.eq_ignore_ascii_case("status") {
        Some(NetDiagAction::Info)
    } else if s.eq_ignore_ascii_case("dhcp") || s.eq_ignore_ascii_case("renew") {
        Some(NetDiagAction::Dhcp)
    } else if s.eq_ignore_ascii_case("ping") {
        Some(NetDiagAction::Ping)
    } else if s.eq_ignore_ascii_case("arp")
        || s.eq_ignore_ascii_case("arp_scan")
        || s.eq_ignore_ascii_case("scan")
        || s.eq_ignore_ascii_case("lan")
    {
        Some(NetDiagAction::ArpScan)
    } else if s.eq_ignore_ascii_case("port_scan") || s.eq_ignore_ascii_case("ports") {
        Some(NetDiagAction::PortScan)
    } else if s.eq_ignore_ascii_case("sniff") || s.eq_ignore_ascii_case("capture") {
        Some(NetDiagAction::Sniff)
    } else if s.eq_ignore_ascii_case("pcap") {
        Some(NetDiagAction::Pcap)
    } else if s.eq_ignore_ascii_case("wol") || s.eq_ignore_ascii_case("wake") {
        Some(NetDiagAction::Wol)
    } else if s.eq_ignore_ascii_case("dhcp_audit") || s.eq_ignore_ascii_case("rogue_dhcp") {
        Some(NetDiagAction::DhcpAudit)
    } else if s.eq_ignore_ascii_case("http")
        || s.eq_ignore_ascii_case("http_get")
        || s.eq_ignore_ascii_case("get")
    {
        Some(NetDiagAction::HttpGet)
    } else {
        None
    }
}

/// Borrowed view of a completed dev-loop test report for zero-allocation JSON serialization.
#[derive(Clone, Copy, Debug)]
pub struct DevTestStatusView<'a> {
    /// Whether the test passed.
    pub ok: bool,
    /// Monotonic test job ID.
    pub test_id: u64,
    /// Execution kind (`"worker"` or `"kernel_guest"`).
    pub kind: &'a str,
    /// Process/guest exit code.
    pub exit_code: i32,
    /// Optional CPU exception vector on fault.
    pub fault_vector: Option<u64>,
    /// SHA-256 of the tested ELF artifact.
    pub artifact_sha256: &'a [u8; 32],
    /// Optional durable receipt ID.
    pub receipt_id: Option<u64>,
    /// Optional receipt persistence error.
    pub receipt_error: Option<&'a str>,
    /// Captured standard output.
    pub stdout: &'a str,
    /// Captured standard error.
    pub stderr: &'a str,
    /// Optional runner error message.
    pub error: Option<&'a str>,
    /// Current worker heap bytes allocated.
    pub allocated_bytes: usize,
}

/// Writes the running `GET /dev/test?id=N` JSON response directly into `out`.
pub fn write_dev_test_running_json_into(out: &mut String, id: u64, allocated_bytes: usize) {
    out.clear();
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"running\":true,\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Writes the unknown-ID `GET /dev/test?id=N` JSON response directly into `out`.
pub fn write_dev_test_unknown_json_into(out: &mut String, id: u64) {
    out.clear();
    out.push_str("{\"ok\":false,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"error\":\"unknown test id\"}\n");
}

/// Writes a completed `GET /dev/test?id=N` JSON response directly into `out` with zero
/// intermediate heap allocations.
pub fn write_dev_test_status_json_into(out: &mut String, v: &DevTestStatusView<'_>) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool_json(out, v.ok);
    out.push_str(",\"id\":");
    push_u64_dec(out, v.test_id);
    out.push_str(",\"kind\":\"");
    out.push_str(v.kind);
    out.push_str("\",\"running\":false,\"exit_code\":");
    push_i32_dec(out, v.exit_code);
    out.push_str(",\"fault_vector\":");
    push_opt_u64_json(out, v.fault_vector);
    out.push_str(",\"artifact_sha256\":\"");
    write_hex32_lower_into(out, v.artifact_sha256);
    out.push_str("\",\"receipt_id\":");
    push_opt_u64_json(out, v.receipt_id);
    out.push_str(",\"receipt_persisted\":");
    push_bool_json(out, v.receipt_id.is_some());
    out.push_str(",\"receipt_error\":");
    push_opt_json_str_loose(out, v.receipt_error);
    out.push_str(",\"stdout\":\"");
    push_json_escape_loose(out, v.stdout);
    out.push_str("\",\"stderr\":\"");
    push_json_escape_loose(out, v.stderr);
    out.push_str("\",\"error\":");
    push_opt_json_str_loose(out, v.error);
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, v.allocated_bytes as u64);
    out.push_str("}\n");
}

/// Borrowed view of a completed dev-loop build report for zero-allocation JSON serialization.
#[derive(Clone, Copy, Debug)]
pub struct DevBuildStatusView<'a> {
    /// Whether the build succeeded.
    pub ok: bool,
    /// Monotonic build job ID.
    pub build_id: u64,
    /// Source snapshot ID.
    pub snapshot_id: u64,
    /// Source snapshot SHA-256.
    pub source_sha256: &'a [u8; 32],
    /// Build backend identifier (`"native_process"` or `"linux_guest"`).
    pub backend: &'a str,
    /// Published artifact filename, if any.
    pub artifact_name: Option<&'a str>,
    /// Published artifact SHA-256, if any.
    pub artifact_sha256: Option<&'a [u8; 32]>,
    /// Durable receipt ID, if persisted.
    pub receipt_id: Option<u64>,
    /// Receipt persistence error, if any.
    pub receipt_error: Option<&'a str>,
    /// Build metrics summary text.
    pub metrics: &'a str,
    /// Captured compiler/linker log.
    pub log: &'a str,
    /// Optional build error message.
    pub error: Option<&'a str>,
    /// Current worker heap bytes allocated.
    pub allocated_bytes: usize,
}

/// Writes a `build.submit` accepted JSON response directly into `out`.
pub fn write_dev_build_submit_json_into(
    out: &mut String,
    build_id: u64,
    snapshot_id: u64,
    source_sha256: &[u8; 32],
    backend: &str,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"op\":\"build.submit\",\"build_id\":");
    push_u64_dec(out, build_id);
    out.push_str(",\"snapshot_id\":");
    push_u64_dec(out, snapshot_id);
    out.push_str(",\"source_sha256\":\"");
    write_hex32_lower_into(out, source_sha256);
    out.push_str("\",\"backend\":\"");
    out.push_str(backend);
    out.push_str("\",\"running\":true}\n");
}

/// Writes a running `build.status` JSON response directly into `out`.
pub fn write_dev_build_running_json_into(
    out: &mut String,
    build_id: u64,
    snapshot_id: u64,
    source_sha256: Option<&[u8; 32]>,
    backend: &str,
    allocated_bytes: usize,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"op\":\"build.status\",\"build_id\":");
    push_u64_dec(out, build_id);
    out.push_str(",\"snapshot_id\":");
    push_u64_dec(out, snapshot_id);
    out.push_str(",\"source_sha256\":\"");
    if let Some(sha) = source_sha256 {
        write_hex32_lower_into(out, sha);
    }
    out.push_str("\",\"backend\":\"");
    out.push_str(backend);
    out.push_str("\",\"running\":true,\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Writes a completed `build.status` JSON response directly into `out` with zero intermediate
/// heap allocations.
pub fn write_dev_build_status_json_into(out: &mut String, v: &DevBuildStatusView<'_>) {
    out.clear();
    out.push_str("{\"ok\":");
    push_bool_json(out, v.ok);
    out.push_str(",\"op\":\"build.status\",\"build_id\":");
    push_u64_dec(out, v.build_id);
    out.push_str(",\"snapshot_id\":");
    push_u64_dec(out, v.snapshot_id);
    out.push_str(",\"source_sha256\":\"");
    write_hex32_lower_into(out, v.source_sha256);
    out.push_str("\",\"backend\":\"");
    out.push_str(v.backend);
    out.push_str("\",\"running\":false,\"artifact_name\":");
    push_opt_json_str_loose(out, v.artifact_name);
    out.push_str(",\"artifact_sha256\":");
    write_opt_hex32_json_into(out, v.artifact_sha256);
    out.push_str(",\"receipt_id\":");
    push_opt_u64_json(out, v.receipt_id);
    out.push_str(",\"receipt_persisted\":");
    push_bool_json(out, v.receipt_id.is_some());
    out.push_str(",\"receipt_error\":");
    push_opt_json_str_loose(out, v.receipt_error);
    out.push_str(",\"metrics\":\"");
    push_json_escape_loose(out, v.metrics);
    out.push_str("\",\"log\":\"");
    push_json_escape_loose(out, v.log);
    out.push_str("\",\"error\":");
    push_opt_json_str_loose(out, v.error);
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, v.allocated_bytes as u64);
    out.push_str("}\n");
}

/// Writes `{"ok":true,"policy":{...}}\n` directly into `out`.
pub fn write_dev_policy_ok_json_into(out: &mut String, policy: AutonomyPolicy) {
    out.clear();
    out.push_str("{\"ok\":true,\"policy\":");
    write_autonomy_policy_json_into(out, policy);
    out.push_str("}\n");
}

/// Writes `{"ok":true,"kind":"<kind>","cancelled":false,"allocated_bytes":<n>}\n` into `out`.
pub fn write_dev_cancel_idle_json_into(out: &mut String, kind: &str, allocated_bytes: usize) {
    out.clear();
    out.push_str("{\"ok\":true,\"kind\":\"");
    out.push_str(kind);
    out.push_str("\",\"cancelled\":false,\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Writes `{"ok":false,"error":"<escaped>"}\n` directly into `out`.
pub fn write_dev_error_json_into(out: &mut String, err: &str) {
    out.clear();
    out.push_str("{\"ok\":false,\"error\":\"");
    push_json_escape_loose(out, err);
    out.push_str("\"}\n");
}

/// Writes a prefixed decimal receipt subject (`"{prefix}{id}"`) directly into `out`.
#[inline]
pub fn write_dev_subject_u64_into(out: &mut String, prefix: &str, id: u64) {
    out.clear();
    out.push_str(prefix);
    push_u64_dec(out, id);
}

/// Formats the `hardware.inspect` receipt detail line directly into `out`.
pub fn write_hardware_inspect_detail_into(
    out: &mut String,
    pci_count: usize,
    usb_count: usize,
    generic_usb_count: usize,
    iommu_iso: bool,
    active_slot: &str,
) {
    out.clear();
    out.push_str("pci=");
    push_u64_dec(out, pci_count as u64);
    out.push_str(" usb=");
    push_u64_dec(out, usb_count as u64);
    out.push_str(" generic_usb=");
    push_u64_dec(out, generic_usb_count as u64);
    out.push_str(" iommu_iso=");
    push_bool_json(out, iommu_iso);
    out.push_str(" slot=");
    out.push_str(active_slot);
}

/// Formats the `source.search` receipt detail line directly into `out`.
pub fn write_source_search_detail_into(
    out: &mut String,
    query: &str,
    snap_hits: usize,
    zim_hits: usize,
) {
    out.clear();
    out.push_str("query='");
    out.push_str(query);
    out.push_str("' snap_hits=");
    push_u64_dec(out, snap_hits as u64);
    out.push_str(" zim_hits=");
    push_u64_dec(out, zim_hits as u64);
}

/// Formats the `source.patch` receipt detail line directly into `out`.
pub fn write_source_patch_detail_into(out: &mut String, snapshot_id: u64, file_count: usize) {
    out.clear();
    out.push_str("snapshot=");
    push_u64_dec(out, snapshot_id);
    out.push_str(" files=");
    push_u64_dec(out, file_count as u64);
}

/// Appends one space-separated `print`/`println` line into `out` when `out.len() < max_len`,
/// skipping formatting entirely once the output buffer cap is reached (zero temporary allocations).
pub fn append_cranscript_print_line_into<T>(
    out: &mut String,
    max_len: usize,
    items: &[T],
    mut fmt_item: impl FnMut(&T, &mut String),
) {
    if out.len() >= max_len {
        return;
    }
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        fmt_item(item, out);
    }
    out.push('\n');
}

/// Formats `hex(v)` (`{v:#x}`) directly into `out` with zero `fmt` overhead.
#[inline]
pub fn write_cranscript_hex_into(out: &mut String, v: u64) {
    out.clear();
    push_u64_hex_lower(out, v, 1, true);
}

/// Formats `"played {steps} steps ({duration_ms}ms)"` directly into `out`.
#[inline]
pub fn write_cranscript_audio_played_into(out: &mut String, steps: usize, duration_ms: u64) {
    out.clear();
    out.push_str("played ");
    push_u64_dec(out, steps as u64);
    out.push_str(" steps (");
    push_u64_dec(out, duration_ms);
    out.push_str("ms)");
}

/// Writes `{"ok":false,"error":"no model matched '<escaped>'"}\n` directly into `out`.
pub fn write_model_not_found_json_into(out: &mut String, selector: &str) {
    out.clear();
    out.push_str("{\"ok\":false,\"error\":\"no model matched '");
    push_json_escape_loose(out, selector);
    out.push_str("'\"}\n");
}

/// Writes the `POST /models/load` success JSON response directly into `out`.
pub fn write_model_loaded_json_into(
    out: &mut String,
    idx: usize,
    model_name: &str,
    size_mib: u64,
    parse_ms: u64,
    inference_json: &str,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"index\":");
    push_u64_dec(out, idx as u64);
    out.push_str(",\"model\":\"");
    push_json_escape_loose(out, model_name);
    out.push_str("\",\"size_mib\":");
    push_u64_dec(out, size_mib);
    out.push_str(",\"parse_ms\":");
    push_u64_dec(out, parse_ms);
    out.push_str(",\"inference\":");
    out.push_str(inference_json);
    out.push_str("}\n");
}

/// Writes `"The graphics card did not start. The processor does its work: {err}"` into `out`.
#[inline]
pub fn write_gpu_start_failed_toast_into(out: &mut String, err: &str) {
    out.clear();
    out.push_str("The graphics card did not start. The processor does its work: ");
    out.push_str(err);
}

/// Writes `"GGUF activation failed: {err}"` into `out`.
#[inline]
pub fn write_gguf_activation_failed_into(out: &mut String, err: &str) {
    out.clear();
    out.push_str("GGUF activation failed: ");
    out.push_str(err);
}

/// Resolves a model selector string (numeric index or ASCII case-insensitive title/filename/path
/// substring) to its index in `models` with zero heap allocations.
pub fn resolve_model_selector_index<'a, T>(
    models: &'a [T],
    selector: &str,
    title: impl Fn(&'a T) -> &'a str,
    filename: impl Fn(&'a T) -> &'a str,
    path: impl Fn(&'a T) -> &'a str,
) -> Option<usize> {
    let trimmed = selector.trim();
    if let Ok(idx) = trimmed.parse::<usize>()
        && idx < models.len()
    {
        return Some(idx);
    }
    models.iter().enumerate().find_map(|(idx, m)| {
        if contains_ascii_case_insensitive(title(m), trimmed)
            || contains_ascii_case_insensitive(filename(m), trimmed)
            || contains_ascii_case_insensitive(path(m), trimmed)
        {
            Some(idx)
        } else {
            None
        }
    })
}
