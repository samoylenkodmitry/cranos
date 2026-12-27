#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation `#![no_std]` hot-path JSON request parsers, streaming HTTP/JSON
//! response encoders, and plain string/toast builders for `crates/cranos-kernel/src/lib.rs`.

use alloc::string::String;

use crate::installer::parse_job_id_bytes;
use crate::kernel_svm_smp_uefi_hotpath::write_rust_debug_str_into;
use crate::openai_sse::{push_json_escape_loose, push_u64_dec};
use crate::system_config::DisplayLayout;

const MAX_JSON_DEPTH: usize = 32;
const JSON_STACK_TEXT_BYTES: usize = 64;
const JSON_KEY_STACK_BYTES: usize = 32;
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Zero-allocation decoded JSON string representation: borrows verbatim from input when
/// unescaped, decodes short escaped strings onto the stack, and spills to heap only above 64 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsonText<'a> {
    /// Borrowed directly from the JSON payload without escapes or allocation.
    Borrowed(&'a str),
    /// Decoded short escaped string stored inline on the stack.
    Stack {
        /// UTF-8 payload bytes in `..usize::from(len)`.
        buf: [u8; JSON_STACK_TEXT_BYTES],
        /// Valid byte count in `buf`.
        len: u8,
    },
    /// Decoded escaped string exceeding inline stack capacity.
    Heap(String),
}

impl<'a> JsonText<'a> {
    /// Returns the decoded UTF-8 string slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Borrowed(s) => s,
            Self::Stack { buf, len } => {
                core::str::from_utf8(&buf[..usize::from(*len)]).unwrap_or("")
            }
            Self::Heap(s) => s.as_str(),
        }
    }

    /// Returns `true` when the decoded text has length zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.as_str().is_empty()
    }

    /// Converts this text into an owned [`String`].
    #[inline]
    pub fn into_string(self) -> String {
        match self {
            Self::Borrowed(s) => String::from(s),
            Self::Stack { buf, len } => {
                String::from(core::str::from_utf8(&buf[..usize::from(len)]).unwrap_or(""))
            }
            Self::Heap(s) => s,
        }
    }
}

enum KeySlice<'a> {
    Borrowed(&'a str),
    Stack {
        buf: [u8; JSON_KEY_STACK_BYTES],
        len: u8,
    },
    TooLong,
}

impl KeySlice<'_> {
    #[inline]
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Borrowed(s) => Some(s),
            Self::Stack { buf, len } => {
                Some(core::str::from_utf8(&buf[..usize::from(*len)]).unwrap_or(""))
            }
            Self::TooLong => None,
        }
    }
}

struct JsonCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    #[inline]
    const fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn consume_byte(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn consume_literal(&mut self, lit: &[u8]) -> Result<(), ()> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(())
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ()> {
        if self.pos + 4 > self.bytes.len() {
            return Err(());
        }
        let mut val = 0u16;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let d = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(()),
            };
            val = (val << 4) | u16::from(d);
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_escape_char(&mut self) -> Result<char, ()> {
        let Some(&esc) = self.bytes.get(self.pos) else {
            return Err(());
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
                let code = self.parse_hex4()?;
                if (0xD800..=0xDBFF).contains(&code) {
                    if self.pos + 2 > self.bytes.len()
                        || self.bytes[self.pos] != b'\\'
                        || self.bytes[self.pos + 1] != b'u'
                    {
                        return Err(());
                    }
                    self.pos += 2;
                    let low = self.parse_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err(());
                    }
                    let combined =
                        0x10000 + ((u32::from(code) - 0xD800) << 10) + (u32::from(low) - 0xDC00);
                    char::from_u32(combined).ok_or(())
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    Err(())
                } else {
                    char::from_u32(u32::from(code)).ok_or(())
                }
            }
            _ => Err(()),
        }
    }

    fn find_unescaped_string_end(&mut self) -> Result<usize, ()> {
        if !self.consume_byte(b'"') {
            return Err(());
        }
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                return Ok(start);
            }
            if b == b'\\' {
                return Ok(start);
            }
            if b < 0x20 {
                return Err(());
            }
            self.pos += 1;
        }
        Err(())
    }

    fn parse_key_slice(&mut self) -> Result<KeySlice<'a>, ()> {
        let start = self.find_unescaped_string_end()?;
        if self.bytes[self.pos] == b'"' {
            let slice = &self.src[start..self.pos];
            self.pos += 1;
            return Ok(KeySlice::Borrowed(slice));
        }

        let mut buf = [0u8; JSON_KEY_STACK_BYTES];
        let mut len = 0usize;
        let mut overflow = false;
        let prefix = &self.src[start..self.pos];
        if prefix.len() <= buf.len() {
            buf[..prefix.len()].copy_from_slice(prefix.as_bytes());
            len = prefix.len();
        } else {
            overflow = true;
        }

        loop {
            if self.pos >= self.bytes.len() {
                return Err(());
            }
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(if overflow {
                    KeySlice::TooLong
                } else {
                    KeySlice::Stack {
                        buf,
                        len: len as u8,
                    }
                });
            }
            if b < 0x20 {
                return Err(());
            }
            if b == b'\\' {
                self.pos += 1;
                let ch = self.parse_escape_char()?;
                let mut tmp = [0u8; 4];
                let enc = ch.encode_utf8(&mut tmp).as_bytes();
                if !overflow && len + enc.len() <= buf.len() {
                    buf[len..len + enc.len()].copy_from_slice(enc);
                    len += enc.len();
                } else {
                    overflow = true;
                }
            } else {
                let chunk_start = self.pos;
                self.pos += 1;
                while self.pos < self.bytes.len() {
                    let nb = self.bytes[self.pos];
                    if nb == b'"' || nb == b'\\' || nb < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let span = &self.src[chunk_start..self.pos];
                if !overflow && len + span.len() <= buf.len() {
                    buf[len..len + span.len()].copy_from_slice(span.as_bytes());
                    len += span.len();
                } else {
                    overflow = true;
                }
            }
        }
    }

    fn parse_text(&mut self) -> Result<JsonText<'a>, ()> {
        let start = self.find_unescaped_string_end()?;
        if self.bytes[self.pos] == b'"' {
            let slice = &self.src[start..self.pos];
            self.pos += 1;
            return Ok(JsonText::Borrowed(slice));
        }

        let mut stack_buf = [0u8; JSON_STACK_TEXT_BYTES];
        let mut stack_len = 0usize;
        let mut heap: Option<String> = None;

        let push_span = |span: &str,
                         stack_buf: &mut [u8; JSON_STACK_TEXT_BYTES],
                         stack_len: &mut usize,
                         heap: &mut Option<String>| {
            if let Some(out) = heap.as_mut() {
                out.push_str(span);
            } else if *stack_len + span.len() <= JSON_STACK_TEXT_BYTES {
                stack_buf[*stack_len..*stack_len + span.len()].copy_from_slice(span.as_bytes());
                *stack_len += span.len();
            } else {
                let mut out = String::with_capacity(*stack_len + span.len() + 32);
                if let Ok(existing) = core::str::from_utf8(&stack_buf[..*stack_len]) {
                    out.push_str(existing);
                }
                out.push_str(span);
                *heap = Some(out);
            }
        };

        push_span(
            &self.src[start..self.pos],
            &mut stack_buf,
            &mut stack_len,
            &mut heap,
        );

        loop {
            if self.pos >= self.bytes.len() {
                return Err(());
            }
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(match heap {
                    Some(s) => JsonText::Heap(s),
                    None => JsonText::Stack {
                        buf: stack_buf,
                        len: stack_len as u8,
                    },
                });
            }
            if b < 0x20 {
                return Err(());
            }
            if b == b'\\' {
                self.pos += 1;
                let ch = self.parse_escape_char()?;
                let mut tmp = [0u8; 4];
                push_span(
                    ch.encode_utf8(&mut tmp),
                    &mut stack_buf,
                    &mut stack_len,
                    &mut heap,
                );
            } else {
                let chunk_start = self.pos;
                self.pos += 1;
                while self.pos < self.bytes.len() {
                    let nb = self.bytes[self.pos];
                    if nb == b'"' || nb == b'\\' || nb < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                push_span(
                    &self.src[chunk_start..self.pos],
                    &mut stack_buf,
                    &mut stack_len,
                    &mut heap,
                );
            }
        }
    }

    fn skip_string(&mut self) -> Result<(), ()> {
        if !self.consume_byte(b'"') {
            return Err(());
        }
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(());
            }
            if b < 0x20 {
                return Err(());
            }
            if b == b'\\' {
                self.pos += 1;
                let _ = self.parse_escape_char()?;
            } else {
                self.pos += 1;
            }
        }
        Err(())
    }

    fn parse_number_span(&mut self) -> Result<(&'a str, bool), ()> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(()),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(());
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
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok((&self.src[start..self.pos], is_float))
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), ()> {
        if depth > MAX_JSON_DEPTH {
            return Err(());
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.skip_string(),
            Some(b't') => self.consume_literal(b"true"),
            Some(b'f') => self.consume_literal(b"false"),
            Some(b'n') => self.consume_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.parse_number_span().map(|_| ()),
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.consume_byte(b']') {
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    if self.consume_byte(b']') {
                        return Ok(());
                    }
                    if !self.consume_byte(b',') {
                        return Err(());
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.consume_byte(b'}') {
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    self.skip_string()?;
                    self.skip_ws();
                    if !self.consume_byte(b':') {
                        return Err(());
                    }
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    if self.consume_byte(b'}') {
                        return Ok(());
                    }
                    if !self.consume_byte(b',') {
                        return Err(());
                    }
                }
            }
            _ => Err(()),
        }
    }

    fn parse_opt_text(&mut self) -> Result<Option<JsonText<'a>>, ()> {
        self.skip_ws();
        if self.peek() == Some(b'"') {
            self.parse_text().map(Some)
        } else {
            self.skip_value(1)?;
            Ok(None)
        }
    }

    fn parse_opt_bool(&mut self) -> Result<Option<bool>, ()> {
        self.skip_ws();
        match self.peek() {
            Some(b't') => self.consume_literal(b"true").map(|()| Some(true)),
            Some(b'f') => self.consume_literal(b"false").map(|()| Some(false)),
            _ => {
                self.skip_value(1)?;
                Ok(None)
            }
        }
    }

    fn parse_opt_u64(&mut self) -> Result<Option<u64>, ()> {
        self.skip_ws();
        match self.peek() {
            Some(b'-' | b'0'..=b'9') => {
                let (raw, is_float) = self.parse_number_span()?;
                if is_float || raw.starts_with('-') {
                    Ok(None)
                } else {
                    Ok(raw.parse::<u64>().ok())
                }
            }
            _ => {
                self.skip_value(1)?;
                Ok(None)
            }
        }
    }
}

enum TopObjectResult {
    Object,
    ValidNonObject,
}

fn scan_top_level_object<'a>(
    payload: &'a str,
    mut on_field: impl FnMut(&mut JsonCursor<'a>, &str) -> Result<(), ()>,
) -> Result<TopObjectResult, ()> {
    let mut cur = JsonCursor::new(payload);
    cur.skip_ws();
    if cur.peek() != Some(b'{') {
        cur.skip_value(0)?;
        cur.skip_ws();
        if cur.pos != cur.bytes.len() {
            return Err(());
        }
        return Ok(TopObjectResult::ValidNonObject);
    }
    cur.pos += 1;
    cur.skip_ws();
    if !cur.consume_byte(b'}') {
        loop {
            cur.skip_ws();
            let key = cur.parse_key_slice()?;
            cur.skip_ws();
            if !cur.consume_byte(b':') {
                return Err(());
            }
            cur.skip_ws();
            if let Some(key_str) = key.as_str() {
                on_field(&mut cur, key_str)?;
            } else {
                cur.skip_value(1)?;
            }
            cur.skip_ws();
            if cur.consume_byte(b'}') {
                break;
            }
            if !cur.consume_byte(b',') {
                return Err(());
            }
        }
    }
    cur.skip_ws();
    if cur.pos != cur.bytes.len() {
        return Err(());
    }
    Ok(TopObjectResult::Object)
}

/// Parsed fields for `POST /vm/snapshot/capture` without DOM allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VmSnapshotCaptureRequest<'a> {
    /// Snapshot slot name, defaulting to `"linux-snap"` when absent, non-string, or empty.
    pub name: JsonText<'a>,
    /// Optional guest kernel path override.
    pub kernel: Option<JsonText<'a>>,
    /// Optional guest initrd path override.
    pub initrd: Option<JsonText<'a>>,
    /// Optional read-only block image path override.
    pub blk_ro: Option<JsonText<'a>>,
    /// Guest RAM allocation in MiB (default `256`).
    pub mem_mib: usize,
    /// Capture timeout in milliseconds (default `60_000`).
    pub timeout_ms: u64,
}

impl Default for VmSnapshotCaptureRequest<'_> {
    fn default() -> Self {
        Self {
            name: JsonText::Borrowed("linux-snap"),
            kernel: None,
            initrd: None,
            blk_ro: None,
            mem_mib: 256,
            timeout_ms: 60_000,
        }
    }
}

/// Parses a `POST /vm/snapshot/capture` JSON body with zero intermediate DOM trees, falling back
/// to defaults on malformed JSON or non-object payloads matching `serde_json::from_str().unwrap_or_default()`.
pub fn parse_vm_snapshot_capture_json(payload: &str) -> VmSnapshotCaptureRequest<'_> {
    let mut name: Option<JsonText<'_>> = None;
    let mut kernel: Option<JsonText<'_>> = None;
    let mut initrd: Option<JsonText<'_>> = None;
    let mut blk_ro: Option<JsonText<'_>> = None;
    let mut mem_mib: Option<u64> = None;
    let mut timeout_ms: Option<u64> = None;

    let ok = scan_top_level_object(payload, |cur, key| {
        match key {
            "name" => name = cur.parse_opt_text()?,
            "kernel" => kernel = cur.parse_opt_text()?,
            "initrd" => initrd = cur.parse_opt_text()?,
            "blk_ro" => blk_ro = cur.parse_opt_text()?,
            "mem_mib" => mem_mib = cur.parse_opt_u64()?,
            "timeout_ms" => timeout_ms = cur.parse_opt_u64()?,
            _ => cur.skip_value(1)?,
        }
        Ok(())
    });
    if !matches!(ok, Ok(TopObjectResult::Object)) {
        return VmSnapshotCaptureRequest::default();
    }
    VmSnapshotCaptureRequest {
        name: name
            .filter(|n| !n.is_empty())
            .unwrap_or(JsonText::Borrowed("linux-snap")),
        kernel,
        initrd,
        blk_ro,
        mem_mib: mem_mib.unwrap_or(256) as usize,
        timeout_ms: timeout_ms.unwrap_or(60_000),
    }
}

/// Parsed fields for `POST /vm/snapshot/restore` without DOM allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VmSnapshotRestoreRequest<'a> {
    /// Snapshot slot name, defaulting to `"linux-snap"` when absent, non-string, or empty.
    pub name: JsonText<'a>,
    /// Optional URL opened in the restored guest.
    pub open_url: JsonText<'a>,
    /// Optional host file path opened in the restored guest.
    pub open_file: JsonText<'a>,
    /// Optional read-only block image path override.
    pub blk_ro: Option<JsonText<'a>>,
    /// Whether to perform the snapshot disk verification roundtrip.
    pub disk_roundtrip: bool,
    /// Restore timeout in milliseconds (default `30_000`).
    pub timeout_ms: u64,
}

impl Default for VmSnapshotRestoreRequest<'_> {
    fn default() -> Self {
        Self {
            name: JsonText::Borrowed("linux-snap"),
            open_url: JsonText::Borrowed(""),
            open_file: JsonText::Borrowed(""),
            blk_ro: None,
            disk_roundtrip: false,
            timeout_ms: 30_000,
        }
    }
}

/// Parses a `POST /vm/snapshot/restore` JSON body with zero intermediate DOM trees, falling back
/// to defaults on malformed JSON or non-object payloads matching `serde_json::from_str().unwrap_or_default()`.
pub fn parse_vm_snapshot_restore_json(payload: &str) -> VmSnapshotRestoreRequest<'_> {
    let mut name: Option<JsonText<'_>> = None;
    let mut open_url: Option<JsonText<'_>> = None;
    let mut open_file: Option<JsonText<'_>> = None;
    let mut blk_ro: Option<JsonText<'_>> = None;
    let mut disk_roundtrip: Option<bool> = None;
    let mut timeout_ms: Option<u64> = None;

    let ok = scan_top_level_object(payload, |cur, key| {
        match key {
            "name" => name = cur.parse_opt_text()?,
            "open_url" => open_url = cur.parse_opt_text()?,
            "open_file" => open_file = cur.parse_opt_text()?,
            "blk_ro" => blk_ro = cur.parse_opt_text()?,
            "disk_roundtrip" => disk_roundtrip = cur.parse_opt_bool()?,
            "timeout_ms" => timeout_ms = cur.parse_opt_u64()?,
            _ => cur.skip_value(1)?,
        }
        Ok(())
    });
    if !matches!(ok, Ok(TopObjectResult::Object)) {
        return VmSnapshotRestoreRequest::default();
    }
    VmSnapshotRestoreRequest {
        name: name
            .filter(|n| !n.is_empty())
            .unwrap_or(JsonText::Borrowed("linux-snap")),
        open_url: open_url.unwrap_or(JsonText::Borrowed("")),
        open_file: open_file.unwrap_or(JsonText::Borrowed("")),
        blk_ro,
        disk_roundtrip: disk_roundtrip.unwrap_or(false),
        timeout_ms: timeout_ms.unwrap_or(30_000),
    }
}

/// Parsed fields for `POST /vm/uefi/boot` without building a `serde_json::Value` DOM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VmUefiBootRequest<'a> {
    /// Optional OVMF firmware image path.
    pub firmware: Option<JsonText<'a>>,
    /// Optional guest disk image specification.
    pub disk: Option<JsonText<'a>>,
    /// Guest RAM allocation in MiB (default `1024`).
    pub mem_mib: usize,
    /// Boot timeout in milliseconds (default `15_000`).
    pub max_ms: u64,
    /// Whether to open a desktop window (default `true`).
    pub open_window: bool,
    /// Optional guest window title.
    pub title: Option<JsonText<'a>>,
    /// Whether agent mode is requested (default `false`).
    pub agent_mode: bool,
    /// Whether container role is requested (default `false`).
    pub container: bool,
    /// Optional raw network selector string (`"full"`, `"agent"`, or `"none"`).
    pub network: Option<JsonText<'a>>,
    /// Optional guest vCPU count override.
    pub processors: Option<usize>,
}

impl Default for VmUefiBootRequest<'_> {
    fn default() -> Self {
        Self {
            firmware: None,
            disk: None,
            mem_mib: 1024,
            max_ms: 15_000,
            open_window: true,
            title: None,
            agent_mode: false,
            container: false,
            network: None,
            processors: None,
        }
    }
}

/// Parses a `POST /vm/uefi/boot` JSON body with zero intermediate DOM trees, falling back to
/// defaults on malformed JSON or non-object payloads matching `serde_json::from_str().ok()`.
pub fn parse_vm_uefi_boot_json(payload: &str) -> VmUefiBootRequest<'_> {
    let mut firmware: Option<JsonText<'_>> = None;
    let mut disk: Option<JsonText<'_>> = None;
    let mut mem_mib: Option<u64> = None;
    let mut max_ms: Option<u64> = None;
    let mut open_window: Option<bool> = None;
    let mut title: Option<JsonText<'_>> = None;
    let mut agent_mode: Option<bool> = None;
    let mut container: Option<bool> = None;
    let mut network: Option<JsonText<'_>> = None;
    let mut processors: Option<u64> = None;

    let ok = scan_top_level_object(payload, |cur, key| {
        match key {
            "firmware" => firmware = cur.parse_opt_text()?,
            "disk" => disk = cur.parse_opt_text()?,
            "mem_mib" => mem_mib = cur.parse_opt_u64()?,
            "max_ms" => max_ms = cur.parse_opt_u64()?,
            "window" => open_window = cur.parse_opt_bool()?,
            "title" => title = cur.parse_opt_text()?,
            "agent" => agent_mode = cur.parse_opt_bool()?,
            "container" => container = cur.parse_opt_bool()?,
            "network" => network = cur.parse_opt_text()?,
            "processors" => processors = cur.parse_opt_u64()?,
            _ => cur.skip_value(1)?,
        }
        Ok(())
    });
    if !matches!(ok, Ok(TopObjectResult::Object)) {
        return VmUefiBootRequest::default();
    }
    VmUefiBootRequest {
        firmware,
        disk,
        mem_mib: mem_mib.unwrap_or(1024) as usize,
        max_ms: max_ms.unwrap_or(15_000),
        open_window: open_window.unwrap_or(true),
        title,
        agent_mode: agent_mode.unwrap_or(false),
        container: container.unwrap_or(false),
        network,
        processors: processors.map(|count| count as usize),
    }
}

/// Zero-allocation error returned by [`parse_app_install_cancel_json`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppInstallCancelParseError {
    /// Request body was not valid RFC 8259 JSON.
    InvalidJson,
    /// Numeric `job_id` was `0`, negative, non-integer, or exceeded `u64::MAX`.
    InvalidJobIdNumber,
    /// String `job_id` failed decimal non-zero `u64` validation.
    InvalidJobIdString(&'static str),
    /// Missing `"job_id"`, non-object root JSON, or non-number/non-string value.
    MissingOrInvalid,
}

impl AppInstallCancelParseError {
    /// Returns the exact HTTP JSON error string matching the original `serde_json` handler.
    #[inline]
    pub const fn message(self) -> &'static str {
        match self {
            Self::InvalidJson => "invalid JSON",
            Self::InvalidJobIdNumber => "invalid job_id: expected non-zero u64",
            Self::InvalidJobIdString(msg) => msg,
            Self::MissingOrInvalid => "missing or invalid required job_id",
        }
    }
}

/// Strictly parses `POST /apps/install/cancel` (`{"job_id": <non-zero u64 | "decimal">}`) with
/// zero heap allocations for valid requests and errors alike.
pub fn parse_app_install_cancel_json(payload: &str) -> Result<u64, AppInstallCancelParseError> {
    enum JobIdState<'a> {
        Absent,
        Other,
        InvalidNumber,
        PosU64(u64),
        Str(JsonText<'a>),
    }

    let mut state = JobIdState::Absent;
    let res = scan_top_level_object(payload, |cur, key| {
        if key == "job_id" {
            cur.skip_ws();
            match cur.peek() {
                Some(b'-' | b'0'..=b'9') => {
                    let (raw, is_float) = cur.parse_number_span()?;
                    if !is_float
                        && !raw.starts_with('-')
                        && let Ok(id) = raw.parse::<u64>()
                        && id != 0
                    {
                        state = JobIdState::PosU64(id);
                        return Ok(());
                    }
                    state = JobIdState::InvalidNumber;
                }
                Some(b'"') => {
                    state = JobIdState::Str(cur.parse_text()?);
                }
                _ => {
                    cur.skip_value(1)?;
                    state = JobIdState::Other;
                }
            }
        } else {
            cur.skip_value(1)?;
        }
        Ok(())
    });

    let Ok(kind) = res else {
        return Err(AppInstallCancelParseError::InvalidJson);
    };
    if matches!(kind, TopObjectResult::ValidNonObject) {
        return Err(AppInstallCancelParseError::MissingOrInvalid);
    }
    match state {
        JobIdState::PosU64(id) => Ok(id),
        JobIdState::InvalidNumber => Err(AppInstallCancelParseError::InvalidJobIdNumber),
        JobIdState::Str(s) => parse_job_id_bytes(s.as_str().as_bytes())
            .map_err(AppInstallCancelParseError::InvalidJobIdString),
        JobIdState::Absent | JobIdState::Other => Err(AppInstallCancelParseError::MissingOrInvalid),
    }
}

/// Strictly parsed `POST /display/mode` payload with zero intermediate DOM allocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplaySetModeRequest<'a> {
    /// Required display output connector name (e.g. `"eDP-1"`).
    pub name: JsonText<'a>,
    /// Whether the display output should be enabled (default `true`).
    pub enabled: bool,
    /// Requested width in pixels (default `0`, truncated `as u32`).
    pub width: u32,
    /// Requested height in pixels (default `0`, truncated `as u32`).
    pub height: u32,
    /// Requested refresh rate in millihertz (default `60000`, truncated `as u32`).
    pub millihz: u32,
    /// Display composition layout (default `Mirror` when `enabled`, else `Off`).
    pub layout: DisplayLayout,
}

/// Parses `POST /display/mode` JSON strictly without allocating a `serde_json::Value` DOM tree.
pub fn parse_display_set_mode_json(
    payload: &str,
) -> Result<DisplaySetModeRequest<'_>, &'static str> {
    let mut name: Option<JsonText<'_>> = None;
    let mut enabled: Option<bool> = None;
    let mut width: Option<u64> = None;
    let mut height: Option<u64> = None;
    let mut millihz: Option<u64> = None;
    let mut layout_text: Option<JsonText<'_>> = None;

    let Ok(kind) = scan_top_level_object(payload, |cur, key| {
        match key {
            "name" => name = cur.parse_opt_text()?,
            "enabled" => enabled = cur.parse_opt_bool()?,
            "width" => width = cur.parse_opt_u64()?,
            "height" => height = cur.parse_opt_u64()?,
            "millihz" => millihz = cur.parse_opt_u64()?,
            "layout" => layout_text = cur.parse_opt_text()?,
            _ => cur.skip_value(1)?,
        }
        Ok(())
    }) else {
        return Err("invalid JSON");
    };
    if matches!(kind, TopObjectResult::ValidNonObject) {
        return Err("missing display name");
    }
    let name = name.ok_or("missing display name")?;
    let enabled = enabled.unwrap_or(true);
    let layout = layout_text
        .as_ref()
        .and_then(|s| DisplayLayout::parse(s.as_str()))
        .unwrap_or(if enabled {
            DisplayLayout::Mirror
        } else {
            DisplayLayout::Off
        });
    Ok(DisplaySetModeRequest {
        name,
        enabled,
        width: width.unwrap_or(0) as u32,
        height: height.unwrap_or(0) as u32,
        millihz: millihz.unwrap_or(60000) as u32,
        layout,
    })
}

/// Strictly parsed `POST /vr/launch` payload with zero intermediate DOM allocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VrLaunchGameRequest<'a> {
    /// Required application identifier.
    pub app_id: JsonText<'a>,
    /// Whether per-eye multi-pass stereo rendering was requested (default `false`).
    pub eye_per_pass: bool,
}

/// Parses `POST /vr/launch` JSON strictly without allocating a `serde_json::Value` DOM tree.
pub fn parse_vr_launch_game_json(payload: &str) -> Result<VrLaunchGameRequest<'_>, &'static str> {
    let mut app_id: Option<JsonText<'_>> = None;
    let mut eye_per_pass: Option<bool> = None;

    let Ok(kind) = scan_top_level_object(payload, |cur, key| {
        match key {
            "app_id" => app_id = cur.parse_opt_text()?,
            "eye_per_pass" => eye_per_pass = cur.parse_opt_bool()?,
            _ => cur.skip_value(1)?,
        }
        Ok(())
    }) else {
        return Err("invalid JSON");
    };
    if matches!(kind, TopObjectResult::ValidNonObject) {
        return Err("missing app_id");
    }
    let app_id = app_id.ok_or("missing app_id")?;
    Ok(VrLaunchGameRequest {
        app_id,
        eye_per_pass: eye_per_pass.unwrap_or(false),
    })
}

#[inline]
fn push_u64_hex_minimal(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = HEX_LOWER[(val & 0xF) as usize];
        val >>= 4;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

/// Appends every slice in `parts` sequentially into `out` after clearing it, performing zero
/// heap allocations once `out` has sufficient capacity.
pub fn write_parts_into(out: &mut String, parts: &[&str]) {
    out.clear();
    let needed: usize = parts.iter().map(|s| s.len()).sum();
    if out.capacity() < needed {
        out.reserve(needed);
    }
    for part in parts {
        out.push_str(part);
    }
}

/// Concatenates `parts` into a single pre-sized [`String`] without `core::fmt` overhead.
pub fn join_parts(parts: &[&str]) -> String {
    let mut out = String::new();
    write_parts_into(&mut out, parts);
    out
}

/// Writes `a` followed by `b` directly into `out` (clearing `out` first) with zero allocations
/// once `out` has capacity.
#[inline]
pub fn write_join2_into(out: &mut String, a: &str, b: &str) {
    write_parts_into(out, &[a, b]);
}

/// Concatenates two string slices into a single pre-sized [`String`] without `core::fmt`.
#[inline]
pub fn join2(a: &str, b: &str) -> String {
    join_parts(&[a, b])
}

/// Concatenates three string slices into a single pre-sized [`String`] without `core::fmt`.
#[inline]
pub fn join3(a: &str, b: &str, c: &str) -> String {
    join_parts(&[a, b, c])
}

/// Returns the byte offset ending at `max_chars` Unicode scalar values (or `s.len()` if shorter).
#[inline]
pub fn take_chars_byte_end(s: &str, max_chars: usize) -> usize {
    if max_chars == 0 {
        return 0;
    }
    s.char_indices()
        .nth(max_chars)
        .map_or(s.len(), |(idx, _)| idx)
}

/// Formats `"{prefix}{n}{suffix}"` directly into cleared `out` without `core::fmt`.
#[inline]
pub fn write_u64_wrapped_into(out: &mut String, prefix: &str, n: u64, suffix: &str) {
    out.clear();
    let needed = prefix.len() + 20 + suffix.len();
    if out.capacity() < needed {
        out.reserve(needed);
    }
    out.push_str(prefix);
    push_u64_dec(out, n);
    out.push_str(suffix);
}

/// Formats `"{prefix}{n}{suffix}"` into a newly allocated pre-sized [`String`] without `core::fmt`.
#[inline]
pub fn format_u64_wrapped(prefix: &str, n: u64, suffix: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + 20 + suffix.len());
    write_u64_wrapped_into(&mut out, prefix, n, suffix);
    out
}

/// Formats `"{prefix}{n}"` directly into cleared `out` without `core::fmt`.
#[inline]
pub fn write_prefix_u64_into(out: &mut String, prefix: &str, n: u64) {
    write_u64_wrapped_into(out, prefix, n, "");
}

/// Formats `"{prefix}{n}"` into a pre-sized [`String`] without `core::fmt`.
#[inline]
pub fn format_prefix_u64(prefix: &str, n: u64) -> String {
    format_u64_wrapped(prefix, n, "")
}

/// Sanitizes `"hk_{app_id}"` with `app_model::sanitize_id` semantics in one allocation.
pub fn sanitize_hk_app_id(app_id: &str) -> String {
    let mut out = String::with_capacity(3 + app_id.len().min(61));
    out.push_str("hk_");
    for b in app_id.bytes().take(61) {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.') {
            out.push(b.to_ascii_lowercase() as char);
        } else {
            out.push('_');
        }
    }
    out
}

/// Writes `"{w}x{h}"` directly into cleared `out` without `core::fmt`.
#[inline]
pub fn write_dims_x_into(out: &mut String, w: u32, h: u32) {
    out.clear();
    if out.capacity() < 24 {
        out.reserve(24);
    }
    push_u64_dec(out, u64::from(w));
    out.push('x');
    push_u64_dec(out, u64::from(h));
}

/// Formats `"{w}x{h}"` without `core::fmt`.
#[inline]
pub fn format_dims_x(w: u32, h: u32) -> String {
    let mut out = String::with_capacity(24);
    write_dims_x_into(&mut out, w, h);
    out
}

/// Writes PCAP HTTP attachment response headers directly into cleared `out` without `core::fmt`.
pub fn write_pcap_headers_into(out: &mut String, packet_count: usize) {
    write_u64_wrapped_into(
        out,
        "Content-Disposition: attachment; filename=\"cranos.pcap\"\r\nX-Pcap-Packets: ",
        packet_count as u64,
        "\r\n",
    );
}

/// Formats PCAP HTTP attachment response headers without `core::fmt`.
pub fn format_pcap_headers(packet_count: usize) -> String {
    format_u64_wrapped(
        "Content-Disposition: attachment; filename=\"cranos.pcap\"\r\nX-Pcap-Packets: ",
        packet_count as u64,
        "\r\n",
    )
}

/// Writes `{"error":"<err>"}\n` directly into cleared `out`, matching `{"error":"{e}"}\n`.
#[inline]
pub fn write_bare_json_error_into(out: &mut String, err: &str) {
    write_parts_into(out, &["{\"error\":\"", err, "\"}\n"]);
}

/// Formats `{"error":"<err>"}\n` without `core::fmt`.
#[inline]
pub fn format_bare_json_error(err: &str) -> String {
    join_parts(&["{\"error\":\"", err, "\"}\n"])
}

/// Appends `{"ok":false,"error":<err:? >}\n` directly into `out` without clearing `out` or using
/// `core::fmt`, matching Rust `Debug` string quoting bit-for-bit.
pub fn append_json_debug_error_into(out: &mut String, err: &str) {
    out.reserve(err.len() + 32);
    out.push_str("{\"ok\":false,\"error\":");
    write_rust_debug_str_into(out, err);
    out.push_str("}\n");
}

/// Writes `{"ok":false,"error":<err:? >}\n` directly into `out`, matching Rust `Debug` quoting
/// bit-for-bit with zero extra heap allocations once `out` has capacity.
pub fn write_json_debug_error_into(out: &mut String, err: &str) {
    out.clear();
    append_json_debug_error_into(out, err);
}

/// Formats `{"ok":false,"error":<err:? >}\n` in one pre-sized buffer.
pub fn format_json_debug_error(err: &str) -> String {
    let mut out = String::with_capacity(err.len() + 32);
    write_json_debug_error_into(&mut out, err);
    out
}

/// Writes `POST /demo` success JSON into `out` without `core::fmt`.
pub fn write_demo_mode_ok_json_into(out: &mut String, is_gpu: bool, tab: &str) {
    write_parts_into(
        out,
        &[
            "{\"ok\":true,\"active\":true,\"gpu\":",
            if is_gpu { "true" } else { "false" },
            ",\"tab\":\"",
            tab,
            "\"}\n",
        ],
    );
}

/// Formats `POST /demo` success JSON without `core::fmt`.
pub fn format_demo_mode_ok_json(is_gpu: bool, tab: &str) -> String {
    let mut out = String::with_capacity(48 + tab.len());
    write_demo_mode_ok_json_into(&mut out, is_gpu, tab);
    out
}

/// Writes `POST /demo` error JSON into `out` replacing `"` with `'` in a single pass with zero
/// temporary heap allocations.
pub fn write_demo_mode_err_json_into(out: &mut String, err: &str) {
    out.clear();
    let needed = err.len() + 24;
    if out.capacity() < needed {
        out.reserve(needed);
    }
    out.push_str("{\"ok\":false,\"error\":\"");
    for (idx, chunk) in err.split('"').enumerate() {
        if idx > 0 {
            out.push('\'');
        }
        out.push_str(chunk);
    }
    out.push_str("\"}\n");
}

/// Formats `POST /demo` error JSON in one pre-sized buffer.
pub fn format_demo_mode_err_json(err: &str) -> String {
    let mut out = String::with_capacity(err.len() + 24);
    write_demo_mode_err_json_into(&mut out, err);
    out
}

/// Writes `POST /apps/install/cancel` success JSON directly into `out` with CranOS loose escaping.
pub fn write_app_install_cancel_ok_json_into(out: &mut String, job_id: u64, msg: &str) {
    out.clear();
    let needed = msg.len() + 80;
    if out.capacity() < needed {
        out.reserve(needed);
    }
    out.push_str("{\"ok\":true,\"job_id\":");
    push_u64_dec(out, job_id);
    out.push_str(",\"job_id_str\":\"");
    push_u64_dec(out, job_id);
    out.push_str("\",\"message\":\"");
    push_json_escape_loose(out, msg);
    out.push_str("\"}\n");
}

/// Formats `POST /apps/install/cancel` success JSON without intermediate `tools::json_escape` or
/// `core::fmt` allocations.
pub fn format_app_install_cancel_ok_json(job_id: u64, msg: &str) -> String {
    let mut out = String::with_capacity(msg.len() + 80);
    write_app_install_cancel_ok_json_into(&mut out, job_id, msg);
    out
}

/// Writes `POST /display/mode` success JSON directly into `out` with zero intermediate allocations.
pub fn write_display_set_mode_ok_json_into(
    out: &mut String,
    name: &str,
    width: u32,
    height: u32,
    millihz: u32,
    layout: DisplayLayout,
) {
    out.clear();
    let layout_str = layout.as_str();
    let needed = name.len() + layout_str.len() + 96;
    if out.capacity() < needed {
        out.reserve(needed);
    }
    out.push_str("{\"ok\":true,\"queued\":true,\"name\":\"");
    push_json_escape_loose(out, name);
    out.push_str("\",\"width\":");
    push_u64_dec(out, u64::from(width));
    out.push_str(",\"height\":");
    push_u64_dec(out, u64::from(height));
    out.push_str(",\"millihz\":");
    push_u64_dec(out, u64::from(millihz));
    out.push_str(",\"layout\":\"");
    out.push_str(layout_str);
    out.push_str("\"}\n");
}

/// Formats `POST /display/mode` success JSON without intermediate `tools::json_escape` or `core::fmt`.
pub fn format_display_set_mode_ok_json(
    name: &str,
    width: u32,
    height: u32,
    millihz: u32,
    layout: DisplayLayout,
) -> String {
    let mut out = String::with_capacity(name.len() + 112);
    write_display_set_mode_ok_json_into(&mut out, name, width, height, millihz, layout);
    out
}

/// Writes `"Clipboard #{gen} sent to {label}"` directly into cleared `out` without `core::fmt`.
pub fn write_clipboard_sent_into(out: &mut String, generation: u64, label: &str) {
    out.clear();
    let needed = 40 + label.len();
    if out.capacity() < needed {
        out.reserve(needed);
    }
    out.push_str("Clipboard #");
    push_u64_dec(out, generation);
    out.push_str(" sent to ");
    out.push_str(label);
}

/// Formats `"Clipboard #{gen} sent to {label}"` without `core::fmt`.
pub fn format_clipboard_sent(generation: u64, label: &str) -> String {
    let mut out = String::with_capacity(40 + label.len());
    write_clipboard_sent_into(&mut out, generation, label);
    out
}

/// Writes `"Audio: {pct}% ({sink})"` directly into cleared `out` without `core::fmt`.
pub fn write_audio_toast_into(out: &mut String, volume_pct: u8, sink_label: &str) {
    out.clear();
    let needed = 16 + sink_label.len();
    if out.capacity() < needed {
        out.reserve(needed);
    }
    out.push_str("Audio: ");
    push_u64_dec(out, u64::from(volume_pct));
    out.push_str("% (");
    out.push_str(sink_label);
    out.push(')');
}

/// Formats `"Audio: {pct}% ({sink})"` without `core::fmt`.
pub fn format_audio_toast(volume_pct: u8, sink_label: &str) -> String {
    let mut out = String::with_capacity(16 + sink_label.len());
    write_audio_toast_into(&mut out, volume_pct, sink_label);
    out
}

/// Writes the `ApplyDisplayMode` toast directly into cleared `out` without intermediate strings.
#[allow(clippy::too_many_arguments)]
pub fn write_apply_display_toast_into(
    out: &mut String,
    name: &str,
    enabled: bool,
    width: u32,
    height: u32,
    millihz: u32,
    layout_label: &str,
    save_err: Option<&str>,
) {
    out.clear();
    let err_len = save_err.map_or(0, |e| 28 + e.len());
    let needed = name.len() + layout_label.len() + err_len + 64;
    if out.capacity() < needed {
        out.reserve(needed);
    }
    if enabled {
        let hz = (u64::from(millihz) + 500) / 1000;
        out.push_str("Applying ");
        out.push_str(name);
        out.push_str(": ");
        push_u64_dec(out, u64::from(width));
        out.push('x');
        push_u64_dec(out, u64::from(height));
        out.push_str(" @ ");
        push_u64_dec(out, hz);
        out.push_str(" Hz (");
        out.push_str(layout_label);
        out.push(')');
    } else {
        out.push_str("Disabling ");
        out.push_str(name);
        out.push_str("...");
    }
    if let Some(e) = save_err {
        out.push_str(". This choice was not saved: ");
        out.push_str(e);
    }
}

/// Formats the `ApplyDisplayMode` toast in a single pre-sized buffer without `core::fmt`.
#[allow(clippy::too_many_arguments)]
pub fn format_apply_display_toast(
    name: &str,
    enabled: bool,
    width: u32,
    height: u32,
    millihz: u32,
    layout_label: &str,
    save_err: Option<&str>,
) -> String {
    let mut out = String::new();
    write_apply_display_toast_into(
        &mut out,
        name,
        enabled,
        width,
        height,
        millihz,
        layout_label,
        save_err,
    );
    out
}

/// Writes `"Saved default for {mime} ({verb})"` directly into cleared `out`.
pub fn write_saved_default_status_into(out: &mut String, mime: &str, verb: &str) {
    write_parts_into(out, &["Saved default for ", mime, " (", verb, ")"]);
}

/// Writes `"/ram/{clean_name}"` directly into cleared `out` without `core::fmt`.
pub fn write_ram_target_into(out: &mut String, clean_name: &str) {
    if clean_name.is_empty() {
        out.clear();
        out.push_str("/ram/scratch.cs");
    } else {
        write_join2_into(out, "/ram/", clean_name);
    }
}

/// Formats `"/ram/{clean_name}"` without `core::fmt`.
pub fn format_ram_target(clean_name: &str) -> String {
    let mut out = String::with_capacity(if clean_name.is_empty() {
        15
    } else {
        5 + clean_name.len()
    });
    write_ram_target_into(&mut out, clean_name);
    out
}

/// Writes `"Saved {stem} until the restart"` directly into cleared `out`.
pub fn write_saved_ram_toast_into(out: &mut String, target: &str) {
    write_parts_into(
        out,
        &[
            "Saved ",
            target.trim_start_matches("/ram/"),
            " until the restart",
        ],
    );
}

/// Formats `"Saved {stem} until the restart"` without `core::fmt`.
pub fn format_saved_ram_toast(target: &str) -> String {
    let mut out = String::new();
    write_saved_ram_toast_into(&mut out, target);
    out
}

/// Writes Code Studio assembly run output directly into `out`, replacing temporary heap
/// formatting allocations with direct ASCII/hex pushes and zero heap allocations when warm.
pub fn write_asm_output_into(
    out: &mut String,
    rax: u64,
    first_scratch: Option<(usize, u64)>,
    code_bytes: usize,
    elapsed_ns: u64,
) {
    out.clear();
    if out.capacity() < 128 {
        out.reserve(128);
    }
    out.push_str("RAX = ");
    push_u64_dec(out, rax);
    out.push_str(" (0x");
    push_u64_hex_minimal(out, rax);
    out.push_str(")  |  ");
    match first_scratch {
        Some((idx, val)) => {
            out.push_str("scratch[");
            push_u64_dec(out, idx as u64);
            out.push_str("]=");
            push_u64_dec(out, val);
        }
        None => {
            push_u64_dec(out, code_bytes as u64);
            out.push_str(" bytes code");
        }
    }
    out.push('\n');
    push_u64_dec(out, elapsed_ns);
    out.push_str(" ns");
}

/// Writes CranScript run output (`{output}\n=> {return_val} ({elapsed_us} us)`) directly into
/// `out` without allocating an intermediate formatted string.
pub fn write_script_output_into(out: &mut String, output: &str, return_val: &str, elapsed_us: u64) {
    out.clear();
    let needed = output.len() + return_val.len() + 36;
    if out.capacity() < needed {
        out.reserve(needed);
    }
    if !output.is_empty() {
        out.push_str(output);
        if !output.ends_with('\n') {
            out.push('\n');
        }
    }
    out.push_str("=> ");
    out.push_str(return_val);
    out.push_str(" (");
    push_u64_dec(out, elapsed_us);
    out.push_str(" us)");
}

/// Formats the Code Studio "Ask AI" prompt in a single pre-sized buffer without `core::fmt`.
pub fn format_editor_ai_prompt(
    fix_mode: bool,
    fname: &str,
    lang: &str,
    src: &str,
    err: &str,
) -> String {
    if fix_mode && !err.is_empty() {
        join_parts(&[
            "Fix this error in `",
            fname,
            "`:\n",
            err,
            "\n\n```",
            lang,
            "\n",
            src,
            "\n```",
        ])
    } else {
        join_parts(&[
            "Briefly review and suggest one improvement for `",
            fname,
            "`:\n\n```",
            lang,
            "\n",
            src,
            "\n```",
        ])
    }
}

/// Formats the Triage LLM diagnosis prompt using a zero-allocation `report` char-prefix slice.
pub fn format_triage_llm_prompt(report: &str) -> String {
    let end = take_chars_byte_end(report, 2400);
    join2(
        "Diagnose this live bare-metal hardware triage report. Highlight any critical hardware faults, explain the likely root causes, and list concrete rescue steps:\n\n",
        &report[..end],
    )
}
