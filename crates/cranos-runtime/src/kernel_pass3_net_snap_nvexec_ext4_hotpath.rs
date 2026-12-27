//! Pure-safe `#![no_std]` zero-DOM JSON scanners and hot-path helpers for
//! `net`, `vm_snapshot_host`, `nvgpu_exec`, and `ext4` (Pass 3).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::fs_hotpath::parse_ext4_extent_header;
use crate::openai_sse::push_u64_dec;
use crate::storage_fs_hotpath::Ext4DirEntryIter;

const MAX_JSON_DEPTH: usize = 64;

/// Borrowed or scratch-backed JSON string slice produced without heap allocation on unescaped input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetJsonStr<'a> {
    /// Zero-copy slice borrowed directly from the raw JSON input.
    Borrowed(&'a str),
    /// Unescaped string stored inside the caller's scratch buffer at `start..start + len`.
    Scratch {
        /// Byte start offset in the caller's scratch string.
        start: usize,
        /// Byte length in the caller's scratch string.
        len: usize,
    },
}

impl<'a> NetJsonStr<'a> {
    /// Resolves this JSON string slice against `scratch`.
    #[inline]
    pub fn resolve<'b>(&self, scratch: &'b str) -> &'b str
    where
        'a: 'b,
    {
        match *self {
            Self::Borrowed(s) => s,
            Self::Scratch { start, len } => &scratch[start..start + len],
        }
    }
}

/// Parsed request fields for `POST /clipboard`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetClipboardReq<'a> {
    /// Optional `"text"` string.
    pub text: Option<NetJsonStr<'a>>,
    /// Optional `"action"` string (`"approve"`, `"policy"`, `"clear"`).
    pub action: Option<NetJsonStr<'a>>,
    /// Optional `"generation"` unsigned integer.
    pub generation: Option<u64>,
    /// Optional `"mode"` string (`"manual"` or `"auto"`).
    pub mode: Option<NetJsonStr<'a>>,
}

/// Parsed request fields for `POST /storage/vfs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetStorageVfsReq<'a> {
    /// Optional `"action"` string.
    pub action: Option<NetJsonStr<'a>>,
    /// Optional `"path"` string.
    pub path: Option<NetJsonStr<'a>>,
    /// Optional `"dst"` string.
    pub dst: Option<NetJsonStr<'a>>,
    /// Optional `"text"` string.
    pub text: Option<NetJsonStr<'a>>,
}

/// Parsed request fields for `POST /zygote/warm`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetZygoteWarmReq<'a> {
    /// Optional `"group"` string.
    pub group: Option<NetJsonStr<'a>>,
    /// Optional `"image"` string.
    pub image: Option<NetJsonStr<'a>>,
    /// Optional `"venus"` boolean.
    pub venus: Option<bool>,
    /// Optional `"web"` boolean.
    pub web: Option<bool>,
}

/// Parsed request fields for `POST /zygote/spawn`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetZygoteSpawnReq<'a> {
    /// Optional `"group"` string.
    pub group: Option<NetJsonStr<'a>>,
    /// Optional `"program"` string.
    pub program: Option<NetJsonStr<'a>>,
    /// Optional `"label"` string.
    pub label: Option<NetJsonStr<'a>>,
    /// Optional `"web"` boolean.
    pub web: Option<bool>,
    /// Optional `"venus"` boolean.
    pub venus: Option<bool>,
    /// Optional `"x11"` boolean.
    pub x11: Option<bool>,
    /// Optional `"open_file"` string.
    pub open_file: Option<NetJsonStr<'a>>,
}

/// Parsed request fields for `POST /zygote/kill`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetZygoteKillReq<'a> {
    /// Optional `"group"` string.
    pub group: Option<NetJsonStr<'a>>,
    /// Optional `"app_id"` unsigned integer.
    pub app_id: Option<u64>,
}

/// Parsed request fields for `POST /vm/uefi/launch_app`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetUefiLaunchAppReq<'a> {
    /// Optional `"exe"` string.
    pub exe: Option<NetJsonStr<'a>>,
    /// Optional `"label"` string.
    pub label: Option<NetJsonStr<'a>>,
    /// Optional `"cwd"` string.
    pub cwd: Option<NetJsonStr<'a>>,
    /// Optional `"disk"` string.
    pub disk: Option<NetJsonStr<'a>>,
    /// Optional `"network"` string.
    pub network: Option<NetJsonStr<'a>>,
}

/// Parsed request fields for `POST /vm/snapshot/app`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetSnapshotAppReq {
    /// Whether to exit after snapshotting (`"exit"`, defaults to `false`).
    pub exit: bool,
    /// Optional explicit `"surface_id"`.
    pub surface_id: Option<u64>,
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

    fn decode_escape(&mut self) -> Result<char, &'static str> {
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
                let code = self.parse_hex4()?;
                if (0xD800..=0xDBFF).contains(&code) {
                    if self.pos + 2 > self.bytes.len()
                        || self.bytes[self.pos] != b'\\'
                        || self.bytes[self.pos + 1] != b'u'
                    {
                        return Err("invalid JSON body");
                    }
                    self.pos += 2;
                    let low = self.parse_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err("invalid JSON body");
                    }
                    let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                    char::from_u32(cp).ok_or("invalid JSON body")
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    Err("invalid JSON body")
                } else {
                    char::from_u32(code as u32).ok_or("invalid JSON body")
                }
            }
            _ => Err("invalid JSON body"),
        }
    }

    fn parse_str(&mut self, scratch: Option<&mut String>) -> Result<NetJsonStr<'a>, &'static str> {
        if self.peek() != Some(b'"') {
            return Err("invalid JSON body");
        }
        self.pos += 1;
        let start = self.pos;
        let mut has_escape = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let end = self.pos;
                self.pos += 1;
                if !has_escape {
                    return Ok(NetJsonStr::Borrowed(&self.src[start..end]));
                }
                break;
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
        // Re-scan from `start` decoding escapes into `scratch` (if provided).
        if let Some(buf) = scratch {
            let out_start = buf.len();
            if self.pos > start {
                buf.push_str(&self.src[start..self.pos]);
            }
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'"' {
                    self.pos += 1;
                    let len = buf.len() - out_start;
                    return Ok(NetJsonStr::Scratch {
                        start: out_start,
                        len,
                    });
                }
                if b < 0x20 {
                    return Err("invalid JSON body");
                }
                if b == b'\\' {
                    self.pos += 1;
                    let ch = self.decode_escape()?;
                    buf.push(ch);
                } else {
                    let seg_start = self.pos;
                    self.pos += 1;
                    while self.pos < self.bytes.len() {
                        let nb = self.bytes[self.pos];
                        if nb == b'"' || nb == b'\\' || nb < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    buf.push_str(&self.src[seg_start..self.pos]);
                }
            }
            Err("invalid JSON body")
        } else {
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'"' {
                    self.pos += 1;
                    return Ok(NetJsonStr::Borrowed(""));
                }
                if b < 0x20 {
                    return Err("invalid JSON body");
                }
                if b == b'\\' {
                    self.pos += 1;
                    let _ = self.decode_escape()?;
                } else {
                    self.pos += 1;
                }
            }
            Err("invalid JSON body")
        }
    }

    fn parse_number_opt_u64(&mut self) -> Result<Option<u64>, &'static str> {
        let mut neg = false;
        if self.peek() == Some(b'-') {
            neg = true;
            self.pos += 1;
        }
        let int_start = self.pos;
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    return Err("invalid JSON body");
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid JSON body"),
        }
        let int_end = self.pos;
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err("invalid JSON body");
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err("invalid JSON body");
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if neg || is_float {
            Ok(None)
        } else {
            Ok(self.src[int_start..int_end].parse::<u64>().ok())
        }
    }

    fn parse_opt_str(
        &mut self,
        scratch: &mut String,
    ) -> Result<Option<NetJsonStr<'a>>, &'static str> {
        self.skip_ws();
        if self.peek() == Some(b'"') {
            self.parse_str(Some(scratch)).map(Some)
        } else {
            self.skip_value(1)?;
            Ok(None)
        }
    }

    fn parse_opt_bool(&mut self) -> Result<Option<bool>, &'static str> {
        self.skip_ws();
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

    fn parse_opt_u64(&mut self) -> Result<Option<u64>, &'static str> {
        self.skip_ws();
        if matches!(self.peek(), Some(b'-' | b'0'..=b'9')) {
            self.parse_number_opt_u64()
        } else {
            self.skip_value(1)?;
            Ok(None)
        }
    }

    fn parse_opt_str_array_into(
        &mut self,
        scratch: &mut String,
        out: &mut Vec<String>,
    ) -> Result<(), &'static str> {
        self.skip_ws();
        out.clear();
        if self.peek() != Some(b'[') {
            self.skip_value(1)?;
            return Ok(());
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            if self.peek() == Some(b'"') {
                let saved_len = scratch.len();
                let s = self.parse_str(Some(scratch))?;
                out.push(String::from(s.resolve(scratch)));
                scratch.truncate(saved_len);
            } else {
                self.skip_value(2)?;
            }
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

    fn skip_value(&mut self, depth: usize) -> Result<(), &'static str> {
        if depth > MAX_JSON_DEPTH {
            return Err("invalid JSON body");
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_str(None)?;
                Ok(())
            }
            Some(b'-' | b'0'..=b'9') => {
                let _ = self.parse_number_opt_u64()?;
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
                    let _ = self.parse_str(None)?;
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

    fn scan_root_object_or_value(
        &mut self,
        key_scratch: &mut String,
        mut on_field: impl FnMut(&str, &mut Self) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            self.skip_value(0)?;
            self.skip_ws();
            if self.pos != self.bytes.len() {
                return Err("invalid JSON body");
            }
            return Ok(());
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.skip_ws();
            if self.pos != self.bytes.len() {
                return Err("invalid JSON body");
            }
            return Ok(());
        }
        loop {
            self.skip_ws();
            key_scratch.clear();
            let key = self.parse_str(Some(key_scratch))?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("invalid JSON body");
            }
            self.pos += 1;
            on_field(key.resolve(key_scratch), self)?;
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
        if self.pos != self.bytes.len() {
            return Err("invalid JSON body");
        }
        Ok(())
    }
}

/// Parses an optional boolean field `key` from a JSON body without building a DOM, returning
/// `default` if the JSON is invalid, not an object, missing `key`, or `key` is not a boolean.
pub fn parse_net_opt_bool_field(body: &str, key: &str, default: bool) -> bool {
    let mut sc = JsonScanner::new(body);
    let mut key_scratch = String::new();
    let mut value: Option<bool> = None;
    let res = sc.scan_root_object_or_value(&mut key_scratch, |k, s| {
        if k == key {
            value = s.parse_opt_bool()?;
            Ok(())
        } else {
            s.skip_value(1)
        }
    });
    if res.is_ok() {
        value.unwrap_or(default)
    } else {
        default
    }
}

/// Parses an optional string field `key` from a JSON body without building a DOM, returning
/// `None` if the JSON is invalid, not an object, missing `key`, or `key` is not a string.
pub fn parse_net_opt_str_field<'a>(
    body: &'a str,
    key: &str,
    scratch: &mut String,
) -> Option<NetJsonStr<'a>> {
    scratch.clear();
    let mut sc = JsonScanner::new(body);
    let mut key_scratch = String::new();
    let mut value: Option<NetJsonStr<'a>> = None;
    let res = sc.scan_root_object_or_value(&mut key_scratch, |k, s| {
        if k == key {
            value = s.parse_opt_str(scratch)?;
            Ok(())
        } else {
            s.skip_value(1)
        }
    });
    if res.is_ok() { value } else { None }
}

/// Validates RFC 8259 JSON and parses `POST /clipboard` fields without allocating a DOM.
pub fn parse_net_clipboard_req<'a>(
    body: &'a str,
    scratch: &mut String,
) -> Result<NetClipboardReq<'a>, &'static str> {
    scratch.clear();
    let mut sc = JsonScanner::new(body);
    let mut key_scratch = String::new();
    let mut req = NetClipboardReq::default();
    sc.scan_root_object_or_value(&mut key_scratch, |k, s| match k {
        "text" => {
            req.text = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "action" => {
            req.action = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "generation" => {
            req.generation = s.parse_opt_u64()?;
            Ok(())
        }
        "mode" => {
            req.mode = s.parse_opt_str(scratch)?;
            Ok(())
        }
        _ => s.skip_value(1),
    })?;
    Ok(req)
}

/// Validates RFC 8259 JSON and parses `POST /storage/vfs` fields without allocating a DOM.
pub fn parse_net_storage_vfs_req<'a>(
    body: &'a str,
    scratch: &mut String,
) -> Result<NetStorageVfsReq<'a>, &'static str> {
    scratch.clear();
    let mut sc = JsonScanner::new(body);
    let mut key_scratch = String::new();
    let mut req = NetStorageVfsReq::default();
    sc.scan_root_object_or_value(&mut key_scratch, |k, s| match k {
        "action" => {
            req.action = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "path" => {
            req.path = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "dst" => {
            req.dst = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "text" => {
            req.text = s.parse_opt_str(scratch)?;
            Ok(())
        }
        _ => s.skip_value(1),
    })?;
    Ok(req)
}

/// Validates RFC 8259 JSON and parses `POST /zygote/warm` fields without allocating a DOM.
pub fn parse_net_zygote_warm_req<'a>(
    body: &'a str,
    scratch: &mut String,
) -> Result<NetZygoteWarmReq<'a>, &'static str> {
    scratch.clear();
    let mut sc = JsonScanner::new(body);
    let mut key_scratch = String::new();
    let mut req = NetZygoteWarmReq::default();
    sc.scan_root_object_or_value(&mut key_scratch, |k, s| match k {
        "group" => {
            req.group = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "image" => {
            req.image = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "venus" => {
            req.venus = s.parse_opt_bool()?;
            Ok(())
        }
        "web" => {
            req.web = s.parse_opt_bool()?;
            Ok(())
        }
        _ => s.skip_value(1),
    })?;
    Ok(req)
}

/// Validates RFC 8259 JSON and parses `POST /zygote/spawn` fields without allocating a DOM.
pub fn parse_net_zygote_spawn_req<'a>(
    body: &'a str,
    scratch: &mut String,
) -> Result<NetZygoteSpawnReq<'a>, &'static str> {
    scratch.clear();
    let mut sc = JsonScanner::new(body);
    let mut key_scratch = String::new();
    let mut req = NetZygoteSpawnReq::default();
    sc.scan_root_object_or_value(&mut key_scratch, |k, s| match k {
        "group" => {
            req.group = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "program" => {
            req.program = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "label" => {
            req.label = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "web" => {
            req.web = s.parse_opt_bool()?;
            Ok(())
        }
        "venus" => {
            req.venus = s.parse_opt_bool()?;
            Ok(())
        }
        "x11" => {
            req.x11 = s.parse_opt_bool()?;
            Ok(())
        }
        "open_file" => {
            req.open_file = s.parse_opt_str(scratch)?;
            Ok(())
        }
        _ => s.skip_value(1),
    })?;
    Ok(req)
}

/// Validates RFC 8259 JSON and parses `POST /zygote/kill` fields without allocating a DOM.
pub fn parse_net_zygote_kill_req<'a>(
    body: &'a str,
    scratch: &mut String,
) -> Result<NetZygoteKillReq<'a>, &'static str> {
    scratch.clear();
    let mut sc = JsonScanner::new(body);
    let mut key_scratch = String::new();
    let mut req = NetZygoteKillReq::default();
    sc.scan_root_object_or_value(&mut key_scratch, |k, s| match k {
        "group" => {
            req.group = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "app_id" => {
            req.app_id = s.parse_opt_u64()?;
            Ok(())
        }
        _ => s.skip_value(1),
    })?;
    Ok(req)
}

/// Validates RFC 8259 JSON and extracts optional `"group"` for `POST /zygote/stop`.
pub fn parse_net_zygote_stop_req<'a>(
    body: &'a str,
    scratch: &mut String,
) -> Result<Option<NetJsonStr<'a>>, &'static str> {
    scratch.clear();
    let mut sc = JsonScanner::new(body);
    let mut key_scratch = String::new();
    let mut group = None;
    sc.scan_root_object_or_value(&mut key_scratch, |k, s| {
        if k == "group" {
            group = s.parse_opt_str(scratch)?;
            Ok(())
        } else {
            s.skip_value(1)
        }
    })?;
    Ok(group)
}

/// Parses `POST /vm/uefi/launch_app` fields without building a DOM, clearing `args_out` and
/// returning default fields if the body is not valid RFC 8259 JSON.
pub fn parse_net_uefi_launch_app_req<'a>(
    body: &'a str,
    scratch: &mut String,
    args_out: &mut Vec<String>,
) -> NetUefiLaunchAppReq<'a> {
    scratch.clear();
    args_out.clear();
    let mut sc = JsonScanner::new(body);
    let mut key_scratch = String::new();
    let mut req = NetUefiLaunchAppReq::default();
    let res = sc.scan_root_object_or_value(&mut key_scratch, |k, s| match k {
        "exe" => {
            req.exe = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "label" => {
            req.label = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "cwd" => {
            req.cwd = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "disk" => {
            req.disk = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "network" => {
            req.network = s.parse_opt_str(scratch)?;
            Ok(())
        }
        "args" => s.parse_opt_str_array_into(scratch, args_out),
        _ => s.skip_value(1),
    });
    if res.is_ok() {
        req
    } else {
        args_out.clear();
        NetUefiLaunchAppReq::default()
    }
}

/// Parses `POST /vm/snapshot/app` fields without building a DOM.
pub fn parse_net_snapshot_app_req(body: &str) -> NetSnapshotAppReq {
    let mut sc = JsonScanner::new(body);
    let mut key_scratch = String::new();
    let mut exit = false;
    let mut surface_id = None;
    let res = sc.scan_root_object_or_value(&mut key_scratch, |k, s| match k {
        "exit" => {
            exit = s.parse_opt_bool()?.unwrap_or(false);
            Ok(())
        }
        "surface_id" => {
            surface_id = s.parse_opt_u64()?;
            Ok(())
        }
        _ => s.skip_value(1),
    });
    if res.is_ok() {
        NetSnapshotAppReq { exit, surface_id }
    } else {
        NetSnapshotAppReq::default()
    }
}

/// Validates RFC 8259 JSON and extracts optional `"stream_hex"` for `POST /vulkan/venus`.
pub fn parse_net_vulkan_venus_req<'a>(
    body: &'a str,
    scratch: &mut String,
) -> Result<Option<NetJsonStr<'a>>, &'static str> {
    scratch.clear();
    let mut sc = JsonScanner::new(body);
    let mut key_scratch = String::new();
    let mut hex = None;
    sc.scan_root_object_or_value(&mut key_scratch, |k, s| {
        if k == "stream_hex" {
            hex = s.parse_opt_str(scratch)?;
            Ok(())
        } else {
            s.skip_value(1)
        }
    })?;
    Ok(hex)
}

#[inline]
fn push_hex_0x_u64(out: &mut String, v: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut n = v;
    let mut i = 16;
    while n > 0 {
        i -= 1;
        buf[i] = HEX[(n & 0xF) as usize];
        n >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

/// Snapshot of one Turing/Ampere VF MMU fault buffer register set and optional latest entry.
#[derive(Clone, Copy, Debug)]
pub struct NvexecMmuFaultBufView<'a> {
    /// Virtual-function fault buffer index (`0` or `1`).
    pub idx: u32,
    /// `MMU_FAULT_BUFFER_LO` register value.
    pub lo: u32,
    /// Fault buffer base address (`(hi << 32) | (lo & !0xFFF)`).
    pub addr: u64,
    /// `MMU_FAULT_BUFFER_GET` register value.
    pub get: u32,
    /// `MMU_FAULT_BUFFER_PUT` register value.
    pub put: u32,
    /// `MMU_FAULT_BUFFER_SIZE` register value.
    pub sz: u32,
    /// Optional 32-byte raw fault entry read from VRAM or sysmem.
    pub entry_raw: Option<&'a [u8; 32]>,
}

/// Formats one Turing/Ampere MMU fault buffer telemetry entry directly into `out` without
/// `core::fmt`, matching `vf{i}(lo={lo:#x},a={addr:#x},g={get:#x},p={put:#x},s={sz:#x}...)`.
pub fn write_nvexec_mmu_fault_buf_into(out: &mut String, view: &NvexecMmuFaultBufView<'_>) {
    out.push_str("vf");
    push_u64_dec(out, u64::from(view.idx));
    out.push_str("(lo=");
    push_hex_0x_u64(out, u64::from(view.lo));
    out.push_str(",a=");
    push_hex_0x_u64(out, view.addr);
    out.push_str(",g=");
    push_hex_0x_u64(out, u64::from(view.get));
    out.push_str(",p=");
    push_hex_0x_u64(out, u64::from(view.put));
    out.push_str(",s=");
    push_hex_0x_u64(out, u64::from(view.sz));
    if let Some(raw) = view.entry_raw {
        let rd = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let fva = u64::from(rd(8)) | (u64::from(rd(12)) << 32);
        let inst = u64::from(rd(0)) | (u64::from(rd(4)) << 32);
        out.push_str(",fva=");
        push_hex_0x_u64(out, fva);
        out.push_str(",inst=");
        push_hex_0x_u64(out, inst);
        out.push_str(",w4=");
        push_hex_0x_u64(out, u64::from(rd(16)));
        out.push_str(",w6=");
        push_hex_0x_u64(out, u64::from(rd(24)));
        out.push_str(",w7=");
        push_hex_0x_u64(out, u64::from(rd(28)));
    }
    out.push(')');
}

/// Deterministic 32-bit DMA benchmark test pattern word for `nvgpu_exec::run_bench_inner`.
#[inline]
pub const fn nvexec_dma_bench_word(index: usize) -> u32 {
    (index as u32).wrapping_mul(2_654_435_761) ^ 0xA55A_5AA5
}

/// Deterministic `vec_add` benchmark operand `(a, b)` for element `index`.
#[inline]
pub fn nvexec_vec_add_operands(index: usize) -> (f32, f32) {
    let a = (index as f32) * 0.25 - 10.0;
    let b = ((index & 1023) as f32) * 1.5 + 3.0;
    (a, b)
}

/// Reads the verified manifest byte length directly from bytes `12..16` of a `CRANDSK2` /
/// `CRANDSK3` disk snapshot header without re-serializing or re-hashing the manifest.
#[inline]
pub fn disk_header_manifest_len(bytes: &[u8]) -> usize {
    if bytes.len() < 16 {
        return 0;
    }
    u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize
}

/// Returns `true` iff an ext4 inode's inline 60-byte `block_data` extent header has `depth > 0`,
/// meaning external extent-tree blocks will be fetched and `ext_cache` should be pre-allocated.
#[inline]
pub fn ext4_inode_needs_ext_cache(block_data: &[u8]) -> bool {
    parse_ext4_extent_header(block_data).is_ok_and(|hdr| hdr.depth > 0)
}

/// Finds the inode number of an entry named `<stem><suffix>` inside raw ext4 directory bytes
/// with zero heap allocations (no `Vec<(String, u32)>` and no temporary concatenated `String`).
pub fn find_ext4_suffixed_inode(
    dir_bytes: &[u8],
    block_size: usize,
    stem: &str,
    suffix: &str,
) -> Option<u32> {
    let stem_b = stem.as_bytes();
    let suffix_b = suffix.as_bytes();
    let target_len = stem_b.len().checked_add(suffix_b.len())?;
    for (entry_ino, name_bytes) in Ext4DirEntryIter::new(dir_bytes, block_size) {
        if name_bytes.len() == target_len
            && name_bytes.starts_with(stem_b)
            && name_bytes.ends_with(suffix_b)
        {
            return Some(entry_ino);
        }
    }
    None
}
