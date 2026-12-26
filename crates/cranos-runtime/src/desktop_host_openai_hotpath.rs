#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path parsers, formatters, and window/container resolvers for
//! `desktop.rs`, `cranpose_host.rs`, `desktop_bridge.rs`, and `openai.rs`.

use alloc::string::String;
use alloc::vec::Vec;

use crate::host_desktop::{
    BridgeStatus, CatalogItem, ContainerCommand, DisplayRectPx, WindowDescriptorRef, WindowIdentity,
};
use crate::openai_sse::{push_json_escape_strict, push_u64_dec};
use crate::surface::Binding;

/// Maximum JSON nesting depth accepted by the CranOS OpenAI parser and syntax validator.
pub const MAX_JSON_DEPTH: usize = 48;

const MAX_JSON_INPUT_BYTES: usize = 1 << 29;
const NONE_IDX: u32 = u32::MAX;
const ESCAPED_FLAG: u32 = 1 << 31;
const LEN_MASK: u32 = !ESCAPED_FLAG;

#[derive(Clone, Copy, Debug)]
struct StrSlice {
    start: u32,
    len_and_flag: u32,
}

impl StrSlice {
    #[inline]
    const fn raw(start: usize, len: usize) -> Self {
        Self {
            start: start as u32,
            len_and_flag: len as u32,
        }
    }

    #[inline]
    const fn escaped(start: usize, len: usize) -> Self {
        Self {
            start: start as u32,
            len_and_flag: (len as u32) | ESCAPED_FLAG,
        }
    }

    #[inline]
    fn resolve<'a>(self, input: &'a str, strings: &'a str) -> &'a str {
        let start = self.start as usize;
        let len = (self.len_and_flag & LEN_MASK) as usize;
        let end = start + len;
        if (self.len_and_flag & ESCAPED_FLAG) != 0 {
            &strings[start..end]
        } else {
            &input[start..end]
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum ArenaKind {
    Null,
    Bool(bool),
    Num {
        value: f64,
        raw_start: u32,
        raw_len: u32,
    },
    Str(StrSlice),
    Arr {
        first: u32,
        len: u32,
    },
    Obj {
        first: u32,
        len: u32,
    },
}

#[derive(Clone, Copy, Debug)]
struct ArenaNode {
    kind: ArenaKind,
    next: u32,
}

#[derive(Clone, Copy, Debug)]
struct ArenaMember {
    key: StrSlice,
    val: u32,
    next: u32,
}

/// Reusable flat-arena JSON parser producing zero-copy [`JsonRef`] views.
///
/// Unescaped strings and numbers borrow directly from the input `&str` without copying. Escaped
/// strings append into a single reusable backing `String`, and arrays/objects link through two
/// flat `Vec`s so repeated parses execute with zero steady-state heap allocations.
#[derive(Clone, Debug, Default)]
pub struct JsonArena {
    nodes: Vec<ArenaNode>,
    members: Vec<ArenaMember>,
    strings: String,
}

impl JsonArena {
    /// Creates an empty reusable JSON arena.
    #[inline]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            members: Vec::new(),
            strings: String::new(),
        }
    }

    /// Creates a JSON arena pre-sized for an input payload of `input_bytes` bytes.
    pub fn with_capacity_for(input_bytes: usize) -> Self {
        let est_nodes = (input_bytes / 16).clamp(16, 4096);
        let est_members = (input_bytes / 24).clamp(8, 2048);
        Self {
            nodes: Vec::with_capacity(est_nodes),
            members: Vec::with_capacity(est_members),
            strings: String::new(),
        }
    }

    /// Parses one JSON value from `input`, reusing internal storage without releasing capacity.
    pub fn parse<'a>(&'a mut self, input: &'a str) -> Option<JsonRef<'a>> {
        if input.len() > MAX_JSON_INPUT_BYTES {
            return None;
        }
        self.nodes.clear();
        self.members.clear();
        self.strings.clear();

        let mut parser = ArenaParser {
            arena: self,
            input,
            bytes: input.as_bytes(),
            pos: 0,
        };
        let root_idx = parser.parse_val(0)?;
        parser.skip_ws();
        Some(JsonRef {
            arena: self,
            input,
            idx: root_idx,
        })
    }

    #[inline]
    fn push_node(&mut self, kind: ArenaKind) -> Option<u32> {
        let idx = u32::try_from(self.nodes.len()).ok()?;
        if idx == NONE_IDX {
            return None;
        }
        self.nodes.push(ArenaNode {
            kind,
            next: NONE_IDX,
        });
        Some(idx)
    }

    #[inline]
    fn push_member(&mut self, key: StrSlice, val: u32) -> Option<u32> {
        let idx = u32::try_from(self.members.len()).ok()?;
        if idx == NONE_IDX {
            return None;
        }
        self.members.push(ArenaMember {
            key,
            val,
            next: NONE_IDX,
        });
        Some(idx)
    }
}

/// Borrowed handle to a parsed JSON value stored inside a [`JsonArena`].
#[derive(Clone, Copy)]
pub struct JsonRef<'a> {
    arena: &'a JsonArena,
    input: &'a str,
    idx: u32,
}

impl<'a> JsonRef<'a> {
    #[inline]
    fn node(self) -> ArenaNode {
        self.arena.nodes[self.idx as usize]
    }

    /// Returns `true` when this value is JSON `null`.
    #[inline]
    pub fn is_null(self) -> bool {
        matches!(self.node().kind, ArenaKind::Null)
    }

    /// Returns `true` when this value is a JSON object.
    #[inline]
    pub fn is_obj(self) -> bool {
        matches!(self.node().kind, ArenaKind::Obj { .. })
    }

    /// Returns `true` when this value is a JSON array.
    #[inline]
    pub fn is_arr(self) -> bool {
        matches!(self.node().kind, ArenaKind::Arr { .. })
    }

    /// Returns the boolean value if this node is a JSON boolean.
    #[inline]
    pub fn as_bool(self) -> Option<bool> {
        match self.node().kind {
            ArenaKind::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// Returns the floating-point value if this node is a JSON number.
    #[inline]
    pub fn as_f64(self) -> Option<f64> {
        match self.node().kind {
            ArenaKind::Num { value, .. } => Some(value),
            _ => None,
        }
    }

    /// Returns the unsigned integer parsed from the original number text if this node is a JSON
    /// number representing a non-negative `u64`.
    #[inline]
    pub fn as_u64(self) -> Option<u64> {
        match self.node().kind {
            ArenaKind::Num {
                raw_start, raw_len, ..
            } => {
                let start = raw_start as usize;
                let end = start + raw_len as usize;
                self.input[start..end].parse::<u64>().ok()
            }
            _ => None,
        }
    }

    /// Returns the borrowed decoded string slice if this node is a JSON string.
    #[inline]
    pub fn as_str(self) -> Option<&'a str> {
        match self.node().kind {
            ArenaKind::Str(s) => Some(s.resolve(self.input, &self.arena.strings)),
            _ => None,
        }
    }

    /// Looks up the first object member matching `key` in insertion order.
    pub fn field(self, key: &str) -> Option<JsonRef<'a>> {
        let ArenaKind::Obj { mut first, .. } = self.node().kind else {
            return None;
        };
        while first != NONE_IDX {
            let m = self.arena.members[first as usize];
            if m.key.resolve(self.input, &self.arena.strings) == key {
                return Some(JsonRef {
                    arena: self.arena,
                    input: self.input,
                    idx: m.val,
                });
            }
            first = m.next;
        }
        None
    }

    /// Returns the number of elements if this node is a JSON array.
    #[inline]
    pub fn arr_len(self) -> Option<usize> {
        match self.node().kind {
            ArenaKind::Arr { len, .. } => Some(len as usize),
            _ => None,
        }
    }

    /// Returns the number of members if this node is a JSON object.
    #[inline]
    pub fn obj_len(self) -> Option<usize> {
        match self.node().kind {
            ArenaKind::Obj { len, .. } => Some(len as usize),
            _ => None,
        }
    }

    /// Returns an iterator over array elements in source order.
    #[inline]
    pub fn arr_iter(self) -> Option<JsonArrIter<'a>> {
        match self.node().kind {
            ArenaKind::Arr { first, .. } => Some(JsonArrIter {
                arena: self.arena,
                input: self.input,
                next: first,
            }),
            _ => None,
        }
    }

    /// Returns an iterator over `(key, value)` object entries in source order.
    #[inline]
    pub fn obj_iter(self) -> Option<JsonObjIter<'a>> {
        match self.node().kind {
            ArenaKind::Obj { first, .. } => Some(JsonObjIter {
                arena: self.arena,
                input: self.input,
                next: first,
            }),
            _ => None,
        }
    }

    /// Writes this value in compact RFC 8259 JSON format directly into `out`.
    pub fn write_compact_json_into(self, out: &mut String) {
        match self.node().kind {
            ArenaKind::Null => out.push_str("null"),
            ArenaKind::Bool(b) => out.push_str(if b { "true" } else { "false" }),
            ArenaKind::Num {
                raw_start, raw_len, ..
            } => {
                let start = raw_start as usize;
                let end = start + raw_len as usize;
                out.push_str(&self.input[start..end]);
            }
            ArenaKind::Str(s) => {
                out.push('"');
                push_json_escape_strict(out, s.resolve(self.input, &self.arena.strings));
                out.push('"');
            }
            ArenaKind::Arr { mut first, .. } => {
                out.push('[');
                let mut i = 0usize;
                while first != NONE_IDX {
                    if i > 0 {
                        out.push(',');
                    }
                    let elem = JsonRef {
                        arena: self.arena,
                        input: self.input,
                        idx: first,
                    };
                    elem.write_compact_json_into(out);
                    first = self.arena.nodes[first as usize].next;
                    i += 1;
                }
                out.push(']');
            }
            ArenaKind::Obj { mut first, .. } => {
                out.push('{');
                let mut i = 0usize;
                while first != NONE_IDX {
                    if i > 0 {
                        out.push(',');
                    }
                    let m = self.arena.members[first as usize];
                    out.push('"');
                    push_json_escape_strict(out, m.key.resolve(self.input, &self.arena.strings));
                    out.push_str("\":");
                    let val = JsonRef {
                        arena: self.arena,
                        input: self.input,
                        idx: m.val,
                    };
                    val.write_compact_json_into(out);
                    first = m.next;
                    i += 1;
                }
                out.push('}');
            }
        }
    }
}

/// Iterator over elements of a JSON array stored inside a [`JsonArena`].
pub struct JsonArrIter<'a> {
    arena: &'a JsonArena,
    input: &'a str,
    next: u32,
}

impl<'a> Iterator for JsonArrIter<'a> {
    type Item = JsonRef<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.next == NONE_IDX {
            return None;
        }
        let cur = self.next;
        self.next = self.arena.nodes[cur as usize].next;
        Some(JsonRef {
            arena: self.arena,
            input: self.input,
            idx: cur,
        })
    }
}

/// Iterator over `(key, value)` members of a JSON object stored inside a [`JsonArena`].
pub struct JsonObjIter<'a> {
    arena: &'a JsonArena,
    input: &'a str,
    next: u32,
}

impl<'a> Iterator for JsonObjIter<'a> {
    type Item = (&'a str, JsonRef<'a>);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.next == NONE_IDX {
            return None;
        }
        let cur = self.next;
        let m = self.arena.members[cur as usize];
        self.next = m.next;
        Some((
            m.key.resolve(self.input, &self.arena.strings),
            JsonRef {
                arena: self.arena,
                input: self.input,
                idx: m.val,
            },
        ))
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
fn parse_hex4_bytes(bytes: &[u8], pos: &mut usize) -> Option<u16> {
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
fn skip_ws_bytes(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() {
        match bytes[*pos] {
            b' ' | b'\n' | b'\r' | b'\t' => *pos += 1,
            _ => break,
        }
    }
}

struct ArenaParser<'a, 'b> {
    arena: &'b mut JsonArena,
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a, 'b> ArenaParser<'a, 'b> {
    #[inline]
    fn skip_ws(&mut self) {
        skip_ws_bytes(self.bytes, &mut self.pos);
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn consume_lit(&mut self, lit: &[u8]) -> bool {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn parse_val(&mut self, depth: usize) -> Option<u32> {
        if depth > MAX_JSON_DEPTH {
            return None;
        }
        self.skip_ws();
        match self.peek()? {
            b'"' => {
                let s = self.parse_str()?;
                self.arena.push_node(ArenaKind::Str(s))
            }
            b'{' => self.parse_obj(depth + 1),
            b'[' => self.parse_arr(depth + 1),
            b't' => self
                .consume_lit(b"true")
                .then(|| self.arena.push_node(ArenaKind::Bool(true)))?,
            b'f' => self
                .consume_lit(b"false")
                .then(|| self.arena.push_node(ArenaKind::Bool(false)))?,
            b'n' => self
                .consume_lit(b"null")
                .then(|| self.arena.push_node(ArenaKind::Null))?,
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => None,
        }
    }

    fn parse_str(&mut self) -> Option<StrSlice> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.pos += 1;
        let fast_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let len = self.pos - fast_start;
                self.pos += 1;
                return Some(StrSlice::raw(fast_start, len));
            }
            if b == b'\\' {
                break;
            }
            self.pos += 1;
        }
        if self.pos >= self.bytes.len() {
            return None;
        }
        let out_start = self.arena.strings.len();
        if self.pos > fast_start {
            self.arena
                .strings
                .push_str(&self.input[fast_start..self.pos]);
        }
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                let out_len = self.arena.strings.len() - out_start;
                if self.arena.strings.len() > MAX_JSON_INPUT_BYTES {
                    return None;
                }
                return Some(StrSlice::escaped(out_start, out_len));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos)?;
                self.pos += 1;
                match esc {
                    b'"' => self.arena.strings.push('"'),
                    b'\\' => self.arena.strings.push('\\'),
                    b'/' => self.arena.strings.push('/'),
                    b'b' => self.arena.strings.push('\x08'),
                    b'f' => self.arena.strings.push('\x0C'),
                    b'n' => self.arena.strings.push('\n'),
                    b'r' => self.arena.strings.push('\r'),
                    b't' => self.arena.strings.push('\t'),
                    b'u' => {
                        let u1 = parse_hex4_bytes(self.bytes, &mut self.pos)?;
                        if (0xD800..=0xDBFF).contains(&u1)
                            && self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u")
                        {
                            self.pos += 2;
                            let u2 = parse_hex4_bytes(self.bytes, &mut self.pos)?;
                            if (0xDC00..=0xDFFF).contains(&u2) {
                                let cp =
                                    0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                self.arena
                                    .strings
                                    .push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                            } else {
                                self.arena.strings.push('\u{FFFD}');
                            }
                        } else {
                            self.arena
                                .strings
                                .push(char::from_u32(u1 as u32).unwrap_or('\u{FFFD}'));
                        }
                    }
                    other => self.arena.strings.push(other as char),
                }
                continue;
            }
            let start = self.pos;
            while self.pos < self.bytes.len()
                && self.bytes[self.pos] != b'"'
                && self.bytes[self.pos] != b'\\'
            {
                self.pos += 1;
            }
            let chunk = core::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
            self.arena.strings.push_str(chunk);
        }
        None
    }

    fn parse_num(&mut self) -> Option<u32> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let raw = &self.input[start..self.pos];
        let value = raw.parse::<f64>().ok()?;
        self.arena.push_node(ArenaKind::Num {
            value,
            raw_start: start as u32,
            raw_len: (self.pos - start) as u32,
        })
    }

    fn parse_arr(&mut self, depth: usize) -> Option<u32> {
        self.pos += 1; // '['
        let arr_idx = self.arena.push_node(ArenaKind::Arr {
            first: NONE_IDX,
            len: 0,
        })?;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(arr_idx);
        }
        let mut first = NONE_IDX;
        let mut tail = NONE_IDX;
        let mut len = 0u32;
        loop {
            let elem_idx = self.parse_val(depth)?;
            if first == NONE_IDX {
                first = elem_idx;
            } else {
                self.arena.nodes[tail as usize].next = elem_idx;
            }
            tail = elem_idx;
            len = len.checked_add(1)?;
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    self.arena.nodes[arr_idx as usize].kind = ArenaKind::Arr { first, len };
                    return Some(arr_idx);
                }
                _ => return None,
            }
        }
    }

    fn parse_obj(&mut self, depth: usize) -> Option<u32> {
        self.pos += 1; // '{'
        let obj_idx = self.arena.push_node(ArenaKind::Obj {
            first: NONE_IDX,
            len: 0,
        })?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(obj_idx);
        }
        let mut first = NONE_IDX;
        let mut tail = NONE_IDX;
        let mut len = 0u32;
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return None;
            }
            self.pos += 1;
            let val_idx = self.parse_val(depth)?;
            let mem_idx = self.arena.push_member(key, val_idx)?;
            if first == NONE_IDX {
                first = mem_idx;
            } else {
                self.arena.members[tail as usize].next = mem_idx;
            }
            tail = mem_idx;
            len = len.checked_add(1)?;
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    self.arena.nodes[obj_idx as usize].kind = ArenaKind::Obj { first, len };
                    return Some(obj_idx);
                }
                _ => return None,
            }
        }
    }
}

/// Validates that `input` contains exactly one syntactically valid JSON value (nesting depth
/// `<= 48`) with zero heap allocations.
pub fn is_valid_json_value(input: &str) -> bool {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    if !validate_json_val(input, bytes, &mut pos, 0) {
        return false;
    }
    skip_ws_bytes(bytes, &mut pos);
    pos == bytes.len()
}

fn validate_json_val(input: &str, bytes: &[u8], pos: &mut usize, depth: usize) -> bool {
    if depth > MAX_JSON_DEPTH {
        return false;
    }
    skip_ws_bytes(bytes, pos);
    let Some(&b) = bytes.get(*pos) else {
        return false;
    };
    match b {
        b'"' => validate_json_str(bytes, pos),
        b'{' => {
            *pos += 1;
            skip_ws_bytes(bytes, pos);
            if bytes.get(*pos) == Some(&b'}') {
                *pos += 1;
                return true;
            }
            loop {
                skip_ws_bytes(bytes, pos);
                if !validate_json_str(bytes, pos) {
                    return false;
                }
                skip_ws_bytes(bytes, pos);
                if bytes.get(*pos) != Some(&b':') {
                    return false;
                }
                *pos += 1;
                if !validate_json_val(input, bytes, pos, depth + 1) {
                    return false;
                }
                skip_ws_bytes(bytes, pos);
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
            skip_ws_bytes(bytes, pos);
            if bytes.get(*pos) == Some(&b']') {
                *pos += 1;
                return true;
            }
            loop {
                if !validate_json_val(input, bytes, pos, depth + 1) {
                    return false;
                }
                skip_ws_bytes(bytes, pos);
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
        b'-' | b'0'..=b'9' => {
            let start = *pos;
            if bytes.get(*pos) == Some(&b'-') {
                *pos += 1;
            }
            while let Some(&nb) = bytes.get(*pos) {
                if nb.is_ascii_digit() || matches!(nb, b'.' | b'e' | b'E' | b'+' | b'-') {
                    *pos += 1;
                } else {
                    break;
                }
            }
            input[start..*pos].parse::<f64>().is_ok()
        }
        _ => false,
    }
}

fn validate_json_str(bytes: &[u8], pos: &mut usize) -> bool {
    if bytes.get(*pos) != Some(&b'"') {
        return false;
    }
    *pos += 1;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            *pos += 1;
            return true;
        }
        if b == b'\\' {
            *pos += 1;
            let Some(&esc) = bytes.get(*pos) else {
                return false;
            };
            *pos += 1;
            if esc >= 0x80 {
                return false;
            }
            if esc == b'u' {
                let Some(u1) = parse_hex4_bytes(bytes, pos) else {
                    return false;
                };
                if (0xD800..=0xDBFF).contains(&u1) && bytes.get(*pos..*pos + 2) == Some(b"\\u") {
                    *pos += 2;
                    if parse_hex4_bytes(bytes, pos).is_none() {
                        return false;
                    }
                }
            }
            continue;
        }
        *pos += 1;
    }
    false
}

/// Writes an OpenAI tool-call identifier (`call_{id_prefix}_{idx}`) directly into `out`.
#[inline]
pub fn write_tool_call_id_into(out: &mut String, id_prefix: u64, idx: usize) {
    out.clear();
    out.push_str("call_");
    push_u64_dec(out, id_prefix);
    out.push('_');
    push_u64_dec(out, idx as u64);
}

/// Parses a Qwen4 XML `<function=name><parameter=k>v</parameter></function>` tool-call body,
/// writing compact JSON arguments into `args_json_out` with zero intermediate heap allocations and
/// returning the borrowed function name.
pub fn parse_qwen_xml_tool_call_into<'a>(
    trimmed: &'a str,
    args_json_out: &mut String,
) -> Option<&'a str> {
    let fpos = trimmed.find("<function=")?;
    let after = &trimmed[fpos + 10..];
    let gt = after.find('>')?;
    let name = after[..gt].trim();
    if name.is_empty() {
        return None;
    }
    let end = after.find("</function>").unwrap_or(after.len());
    let mut cursor = &after[gt + 1..end];

    args_json_out.clear();
    args_json_out.push('{');
    let mut first = true;
    while let Some(ppos) = cursor.find("<parameter=") {
        let pafter = &cursor[ppos + 11..];
        let Some(pgt) = pafter.find('>') else {
            break;
        };
        let pkey = pafter[..pgt].trim();
        let val_area = &pafter[pgt + 1..];
        let (raw_val, rest) = if let Some(pend) = val_area.find("</parameter>") {
            (&val_area[..pend], &val_area[pend + 12..])
        } else {
            (val_area, "")
        };
        let val = raw_val.strip_prefix('\n').unwrap_or(raw_val);
        let val = val.strip_suffix('\n').unwrap_or(val);
        if !first {
            args_json_out.push(',');
        }
        first = false;
        args_json_out.push('"');
        push_json_escape_strict(args_json_out, pkey);
        args_json_out.push_str("\":");
        let vt = val.trim();
        let is_typed_json = (vt == "true" || vt == "false" || vt == "null")
            || (((vt.starts_with('{') && vt.ends_with('}'))
                || (vt.starts_with('[') && vt.ends_with(']')))
                && is_valid_json_value(vt))
            || (!vt.is_empty()
                && (vt.starts_with('-') || vt.as_bytes()[0].is_ascii_digit())
                && !(vt.len() > 1 && vt.starts_with('0') && vt.as_bytes()[1].is_ascii_digit())
                && vt.parse::<f64>().is_ok());
        if is_typed_json {
            args_json_out.push_str(vt);
        } else {
            args_json_out.push('"');
            push_json_escape_strict(args_json_out, val);
            args_json_out.push('"');
        }
        cursor = rest;
    }
    args_json_out.push('}');
    Some(name)
}

/// Parses a desktop built-in app alias case-insensitively into its `AppId` index (`0..=10`) with
/// zero heap allocations.
pub fn parse_app_id_index(raw: &str) -> Option<usize> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("chat") || s.eq_ignore_ascii_case("ai") {
        Some(0)
    } else if s.eq_ignore_ascii_case("kiwix")
        || s.eq_ignore_ascii_case("zim")
        || s.eq_ignore_ascii_case("wiki")
    {
        Some(1)
    } else if s.eq_ignore_ascii_case("files")
        || s.eq_ignore_ascii_case("fs")
        || s.eq_ignore_ascii_case("search")
    {
        Some(2)
    } else if s.eq_ignore_ascii_case("editor")
        || s.eq_ignore_ascii_case("code")
        || s.eq_ignore_ascii_case("ide")
        || s.eq_ignore_ascii_case("studio")
    {
        Some(3)
    } else if s.eq_ignore_ascii_case("web") || s.eq_ignore_ascii_case("browser") {
        Some(4)
    } else if s.eq_ignore_ascii_case("models")
        || s.eq_ignore_ascii_case("model")
        || s.eq_ignore_ascii_case("gpu")
    {
        Some(5)
    } else if s.eq_ignore_ascii_case("triage")
        || s.eq_ignore_ascii_case("system")
        || s.eq_ignore_ascii_case("sys")
        || s.eq_ignore_ascii_case("hw")
        || s.eq_ignore_ascii_case("diagnostics")
    {
        Some(6)
    } else if s.eq_ignore_ascii_case("terminal")
        || s.eq_ignore_ascii_case("term")
        || s.eq_ignore_ascii_case("console")
        || s.eq_ignore_ascii_case("script")
    {
        Some(7)
    } else if s.eq_ignore_ascii_case("apps")
        || s.eq_ignore_ascii_case("compose")
        || s.eq_ignore_ascii_case("composeapp")
        || s.eq_ignore_ascii_case("compose_app")
    {
        Some(8)
    } else if s.eq_ignore_ascii_case("guest") || s.eq_ignore_ascii_case("linux") {
        Some(9)
    } else if s.eq_ignore_ascii_case("vr")
        || s.eq_ignore_ascii_case("cranvr")
        || s.eq_ignore_ascii_case("quest")
    {
        Some(10)
    } else {
        None
    }
}

/// Parses a desktop snap-zone alias case-insensitively into its zone index (`0..=6`: Left, Right,
/// Maximize, TopLeft, TopRight, BottomLeft, BottomRight) with zero heap allocations.
pub fn parse_snap_zone_index(raw: &str) -> Option<u8> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("left") || s.eq_ignore_ascii_case("l") {
        Some(0)
    } else if s.eq_ignore_ascii_case("right") || s.eq_ignore_ascii_case("r") {
        Some(1)
    } else if s.eq_ignore_ascii_case("max")
        || s.eq_ignore_ascii_case("maximize")
        || s.eq_ignore_ascii_case("full")
        || s.eq_ignore_ascii_case("top")
    {
        Some(2)
    } else if s.eq_ignore_ascii_case("tl")
        || s.eq_ignore_ascii_case("top_left")
        || s.eq_ignore_ascii_case("topleft")
    {
        Some(3)
    } else if s.eq_ignore_ascii_case("tr")
        || s.eq_ignore_ascii_case("top_right")
        || s.eq_ignore_ascii_case("topright")
    {
        Some(4)
    } else if s.eq_ignore_ascii_case("bl")
        || s.eq_ignore_ascii_case("bottom_left")
        || s.eq_ignore_ascii_case("bottomleft")
    {
        Some(5)
    } else if s.eq_ignore_ascii_case("br")
        || s.eq_ignore_ascii_case("bottom_right")
        || s.eq_ignore_ascii_case("bottomright")
    {
        Some(6)
    } else {
        None
    }
}

/// Computes the parent directory of `path` directly into `out` without `fmt` overhead, matching
/// `desktop::parent_dir` byte-for-byte.
pub fn write_parent_dir_into(out: &mut String, path: &str, vol_kind: Option<&str>) {
    out.clear();
    let trimmed = path.trim().trim_end_matches('/');
    if trimmed.is_empty() || trimmed == "/ram" || trimmed == "/esp0" || trimmed == "/data" {
        out.push_str(path);
        return;
    }
    if matches!(vol_kind, Some("data" | "esp")) && trimmed.matches('/').count() <= 1 {
        out.push_str(trimmed);
        out.push('/');
        return;
    }
    if let Some((vol, rel)) = trimmed.split_once(':') {
        let r = rel.trim_end_matches('/');
        out.push_str(vol);
        out.push(':');
        if r.is_empty() {
            out.push('/');
            return;
        }
        match r.rfind('/') {
            Some(0) | None => out.push('/'),
            Some(i) => out.push_str(&r[..i]),
        }
        return;
    }
    if vol_kind == Some("ntfs") && trimmed.matches('/').count() <= 1 {
        out.push_str(trimmed);
        out.push('/');
        return;
    }
    match trimmed.rfind('/') {
        Some(0) | None => out.push('/'),
        Some(i) => out.push_str(&trimmed[..i]),
    }
}

/// Copies up to `max_lines` lines from `src` joined by `'\n'` directly into `out` (zero
/// intermediate `Vec`), returning the number of lines written.
pub fn load_limited_lines_into(out: &mut String, src: &str, max_lines: usize) -> usize {
    out.clear();
    let mut count = 0usize;
    for line in src.lines().take(max_lines) {
        if count > 0 {
            out.push('\n');
        }
        out.push_str(line);
        count += 1;
    }
    count
}

/// Formats the Code Studio line-count status (`"{count} lines (x86|script)"`) directly into `out`.
#[inline]
pub fn write_editor_status_into(out: &mut String, line_count: usize, is_asm: bool) {
    out.clear();
    push_u64_dec(out, line_count as u64);
    out.push_str(if is_asm {
        " lines (x86)"
    } else {
        " lines (script)"
    });
}

/// Returns the largest UTF-8 prefix of `text` containing at most `max_chars` Unicode scalar values.
#[inline]
pub fn truncate_utf8_chars_slice(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

/// Truncates `text` in-place to at most `max_chars` Unicode scalar values with zero allocation.
#[inline]
pub fn truncate_utf8_chars_in_place(text: &mut String, max_chars: usize) {
    let keep = truncate_utf8_chars_slice(text, max_chars).len();
    text.truncate(keep);
}

/// Appends one `ls` terminal line (`[DIR]  name/\n` or `[FILE] name (size B)\n`) into `out`.
#[inline]
pub fn write_terminal_ls_entry_into(out: &mut String, name: &str, is_dir: bool, size: u64) {
    if is_dir {
        out.push_str("[DIR]  ");
        out.push_str(name);
        out.push_str("/\n");
    } else {
        out.push_str("[FILE] ");
        out.push_str(name);
        out.push_str(" (");
        push_u64_dec(out, size);
        out.push_str(" B)\n");
    }
}

/// Appends lowercase hexadecimal with `0x` prefix (`{val:#x}`) directly into `out`.
#[inline]
pub fn push_u64_hex_prefixed(out: &mut String, mut val: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    while val > 0 {
        i -= 1;
        buf[i] = HEX[(val & 0xF) as usize];
        val >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

/// Formats the Ring-3 sandbox success banner (`Ring-3 W^X OK: RAX={rax} ({rax:#x}) in {ns} ns`)
/// directly into `out`.
#[inline]
pub fn write_ring3_ok_into(out: &mut String, rax: u64, elapsed_ns: u64) {
    out.clear();
    out.push_str("Ring-3 W^X OK: RAX=");
    push_u64_dec(out, rax);
    out.push_str(" (");
    push_u64_hex_prefixed(out, rax);
    out.push_str(") in ");
    push_u64_dec(out, elapsed_ns);
    out.push_str(" ns");
}

/// Owner tag kind for a visible [`ScreenControl`] surface in `cranpose_host`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlOwnerKind<'a> {
    /// Guest V2 host window (`guest:<id>`).
    Guest(u64),
    /// Packaged native application surface (`app:<surface>`).
    App(u64),
    /// Built-in desktop app window (`desktop:<dock_label_lower>`).
    Desktop(&'a str),
    /// Primary shell surface (`shell`).
    Shell,
}

/// Formats a `ScreenControl` owner string directly into `out` without `fmt` overhead.
#[inline]
pub fn write_control_owner_into(out: &mut String, owner: ControlOwnerKind<'_>) {
    out.clear();
    match owner {
        ControlOwnerKind::Guest(id) => {
            out.push_str("guest:");
            push_u64_dec(out, id);
        }
        ControlOwnerKind::App(surface) => {
            out.push_str("app:");
            push_u64_dec(out, surface);
        }
        ControlOwnerKind::Desktop(app_lower) => {
            out.push_str("desktop:");
            out.push_str(app_lower);
        }
        ControlOwnerKind::Shell => out.push_str("shell"),
    }
}

/// Reply message variant for `desktop_bridge::dispatch_catalog_action`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CatalogReply<'a> {
    /// Native app opened (`Opened <title>`).
    Opened(&'a str),
    /// Native app closed (`Closed <title>`).
    Closed(&'a str),
    /// Container launched with saved home (`Starting <label> (Saved)`).
    StartingSaved(&'a str),
    /// Container launched with temporary home (`Starting <label> (Temporary)`).
    StartingTemporary(&'a str),
    /// Switched desktop workspace (`Switched to workspace <1-based>`).
    SwitchedWorkspace(u8),
}

/// Formats a `desktop_bridge` catalog action reply directly into `out` without `fmt` overhead.
#[inline]
pub fn write_catalog_action_reply_into(out: &mut String, reply: CatalogReply<'_>) {
    out.clear();
    match reply {
        CatalogReply::Opened(title) => {
            out.push_str("Opened ");
            out.push_str(title);
        }
        CatalogReply::Closed(title) => {
            out.push_str("Closed ");
            out.push_str(title);
        }
        CatalogReply::StartingSaved(label) => {
            out.push_str("Starting ");
            out.push_str(label);
            out.push_str(" (Saved)");
        }
        CatalogReply::StartingTemporary(label) => {
            out.push_str("Starting ");
            out.push_str(label);
            out.push_str(" (Temporary)");
        }
        CatalogReply::SwitchedWorkspace(ws) => {
            out.push_str("Switched to workspace ");
            push_u64_dec(out, u64::from(ws.min(1)) + 1);
        }
    }
}

/// Parses a canonical `"linux:<idx>"` subject ID (rejecting leading zeroes and signs to match
/// `push_linux_catalog_id(idx) == subject` exactly).
pub fn parse_canonical_linux_subject(subject: &str) -> Option<usize> {
    let idx_str = subject.strip_prefix("linux:")?;
    if idx_str.is_empty()
        || (idx_str.len() > 1 && idx_str.starts_with('0'))
        || !idx_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    idx_str.parse::<usize>().ok()
}

/// Minimal live-surface projection for zero-allocation container action resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveContainerView {
    /// Catalog entry index owning this live surface, if mapped.
    pub app_index: Option<usize>,
    /// Live surface binding identifier.
    pub binding: Binding,
}

/// Resolves a `cranos.open`, `cranos.open_temp`, `cranos.focus`, or `cranos.close` container
/// action directly against live entries/surfaces without materializing a temporary
/// `Vec<CatalogItem>`, matching [`CatalogItem::resolve_container_action`] identically.
pub fn resolve_container_action_direct(
    action: &str,
    subject: &str,
    entry_count: usize,
    live_surfaces: &[LiveContainerView],
    is_saved_available: impl Fn(usize) -> bool,
) -> Result<ContainerCommand, BridgeStatus> {
    match action {
        "cranos.open" => {
            let idx = parse_canonical_linux_subject(subject).ok_or(BridgeStatus::Invalid)?;
            if idx >= entry_count {
                return Err(BridgeStatus::Invalid);
            }
            if !is_saved_available(idx) {
                return Err(BridgeStatus::Denied);
            }
            Ok(ContainerCommand::LaunchSaved(idx))
        }
        "cranos.open_temp" => {
            let idx = parse_canonical_linux_subject(subject).ok_or(BridgeStatus::Invalid)?;
            if idx >= entry_count {
                return Err(BridgeStatus::Invalid);
            }
            Ok(ContainerCommand::LaunchTemporary(idx))
        }
        "cranos.focus" => {
            let binding =
                CatalogItem::parse_binding_subject(subject).ok_or(BridgeStatus::Invalid)?;
            let live = live_surfaces
                .iter()
                .any(|s| s.binding == binding && s.app_index.is_some_and(|i| i < entry_count));
            if !live {
                return Err(BridgeStatus::StaleWindow);
            }
            Ok(ContainerCommand::Focus(binding))
        }
        "cranos.close" => {
            let binding =
                CatalogItem::parse_binding_subject(subject).ok_or(BridgeStatus::Invalid)?;
            let live = live_surfaces
                .iter()
                .any(|s| s.binding == binding && s.app_index.is_some_and(|i| i < entry_count));
            if !live {
                return Err(BridgeStatus::StaleWindow);
            }
            Ok(ContainerCommand::Stop(binding))
        }
        _ => Err(BridgeStatus::Invalid),
    }
}

/// Clamps a logical workspace window rectangle onto display pixels (`disp_w x disp_h`) with a
/// top bar offset `y_offset`, returning `None` when the clamped area is empty.
#[inline]
pub fn clamp_window_rect_px(
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    y_offset: f32,
    disp_w: u32,
    disp_h: u32,
) -> Option<DisplayRectPx> {
    if disp_w == 0 || disp_h == 0 {
        return None;
    }
    let px = (x.max(0.0) as u32).min(disp_w.saturating_sub(1));
    let py = ((y + y_offset).max(0.0) as u32).min(disp_h.saturating_sub(1));
    let pw = (w.max(0.0) as u32).min(disp_w.saturating_sub(px));
    let ph = (h.max(0.0) as u32).min(disp_h.saturating_sub(py));
    if pw == 0 || ph == 0 {
        None
    } else {
        Some(DisplayRectPx {
            x: px,
            y: py,
            width: pw,
            height: ph,
        })
    }
}

/// Inline capacity of [`WindowDescRefBuf`] before spilling to the heap.
pub const INLINE_WINDOW_DESC_REFS: usize = 32;

/// Stack-first buffer of borrowed [`WindowDescriptorRef`] entries for zero-allocation 60 Hz
/// desktop-bridge window synchronization.
pub struct WindowDescRefBuf<'a> {
    inline: [WindowDescriptorRef<'a>; INLINE_WINDOW_DESC_REFS],
    inline_len: usize,
    spill: Vec<WindowDescriptorRef<'a>>,
}

impl<'a> WindowDescRefBuf<'a> {
    const EMPTY: WindowDescriptorRef<'static> = WindowDescriptorRef {
        identity: WindowIdentity::Native {
            app_index: 0,
            open_gen: 0,
        },
        title: "",
        owner: "",
        bounds: DisplayRectPx {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        },
        isolated_surface: false,
    };

    /// Creates an empty stack-backed descriptor buffer with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [Self::EMPTY; INLINE_WINDOW_DESC_REFS],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Pushes one borrowed window descriptor, spilling to the heap only past inline capacity.
    #[inline]
    pub fn push(&mut self, desc: WindowDescriptorRef<'a>) {
        if self.spill.is_empty() && self.inline_len < INLINE_WINDOW_DESC_REFS {
            self.inline[self.inline_len] = desc;
            self.inline_len += 1;
            return;
        }
        if self.spill.is_empty() {
            self.spill.reserve(self.inline_len + 8);
            self.spill
                .extend_from_slice(&self.inline[..self.inline_len]);
        }
        self.spill.push(desc);
    }

    /// Returns the populated front-to-back descriptor slice.
    #[inline]
    pub fn as_slice(&self) -> &[WindowDescriptorRef<'a>] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            self.spill.as_slice()
        }
    }
}

impl Default for WindowDescRefBuf<'_> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}
