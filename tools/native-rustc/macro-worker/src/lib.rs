// One request per address space. Only the worker links the proc-macro client.
#![feature(proc_macro_internals)]
#![allow(internal_features)]

extern crate proc_macro as rustc_proc_macro;
extern crate self as intern;

use rustc_proc_macro::bridge::{client::Client, server::SAME_THREAD};
use std::fmt::{self, Write};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

// The builder supplies the pinned Rust lexer and rust-analyzer SpanId server.
include!(env!("CRANOS_MACRO_MODULES"));
use server_impl::token_id::{SpanId, SpanIdServer};
use token_stream::TokenStream;

// The process handles a single expansion. It needs no global symbol cache.
// Common Rust keywords and primitive tokens resolve to static `&'static str`
// slots with zero heap allocations and zero atomic refcount updates.
#[derive(Clone)]
enum SymbolRepr {
    Static(&'static str),
    Owned(Arc<str>),
}

// Interned identifier symbol used by the pinned proc-macro token stream server.
#[derive(Clone)]
pub struct Symbol(SymbolRepr);

fn static_symbol(s: &str) -> Option<&'static str> {
    Some(match s {
        "pub" => "pub",
        "fn" => "fn",
        "struct" => "struct",
        "enum" => "enum",
        "impl" => "impl",
        "trait" => "trait",
        "let" => "let",
        "mut" => "mut",
        "const" => "const",
        "static" => "static",
        "use" => "use",
        "mod" => "mod",
        "type" => "type",
        "where" => "where",
        "if" => "if",
        "else" => "else",
        "match" => "match",
        "for" => "for",
        "in" => "in",
        "while" => "while",
        "loop" => "loop",
        "return" => "return",
        "break" => "break",
        "continue" => "continue",
        "as" => "as",
        "ref" => "ref",
        "self" => "self",
        "Self" => "Self",
        "super" => "super",
        "crate" => "crate",
        "true" => "true",
        "false" => "false",
        "unsafe" => "unsafe",
        "extern" => "extern",
        "dyn" => "dyn",
        "async" => "async",
        "await" => "await",
        "move" => "move",
        "str" => "str",
        "bool" => "bool",
        "u8" => "u8",
        "u16" => "u16",
        "u32" => "u32",
        "u64" => "u64",
        "usize" => "usize",
        "i8" => "i8",
        "i16" => "i16",
        "i32" => "i32",
        "i64" => "i64",
        "isize" => "isize",
        "f32" => "f32",
        "f64" => "f64",
        "Option" => "Option",
        "Result" => "Result",
        "Some" => "Some",
        "None" => "None",
        "Ok" => "Ok",
        "Err" => "Err",
        "Vec" => "Vec",
        "String" => "String",
        _ => return None,
    })
}

impl Symbol {
    fn intern(s: &str) -> Self {
        if let Some(static_str) = static_symbol(s) {
            Self(SymbolRepr::Static(static_str))
        } else {
            Self(SymbolRepr::Owned(Arc::from(s)))
        }
    }
    fn as_str(&self) -> &str {
        match &self.0 {
            SymbolRepr::Static(s) => s,
            SymbolRepr::Owned(s) => s,
        }
    }
}
impl PartialEq for Symbol {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}
impl Eq for Symbol {}
impl Hash for Symbol {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}
impl fmt::Debug for Symbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Symbol").field(&self.as_str()).finish()
    }
}
impl fmt::Display for Symbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// Maximum accepted proc-macro wire request length in bytes.
pub const MAX_REQUEST: usize = 512 * 1024;
// Maximum accepted proc-macro reply body length in bytes.
pub const MAX_REPLY: usize = 4000 * 1024;

// Framed proc-macro reply separated into a stack-allocated header and body buffer so callers
// can stream both directly without allocating a duplicate full-body string.
pub struct ExpandedParts {
    header: [u8; 24],
    header_len: usize,
    body: String,
}

impl ExpandedParts {
    // Returns the framed protocol header bytes (`"CRNMAC1\n<len>\n"` or `"CRNMAC2\n<len>\n"`).
    pub fn header_bytes(&self) -> &[u8] {
        &self.header[..self.header_len]
    }

    // Returns the serialized reply payload bytes.
    pub fn body_bytes(&self) -> &[u8] {
        self.body.as_bytes()
    }

    // Combines the header and body into a single owned `String`.
    pub fn into_string(self) -> String {
        let mut combined = String::with_capacity(self.header_len + self.body.len());
        if let Ok(hdr) = core::str::from_utf8(self.header_bytes()) {
            combined.push_str(hdr);
        }
        combined.push_str(&self.body);
        combined
    }
}

fn format_usize_dec(mut n: usize, buf: &mut [u8; 20]) -> &[u8] {
    let mut idx = buf.len();
    loop {
        idx -= 1;
        buf[idx] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    &buf[idx..]
}

struct Output<'a>(&'a mut String);

impl<'a> Output<'a> {
    #[inline]
    fn new(buf: &'a mut String, min_cap: usize) -> Self {
        buf.clear();
        let target_cap = min_cap.min(MAX_REPLY);
        if buf.capacity() < target_cap {
            buf.reserve(target_cap - buf.capacity());
        }
        Self(buf)
    }

    #[inline]
    fn check_append(&self, extra: usize) -> Result<(), &'static str> {
        if extra > MAX_REPLY - self.0.len() {
            return Err("reply too large");
        }
        Ok(())
    }

    #[inline]
    fn push_str(&mut self, s: &str) -> Result<(), &'static str> {
        self.check_append(s.len())?;
        self.0.push_str(s);
        Ok(())
    }

    #[inline]
    fn push_ascii_bytes(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        let s = core::str::from_utf8(bytes).map_err(|_| "reply too large")?;
        self.push_str(s)
    }

    #[inline]
    fn push_usize_ln(&mut self, n: usize) -> Result<(), &'static str> {
        let mut buf = [0u8; 21];
        let mut idx = 20;
        let mut val = n;
        loop {
            idx -= 1;
            buf[idx] = b'0' + (val % 10) as u8;
            val /= 10;
            if val == 0 {
                break;
            }
        }
        buf[20] = b'\n';
        self.push_ascii_bytes(&buf[idx..])
    }
}

impl Write for Output<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if s.len() > MAX_REPLY - self.0.len() {
            return Err(fmt::Error);
        }
        self.0.push_str(s);
        Ok(())
    }
}

fn format_reply_header(v2: bool, body_len: usize) -> ([u8; 24], usize) {
    let mut header = [0u8; 24];
    let prefix = if v2 { b"CRNMAC2\n" } else { b"CRNMAC1\n" };
    header[..prefix.len()].copy_from_slice(prefix);
    let mut pos = prefix.len();
    let mut digits_buf = [0u8; 20];
    let digits = format_usize_dec(body_len, &mut digits_buf);
    header[pos..pos + digits.len()].copy_from_slice(digits);
    pos += digits.len();
    header[pos] = b'\n';
    pos += 1;
    (header, pos)
}

fn resolve_slot(name: &str, slots: &[(&str, bool)]) -> Result<usize, &'static str> {
    if let Some(digits) = name.strip_prefix('#') {
        if digits.is_empty()
            || digits.len() > 4
            || !digits.bytes().all(|b| b.is_ascii_digit())
            || (digits.len() > 1 && digits.starts_with('0'))
        {
            return Err("invalid macro slot");
        }
        let idx = digits.parse::<usize>().map_err(|_| "invalid macro slot")?;
        if idx < slots.len() {
            Ok(idx)
        } else {
            Err("unknown macro")
        }
    } else {
        slots
            .iter()
            .position(|&(n, _)| n == name)
            .ok_or("unknown macro")
    }
}

const SPAN_CALL_SITE: u32 = 1;
const SPAN_DEF_SITE: u32 = 2;
const SPAN_MIXED_SITE: u32 = 3;
const SPAN_CALLER: u32 = 4;

fn span_code(span: SpanId) -> u8 {
    match span.0 {
        1..=4 => span.0 as u8,
        _ => SPAN_CALL_SITE as u8,
    }
}

#[inline]
fn write_usize_buf(n: usize, dst: &mut [u8], pos: &mut usize) {
    let mut tmp = [0u8; 20];
    let digits = format_usize_dec(n, &mut tmp);
    dst[*pos..*pos + digits.len()].copy_from_slice(digits);
    *pos += digits.len();
}

fn encode_v2_items(stream: &TokenStream<SpanId>, out: &mut Output<'_>) -> Result<(), &'static str> {
    let mut rec = [0u8; 80];
    for tt in stream.iter() {
        match tt {
            bridge::TokenTree::Group(g) => {
                let delim = match g.delimiter {
                    rustc_proc_macro::Delimiter::Parenthesis => b'0',
                    rustc_proc_macro::Delimiter::Brace => b'1',
                    rustc_proc_macro::Delimiter::Bracket => b'2',
                    rustc_proc_macro::Delimiter::None => b'3',
                };
                rec[0] = b'G';
                rec[1] = b' ';
                rec[2] = delim;
                rec[3] = b' ';
                rec[4] = b'0' + span_code(g.span.open);
                rec[5] = b' ';
                rec[6] = b'0' + span_code(g.span.close);
                rec[7] = b' ';
                let mut pos = 8usize;
                match &g.stream {
                    Some(inner) => {
                        write_usize_buf(inner.len(), &mut rec, &mut pos);
                        rec[pos] = b'\n';
                        pos += 1;
                        out.push_ascii_bytes(&rec[..pos])?;
                        encode_v2_items(inner, out)?;
                    }
                    None => {
                        rec[8] = b'0';
                        rec[9] = b'\n';
                        out.push_ascii_bytes(&rec[..10])?;
                    }
                }
            }
            bridge::TokenTree::Ident(id) => {
                let sp = b'0' + span_code(id.span);
                let kind = match id.kind {
                    bridge::IdentKind::Normal => b'0',
                    bridge::IdentKind::Raw => b'1',
                    bridge::IdentKind::ForcedKeyword => b'2',
                };
                let sym = id.sym.as_str();
                rec[0] = b'I';
                rec[1] = b' ';
                rec[2] = sp;
                rec[3] = b' ';
                rec[4] = kind;
                rec[5] = b' ';
                let mut pos = 6usize;
                write_usize_buf(sym.len(), &mut rec, &mut pos);
                rec[pos] = b'\n';
                pos += 1;
                out.check_append(pos + sym.len() + 1)?;
                out.0
                    .push_str(core::str::from_utf8(&rec[..pos]).map_err(|_| "reply too large")?);
                out.0.push_str(sym);
                out.0.push('\n');
            }
            bridge::TokenTree::Punct(p) => {
                rec[0] = b'P';
                rec[1] = b' ';
                rec[2] = b'0' + span_code(p.span);
                rec[3] = b' ';
                let mut pos = 4usize;
                write_usize_buf(usize::from(p.ch), &mut rec, &mut pos);
                rec[pos] = b' ';
                rec[pos + 1] = b'0' + u8::from(p.joint);
                rec[pos + 2] = b'\n';
                pos += 3;
                out.push_ascii_bytes(&rec[..pos])?;
            }
            bridge::TokenTree::Literal(lit) => {
                let sp = b'0' + span_code(lit.span);
                let (kind_tag, hashes) = match lit.kind {
                    bridge::LitKind::Byte => (b'0', 0u8),
                    bridge::LitKind::Char => (b'1', 0),
                    bridge::LitKind::Integer => (b'2', 0),
                    bridge::LitKind::Float => (b'3', 0),
                    bridge::LitKind::Str => (b'4', 0),
                    bridge::LitKind::StrRaw(n) => (b'5', n),
                    bridge::LitKind::ByteStr => (b'6', 0),
                    bridge::LitKind::ByteStrRaw(n) => (b'7', n),
                    bridge::LitKind::CStr => (b'8', 0),
                    bridge::LitKind::CStrRaw(n) => (b'9', n),
                    bridge::LitKind::ErrWithGuar => return Err("error literal"),
                };
                let sym = lit.symbol.as_str();
                let suf = lit.suffix.as_ref().map_or("", Symbol::as_str);
                rec[0] = b'L';
                rec[1] = b' ';
                rec[2] = sp;
                rec[3] = b' ';
                rec[4] = kind_tag;
                rec[5] = b' ';
                let mut pos = 6usize;
                write_usize_buf(usize::from(hashes), &mut rec, &mut pos);
                rec[pos] = b' ';
                pos += 1;
                write_usize_buf(sym.len(), &mut rec, &mut pos);
                rec[pos] = b' ';
                pos += 1;
                write_usize_buf(suf.len(), &mut rec, &mut pos);
                rec[pos] = b'\n';
                pos += 1;
                out.check_append(pos + sym.len() + suf.len() + 1)?;
                out.0
                    .push_str(core::str::from_utf8(&rec[..pos]).map_err(|_| "reply too large")?);
                out.0.push_str(sym);
                out.0.push_str(suf);
                out.0.push('\n');
            }
        }
    }
    Ok(())
}

// Executes one proc-macro expansion request, writing the serialized body into `out_body`
// (reusing any existing heap capacity) and returning `(header_bytes, header_len)`.
pub fn expand_parts_into(
    request: &[u8],
    slots: &[(&str, bool)],
    clients: &[Client],
    out_body: &mut String,
) -> Result<([u8; 24], usize), &'static str> {
    if request.len() > MAX_REQUEST || slots.len() != clients.len() {
        return Err("invalid request or registry");
    }
    let request = str::from_utf8(request).map_err(|_| "invalid UTF-8")?;
    let (v2, request) = if let Some(rest) = request.strip_prefix("CRNMAC2\n") {
        (true, rest)
    } else if let Some(rest) = request.strip_prefix("CRNMAC1\n") {
        (false, rest)
    } else {
        return Err("invalid protocol");
    };
    let (name, body) = request.split_once('\n').ok_or("missing name")?;
    let (count, body) = body.split_once('\n').ok_or("missing length")?;
    if count.is_empty()
        || count.len() > 7
        || !count.bytes().all(|b| b.is_ascii_digit())
        || (count.len() > 1 && count.starts_with('0'))
    {
        return Err("invalid length");
    }
    let count = count.parse::<usize>().map_err(|_| "invalid length")?;
    let (attr, input) = body
        .split_at_checked(count)
        .ok_or("invalid attribute length")?;
    let i = resolve_slot(name, slots)?;
    let server = SpanIdServer {
        call_site: SpanId(SPAN_CALL_SITE),
        def_site: SpanId(SPAN_DEF_SITE),
        mixed_site: SpanId(SPAN_MIXED_SITE),
    };
    let input_span = SpanId(if v2 { SPAN_CALLER } else { SPAN_CALL_SITE });
    let parse = |s| TokenStream::from_str(s, input_span).map_err(|_| "invalid tokens");
    let stream = if slots[i].1 {
        clients[i].run2(&SAME_THREAD, server, parse(attr)?, parse(input)?, false)
    } else {
        if !attr.is_empty() {
            return Err("unexpected attributes");
        }
        clients[i].run1(&SAME_THREAD, server, parse(input)?, false)
    }
    .map_err(|_| "macro panic")?;
    if v2 {
        let cap = stream.len().saturating_mul(24).saturating_add(32).max(256);
        let mut out = Output::new(out_body, cap);
        out.push_usize_ln(stream.len())?;
        encode_v2_items(&stream, &mut out)?;
    } else {
        let cap = request.len().max(256);
        let mut out = Output::new(out_body, cap);
        write!(out, "{stream}").map_err(|_| "reply too large")?;
    }
    Ok(format_reply_header(v2, out_body.len()))
}

// Executes one proc-macro expansion request and returns its header and payload parts separately
// so the standalone worker can stream both without copying up to `MAX_REPLY` bytes.
pub fn expand_parts(
    request: &[u8],
    slots: &[(&str, bool)],
    clients: &[Client],
) -> Result<ExpandedParts, &'static str> {
    let mut body = String::new();
    let (header, header_len) = expand_parts_into(request, slots, clients, &mut body)?;
    Ok(ExpandedParts {
        header,
        header_len,
        body,
    })
}

// Executes one proc-macro expansion request and returns the framed wire reply as a `String`.
pub fn expand(
    request: &[u8],
    slots: &[(&str, bool)],
    clients: &[Client],
) -> Result<String, &'static str> {
    expand_parts(request, slots, clients).map(ExpandedParts::into_string)
}
