// One request per address space. Only the worker links the proc-macro client.
#![feature(proc_macro_internals)]
#![allow(internal_features)]

extern crate proc_macro as rustc_proc_macro;
extern crate self as intern;

use rustc_proc_macro::bridge::{client::Client, server::SAME_THREAD};
use std::fmt::{self, Write};
use std::sync::Arc;

// The builder supplies the pinned Rust lexer and rust-analyzer SpanId server.
include!(env!("CRANOS_MACRO_MODULES"));
use server_impl::token_id::{SpanId, SpanIdServer};
use token_stream::TokenStream;

// The process handles a single expansion. It needs no global symbol cache.
// Interned identifier symbol used by the pinned proc-macro token stream server.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Symbol(Arc<str>);
impl Symbol {
    fn intern(s: &str) -> Self {
        Self(Arc::from(s))
    }
    fn as_str(&self) -> &str {
        &self.0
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

struct Output(String);

impl Output {
    #[inline]
    fn with_capacity(cap: usize) -> Self {
        Self(String::with_capacity(cap.min(MAX_REPLY)))
    }

    #[inline]
    fn push_str(&mut self, s: &str) -> Result<(), &'static str> {
        if s.len() > MAX_REPLY - self.0.len() {
            return Err("reply too large");
        }
        self.0.push_str(s);
        Ok(())
    }

    #[inline]
    fn push_ascii(&mut self, b: u8) -> Result<(), &'static str> {
        if 1 > MAX_REPLY - self.0.len() {
            return Err("reply too large");
        }
        self.0.push(b as char);
        Ok(())
    }

    #[inline]
    fn push_char(&mut self, c: char) -> Result<(), &'static str> {
        if c.len_utf8() > MAX_REPLY - self.0.len() {
            return Err("reply too large");
        }
        self.0.push(c);
        Ok(())
    }

    #[inline]
    fn push_usize(&mut self, mut n: usize) -> Result<(), &'static str> {
        let mut buf = [0u8; 20];
        let mut idx = buf.len();
        loop {
            idx -= 1;
            buf[idx] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        let s = core::str::from_utf8(&buf[idx..]).map_err(|_| "reply too large")?;
        self.push_str(s)
    }
}

impl Write for Output {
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
    let mut digits = [0u8; 20];
    let mut d = digits.len();
    let mut n = body_len;
    loop {
        d -= 1;
        digits[d] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let dlen = digits.len() - d;
    header[pos..pos + dlen].copy_from_slice(&digits[d..]);
    pos += dlen;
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

fn encode_v2_items(stream: &TokenStream<SpanId>, out: &mut Output) -> Result<(), &'static str> {
    for tt in stream.iter() {
        match tt {
            bridge::TokenTree::Group(g) => {
                let delim = match g.delimiter {
                    rustc_proc_macro::Delimiter::Parenthesis => b'0',
                    rustc_proc_macro::Delimiter::Brace => b'1',
                    rustc_proc_macro::Delimiter::Bracket => b'2',
                    rustc_proc_macro::Delimiter::None => b'3',
                };
                let open = b'0' + span_code(g.span.open);
                let close = b'0' + span_code(g.span.close);
                let hdr = [b'G', b' ', delim, b' ', open, b' ', close, b' '];
                out.push_str(core::str::from_utf8(&hdr).map_err(|_| "reply too large")?)?;
                match &g.stream {
                    Some(inner) => {
                        out.push_usize(inner.len())?;
                        out.push_ascii(b'\n')?;
                        encode_v2_items(inner, out)?;
                    }
                    None => {
                        out.push_str("0\n")?;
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
                let hdr = [b'I', b' ', sp, b' ', kind, b' '];
                out.push_str(core::str::from_utf8(&hdr).map_err(|_| "reply too large")?)?;
                out.push_usize(sym.len())?;
                out.push_ascii(b'\n')?;
                out.push_str(sym)?;
                out.push_ascii(b'\n')?;
            }
            bridge::TokenTree::Punct(p) => {
                let sp = b'0' + span_code(p.span);
                let joint = b'0' + u8::from(p.joint);
                let hdr = [b'P', b' ', sp, b' '];
                out.push_str(core::str::from_utf8(&hdr).map_err(|_| "reply too large")?)?;
                out.push_char(p.ch)?;
                let tail = [b' ', joint, b'\n'];
                out.push_str(core::str::from_utf8(&tail).map_err(|_| "reply too large")?)?;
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
                let hdr = [b'L', b' ', sp, b' ', kind_tag, b' '];
                out.push_str(core::str::from_utf8(&hdr).map_err(|_| "reply too large")?)?;
                out.push_usize(usize::from(hashes))?;
                out.push_ascii(b' ')?;
                out.push_usize(sym.len())?;
                out.push_ascii(b' ')?;
                out.push_usize(suf.len())?;
                out.push_ascii(b'\n')?;
                out.push_str(sym)?;
                out.push_str(suf)?;
                out.push_ascii(b'\n')?;
            }
        }
    }
    Ok(())
}

// Executes one proc-macro expansion request and returns its header and payload parts separately
// so the standalone worker can stream both without copying up to `MAX_REPLY` bytes.
pub fn expand_parts(
    request: &[u8],
    slots: &[(&str, bool)],
    clients: &[Client],
) -> Result<ExpandedParts, &'static str> {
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
    let mut out = if v2 {
        let cap = stream.len().saturating_mul(24).saturating_add(32).max(256);
        let mut out = Output::with_capacity(cap);
        out.push_usize(stream.len())?;
        out.push_ascii(b'\n')?;
        encode_v2_items(&stream, &mut out)?;
        out
    } else {
        let cap = request.len().max(256);
        let mut out = Output::with_capacity(cap);
        write!(out, "{stream}").map_err(|_| "reply too large")?;
        out
    };
    let (header, header_len) = format_reply_header(v2, out.0.len());
    Ok(ExpandedParts {
        header,
        header_len,
        body: core::mem::take(&mut out.0),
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
