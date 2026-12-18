//! One request per address space. Only the worker links the proc-macro client.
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

pub const MAX_REQUEST: usize = 512 * 1024;
pub const MAX_REPLY: usize = 4000 * 1024;

struct Output(String);
impl Write for Output {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if s.len() > MAX_REPLY - self.0.len() {
            return Err(fmt::Error);
        }
        self.0.push_str(s);
        Ok(())
    }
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
                    rustc_proc_macro::Delimiter::Parenthesis => 0u8,
                    rustc_proc_macro::Delimiter::Brace => 1,
                    rustc_proc_macro::Delimiter::Bracket => 2,
                    rustc_proc_macro::Delimiter::None => 3,
                };
                let open = span_code(g.span.open);
                let close = span_code(g.span.close);
                match &g.stream {
                    Some(inner) => {
                        writeln!(out, "G {delim} {open} {close} {}", inner.len())
                            .map_err(|_| "reply too large")?;
                        encode_v2_items(inner, out)?;
                    }
                    None => {
                        writeln!(out, "G {delim} {open} {close} 0")
                            .map_err(|_| "reply too large")?;
                    }
                }
            }
            bridge::TokenTree::Ident(id) => {
                let sp = span_code(id.span);
                let kind = match id.kind {
                    bridge::IdentKind::Normal => 0u8,
                    bridge::IdentKind::Raw => 1,
                    bridge::IdentKind::ForcedKeyword => 2,
                };
                let sym = id.sym.as_str();
                writeln!(out, "I {sp} {kind} {}\n{sym}", sym.len())
                    .map_err(|_| "reply too large")?;
            }
            bridge::TokenTree::Punct(p) => {
                let sp = span_code(p.span);
                let joint = u8::from(p.joint);
                writeln!(out, "P {sp} {} {joint}", p.ch).map_err(|_| "reply too large")?;
            }
            bridge::TokenTree::Literal(lit) => {
                let sp = span_code(lit.span);
                let (kind_tag, hashes) = match lit.kind {
                    bridge::LitKind::Byte => (0u8, 0u8),
                    bridge::LitKind::Char => (1, 0),
                    bridge::LitKind::Integer => (2, 0),
                    bridge::LitKind::Float => (3, 0),
                    bridge::LitKind::Str => (4, 0),
                    bridge::LitKind::StrRaw(n) => (5, n),
                    bridge::LitKind::ByteStr => (6, 0),
                    bridge::LitKind::ByteStrRaw(n) => (7, n),
                    bridge::LitKind::CStr => (8, 0),
                    bridge::LitKind::CStrRaw(n) => (9, n),
                    bridge::LitKind::ErrWithGuar => return Err("error literal"),
                };
                let sym = lit.symbol.as_str();
                let suf = lit.suffix.as_ref().map_or("", Symbol::as_str);
                writeln!(
                    out,
                    "L {sp} {kind_tag} {hashes} {} {}\n{sym}{suf}",
                    sym.len(),
                    suf.len()
                )
                .map_err(|_| "reply too large")?;
            }
        }
    }
    Ok(())
}

pub fn expand(
    request: &[u8],
    slots: &[(&str, bool)],
    clients: &[Client],
) -> Result<String, &'static str> {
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
    let mut out = Output(String::new());
    if v2 {
        writeln!(out, "{}", stream.len()).map_err(|_| "reply too large")?;
        encode_v2_items(&stream, &mut out)?;
        Ok(format!("CRNMAC2\n{}\n{}", out.0.len(), out.0))
    } else {
        write!(out, "{stream}").map_err(|_| "reply too large")?;
        Ok(format!("CRNMAC1\n{}\n{}", out.0.len(), out.0))
    }
}
