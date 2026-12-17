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

pub fn expand(
    request: &[u8],
    slots: &[(&str, bool)],
    clients: &[Client],
) -> Result<String, &'static str> {
    if request.len() > MAX_REQUEST || slots.len() != clients.len() {
        return Err("invalid request or registry");
    }
    let request = str::from_utf8(request).map_err(|_| "invalid UTF-8")?;
    let request = request
        .strip_prefix("CRNMAC1\n")
        .ok_or("invalid protocol")?;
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
        call_site: SpanId(1),
        def_site: SpanId(2),
        mixed_site: SpanId(3),
    };
    let parse = |s| TokenStream::from_str(s, SpanId(1)).map_err(|_| "invalid tokens");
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
    write!(out, "{stream}").map_err(|_| "reply too large")?;
    Ok(format!("CRNMAC1\n{}\n{}", out.0.len(), out.0))
}
