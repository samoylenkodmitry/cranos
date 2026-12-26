//! Pure-safe, zero-allocation hot-path helpers for `cranos-kernel`'s auxiliary subsystems:
//! HTML-to-Markdown conversion, tag stripping, attribute extraction, URL percent-encoding,
//! ADB `sync:` framing + status JSON, Ring-3 worker status/env/cwd formatting, and bare-metal
//! forensics JSON streaming.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

use crate::http_wire::write_json_escaped;
use crate::openai_sse::{
    push_i32_dec, push_json_escape_loose, push_json_escape_strict, push_u64_dec,
};
use crate::usb_adb::{SYNC_DATA, SYNC_DATA_MAX, SYNC_SEND};

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const MAX_HTML_ENTITY_LEN: usize = 10;
const MAX_TAG_NAME_BYTES: usize = 16;

/// Returns `true` when `haystack` contains `needle` under ASCII case-insensitive matching,
/// performing zero heap allocations.
#[inline]
pub fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    let h = haystack.as_bytes();
    if n.len() > h.len() {
        return false;
    }
    let first = n[0].to_ascii_lowercase();
    let limit = h.len() - n.len();
    let mut i = 0usize;
    while i <= limit {
        if h[i].to_ascii_lowercase() == first && h[i..i + n.len()].eq_ignore_ascii_case(n) {
            return true;
        }
        i += 1;
    }
    false
}

/// Appends RFC 3986 percent-encoded `s` directly into `out` in contiguous safe-span chunks with
/// zero intermediate allocations, matching `web::url_encode` byte-for-byte.
pub fn write_url_encoded(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            i += 1;
            continue;
        }
        if start < i {
            out.push_str(&s[start..i]);
        }
        if b == b' ' {
            out.push_str("%20");
        } else {
            let seq = [
                b'%',
                HEX_UPPER[(b >> 4) as usize],
                HEX_UPPER[(b & 0x0F) as usize],
            ];
            if let Ok(enc) = core::str::from_utf8(&seq) {
                out.push_str(enc);
            }
        }
        i += 1;
        start = i;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

enum EntityDecoded {
    Char(char),
    Ellipsis,
}

#[inline]
fn decode_entity_name(ent: &str) -> Option<EntityDecoded> {
    match ent {
        "amp" => Some(EntityDecoded::Char('&')),
        "lt" => Some(EntityDecoded::Char('<')),
        "gt" => Some(EntityDecoded::Char('>')),
        "quot" => Some(EntityDecoded::Char('"')),
        "apos" | "#39" | "#x27" => Some(EntityDecoded::Char('\'')),
        "nbsp" => Some(EntityDecoded::Char(' ')),
        "ndash" | "mdash" => Some(EntityDecoded::Char('-')),
        "hellip" => Some(EntityDecoded::Ellipsis),
        e if e.starts_with("#x") || e.starts_with("#X") => u32::from_str_radix(&e[2..], 16)
            .ok()
            .and_then(char::from_u32)
            .map(EntityDecoded::Char),
        e if e.starts_with('#') => e[1..]
            .parse::<u32>()
            .ok()
            .and_then(char::from_u32)
            .map(EntityDecoded::Char),
        _ => None,
    }
}

#[inline]
fn for_each_decoded_piece(input: &str, mut f: impl FnMut(&str)) {
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        if amp > 0 {
            f(&rest[..amp]);
        }
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';')
            && semi <= MAX_HTML_ENTITY_LEN
            && let Some(decoded) = decode_entity_name(&after[..semi])
        {
            match decoded {
                EntityDecoded::Char(ch) => {
                    let mut buf = [0u8; 4];
                    f(ch.encode_utf8(&mut buf));
                }
                EntityDecoded::Ellipsis => f("..."),
            }
            rest = &after[semi + 1..];
            continue;
        }
        f("&");
        rest = after;
    }
    if !rest.is_empty() {
        f(rest);
    }
}

/// Decodes common HTML named and numeric character entities from `input` directly into `out`
/// without intermediate heap allocations.
pub fn decode_html_entities_into(input: &str, out: &mut String) {
    for_each_decoded_piece(input, |piece| out.push_str(piece));
}

/// Extracts the raw (un-decoded) value slice for ASCII attribute `attr_name` inside an HTML
/// start-tag body without allocating.
pub fn extract_html_attr_raw<'a>(tag_inner: &'a str, attr_name: &str) -> Option<&'a str> {
    if attr_name.is_empty() || !attr_name.is_ascii() {
        return None;
    }
    let bytes = tag_inner.as_bytes();
    let attr = attr_name.as_bytes();
    let attr_len = attr.len();
    if bytes.len() <= attr_len {
        return None;
    }
    let mut off = attr_len;
    while let Some(rel_eq) = bytes[off..].iter().position(|&b| b == b'=') {
        let eq_pos = off + rel_eq;
        let abs = eq_pos - attr_len;
        let prev_ok = abs == 0 || matches!(bytes[abs - 1], b' ' | b'\t' | b'\n' | b'\r' | b'/');
        if prev_ok && bytes[abs..eq_pos].eq_ignore_ascii_case(attr) {
            let val_s = tag_inner[eq_pos + 1..].trim_start();
            if let Some(stripped) = val_s.strip_prefix('"')
                && let Some(end) = stripped.find('"')
            {
                return Some(&stripped[..end]);
            }
            if let Some(stripped) = val_s.strip_prefix('\'')
                && let Some(end) = stripped.find('\'')
            {
                return Some(&stripped[..end]);
            }
            let end = val_s
                .as_bytes()
                .iter()
                .position(|&b| b.is_ascii_whitespace() || b == b'>')
                .unwrap_or(val_s.len());
            return Some(&val_s[..end]);
        }
        off = eq_pos + 1;
        if off < attr_len {
            off = attr_len;
        }
    }
    None
}

/// Extracts and HTML-entity-decodes attribute `attr_name` into caller-reused `out`.
/// Returns `true` when the attribute was present.
pub fn extract_html_attr_into(tag_inner: &str, attr_name: &str, out: &mut String) -> bool {
    let Some(raw) = extract_html_attr_raw(tag_inner, attr_name) else {
        return false;
    };
    out.clear();
    decode_html_entities_into(raw, out);
    true
}

#[inline]
fn decoded_starts_with_http_url(raw_href: &str) -> bool {
    let mut prefix = [0u8; 8];
    let mut plen = 0usize;
    for_each_decoded_piece(raw_href, |piece| {
        if plen < prefix.len() {
            let b = piece.as_bytes();
            let take = b.len().min(prefix.len() - plen);
            prefix[plen..plen + take].copy_from_slice(&b[..take]);
            plen += take;
        }
    });
    (plen >= 7 && &prefix[..7] == b"http://") || (plen >= 8 && &prefix[..8] == b"https://")
}

#[inline]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

#[inline]
fn lower_tag_bytes<'a>(raw_name: &str, buf: &'a mut [u8; MAX_TAG_NAME_BYTES]) -> Option<&'a [u8]> {
    let bytes = raw_name.as_bytes();
    if bytes.len() > MAX_TAG_NAME_BYTES {
        return None;
    }
    for (dst, &src) in buf.iter_mut().zip(bytes.iter()) {
        *dst = src.to_ascii_lowercase();
    }
    Some(&buf[..bytes.len()])
}

#[inline]
fn push_collapsed_piece_bounded(
    out: &mut String,
    piece: &str,
    max_chars: usize,
    last_ws: &mut bool,
    nl_run: &mut usize,
) {
    let bytes = piece.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && out.len() < max_chars {
        let b = bytes[i];
        if b < 0x80 {
            if is_ascii_ws(b) {
                if !*last_ws {
                    out.push(' ');
                    *last_ws = true;
                }
                i += 1;
                while i < bytes.len() && is_ascii_ws(bytes[i]) {
                    i += 1;
                }
            } else {
                let start = i;
                let room = max_chars - out.len();
                let limit = (start + room).min(bytes.len());
                i += 1;
                while i < limit && bytes[i] < 0x80 && !is_ascii_ws(bytes[i]) {
                    i += 1;
                }
                out.push_str(&piece[start..i]);
                *last_ws = false;
                *nl_run = 0;
            }
        } else {
            let Some(ch) = piece[i..].chars().next() else {
                break;
            };
            i += ch.len_utf8();
            if ch.is_whitespace() {
                if !*last_ws {
                    out.push(' ');
                    *last_ws = true;
                }
            } else {
                out.push(ch);
                *last_ws = false;
                *nl_run = 0;
            }
        }
    }
}

#[inline]
fn push_link_piece(text_buf: &mut String, piece: &str) {
    let bytes = piece.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if is_ascii_ws(b) {
                if !text_buf.ends_with(' ') && !text_buf.is_empty() {
                    text_buf.push(' ');
                }
                i += 1;
                while i < bytes.len() && is_ascii_ws(bytes[i]) {
                    i += 1;
                }
            } else {
                let start = i;
                i += 1;
                while i < bytes.len() && bytes[i] < 0x80 && !is_ascii_ws(bytes[i]) {
                    i += 1;
                }
                text_buf.push_str(&piece[start..i]);
            }
        } else {
            let Some(ch) = piece[i..].chars().next() else {
                break;
            };
            i += ch.len_utf8();
            if ch.is_whitespace() {
                if !text_buf.ends_with(' ') && !text_buf.is_empty() {
                    text_buf.push(' ');
                }
            } else {
                text_buf.push(ch);
            }
        }
    }
}

/// Converts raw HTML into compact Markdown directly inside caller-owned reusable buffers,
/// matching `web::html_to_markdown` byte-for-byte with zero steady-state allocations.
pub fn html_to_markdown_into(
    html: &str,
    max_chars: usize,
    out: &mut String,
    href_buf: &mut String,
    text_buf: &mut String,
) {
    out.clear();
    href_buf.clear();
    text_buf.clear();

    let bytes = html.as_bytes();
    let mut i = 0usize;
    let mut skip_tag: Option<&'static [u8]> = None;
    let mut in_pre = false;
    let mut has_link = false;
    let mut last_ws = true;
    let mut nl_run = 0usize;
    let mut tag_buf = [0u8; MAX_TAG_NAME_BYTES];

    let push_nl = |out: &mut String, nl_run: &mut usize, last_ws: &mut bool, want: usize| {
        while *nl_run < want && !out.is_empty() {
            out.push('\n');
            *nl_run += 1;
        }
        *last_ws = true;
    };

    while i < bytes.len() && out.len() < max_chars {
        if bytes[i] == b'<' {
            if bytes[i..].starts_with(b"<!--") {
                i = match html[i + 4..].find("-->") {
                    Some(e) => i + 4 + e + 3,
                    None => bytes.len(),
                };
                continue;
            }
            let Some(gt_rel) = bytes[i + 1..].iter().position(|&b| b == b'>') else {
                break;
            };
            let raw_tag = html[i + 1..i + 1 + gt_rel].trim();
            i += gt_rel + 2;

            let is_close = raw_tag.starts_with('/');
            let tag_body = if is_close {
                raw_tag[1..].trim_start()
            } else {
                raw_tag
            };
            let name_end = tag_body
                .as_bytes()
                .iter()
                .position(|&b| b.is_ascii_whitespace() || b == b'/')
                .unwrap_or(tag_body.len());
            let name = lower_tag_bytes(&tag_body[..name_end], &mut tag_buf);

            if let Some(sk) = skip_tag {
                if is_close && name == Some(sk) {
                    skip_tag = None;
                }
                continue;
            }
            let Some(name) = name else {
                continue;
            };
            if !is_close {
                match name {
                    b"script" => {
                        skip_tag = Some(b"script");
                        continue;
                    }
                    b"style" => {
                        skip_tag = Some(b"style");
                        continue;
                    }
                    b"noscript" => {
                        skip_tag = Some(b"noscript");
                        continue;
                    }
                    b"svg" => {
                        skip_tag = Some(b"svg");
                        continue;
                    }
                    b"template" => {
                        skip_tag = Some(b"template");
                        continue;
                    }
                    b"head" => {
                        skip_tag = Some(b"head");
                        continue;
                    }
                    b"nav" => {
                        skip_tag = Some(b"nav");
                        continue;
                    }
                    b"h1" => {
                        push_nl(out, &mut nl_run, &mut last_ws, 2);
                        out.push_str("# ");
                        nl_run = 0;
                        last_ws = true;
                    }
                    b"h2" => {
                        push_nl(out, &mut nl_run, &mut last_ws, 2);
                        out.push_str("## ");
                        nl_run = 0;
                        last_ws = true;
                    }
                    b"h3" | b"h4" => {
                        push_nl(out, &mut nl_run, &mut last_ws, 2);
                        out.push_str("### ");
                        nl_run = 0;
                        last_ws = true;
                    }
                    b"p" | b"div" | b"section" | b"article" | b"tr" | b"blockquote" => {
                        push_nl(out, &mut nl_run, &mut last_ws, 2);
                    }
                    b"br" | b"hr" => push_nl(out, &mut nl_run, &mut last_ws, 1),
                    b"li" => {
                        push_nl(out, &mut nl_run, &mut last_ws, 1);
                        out.push_str("- ");
                        nl_run = 0;
                        last_ws = true;
                    }
                    b"td" | b"th" => {
                        if !last_ws {
                            out.push_str(" | ");
                            last_ws = true;
                        }
                    }
                    b"pre" => {
                        push_nl(out, &mut nl_run, &mut last_ws, 2);
                        out.push_str("```\n");
                        in_pre = true;
                        nl_run = 1;
                    }
                    b"code" if !in_pre => {
                        out.push('`');
                        last_ws = false;
                        nl_run = 0;
                    }
                    b"a" => {
                        if let Some(raw_href) = extract_html_attr_raw(tag_body, "href")
                            && decoded_starts_with_http_url(raw_href)
                        {
                            href_buf.clear();
                            decode_html_entities_into(raw_href, href_buf);
                            has_link = true;
                            text_buf.clear();
                        }
                    }
                    _ => {}
                }
            } else {
                match name {
                    b"h1" | b"h2" | b"h3" | b"h4" | b"p" | b"div" | b"section" | b"article"
                    | b"tr" => {
                        push_nl(out, &mut nl_run, &mut last_ws, 2);
                    }
                    b"li" => push_nl(out, &mut nl_run, &mut last_ws, 1),
                    b"pre" => {
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str("```\n\n");
                        in_pre = false;
                        nl_run = 2;
                        last_ws = true;
                    }
                    b"code" if !in_pre => {
                        out.push('`');
                        last_ws = false;
                        nl_run = 0;
                    }
                    b"a" if has_link => {
                        has_link = false;
                        let label = text_buf.trim();
                        if !label.is_empty() {
                            out.push('[');
                            out.push_str(label);
                            out.push_str("](");
                            out.push_str(href_buf);
                            out.push(')');
                            last_ws = false;
                            nl_run = 0;
                        }
                        href_buf.clear();
                        text_buf.clear();
                    }
                    _ => {}
                }
            }
            continue;
        }

        let next_lt = bytes[i..]
            .iter()
            .position(|&b| b == b'<')
            .map(|p| i + p)
            .unwrap_or(bytes.len());
        if skip_tag.is_some() {
            i = next_lt;
            continue;
        }
        let text_slice = &html[i..next_lt];
        i = next_lt;

        if in_pre {
            let mut last_ch: Option<char> = None;
            for_each_decoded_piece(text_slice, |piece| {
                out.push_str(piece);
                if let Some(ch) = piece.chars().next_back() {
                    last_ch = Some(ch);
                }
            });
            nl_run = if last_ch == Some('\n') { 1 } else { 0 };
            last_ws = last_ch.is_some_and(char::is_whitespace);
        } else if has_link {
            for_each_decoded_piece(text_slice, |piece| push_link_piece(text_buf, piece));
        } else {
            for_each_decoded_piece(text_slice, |piece| {
                push_collapsed_piece_bounded(out, piece, max_chars, &mut last_ws, &mut nl_run);
            });
        }
    }

    let trimmed_end = out.trim_end().len();
    out.truncate(trimmed_end);
    let trimmed_start = out.len() - out.trim_start().len();
    if trimmed_start > 0 {
        out.drain(..trimmed_start);
    }
}

#[inline]
fn push_ws_collapsed_char(out: &mut String, need_space: &mut bool, ch: char) {
    if ch.is_whitespace() {
        if !out.is_empty() {
            *need_space = true;
        }
    } else {
        if *need_space {
            out.push(' ');
            *need_space = false;
        }
        out.push(ch);
    }
}

#[inline]
fn push_ws_collapsed_str(out: &mut String, need_space: &mut bool, s: &str) {
    for ch in s.chars() {
        push_ws_collapsed_char(out, need_space, ch);
    }
}

/// Strips HTML tags, decodes entities, and collapses whitespace into single ASCII spaces inside
/// caller-owned `out` with zero intermediate heap allocations, matching `web::strip_tags_plain`
/// byte-for-byte (including entities split across removed tags).
pub fn strip_tags_plain_into(s: &str, out: &mut String) {
    out.clear();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut in_tag = false;
    let mut in_ent = false;
    let mut ent_buf = [0u8; MAX_HTML_ENTITY_LEN];
    let mut ent_len = 0usize;
    let mut need_space = false;

    while i < bytes.len() {
        if in_tag {
            if let Some(gt) = bytes[i..].iter().position(|&b| b == b'>') {
                i += gt + 1;
                in_tag = false;
            } else {
                break;
            }
            continue;
        }
        let b = bytes[i];
        if !in_ent && b < 0x80 {
            if b == b'<' {
                in_tag = true;
                i += 1;
            } else if b == b'>' {
                i += 1;
            } else if b == b'&' {
                in_ent = true;
                ent_len = 0;
                i += 1;
            } else if is_ascii_ws(b) {
                if !out.is_empty() {
                    need_space = true;
                }
                i += 1;
                while i < bytes.len() && is_ascii_ws(bytes[i]) {
                    i += 1;
                }
            } else {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    let c = bytes[i];
                    if c >= 0x80 || c == b'<' || c == b'>' || c == b'&' || is_ascii_ws(c) {
                        break;
                    }
                    i += 1;
                }
                if need_space {
                    out.push(' ');
                    need_space = false;
                }
                out.push_str(&s[start..i]);
            }
            continue;
        }

        let Some(ch) = s[i..].chars().next() else {
            break;
        };
        i += ch.len_utf8();
        if ch == '<' {
            in_tag = true;
            continue;
        }
        if ch == '>' {
            continue;
        }
        if !in_ent {
            push_ws_collapsed_char(out, &mut need_space, ch);
            continue;
        }

        if ch == ';' {
            let ent = core::str::from_utf8(&ent_buf[..ent_len]).unwrap_or("");
            if let Some(decoded) = decode_entity_name(ent) {
                match decoded {
                    EntityDecoded::Char(c) => push_ws_collapsed_char(out, &mut need_space, c),
                    EntityDecoded::Ellipsis => push_ws_collapsed_str(out, &mut need_space, "..."),
                }
            } else {
                push_ws_collapsed_char(out, &mut need_space, '&');
                push_ws_collapsed_str(out, &mut need_space, ent);
                push_ws_collapsed_char(out, &mut need_space, ';');
            }
            in_ent = false;
            ent_len = 0;
        } else if ch == '&' {
            push_ws_collapsed_char(out, &mut need_space, '&');
            let ent = core::str::from_utf8(&ent_buf[..ent_len]).unwrap_or("");
            push_ws_collapsed_str(out, &mut need_space, ent);
            ent_len = 0;
        } else {
            let mut enc = [0u8; 4];
            let encoded = ch.encode_utf8(&mut enc).as_bytes();
            if ent_len + encoded.len() <= MAX_HTML_ENTITY_LEN {
                ent_buf[ent_len..ent_len + encoded.len()].copy_from_slice(encoded);
                ent_len += encoded.len();
            } else {
                push_ws_collapsed_char(out, &mut need_space, '&');
                let ent = core::str::from_utf8(&ent_buf[..ent_len]).unwrap_or("");
                push_ws_collapsed_str(out, &mut need_space, ent);
                push_ws_collapsed_char(out, &mut need_space, ch);
                in_ent = false;
                ent_len = 0;
            }
        }
    }

    if in_ent {
        push_ws_collapsed_char(out, &mut need_space, '&');
        let ent = core::str::from_utf8(&ent_buf[..ent_len]).unwrap_or("");
        push_ws_collapsed_str(out, &mut need_space, ent);
    }
}

/// Borrowed view of one web search result for zero-allocation text and JSON formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchResultView<'a> {
    /// Result title.
    pub title: &'a str,
    /// Target URL.
    pub url: &'a str,
    /// Concise snippet text.
    pub snippet: &'a str,
    /// Backend tag (`"ddg"`, `"wikipedia"`, `"github"`, `"searxng"`).
    pub source: &'a str,
}

/// Formats web search results as concise LLM tool text directly into `out`, matching
/// `web::format_results_text` byte-for-byte with zero intermediate allocations.
pub fn write_search_results_text_into<'a, I>(
    out: &mut String,
    query: &str,
    note: &str,
    count: usize,
    results: I,
) where
    I: IntoIterator<Item = SearchResultView<'a>>,
{
    if count == 0 {
        let _ = write!(out, "web_search('{}', {}): 0 results", query, note);
        return;
    }
    let _ = writeln!(out, "web_search('{}', {}, {} results):", query, note, count);
    for (i, r) in results.into_iter().enumerate() {
        let _ = write!(out, "{}. {} [{}]\n   {}\n", i + 1, r.title, r.source, r.url);
        if !r.snippet.is_empty() {
            let end = r
                .snippet
                .char_indices()
                .nth(240)
                .map_or(r.snippet.len(), |(idx, _)| idx);
            out.push_str("   ");
            out.push_str(&r.snippet[..end]);
            out.push('\n');
        }
    }
}

/// Formats web search results as strict RFC 8259 JSON directly into `out`, matching
/// `web::format_results_json` byte-for-byte with zero intermediate allocations.
pub fn write_search_results_json_into<'a, I>(out: &mut String, query: &str, note: &str, results: I)
where
    I: IntoIterator<Item = SearchResultView<'a>>,
{
    out.push_str("{\"ok\":true,\"query\":\"");
    push_json_escape_strict(out, query);
    out.push_str("\",\"backend\":\"");
    push_json_escape_strict(out, note);
    out.push_str("\",\"results\":[");
    for (i, r) in results.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"title\":\"");
        push_json_escape_strict(out, r.title);
        out.push_str("\",\"url\":\"");
        push_json_escape_strict(out, r.url);
        out.push_str("\",\"snippet\":\"");
        push_json_escape_strict(out, r.snippet);
        out.push_str("\",\"source\":\"");
        push_json_escape_strict(out, r.source);
        out.push_str("\"}");
    }
    out.push_str("]}\n");
}

/// Encodes an ADB `sync:` `SEND` request directly into caller-reused `out`, matching
/// `usb_adb::encode_sync_send` byte-for-byte with zero intermediate `String` allocations.
pub fn encode_sync_send_into(remote_path: &str, mode: u32, out: &mut Vec<u8>) {
    let mut mode_buf = [0u8; 10];
    let mode_bytes = u32_dec_bytes(mode, &mut mode_buf);
    let spec_len = remote_path.len() + 1 + mode_bytes.len();
    out.clear();
    out.reserve(8 + spec_len);
    out.extend_from_slice(&SYNC_SEND);
    out.extend_from_slice(&(spec_len as u32).to_le_bytes());
    out.extend_from_slice(remote_path.as_bytes());
    out.push(b',');
    out.extend_from_slice(mode_bytes);
}

#[inline]
fn u32_dec_bytes(mut val: u32, buf: &mut [u8; 10]) -> &[u8] {
    if val == 0 {
        buf[9] = b'0';
        return &buf[9..];
    }
    let mut i = buf.len();
    while val > 0 {
        i -= 1;
        buf[i] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    &buf[i..]
}

/// Encodes one ADB `sync:` `DATA` chunk directly into caller-reused `out`, matching
/// `usb_adb::encode_sync_data` byte-for-byte with zero steady-state allocations.
pub fn encode_sync_data_into(chunk: &[u8], out: &mut Vec<u8>) -> Result<usize, &'static str> {
    if chunk.len() > SYNC_DATA_MAX {
        return Err("sync DATA chunk exceeds 64 KiB");
    }
    let mut hdr = [0u8; 8];
    hdr[0..4].copy_from_slice(&SYNC_DATA);
    hdr[4..8].copy_from_slice(&(chunk.len() as u32).to_le_bytes());
    out.clear();
    out.reserve(8 + chunk.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(chunk);
    Ok(out.len())
}

/// Borrowed snapshot of bare-metal USB ADB transport state for zero-allocation JSON formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdbStatusView<'a> {
    /// Whether a USB ADB interface is currently attached.
    pub attached: bool,
    /// Whether an authenticated ADB session is open.
    pub connected: bool,
    /// Host xHCI controller PCI `(bus, device, function)` when attached.
    pub pci: Option<(u8, u8, u8)>,
    /// USB Vendor ID (`0` when detached).
    pub vendor: u16,
    /// USB Product ID (`0` when detached).
    pub product: u16,
    /// USB serial string.
    pub serial: &'a str,
    /// xHCI root hub port number.
    pub port: u8,
    /// Bulk IN max packet size.
    pub in_mps: u16,
    /// Bulk OUT max packet size.
    pub out_mps: u16,
    /// Whether the device is in composite NCM+ADB mode.
    pub composite_ncm: bool,
    /// Negotiated ADB `MAXDATA` payload cap.
    pub max_data: u32,
    /// Negotiated device `CNXN` banner.
    pub banner: &'a str,
    /// Number of RSA authentication keys loaded.
    pub keys_loaded: usize,
    /// Source path of the active or primary RSA key.
    pub key_source: &'a str,
    /// Last transport/auth error message.
    pub last_error: &'a str,
}

#[inline]
fn push_hex_u8(out: &mut String, v: u8) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let seq = [HEX[(v >> 4) as usize], HEX[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&seq) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u16_lower(out: &mut String, v: u16) {
    push_hex_u8(out, (v >> 8) as u8);
    push_hex_u8(out, (v & 0xFF) as u8);
}

#[inline]
fn push_hex_u16_upper(out: &mut String, v: u16) {
    let seq = [
        HEX_UPPER[((v >> 12) & 0x0F) as usize],
        HEX_UPPER[((v >> 8) & 0x0F) as usize],
        HEX_UPPER[((v >> 4) & 0x0F) as usize],
        HEX_UPPER[(v & 0x0F) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&seq) {
        out.push_str(s);
    }
}

/// Streams bare-metal USB ADB status JSON directly into `out`, matching `adb::status_json`
/// byte-for-byte with zero intermediate heap allocations.
pub fn write_adb_status_json_into(out: &mut String, v: &AdbStatusView<'_>) {
    out.push_str("{\"attached\":");
    out.push_str(if v.attached { "true" } else { "false" });
    out.push_str(",\"connected\":");
    out.push_str(if v.connected { "true" } else { "false" });
    out.push_str(",\"pci\":\"");
    if let Some((bus, dev, func)) = v.pci {
        push_hex_u8(out, bus);
        out.push(':');
        push_hex_u8(out, dev);
        out.push('.');
        push_u64_dec(out, func as u64);
    }
    out.push_str("\",\"vendor\":\"");
    push_hex_u16_lower(out, v.vendor);
    out.push_str("\",\"product\":\"");
    push_hex_u16_lower(out, v.product);
    out.push_str("\",\"serial\":\"");
    push_json_escape_loose(out, v.serial);
    out.push_str("\",\"port\":");
    push_u64_dec(out, v.port as u64);
    out.push_str(",\"in_mps\":");
    push_u64_dec(out, v.in_mps as u64);
    out.push_str(",\"out_mps\":");
    push_u64_dec(out, v.out_mps as u64);
    out.push_str(",\"composite_ncm\":");
    out.push_str(if v.composite_ncm { "true" } else { "false" });
    out.push_str(",\"max_data\":");
    push_u64_dec(out, v.max_data as u64);
    out.push_str(",\"banner\":\"");
    push_json_escape_loose(out, v.banner);
    out.push_str("\",\"keys_loaded\":");
    push_u64_dec(out, v.keys_loaded as u64);
    out.push_str(",\"key_source\":\"");
    push_json_escape_loose(out, v.key_source);
    out.push_str("\",\"last_error\":\"");
    push_json_escape_loose(out, v.last_error);
    out.push_str("\"}");
}

/// Streams lossy UTF-8 bytes with CranOS-loose JSON escaping directly into `out` via
/// `slice::utf8_chunks`, matching `tools::json_escape(&String::from_utf8_lossy(bytes))`
/// byte-for-byte with zero intermediate heap allocations.
pub fn push_json_escape_loose_lossy_bytes(out: &mut String, bytes: &[u8]) {
    for chunk in bytes.utf8_chunks() {
        push_json_escape_loose(out, chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push('\u{FFFD}');
        }
    }
}

/// Formats a worker process `cwd` as `"/<cwd>"` (or `"/"` when empty) inside a 256-byte stack
/// buffer with zero heap allocations. Returns `None` only when `cwd.len() >= 255`.
#[inline]
pub fn format_cwd_stack<'a>(cwd: &str, buf: &'a mut [u8; 256]) -> Option<&'a [u8]> {
    if cwd.is_empty() {
        buf[0] = b'/';
        return Some(&buf[..1]);
    }
    let raw = cwd.as_bytes();
    if raw.len() >= buf.len() {
        return None;
    }
    buf[0] = b'/';
    buf[1..1 + raw.len()].copy_from_slice(raw);
    Some(&buf[..1 + raw.len()])
}

/// Encodes `KEY=VALUE\0` environment pairs directly into caller-reused `out` with zero
/// steady-state heap allocations.
pub fn encode_environ_into<'a, I>(env: I, out: &mut Vec<u8>)
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    out.clear();
    for (k, v) in env {
        out.extend_from_slice(k.as_bytes());
        out.push(b'=');
        out.extend_from_slice(v.as_bytes());
        out.push(0);
    }
}

/// Borrowed snapshot of Ring-3 worker slot stats for zero-allocation JSON formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerStatsView {
    /// Whether a worker job is currently active.
    pub busy: bool,
    /// Currently running worker job ID, if any.
    pub running_id: Option<u64>,
    /// Total Ring-3 process pages allocated in bytes.
    pub allocated_bytes: usize,
    /// Cumulative page allocation count.
    pub page_allocs: u64,
}

/// Streams `/api/worker/stats` JSON directly into `out`, matching `worker::stats_json`
/// byte-for-byte with zero intermediate allocations.
pub fn write_worker_stats_json_into(out: &mut String, v: &WorkerStatsView) {
    out.push_str("{\"busy\":");
    out.push_str(if v.busy { "true" } else { "false" });
    out.push_str(",\"running_id\":");
    match v.running_id {
        Some(id) => push_u64_dec(out, id),
        None => out.push_str("null"),
    }
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, v.allocated_bytes as u64);
    out.push_str(",\"page_allocs\":");
    push_u64_dec(out, v.page_allocs);
    out.push_str("}\n");
}

/// Borrowed snapshot of a completed Ring-3 worker outcome for zero-allocation JSON formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerCompletedView<'a> {
    /// Worker job ID.
    pub id: u64,
    /// Process exit code (`-1` on fault/timeout).
    pub exit_code: i32,
    /// CPU exception vector if terminated by fault or timeout.
    pub fault_vector: Option<u64>,
    /// Faulting instruction pointer.
    pub fault_rip: u64,
    /// Captured raw `stdout` bytes.
    pub stdout: &'a [u8],
    /// Captured raw `stderr` bytes.
    pub stderr: &'a [u8],
    /// Total CPU time consumed in nanoseconds.
    pub cpu_ns: u64,
    /// Number of preemptive slices run.
    pub slices: u64,
    /// Total `INT 0x81` syscalls serviced.
    pub syscalls: u64,
    /// Peak Ring-3 memory usage in bytes.
    pub peak_bytes: usize,
    /// Optional UTF-8 preview of `out/child.txt`.
    pub child_preview: Option<&'a str>,
    /// Current global Ring-3 allocated bytes.
    pub allocated_bytes: usize,
}

/// Streams a completed Ring-3 worker status JSON response directly into `out`, matching
/// `worker::status_json` byte-for-byte with zero intermediate allocations.
pub fn write_worker_completed_status_json_into<'a, I>(
    out: &mut String,
    v: &WorkerCompletedView<'_>,
    workspace_files: I,
) where
    I: IntoIterator<Item = (&'a str, usize)>,
{
    out.push_str("{\"ok\":true,\"id\":");
    push_u64_dec(out, v.id);
    out.push_str(",\"running\":false,\"cancelled\":false,\"exit_code\":");
    push_i32_dec(out, v.exit_code);
    out.push_str(",\"fault_vector\":");
    match v.fault_vector {
        Some(vec) => push_u64_dec(out, vec),
        None => out.push_str("null"),
    }
    out.push_str(",\"fault_rip\":");
    push_u64_dec(out, v.fault_rip);
    out.push_str(",\"stdout\":\"");
    push_json_escape_loose_lossy_bytes(out, v.stdout);
    out.push_str("\",\"stderr\":\"");
    push_json_escape_loose_lossy_bytes(out, v.stderr);
    out.push_str("\",\"cpu_ns\":");
    push_u64_dec(out, v.cpu_ns);
    out.push_str(",\"slices\":");
    push_u64_dec(out, v.slices);
    out.push_str(",\"syscalls\":");
    push_u64_dec(out, v.syscalls);
    out.push_str(",\"peak_bytes\":");
    push_u64_dec(out, v.peak_bytes as u64);
    out.push_str(",\"workspace_files\":[");
    for (i, (path, len)) in workspace_files.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("[\"");
        push_json_escape_loose(out, path);
        out.push_str("\",");
        push_u64_dec(out, len as u64);
        out.push(']');
    }
    out.push_str("],\"child_preview\":");
    match v.child_preview {
        Some(preview) => {
            out.push('"');
            push_json_escape_loose(out, preview);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"allocated_bytes\":");
    push_u64_dec(out, v.allocated_bytes as u64);
    out.push_str("}\n");
}

/// Streams a failed Ring-3 worker status JSON response directly into `out`.
pub fn write_worker_error_status_json_into(
    out: &mut String,
    id: u64,
    err: &str,
    allocated_bytes: usize,
) {
    out.push_str("{\"ok\":false,\"id\":");
    push_u64_dec(out, id);
    out.push_str(",\"running\":false,\"cancelled\":false,\"error\":\"");
    push_json_escape_loose(out, err);
    out.push_str("\",\"allocated_bytes\":");
    push_u64_dec(out, allocated_bytes as u64);
    out.push_str("}\n");
}

/// Borrowed view of one UEFI `BootOrder` entry for zero-allocation JSON formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UefiBootEntryView<'a> {
    /// UEFI `BootXXXX` numeric entry ID.
    pub id: u16,
    /// Whether `LOAD_OPTION_ACTIVE` is set.
    pub active: bool,
    /// UTF-8 entry description string.
    pub name: &'a str,
}

/// Streams UEFI boot entries JSON directly into `out`, matching `forensics::uefi_boot_entries_json`
/// byte-for-byte with zero intermediate allocations.
pub fn write_uefi_boot_entries_json_into<'a, I>(
    out: &mut String,
    boot_current: u16,
    entries: I,
    trailing_newline: bool,
) where
    I: IntoIterator<Item = UefiBootEntryView<'a>>,
{
    out.push_str("{\"boot_current\":\"");
    push_hex_u16_upper(out, boot_current);
    out.push_str("\",\"entries\":[");
    for (i, e) in entries.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":\"");
        push_hex_u16_upper(out, e.id);
        out.push_str("\",\"active\":");
        out.push_str(if e.active { "true" } else { "false" });
        out.push_str(",\"name\":\"");
        let _ = write_json_escaped(out, e.name);
        out.push_str("\"}");
    }
    if trailing_newline {
        out.push_str("]}\n");
    } else {
        out.push_str("]}");
    }
}

/// Borrowed view of one discovered GGUF model for forensics bundle JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForensicsModelView<'a> {
    /// Human-readable model title.
    pub title: &'a str,
    /// Storage path.
    pub path: &'a str,
    /// Model architecture identifier.
    pub arch: &'a str,
    /// Model file size in bytes.
    pub size_bytes: u64,
}

/// Borrowed header snapshot for zero-allocation bare-metal forensics bundle JSON streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForensicsBundleView<'a> {
    /// CranOS release string.
    pub os: &'a str,
    /// Whether Ethernet air-gap mode is active.
    pub airgap: bool,
    /// Kernel uptime in seconds.
    pub uptime_s: u64,
    /// CPU package temperature in Celsius (`0` if unavailable).
    pub cpu_c: i32,
    /// GPU temperature in Celsius (`0` if unavailable).
    pub gpu_c: i32,
    /// Current CPU P-state frequency in MHz.
    pub cpu_mhz: u32,
    /// Total detected RAM in MiB.
    pub ram_mib: usize,
    /// Model arena capacity in MiB.
    pub arena_mib: usize,
    /// FAT32 ESP summary line.
    pub esp: &'a str,
    /// NTFS volumes summary line.
    pub ntfs: &'a str,
    /// Network summary report.
    pub net: &'a str,
    /// UEFI `BootCurrent` numeric ID.
    pub boot_current: u16,
    /// Full autonomous triage report text.
    pub triage: &'a str,
    /// Recent serial kernel logs.
    pub logs: &'a str,
}

/// Streams the full structured `/forensics/bundle` JSON archive directly into `out`, matching
/// `forensics::format_bundle_json` byte-for-byte with zero intermediate copies of triage/logs.
pub fn write_forensics_bundle_json_into<'a, M, B>(
    out: &mut String,
    v: &ForensicsBundleView<'_>,
    models: M,
    boot_entries: B,
) where
    M: IntoIterator<Item = ForensicsModelView<'a>>,
    B: IntoIterator<Item = UefiBootEntryView<'a>>,
{
    out.push_str("{\"os\":\"");
    out.push_str(v.os);
    out.push_str("\",\"airgap\":");
    out.push_str(if v.airgap { "true" } else { "false" });
    out.push_str(",\"uptime_s\":");
    push_u64_dec(out, v.uptime_s);
    out.push_str(",\"cpu_c\":");
    push_i32_dec(out, v.cpu_c);
    out.push_str(",\"gpu_c\":");
    push_i32_dec(out, v.gpu_c);
    out.push_str(",\"cpu_mhz\":");
    push_u64_dec(out, v.cpu_mhz as u64);
    out.push_str(",\"ram_mib\":");
    push_u64_dec(out, v.ram_mib as u64);
    out.push_str(",\"arena_mib\":");
    push_u64_dec(out, v.arena_mib as u64);
    out.push_str(",\"esp\":\"");
    let _ = write_json_escaped(out, v.esp);
    out.push_str("\",\"ntfs\":\"");
    let _ = write_json_escaped(out, v.ntfs);
    out.push_str("\",\"net\":\"");
    let _ = write_json_escaped(out, v.net);
    out.push_str("\",\"models\":[");
    for (i, m) in models.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"index\":");
        push_u64_dec(out, i as u64);
        out.push_str(",\"title\":\"");
        let _ = write_json_escaped(out, m.title);
        out.push_str("\",\"path\":\"");
        let _ = write_json_escaped(out, m.path);
        out.push_str("\",\"arch\":\"");
        let _ = write_json_escaped(out, m.arch);
        out.push_str("\",\"size_mib\":");
        push_u64_dec(out, m.size_bytes / (1024 * 1024));
        out.push('}');
    }
    out.push_str("],\"boot_entries\":");
    write_uefi_boot_entries_json_into(out, v.boot_current, boot_entries, false);
    out.push_str(",\"triage\":\"");
    let _ = write_json_escaped(out, v.triage);
    out.push_str("\",\"logs\":\"");
    let _ = write_json_escaped(out, v.logs);
    out.push_str("\"}\n");
}
