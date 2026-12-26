//! Pure-safe, `no_std` OpenZIM header/entry/blob parsing, search comparators,
//! JSON string escaping, and zero-temporary-allocation HTML-to-Markdown conversion.

#![forbid(unsafe_code)]

use alloc::string::String;
use core::cmp::Ordering;

/// Magic bytes (`"ZIM\x04"` in little-endian `u32`) identifying an OpenZIM archive.
pub const ZIM_MAGIC: u32 = 0x044D_495A;
/// Maximum number of raw directory entry bytes inspected on stack per lookup.
pub const MAX_DIR_ENTRY_READ: usize = 512;

/// Parsed 80-byte OpenZIM v5/v6 archive header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZimHeader {
    pub major: u16,
    pub minor: u16,
    pub article_count: u32,
    pub cluster_count: u32,
    pub url_ptr_pos: u64,
    pub title_ptr_pos: u64,
    pub cluster_ptr_pos: u64,
    pub mime_list_pos: u64,
    pub checksum_pos: u64,
}

/// Validation failure returned by [`parse_header`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZimHeaderError {
    BadMagic,
    UnsupportedVersion { major: u16, minor: u16 },
}

/// Borrowed directory entry payload inside a ZIM directory record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirEntryKind {
    Content { mime: u16, cluster: u32, blob: u32 },
    Redirect { target_idx: u32 },
}

/// Zero-allocation parsed view of a ZIM directory entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirEntryRef<'a> {
    pub ns: char,
    pub url: &'a [u8],
    pub title: &'a [u8],
    pub kind: DirEntryKind,
}

impl<'a> DirEntryRef<'a> {
    /// Returns `title` when non-empty, or falls back to `url`.
    #[inline]
    pub fn display_title(&self) -> &'a [u8] {
        if self.title.is_empty() {
            self.url
        } else {
            self.title
        }
    }
}

/// Reusable scratch buffers for allocation-free steady-state HTML-to-Markdown conversion.
#[derive(Clone, Debug, Default)]
pub struct HtmlMarkdownScratch {
    attr_buf: String,
    link_href: String,
    link_text: String,
    entity_buf: String,
}

impl HtmlMarkdownScratch {
    /// Creates an empty scratch state with zero pre-allocated capacity.
    pub fn new() -> Self {
        Self::default()
    }

    fn reset(&mut self) {
        self.attr_buf.clear();
        self.link_href.clear();
        self.link_text.clear();
        self.entity_buf.clear();
    }
}

/// Reads a little-endian `u16` at byte offset `off`.
#[inline]
pub fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

/// Reads a little-endian `u32` at byte offset `off`.
#[inline]
pub fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Reads a little-endian `u64` at byte offset `off`.
#[inline]
pub fn le64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Parses and validates an 80-byte OpenZIM header without allocating.
pub fn parse_header(b: &[u8; 80]) -> Result<ZimHeader, ZimHeaderError> {
    if le32(b, 0) != ZIM_MAGIC {
        return Err(ZimHeaderError::BadMagic);
    }
    let major = le16(b, 4);
    let minor = le16(b, 6);
    if !(5..=6).contains(&major) {
        return Err(ZimHeaderError::UnsupportedVersion { major, minor });
    }
    Ok(ZimHeader {
        major,
        minor,
        article_count: le32(b, 24),
        cluster_count: le32(b, 28),
        url_ptr_pos: le64(b, 32),
        title_ptr_pos: le64(b, 40),
        cluster_ptr_pos: le64(b, 48),
        mime_list_pos: le64(b, 56),
        checksum_pos: le64(b, 72),
    })
}

/// Returns the default article namespace (`'C'` for ZIM >= 6.1, `'A'` otherwise).
#[inline]
pub fn content_ns(major: u16, minor: u16) -> char {
    if major > 6 || (major == 6 && minor >= 1) {
        'C'
    } else {
        'A'
    }
}

/// Splits an optional `<ns>/<path>` reference into `(ns, path)`.
#[inline]
pub fn split_ns_path(s: &str, default_ns: char) -> (char, &str) {
    let b = s.as_bytes();
    if b.len() >= 2 && b[1] == b'/' && matches!(b[0], b'A' | b'C' | b'I' | b'M' | b'X' | b'-') {
        (b[0] as char, &s[2..])
    } else {
        (default_ns, s)
    }
}

#[inline]
fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    if haystack.len() >= 16 {
        let splat = u64::from_ne_bytes([needle; 8]);
        let (chunks, _) = haystack.as_chunks::<8>();
        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            let w = u64::from_ne_bytes(*chunk);
            let x = w ^ splat;
            let has_zero = (x.wrapping_sub(0x0101_0101_0101_0101)) & !x & 0x8080_8080_8080_8080;
            if has_zero != 0 {
                let base = chunk_idx * 8;
                for (i, &b) in chunk.iter().enumerate() {
                    if b == needle {
                        return Some(base + i);
                    }
                }
            }
        }
        let tail_start = chunks.len() * 8;
        return haystack[tail_start..]
            .iter()
            .position(|&b| b == needle)
            .map(|p| tail_start + p);
    }
    haystack.iter().position(|&b| b == needle)
}

#[inline]
fn parse_dir_entry_header(raw: &[u8]) -> Result<(char, DirEntryKind, &[u8]), &'static str> {
    if raw.len() < 12 {
        return Err("directory entry past EOF");
    }
    let mime = le16(raw, 0);
    let ns = raw[3] as char;
    if mime == 0xFFFF {
        let target_idx = le32(raw, 8);
        Ok((ns, DirEntryKind::Redirect { target_idx }, &raw[12..]))
    } else {
        if raw.len() < 16 {
            return Err("short content directory entry");
        }
        let cluster = le32(raw, 8);
        let blob = le32(raw, 12);
        Ok((
            ns,
            DirEntryKind::Content {
                mime,
                cluster,
                blob,
            },
            &raw[16..],
        ))
    }
}

#[inline]
fn parse_dir_entry_ns_url(raw: &[u8]) -> Result<(char, &[u8]), &'static str> {
    let (ns, _, rest) = parse_dir_entry_header(raw)?;
    let u_end = find_byte(rest, 0).unwrap_or(rest.len());
    Ok((ns, &rest[..u_end]))
}

/// Parses a borrowed [`DirEntryRef`] from a stack buffer without heap allocation.
pub fn parse_dir_entry(raw: &[u8]) -> Result<DirEntryRef<'_>, &'static str> {
    let (ns, kind, rest) = parse_dir_entry_header(raw)?;
    let u_end = find_byte(rest, 0).unwrap_or(rest.len());
    let url = &rest[..u_end];
    let after_u = if u_end < rest.len() {
        &rest[u_end + 1..]
    } else {
        &[]
    };
    let t_end = find_byte(after_u, 0).unwrap_or(after_u.len());
    let title = &after_u[..t_end];
    Ok(DirEntryRef {
        ns,
        url,
        title,
        kind,
    })
}

/// Returns the byte slice of blob `blob_idx` inside a decompressed ZIM cluster.
pub fn slice_cluster_blob(
    data: &[u8],
    extended: bool,
    blob_idx: u32,
) -> Result<&[u8], &'static str> {
    let step = if extended { 8usize } else { 4usize };
    let off_pos = (blob_idx as usize)
        .checked_mul(step)
        .ok_or("blob index overflow")?;
    let table_end = off_pos
        .checked_add(step * 2)
        .ok_or("blob offset table out of range")?;
    if table_end > data.len() {
        return Err("blob offset table out of range");
    }
    let (s, e) = if extended {
        let start =
            usize::try_from(le64(data, off_pos)).map_err(|_| "invalid blob bounds in cluster")?;
        let end = usize::try_from(le64(data, off_pos + 8))
            .map_err(|_| "invalid blob bounds in cluster")?;
        (start, end)
    } else {
        (
            le32(data, off_pos) as usize,
            le32(data, off_pos + 4) as usize,
        )
    };
    if e < s || e > data.len() {
        return Err("invalid blob bounds in cluster");
    }
    Ok(&data[s..e])
}

/// Parses an adjacent `(start, end)` offset pair for an uncompressed ZIM cluster blob.
#[inline]
pub fn parse_blob_span_pair(ob: &[u8], extended: bool) -> Option<(u64, u64)> {
    let (b0, b1) = if extended {
        if ob.len() < 16 {
            return None;
        }
        (le64(ob, 0), le64(ob, 8))
    } else {
        if ob.len() < 8 {
            return None;
        }
        (u64::from(le32(ob, 0)), u64::from(le32(ob, 4)))
    };
    (b1 >= b0).then(|| (b0, b1 - b0))
}

#[inline]
fn is_valid_utf8_fast(raw: &[u8]) -> bool {
    raw.is_ascii() || core::str::from_utf8(raw).is_ok()
}

fn lossy_bytes_iter(raw: &[u8]) -> impl Iterator<Item = u8> + '_ {
    raw.utf8_chunks().flat_map(|chunk| {
        let replacement: &[u8] = if chunk.invalid().is_empty() {
            &[]
        } else {
            "\u{FFFD}".as_bytes()
        };
        chunk
            .valid()
            .as_bytes()
            .iter()
            .copied()
            .chain(replacement.iter().copied())
    })
}

/// Compares `(ns, raw_bytes)` (matching `String::from_utf8_lossy`) against `(ns_want, want)` without allocating.
#[inline]
pub fn cmp_lossy_ns_bytes(ns: char, raw: &[u8], ns_want: char, want: &str) -> Ordering {
    let ns_ord = ns.cmp(&ns_want);
    if ns_ord != Ordering::Equal {
        return ns_ord;
    }
    if is_valid_utf8_fast(raw) {
        return raw.cmp(want.as_bytes());
    }
    lossy_bytes_iter(raw).cmp(want.as_bytes().iter().copied())
}

/// Compares `raw` lowercased ASCII bytes (matching `from_utf8_lossy().to_ascii_lowercase()`) against `lower` without allocating.
#[inline]
pub fn cmp_lossy_ascii_lowercase(raw: &[u8], lower: &[u8]) -> Ordering {
    if is_valid_utf8_fast(raw) {
        return raw
            .iter()
            .map(|b| b.to_ascii_lowercase())
            .cmp(lower.iter().copied());
    }
    lossy_bytes_iter(raw)
        .map(|b| b.to_ascii_lowercase())
        .cmp(lower.iter().copied())
}

/// Returns `true` when `raw` (with lossy UTF-8 normalization) begins with ASCII-lowercased `lower_prefix`.
#[inline]
pub fn starts_with_ascii_lowercase(raw: &[u8], lower_prefix: &[u8]) -> bool {
    if is_valid_utf8_fast(raw) {
        return raw.len() >= lower_prefix.len()
            && raw[..lower_prefix.len()]
                .iter()
                .zip(lower_prefix)
                .all(|(a, b)| a.to_ascii_lowercase() == *b);
    }
    let mut iter = lossy_bytes_iter(raw).map(|b| b.to_ascii_lowercase());
    lower_prefix.iter().all(|&want| iter.next() == Some(want))
}

/// Returns `true` when `raw` (with lossy UTF-8 normalization) equals ASCII-lowercased `lower`.
#[inline]
pub fn eq_ascii_lowercase(raw: &[u8], lower: &[u8]) -> bool {
    if is_valid_utf8_fast(raw) {
        return raw.len() == lower.len()
            && raw
                .iter()
                .zip(lower)
                .all(|(a, b)| a.to_ascii_lowercase() == *b);
    }
    cmp_lossy_ascii_lowercase(raw, lower) == Ordering::Equal
}

/// Returns `true` when `haystack.to_ascii_lowercase()` contains `lower_needle`, without allocating.
#[inline]
pub fn contains_ascii_ignore_case(haystack: &str, lower_needle: &str) -> bool {
    let nb = lower_needle.as_bytes();
    if nb.is_empty() {
        return true;
    }
    let hb = haystack.as_bytes();
    if nb.len() > hb.len() {
        return false;
    }
    hb.windows(nb.len())
        .any(|w| w.iter().zip(nb).all(|(a, b)| a.to_ascii_lowercase() == *b))
}

/// Appends UTF-8-lossy `raw` bytes into an existing `String` without intermediate allocations.
#[inline]
pub fn push_utf8_lossy(out: &mut String, raw: &[u8]) {
    if is_valid_utf8_fast(raw) {
        if let Ok(s) = core::str::from_utf8(raw) {
            out.push_str(s);
        }
        return;
    }
    for chunk in raw.utf8_chunks() {
        out.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push('\u{FFFD}');
        }
    }
}

/// Writes `"{ns}/{lossy_url}"` into `out` after clearing it.
#[inline]
pub fn format_ns_path_into(out: &mut String, ns: char, url: &[u8]) {
    out.clear();
    out.reserve(1 + char::len_utf8(ns) + url.len());
    out.push(ns);
    out.push('/');
    push_utf8_lossy(out, url);
}

/// Returns `true` when `"<ns>/<url>"` matches `path` without formatting a `String`.
#[inline]
pub fn path_matches_ns_url(path: &str, ns: char, url: &[u8]) -> bool {
    let Some(rest) = path.strip_prefix(ns).and_then(|s| s.strip_prefix('/')) else {
        return false;
    };
    if is_valid_utf8_fast(url) {
        return rest.as_bytes() == url;
    }
    let mut rb = rest.as_bytes().iter().copied();
    lossy_bytes_iter(url).all(|b| rb.next() == Some(b)) && rb.next().is_none()
}

/// Replaces ASCII spaces `' '` with `'_'` into `out` after clearing it.
#[inline]
pub fn replace_spaces_into(src: &str, out: &mut String) {
    out.clear();
    let bytes = src.as_bytes();
    out.reserve(bytes.len());
    let mut start = 0usize;
    while let Some(rel) = find_byte(&bytes[start..], b' ') {
        let pos = start + rel;
        out.push_str(&src[start..pos]);
        out.push('_');
        start = pos + 1;
    }
    out.push_str(&src[start..]);
}

/// Performs zero-allocation ZIM binary search for `(ns_want, url_want)` over `article_count`.
pub fn find_url_exact_with<E>(
    article_count: u32,
    ns_want: char,
    url_want: &str,
    scratch: &mut [u8; MAX_DIR_ENTRY_READ],
    mut read_entry: impl FnMut(u32, &mut [u8; MAX_DIR_ENTRY_READ]) -> Result<usize, E>,
) -> Option<u32> {
    let mut lo = 0u32;
    let mut hi = article_count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let len = read_entry(mid, scratch).ok()?;
        let (ns, url) = parse_dir_entry_ns_url(&scratch[..len]).ok()?;
        match cmp_lossy_ns_bytes(ns, url, ns_want, url_want) {
            Ordering::Less => lo = mid + 1,
            Ordering::Greater => hi = mid,
            Ordering::Equal => return Some(mid),
        }
    }
    None
}

/// Computes the lower bound index in `0..total` for a title prefix query without allocating.
pub fn title_lower_bound_with<E>(
    total: u32,
    target_ns: char,
    target: &str,
    case_insensitive_v1: bool,
    scratch: &mut [u8; MAX_DIR_ENTRY_READ],
    mut read_title_entry: impl FnMut(u32, &mut [u8; MAX_DIR_ENTRY_READ]) -> Result<usize, E>,
) -> u32 {
    let mut lo = 0u32;
    let mut hi = total;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let Ok(len) = read_title_entry(mid, scratch) else {
            break;
        };
        let Ok(entry) = parse_dir_entry(&scratch[..len]) else {
            break;
        };
        let ord = if case_insensitive_v1 {
            cmp_lossy_ascii_lowercase(entry.display_title(), target.as_bytes())
        } else {
            cmp_lossy_ns_bytes(entry.ns, entry.display_title(), target_ns, target)
        };
        if ord == Ordering::Less {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Appends decoded HTML entities from `input` into `out` (zero temporary allocations).
pub fn decode_html_entities_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    while let Some(rel_amp) = find_byte(&bytes[pos..], b'&') {
        let amp = pos + rel_amp;
        out.push_str(&input[pos..amp]);
        let after = amp + 1;
        if let Some(semi) = find_byte(&bytes[after..bytes.len().min(after + 11)], b';') {
            let ent = &input[after..after + semi];
            if ent == "hellip" {
                out.push_str("...");
                pos = after + semi + 1;
                continue;
            }
            let repl = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" | "#39" | "#x27" => Some('\''),
                "nbsp" => Some(' '),
                "ndash" | "mdash" => Some('-'),
                e if e.starts_with("#x") || e.starts_with("#X") => u32::from_str_radix(&e[2..], 16)
                    .ok()
                    .and_then(char::from_u32),
                e if e.starts_with('#') => e[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = repl {
                out.push(ch);
                pos = after + semi + 1;
                continue;
            }
        }
        out.push('&');
        pos = after;
    }
    out.push_str(&input[pos..]);
}

/// Decodes common HTML named and numeric character entities.
pub fn decode_html_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    decode_html_entities_into(input, &mut out);
    out
}

fn find_attr_into(tag_inner: &str, attr_name_lower: &[u8], out: &mut String) -> bool {
    let bytes = tag_inner.as_bytes();
    let alen = attr_name_lower.len();
    let mut scan = alen;
    while scan < bytes.len() {
        let Some(rel_eq) = bytes[scan..].iter().position(|&b| b == b'=') else {
            return false;
        };
        let eq_pos = scan + rel_eq;
        let abs = eq_pos - alen;
        let name_ok = bytes[abs..eq_pos]
            .iter()
            .zip(attr_name_lower)
            .all(|(a, b)| a.to_ascii_lowercase() == *b);
        let prev_ok = abs == 0 || matches!(bytes[abs - 1], b' ' | b'\t' | b'\n' | b'\r' | b'/');
        if name_ok && prev_ok {
            let val_s = tag_inner[eq_pos + 1..].trim_start();
            out.clear();
            if let Some(stripped) = val_s.strip_prefix('"')
                && let Some(end) = stripped.find('"')
            {
                decode_html_entities_into(&stripped[..end], out);
                return true;
            }
            if let Some(stripped) = val_s.strip_prefix('\'')
                && let Some(end) = stripped.find('\'')
            {
                decode_html_entities_into(&stripped[..end], out);
                return true;
            }
            let end = val_s
                .find(|c: char| c.is_ascii_whitespace() || c == '>')
                .unwrap_or(val_s.len());
            decode_html_entities_into(&val_s[..end], out);
            return true;
        }
        scan = eq_pos + 1;
    }
    false
}

#[inline]
fn is_ascii_ws_byte(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline]
fn push_nl(out: &mut String, nl_run: &mut usize, last_ws: &mut bool, want: usize) {
    while *nl_run < want && !out.is_empty() {
        out.push('\n');
        *nl_run += 1;
    }
    *last_ws = true;
}

#[inline]
fn append_collapsed_text(
    text: &str,
    out: &mut String,
    limit: usize,
    last_ws: &mut bool,
    nl_run: &mut usize,
) {
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let mut p = 0usize;
        while p < bytes.len() && out.len() < limit {
            if is_ascii_ws_byte(bytes[p]) {
                if !*last_ws {
                    out.push(' ');
                    *last_ws = true;
                }
                p += 1;
                while p < bytes.len() && is_ascii_ws_byte(bytes[p]) {
                    p += 1;
                }
            } else {
                let start = p;
                let room = limit - out.len();
                while p < bytes.len() && (p - start) < room && !is_ascii_ws_byte(bytes[p]) {
                    p += 1;
                }
                out.push_str(&text[start..p]);
                *last_ws = false;
                *nl_run = 0;
            }
        }
        return;
    }
    for ch in text.chars() {
        if out.len() >= limit {
            break;
        }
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

#[inline]
fn append_link_text(text: &str, link_text: &mut String) {
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let mut p = 0usize;
        while p < bytes.len() {
            if is_ascii_ws_byte(bytes[p]) {
                if !link_text.is_empty() && !link_text.ends_with(' ') {
                    link_text.push(' ');
                }
                while p < bytes.len() && is_ascii_ws_byte(bytes[p]) {
                    p += 1;
                }
            } else {
                let start = p;
                while p < bytes.len() && !is_ascii_ws_byte(bytes[p]) {
                    p += 1;
                }
                link_text.push_str(&text[start..p]);
            }
        }
        return;
    }
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !link_text.ends_with(' ') && !link_text.is_empty() {
                link_text.push(' ');
            }
        } else {
            link_text.push(ch);
        }
    }
}

/// Converts raw HTML into compact Markdown inside `out` reusing `scratch` (0 temporary allocations in steady state).
pub fn html_to_markdown_into(
    html: &str,
    max_chars: usize,
    scratch: &mut HtmlMarkdownScratch,
    out: &mut String,
) {
    out.clear();
    let want_cap = max_chars.min(html.len());
    if out.capacity() < want_cap {
        out.reserve(want_cap);
    }
    scratch.reset();

    let bytes = html.as_bytes();
    let mut i = 0usize;
    let mut skip_tag: Option<&'static str> = None;
    let mut in_pre = false;
    let mut has_link = false;
    let mut last_ws = true;
    let mut nl_run = 0usize;

    while i < bytes.len() && out.len() < max_chars {
        if bytes[i] == b'<' {
            if bytes[i..].starts_with(b"<!--") {
                i = match html[i + 4..].find("-->") {
                    Some(e) => i + 4 + e + 3,
                    None => bytes.len(),
                };
                continue;
            }
            let Some(gt_rel) = find_byte(&bytes[i + 1..], b'>') else {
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
            let name_bytes = &tag_body.as_bytes()[..name_end];
            let mut lower_buf = [0u8; 16];
            let lower_tag: &[u8] = if name_bytes.len() <= lower_buf.len() {
                for (dst, &src) in lower_buf.iter_mut().zip(name_bytes) {
                    *dst = src.to_ascii_lowercase();
                }
                &lower_buf[..name_bytes.len()]
            } else {
                &[]
            };

            if let Some(sk) = skip_tag {
                if is_close && lower_tag == sk.as_bytes() {
                    skip_tag = None;
                }
                continue;
            }
            if !is_close {
                match lower_tag {
                    b"script" => {
                        skip_tag = Some("script");
                    }
                    b"style" => {
                        skip_tag = Some("style");
                    }
                    b"noscript" => {
                        skip_tag = Some("noscript");
                    }
                    b"svg" => {
                        skip_tag = Some("svg");
                    }
                    b"template" => {
                        skip_tag = Some("template");
                    }
                    b"head" => {
                        skip_tag = Some("head");
                    }
                    b"nav" => {
                        skip_tag = Some("nav");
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
                    b"a" if find_attr_into(tag_body, b"href", &mut scratch.attr_buf)
                        && (scratch.attr_buf.starts_with("http://")
                            || scratch.attr_buf.starts_with("https://")) =>
                    {
                        scratch.link_href.clear();
                        scratch.link_href.push_str(&scratch.attr_buf);
                        has_link = true;
                        scratch.link_text.clear();
                    }
                    _ => {}
                }
            } else {
                match lower_tag {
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
                        let label = scratch.link_text.trim();
                        if !label.is_empty() {
                            out.push('[');
                            out.push_str(label);
                            out.push_str("](");
                            out.push_str(&scratch.link_href);
                            out.push(')');
                            last_ws = false;
                            nl_run = 0;
                        }
                        scratch.link_text.clear();
                    }
                    _ => {}
                }
            }
            continue;
        }

        let next_lt = find_byte(&bytes[i..], b'<').map_or(bytes.len(), |p| i + p);
        if skip_tag.is_some() {
            i = next_lt;
            continue;
        }
        let raw_seg = &html[i..next_lt];
        i = next_lt;

        let text = if find_byte(raw_seg.as_bytes(), b'&').is_some() {
            scratch.entity_buf.clear();
            decode_html_entities_into(raw_seg, &mut scratch.entity_buf);
            scratch.entity_buf.as_str()
        } else {
            raw_seg
        };

        if in_pre {
            out.push_str(text);
            nl_run = usize::from(text.ends_with('\n'));
            last_ws = text.ends_with(char::is_whitespace);
        } else if has_link {
            append_link_text(text, &mut scratch.link_text);
        } else {
            append_collapsed_text(text, out, max_chars, &mut last_ws, &mut nl_run);
        }
    }

    let trimmed_end = out.trim_end().len();
    out.truncate(trimmed_end);
    let trimmed_start = out.trim_start().len();
    if trimmed_start < out.len() {
        out.drain(..out.len() - trimmed_start);
    }
}

/// Converts raw HTML into compact, readable Markdown with bit-exact parity.
pub fn html_to_markdown(html: &str, max_chars: usize) -> String {
    let mut scratch = HtmlMarkdownScratch::new();
    let mut out = String::new();
    html_to_markdown_into(html, max_chars, &mut scratch, &mut out);
    out
}

/// Counts total characters in `text` and writes `[offset..offset + limit]` into `out` in one
/// pass without allocating once `out` has capacity.
pub fn slice_chars_window_into(text: &str, offset: usize, limit: usize, out: &mut String) -> usize {
    out.clear();
    if text.is_ascii() {
        let total = text.len();
        if offset < total && limit > 0 {
            let end = offset.saturating_add(limit).min(total);
            out.push_str(&text[offset..end]);
        }
        return total;
    }
    let mut total = 0usize;
    let mut start_byte = None;
    let mut end_byte = None;
    let target_end = offset.saturating_add(limit);
    for (byte_idx, _) in text.char_indices() {
        if total == offset {
            start_byte = Some(byte_idx);
        }
        if total == target_end {
            end_byte = Some(byte_idx);
        }
        total += 1;
    }
    if let Some(s) = start_byte
        && limit > 0
    {
        let e = end_byte.unwrap_or(text.len());
        out.push_str(&text[s..e]);
    }
    total
}

/// Counts total characters in `text` and copies `[offset..offset + limit]` in one pass.
pub fn slice_chars_window(text: &str, offset: usize, limit: usize) -> (usize, String) {
    let mut out = String::new();
    let total = slice_chars_window_into(text, offset, limit, &mut out);
    (total, out)
}

/// Consumes `text`, counts total chars, and returns the requested char window without cloning if `offset == 0 && total <= limit`.
pub fn slice_chars_window_owned(text: String, offset: usize, limit: usize) -> (usize, String) {
    if text.is_ascii() {
        let total = text.len();
        if offset == 0 && total <= limit {
            return (total, text);
        }
        if offset >= total || limit == 0 {
            return (total, String::new());
        }
        let end = offset.saturating_add(limit).min(total);
        return (total, String::from(&text[offset..end]));
    }
    let (total, page) = slice_chars_window(&text, offset, limit);
    if offset == 0 && total <= limit {
        return (total, text);
    }
    (total, page)
}

#[inline]
fn push_escaped_byte(out: &mut String, s: &str, clean_start: &mut usize, i: usize, b: u8) -> bool {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let esc: Option<&str> = match b {
        b'"' => Some("\\\""),
        b'\\' => Some("\\\\"),
        b'\n' => Some("\\n"),
        b'\r' => Some("\\r"),
        b'\t' => Some("\\t"),
        0x08 => Some("\\b"),
        0x0C => Some("\\f"),
        0x00..=0x1F => None,
        _ => return false,
    };
    if *clean_start < i {
        out.push_str(&s[*clean_start..i]);
    }
    if let Some(seq) = esc {
        out.push_str(seq);
    } else {
        let buf = [
            b'\\',
            b'u',
            b'0',
            b'0',
            HEX[(b >> 4) as usize],
            HEX[(b & 0x0F) as usize],
        ];
        if let Ok(seq) = core::str::from_utf8(&buf) {
            out.push_str(seq);
        }
    }
    *clean_start = i + 1;
    true
}

/// Appends RFC 8259 strictly JSON-escaped `s` into `out` with zero intermediate allocations.
pub fn write_json_escaped(out: &mut String, s: &str) {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIGHS: u64 = 0x8080_8080_8080_8080;
    const CTL_LIM: u64 = 0x2020_2020_2020_2020;
    const QUOTES: u64 = 0x2222_2222_2222_2222;
    const SLASHES: u64 = 0x5C5C_5C5C_5C5C_5C5C;

    let bytes = s.as_bytes();
    out.reserve(bytes.len());
    let mut clean_start = 0usize;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_ne_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let has_ctl = w.wrapping_sub(CTL_LIM) & !w & HIGHS;
        let qx = w ^ QUOTES;
        let has_q = qx.wrapping_sub(ONES) & !qx & HIGHS;
        let sx = w ^ SLASHES;
        let has_s = sx.wrapping_sub(ONES) & !sx & HIGHS;
        if (has_ctl | has_q | has_s) == 0 {
            i += 8;
            continue;
        }
        let end = i + 8;
        while i < end {
            let _ = push_escaped_byte(out, s, &mut clean_start, i, bytes[i]);
            i += 1;
        }
    }
    while i < bytes.len() {
        let _ = push_escaped_byte(out, s, &mut clean_start, i, bytes[i]);
        i += 1;
    }
    if clean_start < s.len() {
        out.push_str(&s[clean_start..]);
    }
}
