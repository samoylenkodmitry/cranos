//! Bare-metal HTTP/HTTPS client, HTML-to-Markdown extractor, and live web search.
//!
//! Supports `http://` and verified TLS 1.3 `https://`, redirect following, chunked transfer
//! decoding, DuckDuckGo HTML, Wikipedia JSON search API, GitHub API, and optional LAN SearXNG.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::net::{self, AsyncTcpStream};
use crate::openai::{JsonVal, json_escape_strict, parse_json};
use crate::tls;

static mut SEARXNG_BASE_URL: Option<String> = None;

/// Sets an optional self-hosted SearXNG base URL (e.g. `http://192.168.50.10:8080`).
pub fn set_searxng_url(url: &str) {
    let trimmed = url.trim().trim_end_matches('/');
    unsafe {
        SEARXNG_BASE_URL = if trimmed.is_empty() {
            None
        } else {
            Some(String::from(trimmed))
        };
    }
}

/// Returns the configured SearXNG base URL, if any.
pub fn searxng_url() -> Option<String> {
    unsafe { (*(&raw const SEARXNG_BASE_URL)).clone() }
}

/// Decoded HTTP response.
pub struct HttpResponse {
    pub status: u16,
    pub final_url: String,
    pub content_type: String,
    pub body: Vec<u8>,
}

/// Single web search result.
#[derive(Clone)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub source: &'static str,
}

struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path: String,
}

fn parse_url(raw: &str) -> Result<ParsedUrl, String> {
    let s = raw.trim();
    let (https, rest) = if let Some(r) = s.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = s.strip_prefix("http://") {
        (false, r)
    } else {
        (true, s)
    };
    let (authority, path_part) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let authority = authority.split('@').next_back().unwrap_or(authority);
    let (host, port) = if let Some((h, p)) = authority.rsplit_once(':') {
        let port_n = p
            .parse::<u16>()
            .map_err(|_| format!("invalid port in URL: {}", raw))?;
        (h, port_n)
    } else {
        (authority, if https { 443 } else { 80 })
    };
    if host.is_empty() {
        return Err(format!("empty host in URL: {}", raw));
    }
    Ok(ParsedUrl {
        https,
        host: String::from(host),
        port,
        path: String::from(path_part),
    })
}

fn resolve_redirect(base: &ParsedUrl, location: &str) -> String {
    let loc = location.trim();
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return String::from(loc);
    }
    let scheme = if base.https { "https" } else { "http" };
    if loc.starts_with("//") {
        return format!("{}:{}", scheme, loc);
    }
    let default_port = if base.https { 443 } else { 80 };
    let port_sfx = if base.port == default_port {
        String::new()
    } else {
        format!(":{}", base.port)
    };
    if loc.starts_with('/') {
        format!("{}://{}{}{}", scheme, base.host, port_sfx, loc)
    } else {
        let dir = match base.path.rfind('/') {
            Some(i) => &base.path[..=i],
            None => "/",
        };
        format!("{}://{}{}{}{}", scheme, base.host, port_sfx, dir, loc)
    }
}

/// Returns `true` once a raw HTTP/1.x response buffer holds the complete message body
/// according to `Content-Length` or `Transfer-Encoding: chunked` (`0\r\n...\r\n`).
pub(crate) fn http_response_complete(raw: &[u8]) -> bool {
    let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return false;
    };
    let hdr_str = core::str::from_utf8(&raw[..hdr_end]).unwrap_or("");
    let mut chunked = false;
    let mut content_len: Option<usize> = None;
    for line in hdr_str.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim();
            let vv = v.trim();
            if kl.eq_ignore_ascii_case("transfer-encoding")
                && vv.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            } else if kl.eq_ignore_ascii_case("content-length") {
                content_len = vv.parse::<usize>().ok();
            }
        }
    }
    let body = &raw[hdr_end + 4..];
    if chunked {
        let mut pos = 0usize;
        while pos < body.len() {
            let Some(rel_end) = body[pos..].windows(2).position(|w| w == b"\r\n") else {
                return false;
            };
            let line = core::str::from_utf8(&body[pos..pos + rel_end]).unwrap_or("");
            let hex = line.split(';').next().unwrap_or("").trim();
            let Ok(sz) = usize::from_str_radix(hex, 16) else {
                return false;
            };
            pos += rel_end + 2;
            if sz == 0 {
                return body.get(pos..pos + 2) == Some(b"\r\n")
                    || body[pos..].windows(4).any(|w| w == b"\r\n\r\n");
            }
            if pos.saturating_add(sz).saturating_add(2) > body.len() {
                return false;
            }
            pos += sz + 2;
        }
        return false;
    }
    if let Some(cl) = content_len {
        return body.len() >= cl;
    }
    false
}

fn decode_chunked(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let line = core::str::from_utf8(&raw[pos..pos + rel_end]).unwrap_or("");
        let hex = line.split(';').next().unwrap_or("").trim();
        let Ok(sz) = usize::from_str_radix(hex, 16) else {
            break;
        };
        pos += rel_end + 2;
        if sz == 0 {
            break;
        }
        let take = sz.min(raw.len().saturating_sub(pos));
        out.extend_from_slice(&raw[pos..pos + take]);
        pos += take;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    out
}

async fn http_plain_exchange_async(
    ip: [u8; 4],
    port: u16,
    req: &[u8],
    max_bytes: usize,
    timeout_ms: u64,
) -> Result<Vec<u8>, String> {
    let mut stream = AsyncTcpStream::connect(ip, port, timeout_ms).await?;
    stream.write_all_async(req).await?;
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    let deadline = crate::cpu::now_nanos() + timeout_ms.saturating_mul(2) * 1_000_000;
    while out.len() < max_bytes && crate::cpu::now_nanos() < deadline {
        match stream.read_async(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                let take = n.min(max_bytes - out.len());
                out.extend_from_slice(&buf[..take]);
                if take < n || http_response_complete(&out) {
                    break;
                }
            }
            Err(_) if !out.is_empty() => break,
            Err(e) => return Err(e),
        }
    }
    stream.close();
    Ok(out)
}

/// Performs a non-blocking HTTP/1.1 GET over plain TCP or verified TLS 1.3, following up to 4 redirects.
pub async fn fetch_url_async(
    url: &str,
    max_bytes: usize,
    timeout_ms: u64,
) -> Result<HttpResponse, String> {
    let max_raw = max_bytes.clamp(1024, 512 * 1024);
    let mut current = String::from(url.trim());
    for _hop in 0..=4 {
        let pu = parse_url(&current)?;
        let ip = net::dns_resolve_async(&pu.host)
            .await
            .map_err(|e| format!("DNS resolve failed for {}: {}", pu.host, e))?;
        let req = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: CranOS/0.17 (+https://github.com/samoylenkodmitry/cranos)\r\nAccept: text/html,application/json,text/plain;q=0.9,*/*;q=0.5\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n",
            pu.path, pu.host
        );
        let raw = if pu.https {
            tls::https_exchange_async(ip, &pu.host, pu.port, req.as_bytes(), max_raw + 8192, timeout_ms).await?
        } else {
            http_plain_exchange_async(ip, pu.port, req.as_bytes(), max_raw + 8192, timeout_ms).await?
        };
        let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
            return Err(format!("malformed HTTP response from {}", current));
        };
        let hdr_str = String::from_utf8_lossy(&raw[..hdr_end]);
        let mut lines = hdr_str.lines();
        let status_line = lines.next().unwrap_or("");
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);

        let mut location: Option<String> = None;
        let mut content_type = String::new();
        let mut chunked = false;
        let mut content_len: Option<usize> = None;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim();
                let vv = v.trim();
                if kl.eq_ignore_ascii_case("location") {
                    location = Some(String::from(vv));
                } else if kl.eq_ignore_ascii_case("content-type") {
                    content_type = String::from(vv);
                } else if kl.eq_ignore_ascii_case("transfer-encoding")
                    && vv.to_ascii_lowercase().contains("chunked")
                {
                    chunked = true;
                } else if kl.eq_ignore_ascii_case("content-length") {
                    content_len = vv.parse::<usize>().ok();
                }
            }
        }

        if matches!(status, 301 | 302 | 303 | 307 | 308)
            && let Some(loc) = location
        {
            current = resolve_redirect(&pu, &loc);
            continue;
        }

        let body_raw = &raw[hdr_end + 4..];
        let mut body = if chunked {
            decode_chunked(body_raw)
        } else if let Some(cl) = content_len {
            body_raw[..cl.min(body_raw.len())].to_vec()
        } else {
            body_raw.to_vec()
        };
        if body.len() > max_raw {
            body.truncate(max_raw);
        }
        return Ok(HttpResponse {
            status,
            final_url: current,
            content_type,
            body,
        });
    }
    Err(String::from("too many HTTP redirects"))
}

/// Performs an HTTP/1.1 GET over plain TCP or verified TLS 1.3, following up to 4 redirects.
#[cfg(feature = "desktop-demo")]
pub fn fetch_url(url: &str, max_bytes: usize, timeout_ms: u64) -> Result<HttpResponse, String> {
    net::block_on_net(fetch_url_async(url, max_bytes, timeout_ms))
}

/// Percent-encodes a query component per RFC 3986.
pub fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push_str("%20");
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

/// Percent-decodes a URL component.
pub fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hs) = core::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(v) = u8::from_str_radix(hs, 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Decodes common HTML named and numeric character entities.
pub fn decode_html_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';')
            && semi <= 10
        {
            let ent = &after[..semi];
            let repl = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" | "#39" | "#x27" => Some('\''),
                "nbsp" => Some(' '),
                "ndash" => Some('-'),
                "mdash" => Some('-'),
                "hellip" => None,
                e if e.starts_with("#x") || e.starts_with("#X") => {
                    u32::from_str_radix(&e[2..], 16).ok().and_then(char::from_u32)
                }
                e if e.starts_with('#') => e[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if ent == "hellip" {
                out.push_str("...");
                rest = &after[semi + 1..];
                continue;
            }
            if let Some(ch) = repl {
                out.push(ch);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn extract_attr(tag_inner: &str, attr_name: &str) -> Option<String> {
    let lower = tag_inner.to_ascii_lowercase();
    let needle_eq = format!("{}=", attr_name);
    let mut off = 0usize;
    while let Some(pos) = lower[off..].find(&needle_eq) {
        let abs = off + pos;
        let prev_ok = abs == 0
            || matches!(
                lower.as_bytes()[abs - 1],
                b' ' | b'\t' | b'\n' | b'\r' | b'/'
            );
        if prev_ok {
            let val_s = &tag_inner[abs + needle_eq.len()..];
            let val_s = val_s.trim_start();
            if let Some(stripped) = val_s.strip_prefix('"')
                && let Some(end) = stripped.find('"')
            {
                return Some(decode_html_entities(&stripped[..end]));
            }
            if let Some(stripped) = val_s.strip_prefix('\'')
                && let Some(end) = stripped.find('\'')
            {
                return Some(decode_html_entities(&stripped[..end]));
            }
            let end = val_s
                .find(|c: char| c.is_ascii_whitespace() || c == '>')
                .unwrap_or(val_s.len());
            return Some(decode_html_entities(&val_s[..end]));
        }
        off = abs + needle_eq.len();
    }
    None
}

/// Converts raw HTML into compact, readable Markdown suitable for LLM context windows.
pub fn html_to_markdown(html: &str, max_chars: usize) -> String {
    let bytes = html.as_bytes();
    let mut out = String::with_capacity(max_chars.min(html.len()));
    let mut i = 0usize;
    let mut skip_tag: Option<&'static str> = None;
    let mut in_pre = false;
    let mut link_href: Option<String> = None;
    let mut link_text = String::new();
    let mut last_ws = true;
    let mut nl_run = 0usize;

    let push_nl = |out: &mut String, nl_run: &mut usize, last_ws: &mut bool, want: usize| {
        while *nl_run < want && !out.is_empty() {
            out.push('\n');
            *nl_run += 1;
        }
        *last_ws = true;
    };

    while i < bytes.len() && out.len() < max_chars {
        if bytes[i] == b'<' {
            // HTML comment <!-- ... -->
            if html[i..].starts_with("<!--") {
                i = match html[i + 4..].find("-->") {
                    Some(e) => i + 4 + e + 3,
                    None => bytes.len(),
                };
                continue;
            }
            let Some(gt_rel) = html[i + 1..].find('>') else {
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
                .find(|c: char| c.is_ascii_whitespace() || c == '/')
                .unwrap_or(tag_body.len());
            let name = tag_body[..name_end].to_ascii_lowercase();

            if let Some(sk) = skip_tag {
                if is_close && name == sk {
                    skip_tag = None;
                }
                continue;
            }
            if !is_close {
                match name.as_str() {
                    "script" => { skip_tag = Some("script"); continue; }
                    "style" => { skip_tag = Some("style"); continue; }
                    "noscript" => { skip_tag = Some("noscript"); continue; }
                    "svg" => { skip_tag = Some("svg"); continue; }
                    "template" => { skip_tag = Some("template"); continue; }
                    "head" => { skip_tag = Some("head"); continue; }
                    "nav" => { skip_tag = Some("nav"); continue; }
                    "h1" => { push_nl(&mut out, &mut nl_run, &mut last_ws, 2); out.push_str("# "); nl_run = 0; last_ws = true; }
                    "h2" => { push_nl(&mut out, &mut nl_run, &mut last_ws, 2); out.push_str("## "); nl_run = 0; last_ws = true; }
                    "h3" | "h4" => { push_nl(&mut out, &mut nl_run, &mut last_ws, 2); out.push_str("### "); nl_run = 0; last_ws = true; }
                    "p" | "div" | "section" | "article" | "tr" | "blockquote" => {
                        push_nl(&mut out, &mut nl_run, &mut last_ws, 2);
                    }
                    "br" | "hr" => push_nl(&mut out, &mut nl_run, &mut last_ws, 1),
                    "li" => {
                        push_nl(&mut out, &mut nl_run, &mut last_ws, 1);
                        out.push_str("- ");
                        nl_run = 0;
                        last_ws = true;
                    }
                    "td" | "th" => {
                        if !last_ws {
                            out.push_str(" | ");
                            last_ws = true;
                        }
                    }
                    "pre" => {
                        push_nl(&mut out, &mut nl_run, &mut last_ws, 2);
                        out.push_str("```\n");
                        in_pre = true;
                        nl_run = 1;
                    }
                    "code" if !in_pre => {
                        out.push('`');
                        last_ws = false;
                        nl_run = 0;
                    }
                    "a" => {
                        if let Some(href) = extract_attr(tag_body, "href")
                            && (href.starts_with("http://") || href.starts_with("https://"))
                        {
                            link_href = Some(href);
                            link_text.clear();
                        }
                    }
                    _ => {}
                }
            } else {
                match name.as_str() {
                    "h1" | "h2" | "h3" | "h4" | "p" | "div" | "section" | "article" | "tr" => {
                        push_nl(&mut out, &mut nl_run, &mut last_ws, 2);
                    }
                    "li" => push_nl(&mut out, &mut nl_run, &mut last_ws, 1),
                    "pre" => {
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str("```\n\n");
                        in_pre = false;
                        nl_run = 2;
                        last_ws = true;
                    }
                    "code" if !in_pre => {
                        out.push('`');
                        last_ws = false;
                        nl_run = 0;
                    }
                    "a" => {
                        if let Some(href) = link_href.take() {
                            let label = link_text.trim();
                            if !label.is_empty() {
                                out.push('[');
                                out.push_str(label);
                                out.push_str("](");
                                out.push_str(&href);
                                out.push(')');
                                last_ws = false;
                                nl_run = 0;
                            }
                            link_text.clear();
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }

        let next_lt = html[i..].find('<').map(|p| i + p).unwrap_or(bytes.len());
        if skip_tag.is_some() {
            i = next_lt;
            continue;
        }
        let decoded = decode_html_entities(&html[i..next_lt]);
        i = next_lt;

        if in_pre {
            out.push_str(&decoded);
            nl_run = if decoded.ends_with('\n') { 1 } else { 0 };
            last_ws = decoded.ends_with(char::is_whitespace);
        } else if link_href.is_some() {
            for ch in decoded.chars() {
                if ch.is_whitespace() {
                    if !link_text.ends_with(' ') && !link_text.is_empty() {
                        link_text.push(' ');
                    }
                } else {
                    link_text.push(ch);
                }
            }
        } else {
            for ch in decoded.chars() {
                if out.len() >= max_chars {
                    break;
                }
                if ch.is_whitespace() {
                    if !last_ws {
                        out.push(' ');
                        last_ws = true;
                    }
                } else {
                    out.push(ch);
                    last_ws = false;
                    nl_run = 0;
                }
            }
        }
    }
    let trimmed = out.trim();
    String::from(trimmed)
}

fn strip_tags_plain(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        if ch == '<' {
            in_tag = true;
        } else if ch == '>' {
            in_tag = false;
        } else if !in_tag {
            out.push(ch);
        }
    }
    decode_html_entities(&out)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse_ddg_url(href: &str) -> String {
    if let Some(pos) = href.find("uddg=") {
        let tail = &href[pos + 5..];
        let end = tail.find('&').unwrap_or(tail.len());
        return url_decode(&tail[..end]);
    }
    if href.starts_with("//") {
        return format!("https:{}", href);
    }
    String::from(href)
}

async fn search_ddg_async(query: &str, limit: usize) -> Result<Vec<SearchResult>, String> {
    let url = format!("https://html.duckduckgo.com/html/?q={}", url_encode(query));
    let resp = fetch_url_async(&url, 180 * 1024, 6000).await?;
    let html = String::from_utf8_lossy(&resp.body);
    let lower = html.to_ascii_lowercase();
    if resp.status == 202
        || resp.status == 403
        || lower.contains("anomaly-modal")
        || lower.contains("bots use duckduckgo")
        || lower.contains("verify you are human")
    {
        return Err(String::from("DuckDuckGo returned an anti-bot challenge"));
    }
    let mut out = Vec::new();
    let mut cursor = html.as_ref();
    while out.len() < limit {
        let Some(pos) = cursor.find("class=\"result__a\"") else {
            break;
        };
        let a_start = cursor[..pos].rfind('<').unwrap_or(pos);
        let after_start = &cursor[a_start..];
        let Some(gt) = after_start.find('>') else {
            break;
        };
        let tag_inner = &after_start[1..gt];
        let href = extract_attr(tag_inner, "href").unwrap_or_default();
        let after_gt = &after_start[gt + 1..];
        let Some(a_close) = after_gt.find("</a>") else {
            break;
        };
        let title = strip_tags_plain(&after_gt[..a_close]);
        let next_chunk = &after_gt[a_close + 4..];
        let snippet_window_end = next_chunk
            .find("class=\"result__a\"")
            .unwrap_or(next_chunk.len().min(2048));
        let sw = &next_chunk[..snippet_window_end];
        let snippet = if let Some(spos) = sw.find("result__snippet") {
            let st = &sw[spos..];
            if let Some(sgt) = st.find('>') {
                let sbody = &st[sgt + 1..];
                let send = sbody
                    .find("</a>")
                    .or_else(|| sbody.find("</div>"))
                    .unwrap_or(sbody.len().min(400));
                strip_tags_plain(&sbody[..send])
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        if !title.is_empty() && !href.is_empty() {
            out.push(SearchResult {
                title,
                url: parse_ddg_url(&href),
                snippet,
                source: "ddg",
            });
        }
        cursor = next_chunk;
    }
    Ok(out)
}

async fn search_wikipedia_async(query: &str, limit: usize) -> Result<Vec<SearchResult>, String> {
    let url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&srlimit={}&format=json&utf8=1",
        url_encode(query),
        limit.clamp(1, 10)
    );
    let resp = fetch_url_async(&url, 96 * 1024, 6000).await?;
    if resp.status != 200 {
        return Err(format!("Wikipedia HTTP {}", resp.status));
    }
    let text = String::from_utf8_lossy(&resp.body);
    let root = parse_json(&text).ok_or_else(|| String::from("invalid Wikipedia JSON"))?;
    let items = root
        .get("query")
        .and_then(|q| q.get("search"))
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| String::from("missing search array in Wikipedia response"))?;
    let mut out = Vec::new();
    for item in items.iter().take(limit) {
        let title = item.get("title").and_then(JsonVal::as_str).unwrap_or("");
        let snip = item.get("snippet").and_then(JsonVal::as_str).unwrap_or("");
        if !title.is_empty() {
            let slug = url_encode(&title.replace(' ', "_"));
            out.push(SearchResult {
                title: String::from(title),
                url: format!("https://en.wikipedia.org/wiki/{}", slug),
                snippet: strip_tags_plain(snip),
                source: "wikipedia",
            });
        }
    }
    Ok(out)
}

async fn search_github_repos_async(query: &str, limit: usize) -> Result<Vec<SearchResult>, String> {
    let url = format!(
        "https://api.github.com/search/repositories?q={}&per_page={}",
        url_encode(query),
        limit.clamp(1, 10)
    );
    let resp = fetch_url_async(&url, 128 * 1024, 6000).await?;
    if resp.status != 200 {
        return Err(format!("GitHub API HTTP {}", resp.status));
    }
    let text = String::from_utf8_lossy(&resp.body);
    let root = parse_json(&text).ok_or_else(|| String::from("invalid GitHub JSON"))?;
    let items = root
        .get("items")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| String::from("missing items array in GitHub response"))?;
    let mut out = Vec::new();
    for item in items.iter().take(limit) {
        let name = item.get("full_name").and_then(JsonVal::as_str).unwrap_or("");
        let html_url = item.get("html_url").and_then(JsonVal::as_str).unwrap_or("");
        let desc = item.get("description").and_then(JsonVal::as_str).unwrap_or("");
        let stars = item.get("stargazers_count").and_then(JsonVal::as_u64).unwrap_or(0);
        if !name.is_empty() {
            out.push(SearchResult {
                title: format!("{} ({} stars)", name, stars),
                url: String::from(html_url),
                snippet: String::from(desc),
                source: "github",
            });
        }
    }
    Ok(out)
}

async fn search_searxng_async(
    base: &str,
    query: &str,
    limit: usize,
) -> Result<Vec<SearchResult>, String> {
    let url = format!(
        "{}/search?q={}&format=json",
        base.trim_end_matches('/'),
        url_encode(query)
    );
    let resp = fetch_url_async(&url, 160 * 1024, 6000).await?;
    if resp.status != 200 {
        return Err(format!("SearXNG HTTP {}", resp.status));
    }
    let text = String::from_utf8_lossy(&resp.body);
    let root = parse_json(&text).ok_or_else(|| String::from("invalid SearXNG JSON"))?;
    let items = root
        .get("results")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| String::from("missing results array in SearXNG response"))?;
    let mut out = Vec::new();
    for item in items.iter().take(limit) {
        let title = item.get("title").and_then(JsonVal::as_str).unwrap_or("");
        let u = item.get("url").and_then(JsonVal::as_str).unwrap_or("");
        let snip = item.get("content").and_then(JsonVal::as_str).unwrap_or("");
        if !u.is_empty() {
            out.push(SearchResult {
                title: String::from(title),
                url: String::from(u),
                snippet: strip_tags_plain(snip),
                source: "searxng",
            });
        }
    }
    Ok(out)
}

/// Runs a non-blocking live bare-metal web search over verified TLS 1.3 (or configured LAN SearXNG).
/// `engine` accepts `"auto"`, `"searxng"`, `"ddg"`, `"wikipedia"`, or `"github"`.
pub async fn web_search_async(
    query: String,
    limit: usize,
    engine: Option<String>,
) -> Result<(Vec<SearchResult>, String), String> {
    let q = query.trim();
    if q.is_empty() {
        return Err(String::from("empty search query"));
    }
    let lim = limit.clamp(1, 10);
    match engine.as_deref().unwrap_or("auto").to_ascii_lowercase().as_str() {
        "searxng" => {
            let base = searxng_url().ok_or_else(|| String::from("no SearXNG URL configured"))?;
            let r = search_searxng_async(&base, q, lim).await?;
            Ok((r, String::from("searxng")))
        }
        "ddg" | "duckduckgo" => Ok((search_ddg_async(q, lim).await?, String::from("ddg"))),
        "wiki" | "wikipedia" => Ok((search_wikipedia_async(q, lim).await?, String::from("wikipedia"))),
        "gh" | "github" => Ok((search_github_repos_async(q, lim).await?, String::from("github"))),
        _ => {
            if let Some(base) = searxng_url()
                && let Ok(r) = search_searxng_async(&base, q, lim).await
                && !r.is_empty()
            {
                return Ok((r, String::from("searxng")));
            }
            let mut note = String::new();
            match search_ddg_async(q, lim).await {
                Ok(r) if !r.is_empty() => return Ok((r, String::from("ddg"))),
                Ok(_) => note.push_str("ddg=0; "),
                Err(e) => note.push_str(&format!("ddg={}; ", e)),
            }
            match search_wikipedia_async(q, lim).await {
                Ok(r) => Ok((r, format!("{}wikipedia", note))),
                Err(e) => Err(format!("{}wikipedia={}", note, e)),
            }
        }
    }
}

/// Runs a live bare-metal web search synchronously for non-interactive callers.
pub fn web_search(
    query: &str,
    limit: usize,
    engine: Option<&str>,
) -> Result<(Vec<SearchResult>, String), String> {
    net::block_on_net(web_search_async(
        String::from(query),
        limit,
        engine.map(String::from),
    ))
}

/// Fetches `url` non-blockingly and extracts clean Markdown (for HTML) or bounded UTF-8 text.
pub async fn web_fetch_markdown_async(
    url: String,
    max_chars: usize,
) -> Result<(u16, String, String), String> {
    let lim = max_chars.clamp(256, 32_768);
    let resp = fetch_url_async(&url, (lim * 8).clamp(32 * 1024, 384 * 1024), 7000).await?;
    let raw_text = String::from_utf8_lossy(&resp.body);
    let is_html = resp.content_type.to_ascii_lowercase().contains("html")
        || raw_text.trim_start().starts_with("<!")
        || raw_text.trim_start().starts_with("<html");
    let body = if is_html {
        html_to_markdown(&raw_text, lim)
    } else {
        raw_text.chars().take(lim).collect()
    };
    Ok((resp.status, resp.final_url, body))
}

/// Fetches `url` synchronously and extracts clean Markdown (for HTML) or bounded UTF-8 text.
pub fn web_fetch_markdown(url: &str, max_chars: usize) -> Result<(u16, String, String), String> {
    net::block_on_net(web_fetch_markdown_async(String::from(url), max_chars))
}

/// Formats search results concisely for LLM tool output.
pub fn format_results_text(query: &str, note: &str, results: &[SearchResult]) -> String {
    if results.is_empty() {
        return format!("web_search('{}', {}): 0 results", query, note);
    }
    let mut out = format!(
        "web_search('{}', {}, {} results):\n",
        query,
        note,
        results.len()
    );
    for (i, r) in results.iter().enumerate() {
        out.push_str(&format!("{}. {} [{}]\n   {}\n", i + 1, r.title, r.source, r.url));
        if !r.snippet.is_empty() {
            let sn: String = r.snippet.chars().take(240).collect();
            out.push_str(&format!("   {}\n", sn));
        }
    }
    out
}

/// Formats search results as JSON for `GET /search/web`.
pub fn format_results_json(query: &str, note: &str, results: &[SearchResult]) -> String {
    let mut out = format!(
        "{{\"ok\":true,\"query\":\"{}\",\"backend\":\"{}\",\"results\":[",
        json_escape_strict(query),
        json_escape_strict(note),
    );
    for (i, r) in results.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"title\":\"{}\",\"url\":\"{}\",\"snippet\":\"{}\",\"source\":\"{}\"}}",
            json_escape_strict(&r.title),
            json_escape_strict(&r.url),
            json_escape_strict(&r.snippet),
            r.source,
        ));
    }
    out.push_str("]}\n");
    out
}
