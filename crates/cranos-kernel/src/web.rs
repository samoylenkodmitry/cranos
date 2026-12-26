//! Bare-metal HTTP/HTTPS client, HTML-to-Markdown extractor, and live web search.
//!
//! Supports `http://` and verified TLS 1.3 `https://`, redirect following, chunked transfer
//! decoding, DuckDuckGo HTML, Wikipedia JSON search API, GitHub API, and optional LAN SearXNG.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use cranos_runtime::http_wire::url_decode_cow;
use cranos_runtime::kernel_aux_hotpath::{
    SearchResultView, contains_ascii_ignore_case, extract_html_attr_into, html_to_markdown_into,
    strip_tags_plain_into, write_search_results_json_into, write_search_results_text_into,
    write_url_encoded,
};

use crate::net::{self, AsyncTcpStream};
use crate::openai::{JsonVal, parse_json};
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
        let mut out = String::with_capacity(scheme.len() + 1 + loc.len());
        out.push_str(scheme);
        out.push(':');
        out.push_str(loc);
        return out;
    }
    let default_port = if base.https { 443 } else { 80 };
    let dir = if loc.starts_with('/') {
        ""
    } else {
        match base.path.rfind('/') {
            Some(i) => &base.path[..=i],
            None => "/",
        }
    };
    let mut out = String::with_capacity(scheme.len() + 10 + base.host.len() + dir.len() + loc.len());
    out.push_str(scheme);
    out.push_str("://");
    out.push_str(&base.host);
    if base.port != default_port {
        let _ = write!(out, ":{}", base.port);
    }
    out.push_str(dir);
    out.push_str(loc);
    out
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
                && contains_ascii_ignore_case(vv, "chunked")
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
    let mut out = Vec::with_capacity(max_bytes.min(16 * 1024));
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
        let mut req = String::with_capacity(224 + pu.path.len() + pu.host.len());
        let _ = write!(
            req,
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
                    && contains_ascii_ignore_case(vv, "chunked")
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
    write_url_encoded(&mut out, s);
    out
}

/// Percent-decodes a URL component.
pub fn url_decode(s: &str) -> String {
    url_decode_cow(s).into_owned()
}

/// Converts raw HTML into compact, readable Markdown suitable for LLM context windows.
pub fn html_to_markdown(html: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(max_chars.min(html.len()));
    let mut href_buf = String::new();
    let mut text_buf = String::new();
    html_to_markdown_into(html, max_chars, &mut out, &mut href_buf, &mut text_buf);
    out
}

fn strip_tags_plain(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    strip_tags_plain_into(s, &mut out);
    out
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
    if resp.status == 202
        || resp.status == 403
        || contains_ascii_ignore_case(&html, "anomaly-modal")
        || contains_ascii_ignore_case(&html, "bots use duckduckgo")
        || contains_ascii_ignore_case(&html, "verify you are human")
    {
        return Err(String::from("DuckDuckGo returned an anti-bot challenge"));
    }
    let mut out = Vec::with_capacity(limit);
    let mut href_buf = String::with_capacity(256);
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
        if !extract_html_attr_into(tag_inner, "href", &mut href_buf) {
            href_buf.clear();
        }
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
        if !title.is_empty() && !href_buf.is_empty() {
            out.push(SearchResult {
                title,
                url: parse_ddg_url(&href_buf),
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
    let eng = engine.as_deref().unwrap_or("auto");
    if eng.eq_ignore_ascii_case("searxng") {
        let base = searxng_url().ok_or_else(|| String::from("no SearXNG URL configured"))?;
        let r = search_searxng_async(&base, q, lim).await?;
        return Ok((r, String::from("searxng")));
    }
    if eng.eq_ignore_ascii_case("ddg") || eng.eq_ignore_ascii_case("duckduckgo") {
        return Ok((search_ddg_async(q, lim).await?, String::from("ddg")));
    }
    if eng.eq_ignore_ascii_case("wiki") || eng.eq_ignore_ascii_case("wikipedia") {
        return Ok((
            search_wikipedia_async(q, lim).await?,
            String::from("wikipedia"),
        ));
    }
    if eng.eq_ignore_ascii_case("gh") || eng.eq_ignore_ascii_case("github") {
        return Ok((
            search_github_repos_async(q, lim).await?,
            String::from("github"),
        ));
    }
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
        Err(e) => {
            let _ = write!(note, "ddg={}; ", e);
        }
    }
    match search_wikipedia_async(q, lim).await {
        Ok(r) => {
            note.push_str("wikipedia");
            Ok((r, note))
        }
        Err(e) => {
            let _ = write!(note, "wikipedia={}", e);
            Err(note)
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
    let is_html = contains_ascii_ignore_case(&resp.content_type, "html")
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
    let cap = 64
        + query.len()
        + note.len()
        + results
            .iter()
            .map(|r| r.title.len() + r.url.len() + r.snippet.len().min(240) + 32)
            .sum::<usize>();
    let mut out = String::with_capacity(cap);
    write_search_results_text_into(
        &mut out,
        query,
        note,
        results.len(),
        results.iter().map(|r| SearchResultView {
            title: &r.title,
            url: &r.url,
            snippet: &r.snippet,
            source: r.source,
        }),
    );
    out
}

/// Formats search results as JSON for `GET /search/web`.
pub fn format_results_json(query: &str, note: &str, results: &[SearchResult]) -> String {
    let cap = 64
        + query.len()
        + note.len()
        + results
            .iter()
            .map(|r| r.title.len() + r.url.len() + r.snippet.len() + r.source.len() + 64)
            .sum::<usize>();
    let mut out = String::with_capacity(cap);
    write_search_results_json_into(
        &mut out,
        query,
        note,
        results.iter().map(|r| SearchResultView {
            title: &r.title,
            url: &r.url,
            snippet: &r.snippet,
            source: r.source,
        }),
    );
    out
}
