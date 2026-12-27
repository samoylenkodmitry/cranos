//! Bare-metal HTTP/HTTPS client, HTML-to-Markdown extractor, and live web search.
//!
//! Supports `http://` and verified TLS 1.3 `https://`, redirect following, chunked transfer
//! decoding, DuckDuckGo HTML, Wikipedia JSON search API, GitHub API, and optional LAN SearXNG.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_audio_acpi_native_hotpath::{
    extract_http_body_in_place, parse_http_response_head, truncate_utf8_chars_prefix,
};
use cranos_runtime::kernel_aux_hotpath::{
    SearchResultView, contains_ascii_ignore_case, extract_html_attr_into, html_to_markdown_into,
    strip_tags_plain_into, write_search_results_json_into, write_search_results_text_into,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    decode_chunked_into, http_response_complete as http_response_complete_rt, parse_http_url,
    resolve_http_redirect_into, write_ddg_resolved_url_into, write_ddg_search_url_into,
    write_github_repo_title_into, write_github_search_url_into, write_http_get_request_into,
    write_http_url_error_into, write_searxng_search_url_into, write_storage_text_parts_into,
    write_web_dns_err_into, write_web_http_status_err_into, write_wikipedia_article_url_into,
    write_wikipedia_search_url_into,
};

use crate::net::{self, AsyncTcpStream};
use crate::openai::{JsonVal, parse_json};
use crate::sync::SpinMutex;
use crate::tls;

static SEARXNG_BASE_URL: SpinMutex<Option<String>> = SpinMutex::new(None);

/// Sets an optional self-hosted SearXNG base URL (e.g. `http://192.168.50.10:8080`).
pub fn set_searxng_url(url: &str) {
    let trimmed = url.trim().trim_end_matches('/');
    let mut guard = SEARXNG_BASE_URL.lock();
    if trimmed.is_empty() {
        *guard = None;
    } else if let Some(existing) = guard.as_mut() {
        existing.clear();
        existing.push_str(trimmed);
    } else {
        *guard = Some(String::from(trimmed));
    }
}

/// Returns the configured SearXNG base URL, if any.
pub fn searxng_url() -> Option<String> {
    SEARXNG_BASE_URL.lock().clone()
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

// Returns `true` once a raw HTTP/1.x response buffer holds the complete message body
// according to `Content-Length` or `Transfer-Encoding: chunked` (`0\r\n...\r\n`).
pub(crate) fn http_response_complete(raw: &[u8]) -> bool {
    http_response_complete_rt(raw)
}

fn decode_chunked(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    decode_chunked_into(raw, &mut out);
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
    let mut next_url = String::with_capacity(128);
    let mut req = String::with_capacity(256);
    for _hop in 0..=4 {
        let pu = parse_http_url(&current).map_err(|err| {
            let mut msg = String::with_capacity(48 + current.len());
            write_http_url_error_into(err, &current, &mut msg);
            msg
        })?;
        let ip = net::dns_resolve_async(pu.host).await.map_err(|e| {
            let mut msg = String::with_capacity(48 + pu.host.len() + e.len());
            write_web_dns_err_into(pu.host, e, &mut msg);
            msg
        })?;
        write_http_get_request_into(pu.path, pu.host, &mut req);
        let mut raw = if pu.https {
            tls::https_exchange_async(
                ip,
                pu.host,
                pu.port,
                req.as_bytes(),
                max_raw + 8192,
                timeout_ms,
            )
            .await?
        } else {
            http_plain_exchange_async(ip, pu.port, req.as_bytes(), max_raw + 8192, timeout_ms)
                .await?
        };
        let Some(head) = parse_http_response_head(&raw) else {
            let mut msg = String::with_capacity(32 + current.len());
            write_storage_text_parts_into("malformed HTTP response from ", &current, "", &mut msg);
            return Err(msg);
        };
        let status = head.status;
        if matches!(status, 301 | 302 | 303 | 307 | 308)
            && let Some(loc) = head.location
        {
            resolve_http_redirect_into(&pu, loc, &mut next_url);
            core::mem::swap(&mut current, &mut next_url);
            continue;
        }
        let content_type = head.content_type.map(String::from).unwrap_or_default();
        let body_offset = head.body_offset;
        let chunked = head.chunked;
        let content_len = head.content_len;

        let body = if chunked {
            let mut dec = decode_chunked(&raw[body_offset..]);
            if dec.len() > max_raw {
                dec.truncate(max_raw);
            }
            dec
        } else {
            extract_http_body_in_place(&mut raw, body_offset, content_len, max_raw);
            raw
        };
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
    let mut out = String::with_capacity(href.len());
    write_ddg_resolved_url_into(href, &mut out);
    out
}

async fn search_ddg_async(query: &str, limit: usize) -> Result<Vec<SearchResult>, String> {
    let mut url = String::with_capacity(64 + query.len() * 3);
    write_ddg_search_url_into(query, &mut url);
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
        let next_chunk = &after_gt[a_close + 4..];
        if href_buf.is_empty() {
            cursor = next_chunk;
            continue;
        }
        let title = strip_tags_plain(&after_gt[..a_close]);
        if title.is_empty() {
            cursor = next_chunk;
            continue;
        }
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
        out.push(SearchResult {
            title,
            url: parse_ddg_url(&href_buf),
            snippet,
            source: "ddg",
        });
        cursor = next_chunk;
    }
    Ok(out)
}

async fn search_wikipedia_async(query: &str, limit: usize) -> Result<Vec<SearchResult>, String> {
    let mut url = String::with_capacity(96 + query.len() * 3);
    write_wikipedia_search_url_into(query, limit, &mut url);
    let resp = fetch_url_async(&url, 96 * 1024, 6000).await?;
    if resp.status != 200 {
        let mut msg = String::with_capacity(32);
        write_web_http_status_err_into("Wikipedia", resp.status, &mut msg);
        return Err(msg);
    }
    let text = String::from_utf8_lossy(&resp.body);
    let root = parse_json(&text).ok_or_else(|| String::from("invalid Wikipedia JSON"))?;
    let items = root
        .get("query")
        .and_then(|q| q.get("search"))
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| String::from("missing search array in Wikipedia response"))?;
    let mut out = Vec::with_capacity(items.len().min(limit));
    for item in items.iter().take(limit) {
        let title = item.get("title").and_then(JsonVal::as_str).unwrap_or("");
        let snip = item.get("snippet").and_then(JsonVal::as_str).unwrap_or("");
        if !title.is_empty() {
            let mut article_url = String::with_capacity(36 + title.len() * 3);
            write_wikipedia_article_url_into(title, &mut article_url);
            out.push(SearchResult {
                title: String::from(title),
                url: article_url,
                snippet: strip_tags_plain(snip),
                source: "wikipedia",
            });
        }
    }
    Ok(out)
}

async fn search_github_repos_async(query: &str, limit: usize) -> Result<Vec<SearchResult>, String> {
    let mut url = String::with_capacity(96 + query.len() * 3);
    write_github_search_url_into(query, limit, &mut url);
    let resp = fetch_url_async(&url, 128 * 1024, 6000).await?;
    if resp.status != 200 {
        let mut msg = String::with_capacity(32);
        write_web_http_status_err_into("GitHub API", resp.status, &mut msg);
        return Err(msg);
    }
    let text = String::from_utf8_lossy(&resp.body);
    let root = parse_json(&text).ok_or_else(|| String::from("invalid GitHub JSON"))?;
    let items = root
        .get("items")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| String::from("missing items array in GitHub response"))?;
    let mut out = Vec::with_capacity(items.len().min(limit));
    for item in items.iter().take(limit) {
        let name = item
            .get("full_name")
            .and_then(JsonVal::as_str)
            .unwrap_or("");
        let html_url = item.get("html_url").and_then(JsonVal::as_str).unwrap_or("");
        let desc = item
            .get("description")
            .and_then(JsonVal::as_str)
            .unwrap_or("");
        let stars = item
            .get("stargazers_count")
            .and_then(JsonVal::as_u64)
            .unwrap_or(0);
        if !name.is_empty() {
            let mut title = String::with_capacity(name.len() + 20);
            write_github_repo_title_into(name, stars, &mut title);
            out.push(SearchResult {
                title,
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
    let mut url = String::with_capacity(base.len() + 48 + query.len() * 3);
    write_searxng_search_url_into(base, query, &mut url);
    let resp = fetch_url_async(&url, 160 * 1024, 6000).await?;
    if resp.status != 200 {
        let mut msg = String::with_capacity(32);
        write_web_http_status_err_into("SearXNG", resp.status, &mut msg);
        return Err(msg);
    }
    let text = String::from_utf8_lossy(&resp.body);
    let root = parse_json(&text).ok_or_else(|| String::from("invalid SearXNG JSON"))?;
    let items = root
        .get("results")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| String::from("missing results array in SearXNG response"))?;
    let mut out = Vec::with_capacity(items.len().min(limit));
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
            note.push_str("ddg=");
            note.push_str(&e);
            note.push_str("; ");
        }
    }
    match search_wikipedia_async(q, lim).await {
        Ok(r) => {
            note.push_str("wikipedia");
            Ok((r, note))
        }
        Err(e) => {
            note.push_str("wikipedia=");
            note.push_str(&e);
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
    let content_is_html = contains_ascii_ignore_case(&resp.content_type, "html");
    let body = match String::from_utf8(resp.body) {
        Ok(mut text) => {
            let is_html = content_is_html
                || text.trim_start().starts_with("<!")
                || text.trim_start().starts_with("<html");
            if is_html {
                html_to_markdown(&text, lim)
            } else {
                let keep = truncate_utf8_chars_prefix(&text, lim).len();
                text.truncate(keep);
                text
            }
        }
        Err(err) => {
            let raw_text = String::from_utf8_lossy(err.as_bytes());
            let is_html = content_is_html
                || raw_text.trim_start().starts_with("<!")
                || raw_text.trim_start().starts_with("<html");
            if is_html {
                html_to_markdown(&raw_text, lim)
            } else {
                String::from(truncate_utf8_chars_prefix(&raw_text, lim))
            }
        }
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
