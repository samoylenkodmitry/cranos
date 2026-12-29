use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_aux_hotpath::{
    SearchResultView, write_search_results_json_into, write_search_results_text_into,
};

use crate::net;
use crate::sync::SpinMutex;

use super::engines::{
    search_ddg_async, search_github_repos_async, search_searxng_async, search_wikipedia_async,
};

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

/// Single web search result.
#[derive(Clone)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub source: &'static str,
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
