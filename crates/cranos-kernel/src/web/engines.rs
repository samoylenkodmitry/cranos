use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_aux_hotpath::{
    contains_ascii_ignore_case, extract_html_attr_into, strip_tags_plain_into,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_ddg_resolved_url_into, write_ddg_search_url_into, write_github_repo_title_into,
    write_github_search_url_into, write_searxng_search_url_into, write_web_http_status_err_into,
    write_wikipedia_article_url_into, write_wikipedia_search_url_into,
};

use crate::openai::{JsonVal, parse_json};

use super::http::fetch_url_async;
use super::search::SearchResult;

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

pub(super) async fn search_ddg_async(
    query: &str,
    limit: usize,
) -> Result<Vec<SearchResult>, String> {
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

pub(super) async fn search_wikipedia_async(
    query: &str,
    limit: usize,
) -> Result<Vec<SearchResult>, String> {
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

pub(super) async fn search_github_repos_async(
    query: &str,
    limit: usize,
) -> Result<Vec<SearchResult>, String> {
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

pub(super) async fn search_searxng_async(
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
