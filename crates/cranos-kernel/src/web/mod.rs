//! Bare-metal HTTP/HTTPS client, HTML-to-Markdown extractor, and live web search.
//!
//! Supports `http://` and verified TLS 1.3 `https://`, redirect following, chunked transfer
//! decoding, DuckDuckGo HTML, Wikipedia JSON search API, GitHub API, and optional LAN SearXNG.

mod engines;
mod http;
mod markdown;
mod search;

#[cfg(feature = "desktop-demo")]
pub use http::fetch_url;
pub use http::fetch_url_async;
pub(crate) use http::http_response_complete;
pub use markdown::{web_fetch_markdown, web_fetch_markdown_async};
pub use search::{
    SearchResult, format_results_json, format_results_text, searxng_url, set_searxng_url,
    web_search, web_search_async,
};
