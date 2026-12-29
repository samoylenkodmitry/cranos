use alloc::string::String;

use cranos_runtime::kernel_audio_acpi_native_hotpath::truncate_utf8_chars_prefix;
use cranos_runtime::kernel_aux_hotpath::{contains_ascii_ignore_case, html_to_markdown_into};

use crate::net;

use super::http::fetch_url_async;

// Converts raw HTML into compact, readable Markdown suitable for LLM context windows.
fn html_to_markdown(html: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(max_chars.min(html.len()));
    let mut href_buf = String::new();
    let mut text_buf = String::new();
    html_to_markdown_into(html, max_chars, &mut out, &mut href_buf, &mut text_buf);
    out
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
