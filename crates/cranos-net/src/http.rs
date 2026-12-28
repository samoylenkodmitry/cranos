//! HTTP/1.1 request/response wire helpers, URL/query/JSON parameter parsing, SSE chunk framing,
//! Bearer token verification, and structured JSON error formatters.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

pub use cranos_runtime::http_wire::{
    append_chunked_frame, append_http_response_head, check_bearer_auth,
    extract_json_object_field_ref, parse_http_request_line, query_param_cow, url_decode_cow,
    write_json_escaped,
};
pub use cranos_runtime::kernel_net_process_hotpath::{
    HttpGetTarget, build_http_get_request_into, parse_http_get_url, write_json_error_into,
    write_json_ok_error_into, write_json_ok_error_squote_into, write_serde_error_json_into,
};
pub use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::write_net_http_get_fallback_into;

/// Standard SSE HTTP/1.1 chunked response preamble.
pub const SSE_RESPONSE_HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n";

/// Parsed HTTP/1.1 request slices borrowing directly from the raw request buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HttpRequestContext<'a> {
    /// HTTP method (`GET`, `POST`, `DELETE`, `OPTIONS`, ...).
    pub method: &'a str,
    /// Full request target including optional query string.
    pub path: &'a str,
    /// Path component preceding any `?query`.
    pub path_base: &'a str,
    /// Raw header section preceding `\r\n\r\n`.
    pub hdr_part: &'a str,
    /// Raw request body following `\r\n\r\n`.
    pub body_part: &'a str,
}

/// Splits raw HTTP request text into `(hdr_part, body_part)` and parses the request line.
pub fn parse_http_request(raw: &str) -> HttpRequestContext<'_> {
    let (hdr_part, body_part) = raw.split_once("\r\n\r\n").unwrap_or((raw, ""));
    let (method, path, path_base) = parse_http_request_line(hdr_part);
    HttpRequestContext {
        method,
        path,
        path_base,
        hdr_part,
        body_part,
    }
}

/// Maps an HTTP status code from the dev-loop API to its canonical status line.
pub fn dev_http_status(code: u16) -> &'static str {
    match code {
        400 => "400 Bad Request",
        403 => "403 Forbidden",
        404 => "404 Not Found",
        409 => "409 Conflict",
        500 => "500 Internal Server Error",
        501 => "501 Not Implemented",
        503 => "503 Service Unavailable",
        _ => "422 Unprocessable Entity",
    }
}

/// Percent-decodes a URL component into an owned `String`.
pub fn url_decode(raw: &str) -> String {
    url_decode_cow(raw).into_owned()
}

/// Extracts and percent-decodes query parameter `key` from `path`, if present.
pub fn query_param(path: &str, key: &str) -> Option<String> {
    query_param_cow(path, key).map(Cow::into_owned)
}

/// Extracts a raw JSON object value for `key` from `body`, if present.
pub fn extract_json_object_field(body: &str, key: &str) -> Option<String> {
    extract_json_object_field_ref(body, key).map(String::from)
}

/// Appends a complete HTTP/1.1 response (headers + body) into `dst`.
pub fn append_http_response(
    dst: &mut Vec<u8>,
    status: &str,
    content_type: &str,
    extra_hdrs: &str,
    body: &[u8],
    keep_alive: bool,
) {
    append_http_response_head(
        dst,
        status,
        content_type,
        extra_hdrs,
        body.len(),
        keep_alive,
    );
    dst.extend_from_slice(body);
}

/// Appends the HTTP/1.1 chunked SSE stream headers into `dst`.
pub fn append_sse_headers(dst: &mut Vec<u8>) {
    dst.extend_from_slice(SSE_RESPONSE_HEAD.as_bytes());
}

/// Appends one chunked SSE payload frame into `dst`.
pub fn append_sse_chunk(dst: &mut Vec<u8>, data: &[u8]) {
    if !data.is_empty() {
        append_chunked_frame(dst, data);
    }
}

/// Appends the terminal zero-length chunked transfer trailer (`0\r\n\r\n`) into `dst`.
pub fn append_sse_eof(dst: &mut Vec<u8>) {
    dst.extend_from_slice(b"0\r\n\r\n");
}

/// Formats an HTTP/1.1 `GET` request for `(path, host)` into `out` (using the fast stack path
/// when it fits in 1 KiB, falling back cleanly for arbitrarily long targets).
pub fn build_http_get_request(path: &str, host: &str) -> Vec<u8> {
    let mut stack = [0u8; 1024];
    if let Some(len) = build_http_get_request_into(path, host, &mut stack) {
        stack[..len].to_vec()
    } else {
        let mut req = String::with_capacity(path.len() + host.len() + 72);
        write_net_http_get_fallback_into(path, host, &mut req);
        req.into_bytes()
    }
}

/// Formats `{"ok":false,"error":<debug-escaped>}\n` into `out`.
pub fn write_debug_ok_error_into(out: &mut String, err: &str) {
    out.reserve(err.len() + 28);
    let _ = writeln!(out, "{{\"ok\":false,\"error\":{err:?}}}");
}
