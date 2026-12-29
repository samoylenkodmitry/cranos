use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_audio_acpi_native_hotpath::{
    extract_http_body_in_place, parse_http_response_head,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    decode_chunked_into, http_response_complete as http_response_complete_rt, parse_http_url,
    resolve_http_redirect_into, write_http_get_request_into, write_http_url_error_into,
    write_storage_text_parts_into, write_web_dns_err_into,
};

use crate::net::{self, AsyncTcpStream};
use crate::tls;

/// Decoded HTTP response.
pub struct HttpResponse {
    pub status: u16,
    pub final_url: String,
    pub content_type: String,
    pub body: Vec<u8>,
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
