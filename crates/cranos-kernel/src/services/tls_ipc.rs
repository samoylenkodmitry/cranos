use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_audio_acpi_native_hotpath::{
    extract_http_body_in_place, parse_http_response_head,
};
use cranos_runtime::service_ipc::{AuthorizedTlsHttp, HttpMethod, IpcCodecError, TlsHttpReply};
use cranos_runtime::stbridge_vfs_iommu_hotpath::decode_chunked_into;
use cranos_runtime::worker::{EACCES, EIO};

use super::broker::{
    HAS_IPC_ACTIVITY, IPC_TLS_TIMEOUT_MS, KernelServiceBroker, SERVICE_BROKER, push_u64_dec,
};

pub(crate) enum Ring3IpcStep {
    Reply(Vec<u8>),
    PendingTls(AuthorizedTlsHttp),
}

pub(crate) fn dispatch_ring3_ipc_step(
    proc_id: u64,
    req_frame: &[u8],
) -> Result<Ring3IpcStep, IpcCodecError> {
    let mut guard = SERVICE_BROKER.lock();
    HAS_IPC_ACTIVITY.store(true, Ordering::Release);
    let KernelServiceBroker {
        broker,
        provider,
        reply_scratch,
    } = &mut *guard;

    if let Ok((
        _,
        cranos_runtime::service_ipc::ServiceRequestRef::TlsHttpRequest {
            host, port, path, ..
        },
    )) = cranos_runtime::service_ipc::decode_request_ref(req_frame)
        && !provider.has_tls_fixture(host, port, path)
    {
        match broker.prepare_external_tls_http(proc_id, req_frame) {
            Ok(Some(auth)) => {
                if crate::net::is_airgap() {
                    let frame = broker.finish_external_tls_http(
                        auth.req_id,
                        auth.max_response_bytes,
                        Err(EACCES),
                    )?;
                    return Ok(Ring3IpcStep::Reply(frame));
                }
                return Ok(Ring3IpcStep::PendingTls(auth));
            }
            Ok(None) => {}
            Err(Ok(reply)) => return Ok(Ring3IpcStep::Reply(reply)),
            Err(Err(codec_err)) => return Err(codec_err),
        }
    }

    broker.dispatch_frame_vec_into_with(proc_id, req_frame, provider, reply_scratch)?;
    Ok(Ring3IpcStep::Reply(reply_scratch.clone()))
}

fn build_http11_request(auth: &AuthorizedTlsHttp) -> Vec<u8> {
    let method_str = match auth.method {
        HttpMethod::Get => "GET",
        HttpMethod::Head => "HEAD",
        HttpMethod::Post => "POST",
        HttpMethod::Put => "PUT",
        HttpMethod::Delete => "DELETE",
    };
    let mut req = String::with_capacity(128 + auth.host.len() + auth.path.len() + auth.body.len());
    req.push_str(method_str);
    req.push(' ');
    req.push_str(&auth.path);
    req.push_str(" HTTP/1.1\r\nHost: ");
    req.push_str(&auth.host);
    if auth.port != 443 {
        req.push(':');
        push_u64_dec(&mut req, u64::from(auth.port));
    }
    req.push_str("\r\nUser-Agent: CranOS-IPC/1\r\nConnection: close\r\n");
    for (k, v) in &auth.headers {
        if k.eq_ignore_ascii_case("host")
            || k.eq_ignore_ascii_case("connection")
            || k.eq_ignore_ascii_case("content-length")
        {
            continue;
        }
        req.push_str(k);
        req.push_str(": ");
        req.push_str(v);
        req.push_str("\r\n");
    }
    if !auth.body.is_empty() {
        req.push_str("Content-Length: ");
        push_u64_dec(&mut req, auth.body.len() as u64);
        req.push_str("\r\n");
    }
    req.push_str("\r\n");
    let mut bytes = req.into_bytes();
    bytes.extend_from_slice(&auth.body);
    bytes
}

pub(crate) fn execute_pending_tls_http(auth: AuthorizedTlsHttp) -> Result<Vec<u8>, IpcCodecError> {
    let outcome: Result<TlsHttpReply, i64> = if crate::net::is_airgap() {
        Err(EACCES)
    } else if !crate::net::is_ready() {
        Err(EIO)
    } else {
        crate::net::block_on_net(async {
            match crate::net::dns_resolve_async(&auth.host).await {
                Err(_) => Err(EIO),
                Ok(ip) => {
                    let raw_req = build_http11_request(&auth);
                    let max_wire = auth.max_response_bytes.saturating_add(4096);
                    match crate::tls::https_exchange_async(
                        ip,
                        &auth.host,
                        auth.port,
                        &raw_req,
                        max_wire,
                        IPC_TLS_TIMEOUT_MS,
                    )
                    .await
                    {
                        Err(_) => Err(EIO),
                        Ok(mut raw) => match parse_http_response_head(&raw) {
                            None => Err(EIO),
                            Some(head) => {
                                let status_code = head.status;
                                let mut headers = Vec::new();
                                if let Some(ct) = head.content_type {
                                    headers.push((String::from("Content-Type"), String::from(ct)));
                                }
                                let body_offset = head.body_offset;
                                let chunked = head.chunked;
                                let content_len = head.content_len;
                                let body = if chunked {
                                    let mut dec =
                                        Vec::with_capacity(raw.len().saturating_sub(body_offset));
                                    decode_chunked_into(&raw[body_offset..], &mut dec);
                                    if dec.len() > auth.max_response_bytes {
                                        dec.truncate(auth.max_response_bytes);
                                    }
                                    dec
                                } else {
                                    extract_http_body_in_place(
                                        &mut raw,
                                        body_offset,
                                        content_len,
                                        auth.max_response_bytes,
                                    );
                                    raw
                                };
                                Ok(TlsHttpReply {
                                    status_code,
                                    headers,
                                    body,
                                })
                            }
                        },
                    }
                }
            }
        })
    };

    let mut guard = SERVICE_BROKER.lock();
    let KernelServiceBroker {
        broker, provider, ..
    } = &mut *guard;
    if outcome.is_ok() {
        provider.tls_http_requests = provider.tls_http_requests.saturating_add(1);
    }
    broker.finish_external_tls_http(auth.req_id, auth.max_response_bytes, outcome)
}
