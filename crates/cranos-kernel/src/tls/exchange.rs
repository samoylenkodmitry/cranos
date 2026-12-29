use alloc::string::String;
use alloc::vec::Vec;
use embedded_tls::{
    Aes128GcmSha256, Aes256GcmSha384, TlsCipherSuite, TlsConfig, TlsConnection, TlsContext,
    TlsError,
};

use crate::cpu;
use crate::net::AsyncTcpStream;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    tls_next_read_take, tls_read_deadline_ns, write_tls_connect_err_into,
};
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::tls_bounded_read_cap;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::format_tls13_failed_err;

use super::scratch::TlsScratchGuard;
use super::socket::AsyncTlsSocket;
use super::verifier::CranOsProvider;

#[derive(Clone, Copy)]
struct TlsExchangeReq<'a> {
    ip: [u8; 4],
    host: &'a str,
    port: u16,
    request: &'a [u8],
    max_bytes: usize,
    timeout_ms: u64,
}

async fn exchange_with_suite_async<CS: TlsCipherSuite + 'static>(
    req: TlsExchangeReq<'_>,
    rx_rec: &mut [u8],
    tx_rec: &mut [u8],
    leaf_der: &mut Vec<u8>,
) -> Result<Vec<u8>, TlsError> {
    let tcp = AsyncTcpStream::connect(req.ip, req.port, req.timeout_ms)
        .await
        .map_err(|_| TlsError::IoError)?;
    let sock = AsyncTlsSocket { inner: tcp };
    let config = TlsConfig::new()
        .with_server_name(req.host)
        .enable_rsa_signatures();
    let mut conn: TlsConnection<'_, AsyncTlsSocket, CS> = TlsConnection::new(sock, rx_rec, tx_rec);
    conn.open(TlsContext::new(
        &config,
        CranOsProvider::<CS>::new(leaf_der),
    ))
    .await?;

    let mut sent = 0usize;
    while sent < req.request.len() {
        let n = conn.write(&req.request[sent..]).await?;
        if n == 0 {
            return Err(TlsError::ConnectionClosed);
        }
        sent += n;
    }
    conn.flush().await?;

    let mut out = Vec::with_capacity(req.max_bytes.min(8_192));
    let mut chunk = [0u8; 4096];
    let deadline = tls_read_deadline_ns(cpu::now_nanos(), req.timeout_ms);
    let mut read_err = false;
    while out.len() < req.max_bytes && cpu::now_nanos() < deadline {
        let read_cap = tls_bounded_read_cap(out.len(), req.max_bytes, chunk.len());
        match conn.read(&mut chunk[..read_cap]).await {
            Ok(0) => break,
            Ok(n) => {
                let take = tls_next_read_take(n, out.len(), req.max_bytes);
                out.extend_from_slice(&chunk[..take]);
                if take < n || crate::web::http_response_complete(&out) {
                    break;
                }
            }
            Err(TlsError::ConnectionClosed) => break,
            Err(e) => {
                if !out.is_empty() {
                    read_err = true;
                    break;
                }
                return Err(e);
            }
        }
    }
    if !read_err {
        let _ = conn.close().await;
    }
    Ok(out)
}

/// Connects over non-blocking TLS 1.3 with full Mozilla root CA verification, sends `request`,
/// and reads up to `max_bytes` of decrypted response payload.
pub async fn https_exchange_async(
    ip: [u8; 4],
    host: &str,
    port: u16,
    request: &[u8],
    max_bytes: usize,
    timeout_ms: u64,
) -> Result<Vec<u8>, String> {
    let mut scratch = TlsScratchGuard::acquire();
    let req = TlsExchangeReq {
        ip,
        host,
        port,
        request,
        max_bytes,
        timeout_ms,
    };
    let (rx_rec, tx_rec, leaf_der) = scratch.buffers_mut();
    match exchange_with_suite_async::<Aes128GcmSha256>(req, rx_rec, tx_rec, leaf_der).await {
        Ok(data) => Ok(data),
        Err(TlsError::IoError) => {
            let mut msg = String::with_capacity(48 + host.len());
            write_tls_connect_err_into(&mut msg, host);
            Err(msg)
        }
        Err(first_err) => {
            rx_rec.fill(0);
            tx_rec.fill(0);
            leaf_der.fill(0);
            leaf_der.clear();
            exchange_with_suite_async::<Aes256GcmSha384>(req, rx_rec, tx_rec, leaf_der)
                .await
                .map_err(|e| format_tls13_failed_err(host, &first_err, &e))
        }
    }
}
