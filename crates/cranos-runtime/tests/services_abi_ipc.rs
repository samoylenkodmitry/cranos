// End-to-end integration tests for versioned `cranos-abi` service IPC client & broker across all
// five `cranpose-services` domains: audio playback, camera frame leases with explicit release,
// bounded revocable microphone streams, TLS HTTP, and scoped storage (+ preferences).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use cranos_runtime::audio::mic::MicBuffer;
use cranos_runtime::service_ipc::{
    CRANOS_ABI_IPC_MAGIC, CRANOS_ABI_IPC_VERSION, CameraFrame, HttpMethod, IpcCodecError,
    SERVICE_IPC_FLAG_REQUEST, SERVICE_IPC_HEADER_LEN, ServiceBroker, ServiceCapability,
    ServiceIpcHeader, ServiceKind, ServiceProvider, ServiceRequest, TlsHttpReply,
    decode_response_frame, encode_request_frame,
};
use cranos_runtime::service_ipc_client::{
    IpcServiceClient, ParsedHttpsUrl, ServiceClientError, ServiceIpcTransport, parse_https_url,
};
use cranos_runtime::worker::{EACCES, EINVAL, ENOSPC};

#[derive(Default)]
struct RecordingProvider {
    audio_opens: Vec<(u64, u64, u32, u8)>,
    audio_writes: Vec<(u64, u64, usize)>,
    audio_closes: Vec<(u64, u64)>,
    mic_opens: Vec<(u64, u64)>,
    mic_closes: Vec<(u64, u64)>,
    camera_leases_opened: Vec<(u64, u64, u32)>,
    camera_frames_released: Vec<(u64, u64, u64)>,
    camera_leases_released: Vec<(u64, u64)>,
    http_calls: Vec<(HttpMethod, String, u16, String, Vec<u8>)>,
    http_override_body: Option<Vec<u8>>,
}

impl ServiceProvider for RecordingProvider {
    fn on_audio_open(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<(), i64> {
        self.audio_opens
            .push((proc_id, lease_id, sample_rate_hz, channels));
        Ok(())
    }

    fn on_audio_write(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        _sample_rate_hz: u32,
        _channels: u8,
        pcm: &[u8],
    ) -> Result<(), i64> {
        self.audio_writes.push((proc_id, lease_id, pcm.len()));
        Ok(())
    }

    fn on_audio_close(&mut self, proc_id: u64, lease_id: u64) {
        self.audio_closes.push((proc_id, lease_id));
    }

    fn on_mic_open(&mut self, proc_id: u64, lease_id: u64) -> Result<(), i64> {
        self.mic_opens.push((proc_id, lease_id));
        Ok(())
    }

    fn on_mic_fill(
        &mut self,
        _proc_id: u64,
        _lease_id: u64,
        _buf: &mut MicBuffer,
    ) -> Result<(), i64> {
        Ok(())
    }

    fn on_mic_close(&mut self, proc_id: u64, lease_id: u64) {
        self.mic_closes.push((proc_id, lease_id));
    }

    fn on_camera_lease_acquired(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        device_id: u32,
    ) -> Result<(), i64> {
        self.camera_leases_opened
            .push((proc_id, lease_id, device_id));
        Ok(())
    }

    fn on_camera_frame_released(&mut self, proc_id: u64, lease_id: u64, frame_id: u64) {
        self.camera_frames_released
            .push((proc_id, lease_id, frame_id));
    }

    fn on_camera_lease_released(&mut self, proc_id: u64, lease_id: u64) {
        self.camera_leases_released.push((proc_id, lease_id));
    }

    fn on_tls_http(
        &mut self,
        _proc_id: u64,
        method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        _headers: &[(String, String)],
        body: &[u8],
    ) -> Result<TlsHttpReply, i64> {
        self.http_calls.push((
            method,
            String::from(host),
            port,
            String::from(path),
            body.to_vec(),
        ));
        let reply_body = self
            .http_override_body
            .take()
            .unwrap_or_else(|| format!("tls:{host}:{port}{path}").into_bytes());
        Ok(TlsHttpReply {
            status_code: 200,
            headers: vec![(String::from("Content-Type"), String::from("text/plain"))],
            body: reply_body,
        })
    }
}

struct BrokerTransport {
    proc_id: u64,
    broker: ServiceBroker,
    provider: RecordingProvider,
}

impl BrokerTransport {
    fn new(proc_id: u64) -> Self {
        Self {
            proc_id,
            broker: ServiceBroker::new(),
            provider: RecordingProvider::default(),
        }
    }
}

impl ServiceIpcTransport for BrokerTransport {
    fn exchange(&mut self, req_frame: &[u8], rx_buf: &mut [u8]) -> Result<usize, i64> {
        self.broker
            .dispatch_frame_into_with(self.proc_id, req_frame, &mut self.provider, rx_buf)
            .map_err(IpcCodecError::as_errno)
    }
}

#[test]
fn all_five_service_domains_roundtrip_revocation_and_isolation() {
    let proc_a = 101;
    let proc_b = 202;
    let mut client = IpcServiceClient::new(BrokerTransport::new(proc_a));

    // Grant all five domains + preferences to proc_a.
    let broker = &mut client.transport_mut().broker;
    let _audio_gid = broker
        .grant(
            proc_a,
            ServiceCapability::AudioPlayback {
                max_streams: 1,
                max_chunk_bytes: 1920,
                sample_rate_hz: 48_000,
                channels: 2,
            },
        )
        .unwrap();
    let _mic_gid = broker
        .grant(
            proc_a,
            ServiceCapability::MicStream {
                max_streams: 1,
                max_chunk_bytes: 512,
                buffer_capacity_bytes: 64,
            },
        )
        .unwrap();
    let _cam_gid = broker
        .grant(
            proc_a,
            ServiceCapability::CameraLease {
                device_id: 7,
                max_leases: 1,
                max_frame_bytes: 4096,
                max_inflight_frames: 2,
            },
        )
        .unwrap();
    let _tls_rw_gid = broker
        .grant(
            proc_a,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("api.cranos.org")],
                max_request_bytes: 512,
                max_response_bytes: 256,
                allow_write_methods: true,
            },
        )
        .unwrap();
    let _tls_ro_gid = broker
        .grant(
            proc_a,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("ro.cranos.org")],
                max_request_bytes: 512,
                max_response_bytes: 256,
                allow_write_methods: false,
            },
        )
        .unwrap();
    let _storage_ns_gid = broker
        .grant(
            proc_a,
            ServiceCapability::ScopedStorageNamespace {
                namespace: String::from("app.vault"),
                max_bytes: 128,
                max_keys: 2,
                allow_write: true,
            },
        )
        .unwrap();
    let _storage_ro_ns_gid = broker
        .grant(
            proc_a,
            ServiceCapability::ScopedStorageNamespace {
                namespace: String::from("app.readonly"),
                max_bytes: 128,
                max_keys: 2,
                allow_write: false,
            },
        )
        .unwrap();
    let storage_handle = broker
        .grant(
            proc_a,
            ServiceCapability::ScopedStorage {
                capacity_bytes: 64,
                allow_write: true,
                initial_data: b"seed".to_vec(),
            },
        )
        .unwrap();
    let _prefs_gid = broker
        .grant(
            proc_a,
            ServiceCapability::Preferences {
                namespace: String::from("app.settings"),
                max_bytes: 1024,
                max_keys: 8,
                allow_write: true,
            },
        )
        .unwrap();

    // 1. Audio playback lifecycle + bounds + close hook.
    let (audio_lease, max_chunk) = client.audio_open(48_000, 2).unwrap();
    assert_eq!(max_chunk, 1920);
    assert_eq!(client.transport().provider.audio_opens.len(), 1);
    assert_eq!(
        client.audio_write(audio_lease, &[0x11u8; 480]).unwrap(),
        480
    );
    assert_eq!(
        client.audio_write(audio_lease, &[0u8; 1924]),
        Err(ServiceClientError::NoSpace)
    );
    assert_eq!(
        client.audio_write(audio_lease, &[0u8; 3]),
        Err(ServiceClientError::Invalid)
    );
    // Cross-client spoof check: proc_b cannot touch proc_a's audio lease.
    client.transport_mut().proc_id = proc_b;
    assert_eq!(
        client.audio_write(audio_lease, &[0u8; 16]),
        Err(ServiceClientError::Revoked)
    );
    assert_eq!(
        client.audio_close(audio_lease),
        Err(ServiceClientError::Revoked)
    );
    client.transport_mut().proc_id = proc_a;
    client.audio_close(audio_lease).unwrap();
    assert_eq!(client.transport().provider.audio_closes.len(), 1);
    assert_eq!(
        client.transport().broker.telemetry().active_audio_streams,
        0
    );

    // 2. Camera frame leases with explicit release & backpressure.
    for seq in 0..3u8 {
        client
            .transport_mut()
            .broker
            .enqueue_camera_frame(
                7,
                CameraFrame {
                    width: 4,
                    height: 2,
                    bytes: vec![0xA0 + seq; 32],
                },
            )
            .unwrap();
    }
    assert_eq!(
        client.camera_acquire_lease(99),
        Err(ServiceClientError::Revoked)
    );
    let (cam_lease, max_frame_bytes) = client.camera_acquire_lease(7).unwrap();
    assert_eq!(max_frame_bytes, 4096);
    assert_eq!(client.transport().provider.camera_leases_opened.len(), 1);
    let f1 = client.camera_acquire_frame(cam_lease).unwrap();
    let f2 = client.camera_acquire_frame(cam_lease).unwrap();
    assert_eq!(f1.bytes, vec![0xA0; 32]);
    assert_eq!(f2.bytes, vec![0xA1; 32]);
    // Bound reached: max_inflight_frames == 2 blocks 3rd frame until explicit release.
    assert_eq!(
        client.camera_acquire_frame(cam_lease),
        Err(ServiceClientError::Again)
    );
    // Cross-client frame release spoof must fail closed.
    client.transport_mut().proc_id = proc_b;
    assert_eq!(
        client.camera_release_frame(cam_lease, f1.frame_id),
        Err(ServiceClientError::Revoked)
    );
    client.transport_mut().proc_id = proc_a;
    client.camera_release_frame(cam_lease, f1.frame_id).unwrap();
    // Double release fails closed.
    assert_eq!(
        client.camera_release_frame(cam_lease, f1.frame_id),
        Err(ServiceClientError::Revoked)
    );
    let f3 = client.camera_acquire_frame(cam_lease).unwrap();
    assert_eq!(f3.bytes, vec![0xA2; 32]);
    client.camera_release_frame(cam_lease, f2.frame_id).unwrap();
    client.camera_release_frame(cam_lease, f3.frame_id).unwrap();
    client.camera_release_lease(cam_lease).unwrap();
    assert_eq!(client.transport().provider.camera_frames_released.len(), 3);
    assert_eq!(client.transport().provider.camera_leases_released.len(), 1);
    assert_eq!(
        client.transport().broker.telemetry().active_camera_leases,
        0
    );
    assert_eq!(
        client.transport().broker.telemetry().active_camera_frames,
        0
    );

    // 3. Bounded revocable microphone stream + immediate mid-stream revocation.
    let (mic_lease, mic_max_chunk) = client.mic_open().unwrap();
    assert_eq!(mic_max_chunk, 512);
    assert!(client.transport().broker.has_active_mic_capture());
    assert_eq!(client.transport().provider.mic_opens.len(), 1);
    // Push 100 bytes into a 64-byte bounded ring -> oldest 36 bytes dropped, latest 64 kept.
    let mut pcm_in = [0u8; 100];
    for (i, b) in pcm_in.iter_mut().enumerate() {
        *b = i as u8;
    }
    assert_eq!(
        client
            .transport_mut()
            .broker
            .push_mic_pcm_for_proc(proc_a, &pcm_in),
        1
    );
    let mut pcm_out = [0u8; 128];
    let n = client.mic_read_into(mic_lease, &mut pcm_out).unwrap();
    assert_eq!(n, 64);
    assert_eq!(&pcm_out[..64], &pcm_in[36..100]);

    // Queue fresh samples, then REVOKE MicStream mid-stream before client reads again.
    assert_eq!(
        client
            .transport_mut()
            .broker
            .push_mic_pcm_for_proc(proc_a, &[0x5Au8; 32]),
        1
    );
    let BrokerTransport {
        broker, provider, ..
    } = client.transport_mut();
    let rev = broker.revoke_domain_with(proc_a, ServiceKind::MicStream, provider);
    assert_eq!(rev.grants_revoked, 1);
    assert_eq!(rev.mic_streams_closed, 1);
    assert!(!broker.has_active_mic_capture());
    assert_eq!(provider.mic_closes.len(), 1);
    // Pushing samples after revocation feeds 0 streams.
    assert_eq!(broker.push_mic_pcm_for_proc(proc_a, &[0xEEu8; 16]), 0);
    // Immediate fail-closed Revoked error; buffer untouched (0 samples leaked post-revoke).
    let mut post_revoke = [0xCCu8; 32];
    assert_eq!(
        client.mic_read_into(mic_lease, &mut post_revoke),
        Err(ServiceClientError::Revoked)
    );
    assert_eq!(post_revoke, [0xCCu8; 32]);
    assert_eq!(client.mic_open(), Err(ServiceClientError::Revoked));

    // 4. TLS HTTP URL parser + capability-scoped requests.
    assert_eq!(
        parse_https_url("https://api.cranos.org/v1/items?ok=1"),
        Ok(ParsedHttpsUrl {
            host: "api.cranos.org",
            port: 443,
            path: "/v1/items?ok=1",
        })
    );
    for bad in [
        "http://api.cranos.org/v1",
        "https://user:pass@api.cranos.org/v1",
        "https://api.cranos.org:0/v1",
        "https://api.cranos.org/../secret",
        "https://api.cranos.org/bad\\path",
        "https://",
    ] {
        assert_eq!(
            parse_https_url(bad),
            Err(ServiceClientError::Invalid),
            "{bad}"
        );
    }
    let reply = client
        .tls_https_url_request(
            HttpMethod::Post,
            "https://api.cranos.org/v1/echo",
            &[(String::from("X-Test"), String::from("1"))],
            b"ping",
        )
        .unwrap();
    assert_eq!(reply.status_code, 200);
    assert_eq!(reply.body, b"tls:api.cranos.org:443/v1/echo");
    // Ungranted host -> Revoked (zero upstream calls!).
    let calls_before = client.transport().provider.http_calls.len();
    assert_eq!(
        client.tls_https_url_request(HttpMethod::Get, "https://evil.example/data", &[], &[]),
        Err(ServiceClientError::Revoked)
    );
    // Read-only host rejects mutating POST.
    assert_eq!(
        client.tls_https_url_request(HttpMethod::Post, "https://ro.cranos.org/write", &[], b"x"),
        Err(ServiceClientError::Revoked)
    );
    // Oversized body rejected before touching provider.
    assert_eq!(
        client.tls_https_url_request(
            HttpMethod::Post,
            "https://api.cranos.org/big",
            &[],
            &[0x41u8; 600],
        ),
        Err(ServiceClientError::NoSpace)
    );
    assert_eq!(client.transport().provider.http_calls.len(), calls_before);
    // Oversized response from provider rejected fail-closed.
    client.transport_mut().provider.http_override_body = Some(vec![0x7Au8; 300]);
    assert_eq!(
        client.tls_https_url_request(HttpMethod::Get, "https://api.cranos.org/huge", &[], &[]),
        Err(ServiceClientError::NoSpace)
    );

    // 5. Scoped storage (private binary namespace + opaque handle) + preferences.
    assert_eq!(client.storage_ns_read("app.vault", "k1").unwrap(), None);
    client
        .storage_ns_write("app.vault", "k2", &[0x00, 0xFF, 0x10, 0x20])
        .unwrap();
    client
        .storage_ns_write("app.vault", "k1", &[0xDE, 0xAD, 0xBE, 0xEF])
        .unwrap();
    assert_eq!(
        client.storage_ns_list("app.vault").unwrap(),
        vec![String::from("k1"), String::from("k2")]
    );
    assert_eq!(
        client.storage_ns_read("app.vault", "k1").unwrap(),
        Some(vec![0xDE, 0xAD, 0xBE, 0xEF])
    );
    // Quota: max_keys == 2 blocks a 3rd distinct key; byte quota blocks > 128 bytes.
    assert_eq!(
        client.storage_ns_write("app.vault", "k3", b"x"),
        Err(ServiceClientError::NoSpace)
    );
    assert_eq!(
        client.storage_ns_write("app.vault", "k1", &[0u8; 128]),
        Err(ServiceClientError::NoSpace)
    );
    // Traversal, ungranted namespace, and read-only namespace fail closed.
    assert_eq!(
        client.storage_ns_read("app.vault", "../escape"),
        Err(ServiceClientError::Invalid)
    );
    assert_eq!(
        client.storage_ns_write("../evil", "k", b"1"),
        Err(ServiceClientError::Invalid)
    );
    assert_eq!(
        client.storage_ns_read("other.ns", "k1"),
        Err(ServiceClientError::Revoked)
    );
    assert_eq!(
        client.storage_ns_write("app.readonly", "k1", b"no"),
        Err(ServiceClientError::Revoked)
    );
    client.storage_ns_delete("app.vault", "k1").unwrap();
    assert_eq!(
        client.storage_ns_list("app.vault").unwrap(),
        vec![String::from("k2")]
    );

    // Opaque storage handle round-trip + cross-client isolation.
    let st = client.storage_stat(storage_handle.0).unwrap();
    assert_eq!((st.size, st.capacity, st.writable), (4, 64, true));
    assert_eq!(
        client.storage_write(storage_handle.0, 4, b":ok").unwrap(),
        3
    );
    let mut rd = [0u8; 16];
    let rd_n = client
        .storage_read_into(storage_handle.0, 0, &mut rd)
        .unwrap();
    assert_eq!(&rd[..rd_n], b"seed:ok");
    client.storage_truncate(storage_handle.0, 4).unwrap();
    client.transport_mut().proc_id = proc_b;
    assert_eq!(
        client.storage_stat(storage_handle.0),
        Err(ServiceClientError::Revoked)
    );
    client.transport_mut().proc_id = proc_a;

    // Preferences round-trip.
    client.prefs_set("app.settings", "theme", "dark").unwrap();
    assert_eq!(
        client
            .prefs_get("app.settings", "theme")
            .unwrap()
            .as_deref(),
        Some("dark")
    );
    assert_eq!(
        client.prefs_keys("app.settings").unwrap(),
        vec![String::from("theme")]
    );
    client.prefs_remove("app.settings", "theme").unwrap();
    assert_eq!(client.prefs_get("app.settings", "theme").unwrap(), None);
}

#[test]
fn version_mismatch_malformed_frames_and_crash_zero_leak_reclaim() {
    let proc_id = 777;
    let mut client = IpcServiceClient::new(BrokerTransport::new(proc_id));

    {
        let broker = &mut client.transport_mut().broker;
        broker
            .grant(
                proc_id,
                ServiceCapability::AudioPlayback {
                    max_streams: 1,
                    max_chunk_bytes: 1024,
                    sample_rate_hz: 48_000,
                    channels: 2,
                },
            )
            .unwrap();
        broker
            .grant(
                proc_id,
                ServiceCapability::MicStream {
                    max_streams: 1,
                    max_chunk_bytes: 512,
                    buffer_capacity_bytes: 512,
                },
            )
            .unwrap();
        broker
            .grant(
                proc_id,
                ServiceCapability::CameraLease {
                    device_id: 1,
                    max_leases: 1,
                    max_frame_bytes: 256,
                    max_inflight_frames: 2,
                },
            )
            .unwrap();
        broker
            .grant(
                proc_id,
                ServiceCapability::ScopedStorage {
                    capacity_bytes: 32,
                    allow_write: true,
                    initial_data: vec![1, 2, 3],
                },
            )
            .unwrap();
        for i in 0..2u8 {
            broker
                .enqueue_camera_frame(
                    1,
                    CameraFrame {
                        width: 2,
                        height: 2,
                        bytes: vec![i; 16],
                    },
                )
                .unwrap();
        }
    }

    // Open all domains and deliberately hold two unreturned camera frames.
    let (audio_lease, _) = client.audio_open(48_000, 2).unwrap();
    client.audio_write(audio_lease, &[0x22u8; 64]).unwrap();
    let (_mic_lease, _) = client.mic_open().unwrap();
    let (cam_lease, _) = client.camera_acquire_lease(1).unwrap();
    let _f1 = client.camera_acquire_frame(cam_lease).unwrap();
    let _f2 = client.camera_acquire_frame(cam_lease).unwrap();

    // Version mismatch and malformed wire frames must fail closed without altering live state.
    let before = client.transport().broker.telemetry();
    let mut bad_ver = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION + 1,
        kind: ServiceKind::MicStream,
        op: 1,
        flags: SERVICE_IPC_FLAG_REQUEST,
        reserved: 0,
        req_id: 999,
        status: 0,
        payload_len: 0,
    }
    .encode();
    assert_eq!(
        client.exchange_raw(&bad_ver),
        Err(ServiceClientError::Invalid)
    );
    bad_ver[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    assert_eq!(
        client.exchange_raw(&bad_ver),
        Err(ServiceClientError::Invalid)
    );
    assert_eq!(
        client.exchange_raw(&[0u8; SERVICE_IPC_HEADER_LEN - 4]),
        Err(ServiceClientError::Invalid)
    );
    assert_eq!(client.transport().broker.telemetry(), before);

    // Simulate sudden process crash / teardown -> 100% deterministic reclamation across all domains.
    let BrokerTransport {
        broker, provider, ..
    } = client.transport_mut();
    let summary = broker.revoke_process_with(proc_id, provider);
    assert_eq!(summary.grants_revoked, 4);
    assert_eq!(summary.audio_streams_closed, 1);
    assert_eq!(summary.mic_streams_closed, 1);
    assert_eq!(summary.camera_leases_closed, 1);
    assert_eq!(summary.camera_frames_reclaimed, 2);
    assert_eq!(summary.storage_handles_closed, 1);
    assert_eq!(provider.audio_closes.len(), 1);
    assert_eq!(provider.mic_closes.len(), 1);
    assert_eq!(provider.camera_frames_released.len(), 2);
    assert_eq!(provider.camera_leases_released.len(), 1);

    let after = broker.telemetry();
    assert_eq!(after.active_grants, 0);
    assert_eq!(after.active_audio_streams, 0);
    assert_eq!(after.active_mic_streams, 0);
    assert_eq!(after.active_camera_leases, 0);
    assert_eq!(after.active_camera_frames, 0);
    assert_eq!(after.active_storage_handles, 0);
    assert!(!broker.has_active_mic_capture());
}

#[test]
fn external_tls_http_prepare_and_finish_enforces_grants_and_response_caps() {
    let mut broker = ServiceBroker::new();
    let proc_id = 55;
    broker
        .grant(
            proc_id,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("secure.cranos.org")],
                max_request_bytes: 256,
                max_response_bytes: 64,
                allow_write_methods: false,
            },
        )
        .unwrap();

    // Non-TLS frame returns Ok(None) so normal dispatch handles it.
    let non_tls = encode_request_frame(1, &ServiceRequest::MicOpenStream).unwrap();
    assert_eq!(
        broker.prepare_external_tls_http(proc_id, &non_tls),
        Ok(None)
    );

    // Unauthorized host fails closed immediately with encoded EACCES reply.
    let denied_req = encode_request_frame(
        2,
        &ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Get,
            host: String::from("ungranted.example"),
            port: 443,
            path: String::from("/"),
            headers: Vec::new(),
            body: Vec::new(),
        },
    )
    .unwrap();
    let denied_reply = broker
        .prepare_external_tls_http(proc_id, &denied_req)
        .unwrap_err()
        .unwrap();
    let (rid, kind, _, outcome) = decode_response_frame(&denied_reply).unwrap();
    assert_eq!((rid, kind, outcome), (2, ServiceKind::TlsHttp, Err(EACCES)));

    // Mutating POST on read-only grant fails closed with EACCES.
    let post_req = encode_request_frame(
        3,
        &ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Post,
            host: String::from("secure.cranos.org"),
            port: 443,
            path: String::from("/push"),
            headers: Vec::new(),
            body: b"abc".to_vec(),
        },
    )
    .unwrap();
    let post_reply = broker
        .prepare_external_tls_http(proc_id, &post_req)
        .unwrap_err()
        .unwrap();
    assert_eq!(decode_response_frame(&post_reply).unwrap().3, Err(EACCES));

    // Path traversal fails closed with EINVAL.
    let trav_req = encode_request_frame(
        4,
        &ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Get,
            host: String::from("secure.cranos.org"),
            port: 443,
            path: String::from("/a/../secret"),
            headers: Vec::new(),
            body: Vec::new(),
        },
    )
    .unwrap();
    let trav_reply = broker
        .prepare_external_tls_http(proc_id, &trav_req)
        .unwrap_err()
        .unwrap();
    assert_eq!(decode_response_frame(&trav_reply).unwrap().3, Err(EINVAL));

    // Authorized GET yields AuthorizedTlsHttp, and finish_external_tls_http enforces max_response_bytes.
    let ok_req = encode_request_frame(
        5,
        &ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Get,
            host: String::from("SECURE.CRANOS.ORG"),
            port: 443,
            path: String::from("/status"),
            headers: vec![(String::from("Accept"), String::from("application/json"))],
            body: Vec::new(),
        },
    )
    .unwrap();
    let auth = broker
        .prepare_external_tls_http(proc_id, &ok_req)
        .unwrap()
        .expect("authorized TLS request");
    assert_eq!(auth.host, "secure.cranos.org");
    assert_eq!(auth.max_response_bytes, 64);

    let ok_frame = broker
        .finish_external_tls_http(
            auth.req_id,
            auth.max_response_bytes,
            Ok(TlsHttpReply {
                status_code: 200,
                headers: vec![(
                    String::from("Content-Type"),
                    String::from("application/json"),
                )],
                body: b"{\"ok\":true}".to_vec(),
            }),
        )
        .unwrap();
    let (_, _, _, ok_resp) = decode_response_frame(&ok_frame).unwrap();
    assert!(ok_resp.is_ok());

    let big_frame = broker
        .finish_external_tls_http(
            6,
            auth.max_response_bytes,
            Ok(TlsHttpReply {
                status_code: 200,
                headers: Vec::new(),
                body: vec![0x41u8; 80],
            }),
        )
        .unwrap();
    assert_eq!(decode_response_frame(&big_frame).unwrap().3, Err(ENOSPC));
    assert_eq!(BTreeMap::<u64, u64>::new().len(), 0);
}
