use std::collections::BTreeMap;

use cranos_runtime::service_ipc::{
    BrokerTelemetry, CRANOS_ABI_IPC_MAGIC, CRANOS_ABI_IPC_VERSION, CameraFrame, GrantId,
    HttpMethod, IpcCodecError, MAX_AUDIO_CHUNK_BYTES, MAX_CAMERA_FRAME_BYTES,
    MAX_GRANTS_PER_PROCESS, MAX_HTTP_RESPONSE_BYTES, MAX_MIC_CHUNK_BYTES,
    MAX_PREFS_NAMESPACE_BYTES, MAX_STORAGE_OBJECT_BYTES, SERVICE_IPC_FLAG_RESPONSE,
    SERVICE_IPC_HEADER_LEN, SERVICE_IPC_MAX_PAYLOAD, ServiceBroker, ServiceCapability,
    ServiceIpcHeader, ServiceKind, ServiceProvider, ServiceRequest, ServiceResponse, TlsHttpReply,
    decode_request_frame, decode_response_frame, encode_request_frame, encode_request_into,
    encode_response_frame,
};
use cranos_runtime::worker::{EACCES, EAGAIN, EEXIST, EINVAL, EIO, ENOSPC};

#[derive(Default)]
struct RecordingProvider {
    audio_writes: Vec<(u64, u64, Vec<u8>)>,
    audio_closes: Vec<(u64, u64)>,
    mic_fills: Vec<(u64, u64)>,
    queued_mic_data: BTreeMap<u64, Vec<u8>>,
    camera_releases: Vec<(u64, u64, u64)>,
    camera_lease_closes: Vec<(u64, u64)>,
    http_calls: usize,
    http_next_body: Vec<u8>,
    http_next_headers: Vec<(String, String)>,
}

impl ServiceProvider for RecordingProvider {
    fn on_audio_write(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        _sample_rate_hz: u32,
        _channels: u8,
        pcm: &[u8],
    ) -> Result<(), i64> {
        self.audio_writes.push((proc_id, lease_id, pcm.to_vec()));
        Ok(())
    }

    fn on_audio_close(&mut self, proc_id: u64, lease_id: u64) {
        self.audio_closes.push((proc_id, lease_id));
    }

    fn on_mic_fill(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        buf: &mut cranos_runtime::audio::mic::MicBuffer,
    ) -> Result<(), i64> {
        self.mic_fills.push((proc_id, lease_id));
        if let Some(chunk) = self.queued_mic_data.remove(&lease_id) {
            buf.push_pcm(&chunk);
        }
        Ok(())
    }

    fn on_camera_frame_released(&mut self, proc_id: u64, lease_id: u64, frame_id: u64) {
        self.camera_releases.push((proc_id, lease_id, frame_id));
    }

    fn on_camera_lease_released(&mut self, proc_id: u64, lease_id: u64) {
        self.camera_lease_closes.push((proc_id, lease_id));
    }

    fn on_tls_http(
        &mut self,
        _proc_id: u64,
        _method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        _headers: &[(String, String)],
        _body: &[u8],
    ) -> Result<TlsHttpReply, i64> {
        self.http_calls += 1;
        let body = if self.http_next_body.is_empty() {
            format!("ok:{host}:{port}{path}").into_bytes()
        } else {
            core::mem::take(&mut self.http_next_body)
        };
        let headers = core::mem::take(&mut self.http_next_headers);
        Ok(TlsHttpReply {
            status_code: 200,
            headers,
            body,
        })
    }
}

#[test]
fn versioned_codec_round_trips_all_request_and_response_variants() {
    let requests = [
        ServiceRequest::PreferencesGet {
            namespace: String::from("app.notes"),
            key: String::from("theme"),
        },
        ServiceRequest::PreferencesSet {
            namespace: String::from("app.notes"),
            key: String::from("theme"),
            value: String::from("dark"),
        },
        ServiceRequest::PreferencesRemove {
            namespace: String::from("app.notes"),
            key: String::from("theme"),
        },
        ServiceRequest::PreferencesKeys {
            namespace: String::from("app.notes"),
        },
        ServiceRequest::AudioOpenStream {
            sample_rate_hz: 48_000,
            channels: 2,
        },
        ServiceRequest::AudioWritePcm {
            lease_id: 77,
            pcm: vec![1, 2, 3, 4],
        },
        ServiceRequest::AudioCloseStream { lease_id: 77 },
        ServiceRequest::MicOpenStream,
        ServiceRequest::MicReadPcm {
            lease_id: 88,
            max_bytes: 512,
        },
        ServiceRequest::MicCloseStream { lease_id: 88 },
        ServiceRequest::CameraAcquireLease { device_id: 3 },
        ServiceRequest::CameraAcquireFrame { lease_id: 99 },
        ServiceRequest::CameraReleaseFrame {
            lease_id: 99,
            frame_id: 1001,
        },
        ServiceRequest::CameraReleaseLease { lease_id: 99 },
        ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Post,
            host: String::from("api.cranos.org"),
            port: 443,
            path: String::from("/v1/items?limit=10"),
            headers: vec![
                (String::from("Accept"), String::from("application/json")),
                (String::from("X-Trace"), String::from("abc-123")),
            ],
            body: b"{\"hello\":\"world\"}".to_vec(),
        },
        ServiceRequest::StorageStat { handle_id: 55 },
        ServiceRequest::StorageRead {
            handle_id: 55,
            offset: 8,
            len: 64,
        },
        ServiceRequest::StorageWrite {
            handle_id: 55,
            offset: 4,
            data: vec![0xAA, 0xBB, 0xCC],
        },
        ServiceRequest::StorageTruncate {
            handle_id: 55,
            new_len: 12,
        },
    ];

    for (idx, req) in requests.iter().enumerate() {
        let req_id = (idx as u64) + 100;
        let frame = encode_request_frame(req_id, req).unwrap();
        let (decoded_id, decoded_req) = decode_request_frame(&frame).unwrap();
        assert_eq!(decoded_id, req_id);
        assert_eq!(&decoded_req, req);

        // Verify zero-allocation scratch encoder produces identical bytes.
        let mut scratch = vec![0u8; frame.len()];
        let n = encode_request_into(req_id, req, &mut scratch).unwrap();
        assert_eq!(&scratch[..n], frame.as_slice());

        // Short scratch buffer must fail cleanly with OutputBufferTooSmall.
        let mut tiny = [0u8; SERVICE_IPC_HEADER_LEN - 1];
        assert!(matches!(
            encode_request_into(req_id, req, &mut tiny),
            Err(IpcCodecError::OutputBufferTooSmall { .. })
        ));
    }

    let response_cases = [
        (
            ServiceKind::Preferences,
            1u16,
            Ok(ServiceResponse::PreferencesValue(None)),
        ),
        (
            ServiceKind::Preferences,
            1,
            Ok(ServiceResponse::PreferencesValue(Some(String::from(
                "midnight",
            )))),
        ),
        (
            ServiceKind::Preferences,
            2,
            Ok(ServiceResponse::Ack),
        ),
        (
            ServiceKind::Preferences,
            4,
            Ok(ServiceResponse::PreferencesKeys(vec![
                String::from("k1"),
                String::from("k2"),
            ])),
        ),
        (
            ServiceKind::AudioPlayback,
            1,
            Ok(ServiceResponse::StreamOpened {
                lease_id: 42,
                max_chunk_bytes: 4096,
            }),
        ),
        (
            ServiceKind::AudioPlayback,
            2,
            Ok(ServiceResponse::BytesTransferred(256)),
        ),
        (
            ServiceKind::MicStream,
            2,
            Ok(ServiceResponse::DataChunk(vec![9, 8, 7, 6])),
        ),
        (
            ServiceKind::CameraLease,
            1,
            Ok(ServiceResponse::CameraLeaseAcquired {
                lease_id: 11,
                max_frame_bytes: 8192,
            }),
        ),
        (
            ServiceKind::CameraLease,
            2,
            Ok(ServiceResponse::CameraFrameAcquired {
                frame_id: 500,
                seq: 7,
                width: 640,
                height: 480,
                bytes: vec![0xFF; 16],
            }),
        ),
        (
            ServiceKind::TlsHttp,
            1,
            Ok(ServiceResponse::TlsHttpResponse {
                status_code: 201,
                headers: vec![(String::from("Content-Type"), String::from("text/plain"))],
                body: b"created".to_vec(),
            }),
        ),
        (
            ServiceKind::ScopedStorage,
            1,
            Ok(ServiceResponse::StorageInfo {
                size: 128,
                capacity: 4096,
                writable: false,
            }),
        ),
        (ServiceKind::CameraLease, 2, Err(EACCES)),
        (ServiceKind::ScopedStorage, 3, Err(ENOSPC)),
    ];

    for (idx, (kind, op, resp)) in response_cases.iter().enumerate() {
        let req_id = 900 + idx as u64;
        let wire = encode_response_frame(req_id, *kind, *op, resp).unwrap();
        let decoded = decode_response_frame(&wire).unwrap();
        assert_eq!(decoded, (req_id, *kind, *op, resp.clone()));
    }
}

#[test]
fn malformed_and_version_mismatched_frames_fail_closed_without_mutating_broker_state() {
    let mut broker = ServiceBroker::new();
    let proc_id = 77;
    broker
        .grant(
            proc_id,
            ServiceCapability::Preferences {
                namespace: String::from("app.guard"),
                max_bytes: 4096,
                max_keys: 32,
                allow_write: true,
            },
        )
        .unwrap();
    let storage_gid = broker
        .grant(
            proc_id,
            ServiceCapability::ScopedStorage {
                capacity_bytes: 1024,
                allow_write: true,
                initial_data: b"seed".to_vec(),
            },
        )
        .unwrap();
    let cam_gid = broker
        .grant(
            proc_id,
            ServiceCapability::CameraLease {
                device_id: 1,
                max_leases: 2,
                max_frame_bytes: 4096,
                max_inflight_frames: 2,
            },
        )
        .unwrap();
    assert!(cam_gid.0 > 0);
    broker
        .execute(
            proc_id,
            ServiceRequest::PreferencesSet {
                namespace: String::from("app.guard"),
                key: String::from("state"),
                value: String::from("intact"),
            },
        )
        .unwrap();
    broker
        .execute(proc_id, ServiceRequest::CameraAcquireLease { device_id: 1 })
        .unwrap();

    let snapshot_telemetry: BrokerTelemetry = broker.telemetry();
    let base_frame = encode_request_frame(
        1,
        &ServiceRequest::PreferencesGet {
            namespace: String::from("app.guard"),
            key: String::from("state"),
        },
    )
    .unwrap();

    // 1. Truncated headers (`0..32`).
    for cut in 0..SERVICE_IPC_HEADER_LEN {
        assert_eq!(
            broker.dispatch_frame(proc_id, &base_frame[..cut]),
            Err(IpcCodecError::TruncatedHeader)
        );
    }

    // 2. Wrong magic.
    let mut bad_magic = base_frame.clone();
    bad_magic[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    assert_eq!(
        broker.dispatch_frame(proc_id, &bad_magic),
        Err(IpcCodecError::BadMagic(0xDEAD_BEEF))
    );

    // 3. Version mismatch.
    for bad_ver in [0u16, CRANOS_ABI_IPC_VERSION + 1, u16::MAX] {
        let mut bad = base_frame.clone();
        bad[4..6].copy_from_slice(&bad_ver.to_le_bytes());
        assert_eq!(
            broker.dispatch_frame(proc_id, &bad),
            Err(IpcCodecError::UnsupportedVersion(bad_ver))
        );
    }

    // 4. Non-zero reserved bytes in header & inside payloads (`AudioOpenStream`, `TlsHttpRequest`).
    let mut bad_reserved = base_frame.clone();
    bad_reserved[12..16].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        broker.dispatch_frame(proc_id, &bad_reserved),
        Err(IpcCodecError::NonZeroReserved(1))
    );

    let mut bad_audio_pad = encode_request_frame(
        2,
        &ServiceRequest::AudioOpenStream {
            sample_rate_hz: 48_000,
            channels: 2,
        },
    )
    .unwrap();
    bad_audio_pad[SERVICE_IPC_HEADER_LEN + 5] = 0x80;
    assert!(matches!(
        broker.dispatch_frame(proc_id, &bad_audio_pad),
        Err(IpcCodecError::NonZeroReserved(_))
    ));

    let mut bad_http_res = encode_request_frame(
        3,
        &ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Get,
            host: String::from("api.cranos.org"),
            port: 443,
            path: String::from("/"),
            headers: Vec::new(),
            body: Vec::new(),
        },
    )
    .unwrap();
    bad_http_res[SERVICE_IPC_HEADER_LEN + 1] = 1;
    assert_eq!(
        broker.dispatch_frame(proc_id, &bad_http_res),
        Err(IpcCodecError::NonZeroReserved(1))
    );

    // 5. Invalid flags, non-zero request status, zero req_id, unknown kind/op.
    let mut bad_flags = base_frame.clone();
    bad_flags[10..12].copy_from_slice(&SERVICE_IPC_FLAG_RESPONSE.to_le_bytes());
    assert_eq!(
        broker.dispatch_frame(proc_id, &bad_flags),
        Err(IpcCodecError::InvalidFlags(SERVICE_IPC_FLAG_RESPONSE))
    );

    let mut bad_flags2 = base_frame.clone();
    bad_flags2[10..12].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(
        broker.dispatch_frame(proc_id, &bad_flags2),
        Err(IpcCodecError::InvalidFlags(2))
    );

    let mut bad_status = base_frame.clone();
    bad_status[24..28].copy_from_slice(&(-13i32).to_le_bytes());
    assert_eq!(
        broker.dispatch_frame(proc_id, &bad_status),
        Err(IpcCodecError::InvalidStatus(-13))
    );

    let mut zero_req = base_frame.clone();
    zero_req[16..24].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(
        broker.dispatch_frame(proc_id, &zero_req),
        Err(IpcCodecError::InvalidRequestId)
    );

    let mut bad_kind = base_frame.clone();
    bad_kind[6..8].copy_from_slice(&99u16.to_le_bytes());
    assert_eq!(
        broker.dispatch_frame(proc_id, &bad_kind),
        Err(IpcCodecError::UnknownServiceKind(99))
    );

    let mut bad_op = base_frame.clone();
    bad_op[8..10].copy_from_slice(&77u16.to_le_bytes());
    assert_eq!(
        broker.dispatch_frame(proc_id, &bad_op),
        Err(IpcCodecError::UnsupportedOp {
            kind: ServiceKind::Preferences,
            op: 77,
        })
    );

    // 6. Oversized payload, truncated payload, trailing bytes, forged huge length prefix, bad UTF-8.
    let mut oversized_hdr = base_frame.clone();
    oversized_hdr[28..32].copy_from_slice(&((SERVICE_IPC_MAX_PAYLOAD + 1) as u32).to_le_bytes());
    assert_eq!(
        broker.dispatch_frame(proc_id, &oversized_hdr),
        Err(IpcCodecError::PayloadTooLarge(SERVICE_IPC_MAX_PAYLOAD + 1))
    );
    assert_eq!(
        encode_request_frame(
            10,
            &ServiceRequest::StorageWrite {
                handle_id: storage_gid.0,
                offset: 0,
                data: vec![0u8; SERVICE_IPC_MAX_PAYLOAD + 1],
            }
        ),
        Err(IpcCodecError::PayloadTooLarge(SERVICE_IPC_MAX_PAYLOAD + 17))
    );

    let truncated = &base_frame[..base_frame.len() - 1];
    assert_eq!(
        broker.dispatch_frame(proc_id, truncated),
        Err(IpcCodecError::TruncatedPayload)
    );

    let mut trailing = base_frame.clone();
    trailing.push(0xFF);
    assert_eq!(
        broker.dispatch_frame(proc_id, &trailing),
        Err(IpcCodecError::TrailingBytes)
    );

    // Inner trailing byte inside valid header payload_len.
    let mut inner_trailing = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION,
        kind: ServiceKind::MicStream,
        op: 1,
        flags: 0,
        reserved: 0,
        req_id: 55,
        status: 0,
        payload_len: 1,
    }
    .encode()
    .to_vec();
    inner_trailing.push(0x42);
    assert_eq!(
        broker.dispatch_frame(proc_id, &inner_trailing),
        Err(IpcCodecError::TrailingBytes)
    );

    // Forged huge string length prefix (`u16::MAX` or `u32::MAX`) must fail cleanly with no OOM.
    let mut forged_len_payload = vec![0xFFu8, 0xFFu8];
    forged_len_payload.extend_from_slice(b"abc");
    let mut forged_frame = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION,
        kind: ServiceKind::Preferences,
        op: 4,
        flags: 0,
        reserved: 0,
        req_id: 56,
        status: 0,
        payload_len: forged_len_payload.len() as u32,
    }
    .encode()
    .to_vec();
    forged_frame.extend_from_slice(&forged_len_payload);
    assert_eq!(
        broker.dispatch_frame(proc_id, &forged_frame),
        Err(IpcCodecError::PayloadTooLarge(u16::MAX as usize))
    );

    // Non-UTF-8 namespace fails cleanly.
    let mut bad_utf8 = base_frame.clone();
    bad_utf8[SERVICE_IPC_HEADER_LEN + 2] = 0xFF;
    assert_eq!(
        broker.dispatch_frame(proc_id, &bad_utf8),
        Err(IpcCodecError::MalformedPayload)
    );

    // Corrupt response bool (`2`) rejected on decode.
    let mut bad_resp = encode_response_frame(
        1,
        ServiceKind::ScopedStorage,
        1,
        &Ok(ServiceResponse::StorageInfo {
            size: 4,
            capacity: 1024,
            writable: true,
        }),
    )
    .unwrap();
    let last = bad_resp.len() - 1;
    bad_resp[last] = 2;
    assert_eq!(decode_response_frame(&bad_resp), Err(IpcCodecError::MalformedPayload));

    // Confirm ZERO broker state mutation across every single rejected frame above!
    assert_eq!(broker.telemetry(), snapshot_telemetry);
    assert_eq!(
        broker.execute(
            proc_id,
            ServiceRequest::PreferencesGet {
                namespace: String::from("app.guard"),
                key: String::from("state"),
            }
        ),
        Ok(ServiceResponse::PreferencesValue(Some(String::from("intact"))))
    );
    assert_eq!(
        broker.storage_snapshot(proc_id, storage_gid.0),
        Some(&b"seed"[..])
    );
}

#[test]
fn capability_scoping_and_cross_process_isolation_fail_closed_with_eacces() {
    let mut broker = ServiceBroker::new();
    let mut provider = RecordingProvider::default();

    let proc_unpriv = 10;
    let proc_a = 101;
    let proc_b = 202;

    // Grant all 6 domains exclusively to `proc_a`.
    let g_prefs_a = broker
        .grant(
            proc_a,
            ServiceCapability::Preferences {
                namespace: String::from("com.cranos.notes"),
                max_bytes: 32,
                max_keys: 2,
                allow_write: true,
            },
        )
        .unwrap();
    let _g_audio_a = broker
        .grant(
            proc_a,
            ServiceCapability::AudioPlayback {
                max_streams: 1,
                max_chunk_bytes: 16,
                sample_rate_hz: 48_000,
                channels: 2,
            },
        )
        .unwrap();
    let _g_mic_a = broker
        .grant(
            proc_a,
            ServiceCapability::MicStream {
                max_streams: 1,
                max_chunk_bytes: 16,
                buffer_capacity_bytes: 12,
            },
        )
        .unwrap();
    let _g_cam_a = broker
        .grant(
            proc_a,
            ServiceCapability::CameraLease {
                device_id: 7,
                max_leases: 1,
                max_frame_bytes: 64,
                max_inflight_frames: 2,
            },
        )
        .unwrap();
    let _g_http_a = broker
        .grant(
            proc_a,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("API.CranOS.org")],
                max_request_bytes: 512,
                max_response_bytes: 512,
                allow_write_methods: false,
            },
        )
        .unwrap();
    let g_storage_a = broker
        .grant(
            proc_a,
            ServiceCapability::ScopedStorage {
                capacity_bytes: 16,
                allow_write: true,
                initial_data: b"init".to_vec(),
            },
        )
        .unwrap();
    // Process A also gets a read-only storage handle + read-only prefs namespace.
    let g_storage_ro = broker
        .grant(
            proc_a,
            ServiceCapability::ScopedStorage {
                capacity_bytes: 16,
                allow_write: false,
                initial_data: b"locked".to_vec(),
            },
        )
        .unwrap();
    let _g_prefs_ro = broker
        .grant(
            proc_a,
            ServiceCapability::Preferences {
                namespace: String::from("com.cranos.ro"),
                max_bytes: 64,
                max_keys: 4,
                allow_write: false,
            },
        )
        .unwrap();

    // Give Process B ONLY its own distinct prefs namespace & storage handle (so B is authenticated
    // in its own sandbox, but MUST fail EACCES against A's resources and ungranted domains!).
    let g_prefs_b = broker
        .grant(
            proc_b,
            ServiceCapability::Preferences {
                namespace: String::from("com.cranos.other"),
                max_bytes: 64,
                max_keys: 4,
                allow_write: true,
            },
        )
        .unwrap();
    let g_storage_b = broker
        .grant(
            proc_b,
            ServiceCapability::ScopedStorage {
                capacity_bytes: 32,
                allow_write: true,
                initial_data: Vec::new(),
            },
        )
        .unwrap();
    assert_ne!(g_prefs_a, g_prefs_b);
    assert_ne!(g_storage_a, g_storage_b);

    // 1. Acquire active streams/leases/frames/data for Process A.
    let ServiceResponse::StreamOpened {
        lease_id: audio_lease_a,
        ..
    } = broker
        .execute_with(
            proc_a,
            ServiceRequest::AudioOpenStream {
                sample_rate_hz: 48_000,
                channels: 2,
            },
            &mut provider,
        )
        .unwrap()
    else {
        panic!("expected StreamOpened");
    };
    assert_eq!(
        broker.execute_with(
            proc_a,
            ServiceRequest::AudioWritePcm {
                lease_id: audio_lease_a,
                pcm: vec![1, 2, 3, 4, 5, 6, 7, 8],
            },
            &mut provider,
        ),
        Ok(ServiceResponse::BytesTransferred(8))
    );
    // Format mismatch, cap overflow, alignment, and stream cap fail closed.
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::AudioOpenStream {
                sample_rate_hz: 48_000,
                channels: 2,
            }
        ),
        Err(EAGAIN)
    );
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::AudioOpenStream {
                sample_rate_hz: 44_100,
                channels: 2,
            }
        ),
        Err(EACCES)
    );
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::AudioWritePcm {
                lease_id: audio_lease_a,
                pcm: vec![1, 2, 3],
            }
        ),
        Err(EINVAL)
    );
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::AudioWritePcm {
                lease_id: audio_lease_a,
                pcm: vec![0; 20],
            }
        ),
        Err(ENOSPC)
    );

    let ServiceResponse::StreamOpened {
        lease_id: mic_lease_a,
        ..
    } = broker
        .execute_with(proc_a, ServiceRequest::MicOpenStream, &mut provider)
        .unwrap()
    else {
        panic!("expected mic StreamOpened");
    };
    // Push 16 bytes into a 12-byte MicBuffer: oldest 4 bytes must drop cleanly.
    broker
        .push_mic_pcm(mic_lease_a, &[1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0])
        .unwrap();
    assert_eq!(
        broker.execute_with(
            proc_a,
            ServiceRequest::MicReadPcm {
                lease_id: mic_lease_a,
                max_bytes: 12,
            },
            &mut provider,
        ),
        Ok(ServiceResponse::DataChunk(vec![
            3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0
        ]))
    );
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::MicReadPcm {
                lease_id: mic_lease_a,
                max_bytes: 0,
            }
        ),
        Err(EINVAL)
    );
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::MicReadPcm {
                lease_id: mic_lease_a,
                max_bytes: 32,
            }
        ),
        Err(ENOSPC)
    );

    // Camera acquire lease + 2 frames (at cap -> 3rd frame fails EAGAIN until one released).
    let ServiceResponse::CameraLeaseAcquired {
        lease_id: cam_lease_a,
        ..
    } = broker
        .execute_with(
            proc_a,
            ServiceRequest::CameraAcquireLease { device_id: 7 },
            &mut provider,
        )
        .unwrap()
    else {
        panic!("expected CameraLeaseAcquired");
    };
    for f in 0..3u8 {
        broker
            .enqueue_camera_frame(
                7,
                CameraFrame {
                    width: 4,
                    height: 2,
                    bytes: vec![f; 8],
                },
            )
            .unwrap();
    }
    let ServiceResponse::CameraFrameAcquired {
        frame_id: frame_a1,
        seq: 1,
        ..
    } = broker
        .execute_with(
            proc_a,
            ServiceRequest::CameraAcquireFrame {
                lease_id: cam_lease_a,
            },
            &mut provider,
        )
        .unwrap()
    else {
        panic!("expected frame 1");
    };
    let ServiceResponse::CameraFrameAcquired {
        frame_id: frame_a2,
        seq: 2,
        ..
    } = broker
        .execute_with(
            proc_a,
            ServiceRequest::CameraAcquireFrame {
                lease_id: cam_lease_a,
            },
            &mut provider,
        )
        .unwrap()
    else {
        panic!("expected frame 2");
    };
    assert_eq!(broker.telemetry().active_camera_frames, 2);
    assert_eq!(
        broker.execute_with(
            proc_a,
            ServiceRequest::CameraAcquireFrame {
                lease_id: cam_lease_a,
            },
            &mut provider,
        ),
        Err(EAGAIN)
    );

    // Release frame 1 -> third queued frame can now be acquired; wrong device fails EACCES.
    assert_eq!(
        broker.execute_with(
            proc_a,
            ServiceRequest::CameraReleaseFrame {
                lease_id: cam_lease_a,
                frame_id: frame_a1,
            },
            &mut provider,
        ),
        Ok(ServiceResponse::Ack)
    );
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::CameraReleaseFrame {
                lease_id: cam_lease_a,
                frame_id: frame_a1,
            }
        ),
        Err(EACCES)
    );
    assert_eq!(broker.telemetry().active_camera_frames, 1);

    // Preferences scoping, quotas, and RO checks.
    broker
        .execute(
            proc_a,
            ServiceRequest::PreferencesSet {
                namespace: String::from("com.cranos.notes"),
                key: String::from("a"),
                value: String::from("1234567890"), // 11 bytes
            },
        )
        .unwrap();
    broker
        .execute(
            proc_a,
            ServiceRequest::PreferencesSet {
                namespace: String::from("com.cranos.notes"),
                key: String::from("b"),
                value: String::from("12345"), // 6 bytes => total 17 bytes
            },
        )
        .unwrap();
    // 3rd key exceeds max_keys=2; updating existing key beyond max_bytes=32 fails ENOSPC.
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::PreferencesSet {
                namespace: String::from("com.cranos.notes"),
                key: String::from("c"),
                value: String::from("1"),
            }
        ),
        Err(ENOSPC)
    );
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::PreferencesSet {
                namespace: String::from("com.cranos.notes"),
                key: String::from("a"),
                value: "x".repeat(28),
            }
        ),
        Err(ENOSPC)
    );
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::PreferencesSet {
                namespace: String::from("com.cranos.ro"),
                key: String::from("x"),
                value: String::from("1"),
            }
        ),
        Err(EACCES)
    );

    // ScopedStorage bounds + RO enforcement.
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::StorageWrite {
                handle_id: g_storage_a.0,
                offset: 4,
                data: b"_abc".to_vec(),
            }
        ),
        Ok(ServiceResponse::BytesTransferred(4))
    );
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::StorageRead {
                handle_id: g_storage_a.0,
                offset: 0,
                len: 8,
            }
        ),
        Ok(ServiceResponse::DataChunk(b"init_abc".to_vec()))
    );
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::StorageWrite {
                handle_id: g_storage_a.0,
                offset: u32::MAX,
                data: vec![1],
            }
        ),
        Err(ENOSPC)
    );
    // Allowlisted TlsHttp using default NoopServiceProvider fails safely with EIO (whereas bad host fails EACCES).
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::TlsHttpRequest {
                method: HttpMethod::Get,
                host: String::from("api.cranos.org"),
                port: 443,
                path: String::from("/status"),
                headers: Vec::new(),
                body: Vec::new(),
            }
        ),
        Err(EIO)
    );
    assert_eq!(
        broker.execute(
            proc_a,
            ServiceRequest::StorageWrite {
                handle_id: g_storage_ro.0,
                offset: 0,
                data: vec![1],
            }
        ),
        Err(EACCES)
    );

    // TlsHttp: allowlisted GET passes, unlisted host / mutating method / CRLF fail BEFORE provider.
    let ok_http = broker
        .execute_with(
            proc_a,
            ServiceRequest::TlsHttpRequest {
                method: HttpMethod::Get,
                host: String::from("api.cranos.org"),
                port: 443,
                path: String::from("/status"),
                headers: vec![(String::from("Accept"), String::from("*/*"))],
                body: Vec::new(),
            },
            &mut provider,
        )
        .unwrap();
    assert!(matches!(
        ok_http,
        ServiceResponse::TlsHttpResponse {
            status_code: 200,
            ..
        }
    ));
    assert_eq!(provider.http_calls, 1);

    for bad_req in [
        ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Get,
            host: String::from("api.cranos.org.evil.com"),
            port: 443,
            path: String::from("/status"),
            headers: Vec::new(),
            body: Vec::new(),
        },
        ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Post,
            host: String::from("api.cranos.org"),
            port: 443,
            path: String::from("/status"),
            headers: Vec::new(),
            body: Vec::new(),
        },
    ] {
        assert_eq!(
            broker.execute_with(proc_a, bad_req, &mut provider),
            Err(EACCES)
        );
    }
    assert_eq!(
        broker.execute_with(
            proc_a,
            ServiceRequest::TlsHttpRequest {
                method: HttpMethod::Get,
                host: String::from("api.cranos.org"),
                port: 443,
                path: String::from("/v1/../../etc/passwd"),
                headers: Vec::new(),
                body: Vec::new(),
            },
            &mut provider,
        ),
        Err(EINVAL)
    );
    assert_eq!(
        broker.execute_with(
            proc_a,
            ServiceRequest::TlsHttpRequest {
                method: HttpMethod::Get,
                host: String::from("api.cranos.org"),
                port: 443,
                path: String::from("/status"),
                headers: vec![(String::from("X-Test"), String::from("ok\r\nSmuggle: bad"))],
                body: Vec::new(),
            },
            &mut provider,
        ),
        Err(EINVAL)
    );
    provider.http_next_body = vec![0xAB; 513];
    assert_eq!(
        broker.execute_with(
            proc_a,
            ServiceRequest::TlsHttpRequest {
                method: HttpMethod::Get,
                host: String::from("api.cranos.org"),
                port: 443,
                path: String::from("/big"),
                headers: Vec::new(),
                body: Vec::new(),
            },
            &mut provider,
        ),
        Err(ENOSPC)
    );
    assert_eq!(provider.http_calls, 2); // Only valid requests reached provider!

    // 2. Cross-process handle & capability isolation (`proc_unpriv` & `proc_b` vs `proc_a`).
    let cross_process_attacks = [
        ServiceRequest::PreferencesGet {
            namespace: String::from("com.cranos.notes"),
            key: String::from("a"),
        },
        ServiceRequest::PreferencesSet {
            namespace: String::from("com.cranos.notes"),
            key: String::from("a"),
            value: String::from("hijack"),
        },
        ServiceRequest::AudioOpenStream {
            sample_rate_hz: 48_000,
            channels: 2,
        },
        ServiceRequest::AudioWritePcm {
            lease_id: audio_lease_a,
            pcm: vec![0, 0, 0, 0],
        },
        ServiceRequest::AudioCloseStream {
            lease_id: audio_lease_a,
        },
        ServiceRequest::MicOpenStream,
        ServiceRequest::MicReadPcm {
            lease_id: mic_lease_a,
            max_bytes: 4,
        },
        ServiceRequest::MicCloseStream {
            lease_id: mic_lease_a,
        },
        ServiceRequest::CameraAcquireLease { device_id: 7 },
        ServiceRequest::CameraAcquireFrame {
            lease_id: cam_lease_a,
        },
        ServiceRequest::CameraReleaseFrame {
            lease_id: cam_lease_a,
            frame_id: frame_a2,
        },
        ServiceRequest::CameraReleaseLease {
            lease_id: cam_lease_a,
        },
        ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Get,
            host: String::from("api.cranos.org"),
            port: 443,
            path: String::from("/status"),
            headers: Vec::new(),
            body: Vec::new(),
        },
        ServiceRequest::StorageStat {
            handle_id: g_storage_a.0,
        },
        ServiceRequest::StorageRead {
            handle_id: g_storage_a.0,
            offset: 0,
            len: 4,
        },
        ServiceRequest::StorageWrite {
            handle_id: g_storage_a.0,
            offset: 0,
            data: b"pwn!".to_vec(),
        },
        ServiceRequest::StorageTruncate {
            handle_id: g_storage_a.0,
            new_len: 0,
        },
    ];

    for attacker in [0u64, proc_unpriv, proc_b] {
        for attack in &cross_process_attacks {
            let wire = encode_request_frame(42, attack).unwrap();
            let reply = broker.dispatch_frame_with(attacker, &wire, &mut provider).unwrap();
            let (_, _, _, outcome) = decode_response_frame(&reply).unwrap();
            assert_eq!(
                outcome,
                Err(EACCES),
                "attacker proc={attacker} unexpectedly bypassed EACCES on {attack:?}"
            );
        }
    }

    // Confirm Process A's data, streams, and camera lease survived every attack intact.
    assert_eq!(
        broker.storage_snapshot(proc_a, g_storage_a.0),
        Some(&b"init_abc"[..])
    );
    assert_eq!(broker.telemetry().active_camera_leases, 1);
    assert_eq!(broker.telemetry().active_camera_frames, 1);

    // Check `proc_id == 0` and cap enforcement in `grant`.
    assert_eq!(
        broker.grant(
            0,
            ServiceCapability::ScopedStorage {
                capacity_bytes: 16,
                allow_write: false,
                initial_data: Vec::new(),
            }
        ),
        Err(EINVAL)
    );
    assert_eq!(
        broker.grant(
            proc_a,
            ServiceCapability::Preferences {
                namespace: String::from("com.cranos.notes"),
                max_bytes: 64,
                max_keys: 4,
                allow_write: true,
            }
        ),
        Err(EEXIST)
    );
    assert_eq!(
        broker.grant(
            proc_a,
            ServiceCapability::ScopedStorage {
                capacity_bytes: MAX_STORAGE_OBJECT_BYTES + 1,
                allow_write: false,
                initial_data: Vec::new(),
            }
        ),
        Err(EINVAL)
    );
    assert_eq!(
        broker.grant(
            proc_a,
            ServiceCapability::AudioPlayback {
                max_streams: 1,
                max_chunk_bytes: MAX_AUDIO_CHUNK_BYTES + 4,
                sample_rate_hz: 48_000,
                channels: 2,
            }
        ),
        Err(EINVAL)
    );
    assert_eq!(
        broker.grant(
            proc_a,
            ServiceCapability::MicStream {
                max_streams: 1,
                max_chunk_bytes: MAX_MIC_CHUNK_BYTES + 2,
                buffer_capacity_bytes: 1024,
            }
        ),
        Err(EINVAL)
    );
    assert_eq!(
        broker.grant(
            proc_a,
            ServiceCapability::CameraLease {
                device_id: 1,
                max_leases: 1,
                max_frame_bytes: MAX_CAMERA_FRAME_BYTES + 1,
                max_inflight_frames: 1,
            }
        ),
        Err(EINVAL)
    );
    assert_eq!(
        broker.grant(
            proc_a,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("*.cranos.org")],
                max_request_bytes: 1024,
                max_response_bytes: 1024,
                allow_write_methods: false,
            }
        ),
        Err(EINVAL)
    );
    assert_eq!(
        broker.grant(
            proc_a,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("api.cranos.org")],
                max_request_bytes: 1024,
                max_response_bytes: MAX_HTTP_RESPONSE_BYTES + 1,
                allow_write_methods: false,
            }
        ),
        Err(EINVAL)
    );
    assert_eq!(
        broker.grant(
            proc_a,
            ServiceCapability::Preferences {
                namespace: String::from("../escape"),
                max_bytes: MAX_PREFS_NAMESPACE_BYTES,
                max_keys: 8,
                allow_write: false,
            }
        ),
        Err(EINVAL)
    );

    // Per-process grant limit enforcement.
    let proc_flood = 999;
    for _ in 0..MAX_GRANTS_PER_PROCESS {
        broker
            .grant(
                proc_flood,
                ServiceCapability::ScopedStorage {
                    capacity_bytes: 8,
                    allow_write: false,
                    initial_data: Vec::new(),
                },
            )
            .unwrap();
    }
    assert_eq!(
        broker.grant(
            proc_flood,
            ServiceCapability::ScopedStorage {
                capacity_bytes: 8,
                allow_write: false,
                initial_data: Vec::new(),
            }
        ),
        Err(ENOSPC)
    );

    // Wrong proc calling `revoke_grant` cannot revoke another process's capability.
    let foreign_revoke = broker.revoke_grant(proc_b, GrantId(g_storage_a.0));
    assert_eq!(foreign_revoke.grants_revoked, 0);
    assert!(broker.storage_snapshot(proc_a, g_storage_a.0).is_some());

    // Revoking all processes cleans up every active resource.
    let sum_a = broker.revoke_process_with(proc_a, &mut provider);
    assert_eq!(sum_a.grants_revoked, 8);
    assert_eq!(sum_a.audio_streams_closed, 1);
    assert_eq!(sum_a.mic_streams_closed, 1);
    assert_eq!(sum_a.camera_leases_closed, 1);
    assert_eq!(sum_a.camera_frames_reclaimed, 1); // frame_a2 auto-reclaimed!
    assert_eq!(sum_a.storage_handles_closed, 2);
    let _ = broker.revoke_process(proc_b);
    let _ = broker.revoke_process(proc_flood);

    let t = broker.telemetry();
    assert_eq!(t.active_grants, 0);
    assert_eq!(t.active_audio_streams, 0);
    assert_eq!(t.active_mic_streams, 0);
    assert_eq!(t.active_camera_leases, 0);
    assert_eq!(t.active_camera_frames, 0);
    assert_eq!(t.active_storage_handles, 0);
    assert_eq!(t.grants_issued, t.grants_revoked);
    assert_eq!(t.camera_frames_leased, t.camera_frames_released);
}

#[test]
fn churn_100_cycles_with_explicit_release_and_mid_session_death_leaks_zero_resources() {
    let mut broker = ServiceBroker::new();
    let mut provider = RecordingProvider::default();
    let mut stale_handles: Vec<(ServiceKind, u64, u64)> = Vec::new();
    let mut total_expected_audio_closes = 0usize;
    let mut total_expected_cam_releases = 0usize;

    for cycle in 0u64..100 {
        let proc_id = 10_000 + cycle;
        let g_prefs = broker
            .grant(
                proc_id,
                ServiceCapability::Preferences {
                    namespace: format!("churn.app.{}", cycle % 8),
                    max_bytes: 2048,
                    max_keys: 16,
                    allow_write: true,
                },
            )
            .unwrap();
        let g_audio = broker
            .grant(
                proc_id,
                ServiceCapability::AudioPlayback {
                    max_streams: 2,
                    max_chunk_bytes: 1024,
                    sample_rate_hz: 48_000,
                    channels: 2,
                },
            )
            .unwrap();
        let g_mic = broker
            .grant(
                proc_id,
                ServiceCapability::MicStream {
                    max_streams: 2,
                    max_chunk_bytes: 1024,
                    buffer_capacity_bytes: 2048,
                },
            )
            .unwrap();
        let g_cam = broker
            .grant(
                proc_id,
                ServiceCapability::CameraLease {
                    device_id: (cycle % 4) as u32,
                    max_leases: 2,
                    max_frame_bytes: 1024,
                    max_inflight_frames: 3,
                },
            )
            .unwrap();
        let g_stor = broker
            .grant(
                proc_id,
                ServiceCapability::ScopedStorage {
                    capacity_bytes: 512,
                    allow_write: true,
                    initial_data: vec![cycle as u8; 8],
                },
            )
            .unwrap();

        // Exercise binary framed dispatch in every churn cycle.
        let set_wire = encode_request_frame(
            cycle * 10 + 1,
            &ServiceRequest::PreferencesSet {
                namespace: format!("churn.app.{}", cycle % 8),
                key: String::from("last_cycle"),
                value: format!("{cycle}"),
            },
        )
        .unwrap();
        let set_rep = broker
            .dispatch_frame_with(proc_id, &set_wire, &mut provider)
            .unwrap();
        assert!(matches!(
            decode_response_frame(&set_rep).unwrap().3,
            Ok(ServiceResponse::Ack)
        ));

        let open_audio_wire = encode_request_frame(
            cycle * 10 + 2,
            &ServiceRequest::AudioOpenStream {
                sample_rate_hz: 48_000,
                channels: 2,
            },
        )
        .unwrap();
        let open_audio_rep = broker
            .dispatch_frame_with(proc_id, &open_audio_wire, &mut provider)
            .unwrap();
        let Ok(ServiceResponse::StreamOpened {
            lease_id: audio_id,
            ..
        }) = decode_response_frame(&open_audio_rep).unwrap().3
        else {
            panic!("audio open failed");
        };
        total_expected_audio_closes += 1;

        let ServiceResponse::StreamOpened {
            lease_id: mic_id, ..
        } = broker
            .execute_with(proc_id, ServiceRequest::MicOpenStream, &mut provider)
            .unwrap()
        else {
            panic!("mic open failed");
        };
        broker.push_mic_pcm(mic_id, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert_eq!(
            broker.execute_with(
                proc_id,
                ServiceRequest::MicReadPcm {
                    lease_id: mic_id,
                    max_bytes: 8,
                },
                &mut provider,
            ),
            Ok(ServiceResponse::DataChunk(vec![1, 2, 3, 4, 5, 6, 7, 8]))
        );

        let dev_id = (cycle % 4) as u32;
        broker
            .enqueue_camera_frame(
                dev_id,
                CameraFrame {
                    width: 16,
                    height: 16,
                    bytes: vec![0x5A; 64],
                },
            )
            .unwrap();
        broker
            .enqueue_camera_frame(
                dev_id,
                CameraFrame {
                    width: 16,
                    height: 16,
                    bytes: vec![0x5B; 64],
                },
            )
            .unwrap();

        let ServiceResponse::CameraLeaseAcquired {
            lease_id: cam_id, ..
        } = broker
            .execute_with(
                proc_id,
                ServiceRequest::CameraAcquireLease { device_id: dev_id },
                &mut provider,
            )
            .unwrap()
        else {
            panic!("camera acquire lease failed");
        };
        let ServiceResponse::CameraFrameAcquired {
            frame_id: frame1, ..
        } = broker
            .execute_with(
                proc_id,
                ServiceRequest::CameraAcquireFrame { lease_id: cam_id },
                &mut provider,
            )
            .unwrap()
        else {
            panic!("camera acquire frame 1 failed");
        };
        let ServiceResponse::CameraFrameAcquired {
            frame_id: frame2, ..
        } = broker
            .execute_with(
                proc_id,
                ServiceRequest::CameraAcquireFrame { lease_id: cam_id },
                &mut provider,
            )
            .unwrap()
        else {
            panic!("camera acquire frame 2 failed");
        };
        total_expected_cam_releases += 2;

        broker
            .execute(
                proc_id,
                ServiceRequest::StorageWrite {
                    handle_id: g_stor.0,
                    offset: 8,
                    data: b"churn".to_vec(),
                },
            )
            .unwrap();

        // Check a few stale handles from previous cycles cannot ever alias into `proc_id`.
        for &(kind, stale_a, stale_b) in stale_handles.iter().rev().take(6) {
            let probe = match kind {
                ServiceKind::AudioPlayback => ServiceRequest::AudioWritePcm {
                    lease_id: stale_a,
                    pcm: vec![0, 0, 0, 0],
                },
                ServiceKind::MicStream => ServiceRequest::MicReadPcm {
                    lease_id: stale_a,
                    max_bytes: 4,
                },
                ServiceKind::CameraLease => ServiceRequest::CameraReleaseFrame {
                    lease_id: stale_a,
                    frame_id: stale_b,
                },
                ServiceKind::ScopedStorage => ServiceRequest::StorageRead {
                    handle_id: stale_a,
                    offset: 0,
                    len: 4,
                },
                _ => unreachable!(),
            };
            assert_eq!(broker.execute_with(proc_id, probe, &mut provider), Err(EACCES));
        }

        match cycle % 3 {
            0 => {
                // Clean explicit close/release path followed by process exit.
                broker
                    .execute_with(
                        proc_id,
                        ServiceRequest::AudioCloseStream { lease_id: audio_id },
                        &mut provider,
                    )
                    .unwrap();
                broker
                    .execute_with(
                        proc_id,
                        ServiceRequest::MicCloseStream { lease_id: mic_id },
                        &mut provider,
                    )
                    .unwrap();
                broker
                    .execute_with(
                        proc_id,
                        ServiceRequest::CameraReleaseFrame {
                            lease_id: cam_id,
                            frame_id: frame1,
                        },
                        &mut provider,
                    )
                    .unwrap();
                broker
                    .execute_with(
                        proc_id,
                        ServiceRequest::CameraReleaseLease { lease_id: cam_id },
                        &mut provider,
                    )
                    .unwrap();
                let summary = broker.revoke_process_with(proc_id, &mut provider);
                assert_eq!(summary.grants_revoked, 5);
                assert_eq!(summary.audio_streams_closed, 0);
                assert_eq!(summary.mic_streams_closed, 0);
                assert_eq!(summary.camera_leases_closed, 0);
                assert_eq!(summary.camera_frames_reclaimed, 0);
                assert_eq!(summary.storage_handles_closed, 1);
            }
            1 => {
                // Selective mid-session revocation of camera + mic + prefs, then crash exit for audio/storage.
                let cam_rev = broker.revoke_grant_with(proc_id, g_cam, &mut provider);
                assert_eq!(cam_rev.grants_revoked, 1);
                assert_eq!(cam_rev.camera_leases_closed, 1);
                assert_eq!(cam_rev.camera_frames_reclaimed, 2);
                let mic_rev = broker.revoke_grant_with(proc_id, g_mic, &mut provider);
                assert_eq!(mic_rev.mic_streams_closed, 1);
                let prefs_rev = broker.revoke_grant_with(proc_id, g_prefs, &mut provider);
                assert_eq!(prefs_rev.grants_revoked, 1);

                // Remaining grants (`g_audio`, `g_stor`) still work before process exits.
                broker
                    .execute_with(
                        proc_id,
                        ServiceRequest::AudioWritePcm {
                            lease_id: audio_id,
                            pcm: vec![9, 8, 7, 6],
                        },
                        &mut provider,
                    )
                    .unwrap();
                let proc_rev = broker.revoke_process_with(proc_id, &mut provider);
                assert_eq!(proc_rev.grants_revoked, 2);
                assert_eq!(proc_rev.audio_streams_closed, 1);
                assert_eq!(proc_rev.storage_handles_closed, 1);
            }
            _ => {
                // Sudden mid-session crash/kill with every stream, camera lease, frames, and storage still live!
                let _ = g_audio;
                let summary = broker.revoke_process_with(proc_id, &mut provider);
                assert_eq!(summary.grants_revoked, 5);
                assert_eq!(summary.audio_streams_closed, 1);
                assert_eq!(summary.mic_streams_closed, 1);
                assert_eq!(summary.camera_leases_closed, 1);
                assert_eq!(summary.camera_frames_reclaimed, 2);
                assert_eq!(summary.storage_handles_closed, 1);
            }
        }

        // Record handles to confirm non-reuse across cycles.
        if cycle % 10 == 0 {
            stale_handles.push((ServiceKind::AudioPlayback, audio_id, 0));
            stale_handles.push((ServiceKind::MicStream, mic_id, 0));
            stale_handles.push((ServiceKind::CameraLease, cam_id, frame2));
            stale_handles.push((ServiceKind::ScopedStorage, g_stor.0, 0));
        }

        // Idempotent second revocation must be a clean zero no-op.
        assert_eq!(
            broker.revoke_process_with(proc_id, &mut provider).grants_revoked,
            0
        );
    }

    let final_t = broker.telemetry();
    assert_eq!(final_t.active_grants, 0);
    assert_eq!(final_t.active_audio_streams, 0);
    assert_eq!(final_t.active_mic_streams, 0);
    assert_eq!(final_t.active_camera_leases, 0);
    assert_eq!(final_t.active_camera_frames, 0);
    assert_eq!(final_t.active_storage_handles, 0);
    assert_eq!(final_t.grants_issued, 500);
    assert_eq!(final_t.grants_revoked, 500);
    assert_eq!(final_t.camera_frames_leased, 200);
    assert_eq!(final_t.camera_frames_released, 200);
    assert_eq!(provider.audio_closes.len(), total_expected_audio_closes);
    assert_eq!(provider.camera_releases.len(), total_expected_cam_releases);
    assert_eq!(provider.camera_lease_closes.len(), 100);
}
