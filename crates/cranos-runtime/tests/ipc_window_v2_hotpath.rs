use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, Ordering};
use std::alloc::System;
use std::collections::VecDeque;
use std::hint::black_box;
use std::sync::Mutex;
use std::time::Instant;

use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::service_ipc::{
    CameraFrame, HttpHeadersRef, HttpMethod, IpcCodecError, MAX_AUDIO_CHUNK_BYTES,
    MAX_CAMERA_FRAME_BYTES, MAX_MIC_CHUNK_BYTES, MAX_STORAGE_OBJECT_BYTES, SERVICE_IPC_HEADER_LEN,
    SERVICE_IPC_MAX_FRAME, ServiceBroker, ServiceCapability, ServiceProvider, ServiceRequest,
    ServiceRequestRef, ServiceResponse, ServiceResponseRef, TlsHttpReply, decode_request_frame,
    decode_request_ref, decode_response_frame, decode_response_ref, encode_request_frame,
    encode_request_into, encode_request_ref_into, encode_response_frame, encode_response_into,
    encode_response_ref_into, encoded_request_len,
};
use cranos_runtime::surface::{FOCUS, KEY, MOTION};
use cranos_runtime::window_protocol_v2::{
    DEFAULT_SESSION_BYTE_BUDGET, FrameV2, MAX_POLL_V2_QUEUE, META_FLAG_HAS_FRAME,
    META_FLAG_RESIZABLE, MetaOpV2, MetaResultV2, PixelFormatV2, PollEventV2, PresentV2,
    SCALE_1X_MILLI, STATE_ACTIVATED, WM_V2_VERSION, WindowMetaV2, WindowSurfaceTableV2,
};

struct CountingAlloc;

static COUNT_ACTIVE: AtomicBool = AtomicBool::new(false);

std::thread_local! {
    static TRACK_STATE: Cell<(bool, usize, usize)> = const { Cell::new((false, 0, 0)) };
}

static ALLOC_LOCK: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) {
            TRACK_STATE.with(|s| {
                let (active, calls, bytes) = s.get();
                if active {
                    s.set((true, calls + 1, bytes + layout.size()));
                }
            });
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) {
            TRACK_STATE.with(|s| {
                let (active, calls, bytes) = s.get();
                if active {
                    s.set((true, calls + 1, bytes + new_size));
                }
            });
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    TRACK_STATE.with(|s| s.set((true, 0, 0)));
    COUNT_ACTIVE.store(true, Ordering::Relaxed);
    let res = f();
    COUNT_ACTIVE.store(false, Ordering::Relaxed);
    let (_, calls, bytes) = TRACK_STATE.with(|s| {
        let prev = s.get();
        s.set((false, 0, 0));
        prev
    });
    (res, calls, bytes)
}

#[derive(Default)]
struct ParityProvider {
    audio_bytes: usize,
    http_calls: usize,
    cam_frames: VecDeque<(u32, u32, [u8; 16])>,
}

impl ServiceProvider for ParityProvider {
    fn on_audio_write(
        &mut self,
        _proc_id: u64,
        _lease_id: u64,
        _sample_rate_hz: u32,
        _channels: u8,
        pcm: &[u8],
    ) -> Result<(), i64> {
        self.audio_bytes += pcm.len();
        Ok(())
    }

    fn on_camera_next_frame(
        &mut self,
        _proc_id: u64,
        _device_id: u32,
        _max_bytes: usize,
    ) -> Result<Option<CameraFrame>, i64> {
        Ok(self.cam_frames.pop_front().map(|(w, h, b)| CameraFrame {
            width: w,
            height: h,
            bytes: b.to_vec(),
        }))
    }

    fn on_tls_http(
        &mut self,
        _proc_id: u64,
        method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        headers: &[(String, String)],
        body: &[u8],
    ) -> Result<TlsHttpReply, i64> {
        self.http_calls += 1;
        Ok(TlsHttpReply {
            status_code: if method == HttpMethod::Get { 200 } else { 201 },
            headers: headers.to_vec(),
            body: format!("{host}:{port}{path}:{}", body.len()).into_bytes(),
        })
    }
}

struct ZeroAllocAudioBenchProvider;

impl ServiceProvider for ZeroAllocAudioBenchProvider {
    fn on_audio_write(
        &mut self,
        _proc_id: u64,
        _lease_id: u64,
        _sample_rate_hz: u32,
        _channels: u8,
        _pcm: &[u8],
    ) -> Result<(), i64> {
        Ok(())
    }
}

fn make_meta(op: MetaOpV2, local_win_id: u32, host_token: u64, title_txt: &str) -> WindowMetaV2 {
    let mut title = [0u8; 64];
    let tbytes = title_txt.as_bytes();
    title[..tbytes.len()].copy_from_slice(tbytes);
    let mut app_id = [0u8; 48];
    app_id[..14].copy_from_slice(b"org.cranos.app");
    WindowMetaV2 {
        version: WM_V2_VERSION,
        op: op as u32,
        local_win_id,
        parent_local_id: 0,
        launch_id: 1,
        kind: 0,
        modal_scope: 0,
        flags: META_FLAG_HAS_FRAME | META_FLAG_RESIZABLE,
        min_w: 320,
        min_h: 240,
        max_w: 3840,
        max_h: 2160,
        anchor_x: 0,
        anchor_y: 0,
        anchor_w: 0,
        anchor_h: 0,
        host_token,
        configure_serial: 0,
        title,
        app_id,
        reserved: [0u8; 8],
    }
}

fn setup_broker_pair() -> (ServiceBroker, ServiceBroker, u64) {
    let mut b1 = ServiceBroker::new();
    let mut b2 = ServiceBroker::new();
    let mut handle = 0u64;
    for (idx, b) in [&mut b1, &mut b2].into_iter().enumerate() {
        b.grant(
            1,
            ServiceCapability::Preferences {
                namespace: String::from("app.editor"),
                max_bytes: 16_384,
                max_keys: 64,
                allow_write: true,
            },
        )
        .unwrap();
        b.grant(
            1,
            ServiceCapability::AudioPlayback {
                max_streams: 2,
                max_chunk_bytes: MAX_AUDIO_CHUNK_BYTES,
                sample_rate_hz: 48_000,
                channels: 2,
            },
        )
        .unwrap();
        b.grant(
            1,
            ServiceCapability::MicStream {
                max_streams: 2,
                max_chunk_bytes: MAX_MIC_CHUNK_BYTES,
                buffer_capacity_bytes: 8192,
            },
        )
        .unwrap();
        b.grant(
            1,
            ServiceCapability::CameraLease {
                device_id: 7,
                max_leases: 2,
                max_frame_bytes: MAX_CAMERA_FRAME_BYTES,
                max_inflight_frames: 4,
            },
        )
        .unwrap();
        b.grant(
            1,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("api.example.com")],
                max_request_bytes: 8192,
                max_response_bytes: 8192,
                allow_write_methods: false,
            },
        )
        .unwrap();
        let st = b
            .grant(
                1,
                ServiceCapability::ScopedStorage {
                    capacity_bytes: MAX_STORAGE_OBJECT_BYTES.min(4096),
                    allow_write: true,
                    initial_data: b"seed-blob".to_vec(),
                },
            )
            .unwrap();
        if idx == 0 {
            handle = st.0;
        } else {
            assert_eq!(handle, st.0);
        }
    }
    (b1, b2, handle)
}

#[test]
fn wire_and_error_parity_across_all_service_ipc_and_window_v2_variants() {
    let all_reqs = vec![
        ServiceRequest::PreferencesGet {
            namespace: String::from("app.editor"),
            key: String::from("font"),
        },
        ServiceRequest::PreferencesSet {
            namespace: String::from("app.editor"),
            key: String::from("font"),
            value: String::from("mono-14"),
        },
        ServiceRequest::PreferencesRemove {
            namespace: String::from("app.editor"),
            key: String::from("font"),
        },
        ServiceRequest::PreferencesKeys {
            namespace: String::from("app.editor"),
        },
        ServiceRequest::AudioOpenStream {
            sample_rate_hz: 48_000,
            channels: 2,
        },
        ServiceRequest::AudioWritePcm {
            lease_id: 2,
            pcm: vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88],
        },
        ServiceRequest::AudioCloseStream { lease_id: 2 },
        ServiceRequest::MicOpenStream,
        ServiceRequest::MicReadPcm {
            lease_id: 3,
            max_bytes: 512,
        },
        ServiceRequest::MicCloseStream { lease_id: 3 },
        ServiceRequest::CameraAcquireLease { device_id: 7 },
        ServiceRequest::CameraAcquireFrame { lease_id: 4 },
        ServiceRequest::CameraReleaseFrame {
            lease_id: 4,
            frame_id: 9,
        },
        ServiceRequest::CameraReleaseLease { lease_id: 4 },
        ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Get,
            host: String::from("Api.Example.Com"),
            port: 443,
            path: String::from("/v1/ping"),
            headers: vec![
                (String::from("Accept"), String::from("application/json")),
                (String::from("X-Trace"), String::from("42")),
            ],
            body: b"hello".to_vec(),
        },
        ServiceRequest::StorageStat { handle_id: 6 },
        ServiceRequest::StorageRead {
            handle_id: 6,
            offset: 1,
            len: 8,
        },
        ServiceRequest::StorageWrite {
            handle_id: 6,
            offset: 4,
            data: b"abcd".to_vec(),
        },
        ServiceRequest::StorageTruncate {
            handle_id: 6,
            new_len: 12,
        },
    ];

    let mut scratch_a = [0u8; SERVICE_IPC_MAX_FRAME];
    let mut scratch_b = [0u8; SERVICE_IPC_MAX_FRAME];
    for (idx, req) in all_reqs.iter().enumerate() {
        let req_id = (idx as u64) + 1;
        let wire_owned = encode_request_frame(req_id, req).unwrap();
        assert_eq!(wire_owned.len(), encoded_request_len(req).unwrap());
        let len_into = encode_request_into(req_id, req, &mut scratch_a).unwrap();
        assert_eq!(&scratch_a[..len_into], wire_owned.as_slice());
        let (dec_id, dec_ref) = decode_request_ref(&wire_owned).unwrap();
        assert_eq!(dec_id, req_id);
        assert_eq!(dec_ref.to_owned(), *req);
        assert_eq!(
            decode_request_frame(&wire_owned).unwrap(),
            (req_id, req.clone())
        );
        let len_ref_into = encode_request_ref_into(req_id, &dec_ref, &mut scratch_b).unwrap();
        assert_eq!(&scratch_b[..len_ref_into], wire_owned.as_slice());
    }

    // Exercise parallel broker execution (`dispatch_frame_with` vs `dispatch_frame_into_with`)
    // across all 19 requests, cross-process denials, provider callbacks, and short-buffer failures.
    let (mut b_alloc, mut b_into, storage_h) = setup_broker_pair();
    let mut p_alloc = ParityProvider::default();
    let mut p_into = ParityProvider::default();

    let open_audio_wire = encode_request_frame(
        1,
        &ServiceRequest::AudioOpenStream {
            sample_rate_hz: 48_000,
            channels: 2,
        },
    )
    .unwrap();
    // Prove undersized output buffer leaves broker untouched with 0 leaked streams!
    let mut tiny = [0u8; SERVICE_IPC_HEADER_LEN + 11];
    assert!(matches!(
        b_into.dispatch_frame_into_with(1, &open_audio_wire, &mut p_into, &mut tiny),
        Err(IpcCodecError::OutputBufferTooSmall { needed: 44, .. })
    ));
    assert_eq!(b_into.telemetry().active_audio_streams, 0);
    // Unauthorized process still fits EACCES reply in 32-byte buffer!
    let err_len = b_into
        .dispatch_frame_into_with(0, &open_audio_wire, &mut p_into, &mut tiny[..32])
        .unwrap();
    assert_eq!(err_len, SERVICE_IPC_HEADER_LEN);
    assert_eq!(decode_response_frame(&tiny[..err_len]).unwrap().3, Err(-13));
    let mut b0_cmp = b_alloc
        .dispatch_frame_with(0, &open_audio_wire, &mut p_alloc)
        .unwrap();
    assert_eq!(&tiny[..err_len], b0_cmp.as_slice());
    b0_cmp.clear();

    let r1 = b_alloc
        .dispatch_frame_with(1, &open_audio_wire, &mut p_alloc)
        .unwrap();
    let l1 = b_into
        .dispatch_frame_into_with(1, &open_audio_wire, &mut p_into, &mut scratch_a)
        .unwrap();
    assert_eq!(r1.as_slice(), &scratch_a[..l1]);
    let Ok(ServiceResponse::StreamOpened {
        lease_id: audio_l, ..
    }) = decode_response_frame(&r1).unwrap().3
    else {
        panic!("expected opened audio stream");
    };

    let open_mic_wire = encode_request_frame(2, &ServiceRequest::MicOpenStream).unwrap();
    let rm = b_alloc
        .dispatch_frame_with(1, &open_mic_wire, &mut p_alloc)
        .unwrap();
    let lm = b_into
        .dispatch_frame_into_with(1, &open_mic_wire, &mut p_into, &mut scratch_a)
        .unwrap();
    assert_eq!(rm.as_slice(), &scratch_a[..lm]);
    let Ok(ServiceResponse::StreamOpened {
        lease_id: mic_l, ..
    }) = decode_response_frame(&rm).unwrap().3
    else {
        panic!("expected opened mic stream");
    };
    b_alloc
        .push_mic_pcm(mic_l, &[1, 2, 3, 4, 5, 6, 7, 8])
        .unwrap();
    b_into
        .push_mic_pcm(mic_l, &[1, 2, 3, 4, 5, 6, 7, 8])
        .unwrap();

    let open_cam_wire =
        encode_request_frame(3, &ServiceRequest::CameraAcquireLease { device_id: 7 }).unwrap();
    let rc = b_alloc
        .dispatch_frame_with(1, &open_cam_wire, &mut p_alloc)
        .unwrap();
    let lc = b_into
        .dispatch_frame_into_with(1, &open_cam_wire, &mut p_into, &mut scratch_a)
        .unwrap();
    assert_eq!(rc.as_slice(), &scratch_a[..lc]);
    let Ok(ServiceResponse::CameraLeaseAcquired {
        lease_id: cam_l, ..
    }) = decode_response_frame(&rc).unwrap().3
    else {
        panic!("expected camera lease");
    };
    b_alloc
        .enqueue_camera_frame(
            7,
            CameraFrame {
                width: 4,
                height: 4,
                bytes: vec![0xCC; 16],
            },
        )
        .unwrap();
    b_into
        .enqueue_camera_frame(
            7,
            CameraFrame {
                width: 4,
                height: 4,
                bytes: vec![0xCC; 16],
            },
        )
        .unwrap();

    // MicReadPcm and CameraAcquireFrame short-buffer must NOT drop buffered audio/frames!
    let mic_read_req = encode_request_frame(
        4,
        &ServiceRequest::MicReadPcm {
            lease_id: mic_l,
            max_bytes: 8,
        },
    )
    .unwrap();
    assert!(matches!(
        b_into.dispatch_frame_into_with(1, &mic_read_req, &mut p_into, &mut scratch_a[..38]),
        Err(IpcCodecError::OutputBufferTooSmall { needed: 44, .. })
    ));
    let cam_frame_req =
        encode_request_frame(5, &ServiceRequest::CameraAcquireFrame { lease_id: cam_l }).unwrap();
    assert!(matches!(
        b_into.dispatch_frame_into_with(1, &cam_frame_req, &mut p_into, &mut scratch_a[..40]),
        Err(IpcCodecError::OutputBufferTooSmall { needed: 76, .. })
    ));
    assert_eq!(b_into.telemetry().active_camera_frames, 0);

    let seq_reqs = vec![
        ServiceRequest::PreferencesSet {
            namespace: String::from("app.editor"),
            key: String::from("theme"),
            value: String::from("nord"),
        },
        ServiceRequest::PreferencesSet {
            namespace: String::from("app.editor"),
            key: String::from("theme"),
            value: String::from("solarized"),
        },
        ServiceRequest::PreferencesGet {
            namespace: String::from("app.editor"),
            key: String::from("theme"),
        },
        ServiceRequest::PreferencesGet {
            namespace: String::from("app.editor"),
            key: String::from("missing"),
        },
        ServiceRequest::PreferencesKeys {
            namespace: String::from("app.editor"),
        },
        ServiceRequest::PreferencesRemove {
            namespace: String::from("app.editor"),
            key: String::from("theme"),
        },
        ServiceRequest::AudioWritePcm {
            lease_id: audio_l,
            pcm: vec![0x5Au8; 256],
        },
        ServiceRequest::AudioCloseStream { lease_id: audio_l },
        ServiceRequest::MicReadPcm {
            lease_id: mic_l,
            max_bytes: 8,
        },
        ServiceRequest::MicCloseStream { lease_id: mic_l },
        ServiceRequest::CameraAcquireFrame { lease_id: cam_l },
        ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Get,
            host: String::from("api.example.com"),
            port: 443,
            path: String::from("/ok"),
            headers: vec![(String::from("X-Test"), String::from("1"))],
            body: Vec::new(),
        },
        ServiceRequest::TlsHttpRequest {
            method: HttpMethod::Post,
            host: String::from("api.example.com"),
            port: 443,
            path: String::from("/denied"),
            headers: Vec::new(),
            body: Vec::new(),
        },
        ServiceRequest::StorageStat {
            handle_id: storage_h,
        },
        ServiceRequest::StorageRead {
            handle_id: storage_h,
            offset: 0,
            len: 32,
        },
        ServiceRequest::StorageWrite {
            handle_id: storage_h,
            offset: 4,
            data: b"-xyz".to_vec(),
        },
        ServiceRequest::StorageTruncate {
            handle_id: storage_h,
            new_len: 6,
        },
    ];

    for (i, req) in seq_reqs.iter().enumerate() {
        let req_id = 10 + (i as u64);
        let req_wire = encode_request_frame(req_id, req).unwrap();
        let reply_alloc = b_alloc
            .dispatch_frame_with(1, &req_wire, &mut p_alloc)
            .unwrap();
        let n_into = b_into
            .dispatch_frame_into_with(1, &req_wire, &mut p_into, &mut scratch_a)
            .unwrap();
        assert_eq!(
            reply_alloc.as_slice(),
            &scratch_a[..n_into],
            "wire mismatch on seq step {i}: {req:?}"
        );

        let (dec_id, dec_kind, dec_op, dec_res_ref) =
            decode_response_ref(&scratch_a[..n_into]).unwrap();
        let enc_into_n = match &dec_res_ref {
            Ok(ok_ref) => {
                encode_response_ref_into(dec_id, dec_kind, dec_op, &Ok(*ok_ref), &mut scratch_b)
                    .unwrap()
            }
            Err(e) => encode_response_ref_into(dec_id, dec_kind, dec_op, &Err(*e), &mut scratch_b)
                .unwrap(),
        };
        assert_eq!(reply_alloc.as_slice(), &scratch_b[..enc_into_n]);
        let owned = decode_response_frame(&reply_alloc).unwrap();
        assert_eq!(
            (dec_id, dec_kind, dec_op, dec_res_ref.map(|r| r.to_owned())),
            owned
        );
        let enc_owned_into =
            encode_response_into(dec_id, dec_kind, dec_op, &owned.3, &mut scratch_b).unwrap();
        assert_eq!(reply_alloc.as_slice(), &scratch_b[..enc_owned_into]);
    }
    assert_eq!(b_alloc.telemetry(), b_into.telemetry());
    assert_eq!(p_alloc.audio_bytes, p_into.audio_bytes);
    assert_eq!(p_alloc.http_calls, p_into.http_calls);

    // Window Protocol v2 wire + crop parity across shadow-inset, full-width, HiDPI, and short dst.
    let meta = make_meta(MetaOpV2::Map, 7, 0, "CranOS Editor");
    let mut meta_scratch = [0u8; WindowMetaV2::WIRE_BYTES];
    meta.write_bytes(&mut meta_scratch);
    assert_eq!(meta_scratch, meta.to_bytes());
    assert_eq!(meta.title_slice(), "CranOS Editor");
    assert_eq!(meta.app_id_slice(), "org.cranos.app");

    let desc = PresentV2 {
        version: WM_V2_VERSION,
        local_win_id: 7,
        host_token: 1,
        commit_seq: 1,
        pixels_gva: 0x4000_0000,
        pixel_format: PixelFormatV2::Xrgb8888 as u32,
        stride_bytes: 120 * 4,
        raster_w: 120,
        raster_h: 90,
        logical_buffer_w: 80,
        logical_buffer_h: 60,
        geom_x: 8,
        geom_y: 6,
        geom_w: 64,
        geom_h: 48,
        opaque_flags: 1,
        request: 0,
    };
    let mut pres_scratch = [0u8; PresentV2::WIRE_BYTES];
    desc.write_bytes(&mut pres_scratch);
    assert_eq!(pres_scratch, desc.to_bytes());

    let pixels: Vec<u8> = (0..(120 * 90 * 4))
        .map(|i| ((i * 13) & 0xFF) as u8)
        .collect();
    let frame_hidpi = FrameV2 {
        commit_seq: 1,
        pixel_format: PixelFormatV2::Xrgb8888,
        raster_w: 120,
        raster_h: 90,
        logical_buffer_w: 80,
        logical_buffer_h: 60,
        geom_x: 8,
        geom_y: 6,
        geom_w: 64,
        geom_h: 48,
        opaque_flags: 1,
        pixels,
    };
    let cropped_ref = frame_hidpi.crop_visible_geometry().unwrap();
    let mut crop_vec = Vec::with_capacity(cropped_ref.pixels.len());
    let (cw, ch) = frame_hidpi
        .crop_visible_geometry_into(&mut crop_vec)
        .unwrap();
    assert_eq!((cw, ch), (cropped_ref.width, cropped_ref.height));
    assert_eq!(crop_vec, cropped_ref.pixels);

    let mut short_slice = vec![0xEEu8; cropped_ref.pixels.len() - 1];
    assert_eq!(
        frame_hidpi.crop_visible_geometry_to_slice(&mut short_slice),
        None
    );
    assert!(short_slice.iter().all(|&b| b == 0xEE));

    let mut exact_slice = vec![0u8; cropped_ref.pixels.len() + 16];
    let (sw, sh, sn) = frame_hidpi
        .crop_visible_geometry_to_slice(&mut exact_slice)
        .unwrap();
    assert_eq!((sw, sh, sn), (cw, ch, cropped_ref.pixels.len()));
    assert_eq!(&exact_slice[..sn], cropped_ref.pixels.as_slice());

    // Verify full-width zero-left bulk path parity as well.
    let frame_fullw = FrameV2 {
        commit_seq: 2,
        pixel_format: PixelFormatV2::Xrgb8888,
        raster_w: 64,
        raster_h: 48,
        logical_buffer_w: 64,
        logical_buffer_h: 48,
        geom_x: 0,
        geom_y: 4,
        geom_w: 64,
        geom_h: 40,
        opaque_flags: 1,
        pixels: (0..(64 * 48 * 4)).map(|i| (i & 0xFF) as u8).collect(),
    };
    let cropped_fw = frame_fullw.crop_visible_geometry().unwrap();
    let mut fw_slice = vec![0u8; cropped_fw.pixels.len()];
    let (fw, fh, fwn) = frame_fullw
        .crop_visible_geometry_to_slice(&mut fw_slice)
        .unwrap();
    assert_eq!((fw, fh, fwn), (64, 40, cropped_fw.pixels.len()));
    assert_eq!(fw_slice, cropped_fw.pixels);
}

#[test]
fn zero_alloc_hotpath_10k_service_ipc_cycles() {
    let mut broker = ServiceBroker::new();
    broker
        .grant(
            1,
            ServiceCapability::Preferences {
                namespace: String::from("app.editor"),
                max_bytes: 16_384,
                max_keys: 64,
                allow_write: true,
            },
        )
        .unwrap();
    broker
        .grant(
            1,
            ServiceCapability::AudioPlayback {
                max_streams: 2,
                max_chunk_bytes: MAX_AUDIO_CHUNK_BYTES,
                sample_rate_hz: 48_000,
                channels: 2,
            },
        )
        .unwrap();
    broker
        .grant(
            1,
            ServiceCapability::MicStream {
                max_streams: 2,
                max_chunk_bytes: MAX_MIC_CHUNK_BYTES,
                buffer_capacity_bytes: 8192,
            },
        )
        .unwrap();
    broker
        .grant(
            1,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("api.example.com")],
                max_request_bytes: 8192,
                max_response_bytes: 8192,
                allow_write_methods: false,
            },
        )
        .unwrap();
    let storage_h = broker
        .grant(
            1,
            ServiceCapability::ScopedStorage {
                capacity_bytes: 4096,
                allow_write: true,
                initial_data: vec![0x22; 256],
            },
        )
        .unwrap()
        .0;

    // Warm up one key in preferences, audio stream, and mic stream before measuring.
    broker
        .execute(
            1,
            ServiceRequest::PreferencesSet {
                namespace: String::from("app.editor"),
                key: String::from("theme"),
                value: String::from("nord-dark"),
            },
        )
        .unwrap();
    let Ok(ServiceResponse::StreamOpened {
        lease_id: audio_l, ..
    }) = broker.execute(
        1,
        ServiceRequest::AudioOpenStream {
            sample_rate_hz: 48_000,
            channels: 2,
        },
    )
    else {
        panic!("audio open failed");
    };
    let Ok(ServiceResponse::StreamOpened {
        lease_id: mic_l, ..
    }) = broker.execute(1, ServiceRequest::MicOpenStream)
    else {
        panic!("mic open failed");
    };

    let req_prefs_get = ServiceRequest::PreferencesGet {
        namespace: String::from("app.editor"),
        key: String::from("theme"),
    };
    let req_prefs_set_a = ServiceRequest::PreferencesSet {
        namespace: String::from("app.editor"),
        key: String::from("theme"),
        value: String::from("nord"),
    };
    let req_prefs_set_b = ServiceRequest::PreferencesSet {
        namespace: String::from("app.editor"),
        key: String::from("theme"),
        value: String::from("gruvbox"),
    };
    let req_prefs_keys = ServiceRequest::PreferencesKeys {
        namespace: String::from("app.editor"),
    };
    let req_audio = ServiceRequest::AudioWritePcm {
        lease_id: audio_l,
        pcm: vec![0x5Au8; 4096],
    };
    let req_mic = ServiceRequest::MicReadPcm {
        lease_id: mic_l,
        max_bytes: 512,
    };
    let req_stat = ServiceRequest::StorageStat {
        handle_id: storage_h,
    };
    let req_read = ServiceRequest::StorageRead {
        handle_id: storage_h,
        offset: 0,
        len: 128,
    };
    let req_write = ServiceRequest::StorageWrite {
        handle_id: storage_h,
        offset: 16,
        data: vec![0x7E; 64],
    };
    // TlsHttp with empty headers is denied fail-closed on POST without allocation.
    let req_http_denied = ServiceRequest::TlsHttpRequest {
        method: HttpMethod::Post,
        host: String::from("Api.Example.Com"),
        port: 443,
        path: String::from("/v1/blocked"),
        headers: Vec::new(),
        body: Vec::new(),
    };

    let mut tx = [0u8; SERVICE_IPC_MAX_FRAME];
    let mut rx = [0u8; SERVICE_IPC_MAX_FRAME];
    let mic_chunk = [0x11u8; 64];
    let mut provider = ZeroAllocAudioBenchProvider;

    // Warm up MicBuffer's internal VecDeque ring once so steady-state cycles allocate 0 bytes.
    broker.push_mic_pcm(mic_l, &mic_chunk).unwrap();
    let warm_n = encode_request_into(999_999, &req_mic, &mut tx).unwrap();
    let _ = broker
        .dispatch_frame_into_with(1, &tx[..warm_n], &mut provider, &mut rx)
        .unwrap();

    let ((), calls, bytes) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let id = i + 1;
            let req = match i % 9 {
                0 => &req_prefs_get,
                1 => {
                    if i % 2 == 0 {
                        &req_prefs_set_a
                    } else {
                        &req_prefs_set_b
                    }
                }
                2 => &req_prefs_keys,
                3 => &req_audio,
                4 => {
                    broker.push_mic_pcm(mic_l, &mic_chunk).unwrap();
                    &req_mic
                }
                5 => &req_stat,
                6 => &req_read,
                7 => &req_write,
                _ => &req_http_denied,
            };
            let n = encode_request_into(id, req, &mut tx).unwrap();
            let (_, req_ref) = decode_request_ref(&tx[..n]).unwrap();
            assert_eq!(req_ref.op(), req.op());
            let rlen = broker
                .dispatch_frame_into_with(1, &tx[..n], &mut provider, &mut rx)
                .unwrap();
            let (rid, kind, op, outcome) = decode_response_ref(&rx[..rlen]).unwrap();
            assert_eq!((rid, kind, op), (id, req.kind(), req.op()));
            if i % 9 == 8 {
                assert_eq!(outcome, Err(-13));
            } else {
                assert!(outcome.is_ok());
            }
        }
    });
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "expected zero heap allocations in steady-state service_ipc hot path, got {calls} calls ({bytes} bytes)"
    );
}

#[test]
fn zero_alloc_hotpath_10k_window_protocol_v2_cycles() {
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let mut primary_id = HostWindowId(0);
    let mut primary_tok = 0u64;
    for idx in 1..=32u32 {
        let m = make_meta(MetaOpV2::Map, idx, 0, "CranOS Window");
        let MetaResultV2::Mapped {
            host_id,
            host_token,
        } = table.handle_meta(&m, || HostWindowId(u64::from(idx)))
        else {
            panic!("map failed");
        };
        if idx == 16 {
            primary_id = host_id;
            primary_tok = host_token;
        }
    }

    let meta_upd = make_meta(MetaOpV2::Update, 16, primary_tok, "CranOS");
    let mut raw_meta = [0u8; WindowMetaV2::WIRE_BYTES];
    meta_upd.write_bytes(&mut raw_meta);
    let mut meta_out = [0u8; WindowMetaV2::WIRE_BYTES];

    let pres = PresentV2 {
        version: WM_V2_VERSION,
        local_win_id: 16,
        host_token: primary_tok,
        commit_seq: 1,
        pixels_gva: 0x4000_0000,
        pixel_format: PixelFormatV2::Xrgb8888 as u32,
        stride_bytes: 320 * 4,
        raster_w: 320,
        raster_h: 200,
        logical_buffer_w: 320,
        logical_buffer_h: 200,
        geom_x: 0,
        geom_y: 8,
        geom_w: 320,
        geom_h: 184,
        opaque_flags: 1,
        request: 0,
    };
    let mut raw_pres = [0u8; PresentV2::WIRE_BYTES];
    pres.write_bytes(&mut raw_pres);
    let mut pres_out = [0u8; PresentV2::WIRE_BYTES];

    let frame = FrameV2 {
        commit_seq: 1,
        pixel_format: PixelFormatV2::Xrgb8888,
        raster_w: 320,
        raster_h: 200,
        logical_buffer_w: 320,
        logical_buffer_h: 200,
        geom_x: 0,
        geom_y: 8,
        geom_w: 320,
        geom_h: 184,
        opaque_flags: 1,
        pixels: vec![0x3Cu8; 320 * 200 * 4],
    };
    let mut crop_vec = Vec::with_capacity(320 * 184 * 4);
    let mut crop_slice = vec![0u8; 320 * 184 * 4];
    // Pre-seed two motion events so coalescing overwrites back in-place, plus test queue wrap at 256.
    for _ in 0..2 {
        assert!(table.push_event(primary_id, MOTION, 1, 1, SCALE_1X_MILLI, STATE_ACTIVATED));
    }
    assert_ne!(table.poll_event(), PollEventV2::EMPTY);

    let ((), calls, bytes) = measure_allocs(|| {
        // Warm up Title change inside existing String capacity once? First MetaOpV2::Update updates
        // "CranOS Window" -> "CranOS" inside already-allocated 13-byte buffer (0 allocs!).
        for i in 0..10_000u32 {
            let m = WindowMetaV2::from_bytes(&raw_meta).unwrap();
            m.write_bytes(&mut meta_out);
            let p = PresentV2::from_bytes(&raw_pres).unwrap();
            p.write_bytes(&mut pres_out);
            assert_eq!(
                table.handle_meta(&m, || HostWindowId(999)),
                MetaResultV2::Updated(primary_id)
            );
            assert!(table.push_event(
                primary_id,
                MOTION,
                (i & 0xFF) + 1,
                2,
                SCALE_1X_MILLI,
                STATE_ACTIVATED
            ));
            // Enqueue another consecutive MOTION so in-place coalescing triggers, then drain.
            assert!(table.push_event(
                primary_id,
                MOTION,
                (i & 0xFF) + 2,
                3,
                SCALE_1X_MILLI,
                STATE_ACTIVATED
            ));
            let ev = table.poll_event();
            assert_eq!(ev.kind(), MOTION);

            if i % 50 == 0 {
                let (w, h) = frame.crop_visible_geometry_into(&mut crop_vec).unwrap();
                assert_eq!((w, h), (320, 184));
                let (sw, sh, sn) = frame
                    .crop_visible_geometry_to_slice(&mut crop_slice)
                    .unwrap();
                assert_eq!((sw, sh, sn), (320, 184, 320 * 184 * 4));
            }
        }
    });
    assert_eq!(table.poll_event(), PollEventV2::EMPTY);
    let _ = MAX_POLL_V2_QUEUE;
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "expected zero heap allocations in steady-state window_protocol_v2 hot path, got {calls} calls ({bytes} bytes)"
    );
}

#[test]
#[ignore]
fn bench_ipc_and_window_v2_hotpath() {
    // 1. Service IPC small codec round-trip (PreferencesGet, 100k): legacy vs zero-alloc ref+into
    let small_req = ServiceRequest::PreferencesGet {
        namespace: String::from("app.editor"),
        key: String::from("theme.dark"),
    };
    let small_resp = Ok(ServiceResponse::PreferencesValue(Some(String::from(
        "nord",
    ))));
    let small_resp_ref = Ok(ServiceResponseRef::PreferencesValue(Some("nord")));
    let small_req_wire = encode_request_frame(42, &small_req).unwrap();
    let small_resp_wire =
        encode_response_frame(42, small_req.kind(), small_req.op(), &small_resp).unwrap();
    let iters = 100_000u64;
    let mut scratch = [0u8; SERVICE_IPC_MAX_FRAME];
    let mut resp_scratch = [0u8; SERVICE_IPC_MAX_FRAME];

    let t0 = Instant::now();
    for i in 0..iters {
        let len = encode_request_into(i + 1, &small_req, &mut scratch).unwrap();
        black_box(decode_request_frame(black_box(&scratch[..len])).unwrap());
        let resp_buf =
            encode_response_frame(i + 1, small_req.kind(), small_req.op(), &small_resp).unwrap();
        let (_, _, _, outcome) = decode_response_frame(black_box(&resp_buf)).unwrap();
        black_box(outcome.unwrap());
    }
    let dt_small = t0.elapsed().as_secs_f64();
    let bytes_small = ((small_req_wire.len() + small_resp_wire.len()) as f64) * (iters as f64);
    println!(
        "BENCH ipc_small_100k_legacy: ns/rt={:.2} MiB/s={:.2}",
        (dt_small * 1e9) / (iters as f64),
        bytes_small / (1024.0 * 1024.0 * dt_small)
    );

    let ((), small_allocs, _) = measure_allocs(|| {
        let t0z = Instant::now();
        for i in 0..iters {
            let len = encode_request_into(i + 1, &small_req, &mut scratch).unwrap();
            black_box(decode_request_ref(black_box(&scratch[..len])).unwrap());
            let rlen = encode_response_ref_into(
                i + 1,
                small_req.kind(),
                small_req.op(),
                &small_resp_ref,
                &mut resp_scratch,
            )
            .unwrap();
            let (_, _, _, outcome) = decode_response_ref(black_box(&resp_scratch[..rlen])).unwrap();
            black_box(outcome.unwrap());
        }
        let dt_small_z = t0z.elapsed().as_secs_f64();
        println!(
            "BENCH ipc_small_100k_zeroalloc: ns/rt={:.2} MiB/s={:.2}",
            (dt_small_z * 1e9) / (iters as f64),
            bytes_small / (1024.0 * 1024.0 * dt_small_z)
        );
    });
    println!("BENCH ipc_small_100k_zeroalloc_count={small_allocs}");

    // 2. Service IPC large AudioWritePcm (4 KiB PCM) dispatch: legacy vs dispatch_frame_into_with
    let mut broker = ServiceBroker::new();
    broker
        .grant(
            1,
            ServiceCapability::AudioPlayback {
                max_streams: 2,
                max_chunk_bytes: MAX_AUDIO_CHUNK_BYTES,
                sample_rate_hz: 48_000,
                channels: 2,
            },
        )
        .unwrap();
    let Ok(ServiceResponse::StreamOpened { lease_id, .. }) = broker.execute(
        1,
        ServiceRequest::AudioOpenStream {
            sample_rate_hz: 48_000,
            channels: 2,
        },
    ) else {
        panic!("open audio failed");
    };
    let audio_req = ServiceRequest::AudioWritePcm {
        lease_id,
        pcm: vec![0x5Au8; 4096],
    };
    let audio_wire = encode_request_frame(99, &audio_req).unwrap();
    let mut provider = ZeroAllocAudioBenchProvider;

    let t1 = Instant::now();
    for _ in 0..iters {
        let len = encode_request_into(99, &audio_req, &mut scratch).unwrap();
        let reply = broker
            .dispatch_frame_with(1, black_box(&scratch[..len]), &mut provider)
            .unwrap();
        let (_, _, _, outcome) = decode_response_frame(black_box(&reply)).unwrap();
        black_box(outcome.unwrap());
    }
    let dt_audio = t1.elapsed().as_secs_f64();
    println!(
        "BENCH ipc_audio4k_dispatch_100k_legacy: ns/call={:.2} MiB/s={:.2}",
        (dt_audio * 1e9) / (iters as f64),
        ((audio_wire.len() as f64) * (iters as f64)) / (1024.0 * 1024.0 * dt_audio)
    );

    let ((), audio_allocs, _) = measure_allocs(|| {
        let t1z = Instant::now();
        for _ in 0..iters {
            let len = encode_request_into(99, &audio_req, &mut scratch).unwrap();
            let rlen = broker
                .dispatch_frame_into_with(
                    1,
                    black_box(&scratch[..len]),
                    &mut provider,
                    &mut resp_scratch,
                )
                .unwrap();
            let (_, _, _, outcome) = decode_response_ref(black_box(&resp_scratch[..rlen])).unwrap();
            black_box(outcome.unwrap());
        }
        let dt_audio_z = t1z.elapsed().as_secs_f64();
        println!(
            "BENCH ipc_audio4k_dispatch_100k_zeroalloc: ns/call={:.2} MiB/s={:.2}",
            (dt_audio_z * 1e9) / (iters as f64),
            ((audio_wire.len() as f64) * (iters as f64)) / (1024.0 * 1024.0 * dt_audio_z)
        );
    });
    println!("BENCH ipc_audio4k_dispatch_100k_zeroalloc_count={audio_allocs}");

    // 3. Service IPC TlsHttpRequest codec (100k): legacy owned vs zero-alloc borrowed ref
    let http_req = ServiceRequest::TlsHttpRequest {
        method: HttpMethod::Get,
        host: String::from("Api.Example.COM"),
        port: 443,
        path: String::from("/v1/status?ok=1"),
        headers: vec![
            (String::from("Accept"), String::from("application/json")),
            (String::from("User-Agent"), String::from("CranOS/1.0")),
        ],
        body: Vec::new(),
    };
    let t2 = Instant::now();
    for _ in 0..iters {
        let len = encode_request_into(7, &http_req, &mut scratch).unwrap();
        black_box(decode_request_frame(black_box(&scratch[..len])).unwrap());
    }
    let dt_http = t2.elapsed().as_secs_f64();
    println!(
        "BENCH ipc_http_codec_100k_legacy: ns/rt={:.2}",
        (dt_http * 1e9) / (iters as f64)
    );

    let ((), http_allocs, _) = measure_allocs(|| {
        let t2z = Instant::now();
        for _ in 0..iters {
            let len = encode_request_into(7, &http_req, &mut scratch).unwrap();
            let (_, dec) = decode_request_ref(black_box(&scratch[..len])).unwrap();
            if let ServiceRequestRef::TlsHttpRequest { headers, .. } = dec {
                for (k, v) in headers.iter() {
                    black_box((k, v));
                }
            }
        }
        let dt_http_z = t2z.elapsed().as_secs_f64();
        println!(
            "BENCH ipc_http_codec_100k_zeroalloc: ns/rt={:.2}",
            (dt_http_z * 1e9) / (iters as f64)
        );
    });
    println!("BENCH ipc_http_codec_100k_zeroalloc_count={http_allocs}");
    assert_eq!(HttpHeadersRef::EMPTY.len(), 0);

    // 4. Window Protocol v2 wire Meta + Present + Update + PollEvent (100k)
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let mut primary_id = HostWindowId(0);
    let mut primary_tok = 0u64;
    for idx in 1..=32u32 {
        let m = make_meta(MetaOpV2::Map, idx, 0, "CranOS App");
        let MetaResultV2::Mapped {
            host_id,
            host_token,
        } = table.handle_meta(&m, || HostWindowId(u64::from(idx)))
        else {
            panic!("map failed");
        };
        if idx == 16 {
            primary_id = host_id;
            primary_tok = host_token;
        }
    }
    let meta_upd = make_meta(MetaOpV2::Update, 16, primary_tok, "CranOS App");
    let mut raw_meta = meta_upd.to_bytes();
    let pres_desc = PresentV2 {
        version: WM_V2_VERSION,
        local_win_id: 16,
        host_token: primary_tok,
        commit_seq: 1,
        pixels_gva: 0x4000_0000,
        pixel_format: PixelFormatV2::Xrgb8888 as u32,
        stride_bytes: 1280 * 4,
        raster_w: 1280,
        raster_h: 720,
        logical_buffer_w: 1280,
        logical_buffer_h: 720,
        geom_x: 0,
        geom_y: 0,
        geom_w: 1280,
        geom_h: 720,
        opaque_flags: 1,
        request: 0,
    };
    let mut raw_pres = pres_desc.to_bytes();

    // Pre-warm poll_queue capacity once before measuring steady-state zero-alloc path.
    assert!(table.push_event(primary_id, KEY, 1, 1, SCALE_1X_MILLI, STATE_ACTIVATED));
    assert_ne!(table.poll_event(), PollEventV2::EMPTY);

    let ((), wmv2_allocs, _) = measure_allocs(|| {
        let t3 = Instant::now();
        for i in 0..iters {
            let m = WindowMetaV2::from_bytes(black_box(&raw_meta)).unwrap();
            m.write_bytes(&mut raw_meta);
            let p = PresentV2::from_bytes(black_box(&raw_pres)).unwrap();
            p.write_bytes(&mut raw_pres);
            black_box(table.handle_meta(&m, || HostWindowId(999)));
            table.push_event(
                primary_id,
                if i % 4 == 0 { KEY } else { MOTION },
                (i as u32) & 0xFF,
                1,
                SCALE_1X_MILLI,
                STATE_ACTIVATED,
            );
            if i % 4 == 0 {
                table.push_event(primary_id, FOCUS, 1, 0, SCALE_1X_MILLI, STATE_ACTIVATED);
            }
            black_box(table.poll_event());
        }
        let dt_wmv2 = t3.elapsed().as_secs_f64();
        println!(
            "BENCH wmv2_meta_present_poll_100k: ns/op={:.2}",
            (dt_wmv2 * 1e9) / (iters as f64)
        );
    });
    while table.poll_event() != PollEventV2::EMPTY {}
    println!("BENCH wmv2_meta_present_poll_100k_alloc_count={wmv2_allocs}");

    // 5. FrameV2 crop_visible_geometry vs crop_visible_geometry_to_slice (1280x700 from 1280x720)
    let frame_fullw = FrameV2 {
        commit_seq: 1,
        pixel_format: PixelFormatV2::Xrgb8888,
        raster_w: 1280,
        raster_h: 720,
        logical_buffer_w: 1280,
        logical_buffer_h: 720,
        geom_x: 0,
        geom_y: 10,
        geom_w: 1280,
        geom_h: 700,
        opaque_flags: 1,
        pixels: vec![0x3C; 1280 * 720 * 4],
    };
    let crop_iters = 500u64;
    let t4 = Instant::now();
    for _ in 0..crop_iters {
        black_box(frame_fullw.crop_visible_geometry().unwrap());
    }
    let dt_crop = t4.elapsed().as_secs_f64();
    println!(
        "BENCH wmv2_crop_1280x700_500_legacy: us/frame={:.2} MiB/s={:.2}",
        (dt_crop * 1e6) / (crop_iters as f64),
        ((crop_iters as f64) * (1280.0 * 700.0 * 4.0)) / (1024.0 * 1024.0 * dt_crop)
    );

    let mut crop_scratch = vec![0u8; 1280 * 700 * 4];
    // Pre-fault destination buffer pages once outside the timed loop (compositor buffer reuse).
    black_box(
        frame_fullw
            .crop_visible_geometry_to_slice(&mut crop_scratch)
            .unwrap(),
    );
    let ((), crop_allocs, _) = measure_allocs(|| {
        let t4z = Instant::now();
        for _ in 0..crop_iters {
            black_box(
                frame_fullw
                    .crop_visible_geometry_to_slice(black_box(&mut crop_scratch))
                    .unwrap(),
            );
        }
        let dt_crop_z = t4z.elapsed().as_secs_f64();
        println!(
            "BENCH wmv2_crop_1280x700_500_zeroalloc: us/frame={:.2} MiB/s={:.2}",
            (dt_crop_z * 1e6) / (crop_iters as f64),
            ((crop_iters as f64) * (1280.0 * 700.0 * 4.0)) / (1024.0 * 1024.0 * dt_crop_z)
        );
    });
    println!("BENCH wmv2_crop_1280x700_500_zeroalloc_count={crop_allocs}");
}
