// End-to-end integration tests exercising Cranpose's real `cranpose-services` traits
// (`AudioPlayer`, `Camera` with explicit frame release, `MicrophoneAccess` + revocable stream,
// `HttpClient`, `BlobStore`, `PreferencesStore`) wired over versioned `cranos-abi` IPC.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use cranos_runtime::service_ipc::{
    CameraFrame as WireCameraFrame, HttpMethod as WireHttpMethod, IpcCodecError, ServiceBroker,
    ServiceCapability, ServiceKind, ServiceProvider, TlsHttpReply,
};
use cranos_runtime::service_ipc_client::{
    IpcServiceClient, ServiceClientError, ServiceIpcTransport,
};
use cranos_shell::services_ipc::{IpcServicesConfig, install_ipc_services, uninstall_ipc_services};
use cranpose::{
    AudioClip, BlobStoreError, CameraState, FrameFormat, HttpControl, HttpError, HttpMethod,
    HttpRequest, MicrophonePermission, PlaybackParams, blob_store, camera, camera_state,
    default_audio, default_http_client, latest_camera_frame, microphone_permission, preferences,
};

#[derive(Default)]
struct TestKernelProvider {
    audio_opens: usize,
    audio_bytes: usize,
    audio_closes: usize,
    mic_opens: usize,
    mic_closes: usize,
    camera_frames_released: usize,
    camera_leases_released: usize,
    http_calls: usize,
}

impl ServiceProvider for TestKernelProvider {
    fn on_audio_open(
        &mut self,
        _proc_id: u64,
        _lease_id: u64,
        _sample_rate_hz: u32,
        _channels: u8,
    ) -> Result<(), i64> {
        self.audio_opens += 1;
        Ok(())
    }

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

    fn on_audio_close(&mut self, _proc_id: u64, _lease_id: u64) {
        self.audio_closes += 1;
    }

    fn on_mic_open(&mut self, _proc_id: u64, _lease_id: u64) -> Result<(), i64> {
        self.mic_opens += 1;
        Ok(())
    }

    fn on_mic_close(&mut self, _proc_id: u64, _lease_id: u64) {
        self.mic_closes += 1;
    }

    fn on_camera_frame_released(&mut self, _proc_id: u64, _lease_id: u64, _frame_id: u64) {
        self.camera_frames_released += 1;
    }

    fn on_camera_lease_released(&mut self, _proc_id: u64, _lease_id: u64) {
        self.camera_leases_released += 1;
    }

    fn on_tls_http(
        &mut self,
        _proc_id: u64,
        method: WireHttpMethod,
        host: &str,
        port: u16,
        path: &str,
        _headers: &[(String, String)],
        body: &[u8],
    ) -> Result<TlsHttpReply, i64> {
        self.http_calls += 1;
        let tag = match method {
            WireHttpMethod::Get => "GET",
            WireHttpMethod::Post => "POST",
            WireHttpMethod::Head => "HEAD",
            WireHttpMethod::Put => "PUT",
            WireHttpMethod::Delete => "DELETE",
        };
        let mut resp = format!("{tag}:{host}:{port}{path}:").into_bytes();
        resp.extend_from_slice(body);
        Ok(TlsHttpReply {
            status_code: 200,
            headers: vec![(String::from("X-CranOS-TLS"), String::from("1.3"))],
            body: resp,
        })
    }
}

struct SharedBrokerState {
    broker: ServiceBroker,
    provider: TestKernelProvider,
}

struct InProcessIpcTransport {
    proc_id: u64,
    state: Arc<Mutex<SharedBrokerState>>,
}

impl ServiceIpcTransport for InProcessIpcTransport {
    fn exchange(&mut self, req_frame: &[u8], rx_buf: &mut [u8]) -> Result<usize, i64> {
        let mut st = self.state.lock().unwrap();
        let SharedBrokerState { broker, provider } = &mut *st;
        broker
            .dispatch_frame_into_with(self.proc_id, req_frame, provider, rx_buf)
            .map_err(IpcCodecError::as_errno)
    }
}

fn block_on_ready<F: std::future::Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("IPC future unexpectedly returned Poll::Pending"),
    }
}

#[test]
fn cranpose_services_providers_wired_over_versioned_cranos_abi_ipc() {
    let proc_id = 42u64;
    let state = Arc::new(Mutex::new(SharedBrokerState {
        broker: ServiceBroker::new(),
        provider: TestKernelProvider::default(),
    }));

    {
        let mut st = state.lock().unwrap();
        st.broker
            .grant(
                proc_id,
                ServiceCapability::AudioPlayback {
                    max_streams: 1,
                    max_chunk_bytes: 1920,
                    sample_rate_hz: 48_000,
                    channels: 2,
                },
            )
            .unwrap();
        st.broker
            .grant(
                proc_id,
                ServiceCapability::CameraLease {
                    device_id: 1,
                    max_leases: 1,
                    max_frame_bytes: 4096,
                    max_inflight_frames: 1,
                },
            )
            .unwrap();
        st.broker
            .grant(
                proc_id,
                ServiceCapability::MicStream {
                    max_streams: 1,
                    max_chunk_bytes: 512,
                    buffer_capacity_bytes: 64,
                },
            )
            .unwrap();
        st.broker
            .grant(
                proc_id,
                ServiceCapability::TlsHttp {
                    allowed_hosts: vec![String::from("api.cranos.org")],
                    max_request_bytes: 1024,
                    max_response_bytes: 1024,
                    allow_write_methods: true,
                },
            )
            .unwrap();
        st.broker
            .grant(
                proc_id,
                ServiceCapability::ScopedStorageNamespace {
                    namespace: String::from("crangram.blobs"),
                    max_bytes: 256,
                    max_keys: 4,
                    allow_write: true,
                },
            )
            .unwrap();
        st.broker
            .grant(
                proc_id,
                ServiceCapability::Preferences {
                    namespace: String::from("crangram.prefs"),
                    max_bytes: 512,
                    max_keys: 8,
                    allow_write: true,
                },
            )
            .unwrap();
    }

    let ipc_client = Arc::new(Mutex::new(IpcServiceClient::new(InProcessIpcTransport {
        proc_id,
        state: Arc::clone(&state),
    })));
    let bundle = install_ipc_services(
        ipc_client,
        IpcServicesConfig {
            camera_device_id: 1,
            camera_device_label: String::from("UVC Cam 1"),
            preferences_namespace: String::from("crangram.prefs"),
        },
    );

    // 1. AudioPlayer over cranos-abi IPC -> streams PCM & releases cleanly on stop_all().
    let clip = AudioClip::from_samples(vec![0.5f32; 256], 2, 48_000).unwrap();
    let sound_id = default_audio().load_clip(clip).unwrap();
    default_audio().play(sound_id, PlaybackParams::default());
    assert!(bundle.audio.active_lease_id().is_some());
    {
        let st = state.lock().unwrap();
        assert_eq!(st.provider.audio_opens, 1);
        assert_eq!(st.provider.audio_bytes, 512);
        assert_eq!(st.broker.telemetry().active_audio_streams, 1);
    }
    default_audio().stop_all();
    assert!(bundle.audio.active_lease_id().is_none());
    {
        let st = state.lock().unwrap();
        assert_eq!(st.provider.audio_closes, 1);
        assert_eq!(st.broker.telemetry().active_audio_streams, 0);
    }

    // 2. Camera with explicit frame-lease release + Cranpose CameraFrame publication.
    {
        let mut st = state.lock().unwrap();
        for fill in [0x11u8, 0x22u8] {
            st.broker
                .enqueue_camera_frame(
                    1,
                    WireCameraFrame {
                        width: 2,
                        height: 2,
                        bytes: vec![fill; 16],
                    },
                )
                .unwrap();
        }
    }
    camera().expect("installed camera").start().unwrap();
    assert!(matches!(camera_state(), CameraState::Running { .. }));
    let leased = bundle.camera.acquire_leased_frame().unwrap();
    assert_eq!(leased.frame().bytes, vec![0x11u8; 16]);
    // max_inflight_frames == 1 blocks a second frame until explicit release!
    assert!(bundle.camera.acquire_leased_frame().is_err());
    leased.release().unwrap();
    // Next frame publishes cleanly to cranpose::latest_camera_frame() and releases explicitly.
    let seq = bundle
        .camera
        .poll_and_publish_frame(FrameFormat::Rgba8)
        .unwrap();
    assert_eq!(seq, 2);
    let published = latest_camera_frame().expect("published camera frame");
    assert_eq!(published.bytes, vec![0x22u8; 16]);
    camera().expect("installed camera").stop();
    {
        let st = state.lock().unwrap();
        assert_eq!(st.provider.camera_frames_released, 2);
        assert_eq!(st.provider.camera_leases_released, 1);
        assert_eq!(st.broker.telemetry().active_camera_leases, 0);
        assert_eq!(st.broker.telemetry().active_camera_frames, 0);
    }

    // 3. Bounded revocable microphone stream + live mid-stream revocation.
    let mic_stream = bundle.mic.open_stream().unwrap();
    assert!(bundle.mic.is_capture_active());
    assert!(mic_stream.is_active());
    assert_eq!(microphone_permission(), MicrophonePermission::Granted);
    {
        let mut st = state.lock().unwrap();
        assert_eq!(st.provider.mic_opens, 1);
        assert!(st.broker.has_active_mic_capture());
        assert_eq!(st.broker.push_mic_pcm_for_proc(proc_id, &[0x33u8; 32]), 1);
    }
    let mut mic_buf = [0u8; 64];
    assert_eq!(mic_stream.read_pcm(&mut mic_buf).unwrap(), 32);
    assert_eq!(&mic_buf[..32], &[0x33u8; 32]);
    // Revoke mic mid-stream from the kernel broker while client still holds the handle.
    {
        let mut st = state.lock().unwrap();
        let SharedBrokerState { broker, provider } = &mut *st;
        let rev = broker.revoke_domain_with(proc_id, ServiceKind::MicStream, provider);
        assert_eq!(rev.mic_streams_closed, 1);
        assert_eq!(provider.mic_closes, 1);
        assert!(!broker.has_active_mic_capture());
    }
    let mut leaked_guard = [0xAAu8; 16];
    assert_eq!(
        mic_stream.read_pcm(&mut leaked_guard),
        Err(ServiceClientError::Revoked)
    );
    assert_eq!(leaked_guard, [0xAAu8; 16]);
    assert!(mic_stream.is_revoked());
    assert!(!bundle.mic.is_capture_active());
    assert_eq!(microphone_permission(), MicrophonePermission::Denied);
    drop(mic_stream);

    // 4. Capability-scoped TLS HTTP via cranpose::default_http_client().
    let http = default_http_client();
    let req = HttpRequest::get("https://api.cranos.org/v1/hello")
        .method(HttpMethod::Post)
        .body(b"world".to_vec());
    let resp = block_on_ready(http.send(&req, HttpControl::new())).unwrap();
    assert_eq!(resp.status, 200);
    assert_eq!(
        resp.headers,
        vec![(String::from("x-cranos-tls"), String::from("1.3"))]
    );
    let body = block_on_ready(resp.read_all()).unwrap();
    assert_eq!(body, b"POST:api.cranos.org:443/v1/hello:world");
    // Plain HTTP rejected fail-closed without reaching broker.
    let calls_before = state.lock().unwrap().provider.http_calls;
    let plain = HttpRequest::get("http://api.cranos.org/v1/hello");
    assert!(matches!(
        block_on_ready(http.send(&plain, HttpControl::new())),
        Err(HttpError::RequestFailed { .. })
    ));
    // Ungranted HTTPS host rejected fail-closed.
    let evil = HttpRequest::get("https://evil.example/secret");
    assert!(matches!(
        block_on_ready(http.send(&evil, HttpControl::new())),
        Err(HttpError::RequestFailed { .. })
    ));
    // Cancelled HttpControl returns Cancelled without reaching broker.
    let cancelled = HttpControl::new();
    cancelled.cancel();
    assert!(matches!(
        block_on_ready(http.send(&req, cancelled)),
        Err(HttpError::Cancelled)
    ));
    assert_eq!(state.lock().unwrap().provider.http_calls, calls_before);

    // 5. Scoped binary BlobStore + PreferencesStore over cranos-abi IPC.
    let blobs = blob_store();
    blobs
        .write("crangram.blobs", "session.key", &[1, 2, 3, 4])
        .unwrap();
    blobs
        .write("crangram.blobs", "avatar.bin", &[9, 8])
        .unwrap();
    assert_eq!(
        blobs.list_keys("crangram.blobs").unwrap(),
        vec![String::from("avatar.bin"), String::from("session.key")]
    );
    assert_eq!(
        blobs.read("crangram.blobs", "session.key").unwrap(),
        Some(vec![1, 2, 3, 4])
    );
    assert!(matches!(
        blobs.read("crangram.blobs", "../escape"),
        Err(BlobStoreError::InvalidKey(_))
    ));
    assert!(matches!(
        blobs.write("ungranted.ns", "k", b"x"),
        Err(BlobStoreError::Io(_))
    ));
    blobs.remove("crangram.blobs", "avatar.bin").unwrap();
    assert_eq!(
        blobs.list_keys("crangram.blobs").unwrap(),
        vec![String::from("session.key")]
    );

    let prefs = preferences();
    prefs.set("theme", "dark").unwrap();
    assert_eq!(prefs.get("theme").as_deref(), Some("dark"));
    assert_eq!(prefs.keys(), vec![String::from("theme")]);
    prefs.clear().unwrap();
    assert!(prefs.keys().is_empty());

    // Teardown leaves zero leaked handles/grants.
    uninstall_ipc_services();
    drop(bundle);
    let mut st = state.lock().unwrap();
    let SharedBrokerState { broker, provider } = &mut *st;
    let _ = broker.revoke_process_with(proc_id, provider);
    let tel = broker.telemetry();
    assert_eq!(tel.active_grants, 0);
    assert_eq!(tel.active_audio_streams, 0);
    assert_eq!(tel.active_mic_streams, 0);
    assert_eq!(tel.active_camera_leases, 0);
    assert_eq!(tel.active_camera_frames, 0);
    assert_eq!(tel.active_storage_handles, 0);
}
