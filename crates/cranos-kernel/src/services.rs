//! One service set per process. All entry points run after the return to
//! supervisor mappings. A request never contains an address or a run ID.
use crate::{hda, private_volume::PrivateFiles, sync::SpinMutex};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::kernel_audio_acpi_native_hotpath::{
    extract_http_body_in_place, parse_http_response_head,
};
use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    AudioOutputErrKind, encode_ipc_reply_status, map_audio_output_err_code,
    validate_ipc_request_len,
};
use cranos_runtime::lifecycle::allocate_id;
use cranos_runtime::service_ipc::{
    AuthorizedTlsHttp, BrokerTelemetry, CameraFrame, GrantId, HttpHeadersRef, HttpMethod,
    IpcCodecError, RevocationSummary, SERVICE_IPC_HEADER_LEN, SERVICE_IPC_MAX_FRAME, ServiceBroker,
    ServiceCapability, ServiceKind, ServiceProvider, TlsHttpReply,
};
use cranos_runtime::stbridge_vfs_iommu_hotpath::decode_chunked_into;
use cranos_runtime::tool_json_hotpath::{
    extract_json_bool, extract_json_str_cow, extract_json_u64,
};
use cranos_runtime::worker::{EACCES, EAGAIN, EINVAL, EIO};
use cranos_runtime::{audio, files, service};

const MAX_TLS_FIXTURES: usize = 16;
const MAX_TLS_FIXTURE_BODY: usize = 4096;
const MAX_INJECT_MIC_BYTES: usize = 16 * 1024;
const MAX_INJECT_CAM_BYTES: usize = 4096;
const IPC_TLS_TIMEOUT_MS: u64 = 8_000;

struct TlsHttpFixture {
    host: String,
    port: u16,
    path_prefix: String,
    status_code: u16,
    body: Vec<u8>,
}

struct KernelServiceProvider {
    audio_outputs: Vec<(u64, hda::Output)>,
    active_mic_leases: Vec<u64>,
    camera_leases_opened: u64,
    camera_frames_released: u64,
    camera_leases_released: u64,
    tls_fixtures: Vec<TlsHttpFixture>,
    tls_http_requests: u64,
    mic_scratch: [u8; 1024],
}

impl KernelServiceProvider {
    const fn new() -> Self {
        Self {
            audio_outputs: Vec::new(),
            active_mic_leases: Vec::new(),
            camera_leases_opened: 0,
            camera_frames_released: 0,
            camera_leases_released: 0,
            tls_fixtures: Vec::new(),
            tls_http_requests: 0,
            mic_scratch: [0u8; 1024],
        }
    }

    fn has_tls_fixture(&self, host: &str, port: u16, path: &str) -> bool {
        self.tls_fixtures.iter().any(|f| {
            f.port == port && f.host.eq_ignore_ascii_case(host) && path.starts_with(&f.path_prefix)
        })
    }
}

impl ServiceProvider for KernelServiceProvider {
    fn on_audio_open(
        &mut self,
        _proc_id: u64,
        lease_id: u64,
        _sample_rate_hz: u32,
        _channels: u8,
    ) -> Result<(), i64> {
        let output = hda::Output::new();
        self.audio_outputs.push((lease_id, output));
        Ok(())
    }

    fn on_audio_write(
        &mut self,
        _proc_id: u64,
        lease_id: u64,
        _sample_rate_hz: u32,
        _channels: u8,
        pcm: &[u8],
    ) -> Result<(), i64> {
        let Some((_, output)) = self.audio_outputs.iter().find(|(id, _)| *id == lease_id) else {
            return Err(EACCES);
        };
        let max_chunk = audio::mixer::CHUNK_FRAMES * audio::FRAME_BYTES;
        for chunk in pcm.chunks(max_chunk) {
            if let Err(err) = output.stream(chunk) {
                return Err(match err {
                    hda::OutputError::Busy => EAGAIN,
                    hda::OutputError::Invalid => EINVAL,
                    hda::OutputError::Unavailable | hda::OutputError::Timeout => EIO,
                });
            }
        }
        Ok(())
    }

    fn on_audio_close(&mut self, _proc_id: u64, lease_id: u64) {
        if let Some(pos) = self
            .audio_outputs
            .iter()
            .position(|(id, _)| *id == lease_id)
        {
            let (_, output) = self.audio_outputs.swap_remove(pos);
            let _ = output.release();
        }
    }

    fn on_mic_open(&mut self, _proc_id: u64, lease_id: u64) -> Result<(), i64> {
        crate::audio::register_mic_consumer();
        self.active_mic_leases.push(lease_id);
        Ok(())
    }

    fn on_mic_fill(
        &mut self,
        _proc_id: u64,
        _lease_id: u64,
        buf: &mut cranos_runtime::audio::mic::MicBuffer,
    ) -> Result<(), i64> {
        let n = crate::audio::read_native_mic_pcm(&mut self.mic_scratch);
        if n >= 2 {
            buf.push_pcm(&self.mic_scratch[..(n & !1)]);
        }
        Ok(())
    }

    fn on_mic_close(&mut self, _proc_id: u64, lease_id: u64) {
        if let Some(pos) = self.active_mic_leases.iter().position(|&id| id == lease_id) {
            self.active_mic_leases.swap_remove(pos);
            crate::audio::unregister_mic_consumer();
        }
    }

    fn on_camera_lease_acquired(
        &mut self,
        _proc_id: u64,
        _lease_id: u64,
        _device_id: u32,
    ) -> Result<(), i64> {
        self.camera_leases_opened = self.camera_leases_opened.saturating_add(1);
        Ok(())
    }

    fn on_camera_frame_released(&mut self, _proc_id: u64, _lease_id: u64, _frame_id: u64) {
        self.camera_frames_released = self.camera_frames_released.saturating_add(1);
    }

    fn on_camera_lease_released(&mut self, _proc_id: u64, _lease_id: u64) {
        self.camera_leases_released = self.camera_leases_released.saturating_add(1);
    }

    fn on_tls_http_into(
        &mut self,
        _proc_id: u64,
        _method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        _headers: HttpHeadersRef<'_>,
        _body: &[u8],
        reply_out: &mut TlsHttpReply,
    ) -> Result<(), i64> {
        if crate::net::is_airgap() {
            return Err(EACCES);
        }
        let Some(fixture) = self.tls_fixtures.iter().find(|f| {
            f.port == port && f.host.eq_ignore_ascii_case(host) && path.starts_with(&f.path_prefix)
        }) else {
            return Err(EIO);
        };
        self.tls_http_requests = self.tls_http_requests.saturating_add(1);
        reply_out.status_code = fixture.status_code;
        reply_out.headers.clear();
        reply_out.headers.push((
            String::from("Content-Type"),
            String::from("application/json"),
        ));
        reply_out
            .headers
            .push((String::from("X-CranOS-TLS-IPC"), String::from("1")));
        reply_out.body.clear();
        reply_out.body.extend_from_slice(&fixture.body);
        Ok(())
    }
}

struct KernelServiceBroker {
    broker: ServiceBroker,
    provider: KernelServiceProvider,
    reply_scratch: Vec<u8>,
}

impl KernelServiceBroker {
    const fn new() -> Self {
        Self {
            broker: ServiceBroker::new(),
            provider: KernelServiceProvider::new(),
            reply_scratch: Vec::new(),
        }
    }
}

static SERVICE_BROKER: SpinMutex<KernelServiceBroker> = SpinMutex::new(KernelServiceBroker::new());
static HAS_IPC_ACTIVITY: AtomicBool = AtomicBool::new(false);
static ACTIVE_WORKER_IPC_PROC: AtomicU64 = AtomicU64::new(0);

pub(crate) enum Ring3IpcStep {
    Reply(Vec<u8>),
    PendingTls(AuthorizedTlsHttp),
}

pub(crate) struct WorkerServiceGrantSpec {
    pub audio: bool,
    pub mic: bool,
    pub mic_capacity: usize,
    pub camera_device: Option<u32>,
    pub camera_inflight: usize,
    pub tls_host: Option<String>,
    pub tls_ro_host: Option<String>,
    pub storage_ns: Option<String>,
    pub storage_ro_ns: Option<String>,
    pub storage_handle_bytes: usize,
    pub prefs_ns: Option<String>,
}

pub(crate) fn allocate_ipc_proc_id() -> u64 {
    allocate_id()
}

pub(crate) fn set_active_worker_ipc_proc(proc_id: u64) {
    ACTIVE_WORKER_IPC_PROC.store(proc_id, Ordering::Release);
}

pub(crate) fn revoke_process_ipc(proc_id: u64) -> RevocationSummary {
    if ACTIVE_WORKER_IPC_PROC.load(Ordering::Acquire) == proc_id {
        let _ = ACTIVE_WORKER_IPC_PROC.compare_exchange(
            proc_id,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    if !HAS_IPC_ACTIVITY.load(Ordering::Acquire) {
        return RevocationSummary::default();
    }
    let mut guard = SERVICE_BROKER.lock();
    let KernelServiceBroker {
        broker, provider, ..
    } = &mut *guard;
    broker.revoke_process_with(proc_id, provider)
}

pub(crate) fn parse_worker_service_grants(
    body: &str,
) -> Result<Option<WorkerServiceGrantSpec>, String> {
    let Some(pos) = body.find("\"service_grants\"") else {
        return Ok(None);
    };
    let tail = &body[pos..];
    let Some(obj_start) = tail.find('{') else {
        return Err(String::from("service_grants must be a JSON object"));
    };
    let sub = &tail[obj_start..];
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let mut obj_end = None;
    for (idx, b) in sub.bytes().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    obj_end = Some(idx + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(end) = obj_end else {
        return Err(String::from("unterminated service_grants JSON object"));
    };
    let obj = &sub[..end];
    let audio = extract_json_bool(obj, "audio").unwrap_or(false);
    let mic = extract_json_bool(obj, "mic").unwrap_or(false);
    let mic_capacity =
        extract_json_u64(obj, "mic_capacity").map_or(2048, |n| (n as usize).clamp(64, 32 * 1024));
    let camera_device = extract_json_u64(obj, "camera_device").map(|d| d as u32);
    let camera_inflight =
        extract_json_u64(obj, "camera_inflight").map_or(2, |n| (n as usize).clamp(1, 8));
    let tls_host = extract_json_str_cow(obj, "tls_host")
        .filter(|s| !s.is_empty())
        .map(|s| s.into_owned());
    let tls_ro_host = extract_json_str_cow(obj, "tls_ro_host")
        .filter(|s| !s.is_empty())
        .map(|s| s.into_owned());
    let storage_ns = extract_json_str_cow(obj, "storage_ns")
        .filter(|s| !s.is_empty())
        .map(|s| s.into_owned());
    let storage_ro_ns = extract_json_str_cow(obj, "storage_ro_ns")
        .filter(|s| !s.is_empty())
        .map(|s| s.into_owned());
    let storage_handle_bytes =
        extract_json_u64(obj, "storage_handle_bytes").map_or(0, |n| (n as usize).min(48 * 1024));
    let prefs_ns = extract_json_str_cow(obj, "prefs_ns")
        .filter(|s| !s.is_empty())
        .map(|s| s.into_owned());
    Ok(Some(WorkerServiceGrantSpec {
        audio,
        mic,
        mic_capacity,
        camera_device,
        camera_inflight,
        tls_host,
        tls_ro_host,
        storage_ns,
        storage_ro_ns,
        storage_handle_bytes,
        prefs_ns,
    }))
}

pub(crate) fn apply_worker_service_grants(
    proc_id: u64,
    spec: &WorkerServiceGrantSpec,
) -> Result<Option<u64>, String> {
    let mut guard = SERVICE_BROKER.lock();
    HAS_IPC_ACTIVITY.store(true, Ordering::Release);
    let broker = &mut guard.broker;
    let map_err = |label: &str, err: i64| -> String {
        let mut msg = String::with_capacity(label.len() + 32);
        msg.push_str(label);
        msg.push_str(" grant failed: errno=");
        push_i64_dec(&mut msg, err);
        msg
    };

    if spec.audio {
        broker
            .grant(
                proc_id,
                ServiceCapability::AudioPlayback {
                    max_streams: 2,
                    max_chunk_bytes: 1920,
                    sample_rate_hz: 48_000,
                    channels: 2,
                },
            )
            .map_err(|e| map_err("audio", e))?;
    }
    if spec.mic {
        broker
            .grant(
                proc_id,
                ServiceCapability::MicStream {
                    max_streams: 1,
                    max_chunk_bytes: 1024,
                    buffer_capacity_bytes: spec.mic_capacity,
                },
            )
            .map_err(|e| map_err("mic", e))?;
    }
    if let Some(device_id) = spec.camera_device {
        broker
            .grant(
                proc_id,
                ServiceCapability::CameraLease {
                    device_id,
                    max_leases: 1,
                    max_frame_bytes: 4096,
                    max_inflight_frames: spec.camera_inflight,
                },
            )
            .map_err(|e| map_err("camera", e))?;
    }
    if let Some(host) = spec.tls_host.as_ref() {
        broker
            .grant(
                proc_id,
                ServiceCapability::TlsHttp {
                    allowed_hosts: vec![host.clone()],
                    max_request_bytes: 512,
                    max_response_bytes: 4096,
                    allow_write_methods: true,
                },
            )
            .map_err(|e| map_err("tls_http", e))?;
    }
    if let Some(host) = spec.tls_ro_host.as_ref() {
        broker
            .grant(
                proc_id,
                ServiceCapability::TlsHttp {
                    allowed_hosts: vec![host.clone()],
                    max_request_bytes: 512,
                    max_response_bytes: 4096,
                    allow_write_methods: false,
                },
            )
            .map_err(|e| map_err("tls_http_ro", e))?;
    }
    if let Some(ns) = spec.storage_ns.as_ref() {
        broker
            .grant(
                proc_id,
                ServiceCapability::ScopedStorageNamespace {
                    namespace: ns.clone(),
                    max_bytes: 256,
                    max_keys: 4,
                    allow_write: true,
                },
            )
            .map_err(|e| map_err("storage_ns", e))?;
    }
    if let Some(ns) = spec.storage_ro_ns.as_ref() {
        broker
            .grant(
                proc_id,
                ServiceCapability::ScopedStorageNamespace {
                    namespace: ns.clone(),
                    max_bytes: 256,
                    max_keys: 4,
                    allow_write: false,
                },
            )
            .map_err(|e| map_err("storage_ro_ns", e))?;
    }
    let mut storage_handle_id = None;
    if spec.storage_handle_bytes > 0 {
        let gid = broker
            .grant(
                proc_id,
                ServiceCapability::ScopedStorage {
                    capacity_bytes: spec.storage_handle_bytes,
                    allow_write: true,
                    initial_data: b"seed".to_vec(),
                },
            )
            .map_err(|e| map_err("storage_handle", e))?;
        storage_handle_id = Some(gid.0);
    }
    if let Some(ns) = spec.prefs_ns.as_ref() {
        broker
            .grant(
                proc_id,
                ServiceCapability::Preferences {
                    namespace: ns.clone(),
                    max_bytes: 1024,
                    max_keys: 8,
                    allow_write: true,
                },
            )
            .map_err(|e| map_err("prefs", e))?;
    }
    Ok(storage_handle_id)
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
        return match broker.prepare_external_tls_http(proc_id, req_frame) {
            Ok(Some(auth)) => {
                if crate::net::is_airgap() {
                    let frame = broker.finish_external_tls_http(
                        auth.req_id,
                        auth.max_response_bytes,
                        Err(EACCES),
                    )?;
                    Ok(Ring3IpcStep::Reply(frame))
                } else {
                    Ok(Ring3IpcStep::PendingTls(auth))
                }
            }
            Ok(None) => unreachable!("already matched TlsHttpRequest"),
            Err(Ok(reply)) => Ok(Ring3IpcStep::Reply(reply)),
            Err(Err(codec_err)) => Err(codec_err),
        };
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

fn push_u64_dec(out: &mut String, mut val: u64) {
    let mut digits = [0u8; 20];
    let mut idx = digits.len();
    loop {
        idx -= 1;
        digits[idx] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&digits[idx..]) {
        out.push_str(s);
    }
}

fn push_i64_dec(out: &mut String, val: i64) {
    if val < 0 {
        out.push('-');
        push_u64_dec(out, val.unsigned_abs());
    } else {
        push_u64_dec(out, val as u64);
    }
}

fn push_bool_json(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

fn push_kv_u64(out: &mut String, key: &str, val: u64) {
    out.push_str(",\"");
    out.push_str(key);
    out.push_str("\":");
    push_u64_dec(out, val);
}

fn push_kv_bool(out: &mut String, key: &str, val: bool) {
    out.push_str(",\"");
    out.push_str(key);
    out.push_str("\":");
    push_bool_json(out, val);
}

/// Returns live `cranos-abi` service IPC telemetry and hardware resource counters as JSON.
pub fn status_json() -> String {
    let (
        tel,
        mic_capture_active,
        storage_ns,
        mixer_ipc_sources,
        cam_opened,
        cam_released,
        cam_frames_rel,
        tls_reqs,
    ) = {
        let guard = SERVICE_BROKER.lock();
        let tel: BrokerTelemetry = guard.broker.telemetry();
        (
            tel,
            guard.broker.has_active_mic_capture(),
            guard.broker.storage_namespace_count(),
            guard.provider.audio_outputs.len(),
            guard.provider.camera_leases_opened,
            guard.provider.camera_leases_released,
            guard.provider.camera_frames_released,
            guard.provider.tls_http_requests,
        )
    };
    let active_worker_proc_id = ACTIVE_WORKER_IPC_PROC.load(Ordering::Acquire);
    let allocated_bytes = crate::process::allocated();
    let mut out = String::with_capacity(512);
    out.push_str("{\"ok\":true");
    push_kv_u64(&mut out, "active_worker_proc_id", active_worker_proc_id);
    push_kv_u64(&mut out, "active_grants", tel.active_grants as u64);
    push_kv_u64(
        &mut out,
        "active_audio_streams",
        tel.active_audio_streams as u64,
    );
    push_kv_u64(&mut out, "mixer_ipc_sources", mixer_ipc_sources as u64);
    push_kv_u64(
        &mut out,
        "active_mic_streams",
        tel.active_mic_streams as u64,
    );
    push_kv_bool(&mut out, "mic_capture_active", mic_capture_active);
    push_kv_u64(
        &mut out,
        "active_camera_leases",
        tel.active_camera_leases as u64,
    );
    push_kv_u64(
        &mut out,
        "active_camera_frames",
        tel.active_camera_frames as u64,
    );
    push_kv_u64(
        &mut out,
        "active_storage_handles",
        tel.active_storage_handles as u64,
    );
    push_kv_u64(&mut out, "storage_namespaces", storage_ns as u64);
    push_kv_u64(
        &mut out,
        "preferences_namespaces",
        tel.preferences_namespaces as u64,
    );
    push_kv_u64(&mut out, "requests_handled", tel.requests_handled);
    push_kv_u64(&mut out, "unauthorized_attempts", tel.unauthorized_attempts);
    push_kv_u64(&mut out, "grants_issued", tel.grants_issued);
    push_kv_u64(&mut out, "grants_revoked", tel.grants_revoked);
    push_kv_u64(&mut out, "audio_bytes_written", tel.audio_bytes_written);
    push_kv_u64(&mut out, "mic_bytes_read", tel.mic_bytes_read);
    push_kv_u64(&mut out, "camera_frames_leased", tel.camera_frames_leased);
    push_kv_u64(
        &mut out,
        "camera_frames_released",
        tel.camera_frames_released,
    );
    push_kv_u64(&mut out, "provider_camera_leases_opened", cam_opened);
    push_kv_u64(&mut out, "provider_camera_leases_released", cam_released);
    push_kv_u64(&mut out, "provider_camera_frames_released", cam_frames_rel);
    push_kv_u64(&mut out, "tls_http_requests", tls_reqs);
    push_kv_u64(&mut out, "allocated_bytes", allocated_bytes as u64);
    out.push('}');
    out
}

/// Immediately revokes a grant, service domain, or entire process on the live IPC broker.
pub fn revoke_json(body: &str) -> Result<String, String> {
    let proc_id = extract_json_u64(body, "proc_id")
        .filter(|&id| id > 0)
        .unwrap_or_else(|| ACTIVE_WORKER_IPC_PROC.load(Ordering::Acquire));
    if proc_id == 0 {
        return Err(String::from("no active IPC process id"));
    }
    let grant_id = extract_json_u64(body, "grant_id").filter(|&id| id > 0);
    let domain = extract_json_str_cow(body, "domain");

    let mut guard = SERVICE_BROKER.lock();
    let KernelServiceBroker {
        broker, provider, ..
    } = &mut *guard;
    let summary = if let Some(gid) = grant_id {
        broker.revoke_grant_with(proc_id, GrantId(gid), provider)
    } else {
        match domain.as_deref() {
            Some("audio_playback") => {
                broker.revoke_domain_with(proc_id, ServiceKind::AudioPlayback, provider)
            }
            Some("mic_stream") => {
                broker.revoke_domain_with(proc_id, ServiceKind::MicStream, provider)
            }
            Some("camera_lease") => {
                broker.revoke_domain_with(proc_id, ServiceKind::CameraLease, provider)
            }
            Some("tls_http") => broker.revoke_domain_with(proc_id, ServiceKind::TlsHttp, provider),
            Some("scoped_storage") => {
                broker.revoke_domain_with(proc_id, ServiceKind::ScopedStorage, provider)
            }
            Some("preferences") => {
                broker.revoke_domain_with(proc_id, ServiceKind::Preferences, provider)
            }
            Some("all") | None => broker.revoke_process_with(proc_id, provider),
            Some(_) => return Err(String::from("unknown service domain")),
        }
    };
    let mic_active = broker.has_active_mic_capture();
    let active_mic = broker.telemetry().active_mic_streams;
    drop(guard);

    let mut out = String::with_capacity(256);
    out.push_str("{\"ok\":true");
    push_kv_u64(&mut out, "proc_id", proc_id);
    push_kv_u64(&mut out, "grants_revoked", summary.grants_revoked as u64);
    push_kv_u64(
        &mut out,
        "audio_streams_closed",
        summary.audio_streams_closed as u64,
    );
    push_kv_u64(
        &mut out,
        "mic_streams_closed",
        summary.mic_streams_closed as u64,
    );
    push_kv_u64(
        &mut out,
        "camera_leases_closed",
        summary.camera_leases_closed as u64,
    );
    push_kv_u64(
        &mut out,
        "camera_frames_reclaimed",
        summary.camera_frames_reclaimed as u64,
    );
    push_kv_u64(
        &mut out,
        "storage_handles_closed",
        summary.storage_handles_closed as u64,
    );
    push_kv_u64(&mut out, "active_mic_streams", active_mic as u64);
    push_kv_bool(&mut out, "mic_capture_active", mic_active);
    out.push('}');
    Ok(out)
}

/// Pushes bounded S16LE microphone PCM into active IPC microphone streams for `proc_id`.
pub fn push_mic_pcm_json(body: &str) -> Result<String, String> {
    let proc_id = extract_json_u64(body, "proc_id")
        .filter(|&id| id > 0)
        .unwrap_or_else(|| ACTIVE_WORKER_IPC_PROC.load(Ordering::Acquire));
    let len = extract_json_u64(body, "bytes")
        .map_or(64, |n| (n as usize).clamp(2, MAX_INJECT_MIC_BYTES))
        & !1;
    let pattern = extract_json_u64(body, "pattern").map_or(0x5Au8, |v| (v & 0xFF) as u8);
    let pcm = vec![pattern; len];

    let mut guard = SERVICE_BROKER.lock();
    HAS_IPC_ACTIVITY.store(true, Ordering::Release);
    let fed = if proc_id != 0 {
        guard.broker.push_mic_pcm_for_proc(proc_id, &pcm)
    } else {
        0
    };
    let mic_active = guard.broker.has_active_mic_capture();
    drop(guard);

    let mut out = String::with_capacity(128);
    out.push_str("{\"ok\":true");
    push_kv_u64(&mut out, "proc_id", proc_id);
    push_kv_u64(&mut out, "streams_fed", fed as u64);
    push_kv_u64(&mut out, "bytes", len as u64);
    push_kv_bool(&mut out, "mic_capture_active", mic_active);
    out.push('}');
    Ok(out)
}

/// Enqueues a camera frame into the IPC broker device queue for leased Ring-3 consumers.
pub fn enqueue_camera_frame_json(body: &str) -> Result<String, String> {
    let device_id = extract_json_u64(body, "device_id").unwrap_or(1) as u32;
    let width = extract_json_u64(body, "width").map_or(4, |v| (v as u32).clamp(1, 1024));
    let height = extract_json_u64(body, "height").map_or(2, |v| (v as u32).clamp(1, 1024));
    let len =
        extract_json_u64(body, "bytes").map_or(32, |v| (v as usize).clamp(4, MAX_INJECT_CAM_BYTES));
    let pattern = extract_json_u64(body, "pattern").map_or(0xA1u8, |v| (v & 0xFF) as u8);
    let require_uvc = extract_json_bool(body, "require_uvc").unwrap_or(false);

    let uvc_cameras = crate::xhci::generic_uvc_cameras().len();
    if require_uvc && uvc_cameras == 0 {
        return Err(String::from("no mediated UVC camera device attached"));
    }

    let mut guard = SERVICE_BROKER.lock();
    HAS_IPC_ACTIVITY.store(true, Ordering::Release);
    guard
        .broker
        .enqueue_camera_frame(
            device_id,
            CameraFrame {
                width,
                height,
                bytes: vec![pattern; len],
            },
        )
        .map_err(|_| String::from("camera frame enqueue rejected"))?;
    drop(guard);

    let mut out = String::with_capacity(128);
    out.push_str("{\"ok\":true");
    push_kv_u64(&mut out, "device_id", u64::from(device_id));
    push_kv_u64(&mut out, "bytes", len as u64);
    push_kv_u64(&mut out, "uvc_cameras", uvc_cameras as u64);
    out.push('}');
    Ok(out)
}

/// Registers or clears a bounded TLS-HTTP IPC test responder fixture for offline verification.
pub fn tls_fixture_json(body: &str) -> Result<String, String> {
    if extract_json_bool(body, "clear").unwrap_or(false) {
        let mut guard = SERVICE_BROKER.lock();
        guard.provider.tls_fixtures.clear();
        return Ok(String::from("{\"ok\":true,\"fixtures\":0}"));
    }
    let host = extract_json_str_cow(body, "host")
        .filter(|s| !s.is_empty() && s.len() <= 253)
        .ok_or_else(|| String::from("missing fixture host"))?;
    let port = extract_json_u64(body, "port").map_or(443u16, |p| p.clamp(1, 65535) as u16);
    let path_prefix_cow = extract_json_str_cow(body, "path_prefix");
    let path_prefix = path_prefix_cow
        .as_deref()
        .filter(|s| s.starts_with('/'))
        .unwrap_or("/");
    let status_code =
        extract_json_u64(body, "status_code").map_or(200u16, |s| s.clamp(100, 599) as u16);
    let resp_body_cow = extract_json_str_cow(body, "body");
    let resp_body = resp_body_cow.as_deref().unwrap_or("{\"tls_ipc\":\"ok\"}");
    if resp_body.len() > MAX_TLS_FIXTURE_BODY {
        return Err(String::from("fixture body too large"));
    }

    let mut guard = SERVICE_BROKER.lock();
    let fixtures = &mut guard.provider.tls_fixtures;
    if let Some(existing) = fixtures.iter_mut().find(|f| {
        f.port == port && f.host.eq_ignore_ascii_case(&host) && f.path_prefix == path_prefix
    }) {
        existing.status_code = status_code;
        existing.body.clear();
        existing.body.extend_from_slice(resp_body.as_bytes());
    } else {
        if fixtures.len() >= MAX_TLS_FIXTURES {
            return Err(String::from("too many TLS fixtures"));
        }
        fixtures.push(TlsHttpFixture {
            host: host.into_owned(),
            port,
            path_prefix: String::from(path_prefix),
            status_code,
            body: resp_body.as_bytes().to_vec(),
        });
    }
    let count = fixtures.len();
    drop(guard);

    let mut out = String::with_capacity(64);
    out.push_str("{\"ok\":true");
    push_kv_u64(&mut out, "fixtures", count as u64);
    out.push('}');
    Ok(out)
}

fn reply(result: Result<(), hda::OutputError>) -> service::Result<u64> {
    use hda::OutputError;
    match result {
        Ok(()) => Ok(service::OK),
        Err(OutputError::Invalid) => Err(map_audio_output_err_code(AudioOutputErrKind::Invalid)),
        Err(OutputError::Unavailable) => {
            Err(map_audio_output_err_code(AudioOutputErrKind::Unavailable))
        }
        Err(OutputError::Busy) => Err(map_audio_output_err_code(AudioOutputErrKind::Busy)),
        Err(OutputError::Timeout) => Err(map_audio_output_err_code(AudioOutputErrKind::Timeout)),
    }
}

pub struct Services {
    pub(crate) files: service::Result<PrivateFiles>,
    pub(crate) selected: Option<files::Selection>,
    audio: Option<hda::Output>,
    ipc_proc_id: u64,
}

impl Drop for Services {
    fn drop(&mut self) {
        let _ = revoke_process_ipc(self.ipc_proc_id);
    }
}

impl Services {
    pub fn open(
        file: &str,
        bytes: &[u8],
        data_policy: &[u8],
        audio_policy: &[u8],
        backup: &[u8],
    ) -> Self {
        let audio = core::str::from_utf8(audio_policy)
            .is_ok_and(|text| audio::permitted(text, file, bytes))
            .then(hda::Output::new);
        Self {
            files: PrivateFiles::open(file, bytes, data_policy, backup),
            selected: None,
            audio,
            ipc_proc_id: allocate_ipc_proc_id(),
        }
    }

    /// Dispatches one versioned `cranos-abi` service IPC frame inside `buf[..len]` and writes
    /// the serialized reply back into `buf`, returning `service::OK | reply_len` on success.
    pub fn ipc_request(&mut self, len: usize, buf: &mut [u8]) -> u64 {
        if !validate_ipc_request_len(
            len,
            buf.len(),
            SERVICE_IPC_HEADER_LEN,
            SERVICE_IPC_MAX_FRAME,
        ) {
            return service::INVALID;
        }
        let mut guard = SERVICE_BROKER.lock();
        HAS_IPC_ACTIVITY.store(true, Ordering::Release);
        let KernelServiceBroker {
            broker,
            provider,
            reply_scratch,
        } = &mut *guard;
        if broker
            .dispatch_frame_vec_into_with(self.ipc_proc_id, &buf[..len], provider, reply_scratch)
            .is_err()
        {
            return service::INVALID;
        }
        let status = match encode_ipc_reply_status(
            reply_scratch.len(),
            buf.len(),
            service::OK,
            service::FULL,
            service::LENGTH,
        ) {
            Ok(status) => status,
            Err(full) => return full,
        };
        buf[..reply_scratch.len()].copy_from_slice(reply_scratch);
        status
    }

    pub fn file_request(
        &self,
        op: u64,
        len: usize,
        buf: &[u8],
    ) -> service::Result<crate::private_volume::Request> {
        if op == files::READ_SELECTED {
            if len != 0 {
                return Err(service::INVALID);
            }
            let read = self.selected.as_ref().ok_or(service::DENIED)?.request()?;
            return Ok(crate::private_volume::read_selected(read));
        }
        self.files
            .as_ref()
            .map(|files| files.request(op, len, buf))
            .map_err(|error| *error)
    }

    pub fn audio_request(&mut self, op: u64, len: usize, buf: &mut [u8]) -> u64 {
        let result = match op {
            audio::PLAY | audio::STREAM | audio::STOP => match &mut self.audio {
                None => Err(service::DENIED),
                Some(output) if op == audio::STREAM && len <= audio::mixer::CHUNK_FRAMES => {
                    audio::pcm(len, buf).and_then(|pcm| reply(output.stream(pcm)))
                }
                Some(output) if op == audio::PLAY => {
                    audio::pcm(len, buf).and_then(|pcm| reply(output.play(pcm)))
                }
                Some(output) if op == audio::STOP && len == 0 => reply(output.release()),
                _ => Err(service::INVALID),
            },
            _ => Err(service::INVALID),
        };
        result.unwrap_or_else(|error| error)
    }
}
