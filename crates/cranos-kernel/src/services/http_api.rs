use alloc::string::String;
use alloc::vec;
use core::sync::atomic::Ordering;

use cranos_runtime::service_ipc::{BrokerTelemetry, CameraFrame, GrantId, ServiceKind};
use cranos_runtime::tool_json_hotpath::{
    extract_json_bool, extract_json_str_cow, extract_json_u64,
};

use super::broker::{
    ACTIVE_WORKER_IPC_PROC, HAS_IPC_ACTIVITY, KernelServiceBroker, MAX_INJECT_CAM_BYTES,
    MAX_INJECT_MIC_BYTES, MAX_TLS_FIXTURE_BODY, MAX_TLS_FIXTURES, SERVICE_BROKER, TlsHttpFixture,
    push_kv_bool, push_kv_u64,
};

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
