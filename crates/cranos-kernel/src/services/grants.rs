use alloc::string::String;
use alloc::vec;
use core::sync::atomic::Ordering;

use cranos_runtime::service_ipc::ServiceCapability;
use cranos_runtime::tool_json_hotpath::{
    extract_json_bool, extract_json_str_cow, extract_json_u64,
};

use super::broker::{HAS_IPC_ACTIVITY, SERVICE_BROKER, push_i64_dec};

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
