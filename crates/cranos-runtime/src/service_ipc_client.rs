//! Pure-safe `#![no_std]` client over the versioned `cranos-abi` Ring-3 service IPC wire protocol.
//!
//! Provides a reusable, buffer-recycling [`IpcServiceClient`] parameterized over any
//! [`ServiceIpcTransport`] (such as `INT 0x81 SYS_SERVICE_IPC` in Ring 3 or an in-process
//! [`crate::service_ipc::ServiceBroker`] in host tests) covering all `cranpose-services` domains:
//! audio playback, camera frame leases with explicit release, bounded revocable microphone
//! streams, capability-scoped TLS HTTP, private-namespace & opaque-handle storage, and
//! preferences.

#![forbid(unsafe_code)]

use alloc::{string::String, vec, vec::Vec};

use crate::service_ipc::{
    HttpMethod, IpcCodecError, SERVICE_IPC_MAX_FRAME, ServiceRequest, ServiceRequestRef,
    ServiceResponseRef, TlsHttpReply, decode_response_ref, encode_request_ref_vec_into,
    encode_request_vec_into,
};
use crate::worker::{EACCES, EAGAIN, EINVAL, ENOSPC};

/// Low-level framing transport connecting a Ring-3 client to the kernel service broker.
pub trait ServiceIpcTransport {
    /// Sends one encoded request frame and writes the kernel's reply frame into `rx_buf`,
    /// returning the reply byte length or a negative CranOS errno.
    fn exchange(&mut self, req_frame: &[u8], rx_buf: &mut [u8]) -> Result<usize, i64>;
}

/// Typed client-side error returned by [`IpcServiceClient`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceClientError {
    /// Capability missing, revoked mid-stream, or handle owned by another process (`EACCES`).
    Revoked,
    /// Invalid argument, path traversal, or malformed URL (`EINVAL`).
    Invalid,
    /// Payload or storage quota exceeded (`ENOSPC`).
    NoSpace,
    /// Backpressure or transient resource limit reached (`EAGAIN`, e.g. inflight camera frame cap).
    Again,
    /// Other kernel transport or device I/O errno.
    Io(i64),
    /// Wire framing / version mismatch error.
    Codec(IpcCodecError),
    /// Reply header `req_id`, `kind`, or `op` did not match the issued request.
    ProtocolMismatch,
}

impl ServiceClientError {
    /// Converts a negative CranOS kernel errno into a typed [`ServiceClientError`].
    pub const fn from_errno(errno: i64) -> Self {
        match errno {
            EACCES => Self::Revoked,
            EINVAL => Self::Invalid,
            ENOSPC => Self::NoSpace,
            EAGAIN => Self::Again,
            other => Self::Io(other),
        }
    }

    /// Returns `true` when the kernel denied or revoked the capability/stream.
    pub const fn is_revoked(self) -> bool {
        matches!(self, Self::Revoked)
    }
}

/// Validated `https://` URL components accepted by [`IpcServiceClient::tls_https_url_request`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedHttpsUrl<'a> {
    /// Target host (without port).
    pub host: &'a str,
    /// Target TCP port (`443` when omitted).
    pub port: u16,
    /// Request target path + optional query starting with `/`.
    pub path: &'a str,
}

/// Strictly parses an `https://` URL for capability-scoped TLS HTTP IPC, failing closed on
/// non-HTTPS schemes, embedded credentials, invalid ports, control bytes, or `..` traversal.
pub fn parse_https_url(url: &str) -> Result<ParsedHttpsUrl<'_>, ServiceClientError> {
    let rest = url
        .strip_prefix("https://")
        .ok_or(ServiceClientError::Invalid)?;
    if rest.is_empty() || rest.bytes().any(|b| !(0x21..=0x7E).contains(&b)) {
        return Err(ServiceClientError::Invalid);
    }
    let (authority, raw_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty()
        || authority.contains('@')
        || authority.contains('?')
        || authority.contains('#')
    {
        return Err(ServiceClientError::Invalid);
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, port_str)) => {
            if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
                return Err(ServiceClientError::Invalid);
            }
            let p = port_str
                .parse::<u16>()
                .map_err(|_| ServiceClientError::Invalid)?;
            if p == 0 {
                return Err(ServiceClientError::Invalid);
            }
            (h, p)
        }
        None => (authority, 443u16),
    };
    if host.is_empty() || host.contains(':') || host.contains('[') || host.contains(']') {
        return Err(ServiceClientError::Invalid);
    }
    let path = match raw_path.find('#') {
        Some(idx) => &raw_path[..idx],
        None => raw_path,
    };
    if !path.starts_with('/') || path.contains('\\') {
        return Err(ServiceClientError::Invalid);
    }
    let route = path.split('?').next().unwrap_or(path);
    if route.split('/').any(|seg| seg == "..") {
        return Err(ServiceClientError::Invalid);
    }
    Ok(ParsedHttpsUrl { host, port, path })
}

/// Camera frame acquired under a kernel lease that must be released via
/// [`IpcServiceClient::camera_release_frame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeasedCameraFrame {
    pub lease_id: u64,
    pub frame_id: u64,
    pub seq: u64,
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
}

/// Metadata for an opaque kernel-granted storage handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageStatInfo {
    pub size: u64,
    pub capacity: u64,
    pub writable: bool,
}

/// Reusable, buffer-recycling versioned `cranos-abi` Ring-3 service IPC client.
pub struct IpcServiceClient<T: ServiceIpcTransport> {
    transport: T,
    next_req_id: u64,
    tx_buf: Vec<u8>,
    rx_buf: Vec<u8>,
}

impl<T: ServiceIpcTransport> IpcServiceClient<T> {
    /// Creates a new client with pre-allocated reusable request/response scratch buffers.
    pub fn new(transport: T) -> Self {
        Self::with_capacity(transport, 4096, SERVICE_IPC_MAX_FRAME)
    }

    /// Creates a new client with explicit reusable scratch capacities.
    pub fn with_capacity(transport: T, tx_cap: usize, rx_cap: usize) -> Self {
        Self {
            transport,
            next_req_id: 1,
            tx_buf: Vec::with_capacity(tx_cap),
            rx_buf: vec![0u8; rx_cap.clamp(64, SERVICE_IPC_MAX_FRAME)],
        }
    }

    /// Returns a shared reference to the underlying transport.
    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// Returns a mutable reference to the underlying transport.
    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    /// Sends a pre-encoded raw frame over the transport (for protocol/version negative tests).
    pub fn exchange_raw(&mut self, raw_req: &[u8]) -> Result<&[u8], ServiceClientError> {
        let n = self
            .transport
            .exchange(raw_req, &mut self.rx_buf)
            .map_err(ServiceClientError::from_errno)?;
        self.rx_buf
            .get(..n)
            .ok_or(ServiceClientError::ProtocolMismatch)
    }

    fn alloc_req_id(&mut self) -> u64 {
        let id = self.next_req_id;
        self.next_req_id = self.next_req_id.wrapping_add(1).max(1);
        id
    }

    fn call_ref<R>(
        &mut self,
        req: &ServiceRequestRef<'_>,
        parse: impl FnOnce(ServiceResponseRef<'_>) -> Result<R, ServiceClientError>,
    ) -> Result<R, ServiceClientError> {
        let req_id = self.alloc_req_id();
        let expected_kind = req.kind();
        let expected_op = req.op();
        encode_request_ref_vec_into(req_id, req, &mut self.tx_buf)
            .map_err(ServiceClientError::Codec)?;
        let n = self
            .transport
            .exchange(&self.tx_buf, &mut self.rx_buf)
            .map_err(ServiceClientError::from_errno)?;
        let reply_slice = self
            .rx_buf
            .get(..n)
            .ok_or(ServiceClientError::ProtocolMismatch)?;
        let (reply_req_id, kind, op, outcome) =
            decode_response_ref(reply_slice).map_err(ServiceClientError::Codec)?;
        if reply_req_id != req_id || kind != expected_kind || op != expected_op {
            return Err(ServiceClientError::ProtocolMismatch);
        }
        let resp = outcome.map_err(ServiceClientError::from_errno)?;
        parse(resp)
    }

    fn call_owned<R>(
        &mut self,
        req: &ServiceRequest,
        parse: impl FnOnce(ServiceResponseRef<'_>) -> Result<R, ServiceClientError>,
    ) -> Result<R, ServiceClientError> {
        let req_id = self.alloc_req_id();
        let expected_kind = req.kind();
        let expected_op = req.op();
        encode_request_vec_into(req_id, req, &mut self.tx_buf)
            .map_err(ServiceClientError::Codec)?;
        let n = self
            .transport
            .exchange(&self.tx_buf, &mut self.rx_buf)
            .map_err(ServiceClientError::from_errno)?;
        let reply_slice = self
            .rx_buf
            .get(..n)
            .ok_or(ServiceClientError::ProtocolMismatch)?;
        let (reply_req_id, kind, op, outcome) =
            decode_response_ref(reply_slice).map_err(ServiceClientError::Codec)?;
        if reply_req_id != req_id || kind != expected_kind || op != expected_op {
            return Err(ServiceClientError::ProtocolMismatch);
        }
        let resp = outcome.map_err(ServiceClientError::from_errno)?;
        parse(resp)
    }

    /// Opens a capability-scoped audio playback stream, returning `(lease_id, max_chunk_bytes)`.
    pub fn audio_open(
        &mut self,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<(u64, u32), ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::AudioOpenStream {
                sample_rate_hz,
                channels,
            },
            |resp| match resp {
                ServiceResponseRef::StreamOpened {
                    lease_id,
                    max_chunk_bytes,
                } => Ok((lease_id, max_chunk_bytes)),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Writes bounded S16LE PCM audio frames to an active audio stream lease.
    pub fn audio_write(&mut self, lease_id: u64, pcm: &[u8]) -> Result<usize, ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::AudioWritePcm { lease_id, pcm },
            |resp| match resp {
                ServiceResponseRef::BytesTransferred(n) => Ok(n as usize),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Closes an active audio stream lease, releasing its kernel mixer source immediately.
    pub fn audio_close(&mut self, lease_id: u64) -> Result<(), ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::AudioCloseStream { lease_id },
            |resp| match resp {
                ServiceResponseRef::Ack => Ok(()),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Opens a bounded, revocable microphone capture stream, returning `(lease_id, max_chunk_bytes)`.
    pub fn mic_open(&mut self) -> Result<(u64, u32), ServiceClientError> {
        self.call_ref(&ServiceRequestRef::MicOpenStream, |resp| match resp {
            ServiceResponseRef::StreamOpened {
                lease_id,
                max_chunk_bytes,
            } => Ok((lease_id, max_chunk_bytes)),
            _ => Err(ServiceClientError::ProtocolMismatch),
        })
    }

    /// Reads captured S16LE microphone PCM directly into `dst` with zero steady-state allocations.
    /// Returns `Err(ServiceClientError::Revoked)` immediately once the mic capability is revoked.
    pub fn mic_read_into(
        &mut self,
        lease_id: u64,
        dst: &mut [u8],
    ) -> Result<usize, ServiceClientError> {
        let max_bytes = u32::try_from(dst.len()).map_err(|_| ServiceClientError::NoSpace)?;
        self.call_ref(
            &ServiceRequestRef::MicReadPcm {
                lease_id,
                max_bytes,
            },
            |resp| match resp {
                ServiceResponseRef::DataChunk(chunk) => {
                    if chunk.len() > dst.len() {
                        return Err(ServiceClientError::ProtocolMismatch);
                    }
                    dst[..chunk.len()].copy_from_slice(chunk);
                    Ok(chunk.len())
                }
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Closes an active microphone stream lease and clears its kernel capture buffer.
    pub fn mic_close(&mut self, lease_id: u64) -> Result<(), ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::MicCloseStream { lease_id },
            |resp| match resp {
                ServiceResponseRef::Ack => Ok(()),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Acquires a capability-scoped camera lease for `device_id`, returning `(lease_id, max_frame_bytes)`.
    pub fn camera_acquire_lease(
        &mut self,
        device_id: u32,
    ) -> Result<(u64, u32), ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::CameraAcquireLease { device_id },
            |resp| match resp {
                ServiceResponseRef::CameraLeaseAcquired {
                    lease_id,
                    max_frame_bytes,
                } => Ok((lease_id, max_frame_bytes)),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Acquires the next captured frame under `lease_id`; the caller MUST release it explicitly
    /// via [`Self::camera_release_frame`] once consumed.
    pub fn camera_acquire_frame(
        &mut self,
        lease_id: u64,
    ) -> Result<LeasedCameraFrame, ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::CameraAcquireFrame { lease_id },
            |resp| match resp {
                ServiceResponseRef::CameraFrameAcquired {
                    frame_id,
                    seq,
                    width,
                    height,
                    bytes,
                } => Ok(LeasedCameraFrame {
                    lease_id,
                    frame_id,
                    seq,
                    width,
                    height,
                    bytes: bytes.to_vec(),
                }),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Explicitly releases one previously acquired camera frame back to the kernel pool.
    pub fn camera_release_frame(
        &mut self,
        lease_id: u64,
        frame_id: u64,
    ) -> Result<(), ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::CameraReleaseFrame { lease_id, frame_id },
            |resp| match resp {
                ServiceResponseRef::Ack => Ok(()),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Releases a camera lease and reclaims any remaining inflight frames.
    pub fn camera_release_lease(&mut self, lease_id: u64) -> Result<(), ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::CameraReleaseLease { lease_id },
            |resp| match resp {
                ServiceResponseRef::Ack => Ok(()),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Executes a capability-scoped TLS HTTP request over IPC.
    pub fn tls_http_request(
        &mut self,
        method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        headers: &[(String, String)],
        body: &[u8],
    ) -> Result<TlsHttpReply, ServiceClientError> {
        let req = ServiceRequest::TlsHttpRequest {
            method,
            host: String::from(host),
            port,
            path: String::from(path),
            headers: headers.to_vec(),
            body: body.to_vec(),
        };
        self.call_owned(&req, |resp| match resp {
            ServiceResponseRef::TlsHttpResponse {
                status_code,
                headers,
                body,
            } => Ok(TlsHttpReply {
                status_code,
                headers: headers.to_vec(),
                body: body.to_vec(),
            }),
            _ => Err(ServiceClientError::ProtocolMismatch),
        })
    }

    /// Parses an `https://` URL fail-closed and issues the request over capability-scoped TLS HTTP IPC.
    pub fn tls_https_url_request(
        &mut self,
        method: HttpMethod,
        url: &str,
        headers: &[(String, String)],
        body: &[u8],
    ) -> Result<TlsHttpReply, ServiceClientError> {
        let parsed = parse_https_url(url)?;
        self.tls_http_request(method, parsed.host, parsed.port, parsed.path, headers, body)
    }

    /// Reads an opaque binary blob from a capability-scoped storage namespace.
    pub fn storage_ns_read(
        &mut self,
        namespace: &str,
        key: &str,
    ) -> Result<Option<Vec<u8>>, ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::StorageNsRead { namespace, key },
            |resp| match resp {
                ServiceResponseRef::StorageBlob(opt) => Ok(opt.map(<[u8]>::to_vec)),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Writes an opaque binary blob into a capability-scoped storage namespace.
    pub fn storage_ns_write(
        &mut self,
        namespace: &str,
        key: &str,
        data: &[u8],
    ) -> Result<(), ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::StorageNsWrite {
                namespace,
                key,
                data,
            },
            |resp| match resp {
                ServiceResponseRef::Ack => Ok(()),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Deletes a key from a capability-scoped storage namespace.
    pub fn storage_ns_delete(
        &mut self,
        namespace: &str,
        key: &str,
    ) -> Result<(), ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::StorageNsDelete { namespace, key },
            |resp| match resp {
                ServiceResponseRef::Ack => Ok(()),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Lists all keys currently stored in a capability-scoped storage namespace, in sorted order.
    pub fn storage_ns_list(&mut self, namespace: &str) -> Result<Vec<String>, ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::StorageNsList { namespace },
            |resp| match resp {
                ServiceResponseRef::PreferencesKeys(keys) => Ok(keys.to_vec()),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Queries size, capacity, and writability for a granted opaque storage handle.
    pub fn storage_stat(&mut self, handle_id: u64) -> Result<StorageStatInfo, ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::StorageStat { handle_id },
            |resp| match resp {
                ServiceResponseRef::StorageInfo {
                    size,
                    capacity,
                    writable,
                } => Ok(StorageStatInfo {
                    size,
                    capacity,
                    writable,
                }),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Reads bytes from an opaque storage handle directly into `dst` with zero steady-state allocations.
    pub fn storage_read_into(
        &mut self,
        handle_id: u64,
        offset: u32,
        dst: &mut [u8],
    ) -> Result<usize, ServiceClientError> {
        let len = u32::try_from(dst.len()).map_err(|_| ServiceClientError::NoSpace)?;
        self.call_ref(
            &ServiceRequestRef::StorageRead {
                handle_id,
                offset,
                len,
            },
            |resp| match resp {
                ServiceResponseRef::DataChunk(chunk) => {
                    if chunk.len() > dst.len() {
                        return Err(ServiceClientError::ProtocolMismatch);
                    }
                    dst[..chunk.len()].copy_from_slice(chunk);
                    Ok(chunk.len())
                }
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Writes bytes into a writable opaque storage handle at `offset`.
    pub fn storage_write(
        &mut self,
        handle_id: u64,
        offset: u32,
        data: &[u8],
    ) -> Result<usize, ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::StorageWrite {
                handle_id,
                offset,
                data,
            },
            |resp| match resp {
                ServiceResponseRef::BytesTransferred(n) => Ok(n as usize),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Truncates or zero-extends a writable opaque storage handle.
    pub fn storage_truncate(
        &mut self,
        handle_id: u64,
        new_len: u32,
    ) -> Result<(), ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::StorageTruncate { handle_id, new_len },
            |resp| match resp {
                ServiceResponseRef::Ack => Ok(()),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Reads a string preference from a capability-scoped preferences namespace.
    pub fn prefs_get(
        &mut self,
        namespace: &str,
        key: &str,
    ) -> Result<Option<String>, ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::PreferencesGet { namespace, key },
            |resp| match resp {
                ServiceResponseRef::PreferencesValue(v) => Ok(v.map(String::from)),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Writes a string preference into a capability-scoped preferences namespace.
    pub fn prefs_set(
        &mut self,
        namespace: &str,
        key: &str,
        value: &str,
    ) -> Result<(), ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::PreferencesSet {
                namespace,
                key,
                value,
            },
            |resp| match resp {
                ServiceResponseRef::Ack => Ok(()),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Removes a key from a capability-scoped preferences namespace.
    pub fn prefs_remove(&mut self, namespace: &str, key: &str) -> Result<(), ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::PreferencesRemove { namespace, key },
            |resp| match resp {
                ServiceResponseRef::Ack => Ok(()),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }

    /// Lists all keys inside a capability-scoped preferences namespace, in sorted order.
    pub fn prefs_keys(&mut self, namespace: &str) -> Result<Vec<String>, ServiceClientError> {
        self.call_ref(
            &ServiceRequestRef::PreferencesKeys { namespace },
            |resp| match resp {
                ServiceResponseRef::PreferencesKeys(keys) => Ok(keys.to_vec()),
                _ => Err(ServiceClientError::ProtocolMismatch),
            },
        )
    }
}
