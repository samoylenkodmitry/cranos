//! Versioned `cranos-abi` Ring-3 service IPC protocol and capability-scoped
//! broker for `cranpose-services` domains.
//!
//! Pure safe `#![no_std]` + `alloc` wire codec and capability state machine:
//! - Fixed little-endian 32-byte header with explicit magic, version, flags,
//!   zero-reserved enforcement, request correlation ID, and exact length match.
//! - Six capability-scoped service domains: `Preferences`, `AudioPlayback`,
//!   `MicStream`, `CameraLease`, `TlsHttp`, and `ScopedStorage`.
//! - Fail-closed security guarantees: codec rejections never mutate broker
//!   state; ungranted kinds or foreign handles fail closed with `EACCES`;
//!   explicit grant revocation and process termination atomically reclaim all
//!   leases, streams, frames, and handles with zero leaks.

#![forbid(unsafe_code)]

use alloc::{
    collections::{BTreeMap, VecDeque},
    string::String,
    vec,
    vec::Vec,
};

use crate::audio::mic::{MIC_CAPACITY_BYTES, MicBuffer};
use crate::worker::{EACCES, EAGAIN, EEXIST, EINVAL, EIO, ENOSPC};

/// Four-byte little-endian protocol magic (`"CRSV"`).
pub const CRANOS_ABI_IPC_MAGIC: u32 = 0x4352_5356;
/// Current binary wire protocol version.
pub const CRANOS_ABI_IPC_VERSION: u16 = 1;
/// GUI `INT 0x80` exchange operation tag routed through `Services::ipc_request`.
pub const EXCHANGE_CALL: u64 = 0x4352_5356_0001_0000;

/// Fixed 32-byte header length preceding every serialized payload.
pub const SERVICE_IPC_HEADER_LEN: usize = 32;
/// Maximum payload bytes per IPC frame (keeps full frame within 16-bit GUI exchange lengths).
pub const SERVICE_IPC_MAX_PAYLOAD: usize = 60 * 1024;
/// Maximum serialized frame size including header and payload.
pub const SERVICE_IPC_MAX_FRAME: usize = SERVICE_IPC_HEADER_LEN + SERVICE_IPC_MAX_PAYLOAD;

/// Request direction flag (`ServiceIpcHeader::flags`).
pub const SERVICE_IPC_FLAG_REQUEST: u16 = 0;
/// Response direction flag (`ServiceIpcHeader::flags`).
pub const SERVICE_IPC_FLAG_RESPONSE: u16 = 1;

/// Maximum preferences namespace length in bytes.
pub const MAX_PREFS_NAMESPACE_LEN: usize = 64;
/// Maximum preferences key length in bytes.
pub const MAX_PREFS_KEY_LEN: usize = 128;
/// Maximum preferences value length in bytes.
pub const MAX_PREFS_VALUE_LEN: usize = 4096;
/// Maximum byte capacity allowed for one preferences namespace.
pub const MAX_PREFS_NAMESPACE_BYTES: usize = 64 * 1024;
/// Maximum key count allowed per preferences namespace.
pub const MAX_PREFS_NAMESPACE_KEYS: usize = 256;
/// Maximum simultaneously stored preferences namespaces.
pub const MAX_PREFS_NAMESPACES: usize = 256;

/// Maximum bytes per `AudioPlayback` write chunk.
pub const MAX_AUDIO_CHUNK_BYTES: usize = 16 * 1024;
/// Maximum bytes per `MicStream` read chunk.
pub const MAX_MIC_CHUNK_BYTES: usize = 16 * 1024;
/// Maximum bytes per `CameraLease` frame payload.
pub const MAX_CAMERA_FRAME_BYTES: usize = 56 * 1024;
/// Maximum HTTP host string length in bytes.
pub const MAX_HTTP_HOST_LEN: usize = 253;
/// Maximum HTTP request target path length in bytes.
pub const MAX_HTTP_PATH_LEN: usize = 1024;
/// Maximum HTTP header pairs per request or response.
pub const MAX_HTTP_HEADERS: usize = 16;
/// Maximum HTTP header name length in bytes.
pub const MAX_HTTP_HEADER_NAME_LEN: usize = 128;
/// Maximum HTTP header value length in bytes.
pub const MAX_HTTP_HEADER_VALUE_LEN: usize = 1024;
/// Maximum HTTP request byte budget (path + headers + body).
pub const MAX_HTTP_REQUEST_BYTES: usize = 32 * 1024;
/// Maximum HTTP response payload budget.
pub const MAX_HTTP_RESPONSE_BYTES: usize = 48 * 1024;
/// Maximum byte capacity of one `ScopedStorage` handle.
pub const MAX_STORAGE_OBJECT_BYTES: usize = 56 * 1024;
/// Maximum total bytes allowed inside one `ScopedStorageNamespace` capability.
pub const MAX_STORAGE_NAMESPACE_BYTES: usize = 256 * 1024;
/// Maximum key count allowed per `ScopedStorageNamespace`.
pub const MAX_STORAGE_NAMESPACE_KEYS: usize = MAX_PREFS_NAMESPACE_KEYS;
/// Maximum simultaneously stored `ScopedStorageNamespace` namespaces.
pub const MAX_STORAGE_NAMESPACES: usize = MAX_PREFS_NAMESPACES;

/// Maximum capability grants held concurrently by one process.
pub const MAX_GRANTS_PER_PROCESS: usize = 64;
/// Global cap on concurrent active `AudioPlayback` stream leases.
pub const MAX_TOTAL_AUDIO_STREAMS: usize = 32;
/// Global cap on concurrent active `MicStream` leases.
pub const MAX_TOTAL_MIC_STREAMS: usize = 32;
/// Global cap on concurrent active `CameraLease` handles.
pub const MAX_TOTAL_CAMERA_LEASES: usize = 16;
/// Maximum queued frames buffered per simulated/registered camera device.
pub const MAX_QUEUED_CAMERA_FRAMES_PER_DEVICE: usize = 16;

// Domain operation codes (`op` field in `ServiceIpcHeader`).
const OP_PREFS_GET: u16 = 1;
const OP_PREFS_SET: u16 = 2;
const OP_PREFS_REMOVE: u16 = 3;
const OP_PREFS_KEYS: u16 = 4;

const OP_AUDIO_OPEN: u16 = 1;
const OP_AUDIO_WRITE: u16 = 2;
const OP_AUDIO_CLOSE: u16 = 3;

const OP_MIC_OPEN: u16 = 1;
const OP_MIC_READ: u16 = 2;
const OP_MIC_CLOSE: u16 = 3;

const OP_CAM_ACQUIRE_LEASE: u16 = 1;
const OP_CAM_ACQUIRE_FRAME: u16 = 2;
const OP_CAM_RELEASE_FRAME: u16 = 3;
const OP_CAM_RELEASE_LEASE: u16 = 4;

const OP_TLS_HTTP_REQUEST: u16 = 1;

const OP_STORAGE_STAT: u16 = 1;
const OP_STORAGE_READ: u16 = 2;
const OP_STORAGE_WRITE: u16 = 3;
const OP_STORAGE_TRUNCATE: u16 = 4;
const OP_STORAGE_NS_READ: u16 = 5;
const OP_STORAGE_NS_WRITE: u16 = 6;
const OP_STORAGE_NS_DELETE: u16 = 7;
const OP_STORAGE_NS_LIST: u16 = 8;

/// Capability domain selector for Ring-3 service IPC.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ServiceKind {
    Preferences = 1,
    AudioPlayback = 2,
    MicStream = 3,
    CameraLease = 4,
    TlsHttp = 5,
    ScopedStorage = 6,
}

impl ServiceKind {
    /// Decodes a wire `u16` discriminator into a [`ServiceKind`].
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::Preferences),
            2 => Some(Self::AudioPlayback),
            3 => Some(Self::MicStream),
            4 => Some(Self::CameraLease),
            5 => Some(Self::TlsHttp),
            6 => Some(Self::ScopedStorage),
            _ => None,
        }
    }

    /// Encodes the service domain discriminator for the wire header.
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Stable domain label for diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Preferences => "preferences",
            Self::AudioPlayback => "audio_playback",
            Self::MicStream => "mic_stream",
            Self::CameraLease => "camera_lease",
            Self::TlsHttp => "tls_http",
            Self::ScopedStorage => "scoped_storage",
        }
    }
}

/// Supported HTTP methods for capability-scoped [`ServiceKind::TlsHttp`] calls.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HttpMethod {
    Get = 1,
    Head = 2,
    Post = 3,
    Put = 4,
    Delete = 5,
}

impl HttpMethod {
    /// Decodes a wire `u8` HTTP method code.
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Get),
            2 => Some(Self::Head),
            3 => Some(Self::Post),
            4 => Some(Self::Put),
            5 => Some(Self::Delete),
            _ => None,
        }
    }

    /// Returns `true` when the method mutates remote state and needs write permission.
    pub const fn is_mutating(self) -> bool {
        matches!(self, Self::Post | Self::Put | Self::Delete)
    }
}

/// Fail-closed wire codec failure reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IpcCodecError {
    TruncatedHeader,
    BadMagic(u32),
    UnsupportedVersion(u16),
    UnknownServiceKind(u16),
    UnsupportedOp { kind: ServiceKind, op: u16 },
    InvalidFlags(u16),
    NonZeroReserved(u32),
    InvalidRequestId,
    InvalidStatus(i32),
    PayloadTooLarge(usize),
    TruncatedPayload,
    TrailingBytes,
    MalformedPayload,
    OutputBufferTooSmall { needed: usize, available: usize },
}

impl IpcCodecError {
    /// Maps a codec failure onto a stable CranOS worker errno without mutating broker state.
    pub const fn as_errno(self) -> i64 {
        match self {
            Self::PayloadTooLarge(_) | Self::OutputBufferTooSmall { .. } => ENOSPC,
            _ => EINVAL,
        }
    }
}

/// Fixed 32-byte little-endian header at the start of every service IPC frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceIpcHeader {
    pub magic: u32,
    pub version: u16,
    pub kind: ServiceKind,
    pub op: u16,
    pub flags: u16,
    pub reserved: u32,
    pub req_id: u64,
    pub status: i32,
    pub payload_len: u32,
}

impl ServiceIpcHeader {
    /// Encodes the header into its 32-byte little-endian wire representation.
    pub fn encode(self) -> [u8; SERVICE_IPC_HEADER_LEN] {
        let mut out = [0u8; SERVICE_IPC_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.kind.as_u16().to_le_bytes());
        out[8..10].copy_from_slice(&self.op.to_le_bytes());
        out[10..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.reserved.to_le_bytes());
        out[16..24].copy_from_slice(&self.req_id.to_le_bytes());
        out[24..28].copy_from_slice(&self.status.to_le_bytes());
        out[28..32].copy_from_slice(&self.payload_len.to_le_bytes());
        out
    }

    /// Validates and decodes the 32-byte wire header from `raw`.
    pub fn decode(raw: &[u8]) -> Result<Self, IpcCodecError> {
        let Some(hdr) = raw.get(..SERVICE_IPC_HEADER_LEN) else {
            return Err(IpcCodecError::TruncatedHeader);
        };
        let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        if magic != CRANOS_ABI_IPC_MAGIC {
            return Err(IpcCodecError::BadMagic(magic));
        }
        let version = u16::from_le_bytes([hdr[4], hdr[5]]);
        if version != CRANOS_ABI_IPC_VERSION {
            return Err(IpcCodecError::UnsupportedVersion(version));
        }
        let kind_raw = u16::from_le_bytes([hdr[6], hdr[7]]);
        let kind =
            ServiceKind::from_u16(kind_raw).ok_or(IpcCodecError::UnknownServiceKind(kind_raw))?;
        let op = u16::from_le_bytes([hdr[8], hdr[9]]);
        let flags = u16::from_le_bytes([hdr[10], hdr[11]]);
        if flags != SERVICE_IPC_FLAG_REQUEST && flags != SERVICE_IPC_FLAG_RESPONSE {
            return Err(IpcCodecError::InvalidFlags(flags));
        }
        let reserved = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
        if reserved != 0 {
            return Err(IpcCodecError::NonZeroReserved(reserved));
        }
        let req_id = u64::from_le_bytes([
            hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
        ]);
        if req_id == 0 {
            return Err(IpcCodecError::InvalidRequestId);
        }
        let status = i32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
        let payload_len = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]);
        if (payload_len as usize) > SERVICE_IPC_MAX_PAYLOAD {
            return Err(IpcCodecError::PayloadTooLarge(payload_len as usize));
        }
        Ok(Self {
            magic,
            version,
            kind,
            op,
            flags,
            reserved,
            req_id,
            status,
            payload_len,
        })
    }
}

/// Typed Ring-3 -> kernel service IPC request message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServiceRequest {
    PreferencesGet {
        namespace: String,
        key: String,
    },
    PreferencesSet {
        namespace: String,
        key: String,
        value: String,
    },
    PreferencesRemove {
        namespace: String,
        key: String,
    },
    PreferencesKeys {
        namespace: String,
    },
    AudioOpenStream {
        sample_rate_hz: u32,
        channels: u8,
    },
    AudioWritePcm {
        lease_id: u64,
        pcm: Vec<u8>,
    },
    AudioCloseStream {
        lease_id: u64,
    },
    MicOpenStream,
    MicReadPcm {
        lease_id: u64,
        max_bytes: u32,
    },
    MicCloseStream {
        lease_id: u64,
    },
    CameraAcquireLease {
        device_id: u32,
    },
    CameraAcquireFrame {
        lease_id: u64,
    },
    CameraReleaseFrame {
        lease_id: u64,
        frame_id: u64,
    },
    CameraReleaseLease {
        lease_id: u64,
    },
    TlsHttpRequest {
        method: HttpMethod,
        host: String,
        port: u16,
        path: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    },
    StorageStat {
        handle_id: u64,
    },
    StorageRead {
        handle_id: u64,
        offset: u32,
        len: u32,
    },
    StorageWrite {
        handle_id: u64,
        offset: u32,
        data: Vec<u8>,
    },
    StorageTruncate {
        handle_id: u64,
        new_len: u32,
    },
    StorageNsRead {
        namespace: String,
        key: String,
    },
    StorageNsWrite {
        namespace: String,
        key: String,
        data: Vec<u8>,
    },
    StorageNsDelete {
        namespace: String,
        key: String,
    },
    StorageNsList {
        namespace: String,
    },
}

/// Exact encoded wire byte length for `req`.
pub fn encoded_request_len(req: &ServiceRequest) -> Result<usize, IpcCodecError> {
    match req {
        ServiceRequest::TlsHttpRequest {
            host,
            path,
            headers,
            body,
            ..
        } => {
            if headers.len() > MAX_HTTP_HEADERS {
                return Err(IpcCodecError::PayloadTooLarge(headers.len()));
            }
            let mut n = 4usize
                .saturating_add(checked_len16_field(host.len())?)
                .saturating_add(checked_len16_field(path.len())?)
                .saturating_add(2);
            for (k, v) in headers {
                n = n
                    .saturating_add(checked_len16_field(k.len())?)
                    .saturating_add(checked_len16_field(v.len())?);
            }
            let payload_len = n.saturating_add(checked_len32_field(body.len())?);
            if payload_len > SERVICE_IPC_MAX_PAYLOAD {
                return Err(IpcCodecError::PayloadTooLarge(payload_len));
            }
            Ok(SERVICE_IPC_HEADER_LEN + payload_len)
        }
        _ => encoded_request_ref_len(&req.as_ref()),
    }
}

/// Exact encoded wire byte length for a borrowed [`ServiceRequestRef`].
pub fn encoded_request_ref_len(req: &ServiceRequestRef<'_>) -> Result<usize, IpcCodecError> {
    let payload_len = match req {
        ServiceRequestRef::PreferencesGet { namespace, key }
        | ServiceRequestRef::PreferencesRemove { namespace, key } => {
            checked_len16_field(namespace.len())?.saturating_add(checked_len16_field(key.len())?)
        }
        ServiceRequestRef::PreferencesSet {
            namespace,
            key,
            value,
        } => checked_len16_field(namespace.len())?
            .saturating_add(checked_len16_field(key.len())?)
            .saturating_add(checked_len32_field(value.len())?),
        ServiceRequestRef::PreferencesKeys { namespace } => checked_len16_field(namespace.len())?,
        ServiceRequestRef::AudioOpenStream { .. } => 8,
        ServiceRequestRef::AudioWritePcm { pcm, .. } => {
            8usize.saturating_add(checked_len32_field(pcm.len())?)
        }
        ServiceRequestRef::AudioCloseStream { .. }
        | ServiceRequestRef::MicCloseStream { .. }
        | ServiceRequestRef::CameraAcquireFrame { .. }
        | ServiceRequestRef::CameraReleaseLease { .. }
        | ServiceRequestRef::StorageStat { .. } => 8,
        ServiceRequestRef::MicOpenStream => 0,
        ServiceRequestRef::MicReadPcm { .. } | ServiceRequestRef::StorageTruncate { .. } => 12,
        ServiceRequestRef::CameraAcquireLease { .. } => 4,
        ServiceRequestRef::CameraReleaseFrame { .. } | ServiceRequestRef::StorageRead { .. } => 16,
        ServiceRequestRef::TlsHttpRequest {
            host,
            path,
            headers,
            body,
            ..
        } => {
            if usize::from(headers.count) > MAX_HTTP_HEADERS {
                return Err(IpcCodecError::PayloadTooLarge(usize::from(headers.count)));
            }
            4usize
                .saturating_add(checked_len16_field(host.len())?)
                .saturating_add(checked_len16_field(path.len())?)
                .saturating_add(2)
                .saturating_add(headers.wire.len())
                .saturating_add(checked_len32_field(body.len())?)
        }
        ServiceRequestRef::StorageWrite { data, .. } => {
            12usize.saturating_add(checked_len32_field(data.len())?)
        }
        ServiceRequestRef::StorageNsRead { namespace, key }
        | ServiceRequestRef::StorageNsDelete { namespace, key } => {
            checked_len16_field(namespace.len())?.saturating_add(checked_len16_field(key.len())?)
        }
        ServiceRequestRef::StorageNsWrite {
            namespace,
            key,
            data,
        } => checked_len16_field(namespace.len())?
            .saturating_add(checked_len16_field(key.len())?)
            .saturating_add(checked_len32_field(data.len())?),
        ServiceRequestRef::StorageNsList { namespace } => checked_len16_field(namespace.len())?,
    };
    if payload_len > SERVICE_IPC_MAX_PAYLOAD {
        return Err(IpcCodecError::PayloadTooLarge(payload_len));
    }
    Ok(SERVICE_IPC_HEADER_LEN + payload_len)
}

fn encoded_response_ref_len(resp: &ServiceResponseRef<'_>) -> Result<usize, IpcCodecError> {
    let payload_len = match resp {
        ServiceResponseRef::Ack => 0,
        ServiceResponseRef::PreferencesValue(None) => 1,
        ServiceResponseRef::PreferencesValue(Some(v)) => {
            1usize.saturating_add(checked_len32_field(v.len())?)
        }
        ServiceResponseRef::PreferencesKeys(keys) => {
            if (keys.count as usize) > MAX_PREFS_NAMESPACE_KEYS {
                return Err(IpcCodecError::PayloadTooLarge(keys.count as usize));
            }
            4usize.saturating_add(keys.wire.len())
        }
        ServiceResponseRef::StreamOpened { .. }
        | ServiceResponseRef::CameraLeaseAcquired { .. } => 12,
        ServiceResponseRef::BytesTransferred(_) => 4,
        ServiceResponseRef::DataChunk(b) => checked_len32_field(b.len())?,
        ServiceResponseRef::CameraFrameAcquired { bytes, .. } => {
            24usize.saturating_add(checked_len32_field(bytes.len())?)
        }
        ServiceResponseRef::TlsHttpResponse { headers, body, .. } => {
            if usize::from(headers.count) > MAX_HTTP_HEADERS {
                return Err(IpcCodecError::PayloadTooLarge(usize::from(headers.count)));
            }
            4usize
                .saturating_add(headers.wire.len())
                .saturating_add(checked_len32_field(body.len())?)
        }
        ServiceResponseRef::StorageInfo { .. } => 17,
        ServiceResponseRef::StorageBlob(None) => 1,
        ServiceResponseRef::StorageBlob(Some(b)) => {
            1usize.saturating_add(checked_len32_field(b.len())?)
        }
    };
    if payload_len > SERVICE_IPC_MAX_PAYLOAD {
        return Err(IpcCodecError::PayloadTooLarge(payload_len));
    }
    Ok(SERVICE_IPC_HEADER_LEN + payload_len)
}

fn encoded_response_len(resp: &ServiceResponse) -> Result<usize, IpcCodecError> {
    let payload_len = match resp {
        ServiceResponse::Ack => 0,
        ServiceResponse::PreferencesValue(None) => 1,
        ServiceResponse::PreferencesValue(Some(v)) => {
            1usize.saturating_add(checked_len32_field(v.len())?)
        }
        ServiceResponse::PreferencesKeys(keys) => {
            if keys.len() > MAX_PREFS_NAMESPACE_KEYS {
                return Err(IpcCodecError::PayloadTooLarge(keys.len()));
            }
            let mut n = 4usize;
            for k in keys {
                n = n.saturating_add(checked_len16_field(k.len())?);
            }
            n
        }
        ServiceResponse::StreamOpened { .. } | ServiceResponse::CameraLeaseAcquired { .. } => 12,
        ServiceResponse::BytesTransferred(_) => 4,
        ServiceResponse::DataChunk(b) => checked_len32_field(b.len())?,
        ServiceResponse::CameraFrameAcquired { bytes, .. } => {
            24usize.saturating_add(checked_len32_field(bytes.len())?)
        }
        ServiceResponse::TlsHttpResponse { headers, body, .. } => {
            if headers.len() > MAX_HTTP_HEADERS {
                return Err(IpcCodecError::PayloadTooLarge(headers.len()));
            }
            let mut n = 4usize;
            for (k, v) in headers {
                n = n
                    .saturating_add(checked_len16_field(k.len())?)
                    .saturating_add(checked_len16_field(v.len())?);
            }
            n.saturating_add(checked_len32_field(body.len())?)
        }
        ServiceResponse::StorageInfo { .. } => 17,
        ServiceResponse::StorageBlob(None) => 1,
        ServiceResponse::StorageBlob(Some(b)) => {
            1usize.saturating_add(checked_len32_field(b.len())?)
        }
    };
    if payload_len > SERVICE_IPC_MAX_PAYLOAD {
        return Err(IpcCodecError::PayloadTooLarge(payload_len));
    }
    Ok(SERVICE_IPC_HEADER_LEN + payload_len)
}

#[inline]
fn checked_len16_field(len: usize) -> Result<usize, IpcCodecError> {
    if len > usize::from(u16::MAX) {
        return Err(IpcCodecError::PayloadTooLarge(len));
    }
    Ok(2 + len)
}

#[inline]
fn checked_len32_field(len: usize) -> Result<usize, IpcCodecError> {
    if u32::try_from(len).is_err() {
        return Err(IpcCodecError::PayloadTooLarge(len));
    }
    Ok(4 + len)
}

/// Zero-copy borrowed HTTP `(name, value)` header pairs validated directly against an IPC frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HttpHeadersRef<'a> {
    count: u16,
    wire: &'a [u8],
}

impl<'a> HttpHeadersRef<'a> {
    /// Empty header list.
    pub const EMPTY: Self = Self {
        count: 0,
        wire: &[],
    };

    /// Number of header pairs.
    pub const fn len(&self) -> usize {
        self.count as usize
    }

    /// Returns `true` when zero headers are present.
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Iterates `(name, value)` pairs directly from the validated wire slice without allocating.
    pub fn iter(&self) -> impl Iterator<Item = (&'a str, &'a str)> + '_ {
        let mut r = ByteReader::new(self.wire);
        let mut rem = self.count;
        core::iter::from_fn(move || {
            if rem == 0 {
                return None;
            }
            rem -= 1;
            let name = r.read_len16_str_ref(MAX_HTTP_HEADER_NAME_LEN).ok()?;
            let val = r.read_len16_str_ref(MAX_HTTP_HEADER_VALUE_LEN).ok()?;
            Some((name, val))
        })
    }

    /// Materializes owned header `(name, value)` pairs into a `Vec`.
    pub fn to_vec(&self) -> Vec<(String, String)> {
        let mut out = Vec::with_capacity(self.len());
        self.copy_into(&mut out);
        out
    }

    /// Copies `(name, value)` pairs into `out`, reusing existing `String` heap capacities across
    /// repeated requests for zero steady-state heap allocations.
    pub fn copy_into(&self, out: &mut Vec<(String, String)>) {
        let mut idx = 0usize;
        for (k, v) in self.iter() {
            if let Some((slot_k, slot_v)) = out.get_mut(idx) {
                slot_k.clear();
                slot_k.push_str(k);
                slot_v.clear();
                slot_v.push_str(v);
            } else {
                out.push((String::from(k), String::from(v)));
            }
            idx += 1;
        }
        out.truncate(idx);
    }
}

/// Zero-copy borrowed preferences key list validated directly against an IPC frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefKeysRef<'a> {
    count: u32,
    wire: &'a [u8],
}

impl<'a> PrefKeysRef<'a> {
    /// Empty key list.
    pub const EMPTY: Self = Self {
        count: 0,
        wire: &[],
    };

    /// Number of key entries.
    pub const fn len(&self) -> usize {
        self.count as usize
    }

    /// Returns `true` when empty.
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Iterates keys directly from the validated wire slice without allocating.
    pub fn iter(&self) -> impl Iterator<Item = &'a str> + '_ {
        let mut r = ByteReader::new(self.wire);
        let mut rem = self.count;
        core::iter::from_fn(move || {
            if rem == 0 {
                return None;
            }
            rem -= 1;
            r.read_len16_str_ref(MAX_PREFS_KEY_LEN).ok()
        })
    }

    /// Materializes owned key strings into a `Vec`.
    pub fn to_vec(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.len());
        self.copy_into(&mut out);
        out
    }

    /// Copies keys into `out`, reusing existing `String` heap capacities across repeated calls for
    /// zero steady-state heap allocations.
    pub fn copy_into(&self, out: &mut Vec<String>) {
        let mut idx = 0usize;
        for k in self.iter() {
            if let Some(slot) = out.get_mut(idx) {
                slot.clear();
                slot.push_str(k);
            } else {
                out.push(String::from(k));
            }
            idx += 1;
        }
        out.truncate(idx);
    }
}

/// Zero-allocation borrowed Ring-3 -> kernel service IPC request view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceRequestRef<'a> {
    PreferencesGet {
        namespace: &'a str,
        key: &'a str,
    },
    PreferencesSet {
        namespace: &'a str,
        key: &'a str,
        value: &'a str,
    },
    PreferencesRemove {
        namespace: &'a str,
        key: &'a str,
    },
    PreferencesKeys {
        namespace: &'a str,
    },
    AudioOpenStream {
        sample_rate_hz: u32,
        channels: u8,
    },
    AudioWritePcm {
        lease_id: u64,
        pcm: &'a [u8],
    },
    AudioCloseStream {
        lease_id: u64,
    },
    MicOpenStream,
    MicReadPcm {
        lease_id: u64,
        max_bytes: u32,
    },
    MicCloseStream {
        lease_id: u64,
    },
    CameraAcquireLease {
        device_id: u32,
    },
    CameraAcquireFrame {
        lease_id: u64,
    },
    CameraReleaseFrame {
        lease_id: u64,
        frame_id: u64,
    },
    CameraReleaseLease {
        lease_id: u64,
    },
    TlsHttpRequest {
        method: HttpMethod,
        host: &'a str,
        port: u16,
        path: &'a str,
        headers: HttpHeadersRef<'a>,
        body: &'a [u8],
    },
    StorageStat {
        handle_id: u64,
    },
    StorageRead {
        handle_id: u64,
        offset: u32,
        len: u32,
    },
    StorageWrite {
        handle_id: u64,
        offset: u32,
        data: &'a [u8],
    },
    StorageTruncate {
        handle_id: u64,
        new_len: u32,
    },
    StorageNsRead {
        namespace: &'a str,
        key: &'a str,
    },
    StorageNsWrite {
        namespace: &'a str,
        key: &'a str,
        data: &'a [u8],
    },
    StorageNsDelete {
        namespace: &'a str,
        key: &'a str,
    },
    StorageNsList {
        namespace: &'a str,
    },
}

impl<'a> ServiceRequestRef<'a> {
    /// Returns the [`ServiceKind`] domain handling this request.
    pub const fn kind(&self) -> ServiceKind {
        match self {
            Self::PreferencesGet { .. }
            | Self::PreferencesSet { .. }
            | Self::PreferencesRemove { .. }
            | Self::PreferencesKeys { .. } => ServiceKind::Preferences,
            Self::AudioOpenStream { .. }
            | Self::AudioWritePcm { .. }
            | Self::AudioCloseStream { .. } => ServiceKind::AudioPlayback,
            Self::MicOpenStream | Self::MicReadPcm { .. } | Self::MicCloseStream { .. } => {
                ServiceKind::MicStream
            }
            Self::CameraAcquireLease { .. }
            | Self::CameraAcquireFrame { .. }
            | Self::CameraReleaseFrame { .. }
            | Self::CameraReleaseLease { .. } => ServiceKind::CameraLease,
            Self::TlsHttpRequest { .. } => ServiceKind::TlsHttp,
            Self::StorageStat { .. }
            | Self::StorageRead { .. }
            | Self::StorageWrite { .. }
            | Self::StorageTruncate { .. }
            | Self::StorageNsRead { .. }
            | Self::StorageNsWrite { .. }
            | Self::StorageNsDelete { .. }
            | Self::StorageNsList { .. } => ServiceKind::ScopedStorage,
        }
    }

    /// Returns the wire operation discriminant paired with [`Self::kind`].
    pub const fn op(&self) -> u16 {
        match self {
            Self::PreferencesGet { .. } => OP_PREFS_GET,
            Self::PreferencesSet { .. } => OP_PREFS_SET,
            Self::PreferencesRemove { .. } => OP_PREFS_REMOVE,
            Self::PreferencesKeys { .. } => OP_PREFS_KEYS,
            Self::AudioOpenStream { .. } => OP_AUDIO_OPEN,
            Self::AudioWritePcm { .. } => OP_AUDIO_WRITE,
            Self::AudioCloseStream { .. } => OP_AUDIO_CLOSE,
            Self::MicOpenStream => OP_MIC_OPEN,
            Self::MicReadPcm { .. } => OP_MIC_READ,
            Self::MicCloseStream { .. } => OP_MIC_CLOSE,
            Self::CameraAcquireLease { .. } => OP_CAM_ACQUIRE_LEASE,
            Self::CameraAcquireFrame { .. } => OP_CAM_ACQUIRE_FRAME,
            Self::CameraReleaseFrame { .. } => OP_CAM_RELEASE_FRAME,
            Self::CameraReleaseLease { .. } => OP_CAM_RELEASE_LEASE,
            Self::TlsHttpRequest { .. } => OP_TLS_HTTP_REQUEST,
            Self::StorageStat { .. } => OP_STORAGE_STAT,
            Self::StorageRead { .. } => OP_STORAGE_READ,
            Self::StorageWrite { .. } => OP_STORAGE_WRITE,
            Self::StorageTruncate { .. } => OP_STORAGE_TRUNCATE,
            Self::StorageNsRead { .. } => OP_STORAGE_NS_READ,
            Self::StorageNsWrite { .. } => OP_STORAGE_NS_WRITE,
            Self::StorageNsDelete { .. } => OP_STORAGE_NS_DELETE,
            Self::StorageNsList { .. } => OP_STORAGE_NS_LIST,
        }
    }

    /// Converts this borrowed view into an owned [`ServiceRequest`].
    pub fn to_owned(&self) -> ServiceRequest {
        self.materialize_owned()
    }

    fn materialize_owned(&self) -> ServiceRequest {
        match self {
            Self::PreferencesGet { namespace, key } => ServiceRequest::PreferencesGet {
                namespace: String::from(*namespace),
                key: String::from(*key),
            },
            Self::PreferencesSet {
                namespace,
                key,
                value,
            } => ServiceRequest::PreferencesSet {
                namespace: String::from(*namespace),
                key: String::from(*key),
                value: String::from(*value),
            },
            Self::PreferencesRemove { namespace, key } => ServiceRequest::PreferencesRemove {
                namespace: String::from(*namespace),
                key: String::from(*key),
            },
            Self::PreferencesKeys { namespace } => ServiceRequest::PreferencesKeys {
                namespace: String::from(*namespace),
            },
            Self::AudioOpenStream {
                sample_rate_hz,
                channels,
            } => ServiceRequest::AudioOpenStream {
                sample_rate_hz: *sample_rate_hz,
                channels: *channels,
            },
            Self::AudioWritePcm { lease_id, pcm } => ServiceRequest::AudioWritePcm {
                lease_id: *lease_id,
                pcm: pcm.to_vec(),
            },
            Self::AudioCloseStream { lease_id } => ServiceRequest::AudioCloseStream {
                lease_id: *lease_id,
            },
            Self::MicOpenStream => ServiceRequest::MicOpenStream,
            Self::MicReadPcm {
                lease_id,
                max_bytes,
            } => ServiceRequest::MicReadPcm {
                lease_id: *lease_id,
                max_bytes: *max_bytes,
            },
            Self::MicCloseStream { lease_id } => ServiceRequest::MicCloseStream {
                lease_id: *lease_id,
            },
            Self::CameraAcquireLease { device_id } => ServiceRequest::CameraAcquireLease {
                device_id: *device_id,
            },
            Self::CameraAcquireFrame { lease_id } => ServiceRequest::CameraAcquireFrame {
                lease_id: *lease_id,
            },
            Self::CameraReleaseFrame { lease_id, frame_id } => ServiceRequest::CameraReleaseFrame {
                lease_id: *lease_id,
                frame_id: *frame_id,
            },
            Self::CameraReleaseLease { lease_id } => ServiceRequest::CameraReleaseLease {
                lease_id: *lease_id,
            },
            Self::TlsHttpRequest {
                method,
                host,
                port,
                path,
                headers,
                body,
            } => ServiceRequest::TlsHttpRequest {
                method: *method,
                host: String::from(*host),
                port: *port,
                path: String::from(*path),
                headers: headers.to_vec(),
                body: body.to_vec(),
            },
            Self::StorageStat { handle_id } => ServiceRequest::StorageStat {
                handle_id: *handle_id,
            },
            Self::StorageRead {
                handle_id,
                offset,
                len,
            } => ServiceRequest::StorageRead {
                handle_id: *handle_id,
                offset: *offset,
                len: *len,
            },
            Self::StorageWrite {
                handle_id,
                offset,
                data,
            } => ServiceRequest::StorageWrite {
                handle_id: *handle_id,
                offset: *offset,
                data: data.to_vec(),
            },
            Self::StorageTruncate { handle_id, new_len } => ServiceRequest::StorageTruncate {
                handle_id: *handle_id,
                new_len: *new_len,
            },
            Self::StorageNsRead { namespace, key } => ServiceRequest::StorageNsRead {
                namespace: String::from(*namespace),
                key: String::from(*key),
            },
            Self::StorageNsWrite {
                namespace,
                key,
                data,
            } => ServiceRequest::StorageNsWrite {
                namespace: String::from(*namespace),
                key: String::from(*key),
                data: data.to_vec(),
            },
            Self::StorageNsDelete { namespace, key } => ServiceRequest::StorageNsDelete {
                namespace: String::from(*namespace),
                key: String::from(*key),
            },
            Self::StorageNsList { namespace } => ServiceRequest::StorageNsList {
                namespace: String::from(*namespace),
            },
        }
    }
}

/// Zero-allocation borrowed kernel -> Ring-3 service IPC response view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceResponseRef<'a> {
    Ack,
    PreferencesValue(Option<&'a str>),
    PreferencesKeys(PrefKeysRef<'a>),
    StreamOpened {
        lease_id: u64,
        max_chunk_bytes: u32,
    },
    BytesTransferred(u32),
    DataChunk(&'a [u8]),
    CameraLeaseAcquired {
        lease_id: u64,
        max_frame_bytes: u32,
    },
    CameraFrameAcquired {
        frame_id: u64,
        seq: u64,
        width: u32,
        height: u32,
        bytes: &'a [u8],
    },
    TlsHttpResponse {
        status_code: u16,
        headers: HttpHeadersRef<'a>,
        body: &'a [u8],
    },
    StorageInfo {
        size: u64,
        capacity: u64,
        writable: bool,
    },
    StorageBlob(Option<&'a [u8]>),
}

impl<'a> ServiceResponseRef<'a> {
    /// Converts this borrowed view into an owned [`ServiceResponse`].
    pub fn to_owned(&self) -> ServiceResponse {
        self.materialize_owned()
    }

    fn materialize_owned(&self) -> ServiceResponse {
        match self {
            Self::Ack => ServiceResponse::Ack,
            Self::PreferencesValue(v) => ServiceResponse::PreferencesValue(v.map(String::from)),
            Self::PreferencesKeys(k) => ServiceResponse::PreferencesKeys(k.to_vec()),
            Self::StreamOpened {
                lease_id,
                max_chunk_bytes,
            } => ServiceResponse::StreamOpened {
                lease_id: *lease_id,
                max_chunk_bytes: *max_chunk_bytes,
            },
            Self::BytesTransferred(n) => ServiceResponse::BytesTransferred(*n),
            Self::DataChunk(b) => ServiceResponse::DataChunk(b.to_vec()),
            Self::CameraLeaseAcquired {
                lease_id,
                max_frame_bytes,
            } => ServiceResponse::CameraLeaseAcquired {
                lease_id: *lease_id,
                max_frame_bytes: *max_frame_bytes,
            },
            Self::CameraFrameAcquired {
                frame_id,
                seq,
                width,
                height,
                bytes,
            } => ServiceResponse::CameraFrameAcquired {
                frame_id: *frame_id,
                seq: *seq,
                width: *width,
                height: *height,
                bytes: bytes.to_vec(),
            },
            Self::TlsHttpResponse {
                status_code,
                headers,
                body,
            } => ServiceResponse::TlsHttpResponse {
                status_code: *status_code,
                headers: headers.to_vec(),
                body: body.to_vec(),
            },
            Self::StorageInfo {
                size,
                capacity,
                writable,
            } => ServiceResponse::StorageInfo {
                size: *size,
                capacity: *capacity,
                writable: *writable,
            },
            Self::StorageBlob(b) => ServiceResponse::StorageBlob(b.map(<[u8]>::to_vec)),
        }
    }
}

impl ServiceRequest {
    /// Returns a zero-allocation borrowed view referencing this request.
    pub fn as_ref(&self) -> ServiceRequestRef<'_> {
        match self {
            Self::PreferencesGet { namespace, key } => {
                ServiceRequestRef::PreferencesGet { namespace, key }
            }
            Self::PreferencesSet {
                namespace,
                key,
                value,
            } => ServiceRequestRef::PreferencesSet {
                namespace,
                key,
                value,
            },
            Self::PreferencesRemove { namespace, key } => {
                ServiceRequestRef::PreferencesRemove { namespace, key }
            }
            Self::PreferencesKeys { namespace } => ServiceRequestRef::PreferencesKeys { namespace },
            Self::AudioOpenStream {
                sample_rate_hz,
                channels,
            } => ServiceRequestRef::AudioOpenStream {
                sample_rate_hz: *sample_rate_hz,
                channels: *channels,
            },
            Self::AudioWritePcm { lease_id, pcm } => ServiceRequestRef::AudioWritePcm {
                lease_id: *lease_id,
                pcm,
            },
            Self::AudioCloseStream { lease_id } => ServiceRequestRef::AudioCloseStream {
                lease_id: *lease_id,
            },
            Self::MicOpenStream => ServiceRequestRef::MicOpenStream,
            Self::MicReadPcm {
                lease_id,
                max_bytes,
            } => ServiceRequestRef::MicReadPcm {
                lease_id: *lease_id,
                max_bytes: *max_bytes,
            },
            Self::MicCloseStream { lease_id } => ServiceRequestRef::MicCloseStream {
                lease_id: *lease_id,
            },
            Self::CameraAcquireLease { device_id } => ServiceRequestRef::CameraAcquireLease {
                device_id: *device_id,
            },
            Self::CameraAcquireFrame { lease_id } => ServiceRequestRef::CameraAcquireFrame {
                lease_id: *lease_id,
            },
            Self::CameraReleaseFrame { lease_id, frame_id } => {
                ServiceRequestRef::CameraReleaseFrame {
                    lease_id: *lease_id,
                    frame_id: *frame_id,
                }
            }
            Self::CameraReleaseLease { lease_id } => ServiceRequestRef::CameraReleaseLease {
                lease_id: *lease_id,
            },
            Self::TlsHttpRequest {
                method,
                host,
                port,
                path,
                body,
                ..
            } => ServiceRequestRef::TlsHttpRequest {
                method: *method,
                host,
                port: *port,
                path,
                headers: HttpHeadersRef::EMPTY,
                body,
            },
            Self::StorageStat { handle_id } => ServiceRequestRef::StorageStat {
                handle_id: *handle_id,
            },
            Self::StorageRead {
                handle_id,
                offset,
                len,
            } => ServiceRequestRef::StorageRead {
                handle_id: *handle_id,
                offset: *offset,
                len: *len,
            },
            Self::StorageWrite {
                handle_id,
                offset,
                data,
            } => ServiceRequestRef::StorageWrite {
                handle_id: *handle_id,
                offset: *offset,
                data,
            },
            Self::StorageTruncate { handle_id, new_len } => ServiceRequestRef::StorageTruncate {
                handle_id: *handle_id,
                new_len: *new_len,
            },
            Self::StorageNsRead { namespace, key } => {
                ServiceRequestRef::StorageNsRead { namespace, key }
            }
            Self::StorageNsWrite {
                namespace,
                key,
                data,
            } => ServiceRequestRef::StorageNsWrite {
                namespace,
                key,
                data,
            },
            Self::StorageNsDelete { namespace, key } => {
                ServiceRequestRef::StorageNsDelete { namespace, key }
            }
            Self::StorageNsList { namespace } => ServiceRequestRef::StorageNsList { namespace },
        }
    }

    /// Returns the [`ServiceKind`] domain handling this request.
    pub const fn kind(&self) -> ServiceKind {
        match self {
            Self::PreferencesGet { .. }
            | Self::PreferencesSet { .. }
            | Self::PreferencesRemove { .. }
            | Self::PreferencesKeys { .. } => ServiceKind::Preferences,
            Self::AudioOpenStream { .. }
            | Self::AudioWritePcm { .. }
            | Self::AudioCloseStream { .. } => ServiceKind::AudioPlayback,
            Self::MicOpenStream | Self::MicReadPcm { .. } | Self::MicCloseStream { .. } => {
                ServiceKind::MicStream
            }
            Self::CameraAcquireLease { .. }
            | Self::CameraAcquireFrame { .. }
            | Self::CameraReleaseFrame { .. }
            | Self::CameraReleaseLease { .. } => ServiceKind::CameraLease,
            Self::TlsHttpRequest { .. } => ServiceKind::TlsHttp,
            Self::StorageStat { .. }
            | Self::StorageRead { .. }
            | Self::StorageWrite { .. }
            | Self::StorageTruncate { .. }
            | Self::StorageNsRead { .. }
            | Self::StorageNsWrite { .. }
            | Self::StorageNsDelete { .. }
            | Self::StorageNsList { .. } => ServiceKind::ScopedStorage,
        }
    }

    /// Returns the wire operation discriminant paired with [`Self::kind`].
    pub const fn op(&self) -> u16 {
        match self {
            Self::PreferencesGet { .. } => OP_PREFS_GET,
            Self::PreferencesSet { .. } => OP_PREFS_SET,
            Self::PreferencesRemove { .. } => OP_PREFS_REMOVE,
            Self::PreferencesKeys { .. } => OP_PREFS_KEYS,
            Self::AudioOpenStream { .. } => OP_AUDIO_OPEN,
            Self::AudioWritePcm { .. } => OP_AUDIO_WRITE,
            Self::AudioCloseStream { .. } => OP_AUDIO_CLOSE,
            Self::MicOpenStream => OP_MIC_OPEN,
            Self::MicReadPcm { .. } => OP_MIC_READ,
            Self::MicCloseStream { .. } => OP_MIC_CLOSE,
            Self::CameraAcquireLease { .. } => OP_CAM_ACQUIRE_LEASE,
            Self::CameraAcquireFrame { .. } => OP_CAM_ACQUIRE_FRAME,
            Self::CameraReleaseFrame { .. } => OP_CAM_RELEASE_FRAME,
            Self::CameraReleaseLease { .. } => OP_CAM_RELEASE_LEASE,
            Self::TlsHttpRequest { .. } => OP_TLS_HTTP_REQUEST,
            Self::StorageStat { .. } => OP_STORAGE_STAT,
            Self::StorageRead { .. } => OP_STORAGE_READ,
            Self::StorageWrite { .. } => OP_STORAGE_WRITE,
            Self::StorageTruncate { .. } => OP_STORAGE_TRUNCATE,
            Self::StorageNsRead { .. } => OP_STORAGE_NS_READ,
            Self::StorageNsWrite { .. } => OP_STORAGE_NS_WRITE,
            Self::StorageNsDelete { .. } => OP_STORAGE_NS_DELETE,
            Self::StorageNsList { .. } => OP_STORAGE_NS_LIST,
        }
    }
}

/// Typed kernel -> Ring-3 service IPC success payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServiceResponse {
    Ack,
    PreferencesValue(Option<String>),
    PreferencesKeys(Vec<String>),
    StreamOpened {
        lease_id: u64,
        max_chunk_bytes: u32,
    },
    BytesTransferred(u32),
    DataChunk(Vec<u8>),
    CameraLeaseAcquired {
        lease_id: u64,
        max_frame_bytes: u32,
    },
    CameraFrameAcquired {
        frame_id: u64,
        seq: u64,
        width: u32,
        height: u32,
        bytes: Vec<u8>,
    },
    TlsHttpResponse {
        status_code: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    },
    StorageInfo {
        size: u64,
        capacity: u64,
        writable: bool,
    },
    StorageBlob(Option<Vec<u8>>),
}

trait FrameSink {
    fn reserve_header(&mut self) -> Result<(), IpcCodecError>;
    fn len(&self) -> usize;
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), IpcCodecError>;
    fn patch_header(&mut self, header: [u8; SERVICE_IPC_HEADER_LEN]) -> Result<(), IpcCodecError>;

    #[inline]
    fn write_u8(&mut self, val: u8) -> Result<(), IpcCodecError> {
        self.write_bytes(&[val])
    }

    #[inline]
    fn write_u16(&mut self, val: u16) -> Result<(), IpcCodecError> {
        self.write_bytes(&val.to_le_bytes())
    }

    #[inline]
    fn write_u32(&mut self, val: u32) -> Result<(), IpcCodecError> {
        self.write_bytes(&val.to_le_bytes())
    }

    #[inline]
    fn write_u64(&mut self, val: u64) -> Result<(), IpcCodecError> {
        self.write_bytes(&val.to_le_bytes())
    }

    #[inline]
    fn write_bool(&mut self, val: bool) -> Result<(), IpcCodecError> {
        self.write_u8(u8::from(val))
    }

    #[inline]
    fn write_len16_bytes(&mut self, bytes: &[u8]) -> Result<(), IpcCodecError> {
        let len =
            u16::try_from(bytes.len()).map_err(|_| IpcCodecError::PayloadTooLarge(bytes.len()))?;
        self.write_u16(len)?;
        self.write_bytes(bytes)
    }

    #[inline]
    fn write_len16_str(&mut self, s: &str) -> Result<(), IpcCodecError> {
        self.write_len16_bytes(s.as_bytes())
    }

    #[inline]
    fn write_len32_bytes(&mut self, bytes: &[u8]) -> Result<(), IpcCodecError> {
        let len =
            u32::try_from(bytes.len()).map_err(|_| IpcCodecError::PayloadTooLarge(bytes.len()))?;
        self.write_u32(len)?;
        self.write_bytes(bytes)
    }

    #[inline]
    fn write_len32_str(&mut self, s: &str) -> Result<(), IpcCodecError> {
        self.write_len32_bytes(s.as_bytes())
    }

    fn write_headers(&mut self, headers: &[(String, String)]) -> Result<(), IpcCodecError> {
        if headers.len() > MAX_HTTP_HEADERS {
            return Err(IpcCodecError::PayloadTooLarge(headers.len()));
        }
        self.write_u16(headers.len() as u16)?;
        for (name, val) in headers {
            self.write_len16_str(name)?;
            self.write_len16_str(val)?;
        }
        Ok(())
    }

    fn write_headers_ref(&mut self, headers: HttpHeadersRef<'_>) -> Result<(), IpcCodecError> {
        if usize::from(headers.count) > MAX_HTTP_HEADERS {
            return Err(IpcCodecError::PayloadTooLarge(usize::from(headers.count)));
        }
        self.write_u16(headers.count)?;
        self.write_bytes(headers.wire)
    }

    fn write_pref_keys_ref(&mut self, keys: PrefKeysRef<'_>) -> Result<(), IpcCodecError> {
        if (keys.count as usize) > MAX_PREFS_NAMESPACE_KEYS {
            return Err(IpcCodecError::PayloadTooLarge(keys.count as usize));
        }
        self.write_u32(keys.count)?;
        self.write_bytes(keys.wire)
    }
}

struct VecRefSink<'a>(&'a mut Vec<u8>);

impl FrameSink for VecRefSink<'_> {
    #[inline]
    fn reserve_header(&mut self) -> Result<(), IpcCodecError> {
        self.0.clear();
        self.0.resize(SERVICE_IPC_HEADER_LEN, 0);
        Ok(())
    }

    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), IpcCodecError> {
        let next = self
            .0
            .len()
            .checked_add(bytes.len())
            .ok_or(IpcCodecError::PayloadTooLarge(usize::MAX))?;
        if next > SERVICE_IPC_MAX_FRAME {
            return Err(IpcCodecError::PayloadTooLarge(
                next.saturating_sub(SERVICE_IPC_HEADER_LEN),
            ));
        }
        self.0.extend_from_slice(bytes);
        Ok(())
    }

    #[inline]
    fn patch_header(&mut self, header: [u8; SERVICE_IPC_HEADER_LEN]) -> Result<(), IpcCodecError> {
        self.0[..SERVICE_IPC_HEADER_LEN].copy_from_slice(&header);
        Ok(())
    }
}

struct SliceSink<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl FrameSink for SliceSink<'_> {
    #[inline]
    fn reserve_header(&mut self) -> Result<(), IpcCodecError> {
        if self.buf.len() < SERVICE_IPC_HEADER_LEN {
            return Err(IpcCodecError::OutputBufferTooSmall {
                needed: SERVICE_IPC_HEADER_LEN,
                available: self.buf.len(),
            });
        }
        self.pos = SERVICE_IPC_HEADER_LEN;
        Ok(())
    }

    #[inline]
    fn len(&self) -> usize {
        self.pos
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), IpcCodecError> {
        let next = self
            .pos
            .checked_add(bytes.len())
            .ok_or(IpcCodecError::PayloadTooLarge(usize::MAX))?;
        if next > SERVICE_IPC_MAX_FRAME {
            return Err(IpcCodecError::PayloadTooLarge(
                next.saturating_sub(SERVICE_IPC_HEADER_LEN),
            ));
        }
        if next > self.buf.len() {
            return Err(IpcCodecError::OutputBufferTooSmall {
                needed: next,
                available: self.buf.len(),
            });
        }
        self.buf[self.pos..next].copy_from_slice(bytes);
        self.pos = next;
        Ok(())
    }

    #[inline]
    fn patch_header(&mut self, header: [u8; SERVICE_IPC_HEADER_LEN]) -> Result<(), IpcCodecError> {
        if self.buf.len() < SERVICE_IPC_HEADER_LEN {
            return Err(IpcCodecError::OutputBufferTooSmall {
                needed: SERVICE_IPC_HEADER_LEN,
                available: self.buf.len(),
            });
        }
        self.buf[..SERVICE_IPC_HEADER_LEN].copy_from_slice(&header);
        Ok(())
    }
}

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], IpcCodecError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(IpcCodecError::TruncatedPayload)?;
        let Some(slice) = self.buf.get(self.pos..end) else {
            return Err(IpcCodecError::TruncatedPayload);
        };
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, IpcCodecError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_bool(&mut self) -> Result<bool, IpcCodecError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(IpcCodecError::MalformedPayload),
        }
    }

    fn read_u16(&mut self) -> Result<u16, IpcCodecError> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, IpcCodecError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, IpcCodecError> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_len16_bytes_ref(&mut self, max_len: usize) -> Result<&'a [u8], IpcCodecError> {
        let len = usize::from(self.read_u16()?);
        if len > max_len {
            return Err(IpcCodecError::PayloadTooLarge(len));
        }
        if len > self.remaining() {
            return Err(IpcCodecError::TruncatedPayload);
        }
        self.read_exact(len)
    }

    fn read_len16_str_ref(&mut self, max_len: usize) -> Result<&'a str, IpcCodecError> {
        let raw = self.read_len16_bytes_ref(max_len)?;
        core::str::from_utf8(raw).map_err(|_| IpcCodecError::MalformedPayload)
    }

    fn read_len32_bytes_ref(&mut self, max_len: usize) -> Result<&'a [u8], IpcCodecError> {
        let len = usize::try_from(self.read_u32()?)
            .map_err(|_| IpcCodecError::PayloadTooLarge(usize::MAX))?;
        if len > max_len {
            return Err(IpcCodecError::PayloadTooLarge(len));
        }
        if len > self.remaining() {
            return Err(IpcCodecError::TruncatedPayload);
        }
        self.read_exact(len)
    }

    fn read_len32_str_ref(&mut self, max_len: usize) -> Result<&'a str, IpcCodecError> {
        let raw = self.read_len32_bytes_ref(max_len)?;
        core::str::from_utf8(raw).map_err(|_| IpcCodecError::MalformedPayload)
    }

    fn read_headers_ref(&mut self) -> Result<HttpHeadersRef<'a>, IpcCodecError> {
        let count_u16 = self.read_u16()?;
        let count = usize::from(count_u16);
        if count > MAX_HTTP_HEADERS {
            return Err(IpcCodecError::PayloadTooLarge(count));
        }
        let start = self.pos;
        for _ in 0..count {
            let _ = self.read_len16_str_ref(MAX_HTTP_HEADER_NAME_LEN)?;
            let _ = self.read_len16_str_ref(MAX_HTTP_HEADER_VALUE_LEN)?;
        }
        Ok(HttpHeadersRef {
            count: count_u16,
            wire: &self.buf[start..self.pos],
        })
    }

    fn read_pref_keys_ref(&mut self) -> Result<PrefKeysRef<'a>, IpcCodecError> {
        let count_u32 = self.read_u32()?;
        let count =
            usize::try_from(count_u32).map_err(|_| IpcCodecError::PayloadTooLarge(usize::MAX))?;
        if count > MAX_PREFS_NAMESPACE_KEYS {
            return Err(IpcCodecError::PayloadTooLarge(count));
        }
        let start = self.pos;
        for _ in 0..count {
            let _ = self.read_len16_str_ref(MAX_PREFS_KEY_LEN)?;
        }
        Ok(PrefKeysRef {
            count: count_u32,
            wire: &self.buf[start..self.pos],
        })
    }

    fn finish(self) -> Result<(), IpcCodecError> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(IpcCodecError::TrailingBytes)
        }
    }
}

fn encode_request_payload<S: FrameSink>(
    sink: &mut S,
    req: &ServiceRequest,
) -> Result<(), IpcCodecError> {
    match req {
        ServiceRequest::TlsHttpRequest {
            method,
            host,
            port,
            path,
            headers,
            body,
        } => {
            sink.write_u8(*method as u8)?;
            sink.write_u8(0)?;
            sink.write_u16(*port)?;
            sink.write_len16_str(host)?;
            sink.write_len16_str(path)?;
            sink.write_headers(headers)?;
            sink.write_len32_bytes(body)?;
            Ok(())
        }
        _ => encode_request_ref_payload(sink, &req.as_ref()),
    }
}

fn encode_request_ref_payload<S: FrameSink>(
    sink: &mut S,
    req: &ServiceRequestRef<'_>,
) -> Result<(), IpcCodecError> {
    match req {
        ServiceRequestRef::PreferencesGet { namespace, key }
        | ServiceRequestRef::PreferencesRemove { namespace, key } => {
            sink.write_len16_str(namespace)?;
            sink.write_len16_str(key)?;
        }
        ServiceRequestRef::PreferencesSet {
            namespace,
            key,
            value,
        } => {
            sink.write_len16_str(namespace)?;
            sink.write_len16_str(key)?;
            sink.write_len32_str(value)?;
        }
        ServiceRequestRef::PreferencesKeys { namespace } => {
            sink.write_len16_str(namespace)?;
        }
        ServiceRequestRef::AudioOpenStream {
            sample_rate_hz,
            channels,
        } => {
            sink.write_u32(*sample_rate_hz)?;
            sink.write_u8(*channels)?;
            // Explicit zero-reserved padding bytes for fixed 8-byte open payload.
            sink.write_bytes(&[0u8; 3])?;
        }
        ServiceRequestRef::AudioWritePcm { lease_id, pcm } => {
            sink.write_u64(*lease_id)?;
            sink.write_len32_bytes(pcm)?;
        }
        ServiceRequestRef::AudioCloseStream { lease_id }
        | ServiceRequestRef::MicCloseStream { lease_id }
        | ServiceRequestRef::CameraAcquireFrame { lease_id }
        | ServiceRequestRef::CameraReleaseLease { lease_id } => {
            sink.write_u64(*lease_id)?;
        }
        ServiceRequestRef::MicOpenStream => {}
        ServiceRequestRef::MicReadPcm {
            lease_id,
            max_bytes,
        } => {
            sink.write_u64(*lease_id)?;
            sink.write_u32(*max_bytes)?;
        }
        ServiceRequestRef::CameraAcquireLease { device_id } => {
            sink.write_u32(*device_id)?;
        }
        ServiceRequestRef::CameraReleaseFrame { lease_id, frame_id } => {
            sink.write_u64(*lease_id)?;
            sink.write_u64(*frame_id)?;
        }
        ServiceRequestRef::TlsHttpRequest {
            method,
            host,
            port,
            path,
            headers,
            body,
        } => {
            sink.write_u8(*method as u8)?;
            sink.write_u8(0)?;
            sink.write_u16(*port)?;
            sink.write_len16_str(host)?;
            sink.write_len16_str(path)?;
            sink.write_headers_ref(*headers)?;
            sink.write_len32_bytes(body)?;
        }
        ServiceRequestRef::StorageStat { handle_id } => {
            sink.write_u64(*handle_id)?;
        }
        ServiceRequestRef::StorageRead {
            handle_id,
            offset,
            len,
        } => {
            sink.write_u64(*handle_id)?;
            sink.write_u32(*offset)?;
            sink.write_u32(*len)?;
        }
        ServiceRequestRef::StorageWrite {
            handle_id,
            offset,
            data,
        } => {
            sink.write_u64(*handle_id)?;
            sink.write_u32(*offset)?;
            sink.write_len32_bytes(data)?;
        }
        ServiceRequestRef::StorageTruncate { handle_id, new_len } => {
            sink.write_u64(*handle_id)?;
            sink.write_u32(*new_len)?;
        }
        ServiceRequestRef::StorageNsRead { namespace, key }
        | ServiceRequestRef::StorageNsDelete { namespace, key } => {
            sink.write_len16_str(namespace)?;
            sink.write_len16_str(key)?;
        }
        ServiceRequestRef::StorageNsWrite {
            namespace,
            key,
            data,
        } => {
            sink.write_len16_str(namespace)?;
            sink.write_len16_str(key)?;
            sink.write_len32_bytes(data)?;
        }
        ServiceRequestRef::StorageNsList { namespace } => {
            sink.write_len16_str(namespace)?;
        }
    }
    Ok(())
}

fn encode_response_payload<S: FrameSink>(
    sink: &mut S,
    kind: ServiceKind,
    op: u16,
    resp: &ServiceResponse,
) -> Result<(), IpcCodecError> {
    if !response_matches_op(kind, op, resp) {
        return Err(IpcCodecError::UnsupportedOp { kind, op });
    }
    match resp {
        ServiceResponse::Ack => {}
        ServiceResponse::PreferencesValue(None) => {
            sink.write_u8(0)?;
        }
        ServiceResponse::PreferencesValue(Some(val)) => {
            sink.write_u8(1)?;
            sink.write_len32_str(val)?;
        }
        ServiceResponse::PreferencesKeys(keys) => {
            if keys.len() > MAX_PREFS_NAMESPACE_KEYS {
                return Err(IpcCodecError::PayloadTooLarge(keys.len()));
            }
            sink.write_u32(keys.len() as u32)?;
            for key in keys {
                sink.write_len16_str(key)?;
            }
        }
        ServiceResponse::StreamOpened {
            lease_id,
            max_chunk_bytes,
        } => {
            sink.write_u64(*lease_id)?;
            sink.write_u32(*max_chunk_bytes)?;
        }
        ServiceResponse::BytesTransferred(n) => {
            sink.write_u32(*n)?;
        }
        ServiceResponse::DataChunk(bytes) => {
            sink.write_len32_bytes(bytes)?;
        }
        ServiceResponse::CameraLeaseAcquired {
            lease_id,
            max_frame_bytes,
        } => {
            sink.write_u64(*lease_id)?;
            sink.write_u32(*max_frame_bytes)?;
        }
        ServiceResponse::CameraFrameAcquired {
            frame_id,
            seq,
            width,
            height,
            bytes,
        } => {
            sink.write_u64(*frame_id)?;
            sink.write_u64(*seq)?;
            sink.write_u32(*width)?;
            sink.write_u32(*height)?;
            sink.write_len32_bytes(bytes)?;
        }
        ServiceResponse::TlsHttpResponse {
            status_code,
            headers,
            body,
        } => {
            sink.write_u16(*status_code)?;
            sink.write_headers(headers)?;
            sink.write_len32_bytes(body)?;
        }
        ServiceResponse::StorageInfo {
            size,
            capacity,
            writable,
        } => {
            sink.write_u64(*size)?;
            sink.write_u64(*capacity)?;
            sink.write_bool(*writable)?;
        }
        ServiceResponse::StorageBlob(None) => {
            sink.write_u8(0)?;
        }
        ServiceResponse::StorageBlob(Some(bytes)) => {
            sink.write_u8(1)?;
            sink.write_len32_bytes(bytes)?;
        }
    }
    Ok(())
}

fn encode_response_ref_payload<S: FrameSink>(
    sink: &mut S,
    kind: ServiceKind,
    op: u16,
    resp: &ServiceResponseRef<'_>,
) -> Result<(), IpcCodecError> {
    if !response_ref_matches_op(kind, op, resp) {
        return Err(IpcCodecError::UnsupportedOp { kind, op });
    }
    match resp {
        ServiceResponseRef::Ack => {}
        ServiceResponseRef::PreferencesValue(None) => {
            sink.write_u8(0)?;
        }
        ServiceResponseRef::PreferencesValue(Some(val)) => {
            sink.write_u8(1)?;
            sink.write_len32_str(val)?;
        }
        ServiceResponseRef::PreferencesKeys(keys) => {
            sink.write_pref_keys_ref(*keys)?;
        }
        ServiceResponseRef::StreamOpened {
            lease_id,
            max_chunk_bytes,
        } => {
            sink.write_u64(*lease_id)?;
            sink.write_u32(*max_chunk_bytes)?;
        }
        ServiceResponseRef::BytesTransferred(n) => {
            sink.write_u32(*n)?;
        }
        ServiceResponseRef::DataChunk(bytes) => {
            sink.write_len32_bytes(bytes)?;
        }
        ServiceResponseRef::CameraLeaseAcquired {
            lease_id,
            max_frame_bytes,
        } => {
            sink.write_u64(*lease_id)?;
            sink.write_u32(*max_frame_bytes)?;
        }
        ServiceResponseRef::CameraFrameAcquired {
            frame_id,
            seq,
            width,
            height,
            bytes,
        } => {
            sink.write_u64(*frame_id)?;
            sink.write_u64(*seq)?;
            sink.write_u32(*width)?;
            sink.write_u32(*height)?;
            sink.write_len32_bytes(bytes)?;
        }
        ServiceResponseRef::TlsHttpResponse {
            status_code,
            headers,
            body,
        } => {
            sink.write_u16(*status_code)?;
            sink.write_headers_ref(*headers)?;
            sink.write_len32_bytes(body)?;
        }
        ServiceResponseRef::StorageInfo {
            size,
            capacity,
            writable,
        } => {
            sink.write_u64(*size)?;
            sink.write_u64(*capacity)?;
            sink.write_bool(*writable)?;
        }
        ServiceResponseRef::StorageBlob(None) => {
            sink.write_u8(0)?;
        }
        ServiceResponseRef::StorageBlob(Some(bytes)) => {
            sink.write_u8(1)?;
            sink.write_len32_bytes(bytes)?;
        }
    }
    Ok(())
}

#[inline]
fn encode_frame_into_sink<S: FrameSink>(
    sink: &mut S,
    header: ServiceIpcHeader,
    write_payload: impl FnOnce(&mut S) -> Result<(), IpcCodecError>,
) -> Result<usize, IpcCodecError> {
    sink.reserve_header()?;
    write_payload(sink)?;
    let payload_len = sink.len() - SERVICE_IPC_HEADER_LEN;
    if payload_len > SERVICE_IPC_MAX_PAYLOAD {
        return Err(IpcCodecError::PayloadTooLarge(payload_len));
    }
    let finalized = ServiceIpcHeader {
        payload_len: payload_len as u32,
        ..header
    };
    sink.patch_header(finalized.encode())?;
    Ok(sink.len())
}

/// Encodes a versioned Ring-3 request frame into an owned byte buffer with exact single allocation.
pub fn encode_request_frame(req_id: u64, req: &ServiceRequest) -> Result<Vec<u8>, IpcCodecError> {
    if req_id == 0 {
        return Err(IpcCodecError::InvalidRequestId);
    }
    let cap = encoded_request_len(req)?;
    let mut out = Vec::with_capacity(cap);
    encode_request_vec_into(req_id, req, &mut out)?;
    Ok(out)
}

/// Encodes a versioned Ring-3 request frame directly into a reusable `Vec<u8>`, performing zero
/// heap allocations once `out` has sufficient capacity.
pub fn encode_request_vec_into(
    req_id: u64,
    req: &ServiceRequest,
    out: &mut Vec<u8>,
) -> Result<(), IpcCodecError> {
    if req_id == 0 {
        return Err(IpcCodecError::InvalidRequestId);
    }
    let cap = encoded_request_len(req)?;
    out.clear();
    out.reserve(cap);
    let mut sink = VecRefSink(out);
    let header = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION,
        kind: req.kind(),
        op: req.op(),
        flags: SERVICE_IPC_FLAG_REQUEST,
        reserved: 0,
        req_id,
        status: 0,
        payload_len: 0,
    };
    if let Err(err) = encode_frame_into_sink(&mut sink, header, |s| encode_request_payload(s, req))
    {
        sink.0.clear();
        return Err(err);
    }
    Ok(())
}

/// Encodes a borrowed [`ServiceRequestRef`] directly into a reusable `Vec<u8>`, performing zero
/// heap allocations once `out` has sufficient capacity.
pub fn encode_request_ref_vec_into(
    req_id: u64,
    req: &ServiceRequestRef<'_>,
    out: &mut Vec<u8>,
) -> Result<(), IpcCodecError> {
    if req_id == 0 {
        return Err(IpcCodecError::InvalidRequestId);
    }
    let cap = encoded_request_ref_len(req)?;
    out.clear();
    out.reserve(cap);
    let mut sink = VecRefSink(out);
    let header = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION,
        kind: req.kind(),
        op: req.op(),
        flags: SERVICE_IPC_FLAG_REQUEST,
        reserved: 0,
        req_id,
        status: 0,
        payload_len: 0,
    };
    if let Err(err) =
        encode_frame_into_sink(&mut sink, header, |s| encode_request_ref_payload(s, req))
    {
        sink.0.clear();
        return Err(err);
    }
    Ok(())
}

/// Encodes a versioned Ring-3 request frame into caller-provided scratch memory with zero heap allocation.
pub fn encode_request_into(
    req_id: u64,
    req: &ServiceRequest,
    out: &mut [u8],
) -> Result<usize, IpcCodecError> {
    if req_id == 0 {
        return Err(IpcCodecError::InvalidRequestId);
    }
    let mut sink = SliceSink { buf: out, pos: 0 };
    let header = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION,
        kind: req.kind(),
        op: req.op(),
        flags: SERVICE_IPC_FLAG_REQUEST,
        reserved: 0,
        req_id,
        status: 0,
        payload_len: 0,
    };
    encode_frame_into_sink(&mut sink, header, |s| encode_request_payload(s, req))
}

/// Encodes a borrowed [`ServiceRequestRef`] directly into caller scratch memory with zero heap allocations.
pub fn encode_request_ref_into(
    req_id: u64,
    req: &ServiceRequestRef<'_>,
    out: &mut [u8],
) -> Result<usize, IpcCodecError> {
    if req_id == 0 {
        return Err(IpcCodecError::InvalidRequestId);
    }
    let mut sink = SliceSink { buf: out, pos: 0 };
    let header = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION,
        kind: req.kind(),
        op: req.op(),
        flags: SERVICE_IPC_FLAG_REQUEST,
        reserved: 0,
        req_id,
        status: 0,
        payload_len: 0,
    };
    encode_frame_into_sink(&mut sink, header, |s| encode_request_ref_payload(s, req))
}

/// Strictly decodes and validates a framed request into a zero-allocation borrowed [`ServiceRequestRef`].
pub fn decode_request_ref(raw: &[u8]) -> Result<(u64, ServiceRequestRef<'_>), IpcCodecError> {
    let hdr = ServiceIpcHeader::decode(raw)?;
    if hdr.flags != SERVICE_IPC_FLAG_REQUEST {
        return Err(IpcCodecError::InvalidFlags(hdr.flags));
    }
    if hdr.status != 0 {
        return Err(IpcCodecError::InvalidStatus(hdr.status));
    }
    let payload = split_exact_payload(raw, hdr.payload_len)?;
    let mut r = ByteReader::new(payload);
    let req = match (hdr.kind, hdr.op) {
        (ServiceKind::Preferences, OP_PREFS_GET) => ServiceRequestRef::PreferencesGet {
            namespace: r.read_len16_str_ref(MAX_PREFS_NAMESPACE_LEN)?,
            key: r.read_len16_str_ref(MAX_PREFS_KEY_LEN)?,
        },
        (ServiceKind::Preferences, OP_PREFS_SET) => ServiceRequestRef::PreferencesSet {
            namespace: r.read_len16_str_ref(MAX_PREFS_NAMESPACE_LEN)?,
            key: r.read_len16_str_ref(MAX_PREFS_KEY_LEN)?,
            value: r.read_len32_str_ref(MAX_PREFS_VALUE_LEN)?,
        },
        (ServiceKind::Preferences, OP_PREFS_REMOVE) => ServiceRequestRef::PreferencesRemove {
            namespace: r.read_len16_str_ref(MAX_PREFS_NAMESPACE_LEN)?,
            key: r.read_len16_str_ref(MAX_PREFS_KEY_LEN)?,
        },
        (ServiceKind::Preferences, OP_PREFS_KEYS) => ServiceRequestRef::PreferencesKeys {
            namespace: r.read_len16_str_ref(MAX_PREFS_NAMESPACE_LEN)?,
        },
        (ServiceKind::AudioPlayback, OP_AUDIO_OPEN) => {
            let sample_rate_hz = r.read_u32()?;
            let channels = r.read_u8()?;
            let pad = r.read_exact(3)?;
            if pad != [0, 0, 0] {
                return Err(IpcCodecError::NonZeroReserved(u32::from_le_bytes([
                    pad[0], pad[1], pad[2], 0,
                ])));
            }
            ServiceRequestRef::AudioOpenStream {
                sample_rate_hz,
                channels,
            }
        }
        (ServiceKind::AudioPlayback, OP_AUDIO_WRITE) => ServiceRequestRef::AudioWritePcm {
            lease_id: r.read_u64()?,
            pcm: r.read_len32_bytes_ref(SERVICE_IPC_MAX_PAYLOAD)?,
        },
        (ServiceKind::AudioPlayback, OP_AUDIO_CLOSE) => ServiceRequestRef::AudioCloseStream {
            lease_id: r.read_u64()?,
        },
        (ServiceKind::MicStream, OP_MIC_OPEN) => ServiceRequestRef::MicOpenStream,
        (ServiceKind::MicStream, OP_MIC_READ) => ServiceRequestRef::MicReadPcm {
            lease_id: r.read_u64()?,
            max_bytes: r.read_u32()?,
        },
        (ServiceKind::MicStream, OP_MIC_CLOSE) => ServiceRequestRef::MicCloseStream {
            lease_id: r.read_u64()?,
        },
        (ServiceKind::CameraLease, OP_CAM_ACQUIRE_LEASE) => ServiceRequestRef::CameraAcquireLease {
            device_id: r.read_u32()?,
        },
        (ServiceKind::CameraLease, OP_CAM_ACQUIRE_FRAME) => ServiceRequestRef::CameraAcquireFrame {
            lease_id: r.read_u64()?,
        },
        (ServiceKind::CameraLease, OP_CAM_RELEASE_FRAME) => ServiceRequestRef::CameraReleaseFrame {
            lease_id: r.read_u64()?,
            frame_id: r.read_u64()?,
        },
        (ServiceKind::CameraLease, OP_CAM_RELEASE_LEASE) => ServiceRequestRef::CameraReleaseLease {
            lease_id: r.read_u64()?,
        },
        (ServiceKind::TlsHttp, OP_TLS_HTTP_REQUEST) => {
            let method_raw = r.read_u8()?;
            let method = HttpMethod::from_u8(method_raw).ok_or(IpcCodecError::MalformedPayload)?;
            let reserved = r.read_u8()?;
            if reserved != 0 {
                return Err(IpcCodecError::NonZeroReserved(u32::from(reserved)));
            }
            let port = r.read_u16()?;
            let host = r.read_len16_str_ref(MAX_HTTP_HOST_LEN)?;
            let path = r.read_len16_str_ref(MAX_HTTP_PATH_LEN)?;
            let headers = r.read_headers_ref()?;
            let body = r.read_len32_bytes_ref(SERVICE_IPC_MAX_PAYLOAD)?;
            ServiceRequestRef::TlsHttpRequest {
                method,
                host,
                port,
                path,
                headers,
                body,
            }
        }
        (ServiceKind::ScopedStorage, OP_STORAGE_STAT) => ServiceRequestRef::StorageStat {
            handle_id: r.read_u64()?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_READ) => ServiceRequestRef::StorageRead {
            handle_id: r.read_u64()?,
            offset: r.read_u32()?,
            len: r.read_u32()?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_WRITE) => ServiceRequestRef::StorageWrite {
            handle_id: r.read_u64()?,
            offset: r.read_u32()?,
            data: r.read_len32_bytes_ref(SERVICE_IPC_MAX_PAYLOAD)?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_TRUNCATE) => ServiceRequestRef::StorageTruncate {
            handle_id: r.read_u64()?,
            new_len: r.read_u32()?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_NS_READ) => ServiceRequestRef::StorageNsRead {
            namespace: r.read_len16_str_ref(MAX_PREFS_NAMESPACE_LEN)?,
            key: r.read_len16_str_ref(MAX_PREFS_KEY_LEN)?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_NS_WRITE) => ServiceRequestRef::StorageNsWrite {
            namespace: r.read_len16_str_ref(MAX_PREFS_NAMESPACE_LEN)?,
            key: r.read_len16_str_ref(MAX_PREFS_KEY_LEN)?,
            data: r.read_len32_bytes_ref(SERVICE_IPC_MAX_PAYLOAD)?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_NS_DELETE) => ServiceRequestRef::StorageNsDelete {
            namespace: r.read_len16_str_ref(MAX_PREFS_NAMESPACE_LEN)?,
            key: r.read_len16_str_ref(MAX_PREFS_KEY_LEN)?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_NS_LIST) => ServiceRequestRef::StorageNsList {
            namespace: r.read_len16_str_ref(MAX_PREFS_NAMESPACE_LEN)?,
        },
        (kind, op) => return Err(IpcCodecError::UnsupportedOp { kind, op }),
    };
    r.finish()?;
    Ok((hdr.req_id, req))
}

/// Strictly decodes and validates a framed request without mutating any state.
pub fn decode_request_frame(raw: &[u8]) -> Result<(u64, ServiceRequest), IpcCodecError> {
    let (req_id, req_ref) = decode_request_ref(raw)?;
    Ok((req_id, req_ref.materialize_owned()))
}

fn validate_response_envelope(
    req_id: u64,
    kind: ServiceKind,
    op: u16,
    status_err: Option<i64>,
) -> Result<i32, IpcCodecError> {
    if req_id == 0 {
        return Err(IpcCodecError::InvalidRequestId);
    }
    if !is_valid_op(kind, op) {
        return Err(IpcCodecError::UnsupportedOp { kind, op });
    }
    match status_err {
        None => Ok(0i32),
        Some(errno) => {
            let code = i32::try_from(errno).map_err(|_| IpcCodecError::InvalidStatus(-1))?;
            if code >= 0 {
                return Err(IpcCodecError::InvalidStatus(code));
            }
            Ok(code)
        }
    }
}

/// Encodes a versioned kernel -> Ring-3 response frame into an exact pre-sized owned buffer.
pub fn encode_response_frame(
    req_id: u64,
    kind: ServiceKind,
    op: u16,
    result: &Result<ServiceResponse, i64>,
) -> Result<Vec<u8>, IpcCodecError> {
    let status = validate_response_envelope(req_id, kind, op, result.as_ref().err().copied())?;
    let cap = match result {
        Ok(resp) => {
            if !response_matches_op(kind, op, resp) {
                return Err(IpcCodecError::UnsupportedOp { kind, op });
            }
            encoded_response_len(resp)?
        }
        Err(_) => SERVICE_IPC_HEADER_LEN,
    };
    let mut out = Vec::with_capacity(cap);
    let mut sink = VecRefSink(&mut out);
    let header = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION,
        kind,
        op,
        flags: SERVICE_IPC_FLAG_RESPONSE,
        reserved: 0,
        req_id,
        status,
        payload_len: 0,
    };
    let _ = encode_frame_into_sink(&mut sink, header, |s| match result {
        Ok(resp) => encode_response_payload(s, kind, op, resp),
        Err(_) => Ok(()),
    })?;
    Ok(out)
}

/// Encodes a versioned kernel -> Ring-3 response frame directly into a reusable `Vec<u8>`,
/// performing zero heap allocations once `out` has sufficient capacity.
pub fn encode_response_vec_into(
    req_id: u64,
    kind: ServiceKind,
    op: u16,
    result: &Result<ServiceResponse, i64>,
    out: &mut Vec<u8>,
) -> Result<(), IpcCodecError> {
    let status = validate_response_envelope(req_id, kind, op, result.as_ref().err().copied())?;
    let cap = match result {
        Ok(resp) => {
            if !response_matches_op(kind, op, resp) {
                return Err(IpcCodecError::UnsupportedOp { kind, op });
            }
            encoded_response_len(resp)?
        }
        Err(_) => SERVICE_IPC_HEADER_LEN,
    };
    out.clear();
    out.reserve(cap);
    let mut sink = VecRefSink(out);
    let header = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION,
        kind,
        op,
        flags: SERVICE_IPC_FLAG_RESPONSE,
        reserved: 0,
        req_id,
        status,
        payload_len: 0,
    };
    if let Err(err) = encode_frame_into_sink(&mut sink, header, |s| match result {
        Ok(resp) => encode_response_payload(s, kind, op, resp),
        Err(_) => Ok(()),
    }) {
        sink.0.clear();
        return Err(err);
    }
    Ok(())
}

/// Encodes a borrowed [`ServiceResponseRef`] directly into a reusable `Vec<u8>`, performing zero
/// heap allocations once `out` has sufficient capacity.
pub fn encode_response_ref_vec_into(
    req_id: u64,
    kind: ServiceKind,
    op: u16,
    result: &Result<ServiceResponseRef<'_>, i64>,
    out: &mut Vec<u8>,
) -> Result<(), IpcCodecError> {
    let status = validate_response_envelope(req_id, kind, op, result.as_ref().err().copied())?;
    let cap = match result {
        Ok(resp) => {
            if !response_ref_matches_op(kind, op, resp) {
                return Err(IpcCodecError::UnsupportedOp { kind, op });
            }
            encoded_response_ref_len(resp)?
        }
        Err(_) => SERVICE_IPC_HEADER_LEN,
    };
    out.clear();
    out.reserve(cap);
    let mut sink = VecRefSink(out);
    let header = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION,
        kind,
        op,
        flags: SERVICE_IPC_FLAG_RESPONSE,
        reserved: 0,
        req_id,
        status,
        payload_len: 0,
    };
    if let Err(err) = encode_frame_into_sink(&mut sink, header, |s| match result {
        Ok(resp) => encode_response_ref_payload(s, kind, op, resp),
        Err(_) => Ok(()),
    }) {
        sink.0.clear();
        return Err(err);
    }
    Ok(())
}

/// Encodes a versioned kernel -> Ring-3 response frame into caller scratch `out` with zero heap allocations.
pub fn encode_response_into(
    req_id: u64,
    kind: ServiceKind,
    op: u16,
    result: &Result<ServiceResponse, i64>,
    out: &mut [u8],
) -> Result<usize, IpcCodecError> {
    let status = validate_response_envelope(req_id, kind, op, result.as_ref().err().copied())?;
    let mut sink = SliceSink { buf: out, pos: 0 };
    let header = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION,
        kind,
        op,
        flags: SERVICE_IPC_FLAG_RESPONSE,
        reserved: 0,
        req_id,
        status,
        payload_len: 0,
    };
    encode_frame_into_sink(&mut sink, header, |s| match result {
        Ok(resp) => encode_response_payload(s, kind, op, resp),
        Err(_) => Ok(()),
    })
}

/// Encodes a borrowed [`ServiceResponseRef`] directly into caller scratch `out` with zero heap allocations.
pub fn encode_response_ref_into(
    req_id: u64,
    kind: ServiceKind,
    op: u16,
    result: &Result<ServiceResponseRef<'_>, i64>,
    out: &mut [u8],
) -> Result<usize, IpcCodecError> {
    let status = validate_response_envelope(req_id, kind, op, result.as_ref().err().copied())?;
    let mut sink = SliceSink { buf: out, pos: 0 };
    let header = ServiceIpcHeader {
        magic: CRANOS_ABI_IPC_MAGIC,
        version: CRANOS_ABI_IPC_VERSION,
        kind,
        op,
        flags: SERVICE_IPC_FLAG_RESPONSE,
        reserved: 0,
        req_id,
        status,
        payload_len: 0,
    };
    encode_frame_into_sink(&mut sink, header, |s| match result {
        Ok(resp) => encode_response_ref_payload(s, kind, op, resp),
        Err(_) => Ok(()),
    })
}

/// Strictly decodes a kernel -> Ring-3 response frame into a zero-allocation borrowed view.
pub fn decode_response_ref(
    raw: &[u8],
) -> Result<(u64, ServiceKind, u16, Result<ServiceResponseRef<'_>, i64>), IpcCodecError> {
    let hdr = ServiceIpcHeader::decode(raw)?;
    if hdr.flags != SERVICE_IPC_FLAG_RESPONSE {
        return Err(IpcCodecError::InvalidFlags(hdr.flags));
    }
    if !is_valid_op(hdr.kind, hdr.op) {
        return Err(IpcCodecError::UnsupportedOp {
            kind: hdr.kind,
            op: hdr.op,
        });
    }
    let payload = split_exact_payload(raw, hdr.payload_len)?;
    if hdr.status != 0 {
        if hdr.status > 0 {
            return Err(IpcCodecError::InvalidStatus(hdr.status));
        }
        if !payload.is_empty() {
            return Err(IpcCodecError::TrailingBytes);
        }
        return Ok((hdr.req_id, hdr.kind, hdr.op, Err(i64::from(hdr.status))));
    }
    let mut r = ByteReader::new(payload);
    let resp = match (hdr.kind, hdr.op) {
        (ServiceKind::Preferences, OP_PREFS_GET) => match r.read_u8()? {
            0 => ServiceResponseRef::PreferencesValue(None),
            1 => ServiceResponseRef::PreferencesValue(Some(
                r.read_len32_str_ref(MAX_PREFS_VALUE_LEN)?,
            )),
            _ => return Err(IpcCodecError::MalformedPayload),
        },
        (ServiceKind::Preferences, OP_PREFS_KEYS)
        | (ServiceKind::ScopedStorage, OP_STORAGE_NS_LIST) => {
            ServiceResponseRef::PreferencesKeys(r.read_pref_keys_ref()?)
        }
        (ServiceKind::Preferences, OP_PREFS_SET | OP_PREFS_REMOVE)
        | (ServiceKind::AudioPlayback, OP_AUDIO_CLOSE)
        | (ServiceKind::MicStream, OP_MIC_CLOSE)
        | (ServiceKind::CameraLease, OP_CAM_RELEASE_FRAME | OP_CAM_RELEASE_LEASE)
        | (
            ServiceKind::ScopedStorage,
            OP_STORAGE_TRUNCATE | OP_STORAGE_NS_WRITE | OP_STORAGE_NS_DELETE,
        ) => ServiceResponseRef::Ack,
        (ServiceKind::AudioPlayback, OP_AUDIO_OPEN) | (ServiceKind::MicStream, OP_MIC_OPEN) => {
            ServiceResponseRef::StreamOpened {
                lease_id: r.read_u64()?,
                max_chunk_bytes: r.read_u32()?,
            }
        }
        (ServiceKind::AudioPlayback, OP_AUDIO_WRITE)
        | (ServiceKind::ScopedStorage, OP_STORAGE_WRITE) => {
            ServiceResponseRef::BytesTransferred(r.read_u32()?)
        }
        (ServiceKind::MicStream, OP_MIC_READ) | (ServiceKind::ScopedStorage, OP_STORAGE_READ) => {
            ServiceResponseRef::DataChunk(r.read_len32_bytes_ref(SERVICE_IPC_MAX_PAYLOAD)?)
        }
        (ServiceKind::CameraLease, OP_CAM_ACQUIRE_LEASE) => {
            ServiceResponseRef::CameraLeaseAcquired {
                lease_id: r.read_u64()?,
                max_frame_bytes: r.read_u32()?,
            }
        }
        (ServiceKind::CameraLease, OP_CAM_ACQUIRE_FRAME) => {
            ServiceResponseRef::CameraFrameAcquired {
                frame_id: r.read_u64()?,
                seq: r.read_u64()?,
                width: r.read_u32()?,
                height: r.read_u32()?,
                bytes: r.read_len32_bytes_ref(SERVICE_IPC_MAX_PAYLOAD)?,
            }
        }
        (ServiceKind::TlsHttp, OP_TLS_HTTP_REQUEST) => ServiceResponseRef::TlsHttpResponse {
            status_code: r.read_u16()?,
            headers: r.read_headers_ref()?,
            body: r.read_len32_bytes_ref(SERVICE_IPC_MAX_PAYLOAD)?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_STAT) => ServiceResponseRef::StorageInfo {
            size: r.read_u64()?,
            capacity: r.read_u64()?,
            writable: r.read_bool()?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_NS_READ) => match r.read_u8()? {
            0 => ServiceResponseRef::StorageBlob(None),
            1 => ServiceResponseRef::StorageBlob(Some(
                r.read_len32_bytes_ref(SERVICE_IPC_MAX_PAYLOAD)?,
            )),
            _ => return Err(IpcCodecError::MalformedPayload),
        },
        (kind, op) => return Err(IpcCodecError::UnsupportedOp { kind, op }),
    };
    r.finish()?;
    Ok((hdr.req_id, hdr.kind, hdr.op, Ok(resp)))
}

/// Decodes and validates a kernel -> Ring-3 response frame.
pub fn decode_response_frame(
    raw: &[u8],
) -> Result<(u64, ServiceKind, u16, Result<ServiceResponse, i64>), IpcCodecError> {
    let (req_id, kind, op, outcome) = decode_response_ref(raw)?;
    Ok((req_id, kind, op, outcome.map(|r| r.materialize_owned())))
}

fn split_exact_payload(raw: &[u8], payload_len: u32) -> Result<&[u8], IpcCodecError> {
    let payload_len = payload_len as usize;
    let total = SERVICE_IPC_HEADER_LEN
        .checked_add(payload_len)
        .ok_or(IpcCodecError::PayloadTooLarge(payload_len))?;
    if raw.len() < total {
        return Err(IpcCodecError::TruncatedPayload);
    }
    if raw.len() > total {
        return Err(IpcCodecError::TrailingBytes);
    }
    Ok(&raw[SERVICE_IPC_HEADER_LEN..total])
}

const fn is_valid_op(kind: ServiceKind, op: u16) -> bool {
    matches!(
        (kind, op),
        (
            ServiceKind::Preferences,
            OP_PREFS_GET | OP_PREFS_SET | OP_PREFS_REMOVE | OP_PREFS_KEYS
        ) | (
            ServiceKind::AudioPlayback,
            OP_AUDIO_OPEN | OP_AUDIO_WRITE | OP_AUDIO_CLOSE
        ) | (
            ServiceKind::MicStream,
            OP_MIC_OPEN | OP_MIC_READ | OP_MIC_CLOSE
        ) | (
            ServiceKind::CameraLease,
            OP_CAM_ACQUIRE_LEASE
                | OP_CAM_ACQUIRE_FRAME
                | OP_CAM_RELEASE_FRAME
                | OP_CAM_RELEASE_LEASE
        ) | (ServiceKind::TlsHttp, OP_TLS_HTTP_REQUEST)
            | (
                ServiceKind::ScopedStorage,
                OP_STORAGE_STAT
                    | OP_STORAGE_READ
                    | OP_STORAGE_WRITE
                    | OP_STORAGE_TRUNCATE
                    | OP_STORAGE_NS_READ
                    | OP_STORAGE_NS_WRITE
                    | OP_STORAGE_NS_DELETE
                    | OP_STORAGE_NS_LIST
            )
    )
}

const fn response_ref_matches_op(
    kind: ServiceKind,
    op: u16,
    resp: &ServiceResponseRef<'_>,
) -> bool {
    matches!(
        (kind, op, resp),
        (
            ServiceKind::Preferences,
            OP_PREFS_GET,
            ServiceResponseRef::PreferencesValue(_)
        ) | (
            ServiceKind::Preferences,
            OP_PREFS_KEYS,
            ServiceResponseRef::PreferencesKeys(_)
        ) | (
            ServiceKind::Preferences,
            OP_PREFS_SET | OP_PREFS_REMOVE,
            ServiceResponseRef::Ack
        ) | (
            ServiceKind::AudioPlayback,
            OP_AUDIO_OPEN,
            ServiceResponseRef::StreamOpened { .. }
        ) | (
            ServiceKind::AudioPlayback,
            OP_AUDIO_WRITE,
            ServiceResponseRef::BytesTransferred(_)
        ) | (
            ServiceKind::AudioPlayback,
            OP_AUDIO_CLOSE,
            ServiceResponseRef::Ack
        ) | (
            ServiceKind::MicStream,
            OP_MIC_OPEN,
            ServiceResponseRef::StreamOpened { .. }
        ) | (
            ServiceKind::MicStream,
            OP_MIC_READ,
            ServiceResponseRef::DataChunk(_)
        ) | (
            ServiceKind::MicStream,
            OP_MIC_CLOSE,
            ServiceResponseRef::Ack
        ) | (
            ServiceKind::CameraLease,
            OP_CAM_ACQUIRE_LEASE,
            ServiceResponseRef::CameraLeaseAcquired { .. }
        ) | (
            ServiceKind::CameraLease,
            OP_CAM_ACQUIRE_FRAME,
            ServiceResponseRef::CameraFrameAcquired { .. }
        ) | (
            ServiceKind::CameraLease,
            OP_CAM_RELEASE_FRAME | OP_CAM_RELEASE_LEASE,
            ServiceResponseRef::Ack
        ) | (
            ServiceKind::TlsHttp,
            OP_TLS_HTTP_REQUEST,
            ServiceResponseRef::TlsHttpResponse { .. }
        ) | (
            ServiceKind::ScopedStorage,
            OP_STORAGE_STAT,
            ServiceResponseRef::StorageInfo { .. }
        ) | (
            ServiceKind::ScopedStorage,
            OP_STORAGE_READ,
            ServiceResponseRef::DataChunk(_)
        ) | (
            ServiceKind::ScopedStorage,
            OP_STORAGE_WRITE,
            ServiceResponseRef::BytesTransferred(_)
        ) | (
            ServiceKind::ScopedStorage,
            OP_STORAGE_TRUNCATE | OP_STORAGE_NS_WRITE | OP_STORAGE_NS_DELETE,
            ServiceResponseRef::Ack
        ) | (
            ServiceKind::ScopedStorage,
            OP_STORAGE_NS_READ,
            ServiceResponseRef::StorageBlob(_)
        ) | (
            ServiceKind::ScopedStorage,
            OP_STORAGE_NS_LIST,
            ServiceResponseRef::PreferencesKeys(_)
        )
    )
}

const fn response_matches_op(kind: ServiceKind, op: u16, resp: &ServiceResponse) -> bool {
    matches!(
        (kind, op, resp),
        (
            ServiceKind::Preferences,
            OP_PREFS_GET,
            ServiceResponse::PreferencesValue(_)
        ) | (
            ServiceKind::Preferences,
            OP_PREFS_KEYS,
            ServiceResponse::PreferencesKeys(_)
        ) | (
            ServiceKind::Preferences,
            OP_PREFS_SET | OP_PREFS_REMOVE,
            ServiceResponse::Ack
        ) | (
            ServiceKind::AudioPlayback,
            OP_AUDIO_OPEN,
            ServiceResponse::StreamOpened { .. }
        ) | (
            ServiceKind::AudioPlayback,
            OP_AUDIO_WRITE,
            ServiceResponse::BytesTransferred(_)
        ) | (
            ServiceKind::AudioPlayback,
            OP_AUDIO_CLOSE,
            ServiceResponse::Ack
        ) | (
            ServiceKind::MicStream,
            OP_MIC_OPEN,
            ServiceResponse::StreamOpened { .. }
        ) | (
            ServiceKind::MicStream,
            OP_MIC_READ,
            ServiceResponse::DataChunk(_)
        ) | (ServiceKind::MicStream, OP_MIC_CLOSE, ServiceResponse::Ack)
            | (
                ServiceKind::CameraLease,
                OP_CAM_ACQUIRE_LEASE,
                ServiceResponse::CameraLeaseAcquired { .. }
            )
            | (
                ServiceKind::CameraLease,
                OP_CAM_ACQUIRE_FRAME,
                ServiceResponse::CameraFrameAcquired { .. }
            )
            | (
                ServiceKind::CameraLease,
                OP_CAM_RELEASE_FRAME | OP_CAM_RELEASE_LEASE,
                ServiceResponse::Ack
            )
            | (
                ServiceKind::TlsHttp,
                OP_TLS_HTTP_REQUEST,
                ServiceResponse::TlsHttpResponse { .. }
            )
            | (
                ServiceKind::ScopedStorage,
                OP_STORAGE_STAT,
                ServiceResponse::StorageInfo { .. }
            )
            | (
                ServiceKind::ScopedStorage,
                OP_STORAGE_READ,
                ServiceResponse::DataChunk(_)
            )
            | (
                ServiceKind::ScopedStorage,
                OP_STORAGE_WRITE,
                ServiceResponse::BytesTransferred(_)
            )
            | (
                ServiceKind::ScopedStorage,
                OP_STORAGE_TRUNCATE | OP_STORAGE_NS_WRITE | OP_STORAGE_NS_DELETE,
                ServiceResponse::Ack
            )
            | (
                ServiceKind::ScopedStorage,
                OP_STORAGE_NS_READ,
                ServiceResponse::StorageBlob(_)
            )
            | (
                ServiceKind::ScopedStorage,
                OP_STORAGE_NS_LIST,
                ServiceResponse::PreferencesKeys(_)
            )
    )
}

/// Opaque non-zero capability grant identifier issued by [`ServiceBroker`].
///
/// For [`ServiceCapability::ScopedStorage`], the inner `u64` value also serves as
/// the opaque `handle_id` accepted by storage requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GrantId(pub u64);

/// Explicit revocable capability granted by the kernel to one Ring-3 process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServiceCapability {
    Preferences {
        namespace: String,
        max_bytes: usize,
        max_keys: usize,
        allow_write: bool,
    },
    AudioPlayback {
        max_streams: usize,
        max_chunk_bytes: usize,
        sample_rate_hz: u32,
        channels: u8,
    },
    MicStream {
        max_streams: usize,
        max_chunk_bytes: usize,
        buffer_capacity_bytes: usize,
    },
    CameraLease {
        device_id: u32,
        max_leases: usize,
        max_frame_bytes: usize,
        max_inflight_frames: usize,
    },
    TlsHttp {
        allowed_hosts: Vec<String>,
        max_request_bytes: usize,
        max_response_bytes: usize,
        allow_write_methods: bool,
    },
    ScopedStorage {
        capacity_bytes: usize,
        allow_write: bool,
        initial_data: Vec<u8>,
    },
    ScopedStorageNamespace {
        namespace: String,
        max_bytes: usize,
        max_keys: usize,
        allow_write: bool,
    },
}

/// Authorized outbound TLS HTTP request validated by [`ServiceBroker`] for lock-free async execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthorizedTlsHttp {
    pub req_id: u64,
    pub method: HttpMethod,
    pub host: String,
    pub port: u16,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub max_response_bytes: usize,
}

/// Single captured camera frame returned to an authorized [`ServiceCapability::CameraLease`] holder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraFrame {
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
}

/// Bounded TLS HTTP response returned by a [`ServiceProvider`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TlsHttpReply {
    pub status_code: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

/// Pluggable host/device backend invoked by [`ServiceBroker`] after capability checks pass.
pub trait ServiceProvider {
    fn on_audio_open(
        &mut self,
        _proc_id: u64,
        _lease_id: u64,
        _sample_rate_hz: u32,
        _channels: u8,
    ) -> Result<(), i64> {
        Ok(())
    }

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

    fn on_audio_close(&mut self, _proc_id: u64, _lease_id: u64) {}

    fn on_mic_open(&mut self, _proc_id: u64, _lease_id: u64) -> Result<(), i64> {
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

    fn on_mic_close(&mut self, _proc_id: u64, _lease_id: u64) {}

    fn on_camera_lease_acquired(
        &mut self,
        _proc_id: u64,
        _lease_id: u64,
        _device_id: u32,
    ) -> Result<(), i64> {
        Ok(())
    }

    fn on_camera_next_frame(
        &mut self,
        _proc_id: u64,
        _device_id: u32,
        _max_bytes: usize,
    ) -> Result<Option<CameraFrame>, i64> {
        Ok(None)
    }

    fn on_camera_frame_released(&mut self, _proc_id: u64, _lease_id: u64, _frame_id: u64) {}

    fn on_camera_lease_released(&mut self, _proc_id: u64, _lease_id: u64) {}

    #[allow(clippy::too_many_arguments)]
    fn on_tls_http(
        &mut self,
        _proc_id: u64,
        _method: HttpMethod,
        _host: &str,
        _port: u16,
        _path: &str,
        _headers: &[(String, String)],
        _body: &[u8],
    ) -> Result<TlsHttpReply, i64> {
        Err(EIO)
    }

    /// Borrowed variant of [`Self::on_tls_http`] allowing zero-allocation header inspection.
    #[allow(clippy::too_many_arguments)]
    fn on_tls_http_ref(
        &mut self,
        proc_id: u64,
        method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        headers: HttpHeadersRef<'_>,
        body: &[u8],
    ) -> Result<TlsHttpReply, i64> {
        if headers.is_empty() {
            self.on_tls_http(proc_id, method, host, port, path, &[], body)
        } else {
            let owned = headers.to_vec();
            self.on_tls_http(proc_id, method, host, port, path, &owned, body)
        }
    }

    /// Buffer-reusing variant of [`Self::on_tls_http_ref`] that writes status, headers, and body
    /// directly into caller-owned `reply_out` (preserving existing `headers`/`body` capacities)
    /// for zero steady-state heap allocations on mediated TLS HTTP IPC.
    #[allow(clippy::too_many_arguments)]
    fn on_tls_http_into(
        &mut self,
        proc_id: u64,
        method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        headers: HttpHeadersRef<'_>,
        body: &[u8],
        reply_out: &mut TlsHttpReply,
    ) -> Result<(), i64> {
        *reply_out = self.on_tls_http_ref(proc_id, method, host, port, path, headers, body)?;
        Ok(())
    }
}

/// Default provider used when callers drive [`ServiceBroker::dispatch_frame`] directly.
pub struct NoopServiceProvider;

impl ServiceProvider for NoopServiceProvider {}

/// Live leak-tracking and mediation counters exposed by [`ServiceBroker::telemetry`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BrokerTelemetry {
    pub active_grants: usize,
    pub active_audio_streams: usize,
    pub active_mic_streams: usize,
    pub active_camera_leases: usize,
    pub active_camera_frames: usize,
    pub active_storage_handles: usize,
    pub preferences_namespaces: usize,
    pub requests_handled: u64,
    pub unauthorized_attempts: u64,
    pub grants_issued: u64,
    pub grants_revoked: u64,
    pub audio_bytes_written: u64,
    pub mic_bytes_read: u64,
    pub camera_frames_leased: u64,
    pub camera_frames_released: u64,
}

/// Count of resources atomically reclaimed by [`ServiceBroker::revoke_grant`] or [`ServiceBroker::revoke_process`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RevocationSummary {
    pub grants_revoked: usize,
    pub audio_streams_closed: usize,
    pub mic_streams_closed: usize,
    pub camera_leases_closed: usize,
    pub camera_frames_reclaimed: usize,
    pub storage_handles_closed: usize,
}

#[derive(Clone, Debug)]
enum NormalizedCapability {
    Preferences {
        namespace: String,
        max_bytes: usize,
        max_keys: usize,
        allow_write: bool,
    },
    AudioPlayback {
        max_streams: usize,
        max_chunk_bytes: usize,
        sample_rate_hz: u32,
        channels: u8,
    },
    MicStream {
        max_streams: usize,
        max_chunk_bytes: usize,
        buffer_capacity_bytes: usize,
    },
    CameraLease {
        device_id: u32,
        max_leases: usize,
        max_frame_bytes: usize,
        max_inflight_frames: usize,
    },
    TlsHttp {
        allowed_hosts: Vec<String>,
        max_request_bytes: usize,
        max_response_bytes: usize,
        allow_write_methods: bool,
    },
    ScopedStorage,
    ScopedStorageNamespace {
        namespace: String,
        max_bytes: usize,
        max_keys: usize,
        allow_write: bool,
    },
}

impl NormalizedCapability {
    const fn kind(&self) -> ServiceKind {
        match self {
            Self::Preferences { .. } => ServiceKind::Preferences,
            Self::AudioPlayback { .. } => ServiceKind::AudioPlayback,
            Self::MicStream { .. } => ServiceKind::MicStream,
            Self::CameraLease { .. } => ServiceKind::CameraLease,
            Self::TlsHttp { .. } => ServiceKind::TlsHttp,
            Self::ScopedStorage | Self::ScopedStorageNamespace { .. } => ServiceKind::ScopedStorage,
        }
    }
}

#[derive(Clone, Debug)]
struct ActiveGrant {
    proc_id: u64,
    cap: NormalizedCapability,
}

#[derive(Default)]
struct ScopedPrefsNamespace {
    entries: BTreeMap<String, String>,
    total_bytes: usize,
}

#[derive(Default)]
struct ScopedBlobNamespace {
    entries: BTreeMap<String, Vec<u8>>,
    total_bytes: usize,
}

struct AudioStreamState {
    proc_id: u64,
    grant_id: u64,
    sample_rate_hz: u32,
    channels: u8,
    max_chunk_bytes: usize,
}

struct MicStreamState {
    proc_id: u64,
    grant_id: u64,
    max_chunk_bytes: usize,
    buffer_capacity_bytes: usize,
    buffer: MicBuffer,
}

struct CameraLeaseState {
    proc_id: u64,
    grant_id: u64,
    device_id: u32,
    max_frame_bytes: usize,
    max_inflight_frames: usize,
    inflight_frames: Vec<u64>,
    next_seq: u64,
}

struct ScopedStorageState {
    proc_id: u64,
    capacity_bytes: usize,
    allow_write: bool,
    data: Vec<u8>,
}

struct SortedSmallMap<K, V>(Vec<(K, V)>);

impl<K: Copy + Ord, V> SortedSmallMap<K, V> {
    const fn new() -> Self {
        Self(Vec::new())
    }

    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    fn find_index(&self, key: K) -> Result<usize, usize> {
        let entries = self.0.as_slice();
        if entries.len() <= 8 {
            for (i, &(k, _)) in entries.iter().enumerate() {
                match k.cmp(&key) {
                    core::cmp::Ordering::Equal => return Ok(i),
                    core::cmp::Ordering::Greater => return Err(i),
                    core::cmp::Ordering::Less => {}
                }
            }
            Err(entries.len())
        } else {
            entries.binary_search_by_key(&key, |&(k, _)| k)
        }
    }

    #[inline]
    fn get(&self, key: &K) -> Option<&V> {
        self.find_index(*key).ok().map(|i| &self.0[i].1)
    }

    #[inline]
    fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.find_index(*key).ok().map(|i| &mut self.0[i].1)
    }

    #[inline]
    fn insert(&mut self, key: K, value: V) -> Option<V> {
        if self.0.last().is_none_or(|&(last_k, _)| key > last_k) {
            self.0.push((key, value));
            return None;
        }
        match self.find_index(key) {
            Ok(i) => Some(core::mem::replace(&mut self.0[i].1, value)),
            Err(i) => {
                self.0.insert(i, (key, value));
                None
            }
        }
    }

    #[inline]
    fn remove(&mut self, key: &K) -> Option<V> {
        self.find_index(*key).ok().map(|i| self.0.remove(i).1)
    }

    #[inline]
    fn get_or_default_mut(&mut self, key: K) -> &mut V
    where
        V: Default,
    {
        if self.0.last().is_none_or(|&(last_k, _)| key > last_k) {
            self.0.push((key, V::default()));
            return &mut self.0.last_mut().expect("just pushed").1;
        }
        match self.find_index(key) {
            Ok(i) => &mut self.0[i].1,
            Err(i) => {
                self.0.insert(i, (key, V::default()));
                &mut self.0[i].1
            }
        }
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.0.iter().map(|(k, v)| (k, v))
    }

    #[inline]
    fn values(&self) -> impl Iterator<Item = &V> {
        self.0.iter().map(|(_, v)| v)
    }
}

/// Capability-scoped multi-process broker for Ring-3 `cranpose-services` IPC.
pub struct ServiceBroker {
    next_id: u64,
    grants: SortedSmallMap<u64, ActiveGrant>,
    proc_grants: SortedSmallMap<u64, Vec<u64>>,
    prefs_store: BTreeMap<String, ScopedPrefsNamespace>,
    audio_streams: SortedSmallMap<u64, AudioStreamState>,
    mic_streams: SortedSmallMap<u64, MicStreamState>,
    camera_leases: SortedSmallMap<u64, CameraLeaseState>,
    camera_feeds: SortedSmallMap<u32, VecDeque<CameraFrame>>,
    recycled_camera_bufs: Vec<Vec<u8>>,
    tls_reply_scratch: TlsHttpReply,
    storage_objects: SortedSmallMap<u64, ScopedStorageState>,
    storage_namespaces: BTreeMap<String, ScopedBlobNamespace>,
    requests_handled: u64,
    unauthorized_attempts: u64,
    grants_issued: u64,
    grants_revoked: u64,
    audio_bytes_written: u64,
    mic_bytes_read: u64,
    camera_frames_leased: u64,
    camera_frames_released: u64,
}

impl Default for ServiceBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl ServiceBroker {
    /// Creates an empty broker with zero active grants, streams, or leases.
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            grants: SortedSmallMap::new(),
            proc_grants: SortedSmallMap::new(),
            prefs_store: BTreeMap::new(),
            audio_streams: SortedSmallMap::new(),
            mic_streams: SortedSmallMap::new(),
            camera_leases: SortedSmallMap::new(),
            camera_feeds: SortedSmallMap::new(),
            recycled_camera_bufs: Vec::new(),
            tls_reply_scratch: TlsHttpReply {
                status_code: 0,
                headers: Vec::new(),
                body: Vec::new(),
            },
            storage_objects: SortedSmallMap::new(),
            storage_namespaces: BTreeMap::new(),
            requests_handled: 0,
            unauthorized_attempts: 0,
            grants_issued: 0,
            grants_revoked: 0,
            audio_bytes_written: 0,
            mic_bytes_read: 0,
            camera_frames_leased: 0,
            camera_frames_released: 0,
        }
    }

    fn alloc_id(&mut self) -> Result<u64, i64> {
        let id = self.next_id;
        self.next_id = self.next_id.checked_add(1).ok_or(ENOSPC)?;
        Ok(id)
    }

    /// Grants one validated, revocable capability to `proc_id`.
    pub fn grant(&mut self, proc_id: u64, cap: ServiceCapability) -> Result<GrantId, i64> {
        if proc_id == 0 {
            return Err(EINVAL);
        }
        let existing_count = self.proc_grants.get(&proc_id).map_or(0, Vec::len);
        if existing_count >= MAX_GRANTS_PER_PROCESS {
            return Err(ENOSPC);
        }

        let (normalized, initial_storage) = self.validate_capability(proc_id, cap)?;
        let id = self.alloc_id()?;

        if let Some(storage) = initial_storage {
            self.storage_objects.insert(id, storage);
        }
        self.grants.insert(
            id,
            ActiveGrant {
                proc_id,
                cap: normalized,
            },
        );
        self.proc_grants.get_or_default_mut(proc_id).push(id);
        self.grants_issued = self.grants_issued.saturating_add(1);
        Ok(GrantId(id))
    }

    fn validate_capability(
        &self,
        proc_id: u64,
        cap: ServiceCapability,
    ) -> Result<(NormalizedCapability, Option<ScopedStorageState>), i64> {
        match cap {
            ServiceCapability::Preferences {
                namespace,
                max_bytes,
                max_keys,
                allow_write,
            } => {
                if !is_valid_namespace(&namespace)
                    || max_bytes == 0
                    || max_bytes > MAX_PREFS_NAMESPACE_BYTES
                    || max_keys == 0
                    || max_keys > MAX_PREFS_NAMESPACE_KEYS
                {
                    return Err(EINVAL);
                }
                if !self.prefs_store.contains_key(&namespace)
                    && self.prefs_store.len() >= MAX_PREFS_NAMESPACES
                {
                    return Err(ENOSPC);
                }
                let duplicate = self.proc_grant_ids(proc_id).any(|gid| {
                    matches!(
                        self.grants.get(&gid).map(|g| &g.cap),
                        Some(NormalizedCapability::Preferences { namespace: ns, .. }) if ns == &namespace
                    )
                });
                if duplicate {
                    return Err(EEXIST);
                }
                Ok((
                    NormalizedCapability::Preferences {
                        namespace,
                        max_bytes,
                        max_keys,
                        allow_write,
                    },
                    None,
                ))
            }
            ServiceCapability::AudioPlayback {
                max_streams,
                max_chunk_bytes,
                sample_rate_hz,
                channels,
            } => {
                let valid_ch = matches!(channels, 1 | 2);
                let frame_bytes = usize::from(channels) * 2;
                if max_streams == 0
                    || max_streams > MAX_TOTAL_AUDIO_STREAMS
                    || !valid_ch
                    || !(8_000..=192_000).contains(&sample_rate_hz)
                    || max_chunk_bytes == 0
                    || max_chunk_bytes > MAX_AUDIO_CHUNK_BYTES
                    || !max_chunk_bytes.is_multiple_of(frame_bytes)
                {
                    return Err(EINVAL);
                }
                Ok((
                    NormalizedCapability::AudioPlayback {
                        max_streams,
                        max_chunk_bytes,
                        sample_rate_hz,
                        channels,
                    },
                    None,
                ))
            }
            ServiceCapability::MicStream {
                max_streams,
                max_chunk_bytes,
                buffer_capacity_bytes,
            } => {
                if max_streams == 0
                    || max_streams > MAX_TOTAL_MIC_STREAMS
                    || max_chunk_bytes == 0
                    || max_chunk_bytes > MAX_MIC_CHUNK_BYTES
                    || !max_chunk_bytes.is_multiple_of(2)
                    || buffer_capacity_bytes == 0
                    || buffer_capacity_bytes > MIC_CAPACITY_BYTES
                {
                    return Err(EINVAL);
                }
                Ok((
                    NormalizedCapability::MicStream {
                        max_streams,
                        max_chunk_bytes,
                        buffer_capacity_bytes,
                    },
                    None,
                ))
            }
            ServiceCapability::CameraLease {
                device_id,
                max_leases,
                max_frame_bytes,
                max_inflight_frames,
            } => {
                if max_leases == 0
                    || max_leases > MAX_TOTAL_CAMERA_LEASES
                    || max_frame_bytes == 0
                    || max_frame_bytes > MAX_CAMERA_FRAME_BYTES
                    || max_inflight_frames == 0
                {
                    return Err(EINVAL);
                }
                Ok((
                    NormalizedCapability::CameraLease {
                        device_id,
                        max_leases,
                        max_frame_bytes,
                        max_inflight_frames,
                    },
                    None,
                ))
            }
            ServiceCapability::TlsHttp {
                allowed_hosts,
                max_request_bytes,
                max_response_bytes,
                allow_write_methods,
            } => {
                if allowed_hosts.is_empty()
                    || max_request_bytes == 0
                    || max_request_bytes > MAX_HTTP_REQUEST_BYTES
                    || max_response_bytes == 0
                    || max_response_bytes > MAX_HTTP_RESPONSE_BYTES
                {
                    return Err(EINVAL);
                }
                let mut normalized_hosts = Vec::with_capacity(allowed_hosts.len());
                for host in &allowed_hosts {
                    let norm = normalize_and_validate_host(host).ok_or(EINVAL)?;
                    if !normalized_hosts.contains(&norm) {
                        normalized_hosts.push(norm);
                    }
                }
                Ok((
                    NormalizedCapability::TlsHttp {
                        allowed_hosts: normalized_hosts,
                        max_request_bytes,
                        max_response_bytes,
                        allow_write_methods,
                    },
                    None,
                ))
            }
            ServiceCapability::ScopedStorage {
                capacity_bytes,
                allow_write,
                initial_data,
            } => {
                if capacity_bytes == 0
                    || capacity_bytes > MAX_STORAGE_OBJECT_BYTES
                    || initial_data.len() > capacity_bytes
                {
                    return Err(EINVAL);
                }
                Ok((
                    NormalizedCapability::ScopedStorage,
                    Some(ScopedStorageState {
                        proc_id,
                        capacity_bytes,
                        allow_write,
                        data: initial_data,
                    }),
                ))
            }
            ServiceCapability::ScopedStorageNamespace {
                namespace,
                max_bytes,
                max_keys,
                allow_write,
            } => {
                if !is_valid_namespace(&namespace)
                    || max_bytes == 0
                    || max_bytes > MAX_STORAGE_NAMESPACE_BYTES
                    || max_keys == 0
                    || max_keys > MAX_STORAGE_NAMESPACE_KEYS
                {
                    return Err(EINVAL);
                }
                if !self.storage_namespaces.contains_key(&namespace)
                    && self.storage_namespaces.len() >= MAX_STORAGE_NAMESPACES
                {
                    return Err(ENOSPC);
                }
                let duplicate = self.proc_grant_ids(proc_id).any(|gid| {
                    matches!(
                        self.grants.get(&gid).map(|g| &g.cap),
                        Some(NormalizedCapability::ScopedStorageNamespace { namespace: ns, .. }) if ns == &namespace
                    )
                });
                if duplicate {
                    return Err(EEXIST);
                }
                Ok((
                    NormalizedCapability::ScopedStorageNamespace {
                        namespace,
                        max_bytes,
                        max_keys,
                        allow_write,
                    },
                    None,
                ))
            }
        }
    }

    fn proc_grant_ids(&self, proc_id: u64) -> impl Iterator<Item = u64> + '_ {
        self.proc_grants
            .get(&proc_id)
            .into_iter()
            .flat_map(|set| set.iter().copied())
    }

    /// Revokes one grant owned by `proc_id` and all derived streams, leases, and handles.
    pub fn revoke_grant(&mut self, proc_id: u64, grant_id: GrantId) -> RevocationSummary {
        let mut provider = NoopServiceProvider;
        self.revoke_grant_with(proc_id, grant_id, &mut provider)
    }

    /// Revokes one grant with explicit [`ServiceProvider`] teardown notifications.
    pub fn revoke_grant_with(
        &mut self,
        proc_id: u64,
        grant_id: GrantId,
        provider: &mut dyn ServiceProvider,
    ) -> RevocationSummary {
        if grant_id.0 == 0 {
            return RevocationSummary::default();
        }
        let Some(active) = self.grants.get(&grant_id.0) else {
            return RevocationSummary::default();
        };
        if active.proc_id != proc_id {
            return RevocationSummary::default();
        }
        let _ = self.grants.remove(&grant_id.0);
        if let Some(list) = self.proc_grants.get_mut(&proc_id) {
            if let Some(pos) = list.iter().position(|&id| id == grant_id.0) {
                list.swap_remove(pos);
            }
            if list.is_empty() {
                self.proc_grants.remove(&proc_id);
            }
        }
        self.grants_revoked = self.grants_revoked.saturating_add(1);
        let mut summary = RevocationSummary {
            grants_revoked: 1,
            ..Default::default()
        };
        self.reclaim_resources_matching(proc_id, Some(grant_id.0), &mut summary, provider);
        summary
    }

    /// Revokes every grant of `kind` owned by `proc_id` with [`NoopServiceProvider`].
    pub fn revoke_domain(&mut self, proc_id: u64, kind: ServiceKind) -> RevocationSummary {
        let mut provider = NoopServiceProvider;
        self.revoke_domain_with(proc_id, kind, &mut provider)
    }

    /// Revokes every grant of `kind` owned by `proc_id` and atomically reclaims all derived
    /// leases, streams, buffers, and handles while invoking `provider` teardown hooks.
    pub fn revoke_domain_with(
        &mut self,
        proc_id: u64,
        kind: ServiceKind,
        provider: &mut dyn ServiceProvider,
    ) -> RevocationSummary {
        let mut matching = [0u64; MAX_GRANTS_PER_PROCESS];
        let mut count = 0usize;
        for gid in self.proc_grant_ids(proc_id) {
            if self.grants.get(&gid).is_some_and(|g| g.cap.kind() == kind) && count < matching.len()
            {
                matching[count] = gid;
                count += 1;
            }
        }
        let mut total = RevocationSummary::default();
        for &gid in &matching[..count] {
            let sub = self.revoke_grant_with(proc_id, GrantId(gid), provider);
            total.grants_revoked += sub.grants_revoked;
            total.audio_streams_closed += sub.audio_streams_closed;
            total.mic_streams_closed += sub.mic_streams_closed;
            total.camera_leases_closed += sub.camera_leases_closed;
            total.camera_frames_reclaimed += sub.camera_frames_reclaimed;
            total.storage_handles_closed += sub.storage_handles_closed;
        }
        total
    }

    /// Returns `true` when at least one Ring-3 process holds an active microphone stream lease.
    pub fn has_active_mic_capture(&self) -> bool {
        !self.mic_streams.is_empty()
    }

    /// Returns all active microphone lease IDs owned by `proc_id`.
    pub fn active_mic_leases_for_proc(&self, proc_id: u64) -> Vec<u64> {
        let mut out = Vec::new();
        for (&id, s) in self.mic_streams.iter() {
            if s.proc_id == proc_id {
                out.push(id);
            }
        }
        out
    }

    /// Pushes captured S16LE microphone PCM to every active microphone stream owned by `proc_id`,
    /// returning the number of streams fed (0 when none are open or after revocation).
    pub fn push_mic_pcm_for_proc(&mut self, proc_id: u64, pcm: &[u8]) -> usize {
        let mut fed = 0usize;
        for (_, stream) in self.mic_streams.0.iter_mut() {
            if stream.proc_id == proc_id {
                push_bounded_mic(&mut stream.buffer, stream.buffer_capacity_bytes, pcm);
                fed += 1;
            }
        }
        fed
    }

    /// Returns the number of populated scoped-storage binary namespaces.
    pub fn storage_namespace_count(&self) -> usize {
        self.storage_namespaces.len()
    }

    /// Validates an encoded `TlsHttp` request against `proc_id`'s grants without invoking network
    /// I/O, returning `Ok(Some(AuthorizedTlsHttp))` when authorized or `Ok(None)` when `raw` is
    /// not a `TlsHttp` frame, or `Err(Result<Vec<u8>, IpcCodecError>)` on codec/policy denial.
    pub fn prepare_external_tls_http(
        &mut self,
        proc_id: u64,
        raw: &[u8],
    ) -> Result<Option<AuthorizedTlsHttp>, Result<Vec<u8>, IpcCodecError>> {
        let (req_id, req) = match decode_request_ref(raw) {
            Ok(v) => v,
            Err(err) => return Err(Err(err)),
        };
        let ServiceRequestRef::TlsHttpRequest {
            method,
            host,
            port,
            path,
            headers,
            body,
        } = req
        else {
            return Ok(None);
        };
        if proc_id == 0 {
            self.unauthorized_attempts = self.unauthorized_attempts.saturating_add(1);
            return Err(encode_response_frame(
                req_id,
                ServiceKind::TlsHttp,
                OP_TLS_HTTP_REQUEST,
                &Err(EACCES),
            ));
        }
        let mut host_buf = [0u8; MAX_HTTP_HOST_LEN];
        match self.authorize_tls_http_request(
            proc_id,
            method,
            host,
            port,
            path,
            None,
            headers,
            body,
            usize::MAX,
            &mut host_buf,
        ) {
            Ok((norm_host_len, max_response_bytes)) => {
                let norm_host = match core::str::from_utf8(&host_buf[..norm_host_len]) {
                    Ok(h) => String::from(h),
                    Err(_) => {
                        return Err(encode_response_frame(
                            req_id,
                            ServiceKind::TlsHttp,
                            OP_TLS_HTTP_REQUEST,
                            &Err(EINVAL),
                        ));
                    }
                };
                Ok(Some(AuthorizedTlsHttp {
                    req_id,
                    method,
                    host: norm_host,
                    port,
                    path: String::from(path),
                    headers: headers.to_vec(),
                    body: body.to_vec(),
                    max_response_bytes,
                }))
            }
            Err(DispatchIntoErr::Errno(e)) => {
                if e == EACCES {
                    self.unauthorized_attempts = self.unauthorized_attempts.saturating_add(1);
                }
                Err(encode_response_frame(
                    req_id,
                    ServiceKind::TlsHttp,
                    OP_TLS_HTTP_REQUEST,
                    &Err(e),
                ))
            }
            Err(DispatchIntoErr::Ipc(err)) => Err(Err(err)),
        }
    }

    /// Finalizes and encodes a completed external [`AuthorizedTlsHttp`] reply with strict header
    /// and response-size validation.
    pub fn finish_external_tls_http(
        &mut self,
        req_id: u64,
        max_response_bytes: usize,
        outcome: Result<TlsHttpReply, i64>,
    ) -> Result<Vec<u8>, IpcCodecError> {
        let final_res = match outcome {
            Ok(reply) => match validate_tls_reply(&reply, max_response_bytes) {
                Ok(()) => {
                    self.requests_handled = self.requests_handled.saturating_add(1);
                    Ok(ServiceResponse::TlsHttpResponse {
                        status_code: reply.status_code,
                        headers: reply.headers,
                        body: reply.body,
                    })
                }
                Err(DispatchIntoErr::Errno(e)) => Err(e),
                Err(DispatchIntoErr::Ipc(err)) => return Err(err),
            },
            Err(e) => {
                if e == EACCES {
                    self.unauthorized_attempts = self.unauthorized_attempts.saturating_add(1);
                }
                Err(e)
            }
        };
        encode_response_frame(
            req_id,
            ServiceKind::TlsHttp,
            OP_TLS_HTTP_REQUEST,
            &final_res,
        )
    }

    /// Atomically revokes every grant, stream lease, camera lease, frame lease, and storage handle
    /// belonging to `proc_id` on exit, fault, cancellation, or timeout.
    pub fn revoke_process(&mut self, proc_id: u64) -> RevocationSummary {
        let mut provider = NoopServiceProvider;
        self.revoke_process_with(proc_id, &mut provider)
    }

    /// Atomically revokes every resource belonging to `proc_id`, invoking `provider` cleanup hooks.
    pub fn revoke_process_with(
        &mut self,
        proc_id: u64,
        provider: &mut dyn ServiceProvider,
    ) -> RevocationSummary {
        let mut summary = RevocationSummary::default();
        let Some(grant_ids) = self.proc_grants.remove(&proc_id) else {
            return summary;
        };
        for &gid in &grant_ids {
            if self.grants.remove(&gid).is_some() {
                summary.grants_revoked += 1;
                self.grants_revoked = self.grants_revoked.saturating_add(1);
            }
        }
        self.reclaim_resources_matching(proc_id, None, &mut summary, provider);
        for &gid in &grant_ids {
            if self.storage_objects.remove(&gid).is_some() {
                summary.storage_handles_closed += 1;
            }
        }
        summary
    }

    fn reclaim_resources_matching(
        &mut self,
        proc_id: u64,
        only_grant_id: Option<u64>,
        summary: &mut RevocationSummary,
        provider: &mut dyn ServiceProvider,
    ) {
        if !self.audio_streams.is_empty() {
            let mut audio_ids = [0u64; MAX_TOTAL_AUDIO_STREAMS];
            let mut count = 0usize;
            for (&id, s) in self.audio_streams.iter() {
                let matches =
                    s.proc_id == proc_id && only_grant_id.is_none_or(|gid| s.grant_id == gid);
                if matches && count < audio_ids.len() {
                    audio_ids[count] = id;
                    count += 1;
                }
            }
            for &lease_id in &audio_ids[..count] {
                if self.audio_streams.remove(&lease_id).is_some() {
                    summary.audio_streams_closed += 1;
                    provider.on_audio_close(proc_id, lease_id);
                }
            }
        }

        if !self.mic_streams.is_empty() {
            let mut mic_ids = [0u64; MAX_TOTAL_MIC_STREAMS];
            let mut count = 0usize;
            for (&id, s) in self.mic_streams.iter() {
                let matches =
                    s.proc_id == proc_id && only_grant_id.is_none_or(|gid| s.grant_id == gid);
                if matches && count < mic_ids.len() {
                    mic_ids[count] = id;
                    count += 1;
                }
            }
            for &lease_id in &mic_ids[..count] {
                if let Some(mut stream) = self.mic_streams.remove(&lease_id) {
                    stream.buffer.clear();
                    summary.mic_streams_closed += 1;
                    provider.on_mic_close(proc_id, lease_id);
                }
            }
        }

        if !self.camera_leases.is_empty() {
            let mut cam_ids = [0u64; MAX_TOTAL_CAMERA_LEASES];
            let mut count = 0usize;
            for (&id, s) in self.camera_leases.iter() {
                let matches =
                    s.proc_id == proc_id && only_grant_id.is_none_or(|gid| s.grant_id == gid);
                if matches && count < cam_ids.len() {
                    cam_ids[count] = id;
                    count += 1;
                }
            }
            for &lease_id in &cam_ids[..count] {
                if let Some(lease) = self.camera_leases.remove(&lease_id) {
                    summary.camera_leases_closed += 1;
                    for frame_id in lease.inflight_frames {
                        summary.camera_frames_reclaimed += 1;
                        self.camera_frames_released = self.camera_frames_released.saturating_add(1);
                        provider.on_camera_frame_released(proc_id, lease_id, frame_id);
                    }
                    provider.on_camera_lease_released(proc_id, lease_id);
                }
            }
        }

        if let Some(gid) = only_grant_id
            && self.storage_objects.remove(&gid).is_some()
        {
            summary.storage_handles_closed += 1;
        }
    }

    /// Pushes host/hardware captured S16LE audio into an active [`ServiceKind::MicStream`] lease.
    pub fn push_mic_pcm(&mut self, lease_id: u64, pcm: &[u8]) -> Result<(), i64> {
        let Some(stream) = self.mic_streams.get_mut(&lease_id) else {
            return Err(EACCES);
        };
        push_bounded_mic(&mut stream.buffer, stream.buffer_capacity_bytes, pcm);
        Ok(())
    }

    /// Enqueues a host/driver captured camera frame for `device_id`.
    pub fn enqueue_camera_frame(&mut self, device_id: u32, frame: CameraFrame) -> Result<(), i64> {
        if frame.width == 0 || frame.height == 0 || frame.bytes.len() > MAX_CAMERA_FRAME_BYTES {
            return Err(EINVAL);
        }
        self.push_camera_frame_queued(device_id, frame);
        Ok(())
    }

    /// Enqueues captured camera bytes for `device_id` reusing internal pooled buffers with zero
    /// steady-state heap allocations once buffers have warmed.
    pub fn enqueue_camera_frame_slice(
        &mut self,
        device_id: u32,
        width: u32,
        height: u32,
        bytes: &[u8],
    ) -> Result<(), i64> {
        if width == 0 || height == 0 || bytes.len() > MAX_CAMERA_FRAME_BYTES {
            return Err(EINVAL);
        }
        let mut buf = self
            .recycled_camera_bufs
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(bytes.len()));
        buf.clear();
        buf.extend_from_slice(bytes);
        self.push_camera_frame_queued(
            device_id,
            CameraFrame {
                width,
                height,
                bytes: buf,
            },
        );
        Ok(())
    }

    fn push_camera_frame_queued(&mut self, device_id: u32, frame: CameraFrame) {
        let recycled = &mut self.recycled_camera_bufs;
        let queue = self.camera_feeds.get_or_default_mut(device_id);
        while queue.len() >= MAX_QUEUED_CAMERA_FRAMES_PER_DEVICE {
            if let Some(dropped) = queue.pop_front() {
                Self::recycle_camera_buf_into(recycled, dropped.bytes);
            }
        }
        queue.push_back(frame);
    }

    fn recycle_camera_buf_into(pool: &mut Vec<Vec<u8>>, mut buf: Vec<u8>) {
        if pool.len() < MAX_QUEUED_CAMERA_FRAMES_PER_DEVICE && buf.capacity() > 0 {
            buf.clear();
            pool.push(buf);
        }
    }

    fn recycle_camera_buf(&mut self, buf: Vec<u8>) {
        Self::recycle_camera_buf_into(&mut self.recycled_camera_bufs, buf);
    }

    /// Returns committed bytes inside a granted [`ServiceKind::ScopedStorage`] handle owned by `proc_id`.
    pub fn storage_snapshot(&self, proc_id: u64, handle_id: u64) -> Option<&[u8]> {
        self.storage_objects
            .get(&handle_id)
            .filter(|s| s.proc_id == proc_id)
            .map(|s| s.data.as_slice())
    }

    /// Returns a point-in-time snapshot of live capabilities, leases, and mediation counters.
    pub fn telemetry(&self) -> BrokerTelemetry {
        let active_camera_frames = self
            .camera_leases
            .values()
            .map(|l| l.inflight_frames.len())
            .sum();
        BrokerTelemetry {
            active_grants: self.grants.len(),
            active_audio_streams: self.audio_streams.len(),
            active_mic_streams: self.mic_streams.len(),
            active_camera_leases: self.camera_leases.len(),
            active_camera_frames,
            active_storage_handles: self.storage_objects.len(),
            preferences_namespaces: self.prefs_store.len(),
            requests_handled: self.requests_handled,
            unauthorized_attempts: self.unauthorized_attempts,
            grants_issued: self.grants_issued,
            grants_revoked: self.grants_revoked,
            audio_bytes_written: self.audio_bytes_written,
            mic_bytes_read: self.mic_bytes_read,
            camera_frames_leased: self.camera_frames_leased,
            camera_frames_released: self.camera_frames_released,
        }
    }

    /// Decodes a framed Ring-3 request and executes it against [`NoopServiceProvider`].
    ///
    /// Version mismatches, malformed headers, truncated/trailing payloads, and oversized lengths
    /// fail closed with `Err(IpcCodecError)` BEFORE any broker state is mutated.
    pub fn dispatch_frame(&mut self, proc_id: u64, raw: &[u8]) -> Result<Vec<u8>, IpcCodecError> {
        let mut provider = NoopServiceProvider;
        self.dispatch_frame_with(proc_id, raw, &mut provider)
    }

    /// Decodes a framed Ring-3 request and executes it against `provider`.
    pub fn dispatch_frame_with(
        &mut self,
        proc_id: u64,
        raw: &[u8],
        provider: &mut dyn ServiceProvider,
    ) -> Result<Vec<u8>, IpcCodecError> {
        let (req_id, req) = decode_request_ref(raw)?;
        let kind = req.kind();
        let op = req.op();
        let result = self.execute_ref_with(proc_id, &req, None, provider);
        encode_response_frame(req_id, kind, op, &result)
    }

    /// Decodes a framed Ring-3 request and writes the reply into a reusable `Vec<u8>` using
    /// [`NoopServiceProvider`], performing zero steady-state allocations once `out` is warmed.
    pub fn dispatch_frame_vec_into(
        &mut self,
        proc_id: u64,
        raw: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), IpcCodecError> {
        let mut provider = NoopServiceProvider;
        self.dispatch_frame_vec_into_with(proc_id, raw, &mut provider, out)
    }

    /// Decodes a framed Ring-3 request, executes it against `provider`, and writes the reply into
    /// a reusable `Vec<u8>` with zero steady-state heap allocations on non-HTTP fast paths.
    pub fn dispatch_frame_vec_into_with(
        &mut self,
        proc_id: u64,
        raw: &[u8],
        provider: &mut dyn ServiceProvider,
        out: &mut Vec<u8>,
    ) -> Result<(), IpcCodecError> {
        let (req_id, req) = decode_request_ref(raw)?;
        let kind = req.kind();
        let op = req.op();
        if proc_id == 0 {
            self.unauthorized_attempts = self.unauthorized_attempts.saturating_add(1);
            return encode_response_ref_vec_into(req_id, kind, op, &Err(EACCES), out);
        }

        let encode_err =
            |broker: &mut Self, err: i64, out: &mut Vec<u8>| -> Result<(), IpcCodecError> {
                if err == EACCES {
                    broker.unauthorized_attempts = broker.unauthorized_attempts.saturating_add(1);
                }
                encode_response_ref_vec_into(req_id, kind, op, &Err(err), out)
            };

        let encode_scalar_ok = |broker: &mut Self,
                                resp: ServiceResponseRef<'_>,
                                out: &mut Vec<u8>|
         -> Result<(), IpcCodecError> {
            encode_response_ref_vec_into(req_id, kind, op, &Ok(resp), out)?;
            broker.requests_handled = broker.requests_handled.saturating_add(1);
            Ok(())
        };

        match req {
            ServiceRequestRef::PreferencesGet { namespace, key } => {
                match self.lookup_prefs_val(proc_id, namespace, key) {
                    Ok(val) => {
                        let res = encode_response_ref_vec_into(
                            req_id,
                            kind,
                            op,
                            &Ok(ServiceResponseRef::PreferencesValue(val)),
                            out,
                        );
                        if res.is_ok() {
                            self.requests_handled = self.requests_handled.saturating_add(1);
                        }
                        res
                    }
                    Err(e) => encode_err(self, e, out),
                }
            }
            ServiceRequestRef::PreferencesKeys { namespace } => {
                if let Err(e) = self.find_prefs_grant(proc_id, namespace) {
                    return encode_err(self, e, out);
                }
                let mut sink = VecRefSink(out);
                let header = ServiceIpcHeader {
                    magic: CRANOS_ABI_IPC_MAGIC,
                    version: CRANOS_ABI_IPC_VERSION,
                    kind,
                    op,
                    flags: SERVICE_IPC_FLAG_RESPONSE,
                    reserved: 0,
                    req_id,
                    status: 0,
                    payload_len: 0,
                };
                if let Err(err) = encode_frame_into_sink(&mut sink, header, |s| {
                    match self.prefs_store.get(namespace) {
                        Some(ns) => {
                            if ns.entries.len() > MAX_PREFS_NAMESPACE_KEYS {
                                return Err(IpcCodecError::PayloadTooLarge(ns.entries.len()));
                            }
                            s.write_u32(ns.entries.len() as u32)?;
                            for key in ns.entries.keys() {
                                s.write_len16_str(key)?;
                            }
                            Ok(())
                        }
                        None => s.write_u32(0),
                    }
                }) {
                    sink.0.clear();
                    return Err(err);
                }
                self.requests_handled = self.requests_handled.saturating_add(1);
                Ok(())
            }
            ServiceRequestRef::PreferencesSet {
                namespace,
                key,
                value,
            } => match self.exec_prefs_set(proc_id, namespace, key, value) {
                Ok(_) => encode_scalar_ok(self, ServiceResponseRef::Ack, out),
                Err(e) => encode_err(self, e, out),
            },
            ServiceRequestRef::PreferencesRemove { namespace, key } => {
                match self.exec_prefs_remove(proc_id, namespace, key) {
                    Ok(_) => encode_scalar_ok(self, ServiceResponseRef::Ack, out),
                    Err(e) => encode_err(self, e, out),
                }
            }
            ServiceRequestRef::AudioOpenStream {
                sample_rate_hz,
                channels,
            } => {
                match self.exec_audio_open_checked(
                    proc_id,
                    sample_rate_hz,
                    channels,
                    provider,
                    usize::MAX,
                ) {
                    Ok(resp) => encode_scalar_ok(self, resp, out),
                    Err(DispatchIntoErr::Errno(e)) => encode_err(self, e, out),
                    Err(DispatchIntoErr::Ipc(err)) => {
                        out.clear();
                        Err(err)
                    }
                }
            }
            ServiceRequestRef::AudioWritePcm { lease_id, pcm } => {
                match self.exec_audio_write_checked(proc_id, lease_id, pcm, provider, usize::MAX) {
                    Ok(resp) => encode_scalar_ok(self, resp, out),
                    Err(DispatchIntoErr::Errno(e)) => encode_err(self, e, out),
                    Err(DispatchIntoErr::Ipc(err)) => {
                        out.clear();
                        Err(err)
                    }
                }
            }
            ServiceRequestRef::AudioCloseStream { lease_id } => {
                match self.exec_audio_close(proc_id, lease_id, provider) {
                    Ok(_) => encode_scalar_ok(self, ServiceResponseRef::Ack, out),
                    Err(e) => encode_err(self, e, out),
                }
            }
            ServiceRequestRef::MicOpenStream => {
                match self.exec_mic_open_checked(proc_id, provider, usize::MAX) {
                    Ok(resp) => encode_scalar_ok(self, resp, out),
                    Err(DispatchIntoErr::Errno(e)) => encode_err(self, e, out),
                    Err(DispatchIntoErr::Ipc(err)) => {
                        out.clear();
                        Err(err)
                    }
                }
            }
            ServiceRequestRef::MicReadPcm {
                lease_id,
                max_bytes,
            } => {
                let avail =
                    match self.prepare_mic_read(proc_id, lease_id, max_bytes, provider, usize::MAX)
                    {
                        Ok(a) => a,
                        Err(DispatchIntoErr::Errno(e)) => return encode_err(self, e, out),
                        Err(DispatchIntoErr::Ipc(err)) => {
                            out.clear();
                            return Err(err);
                        }
                    };
                const MIN_DATA_CHUNK_LEN: usize = SERVICE_IPC_HEADER_LEN + 4;
                let needed = MIN_DATA_CHUNK_LEN + avail;
                if needed > SERVICE_IPC_MAX_FRAME {
                    out.clear();
                    return Err(IpcCodecError::PayloadTooLarge(
                        needed - SERVICE_IPC_HEADER_LEN,
                    ));
                }
                out.resize(needed, 0);
                let Some(stream) = self.mic_streams.get_mut(&lease_id) else {
                    return encode_err(self, EACCES, out);
                };
                let n = stream
                    .buffer
                    .read_pcm(&mut out[MIN_DATA_CHUNK_LEN..MIN_DATA_CHUNK_LEN + avail]);
                let frame_len = MIN_DATA_CHUNK_LEN + n;
                let header = ServiceIpcHeader {
                    magic: CRANOS_ABI_IPC_MAGIC,
                    version: CRANOS_ABI_IPC_VERSION,
                    kind,
                    op,
                    flags: SERVICE_IPC_FLAG_RESPONSE,
                    reserved: 0,
                    req_id,
                    status: 0,
                    payload_len: (4 + n) as u32,
                };
                out[..SERVICE_IPC_HEADER_LEN].copy_from_slice(&header.encode());
                out[SERVICE_IPC_HEADER_LEN..MIN_DATA_CHUNK_LEN]
                    .copy_from_slice(&(n as u32).to_le_bytes());
                out.truncate(frame_len);
                self.mic_bytes_read = self.mic_bytes_read.saturating_add(n as u64);
                self.requests_handled = self.requests_handled.saturating_add(1);
                Ok(())
            }
            ServiceRequestRef::MicCloseStream { lease_id } => {
                match self.exec_mic_close(proc_id, lease_id, provider) {
                    Ok(_) => encode_scalar_ok(self, ServiceResponseRef::Ack, out),
                    Err(e) => encode_err(self, e, out),
                }
            }
            ServiceRequestRef::CameraAcquireLease { device_id } => {
                match self.exec_camera_acquire_lease_checked(
                    proc_id,
                    device_id,
                    provider,
                    usize::MAX,
                ) {
                    Ok(resp) => encode_scalar_ok(self, resp, out),
                    Err(DispatchIntoErr::Errno(e)) => encode_err(self, e, out),
                    Err(DispatchIntoErr::Ipc(err)) => {
                        out.clear();
                        Err(err)
                    }
                }
            }
            ServiceRequestRef::CameraAcquireFrame { lease_id } => {
                match self.exec_camera_acquire_frame_checked(
                    proc_id,
                    lease_id,
                    provider,
                    usize::MAX,
                ) {
                    Ok((frame_id, seq, frame, from_feed)) => {
                        let res = encode_response_ref_vec_into(
                            req_id,
                            kind,
                            op,
                            &Ok(ServiceResponseRef::CameraFrameAcquired {
                                frame_id,
                                seq,
                                width: frame.width,
                                height: frame.height,
                                bytes: &frame.bytes,
                            }),
                            out,
                        );
                        if from_feed {
                            self.recycle_camera_buf(frame.bytes);
                        }
                        if res.is_ok() {
                            self.requests_handled = self.requests_handled.saturating_add(1);
                        }
                        res
                    }
                    Err(DispatchIntoErr::Errno(e)) => encode_err(self, e, out),
                    Err(DispatchIntoErr::Ipc(err)) => {
                        out.clear();
                        Err(err)
                    }
                }
            }
            ServiceRequestRef::CameraReleaseFrame { lease_id, frame_id } => {
                match self.exec_camera_release_frame(proc_id, lease_id, frame_id, provider) {
                    Ok(_) => encode_scalar_ok(self, ServiceResponseRef::Ack, out),
                    Err(e) => encode_err(self, e, out),
                }
            }
            ServiceRequestRef::CameraReleaseLease { lease_id } => {
                match self.exec_camera_release_lease(proc_id, lease_id, provider) {
                    Ok(_) => encode_scalar_ok(self, ServiceResponseRef::Ack, out),
                    Err(e) => encode_err(self, e, out),
                }
            }
            ServiceRequestRef::TlsHttpRequest {
                method,
                host,
                port,
                path,
                headers,
                body,
            } => {
                match self.exec_tls_http_into(
                    proc_id,
                    method,
                    host,
                    port,
                    path,
                    headers,
                    body,
                    provider,
                    usize::MAX,
                ) {
                    Ok(()) => {
                        let cap = encoded_tls_reply_len(&self.tls_reply_scratch)?;
                        out.clear();
                        out.reserve(cap);
                        let mut sink = VecRefSink(out);
                        let header = ServiceIpcHeader {
                            magic: CRANOS_ABI_IPC_MAGIC,
                            version: CRANOS_ABI_IPC_VERSION,
                            kind,
                            op,
                            flags: SERVICE_IPC_FLAG_RESPONSE,
                            reserved: 0,
                            req_id,
                            status: 0,
                            payload_len: 0,
                        };
                        if let Err(err) = encode_frame_into_sink(&mut sink, header, |s| {
                            s.write_u16(self.tls_reply_scratch.status_code)?;
                            s.write_headers(&self.tls_reply_scratch.headers)?;
                            s.write_len32_bytes(&self.tls_reply_scratch.body)
                        }) {
                            sink.0.clear();
                            return Err(err);
                        }
                        self.requests_handled = self.requests_handled.saturating_add(1);
                        Ok(())
                    }
                    Err(DispatchIntoErr::Ipc(err)) => {
                        out.clear();
                        Err(err)
                    }
                    Err(DispatchIntoErr::Errno(e)) => encode_err(self, e, out),
                }
            }
            ServiceRequestRef::StorageStat { handle_id } => {
                match self.exec_storage_stat_ref(proc_id, handle_id) {
                    Ok(resp) => encode_scalar_ok(self, resp, out),
                    Err(e) => encode_err(self, e, out),
                }
            }
            ServiceRequestRef::StorageRead {
                handle_id,
                offset,
                len,
            } => match self.lookup_storage_slice(proc_id, handle_id, offset, len) {
                Ok(slice) => {
                    let res = encode_response_ref_vec_into(
                        req_id,
                        kind,
                        op,
                        &Ok(ServiceResponseRef::DataChunk(slice)),
                        out,
                    );
                    if res.is_ok() {
                        self.requests_handled = self.requests_handled.saturating_add(1);
                    }
                    res
                }
                Err(e) => encode_err(self, e, out),
            },
            ServiceRequestRef::StorageWrite {
                handle_id,
                offset,
                data,
            } => {
                match self.exec_storage_write_checked(proc_id, handle_id, offset, data, usize::MAX)
                {
                    Ok(resp) => encode_scalar_ok(self, resp, out),
                    Err(DispatchIntoErr::Errno(e)) => encode_err(self, e, out),
                    Err(DispatchIntoErr::Ipc(err)) => {
                        out.clear();
                        Err(err)
                    }
                }
            }
            ServiceRequestRef::StorageTruncate { handle_id, new_len } => {
                match self.exec_storage_truncate(proc_id, handle_id, new_len) {
                    Ok(_) => encode_scalar_ok(self, ServiceResponseRef::Ack, out),
                    Err(e) => encode_err(self, e, out),
                }
            }
            ServiceRequestRef::StorageNsRead { namespace, key } => {
                match self.lookup_storage_ns_val(proc_id, namespace, key) {
                    Ok(val) => {
                        let res = encode_response_ref_vec_into(
                            req_id,
                            kind,
                            op,
                            &Ok(ServiceResponseRef::StorageBlob(val)),
                            out,
                        );
                        if res.is_ok() {
                            self.requests_handled = self.requests_handled.saturating_add(1);
                        }
                        res
                    }
                    Err(e) => encode_err(self, e, out),
                }
            }
            ServiceRequestRef::StorageNsWrite {
                namespace,
                key,
                data,
            } => match self.exec_storage_ns_write(proc_id, namespace, key, data) {
                Ok(_) => encode_scalar_ok(self, ServiceResponseRef::Ack, out),
                Err(e) => encode_err(self, e, out),
            },
            ServiceRequestRef::StorageNsDelete { namespace, key } => {
                match self.exec_storage_ns_delete(proc_id, namespace, key) {
                    Ok(_) => encode_scalar_ok(self, ServiceResponseRef::Ack, out),
                    Err(e) => encode_err(self, e, out),
                }
            }
            ServiceRequestRef::StorageNsList { namespace } => {
                if let Err(e) = self.find_storage_ns_grant(proc_id, namespace) {
                    return encode_err(self, e, out);
                }
                let mut sink = VecRefSink(out);
                let header = ServiceIpcHeader {
                    magic: CRANOS_ABI_IPC_MAGIC,
                    version: CRANOS_ABI_IPC_VERSION,
                    kind,
                    op,
                    flags: SERVICE_IPC_FLAG_RESPONSE,
                    reserved: 0,
                    req_id,
                    status: 0,
                    payload_len: 0,
                };
                if let Err(err) = encode_frame_into_sink(&mut sink, header, |s| {
                    match self.storage_namespaces.get(namespace) {
                        Some(ns) => {
                            if ns.entries.len() > MAX_STORAGE_NAMESPACE_KEYS {
                                return Err(IpcCodecError::PayloadTooLarge(ns.entries.len()));
                            }
                            s.write_u32(ns.entries.len() as u32)?;
                            for key in ns.entries.keys() {
                                s.write_len16_str(key)?;
                            }
                            Ok(())
                        }
                        None => s.write_u32(0),
                    }
                }) {
                    sink.0.clear();
                    return Err(err);
                }
                self.requests_handled = self.requests_handled.saturating_add(1);
                Ok(())
            }
        }
    }

    /// Decodes a framed Ring-3 request and encodes the reply directly into caller scratch `out`
    /// with zero heap allocations on steady-state fast paths.
    pub fn dispatch_frame_into(
        &mut self,
        proc_id: u64,
        raw: &[u8],
        out: &mut [u8],
    ) -> Result<usize, IpcCodecError> {
        let mut provider = NoopServiceProvider;
        self.dispatch_frame_into_with(proc_id, raw, &mut provider, out)
    }

    /// Decodes a framed Ring-3 request and executes it against `provider`, writing the serialized
    /// response frame directly into `out` without allocating response buffers.
    pub fn dispatch_frame_into_with(
        &mut self,
        proc_id: u64,
        raw: &[u8],
        provider: &mut dyn ServiceProvider,
        out: &mut [u8],
    ) -> Result<usize, IpcCodecError> {
        let (req_id, req) = decode_request_ref(raw)?;
        if out.len() < SERVICE_IPC_HEADER_LEN {
            return Err(IpcCodecError::OutputBufferTooSmall {
                needed: SERVICE_IPC_HEADER_LEN,
                available: out.len(),
            });
        }
        let kind = req.kind();
        let op = req.op();

        if proc_id == 0 {
            return self.encode_dispatch_err(req_id, kind, op, EACCES, out);
        }

        // Fast zero-alloc paths that serialize directly from internal stores into `out`:
        let handled = match &req {
            ServiceRequestRef::PreferencesGet { namespace, key } => {
                match self.lookup_prefs_val(proc_id, namespace, key) {
                    Ok(val) => encode_response_ref_into(
                        req_id,
                        kind,
                        op,
                        &Ok(ServiceResponseRef::PreferencesValue(val)),
                        out,
                    ),
                    Err(e) => return self.encode_dispatch_err(req_id, kind, op, e, out),
                }
            }
            ServiceRequestRef::PreferencesKeys { namespace } => {
                match self.write_prefs_keys_into(proc_id, req_id, kind, op, namespace, out) {
                    Ok(len) => Ok(len),
                    Err(DispatchIntoErr::Ipc(err)) => return Err(err),
                    Err(DispatchIntoErr::Errno(e)) => {
                        return self.encode_dispatch_err(req_id, kind, op, e, out);
                    }
                }
            }
            ServiceRequestRef::MicReadPcm {
                lease_id,
                max_bytes,
            } => match self.exec_mic_read_into(
                proc_id, req_id, kind, op, *lease_id, *max_bytes, provider, out,
            ) {
                Ok(len) => Ok(len),
                Err(DispatchIntoErr::Ipc(err)) => return Err(err),
                Err(DispatchIntoErr::Errno(e)) => {
                    return self.encode_dispatch_err(req_id, kind, op, e, out);
                }
            },
            ServiceRequestRef::CameraAcquireFrame { lease_id } => {
                match self.exec_camera_acquire_frame_into(
                    proc_id, req_id, kind, op, *lease_id, provider, out,
                ) {
                    Ok(len) => Ok(len),
                    Err(DispatchIntoErr::Ipc(err)) => return Err(err),
                    Err(DispatchIntoErr::Errno(e)) => {
                        return self.encode_dispatch_err(req_id, kind, op, e, out);
                    }
                }
            }
            ServiceRequestRef::AudioWritePcm { lease_id, pcm } => {
                match self.exec_audio_write_checked(proc_id, *lease_id, pcm, provider, out.len()) {
                    Ok(ServiceResponseRef::BytesTransferred(n)) => {
                        let header = ServiceIpcHeader {
                            magic: CRANOS_ABI_IPC_MAGIC,
                            version: CRANOS_ABI_IPC_VERSION,
                            kind,
                            op,
                            flags: SERVICE_IPC_FLAG_RESPONSE,
                            reserved: 0,
                            req_id,
                            status: 0,
                            payload_len: 4,
                        };
                        out[..SERVICE_IPC_HEADER_LEN].copy_from_slice(&header.encode());
                        out[SERVICE_IPC_HEADER_LEN..SERVICE_IPC_HEADER_LEN + 4]
                            .copy_from_slice(&n.to_le_bytes());
                        Ok(SERVICE_IPC_HEADER_LEN + 4)
                    }
                    Ok(_) => unreachable!(),
                    Err(DispatchIntoErr::Ipc(err)) => return Err(err),
                    Err(DispatchIntoErr::Errno(e)) => {
                        return self.encode_dispatch_err(req_id, kind, op, e, out);
                    }
                }
            }
            ServiceRequestRef::StorageRead {
                handle_id,
                offset,
                len,
            } => match self.lookup_storage_slice(proc_id, *handle_id, *offset, *len) {
                Ok(slice) => encode_response_ref_into(
                    req_id,
                    kind,
                    op,
                    &Ok(ServiceResponseRef::DataChunk(slice)),
                    out,
                ),
                Err(e) => return self.encode_dispatch_err(req_id, kind, op, e, out),
            },
            ServiceRequestRef::StorageNsRead { namespace, key } => {
                match self.lookup_storage_ns_val(proc_id, namespace, key) {
                    Ok(val) => encode_response_ref_into(
                        req_id,
                        kind,
                        op,
                        &Ok(ServiceResponseRef::StorageBlob(val)),
                        out,
                    ),
                    Err(e) => return self.encode_dispatch_err(req_id, kind, op, e, out),
                }
            }
            ServiceRequestRef::StorageNsList { namespace } => {
                match self.write_storage_ns_keys_into(proc_id, req_id, kind, op, namespace, out) {
                    Ok(len) => Ok(len),
                    Err(DispatchIntoErr::Ipc(err)) => return Err(err),
                    Err(DispatchIntoErr::Errno(e)) => {
                        return self.encode_dispatch_err(req_id, kind, op, e, out);
                    }
                }
            }
            _ => {
                return self
                    .execute_scalar_or_alloc(proc_id, &req, provider, req_id, kind, op, out);
            }
        };
        if handled.is_ok() {
            self.requests_handled = self.requests_handled.saturating_add(1);
        }
        handled
    }

    fn encode_dispatch_err(
        &mut self,
        req_id: u64,
        kind: ServiceKind,
        op: u16,
        err: i64,
        out: &mut [u8],
    ) -> Result<usize, IpcCodecError> {
        if err == EACCES {
            self.unauthorized_attempts = self.unauthorized_attempts.saturating_add(1);
        }
        encode_response_ref_into(req_id, kind, op, &Err(err), out)
    }

    /// Executes a typed [`ServiceRequest`] on behalf of `proc_id` with [`NoopServiceProvider`].
    pub fn execute(&mut self, proc_id: u64, req: ServiceRequest) -> Result<ServiceResponse, i64> {
        let mut provider = NoopServiceProvider;
        self.execute_with(proc_id, req, &mut provider)
    }

    /// Executes a typed [`ServiceRequest`] on behalf of `proc_id` using `provider`.
    pub fn execute_with(
        &mut self,
        proc_id: u64,
        req: ServiceRequest,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        let req_ref = req.as_ref();
        let owned_headers = match &req {
            ServiceRequest::TlsHttpRequest { headers, .. } => Some(headers.as_slice()),
            _ => None,
        };
        self.execute_ref_with(proc_id, &req_ref, owned_headers, provider)
    }

    fn execute_ref_with(
        &mut self,
        proc_id: u64,
        req: &ServiceRequestRef<'_>,
        owned_headers: Option<&[(String, String)]>,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        if proc_id == 0 {
            self.unauthorized_attempts = self.unauthorized_attempts.saturating_add(1);
            return Err(EACCES);
        }
        let res = match req {
            ServiceRequestRef::PreferencesGet { namespace, key } => {
                self.exec_prefs_get(proc_id, namespace, key)
            }
            ServiceRequestRef::PreferencesSet {
                namespace,
                key,
                value,
            } => self.exec_prefs_set(proc_id, namespace, key, value),
            ServiceRequestRef::PreferencesRemove { namespace, key } => {
                self.exec_prefs_remove(proc_id, namespace, key)
            }
            ServiceRequestRef::PreferencesKeys { namespace } => {
                self.exec_prefs_keys(proc_id, namespace)
            }
            ServiceRequestRef::AudioOpenStream {
                sample_rate_hz,
                channels,
            } => self.exec_audio_open(proc_id, *sample_rate_hz, *channels, provider),
            ServiceRequestRef::AudioWritePcm { lease_id, pcm } => {
                self.exec_audio_write(proc_id, *lease_id, pcm, provider)
            }
            ServiceRequestRef::AudioCloseStream { lease_id } => {
                self.exec_audio_close(proc_id, *lease_id, provider)
            }
            ServiceRequestRef::MicOpenStream => self.exec_mic_open(proc_id, provider),
            ServiceRequestRef::MicReadPcm {
                lease_id,
                max_bytes,
            } => self.exec_mic_read(proc_id, *lease_id, *max_bytes, provider),
            ServiceRequestRef::MicCloseStream { lease_id } => {
                self.exec_mic_close(proc_id, *lease_id, provider)
            }
            ServiceRequestRef::CameraAcquireLease { device_id } => {
                self.exec_camera_acquire_lease(proc_id, *device_id, provider)
            }
            ServiceRequestRef::CameraAcquireFrame { lease_id } => {
                self.exec_camera_acquire_frame(proc_id, *lease_id, provider)
            }
            ServiceRequestRef::CameraReleaseFrame { lease_id, frame_id } => {
                self.exec_camera_release_frame(proc_id, *lease_id, *frame_id, provider)
            }
            ServiceRequestRef::CameraReleaseLease { lease_id } => {
                self.exec_camera_release_lease(proc_id, *lease_id, provider)
            }
            ServiceRequestRef::TlsHttpRequest {
                method,
                host,
                port,
                path,
                headers,
                body,
            } => self
                .exec_tls_http_flex(
                    proc_id,
                    *method,
                    host,
                    *port,
                    path,
                    owned_headers,
                    *headers,
                    body,
                    provider,
                    usize::MAX,
                )
                .map_err(|e| match e {
                    DispatchIntoErr::Errno(err) => err,
                    DispatchIntoErr::Ipc(ipc) => ipc.as_errno(),
                }),
            ServiceRequestRef::StorageStat { handle_id } => {
                self.exec_storage_stat(proc_id, *handle_id)
            }
            ServiceRequestRef::StorageRead {
                handle_id,
                offset,
                len,
            } => self.exec_storage_read(proc_id, *handle_id, *offset, *len),
            ServiceRequestRef::StorageWrite {
                handle_id,
                offset,
                data,
            } => self.exec_storage_write(proc_id, *handle_id, *offset, data),
            ServiceRequestRef::StorageTruncate { handle_id, new_len } => {
                self.exec_storage_truncate(proc_id, *handle_id, *new_len)
            }
            ServiceRequestRef::StorageNsRead { namespace, key } => {
                self.exec_storage_ns_read(proc_id, namespace, key)
            }
            ServiceRequestRef::StorageNsWrite {
                namespace,
                key,
                data,
            } => self.exec_storage_ns_write(proc_id, namespace, key, data),
            ServiceRequestRef::StorageNsDelete { namespace, key } => {
                self.exec_storage_ns_delete(proc_id, namespace, key)
            }
            ServiceRequestRef::StorageNsList { namespace } => {
                self.exec_storage_ns_list(proc_id, namespace)
            }
        };
        match &res {
            Ok(_) => self.requests_handled = self.requests_handled.saturating_add(1),
            Err(err) if *err == EACCES => {
                self.unauthorized_attempts = self.unauthorized_attempts.saturating_add(1);
            }
            Err(_) => {}
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_scalar_or_alloc(
        &mut self,
        proc_id: u64,
        req: &ServiceRequestRef<'_>,
        provider: &mut dyn ServiceProvider,
        req_id: u64,
        kind: ServiceKind,
        op: u16,
        out: &mut [u8],
    ) -> Result<usize, IpcCodecError> {
        let out_len = out.len();
        let scalar: Option<Result<ServiceResponseRef<'static>, DispatchIntoErr>> = match req {
            ServiceRequestRef::PreferencesSet {
                namespace,
                key,
                value,
            } => Some(
                self.exec_prefs_set(proc_id, namespace, key, value)
                    .map(|_| ServiceResponseRef::Ack)
                    .map_err(DispatchIntoErr::Errno),
            ),
            ServiceRequestRef::PreferencesRemove { namespace, key } => Some(
                self.exec_prefs_remove(proc_id, namespace, key)
                    .map(|_| ServiceResponseRef::Ack)
                    .map_err(DispatchIntoErr::Errno),
            ),
            ServiceRequestRef::AudioOpenStream {
                sample_rate_hz,
                channels,
            } => Some(self.exec_audio_open_checked(
                proc_id,
                *sample_rate_hz,
                *channels,
                provider,
                out_len,
            )),
            ServiceRequestRef::AudioWritePcm { lease_id, pcm } => {
                Some(self.exec_audio_write_checked(proc_id, *lease_id, pcm, provider, out_len))
            }
            ServiceRequestRef::AudioCloseStream { lease_id } => Some(
                self.exec_audio_close(proc_id, *lease_id, provider)
                    .map(|_| ServiceResponseRef::Ack)
                    .map_err(DispatchIntoErr::Errno),
            ),
            ServiceRequestRef::MicOpenStream => {
                Some(self.exec_mic_open_checked(proc_id, provider, out_len))
            }
            ServiceRequestRef::MicCloseStream { lease_id } => Some(
                self.exec_mic_close(proc_id, *lease_id, provider)
                    .map(|_| ServiceResponseRef::Ack)
                    .map_err(DispatchIntoErr::Errno),
            ),
            ServiceRequestRef::CameraAcquireLease { device_id } => {
                Some(self.exec_camera_acquire_lease_checked(proc_id, *device_id, provider, out_len))
            }
            ServiceRequestRef::CameraReleaseFrame { lease_id, frame_id } => Some(
                self.exec_camera_release_frame(proc_id, *lease_id, *frame_id, provider)
                    .map(|_| ServiceResponseRef::Ack)
                    .map_err(DispatchIntoErr::Errno),
            ),
            ServiceRequestRef::CameraReleaseLease { lease_id } => Some(
                self.exec_camera_release_lease(proc_id, *lease_id, provider)
                    .map(|_| ServiceResponseRef::Ack)
                    .map_err(DispatchIntoErr::Errno),
            ),
            ServiceRequestRef::StorageStat { handle_id } => Some(
                self.exec_storage_stat_ref(proc_id, *handle_id)
                    .map_err(DispatchIntoErr::Errno),
            ),
            ServiceRequestRef::StorageWrite {
                handle_id,
                offset,
                data,
            } => Some(self.exec_storage_write_checked(proc_id, *handle_id, *offset, data, out_len)),
            ServiceRequestRef::StorageTruncate { handle_id, new_len } => Some(
                self.exec_storage_truncate(proc_id, *handle_id, *new_len)
                    .map(|_| ServiceResponseRef::Ack)
                    .map_err(DispatchIntoErr::Errno),
            ),
            ServiceRequestRef::StorageNsWrite {
                namespace,
                key,
                data,
            } => Some(
                self.exec_storage_ns_write(proc_id, namespace, key, data)
                    .map(|_| ServiceResponseRef::Ack)
                    .map_err(DispatchIntoErr::Errno),
            ),
            ServiceRequestRef::StorageNsDelete { namespace, key } => Some(
                self.exec_storage_ns_delete(proc_id, namespace, key)
                    .map(|_| ServiceResponseRef::Ack)
                    .map_err(DispatchIntoErr::Errno),
            ),
            _ => None,
        };
        if let Some(outcome) = scalar {
            return match outcome {
                Ok(resp) => {
                    let n = encode_response_ref_into(req_id, kind, op, &Ok(resp), out)?;
                    self.requests_handled = self.requests_handled.saturating_add(1);
                    Ok(n)
                }
                Err(DispatchIntoErr::Ipc(err)) => Err(err),
                Err(DispatchIntoErr::Errno(e)) => {
                    self.encode_dispatch_err(req_id, kind, op, e, out)
                }
            };
        }

        // Remaining domain: TlsHttpRequest.
        let ServiceRequestRef::TlsHttpRequest {
            method,
            host,
            port,
            path,
            headers,
            body,
        } = req
        else {
            unreachable!();
        };
        let outcome = self.exec_tls_http_into(
            proc_id, *method, host, *port, path, *headers, body, provider, out_len,
        );
        match outcome {
            Ok(()) => {
                let mut sink = SliceSink { buf: out, pos: 0 };
                let header = ServiceIpcHeader {
                    magic: CRANOS_ABI_IPC_MAGIC,
                    version: CRANOS_ABI_IPC_VERSION,
                    kind,
                    op,
                    flags: SERVICE_IPC_FLAG_RESPONSE,
                    reserved: 0,
                    req_id,
                    status: 0,
                    payload_len: 0,
                };
                let n = encode_frame_into_sink(&mut sink, header, |s| {
                    s.write_u16(self.tls_reply_scratch.status_code)?;
                    s.write_headers(&self.tls_reply_scratch.headers)?;
                    s.write_len32_bytes(&self.tls_reply_scratch.body)
                })?;
                self.requests_handled = self.requests_handled.saturating_add(1);
                Ok(n)
            }
            Err(DispatchIntoErr::Ipc(err)) => Err(err),
            Err(DispatchIntoErr::Errno(e)) => self.encode_dispatch_err(req_id, kind, op, e, out),
        }
    }

    fn find_prefs_grant(&self, proc_id: u64, namespace: &str) -> Result<(usize, usize, bool), i64> {
        if !is_valid_namespace(namespace) {
            return Err(EINVAL);
        }
        for gid in self.proc_grant_ids(proc_id) {
            if let Some(ActiveGrant {
                cap:
                    NormalizedCapability::Preferences {
                        namespace: ns,
                        max_bytes,
                        max_keys,
                        allow_write,
                    },
                ..
            }) = self.grants.get(&gid)
                && ns == namespace
            {
                return Ok((*max_bytes, *max_keys, *allow_write));
            }
        }
        Err(EACCES)
    }

    fn lookup_prefs_val(
        &self,
        proc_id: u64,
        namespace: &str,
        key: &str,
    ) -> Result<Option<&str>, i64> {
        let _ = self.find_prefs_grant(proc_id, namespace)?;
        if !is_valid_pref_key(key) {
            return Err(EINVAL);
        }
        Ok(self
            .prefs_store
            .get(namespace)
            .and_then(|ns| ns.entries.get(key))
            .map(String::as_str))
    }

    fn write_prefs_keys_into(
        &self,
        proc_id: u64,
        req_id: u64,
        kind: ServiceKind,
        op: u16,
        namespace: &str,
        out: &mut [u8],
    ) -> Result<usize, DispatchIntoErr> {
        self.find_prefs_grant(proc_id, namespace)
            .map_err(DispatchIntoErr::Errno)?;
        let mut sink = SliceSink { buf: out, pos: 0 };
        let header = ServiceIpcHeader {
            magic: CRANOS_ABI_IPC_MAGIC,
            version: CRANOS_ABI_IPC_VERSION,
            kind,
            op,
            flags: SERVICE_IPC_FLAG_RESPONSE,
            reserved: 0,
            req_id,
            status: 0,
            payload_len: 0,
        };
        encode_frame_into_sink(&mut sink, header, |s| {
            match self.prefs_store.get(namespace) {
                Some(ns) => {
                    if ns.entries.len() > MAX_PREFS_NAMESPACE_KEYS {
                        return Err(IpcCodecError::PayloadTooLarge(ns.entries.len()));
                    }
                    s.write_u32(ns.entries.len() as u32)?;
                    for key in ns.entries.keys() {
                        s.write_len16_str(key)?;
                    }
                    Ok(())
                }
                None => s.write_u32(0),
            }
        })
        .map_err(DispatchIntoErr::Ipc)
    }

    fn exec_prefs_get(
        &self,
        proc_id: u64,
        namespace: &str,
        key: &str,
    ) -> Result<ServiceResponse, i64> {
        let val = self.lookup_prefs_val(proc_id, namespace, key)?;
        Ok(ServiceResponse::PreferencesValue(val.map(String::from)))
    }

    fn exec_prefs_set(
        &mut self,
        proc_id: u64,
        namespace: &str,
        key: &str,
        value: &str,
    ) -> Result<ServiceResponse, i64> {
        let (max_bytes, max_keys, allow_write) = self.find_prefs_grant(proc_id, namespace)?;
        if !allow_write {
            return Err(EACCES);
        }
        if !is_valid_pref_key(key) || !is_valid_pref_value(value) {
            return Err(EINVAL);
        }
        if !self.prefs_store.contains_key(namespace)
            && self.prefs_store.len() >= MAX_PREFS_NAMESPACES
        {
            return Err(ENOSPC);
        }
        let entry_bytes = key.len().checked_add(value.len()).ok_or(ENOSPC)?;
        let current = self.prefs_store.get(namespace);
        let current_bytes = current.map_or(0, |ns| ns.total_bytes);
        let current_keys = current.map_or(0, |ns| ns.entries.len());
        let old_entry = current.and_then(|ns| ns.entries.get(key));
        let old_bytes = old_entry.map_or(0, |prev| key.len() + prev.len());
        if old_entry.is_none() && current_keys >= max_keys {
            return Err(ENOSPC);
        }
        let next_bytes = current_bytes
            .saturating_sub(old_bytes)
            .checked_add(entry_bytes)
            .ok_or(ENOSPC)?;
        if next_bytes > max_bytes {
            return Err(ENOSPC);
        }
        let ns_store = if let Some(ns) = self.prefs_store.get_mut(namespace) {
            ns
        } else {
            self.prefs_store.entry(String::from(namespace)).or_default()
        };
        if let Some(existing) = ns_store.entries.get_mut(key) {
            existing.clear();
            existing.push_str(value);
        } else {
            ns_store
                .entries
                .insert(String::from(key), String::from(value));
        }
        ns_store.total_bytes = next_bytes;
        Ok(ServiceResponse::Ack)
    }

    fn exec_prefs_remove(
        &mut self,
        proc_id: u64,
        namespace: &str,
        key: &str,
    ) -> Result<ServiceResponse, i64> {
        let (_, _, allow_write) = self.find_prefs_grant(proc_id, namespace)?;
        if !allow_write {
            return Err(EACCES);
        }
        if !is_valid_pref_key(key) {
            return Err(EINVAL);
        }
        if let Some(ns_store) = self.prefs_store.get_mut(namespace)
            && let Some(prev) = ns_store.entries.remove(key)
        {
            ns_store.total_bytes = ns_store.total_bytes.saturating_sub(key.len() + prev.len());
            if ns_store.entries.is_empty() {
                self.prefs_store.remove(namespace);
            }
        }
        Ok(ServiceResponse::Ack)
    }

    fn exec_prefs_keys(&self, proc_id: u64, namespace: &str) -> Result<ServiceResponse, i64> {
        let _ = self.find_prefs_grant(proc_id, namespace)?;
        let keys = match self.prefs_store.get(namespace) {
            Some(ns) => {
                let mut out = Vec::with_capacity(ns.entries.len());
                for k in ns.entries.keys() {
                    out.push(String::from(k.as_str()));
                }
                out
            }
            None => Vec::new(),
        };
        Ok(ServiceResponse::PreferencesKeys(keys))
    }

    fn exec_audio_open(
        &mut self,
        proc_id: u64,
        sample_rate_hz: u32,
        channels: u8,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        match self.exec_audio_open_checked(proc_id, sample_rate_hz, channels, provider, usize::MAX)
        {
            Ok(ServiceResponseRef::StreamOpened {
                lease_id,
                max_chunk_bytes,
            }) => Ok(ServiceResponse::StreamOpened {
                lease_id,
                max_chunk_bytes,
            }),
            Ok(_) => unreachable!(),
            Err(DispatchIntoErr::Errno(e)) => Err(e),
            Err(DispatchIntoErr::Ipc(ipc)) => Err(ipc.as_errno()),
        }
    }

    fn exec_audio_open_checked(
        &mut self,
        proc_id: u64,
        sample_rate_hz: u32,
        channels: u8,
        provider: &mut dyn ServiceProvider,
        out_len: usize,
    ) -> Result<ServiceResponseRef<'static>, DispatchIntoErr> {
        if !matches!(channels, 1 | 2) || !(8_000..=192_000).contains(&sample_rate_hz) {
            return Err(DispatchIntoErr::Errno(EINVAL));
        }
        let mut format_matched = false;
        let mut chosen: Option<(u64, usize)> = None;
        for gid in self.proc_grant_ids(proc_id) {
            let Some(ActiveGrant {
                cap:
                    NormalizedCapability::AudioPlayback {
                        max_streams,
                        max_chunk_bytes,
                        sample_rate_hz: g_rate,
                        channels: g_ch,
                    },
                ..
            }) = self.grants.get(&gid)
            else {
                continue;
            };
            if *g_rate == sample_rate_hz && *g_ch == channels {
                format_matched = true;
                let active_for_grant = self
                    .audio_streams
                    .values()
                    .filter(|s| s.grant_id == gid)
                    .count();
                if active_for_grant < *max_streams {
                    chosen = Some((gid, *max_chunk_bytes));
                    break;
                }
            }
        }
        if !format_matched {
            return Err(DispatchIntoErr::Errno(EACCES));
        }
        let Some((grant_id, max_chunk_bytes)) = chosen else {
            return Err(DispatchIntoErr::Errno(EAGAIN));
        };
        if self.audio_streams.len() >= MAX_TOTAL_AUDIO_STREAMS {
            return Err(DispatchIntoErr::Errno(EAGAIN));
        }
        const OPEN_REPLY_LEN: usize = SERVICE_IPC_HEADER_LEN + 12;
        if out_len < OPEN_REPLY_LEN {
            return Err(DispatchIntoErr::Ipc(IpcCodecError::OutputBufferTooSmall {
                needed: OPEN_REPLY_LEN,
                available: out_len,
            }));
        }
        let lease_id = self.alloc_id().map_err(DispatchIntoErr::Errno)?;
        provider
            .on_audio_open(proc_id, lease_id, sample_rate_hz, channels)
            .map_err(DispatchIntoErr::Errno)?;
        self.audio_streams.insert(
            lease_id,
            AudioStreamState {
                proc_id,
                grant_id,
                sample_rate_hz,
                channels,
                max_chunk_bytes,
            },
        );
        Ok(ServiceResponseRef::StreamOpened {
            lease_id,
            max_chunk_bytes: max_chunk_bytes as u32,
        })
    }

    fn exec_audio_write_checked(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        pcm: &[u8],
        provider: &mut dyn ServiceProvider,
        out_len: usize,
    ) -> Result<ServiceResponseRef<'static>, DispatchIntoErr> {
        let Some(stream) = self.audio_streams.get(&lease_id) else {
            return Err(DispatchIntoErr::Errno(EACCES));
        };
        if stream.proc_id != proc_id {
            return Err(DispatchIntoErr::Errno(EACCES));
        }
        let frame_bytes = usize::from(stream.channels) * 2;
        if pcm.is_empty() || !pcm.len().is_multiple_of(frame_bytes) {
            return Err(DispatchIntoErr::Errno(EINVAL));
        }
        if pcm.len() > stream.max_chunk_bytes {
            return Err(DispatchIntoErr::Errno(ENOSPC));
        }
        const XFER_REPLY_LEN: usize = SERVICE_IPC_HEADER_LEN + 4;
        if out_len < XFER_REPLY_LEN {
            return Err(DispatchIntoErr::Ipc(IpcCodecError::OutputBufferTooSmall {
                needed: XFER_REPLY_LEN,
                available: out_len,
            }));
        }
        provider
            .on_audio_write(
                proc_id,
                lease_id,
                stream.sample_rate_hz,
                stream.channels,
                pcm,
            )
            .map_err(DispatchIntoErr::Errno)?;
        self.audio_bytes_written = self.audio_bytes_written.saturating_add(pcm.len() as u64);
        Ok(ServiceResponseRef::BytesTransferred(pcm.len() as u32))
    }

    fn exec_audio_write(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        pcm: &[u8],
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        match self.exec_audio_write_checked(proc_id, lease_id, pcm, provider, usize::MAX) {
            Ok(ServiceResponseRef::BytesTransferred(n)) => Ok(ServiceResponse::BytesTransferred(n)),
            Ok(_) => unreachable!(),
            Err(DispatchIntoErr::Errno(e)) => Err(e),
            Err(DispatchIntoErr::Ipc(ipc)) => Err(ipc.as_errno()),
        }
    }

    fn exec_audio_close(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        let Some(stream) = self.audio_streams.get(&lease_id) else {
            return Err(EACCES);
        };
        if stream.proc_id != proc_id {
            return Err(EACCES);
        }
        let _ = self.audio_streams.remove(&lease_id);
        provider.on_audio_close(proc_id, lease_id);
        Ok(ServiceResponse::Ack)
    }

    fn exec_mic_open(
        &mut self,
        proc_id: u64,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        match self.exec_mic_open_checked(proc_id, provider, usize::MAX) {
            Ok(ServiceResponseRef::StreamOpened {
                lease_id,
                max_chunk_bytes,
            }) => Ok(ServiceResponse::StreamOpened {
                lease_id,
                max_chunk_bytes,
            }),
            Ok(_) => unreachable!(),
            Err(DispatchIntoErr::Errno(e)) => Err(e),
            Err(DispatchIntoErr::Ipc(ipc)) => Err(ipc.as_errno()),
        }
    }

    fn exec_mic_open_checked(
        &mut self,
        proc_id: u64,
        provider: &mut dyn ServiceProvider,
        out_len: usize,
    ) -> Result<ServiceResponseRef<'static>, DispatchIntoErr> {
        let mut any_grant = false;
        let mut chosen: Option<(u64, usize, usize)> = None;
        for gid in self.proc_grant_ids(proc_id) {
            let Some(ActiveGrant {
                cap:
                    NormalizedCapability::MicStream {
                        max_streams,
                        max_chunk_bytes,
                        buffer_capacity_bytes,
                    },
                ..
            }) = self.grants.get(&gid)
            else {
                continue;
            };
            any_grant = true;
            let active = self
                .mic_streams
                .values()
                .filter(|s| s.grant_id == gid)
                .count();
            if active < *max_streams {
                chosen = Some((gid, *max_chunk_bytes, *buffer_capacity_bytes));
                break;
            }
        }
        if !any_grant {
            return Err(DispatchIntoErr::Errno(EACCES));
        }
        let Some((grant_id, max_chunk_bytes, buffer_capacity_bytes)) = chosen else {
            return Err(DispatchIntoErr::Errno(EAGAIN));
        };
        if self.mic_streams.len() >= MAX_TOTAL_MIC_STREAMS {
            return Err(DispatchIntoErr::Errno(EAGAIN));
        }
        const OPEN_REPLY_LEN: usize = SERVICE_IPC_HEADER_LEN + 12;
        if out_len < OPEN_REPLY_LEN {
            return Err(DispatchIntoErr::Ipc(IpcCodecError::OutputBufferTooSmall {
                needed: OPEN_REPLY_LEN,
                available: out_len,
            }));
        }
        let lease_id = self.alloc_id().map_err(DispatchIntoErr::Errno)?;
        provider
            .on_mic_open(proc_id, lease_id)
            .map_err(DispatchIntoErr::Errno)?;
        self.mic_streams.insert(
            lease_id,
            MicStreamState {
                proc_id,
                grant_id,
                max_chunk_bytes,
                buffer_capacity_bytes,
                buffer: MicBuffer::new(),
            },
        );
        Ok(ServiceResponseRef::StreamOpened {
            lease_id,
            max_chunk_bytes: max_chunk_bytes as u32,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_mic_read_into(
        &mut self,
        proc_id: u64,
        req_id: u64,
        kind: ServiceKind,
        op: u16,
        lease_id: u64,
        max_bytes: u32,
        provider: &mut dyn ServiceProvider,
        out: &mut [u8],
    ) -> Result<usize, DispatchIntoErr> {
        let avail = self.prepare_mic_read(proc_id, lease_id, max_bytes, provider, out.len())?;
        const MIN_DATA_CHUNK_LEN: usize = SERVICE_IPC_HEADER_LEN + 4;
        let needed = MIN_DATA_CHUNK_LEN + avail;
        if needed > SERVICE_IPC_MAX_FRAME {
            return Err(DispatchIntoErr::Ipc(IpcCodecError::PayloadTooLarge(
                needed - SERVICE_IPC_HEADER_LEN,
            )));
        }
        if out.len() < needed {
            return Err(DispatchIntoErr::Ipc(IpcCodecError::OutputBufferTooSmall {
                needed,
                available: out.len(),
            }));
        }
        let stream = self
            .mic_streams
            .get_mut(&lease_id)
            .ok_or(DispatchIntoErr::Errno(EACCES))?;
        let n = stream
            .buffer
            .read_pcm(&mut out[MIN_DATA_CHUNK_LEN..MIN_DATA_CHUNK_LEN + avail]);
        let frame_len = MIN_DATA_CHUNK_LEN + n;
        let header = ServiceIpcHeader {
            magic: CRANOS_ABI_IPC_MAGIC,
            version: CRANOS_ABI_IPC_VERSION,
            kind,
            op,
            flags: SERVICE_IPC_FLAG_RESPONSE,
            reserved: 0,
            req_id,
            status: 0,
            payload_len: (4 + n) as u32,
        };
        out[..SERVICE_IPC_HEADER_LEN].copy_from_slice(&header.encode());
        out[SERVICE_IPC_HEADER_LEN..MIN_DATA_CHUNK_LEN].copy_from_slice(&(n as u32).to_le_bytes());
        self.mic_bytes_read = self.mic_bytes_read.saturating_add(n as u64);
        Ok(frame_len)
    }

    fn prepare_mic_read(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        max_bytes: u32,
        provider: &mut dyn ServiceProvider,
        out_len: usize,
    ) -> Result<usize, DispatchIntoErr> {
        let Some(stream) = self.mic_streams.get_mut(&lease_id) else {
            return Err(DispatchIntoErr::Errno(EACCES));
        };
        if stream.proc_id != proc_id {
            return Err(DispatchIntoErr::Errno(EACCES));
        }
        let req_len = max_bytes as usize;
        if req_len == 0 || !req_len.is_multiple_of(2) {
            return Err(DispatchIntoErr::Errno(EINVAL));
        }
        if req_len > stream.max_chunk_bytes {
            return Err(DispatchIntoErr::Errno(ENOSPC));
        }
        const MIN_DATA_CHUNK_LEN: usize = SERVICE_IPC_HEADER_LEN + 4;
        if out_len < MIN_DATA_CHUNK_LEN {
            return Err(DispatchIntoErr::Ipc(IpcCodecError::OutputBufferTooSmall {
                needed: MIN_DATA_CHUNK_LEN,
                available: out_len,
            }));
        }
        provider
            .on_mic_fill(proc_id, lease_id, &mut stream.buffer)
            .map_err(DispatchIntoErr::Errno)?;
        trim_mic_to_capacity(&mut stream.buffer, stream.buffer_capacity_bytes);
        Ok(req_len.min(stream.buffer.buffered_bytes()) & !1)
    }

    fn exec_mic_read(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        max_bytes: u32,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        let avail = match self.prepare_mic_read(proc_id, lease_id, max_bytes, provider, usize::MAX)
        {
            Ok(a) => a,
            Err(DispatchIntoErr::Errno(e)) => return Err(e),
            Err(DispatchIntoErr::Ipc(ipc)) => return Err(ipc.as_errno()),
        };
        let stream = self.mic_streams.get_mut(&lease_id).ok_or(EACCES)?;
        let mut out = vec![0u8; avail];
        let n = stream.buffer.read_pcm(&mut out);
        out.truncate(n);
        self.mic_bytes_read = self.mic_bytes_read.saturating_add(n as u64);
        Ok(ServiceResponse::DataChunk(out))
    }

    fn exec_mic_close(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        let Some(stream) = self.mic_streams.get(&lease_id) else {
            return Err(EACCES);
        };
        if stream.proc_id != proc_id {
            return Err(EACCES);
        }
        if let Some(mut stream) = self.mic_streams.remove(&lease_id) {
            stream.buffer.clear();
            provider.on_mic_close(proc_id, lease_id);
        }
        Ok(ServiceResponse::Ack)
    }

    fn exec_camera_acquire_lease(
        &mut self,
        proc_id: u64,
        device_id: u32,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        match self.exec_camera_acquire_lease_checked(proc_id, device_id, provider, usize::MAX) {
            Ok(ServiceResponseRef::CameraLeaseAcquired {
                lease_id,
                max_frame_bytes,
            }) => Ok(ServiceResponse::CameraLeaseAcquired {
                lease_id,
                max_frame_bytes,
            }),
            Ok(_) => unreachable!(),
            Err(DispatchIntoErr::Errno(e)) => Err(e),
            Err(DispatchIntoErr::Ipc(ipc)) => Err(ipc.as_errno()),
        }
    }

    fn exec_camera_acquire_lease_checked(
        &mut self,
        proc_id: u64,
        device_id: u32,
        provider: &mut dyn ServiceProvider,
        out_len: usize,
    ) -> Result<ServiceResponseRef<'static>, DispatchIntoErr> {
        let mut device_granted = false;
        let mut chosen: Option<(u64, usize, usize)> = None;
        for gid in self.proc_grant_ids(proc_id) {
            let Some(ActiveGrant {
                cap:
                    NormalizedCapability::CameraLease {
                        device_id: g_dev,
                        max_leases,
                        max_frame_bytes,
                        max_inflight_frames,
                    },
                ..
            }) = self.grants.get(&gid)
            else {
                continue;
            };
            if *g_dev == device_id {
                device_granted = true;
                let active = self
                    .camera_leases
                    .values()
                    .filter(|l| l.grant_id == gid)
                    .count();
                if active < *max_leases {
                    chosen = Some((gid, *max_frame_bytes, *max_inflight_frames));
                    break;
                }
            }
        }
        if !device_granted {
            return Err(DispatchIntoErr::Errno(EACCES));
        }
        let Some((grant_id, max_frame_bytes, max_inflight_frames)) = chosen else {
            return Err(DispatchIntoErr::Errno(EAGAIN));
        };
        if self.camera_leases.len() >= MAX_TOTAL_CAMERA_LEASES {
            return Err(DispatchIntoErr::Errno(EAGAIN));
        }
        const LEASE_REPLY_LEN: usize = SERVICE_IPC_HEADER_LEN + 12;
        if out_len < LEASE_REPLY_LEN {
            return Err(DispatchIntoErr::Ipc(IpcCodecError::OutputBufferTooSmall {
                needed: LEASE_REPLY_LEN,
                available: out_len,
            }));
        }
        let lease_id = self.alloc_id().map_err(DispatchIntoErr::Errno)?;
        provider
            .on_camera_lease_acquired(proc_id, lease_id, device_id)
            .map_err(DispatchIntoErr::Errno)?;
        self.camera_leases.insert(
            lease_id,
            CameraLeaseState {
                proc_id,
                grant_id,
                device_id,
                max_frame_bytes,
                max_inflight_frames,
                inflight_frames: Vec::with_capacity(max_inflight_frames.min(16)),
                next_seq: 1,
            },
        );
        Ok(ServiceResponseRef::CameraLeaseAcquired {
            lease_id,
            max_frame_bytes: max_frame_bytes as u32,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_camera_acquire_frame_into(
        &mut self,
        proc_id: u64,
        req_id: u64,
        kind: ServiceKind,
        op: u16,
        lease_id: u64,
        provider: &mut dyn ServiceProvider,
        out: &mut [u8],
    ) -> Result<usize, DispatchIntoErr> {
        let (frame_id, seq, frame, from_feed) =
            self.exec_camera_acquire_frame_checked(proc_id, lease_id, provider, out.len())?;
        let encoded = encode_response_ref_into(
            req_id,
            kind,
            op,
            &Ok(ServiceResponseRef::CameraFrameAcquired {
                frame_id,
                seq,
                width: frame.width,
                height: frame.height,
                bytes: &frame.bytes,
            }),
            out,
        )
        .map_err(DispatchIntoErr::Ipc);
        if from_feed {
            self.recycle_camera_buf(frame.bytes);
        }
        encoded
    }

    fn exec_camera_acquire_frame(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        match self.exec_camera_acquire_frame_checked(proc_id, lease_id, provider, usize::MAX) {
            Ok((frame_id, seq, frame, _)) => Ok(ServiceResponse::CameraFrameAcquired {
                frame_id,
                seq,
                width: frame.width,
                height: frame.height,
                bytes: frame.bytes,
            }),
            Err(DispatchIntoErr::Errno(e)) => Err(e),
            Err(DispatchIntoErr::Ipc(ipc)) => Err(ipc.as_errno()),
        }
    }

    fn exec_camera_acquire_frame_checked(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        provider: &mut dyn ServiceProvider,
        out_len: usize,
    ) -> Result<(u64, u64, CameraFrame, bool), DispatchIntoErr> {
        let Some(lease) = self.camera_leases.get(&lease_id) else {
            return Err(DispatchIntoErr::Errno(EACCES));
        };
        if lease.proc_id != proc_id {
            return Err(DispatchIntoErr::Errno(EACCES));
        }
        if lease.inflight_frames.len() >= lease.max_inflight_frames {
            return Err(DispatchIntoErr::Errno(EAGAIN));
        }
        let device_id = lease.device_id;
        let max_frame_bytes = lease.max_frame_bytes;

        let provider_frame = provider
            .on_camera_next_frame(proc_id, device_id, max_frame_bytes)
            .map_err(DispatchIntoErr::Errno)?;
        let (frame_bytes_len, from_feed) = if let Some(ref f) = provider_frame {
            (f.bytes.len(), false)
        } else {
            let Some(peeked) = self.camera_feeds.get(&device_id).and_then(VecDeque::front) else {
                return Err(DispatchIntoErr::Errno(EAGAIN));
            };
            (peeked.bytes.len(), true)
        };
        if frame_bytes_len > max_frame_bytes {
            if from_feed
                && let Some(dropped) = self
                    .camera_feeds
                    .get_mut(&device_id)
                    .and_then(VecDeque::pop_front)
            {
                self.recycle_camera_buf(dropped.bytes);
            }
            return Err(DispatchIntoErr::Errno(ENOSPC));
        }
        if out_len != usize::MAX {
            let needed = SERVICE_IPC_HEADER_LEN + 28 + frame_bytes_len;
            if needed > SERVICE_IPC_MAX_FRAME {
                return Err(DispatchIntoErr::Ipc(IpcCodecError::PayloadTooLarge(
                    needed - SERVICE_IPC_HEADER_LEN,
                )));
            }
            if out_len < needed {
                return Err(DispatchIntoErr::Ipc(IpcCodecError::OutputBufferTooSmall {
                    needed,
                    available: out_len,
                }));
            }
        }

        let frame = match provider_frame {
            Some(f) => f,
            None => self
                .camera_feeds
                .get_mut(&device_id)
                .and_then(VecDeque::pop_front)
                .ok_or(DispatchIntoErr::Errno(EAGAIN))?,
        };
        let frame_id = self.alloc_id().map_err(DispatchIntoErr::Errno)?;
        let lease = self
            .camera_leases
            .get_mut(&lease_id)
            .ok_or(DispatchIntoErr::Errno(EACCES))?;
        let seq = lease.next_seq;
        lease.next_seq = lease.next_seq.saturating_add(1);
        lease.inflight_frames.push(frame_id);
        self.camera_frames_leased = self.camera_frames_leased.saturating_add(1);

        Ok((frame_id, seq, frame, from_feed))
    }

    fn exec_camera_release_frame(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        frame_id: u64,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        let Some(lease) = self.camera_leases.get_mut(&lease_id) else {
            return Err(EACCES);
        };
        if lease.proc_id != proc_id {
            return Err(EACCES);
        }
        let Some(pos) = lease.inflight_frames.iter().position(|&id| id == frame_id) else {
            return Err(EACCES);
        };
        lease.inflight_frames.swap_remove(pos);
        self.camera_frames_released = self.camera_frames_released.saturating_add(1);
        provider.on_camera_frame_released(proc_id, lease_id, frame_id);
        Ok(ServiceResponse::Ack)
    }

    fn exec_camera_release_lease(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        let Some(lease) = self.camera_leases.get(&lease_id) else {
            return Err(EACCES);
        };
        if lease.proc_id != proc_id {
            return Err(EACCES);
        }
        if let Some(lease) = self.camera_leases.remove(&lease_id) {
            for frame_id in lease.inflight_frames {
                self.camera_frames_released = self.camera_frames_released.saturating_add(1);
                provider.on_camera_frame_released(proc_id, lease_id, frame_id);
            }
            provider.on_camera_lease_released(proc_id, lease_id);
        }
        Ok(ServiceResponse::Ack)
    }

    #[allow(clippy::too_many_arguments)]
    fn authorize_tls_http_request(
        &self,
        proc_id: u64,
        method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        owned_headers: Option<&[(String, String)]>,
        wire_headers: HttpHeadersRef<'_>,
        body: &[u8],
        out_len: usize,
        host_buf: &mut [u8; MAX_HTTP_HOST_LEN],
    ) -> Result<(usize, usize), DispatchIntoErr> {
        if port == 0 || !is_valid_http_path(path) {
            return Err(DispatchIntoErr::Errno(EINVAL));
        }
        let hdr_len = if let Some(h) = owned_headers {
            h.len()
        } else {
            wire_headers.len()
        };
        if hdr_len > MAX_HTTP_HEADERS {
            return Err(DispatchIntoErr::Errno(EINVAL));
        }
        let mut hdr_bytes = 0usize;
        if let Some(h) = owned_headers {
            for (k, v) in h {
                if !is_valid_http_header_name(k) || !is_valid_http_header_value(v) {
                    return Err(DispatchIntoErr::Errno(EINVAL));
                }
                hdr_bytes = hdr_bytes
                    .checked_add(k.len())
                    .and_then(|n| n.checked_add(v.len()))
                    .ok_or(DispatchIntoErr::Errno(ENOSPC))?;
            }
        } else {
            for (k, v) in wire_headers.iter() {
                if !is_valid_http_header_name(k) || !is_valid_http_header_value(v) {
                    return Err(DispatchIntoErr::Errno(EINVAL));
                }
                hdr_bytes = hdr_bytes
                    .checked_add(k.len())
                    .and_then(|n| n.checked_add(v.len()))
                    .ok_or(DispatchIntoErr::Errno(ENOSPC))?;
            }
        }

        let norm_host =
            normalize_host_into_buf(host, host_buf).ok_or(DispatchIntoErr::Errno(EINVAL))?;
        let norm_host_len = norm_host.len();

        let mut host_matched = false;
        let mut selected: Option<(usize, usize)> = None;
        for gid in self.proc_grant_ids(proc_id) {
            let Some(ActiveGrant {
                cap:
                    NormalizedCapability::TlsHttp {
                        allowed_hosts,
                        max_request_bytes,
                        max_response_bytes,
                        allow_write_methods,
                    },
                ..
            }) = self.grants.get(&gid)
            else {
                continue;
            };
            if allowed_hosts.iter().any(|h| h == norm_host) {
                host_matched = true;
                if !method.is_mutating() || *allow_write_methods {
                    selected = Some((*max_request_bytes, *max_response_bytes));
                    break;
                }
            }
        }
        if !host_matched || selected.is_none() {
            return Err(DispatchIntoErr::Errno(EACCES));
        }
        let (max_req_bytes, max_resp_bytes) = selected.expect("checked Some");
        let req_bytes = path
            .len()
            .checked_add(hdr_bytes)
            .and_then(|n| n.checked_add(body.len()))
            .ok_or(DispatchIntoErr::Errno(ENOSPC))?;
        if req_bytes > max_req_bytes {
            return Err(DispatchIntoErr::Errno(ENOSPC));
        }
        const MIN_HTTP_REPLY_LEN: usize = SERVICE_IPC_HEADER_LEN + 8;
        if out_len < MIN_HTTP_REPLY_LEN {
            return Err(DispatchIntoErr::Ipc(IpcCodecError::OutputBufferTooSmall {
                needed: MIN_HTTP_REPLY_LEN,
                available: out_len,
            }));
        }
        Ok((norm_host_len, max_resp_bytes))
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_tls_http_into(
        &mut self,
        proc_id: u64,
        method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        wire_headers: HttpHeadersRef<'_>,
        body: &[u8],
        provider: &mut dyn ServiceProvider,
        out_len: usize,
    ) -> Result<(), DispatchIntoErr> {
        let mut host_buf = [0u8; MAX_HTTP_HOST_LEN];
        let (norm_host_len, max_resp_bytes) = self.authorize_tls_http_request(
            proc_id,
            method,
            host,
            port,
            path,
            None,
            wire_headers,
            body,
            out_len,
            &mut host_buf,
        )?;
        let norm_host = core::str::from_utf8(&host_buf[..norm_host_len])
            .map_err(|_| DispatchIntoErr::Errno(EINVAL))?;
        provider
            .on_tls_http_into(
                proc_id,
                method,
                norm_host,
                port,
                path,
                wire_headers,
                body,
                &mut self.tls_reply_scratch,
            )
            .map_err(DispatchIntoErr::Errno)?;
        validate_tls_reply(&self.tls_reply_scratch, max_resp_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_tls_http_flex(
        &self,
        proc_id: u64,
        method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        owned_headers: Option<&[(String, String)]>,
        wire_headers: HttpHeadersRef<'_>,
        body: &[u8],
        provider: &mut dyn ServiceProvider,
        out_len: usize,
    ) -> Result<ServiceResponse, DispatchIntoErr> {
        let mut host_buf = [0u8; MAX_HTTP_HOST_LEN];
        let (norm_host_len, max_resp_bytes) = self.authorize_tls_http_request(
            proc_id,
            method,
            host,
            port,
            path,
            owned_headers,
            wire_headers,
            body,
            out_len,
            &mut host_buf,
        )?;
        let norm_host = core::str::from_utf8(&host_buf[..norm_host_len])
            .map_err(|_| DispatchIntoErr::Errno(EINVAL))?;
        let reply = if let Some(h) = owned_headers {
            provider.on_tls_http(proc_id, method, norm_host, port, path, h, body)
        } else {
            provider.on_tls_http_ref(proc_id, method, norm_host, port, path, wire_headers, body)
        }
        .map_err(DispatchIntoErr::Errno)?;
        validate_tls_reply(&reply, max_resp_bytes)?;
        Ok(ServiceResponse::TlsHttpResponse {
            status_code: reply.status_code,
            headers: reply.headers,
            body: reply.body,
        })
    }

    fn exec_storage_stat(&self, proc_id: u64, handle_id: u64) -> Result<ServiceResponse, i64> {
        match self.exec_storage_stat_ref(proc_id, handle_id)? {
            ServiceResponseRef::StorageInfo {
                size,
                capacity,
                writable,
            } => Ok(ServiceResponse::StorageInfo {
                size,
                capacity,
                writable,
            }),
            _ => unreachable!(),
        }
    }

    fn exec_storage_stat_ref(
        &self,
        proc_id: u64,
        handle_id: u64,
    ) -> Result<ServiceResponseRef<'static>, i64> {
        let Some(obj) = self.storage_objects.get(&handle_id) else {
            return Err(EACCES);
        };
        if obj.proc_id != proc_id {
            return Err(EACCES);
        }
        Ok(ServiceResponseRef::StorageInfo {
            size: obj.data.len() as u64,
            capacity: obj.capacity_bytes as u64,
            writable: obj.allow_write,
        })
    }

    fn lookup_storage_slice(
        &self,
        proc_id: u64,
        handle_id: u64,
        offset: u32,
        len: u32,
    ) -> Result<&[u8], i64> {
        let Some(obj) = self.storage_objects.get(&handle_id) else {
            return Err(EACCES);
        };
        if obj.proc_id != proc_id {
            return Err(EACCES);
        }
        let start = offset as usize;
        let end = start.checked_add(len as usize).ok_or(EINVAL)?;
        if end > obj.capacity_bytes {
            return Err(ENOSPC);
        }
        Ok(if start >= obj.data.len() {
            &[]
        } else {
            &obj.data[start..end.min(obj.data.len())]
        })
    }

    fn exec_storage_read(
        &self,
        proc_id: u64,
        handle_id: u64,
        offset: u32,
        len: u32,
    ) -> Result<ServiceResponse, i64> {
        let slice = self.lookup_storage_slice(proc_id, handle_id, offset, len)?;
        Ok(ServiceResponse::DataChunk(slice.to_vec()))
    }

    fn exec_storage_write_checked(
        &mut self,
        proc_id: u64,
        handle_id: u64,
        offset: u32,
        data: &[u8],
        out_len: usize,
    ) -> Result<ServiceResponseRef<'static>, DispatchIntoErr> {
        let Some(obj) = self.storage_objects.get_mut(&handle_id) else {
            return Err(DispatchIntoErr::Errno(EACCES));
        };
        if obj.proc_id != proc_id || !obj.allow_write {
            return Err(DispatchIntoErr::Errno(EACCES));
        }
        let start = offset as usize;
        let end = start
            .checked_add(data.len())
            .ok_or(DispatchIntoErr::Errno(EINVAL))?;
        if end > obj.capacity_bytes {
            return Err(DispatchIntoErr::Errno(ENOSPC));
        }
        const XFER_REPLY_LEN: usize = SERVICE_IPC_HEADER_LEN + 4;
        if out_len < XFER_REPLY_LEN {
            return Err(DispatchIntoErr::Ipc(IpcCodecError::OutputBufferTooSmall {
                needed: XFER_REPLY_LEN,
                available: out_len,
            }));
        }
        if end > obj.data.len() {
            obj.data.resize(end, 0);
        }
        obj.data[start..end].copy_from_slice(data);
        Ok(ServiceResponseRef::BytesTransferred(data.len() as u32))
    }

    fn exec_storage_write(
        &mut self,
        proc_id: u64,
        handle_id: u64,
        offset: u32,
        data: &[u8],
    ) -> Result<ServiceResponse, i64> {
        match self.exec_storage_write_checked(proc_id, handle_id, offset, data, usize::MAX) {
            Ok(ServiceResponseRef::BytesTransferred(n)) => Ok(ServiceResponse::BytesTransferred(n)),
            Ok(_) => unreachable!(),
            Err(DispatchIntoErr::Errno(e)) => Err(e),
            Err(DispatchIntoErr::Ipc(ipc)) => Err(ipc.as_errno()),
        }
    }

    fn exec_storage_truncate(
        &mut self,
        proc_id: u64,
        handle_id: u64,
        new_len: u32,
    ) -> Result<ServiceResponse, i64> {
        let Some(obj) = self.storage_objects.get_mut(&handle_id) else {
            return Err(EACCES);
        };
        if obj.proc_id != proc_id || !obj.allow_write {
            return Err(EACCES);
        }
        let new_len = new_len as usize;
        if new_len > obj.capacity_bytes {
            return Err(ENOSPC);
        }
        obj.data.resize(new_len, 0);
        Ok(ServiceResponse::Ack)
    }

    fn find_storage_ns_grant(
        &self,
        proc_id: u64,
        namespace: &str,
    ) -> Result<(usize, usize, bool), i64> {
        if !is_valid_namespace(namespace) {
            return Err(EINVAL);
        }
        for gid in self.proc_grant_ids(proc_id) {
            if let Some(ActiveGrant {
                cap:
                    NormalizedCapability::ScopedStorageNamespace {
                        namespace: ns,
                        max_bytes,
                        max_keys,
                        allow_write,
                    },
                ..
            }) = self.grants.get(&gid)
                && ns == namespace
            {
                return Ok((*max_bytes, *max_keys, *allow_write));
            }
        }
        Err(EACCES)
    }

    fn lookup_storage_ns_val(
        &self,
        proc_id: u64,
        namespace: &str,
        key: &str,
    ) -> Result<Option<&[u8]>, i64> {
        let _ = self.find_storage_ns_grant(proc_id, namespace)?;
        if !is_valid_pref_key(key) {
            return Err(EINVAL);
        }
        Ok(self
            .storage_namespaces
            .get(namespace)
            .and_then(|ns| ns.entries.get(key))
            .map(Vec::as_slice))
    }

    fn write_storage_ns_keys_into(
        &self,
        proc_id: u64,
        req_id: u64,
        kind: ServiceKind,
        op: u16,
        namespace: &str,
        out: &mut [u8],
    ) -> Result<usize, DispatchIntoErr> {
        self.find_storage_ns_grant(proc_id, namespace)
            .map_err(DispatchIntoErr::Errno)?;
        let mut sink = SliceSink { buf: out, pos: 0 };
        let header = ServiceIpcHeader {
            magic: CRANOS_ABI_IPC_MAGIC,
            version: CRANOS_ABI_IPC_VERSION,
            kind,
            op,
            flags: SERVICE_IPC_FLAG_RESPONSE,
            reserved: 0,
            req_id,
            status: 0,
            payload_len: 0,
        };
        encode_frame_into_sink(&mut sink, header, |s| {
            match self.storage_namespaces.get(namespace) {
                Some(ns) => {
                    if ns.entries.len() > MAX_STORAGE_NAMESPACE_KEYS {
                        return Err(IpcCodecError::PayloadTooLarge(ns.entries.len()));
                    }
                    s.write_u32(ns.entries.len() as u32)?;
                    for key in ns.entries.keys() {
                        s.write_len16_str(key)?;
                    }
                    Ok(())
                }
                None => s.write_u32(0),
            }
        })
        .map_err(DispatchIntoErr::Ipc)
    }

    fn exec_storage_ns_read(
        &self,
        proc_id: u64,
        namespace: &str,
        key: &str,
    ) -> Result<ServiceResponse, i64> {
        let val = self.lookup_storage_ns_val(proc_id, namespace, key)?;
        Ok(ServiceResponse::StorageBlob(val.map(<[u8]>::to_vec)))
    }

    fn exec_storage_ns_write(
        &mut self,
        proc_id: u64,
        namespace: &str,
        key: &str,
        data: &[u8],
    ) -> Result<ServiceResponse, i64> {
        let (max_bytes, max_keys, allow_write) = self.find_storage_ns_grant(proc_id, namespace)?;
        if !allow_write {
            return Err(EACCES);
        }
        if !is_valid_pref_key(key) {
            return Err(EINVAL);
        }
        if data.len() > MAX_STORAGE_OBJECT_BYTES {
            return Err(ENOSPC);
        }
        if !self.storage_namespaces.contains_key(namespace)
            && self.storage_namespaces.len() >= MAX_STORAGE_NAMESPACES
        {
            return Err(ENOSPC);
        }
        let entry_bytes = key.len().checked_add(data.len()).ok_or(ENOSPC)?;
        let current = self.storage_namespaces.get(namespace);
        let current_bytes = current.map_or(0, |ns| ns.total_bytes);
        let current_keys = current.map_or(0, |ns| ns.entries.len());
        let old_entry = current.and_then(|ns| ns.entries.get(key));
        let old_bytes = old_entry.map_or(0, |prev| key.len() + prev.len());
        if old_entry.is_none() && current_keys >= max_keys {
            return Err(ENOSPC);
        }
        let next_bytes = current_bytes
            .saturating_sub(old_bytes)
            .checked_add(entry_bytes)
            .ok_or(ENOSPC)?;
        if next_bytes > max_bytes {
            return Err(ENOSPC);
        }
        let ns_store = if let Some(ns) = self.storage_namespaces.get_mut(namespace) {
            ns
        } else {
            self.storage_namespaces
                .entry(String::from(namespace))
                .or_default()
        };
        if let Some(existing) = ns_store.entries.get_mut(key) {
            existing.clear();
            existing.extend_from_slice(data);
        } else {
            ns_store.entries.insert(String::from(key), data.to_vec());
        }
        ns_store.total_bytes = next_bytes;
        Ok(ServiceResponse::Ack)
    }

    fn exec_storage_ns_delete(
        &mut self,
        proc_id: u64,
        namespace: &str,
        key: &str,
    ) -> Result<ServiceResponse, i64> {
        let (_, _, allow_write) = self.find_storage_ns_grant(proc_id, namespace)?;
        if !allow_write {
            return Err(EACCES);
        }
        if !is_valid_pref_key(key) {
            return Err(EINVAL);
        }
        if let Some(ns_store) = self.storage_namespaces.get_mut(namespace)
            && let Some(prev) = ns_store.entries.remove(key)
        {
            ns_store.total_bytes = ns_store.total_bytes.saturating_sub(key.len() + prev.len());
            if ns_store.entries.is_empty() {
                self.storage_namespaces.remove(namespace);
            }
        }
        Ok(ServiceResponse::Ack)
    }

    fn exec_storage_ns_list(&self, proc_id: u64, namespace: &str) -> Result<ServiceResponse, i64> {
        let _ = self.find_storage_ns_grant(proc_id, namespace)?;
        let keys = match self.storage_namespaces.get(namespace) {
            Some(ns) => {
                let mut out = Vec::with_capacity(ns.entries.len());
                for k in ns.entries.keys() {
                    out.push(String::from(k.as_str()));
                }
                out
            }
            None => Vec::new(),
        };
        Ok(ServiceResponse::PreferencesKeys(keys))
    }
}

fn push_bounded_mic(buf: &mut MicBuffer, capacity_bytes: usize, pcm: &[u8]) {
    let aligned = pcm.len() & !1;
    buf.push_pcm(&pcm[..aligned]);
    trim_mic_to_capacity(buf, capacity_bytes);
}

fn trim_mic_to_capacity(buf: &mut MicBuffer, capacity_bytes: usize) {
    let mut excess = buf.buffered_bytes().saturating_sub(capacity_bytes);
    if excess > 0 {
        let mut scratch = [0u8; 512];
        let mut drop_len = excess.next_multiple_of(2).min(buf.buffered_bytes());
        while drop_len > 0 {
            let chunk = drop_len.min(scratch.len()) & !1;
            if chunk == 0 {
                break;
            }
            let n = buf.read_pcm(&mut scratch[..chunk]);
            if n == 0 {
                break;
            }
            drop_len = drop_len.saturating_sub(n);
            excess = excess.saturating_sub(n);
        }
        let _ = excess;
    }
}

enum DispatchIntoErr {
    Ipc(IpcCodecError),
    Errno(i64),
}

fn validate_tls_reply(reply: &TlsHttpReply, max_resp_bytes: usize) -> Result<(), DispatchIntoErr> {
    if reply.headers.len() > MAX_HTTP_HEADERS
        || reply
            .headers
            .iter()
            .any(|(k, v)| !is_valid_http_header_name(k) || !is_valid_http_header_value(v))
    {
        return Err(DispatchIntoErr::Errno(EIO));
    }
    let resp_bytes =
        total_http_bytes(0, &reply.headers, reply.body.len()).map_err(DispatchIntoErr::Errno)?;
    if resp_bytes > max_resp_bytes {
        return Err(DispatchIntoErr::Errno(ENOSPC));
    }
    Ok(())
}

fn encoded_tls_reply_len(reply: &TlsHttpReply) -> Result<usize, IpcCodecError> {
    if reply.headers.len() > MAX_HTTP_HEADERS {
        return Err(IpcCodecError::PayloadTooLarge(reply.headers.len()));
    }
    let mut n = 4usize;
    for (k, v) in &reply.headers {
        n = n
            .saturating_add(checked_len16_field(k.len())?)
            .saturating_add(checked_len16_field(v.len())?);
    }
    let payload_len = n.saturating_add(checked_len32_field(reply.body.len())?);
    if payload_len > SERVICE_IPC_MAX_PAYLOAD {
        return Err(IpcCodecError::PayloadTooLarge(payload_len));
    }
    Ok(SERVICE_IPC_HEADER_LEN + payload_len)
}

fn total_http_bytes(
    path_len: usize,
    headers: &[(String, String)],
    body_len: usize,
) -> Result<usize, i64> {
    let mut sum = path_len.checked_add(body_len).ok_or(ENOSPC)?;
    for (k, v) in headers {
        sum = sum
            .checked_add(k.len())
            .and_then(|n| n.checked_add(v.len()))
            .ok_or(ENOSPC)?;
    }
    Ok(sum)
}

fn is_valid_namespace(ns: &str) -> bool {
    !ns.is_empty()
        && ns.len() <= MAX_PREFS_NAMESPACE_LEN
        && !ns.starts_with('.')
        && !ns.ends_with('.')
        && !ns.contains("..")
        && ns
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn is_valid_pref_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= MAX_PREFS_KEY_LEN
        && !key.contains("..")
        && !key
            .chars()
            .any(|c| c.is_control() || matches!(c, '/' | '\\' | '\0'))
}

fn is_valid_pref_value(val: &str) -> bool {
    val.len() <= MAX_PREFS_VALUE_LEN && !val.as_bytes().contains(&0)
}

fn normalize_host_into_buf<'a>(
    host: &str,
    out: &'a mut [u8; MAX_HTTP_HOST_LEN],
) -> Option<&'a str> {
    if host.is_empty()
        || host.len() > MAX_HTTP_HOST_LEN
        || host.starts_with('.')
        || host.ends_with('.')
        || host.contains("..")
    {
        return None;
    }
    let mut pos = 0usize;
    for label in host.split('.') {
        if label.is_empty()
            || label.len() > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return None;
        }
        if pos > 0 {
            out[pos] = b'.';
            pos += 1;
        }
        for b in label.bytes() {
            out[pos] = b.to_ascii_lowercase();
            pos += 1;
        }
    }
    core::str::from_utf8(&out[..pos]).ok()
}

fn normalize_and_validate_host(host: &str) -> Option<String> {
    let mut buf = [0u8; MAX_HTTP_HOST_LEN];
    let norm = normalize_host_into_buf(host, &mut buf)?;
    Some(String::from(norm))
}

fn is_valid_http_path(path: &str) -> bool {
    if !path.starts_with('/') || path.len() > MAX_HTTP_PATH_LEN {
        return false;
    }
    if !path
        .bytes()
        .all(|b| (0x21..=0x7E).contains(&b) && b != b'\\')
    {
        return false;
    }
    let route = path.split(['?', '#']).next().unwrap_or(path);
    !route.split('/').any(|seg| seg == "..")
}

fn is_valid_http_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_HTTP_HEADER_NAME_LEN
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

fn is_valid_http_header_value(val: &str) -> bool {
    val.len() <= MAX_HTTP_HEADER_VALUE_LEN
        && val
            .bytes()
            .all(|b| b == b'\t' || (0x20..=0x7E).contains(&b))
}
