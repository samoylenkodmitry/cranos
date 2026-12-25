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

use alloc::{
    collections::{BTreeMap, BTreeSet, VecDeque},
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
}

impl ServiceRequest {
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
            | Self::StorageTruncate { .. } => ServiceKind::ScopedStorage,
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
}

enum ByteSink<'a> {
    Owned(Vec<u8>),
    Borrowed { buf: &'a mut [u8], pos: usize },
}

impl<'a> ByteSink<'a> {
    fn len(&self) -> usize {
        match self {
            Self::Owned(v) => v.len(),
            Self::Borrowed { pos, .. } => *pos,
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), IpcCodecError> {
        let next = self
            .len()
            .checked_add(bytes.len())
            .ok_or(IpcCodecError::PayloadTooLarge(usize::MAX))?;
        if next > SERVICE_IPC_MAX_FRAME {
            return Err(IpcCodecError::PayloadTooLarge(
                next.saturating_sub(SERVICE_IPC_HEADER_LEN),
            ));
        }
        match self {
            Self::Owned(v) => v.extend_from_slice(bytes),
            Self::Borrowed { buf, pos } => {
                let end = *pos + bytes.len();
                if end > buf.len() {
                    return Err(IpcCodecError::OutputBufferTooSmall {
                        needed: end,
                        available: buf.len(),
                    });
                }
                buf[*pos..end].copy_from_slice(bytes);
                *pos = end;
            }
        }
        Ok(())
    }

    fn write_u8(&mut self, val: u8) -> Result<(), IpcCodecError> {
        self.write_bytes(&[val])
    }

    fn write_u16(&mut self, val: u16) -> Result<(), IpcCodecError> {
        self.write_bytes(&val.to_le_bytes())
    }

    fn write_u32(&mut self, val: u32) -> Result<(), IpcCodecError> {
        self.write_bytes(&val.to_le_bytes())
    }

    fn write_u64(&mut self, val: u64) -> Result<(), IpcCodecError> {
        self.write_bytes(&val.to_le_bytes())
    }

    fn write_bool(&mut self, val: bool) -> Result<(), IpcCodecError> {
        self.write_u8(u8::from(val))
    }

    fn write_len16_bytes(&mut self, bytes: &[u8]) -> Result<(), IpcCodecError> {
        let len = u16::try_from(bytes.len())
            .map_err(|_| IpcCodecError::PayloadTooLarge(bytes.len()))?;
        self.write_u16(len)?;
        self.write_bytes(bytes)
    }

    fn write_len16_str(&mut self, s: &str) -> Result<(), IpcCodecError> {
        self.write_len16_bytes(s.as_bytes())
    }

    fn write_len32_bytes(&mut self, bytes: &[u8]) -> Result<(), IpcCodecError> {
        let len = u32::try_from(bytes.len())
            .map_err(|_| IpcCodecError::PayloadTooLarge(bytes.len()))?;
        self.write_u32(len)?;
        self.write_bytes(bytes)
    }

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

    fn patch_header(&mut self, header: [u8; SERVICE_IPC_HEADER_LEN]) -> Result<(), IpcCodecError> {
        match self {
            Self::Owned(v) => {
                v[..SERVICE_IPC_HEADER_LEN].copy_from_slice(&header);
            }
            Self::Borrowed { buf, .. } => {
                if buf.len() < SERVICE_IPC_HEADER_LEN {
                    return Err(IpcCodecError::OutputBufferTooSmall {
                        needed: SERVICE_IPC_HEADER_LEN,
                        available: buf.len(),
                    });
                }
                buf[..SERVICE_IPC_HEADER_LEN].copy_from_slice(&header);
            }
        }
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

    fn read_len16_bytes(&mut self, max_len: usize) -> Result<Vec<u8>, IpcCodecError> {
        let len = usize::from(self.read_u16()?);
        if len > max_len {
            return Err(IpcCodecError::PayloadTooLarge(len));
        }
        if len > self.remaining() {
            return Err(IpcCodecError::TruncatedPayload);
        }
        Ok(self.read_exact(len)?.to_vec())
    }

    fn read_len16_str(&mut self, max_len: usize) -> Result<String, IpcCodecError> {
        let raw = self.read_len16_bytes(max_len)?;
        String::from_utf8(raw).map_err(|_| IpcCodecError::MalformedPayload)
    }

    fn read_len32_bytes(&mut self, max_len: usize) -> Result<Vec<u8>, IpcCodecError> {
        let len = usize::try_from(self.read_u32()?)
            .map_err(|_| IpcCodecError::PayloadTooLarge(usize::MAX))?;
        if len > max_len {
            return Err(IpcCodecError::PayloadTooLarge(len));
        }
        if len > self.remaining() {
            return Err(IpcCodecError::TruncatedPayload);
        }
        Ok(self.read_exact(len)?.to_vec())
    }

    fn read_len32_str(&mut self, max_len: usize) -> Result<String, IpcCodecError> {
        let raw = self.read_len32_bytes(max_len)?;
        String::from_utf8(raw).map_err(|_| IpcCodecError::MalformedPayload)
    }

    fn read_headers(&mut self) -> Result<Vec<(String, String)>, IpcCodecError> {
        let count = usize::from(self.read_u16()?);
        if count > MAX_HTTP_HEADERS {
            return Err(IpcCodecError::PayloadTooLarge(count));
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let name = self.read_len16_str(MAX_HTTP_HEADER_NAME_LEN)?;
            let val = self.read_len16_str(MAX_HTTP_HEADER_VALUE_LEN)?;
            out.push((name, val));
        }
        Ok(out)
    }

    fn finish(self) -> Result<(), IpcCodecError> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(IpcCodecError::TrailingBytes)
        }
    }
}

fn encode_request_payload(sink: &mut ByteSink<'_>, req: &ServiceRequest) -> Result<(), IpcCodecError> {
    match req {
        ServiceRequest::PreferencesGet { namespace, key }
        | ServiceRequest::PreferencesRemove { namespace, key } => {
            sink.write_len16_str(namespace)?;
            sink.write_len16_str(key)?;
        }
        ServiceRequest::PreferencesSet {
            namespace,
            key,
            value,
        } => {
            sink.write_len16_str(namespace)?;
            sink.write_len16_str(key)?;
            sink.write_len32_str(value)?;
        }
        ServiceRequest::PreferencesKeys { namespace } => {
            sink.write_len16_str(namespace)?;
        }
        ServiceRequest::AudioOpenStream {
            sample_rate_hz,
            channels,
        } => {
            sink.write_u32(*sample_rate_hz)?;
            sink.write_u8(*channels)?;
            // Explicit zero-reserved padding bytes for fixed 8-byte open payload.
            sink.write_bytes(&[0u8; 3])?;
        }
        ServiceRequest::AudioWritePcm { lease_id, pcm } => {
            sink.write_u64(*lease_id)?;
            sink.write_len32_bytes(pcm)?;
        }
        ServiceRequest::AudioCloseStream { lease_id }
        | ServiceRequest::MicCloseStream { lease_id }
        | ServiceRequest::CameraAcquireFrame { lease_id }
        | ServiceRequest::CameraReleaseLease { lease_id } => {
            sink.write_u64(*lease_id)?;
        }
        ServiceRequest::MicOpenStream => {}
        ServiceRequest::MicReadPcm {
            lease_id,
            max_bytes,
        } => {
            sink.write_u64(*lease_id)?;
            sink.write_u32(*max_bytes)?;
        }
        ServiceRequest::CameraAcquireLease { device_id } => {
            sink.write_u32(*device_id)?;
        }
        ServiceRequest::CameraReleaseFrame { lease_id, frame_id } => {
            sink.write_u64(*lease_id)?;
            sink.write_u64(*frame_id)?;
        }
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
        }
        ServiceRequest::StorageStat { handle_id } => {
            sink.write_u64(*handle_id)?;
        }
        ServiceRequest::StorageRead {
            handle_id,
            offset,
            len,
        } => {
            sink.write_u64(*handle_id)?;
            sink.write_u32(*offset)?;
            sink.write_u32(*len)?;
        }
        ServiceRequest::StorageWrite {
            handle_id,
            offset,
            data,
        } => {
            sink.write_u64(*handle_id)?;
            sink.write_u32(*offset)?;
            sink.write_len32_bytes(data)?;
        }
        ServiceRequest::StorageTruncate { handle_id, new_len } => {
            sink.write_u64(*handle_id)?;
            sink.write_u32(*new_len)?;
        }
    }
    Ok(())
}

fn encode_response_payload(
    sink: &mut ByteSink<'_>,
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
    }
    Ok(())
}

fn encode_frame_into_sink(
    sink: &mut ByteSink<'_>,
    header: ServiceIpcHeader,
    write_payload: impl FnOnce(&mut ByteSink<'_>) -> Result<(), IpcCodecError>,
) -> Result<usize, IpcCodecError> {
    sink.write_bytes(&[0u8; SERVICE_IPC_HEADER_LEN])?;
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

/// Encodes a versioned Ring-3 request frame into an owned byte buffer.
pub fn encode_request_frame(req_id: u64, req: &ServiceRequest) -> Result<Vec<u8>, IpcCodecError> {
    if req_id == 0 {
        return Err(IpcCodecError::InvalidRequestId);
    }
    let mut sink = ByteSink::Owned(Vec::with_capacity(64));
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
    let _ = encode_frame_into_sink(&mut sink, header, |s| encode_request_payload(s, req))?;
    match sink {
        ByteSink::Owned(v) => Ok(v),
        ByteSink::Borrowed { .. } => unreachable!(),
    }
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
    let mut sink = ByteSink::Borrowed { buf: out, pos: 0 };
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

/// Strictly decodes and validates a framed request without mutating any state.
pub fn decode_request_frame(raw: &[u8]) -> Result<(u64, ServiceRequest), IpcCodecError> {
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
        (ServiceKind::Preferences, OP_PREFS_GET) => ServiceRequest::PreferencesGet {
            namespace: r.read_len16_str(MAX_PREFS_NAMESPACE_LEN)?,
            key: r.read_len16_str(MAX_PREFS_KEY_LEN)?,
        },
        (ServiceKind::Preferences, OP_PREFS_SET) => ServiceRequest::PreferencesSet {
            namespace: r.read_len16_str(MAX_PREFS_NAMESPACE_LEN)?,
            key: r.read_len16_str(MAX_PREFS_KEY_LEN)?,
            value: r.read_len32_str(MAX_PREFS_VALUE_LEN)?,
        },
        (ServiceKind::Preferences, OP_PREFS_REMOVE) => ServiceRequest::PreferencesRemove {
            namespace: r.read_len16_str(MAX_PREFS_NAMESPACE_LEN)?,
            key: r.read_len16_str(MAX_PREFS_KEY_LEN)?,
        },
        (ServiceKind::Preferences, OP_PREFS_KEYS) => ServiceRequest::PreferencesKeys {
            namespace: r.read_len16_str(MAX_PREFS_NAMESPACE_LEN)?,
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
            ServiceRequest::AudioOpenStream {
                sample_rate_hz,
                channels,
            }
        }
        (ServiceKind::AudioPlayback, OP_AUDIO_WRITE) => ServiceRequest::AudioWritePcm {
            lease_id: r.read_u64()?,
            pcm: r.read_len32_bytes(SERVICE_IPC_MAX_PAYLOAD)?,
        },
        (ServiceKind::AudioPlayback, OP_AUDIO_CLOSE) => ServiceRequest::AudioCloseStream {
            lease_id: r.read_u64()?,
        },
        (ServiceKind::MicStream, OP_MIC_OPEN) => ServiceRequest::MicOpenStream,
        (ServiceKind::MicStream, OP_MIC_READ) => ServiceRequest::MicReadPcm {
            lease_id: r.read_u64()?,
            max_bytes: r.read_u32()?,
        },
        (ServiceKind::MicStream, OP_MIC_CLOSE) => ServiceRequest::MicCloseStream {
            lease_id: r.read_u64()?,
        },
        (ServiceKind::CameraLease, OP_CAM_ACQUIRE_LEASE) => ServiceRequest::CameraAcquireLease {
            device_id: r.read_u32()?,
        },
        (ServiceKind::CameraLease, OP_CAM_ACQUIRE_FRAME) => ServiceRequest::CameraAcquireFrame {
            lease_id: r.read_u64()?,
        },
        (ServiceKind::CameraLease, OP_CAM_RELEASE_FRAME) => ServiceRequest::CameraReleaseFrame {
            lease_id: r.read_u64()?,
            frame_id: r.read_u64()?,
        },
        (ServiceKind::CameraLease, OP_CAM_RELEASE_LEASE) => ServiceRequest::CameraReleaseLease {
            lease_id: r.read_u64()?,
        },
        (ServiceKind::TlsHttp, OP_TLS_HTTP_REQUEST) => {
            let method_raw = r.read_u8()?;
            let method =
                HttpMethod::from_u8(method_raw).ok_or(IpcCodecError::MalformedPayload)?;
            let reserved = r.read_u8()?;
            if reserved != 0 {
                return Err(IpcCodecError::NonZeroReserved(u32::from(reserved)));
            }
            let port = r.read_u16()?;
            let host = r.read_len16_str(MAX_HTTP_HOST_LEN)?;
            let path = r.read_len16_str(MAX_HTTP_PATH_LEN)?;
            let headers = r.read_headers()?;
            let body = r.read_len32_bytes(SERVICE_IPC_MAX_PAYLOAD)?;
            ServiceRequest::TlsHttpRequest {
                method,
                host,
                port,
                path,
                headers,
                body,
            }
        }
        (ServiceKind::ScopedStorage, OP_STORAGE_STAT) => ServiceRequest::StorageStat {
            handle_id: r.read_u64()?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_READ) => ServiceRequest::StorageRead {
            handle_id: r.read_u64()?,
            offset: r.read_u32()?,
            len: r.read_u32()?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_WRITE) => ServiceRequest::StorageWrite {
            handle_id: r.read_u64()?,
            offset: r.read_u32()?,
            data: r.read_len32_bytes(SERVICE_IPC_MAX_PAYLOAD)?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_TRUNCATE) => ServiceRequest::StorageTruncate {
            handle_id: r.read_u64()?,
            new_len: r.read_u32()?,
        },
        (kind, op) => return Err(IpcCodecError::UnsupportedOp { kind, op }),
    };
    r.finish()?;
    Ok((hdr.req_id, req))
}

/// Encodes a versioned kernel -> Ring-3 response frame.
pub fn encode_response_frame(
    req_id: u64,
    kind: ServiceKind,
    op: u16,
    result: &Result<ServiceResponse, i64>,
) -> Result<Vec<u8>, IpcCodecError> {
    if req_id == 0 {
        return Err(IpcCodecError::InvalidRequestId);
    }
    if !is_valid_op(kind, op) {
        return Err(IpcCodecError::UnsupportedOp { kind, op });
    }
    let status = match result {
        Ok(_) => 0i32,
        Err(errno) => {
            let code = i32::try_from(*errno).map_err(|_| IpcCodecError::InvalidStatus(-1))?;
            if code >= 0 {
                return Err(IpcCodecError::InvalidStatus(code));
            }
            code
        }
    };
    let mut sink = ByteSink::Owned(Vec::with_capacity(64));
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
    match sink {
        ByteSink::Owned(v) => Ok(v),
        ByteSink::Borrowed { .. } => unreachable!(),
    }
}

/// Decodes and validates a kernel -> Ring-3 response frame.
pub fn decode_response_frame(
    raw: &[u8],
) -> Result<(u64, ServiceKind, u16, Result<ServiceResponse, i64>), IpcCodecError> {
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
            0 => ServiceResponse::PreferencesValue(None),
            1 => ServiceResponse::PreferencesValue(Some(r.read_len32_str(MAX_PREFS_VALUE_LEN)?)),
            _ => return Err(IpcCodecError::MalformedPayload),
        },
        (ServiceKind::Preferences, OP_PREFS_KEYS) => {
            let count = usize::try_from(r.read_u32()?)
                .map_err(|_| IpcCodecError::PayloadTooLarge(usize::MAX))?;
            if count > MAX_PREFS_NAMESPACE_KEYS {
                return Err(IpcCodecError::PayloadTooLarge(count));
            }
            let mut keys = Vec::with_capacity(count);
            for _ in 0..count {
                keys.push(r.read_len16_str(MAX_PREFS_KEY_LEN)?);
            }
            ServiceResponse::PreferencesKeys(keys)
        }
        (ServiceKind::Preferences, OP_PREFS_SET | OP_PREFS_REMOVE)
        | (ServiceKind::AudioPlayback, OP_AUDIO_CLOSE)
        | (ServiceKind::MicStream, OP_MIC_CLOSE)
        | (ServiceKind::CameraLease, OP_CAM_RELEASE_FRAME | OP_CAM_RELEASE_LEASE)
        | (ServiceKind::ScopedStorage, OP_STORAGE_TRUNCATE) => ServiceResponse::Ack,
        (ServiceKind::AudioPlayback, OP_AUDIO_OPEN)
        | (ServiceKind::MicStream, OP_MIC_OPEN) => ServiceResponse::StreamOpened {
            lease_id: r.read_u64()?,
            max_chunk_bytes: r.read_u32()?,
        },
        (ServiceKind::AudioPlayback, OP_AUDIO_WRITE)
        | (ServiceKind::ScopedStorage, OP_STORAGE_WRITE) => {
            ServiceResponse::BytesTransferred(r.read_u32()?)
        }
        (ServiceKind::MicStream, OP_MIC_READ)
        | (ServiceKind::ScopedStorage, OP_STORAGE_READ) => {
            ServiceResponse::DataChunk(r.read_len32_bytes(SERVICE_IPC_MAX_PAYLOAD)?)
        }
        (ServiceKind::CameraLease, OP_CAM_ACQUIRE_LEASE) => ServiceResponse::CameraLeaseAcquired {
            lease_id: r.read_u64()?,
            max_frame_bytes: r.read_u32()?,
        },
        (ServiceKind::CameraLease, OP_CAM_ACQUIRE_FRAME) => ServiceResponse::CameraFrameAcquired {
            frame_id: r.read_u64()?,
            seq: r.read_u64()?,
            width: r.read_u32()?,
            height: r.read_u32()?,
            bytes: r.read_len32_bytes(SERVICE_IPC_MAX_PAYLOAD)?,
        },
        (ServiceKind::TlsHttp, OP_TLS_HTTP_REQUEST) => ServiceResponse::TlsHttpResponse {
            status_code: r.read_u16()?,
            headers: r.read_headers()?,
            body: r.read_len32_bytes(SERVICE_IPC_MAX_PAYLOAD)?,
        },
        (ServiceKind::ScopedStorage, OP_STORAGE_STAT) => ServiceResponse::StorageInfo {
            size: r.read_u64()?,
            capacity: r.read_u64()?,
            writable: r.read_bool()?,
        },
        (kind, op) => return Err(IpcCodecError::UnsupportedOp { kind, op }),
    };
    r.finish()?;
    Ok((hdr.req_id, hdr.kind, hdr.op, Ok(resp)))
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
                OP_STORAGE_STAT | OP_STORAGE_READ | OP_STORAGE_WRITE | OP_STORAGE_TRUNCATE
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
                OP_STORAGE_TRUNCATE,
                ServiceResponse::Ack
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
}

/// Single captured camera frame returned to an authorized [`CameraLease`] holder.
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

    fn on_mic_fill(&mut self, _proc_id: u64, _lease_id: u64, _buf: &mut MicBuffer) -> Result<(), i64> {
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
    inflight_frames: BTreeSet<u64>,
    next_seq: u64,
}

struct ScopedStorageState {
    proc_id: u64,
    capacity_bytes: usize,
    allow_write: bool,
    data: Vec<u8>,
}

/// Capability-scoped multi-process broker for Ring-3 `cranpose-services` IPC.
pub struct ServiceBroker {
    next_id: u64,
    grants: BTreeMap<u64, ActiveGrant>,
    proc_grants: BTreeMap<u64, BTreeSet<u64>>,
    prefs_store: BTreeMap<String, ScopedPrefsNamespace>,
    audio_streams: BTreeMap<u64, AudioStreamState>,
    mic_streams: BTreeMap<u64, MicStreamState>,
    camera_leases: BTreeMap<u64, CameraLeaseState>,
    camera_feeds: BTreeMap<u32, VecDeque<CameraFrame>>,
    storage_objects: BTreeMap<u64, ScopedStorageState>,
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
            grants: BTreeMap::new(),
            proc_grants: BTreeMap::new(),
            prefs_store: BTreeMap::new(),
            audio_streams: BTreeMap::new(),
            mic_streams: BTreeMap::new(),
            camera_leases: BTreeMap::new(),
            camera_feeds: BTreeMap::new(),
            storage_objects: BTreeMap::new(),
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
        let existing_count = self.proc_grants.get(&proc_id).map_or(0, BTreeSet::len);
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
        self.proc_grants.entry(proc_id).or_default().insert(id);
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
        if let Some(set) = self.proc_grants.get_mut(&proc_id) {
            set.remove(&grant_id.0);
            if set.is_empty() {
                self.proc_grants.remove(&proc_id);
            }
        }
        self.grants_revoked = self.grants_revoked.saturating_add(1);
        let mut summary = RevocationSummary {
            grants_revoked: 1,
            ..Default::default()
        };
        self.reclaim_grant_resources(proc_id, grant_id.0, &mut summary, provider);
        summary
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
        for gid in grant_ids {
            if self.grants.remove(&gid).is_some() {
                summary.grants_revoked += 1;
                self.grants_revoked = self.grants_revoked.saturating_add(1);
                self.reclaim_grant_resources(proc_id, gid, &mut summary, provider);
            }
        }
        summary
    }

    fn reclaim_grant_resources(
        &mut self,
        proc_id: u64,
        grant_id: u64,
        summary: &mut RevocationSummary,
        provider: &mut dyn ServiceProvider,
    ) {
        let audio_ids: Vec<u64> = self
            .audio_streams
            .iter()
            .filter_map(|(&id, s)| (s.grant_id == grant_id).then_some(id))
            .collect();
        for lease_id in audio_ids {
            if self.audio_streams.remove(&lease_id).is_some() {
                summary.audio_streams_closed += 1;
                provider.on_audio_close(proc_id, lease_id);
            }
        }

        let mic_ids: Vec<u64> = self
            .mic_streams
            .iter()
            .filter_map(|(&id, s)| (s.grant_id == grant_id).then_some(id))
            .collect();
        for lease_id in mic_ids {
            if let Some(mut stream) = self.mic_streams.remove(&lease_id) {
                stream.buffer.clear();
                summary.mic_streams_closed += 1;
            }
        }

        let cam_ids: Vec<u64> = self
            .camera_leases
            .iter()
            .filter_map(|(&id, s)| (s.grant_id == grant_id).then_some(id))
            .collect();
        for lease_id in cam_ids {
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

        if self.storage_objects.remove(&grant_id).is_some() {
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
        let queue = self.camera_feeds.entry(device_id).or_default();
        while queue.len() >= MAX_QUEUED_CAMERA_FRAMES_PER_DEVICE {
            let _ = queue.pop_front();
        }
        queue.push_back(frame);
        Ok(())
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
        let (req_id, req) = decode_request_frame(raw)?;
        let kind = req.kind();
        let op = req.op();
        let result = self.execute_with(proc_id, req, provider);
        encode_response_frame(req_id, kind, op, &result)
    }

    /// Executes a typed [`ServiceRequest`] on behalf of `proc_id` with [`NoopServiceProvider`].
    pub fn execute(
        &mut self,
        proc_id: u64,
        req: ServiceRequest,
    ) -> Result<ServiceResponse, i64> {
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
        if proc_id == 0 {
            self.unauthorized_attempts = self.unauthorized_attempts.saturating_add(1);
            return Err(EACCES);
        }
        let res = match req {
            ServiceRequest::PreferencesGet { namespace, key } => {
                self.exec_prefs_get(proc_id, &namespace, &key)
            }
            ServiceRequest::PreferencesSet {
                namespace,
                key,
                value,
            } => self.exec_prefs_set(proc_id, &namespace, &key, &value),
            ServiceRequest::PreferencesRemove { namespace, key } => {
                self.exec_prefs_remove(proc_id, &namespace, &key)
            }
            ServiceRequest::PreferencesKeys { namespace } => {
                self.exec_prefs_keys(proc_id, &namespace)
            }
            ServiceRequest::AudioOpenStream {
                sample_rate_hz,
                channels,
            } => self.exec_audio_open(proc_id, sample_rate_hz, channels),
            ServiceRequest::AudioWritePcm { lease_id, pcm } => {
                self.exec_audio_write(proc_id, lease_id, &pcm, provider)
            }
            ServiceRequest::AudioCloseStream { lease_id } => {
                self.exec_audio_close(proc_id, lease_id, provider)
            }
            ServiceRequest::MicOpenStream => self.exec_mic_open(proc_id),
            ServiceRequest::MicReadPcm {
                lease_id,
                max_bytes,
            } => self.exec_mic_read(proc_id, lease_id, max_bytes, provider),
            ServiceRequest::MicCloseStream { lease_id } => self.exec_mic_close(proc_id, lease_id),
            ServiceRequest::CameraAcquireLease { device_id } => {
                self.exec_camera_acquire_lease(proc_id, device_id)
            }
            ServiceRequest::CameraAcquireFrame { lease_id } => {
                self.exec_camera_acquire_frame(proc_id, lease_id, provider)
            }
            ServiceRequest::CameraReleaseFrame { lease_id, frame_id } => {
                self.exec_camera_release_frame(proc_id, lease_id, frame_id, provider)
            }
            ServiceRequest::CameraReleaseLease { lease_id } => {
                self.exec_camera_release_lease(proc_id, lease_id, provider)
            }
            ServiceRequest::TlsHttpRequest {
                method,
                host,
                port,
                path,
                headers,
                body,
            } => self.exec_tls_http(proc_id, method, &host, port, &path, &headers, &body, provider),
            ServiceRequest::StorageStat { handle_id } => self.exec_storage_stat(proc_id, handle_id),
            ServiceRequest::StorageRead {
                handle_id,
                offset,
                len,
            } => self.exec_storage_read(proc_id, handle_id, offset, len),
            ServiceRequest::StorageWrite {
                handle_id,
                offset,
                data,
            } => self.exec_storage_write(proc_id, handle_id, offset, &data),
            ServiceRequest::StorageTruncate { handle_id, new_len } => {
                self.exec_storage_truncate(proc_id, handle_id, new_len)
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

    fn exec_prefs_get(
        &self,
        proc_id: u64,
        namespace: &str,
        key: &str,
    ) -> Result<ServiceResponse, i64> {
        let _ = self.find_prefs_grant(proc_id, namespace)?;
        if !is_valid_pref_key(key) {
            return Err(EINVAL);
        }
        let val = self
            .prefs_store
            .get(namespace)
            .and_then(|ns| ns.entries.get(key))
            .cloned();
        Ok(ServiceResponse::PreferencesValue(val))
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
        let ns_store = self
            .prefs_store
            .entry(String::from(namespace))
            .or_default();
        ns_store
            .entries
            .insert(String::from(key), String::from(value));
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
        let keys = self
            .prefs_store
            .get(namespace)
            .map(|ns| ns.entries.keys().cloned().collect())
            .unwrap_or_default();
        Ok(ServiceResponse::PreferencesKeys(keys))
    }

    fn exec_audio_open(
        &mut self,
        proc_id: u64,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<ServiceResponse, i64> {
        if !matches!(channels, 1 | 2) || !(8_000..=192_000).contains(&sample_rate_hz) {
            return Err(EINVAL);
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
            return Err(EACCES);
        }
        let Some((grant_id, max_chunk_bytes)) = chosen else {
            return Err(EAGAIN);
        };
        if self.audio_streams.len() >= MAX_TOTAL_AUDIO_STREAMS {
            return Err(EAGAIN);
        }
        let lease_id = self.alloc_id()?;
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
        Ok(ServiceResponse::StreamOpened {
            lease_id,
            max_chunk_bytes: max_chunk_bytes as u32,
        })
    }

    fn exec_audio_write(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        pcm: &[u8],
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        let Some(stream) = self.audio_streams.get(&lease_id) else {
            return Err(EACCES);
        };
        if stream.proc_id != proc_id {
            return Err(EACCES);
        }
        let frame_bytes = usize::from(stream.channels) * 2;
        if pcm.is_empty() || !pcm.len().is_multiple_of(frame_bytes) {
            return Err(EINVAL);
        }
        if pcm.len() > stream.max_chunk_bytes {
            return Err(ENOSPC);
        }
        provider.on_audio_write(
            proc_id,
            lease_id,
            stream.sample_rate_hz,
            stream.channels,
            pcm,
        )?;
        self.audio_bytes_written = self.audio_bytes_written.saturating_add(pcm.len() as u64);
        Ok(ServiceResponse::BytesTransferred(pcm.len() as u32))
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

    fn exec_mic_open(&mut self, proc_id: u64) -> Result<ServiceResponse, i64> {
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
            return Err(EACCES);
        }
        let Some((grant_id, max_chunk_bytes, buffer_capacity_bytes)) = chosen else {
            return Err(EAGAIN);
        };
        if self.mic_streams.len() >= MAX_TOTAL_MIC_STREAMS {
            return Err(EAGAIN);
        }
        let lease_id = self.alloc_id()?;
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
        Ok(ServiceResponse::StreamOpened {
            lease_id,
            max_chunk_bytes: max_chunk_bytes as u32,
        })
    }

    fn exec_mic_read(
        &mut self,
        proc_id: u64,
        lease_id: u64,
        max_bytes: u32,
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        let Some(stream) = self.mic_streams.get_mut(&lease_id) else {
            return Err(EACCES);
        };
        if stream.proc_id != proc_id {
            return Err(EACCES);
        }
        let req_len = max_bytes as usize;
        if req_len == 0 || !req_len.is_multiple_of(2) {
            return Err(EINVAL);
        }
        if req_len > stream.max_chunk_bytes {
            return Err(ENOSPC);
        }
        provider.on_mic_fill(proc_id, lease_id, &mut stream.buffer)?;
        trim_mic_to_capacity(&mut stream.buffer, stream.buffer_capacity_bytes);
        let avail = req_len.min(stream.buffer.buffered_bytes()) & !1;
        let mut out = vec![0u8; avail];
        let n = stream.buffer.read_pcm(&mut out);
        out.truncate(n);
        self.mic_bytes_read = self.mic_bytes_read.saturating_add(n as u64);
        Ok(ServiceResponse::DataChunk(out))
    }

    fn exec_mic_close(&mut self, proc_id: u64, lease_id: u64) -> Result<ServiceResponse, i64> {
        let Some(stream) = self.mic_streams.get(&lease_id) else {
            return Err(EACCES);
        };
        if stream.proc_id != proc_id {
            return Err(EACCES);
        }
        if let Some(mut stream) = self.mic_streams.remove(&lease_id) {
            stream.buffer.clear();
        }
        Ok(ServiceResponse::Ack)
    }

    fn exec_camera_acquire_lease(
        &mut self,
        proc_id: u64,
        device_id: u32,
    ) -> Result<ServiceResponse, i64> {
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
            return Err(EACCES);
        }
        let Some((grant_id, max_frame_bytes, max_inflight_frames)) = chosen else {
            return Err(EAGAIN);
        };
        if self.camera_leases.len() >= MAX_TOTAL_CAMERA_LEASES {
            return Err(EAGAIN);
        }
        let lease_id = self.alloc_id()?;
        self.camera_leases.insert(
            lease_id,
            CameraLeaseState {
                proc_id,
                grant_id,
                device_id,
                max_frame_bytes,
                max_inflight_frames,
                inflight_frames: BTreeSet::new(),
                next_seq: 1,
            },
        );
        Ok(ServiceResponse::CameraLeaseAcquired {
            lease_id,
            max_frame_bytes: max_frame_bytes as u32,
        })
    }

    fn exec_camera_acquire_frame(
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
        if lease.inflight_frames.len() >= lease.max_inflight_frames {
            return Err(EAGAIN);
        }
        let device_id = lease.device_id;
        let max_frame_bytes = lease.max_frame_bytes;

        let frame = match provider.on_camera_next_frame(proc_id, device_id, max_frame_bytes)? {
            Some(f) => f,
            None => self
                .camera_feeds
                .get_mut(&device_id)
                .and_then(VecDeque::pop_front)
                .ok_or(EAGAIN)?,
        };
        if frame.bytes.len() > max_frame_bytes {
            return Err(ENOSPC);
        }

        let frame_id = self.alloc_id()?;
        let lease = self
            .camera_leases
            .get_mut(&lease_id)
            .ok_or(EACCES)?;
        let seq = lease.next_seq;
        lease.next_seq = lease.next_seq.saturating_add(1);
        lease.inflight_frames.insert(frame_id);
        self.camera_frames_leased = self.camera_frames_leased.saturating_add(1);

        Ok(ServiceResponse::CameraFrameAcquired {
            frame_id,
            seq,
            width: frame.width,
            height: frame.height,
            bytes: frame.bytes,
        })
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
        if lease.proc_id != proc_id || !lease.inflight_frames.remove(&frame_id) {
            return Err(EACCES);
        }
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
    fn exec_tls_http(
        &self,
        proc_id: u64,
        method: HttpMethod,
        host: &str,
        port: u16,
        path: &str,
        headers: &[(String, String)],
        body: &[u8],
        provider: &mut dyn ServiceProvider,
    ) -> Result<ServiceResponse, i64> {
        if port == 0
            || !is_valid_http_path(path)
            || headers.len() > MAX_HTTP_HEADERS
            || headers
                .iter()
                .any(|(k, v)| !is_valid_http_header_name(k) || !is_valid_http_header_value(v))
        {
            return Err(EINVAL);
        }
        let norm_host = normalize_and_validate_host(host).ok_or(EINVAL)?;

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
            if allowed_hosts.iter().any(|h| h == &norm_host) {
                host_matched = true;
                if !method.is_mutating() || *allow_write_methods {
                    selected = Some((*max_request_bytes, *max_response_bytes));
                    break;
                }
            }
        }
        if !host_matched || selected.is_none() {
            return Err(EACCES);
        }
        let (max_req_bytes, max_resp_bytes) = selected.expect("checked Some");
        let req_bytes = total_http_bytes(path.len(), headers, body.len())?;
        if req_bytes > max_req_bytes {
            return Err(ENOSPC);
        }

        let reply =
            provider.on_tls_http(proc_id, method, &norm_host, port, path, headers, body)?;
        if reply.headers.len() > MAX_HTTP_HEADERS
            || reply
                .headers
                .iter()
                .any(|(k, v)| !is_valid_http_header_name(k) || !is_valid_http_header_value(v))
        {
            return Err(EIO);
        }
        let resp_bytes = total_http_bytes(0, &reply.headers, reply.body.len())?;
        if resp_bytes > max_resp_bytes {
            return Err(ENOSPC);
        }
        Ok(ServiceResponse::TlsHttpResponse {
            status_code: reply.status_code,
            headers: reply.headers,
            body: reply.body,
        })
    }

    fn exec_storage_stat(&self, proc_id: u64, handle_id: u64) -> Result<ServiceResponse, i64> {
        let Some(obj) = self.storage_objects.get(&handle_id) else {
            return Err(EACCES);
        };
        if obj.proc_id != proc_id {
            return Err(EACCES);
        }
        Ok(ServiceResponse::StorageInfo {
            size: obj.data.len() as u64,
            capacity: obj.capacity_bytes as u64,
            writable: obj.allow_write,
        })
    }

    fn exec_storage_read(
        &self,
        proc_id: u64,
        handle_id: u64,
        offset: u32,
        len: u32,
    ) -> Result<ServiceResponse, i64> {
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
        let slice = if start >= obj.data.len() {
            Vec::new()
        } else {
            obj.data[start..end.min(obj.data.len())].to_vec()
        };
        Ok(ServiceResponse::DataChunk(slice))
    }

    fn exec_storage_write(
        &mut self,
        proc_id: u64,
        handle_id: u64,
        offset: u32,
        data: &[u8],
    ) -> Result<ServiceResponse, i64> {
        let Some(obj) = self.storage_objects.get_mut(&handle_id) else {
            return Err(EACCES);
        };
        if obj.proc_id != proc_id || !obj.allow_write {
            return Err(EACCES);
        }
        let start = offset as usize;
        let end = start.checked_add(data.len()).ok_or(EINVAL)?;
        if end > obj.capacity_bytes {
            return Err(ENOSPC);
        }
        if end > obj.data.len() {
            obj.data.resize(end, 0);
        }
        obj.data[start..end].copy_from_slice(data);
        Ok(ServiceResponse::BytesTransferred(data.len() as u32))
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
}

fn push_bounded_mic(buf: &mut MicBuffer, capacity_bytes: usize, pcm: &[u8]) {
    let aligned = pcm.len() & !1;
    buf.push_pcm(&pcm[..aligned]);
    trim_mic_to_capacity(buf, capacity_bytes);
}

fn trim_mic_to_capacity(buf: &mut MicBuffer, capacity_bytes: usize) {
    let excess = buf.buffered_bytes().saturating_sub(capacity_bytes);
    if excess > 0 {
        let drop_len = excess.next_multiple_of(2);
        let mut scratch = vec![0u8; drop_len.min(buf.buffered_bytes())];
        let _ = buf.read_pcm(&mut scratch);
    }
}

fn total_http_bytes(path_len: usize, headers: &[(String, String)], body_len: usize) -> Result<usize, i64> {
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
        && !key.chars().any(|c| c.is_control() || matches!(c, '/' | '\\' | '\0'))
}

fn is_valid_pref_value(val: &str) -> bool {
    val.len() <= MAX_PREFS_VALUE_LEN && !val.as_bytes().contains(&0)
}

fn normalize_and_validate_host(host: &str) -> Option<String> {
    if host.is_empty()
        || host.len() > MAX_HTTP_HOST_LEN
        || host.starts_with('.')
        || host.ends_with('.')
        || host.contains("..")
    {
        return None;
    }
    let mut norm = String::with_capacity(host.len());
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
        if !norm.is_empty() {
            norm.push('.');
        }
        for b in label.bytes() {
            norm.push(b.to_ascii_lowercase() as char);
        }
    }
    Some(norm)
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
