//! Versioned `cranos-abi` PAL split, Ring-3 UI & `CranScript` live-UI IPC protocol,
//! per-session custom shader handle broker, static `exec_loaded_elf_ring3` exchange framing,
//! and `ExternalApp` single-image recovery policy.
//!
//! Pure safe `#![no_std]` + `alloc` module (`#![forbid(unsafe_code)]`) shared directly by:
//! - `cranos-kernel` (Ring-0 broker, `SYS_UI_IPC` dispatch, and `sandbox::exec_loaded_elf_ring3`),
//! - `cranos-user` (Ring-3 syscall/surface PAL split in `pal.rs`, ordinary Cranpose Liquid ELFs,
//!   and sandboxed `CranScript` live-UI ELFs), and
//! - host integration tests.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::cranscript::HostedCranScriptEvaluator;
use crate::generated_app::{
    AppEvaluator, AppRights, AppStateSnapshot, EvaluatedFrame, FakeClock, PreviewDiagnostic,
    PreviewServices, RecordedTelemetry,
};
use crate::process::VERSION as PROCESS_ABI_VERSION;
use crate::service_ipc::CRANOS_ABI_IPC_VERSION;
use crate::shader_handles::{
    OpaqueShaderHandle, ResolveStageError, ShaderHandleRegistry, ShaderPackScope,
    ShaderRegistryError, ShaderSourceKind, SurfaceId, SurfaceScope, is_supported_sm,
};
use crate::worker::{EACCES, EINVAL, ENOENT, ENOSPC, WORKER_ABI_VERSION};

/// Four-byte little-endian magic identifying the versioned `cranos-abi` PAL contract (`"CRAB"`).
pub const CRANOS_ABI_PAL_MAGIC: u32 = 0x4352_4142;
/// Current version of the `cranos-abi` PAL split descriptor.
pub const CRANOS_ABI_PAL_VERSION: u16 = 1;

/// Four-byte little-endian magic identifying versioned Ring-3 UI/shader IPC frames (`"CRUI"`).
pub const CRANOS_ABI_UI_MAGIC: u32 = 0x4352_5549;
/// Current binary wire version for Ring-3 UI/shader IPC frames.
pub const CRANOS_ABI_UI_VERSION: u16 = 1;

/// Four-byte little-endian magic for static `sandbox::exec_loaded_elf_ring3` exchange packets (`"CRSX"`).
pub const SANDBOX_EXCHANGE_MAGIC: u32 = 0x4352_5358;
/// Current version of static `exec_loaded_elf_ring3` exchange packets.
pub const SANDBOX_EXCHANGE_VERSION: u16 = 1;
/// Fixed byte length of [`StaticSandboxExchangePacket`].
pub const SANDBOX_EXCHANGE_PACKET_LEN: usize = 32;

/// Fixed 32-byte little-endian header length for every Ring-3 UI IPC frame.
pub const UI_IPC_HEADER_LEN: usize = 32;
/// Maximum payload bytes per Ring-3 UI IPC frame.
pub const UI_IPC_MAX_PAYLOAD: usize = 48 * 1024;
/// Maximum serialized Ring-3 UI IPC frame size (header + payload).
pub const UI_IPC_MAX_FRAME: usize = UI_IPC_HEADER_LEN + UI_IPC_MAX_PAYLOAD;

/// Request direction bit in [`UiIpcHeader::flags`].
pub const UI_IPC_FLAG_REQUEST: u16 = 0;
/// Response direction bit in [`UiIpcHeader::flags`].
pub const UI_IPC_FLAG_RESPONSE: u16 = 1;

/// Maximum concurrent Ring-3 UI sessions held by one process.
pub const MAX_UI_SESSIONS_PER_PROCESS: usize = 16;
/// Global cap on concurrent Ring-3 UI sessions across all processes.
pub const MAX_TOTAL_UI_SESSIONS: usize = 64;
/// Maximum live per-session custom shader handles minted per UI surface.
pub const MAX_SHADER_HANDLES_PER_SESSION: usize = 32;
/// Maximum byte length of a `CRNP` v2 shader archive registered over Ring-3 UI IPC.
pub const MAX_UI_SHADER_PACK_BYTES: usize = 32 * 1024;
/// Maximum UTF-8 byte length of a shader entry-point name on the wire.
pub const MAX_SHADER_ENTRY_LEN: usize = 64;
/// Maximum UTF-8 byte length of a Ring-3 UI frame commit summary.
pub const MAX_UI_SUMMARY_BYTES: usize = 256;

const WIRE_MIX_SEED: u64 = 0x517C_C1B7_2722_0A95;

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Execution transport selected by a Ring-3 binary in `pal.rs`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PalTransport {
    /// Private-PML4 desktop GUI app communicating over `INT 0x80` surface exchange (`process::VERSION`).
    DesktopSurfaceExchange = 1,
    /// Private-PML4 hosted Ring-3 ELF communicating over `INT 0x81` syscall table (`WORKER_ABI_VERSION`).
    HostedSyscallInt81 = 2,
    /// Static `PML4[1]` `W^X+NX` ELF invoked via `sandbox::exec_loaded_elf_ring3` / `exec_with_exchange`.
    StaticSandboxExchange = 3,
}

impl PalTransport {
    /// Decodes a wire `u8` transport discriminator.
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::DesktopSurfaceExchange),
            2 => Some(Self::HostedSyscallInt81),
            3 => Some(Self::StaticSandboxExchange),
            _ => None,
        }
    }

    /// Returns the maximum capability mask permitted for this Ring-3 PAL transport.
    pub const fn allowed_caps(self) -> PalCaps {
        match self {
            Self::DesktopSurfaceExchange => PalCaps(
                PalCaps::SURFACE_FRAME.0
                    | PalCaps::INPUT_EVENTS.0
                    | PalCaps::LIQUID_CONTROLS.0
                    | PalCaps::SHADER_SESSION.0
                    | PalCaps::SERVICE_IPC.0,
            ),
            Self::HostedSyscallInt81 => PalCaps(
                PalCaps::SURFACE_FRAME.0
                    | PalCaps::INPUT_EVENTS.0
                    | PalCaps::LIQUID_CONTROLS.0
                    | PalCaps::CRANSCRIPT_LIVE_UI.0
                    | PalCaps::SHADER_SESSION.0
                    | PalCaps::SERVICE_IPC.0,
            ),
            Self::StaticSandboxExchange => PalCaps(
                PalCaps::SURFACE_FRAME.0
                    | PalCaps::INPUT_EVENTS.0
                    | PalCaps::LIQUID_CONTROLS.0
                    | PalCaps::CRANSCRIPT_LIVE_UI.0
                    | PalCaps::SANDBOX_EXCHANGE.0,
            ),
        }
    }

    /// Returns a static display label suitable for telemetry and logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DesktopSurfaceExchange => "desktop_surface_exchange",
            Self::HostedSyscallInt81 => "hosted_syscall_int81",
            Self::StaticSandboxExchange => "static_sandbox_exchange",
        }
    }
}

/// Typed capability bitmask negotiated across the `cranos-abi` PAL boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PalCaps(u32);

impl PalCaps {
    /// Empty capability set.
    pub const NONE: Self = Self(0);
    /// Versioned UI surface frame presentation.
    pub const SURFACE_FRAME: Self = Self(1 << 0);
    /// Structured pointer/keyboard/resize input delivery.
    pub const INPUT_EVENTS: Self = Self(1 << 1);
    /// Precompiled `cranpose-liquid` control presentation.
    pub const LIQUID_CONTROLS: Self = Self(1 << 2);
    /// Sandboxed `CranScript` live-UI evaluation inside Ring 3.
    pub const CRANSCRIPT_LIVE_UI: Self = Self(1 << 3);
    /// Per-session opaque custom shader handle binding & revocation.
    pub const SHADER_SESSION: Self = Self(1 << 4);
    /// Versioned `cranpose-services` IPC (`SYS_SERVICE_IPC` / `EXCHANGE_CALL`).
    pub const SERVICE_IPC: Self = Self(1 << 5);
    /// Static `exec_loaded_elf_ring3` versioned exchange buffer.
    pub const SANDBOX_EXCHANGE: Self = Self(1 << 6);
    /// Union of all defined capability bits in `CRANOS_ABI_PAL_VERSION == 1`.
    pub const ALL_KNOWN: Self = Self((1 << 7) - 1);

    /// Wraps raw wire bits.
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns the raw `u32` capability bitmask.
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns the bitwise union of `self` and `other`.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` when every bit in `other` is present in `self`.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if any undefined/reserved bit is set.
    pub const fn has_unknown_bits(self) -> bool {
        (self.0 & !Self::ALL_KNOWN.0) != 0
    }
}

/// Immutable negotiated PAL ABI descriptor exposed to Ring-3 user processes.
///
/// Contains only version numbers, transport mode, and capability masks — never raw kernel
/// pointers, supervisor addresses, or `ExternalApp` state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalAbiDescriptor {
    pub magic: u32,
    pub pal_version: u16,
    pub ui_ipc_version: u16,
    pub service_ipc_version: u16,
    pub worker_abi_version: u64,
    pub process_abi_version: u64,
    pub transport: PalTransport,
    pub caps: PalCaps,
}

/// Fail-closed negotiation error returned by [`negotiate_pal_abi`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbiNegotiationError {
    BadMagic(u32),
    PalVersionMismatch {
        expected: u16,
        got: u16,
    },
    UiVersionMismatch {
        expected: u16,
        got: u16,
    },
    ProcessVersionMismatch {
        expected: u64,
        got: u64,
    },
    WorkerVersionMismatch {
        expected: u64,
        got: u64,
    },
    UnknownCapabilityBits(u32),
    CapabilityForbiddenForTransport {
        transport: PalTransport,
        forbidden: u32,
    },
    ReservedNonZero(u16),
}

impl AbiNegotiationError {
    /// Maps the negotiation failure to its wire negative errno code.
    pub const fn as_errno(self) -> i64 {
        match self {
            Self::CapabilityForbiddenForTransport { .. } => EACCES,
            _ => EINVAL,
        }
    }
}

/// Handshake request submitted by a Ring-3 binary when initializing its PAL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalHandshakeRequest {
    pub magic: u32,
    pub pal_version: u16,
    pub ui_ipc_version: u16,
    pub reserved: u16,
    pub transport: PalTransport,
    pub process_abi_version: u64,
    pub worker_abi_version: u64,
    pub requested_caps: PalCaps,
}

impl PalHandshakeRequest {
    /// Builds a valid desktop surface exchange handshake (`INT 0x80`).
    pub const fn desktop_surface(process_abi_version: u64, requested_caps: PalCaps) -> Self {
        Self {
            magic: CRANOS_ABI_PAL_MAGIC,
            pal_version: CRANOS_ABI_PAL_VERSION,
            ui_ipc_version: CRANOS_ABI_UI_VERSION,
            reserved: 0,
            transport: PalTransport::DesktopSurfaceExchange,
            process_abi_version,
            worker_abi_version: WORKER_ABI_VERSION,
            requested_caps,
        }
    }

    /// Builds a valid hosted syscall handshake (`INT 0x81`).
    pub const fn hosted_syscall(pal_version: u16, requested_caps: PalCaps) -> Self {
        Self {
            magic: CRANOS_ABI_PAL_MAGIC,
            pal_version,
            ui_ipc_version: CRANOS_ABI_UI_VERSION,
            reserved: 0,
            transport: PalTransport::HostedSyscallInt81,
            process_abi_version: PROCESS_ABI_VERSION,
            worker_abi_version: WORKER_ABI_VERSION,
            requested_caps,
        }
    }

    /// Builds a valid static `sandbox::exec_loaded_elf_ring3` exchange handshake.
    pub const fn static_sandbox(pal_version: u16, requested_caps: PalCaps) -> Self {
        Self {
            magic: CRANOS_ABI_PAL_MAGIC,
            pal_version,
            ui_ipc_version: CRANOS_ABI_UI_VERSION,
            reserved: 0,
            transport: PalTransport::StaticSandboxExchange,
            process_abi_version: PROCESS_ABI_VERSION,
            worker_abi_version: WORKER_ABI_VERSION,
            requested_caps,
        }
    }
}

/// Validates and negotiates a versioned `cranos-abi` PAL handshake fail-closed.
pub const fn negotiate_pal_abi(
    req: &PalHandshakeRequest,
) -> Result<PalAbiDescriptor, AbiNegotiationError> {
    if req.magic != CRANOS_ABI_PAL_MAGIC {
        return Err(AbiNegotiationError::BadMagic(req.magic));
    }
    if req.reserved != 0 {
        return Err(AbiNegotiationError::ReservedNonZero(req.reserved));
    }
    if req.pal_version != CRANOS_ABI_PAL_VERSION {
        return Err(AbiNegotiationError::PalVersionMismatch {
            expected: CRANOS_ABI_PAL_VERSION,
            got: req.pal_version,
        });
    }
    if req.ui_ipc_version != CRANOS_ABI_UI_VERSION {
        return Err(AbiNegotiationError::UiVersionMismatch {
            expected: CRANOS_ABI_UI_VERSION,
            got: req.ui_ipc_version,
        });
    }
    if req.process_abi_version != PROCESS_ABI_VERSION {
        return Err(AbiNegotiationError::ProcessVersionMismatch {
            expected: PROCESS_ABI_VERSION,
            got: req.process_abi_version,
        });
    }
    if req.worker_abi_version != WORKER_ABI_VERSION {
        return Err(AbiNegotiationError::WorkerVersionMismatch {
            expected: WORKER_ABI_VERSION,
            got: req.worker_abi_version,
        });
    }
    if req.requested_caps.has_unknown_bits() {
        return Err(AbiNegotiationError::UnknownCapabilityBits(
            req.requested_caps.bits() & !PalCaps::ALL_KNOWN.bits(),
        ));
    }
    let allowed = req.transport.allowed_caps().bits();
    let forbidden = req.requested_caps.bits() & !allowed;
    if forbidden != 0 {
        return Err(AbiNegotiationError::CapabilityForbiddenForTransport {
            transport: req.transport,
            forbidden,
        });
    }
    Ok(PalAbiDescriptor {
        magic: CRANOS_ABI_PAL_MAGIC,
        pal_version: CRANOS_ABI_PAL_VERSION,
        ui_ipc_version: CRANOS_ABI_UI_VERSION,
        service_ipc_version: CRANOS_ABI_IPC_VERSION,
        worker_abi_version: WORKER_ABI_VERSION,
        process_abi_version: PROCESS_ABI_VERSION,
        transport: req.transport,
        caps: req.requested_caps,
    })
}

/// Single-image recovery policy descriptor preserving `ExternalApp` strictly for
/// recovery bring-up (`cranos_kernel::boot(..., Some(ExternalApp))`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalAppRecoveryStatus {
    pub entry_symbol: &'static str,
    pub recovery_only: bool,
    pub exposed_to_ring3: bool,
    pub desktop_apps_isolated_ring3: bool,
    pub cranscript_live_ui_isolated_ring3: bool,
}

impl ExternalAppRecoveryStatus {
    /// Returns the canonical CranOS recovery status invariant.
    pub const fn canonical() -> Self {
        Self {
            entry_symbol: "cranos_kernel::boot",
            recovery_only: true,
            exposed_to_ring3: false,
            desktop_apps_isolated_ring3: true,
            cranscript_live_ui_isolated_ring3: true,
        }
    }
}

/// Fixed 32-byte little-endian exchange packet passed between the kernel and a static
/// `PML4[1]` Ring-3 ELF executed through `sandbox::exec_loaded_elf_ring3` / `exec_with_exchange`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticSandboxExchangePacket {
    pub magic: u32,
    pub version: u16,
    pub op: u16,
    pub session_id: u64,
    pub arg0: u64,
    pub result: u64,
}

impl StaticSandboxExchangePacket {
    /// Creates a versioned exchange request packet.
    pub const fn request(op: u16, session_id: u64, arg0: u64) -> Self {
        Self {
            magic: SANDBOX_EXCHANGE_MAGIC,
            version: SANDBOX_EXCHANGE_VERSION,
            op,
            session_id,
            arg0,
            result: 0,
        }
    }

    /// Encodes the packet into its 32-byte little-endian wire representation.
    pub fn encode(&self) -> [u8; SANDBOX_EXCHANGE_PACKET_LEN] {
        let mut out = [0u8; SANDBOX_EXCHANGE_PACKET_LEN];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.op.to_le_bytes());
        out[8..16].copy_from_slice(&self.session_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.arg0.to_le_bytes());
        out[24..32].copy_from_slice(&self.result.to_le_bytes());
        out
    }

    /// Decodes and validates magic & version fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, AbiNegotiationError> {
        if bytes.len() != SANDBOX_EXCHANGE_PACKET_LEN {
            return Err(AbiNegotiationError::ReservedNonZero(bytes.len() as u16));
        }
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic != SANDBOX_EXCHANGE_MAGIC {
            return Err(AbiNegotiationError::BadMagic(magic));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != SANDBOX_EXCHANGE_VERSION {
            return Err(AbiNegotiationError::PalVersionMismatch {
                expected: SANDBOX_EXCHANGE_VERSION,
                got: version,
            });
        }
        Ok(Self {
            magic,
            version,
            op: u16::from_le_bytes([bytes[6], bytes[7]]),
            session_id: u64::from_le_bytes(bytes[8..16].try_into().unwrap_or([0; 8])),
            arg0: u64::from_le_bytes(bytes[16..24].try_into().unwrap_or([0; 8])),
            result: u64::from_le_bytes(bytes[24..32].try_into().unwrap_or([0; 8])),
        })
    }
}

/// Kind of isolated Ring-3 UI session registered with [`Ring3UiSessionBroker`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UiSessionKind {
    /// Ordinary native Cranpose application rendering precompiled `cranpose-liquid` controls.
    NativeCranposeLiquid = 1,
    /// Sandboxed `CranScript` live-UI host running inside Ring 3 with per-session shader handles.
    CranScriptLiveUi = 2,
    /// Static `exec_loaded_elf_ring3` micro-UI evaluator.
    StaticSandboxUi = 3,
}

impl UiSessionKind {
    /// Decodes a wire `u8` session kind discriminator.
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::NativeCranposeLiquid),
            2 => Some(Self::CranScriptLiveUi),
            3 => Some(Self::StaticSandboxUi),
            _ => None,
        }
    }
}

/// Input event kind delivered over versioned Ring-3 UI IPC.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UiInputKind {
    Click = 1,
    Toggle = 2,
    Key = 3,
    Resize = 4,
}

impl UiInputKind {
    /// Decodes a wire `u8` input discriminator.
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Click),
            2 => Some(Self::Toggle),
            3 => Some(Self::Key),
            4 => Some(Self::Resize),
            _ => None,
        }
    }
}

/// Operation selector encoded in [`UiIpcHeader::op`].
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UiIpcOp {
    Handshake = 1,
    OpenSession = 2,
    CloseSession = 3,
    RegisterShaderPack = 4,
    ResolveShaderHandle = 5,
    AuthorizeShaderHandle = 6,
    CommitUiFrame = 7,
    DeliverInput = 8,
    RevokeSessionShaders = 9,
}

impl UiIpcOp {
    /// Decodes a wire `u16` opcode discriminator.
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::Handshake),
            2 => Some(Self::OpenSession),
            3 => Some(Self::CloseSession),
            4 => Some(Self::RegisterShaderPack),
            5 => Some(Self::ResolveShaderHandle),
            6 => Some(Self::AuthorizeShaderHandle),
            7 => Some(Self::CommitUiFrame),
            8 => Some(Self::DeliverInput),
            9 => Some(Self::RevokeSessionShaders),
            _ => None,
        }
    }
}

/// Fixed 32-byte little-endian header for versioned Ring-3 UI IPC frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiIpcHeader {
    pub magic: u32,
    pub version: u16,
    pub op: UiIpcOp,
    pub flags: u16,
    pub reserved: u16,
    pub payload_len: u32,
    pub req_id: u64,
    pub status: i64,
}

/// Codec failure returned when a Ring-3 UI IPC frame violates header or payload invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiIpcCodecError {
    FrameTooShort,
    FrameTooLarge,
    BadMagic(u32),
    UnsupportedVersion(u16),
    UnknownOp(u16),
    BadFlags(u16),
    NonZeroReserved(u16),
    PayloadLengthMismatch,
    MalformedPayload,
}

impl UiIpcCodecError {
    /// Maps any codec error to `EINVAL`.
    pub const fn as_errno(self) -> i64 {
        EINVAL
    }
}

impl UiIpcHeader {
    /// Encodes the header into 32 little-endian bytes.
    pub fn encode(&self) -> [u8; UI_IPC_HEADER_LEN] {
        let mut out = [0u8; UI_IPC_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&(self.op as u16).to_le_bytes());
        out[8..10].copy_from_slice(&self.flags.to_le_bytes());
        out[10..12].copy_from_slice(&self.reserved.to_le_bytes());
        out[12..16].copy_from_slice(&self.payload_len.to_le_bytes());
        out[16..24].copy_from_slice(&self.req_id.to_le_bytes());
        out[24..32].copy_from_slice(&self.status.to_le_bytes());
        out
    }

    /// Decodes and validates a 32-byte header against exact frame boundaries.
    pub fn decode(frame: &[u8]) -> Result<(Self, &[u8]), UiIpcCodecError> {
        if frame.len() < UI_IPC_HEADER_LEN {
            return Err(UiIpcCodecError::FrameTooShort);
        }
        if frame.len() > UI_IPC_MAX_FRAME {
            return Err(UiIpcCodecError::FrameTooLarge);
        }
        let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
        if magic != CRANOS_ABI_UI_MAGIC {
            return Err(UiIpcCodecError::BadMagic(magic));
        }
        let version = u16::from_le_bytes([frame[4], frame[5]]);
        if version != CRANOS_ABI_UI_VERSION {
            return Err(UiIpcCodecError::UnsupportedVersion(version));
        }
        let raw_op = u16::from_le_bytes([frame[6], frame[7]]);
        let op = UiIpcOp::from_u16(raw_op).ok_or(UiIpcCodecError::UnknownOp(raw_op))?;
        let flags = u16::from_le_bytes([frame[8], frame[9]]);
        if flags != UI_IPC_FLAG_REQUEST && flags != UI_IPC_FLAG_RESPONSE {
            return Err(UiIpcCodecError::BadFlags(flags));
        }
        let reserved = u16::from_le_bytes([frame[10], frame[11]]);
        if reserved != 0 {
            return Err(UiIpcCodecError::NonZeroReserved(reserved));
        }
        let payload_len = u32::from_le_bytes([frame[12], frame[13], frame[14], frame[15]]) as usize;
        if payload_len > UI_IPC_MAX_PAYLOAD || frame.len() != UI_IPC_HEADER_LEN + payload_len {
            return Err(UiIpcCodecError::PayloadLengthMismatch);
        }
        let req_id = u64::from_le_bytes(frame[16..24].try_into().unwrap_or([0; 8]));
        let status = i64::from_le_bytes(frame[24..32].try_into().unwrap_or([0; 8]));
        Ok((
            Self {
                magic,
                version,
                op,
                flags,
                reserved,
                payload_len: payload_len as u32,
                req_id,
                status,
            },
            &frame[UI_IPC_HEADER_LEN..],
        ))
    }
}

/// Wire-level non-forgeable shader capability returned to a Ring-3 UI session.
///
/// Backed server-side by [`OpaqueShaderHandle`] in [`ShaderHandleRegistry`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WireShaderHandle {
    pub handle_id: u64,
    pub handle_token: u64,
    pub cached: bool,
}

impl WireShaderHandle {
    /// Returns the empty sentinel meaning "no custom shader bound to this frame".
    pub const fn none() -> Self {
        Self {
            handle_id: 0,
            handle_token: 0,
            cached: false,
        }
    }

    /// Returns `true` when this handle carries a non-zero capability pair.
    pub const fn is_present(self) -> bool {
        self.handle_id != 0 || self.handle_token != 0
    }
}

/// Outcome returned by [`Ring3UiClient::handshake`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiHandshakeOutcome {
    pub pal_version: u16,
    pub ui_ipc_version: u16,
    pub transport: PalTransport,
    pub granted_caps: PalCaps,
    pub pinned_target_sm: u32,
    pub pinned_compiler_id: u64,
}

/// Outcome returned by [`Ring3UiClient::close_session`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiSessionCloseOutcome {
    pub packs_revoked: u32,
    pub handles_revoked: u32,
}

/// Structured Ring-3 UI surface frame commit transmitted over `SYS_UI_IPC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiFrameCommit<'a> {
    pub surface_id: u64,
    pub width: u32,
    pub height: u32,
    pub frame_seq: u64,
    pub liquid_controls: u32,
    pub shader_handle: WireShaderHandle,
    pub state_hash: u64,
    pub summary: &'a str,
}

/// Kernel acknowledgement returned for a validated [`UiFrameCommit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiFrameAck {
    pub accepted_frames: u64,
    pub shader_authorized: bool,
}

/// Summary returned when a Ring-3 UI process terminates or crashes and all owned
/// sessions and per-session custom shader handles are atomically revoked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiProcessRevocation {
    pub sessions_closed: usize,
    pub shader_packs_revoked: usize,
    pub shader_handles_revoked: usize,
}

/// Cumulative telemetry snapshot from [`Ring3UiSessionBroker`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiSessionTelemetry {
    pub pinned_target_sm: u32,
    pub pinned_compiler_id: u64,
    pub active_sessions: usize,
    pub live_shader_packs: usize,
    pub live_shader_handles: usize,
    pub handshakes_ok: u64,
    pub handshakes_rejected: u64,
    pub sessions_opened: u64,
    pub sessions_closed: u64,
    pub frames_committed: u64,
    pub liquid_controls_total: u64,
    pub cranscript_frames: u64,
    pub inputs_delivered: u64,
    pub shader_packs_registered: u64,
    pub shader_handles_minted: u64,
    pub shader_handles_revoked: u64,
    pub cross_session_denials: u64,
    pub malformed_frames: u64,
    pub process_teardowns: u64,
}

struct SessionWireHandle {
    handle_id: u64,
    handle_token: u64,
    opaque: OpaqueShaderHandle,
}

struct Ring3UiSession {
    owner_proc: u64,
    surface_id: SurfaceId,
    kind: UiSessionKind,
    frames_committed: u64,
    inputs_delivered: u64,
    last_width: u32,
    last_height: u32,
    last_state_hash: u64,
    handles: Vec<SessionWireHandle>,
}

/// Pure-safe kernel-side broker for isolated Ring-3 UI processes, sandboxed `CranScript`
/// live-UI sessions, and per-session custom shader handles backed by [`ShaderHandleRegistry`].
pub struct Ring3UiSessionBroker {
    registry: ShaderHandleRegistry<u64>,
    pinned_sm: u32,
    pinned_compiler_id: u64,
    next_surface_id: u64,
    next_wire_handle_id: u64,
    token_epoch: u64,
    sessions: BTreeMap<u64, Ring3UiSession>,
    telemetry: UiSessionTelemetry,
}

impl Ring3UiSessionBroker {
    /// Creates a new broker pinned to `active_sm` and `pinned_compiler_id`.
    pub fn new(active_sm: u32, pinned_compiler_id: u64) -> Self {
        let sm = if is_supported_sm(active_sm) {
            active_sm
        } else {
            75
        };
        let cid = if pinned_compiler_id == 0 {
            1
        } else {
            pinned_compiler_id
        };
        Self {
            registry: ShaderHandleRegistry::new(Some(sm), cid),
            pinned_sm: sm,
            pinned_compiler_id: cid,
            next_surface_id: 1,
            next_wire_handle_id: 1,
            token_epoch: mix64(WIRE_MIX_SEED ^ cid ^ (sm as u64)),
            sessions: BTreeMap::new(),
            telemetry: UiSessionTelemetry {
                pinned_target_sm: sm,
                pinned_compiler_id: cid,
                ..UiSessionTelemetry::default()
            },
        }
    }

    /// Returns a live telemetry snapshot reflecting current sessions and shader handles.
    pub fn telemetry(&self) -> UiSessionTelemetry {
        let (packs, _entries) = self.registry.pack_stats();
        UiSessionTelemetry {
            active_sessions: self.sessions.len(),
            live_shader_packs: packs,
            live_shader_handles: self.registry.handle_count(),
            ..self.telemetry
        }
    }

    /// Returns the number of live shader handles attributed to `surface_id`.
    pub fn session_handle_count(&self, surface_id: u64) -> usize {
        SurfaceId::new(surface_id).map_or(0, |sid| self.registry.surface_handle_count(sid))
    }

    /// Processes one versioned Ring-3 UI IPC request frame for `proc_id` and writes the
    /// complete response frame into `reply_out`.
    pub fn handle_frame_into(&mut self, proc_id: u64, req_frame: &[u8], reply_out: &mut Vec<u8>) {
        reply_out.clear();
        let (hdr, payload) = match UiIpcHeader::decode(req_frame) {
            Ok((h, p)) if h.flags == UI_IPC_FLAG_REQUEST && h.status == 0 => (h, p),
            Ok((h, _)) => {
                self.telemetry.malformed_frames = self.telemetry.malformed_frames.saturating_add(1);
                write_error_reply(reply_out, h.op, h.req_id, EINVAL);
                return;
            }
            Err(err) => {
                self.telemetry.malformed_frames = self.telemetry.malformed_frames.saturating_add(1);
                let req_id = req_frame
                    .get(16..24)
                    .and_then(|s| s.try_into().ok())
                    .map_or(0, u64::from_le_bytes);
                write_error_reply(reply_out, UiIpcOp::Handshake, req_id, err.as_errno());
                return;
            }
        };

        let mut body = Vec::new();
        let res = match hdr.op {
            UiIpcOp::Handshake => self.op_handshake(payload, &mut body),
            UiIpcOp::OpenSession => self.op_open_session(proc_id, payload, &mut body),
            UiIpcOp::CloseSession => self.op_close_session(proc_id, payload, &mut body),
            UiIpcOp::RegisterShaderPack => {
                self.op_register_shader_pack(proc_id, payload, &mut body)
            }
            UiIpcOp::ResolveShaderHandle => {
                self.op_resolve_shader_handle(proc_id, payload, &mut body)
            }
            UiIpcOp::AuthorizeShaderHandle => self.op_authorize_shader_handle(proc_id, payload),
            UiIpcOp::CommitUiFrame => self.op_commit_ui_frame(proc_id, payload, &mut body),
            UiIpcOp::DeliverInput => self.op_deliver_input(proc_id, payload, &mut body),
            UiIpcOp::RevokeSessionShaders => {
                self.op_revoke_session_shaders(proc_id, payload, &mut body)
            }
        };

        match res {
            Ok(()) => {
                let reply_hdr = UiIpcHeader {
                    magic: CRANOS_ABI_UI_MAGIC,
                    version: CRANOS_ABI_UI_VERSION,
                    op: hdr.op,
                    flags: UI_IPC_FLAG_RESPONSE,
                    reserved: 0,
                    payload_len: body.len() as u32,
                    req_id: hdr.req_id,
                    status: 0,
                };
                reply_out.reserve(UI_IPC_HEADER_LEN + body.len());
                reply_out.extend_from_slice(&reply_hdr.encode());
                reply_out.extend_from_slice(&body);
            }
            Err(errno) => {
                write_error_reply(reply_out, hdr.op, hdr.req_id, errno);
            }
        }
    }

    /// Processes one versioned Ring-3 UI IPC request frame and returns the encoded reply.
    pub fn handle_frame(&mut self, proc_id: u64, req_frame: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        self.handle_frame_into(proc_id, req_frame, &mut out);
        out
    }

    /// Atomically closes every UI session and revokes every custom shader pack and opaque
    /// shader handle belonging to `proc_id` (used on normal exit and Ring-3 crash teardown).
    pub fn revoke_process(&mut self, proc_id: u64) -> UiProcessRevocation {
        let mut owned_surfaces = Vec::new();
        for (&sid, sess) in &self.sessions {
            if sess.owner_proc == proc_id {
                owned_surfaces.push(sid);
            }
        }
        if owned_surfaces.is_empty() {
            return UiProcessRevocation::default();
        }
        let mut summary = UiProcessRevocation::default();
        for sid in owned_surfaces {
            if let Some(sess) = self.sessions.remove(&sid) {
                let report = self.registry.revoke_surface(sess.surface_id);
                summary.sessions_closed += 1;
                summary.shader_packs_revoked += report.packs_removed;
                summary.shader_handles_revoked += report.handles_revoked;
                self.telemetry.sessions_closed = self.telemetry.sessions_closed.saturating_add(1);
                self.telemetry.shader_handles_revoked = self
                    .telemetry
                    .shader_handles_revoked
                    .saturating_add(report.handles_revoked as u64);
            }
        }
        self.telemetry.process_teardowns = self.telemetry.process_teardowns.saturating_add(1);
        summary
    }

    fn op_handshake(&mut self, payload: &[u8], out: &mut Vec<u8>) -> Result<(), i64> {
        // Payload layout: [magic:4][pal_ver:2][ui_ver:2][reserved:2][transport:1][kind:1][caps:4]
        //                 [process_abi_ver:8][worker_abi_ver:8] => 32 bytes.
        if payload.len() != 32 {
            self.telemetry.handshakes_rejected =
                self.telemetry.handshakes_rejected.saturating_add(1);
            return Err(EINVAL);
        }
        let magic = read_u32_le(payload, 0);
        let pal_version = read_u16_le(payload, 4);
        let ui_ipc_version = read_u16_le(payload, 6);
        let reserved = read_u16_le(payload, 8);
        let Some(transport) = PalTransport::from_u8(payload[10]) else {
            self.telemetry.handshakes_rejected =
                self.telemetry.handshakes_rejected.saturating_add(1);
            return Err(EINVAL);
        };
        let Some(_kind) = UiSessionKind::from_u8(payload[11]) else {
            self.telemetry.handshakes_rejected =
                self.telemetry.handshakes_rejected.saturating_add(1);
            return Err(EINVAL);
        };
        let requested_caps = PalCaps::from_bits(read_u32_le(payload, 12));
        let process_abi_version = read_u64_le(payload, 16);
        let worker_abi_version = read_u64_le(payload, 24);
        let req = PalHandshakeRequest {
            magic,
            pal_version,
            ui_ipc_version,
            reserved,
            transport,
            process_abi_version,
            worker_abi_version,
            requested_caps,
        };
        let desc = match negotiate_pal_abi(&req) {
            Ok(d) => d,
            Err(err) => {
                self.telemetry.handshakes_rejected =
                    self.telemetry.handshakes_rejected.saturating_add(1);
                return Err(err.as_errno());
            }
        };
        self.telemetry.handshakes_ok = self.telemetry.handshakes_ok.saturating_add(1);
        // Reply layout: [pal_ver:2][ui_ver:2][transport:1][pad:3][caps:4][target_sm:4][compiler_id:8] => 24 bytes.
        out.reserve(24);
        out.extend_from_slice(&desc.pal_version.to_le_bytes());
        out.extend_from_slice(&desc.ui_ipc_version.to_le_bytes());
        out.push(desc.transport as u8);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&desc.caps.bits().to_le_bytes());
        out.extend_from_slice(&self.pinned_sm.to_le_bytes());
        out.extend_from_slice(&self.pinned_compiler_id.to_le_bytes());
        Ok(())
    }

    fn op_open_session(
        &mut self,
        proc_id: u64,
        payload: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), i64> {
        if payload.len() != 4 || payload[1..4] != [0, 0, 0] {
            return Err(EINVAL);
        }
        let kind = UiSessionKind::from_u8(payload[0]).ok_or(EINVAL)?;
        if self.sessions.len() >= MAX_TOTAL_UI_SESSIONS {
            return Err(ENOSPC);
        }
        let owned = self
            .sessions
            .values()
            .filter(|s| s.owner_proc == proc_id)
            .count();
        if owned >= MAX_UI_SESSIONS_PER_PROCESS {
            return Err(ENOSPC);
        }
        let raw_id = self.next_surface_id;
        self.next_surface_id = self.next_surface_id.checked_add(1).ok_or(ENOSPC)?;
        let surface_id = SurfaceId::new(raw_id).ok_or(EINVAL)?;
        self.sessions.insert(
            raw_id,
            Ring3UiSession {
                owner_proc: proc_id,
                surface_id,
                kind,
                frames_committed: 0,
                inputs_delivered: 0,
                last_width: 0,
                last_height: 0,
                last_state_hash: 0,
                handles: Vec::new(),
            },
        );
        self.telemetry.sessions_opened = self.telemetry.sessions_opened.saturating_add(1);
        out.extend_from_slice(&raw_id.to_le_bytes());
        Ok(())
    }

    fn op_close_session(
        &mut self,
        proc_id: u64,
        payload: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), i64> {
        if payload.len() != 8 {
            return Err(EINVAL);
        }
        let sid = read_u64_le(payload, 0);
        let owner_match = match self.sessions.get(&sid) {
            Some(s) if s.owner_proc == proc_id => true,
            Some(_) => {
                self.telemetry.cross_session_denials =
                    self.telemetry.cross_session_denials.saturating_add(1);
                return Err(EACCES);
            }
            None => return Err(ENOENT),
        };
        if !owner_match {
            return Err(EACCES);
        }
        let sess = self.sessions.remove(&sid).ok_or(ENOENT)?;
        let report = self.registry.revoke_surface(sess.surface_id);
        self.telemetry.sessions_closed = self.telemetry.sessions_closed.saturating_add(1);
        self.telemetry.shader_handles_revoked = self
            .telemetry
            .shader_handles_revoked
            .saturating_add(report.handles_revoked as u64);
        out.extend_from_slice(&(report.packs_removed as u32).to_le_bytes());
        out.extend_from_slice(&(report.handles_revoked as u32).to_le_bytes());
        Ok(())
    }

    fn op_register_shader_pack(
        &mut self,
        proc_id: u64,
        payload: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), i64> {
        // Payload: [surface_id:8][pack_len:4][pack_bytes:pack_len]
        if payload.len() < 12 {
            return Err(EINVAL);
        }
        let sid = read_u64_le(payload, 0);
        let pack_len = read_u32_le(payload, 4 + 4) as usize;
        if pack_len == 0 || pack_len > MAX_UI_SHADER_PACK_BYTES || payload.len() != 12 + pack_len {
            return Err(EINVAL);
        }
        let surface_id = self.require_owned_surface(proc_id, sid)?;
        let pack_bytes = &payload[12..];
        let (pack_id, entry_count, reclaimed) = self
            .registry
            .register_pack(
                ShaderPackScope::Session,
                SurfaceScope::Surface(surface_id),
                pack_bytes,
            )
            .map_err(shader_err_to_errno)?;
        if !reclaimed.is_empty() {
            self.telemetry.shader_handles_revoked = self
                .telemetry
                .shader_handles_revoked
                .saturating_add(reclaimed.len() as u64);
            if let Some(sess) = self.sessions.get_mut(&sid) {
                sess.handles.clear();
            }
        }
        self.telemetry.shader_packs_registered =
            self.telemetry.shader_packs_registered.saturating_add(1);
        out.extend_from_slice(&pack_id.raw().to_le_bytes());
        out.extend_from_slice(&(entry_count as u32).to_le_bytes());
        Ok(())
    }

    fn op_resolve_shader_handle(
        &mut self,
        proc_id: u64,
        payload: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), i64> {
        // Payload: [surface_id:8][source_hash:8][overrides_hash:8][target_sm:4][entry_len:2][pad:2][entry_utf8]
        if payload.len() < 32 {
            return Err(EINVAL);
        }
        let sid = read_u64_le(payload, 0);
        let source_hash = read_u64_le(payload, 8);
        let overrides_hash = read_u64_le(payload, 16);
        let target_sm = read_u32_le(payload, 24);
        let entry_len = read_u16_le(payload, 28) as usize;
        let pad = read_u16_le(payload, 30);
        if pad != 0
            || overrides_hash != 0
            || entry_len == 0
            || entry_len > MAX_SHADER_ENTRY_LEN
            || payload.len() != 32 + entry_len
        {
            return Err(EINVAL);
        }
        let entry = core::str::from_utf8(&payload[32..]).map_err(|_| EINVAL)?;
        let surface_id = self.require_owned_surface(proc_id, sid)?;

        let current_handles = self.sessions.get(&sid).map_or(0, |s| s.handles.len());
        let (opaque, cached) = self
            .registry
            .resolve_and_mint(
                SurfaceScope::Surface(surface_id),
                ShaderSourceKind::Wgsl,
                source_hash,
                &[],
                entry,
                entry,
                target_sm,
                |blob| Ok::<u64, ()>(blob.code.len() as u64),
            )
            .map_err(|err| match err {
                ResolveStageError::Registry(r) => shader_err_to_errno(r),
                ResolveStageError::Backend(()) => EINVAL,
            })?;

        if let Some(sess) = self.sessions.get(&sid)
            && let Some(existing) = sess.handles.iter().find(|h| h.opaque == opaque)
        {
            out.extend_from_slice(&existing.handle_id.to_le_bytes());
            out.extend_from_slice(&existing.handle_token.to_le_bytes());
            out.push(u8::from(cached));
            out.extend_from_slice(&[0u8; 7]);
            return Ok(());
        }
        if current_handles >= MAX_SHADER_HANDLES_PER_SESSION {
            return Err(ENOSPC);
        }

        let handle_id = self.next_wire_handle_id;
        self.next_wire_handle_id = self.next_wire_handle_id.checked_add(1).ok_or(ENOSPC)?;
        self.token_epoch = mix64(
            self.token_epoch ^ handle_id ^ sid.rotate_left(13) ^ source_hash ^ (target_sm as u64),
        );
        let handle_token = self.token_epoch.max(1);
        if let Some(sess) = self.sessions.get_mut(&sid) {
            sess.handles.push(SessionWireHandle {
                handle_id,
                handle_token,
                opaque,
            });
        }
        self.telemetry.shader_handles_minted =
            self.telemetry.shader_handles_minted.saturating_add(1);
        out.extend_from_slice(&handle_id.to_le_bytes());
        out.extend_from_slice(&handle_token.to_le_bytes());
        out.push(u8::from(cached));
        out.extend_from_slice(&[0u8; 7]);
        Ok(())
    }

    fn op_authorize_shader_handle(&mut self, proc_id: u64, payload: &[u8]) -> Result<(), i64> {
        // Payload: [surface_id:8][handle_id:8][handle_token:8] => 24 bytes.
        if payload.len() != 24 {
            return Err(EINVAL);
        }
        let sid = read_u64_le(payload, 0);
        let handle_id = read_u64_le(payload, 8);
        let handle_token = read_u64_le(payload, 16);
        let surface_id = self.require_owned_surface(proc_id, sid)?;
        self.authorize_wire_handle(surface_id, handle_id, handle_token)
    }

    fn op_commit_ui_frame(
        &mut self,
        proc_id: u64,
        payload: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), i64> {
        // Payload:
        // [surface_id:8][width:4][height:4][frame_seq:8][liquid_controls:4][summary_len:4]
        // [shader_handle_id:8][shader_handle_token:8][state_hash:8][summary_utf8] => 56 + summary_len
        if payload.len() < 56 {
            return Err(EINVAL);
        }
        let sid = read_u64_le(payload, 0);
        let width = read_u32_le(payload, 8);
        let height = read_u32_le(payload, 12);
        let _frame_seq = read_u64_le(payload, 16);
        let liquid_controls = read_u32_le(payload, 24);
        let summary_len = read_u32_le(payload, 28) as usize;
        let shader_handle_id = read_u64_le(payload, 32);
        let shader_handle_token = read_u64_le(payload, 40);
        let state_hash = read_u64_le(payload, 48);
        if !(1..=1920).contains(&width)
            || !(1..=1080).contains(&height)
            || summary_len > MAX_UI_SUMMARY_BYTES
            || payload.len() != 56 + summary_len
        {
            return Err(EINVAL);
        }
        let _summary = core::str::from_utf8(&payload[56..]).map_err(|_| EINVAL)?;
        let surface_id = self.require_owned_surface(proc_id, sid)?;

        let shader_authorized = if shader_handle_id != 0 || shader_handle_token != 0 {
            self.authorize_wire_handle(surface_id, shader_handle_id, shader_handle_token)?;
            true
        } else {
            false
        };

        let sess = self.sessions.get_mut(&sid).ok_or(ENOENT)?;
        sess.frames_committed = sess.frames_committed.saturating_add(1);
        sess.last_width = width;
        sess.last_height = height;
        sess.last_state_hash = state_hash;
        let accepted = sess.frames_committed;
        let is_cranscript = sess.kind == UiSessionKind::CranScriptLiveUi;

        self.telemetry.frames_committed = self.telemetry.frames_committed.saturating_add(1);
        self.telemetry.liquid_controls_total = self
            .telemetry
            .liquid_controls_total
            .saturating_add(u64::from(liquid_controls));
        if is_cranscript {
            self.telemetry.cranscript_frames = self.telemetry.cranscript_frames.saturating_add(1);
        }
        out.extend_from_slice(&accepted.to_le_bytes());
        out.push(u8::from(shader_authorized));
        out.extend_from_slice(&[0u8; 7]);
        Ok(())
    }

    fn op_deliver_input(
        &mut self,
        proc_id: u64,
        payload: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), i64> {
        // Payload: [surface_id:8][kind:1][pad:3][arg0:4][arg1:4] => 20 bytes.
        if payload.len() != 20 || payload[9..12] != [0, 0, 0] {
            return Err(EINVAL);
        }
        let sid = read_u64_le(payload, 0);
        let _kind = UiInputKind::from_u8(payload[8]).ok_or(EINVAL)?;
        let _surface_id = self.require_owned_surface(proc_id, sid)?;
        let sess = self.sessions.get_mut(&sid).ok_or(ENOENT)?;
        sess.inputs_delivered = sess.inputs_delivered.saturating_add(1);
        let count = sess.inputs_delivered;
        self.telemetry.inputs_delivered = self.telemetry.inputs_delivered.saturating_add(1);
        out.extend_from_slice(&count.to_le_bytes());
        Ok(())
    }

    fn op_revoke_session_shaders(
        &mut self,
        proc_id: u64,
        payload: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), i64> {
        if payload.len() != 8 {
            return Err(EINVAL);
        }
        let sid = read_u64_le(payload, 0);
        let surface_id = self.require_owned_surface(proc_id, sid)?;
        let report = self.registry.revoke_surface(surface_id);
        if let Some(sess) = self.sessions.get_mut(&sid) {
            sess.handles.clear();
        }
        self.telemetry.shader_handles_revoked = self
            .telemetry
            .shader_handles_revoked
            .saturating_add(report.handles_revoked as u64);
        out.extend_from_slice(&(report.packs_removed as u32).to_le_bytes());
        out.extend_from_slice(&(report.handles_revoked as u32).to_le_bytes());
        Ok(())
    }

    fn require_owned_surface(&mut self, proc_id: u64, sid: u64) -> Result<SurfaceId, i64> {
        match self.sessions.get(&sid) {
            Some(sess) if sess.owner_proc == proc_id => Ok(sess.surface_id),
            Some(_) => {
                self.telemetry.cross_session_denials =
                    self.telemetry.cross_session_denials.saturating_add(1);
                Err(EACCES)
            }
            None => Err(ENOENT),
        }
    }

    fn authorize_wire_handle(
        &mut self,
        requester_surface: SurfaceId,
        handle_id: u64,
        handle_token: u64,
    ) -> Result<(), i64> {
        if handle_id == 0 || handle_token == 0 {
            self.telemetry.cross_session_denials =
                self.telemetry.cross_session_denials.saturating_add(1);
            return Err(EACCES);
        }
        // Locate the opaque handle across all active sessions so cross-session attempts hit
        // ShaderHandleRegistry::authorize and increment cross_session_denials fail-closed.
        let mut found: Option<OpaqueShaderHandle> = None;
        for sess in self.sessions.values() {
            if let Some(entry) = sess.handles.iter().find(|h| h.handle_id == handle_id) {
                if entry.handle_token != handle_token {
                    self.telemetry.cross_session_denials =
                        self.telemetry.cross_session_denials.saturating_add(1);
                    return Err(EACCES);
                }
                found = Some(entry.opaque);
                break;
            }
        }
        let Some(opaque) = found else {
            self.telemetry.cross_session_denials =
                self.telemetry.cross_session_denials.saturating_add(1);
            return Err(EACCES);
        };
        match self
            .registry
            .authorize(opaque, SurfaceScope::Surface(requester_surface))
        {
            Ok(_) => Ok(()),
            Err(err) => {
                self.telemetry.cross_session_denials =
                    self.telemetry.cross_session_denials.saturating_add(1);
                Err(shader_err_to_errno(err))
            }
        }
    }
}

fn shader_err_to_errno(err: ShaderRegistryError) -> i64 {
    match err {
        ShaderRegistryError::CrossSurfaceAccessDenied { .. }
        | ShaderRegistryError::InvalidOrRevokedHandle
        | ShaderRegistryError::CompilerIdMismatch { .. }
        | ShaderRegistryError::V1PackRejectedWhenCompilerPinned { .. } => EACCES,
        ShaderRegistryError::StageNotFound => ENOENT,
        ShaderRegistryError::InvalidCrnpHeader
        | ShaderRegistryError::InvalidCrnvBlob
        | ShaderRegistryError::UnsupportedSm(_)
        | ShaderRegistryError::SmMismatch { .. }
        | ShaderRegistryError::CrnvSmMismatch { .. }
        | ShaderRegistryError::SessionRequiresSurfaceOwner => EINVAL,
    }
}

fn write_error_reply(out: &mut Vec<u8>, op: UiIpcOp, req_id: u64, errno: i64) {
    let hdr = UiIpcHeader {
        magic: CRANOS_ABI_UI_MAGIC,
        version: CRANOS_ABI_UI_VERSION,
        op,
        flags: UI_IPC_FLAG_RESPONSE,
        reserved: 0,
        payload_len: 0,
        req_id,
        status: errno,
    };
    out.extend_from_slice(&hdr.encode());
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Abstract byte transport for [`Ring3UiClient`] (`INT 0x81 SYS_UI_IPC` in Ring 3, or
/// in-memory broker dispatch in host tests).
pub trait UiIpcTransport {
    /// Sends `req_frame` to the kernel broker and writes the response frame into `rx_buf`.
    fn exchange(&mut self, req_frame: &[u8], rx_buf: &mut [u8]) -> Result<usize, i64>;
}

/// Ergonomic `#![no_std]` Ring-3 UI IPC client talking versioned `cranos-abi` frames.
pub struct Ring3UiClient<T: UiIpcTransport> {
    transport: T,
    next_req_id: u64,
    tx_buf: Vec<u8>,
    rx_buf: Vec<u8>,
}

impl<T: UiIpcTransport> Ring3UiClient<T> {
    /// Creates a new client wrapping `transport`.
    pub fn new(transport: T) -> Self {
        Self {
            transport,
            next_req_id: 1,
            tx_buf: Vec::with_capacity(256),
            rx_buf: vec![0u8; 4096],
        }
    }

    /// Sends a raw pre-encoded frame (useful for negative protocol/version testing).
    pub fn exchange_raw(&mut self, raw_req: &[u8]) -> Result<UiIpcHeader, i64> {
        let n = self.transport.exchange(raw_req, &mut self.rx_buf)?;
        let (hdr, _payload) = UiIpcHeader::decode(&self.rx_buf[..n]).map_err(|_| EINVAL)?;
        if hdr.status != 0 {
            return Err(hdr.status);
        }
        Ok(hdr)
    }

    fn call(&mut self, op: UiIpcOp, payload: &[u8]) -> Result<Vec<u8>, i64> {
        let req_id = self.next_req_id;
        self.next_req_id = self.next_req_id.wrapping_add(1).max(1);
        let hdr = UiIpcHeader {
            magic: CRANOS_ABI_UI_MAGIC,
            version: CRANOS_ABI_UI_VERSION,
            op,
            flags: UI_IPC_FLAG_REQUEST,
            reserved: 0,
            payload_len: payload.len() as u32,
            req_id,
            status: 0,
        };
        self.tx_buf.clear();
        self.tx_buf.reserve(UI_IPC_HEADER_LEN + payload.len());
        self.tx_buf.extend_from_slice(&hdr.encode());
        self.tx_buf.extend_from_slice(payload);
        let n = self.transport.exchange(&self.tx_buf, &mut self.rx_buf)?;
        let (reply_hdr, reply_payload) =
            UiIpcHeader::decode(&self.rx_buf[..n]).map_err(|_| EINVAL)?;
        if reply_hdr.flags != UI_IPC_FLAG_RESPONSE
            || reply_hdr.op != op
            || reply_hdr.req_id != req_id
        {
            return Err(EINVAL);
        }
        if reply_hdr.status != 0 {
            return Err(reply_hdr.status);
        }
        Ok(reply_payload.to_vec())
    }

    /// Performs the versioned `cranos-abi` PAL handshake with the kernel UI broker.
    pub fn handshake(
        &mut self,
        req: &PalHandshakeRequest,
        kind: UiSessionKind,
    ) -> Result<UiHandshakeOutcome, i64> {
        let mut payload = [0u8; 32];
        payload[0..4].copy_from_slice(&req.magic.to_le_bytes());
        payload[4..6].copy_from_slice(&req.pal_version.to_le_bytes());
        payload[6..8].copy_from_slice(&req.ui_ipc_version.to_le_bytes());
        payload[8..10].copy_from_slice(&req.reserved.to_le_bytes());
        payload[10] = req.transport as u8;
        payload[11] = kind as u8;
        payload[12..16].copy_from_slice(&req.requested_caps.bits().to_le_bytes());
        payload[16..24].copy_from_slice(&req.process_abi_version.to_le_bytes());
        payload[24..32].copy_from_slice(&req.worker_abi_version.to_le_bytes());
        let reply = self.call(UiIpcOp::Handshake, &payload)?;
        if reply.len() != 24 {
            return Err(EINVAL);
        }
        let transport = PalTransport::from_u8(reply[4]).ok_or(EINVAL)?;
        Ok(UiHandshakeOutcome {
            pal_version: read_u16_le(&reply, 0),
            ui_ipc_version: read_u16_le(&reply, 2),
            transport,
            granted_caps: PalCaps::from_bits(read_u32_le(&reply, 8)),
            pinned_target_sm: read_u32_le(&reply, 12),
            pinned_compiler_id: read_u64_le(&reply, 16),
        })
    }

    /// Opens a new isolated Ring-3 UI session and returns its non-zero `surface_id`.
    pub fn open_session(&mut self, kind: UiSessionKind) -> Result<u64, i64> {
        let reply = self.call(UiIpcOp::OpenSession, &[kind as u8, 0, 0, 0])?;
        if reply.len() != 8 {
            return Err(EINVAL);
        }
        Ok(read_u64_le(&reply, 0))
    }

    /// Closes an owned UI session and atomically revokes its per-session shader handles.
    pub fn close_session(&mut self, surface_id: u64) -> Result<UiSessionCloseOutcome, i64> {
        let reply = self.call(UiIpcOp::CloseSession, &surface_id.to_le_bytes())?;
        if reply.len() != 8 {
            return Err(EINVAL);
        }
        Ok(UiSessionCloseOutcome {
            packs_revoked: read_u32_le(&reply, 0),
            handles_revoked: read_u32_le(&reply, 4),
        })
    }

    /// Registers a `CRNP` v2 shader archive scoped strictly to `surface_id`.
    pub fn register_shader_pack(
        &mut self,
        surface_id: u64,
        crnp_pack: &[u8],
    ) -> Result<(u64, u32), i64> {
        let mut payload = Vec::with_capacity(12 + crnp_pack.len());
        payload.extend_from_slice(&surface_id.to_le_bytes());
        payload.extend_from_slice(&(crnp_pack.len() as u32).to_le_bytes());
        payload.extend_from_slice(crnp_pack);
        let reply = self.call(UiIpcOp::RegisterShaderPack, &payload)?;
        if reply.len() != 12 {
            return Err(EINVAL);
        }
        Ok((read_u64_le(&reply, 0), read_u32_le(&reply, 8)))
    }

    /// Resolves and mints an opaque per-session custom shader handle for `surface_id`.
    pub fn resolve_shader_handle(
        &mut self,
        surface_id: u64,
        source_hash: u64,
        entry: &str,
        target_sm: u32,
    ) -> Result<WireShaderHandle, i64> {
        let mut payload = Vec::with_capacity(32 + entry.len());
        payload.extend_from_slice(&surface_id.to_le_bytes());
        payload.extend_from_slice(&source_hash.to_le_bytes());
        payload.extend_from_slice(&0u64.to_le_bytes());
        payload.extend_from_slice(&target_sm.to_le_bytes());
        payload.extend_from_slice(&(entry.len() as u16).to_le_bytes());
        payload.extend_from_slice(&0u16.to_le_bytes());
        payload.extend_from_slice(entry.as_bytes());
        let reply = self.call(UiIpcOp::ResolveShaderHandle, &payload)?;
        if reply.len() != 24 {
            return Err(EINVAL);
        }
        Ok(WireShaderHandle {
            handle_id: read_u64_le(&reply, 0),
            handle_token: read_u64_le(&reply, 8),
            cached: reply[16] != 0,
        })
    }

    /// Verifies that `surface_id` is authorized to bind `handle`.
    pub fn authorize_shader_handle(
        &mut self,
        surface_id: u64,
        handle: WireShaderHandle,
    ) -> Result<(), i64> {
        let mut payload = [0u8; 24];
        payload[0..8].copy_from_slice(&surface_id.to_le_bytes());
        payload[8..16].copy_from_slice(&handle.handle_id.to_le_bytes());
        payload[16..24].copy_from_slice(&handle.handle_token.to_le_bytes());
        let _ = self.call(UiIpcOp::AuthorizeShaderHandle, &payload)?;
        Ok(())
    }

    /// Commits one rendered Ring-3 UI surface frame (optionally bound to a custom shader handle).
    pub fn commit_ui_frame(&mut self, commit: &UiFrameCommit<'_>) -> Result<UiFrameAck, i64> {
        let summary_bytes = commit.summary.as_bytes();
        let mut payload = Vec::with_capacity(56 + summary_bytes.len());
        payload.extend_from_slice(&commit.surface_id.to_le_bytes());
        payload.extend_from_slice(&commit.width.to_le_bytes());
        payload.extend_from_slice(&commit.height.to_le_bytes());
        payload.extend_from_slice(&commit.frame_seq.to_le_bytes());
        payload.extend_from_slice(&commit.liquid_controls.to_le_bytes());
        payload.extend_from_slice(&(summary_bytes.len() as u32).to_le_bytes());
        payload.extend_from_slice(&commit.shader_handle.handle_id.to_le_bytes());
        payload.extend_from_slice(&commit.shader_handle.handle_token.to_le_bytes());
        payload.extend_from_slice(&commit.state_hash.to_le_bytes());
        payload.extend_from_slice(summary_bytes);
        let reply = self.call(UiIpcOp::CommitUiFrame, &payload)?;
        if reply.len() != 16 {
            return Err(EINVAL);
        }
        Ok(UiFrameAck {
            accepted_frames: read_u64_le(&reply, 0),
            shader_authorized: reply[8] != 0,
        })
    }

    /// Delivers a structured input event to an owned session.
    pub fn deliver_input(
        &mut self,
        surface_id: u64,
        kind: UiInputKind,
        arg0: u32,
        arg1: u32,
    ) -> Result<u64, i64> {
        let mut payload = [0u8; 20];
        payload[0..8].copy_from_slice(&surface_id.to_le_bytes());
        payload[8] = kind as u8;
        payload[12..16].copy_from_slice(&arg0.to_le_bytes());
        payload[16..20].copy_from_slice(&arg1.to_le_bytes());
        let reply = self.call(UiIpcOp::DeliverInput, &payload)?;
        if reply.len() != 8 {
            return Err(EINVAL);
        }
        Ok(read_u64_le(&reply, 0))
    }

    /// Explicitly revokes all per-session custom shader packs & handles for `surface_id`
    /// without closing the session (for live `CranScript` hot-reload).
    pub fn revoke_session_shaders(&mut self, surface_id: u64) -> Result<(u32, u32), i64> {
        let reply = self.call(UiIpcOp::RevokeSessionShaders, &surface_id.to_le_bytes())?;
        if reply.len() != 8 {
            return Err(EINVAL);
        }
        Ok((read_u32_le(&reply, 0), read_u32_le(&reply, 4)))
    }
}

/// Pure-safe Ring-3 `CranScript` live-UI runtime built directly on [`HostedCranScriptEvaluator`]
/// with strict `AppRights::standard_ui()` (zero ambient hardware, storage, or kernel privileges).
pub struct Ring3CranScriptLiveUi {
    evaluator: HostedCranScriptEvaluator,
    state: AppStateSnapshot,
    clock_ms: u64,
}

impl Ring3CranScriptLiveUi {
    /// Creates a fresh sandboxed `CranScript` live-UI instance for Ring 3.
    pub fn new(schema_version: u64) -> Self {
        Self {
            evaluator: HostedCranScriptEvaluator::default(),
            state: AppStateSnapshot::new(schema_version),
            clock_ms: 1_000,
        }
    }

    /// Evaluates one declarative `CranScript` UI frame under hard resource budgets and
    /// fail-closed standard UI rights.
    pub fn render_frame(&mut self, code: &str) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        let mut services = PreviewServices::new(
            AppRights::standard_ui(),
            FakeClock::new(self.clock_ms),
            RecordedTelemetry::default(),
        );
        self.clock_ms = self.clock_ms.saturating_add(16);
        let res = self
            .evaluator
            .eval_frame(code, &mut self.state, &mut services);
        services.teardown();
        res
    }

    /// Invokes a named interactive control (`Button`, `Switch`, `Slider`, `TextField`) inside
    /// the live `CranScript` UI and returns the updated state frame.
    pub fn trigger_control(
        &mut self,
        code: &str,
        control: &str,
        input: Option<&str>,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        let mut services = PreviewServices::new(
            AppRights::standard_ui(),
            FakeClock::new(self.clock_ms),
            RecordedTelemetry::default(),
        );
        self.clock_ms = self.clock_ms.saturating_add(16);
        let res =
            self.evaluator
                .invoke_control(code, control, input, &mut self.state, &mut services);
        services.teardown();
        res
    }

    /// Computes a deterministic 64-bit hash over the evaluated frame's texts and controls
    /// so Ring-3 commits carry verifiable state evolution without leaking host pointers.
    pub fn frame_state_hash(frame: &EvaluatedFrame) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        let mix = |acc: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *acc ^= u64::from(b);
                *acc = acc.wrapping_mul(0x0100_0000_01B3);
            }
        };
        mix(&mut h, &(frame.node_count as u64).to_le_bytes());
        for text in &frame.texts {
            mix(&mut h, text.as_bytes());
            mix(&mut h, &[0x1F]);
        }
        for ctl in &frame.interactive_controls {
            mix(&mut h, ctl.as_bytes());
            mix(&mut h, &[0x1E]);
        }
        h
    }
}
