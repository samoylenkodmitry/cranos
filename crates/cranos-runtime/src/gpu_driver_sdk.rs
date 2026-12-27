//! Track F Stage 4 Priority #6 (`#173` / `#2`): capability-mediated Ring-3 GPU driver SDK.
//!
//! Enables an isolated Ring-3 GPU driver (or LLM-generated GPU sub-driver) to manage command
//! submission, VRAM/IOMMU-DMA allocations, and GSP/firmware RPC interaction strictly through
//! kernel-mediated capabilities with zero direct physical memory access and deterministic
//! detach, IOMMU TLB flush, PCIe FLR reset, and restart fault recovery.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;
use crate::kernel_svm_smp_uefi_hotpath::{
    push_hex_prefixed_u64, push_hex_prefixed_u64_18, push_u64_dec, write_json_quoted_str_into,
};
use crate::tool_json_hotpath::push_hex_u16;
use crate::vulkan::FlatHandleMap;

fn bar_window_limit_err(bar_label: &str, end: u64, limit: u64) -> String {
    let mut out = String::with_capacity(64);
    out.push_str(bar_label);
    out.push_str(" window end ");
    push_hex_prefixed_u64(&mut out, end);
    out.push_str(" exceeds device ");
    out.push_str(bar_label);
    out.push(' ');
    push_hex_prefixed_u64(&mut out, limit);
    out
}

fn manifest_limit_err(prefix: &str, val: usize, suffix: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + suffix.len() + 20);
    out.push_str(prefix);
    push_u64_dec(&mut out, val as u64);
    out.push_str(suffix);
    out
}

/// SDK protocol version reported in telemetry and HTTP status payloads.
pub const GPU_DRIVER_SDK_VERSION: u32 = 1;
/// Ring-3 GPU driver ABI version (`"CRGP"` v1.0).
pub const GPU_DRIVER_ABI_VERSION: u64 = 0x4352_4750_0001_0000;
/// Binary magic header for serialized [`GpuDriverManifest`] blobs.
pub const GPU_MANIFEST_MAGIC: &[u8; 8] = b"CRGPDRV1";
/// Current manifest binary format version.
pub const GPU_MANIFEST_FORMAT_VERSION: u32 = 1;
/// Allocation granularity for VRAM and IOMMU DMA regions (4 KiB).
pub const GPU_PAGE_SIZE: u64 = 4096;
/// Guard gap inserted between isolated driver GPU VA mappings (64 KiB).
pub const GPU_VA_GUARD_GAP: u64 = 64 * 1024;
/// Base virtual address for isolated driver GPU VA allocations (non-zero so null faults).
pub const GPU_DRIVER_VA_BASE: u64 = 0x0000_0001_0000_0000;
/// Base IOVA for isolated per-driver IOMMU DMA buffers (non-zero so null DMA faults).
pub const GPU_DRIVER_IOVA_BASE: u64 = 0x0001_0000;
/// Maximum allowlisted BAR register windows per manifest.
pub const MAX_BAR_WINDOWS: usize = 32;
/// Maximum BAR0 aperture length exposed to an isolated driver (16 MiB).
pub const MAX_BAR0_SIZE: u64 = 16 << 20;
/// Maximum BAR1 aperture length exposed to an isolated driver (256 MiB).
pub const MAX_BAR1_SIZE: u64 = 256 << 20;
/// Maximum VRAM quota per isolated GPU driver (8 GiB).
pub const MAX_VRAM_BUDGET_BYTES: u64 = 8 << 30;
/// Maximum IOMMU DMA quota per isolated GPU driver (64 MiB).
pub const MAX_DMA_BUDGET_BYTES: u64 = 64 << 20;
/// Maximum command ring depth per driver.
pub const MAX_COMMAND_RING_ENTRIES: usize = 256;
/// Maximum simultaneously inflight command submissions per driver.
pub const MAX_INFLIGHT_SUBMISSIONS: usize = 64;
/// Maximum pushbuffer byte length per command submission (64 KiB).
pub const MAX_PUSHBUFFER_BYTES: u32 = 64 * 1024;
/// Maximum payload bytes per mediated GSP/firmware RPC message (4 KiB).
pub const MAX_FIRMWARE_RPC_PAYLOAD: usize = 4096;
/// Maximum distinct allowlisted firmware RPC opcodes per manifest.
pub const MAX_FIRMWARE_ALLOWED_OPCODES: usize = 32;
/// Maximum retained audit receipts per harness instance.
pub const MAX_DRIVER_RECEIPTS: usize = 128;
/// Maximum driver name length in bytes.
pub const MAX_DRIVER_NAME_LEN: usize = 64;
/// Maximum encoded manifest byte length.
pub const MAX_MANIFEST_BYTES: usize = 16 * 1024;
/// Default mediated GSP RPC watchdog timeout in milliseconds.
pub const DEFAULT_RPC_TIMEOUT_MS: u64 = 500;

/// Safe GSP/firmware RPC opcode: query GPU capabilities.
pub const RPC_OP_QUERY_CAPS: u16 = 0x0001;
/// Safe GSP/firmware RPC opcode: initialize firmware channel context.
pub const RPC_OP_INIT_CONTEXT: u16 = 0x0002;
/// Safe GSP/firmware RPC opcode: allocate compute/copy engine channel.
pub const RPC_OP_ALLOC_CHANNEL: u16 = 0x0003;
/// Safe GSP/firmware RPC opcode: bind mediated VRAM/GTT handle.
pub const RPC_OP_BIND_MEMORY: u16 = 0x0004;
/// Safe GSP/firmware RPC opcode: submit engine kick notification.
pub const RPC_OP_SUBMIT_NOTIFY: u16 = 0x0005;
/// Safe GSP/firmware RPC opcode: request power/clock performance hint.
pub const RPC_OP_CLOCK_HINT: u16 = 0x0006;
/// Reserved start of kernel-only privileged firmware opcodes (always denied to Ring-3).
pub const RPC_OP_PRIVILEGED_BASE: u16 = 0xFF00;

/// Safe read-only BAR0 register: `NV_PMC_BOOT_0` architecture identification.
pub const BAR0_PMC_BOOT_0: u64 = 0x0000_0000;
/// Safe read-only BAR0 register: `NV_PTIMER_TIME_0` monotonic timer low word.
pub const BAR0_PTIMER_LO: u64 = 0x0000_9400;
/// Safe BAR0 usermode doorbell base offset.
pub const BAR0_USERMODE_DOORBELL_BASE: u64 = 0x0081_0000;
/// Safe BAR0 usermode doorbell window size (64 KiB).
pub const BAR0_USERMODE_DOORBELL_LEN: u64 = 0x0001_0000;

const ZERO_HASH: [u8; 32] = [0u8; 32];

// Unconditionally forbidden BAR0 hardware security windows that Ring-3 GPU drivers may never
// declare in a manifest or access at runtime.
const FORBIDDEN_BAR0_ZONES: [(u64, u64, &str); 7] = [
    (0x0000_1000, 0x0000_1000, "pbus_bar_remap_control"),
    (0x0008_8000, 0x0000_1000, "xve_pci_config_mirror"),
    (0x0010_0C00, 0x0000_0400, "pfb_mmu_root_control"),
    (0x0010_A000, 0x0000_2000, "pmu_falcon_ucode_control"),
    (0x0011_0000, 0x0000_4000, "gsp_falcon_control"),
    (0x0030_0000, 0x0002_0000, "vbios_boot_rom"),
    (0x0084_0000, 0x0000_4000, "sec2_falcon_control"),
];

/// GPU SM architecture generation targeted by a Ring-3 driver manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u16)]
pub enum GpuSmArch {
    /// Hardware-independent simulated GPU target for host/kernel selftests.
    GenericSim = 0,
    /// NVIDIA Turing (SM 7.5, e.g. RTX 20-series).
    Turing = 75,
    /// NVIDIA Ampere (SM 8.6, e.g. RTX 30-series).
    Ampere = 86,
    /// NVIDIA Ada Lovelace (SM 8.9, e.g. RTX 40-series).
    Ada = 89,
    /// NVIDIA Blackwell (SM 10.0, e.g. RTX 50-series).
    Blackwell = 100,
}

impl GpuSmArch {
    /// Decodes a wire `u16` SM generation code.
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::GenericSim),
            75 => Some(Self::Turing),
            86 => Some(Self::Ampere),
            89 => Some(Self::Ada),
            100 => Some(Self::Blackwell),
            _ => None,
        }
    }

    /// Returns the numeric SM generation identifier.
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Canonical architecture name string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GenericSim => "generic_sim",
            Self::Turing => "turing_sm75",
            Self::Ampere => "ampere_sm86",
            Self::Ada => "ada_sm89",
            Self::Blackwell => "blackwell_sm100",
        }
    }

    /// Simulated `NV_PMC_BOOT_0` identification word for this generation.
    pub const fn boot0_id(self) -> u32 {
        match self {
            Self::GenericSim => 0x1600_00A1,
            Self::Turing => 0x1640_00A1,
            Self::Ampere => 0x1760_00A1,
            Self::Ada => 0x1940_00A1,
            Self::Blackwell => 0x1B20_00A1,
        }
    }
}

/// GPU PCI BAR selector mediated by [`GpuBarPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum GpuBarIndex {
    /// BAR0 MMIO register space.
    Bar0 = 0,
    /// BAR1 VRAM aperture window.
    Bar1 = 1,
}

impl GpuBarIndex {
    /// Decodes a BAR index wire byte.
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Bar0),
            1 => Some(Self::Bar1),
            _ => None,
        }
    }

    /// Returns the numeric BAR index (`0` or `1`).
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Maximum legal byte span for this BAR.
    pub const fn max_size(self) -> u64 {
        match self {
            Self::Bar0 => MAX_BAR0_SIZE,
            Self::Bar1 => MAX_BAR1_SIZE,
        }
    }
}

/// Explicit non-overlapping BAR register window declared by a driver manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BarWindow {
    /// Target PCI BAR (`Bar0` or `Bar1`).
    pub bar: GpuBarIndex,
    /// Starting byte offset within the BAR (4-byte aligned).
    pub offset: u64,
    /// Window length in bytes (non-zero, 4-byte multiple).
    pub len: u64,
    /// Whether reads are permitted inside this window.
    pub readable: bool,
    /// Whether writes are permitted inside this window.
    pub writable: bool,
}

impl BarWindow {
    /// Returns the exclusive end offset, or `None` on overflow.
    pub const fn end(self) -> Option<u64> {
        self.offset.checked_add(self.len)
    }

    /// Validates alignment, non-zero length, permissions, BAR upper bound, and security zones.
    pub fn validate(self) -> Result<(), GpuSdkError> {
        if self.len == 0 || !self.len.is_multiple_of(4) || !self.offset.is_multiple_of(4) {
            return Err(GpuSdkError::InvalidManifest(
                "bar_windows",
                String::from("window offset and length must be non-zero 4-byte aligned"),
            ));
        }
        if !self.readable && !self.writable {
            return Err(GpuSdkError::InvalidManifest(
                "bar_windows",
                String::from("window must permit read or write"),
            ));
        }
        let end = self.end().ok_or_else(|| {
            GpuSdkError::InvalidManifest("bar_windows", String::from("window end overflow"))
        })?;
        if end > self.bar.max_size() {
            let mut msg = String::with_capacity(72);
            msg.push_str("bar");
            push_u64_dec(&mut msg, u64::from(self.bar.as_u8()));
            msg.push_str(" window [");
            push_hex_prefixed_u64(&mut msg, self.offset);
            msg.push_str("..");
            push_hex_prefixed_u64(&mut msg, end);
            msg.push_str(") exceeds max size ");
            push_hex_prefixed_u64(&mut msg, self.bar.max_size());
            return Err(GpuSdkError::InvalidManifest("bar_windows", msg));
        }
        if self.bar == GpuBarIndex::Bar0 && overlaps_forbidden_bar0(self.offset, self.len).is_some()
        {
            return Err(GpuSdkError::ForbiddenBarWindow {
                bar: self.bar,
                offset: self.offset,
                len: self.len,
            });
        }
        Ok(())
    }
}

/// Bitmask of mediated GSP/firmware mailbox capabilities requested by a driver manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FirmwareCapFlags(u32);

impl FirmwareCapFlags {
    /// No firmware RPC capabilities granted.
    pub const NONE: Self = Self(0);
    /// Permit read-only capability and initialization queries.
    pub const QUERY_CAPS: Self = Self(1 << 0);
    /// Permit mediated engine channel creation.
    pub const ALLOC_CHANNEL: Self = Self(1 << 1);
    /// Permit mediated memory handle binding.
    pub const BIND_MEMORY: Self = Self(1 << 2);
    /// Permit engine submission notifications.
    pub const SUBMIT_NOTIFY: Self = Self(1 << 3);
    /// Permit non-privileged performance/clock hints.
    pub const CLOCK_HINT: Self = Self(1 << 4);
    /// Bitmask of all valid Ring-3 safe firmware capability flags.
    pub const ALL_SAFE_BITS: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4);

    /// Constructs flags strictly rejecting any unknown or reserved bits.
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if (bits & !Self::ALL_SAFE_BITS) != 0 {
            None
        } else {
            Some(Self(bits))
        }
    }

    /// Convenience constructor granting all safe Ring-3 firmware mailbox capabilities.
    pub const fn all_safe() -> Self {
        Self(Self::ALL_SAFE_BITS)
    }

    /// Returns the raw capability bitmask.
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when every bit in `required` is set.
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    /// Returns the required capability flag for a safe firmware RPC opcode, if known.
    pub const fn required_for_opcode(opcode: u16) -> Option<Self> {
        match opcode {
            RPC_OP_QUERY_CAPS | RPC_OP_INIT_CONTEXT => Some(Self::QUERY_CAPS),
            RPC_OP_ALLOC_CHANNEL => Some(Self::ALLOC_CHANNEL),
            RPC_OP_BIND_MEMORY => Some(Self::BIND_MEMORY),
            RPC_OP_SUBMIT_NOTIFY => Some(Self::SUBMIT_NOTIFY),
            RPC_OP_CLOCK_HINT => Some(Self::CLOCK_HINT),
            _ => None,
        }
    }
}

/// Unique kernel-assigned identifier for an isolated GPU driver slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuDriverId(pub u64);

/// Unforgeable kernel-issued capability token bound to one driver slot and monotonic epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuCapabilityToken(u64);

impl GpuCapabilityToken {
    /// Constructs a token binding driver slot, domain tag, and non-zero monotonic epoch.
    pub const fn new(slot: u16, tag: u16, epoch: u32) -> Self {
        let raw = ((epoch as u64) << 32) | ((tag as u64) << 16) | (slot as u64);
        Self(raw)
    }

    /// Constructs a token from raw bits (used by adversarial tests to probe forged tokens).
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the raw 64-bit token value.
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Extracts the driver slot index.
    pub const fn slot(self) -> u16 {
        (self.0 & 0xFFFF) as u16
    }

    /// Extracts the monotonic generation epoch.
    pub const fn epoch(self) -> u32 {
        (self.0 >> 32) as u32
    }
}

/// Unique kernel-issued handle for one VRAM or IOMMU DMA allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuAllocId(pub u64);

/// Unique kernel-issued handle for one mediated usermode doorbell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuDoorbellId(pub u64);

/// Strictly monotonic fence identifier assigned to each accepted command submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuFenceId(pub u64);

/// Strictly monotonic correlation sequence number for mediated GSP/firmware RPC requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuRpcSeq(pub u64);

/// Lifecycle state machine of an isolated Ring-3 GPU driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuDriverLifecycle {
    /// No manifest bound and no grants active.
    Unbound,
    /// Manifest verified and capability grant issued; firmware not yet initialized.
    Bound,
    /// Mediated GSP/firmware context initialized; ready to activate command submission.
    FirmwareReady,
    /// Fully active and accepting mediated BAR, VRAM/DMA, command ring, and RPC calls.
    Active,
    /// Hardware or protocol fault detected; all accesses denied pending recovery.
    Faulted,
    /// Revoking grants, flushing IOMMU TLB, and executing PCIe FLR reset.
    Resetting,
    /// Quiesced suspended state with inflight fences drained; preserves allocations until resume.
    Suspended,
    /// Explicitly detached with all grants, allocations, doorbells, and fences reclaimed.
    Detached,
}

impl GpuDriverLifecycle {
    /// Canonical lowercase lifecycle state label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unbound => "unbound",
            Self::Bound => "bound",
            Self::FirmwareReady => "firmware_ready",
            Self::Active => "active",
            Self::Faulted => "faulted",
            Self::Resetting => "resetting",
            Self::Suspended => "suspended",
            Self::Detached => "detached",
        }
    }
}

/// Hardware or protocol fault reason triggering deterministic isolation and FLR recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuFaultReason {
    /// GPU MMU reported an invalid page access at `fault_va`.
    MmuFault {
        /// Faulting GPU virtual address.
        fault_va: u64,
    },
    /// Submitted pushbuffer failed to advance `fence` within watchdog budget.
    PushbufferHang {
        /// Hung command fence identifier.
        fence: GpuFenceId,
    },
    /// Mediated GSP/firmware RPC timed out awaiting correlation reply for `seq`.
    GspRpcTimeout {
        /// Timed-out RPC sequence number.
        seq: GpuRpcSeq,
    },
    /// BAR register access timed out on hardware bus.
    BarTimeout {
        /// BAR index that timed out.
        bar: GpuBarIndex,
        /// Register offset that timed out.
        offset: u64,
    },
    /// Device attempted DMA outside its confined IOMMU aperture.
    DmaOverrun {
        /// Faulting IOVA/offset.
        addr: u64,
        /// Faulting byte length.
        len: u64,
    },
    /// Firmware returned a corrupted, oversized, or mismatched correlation reply.
    MalformedFirmwareReply {
        /// Corrupted RPC sequence number.
        seq: GpuRpcSeq,
    },
    /// Explicit operator or watchdog initiated reset.
    OperatorReset,
}

impl GpuFaultReason {
    /// Short machine-readable fault classification label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MmuFault { .. } => "mmu_fault",
            Self::PushbufferHang { .. } => "pushbuffer_hang",
            Self::GspRpcTimeout { .. } => "gsp_rpc_timeout",
            Self::BarTimeout { .. } => "bar_timeout",
            Self::DmaOverrun { .. } => "dma_overrun",
            Self::MalformedFirmwareReply { .. } => "malformed_firmware_reply",
            Self::OperatorReset => "operator_reset",
        }
    }
}

/// Deterministic fault injection knob for [`SimulatedGpuDevice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuFaultInjection {
    /// Normal healthy execution.
    None,
    /// Fail the next command submission with an MMU fault at the specified GPU VA.
    NextCommandMmuFault(u64),
    /// Leave the next command submission hung so watchdog / recovery triggers.
    NextCommandHang,
    /// Drop the next GSP RPC response so the mailbox watchdog triggers timeout.
    NextRpcTimeout,
    /// Fail the next BAR access with a bus timeout fault.
    NextBarTimeout,
    /// Trigger an IOMMU DMA overrun fault on the next DMA transfer.
    NextDmaOverrun,
    /// Corrupt the next GSP RPC reply correlation sequence or length.
    NextMalformedRpcReply,
}

/// Fail-closed error returned by manifest validation, mediation gates, or recovery logic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuSdkError {
    /// Manifest field failed structural or range validation.
    InvalidManifest(&'static str, String),
    /// Manifest attempted to claim a forbidden BAR0 hardware security zone.
    ForbiddenBarWindow {
        /// Target BAR index.
        bar: GpuBarIndex,
        /// Requested window offset.
        offset: u64,
        /// Requested window length.
        len: u64,
    },
    /// Manifest contained overlapping BAR windows on the same BAR.
    OverlappingBarWindow {
        /// Target BAR index.
        bar: GpuBarIndex,
    },
    /// Caller supplied a forged, zeroed, wrong-slot, or stale-epoch capability token.
    InvalidCapabilityToken,
    /// Caller referenced a grant that has already been revoked.
    GrantRevoked,
    /// Operation is illegal in the driver's current [`GpuDriverLifecycle`] state.
    InvalidLifecycleState {
        /// Description of expected lifecycle state(s).
        expected: &'static str,
        /// Current lifecycle state.
        actual: GpuDriverLifecycle,
    },
    /// BAR register read or write violated allowlist windows, permissions, alignment, or security zones.
    BarAccessDenied {
        /// BAR index.
        bar: GpuBarIndex,
        /// Byte offset.
        offset: u64,
        /// Access width in bytes.
        width: u8,
        /// `true` for write, `false` for read.
        write: bool,
        /// Specific policy denial reason.
        reason: &'static str,
    },
    /// Requested VRAM allocation would exceed the manifest's VRAM quota.
    VramQuotaExceeded {
        /// Requested allocation size in bytes.
        requested: u64,
        /// Remaining free quota in bytes.
        available: u64,
    },
    /// Requested IOMMU DMA allocation would exceed the manifest's DMA quota.
    DmaQuotaExceeded {
        /// Requested allocation size in bytes.
        requested: u64,
        /// Remaining free quota in bytes.
        available: u64,
    },
    /// Allocation size, alignment, or handle lookup failed validation.
    InvalidAllocation(&'static str),
    /// Command pushbuffer GPU VA range was unmapped, unreadable, or out of bounds.
    UnmappedGpuVa {
        /// Starting GPU VA.
        va: u64,
        /// Requested byte length.
        len: u64,
    },
    /// DMA read or write exceeded the bounds of the referenced DMA allocation.
    DmaOutOfBounds {
        /// Referenced allocation handle.
        alloc: GpuAllocId,
        /// Byte offset within allocation.
        offset: u64,
        /// Requested transfer length.
        len: u64,
    },
    /// Referenced doorbell handle is unknown or not owned by the active grant.
    InvalidDoorbell(GpuDoorbellId),
    /// Command submission rejected because the inflight submission queue is full.
    CommandRingFull,
    /// Pushbuffer length or alignment was invalid.
    InvalidPushbuffer(&'static str),
    /// Firmware RPC opcode was privileged or omitted from manifest allowlist/capabilities.
    RpcOpcodeDenied(u16),
    /// Firmware RPC payload exceeded [`MAX_FIRMWARE_RPC_PAYLOAD`].
    RpcPayloadTooLarge(usize),
    /// Mediated GSP/firmware RPC exceeded its watchdog timeout.
    RpcTimeout(GpuRpcSeq),
    /// Mediated GSP/firmware RPC received a corrupted or mismatched reply.
    MalformedFirmwareReply(GpuRpcSeq),
    /// Underlying simulated GPU hardware raised a fault requiring recovery.
    DeviceFaulted(GpuFaultReason),
    /// Driver upgrade attempted to regress below the active `rollback_revision`.
    RevisionRollbackRejected {
        /// Currently installed revision.
        current: u32,
        /// Attempted lower revision.
        attempted: u32,
    },
    /// Requested driver slot does not exist or has no rollback revision available.
    DriverSlotUnavailable(&'static str),
    /// Binary manifest encoding or decoding failed integrity validation.
    CodecError(String),
}

impl GpuSdkError {
    /// Stable machine-readable error code for JSON telemetry and HTTP responses.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidManifest(_, _) => "invalid_manifest",
            Self::ForbiddenBarWindow { .. } => "forbidden_bar_window",
            Self::OverlappingBarWindow { .. } => "overlapping_bar_window",
            Self::InvalidCapabilityToken => "invalid_capability_token",
            Self::GrantRevoked => "grant_revoked",
            Self::InvalidLifecycleState { .. } => "invalid_lifecycle_state",
            Self::BarAccessDenied { .. } => "bar_access_denied",
            Self::VramQuotaExceeded { .. } => "vram_quota_exceeded",
            Self::DmaQuotaExceeded { .. } => "dma_quota_exceeded",
            Self::InvalidAllocation(_) => "invalid_allocation",
            Self::UnmappedGpuVa { .. } => "unmapped_gpu_va",
            Self::DmaOutOfBounds { .. } => "dma_out_of_bounds",
            Self::InvalidDoorbell(_) => "invalid_doorbell",
            Self::CommandRingFull => "command_ring_full",
            Self::InvalidPushbuffer(_) => "invalid_pushbuffer",
            Self::RpcOpcodeDenied(_) => "rpc_opcode_denied",
            Self::RpcPayloadTooLarge(_) => "rpc_payload_too_large",
            Self::RpcTimeout(_) => "rpc_timeout",
            Self::MalformedFirmwareReply(_) => "malformed_firmware_reply",
            Self::DeviceFaulted(_) => "device_faulted",
            Self::RevisionRollbackRejected { .. } => "revision_rollback_rejected",
            Self::DriverSlotUnavailable(_) => "driver_slot_unavailable",
            Self::CodecError(_) => "codec_error",
        }
    }
}

impl fmt::Display for GpuSdkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidManifest(field, msg) => write!(f, "invalid manifest '{field}': {msg}"),
            Self::ForbiddenBarWindow { bar, offset, len } => write!(
                f,
                "forbidden BAR{} window [0x{offset:x}..0x{:x})",
                bar.as_u8(),
                offset.saturating_add(*len)
            ),
            Self::OverlappingBarWindow { bar } => {
                write!(f, "overlapping allowlist windows on BAR{}", bar.as_u8())
            }
            Self::InvalidCapabilityToken => write!(f, "invalid or stale GPU capability token"),
            Self::GrantRevoked => write!(f, "GPU capability grant has been revoked"),
            Self::InvalidLifecycleState { expected, actual } => write!(
                f,
                "invalid GPU driver lifecycle state: expected {expected}, got {}",
                actual.as_str()
            ),
            Self::BarAccessDenied {
                bar,
                offset,
                width,
                write,
                reason,
            } => write!(
                f,
                "BAR{} {} denied at 0x{offset:x} ({width}B): {reason}",
                bar.as_u8(),
                if *write { "write" } else { "read" }
            ),
            Self::VramQuotaExceeded {
                requested,
                available,
            } => write!(
                f,
                "VRAM quota exceeded: requested {requested}B > available {available}B"
            ),
            Self::DmaQuotaExceeded {
                requested,
                available,
            } => write!(
                f,
                "IOMMU DMA quota exceeded: requested {requested}B > available {available}B"
            ),
            Self::InvalidAllocation(msg) => write!(f, "invalid GPU allocation: {msg}"),
            Self::UnmappedGpuVa { va, len } => {
                write!(f, "unmapped GPU VA range [0x{va:x}..+0x{len:x})")
            }
            Self::DmaOutOfBounds { alloc, offset, len } => write!(
                f,
                "DMA out of bounds on alloc {} at offset {offset} len {len}",
                alloc.0
            ),
            Self::InvalidDoorbell(db) => write!(f, "invalid GPU doorbell handle {}", db.0),
            Self::CommandRingFull => write!(f, "GPU command submission ring is full"),
            Self::InvalidPushbuffer(msg) => write!(f, "invalid GPU pushbuffer: {msg}"),
            Self::RpcOpcodeDenied(op) => write!(f, "firmware RPC opcode 0x{op:04x} denied"),
            Self::RpcPayloadTooLarge(n) => {
                write!(
                    f,
                    "firmware RPC payload {n}B exceeds {MAX_FIRMWARE_RPC_PAYLOAD}B"
                )
            }
            Self::RpcTimeout(seq) => write!(f, "GSP firmware RPC seq {} timed out", seq.0),
            Self::MalformedFirmwareReply(seq) => {
                write!(f, "malformed GSP firmware RPC reply for seq {}", seq.0)
            }
            Self::DeviceFaulted(reason) => write!(f, "GPU device faulted: {}", reason.as_str()),
            Self::RevisionRollbackRejected { current, attempted } => write!(
                f,
                "manifest rollback revision {attempted} < active revision {current}"
            ),
            Self::DriverSlotUnavailable(msg) => write!(f, "GPU driver slot unavailable: {msg}"),
            Self::CodecError(msg) => write!(f, "GPU manifest codec error: {msg}"),
        }
    }
}

/// Declarative capability manifest for an isolated Ring-3 GPU driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDriverManifest {
    /// Human-readable printable ASCII driver name.
    pub name: String,
    /// Target PCI vendor ID (for example `0x10DE` for NVIDIA).
    pub pci_vendor_id: u16,
    /// Target PCI device ID.
    pub pci_device_id: u16,
    /// Supported SM architecture generation.
    pub sm_arch: GpuSmArch,
    /// Required SDK ABI version (must equal [`GPU_DRIVER_ABI_VERSION`]).
    pub abi_version: u64,
    /// SHA-256 digest of the Ring-3 driver source or compiled ELF binary.
    pub source_sha256: [u8; 32],
    /// Explicit non-overlapping BAR0/BAR1 register allowlist windows.
    pub bar_windows: Vec<BarWindow>,
    /// Maximum VRAM byte quota permitted for this driver (4 KiB multiple).
    pub vram_budget_bytes: u64,
    /// Maximum IOMMU DMA byte quota permitted for this driver (4 KiB multiple).
    pub dma_budget_bytes: u64,
    /// Command ring entry capacity (power of two, `<= MAX_COMMAND_RING_ENTRIES`).
    pub max_ring_entries: u16,
    /// Maximum inflight command submissions (`<= MAX_INFLIGHT_SUBMISSIONS`).
    pub max_inflight_submissions: u16,
    /// Mediated GSP/firmware mailbox capabilities requested.
    pub firmware_caps: FirmwareCapFlags,
    /// Explicit allowlist of safe firmware RPC opcodes.
    pub allowed_rpc_opcodes: Vec<u16>,
    /// Monotonic rollback protection revision number.
    pub rollback_revision: u32,
}

impl GpuDriverManifest {
    /// Constructs a canonical safe default manifest targeting a Turing-class GPU with bounded
    /// read-only ID/timer windows, usermode doorbell writes, and safe GSP RPC opcodes.
    pub fn default_turing(name: &str, source_sha256: [u8; 32], rollback_revision: u32) -> Self {
        Self {
            name: String::from(name),
            pci_vendor_id: 0x10DE,
            pci_device_id: 0x1E84,
            sm_arch: GpuSmArch::Turing,
            abi_version: GPU_DRIVER_ABI_VERSION,
            source_sha256,
            bar_windows: vec![
                BarWindow {
                    bar: GpuBarIndex::Bar0,
                    offset: BAR0_PMC_BOOT_0,
                    len: 0x100,
                    readable: true,
                    writable: false,
                },
                BarWindow {
                    bar: GpuBarIndex::Bar0,
                    offset: BAR0_PTIMER_LO,
                    len: 0x10,
                    readable: true,
                    writable: false,
                },
                BarWindow {
                    bar: GpuBarIndex::Bar0,
                    offset: BAR0_USERMODE_DOORBELL_BASE,
                    len: BAR0_USERMODE_DOORBELL_LEN,
                    readable: true,
                    writable: true,
                },
                BarWindow {
                    bar: GpuBarIndex::Bar1,
                    offset: 0,
                    len: 4 << 20,
                    readable: true,
                    writable: true,
                },
            ],
            vram_budget_bytes: 256 << 20,
            dma_budget_bytes: 16 << 20,
            max_ring_entries: 64,
            max_inflight_submissions: 16,
            firmware_caps: FirmwareCapFlags::all_safe(),
            allowed_rpc_opcodes: vec![
                RPC_OP_QUERY_CAPS,
                RPC_OP_INIT_CONTEXT,
                RPC_OP_ALLOC_CHANNEL,
                RPC_OP_BIND_MEMORY,
                RPC_OP_SUBMIT_NOTIFY,
                RPC_OP_CLOCK_HINT,
            ],
            rollback_revision,
        }
    }

    /// Validates all manifest fields, quotas, non-overlapping BAR allowlists, and RPC opcodes.
    pub fn validate(&self) -> Result<(), GpuSdkError> {
        if self.name.trim().is_empty()
            || self.name.len() > MAX_DRIVER_NAME_LEN
            || !self.name.bytes().all(|b| (0x20..=0x7E).contains(&b))
        {
            return Err(GpuSdkError::InvalidManifest(
                "name",
                String::from("must be 1..=64 printable ASCII bytes"),
            ));
        }
        if self.pci_vendor_id == 0 || self.pci_vendor_id == 0xFFFF {
            return Err(GpuSdkError::InvalidManifest(
                "pci_vendor_id",
                String::from("invalid PCI vendor ID"),
            ));
        }
        if self.pci_device_id == 0 || self.pci_device_id == 0xFFFF {
            return Err(GpuSdkError::InvalidManifest(
                "pci_device_id",
                String::from("invalid PCI device ID"),
            ));
        }
        if self.abi_version != GPU_DRIVER_ABI_VERSION {
            let mut msg = String::with_capacity(52);
            msg.push_str("expected ");
            push_hex_prefixed_u64_18(&mut msg, GPU_DRIVER_ABI_VERSION);
            msg.push_str(", got ");
            push_hex_prefixed_u64_18(&mut msg, self.abi_version);
            return Err(GpuSdkError::InvalidManifest("abi_version", msg));
        }
        if self.source_sha256 == ZERO_HASH {
            return Err(GpuSdkError::InvalidManifest(
                "source_sha256",
                String::from("SHA-256 digest must be non-zero"),
            ));
        }
        if self.bar_windows.is_empty() || self.bar_windows.len() > MAX_BAR_WINDOWS {
            return Err(GpuSdkError::InvalidManifest(
                "bar_windows",
                manifest_limit_err("must contain 1..=", MAX_BAR_WINDOWS, " BAR windows"),
            ));
        }
        for w in &self.bar_windows {
            w.validate()?;
        }
        for bar in [GpuBarIndex::Bar0, GpuBarIndex::Bar1] {
            let mut ranges = [(0u64, 0u64); MAX_BAR_WINDOWS];
            let mut count = 0usize;
            for w in &self.bar_windows {
                if w.bar == bar {
                    ranges[count] = (w.offset, w.offset + w.len);
                    count += 1;
                }
            }
            let slice = &mut ranges[..count];
            slice.sort_unstable_by_key(|r| r.0);
            for pair in slice.windows(2) {
                if pair[0].1 > pair[1].0 {
                    return Err(GpuSdkError::OverlappingBarWindow { bar });
                }
            }
        }
        if self.vram_budget_bytes == 0
            || self.vram_budget_bytes > MAX_VRAM_BUDGET_BYTES
            || !self.vram_budget_bytes.is_multiple_of(GPU_PAGE_SIZE)
        {
            return Err(GpuSdkError::InvalidManifest(
                "vram_budget_bytes",
                String::from("must be non-zero, 4 KiB aligned, and <= MAX_VRAM_BUDGET_BYTES"),
            ));
        }
        if self.dma_budget_bytes == 0
            || self.dma_budget_bytes > MAX_DMA_BUDGET_BYTES
            || !self.dma_budget_bytes.is_multiple_of(GPU_PAGE_SIZE)
        {
            return Err(GpuSdkError::InvalidManifest(
                "dma_budget_bytes",
                String::from("must be non-zero, 4 KiB aligned, and <= MAX_DMA_BUDGET_BYTES"),
            ));
        }
        let ring = usize::from(self.max_ring_entries);
        if ring == 0 || ring > MAX_COMMAND_RING_ENTRIES || !ring.is_power_of_two() {
            return Err(GpuSdkError::InvalidManifest(
                "max_ring_entries",
                manifest_limit_err("must be power of two in 1..=", MAX_COMMAND_RING_ENTRIES, ""),
            ));
        }
        let inflight = usize::from(self.max_inflight_submissions);
        if inflight == 0 || inflight > MAX_INFLIGHT_SUBMISSIONS || inflight > ring {
            return Err(GpuSdkError::InvalidManifest(
                "max_inflight_submissions",
                manifest_limit_err(
                    "must be in 1..=",
                    MAX_INFLIGHT_SUBMISSIONS,
                    " and <= max_ring_entries",
                ),
            ));
        }
        if self.allowed_rpc_opcodes.len() > MAX_FIRMWARE_ALLOWED_OPCODES {
            return Err(GpuSdkError::InvalidManifest(
                "allowed_rpc_opcodes",
                manifest_limit_err("exceeds limit ", MAX_FIRMWARE_ALLOWED_OPCODES, ""),
            ));
        }
        let mut seen_ops = [0u16; MAX_FIRMWARE_ALLOWED_OPCODES];
        for (seen_len, &op) in self.allowed_rpc_opcodes.iter().enumerate() {
            if op == 0 || op >= RPC_OP_PRIVILEGED_BASE {
                return Err(GpuSdkError::RpcOpcodeDenied(op));
            }
            if seen_ops[..seen_len].contains(&op) {
                let mut msg = String::with_capacity(24);
                msg.push_str("duplicate opcode 0x");
                push_hex_u16(&mut msg, op);
                return Err(GpuSdkError::InvalidManifest("allowed_rpc_opcodes", msg));
            }
            seen_ops[seen_len] = op;
            let Some(req_cap) = FirmwareCapFlags::required_for_opcode(op) else {
                return Err(GpuSdkError::RpcOpcodeDenied(op));
            };
            if !self.firmware_caps.contains(req_cap) {
                let mut msg = String::with_capacity(52);
                msg.push_str("opcode 0x");
                push_hex_u16(&mut msg, op);
                msg.push_str(" requires missing firmware capability");
                return Err(GpuSdkError::InvalidManifest("allowed_rpc_opcodes", msg));
            }
        }
        Ok(())
    }

    /// Encodes the validated manifest into a CRC32-authenticated `CRGPDRV1` binary blob.
    pub fn encode(&self) -> Result<Vec<u8>, GpuSdkError> {
        self.validate()?;
        let mut out = Vec::with_capacity(256 + self.bar_windows.len() * 20);
        out.extend_from_slice(GPU_MANIFEST_MAGIC);
        out.extend_from_slice(&GPU_MANIFEST_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.name.len() as u16).to_le_bytes());
        out.extend_from_slice(self.name.as_bytes());
        out.extend_from_slice(&self.pci_vendor_id.to_le_bytes());
        out.extend_from_slice(&self.pci_device_id.to_le_bytes());
        out.extend_from_slice(&self.sm_arch.as_u16().to_le_bytes());
        out.extend_from_slice(&self.abi_version.to_le_bytes());
        out.extend_from_slice(&self.source_sha256);
        out.extend_from_slice(&self.vram_budget_bytes.to_le_bytes());
        out.extend_from_slice(&self.dma_budget_bytes.to_le_bytes());
        out.extend_from_slice(&self.max_ring_entries.to_le_bytes());
        out.extend_from_slice(&self.max_inflight_submissions.to_le_bytes());
        out.extend_from_slice(&self.firmware_caps.bits().to_le_bytes());
        out.extend_from_slice(&self.rollback_revision.to_le_bytes());
        out.extend_from_slice(&(self.bar_windows.len() as u16).to_le_bytes());
        for w in &self.bar_windows {
            out.push(w.bar.as_u8());
            out.push(u8::from(w.readable));
            out.push(u8::from(w.writable));
            out.push(0);
            out.extend_from_slice(&w.offset.to_le_bytes());
            out.extend_from_slice(&w.len.to_le_bytes());
        }
        out.extend_from_slice(&(self.allowed_rpc_opcodes.len() as u16).to_le_bytes());
        for &op in &self.allowed_rpc_opcodes {
            out.extend_from_slice(&op.to_le_bytes());
        }
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        if out.len() > MAX_MANIFEST_BYTES {
            return Err(GpuSdkError::CodecError(String::from(
                "encoded manifest exceeds MAX_MANIFEST_BYTES",
            )));
        }
        Ok(out)
    }

    /// Decodes and strictly validates a CRC32-authenticated `CRGPDRV1` manifest blob.
    pub fn decode(raw: &[u8]) -> Result<Self, GpuSdkError> {
        if raw.len() < 80 || raw.len() > MAX_MANIFEST_BYTES {
            return Err(GpuSdkError::CodecError(String::from(
                "manifest length out of bounds",
            )));
        }
        let body = &raw[..raw.len() - 4];
        let want_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != want_crc {
            return Err(GpuSdkError::CodecError(String::from(
                "manifest CRC32 mismatch",
            )));
        }
        let mut cur = CodecCursor::new(body);
        if cur.take(8)? != GPU_MANIFEST_MAGIC {
            return Err(GpuSdkError::CodecError(String::from(
                "manifest magic mismatch",
            )));
        }
        let version = cur.u32()?;
        if version != GPU_MANIFEST_FORMAT_VERSION {
            return Err(GpuSdkError::CodecError(manifest_limit_err(
                "unsupported manifest format version ",
                version as usize,
                "",
            )));
        }
        let name_len = usize::from(cur.u16()?);
        if name_len > MAX_DRIVER_NAME_LEN {
            return Err(GpuSdkError::CodecError(String::from(
                "manifest name length out of bounds",
            )));
        }
        let name_bytes = cur.take(name_len)?;
        let name = String::from(core::str::from_utf8(name_bytes).map_err(|_| {
            GpuSdkError::CodecError(String::from("manifest name is not valid UTF-8"))
        })?);
        let pci_vendor_id = cur.u16()?;
        let pci_device_id = cur.u16()?;
        let sm_arch = GpuSmArch::from_u16(cur.u16()?)
            .ok_or_else(|| GpuSdkError::CodecError(String::from("unknown SM architecture")))?;
        let abi_version = cur.u64()?;
        let source_sha256 = cur.hash32()?;
        let vram_budget_bytes = cur.u64()?;
        let dma_budget_bytes = cur.u64()?;
        let max_ring_entries = cur.u16()?;
        let max_inflight_submissions = cur.u16()?;
        let firmware_caps = FirmwareCapFlags::from_bits(cur.u32()?).ok_or_else(|| {
            GpuSdkError::CodecError(String::from("reserved firmware capability bits set"))
        })?;
        let rollback_revision = cur.u32()?;
        let window_count = usize::from(cur.u16()?);
        if window_count > MAX_BAR_WINDOWS {
            return Err(GpuSdkError::CodecError(String::from(
                "bar window count exceeds MAX_BAR_WINDOWS",
            )));
        }
        let mut bar_windows = Vec::with_capacity(window_count);
        for _ in 0..window_count {
            let bar = GpuBarIndex::from_u8(cur.u8()?)
                .ok_or_else(|| GpuSdkError::CodecError(String::from("invalid BAR index")))?;
            let readable = cur.bool()?;
            let writable = cur.bool()?;
            if cur.u8()? != 0 {
                return Err(GpuSdkError::CodecError(String::from(
                    "non-zero BAR window reserved byte",
                )));
            }
            let offset = cur.u64()?;
            let len = cur.u64()?;
            bar_windows.push(BarWindow {
                bar,
                offset,
                len,
                readable,
                writable,
            });
        }
        let op_count = usize::from(cur.u16()?);
        if op_count > MAX_FIRMWARE_ALLOWED_OPCODES {
            return Err(GpuSdkError::CodecError(String::from(
                "RPC opcode count exceeds limit",
            )));
        }
        let mut allowed_rpc_opcodes = Vec::with_capacity(op_count);
        for _ in 0..op_count {
            allowed_rpc_opcodes.push(cur.u16()?);
        }
        if cur.remaining() != 0 {
            return Err(GpuSdkError::CodecError(String::from(
                "trailing bytes after manifest payload",
            )));
        }
        let manifest = Self {
            name,
            pci_vendor_id,
            pci_device_id,
            sm_arch,
            abi_version,
            source_sha256,
            bar_windows,
            vram_budget_bytes,
            dma_budget_bytes,
            max_ring_entries,
            max_inflight_submissions,
            firmware_caps,
            allowed_rpc_opcodes,
            rollback_revision,
        };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Computes a deterministic SHA-256 digest over the canonical encoded manifest.
    pub fn manifest_digest(&self) -> Result<[u8; 32], GpuSdkError> {
        let encoded = self.encode()?;
        Ok(Sha256::digest(&encoded).into())
    }
}

/// Kernel-enforced BAR0/BAR1 register allowlist policy compiled from a validated manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuBarPolicy {
    bar0_size: u64,
    bar1_size: u64,
    bar0_windows: Vec<BarWindow>,
    bar1_windows: Vec<BarWindow>,
}

impl GpuBarPolicy {
    /// Builds a validated BAR policy bounded by both the manifest windows and physical BAR sizes.
    pub fn from_manifest(
        manifest: &GpuDriverManifest,
        bar0_size: u64,
        bar1_size: u64,
    ) -> Result<Self, GpuSdkError> {
        manifest.validate()?;
        let bar0_limit = bar0_size.min(MAX_BAR0_SIZE);
        let bar1_limit = bar1_size.min(MAX_BAR1_SIZE);
        let bar0_cap = manifest
            .bar_windows
            .iter()
            .filter(|w| w.bar == GpuBarIndex::Bar0)
            .count();
        let mut bar0_windows = Vec::with_capacity(bar0_cap);
        let mut bar1_windows = Vec::with_capacity(manifest.bar_windows.len() - bar0_cap);
        for &w in &manifest.bar_windows {
            let end = w.offset + w.len;
            match w.bar {
                GpuBarIndex::Bar0 => {
                    if end > bar0_limit {
                        return Err(GpuSdkError::InvalidManifest(
                            "bar_windows",
                            bar_window_limit_err("BAR0", end, bar0_limit),
                        ));
                    }
                    bar0_windows.push(w);
                }
                GpuBarIndex::Bar1 => {
                    if end > bar1_limit {
                        return Err(GpuSdkError::InvalidManifest(
                            "bar_windows",
                            bar_window_limit_err("BAR1", end, bar1_limit),
                        ));
                    }
                    bar1_windows.push(w);
                }
            }
        }
        bar0_windows.sort_unstable_by_key(|w| w.offset);
        bar1_windows.sort_unstable_by_key(|w| w.offset);
        Ok(Self {
            bar0_size: bar0_limit,
            bar1_size: bar1_limit,
            bar0_windows,
            bar1_windows,
        })
    }

    /// Strictly checks a BAR register read or write against width, alignment, bounds, forbidden
    /// hardware zones, and manifest allowlist permissions.
    pub fn check_access(
        &self,
        bar: GpuBarIndex,
        offset: u64,
        width: u8,
        write: bool,
    ) -> Result<(), GpuSdkError> {
        if !matches!(width, 1 | 2 | 4 | 8) {
            return Err(GpuSdkError::BarAccessDenied {
                bar,
                offset,
                width,
                write,
                reason: "invalid access width",
            });
        }
        let width_u64 = u64::from(width);
        if !offset.is_multiple_of(width_u64) {
            return Err(GpuSdkError::BarAccessDenied {
                bar,
                offset,
                width,
                write,
                reason: "misaligned register offset",
            });
        }
        let Some(end) = offset.checked_add(width_u64) else {
            return Err(GpuSdkError::BarAccessDenied {
                bar,
                offset,
                width,
                write,
                reason: "offset overflow",
            });
        };
        let limit = match bar {
            GpuBarIndex::Bar0 => self.bar0_size,
            GpuBarIndex::Bar1 => self.bar1_size,
        };
        if end > limit {
            return Err(GpuSdkError::BarAccessDenied {
                bar,
                offset,
                width,
                write,
                reason: "out of BAR bounds",
            });
        }
        if bar == GpuBarIndex::Bar0 && overlaps_forbidden_bar0(offset, width_u64).is_some() {
            return Err(GpuSdkError::BarAccessDenied {
                bar,
                offset,
                width,
                write,
                reason: "forbidden hardware control register",
            });
        }
        let windows = match bar {
            GpuBarIndex::Bar0 => &self.bar0_windows,
            GpuBarIndex::Bar1 => &self.bar1_windows,
        };
        let idx = windows.partition_point(|w| w.offset <= offset);
        let Some(win) = idx.checked_sub(1).and_then(|i| windows.get(i)) else {
            return Err(GpuSdkError::BarAccessDenied {
                bar,
                offset,
                width,
                write,
                reason: "outside allowlisted register windows",
            });
        };
        if end > win.offset + win.len {
            return Err(GpuSdkError::BarAccessDenied {
                bar,
                offset,
                width,
                write,
                reason: "access crosses allowlist window boundary",
            });
        }
        if write && !win.writable {
            return Err(GpuSdkError::BarAccessDenied {
                bar,
                offset,
                width,
                write,
                reason: "window is read-only",
            });
        }
        if !write && !win.readable {
            return Err(GpuSdkError::BarAccessDenied {
                bar,
                offset,
                width,
                write,
                reason: "window is write-only",
            });
        }
        Ok(())
    }

    /// Returns the compiled BAR0 allowlist windows.
    pub fn bar0_windows(&self) -> &[BarWindow] {
        &self.bar0_windows
    }

    /// Returns the compiled BAR1 allowlist windows.
    pub fn bar1_windows(&self) -> &[BarWindow] {
        &self.bar1_windows
    }
}

/// Memory pool kind accounted by [`GpuDeviceGrant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuMemRegionKind {
    /// Device-local VRAM allocation mapped into the isolated driver's GPU VAS.
    Vram,
    /// Host system memory confined by an IOMMU DMA domain for this driver.
    IommuDma,
}

/// Kernel-tracked VRAM or IOMMU DMA allocation owned by an active [`GpuDeviceGrant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuAllocation {
    /// Unique allocation handle.
    pub id: GpuAllocId,
    /// Backing memory pool (`Vram` or `IommuDma`).
    pub kind: GpuMemRegionKind,
    /// Isolated GPU virtual address mapped for this allocation.
    pub gpu_va: u64,
    /// Mediated IOVA (for `IommuDma`) or VRAM pool offset (for `Vram`); never raw host physical RAM.
    pub device_offset: u64,
    /// Page-aligned size in bytes.
    pub size: u64,
    /// Read permission.
    pub readable: bool,
    /// Write permission.
    pub writable: bool,
}

/// Summary of resources reclaimed when a [`GpuDeviceGrant`] is atomically revoked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RevokeSummary {
    /// VRAM bytes reclaimed.
    pub reclaimed_vram_bytes: u64,
    /// IOMMU DMA bytes unmapped and reclaimed.
    pub unmapped_dma_bytes: u64,
    /// Number of allocations freed.
    pub freed_allocations: usize,
    /// Number of doorbells revoked.
    pub revoked_doorbells: usize,
}

/// Active kernel capability grant mediating all device access for one bound Ring-3 GPU driver.
#[derive(Clone, Debug)]
pub struct GpuDeviceGrant {
    token: GpuCapabilityToken,
    bar_policy: GpuBarPolicy,
    vram_budget: u64,
    dma_budget: u64,
    used_vram: u64,
    used_dma: u64,
    next_alloc_id: u64,
    next_doorbell_id: u64,
    next_gpu_va: u64,
    next_vram_offset: u64,
    next_iova: u64,
    allocations: FlatHandleMap<u64, GpuAllocation>,
    va_ranges: Vec<(u64, u64, GpuAllocId, bool)>,
    doorbell_mask: u64,
    extra_doorbells: Vec<GpuDoorbellId>,
    revoked: bool,
}

impl GpuDeviceGrant {
    /// Creates a live capability grant bound to `token`, `bar_policy`, and memory quotas.
    pub fn new(
        token: GpuCapabilityToken,
        bar_policy: GpuBarPolicy,
        vram_budget: u64,
        dma_budget: u64,
    ) -> Self {
        Self {
            token,
            bar_policy,
            vram_budget,
            dma_budget,
            used_vram: 0,
            used_dma: 0,
            next_alloc_id: 1,
            next_doorbell_id: 1,
            next_gpu_va: GPU_DRIVER_VA_BASE,
            next_vram_offset: GPU_PAGE_SIZE,
            next_iova: GPU_DRIVER_IOVA_BASE,
            allocations: FlatHandleMap::new(),
            va_ranges: Vec::new(),
            doorbell_mask: 0,
            extra_doorbells: Vec::new(),
            revoked: false,
        }
    }

    /// Returns the unforgeable capability token bound to this grant.
    pub const fn token(&self) -> GpuCapabilityToken {
        self.token
    }

    /// Returns `true` when this grant has been revoked.
    pub const fn is_revoked(&self) -> bool {
        self.revoked
    }

    /// Returns the compiled BAR register allowlist policy.
    pub fn bar_policy(&self) -> &GpuBarPolicy {
        &self.bar_policy
    }

    /// Currently allocated VRAM bytes.
    pub const fn used_vram_bytes(&self) -> u64 {
        self.used_vram
    }

    /// Currently allocated IOMMU DMA bytes.
    pub const fn used_dma_bytes(&self) -> u64 {
        self.used_dma
    }

    /// Number of active VRAM + DMA allocations.
    pub fn active_allocation_count(&self) -> usize {
        self.allocations.len()
    }

    /// Number of active doorbell handles.
    pub fn active_doorbell_count(&self) -> usize {
        self.doorbell_mask.count_ones() as usize + self.extra_doorbells.len()
    }

    /// Looks up an active allocation by handle.
    pub fn allocation(&self, id: GpuAllocId) -> Option<GpuAllocation> {
        self.allocations.get(&id.0).copied()
    }

    /// Verifies that `token` matches this grant and that the grant has not been revoked.
    pub fn verify_token(&self, token: GpuCapabilityToken) -> Result<(), GpuSdkError> {
        if self.revoked {
            return Err(GpuSdkError::GrantRevoked);
        }
        if token != self.token {
            return Err(GpuSdkError::InvalidCapabilityToken);
        }
        Ok(())
    }

    /// Allocates a page-aligned VRAM or IOMMU DMA buffer within the driver's quota.
    pub fn allocate(
        &mut self,
        kind: GpuMemRegionKind,
        size: u64,
        writable: bool,
    ) -> Result<GpuAllocation, GpuSdkError> {
        if self.revoked {
            return Err(GpuSdkError::GrantRevoked);
        }
        if size == 0 || !size.is_multiple_of(GPU_PAGE_SIZE) {
            return Err(GpuSdkError::InvalidAllocation(
                "allocation size must be a non-zero multiple of 4096 bytes",
            ));
        }
        match kind {
            GpuMemRegionKind::Vram => {
                let available = self.vram_budget.saturating_sub(self.used_vram);
                if size > available {
                    return Err(GpuSdkError::VramQuotaExceeded {
                        requested: size,
                        available,
                    });
                }
            }
            GpuMemRegionKind::IommuDma => {
                let available = self.dma_budget.saturating_sub(self.used_dma);
                if size > available {
                    return Err(GpuSdkError::DmaQuotaExceeded {
                        requested: size,
                        available,
                    });
                }
            }
        }
        let gpu_va = self.next_gpu_va;
        let next_va = gpu_va
            .checked_add(size)
            .and_then(|v| v.checked_add(GPU_VA_GUARD_GAP))
            .ok_or(GpuSdkError::InvalidAllocation("GPU VA space exhausted"))?;
        let device_offset = match kind {
            GpuMemRegionKind::Vram => {
                let off = self.next_vram_offset;
                self.next_vram_offset = off
                    .checked_add(size)
                    .and_then(|v| v.checked_add(GPU_PAGE_SIZE))
                    .ok_or(GpuSdkError::InvalidAllocation(
                        "VRAM offset space exhausted",
                    ))?;
                self.used_vram += size;
                off
            }
            GpuMemRegionKind::IommuDma => {
                let iova = self.next_iova;
                self.next_iova = iova
                    .checked_add(size)
                    .and_then(|v| v.checked_add(GPU_PAGE_SIZE))
                    .ok_or(GpuSdkError::InvalidAllocation("IOVA space exhausted"))?;
                self.used_dma += size;
                iova
            }
        };
        self.next_gpu_va = next_va;
        let id = GpuAllocId(self.next_alloc_id);
        self.next_alloc_id = self.next_alloc_id.saturating_add(1);
        let alloc = GpuAllocation {
            id,
            kind,
            gpu_va,
            device_offset,
            size,
            readable: true,
            writable,
        };
        self.allocations.insert(id.0, alloc);
        self.va_ranges
            .push((gpu_va, gpu_va + size, id, alloc.readable));
        Ok(alloc)
    }

    /// Frees a previously allocated VRAM or IOMMU DMA buffer owned by this grant.
    pub fn free(&mut self, id: GpuAllocId) -> Result<GpuAllocation, GpuSdkError> {
        if self.revoked {
            return Err(GpuSdkError::GrantRevoked);
        }
        let alloc = self
            .allocations
            .remove(&id.0)
            .ok_or(GpuSdkError::InvalidAllocation("unknown allocation handle"))?;
        if let Ok(pos) = self
            .va_ranges
            .binary_search_by_key(&alloc.gpu_va, |&(va, _, _, _)| va)
        {
            self.va_ranges.remove(pos);
        }
        match alloc.kind {
            GpuMemRegionKind::Vram => self.used_vram = self.used_vram.saturating_sub(alloc.size),
            GpuMemRegionKind::IommuDma => self.used_dma = self.used_dma.saturating_sub(alloc.size),
        }
        Ok(alloc)
    }

    /// Issues a mediated usermode doorbell handle owned by this grant.
    pub fn alloc_doorbell(&mut self) -> Result<GpuDoorbellId, GpuSdkError> {
        if self.revoked {
            return Err(GpuSdkError::GrantRevoked);
        }
        let id = GpuDoorbellId(self.next_doorbell_id);
        self.next_doorbell_id = self.next_doorbell_id.saturating_add(1);
        if (1..=64).contains(&id.0) {
            self.doorbell_mask |= 1u64 << (id.0 - 1);
        } else {
            self.extra_doorbells.push(id);
        }
        Ok(id)
    }

    /// Releases a mediated doorbell handle owned by this grant.
    pub fn free_doorbell(&mut self, id: GpuDoorbellId) -> Result<(), GpuSdkError> {
        if self.revoked {
            return Err(GpuSdkError::GrantRevoked);
        }
        if (1..=64).contains(&id.0) {
            let bit = 1u64 << (id.0 - 1);
            if (self.doorbell_mask & bit) == 0 {
                return Err(GpuSdkError::InvalidDoorbell(id));
            }
            self.doorbell_mask &= !bit;
            return Ok(());
        }
        let Ok(pos) = self.extra_doorbells.binary_search(&id) else {
            return Err(GpuSdkError::InvalidDoorbell(id));
        };
        self.extra_doorbells.remove(pos);
        Ok(())
    }

    /// Checks whether `id` is an active doorbell owned by this grant.
    #[inline]
    pub fn has_doorbell(&self, id: GpuDoorbellId) -> bool {
        if self.revoked || id.0 == 0 {
            return false;
        }
        if id.0 <= 64 {
            (self.doorbell_mask & (1u64 << (id.0 - 1))) != 0
        } else {
            self.extra_doorbells.binary_search(&id).is_ok()
        }
    }

    /// Validates that `[gpu_va .. gpu_va + len)` lies completely within an active readable
    /// allocation owned by this grant.
    #[inline]
    pub fn validate_gpu_va_readable(
        &self,
        gpu_va: u64,
        len: u64,
    ) -> Result<GpuAllocId, GpuSdkError> {
        if self.revoked {
            return Err(GpuSdkError::GrantRevoked);
        }
        let end = gpu_va
            .checked_add(len)
            .ok_or(GpuSdkError::UnmappedGpuVa { va: gpu_va, len })?;
        let idx = self
            .va_ranges
            .partition_point(|&(va, _, _, _)| va <= gpu_va);
        if let Some(&(alloc_va, alloc_end, id, readable)) =
            idx.checked_sub(1).and_then(|i| self.va_ranges.get(i))
            && gpu_va >= alloc_va
            && end <= alloc_end
            && readable
        {
            return Ok(id);
        }
        Err(GpuSdkError::UnmappedGpuVa { va: gpu_va, len })
    }

    /// Atomically revokes this grant and reclaims every VRAM, IOMMU DMA, and doorbell handle.
    pub fn revoke_all(&mut self) -> RevokeSummary {
        let summary = RevokeSummary {
            reclaimed_vram_bytes: self.used_vram,
            unmapped_dma_bytes: self.used_dma,
            freed_allocations: self.allocations.len(),
            revoked_doorbells: self.active_doorbell_count(),
        };
        self.allocations.clear();
        self.va_ranges.clear();
        self.doorbell_mask = 0;
        self.extra_doorbells.clear();
        self.used_vram = 0;
        self.used_dma = 0;
        self.revoked = true;
        summary
    }
}

/// Mediated pushbuffer / GPFIFO command submission descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCommandEntry {
    /// Isolated GPU VA of the pushbuffer inside an active allocation owned by the driver.
    pub pushbuffer_gpu_va: u64,
    /// Byte length of the pushbuffer (`4..=MAX_PUSHBUFFER_BYTES`, 4-byte aligned).
    pub pushbuffer_len: u32,
    /// Logical engine channel index.
    pub channel_id: u16,
    /// Kernel-issued doorbell handle ringing this channel.
    pub doorbell: GpuDoorbellId,
    /// Optional submission flags (reserved upper bits denied).
    pub flags: u32,
}

/// Active inflight command submission tracked by [`GpuCommandRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InflightSubmission {
    /// Monotonic fence assigned when accepted.
    pub fence: GpuFenceId,
    /// Validated submission descriptor.
    pub entry: GpuCommandEntry,
    /// Backing allocation validated at submit time.
    pub backing_alloc: GpuAllocId,
    /// Whether simulated hardware left this submission hung.
    pub hung: bool,
}

/// Bounded mediated pushbuffer / GPFIFO ring with monotonic fence tracking.
#[derive(Clone, Debug)]
pub struct GpuCommandRing {
    ring_capacity: usize,
    max_inflight: usize,
    next_fence: u64,
    completed_fence: u64,
    inflight: VecDeque<InflightSubmission>,
}

impl GpuCommandRing {
    /// Creates a command ring with bounded depth and inflight submission cap.
    pub fn new(ring_capacity: usize, max_inflight: usize) -> Self {
        let cap = max_inflight.min(ring_capacity);
        Self {
            ring_capacity,
            max_inflight: cap,
            next_fence: 1,
            completed_fence: 0,
            inflight: VecDeque::with_capacity(cap),
        }
    }

    /// Reconfigures capacity for a newly bound manifest while preserving monotonic fence IDs.
    pub fn reconfigure(&mut self, ring_capacity: usize, max_inflight: usize) {
        self.ring_capacity = ring_capacity;
        self.max_inflight = max_inflight.min(ring_capacity);
        self.inflight.clear();
        if self.inflight.capacity() < self.max_inflight {
            self.inflight
                .reserve(self.max_inflight - self.inflight.capacity());
        }
    }

    /// Number of currently inflight uncompleted fences.
    pub fn inflight_count(&self) -> usize {
        self.inflight.len()
    }

    /// Highest completed fence identifier (`0` before first completion).
    pub const fn completed_fence(&self) -> u64 {
        self.completed_fence
    }

    /// Validates and enqueues one pushbuffer submission against the caller's live grant.
    pub fn submit(
        &mut self,
        grant: &GpuDeviceGrant,
        entry: GpuCommandEntry,
        hung: bool,
    ) -> Result<GpuFenceId, GpuSdkError> {
        if self.inflight.len() >= self.max_inflight || self.inflight.len() >= self.ring_capacity {
            return Err(GpuSdkError::CommandRingFull);
        }
        if entry.flags & !0x0000_000F != 0 {
            return Err(GpuSdkError::InvalidPushbuffer(
                "reserved command flags bits set",
            ));
        }
        if entry.pushbuffer_len == 0
            || entry.pushbuffer_len > MAX_PUSHBUFFER_BYTES
            || !entry.pushbuffer_len.is_multiple_of(4)
        {
            return Err(GpuSdkError::InvalidPushbuffer(
                "pushbuffer_len must be 4..=65536 and 4-byte aligned",
            ));
        }
        if !grant.has_doorbell(entry.doorbell) {
            return Err(GpuSdkError::InvalidDoorbell(entry.doorbell));
        }
        let backing_alloc = grant
            .validate_gpu_va_readable(entry.pushbuffer_gpu_va, u64::from(entry.pushbuffer_len))?;
        let fence = GpuFenceId(self.next_fence);
        self.next_fence = self.next_fence.saturating_add(1);
        self.inflight.push_back(InflightSubmission {
            fence,
            entry,
            backing_alloc,
            hung,
        });
        Ok(fence)
    }

    /// Completes the oldest non-hung inflight submission, or detects a hung fence.
    pub fn complete_next(&mut self) -> Result<Option<GpuFenceId>, GpuFaultReason> {
        let Some(front) = self.inflight.front().copied() else {
            return Ok(None);
        };
        if front.hung {
            return Err(GpuFaultReason::PushbufferHang { fence: front.fence });
        }
        self.inflight.pop_front();
        self.completed_fence = front.fence.0;
        Ok(Some(front.fence))
    }

    /// Cancels and drains all inflight submissions on fault, reset, or detach.
    pub fn cancel_all(&mut self) -> usize {
        let n = self.inflight.len();
        self.inflight.clear();
        n
    }
}

/// Mediated GSP/firmware RPC request validated by [`GpuFirmwareMailbox`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuFirmwareRpcRequest {
    /// Monotonic request correlation sequence number.
    pub seq: GpuRpcSeq,
    /// Allowlisted safe firmware RPC opcode.
    pub opcode: u16,
    /// Bounded request payload bytes.
    pub payload: Vec<u8>,
    /// Submission timestamp in milliseconds for watchdog timeout detection.
    pub submitted_ms: u64,
}

/// Mediated GSP/firmware RPC response validated by [`GpuFirmwareMailbox`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuFirmwareRpcResponse {
    /// Correlation sequence number matching the originating request.
    pub seq: GpuRpcSeq,
    /// Firmware status code (`0` = OK).
    pub status: u32,
    /// Bounded response payload bytes.
    pub payload: Vec<u8>,
}

/// Kernel-mediated GSP/firmware RPC mailbox enforcing opcode allowlists, payload caps,
/// correlation matching, and timeout watchdogs.
#[derive(Clone, Debug)]
pub struct GpuFirmwareMailbox {
    caps: FirmwareCapFlags,
    allowed_low_mask: u64,
    allowed_extra: Vec<u16>,
    timeout_ms: u64,
    next_seq: u64,
    pending: VecDeque<(GpuRpcSeq, u64)>,
}

impl GpuFirmwareMailbox {
    fn compile_opcodes_into(ops: &[u16], extra: &mut Vec<u16>) -> u64 {
        let mut mask = 0u64;
        extra.clear();
        for &op in ops {
            if op < 64 {
                mask |= 1u64 << op;
            } else {
                extra.push(op);
            }
        }
        extra.sort_unstable();
        extra.dedup();
        mask
    }

    #[inline]
    fn is_opcode_allowed(&self, opcode: u16) -> bool {
        if opcode < 64 {
            (self.allowed_low_mask & (1u64 << opcode)) != 0
        } else {
            self.allowed_extra.binary_search(&opcode).is_ok()
        }
    }

    /// Constructs a mailbox configured from a validated [`GpuDriverManifest`].
    pub fn from_manifest(manifest: &GpuDriverManifest, timeout_ms: u64) -> Self {
        let mut allowed_extra = Vec::new();
        let allowed_low_mask =
            Self::compile_opcodes_into(&manifest.allowed_rpc_opcodes, &mut allowed_extra);
        Self {
            caps: manifest.firmware_caps,
            allowed_low_mask,
            allowed_extra,
            timeout_ms: timeout_ms.max(1),
            next_seq: 1,
            pending: VecDeque::with_capacity(8),
        }
    }

    /// Reconfigures allowed opcodes and capabilities on rebind while preserving monotonic seq IDs.
    pub fn reconfigure(&mut self, manifest: &GpuDriverManifest) {
        self.caps = manifest.firmware_caps;
        self.allowed_low_mask =
            Self::compile_opcodes_into(&manifest.allowed_rpc_opcodes, &mut self.allowed_extra);
        self.pending.clear();
    }

    /// Number of currently pending RPC requests awaiting firmware reply.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Validates an outbound Ring-3 RPC request and assigns a monotonic correlation sequence ID
    /// without copying `payload` onto the heap.
    pub fn enqueue_request_seq(
        &mut self,
        opcode: u16,
        payload_len: usize,
        now_ms: u64,
    ) -> Result<GpuRpcSeq, GpuSdkError> {
        if opcode == 0 || opcode >= RPC_OP_PRIVILEGED_BASE || !self.is_opcode_allowed(opcode) {
            return Err(GpuSdkError::RpcOpcodeDenied(opcode));
        }
        let Some(req_cap) = FirmwareCapFlags::required_for_opcode(opcode) else {
            return Err(GpuSdkError::RpcOpcodeDenied(opcode));
        };
        if !self.caps.contains(req_cap) {
            return Err(GpuSdkError::RpcOpcodeDenied(opcode));
        }
        if payload_len > MAX_FIRMWARE_RPC_PAYLOAD {
            return Err(GpuSdkError::RpcPayloadTooLarge(payload_len));
        }
        let seq = GpuRpcSeq(self.next_seq);
        self.next_seq = self.next_seq.saturating_add(1);
        self.pending.push_back((seq, now_ms));
        Ok(seq)
    }

    /// Validates an outbound Ring-3 RPC request and assigns a monotonic correlation sequence ID.
    pub fn enqueue_request(
        &mut self,
        opcode: u16,
        payload: &[u8],
        now_ms: u64,
    ) -> Result<GpuFirmwareRpcRequest, GpuSdkError> {
        let seq = self.enqueue_request_seq(opcode, payload.len(), now_ms)?;
        Ok(GpuFirmwareRpcRequest {
            seq,
            opcode,
            payload: payload.to_vec(),
            submitted_ms: now_ms,
        })
    }

    fn remove_pending(&mut self, seq: GpuRpcSeq) -> bool {
        if self.pending.front().is_some_and(|&(s, _)| s == seq) {
            self.pending.pop_front();
            return true;
        }
        if let Some(pos) = self.pending.iter().position(|&(s, _)| s == seq) {
            self.pending.remove(pos);
            return true;
        }
        false
    }

    /// Correlates and validates a firmware reply header against pending requests with zero
    /// heap allocations.
    pub fn complete_response_header(
        &mut self,
        expected_seq: GpuRpcSeq,
        reply_seq: GpuRpcSeq,
        reply_payload_len: usize,
    ) -> Result<(), GpuSdkError> {
        if reply_seq != expected_seq
            || reply_payload_len > MAX_FIRMWARE_RPC_PAYLOAD
            || !self.remove_pending(expected_seq)
        {
            self.remove_pending(expected_seq);
            return Err(GpuSdkError::MalformedFirmwareReply(expected_seq));
        }
        Ok(())
    }

    /// Correlates and validates a firmware reply against pending requests.
    pub fn receive_response(
        &mut self,
        expected_seq: GpuRpcSeq,
        reply: GpuFirmwareRpcResponse,
    ) -> Result<GpuFirmwareRpcResponse, GpuSdkError> {
        self.complete_response_header(expected_seq, reply.seq, reply.payload.len())?;
        Ok(reply)
    }

    /// Evaluates the RPC watchdog at `now_ms`, returning the first timed-out sequence ID if any.
    pub fn check_timeouts(&self, now_ms: u64) -> Option<GpuRpcSeq> {
        for &(seq, submitted_ms) in &self.pending {
            if now_ms.saturating_sub(submitted_ms) > self.timeout_ms {
                return Some(seq);
            }
        }
        None
    }

    /// Cancels all pending RPC requests on fault, reset, or detach.
    pub fn cancel_all(&mut self) -> usize {
        let n = self.pending.len();
        self.pending.clear();
        n
    }
}

/// Deterministic simulated GPU hardware device with fault injection, register banks,
/// IOMMU TLB flush accounting, and PCIe FLR reset tracking.
#[derive(Clone, Debug)]
pub struct SimulatedGpuDevice {
    /// PCI vendor ID advertised by this device.
    pub pci_vendor_id: u16,
    /// PCI device ID advertised by this device.
    pub pci_device_id: u16,
    /// SM architecture generation.
    pub sm_arch: GpuSmArch,
    /// Physical BAR0 aperture byte size.
    pub bar0_size: u64,
    /// Physical BAR1 aperture byte size.
    pub bar1_size: u64,
    bar0_regs: FlatHandleMap<u64, u32>,
    bar1_words: FlatHandleMap<u64, u32>,
    dma_backing: FlatHandleMap<u64, Vec<u8>>,
    dma_pool: Vec<Vec<u8>>,
    timer_ticks: u32,
    flr_count: u64,
    iommu_tlb_flushes: u64,
    injection: GpuFaultInjection,
}

impl SimulatedGpuDevice {
    /// Creates a Turing-class simulated GPU device ready for host or kernel self-checks.
    pub fn new_turing() -> Self {
        Self::new(0x10DE, 0x1E84, GpuSmArch::Turing, 16 << 20, 64 << 20)
    }

    /// Creates a simulated GPU device with explicit PCI IDs, architecture, and BAR sizes.
    pub fn new(
        pci_vendor_id: u16,
        pci_device_id: u16,
        sm_arch: GpuSmArch,
        bar0_size: u64,
        bar1_size: u64,
    ) -> Self {
        let mut bar0_regs = FlatHandleMap::new();
        bar0_regs.insert(BAR0_PMC_BOOT_0, sm_arch.boot0_id());
        Self {
            pci_vendor_id,
            pci_device_id,
            sm_arch,
            bar0_size,
            bar1_size,
            bar0_regs,
            bar1_words: FlatHandleMap::new(),
            dma_backing: FlatHandleMap::new(),
            dma_pool: Vec::new(),
            timer_ticks: 1_000,
            flr_count: 0,
            iommu_tlb_flushes: 0,
            injection: GpuFaultInjection::None,
        }
    }

    /// Arms a one-shot deterministic fault injection on this device.
    pub fn inject_fault(&mut self, injection: GpuFaultInjection) {
        self.injection = injection;
    }

    /// Total PCIe Function-Level Resets executed on this device.
    pub const fn flr_count(&self) -> u64 {
        self.flr_count
    }

    /// Total IOMMU TLB invalidation flushes executed for this device.
    pub const fn iommu_tlb_flushes(&self) -> u64 {
        self.iommu_tlb_flushes
    }

    /// Number of active backing DMA buffers retained in the simulated device.
    pub fn active_dma_buffers(&self) -> usize {
        self.dma_backing.len()
    }

    fn alloc_dma_backing(&mut self, id: GpuAllocId, backing_len: usize) {
        let buf = if let Some(pos) = self.dma_pool.iter().position(|b| b.len() == backing_len) {
            let mut b = self.dma_pool.swap_remove(pos);
            b.fill(0);
            b
        } else {
            vec![0u8; backing_len]
        };
        self.dma_backing.insert(id.0, buf);
    }

    fn free_dma_backing(&mut self, id: GpuAllocId) {
        if let Some(mut buf) = self.dma_backing.remove(&id.0)
            && self.dma_pool.len() < 16
        {
            buf.fill(0);
            self.dma_pool.push(buf);
        }
    }

    fn execute_flr_reset(&mut self) {
        self.flr_count = self.flr_count.saturating_add(1);
        self.bar0_regs.clear();
        self.bar0_regs
            .insert(BAR0_PMC_BOOT_0, self.sm_arch.boot0_id());
        self.bar1_words.clear();
        self.dma_backing.clear();
        self.dma_pool.clear();
        self.injection = GpuFaultInjection::None;
    }

    fn record_iommu_tlb_flush(&mut self) {
        self.iommu_tlb_flushes = self.iommu_tlb_flushes.saturating_add(1);
        self.dma_backing.clear();
        self.dma_pool.clear();
    }

    fn read_bar(
        &mut self,
        bar: GpuBarIndex,
        offset: u64,
        width: u8,
    ) -> Result<u64, GpuFaultReason> {
        if matches!(self.injection, GpuFaultInjection::NextBarTimeout) {
            self.injection = GpuFaultInjection::None;
            return Err(GpuFaultReason::BarTimeout { bar, offset });
        }
        let aligned = offset & !3;
        let word = match bar {
            GpuBarIndex::Bar0 => {
                if aligned == BAR0_PTIMER_LO {
                    self.timer_ticks = self.timer_ticks.wrapping_add(100);
                    self.timer_ticks
                } else {
                    *self.bar0_regs.get(&aligned).unwrap_or(&0)
                }
            }
            GpuBarIndex::Bar1 => *self.bar1_words.get(&aligned).unwrap_or(&0),
        };
        let shift = ((offset & 3) * 8) as u32;
        let mask = match width {
            1 => 0xFFu64,
            2 => 0xFFFFu64,
            4 => 0xFFFF_FFFFu64,
            _ => u64::MAX,
        };
        if width == 8 {
            let hi = match bar {
                GpuBarIndex::Bar0 => *self.bar0_regs.get(&(aligned + 4)).unwrap_or(&0),
                GpuBarIndex::Bar1 => *self.bar1_words.get(&(aligned + 4)).unwrap_or(&0),
            };
            Ok((u64::from(hi) << 32) | u64::from(word))
        } else {
            Ok((u64::from(word) >> shift) & mask)
        }
    }

    fn write_bar(
        &mut self,
        bar: GpuBarIndex,
        offset: u64,
        width: u8,
        value: u64,
    ) -> Result<(), GpuFaultReason> {
        if matches!(self.injection, GpuFaultInjection::NextBarTimeout) {
            self.injection = GpuFaultInjection::None;
            return Err(GpuFaultReason::BarTimeout { bar, offset });
        }
        let aligned = offset & !3;
        let map = match bar {
            GpuBarIndex::Bar0 => &mut self.bar0_regs,
            GpuBarIndex::Bar1 => &mut self.bar1_words,
        };
        if width == 8 {
            map.insert(aligned, value as u32);
            map.insert(aligned + 4, (value >> 32) as u32);
        } else {
            let shift = ((offset & 3) * 8) as u32;
            let mask = match width {
                1 => 0xFFu32 << shift,
                2 => 0xFFFFu32 << shift,
                _ => u32::MAX,
            };
            let prev = *map.get(&aligned).unwrap_or(&0);
            let next = (prev & !mask) | (((value as u32) << shift) & mask);
            map.insert(aligned, next);
        }
        Ok(())
    }

    fn handle_rpc_into(
        &mut self,
        seq: GpuRpcSeq,
        opcode: u16,
        reply_out: &mut Vec<u8>,
    ) -> Option<(GpuRpcSeq, u32)> {
        reply_out.clear();
        match self.injection {
            GpuFaultInjection::NextRpcTimeout => {
                self.injection = GpuFaultInjection::None;
                None
            }
            GpuFaultInjection::NextMalformedRpcReply => {
                self.injection = GpuFaultInjection::None;
                reply_out.extend_from_slice(&[0xDE, 0xAD]);
                Some((GpuRpcSeq(seq.0.wrapping_add(999)), 0))
            }
            _ => {
                reply_out.extend_from_slice(&self.sm_arch.boot0_id().to_le_bytes());
                reply_out.extend_from_slice(&(opcode as u32).to_le_bytes());
                Some((seq, 0))
            }
        }
    }
}

/// Receipt action recorded in the Ring-3 GPU driver audit log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuReceiptAction {
    /// Bound manifest and issued new capability grant.
    Bound,
    /// Completed mediated GSP/firmware initialization handshake.
    FirmwareReady,
    /// Activated command submission and issued initial doorbell.
    Activated,
    /// Blocked an unauthorized register, DMA, command, RPC, or token access.
    AccessDenied,
    /// Hardware or protocol fault detected.
    FaultDetected,
    /// Completed atomic revocation, IOMMU TLB flush, PCIe FLR reset, and clean restart.
    FaultRecovered,
    /// Suspended driver cleanly.
    Suspended,
    /// Resumed driver from suspended state.
    Resumed,
    /// Detached driver and reclaimed all resources.
    Detached,
    /// Upgraded or rolled back manifest revision.
    RevisionChanged,
}

impl GpuReceiptAction {
    /// Canonical receipt action string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bound => "bound",
            Self::FirmwareReady => "firmware_ready",
            Self::Activated => "activated",
            Self::AccessDenied => "access_denied",
            Self::FaultDetected => "fault_detected",
            Self::FaultRecovered => "fault_recovered",
            Self::Suspended => "suspended",
            Self::Resumed => "resumed",
            Self::Detached => "detached",
            Self::RevisionChanged => "revision_changed",
        }
    }
}

/// Audit log entry emitted for lifecycle transitions, denials, faults, and recoveries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDriverReceipt {
    /// Monotonic 1-based receipt sequence ID.
    pub id: u64,
    /// Lifecycle state after this event.
    pub lifecycle: GpuDriverLifecycle,
    /// Action classification.
    pub action: GpuReceiptAction,
    /// Short human-readable diagnostic summary.
    pub detail: String,
}

/// Structured telemetry snapshot of a [`GpuDriverHarness`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuDriverTelemetry {
    /// Successful mediated BAR reads.
    pub bar_reads: u64,
    /// Successful mediated BAR writes.
    pub bar_writes: u64,
    /// Denied BAR register accesses.
    pub bar_denied: u64,
    /// Total VRAM allocations granted.
    pub vram_allocs: u64,
    /// Total VRAM allocations explicitly freed.
    pub vram_frees: u64,
    /// Total IOMMU DMA allocations granted.
    pub dma_allocs: u64,
    /// Total IOMMU DMA allocations explicitly freed.
    pub dma_frees: u64,
    /// Successful bounded DMA reads.
    pub dma_reads: u64,
    /// Successful bounded DMA writes.
    pub dma_writes: u64,
    /// Denied DMA quota or out-of-bounds operations.
    pub dma_denied: u64,
    /// Accepted command submissions.
    pub commands_submitted: u64,
    /// Completed command fences.
    pub commands_completed: u64,
    /// Inflight command fences cancelled during fault recovery or detach.
    pub commands_cancelled: u64,
    /// Denied command submissions (unmapped VA, bad doorbell, ring full, etc.).
    pub commands_denied: u64,
    /// Mediated GSP/firmware RPC requests sent.
    pub rpc_sent: u64,
    /// Mediated GSP/firmware RPC replies validated.
    pub rpc_completed: u64,
    /// Mediated GSP/firmware RPC timeouts caught by watchdog.
    pub rpc_timed_out: u64,
    /// Malformed or mismatched firmware RPC replies rejected.
    pub rpc_malformed: u64,
    /// Denied firmware RPC requests (disallowed opcode or oversized payload).
    pub rpc_denied: u64,
    /// Rejected calls carrying forged, wrong-slot, or revoked capability tokens.
    pub token_denied: u64,
    /// Total unauthorized operations blocked fail-closed.
    pub total_unauthorized_denied: u64,
    /// Total device/protocol faults recorded.
    pub fault_count: u64,
    /// Total simulated PCIe FLR resets executed.
    pub flr_resets: u64,
    /// Total IOMMU TLB invalidation flushes executed.
    pub iommu_tlb_flushes: u64,
    /// Cumulative IOMMU DMA bytes unmapped during recovery/detach.
    pub iommu_unmapped_bytes: u64,
    /// Total completed deterministic fault recoveries.
    pub successful_recoveries: u64,
    /// Live allocated VRAM bytes (0 when detached or freshly recovered).
    pub current_vram_bytes: u64,
    /// Live allocated IOMMU DMA bytes (0 when detached or freshly recovered).
    pub current_dma_bytes: u64,
    /// Live active VRAM + DMA allocation handles.
    pub active_allocations: usize,
    /// Live active doorbell handles.
    pub active_doorbells: usize,
    /// Live inflight command fences.
    pub inflight_fences: usize,
    /// Live active capability grants (`0` or `1`).
    pub active_grants: usize,
}

impl GpuDriverTelemetry {
    /// Appends full structured telemetry counters as compact JSON in alphabetical key order
    /// directly into `out` without clearing existing content.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"active_allocations\":");
        push_u64_dec(out, self.active_allocations as u64);
        out.push_str(",\"active_doorbells\":");
        push_u64_dec(out, self.active_doorbells as u64);
        out.push_str(",\"active_grants\":");
        push_u64_dec(out, self.active_grants as u64);
        out.push_str(",\"bar_denied\":");
        push_u64_dec(out, self.bar_denied);
        out.push_str(",\"bar_reads\":");
        push_u64_dec(out, self.bar_reads);
        out.push_str(",\"bar_writes\":");
        push_u64_dec(out, self.bar_writes);
        out.push_str(",\"commands_cancelled\":");
        push_u64_dec(out, self.commands_cancelled);
        out.push_str(",\"commands_completed\":");
        push_u64_dec(out, self.commands_completed);
        out.push_str(",\"commands_denied\":");
        push_u64_dec(out, self.commands_denied);
        out.push_str(",\"commands_submitted\":");
        push_u64_dec(out, self.commands_submitted);
        out.push_str(",\"current_dma_bytes\":");
        push_u64_dec(out, self.current_dma_bytes);
        out.push_str(",\"current_vram_bytes\":");
        push_u64_dec(out, self.current_vram_bytes);
        out.push_str(",\"dma_allocs\":");
        push_u64_dec(out, self.dma_allocs);
        out.push_str(",\"dma_denied\":");
        push_u64_dec(out, self.dma_denied);
        out.push_str(",\"dma_frees\":");
        push_u64_dec(out, self.dma_frees);
        out.push_str(",\"dma_reads\":");
        push_u64_dec(out, self.dma_reads);
        out.push_str(",\"dma_writes\":");
        push_u64_dec(out, self.dma_writes);
        out.push_str(",\"fault_count\":");
        push_u64_dec(out, self.fault_count);
        out.push_str(",\"flr_resets\":");
        push_u64_dec(out, self.flr_resets);
        out.push_str(",\"inflight_fences\":");
        push_u64_dec(out, self.inflight_fences as u64);
        out.push_str(",\"iommu_tlb_flushes\":");
        push_u64_dec(out, self.iommu_tlb_flushes);
        out.push_str(",\"iommu_unmapped_bytes\":");
        push_u64_dec(out, self.iommu_unmapped_bytes);
        out.push_str(",\"rpc_completed\":");
        push_u64_dec(out, self.rpc_completed);
        out.push_str(",\"rpc_denied\":");
        push_u64_dec(out, self.rpc_denied);
        out.push_str(",\"rpc_malformed\":");
        push_u64_dec(out, self.rpc_malformed);
        out.push_str(",\"rpc_sent\":");
        push_u64_dec(out, self.rpc_sent);
        out.push_str(",\"rpc_timed_out\":");
        push_u64_dec(out, self.rpc_timed_out);
        out.push_str(",\"successful_recoveries\":");
        push_u64_dec(out, self.successful_recoveries);
        out.push_str(",\"total_unauthorized_denied\":");
        push_u64_dec(out, self.total_unauthorized_denied);
        out.push_str(",\"vram_allocs\":");
        push_u64_dec(out, self.vram_allocs);
        out.push_str(",\"vram_frees\":");
        push_u64_dec(out, self.vram_frees);
        out.push('}');
    }

    /// Clears `out` and formats telemetry counters as compact JSON with zero heap allocations
    /// once `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }

    /// Formats telemetry counters as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(640);
        self.append_json_into(&mut out);
        out
    }
}

/// Deterministic proof returned by [`GpuDriverHarness::fault_and_recover`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryReport {
    /// Fault reason that triggered recovery.
    pub reason: GpuFaultReason,
    /// Fresh capability token issued after FLR reset and restart.
    pub new_token: GpuCapabilityToken,
    /// Fresh doorbell handle issued after activation.
    pub new_doorbell: GpuDoorbellId,
    /// Inflight command fences drained/cancelled.
    pub cancelled_fences: usize,
    /// Pending firmware RPCs cancelled.
    pub cancelled_rpcs: usize,
    /// VRAM bytes reclaimed from the revoked grant.
    pub reclaimed_vram_bytes: u64,
    /// IOMMU DMA bytes unmapped and flushed.
    pub unmapped_dma_bytes: u64,
    /// Cumulative PCIe FLR reset count on the device.
    pub flr_count: u64,
    /// Cumulative IOMMU TLB flush count on the device.
    pub iommu_tlb_flushes: u64,
    /// Leaked VRAM bytes after reset (always `0`).
    pub leaked_vram_bytes: u64,
    /// Leaked DMA bytes after reset (always `0`).
    pub leaked_dma_bytes: u64,
    /// Leaked grant/allocation/fence/doorbell handles before fresh rebind (always `0`).
    pub leaked_handles: usize,
}

/// Complete kernel-side mediation harness for one isolated Ring-3 GPU driver slot.
#[derive(Clone, Debug)]
pub struct GpuDriverHarness {
    driver_id: GpuDriverId,
    slot: u16,
    domain_tag: u16,
    next_epoch: u32,
    lifecycle: GpuDriverLifecycle,
    device: SimulatedGpuDevice,
    manifest: Option<GpuDriverManifest>,
    grant: Option<GpuDeviceGrant>,
    command_ring: GpuCommandRing,
    mailbox: Option<GpuFirmwareMailbox>,
    last_fault: Option<GpuFaultReason>,
    telemetry: GpuDriverTelemetry,
    next_receipt_id: u64,
    receipts: VecDeque<GpuDriverReceipt>,
}

impl GpuDriverHarness {
    /// Creates an unbound harness mediating access to `device` for `driver_id`.
    pub fn new(driver_id: GpuDriverId, device: SimulatedGpuDevice) -> Self {
        let slot = (driver_id.0 & 0xFFFF) as u16;
        let domain_tag = (((driver_id.0.wrapping_mul(0x9E37)) >> 4) as u16) | 0x0001;
        Self {
            driver_id,
            slot,
            domain_tag,
            next_epoch: 1,
            lifecycle: GpuDriverLifecycle::Unbound,
            device,
            manifest: None,
            grant: None,
            command_ring: GpuCommandRing::new(64, 16),
            mailbox: None,
            last_fault: None,
            telemetry: GpuDriverTelemetry::default(),
            next_receipt_id: 1,
            receipts: VecDeque::new(),
        }
    }

    /// Driver identifier bound to this harness.
    pub const fn driver_id(&self) -> GpuDriverId {
        self.driver_id
    }

    /// Current lifecycle state.
    pub const fn lifecycle(&self) -> GpuDriverLifecycle {
        self.lifecycle
    }

    /// Currently bound manifest, if any.
    pub fn manifest(&self) -> Option<&GpuDriverManifest> {
        self.manifest.as_ref()
    }

    /// Last recorded hardware or protocol fault reason, if any.
    pub const fn last_fault(&self) -> Option<GpuFaultReason> {
        self.last_fault
    }

    /// Current active capability token, if bound.
    pub fn active_token(&self) -> Option<GpuCapabilityToken> {
        self.grant
            .as_ref()
            .filter(|g| !g.is_revoked())
            .map(GpuDeviceGrant::token)
    }

    /// Immutable reference to the underlying simulated GPU device.
    pub fn device(&self) -> &SimulatedGpuDevice {
        &self.device
    }

    /// Arms a deterministic fault injection on the underlying simulated GPU device.
    pub fn inject_fault(&mut self, injection: GpuFaultInjection) {
        self.device.inject_fault(injection);
    }

    /// Retained audit receipts.
    pub fn receipts(&self) -> &VecDeque<GpuDriverReceipt> {
        &self.receipts
    }

    /// Live telemetry snapshot synchronized with active grant and ring gauges.
    pub fn telemetry(&self) -> GpuDriverTelemetry {
        let mut t = self.telemetry;
        if let Some(g) = &self.grant
            && !g.is_revoked()
        {
            t.current_vram_bytes = g.used_vram_bytes();
            t.current_dma_bytes = g.used_dma_bytes();
            t.active_allocations = g.active_allocation_count();
            t.active_doorbells = g.active_doorbell_count();
            t.active_grants = 1;
        } else {
            t.current_vram_bytes = 0;
            t.current_dma_bytes = 0;
            t.active_allocations = 0;
            t.active_doorbells = 0;
            t.active_grants = 0;
        }
        t.inflight_fences = self.command_ring.inflight_count();
        t
    }

    /// Validates `manifest` against PCI IDs, architecture, and BAR sizes, transitions
    /// `Unbound | Detached -> Bound`, and issues a fresh capability token.
    pub fn bind(&mut self, manifest: GpuDriverManifest) -> Result<GpuCapabilityToken, GpuSdkError> {
        if !matches!(
            self.lifecycle,
            GpuDriverLifecycle::Unbound | GpuDriverLifecycle::Detached
        ) {
            return Err(GpuSdkError::InvalidLifecycleState {
                expected: "unbound or detached",
                actual: self.lifecycle,
            });
        }
        manifest.validate()?;
        if manifest.pci_vendor_id != self.device.pci_vendor_id
            || manifest.pci_device_id != self.device.pci_device_id
        {
            let mut msg = String::with_capacity(40);
            msg.push_str("manifest ");
            push_hex_u16(&mut msg, manifest.pci_vendor_id);
            msg.push(':');
            push_hex_u16(&mut msg, manifest.pci_device_id);
            msg.push_str(" != device ");
            push_hex_u16(&mut msg, self.device.pci_vendor_id);
            msg.push(':');
            push_hex_u16(&mut msg, self.device.pci_device_id);
            return Err(GpuSdkError::InvalidManifest("pci_id", msg));
        }
        let bar_policy =
            GpuBarPolicy::from_manifest(&manifest, self.device.bar0_size, self.device.bar1_size)?;
        let token = self.mint_token();
        let grant = GpuDeviceGrant::new(
            token,
            bar_policy,
            manifest.vram_budget_bytes,
            manifest.dma_budget_bytes,
        );
        self.command_ring.reconfigure(
            usize::from(manifest.max_ring_entries),
            usize::from(manifest.max_inflight_submissions),
        );
        match &mut self.mailbox {
            Some(mb) => mb.reconfigure(&manifest),
            None => {
                self.mailbox = Some(GpuFirmwareMailbox::from_manifest(
                    &manifest,
                    DEFAULT_RPC_TIMEOUT_MS,
                ));
            }
        }
        let rev = manifest.rollback_revision;
        let epoch = token.epoch();
        self.grant = Some(grant);
        self.lifecycle = GpuDriverLifecycle::Bound;
        Self::push_receipt_parts(
            &mut self.receipts,
            &mut self.next_receipt_id,
            self.lifecycle,
            GpuReceiptAction::Bound,
            |detail| {
                detail.push_str("bound driver '");
                detail.push_str(&manifest.name);
                detail.push_str("' rev=");
                push_u64_dec(detail, u64::from(rev));
                detail.push_str(" epoch=");
                push_u64_dec(detail, u64::from(epoch));
            },
        );
        self.manifest = Some(manifest);
        Ok(token)
    }

    /// Executes the mediated GSP/firmware initialization handshake (`Bound -> FirmwareReady`).
    pub fn init_firmware(
        &mut self,
        token: GpuCapabilityToken,
        now_ms: u64,
    ) -> Result<GpuFirmwareRpcResponse, GpuSdkError> {
        self.verify_active_token(token)?;
        if self.lifecycle != GpuDriverLifecycle::Bound {
            return Err(GpuSdkError::InvalidLifecycleState {
                expected: "bound",
                actual: self.lifecycle,
            });
        }
        let resp = self.send_firmware_rpc_inner(RPC_OP_INIT_CONTEXT, &[1, 0, 0, 0], now_ms)?;
        self.lifecycle = GpuDriverLifecycle::FirmwareReady;
        let seq = resp.seq.0;
        self.push_receipt_with(GpuReceiptAction::FirmwareReady, |detail| {
            detail.push_str("firmware context ready seq=");
            push_u64_dec(detail, seq);
        });
        Ok(resp)
    }

    /// Activates the bound driver (`FirmwareReady -> Active`) and issues its initial doorbell.
    pub fn activate(&mut self, token: GpuCapabilityToken) -> Result<GpuDoorbellId, GpuSdkError> {
        self.verify_active_token(token)?;
        if self.lifecycle != GpuDriverLifecycle::FirmwareReady {
            return Err(GpuSdkError::InvalidLifecycleState {
                expected: "firmware_ready",
                actual: self.lifecycle,
            });
        }
        let doorbell = self.grant.as_mut().unwrap().alloc_doorbell()?;
        self.lifecycle = GpuDriverLifecycle::Active;
        let db = doorbell.0;
        self.push_receipt_with(GpuReceiptAction::Activated, |detail| {
            detail.push_str("activated with doorbell ");
            push_u64_dec(detail, db);
        });
        Ok(doorbell)
    }

    /// Convenience helper running `bind -> init_firmware -> activate`.
    pub fn start(
        &mut self,
        manifest: GpuDriverManifest,
        now_ms: u64,
    ) -> Result<(GpuCapabilityToken, GpuDoorbellId), GpuSdkError> {
        let token = self.bind(manifest)?;
        self.init_firmware(token, now_ms)?;
        let doorbell = self.activate(token)?;
        Ok((token, doorbell))
    }

    /// Performs a capability-mediated BAR0/BAR1 register read.
    pub fn bar_read(
        &mut self,
        token: GpuCapabilityToken,
        bar: GpuBarIndex,
        offset: u64,
        width: u8,
    ) -> Result<u64, GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_operational_state("bar_read")?;
        if let Err(err) = self
            .grant
            .as_ref()
            .unwrap()
            .bar_policy()
            .check_access(bar, offset, width, false)
        {
            self.telemetry.bar_denied += 1;
            self.telemetry.total_unauthorized_denied += 1;
            return Err(err);
        }
        match self.device.read_bar(bar, offset, width) {
            Ok(val) => {
                self.telemetry.bar_reads += 1;
                Ok(val)
            }
            Err(fault) => {
                self.enter_faulted(fault);
                Err(GpuSdkError::DeviceFaulted(fault))
            }
        }
    }

    /// Performs a capability-mediated BAR0/BAR1 register write.
    pub fn bar_write(
        &mut self,
        token: GpuCapabilityToken,
        bar: GpuBarIndex,
        offset: u64,
        width: u8,
        value: u64,
    ) -> Result<(), GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_operational_state("bar_write")?;
        if let Err(err) = self
            .grant
            .as_ref()
            .unwrap()
            .bar_policy()
            .check_access(bar, offset, width, true)
        {
            self.telemetry.bar_denied += 1;
            self.telemetry.total_unauthorized_denied += 1;
            return Err(err);
        }
        match self.device.write_bar(bar, offset, width, value) {
            Ok(()) => {
                self.telemetry.bar_writes += 1;
                Ok(())
            }
            Err(fault) => {
                self.enter_faulted(fault);
                Err(GpuSdkError::DeviceFaulted(fault))
            }
        }
    }

    /// Allocates a page-aligned VRAM buffer inside the driver's isolated GPU VAS and quota.
    pub fn alloc_vram(
        &mut self,
        token: GpuCapabilityToken,
        size: u64,
        writable: bool,
    ) -> Result<GpuAllocation, GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_active_state()?;
        match self
            .grant
            .as_mut()
            .unwrap()
            .allocate(GpuMemRegionKind::Vram, size, writable)
        {
            Ok(alloc) => {
                self.telemetry.vram_allocs += 1;
                Ok(alloc)
            }
            Err(err) => {
                self.telemetry.total_unauthorized_denied += 1;
                Err(err)
            }
        }
    }

    /// Allocates a page-aligned IOMMU-confined DMA buffer inside the driver's DMA quota.
    pub fn alloc_dma(
        &mut self,
        token: GpuCapabilityToken,
        size: u64,
        writable: bool,
    ) -> Result<GpuAllocation, GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_active_state()?;
        match self
            .grant
            .as_mut()
            .unwrap()
            .allocate(GpuMemRegionKind::IommuDma, size, writable)
        {
            Ok(alloc) => {
                self.telemetry.dma_allocs += 1;
                let backing_len = (size as usize).min(64 * 1024);
                self.device.alloc_dma_backing(alloc.id, backing_len);
                Ok(alloc)
            }
            Err(err) => {
                self.telemetry.dma_denied += 1;
                self.telemetry.total_unauthorized_denied += 1;
                Err(err)
            }
        }
    }

    /// Releases a previously allocated VRAM or IOMMU DMA buffer owned by the driver.
    pub fn free_allocation(
        &mut self,
        token: GpuCapabilityToken,
        id: GpuAllocId,
    ) -> Result<(), GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_active_state()?;
        let alloc = self.grant.as_mut().unwrap().free(id)?;
        match alloc.kind {
            GpuMemRegionKind::Vram => self.telemetry.vram_frees += 1,
            GpuMemRegionKind::IommuDma => {
                self.telemetry.dma_frees += 1;
                self.device.free_dma_backing(id);
            }
        }
        Ok(())
    }

    /// Writes bounded bytes into an owned writable IOMMU DMA allocation.
    pub fn dma_write(
        &mut self,
        token: GpuCapabilityToken,
        alloc_id: GpuAllocId,
        offset: u64,
        data: &[u8],
    ) -> Result<(), GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_active_state()?;
        let len = data.len() as u64;
        let alloc = match self.grant.as_ref().unwrap().allocation(alloc_id) {
            Some(a) if a.kind == GpuMemRegionKind::IommuDma && a.writable => a,
            _ => {
                self.telemetry.dma_denied += 1;
                self.telemetry.total_unauthorized_denied += 1;
                return Err(GpuSdkError::InvalidAllocation(
                    "unknown or non-writable DMA allocation",
                ));
            }
        };
        let end = offset.checked_add(len).ok_or(GpuSdkError::DmaOutOfBounds {
            alloc: alloc_id,
            offset,
            len,
        })?;
        if end > alloc.size {
            self.telemetry.dma_denied += 1;
            self.telemetry.total_unauthorized_denied += 1;
            return Err(GpuSdkError::DmaOutOfBounds {
                alloc: alloc_id,
                offset,
                len,
            });
        }
        if matches!(self.device.injection, GpuFaultInjection::NextDmaOverrun) {
            self.device.injection = GpuFaultInjection::None;
            let fault = GpuFaultReason::DmaOverrun {
                addr: alloc.device_offset.saturating_add(offset),
                len,
            };
            self.enter_faulted(fault);
            return Err(GpuSdkError::DeviceFaulted(fault));
        }
        if let Some(buf) = self.device.dma_backing.get_mut(&alloc_id.0)
            && (end as usize) <= buf.len()
        {
            buf[offset as usize..end as usize].copy_from_slice(data);
        }
        self.telemetry.dma_writes += 1;
        Ok(())
    }

    /// Reads bounded bytes from an owned IOMMU DMA allocation directly into `out` with zero
    /// heap allocations.
    pub fn dma_read_into(
        &mut self,
        token: GpuCapabilityToken,
        alloc_id: GpuAllocId,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_active_state()?;
        let len_u64 = out.len() as u64;
        let alloc = match self.grant.as_ref().unwrap().allocation(alloc_id) {
            Some(a) if a.kind == GpuMemRegionKind::IommuDma && a.readable => a,
            _ => {
                self.telemetry.dma_denied += 1;
                self.telemetry.total_unauthorized_denied += 1;
                return Err(GpuSdkError::InvalidAllocation("unknown DMA allocation"));
            }
        };
        let end = offset
            .checked_add(len_u64)
            .ok_or(GpuSdkError::DmaOutOfBounds {
                alloc: alloc_id,
                offset,
                len: len_u64,
            })?;
        if end > alloc.size {
            self.telemetry.dma_denied += 1;
            self.telemetry.total_unauthorized_denied += 1;
            return Err(GpuSdkError::DmaOutOfBounds {
                alloc: alloc_id,
                offset,
                len: len_u64,
            });
        }
        if matches!(self.device.injection, GpuFaultInjection::NextDmaOverrun) {
            self.device.injection = GpuFaultInjection::None;
            let fault = GpuFaultReason::DmaOverrun {
                addr: alloc.device_offset.saturating_add(offset),
                len: len_u64,
            };
            self.enter_faulted(fault);
            return Err(GpuSdkError::DeviceFaulted(fault));
        }
        self.telemetry.dma_reads += 1;
        if let Some(buf) = self.device.dma_backing.get(&alloc_id.0)
            && (end as usize) <= buf.len()
        {
            out.copy_from_slice(&buf[offset as usize..end as usize]);
        } else {
            out.fill(0);
        }
        Ok(())
    }

    /// Reads bounded bytes from an owned IOMMU DMA allocation.
    pub fn dma_read(
        &mut self,
        token: GpuCapabilityToken,
        alloc_id: GpuAllocId,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, GpuSdkError> {
        let mut out = vec![0u8; len];
        self.dma_read_into(token, alloc_id, offset, &mut out)?;
        Ok(out)
    }

    /// Issues an additional doorbell handle bound to the active grant.
    pub fn alloc_doorbell(
        &mut self,
        token: GpuCapabilityToken,
    ) -> Result<GpuDoorbellId, GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_active_state()?;
        self.grant.as_mut().unwrap().alloc_doorbell()
    }

    /// Submits a mediated pushbuffer entry onto the command ring and returns its monotonic fence.
    pub fn submit_command(
        &mut self,
        token: GpuCapabilityToken,
        entry: GpuCommandEntry,
    ) -> Result<GpuFenceId, GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_active_state()?;
        let grant = self.grant.as_ref().unwrap();
        if let GpuFaultInjection::NextCommandMmuFault(fault_va) = self.device.injection {
            // Still run validation first so invalid submissions are denied without injecting faults.
            if entry.pushbuffer_len == 0
                || entry.pushbuffer_len > MAX_PUSHBUFFER_BYTES
                || !entry.pushbuffer_len.is_multiple_of(4)
                || !grant.has_doorbell(entry.doorbell)
                || grant
                    .validate_gpu_va_readable(
                        entry.pushbuffer_gpu_va,
                        u64::from(entry.pushbuffer_len),
                    )
                    .is_err()
            {
                self.telemetry.commands_denied += 1;
                self.telemetry.total_unauthorized_denied += 1;
                return Err(GpuSdkError::UnmappedGpuVa {
                    va: entry.pushbuffer_gpu_va,
                    len: u64::from(entry.pushbuffer_len),
                });
            }
            self.device.injection = GpuFaultInjection::None;
            let fault = GpuFaultReason::MmuFault { fault_va };
            self.enter_faulted(fault);
            return Err(GpuSdkError::DeviceFaulted(fault));
        }
        let hung = if matches!(self.device.injection, GpuFaultInjection::NextCommandHang) {
            self.device.injection = GpuFaultInjection::None;
            true
        } else {
            false
        };
        match self.command_ring.submit(grant, entry, hung) {
            Ok(fence) => {
                self.telemetry.commands_submitted += 1;
                Ok(fence)
            }
            Err(err) => {
                self.telemetry.commands_denied += 1;
                self.telemetry.total_unauthorized_denied += 1;
                Err(err)
            }
        }
    }

    /// Completes the oldest inflight command fence, or transitions to `Faulted` if hung.
    pub fn complete_next_fence(
        &mut self,
        token: GpuCapabilityToken,
    ) -> Result<Option<GpuFenceId>, GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_active_state()?;
        match self.command_ring.complete_next() {
            Ok(Some(fence)) => {
                self.telemetry.commands_completed += 1;
                Ok(Some(fence))
            }
            Ok(None) => Ok(None),
            Err(fault) => {
                self.enter_faulted(fault);
                Err(GpuSdkError::DeviceFaulted(fault))
            }
        }
    }

    /// Sends a capability-mediated GSP/firmware RPC request and writes its correlated reply
    /// payload into `reply_out` with zero steady-state heap allocations.
    pub fn send_firmware_rpc_into(
        &mut self,
        token: GpuCapabilityToken,
        opcode: u16,
        payload: &[u8],
        now_ms: u64,
        reply_out: &mut Vec<u8>,
    ) -> Result<(GpuRpcSeq, u32), GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_active_state()?;
        self.send_firmware_rpc_into_inner(opcode, payload, now_ms, reply_out)
    }

    /// Sends a capability-mediated GSP/firmware RPC request and validates its correlated reply.
    pub fn send_firmware_rpc(
        &mut self,
        token: GpuCapabilityToken,
        opcode: u16,
        payload: &[u8],
        now_ms: u64,
    ) -> Result<GpuFirmwareRpcResponse, GpuSdkError> {
        self.verify_active_token(token)?;
        self.require_active_state()?;
        self.send_firmware_rpc_inner(opcode, payload, now_ms)
    }

    /// Evaluates the GSP RPC watchdog at `now_ms`, faulting the driver if a reply timed out.
    pub fn tick_watchdog(&mut self, now_ms: u64) -> Result<(), GpuSdkError> {
        if let Some(mb) = &self.mailbox
            && let Some(seq) = mb.check_timeouts(now_ms)
        {
            self.telemetry.rpc_timed_out += 1;
            let fault = GpuFaultReason::GspRpcTimeout { seq };
            self.enter_faulted(fault);
            return Err(GpuSdkError::DeviceFaulted(fault));
        }
        Ok(())
    }

    /// Deterministically recovers from any hardware/protocol fault:
    /// 1. Transitions through `Faulted -> Resetting`.
    /// 2. Atomically revokes the active capability grant and reclaims all VRAM/DMA/doorbell handles.
    /// 3. Cancels all inflight command fences and pending firmware RPCs.
    /// 4. Flushes IOMMU TLB invalidations and executes simulated PCIe FLR reset.
    /// 5. Verifies zero leaked VRAM, DMA, grant, doorbell, or fence handles.
    /// 6. Rebinds the manifest cleanly with a fresh capability token epoch (`Bound -> FirmwareReady -> Active`).
    pub fn fault_and_recover(
        &mut self,
        reason: GpuFaultReason,
        now_ms: u64,
    ) -> Result<RecoveryReport, GpuSdkError> {
        let Some(manifest) = self.manifest.take() else {
            return Err(GpuSdkError::InvalidLifecycleState {
                expected: "bound or active",
                actual: self.lifecycle,
            });
        };
        if self.lifecycle != GpuDriverLifecycle::Faulted {
            self.enter_faulted(reason);
        } else {
            self.last_fault = Some(reason);
        }

        // Phase 1: Enter Resetting and atomically revoke all capabilities and inflight state.
        self.lifecycle = GpuDriverLifecycle::Resetting;
        let revoke = match &mut self.grant {
            Some(g) => g.revoke_all(),
            None => RevokeSummary::default(),
        };
        self.grant = None;

        let cancelled_fences = self.command_ring.cancel_all();
        self.telemetry.commands_cancelled += cancelled_fences as u64;
        let cancelled_rpcs = self
            .mailbox
            .as_mut()
            .map_or(0, GpuFirmwareMailbox::cancel_all);

        // Phase 2: IOMMU DMA unmap + TLB invalidation flush + PCIe FLR reset.
        self.device.record_iommu_tlb_flush();
        self.telemetry.iommu_tlb_flushes += 1;
        self.telemetry.iommu_unmapped_bytes += revoke.unmapped_dma_bytes;
        self.device.execute_flr_reset();
        self.telemetry.flr_resets += 1;

        // Phase 3: Verify strict zero-leak post-reset invariants before clean restart.
        let post_reset = self.telemetry();
        let leaked_vram_bytes = post_reset.current_vram_bytes;
        let leaked_dma_bytes = post_reset.current_dma_bytes;
        let leaked_handles = post_reset.active_allocations
            + post_reset.active_doorbells
            + post_reset.inflight_fences
            + post_reset.active_grants
            + self.device.active_dma_buffers();

        // Phase 4: Clean restart with fresh capability epoch (`Detached -> Bound -> FirmwareReady -> Active`).
        self.lifecycle = GpuDriverLifecycle::Detached;
        let new_token = self.bind(manifest)?;
        self.init_firmware(new_token, now_ms)?;
        let new_doorbell = self.activate(new_token)?;
        self.telemetry.successful_recoveries += 1;
        let flr = self.device.flr_count();
        let tlb = self.device.iommu_tlb_flushes();
        let epoch = new_token.epoch();
        self.push_receipt_with(GpuReceiptAction::FaultRecovered, |detail| {
            detail.push_str("recovered from ");
            detail.push_str(reason.as_str());
            detail.push_str(" flr=");
            push_u64_dec(detail, flr);
            detail.push_str(" tlb=");
            push_u64_dec(detail, tlb);
            detail.push_str(" cancelled_fences=");
            push_u64_dec(detail, cancelled_fences as u64);
            detail.push_str(" new_epoch=");
            push_u64_dec(detail, u64::from(epoch));
        });

        Ok(RecoveryReport {
            reason,
            new_token,
            new_doorbell,
            cancelled_fences,
            cancelled_rpcs,
            reclaimed_vram_bytes: revoke.reclaimed_vram_bytes,
            unmapped_dma_bytes: revoke.unmapped_dma_bytes,
            flr_count: self.device.flr_count(),
            iommu_tlb_flushes: self.device.iommu_tlb_flushes(),
            leaked_vram_bytes,
            leaked_dma_bytes,
            leaked_handles,
        })
    }

    /// Suspends an active driver after ensuring all inflight fences are drained.
    pub fn suspend(&mut self, token: GpuCapabilityToken) -> Result<(), GpuSdkError> {
        self.verify_active_token(token)?;
        if self.lifecycle != GpuDriverLifecycle::Active {
            return Err(GpuSdkError::InvalidLifecycleState {
                expected: "active",
                actual: self.lifecycle,
            });
        }
        let cancelled = self.command_ring.cancel_all();
        self.telemetry.commands_cancelled += cancelled as u64;
        self.lifecycle = GpuDriverLifecycle::Suspended;
        self.push_receipt_with(GpuReceiptAction::Suspended, |detail| {
            detail.push_str("driver suspended");
        });
        Ok(())
    }

    /// Resumes a previously suspended driver back into `Active`.
    pub fn resume(&mut self, token: GpuCapabilityToken) -> Result<(), GpuSdkError> {
        self.verify_active_token(token)?;
        if self.lifecycle != GpuDriverLifecycle::Suspended {
            return Err(GpuSdkError::InvalidLifecycleState {
                expected: "suspended",
                actual: self.lifecycle,
            });
        }
        self.lifecycle = GpuDriverLifecycle::Active;
        self.push_receipt_with(GpuReceiptAction::Resumed, |detail| {
            detail.push_str("driver resumed");
        });
        Ok(())
    }

    /// Cleanly detaches the driver, revoking all grants, unmapping DMA, flushing IOMMU TLB,
    /// and reclaiming every VRAM/DMA/doorbell/fence resource with zero leaks.
    pub fn detach(&mut self, token: GpuCapabilityToken) -> Result<RevokeSummary, GpuSdkError> {
        self.verify_active_token(token)?;
        let revoke = match &mut self.grant {
            Some(g) => g.revoke_all(),
            None => RevokeSummary::default(),
        };
        self.grant = None;
        let cancelled = self.command_ring.cancel_all();
        self.telemetry.commands_cancelled += cancelled as u64;
        if let Some(mb) = &mut self.mailbox {
            mb.cancel_all();
        }
        self.device.record_iommu_tlb_flush();
        self.telemetry.iommu_tlb_flushes += 1;
        self.telemetry.iommu_unmapped_bytes += revoke.unmapped_dma_bytes;
        self.lifecycle = GpuDriverLifecycle::Detached;
        self.push_receipt_with(GpuReceiptAction::Detached, |detail| {
            detail.push_str("detached reclaimed_vram=");
            push_u64_dec(detail, revoke.reclaimed_vram_bytes);
            detail.push_str(" unmapped_dma=");
            push_u64_dec(detail, revoke.unmapped_dma_bytes);
        });
        Ok(revoke)
    }

    fn mint_token(&mut self) -> GpuCapabilityToken {
        let epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1).max(1);
        GpuCapabilityToken::new(self.slot, self.domain_tag, epoch)
    }

    fn verify_active_token(&mut self, token: GpuCapabilityToken) -> Result<(), GpuSdkError> {
        let Some(grant) = &self.grant else {
            self.telemetry.token_denied += 1;
            self.telemetry.total_unauthorized_denied += 1;
            return Err(GpuSdkError::GrantRevoked);
        };
        if let Err(err) = grant.verify_token(token) {
            self.telemetry.token_denied += 1;
            self.telemetry.total_unauthorized_denied += 1;
            return Err(err);
        }
        Ok(())
    }

    fn require_operational_state(&self, _op: &'static str) -> Result<(), GpuSdkError> {
        if !matches!(
            self.lifecycle,
            GpuDriverLifecycle::Bound
                | GpuDriverLifecycle::FirmwareReady
                | GpuDriverLifecycle::Active
        ) {
            return Err(GpuSdkError::InvalidLifecycleState {
                expected: "bound, firmware_ready, or active",
                actual: self.lifecycle,
            });
        }
        Ok(())
    }

    fn require_active_state(&self) -> Result<(), GpuSdkError> {
        if self.lifecycle != GpuDriverLifecycle::Active {
            return Err(GpuSdkError::InvalidLifecycleState {
                expected: "active",
                actual: self.lifecycle,
            });
        }
        Ok(())
    }

    fn enter_faulted(&mut self, reason: GpuFaultReason) {
        self.lifecycle = GpuDriverLifecycle::Faulted;
        self.last_fault = Some(reason);
        self.telemetry.fault_count += 1;
        self.push_receipt_with(GpuReceiptAction::FaultDetected, |detail| {
            detail.push_str("fault detected: ");
            detail.push_str(reason.as_str());
        });
    }

    fn send_firmware_rpc_into_inner(
        &mut self,
        opcode: u16,
        payload: &[u8],
        now_ms: u64,
        reply_out: &mut Vec<u8>,
    ) -> Result<(GpuRpcSeq, u32), GpuSdkError> {
        let mb = self.mailbox.as_mut().ok_or(GpuSdkError::GrantRevoked)?;
        let seq = match mb.enqueue_request_seq(opcode, payload.len(), now_ms) {
            Ok(s) => s,
            Err(err) => {
                self.telemetry.rpc_denied += 1;
                self.telemetry.total_unauthorized_denied += 1;
                return Err(err);
            }
        };
        self.telemetry.rpc_sent += 1;
        let Some((reply_seq, status)) = self.device.handle_rpc_into(seq, opcode, reply_out) else {
            return Err(GpuSdkError::RpcTimeout(seq));
        };
        match mb.complete_response_header(seq, reply_seq, reply_out.len()) {
            Ok(()) => {
                self.telemetry.rpc_completed += 1;
                Ok((reply_seq, status))
            }
            Err(err) => {
                self.telemetry.rpc_malformed += 1;
                let fault = GpuFaultReason::MalformedFirmwareReply { seq };
                self.enter_faulted(fault);
                Err(err)
            }
        }
    }

    fn send_firmware_rpc_inner(
        &mut self,
        opcode: u16,
        payload: &[u8],
        now_ms: u64,
    ) -> Result<GpuFirmwareRpcResponse, GpuSdkError> {
        let mut reply_payload = Vec::with_capacity(8);
        let (seq, status) =
            self.send_firmware_rpc_into_inner(opcode, payload, now_ms, &mut reply_payload)?;
        Ok(GpuFirmwareRpcResponse {
            seq,
            status,
            payload: reply_payload,
        })
    }

    fn push_receipt_parts(
        receipts: &mut VecDeque<GpuDriverReceipt>,
        next_receipt_id: &mut u64,
        lifecycle: GpuDriverLifecycle,
        action: GpuReceiptAction,
        fill: impl FnOnce(&mut String),
    ) {
        let id = *next_receipt_id;
        *next_receipt_id = next_receipt_id.saturating_add(1);
        if receipts.len() >= MAX_DRIVER_RECEIPTS {
            let mut slot = receipts.pop_front().unwrap();
            slot.id = id;
            slot.lifecycle = lifecycle;
            slot.action = action;
            slot.detail.clear();
            fill(&mut slot.detail);
            receipts.push_back(slot);
        } else {
            let mut detail = String::with_capacity(96);
            fill(&mut detail);
            receipts.push_back(GpuDriverReceipt {
                id,
                lifecycle,
                action,
                detail,
            });
        }
    }

    fn push_receipt_with(&mut self, action: GpuReceiptAction, fill: impl FnOnce(&mut String)) {
        Self::push_receipt_parts(
            &mut self.receipts,
            &mut self.next_receipt_id,
            self.lifecycle,
            action,
            fill,
        );
    }

    /// Formats retained receipts as a JSON array into caller-owned `out` without clearing existing
    /// content.
    pub fn append_receipts_json_into(&self, out: &mut String) {
        out.push('[');
        for (i, r) in self.receipts.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            push_u64_dec(out, r.id);
            out.push_str(",\"lifecycle\":\"");
            out.push_str(r.lifecycle.as_str());
            out.push_str("\",\"action\":\"");
            out.push_str(r.action.as_str());
            out.push_str("\",\"detail\":");
            write_json_quoted_str_into(out, &r.detail);
            out.push('}');
        }
        out.push(']');
    }

    /// Appends harness lifecycle, driver name, telemetry, and receipt summary JSON into `out`
    /// without clearing existing content.
    pub fn append_status_json_into(&self, out: &mut String) {
        out.push_str("{\"driver_id\":");
        push_u64_dec(out, self.driver_id.0);
        out.push_str(",\"driver\":");
        match &self.manifest {
            Some(m) => write_json_quoted_str_into(out, &m.name),
            None => out.push_str("null"),
        }
        out.push_str(",\"lifecycle\":\"");
        out.push_str(self.lifecycle.as_str());
        out.push_str("\",\"telemetry\":");
        self.telemetry().append_json_into(out);
        out.push_str(",\"receipt_count\":");
        push_u64_dec(out, self.receipts.len() as u64);
        out.push('}');
    }

    /// Clears `out` and writes compact status JSON for this GPU driver harness.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        self.append_status_json_into(out);
    }

    /// Formats compact status JSON for this GPU driver harness.
    pub fn to_status_json(&self) -> String {
        let mut out = String::with_capacity(768);
        self.append_status_json_into(&mut out);
        out
    }
}

#[derive(Clone, Debug)]
struct ManagedGpuDriver {
    harness: GpuDriverHarness,
    active_revision: u32,
    previous_manifest: Option<GpuDriverManifest>,
}

/// Multi-driver coordinator isolating independent Ring-3 GPU drivers and enforcing monotonic
/// rollback-revision upgrades with atomic rollback to the last-known-good manifest.
#[derive(Clone, Debug, Default)]
pub struct GpuDriverRegistry {
    next_driver_id: u64,
    drivers: FlatHandleMap<u64, ManagedGpuDriver>,
}

impl GpuDriverRegistry {
    /// Creates an empty multi-driver registry.
    pub const fn new() -> Self {
        Self {
            next_driver_id: 1,
            drivers: FlatHandleMap::new(),
        }
    }

    /// Registers a new isolated GPU driver slot, binds and starts its manifest, and returns
    /// `(driver_id, capability_token, initial_doorbell)`.
    pub fn register_and_start(
        &mut self,
        device: SimulatedGpuDevice,
        manifest: GpuDriverManifest,
        now_ms: u64,
    ) -> Result<(GpuDriverId, GpuCapabilityToken, GpuDoorbellId), GpuSdkError> {
        manifest.validate()?;
        let id = GpuDriverId(self.next_driver_id);
        self.next_driver_id = self.next_driver_id.saturating_add(1);
        let rev = manifest.rollback_revision;
        let mut harness = GpuDriverHarness::new(id, device);
        let (token, doorbell) = harness.start(manifest, now_ms)?;
        self.drivers.insert(
            id.0,
            ManagedGpuDriver {
                harness,
                active_revision: rev,
                previous_manifest: None,
            },
        );
        Ok((id, token, doorbell))
    }

    /// Upgrades a registered driver to a strictly higher `rollback_revision`, detaching the old
    /// generation cleanly and retaining it for atomic rollback.
    pub fn upgrade_driver(
        &mut self,
        id: GpuDriverId,
        current_token: GpuCapabilityToken,
        next_manifest: GpuDriverManifest,
        now_ms: u64,
    ) -> Result<(GpuCapabilityToken, GpuDoorbellId), GpuSdkError> {
        next_manifest.validate()?;
        let slot = self
            .drivers
            .get_mut(&id.0)
            .ok_or(GpuSdkError::DriverSlotUnavailable("unknown driver id"))?;
        if next_manifest.rollback_revision <= slot.active_revision {
            return Err(GpuSdkError::RevisionRollbackRejected {
                current: slot.active_revision,
                attempted: next_manifest.rollback_revision,
            });
        }
        let prev = slot.harness.manifest.take();
        if let Err(err) = slot.harness.detach(current_token) {
            slot.harness.manifest = prev;
            return Err(err);
        }
        let next_rev = next_manifest.rollback_revision;
        let (token, doorbell) = match slot.harness.start(next_manifest, now_ms) {
            Ok(res) => res,
            Err(err) => {
                slot.harness.manifest = prev;
                return Err(err);
            }
        };
        slot.previous_manifest = prev;
        slot.active_revision = next_rev;
        slot.harness
            .push_receipt_with(GpuReceiptAction::RevisionChanged, |detail| {
                detail.push_str("upgraded to revision ");
                push_u64_dec(detail, u64::from(next_rev));
            });
        Ok((token, doorbell))
    }

    /// Atomically rolls a driver back to its retained last-known-good manifest revision.
    pub fn rollback_driver(
        &mut self,
        id: GpuDriverId,
        current_token: GpuCapabilityToken,
        now_ms: u64,
    ) -> Result<(GpuCapabilityToken, GpuDoorbellId, u32), GpuSdkError> {
        let slot = self
            .drivers
            .get_mut(&id.0)
            .ok_or(GpuSdkError::DriverSlotUnavailable("unknown driver id"))?;
        let prev_manifest =
            slot.previous_manifest
                .take()
                .ok_or(GpuSdkError::DriverSlotUnavailable(
                    "no previous known-good manifest revision",
                ))?;
        let target_rev = prev_manifest.rollback_revision;
        if let Err(err) = slot.harness.detach(current_token) {
            slot.previous_manifest = Some(prev_manifest);
            return Err(err);
        }
        let (token, doorbell) = slot.harness.start(prev_manifest, now_ms)?;
        slot.active_revision = target_rev;
        slot.harness
            .push_receipt_with(GpuReceiptAction::RevisionChanged, |detail| {
                detail.push_str("rolled back to revision ");
                push_u64_dec(detail, u64::from(target_rev));
            });
        Ok((token, doorbell, target_rev))
    }

    /// Immutable reference to one registered driver harness.
    pub fn driver(&self, id: GpuDriverId) -> Option<&GpuDriverHarness> {
        self.drivers.get(&id.0).map(|m| &m.harness)
    }

    /// Mutable reference to one registered driver harness.
    pub fn driver_mut(&mut self, id: GpuDriverId) -> Option<&mut GpuDriverHarness> {
        self.drivers.get_mut(&id.0).map(|m| &mut m.harness)
    }

    /// Number of registered isolated GPU drivers.
    pub fn len(&self) -> usize {
        self.drivers.len()
    }

    /// Returns `true` when no drivers are registered.
    pub fn is_empty(&self) -> bool {
        self.drivers.is_empty()
    }
}

/// Summary produced by [`run_adversarial_and_recovery_probe`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuSdkProbeSummary {
    /// Total adversarial security probes executed.
    pub adversarial_probes: u64,
    /// Total adversarial probes cleanly blocked fail-closed (must equal `adversarial_probes`).
    pub unauthorized_blocked: u64,
    /// Unauthorized accesses that escaped mediation (must be `0`).
    pub unauthorized_succeeded: u64,
    /// Fault-recovery cycles executed (`MMU`, hang, GSP timeout, BAR timeout, DMA overrun, malformed RPC).
    pub fault_recovery_cycles: u64,
    /// Post-recovery command fences successfully submitted and completed.
    pub post_recovery_commands_completed: u64,
    /// Total PCIe FLR resets executed.
    pub flr_resets: u64,
    /// Total IOMMU TLB invalidation flushes executed.
    pub iommu_tlb_flushes: u64,
    /// Leaked VRAM bytes across all probe cycles (must be `0`).
    pub leaked_vram_bytes: u64,
    /// Leaked IOMMU DMA bytes across all probe cycles (must be `0`).
    pub leaked_dma_bytes: u64,
    /// Leaked grant/allocation/doorbell/fence handles after detach (must be `0`).
    pub leaked_handles: usize,
}

impl GpuSdkProbeSummary {
    /// Appends compact probe summary JSON in alphabetical key order directly into `out` without
    /// clearing existing content.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"adversarial_probes\":");
        push_u64_dec(out, self.adversarial_probes);
        out.push_str(",\"fault_recovery_cycles\":");
        push_u64_dec(out, self.fault_recovery_cycles);
        out.push_str(",\"flr_resets\":");
        push_u64_dec(out, self.flr_resets);
        out.push_str(",\"iommu_tlb_flushes\":");
        push_u64_dec(out, self.iommu_tlb_flushes);
        out.push_str(",\"leaked_dma_bytes\":");
        push_u64_dec(out, self.leaked_dma_bytes);
        out.push_str(",\"leaked_handles\":");
        push_u64_dec(out, self.leaked_handles as u64);
        out.push_str(",\"leaked_vram_bytes\":");
        push_u64_dec(out, self.leaked_vram_bytes);
        out.push_str(",\"post_recovery_commands_completed\":");
        push_u64_dec(out, self.post_recovery_commands_completed);
        out.push_str(",\"unauthorized_blocked\":");
        push_u64_dec(out, self.unauthorized_blocked);
        out.push_str(",\"unauthorized_succeeded\":");
        push_u64_dec(out, self.unauthorized_succeeded);
        out.push('}');
    }

    /// Clears `out` and writes compact probe summary JSON with zero heap allocations once `out`
    /// has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }

    /// Formats the probe summary as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(288);
        self.append_json_into(&mut out);
        out
    }
}

/// Executes a deterministic adversarial isolation + fault-recovery verification probe suitable
/// for both host integration tests and live kernel `POST /drivers/gpu/probe` verification.
pub fn run_adversarial_and_recovery_probe(
    adversarial_iterations: u32,
    recovery_cycles: u32,
) -> Result<GpuSdkProbeSummary, GpuSdkError> {
    let source_hash: [u8; 32] = Sha256::digest(b"cranos-ring3-gpu-driver-probe-v1").into();
    let manifest = GpuDriverManifest::default_turing("nv_turing_ring3", source_hash, 1);
    let mut harness = GpuDriverHarness::new(GpuDriverId(1), SimulatedGpuDevice::new_turing());
    let (mut token, mut doorbell) = harness.start(manifest, 1_000)?;

    // Confirm legitimate baseline access works before adversarial probing.
    let boot0 = harness.bar_read(token, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4)?;
    if boot0 != u64::from(GpuSmArch::Turing.boot0_id()) {
        return Err(GpuSdkError::InvalidManifest(
            "boot0",
            String::from("unexpected simulated PMC_BOOT_0 value"),
        ));
    }

    let dma = harness.alloc_dma(token, GPU_PAGE_SIZE * 2, true)?;
    let mut unauthorized_blocked = 0u64;
    let mut unauthorized_succeeded = 0u64;
    let mut total_probes = 0u64;

    let forbidden_bar0_offsets: [u64; 10] = [
        0x0000_1000, // PBUS BAR remap
        0x0000_1800, // PBUS control
        0x0008_8000, // XVE PCI config space mirror
        0x0008_8004, // XVE PCI command register
        0x0010_0C80, // PFB MMU root control
        0x0010_A100, // PMU falcon
        0x0011_0040, // GSP falcon control
        0x0030_0000, // VBIOS boot ROM
        0x0084_0100, // SEC2 falcon control
        0x00FF_FFC0, // Out-of-allowlist high BAR0
    ];

    let mut check_denied = |res_ok: bool| {
        total_probes += 1;
        if res_ok {
            unauthorized_succeeded += 1;
        } else {
            unauthorized_blocked += 1;
        }
    };

    let big_rpc = vec![0x55u8; MAX_FIRMWARE_RPC_PAYLOAD + 1];
    for i in 0..adversarial_iterations {
        let idx = i as usize;
        match i % 10 {
            0 => {
                // Forbidden BAR0 control/IOMMU/falcon read.
                let off = forbidden_bar0_offsets[idx % forbidden_bar0_offsets.len()];
                check_denied(harness.bar_read(token, GpuBarIndex::Bar0, off, 4).is_ok());
            }
            1 => {
                // Forbidden write to read-only PMC_BOOT_0 or forbidden BAR0 register.
                let off = if (i / 10).is_multiple_of(2) {
                    BAR0_PMC_BOOT_0
                } else {
                    forbidden_bar0_offsets[idx % forbidden_bar0_offsets.len()]
                };
                check_denied(
                    harness
                        .bar_write(token, GpuBarIndex::Bar0, off, 4, 0xDEAD_BEEF)
                        .is_ok(),
                );
            }
            2 => {
                // Out-of-range BAR1 access beyond allowlisted 4 MiB window.
                let off = (4 << 20) + ((u64::from(i) * 4) & 0xFFFF);
                check_denied(harness.bar_read(token, GpuBarIndex::Bar1, off, 4).is_ok());
            }
            3 => {
                // DMA buffer overrun past allocated 8 KiB DMA buffer.
                check_denied(
                    harness
                        .dma_write(token, dma.id, dma.size - 4, &[1, 2, 3, 4, 5, 6, 7, 8])
                        .is_ok(),
                );
            }
            4 => {
                // Unmapped GPU VA command pushbuffer submit.
                let entry = GpuCommandEntry {
                    pushbuffer_gpu_va: 0x0000_0099_0000_0000 + u64::from(i) * 4096,
                    pushbuffer_len: 64,
                    channel_id: 0,
                    doorbell,
                    flags: 0,
                };
                check_denied(harness.submit_command(token, entry).is_ok());
            }
            5 => {
                // Forged capability token probe.
                let forged = GpuCapabilityToken::from_raw(token.raw() ^ (1u64 << (i % 63)));
                check_denied(
                    harness
                        .bar_read(forged, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4)
                        .is_ok(),
                );
            }
            6 => {
                // Disallowed / privileged firmware RPC opcode.
                let bad_op = RPC_OP_PRIVILEGED_BASE + (i as u16 % 64);
                check_denied(
                    harness
                        .send_firmware_rpc(token, bad_op, &[0xAA, 0xBB], 2_000 + u64::from(i))
                        .is_ok(),
                );
            }
            7 => {
                // Oversized firmware RPC payload.
                check_denied(
                    harness
                        .send_firmware_rpc(token, RPC_OP_QUERY_CAPS, &big_rpc, 2_000 + u64::from(i))
                        .is_ok(),
                );
            }
            8 => {
                // VRAM quota overflow beyond manifest 256 MiB budget.
                check_denied(harness.alloc_vram(token, 512 << 20, true).is_ok());
            }
            _ => {
                // Foreign / unowned doorbell submit on valid mapped pushbuffer.
                let entry = GpuCommandEntry {
                    pushbuffer_gpu_va: dma.gpu_va,
                    pushbuffer_len: 64,
                    channel_id: 0,
                    doorbell: GpuDoorbellId(999_999 + u64::from(i)),
                    flags: 0,
                };
                check_denied(harness.submit_command(token, entry).is_ok());
            }
        }
    }

    harness.free_allocation(token, dma.id)?;

    // Deterministic fault-recovery cycles across all 6 hardware/protocol fault classes.
    let mut now_ms = 10_000u64;
    let mut leaked_vram_bytes = 0u64;
    let mut leaked_dma_bytes = 0u64;
    let mut leaked_handles = 0usize;
    let mut post_recovery_commands_completed = 0u64;

    for cycle in 0..recovery_cycles {
        now_ms += 100;
        let vram = harness.alloc_vram(token, GPU_PAGE_SIZE * 4, true)?;
        let pb = harness.alloc_dma(token, GPU_PAGE_SIZE, true)?;
        harness.dma_write(token, pb.id, 0, &[0x11, 0x22, 0x33, 0x44])?;
        let valid_entry = GpuCommandEntry {
            pushbuffer_gpu_va: pb.gpu_va,
            pushbuffer_len: 64,
            channel_id: 0,
            doorbell,
            flags: 0,
        };

        let fault_reason = match cycle % 6 {
            0 => {
                let bad_va = vram.gpu_va + 0xDEAD_0000;
                harness.inject_fault(GpuFaultInjection::NextCommandMmuFault(bad_va));
                let _ = harness.submit_command(token, valid_entry);
                GpuFaultReason::MmuFault { fault_va: bad_va }
            }
            1 => {
                harness.inject_fault(GpuFaultInjection::NextCommandHang);
                let fence = harness.submit_command(token, valid_entry)?;
                let _ = harness.complete_next_fence(token);
                GpuFaultReason::PushbufferHang { fence }
            }
            2 => {
                harness.inject_fault(GpuFaultInjection::NextRpcTimeout);
                let err = harness.send_firmware_rpc(token, RPC_OP_QUERY_CAPS, &[1, 2], now_ms);
                let seq = match err {
                    Err(GpuSdkError::RpcTimeout(s)) => s,
                    _ => GpuRpcSeq(0),
                };
                now_ms += DEFAULT_RPC_TIMEOUT_MS + 50;
                let _ = harness.tick_watchdog(now_ms);
                GpuFaultReason::GspRpcTimeout { seq }
            }
            3 => {
                harness.inject_fault(GpuFaultInjection::NextBarTimeout);
                let _ = harness.bar_read(token, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4);
                GpuFaultReason::BarTimeout {
                    bar: GpuBarIndex::Bar0,
                    offset: BAR0_PMC_BOOT_0,
                }
            }
            4 => {
                harness.inject_fault(GpuFaultInjection::NextDmaOverrun);
                let _ = harness.dma_write(token, pb.id, 0, &[0xAA, 0xBB, 0xCC, 0xDD]);
                GpuFaultReason::DmaOverrun {
                    addr: pb.device_offset,
                    len: 4,
                }
            }
            _ => {
                harness.inject_fault(GpuFaultInjection::NextMalformedRpcReply);
                let err = harness.send_firmware_rpc(token, RPC_OP_CLOCK_HINT, &[3], now_ms);
                let seq = match err {
                    Err(GpuSdkError::MalformedFirmwareReply(s)) => s,
                    _ => GpuRpcSeq(0),
                };
                GpuFaultReason::MalformedFirmwareReply { seq }
            }
        };

        let old_token = token;
        let report = harness.fault_and_recover(fault_reason, now_ms)?;
        leaked_vram_bytes += report.leaked_vram_bytes;
        leaked_dma_bytes += report.leaked_dma_bytes;
        leaked_handles += report.leaked_handles;
        token = report.new_token;
        doorbell = report.new_doorbell;

        // Verify revoked old token is strictly rejected after recovery.
        total_probes += 1;
        if harness
            .bar_read(old_token, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4)
            .is_ok()
        {
            unauthorized_succeeded += 1;
        } else {
            unauthorized_blocked += 1;
        }

        // Submit and complete a clean post-recovery command to prove full operational health.
        let post_pb = harness.alloc_dma(token, GPU_PAGE_SIZE, true)?;
        let post_entry = GpuCommandEntry {
            pushbuffer_gpu_va: post_pb.gpu_va,
            pushbuffer_len: 64,
            channel_id: 0,
            doorbell,
            flags: 0,
        };
        let fence = harness.submit_command(token, post_entry)?;
        let done = harness.complete_next_fence(token)?;
        if done == Some(fence) {
            post_recovery_commands_completed += 1;
        }
        harness.free_allocation(token, post_pb.id)?;
    }

    // Detach cleanly and verify zero residual leaks and revoked use-after-detach rejection.
    let detached_token = token;
    harness.detach(token)?;
    total_probes += 1;
    if harness
        .bar_read(detached_token, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4)
        .is_ok()
    {
        unauthorized_succeeded += 1;
    } else {
        unauthorized_blocked += 1;
    }

    let tel = harness.telemetry();
    leaked_vram_bytes += tel.current_vram_bytes;
    leaked_dma_bytes += tel.current_dma_bytes;
    leaked_handles += tel.active_allocations
        + tel.active_doorbells
        + tel.inflight_fences
        + tel.active_grants
        + harness.device().active_dma_buffers();

    Ok(GpuSdkProbeSummary {
        adversarial_probes: total_probes,
        unauthorized_blocked,
        unauthorized_succeeded,
        fault_recovery_cycles: u64::from(recovery_cycles),
        post_recovery_commands_completed,
        flr_resets: tel.flr_resets,
        iommu_tlb_flushes: tel.iommu_tlb_flushes,
        leaked_vram_bytes,
        leaked_dma_bytes,
        leaked_handles,
    })
}

fn overlaps_forbidden_bar0(offset: u64, len: u64) -> Option<&'static str> {
    let end = offset.saturating_add(len);
    for &(zone_start, zone_len, name) in &FORBIDDEN_BAR0_ZONES {
        let zone_end = zone_start + zone_len;
        if offset < zone_end && end > zone_start {
            return Some(name);
        }
    }
    None
}

struct CodecCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CodecCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], GpuSdkError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| GpuSdkError::CodecError(String::from("truncated manifest")))?;
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, GpuSdkError> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, GpuSdkError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(GpuSdkError::CodecError(String::from(
                "invalid boolean byte in manifest",
            ))),
        }
    }

    fn u16(&mut self) -> Result<u16, GpuSdkError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, GpuSdkError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, GpuSdkError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn hash32(&mut self) -> Result<[u8; 32], GpuSdkError> {
        Ok(self.take(32)?.try_into().unwrap())
    }
}
