#![forbid(unsafe_code)]
//! Per-client GPU Xid/MMU fault containment, bounded submission watchdog, and sibling-preserving
//! channel-reset recovery built directly on [`crate::gpu_vas`].
//!
//! Pure `no_std + alloc` with `#![forbid(unsafe_code)]`:
//! - Classifies hardware GPU fault events (`Xid 13, 31, 32, 43, 45, 69, 79`) and watchdog timeouts
//!   into deterministic [`ContainmentAction`] decisions per [`GpuClientRole`].
//! - Isolates and tears down only the offending client's channel and virtual address space via
//!   two-phase TLB invalidation (`begin_destroy_vas` -> `confirm_tlb_invalidate`) while keeping
//!   healthy sibling clients (desktop compositor, Venus guests, native shaders, LLM compute) alive
//!   and uninterrupted.
//! - Enforces a per-client 3-strike sliding-window quarantine to stop respawn storms without ever
//!   poisoning unrelated clients.
//! - Tracks per-client in-flight submissions in fixed inline slots so the hot submit/completion
//!   path performs zero heap allocations, and records faults in a fixed-capacity ring ledger.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::gpu_vas::{
    GPU_MAX_CLIENT_VASES, GpuAccessKind, GpuClientId, GpuVasError, GpuVasId, GpuVasManager,
    TlbFlushReclaim, TlbInvalidateTicket,
};

/// Fixed ring capacity of [`FaultLedger`].
pub const MAX_FAULT_RECORDS: usize = 64;
/// Maximum concurrent GPU clients tracked simultaneously (matches `GPU_MAX_CLIENT_VASES`).
pub const MAX_TRACKED_CLIENTS: usize = GPU_MAX_CLIENT_VASES;
/// Fixed inline per-client in-flight submission capacity (zero allocation on hot path).
pub const MAX_INFLIGHT_PER_CLIENT: usize = 64;

/// Default strike threshold within [`DEFAULT_FAULT_WINDOW_NS`] before client quarantine.
pub const DEFAULT_QUARANTINE_STRIKES: u32 = 3;
/// Default sliding window for client strike accounting (60 seconds).
pub const DEFAULT_FAULT_WINDOW_NS: u64 = 60_000_000_000;
/// Default client quarantine cooldown duration (5 minutes).
pub const DEFAULT_QUARANTINE_COOLDOWN_NS: u64 = 300_000_000_000;

/// Default submission watchdog budget for [`GpuClientRole::DesktopCompositor`] (200 ms).
pub const DEADLINE_DESKTOP_COMPOSITOR_NS: u64 = 200_000_000;
/// Default submission watchdog budget for [`GpuClientRole::NativeShaderClient`] (250 ms).
pub const DEADLINE_NATIVE_SHADER_NS: u64 = 250_000_000;
/// Default submission watchdog budget for [`GpuClientRole::VenusGuest`] (250 ms).
pub const DEADLINE_VENUS_GUEST_NS: u64 = 250_000_000;
/// Default submission watchdog budget for [`GpuClientRole::LlmCompute`] (2,000 ms).
pub const DEADLINE_LLM_COMPUTE_NS: u64 = 2_000_000_000;

const STRIKE_RING_CAP: usize = 8;
const MAX_HISTORY_CLIENTS: usize = 256;

/// Monotonic non-zero identifier for an in-flight GPU submission fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubmissionId(pub u64);

impl SubmissionId {
    /// Returns the raw numeric submission identifier.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Hardware GPU engine associated with a fault or channel event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuEngine {
    /// Graphics / 3D / Compute engine (`GR`, e.g., `0xC597` / `0xC5C0`).
    Graphics,
    /// Asynchronous DMA copy engine (`CE`, e.g., `0xC5B5`).
    CopyEngine,
    /// Host GPFIFO / PBDMA front-end (`0xC46F`).
    HostFifo,
    /// Hardware video encode/decode engine (`NVENC` / `NVDEC`).
    VideoCodec,
    /// PCIe / host bus interface.
    Bus,
}

impl GpuEngine {
    /// Returns a stable lowercase identifier for diagnostics and JSON output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Graphics => "graphics",
            Self::CopyEngine => "copy_engine",
            Self::HostFifo => "host_fifo",
            Self::VideoCodec => "video_codec",
            Self::Bus => "bus",
        }
    }
}

/// Isolation and scheduling role of a GPU client.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuClientRole {
    /// Display-critical desktop compositor owning scanout surfaces.
    DesktopCompositor,
    /// Virtualized Venus Vulkan guest client.
    VenusGuest,
    /// Native Ring-3 shader / Cranpose application client.
    NativeShaderClient,
    /// Chunked compute / LLM inference client.
    LlmCompute,
}

impl GpuClientRole {
    /// Returns the default bounded submission watchdog deadline in nanoseconds.
    pub const fn default_deadline_ns(self) -> u64 {
        match self {
            Self::DesktopCompositor => DEADLINE_DESKTOP_COMPOSITOR_NS,
            Self::VenusGuest => DEADLINE_VENUS_GUEST_NS,
            Self::NativeShaderClient => DEADLINE_NATIVE_SHADER_NS,
            Self::LlmCompute => DEADLINE_LLM_COMPUTE_NS,
        }
    }

    /// Returns a stable lowercase identifier for diagnostics and JSON output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DesktopCompositor => "desktop_compositor",
            Self::VenusGuest => "venus_guest",
            Self::NativeShaderClient => "native_shader_client",
            Self::LlmCompute => "llm_compute",
        }
    }
}

/// Structured hardware Xid or submission-watchdog fault classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuFaultKind {
    /// Xid 13: Graphics / shader engine illegal instruction or trap exception.
    Xid13GraphicsException {
        /// Faulting GPU engine.
        engine: GpuEngine,
        /// Hardware exception status register value.
        detail: u32,
    },
    /// Xid 31: GPU MMU virtual address translation or permission fault.
    Xid31MmuPageFault {
        /// Faulting 49-bit GPU virtual address.
        faulting_va: u64,
        /// Access operation that triggered the MMU fault.
        access: GpuAccessKind,
        /// Engine that issued the faulting memory transaction.
        engine: GpuEngine,
    },
    /// Xid 32: Corrupted or invalid GPFIFO/pushbuffer command stream.
    Xid32CorruptedPushbuffer {
        /// Front-end engine reporting pushbuffer corruption.
        engine: GpuEngine,
        /// Hardware PBDMA/FIFO status word.
        detail: u32,
    },
    /// Xid 43: GPU channel stopped after an unrecoverable channel error.
    Xid43ChannelStopped {
        /// Engine whose channel stopped.
        engine: GpuEngine,
    },
    /// Xid 45: Preemptive channel cleanup notification emitted during teardown.
    Xid45PreemptiveCleanup {
        /// Engine undergoing preemptive cleanup.
        engine: GpuEngine,
    },
    /// Xid 69: Graphics class error / illegal method submission.
    Xid69ClassError {
        /// Engine reporting the class error.
        engine: GpuEngine,
        /// Hardware class identifier (`0xC597`, `0xC5C0`, `0xC5B5`, etc.).
        class_id: u32,
    },
    /// Xid 79: GPU has fallen off the PCIe bus (device-wide hardware loss).
    Xid79FallenOffBus {
        /// Optional PCI/bus status detail word.
        detail: u32,
    },
    /// Per-client submission exceeded its role-bounded watchdog deadline.
    SubmissionTimeout {
        /// Timed-out submission fence identifier.
        submission_id: SubmissionId,
        /// Elapsed time since submission in nanoseconds.
        elapsed_ns: u64,
        /// Enforced deadline budget in nanoseconds.
        deadline_ns: u64,
    },
}

impl GpuFaultKind {
    /// Decodes a raw hardware Xid number into a structured [`GpuFaultKind`].
    pub const fn from_raw_xid(
        xid: u32,
        engine: GpuEngine,
        faulting_va: u64,
        access: GpuAccessKind,
        detail: u32,
    ) -> Option<Self> {
        match xid {
            13 => Some(Self::Xid13GraphicsException { engine, detail }),
            31 => Some(Self::Xid31MmuPageFault {
                faulting_va,
                access,
                engine,
            }),
            32 => Some(Self::Xid32CorruptedPushbuffer { engine, detail }),
            43 => Some(Self::Xid43ChannelStopped { engine }),
            45 => Some(Self::Xid45PreemptiveCleanup { engine }),
            69 => Some(Self::Xid69ClassError {
                engine,
                class_id: detail,
            }),
            79 => Some(Self::Xid79FallenOffBus { detail }),
            _ => None,
        }
    }

    /// Returns the numeric NVIDIA Xid code when this fault originated from a hardware Xid.
    pub const fn xid_code(&self) -> Option<u32> {
        match self {
            Self::Xid13GraphicsException { .. } => Some(13),
            Self::Xid31MmuPageFault { .. } => Some(31),
            Self::Xid32CorruptedPushbuffer { .. } => Some(32),
            Self::Xid43ChannelStopped { .. } => Some(43),
            Self::Xid45PreemptiveCleanup { .. } => Some(45),
            Self::Xid69ClassError { .. } => Some(69),
            Self::Xid79FallenOffBus { .. } => Some(79),
            Self::SubmissionTimeout { .. } => None,
        }
    }

    /// Returns the faulting GPU virtual address for MMU page faults (`Xid 31`).
    pub const fn faulting_va(&self) -> Option<u64> {
        match self {
            Self::Xid31MmuPageFault { faulting_va, .. } => Some(*faulting_va),
            _ => None,
        }
    }

    /// Returns a stable human-readable fault label.
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Xid13GraphicsException { .. } => "xid13_graphics_exception",
            Self::Xid31MmuPageFault { .. } => "xid31_mmu_page_fault",
            Self::Xid32CorruptedPushbuffer { .. } => "xid32_corrupted_pushbuffer",
            Self::Xid43ChannelStopped { .. } => "xid43_channel_stopped",
            Self::Xid45PreemptiveCleanup { .. } => "xid45_preemptive_cleanup",
            Self::Xid69ClassError { .. } => "xid69_class_error",
            Self::Xid79FallenOffBus { .. } => "xid79_fallen_off_bus",
            Self::SubmissionTimeout { .. } => "submission_timeout",
        }
    }

    /// Returns `true` for bus-level hardware loss affecting the whole GPU device (`Xid 79`).
    pub const fn is_device_wide(&self) -> bool {
        matches!(self, Self::Xid79FallenOffBus { .. })
    }

    /// Returns `true` if this fault counts toward the offending client's quarantine strike budget.
    pub const fn counts_as_client_strike(&self) -> bool {
        // Xid 45 is a secondary cleanup notification and Xid 79 is a bus-level hardware loss;
        // neither should penalize a client's fault-strike counter.
        !matches!(
            self,
            Self::Xid45PreemptiveCleanup { .. } | Self::Xid79FallenOffBus { .. }
        )
    }
}

/// Deterministic containment decision computed for a GPU fault event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainmentAction {
    /// Terminate only the offending client's channel and VAS while preserving sibling clients and scanout.
    KillClientChannel {
        /// Offending client identifier.
        client_id: GpuClientId,
        /// Offending virtual address space identifier.
        vas_id: GpuVasId,
        /// Always `true`: healthy sibling clients continue uninterrupted.
        preserve_siblings: bool,
        /// Always `true`: display scanout / fallback framebuffer remains intact.
        preserve_scanout: bool,
    },
    /// Terminate the offending client's channel/VAS and quarantine the client from rapid respawn.
    QuarantineClient {
        /// Offending repeat-fault client identifier.
        client_id: GpuClientId,
        /// Offending virtual address space identifier.
        vas_id: GpuVasId,
        /// Sliding-window strike count that triggered quarantine.
        strike_count: u32,
        /// Monotonic timestamp (ns) when quarantine expires.
        quarantine_until_ns: u64,
        /// Always `true`: unrelated clients are never poisoned by this quarantine.
        preserve_siblings: bool,
    },
    /// Structured device-loss recovery for `Xid 79` (no Ring-0 panic; preserve display fallback).
    ResetDeviceAndPreserveFallback {
        /// Number of active client channels drained and scheduled for TLB-fenced teardown.
        affected_clients: usize,
        /// Always `true`: software/GOP display fallback remains live during bus recovery.
        fallback_display_active: bool,
    },
}

impl ContainmentAction {
    /// Returns a stable lowercase label for diagnostics and JSON serialization.
    pub const fn label(&self) -> &'static str {
        match self {
            Self::KillClientChannel { .. } => "kill_client_channel",
            Self::QuarantineClient { .. } => "quarantine_client",
            Self::ResetDeviceAndPreserveFallback { .. } => "reset_device_and_preserve_fallback",
        }
    }
}

/// Configuration for [`GpuFaultController`] quarantine thresholds and per-role watchdog budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultRecoveryConfig {
    /// Strikes inside [`Self::fault_window_ns`] that trigger client quarantine (1..=8).
    pub quarantine_strikes: u32,
    /// Sliding strike window duration in nanoseconds.
    pub fault_window_ns: u64,
    /// Quarantine cooldown duration in nanoseconds.
    pub quarantine_cooldown_ns: u64,
    /// Maximum concurrent in-flight submissions per client (`1..=MAX_INFLIGHT_PER_CLIENT`).
    pub max_inflight_per_client: usize,
    /// Maximum submission deadline for [`GpuClientRole::DesktopCompositor`] (ns).
    pub compositor_deadline_ns: u64,
    /// Maximum submission deadline for [`GpuClientRole::NativeShaderClient`] (ns).
    pub shader_deadline_ns: u64,
    /// Maximum submission deadline for [`GpuClientRole::VenusGuest`] (ns).
    pub venus_deadline_ns: u64,
    /// Maximum submission deadline for [`GpuClientRole::LlmCompute`] (ns).
    pub llm_compute_deadline_ns: u64,
}

impl Default for FaultRecoveryConfig {
    fn default() -> Self {
        Self {
            quarantine_strikes: DEFAULT_QUARANTINE_STRIKES,
            fault_window_ns: DEFAULT_FAULT_WINDOW_NS,
            quarantine_cooldown_ns: DEFAULT_QUARANTINE_COOLDOWN_NS,
            max_inflight_per_client: MAX_INFLIGHT_PER_CLIENT,
            compositor_deadline_ns: DEADLINE_DESKTOP_COMPOSITOR_NS,
            shader_deadline_ns: DEADLINE_NATIVE_SHADER_NS,
            venus_deadline_ns: DEADLINE_VENUS_GUEST_NS,
            llm_compute_deadline_ns: DEADLINE_LLM_COMPUTE_NS,
        }
    }
}

impl FaultRecoveryConfig {
    /// Returns the maximum permitted watchdog deadline (ns) for `role`.
    pub const fn deadline_for_role(&self, role: GpuClientRole) -> u64 {
        match role {
            GpuClientRole::DesktopCompositor => self.compositor_deadline_ns,
            GpuClientRole::NativeShaderClient => self.shader_deadline_ns,
            GpuClientRole::VenusGuest => self.venus_deadline_ns,
            GpuClientRole::LlmCompute => self.llm_compute_deadline_ns,
        }
    }

    /// Validates configuration invariants fail-closed.
    pub fn validate(&self) -> Result<(), FaultRecoveryError> {
        if self.quarantine_strikes == 0 || (self.quarantine_strikes as usize) > STRIKE_RING_CAP {
            return Err(FaultRecoveryError::InvalidConfig(
                "quarantine_strikes must be in 1..=8",
            ));
        }
        if self.fault_window_ns == 0 || self.quarantine_cooldown_ns == 0 {
            return Err(FaultRecoveryError::InvalidConfig(
                "fault_window_ns and quarantine_cooldown_ns must be non-zero",
            ));
        }
        if self.max_inflight_per_client == 0
            || self.max_inflight_per_client > MAX_INFLIGHT_PER_CLIENT
        {
            return Err(FaultRecoveryError::InvalidConfig(
                "max_inflight_per_client must be in 1..=MAX_INFLIGHT_PER_CLIENT",
            ));
        }
        if self.compositor_deadline_ns == 0
            || self.shader_deadline_ns == 0
            || self.venus_deadline_ns == 0
            || self.llm_compute_deadline_ns == 0
        {
            return Err(FaultRecoveryError::InvalidConfig(
                "all role watchdog deadlines must be non-zero",
            ));
        }
        Ok(())
    }
}

/// Fail-closed error returned by [`GpuFaultController`] operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FaultRecoveryError {
    /// Configuration parameters violate bounds.
    InvalidConfig(&'static str),
    /// Device is currently in bus-loss recovery after `Xid 79`.
    DeviceLost,
    /// Target client is quarantined after repeated faults (unrelated clients remain unaffected).
    ClientQuarantined {
        /// Quarantined client identifier.
        client_id: GpuClientId,
        /// Monotonic timestamp (ns) when quarantine expires.
        quarantine_until_ns: u64,
        /// Recent strike count that caused quarantine.
        strike_count: u32,
    },
    /// Client already has an active registered channel.
    ClientAlreadyRegistered(GpuClientId),
    /// Referenced client does not have an active channel.
    UnknownClient(GpuClientId),
    /// Referenced submission fence is not in flight on `client_id`.
    UnknownSubmission {
        /// Submitting client identifier.
        client_id: GpuClientId,
        /// Missing submission fence identifier.
        submission_id: SubmissionId,
    },
    /// Client reached its bounded concurrent in-flight submission limit.
    InflightLimitReached {
        /// Client identifier.
        client_id: GpuClientId,
        /// Configured concurrent limit.
        limit: usize,
    },
    /// Controller reached its bounded concurrent tracked client limit.
    MaxClientsReached {
        /// Configured limit.
        limit: usize,
    },
    /// Requested deadline exceeded the strict role watchdog cap.
    DeadlineExceedsRoleBudget {
        /// Requested deadline in nanoseconds.
        requested_ns: u64,
        /// Maximum allowed deadline for this client role in nanoseconds.
        max_ns: u64,
    },
    /// Underlying GPU virtual address space confinement or TLB invalidation error.
    VasError(GpuVasError),
}

impl From<GpuVasError> for FaultRecoveryError {
    fn from(err: GpuVasError) -> Self {
        Self::VasError(err)
    }
}

impl fmt::Display for FaultRecoveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Immutable audit entry recorded in [`FaultLedger`] for each containment event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultRecord {
    /// Monotonic fault sequence number (starts at 1).
    pub seq: u64,
    /// Timestamp (ns) when containment ran.
    pub timestamp_ns: u64,
    /// Offending client (`None` for bus-wide `Xid 79`).
    pub client_id: Option<GpuClientId>,
    /// Offending client VAS (`None` for bus-wide `Xid 79`).
    pub vas_id: Option<GpuVasId>,
    /// Role of the offending client (`None` for bus-wide `Xid 79`).
    pub role: Option<GpuClientRole>,
    /// Classified hardware Xid or watchdog timeout fault.
    pub fault: GpuFaultKind,
    /// Containment action taken.
    pub action: ContainmentAction,
    /// Two-phase TLB invalidation ticket associated with VAS teardown, if applicable.
    pub tlb_ticket: Option<TlbInvalidateTicket>,
    /// Physical VRAM/sysmem bytes reclaimed once TLB invalidation completes.
    pub reclaimed_phys_bytes: u64,
    /// Virtual address bytes reclaimed once TLB invalidation completes.
    pub reclaimed_va_bytes: u64,
    /// Root PDB pages reclaimed once TLB invalidation completes.
    pub reclaimed_pdbs: u32,
    /// Healthy sibling client channels preserved untouched by this fault.
    pub siblings_preserved: usize,
}

/// Fixed-capacity ring ledger recording the most recent [`MAX_FAULT_RECORDS`] GPU fault events.
#[derive(Clone, Debug)]
pub struct FaultLedger {
    entries: [Option<FaultRecord>; MAX_FAULT_RECORDS],
    write_idx: usize,
    len: usize,
    next_seq: u64,
    total_recorded: u64,
}

impl Default for FaultLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl FaultLedger {
    /// Creates an empty fixed-capacity fault ring ledger.
    pub const fn new() -> Self {
        Self {
            entries: [None; MAX_FAULT_RECORDS],
            write_idx: 0,
            len: 0,
            next_seq: 1,
            total_recorded: 0,
        }
    }

    /// Returns the number of records currently retained in the ring (`<= MAX_FAULT_RECORDS`).
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no fault records have been logged.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns total fault events logged over the lifetime of the ledger (including evicted entries).
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Populates `out` with retained records in chronological order (0 heap allocs when reused).
    pub fn chronological_into(&self, out: &mut Vec<FaultRecord>) {
        out.clear();
        let start = if self.len < MAX_FAULT_RECORDS {
            0
        } else {
            self.write_idx
        };
        for offset in 0..self.len {
            let idx = (start + offset) % MAX_FAULT_RECORDS;
            if let Some(rec) = self.entries[idx] {
                out.push(rec);
            }
        }
    }

    /// Returns retained records in chronological order (oldest to newest).
    pub fn chronological(&self) -> Vec<FaultRecord> {
        let mut out = Vec::with_capacity(self.len);
        self.chronological_into(&mut out);
        out
    }

    fn iter_chronological(&self) -> impl Iterator<Item = &FaultRecord> {
        let start = if self.len < MAX_FAULT_RECORDS {
            0
        } else {
            self.write_idx
        };
        let len = self.len;
        (0..len)
            .filter_map(move |offset| self.entries[(start + offset) % MAX_FAULT_RECORDS].as_ref())
    }

    fn push(&mut self, mut record: FaultRecord) -> FaultRecord {
        record.seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.entries[self.write_idx] = Some(record);
        self.write_idx = (self.write_idx + 1) % MAX_FAULT_RECORDS;
        if self.len < MAX_FAULT_RECORDS {
            self.len += 1;
        }
        self.total_recorded = self.total_recorded.saturating_add(1);
        record
    }

    fn get_by_seq(&self, seq: u64) -> Option<FaultRecord> {
        if self.len == 0 {
            return None;
        }
        let start = if self.len < MAX_FAULT_RECORDS {
            0
        } else {
            self.write_idx
        };
        if let Some(first) = self.entries[start]
            && let Some(delta) = seq.checked_sub(first.seq)
            && (delta as usize) < self.len
        {
            let idx = (start + delta as usize) % MAX_FAULT_RECORDS;
            if let Some(rec) = self.entries[idx]
                && rec.seq == seq
            {
                return Some(rec);
            }
        }
        self.iter_chronological().find(|r| r.seq == seq).copied()
    }

    fn backfill_reclaim(&mut self, seq: u64, phys_bytes: u64, va_bytes: u64, pdbs: u32) {
        if self.len == 0 {
            return;
        }
        let start = if self.len < MAX_FAULT_RECORDS {
            0
        } else {
            self.write_idx
        };
        if let Some(first) = self.entries[start]
            && let Some(delta) = seq.checked_sub(first.seq)
            && (delta as usize) < self.len
        {
            let idx = (start + delta as usize) % MAX_FAULT_RECORDS;
            if let Some(rec) = self.entries[idx].as_mut()
                && rec.seq == seq
            {
                rec.reclaimed_phys_bytes = rec.reclaimed_phys_bytes.saturating_add(phys_bytes);
                rec.reclaimed_va_bytes = rec.reclaimed_va_bytes.saturating_add(va_bytes);
                rec.reclaimed_pdbs = rec.reclaimed_pdbs.saturating_add(pdbs);
                return;
            }
        }
        for slot in &mut self.entries {
            if let Some(rec) = slot.as_mut()
                && rec.seq == seq
            {
                rec.reclaimed_phys_bytes = rec.reclaimed_phys_bytes.saturating_add(phys_bytes);
                rec.reclaimed_va_bytes = rec.reclaimed_va_bytes.saturating_add(va_bytes);
                rec.reclaimed_pdbs = rec.reclaimed_pdbs.saturating_add(pdbs);
                return;
            }
        }
    }
}

/// Detailed result returned when a GPU fault or watchdog timeout is contained.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultOutcome {
    /// Ledger entry capturing the fault and containment decision.
    pub record: FaultRecord,
    /// Two-phase TLB invalidation ticket(s) that must be confirmed after hardware PDB flush.
    pub pending_tlb_tickets: Vec<TlbInvalidateTicket>,
    /// Populated when TLB invalidation has already been confirmed synchronously.
    pub reclaimed: Option<TlbFlushReclaim>,
    /// Number of in-flight submissions aborted on the terminated channel(s).
    pub aborted_submissions: usize,
    /// Number of healthy sibling channels left running untouched.
    pub siblings_preserved: usize,
}

/// Summary returned after device-wide `Xid 79` TLB reclamation and bus reset recovery completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceResetReclaim {
    /// Number of client VAS TLB tickets confirmed during reset.
    pub confirmed_tickets: usize,
    /// Total physical VRAM/sysmem bytes reclaimed.
    pub reclaimed_phys_bytes: u64,
    /// Total virtual address bytes reclaimed.
    pub reclaimed_va_bytes: u64,
    /// Total root PDB pages returned to the pool.
    pub reclaimed_pdbs: u32,
}

/// Read-only diagnostic snapshot of [`GpuFaultController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultControllerSummary {
    /// `true` while recovering from bus-level `Xid 79`.
    pub device_lost: bool,
    /// `true` when display fallback scanout is armed.
    pub fallback_display_active: bool,
    /// Currently active non-faulted client channels.
    pub active_clients: usize,
    /// Distinct clients currently inside an active quarantine cooldown at `now_ns`.
    pub quarantined_clients: usize,
    /// Pending two-phase TLB invalidation tickets awaiting hardware flush confirmation.
    pub pending_tlb_reclaims: usize,
    /// Total faults handled across the controller's lifetime.
    pub total_faults: u64,
    /// Total per-client channel kills executed.
    pub total_kills: u64,
    /// Total client quarantines triggered.
    pub total_quarantines: u64,
    /// Total submission watchdog timeouts preempted.
    pub total_watchdog_timeouts: u64,
    /// Total device-wide `Xid 79` resets handled.
    pub total_device_resets: u64,
    /// Total healthy submissions completed across all clients.
    pub total_completed_submissions: u64,
    /// Total in-flight submissions aborted due to faults or timeouts.
    pub total_aborted_submissions: u64,
    /// Total physical VRAM/sysmem bytes reclaimed via confirmed TLB invalidations.
    pub total_reclaimed_phys_bytes: u64,
    /// Total virtual address bytes reclaimed via confirmed TLB invalidations.
    pub total_reclaimed_va_bytes: u64,
    /// Total root PDB pages reclaimed via confirmed TLB invalidations.
    pub total_reclaimed_pdbs: u64,
    /// Current retained entries in the fixed-capacity ring ledger.
    pub ledger_len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InflightSubmission {
    id: SubmissionId,
    submitted_at_ns: u64,
    deadline_at_ns: u64,
}

impl InflightSubmission {
    const EMPTY: Self = Self {
        id: SubmissionId(0),
        submitted_at_ns: 0,
        deadline_at_ns: 0,
    };
}

struct ActiveChannel {
    vas_id: GpuVasId,
    role: GpuClientRole,
    inflight: [InflightSubmission; MAX_INFLIGHT_PER_CLIENT],
    inflight_count: usize,
    earliest_deadline_ns: u64,
    completed_submissions: u64,
}

impl ActiveChannel {
    fn new(vas_id: GpuVasId, role: GpuClientRole) -> Self {
        Self {
            vas_id,
            role,
            inflight: [InflightSubmission::EMPTY; MAX_INFLIGHT_PER_CLIENT],
            inflight_count: 0,
            earliest_deadline_ns: u64::MAX,
            completed_submissions: 0,
        }
    }

    #[inline]
    fn push_submission(&mut self, sub: InflightSubmission, limit: usize) -> bool {
        if self.inflight_count >= limit || self.inflight_count >= MAX_INFLIGHT_PER_CLIENT {
            return false;
        }
        self.inflight[self.inflight_count] = sub;
        self.inflight_count += 1;
        if sub.deadline_at_ns < self.earliest_deadline_ns {
            self.earliest_deadline_ns = sub.deadline_at_ns;
        }
        true
    }

    fn complete_submission(&mut self, id: SubmissionId) -> bool {
        let len = self.inflight_count;
        let Some(idx) = self.inflight[..len].iter().position(|sub| sub.id == id) else {
            return false;
        };
        let dead = self.inflight[idx].deadline_at_ns;
        let last = len - 1;
        self.inflight[idx] = self.inflight[last];
        self.inflight_count = last;
        self.completed_submissions = self.completed_submissions.saturating_add(1);
        if last == 0 {
            self.earliest_deadline_ns = u64::MAX;
        } else if dead == self.earliest_deadline_ns {
            let mut min_deadline = u64::MAX;
            for sub in &self.inflight[..last] {
                if sub.deadline_at_ns < min_deadline {
                    min_deadline = sub.deadline_at_ns;
                }
            }
            self.earliest_deadline_ns = min_deadline;
        }
        true
    }

    #[inline]
    fn earliest_expired(&self, now_ns: u64) -> Option<InflightSubmission> {
        let len = self.inflight_count;
        if len == 0 || now_ns < self.earliest_deadline_ns {
            return None;
        }
        let mut expired: Option<InflightSubmission> = None;
        for &sub in &self.inflight[..len] {
            if now_ns >= sub.deadline_at_ns
                && expired.is_none_or(|best| {
                    (sub.deadline_at_ns, sub.id.0) < (best.deadline_at_ns, best.id.0)
                })
            {
                expired = Some(sub);
            }
        }
        expired
    }
}

#[derive(Clone, Copy, Debug)]
struct ClientFaultHistory {
    strikes: [u64; STRIKE_RING_CAP],
    strike_len: usize,
    last_activity_ns: u64,
    quarantined_until_ns: Option<u64>,
}

impl ClientFaultHistory {
    const fn new(now_ns: u64) -> Self {
        Self {
            strikes: [0; STRIKE_RING_CAP],
            strike_len: 0,
            last_activity_ns: now_ns,
            quarantined_until_ns: None,
        }
    }

    fn active_strike_count(&self, now_ns: u64, window_ns: u64) -> u32 {
        let mut count = 0u32;
        for &ts in self.strikes.iter().take(self.strike_len) {
            if now_ns.saturating_sub(ts) <= window_ns {
                count += 1;
            }
        }
        count
    }

    fn record_strike(&mut self, now_ns: u64, window_ns: u64) -> u32 {
        // Compact out-of-window strikes in-place so the fixed inline ring stays dense.
        let mut kept = 0usize;
        for i in 0..self.strike_len {
            let ts = self.strikes[i];
            if now_ns.saturating_sub(ts) <= window_ns {
                self.strikes[kept] = ts;
                kept += 1;
            }
        }
        if kept == STRIKE_RING_CAP {
            self.strikes.copy_within(1..STRIKE_RING_CAP, 0);
            kept = STRIKE_RING_CAP - 1;
        }
        self.strikes[kept] = now_ns;
        self.strike_len = kept + 1;
        self.last_activity_ns = now_ns;
        self.strike_len as u32
    }

    fn is_quarantined(&self, now_ns: u64) -> bool {
        self.quarantined_until_ns
            .is_some_and(|until| now_ns < until)
    }
}

/// Per-client GPU fault containment controller, bounded submission watchdog, and audit ledger.
pub struct GpuFaultController {
    config: FaultRecoveryConfig,
    next_submission_id: u64,
    device_lost: bool,
    fallback_display_active: bool,
    channel_index: Vec<(GpuClientId, usize)>,
    channel_slots: Vec<ActiveChannel>,
    channel_free: Vec<usize>,
    history_index: Vec<(GpuClientId, usize)>,
    history_slots: Vec<ClientFaultHistory>,
    history_free: Vec<usize>,
    pending_reclaims: Vec<(TlbInvalidateTicket, u64)>,
    pending_device_tickets: Vec<TlbInvalidateTicket>,
    watchdog_scratch: Vec<(GpuClientId, InflightSubmission)>,
    ledger: FaultLedger,
    total_faults: u64,
    total_kills: u64,
    total_quarantines: u64,
    total_watchdog_timeouts: u64,
    total_device_resets: u64,
    total_completed_submissions: u64,
    total_aborted_submissions: u64,
    total_reclaimed_phys_bytes: u64,
    total_reclaimed_va_bytes: u64,
    total_reclaimed_pdbs: u64,
}

impl Default for GpuFaultController {
    fn default() -> Self {
        Self::new(FaultRecoveryConfig::default()).expect("default FaultRecoveryConfig is valid")
    }
}

impl GpuFaultController {
    /// Creates a new fault controller with validated watchdog and quarantine policies.
    pub fn new(config: FaultRecoveryConfig) -> Result<Self, FaultRecoveryError> {
        config.validate()?;
        Ok(Self {
            config,
            next_submission_id: 1,
            device_lost: false,
            fallback_display_active: false,
            channel_index: Vec::new(),
            channel_slots: Vec::new(),
            channel_free: Vec::new(),
            history_index: Vec::new(),
            history_slots: Vec::new(),
            history_free: Vec::new(),
            pending_reclaims: Vec::new(),
            pending_device_tickets: Vec::new(),
            watchdog_scratch: Vec::new(),
            ledger: FaultLedger::new(),
            total_faults: 0,
            total_kills: 0,
            total_quarantines: 0,
            total_watchdog_timeouts: 0,
            total_device_resets: 0,
            total_completed_submissions: 0,
            total_aborted_submissions: 0,
            total_reclaimed_phys_bytes: 0,
            total_reclaimed_va_bytes: 0,
            total_reclaimed_pdbs: 0,
        })
    }

    #[inline]
    fn channel_pos(&self, cid: GpuClientId) -> Option<usize> {
        if self.channel_index.len() <= 8 {
            for (pos, &(id, _)) in self.channel_index.iter().enumerate() {
                if id == cid {
                    return Some(pos);
                }
            }
            return None;
        }
        self.channel_index
            .binary_search_by_key(&cid, |&(id, _)| id)
            .ok()
    }

    #[inline]
    fn channel_ref(&self, cid: GpuClientId) -> Option<&ActiveChannel> {
        self.channel_pos(cid)
            .map(|pos| &self.channel_slots[self.channel_index[pos].1])
    }

    #[inline]
    fn channel_mut(&mut self, cid: GpuClientId) -> Option<&mut ActiveChannel> {
        self.channel_pos(cid).map(|pos| {
            let slot = self.channel_index[pos].1;
            &mut self.channel_slots[slot]
        })
    }

    fn insert_channel_at(&mut self, pos: usize, cid: GpuClientId, ch: ActiveChannel) {
        let slot = if let Some(free_slot) = self.channel_free.pop() {
            self.channel_slots[free_slot] = ch;
            free_slot
        } else {
            let s = self.channel_slots.len();
            self.channel_slots.push(ch);
            s
        };
        self.channel_index.insert(pos, (cid, slot));
    }

    fn remove_channel_at(&mut self, pos: usize) -> (GpuVasId, GpuClientRole, usize) {
        let (_, slot) = self.channel_index.remove(pos);
        let ch = &mut self.channel_slots[slot];
        let meta = (ch.vas_id, ch.role, ch.inflight_count);
        ch.inflight_count = 0;
        self.channel_free.push(slot);
        meta
    }

    fn remove_channel_meta(
        &mut self,
        cid: GpuClientId,
    ) -> Option<(GpuVasId, GpuClientRole, usize)> {
        let pos = self.channel_pos(cid)?;
        Some(self.remove_channel_at(pos))
    }

    #[inline]
    fn history_ref(&self, cid: GpuClientId) -> Option<&ClientFaultHistory> {
        if self.history_index.is_empty() {
            return None;
        }
        if self.history_index.len() <= 8 {
            for &(id, slot) in &self.history_index {
                if id == cid {
                    return Some(&self.history_slots[slot]);
                }
            }
            return None;
        }
        self.history_index
            .binary_search_by_key(&cid, |&(id, _)| id)
            .ok()
            .map(|pos| &self.history_slots[self.history_index[pos].1])
    }

    fn history_or_insert_mut(&mut self, cid: GpuClientId, now_ns: u64) -> &mut ClientFaultHistory {
        let slot = match self.history_index.binary_search_by_key(&cid, |&(id, _)| id) {
            Ok(pos) => self.history_index[pos].1,
            Err(pos) => {
                let s = if let Some(free_slot) = self.history_free.pop() {
                    self.history_slots[free_slot] = ClientFaultHistory::new(now_ns);
                    free_slot
                } else {
                    let s = self.history_slots.len();
                    self.history_slots.push(ClientFaultHistory::new(now_ns));
                    s
                };
                self.history_index.insert(pos, (cid, s));
                s
            }
        };
        &mut self.history_slots[slot]
    }

    fn remove_history(&mut self, cid: GpuClientId) {
        if let Ok(pos) = self.history_index.binary_search_by_key(&cid, |&(id, _)| id) {
            let (_, slot) = self.history_index.remove(pos);
            self.history_free.push(slot);
        }
    }

    fn insert_pending_reclaim(&mut self, ticket: TlbInvalidateTicket, seq: u64) {
        match self
            .pending_reclaims
            .binary_search_by_key(&ticket, |&(t, _)| t)
        {
            Ok(pos) => self.pending_reclaims[pos].1 = seq,
            Err(pos) => self.pending_reclaims.insert(pos, (ticket, seq)),
        }
    }

    fn remove_pending_reclaim(&mut self, ticket: TlbInvalidateTicket) -> Option<u64> {
        let pos = self
            .pending_reclaims
            .binary_search_by_key(&ticket, |&(t, _)| t)
            .ok()?;
        Some(self.pending_reclaims.remove(pos).1)
    }

    /// Returns the active [`FaultRecoveryConfig`].
    pub const fn config(&self) -> FaultRecoveryConfig {
        self.config
    }

    /// Returns `true` while the GPU is in structured device-loss recovery after `Xid 79`.
    pub const fn is_device_lost(&self) -> bool {
        self.device_lost
    }

    /// Returns `true` if `client_id` currently has an active channel registered.
    pub fn is_client_active(&self, client_id: GpuClientId) -> bool {
        self.channel_ref(client_id).is_some()
    }

    /// Returns the number of currently in-flight submissions on `client_id`, if active.
    pub fn inflight_count(&self, client_id: GpuClientId) -> Option<usize> {
        self.channel_ref(client_id).map(|c| c.inflight_count)
    }

    /// Returns completed submissions for an active client.
    pub fn client_completed_submissions(&self, client_id: GpuClientId) -> Option<u64> {
        self.channel_ref(client_id).map(|c| c.completed_submissions)
    }

    /// Returns `true` if `client_id` is currently quarantined at `now_ns`.
    pub fn is_quarantined(&self, client_id: GpuClientId, now_ns: u64) -> bool {
        self.history_ref(client_id)
            .is_some_and(|h| h.is_quarantined(now_ns))
    }

    /// Explicitly clears quarantine and strike history for `client_id` (e.g., after driver upgrade).
    pub fn clear_quarantine(&mut self, client_id: GpuClientId) {
        self.remove_history(client_id);
    }

    /// Returns a reference to the fixed-capacity fault ring ledger.
    pub const fn ledger(&self) -> &FaultLedger {
        &self.ledger
    }

    /// Registers an isolated client channel bound to `vas_id` and `role`.
    ///
    /// Rejects quarantined clients without affecting unrelated clients.
    pub fn register_client(
        &mut self,
        client_id: GpuClientId,
        vas_id: GpuVasId,
        role: GpuClientRole,
        now_ns: u64,
    ) -> Result<(), FaultRecoveryError> {
        if self.device_lost {
            return Err(FaultRecoveryError::DeviceLost);
        }
        if let Some(hist) = self.history_ref(client_id)
            && let Some(until) = hist.quarantined_until_ns
            && now_ns < until
        {
            return Err(FaultRecoveryError::ClientQuarantined {
                client_id,
                quarantine_until_ns: until,
                strike_count: hist.active_strike_count(now_ns, self.config.fault_window_ns),
            });
        }
        let insert_pos = match self
            .channel_index
            .binary_search_by_key(&client_id, |&(id, _)| id)
        {
            Ok(_) => return Err(FaultRecoveryError::ClientAlreadyRegistered(client_id)),
            Err(pos) => pos,
        };
        if self.channel_index.len() >= MAX_TRACKED_CLIENTS {
            return Err(FaultRecoveryError::MaxClientsReached {
                limit: MAX_TRACKED_CLIENTS,
            });
        }
        self.insert_channel_at(insert_pos, client_id, ActiveChannel::new(vas_id, role));
        Ok(())
    }

    /// Unregisters a client channel during clean non-fault shutdown.
    pub fn unregister_client(&mut self, client_id: GpuClientId) -> Result<(), FaultRecoveryError> {
        self.remove_channel_meta(client_id)
            .map(|_| ())
            .ok_or(FaultRecoveryError::UnknownClient(client_id))
    }

    /// Validates all GPU VA accesses in `accesses` against `client_id`'s isolated VAS and arms a
    /// role-bounded submission watchdog slot (zero heap allocation).
    pub fn submit(
        &mut self,
        vas_mgr: &mut GpuVasManager,
        client_id: GpuClientId,
        accesses: &[(u64, u64, GpuAccessKind)],
        now_ns: u64,
        requested_deadline_ns: Option<u64>,
    ) -> Result<SubmissionId, FaultRecoveryError> {
        if self.device_lost {
            return Err(FaultRecoveryError::DeviceLost);
        }
        if let Some(hist) = self.history_ref(client_id)
            && let Some(until) = hist.quarantined_until_ns
            && now_ns < until
        {
            return Err(FaultRecoveryError::ClientQuarantined {
                client_id,
                quarantine_until_ns: until,
                strike_count: hist.active_strike_count(now_ns, self.config.fault_window_ns),
            });
        }

        let (channel_slot, vas_id, max_deadline) = {
            let pos = self
                .channel_pos(client_id)
                .ok_or(FaultRecoveryError::UnknownClient(client_id))?;
            let slot = self.channel_index[pos].1;
            let ch = &self.channel_slots[slot];
            if ch.inflight_count >= self.config.max_inflight_per_client {
                return Err(FaultRecoveryError::InflightLimitReached {
                    client_id,
                    limit: self.config.max_inflight_per_client,
                });
            }
            (slot, ch.vas_id, self.config.deadline_for_role(ch.role))
        };

        let deadline_ns = match requested_deadline_ns {
            Some(0) => {
                return Err(FaultRecoveryError::InvalidConfig(
                    "submission deadline must be non-zero",
                ));
            }
            Some(req) if req > max_deadline => {
                return Err(FaultRecoveryError::DeadlineExceedsRoleBudget {
                    requested_ns: req,
                    max_ns: max_deadline,
                });
            }
            Some(req) => req,
            None => max_deadline,
        };

        // Fail-closed VAS confinement validation before admitting submission onto hardware.
        let _pdb = vas_mgr.validate_submission(vas_id, accesses)?;

        let id = SubmissionId(self.next_submission_id);
        self.next_submission_id = self.next_submission_id.saturating_add(1);
        let sub = InflightSubmission {
            id,
            submitted_at_ns: now_ns,
            deadline_at_ns: now_ns.saturating_add(deadline_ns),
        };
        let limit = self.config.max_inflight_per_client;
        let ch = &mut self.channel_slots[channel_slot];
        if !ch.push_submission(sub, limit) {
            return Err(FaultRecoveryError::InflightLimitReached { client_id, limit });
        }
        Ok(id)
    }

    /// Marks an in-flight submission fence completed (hot path: strictly zero heap allocation).
    pub fn complete_submission(
        &mut self,
        client_id: GpuClientId,
        submission_id: SubmissionId,
    ) -> Result<(), FaultRecoveryError> {
        let ch = self
            .channel_mut(client_id)
            .ok_or(FaultRecoveryError::UnknownClient(client_id))?;
        if !ch.complete_submission(submission_id) {
            return Err(FaultRecoveryError::UnknownSubmission {
                client_id,
                submission_id,
            });
        }
        self.total_completed_submissions = self.total_completed_submissions.saturating_add(1);
        Ok(())
    }

    /// Deterministically computes the [`ContainmentAction`] for a fault without mutating state.
    pub fn classify_action(
        &self,
        client_id: Option<GpuClientId>,
        vas_id: Option<GpuVasId>,
        fault: GpuFaultKind,
        now_ns: u64,
    ) -> Result<ContainmentAction, FaultRecoveryError> {
        if fault.is_device_wide() {
            return Ok(ContainmentAction::ResetDeviceAndPreserveFallback {
                affected_clients: self.channel_index.len(),
                fallback_display_active: true,
            });
        }
        let cid = client_id.ok_or(FaultRecoveryError::InvalidConfig(
            "per-client fault requires a client_id",
        ))?;
        let vid = match vas_id {
            Some(v) => v,
            None => {
                self.channel_ref(cid)
                    .ok_or(FaultRecoveryError::UnknownClient(cid))?
                    .vas_id
            }
        };
        let existing_strikes = self.history_ref(cid).map_or(0, |h| {
            h.active_strike_count(now_ns, self.config.fault_window_ns)
        });
        let next_strikes = if fault.counts_as_client_strike() {
            existing_strikes.saturating_add(1)
        } else {
            existing_strikes
        };
        if fault.counts_as_client_strike() && next_strikes >= self.config.quarantine_strikes {
            Ok(ContainmentAction::QuarantineClient {
                client_id: cid,
                vas_id: vid,
                strike_count: next_strikes,
                quarantine_until_ns: now_ns.saturating_add(self.config.quarantine_cooldown_ns),
                preserve_siblings: true,
            })
        } else {
            Ok(ContainmentAction::KillClientChannel {
                client_id: cid,
                vas_id: vid,
                preserve_siblings: true,
                preserve_scanout: true,
            })
        }
    }

    /// Phase 1 of two-phase fault containment: isolates and removes only the faulting client's
    /// channel, triggers [`GpuVasManager::begin_destroy_vas`] to quarantine its VRAM/PDB until
    /// hardware TLB invalidation completes, and preserves all healthy sibling clients.
    pub fn handle_fault_begin(
        &mut self,
        vas_mgr: &mut GpuVasManager,
        client_id: Option<GpuClientId>,
        fault: GpuFaultKind,
        now_ns: u64,
    ) -> Result<FaultOutcome, FaultRecoveryError> {
        if fault.is_device_wide() {
            return self.handle_device_loss_begin(vas_mgr, fault, now_ns);
        }

        let cid = client_id.ok_or(FaultRecoveryError::InvalidConfig(
            "per-client fault requires a client_id",
        ))?;
        let ch_pos = self
            .channel_pos(cid)
            .ok_or(FaultRecoveryError::UnknownClient(cid))?;
        let vas_id = self.channel_slots[self.channel_index[ch_pos].1].vas_id;
        // Initiate two-phase VAS teardown before mutating channel or strike state so a failed
        // VAS lookup leaves the controller completely untouched for retry.
        let ticket = vas_mgr.begin_destroy_vas(vas_id)?;
        let (ch_vas_id, ch_role, aborted_submissions) = self.remove_channel_at(ch_pos);
        let siblings_preserved = self.channel_index.len();
        self.total_aborted_submissions = self
            .total_aborted_submissions
            .saturating_add(aborted_submissions as u64);

        let action = if fault.counts_as_client_strike() {
            self.evict_expired_history_if_full(now_ns);
            let window_ns = self.config.fault_window_ns;
            let q_strikes = self.config.quarantine_strikes;
            let cooldown_ns = self.config.quarantine_cooldown_ns;
            let hist = self.history_or_insert_mut(cid, now_ns);
            let strikes = hist.record_strike(now_ns, window_ns);
            if strikes >= q_strikes {
                let until = now_ns.saturating_add(cooldown_ns);
                hist.quarantined_until_ns = Some(until);
                self.total_quarantines = self.total_quarantines.saturating_add(1);
                ContainmentAction::QuarantineClient {
                    client_id: cid,
                    vas_id: ch_vas_id,
                    strike_count: strikes,
                    quarantine_until_ns: until,
                    preserve_siblings: true,
                }
            } else {
                ContainmentAction::KillClientChannel {
                    client_id: cid,
                    vas_id: ch_vas_id,
                    preserve_siblings: true,
                    preserve_scanout: true,
                }
            }
        } else {
            ContainmentAction::KillClientChannel {
                client_id: cid,
                vas_id: ch_vas_id,
                preserve_siblings: true,
                preserve_scanout: true,
            }
        };

        self.total_faults = self.total_faults.saturating_add(1);
        self.total_kills = self.total_kills.saturating_add(1);
        if matches!(fault, GpuFaultKind::SubmissionTimeout { .. }) {
            self.total_watchdog_timeouts = self.total_watchdog_timeouts.saturating_add(1);
        }

        let record = self.ledger.push(FaultRecord {
            seq: 0,
            timestamp_ns: now_ns,
            client_id: Some(cid),
            vas_id: Some(ch_vas_id),
            role: Some(ch_role),
            fault,
            action,
            tlb_ticket: Some(ticket),
            reclaimed_phys_bytes: 0,
            reclaimed_va_bytes: 0,
            reclaimed_pdbs: 0,
            siblings_preserved,
        });
        self.insert_pending_reclaim(ticket, record.seq);

        Ok(FaultOutcome {
            record,
            pending_tlb_tickets: alloc::vec![ticket],
            reclaimed: None,
            aborted_submissions,
            siblings_preserved,
        })
    }

    fn handle_device_loss_begin(
        &mut self,
        vas_mgr: &mut GpuVasManager,
        fault: GpuFaultKind,
        now_ns: u64,
    ) -> Result<FaultOutcome, FaultRecoveryError> {
        self.device_lost = true;
        self.fallback_display_active = true;

        let affected_clients = self.channel_index.len();
        let mut aborted_submissions = 0usize;
        let mut tickets = Vec::with_capacity(affected_clients);

        for &(_, slot) in &self.channel_index {
            let ch = &mut self.channel_slots[slot];
            aborted_submissions += ch.inflight_count;
            ch.inflight_count = 0;
            if let Ok(ticket) = vas_mgr.begin_destroy_vas(ch.vas_id) {
                tickets.push(ticket);
            }
            self.channel_free.push(slot);
        }
        self.channel_index.clear();
        self.total_aborted_submissions = self
            .total_aborted_submissions
            .saturating_add(aborted_submissions as u64);
        self.total_faults = self.total_faults.saturating_add(1);
        self.total_device_resets = self.total_device_resets.saturating_add(1);

        let action = ContainmentAction::ResetDeviceAndPreserveFallback {
            affected_clients,
            fallback_display_active: true,
        };
        let record = self.ledger.push(FaultRecord {
            seq: 0,
            timestamp_ns: now_ns,
            client_id: None,
            vas_id: None,
            role: None,
            fault,
            action,
            tlb_ticket: tickets.first().copied(),
            reclaimed_phys_bytes: 0,
            reclaimed_va_bytes: 0,
            reclaimed_pdbs: 0,
            siblings_preserved: 0,
        });
        for &t in &tickets {
            self.insert_pending_reclaim(t, record.seq);
            self.pending_device_tickets.push(t);
        }

        Ok(FaultOutcome {
            record,
            pending_tlb_tickets: tickets,
            reclaimed: None,
            aborted_submissions,
            siblings_preserved: 0,
        })
    }

    /// Phase 2 of two-phase fault containment: confirms hardware TLB invalidation for `ticket`,
    /// releasing the terminated client's physical VRAM/sysmem and root PDB for safe reuse.
    pub fn confirm_fault_tlb_invalidate(
        &mut self,
        vas_mgr: &mut GpuVasManager,
        ticket: TlbInvalidateTicket,
    ) -> Result<TlbFlushReclaim, FaultRecoveryError> {
        let reclaim = vas_mgr.confirm_tlb_invalidate(ticket)?;
        let pdbs = u32::from(reclaim.reclaimed_pdb);
        self.total_reclaimed_phys_bytes = self
            .total_reclaimed_phys_bytes
            .saturating_add(reclaim.reclaimed_phys_bytes);
        self.total_reclaimed_va_bytes = self
            .total_reclaimed_va_bytes
            .saturating_add(reclaim.reclaimed_va_bytes);
        self.total_reclaimed_pdbs = self.total_reclaimed_pdbs.saturating_add(u64::from(pdbs));
        if let Some(seq) = self.remove_pending_reclaim(ticket) {
            self.ledger.backfill_reclaim(
                seq,
                reclaim.reclaimed_phys_bytes,
                reclaim.reclaimed_va_bytes,
                pdbs,
            );
        }
        self.pending_device_tickets.retain(|&t| t != ticket);
        Ok(reclaim)
    }

    /// Completes bus-loss recovery after `Xid 79`: confirms all pending device-loss TLB tickets
    /// and re-enables new client channel registration.
    pub fn confirm_device_reset(
        &mut self,
        vas_mgr: &mut GpuVasManager,
    ) -> Result<DeviceResetReclaim, FaultRecoveryError> {
        let mut out = DeviceResetReclaim {
            confirmed_tickets: 0,
            reclaimed_phys_bytes: 0,
            reclaimed_va_bytes: 0,
            reclaimed_pdbs: 0,
        };
        // Each successful confirmation removes its own ticket; an error leaves the remaining
        // tickets queued for retry before the device reopens.
        while let Some(ticket) = self.pending_device_tickets.first().copied() {
            let r = self.confirm_fault_tlb_invalidate(vas_mgr, ticket)?;
            out.confirmed_tickets += 1;
            out.reclaimed_phys_bytes = out
                .reclaimed_phys_bytes
                .saturating_add(r.reclaimed_phys_bytes);
            out.reclaimed_va_bytes = out.reclaimed_va_bytes.saturating_add(r.reclaimed_va_bytes);
            out.reclaimed_pdbs = out
                .reclaimed_pdbs
                .saturating_add(u32::from(r.reclaimed_pdb));
        }
        self.device_lost = false;
        self.fallback_display_active = false;
        Ok(out)
    }

    /// Executes Phase 1 and Phase 2 synchronously for callers that perform hardware PDB TLB flush
    /// inline with fault handling.
    pub fn handle_fault_and_confirm(
        &mut self,
        vas_mgr: &mut GpuVasManager,
        client_id: Option<GpuClientId>,
        fault: GpuFaultKind,
        now_ns: u64,
    ) -> Result<FaultOutcome, FaultRecoveryError> {
        let mut outcome = self.handle_fault_begin(vas_mgr, client_id, fault, now_ns)?;
        if fault.is_device_wide() {
            let _ = self.confirm_device_reset(vas_mgr)?;
            outcome.pending_tlb_tickets.clear();
            if let Some(updated) = self.ledger.get_by_seq(outcome.record.seq) {
                outcome.record = updated;
            }
            return Ok(outcome);
        }
        if let Some(ticket) = outcome.pending_tlb_tickets.first().copied() {
            let reclaim = self.confirm_fault_tlb_invalidate(vas_mgr, ticket)?;
            outcome.reclaimed = Some(reclaim);
            outcome.pending_tlb_tickets.clear();
            outcome.record.reclaimed_phys_bytes = reclaim.reclaimed_phys_bytes;
            outcome.record.reclaimed_va_bytes = reclaim.reclaimed_va_bytes;
            outcome.record.reclaimed_pdbs = u32::from(reclaim.reclaimed_pdb);
        }
        Ok(outcome)
    }

    /// Polls all active channels deterministically for expired submission deadlines, appending any
    /// fault outcomes into `out` after clearing it (zero heap allocation when zero clients expire).
    pub fn poll_watchdog_into(
        &mut self,
        vas_mgr: &mut GpuVasManager,
        now_ns: u64,
        out: &mut Vec<FaultOutcome>,
    ) {
        out.clear();
        self.watchdog_scratch.clear();
        let mut first_expired: Option<(GpuClientId, InflightSubmission)> = None;
        for &(cid, slot) in &self.channel_index {
            let ch = &self.channel_slots[slot];
            if let Some(sub) = ch.earliest_expired(now_ns) {
                if first_expired.is_none() {
                    first_expired = Some((cid, sub));
                } else {
                    self.watchdog_scratch.push((cid, sub));
                }
            }
        }
        let Some((first_cid, first_sub)) = first_expired else {
            return;
        };
        self.push_watchdog_timeout(vas_mgr, first_cid, first_sub, now_ns, out);
        for idx in 0..self.watchdog_scratch.len() {
            let (cid, sub) = self.watchdog_scratch[idx];
            self.push_watchdog_timeout(vas_mgr, cid, sub, now_ns, out);
        }
    }

    fn push_watchdog_timeout(
        &mut self,
        vas_mgr: &mut GpuVasManager,
        cid: GpuClientId,
        sub: InflightSubmission,
        now_ns: u64,
        out: &mut Vec<FaultOutcome>,
    ) {
        let fault = GpuFaultKind::SubmissionTimeout {
            submission_id: sub.id,
            elapsed_ns: now_ns.saturating_sub(sub.submitted_at_ns),
            deadline_ns: sub.deadline_at_ns.saturating_sub(sub.submitted_at_ns),
        };
        if let Ok(outcome) = self.handle_fault_begin(vas_mgr, Some(cid), fault, now_ns) {
            out.push(outcome);
        }
    }

    /// Polls all active channels deterministically for expired submission deadlines, initiating
    /// Phase-1 preemption and VAS teardown only on timed-out clients while preserving siblings.
    pub fn poll_watchdog(&mut self, vas_mgr: &mut GpuVasManager, now_ns: u64) -> Vec<FaultOutcome> {
        let mut outcomes = Vec::new();
        self.poll_watchdog_into(vas_mgr, now_ns, &mut outcomes);
        outcomes
    }

    /// Polls the watchdog and confirms hardware TLB invalidation for every preempted client.
    pub fn poll_watchdog_and_confirm(
        &mut self,
        vas_mgr: &mut GpuVasManager,
        now_ns: u64,
    ) -> Vec<FaultOutcome> {
        let mut outcomes = self.poll_watchdog(vas_mgr, now_ns);
        for outcome in &mut outcomes {
            if let Some(ticket) = outcome.pending_tlb_tickets.first().copied()
                && let Ok(reclaim) = self.confirm_fault_tlb_invalidate(vas_mgr, ticket)
            {
                outcome.reclaimed = Some(reclaim);
                outcome.pending_tlb_tickets.clear();
                outcome.record.reclaimed_phys_bytes = reclaim.reclaimed_phys_bytes;
                outcome.record.reclaimed_va_bytes = reclaim.reclaimed_va_bytes;
                outcome.record.reclaimed_pdbs = u32::from(reclaim.reclaimed_pdb);
            }
        }
        outcomes
    }

    /// Returns a deterministic diagnostic summary at `now_ns`.
    pub fn summary(&self, now_ns: u64) -> FaultControllerSummary {
        let quarantined_clients = self
            .history_index
            .iter()
            .filter(|&&(_, slot)| self.history_slots[slot].is_quarantined(now_ns))
            .count();
        FaultControllerSummary {
            device_lost: self.device_lost,
            fallback_display_active: self.fallback_display_active,
            active_clients: self.channel_index.len(),
            quarantined_clients,
            pending_tlb_reclaims: self.pending_reclaims.len(),
            total_faults: self.total_faults,
            total_kills: self.total_kills,
            total_quarantines: self.total_quarantines,
            total_watchdog_timeouts: self.total_watchdog_timeouts,
            total_device_resets: self.total_device_resets,
            total_completed_submissions: self.total_completed_submissions,
            total_aborted_submissions: self.total_aborted_submissions,
            total_reclaimed_phys_bytes: self.total_reclaimed_phys_bytes,
            total_reclaimed_va_bytes: self.total_reclaimed_va_bytes,
            total_reclaimed_pdbs: self.total_reclaimed_pdbs,
            ledger_len: self.ledger.len(),
        }
    }

    /// Renders a structured read-only JSON status document into `out` after clearing it (0 steady-state allocations).
    pub fn write_status_json(&self, now_ns: u64, out: &mut String) {
        let s = self.summary(now_ns);
        out.clear();
        let want = 512 + self.ledger.len() * 256;
        if out.capacity() < want {
            out.reserve(want);
        }
        out.push_str("{\"ok\":true,\"device_lost\":");
        push_bool_str(out, s.device_lost);
        out.push_str(",\"fallback_display_active\":");
        push_bool_str(out, s.fallback_display_active);
        out.push_str(",\"active_clients\":");
        push_u64_str(out, s.active_clients as u64);
        out.push_str(",\"quarantined_clients\":");
        push_u64_str(out, s.quarantined_clients as u64);
        out.push_str(",\"pending_tlb_reclaims\":");
        push_u64_str(out, s.pending_tlb_reclaims as u64);
        out.push_str(",\"total_faults\":");
        push_u64_str(out, s.total_faults);
        out.push_str(",\"total_kills\":");
        push_u64_str(out, s.total_kills);
        out.push_str(",\"total_quarantines\":");
        push_u64_str(out, s.total_quarantines);
        out.push_str(",\"total_watchdog_timeouts\":");
        push_u64_str(out, s.total_watchdog_timeouts);
        out.push_str(",\"total_device_resets\":");
        push_u64_str(out, s.total_device_resets);
        out.push_str(",\"total_completed_submissions\":");
        push_u64_str(out, s.total_completed_submissions);
        out.push_str(",\"total_aborted_submissions\":");
        push_u64_str(out, s.total_aborted_submissions);
        out.push_str(",\"total_reclaimed_phys_bytes\":");
        push_u64_str(out, s.total_reclaimed_phys_bytes);
        out.push_str(",\"total_reclaimed_va_bytes\":");
        push_u64_str(out, s.total_reclaimed_va_bytes);
        out.push_str(",\"total_reclaimed_pdbs\":");
        push_u64_str(out, s.total_reclaimed_pdbs);
        out.push_str(",\"watchdog_budgets_ms\":{\"desktop_compositor\":");
        push_u64_str(out, self.config.compositor_deadline_ns / 1_000_000);
        out.push_str(",\"native_shader\":");
        push_u64_str(out, self.config.shader_deadline_ns / 1_000_000);
        out.push_str(",\"venus_guest\":");
        push_u64_str(out, self.config.venus_deadline_ns / 1_000_000);
        out.push_str(",\"llm_compute\":");
        push_u64_str(out, self.config.llm_compute_deadline_ns / 1_000_000);
        out.push_str("},\"quarantine_policy\":{\"strikes\":");
        push_u64_str(out, u64::from(self.config.quarantine_strikes));
        out.push_str(",\"window_ms\":");
        push_u64_str(out, self.config.fault_window_ns / 1_000_000);
        out.push_str(",\"cooldown_ms\":");
        push_u64_str(out, self.config.quarantine_cooldown_ns / 1_000_000);
        out.push_str("},\"ledger_capacity\":");
        push_u64_str(out, MAX_FAULT_RECORDS as u64);
        out.push_str(",\"ledger_len\":");
        push_u64_str(out, s.ledger_len as u64);
        out.push_str(",\"recent_faults\":[");

        for (idx, rec) in self.ledger.iter_chronological().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"seq\":");
            push_u64_str(out, rec.seq);
            out.push_str(",\"timestamp_ns\":");
            push_u64_str(out, rec.timestamp_ns);
            out.push_str(",\"client_id\":");
            match rec.client_id {
                Some(c) => push_u64_str(out, c.0),
                None => out.push_str("null"),
            }
            out.push_str(",\"vas_id\":");
            match rec.vas_id {
                Some(v) => push_u64_str(out, v.0),
                None => out.push_str("null"),
            }
            out.push_str(",\"role\":");
            match rec.role {
                Some(r) => {
                    out.push('"');
                    out.push_str(r.as_str());
                    out.push('"');
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"xid\":");
            match rec.fault.xid_code() {
                Some(code) => push_u64_str(out, u64::from(code)),
                None => out.push_str("null"),
            }
            out.push_str(",\"fault\":\"");
            out.push_str(rec.fault.label());
            out.push_str("\",\"faulting_va\":");
            match rec.fault.faulting_va() {
                Some(va) => {
                    out.push('"');
                    push_hex_u64_prefixed(out, va);
                    out.push('"');
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"action\":\"");
            out.push_str(rec.action.label());
            out.push_str("\",\"reclaimed_phys_bytes\":");
            push_u64_str(out, rec.reclaimed_phys_bytes);
            out.push_str(",\"reclaimed_va_bytes\":");
            push_u64_str(out, rec.reclaimed_va_bytes);
            out.push_str(",\"reclaimed_pdbs\":");
            push_u64_str(out, u64::from(rec.reclaimed_pdbs));
            out.push_str(",\"siblings_preserved\":");
            push_u64_str(out, rec.siblings_preserved as u64);
            out.push('}');
        }
        out.push_str("]}\n");
    }

    /// Renders a structured read-only JSON status document for kernel diagnostics endpoints.
    pub fn status_json(&self, now_ns: u64) -> String {
        let mut out = String::with_capacity(512 + self.ledger.len() * 256);
        self.write_status_json(now_ns, &mut out);
        out
    }

    fn evict_expired_history_if_full(&mut self, now_ns: u64) {
        if self.history_index.len() < MAX_HISTORY_CLIENTS {
            return;
        }
        // Prefer evicting an unquarantined client whose fault window has expired, falling back to
        // the oldest unquarantined client so bounded memory never drops an active quarantine.
        let expired_victim = self
            .history_index
            .iter()
            .filter(|&&(_, slot)| {
                let h = &self.history_slots[slot];
                !h.is_quarantined(now_ns)
                    && h.active_strike_count(now_ns, self.config.fault_window_ns) == 0
            })
            .min_by_key(|&&(_, slot)| self.history_slots[slot].last_activity_ns)
            .map(|&(cid, _)| cid);
        let victim = expired_victim.or_else(|| {
            self.history_index
                .iter()
                .filter(|&&(_, slot)| !self.history_slots[slot].is_quarantined(now_ns))
                .min_by_key(|&&(_, slot)| self.history_slots[slot].last_activity_ns)
                .map(|&(cid, _)| cid)
        });
        if let Some(cid) = victim {
            self.remove_history(cid);
        }
    }
}

fn push_bool_str(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

fn push_u64_str(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_hex_u64_prefixed(out: &mut String, mut v: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 18];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = HEX[(v & 0x0F) as usize];
        v >>= 4;
        if v == 0 {
            break;
        }
    }
    buf[i - 1] = b'x';
    buf[i - 2] = b'0';
    if let Ok(s) = core::str::from_utf8(&buf[i - 2..]) {
        out.push_str(s);
    }
}
