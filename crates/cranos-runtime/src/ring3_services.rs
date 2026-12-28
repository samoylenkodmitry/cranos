//! Isolated Ring-3 core service contracts, bounded chunked GPU submission scheduler,
//! restart/backoff supervisor, typed wire codecs, and strict-`W^X` ELF64 service binaries
//! for HTTP request parsing, Xapian search ranking, and Qwen inference dispatch (#2).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::driver_sdk::{
    DRV_OP_PCI_MMIO_READ, DRV_OP_REG_READ, DRV_OP_SVC_POLL_REQ, DRV_OP_SVC_REPLY,
    PCI_MMIO_REQ_WIRE_LEN,
};
use crate::driver_service::{SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN};
use crate::kernel_gpu_vulkan_livewin_hotpath::{push_bool, push_hex_u64_0x16, write_u64_dec_into};
use crate::worker::{
    COMPACT_SERVICE_STACK_LEN, EACCES, EINVAL, MAX_SPAWN_DEPTH, O_CREAT, O_WRONLY, SYS_DRV_OP,
    SYS_OPEN, WORKER_IMAGE_START, WORKER_PAGE,
};

/// Maximum raw HTTP header bytes accepted by the Ring-3 HTTP parser service per request.
pub const RING3_HTTP_MAX_HDR_BYTES: usize = 4000;
/// Maximum Xapian query bytes accepted by the Ring-3 Xapian service per request.
pub const RING3_XAPIAN_MAX_QUERY_BYTES: usize = 256;
/// Maximum candidate documents sent per Ring-3 Xapian bounded read-only IPC window.
pub const RING3_XAPIAN_MAX_DOCS: usize = 48;
/// Maximum top-K results returned by one Ring-3 Xapian query.
pub const RING3_XAPIAN_MAX_LIMIT: usize = 16;
/// Maximum logits evaluated in one Ring-3 Qwen greedy argmax IPC call.
pub const RING3_QWEN_MAX_LOGITS: usize = 512;
/// Maximum chunks produced in one Ring-3 Qwen chunk-plan IPC call.
pub const RING3_QWEN_MAX_CHUNKS: usize = 128;
/// Hard upper ceiling on total work units accepted for a single bounded GPU submission.
pub const GPU_CHUNK_MAX_TOTAL_WORK_UNITS: u32 = 4096;
/// Hard upper ceiling on work units per single bounded GPU chunk.
pub const GPU_CHUNK_HARD_MAX_UNITS_PER_CHUNK: u32 = 32;
/// Default bounded chunk size in work units (tokens / QMD batch steps).
pub const GPU_CHUNK_DEFAULT_MAX_UNITS: u32 = 8;
/// Default compositor-safe chunk deadline in microseconds (8 ms).
pub const GPU_CHUNK_DEFAULT_DEADLINE_US: u64 = 8_000;
/// Minimum allowed chunk deadline in microseconds (1 ms).
pub const GPU_CHUNK_MIN_DEADLINE_US: u64 = 1_000;
/// Maximum allowed chunk deadline in microseconds (32 ms).
pub const GPU_CHUNK_MAX_DEADLINE_US: u64 = 32_000;
/// Maximum QMD operations permitted in one Ring-0 `nvgpu_exec` model chain submission.
pub const NVGPU_MAX_BOUNDED_QMD_CHAIN: u32 = 256;
/// Maximum concurrent tracked chunked GPU submission jobs.
pub const GPU_CHUNK_MAX_ACTIVE_JOBS: usize = 8;
/// Spawn depth passed to all Ring-3 core services so `SYS_SPAWN_WAIT` fails closed with `-ELOOP`.
pub const RING3_CORE_NO_SPAWN_DEPTH: u8 = MAX_SPAWN_DEPTH - 1;
/// Base restart backoff in nanoseconds (50 ms) after an unexpected Ring-3 service fault.
pub const CORE_SERVICE_BACKOFF_BASE_NS: u64 = 50_000_000;
/// Maximum restart backoff in nanoseconds (1 s).
pub const CORE_SERVICE_BACKOFF_MAX_NS: u64 = 1_000_000_000;

/// Wire opcode: parse and validate an untrusted HTTP request header in Ring 3.
pub const OP_HTTP_PARSE: u8 = 0x01;
/// Wire opcode: tokenize query and rank bounded read-only Xapian candidates in Ring 3.
pub const OP_XAPIAN_RANK: u8 = 0x02;
/// Wire opcode: split Qwen GPU inference work into bounded deadline-paced chunks in Ring 3.
pub const OP_QWEN_PLAN_CHUNKS: u8 = 0x03;
/// Wire opcode: run greedy argmax token selection over quantized logits in Ring 3.
pub const OP_QWEN_ARGMAX: u8 = 0x04;
/// Wire opcode: rogue Ring-3 Qwen probe returning an unchunked oversized chunk for Ring-0 rejection.
pub const OP_QWEN_ROGUE_UNCHUNKED: u8 = 0x05;
/// Wire opcode: inject a Ring-3 null-pointer dereference (`#PF`, vector 14).
pub const OP_FAULT_PF: u8 = 0xF1;
/// Wire opcode: inject a Ring-3 illegal instruction (`ud2`, `#UD`, vector 6).
pub const OP_FAULT_UD: u8 = 0xF2;
/// Wire opcode: inject a Ring-3 privileged `cli` (`#GP`, vector 13, proves hardware CPL=3).
pub const OP_FAULT_GP: u8 = 0xF3;
/// Wire opcode: inject an infinite loop preempted by the LAPIC timer (`0x40`).
pub const OP_FAULT_LOOP: u8 = 0xF4;
/// Wire opcode: probe forbidden hardware `SYS_DRV_OP` access (must return `-EACCES`).
pub const OP_PROBE_FORBIDDEN_DRV: u8 = 0xF5;
/// Wire opcode: probe forbidden writable `SYS_OPEN` inside a read-only service (must return `-EACCES`).
pub const OP_PROBE_READONLY_WRITE: u8 = 0xF6;

/// The three core subsystems isolated from Ring 0 into dedicated Ring-3 service processes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreRing3ServiceKind {
    /// Untrusted HTTP request parser and framing/path-traversal validator.
    Http,
    /// Offline Xapian Glass search query tokenizer and bounded read-only top-K ranker.
    Xapian,
    /// Qwen inference chunk planner and token sampler backed by bounded Ring-0 GPU dispatch.
    Qwen,
}

impl CoreRing3ServiceKind {
    /// All three Ring-3 core services in canonical boot order.
    pub const ALL: [Self; 3] = [Self::Http, Self::Xapian, Self::Qwen];

    /// Stable machine-readable service identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Xapian => "xapian",
            Self::Qwen => "qwen",
        }
    }

    /// Stable 0..3 dense array index.
    pub const fn index(self) -> usize {
        match self {
            Self::Http => 0,
            Self::Xapian => 1,
            Self::Qwen => 2,
        }
    }

    /// Parses a service name from JSON or HTTP routes.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "http" => Some(Self::Http),
            "xapian" => Some(Self::Xapian),
            "qwen" => Some(Self::Qwen),
            _ => None,
        }
    }

    /// Default isolation resource budget for this Ring-3 core service.
    pub const fn default_budget(self) -> CoreServiceBudget {
        match self {
            Self::Http => CoreServiceBudget {
                memory_limit: 16 << 20,
                stack_len: COMPACT_SERVICE_STACK_LEN,
                max_request_bytes: RING3_HTTP_MAX_HDR_BYTES,
                slice_ms: 5,
                timeout_ns: 250_000_000,
                max_restarts: 8,
                readonly_workspace: true,
            },
            Self::Xapian => CoreServiceBudget {
                memory_limit: 32 << 20,
                stack_len: COMPACT_SERVICE_STACK_LEN,
                max_request_bytes: SVC_MAX_PAYLOAD_LEN,
                slice_ms: 10,
                timeout_ns: 1_000_000_000,
                max_restarts: 8,
                readonly_workspace: true,
            },
            Self::Qwen => CoreServiceBudget {
                memory_limit: 64 << 20,
                stack_len: COMPACT_SERVICE_STACK_LEN,
                max_request_bytes: SVC_MAX_PAYLOAD_LEN,
                slice_ms: 8,
                timeout_ns: 2_000_000_000,
                max_restarts: 8,
                readonly_workspace: true,
            },
        }
    }
}

/// Hard resource and isolation ceilings enforced on a Ring-3 core service process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreServiceBudget {
    pub memory_limit: usize,
    pub stack_len: usize,
    pub max_request_bytes: usize,
    pub slice_ms: u64,
    pub timeout_ns: u64,
    pub max_restarts: u32,
    pub readonly_workspace: bool,
}

/// Fault or security containment scenario injected into a Ring-3 service during verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ring3FaultInjection {
    None,
    PageFaultNull,
    IllegalInstructionUd2,
    GeneralProtectionCli,
    InfiniteLoopTimeout,
    OversizedPayload,
    ForbiddenDrvOp,
    ReadonlyWriteProbe,
    RogueUnchunked,
}

impl Ring3FaultInjection {
    /// Parses a test/probe fault tag from JSON request fields.
    pub fn parse(tag: &str) -> Option<Self> {
        match tag {
            "" | "none" => Some(Self::None),
            "pf" | "page_fault" => Some(Self::PageFaultNull),
            "ud" | "ud2" => Some(Self::IllegalInstructionUd2),
            "gp" | "cli" => Some(Self::GeneralProtectionCli),
            "timeout" | "loop" => Some(Self::InfiniteLoopTimeout),
            "oversized" => Some(Self::OversizedPayload),
            "forbidden_drv" | "forbidden_mmio" => Some(Self::ForbiddenDrvOp),
            "readonly_write" => Some(Self::ReadonlyWriteProbe),
            "rogue_unchunked" => Some(Self::RogueUnchunked),
            _ => None,
        }
    }

    /// Expected hardware trap vector for genuine Ring-3 fault traps (`None` for non-fault probes).
    pub const fn expected_vector(self) -> Option<u64> {
        match self {
            Self::PageFaultNull => Some(14),
            Self::IllegalInstructionUd2 => Some(6),
            Self::GeneralProtectionCli => Some(13),
            Self::InfiniteLoopTimeout => Some(0x40),
            _ => None,
        }
    }

    /// Wire opcode emitted to the Ring-3 service ELF for this probe.
    pub const fn wire_op(self) -> Option<u8> {
        match self {
            Self::PageFaultNull => Some(OP_FAULT_PF),
            Self::IllegalInstructionUd2 => Some(OP_FAULT_UD),
            Self::GeneralProtectionCli => Some(OP_FAULT_GP),
            Self::InfiniteLoopTimeout => Some(OP_FAULT_LOOP),
            Self::ForbiddenDrvOp => Some(OP_PROBE_FORBIDDEN_DRV),
            Self::ReadonlyWriteProbe => Some(OP_PROBE_READONLY_WRITE),
            Self::RogueUnchunked => Some(OP_QWEN_ROGUE_UNCHUNKED),
            Self::None | Self::OversizedPayload => None,
        }
    }
}

/// Lifecycle state of a Ring-3 core service supervisor entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceHealthState {
    Stopped,
    Running { instance_id: u64 },
    Backoff { next_restart_ns: u64 },
    CircuitOpen,
}

impl ServiceHealthState {
    /// Stable lowercase state label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stopped => "stopped",
            Self::Running { .. } => "running",
            Self::Backoff { .. } => "backoff",
            Self::CircuitOpen => "circuit_open",
        }
    }
}

/// Action returned by [`CoreServiceRestartSupervisor::on_fault`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestartDecision {
    ScheduleRestart { backoff_ns: u64, attempt: u32 },
    TripCircuitBreaker { total_faults: u64 },
}

/// Deterministic fault-isolation and restart/circuit-breaker tracker for one Ring-3 core service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreServiceRestartSupervisor {
    pub kind: CoreRing3ServiceKind,
    pub state: ServiceHealthState,
    pub max_consecutive_faults: u32,
    pub consecutive_faults: u32,
    pub instance_id: u64,
    pub requests_served: u64,
    pub faults_trapped: u64,
    pub timeouts_trapped: u64,
    pub oversized_rejected: u64,
    pub unauthorized_denied: u64,
    pub restarts_completed: u64,
    pub last_fault_vector: Option<u64>,
    pub last_fault_rip: u64,
    pub leaked_bytes_total: u64,
    pub active_grants_after_last_teardown: usize,
    pub cpl_verified: bool,
    pub last_cr3: u64,
    pub last_cpu_ns: u64,
    pub peak_bytes: usize,
}

impl CoreServiceRestartSupervisor {
    /// Creates a new stopped supervisor entry for `kind`.
    pub const fn new(kind: CoreRing3ServiceKind) -> Self {
        let budget = kind.default_budget();
        Self {
            kind,
            state: ServiceHealthState::Stopped,
            max_consecutive_faults: budget.max_restarts,
            consecutive_faults: 0,
            instance_id: 0,
            requests_served: 0,
            faults_trapped: 0,
            timeouts_trapped: 0,
            oversized_rejected: 0,
            unauthorized_denied: 0,
            restarts_completed: 0,
            last_fault_vector: None,
            last_fault_rip: 0,
            leaked_bytes_total: 0,
            active_grants_after_last_teardown: 0,
            cpl_verified: false,
            last_cr3: 0,
            last_cpu_ns: 0,
            peak_bytes: 0,
        }
    }

    /// Records a newly spawned Ring-3 instance with its hardware `CR3` root address.
    pub fn on_started(&mut self, instance_id: u64, cr3: u64, is_restart: bool) {
        self.instance_id = instance_id;
        self.last_cr3 = cr3;
        self.state = ServiceHealthState::Running { instance_id };
        if is_restart {
            self.restarts_completed = self.restarts_completed.saturating_add(1);
        }
    }

    /// Records clean request execution inside CPL=3, resetting any consecutive fault streak.
    pub fn on_request_ok(&mut self, cpl: u16, cpu_ns: u64, peak_bytes: usize) {
        self.requests_served = self.requests_served.saturating_add(1);
        self.consecutive_faults = 0;
        if cpl == 3 {
            self.cpl_verified = true;
        }
        self.last_cpu_ns = cpu_ns;
        if peak_bytes > self.peak_bytes {
            self.peak_bytes = peak_bytes;
        }
    }

    /// Records a clean stop and teardown leak/grant verification.
    pub fn on_stopped(&mut self, leaked_bytes: usize, active_grants_after: usize) {
        self.leaked_bytes_total = self.leaked_bytes_total.saturating_add(leaked_bytes as u64);
        self.active_grants_after_last_teardown = active_grants_after;
        self.state = ServiceHealthState::Stopped;
    }

    /// Records a Ring-3 hardware fault or LAPIC timeout and computes deterministic restart backoff.
    pub fn on_fault(
        &mut self,
        now_ns: u64,
        vector: u64,
        rip: u64,
        leaked_bytes: usize,
        active_grants_after: usize,
    ) -> RestartDecision {
        self.leaked_bytes_total = self.leaked_bytes_total.saturating_add(leaked_bytes as u64);
        self.active_grants_after_last_teardown = active_grants_after;
        self.last_fault_vector = Some(vector);
        self.last_fault_rip = rip;
        if vector == 0x40 {
            self.timeouts_trapped = self.timeouts_trapped.saturating_add(1);
        } else {
            self.faults_trapped = self.faults_trapped.saturating_add(1);
        }
        self.consecutive_faults = self.consecutive_faults.saturating_add(1);
        if self.consecutive_faults > self.max_consecutive_faults {
            self.state = ServiceHealthState::CircuitOpen;
            return RestartDecision::TripCircuitBreaker {
                total_faults: self.faults_trapped.saturating_add(self.timeouts_trapped),
            };
        }
        let shift = self.consecutive_faults.saturating_sub(1).min(5);
        let backoff = CORE_SERVICE_BACKOFF_BASE_NS
            .saturating_mul(1u64 << shift)
            .min(CORE_SERVICE_BACKOFF_MAX_NS);
        self.state = ServiceHealthState::Backoff {
            next_restart_ns: now_ns.saturating_add(backoff),
        };
        RestartDecision::ScheduleRestart {
            backoff_ns: backoff,
            attempt: self.consecutive_faults,
        }
    }

    /// Returns `true` if a restart is permitted at `now_ns`.
    pub const fn can_restart_at(&self, now_ns: u64) -> bool {
        match self.state {
            ServiceHealthState::Backoff { next_restart_ns } => now_ns >= next_restart_ns,
            ServiceHealthState::Stopped => true,
            ServiceHealthState::Running { .. } | ServiceHealthState::CircuitOpen => false,
        }
    }

    /// Manually resets a tripped circuit breaker back to `Stopped` so operators can recover.
    pub fn reset_circuit(&mut self) {
        self.consecutive_faults = 0;
        self.state = ServiceHealthState::Stopped;
    }

    /// Records a fail-closed rejection of an oversized payload before Ring-3 execution.
    pub fn record_oversized_rejected(&mut self) {
        self.oversized_rejected = self.oversized_rejected.saturating_add(1);
    }

    /// Records a fail-closed denial of an unauthorized syscall/capability probe.
    pub fn record_unauthorized_denied(&mut self) {
        self.unauthorized_denied = self.unauthorized_denied.saturating_add(1);
    }
}

// ============================================================================
// Bounded, Chunked GPU Submission Scheduler & Preemption Arbiter
// ============================================================================

/// Policy governing bounded, chunked GPU submissions from Qwen inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuChunkPolicy {
    pub max_work_units_per_chunk: u32,
    pub max_chunk_deadline_us: u64,
    pub max_total_work_units: u32,
    pub max_inflight_chunks: u16,
    pub interactive_yield_every_chunk: bool,
}

impl Default for GpuChunkPolicy {
    fn default() -> Self {
        Self {
            max_work_units_per_chunk: GPU_CHUNK_DEFAULT_MAX_UNITS,
            max_chunk_deadline_us: GPU_CHUNK_DEFAULT_DEADLINE_US,
            max_total_work_units: GPU_CHUNK_MAX_TOTAL_WORK_UNITS,
            max_inflight_chunks: 1,
            interactive_yield_every_chunk: true,
        }
    }
}

impl GpuChunkPolicy {
    /// Returns a validated, clamped policy obeying all hard upper and lower bounds.
    pub const fn clamped(self) -> Self {
        let units = if self.max_work_units_per_chunk == 0 {
            1
        } else if self.max_work_units_per_chunk > GPU_CHUNK_HARD_MAX_UNITS_PER_CHUNK {
            GPU_CHUNK_HARD_MAX_UNITS_PER_CHUNK
        } else {
            self.max_work_units_per_chunk
        };
        let deadline = if self.max_chunk_deadline_us < GPU_CHUNK_MIN_DEADLINE_US {
            GPU_CHUNK_MIN_DEADLINE_US
        } else if self.max_chunk_deadline_us > GPU_CHUNK_MAX_DEADLINE_US {
            GPU_CHUNK_MAX_DEADLINE_US
        } else {
            self.max_chunk_deadline_us
        };
        let total = if self.max_total_work_units == 0 {
            1
        } else if self.max_total_work_units > GPU_CHUNK_MAX_TOTAL_WORK_UNITS {
            GPU_CHUNK_MAX_TOTAL_WORK_UNITS
        } else {
            self.max_total_work_units
        };
        let inflight = if self.max_inflight_chunks == 0 {
            1
        } else if self.max_inflight_chunks > 2 {
            2
        } else {
            self.max_inflight_chunks
        };
        Self {
            max_work_units_per_chunk: units,
            max_chunk_deadline_us: deadline,
            max_total_work_units: total,
            max_inflight_chunks: inflight,
            interactive_yield_every_chunk: self.interactive_yield_every_chunk,
        }
    }
}

/// Request to admit a Qwen GPU inference job into the bounded chunked submission queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSubmissionRequest {
    pub job_id: u64,
    pub owner_instance_id: u64,
    pub total_work_units: u32,
    pub requested_chunk_units: u32,
    pub estimated_us_per_unit: u64,
    pub chunked: bool,
}

/// Fail-closed rejection reasons for invalid, unchunked, or oversized GPU submissions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuSubmissionError {
    UnchunkedRejected,
    ZeroWorkRejected,
    OversizedRejected { requested: u32, max_allowed: u32 },
    ChunkSizeExceedsBound { requested: u32, max_allowed: u32 },
    InvalidJobId,
    DuplicateJobId,
    QueueFull,
    UnknownJob,
    StaleOwnerInstance { expected: u64, got: u64 },
    InflightLimitReached,
    ChunkMismatch { expected: u32, got: u32 },
}

/// One bounded GPU work chunk approved for hardware dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedGpuChunk {
    pub job_id: u64,
    pub owner_instance_id: u64,
    pub chunk_index: u32,
    pub offset: u32,
    pub work_units: u32,
    pub deadline_us: u64,
    pub yield_after: bool,
}

/// Outcome of polling the bounded GPU submitter for the next dispatch action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkDispatchStep {
    /// Yield to desktop compositor / interactive input before dispatching the next Qwen chunk.
    YieldForCompositor {
        completed_units: u32,
        remaining_units: u32,
    },
    /// Approved bounded GPU chunk ready for Ring-0 command submission.
    Dispatch(PlannedGpuChunk),
    /// Waiting for an already in-flight chunk to complete before issuing another.
    WaitInflight,
    /// Job completed every work unit cleanly.
    Completed { total_units: u32, total_chunks: u32 },
}

#[derive(Clone, Copy, Debug)]
struct ActiveGpuJob {
    job_id: u64,
    owner_instance_id: u64,
    total_work_units: u32,
    chunk_cap_units: u32,
    estimated_us_per_unit: u64,
    dispatched_units: u32,
    completed_units: u32,
    next_chunk_index: u32,
    inflight_chunk: Option<(u32, u32)>,
    yield_required_before_next: bool,
}

/// Aggregate telemetry snapshot of [`ChunkedGpuSubmitter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChunkedGpuTelemetry {
    pub jobs_admitted: u64,
    pub jobs_completed: u64,
    pub chunks_dispatched: u64,
    pub chunks_completed: u64,
    pub compositor_yields: u64,
    pub unchunked_rejected: u64,
    pub oversized_rejected: u64,
    pub chunks_revoked: u64,
    pub active_jobs: usize,
    pub active_inflight_chunks: usize,
    pub ewma_us_per_unit: u64,
}

/// Pure-safe Ring-0 mediator enforcing bounded, chunked GPU submissions and desktop preemption
/// for Ring-3 Qwen inference services.
#[derive(Clone, Debug)]
pub struct ChunkedGpuSubmitter {
    policy: GpuChunkPolicy,
    jobs: [Option<ActiveGpuJob>; GPU_CHUNK_MAX_ACTIVE_JOBS],
    jobs_admitted: u64,
    jobs_completed: u64,
    chunks_dispatched: u64,
    chunks_completed: u64,
    compositor_yields: u64,
    unchunked_rejected: u64,
    oversized_rejected: u64,
    chunks_revoked: u64,
    ewma_us_per_unit: u64,
}

impl ChunkedGpuSubmitter {
    /// Creates a new bounded GPU submitter with clamped `policy`.
    pub const fn new(policy: GpuChunkPolicy) -> Self {
        Self {
            policy: policy.clamped(),
            jobs: [None; GPU_CHUNK_MAX_ACTIVE_JOBS],
            jobs_admitted: 0,
            jobs_completed: 0,
            chunks_dispatched: 0,
            chunks_completed: 0,
            compositor_yields: 0,
            unchunked_rejected: 0,
            oversized_rejected: 0,
            chunks_revoked: 0,
            ewma_us_per_unit: 0,
        }
    }

    /// Returns the active clamped chunk policy.
    pub const fn policy(&self) -> GpuChunkPolicy {
        self.policy
    }

    /// Updates the chunk policy (clamped to hard ceilings).
    pub fn set_policy(&mut self, policy: GpuChunkPolicy) {
        self.policy = policy.clamped();
    }

    /// Validates a chunk plan returned by Ring-3 Qwen against Ring-0 hard ceilings.
    /// Rejects empty, unchunked, oversized, or non-contiguous chunk descriptors fail-closed.
    pub fn validate_ring3_chunk_plan(
        &mut self,
        expected_total: u32,
        chunks: &[Ring3QwenChunkDesc],
    ) -> Result<(), GpuSubmissionError> {
        if expected_total == 0 {
            return Err(GpuSubmissionError::ZeroWorkRejected);
        }
        if expected_total > self.policy.max_total_work_units {
            self.oversized_rejected = self.oversized_rejected.saturating_add(1);
            return Err(GpuSubmissionError::OversizedRejected {
                requested: expected_total,
                max_allowed: self.policy.max_total_work_units,
            });
        }
        if chunks.is_empty() {
            self.unchunked_rejected = self.unchunked_rejected.saturating_add(1);
            return Err(GpuSubmissionError::UnchunkedRejected);
        }
        let mut cursor = 0u32;
        for c in chunks {
            if c.units == 0 || c.offset != cursor {
                self.unchunked_rejected = self.unchunked_rejected.saturating_add(1);
                return Err(GpuSubmissionError::UnchunkedRejected);
            }
            if c.units > self.policy.max_work_units_per_chunk {
                self.unchunked_rejected = self.unchunked_rejected.saturating_add(1);
                return Err(GpuSubmissionError::ChunkSizeExceedsBound {
                    requested: c.units,
                    max_allowed: self.policy.max_work_units_per_chunk,
                });
            }
            cursor = match cursor.checked_add(c.units) {
                Some(v) => v,
                None => {
                    self.oversized_rejected = self.oversized_rejected.saturating_add(1);
                    return Err(GpuSubmissionError::OversizedRejected {
                        requested: u32::MAX,
                        max_allowed: self.policy.max_total_work_units,
                    });
                }
            };
        }
        if cursor != expected_total {
            self.unchunked_rejected = self.unchunked_rejected.saturating_add(1);
            return Err(GpuSubmissionError::UnchunkedRejected);
        }
        Ok(())
    }

    /// Admits a bounded chunked GPU job. Unchunked, zero-work, or oversized submissions fail closed.
    pub fn admit_submission(
        &mut self,
        req: GpuSubmissionRequest,
    ) -> Result<(), GpuSubmissionError> {
        if req.job_id == 0 || req.owner_instance_id == 0 {
            return Err(GpuSubmissionError::InvalidJobId);
        }
        if !req.chunked {
            self.unchunked_rejected = self.unchunked_rejected.saturating_add(1);
            return Err(GpuSubmissionError::UnchunkedRejected);
        }
        if req.total_work_units == 0 {
            return Err(GpuSubmissionError::ZeroWorkRejected);
        }
        if req.total_work_units > self.policy.max_total_work_units {
            self.oversized_rejected = self.oversized_rejected.saturating_add(1);
            return Err(GpuSubmissionError::OversizedRejected {
                requested: req.total_work_units,
                max_allowed: self.policy.max_total_work_units,
            });
        }
        if req.requested_chunk_units == 0 {
            self.unchunked_rejected = self.unchunked_rejected.saturating_add(1);
            return Err(GpuSubmissionError::UnchunkedRejected);
        }
        if req.requested_chunk_units > self.policy.max_work_units_per_chunk {
            self.unchunked_rejected = self.unchunked_rejected.saturating_add(1);
            return Err(GpuSubmissionError::ChunkSizeExceedsBound {
                requested: req.requested_chunk_units,
                max_allowed: self.policy.max_work_units_per_chunk,
            });
        }
        let mut free_slot = None;
        for (idx, slot) in self.jobs.iter().enumerate() {
            match slot {
                Some(j) if j.job_id == req.job_id => {
                    return Err(GpuSubmissionError::DuplicateJobId);
                }
                None if free_slot.is_none() => free_slot = Some(idx),
                _ => {}
            }
        }
        let Some(slot_idx) = free_slot else {
            return Err(GpuSubmissionError::QueueFull);
        };
        let eff_us = req.estimated_us_per_unit.max(self.ewma_us_per_unit).max(1);
        self.jobs[slot_idx] = Some(ActiveGpuJob {
            job_id: req.job_id,
            owner_instance_id: req.owner_instance_id,
            total_work_units: req.total_work_units,
            chunk_cap_units: req
                .requested_chunk_units
                .min(self.policy.max_work_units_per_chunk),
            estimated_us_per_unit: eff_us,
            dispatched_units: 0,
            completed_units: 0,
            next_chunk_index: 0,
            inflight_chunk: None,
            yield_required_before_next: false,
        });
        self.jobs_admitted = self.jobs_admitted.saturating_add(1);
        Ok(())
    }

    /// Computes the next bounded chunk step for `job_id`, yielding between chunks when desktop
    /// compositor or interactive input is active.
    pub fn next_chunk(
        &mut self,
        job_id: u64,
        owner_instance_id: u64,
        compositor_active: bool,
        interactive_pending: bool,
    ) -> Result<ChunkDispatchStep, GpuSubmissionError> {
        let total_inflight = self.active_inflight_count();
        let policy = self.policy;
        let Some(job) = self
            .jobs
            .iter_mut()
            .filter_map(Option::as_mut)
            .find(|j| j.job_id == job_id)
        else {
            return Err(GpuSubmissionError::UnknownJob);
        };
        if job.owner_instance_id != owner_instance_id {
            return Err(GpuSubmissionError::StaleOwnerInstance {
                expected: job.owner_instance_id,
                got: owner_instance_id,
            });
        }
        if job.completed_units >= job.total_work_units {
            let total_units = job.total_work_units;
            let total_chunks = job.next_chunk_index;
            return Ok(ChunkDispatchStep::Completed {
                total_units,
                total_chunks,
            });
        }
        if job.inflight_chunk.is_some() || total_inflight >= usize::from(policy.max_inflight_chunks)
        {
            return Ok(ChunkDispatchStep::WaitInflight);
        }
        let remaining = job.total_work_units.saturating_sub(job.dispatched_units);
        if remaining == 0 {
            return Ok(ChunkDispatchStep::WaitInflight);
        }
        if job.yield_required_before_next && (interactive_pending || compositor_active) {
            job.yield_required_before_next = false;
            self.compositor_yields = self.compositor_yields.saturating_add(1);
            return Ok(ChunkDispatchStep::YieldForCompositor {
                completed_units: job.completed_units,
                remaining_units: remaining,
            });
        }
        let us_per = job.estimated_us_per_unit.max(1);
        let deadline_units =
            (policy.max_chunk_deadline_us / us_per).clamp(1, u32::MAX as u64) as u32;
        let max_units = if compositor_active {
            job.chunk_cap_units.min(deadline_units)
        } else {
            job.chunk_cap_units
        }
        .clamp(1, policy.max_work_units_per_chunk);
        let work_units = remaining.min(max_units);
        let chunk_index = job.next_chunk_index;
        let offset = job.dispatched_units;
        job.dispatched_units = job.dispatched_units.saturating_add(work_units);
        job.next_chunk_index = job.next_chunk_index.saturating_add(1);
        job.inflight_chunk = Some((chunk_index, work_units));
        let more_left = job.dispatched_units < job.total_work_units;
        let yield_after = more_left && (policy.interactive_yield_every_chunk || compositor_active);
        job.yield_required_before_next = yield_after;
        self.chunks_dispatched = self.chunks_dispatched.saturating_add(1);
        Ok(ChunkDispatchStep::Dispatch(PlannedGpuChunk {
            job_id,
            owner_instance_id,
            chunk_index,
            offset,
            work_units,
            deadline_us: policy.max_chunk_deadline_us,
            yield_after,
        }))
    }

    /// Completes an in-flight chunk, updates EWMA per-unit latency, and retires finished jobs.
    pub fn complete_chunk(
        &mut self,
        job_id: u64,
        owner_instance_id: u64,
        chunk_index: u32,
        elapsed_us: u64,
    ) -> Result<bool, GpuSubmissionError> {
        let Some(slot_idx) = self
            .jobs
            .iter()
            .position(|slot| slot.is_some_and(|j| j.job_id == job_id))
        else {
            return Err(GpuSubmissionError::UnknownJob);
        };
        let Some(job) = self.jobs[slot_idx].as_mut() else {
            return Err(GpuSubmissionError::UnknownJob);
        };
        if job.owner_instance_id != owner_instance_id {
            return Err(GpuSubmissionError::StaleOwnerInstance {
                expected: job.owner_instance_id,
                got: owner_instance_id,
            });
        }
        let Some((inflight_idx, units)) = job.inflight_chunk else {
            return Err(GpuSubmissionError::ChunkMismatch {
                expected: job.next_chunk_index,
                got: chunk_index,
            });
        };
        if inflight_idx != chunk_index {
            return Err(GpuSubmissionError::ChunkMismatch {
                expected: inflight_idx,
                got: chunk_index,
            });
        }
        job.inflight_chunk = None;
        job.completed_units = job.completed_units.saturating_add(units);
        self.chunks_completed = self.chunks_completed.saturating_add(1);
        if units > 0 && elapsed_us > 0 {
            let sample = (elapsed_us / u64::from(units)).max(1);
            self.ewma_us_per_unit = if self.ewma_us_per_unit == 0 {
                sample
            } else {
                (self.ewma_us_per_unit * 3 + sample) / 4
            };
            job.estimated_us_per_unit = self.ewma_us_per_unit;
        }
        let finished = job.completed_units >= job.total_work_units;
        if finished {
            self.jobs[slot_idx] = None;
            self.jobs_completed = self.jobs_completed.saturating_add(1);
        }
        Ok(finished)
    }

    /// Cancels a single job and revokes its remaining/inflight chunk reservations immediately.
    pub fn cancel_job(&mut self, job_id: u64) -> u32 {
        for slot in &mut self.jobs {
            if let Some(job) = slot.as_ref()
                && job.job_id == job_id
            {
                let remaining = job.total_work_units.saturating_sub(job.completed_units);
                let revoked = remaining.div_ceil(job.chunk_cap_units.max(1)).max(1);
                self.chunks_revoked = self.chunks_revoked.saturating_add(u64::from(revoked));
                *slot = None;
                return revoked;
            }
        }
        0
    }

    /// Revokes every active job and inflight chunk owned by a faulted or restarted Ring-3 Qwen
    /// service instance so zero GPU reservations leak across crashes.
    pub fn revoke_owner_instance(&mut self, owner_instance_id: u64) -> u32 {
        let mut total_revoked = 0u32;
        for slot in &mut self.jobs {
            if let Some(job) = slot.as_ref()
                && job.owner_instance_id == owner_instance_id
            {
                let remaining = job.total_work_units.saturating_sub(job.completed_units);
                let revoked = remaining.div_ceil(job.chunk_cap_units.max(1)).max(1);
                total_revoked = total_revoked.saturating_add(revoked);
                *slot = None;
            }
        }
        self.chunks_revoked = self.chunks_revoked.saturating_add(u64::from(total_revoked));
        total_revoked
    }

    fn active_inflight_count(&self) -> usize {
        self.jobs
            .iter()
            .filter(|slot| slot.is_some_and(|j| j.inflight_chunk.is_some()))
            .count()
    }

    /// Returns a snapshot of bounded chunked GPU submission counters and active queue occupancy.
    pub fn telemetry(&self) -> ChunkedGpuTelemetry {
        ChunkedGpuTelemetry {
            jobs_admitted: self.jobs_admitted,
            jobs_completed: self.jobs_completed,
            chunks_dispatched: self.chunks_dispatched,
            chunks_completed: self.chunks_completed,
            compositor_yields: self.compositor_yields,
            unchunked_rejected: self.unchunked_rejected,
            oversized_rejected: self.oversized_rejected,
            chunks_revoked: self.chunks_revoked,
            active_jobs: self.jobs.iter().filter(|s| s.is_some()).count(),
            active_inflight_chunks: self.active_inflight_count(),
            ewma_us_per_unit: self.ewma_us_per_unit,
        }
    }
}

/// Validates a Ring-0 `nvgpu_exec` QMD chain submission against hard address alignment and chunk
/// bounds, failing closed on zero/unaligned VAs or oversized/zero QMD chains.
pub const fn validate_nvgpu_qmd_chain_bound(
    first_qmd_va: u64,
    qmd_count: u32,
    max_qmds: u32,
) -> Result<(), GpuSubmissionError> {
    if first_qmd_va == 0 || (first_qmd_va & 0xFF) != 0 {
        return Err(GpuSubmissionError::UnchunkedRejected);
    }
    if qmd_count == 0 {
        return Err(GpuSubmissionError::ZeroWorkRejected);
    }
    let cap = if max_qmds == 0 || max_qmds > NVGPU_MAX_BOUNDED_QMD_CHAIN {
        NVGPU_MAX_BOUNDED_QMD_CHAIN
    } else {
        max_qmds
    };
    if qmd_count > cap {
        return Err(GpuSubmissionError::OversizedRejected {
            requested: qmd_count,
            max_allowed: cap,
        });
    }
    Ok(())
}

// ============================================================================
// Typed Wire Codecs (Ring 0 <-> Ring 3 ServiceChannel Payloads)
// ============================================================================

/// 32-bit FNV-1a hash shared between Ring-3 HTTP parser and Ring-0 verifier.
#[inline]
pub fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Decoded reply returned by the Ring-3 HTTP parser service (`OP_HTTP_PARSE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3HttpParseReply {
    pub cpl: u16,
    pub method_code: u8,
    pub flags: u8,
    pub method_len: u16,
    pub path_off: u16,
    pub path_len: u16,
    pub path_base_len: u16,
    pub header_lines: u16,
    pub path_fnv32: u32,
}

impl Ring3HttpParseReply {
    /// Wire size of one HTTP parse reply payload in bytes.
    pub const WIRE_LEN: usize = 20;

    /// Encodes a Ring-3 HTTP parse request payload into `out`.
    pub fn encode_request(raw_hdr: &[u8], out: &mut Vec<u8>) -> Result<(), &'static str> {
        if raw_hdr.len() > RING3_HTTP_MAX_HDR_BYTES {
            return Err("HTTP header exceeds Ring-3 parser limit");
        }
        out.clear();
        out.reserve(4 + raw_hdr.len());
        out.push(OP_HTTP_PARSE);
        out.push(0);
        out.extend_from_slice(&(raw_hdr.len() as u16).to_le_bytes());
        out.extend_from_slice(raw_hdr);
        Ok(())
    }

    /// Decodes a 20-byte Ring-3 HTTP parse reply payload.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            cpl: u16::from_le_bytes([raw[0], raw[1]]),
            method_code: raw[2],
            flags: raw[3],
            method_len: u16::from_le_bytes([raw[4], raw[5]]),
            path_off: u16::from_le_bytes([raw[6], raw[7]]),
            path_len: u16::from_le_bytes([raw[8], raw[9]]),
            path_base_len: u16::from_le_bytes([raw[10], raw[11]]),
            header_lines: u16::from_le_bytes([raw[12], raw[13]]),
            path_fnv32: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
        })
    }

    /// Returns `true` when Ring 3 detected a query string (`?`) in the request target.
    pub const fn has_query(self) -> bool {
        (self.flags & 1) != 0
    }

    /// Returns `true` when Ring 3 rejected a `..` path-traversal segment in `path_base`.
    pub const fn traversal_rejected(self) -> bool {
        (self.flags & 2) != 0
    }
}

/// One candidate document entry staged into the bounded read-only Ring-3 Xapian IPC window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3XapianDocInput<'a> {
    pub doc_id: u32,
    pub base_score: u32,
    pub path: &'a [u8],
}

/// One ranked search hit returned by the Ring-3 Xapian service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3XapianHit {
    pub doc_id: u32,
    pub score: u32,
}

/// Decoded reply returned by the Ring-3 Xapian search service (`OP_XAPIAN_RANK`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ring3XapianRankReply {
    pub cpl: u16,
    pub token_count: u16,
    pub docs_scanned: u16,
    pub hits: Vec<Ring3XapianHit>,
}

impl Ring3XapianRankReply {
    /// Encodes a bounded read-only Xapian query + candidate document window into `out`.
    pub fn encode_request(
        query: &[u8],
        limit: usize,
        docs: &[Ring3XapianDocInput<'_>],
        out: &mut Vec<u8>,
    ) -> Result<usize, &'static str> {
        if query.len() > RING3_XAPIAN_MAX_QUERY_BYTES {
            return Err("Xapian query exceeds Ring-3 limit");
        }
        let eff_limit = limit.clamp(1, RING3_XAPIAN_MAX_LIMIT) as u8;
        out.clear();
        out.reserve((8 + query.len() + docs.len() * 32).min(SVC_MAX_PAYLOAD_LEN));
        out.push(OP_XAPIAN_RANK);
        out.push(eff_limit);
        out.extend_from_slice(&(query.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // patched with fitted doc_count
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(query);
        let mut included = 0usize;
        for doc in docs.iter().take(RING3_XAPIAN_MAX_DOCS) {
            let entry_len = 10usize.saturating_add(doc.path.len());
            if out.len().saturating_add(entry_len) > SVC_MAX_PAYLOAD_LEN {
                break;
            }
            out.extend_from_slice(&doc.doc_id.to_le_bytes());
            out.extend_from_slice(&doc.base_score.to_le_bytes());
            out.extend_from_slice(&(doc.path.len() as u16).to_le_bytes());
            out.extend_from_slice(doc.path);
            included += 1;
        }
        out[4..6].copy_from_slice(&(included as u16).to_le_bytes());
        Ok(included)
    }

    /// Decodes a Ring-3 Xapian ranking reply payload.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < 8 {
            return None;
        }
        let cpl = u16::from_le_bytes([raw[0], raw[1]]);
        let token_count = u16::from_le_bytes([raw[2], raw[3]]);
        let hit_count = u16::from_le_bytes([raw[4], raw[5]]) as usize;
        let docs_scanned = u16::from_le_bytes([raw[6], raw[7]]);
        if hit_count > RING3_XAPIAN_MAX_LIMIT || raw.len() < 8 + hit_count * 8 {
            return None;
        }
        let mut hits = Vec::with_capacity(hit_count);
        for i in 0..hit_count {
            let off = 8 + i * 8;
            let doc_id = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            let score =
                u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]]);
            hits.push(Ring3XapianHit { doc_id, score });
        }
        Some(Self {
            cpl,
            token_count,
            docs_scanned,
            hits,
        })
    }
}

/// One bounded chunk descriptor emitted by the Ring-3 Qwen planner (`OP_QWEN_PLAN_CHUNKS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3QwenChunkDesc {
    pub offset: u32,
    pub units: u32,
    pub yield_after: bool,
}

/// Decoded chunk plan reply returned by the Ring-3 Qwen service.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ring3QwenPlanReply {
    pub cpl: u16,
    pub effective_chunk_units: u32,
    pub chunks: Vec<Ring3QwenChunkDesc>,
}

impl Ring3QwenPlanReply {
    /// Encodes a Ring-3 Qwen bounded chunk-planning request into `out`.
    pub fn encode_request(
        total_work_units: u32,
        max_units_per_chunk: u32,
        deadline_us: u32,
        us_per_unit: u32,
        compositor_active: bool,
        out: &mut Vec<u8>,
    ) {
        out.clear();
        out.reserve(20);
        out.push(OP_QWEN_PLAN_CHUNKS);
        out.push(u8::from(compositor_active));
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&total_work_units.to_le_bytes());
        out.extend_from_slice(&max_units_per_chunk.to_le_bytes());
        out.extend_from_slice(&deadline_us.to_le_bytes());
        out.extend_from_slice(&us_per_unit.to_le_bytes());
    }

    /// Decodes a Ring-3 Qwen chunk-plan reply payload.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < 8 {
            return None;
        }
        let cpl = u16::from_le_bytes([raw[0], raw[1]]);
        let chunk_count = u16::from_le_bytes([raw[2], raw[3]]) as usize;
        let effective_chunk_units = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        if chunk_count > RING3_QWEN_MAX_CHUNKS || raw.len() < 8 + chunk_count * 12 {
            return None;
        }
        let mut chunks = Vec::with_capacity(chunk_count);
        for i in 0..chunk_count {
            let off = 8 + i * 12;
            let offset = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            let units =
                u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]]);
            let yield_after = raw[off + 8] != 0;
            chunks.push(Ring3QwenChunkDesc {
                offset,
                units,
                yield_after,
            });
        }
        Some(Self {
            cpl,
            effective_chunk_units,
            chunks,
        })
    }
}

/// Decoded greedy argmax token-sampling reply returned by Ring-3 Qwen (`OP_QWEN_ARGMAX`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3QwenSampleReply {
    pub cpl: u16,
    pub vocab_count: u16,
    pub best_token_id: u32,
    pub best_logit: i32,
}

impl Ring3QwenSampleReply {
    /// Encodes a quantized logits slice for Ring-3 greedy argmax evaluation.
    pub fn encode_request(logits: &[i32], out: &mut Vec<u8>) -> Result<(), &'static str> {
        if logits.is_empty() || logits.len() > RING3_QWEN_MAX_LOGITS {
            return Err("Qwen logits slice empty or exceeds Ring-3 limit");
        }
        out.clear();
        out.reserve(4 + logits.len() * 4);
        out.push(OP_QWEN_ARGMAX);
        out.push(0);
        out.extend_from_slice(&(logits.len() as u16).to_le_bytes());
        for &v in logits {
            out.extend_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }

    /// Decodes a 12-byte Ring-3 Qwen greedy argmax reply payload.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < 12 {
            return None;
        }
        Some(Self {
            cpl: u16::from_le_bytes([raw[0], raw[1]]),
            vocab_count: u16::from_le_bytes([raw[2], raw[3]]),
            best_token_id: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            best_logit: i32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
        })
    }
}

// ============================================================================
// Pure-Safe x86_64 Label-Resolving Emitter & Strict-W^X ELF64 Service Builders
// ============================================================================

pub(crate) const RAX: u8 = 0;
pub(crate) const RCX: u8 = 1;
pub(crate) const RDX: u8 = 2;
pub(crate) const RBX: u8 = 3;
pub(crate) const RBP: u8 = 5;
pub(crate) const RSI: u8 = 6;
pub(crate) const RDI: u8 = 7;
pub(crate) const R8: u8 = 8;
pub(crate) const R9: u8 = 9;
pub(crate) const R10: u8 = 10;
pub(crate) const R11: u8 = 11;
pub(crate) const R12: u8 = 12;
pub(crate) const R13: u8 = 13;
pub(crate) const R14: u8 = 14;
pub(crate) const R15: u8 = 15;

pub(crate) const CC_B: u8 = 0x2;
pub(crate) const CC_AE: u8 = 0x3;
pub(crate) const CC_E: u8 = 0x4;
pub(crate) const CC_NE: u8 = 0x5;
pub(crate) const CC_BE: u8 = 0x6;
pub(crate) const CC_A: u8 = 0x7;
pub(crate) const CC_L: u8 = 0xC;
pub(crate) const CC_LE: u8 = 0xE;

pub(crate) const SVC_CODE_VA: u64 = WORKER_IMAGE_START;
const SVC_DATA_VA: u64 = WORKER_IMAGE_START + (2 * WORKER_PAGE as u64);
const SVC_REQ_VA: u64 = SVC_DATA_VA;
const SVC_REP_VA: u64 = SVC_DATA_VA + 0x1100;
const SVC_SCRATCH_VA: u64 = SVC_DATA_VA + 0x2200;
pub(crate) const SVC_DATA_PAGES: usize = 3;

#[derive(Clone, Copy)]
pub(crate) struct Label(usize);

pub(crate) struct X64Asm {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, Label)>,
}

impl X64Asm {
    pub(crate) fn new() -> Self {
        Self {
            code: Vec::with_capacity(1024),
            labels: Vec::with_capacity(32),
            fixups: Vec::with_capacity(48),
        }
    }

    pub(crate) fn label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    pub(crate) fn bind(&mut self, lbl: Label) {
        self.labels[lbl.0] = Some(self.code.len());
    }

    fn rex(w: bool, r: u8, x: u8, b: u8) -> u8 {
        0x40 | (u8::from(w) << 3)
            | (u8::from(r >= 8) << 2)
            | (u8::from(x >= 8) << 1)
            | u8::from(b >= 8)
    }

    fn emit_modrm_disp32(&mut self, reg: u8, base: u8, disp: i32) {
        self.code.push(0x80 | ((reg & 7) << 3) | (base & 7));
        if (base & 7) == 4 {
            self.code.push(0x24);
        }
        self.code.extend_from_slice(&disp.to_le_bytes());
    }

    fn emit_modrm_sib(&mut self, reg: u8, base: u8, idx: u8, scale_bits: u8) {
        debug_assert!((idx & 7) != 4);
        let sib = (scale_bits << 6) | ((idx & 7) << 3) | (base & 7);
        if (base & 7) == 5 {
            self.code.push(0x44 | ((reg & 7) << 3));
            self.code.push(sib);
            self.code.push(0x00);
        } else {
            self.code.push(0x04 | ((reg & 7) << 3));
            self.code.push(sib);
        }
    }

    pub(crate) fn mov_r64_imm64(&mut self, dst: u8, imm: u64) {
        self.code.push(Self::rex(true, 0, 0, dst));
        self.code.push(0xB8 + (dst & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    pub(crate) fn mov_r32_imm32(&mut self, dst: u8, imm: u32) {
        if dst >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0xB8 + (dst & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    pub(crate) fn mov_r64_r64(&mut self, dst: u8, src: u8) {
        self.code.push(Self::rex(true, src, 0, dst));
        self.code.push(0x89);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    pub(crate) fn xor_r32_r32(&mut self, dst: u8, src: u8) {
        let rx = Self::rex(false, src, 0, dst);
        if rx != 0x40 {
            self.code.push(rx);
        }
        self.code.push(0x31);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    pub(crate) fn add_r64_r64(&mut self, dst: u8, src: u8) {
        self.code.push(Self::rex(true, src, 0, dst));
        self.code.push(0x01);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    pub(crate) fn sub_r64_r64(&mut self, dst: u8, src: u8) {
        self.code.push(Self::rex(true, src, 0, dst));
        self.code.push(0x29);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    pub(crate) fn and_r64_r64(&mut self, dst: u8, src: u8) {
        self.code.push(Self::rex(true, src, 0, dst));
        self.code.push(0x21);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    pub(crate) fn or_r64_r64(&mut self, dst: u8, src: u8) {
        self.code.push(Self::rex(true, src, 0, dst));
        self.code.push(0x09);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    pub(crate) fn not_r64(&mut self, dst: u8) {
        self.code.push(Self::rex(true, 0, 0, dst));
        self.code.push(0xF7);
        self.code.push(0xD0 | (dst & 7));
    }

    pub(crate) fn test_r64_r64(&mut self, a: u8, b: u8) {
        self.code.push(Self::rex(true, b, 0, a));
        self.code.push(0x85);
        self.code.push(0xC0 | ((b & 7) << 3) | (a & 7));
    }

    pub(crate) fn add_r64_imm32(&mut self, dst: u8, imm: i32) {
        self.code.push(Self::rex(true, 0, 0, dst));
        self.code.push(0x81);
        self.code.push(0xC0 | (dst & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    pub(crate) fn sub_r64_imm32(&mut self, dst: u8, imm: i32) {
        self.code.push(Self::rex(true, 0, 0, dst));
        self.code.push(0x81);
        self.code.push(0xE8 | (dst & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    pub(crate) fn and_r64_imm32(&mut self, dst: u8, imm: i32) {
        self.code.push(Self::rex(true, 0, 0, dst));
        self.code.push(0x81);
        self.code.push(0xE0 | (dst & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    pub(crate) fn shl_r64_imm8(&mut self, dst: u8, shift: u8) {
        self.code.push(Self::rex(true, 0, 0, dst));
        self.code.push(0xC1);
        self.code.push(0xE0 | (dst & 7));
        self.code.push(shift);
    }

    pub(crate) fn shr_r64_imm8(&mut self, dst: u8, shift: u8) {
        self.code.push(Self::rex(true, 0, 0, dst));
        self.code.push(0xC1);
        self.code.push(0xE8 | (dst & 7));
        self.code.push(shift);
    }

    pub(crate) fn sar_r64_imm8(&mut self, dst: u8, shift: u8) {
        self.code.push(Self::rex(true, 0, 0, dst));
        self.code.push(0xC1);
        self.code.push(0xF8 | (dst & 7));
        self.code.push(shift);
    }

    pub(crate) fn shl_r64_cl(&mut self, dst: u8) {
        self.code.push(Self::rex(true, 0, 0, dst));
        self.code.push(0xD3);
        self.code.push(0xE0 | (dst & 7));
    }

    pub(crate) fn shr_r64_cl(&mut self, dst: u8) {
        self.code.push(Self::rex(true, 0, 0, dst));
        self.code.push(0xD3);
        self.code.push(0xE8 | (dst & 7));
    }

    pub(crate) fn or_r32_imm8(&mut self, dst: u8, imm: u8) {
        if dst >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x83);
        self.code.push(0xC8 | (dst & 7));
        self.code.push(imm);
    }

    pub(crate) fn cmp_r64_r64(&mut self, a: u8, b: u8) {
        self.code.push(Self::rex(true, b, 0, a));
        self.code.push(0x39);
        self.code.push(0xC0 | ((b & 7) << 3) | (a & 7));
    }

    pub(crate) fn cmp_r32_r32(&mut self, a: u8, b: u8) {
        let rx = Self::rex(false, b, 0, a);
        if rx != 0x40 {
            self.code.push(rx);
        }
        self.code.push(0x39);
        self.code.push(0xC0 | ((b & 7) << 3) | (a & 7));
    }

    pub(crate) fn cmp_r64_imm32(&mut self, a: u8, imm: i32) {
        self.code.push(Self::rex(true, 0, 0, a));
        self.code.push(0x81);
        self.code.push(0xF8 | (a & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    pub(crate) fn imul_r32_imm32(&mut self, dst: u8, src: u8, imm: i32) {
        let rx = Self::rex(false, dst, 0, src);
        if rx != 0x40 {
            self.code.push(rx);
        }
        self.code.push(0x69);
        self.code.push(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    pub(crate) fn mul_r64(&mut self, src: u8) {
        self.code.push(Self::rex(true, 0, 0, src));
        self.code.push(0xF7);
        self.code.push(0xE0 | (src & 7));
    }

    pub(crate) fn div_r32(&mut self, divisor: u8) {
        if divisor >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0xF7);
        self.code.push(0xF0 | (divisor & 7));
    }

    pub(crate) fn load_u8_disp(&mut self, dst: u8, base: u8, disp: i32) {
        let rx = Self::rex(false, dst, 0, base);
        if rx != 0x40 {
            self.code.push(rx);
        }
        self.code.extend_from_slice(&[0x0F, 0xB6]);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub(crate) fn load_u16_disp(&mut self, dst: u8, base: u8, disp: i32) {
        let rx = Self::rex(false, dst, 0, base);
        if rx != 0x40 {
            self.code.push(rx);
        }
        self.code.extend_from_slice(&[0x0F, 0xB7]);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub(crate) fn load_u32_disp(&mut self, dst: u8, base: u8, disp: i32) {
        let rx = Self::rex(false, dst, 0, base);
        if rx != 0x40 {
            self.code.push(rx);
        }
        self.code.push(0x8B);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub(crate) fn load_u64_disp(&mut self, dst: u8, base: u8, disp: i32) {
        self.code.push(Self::rex(true, dst, 0, base));
        self.code.push(0x8B);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub(crate) fn store_u8_disp(&mut self, base: u8, disp: i32, src: u8) {
        self.code.push(Self::rex(false, src, 0, base));
        self.code.push(0x88);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub(crate) fn store_u16_disp(&mut self, base: u8, disp: i32, src: u8) {
        self.code.push(0x66);
        let rx = Self::rex(false, src, 0, base);
        if rx != 0x40 {
            self.code.push(rx);
        }
        self.code.push(0x89);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub(crate) fn store_u32_disp(&mut self, base: u8, disp: i32, src: u8) {
        let rx = Self::rex(false, src, 0, base);
        if rx != 0x40 {
            self.code.push(rx);
        }
        self.code.push(0x89);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub(crate) fn store_u64_disp(&mut self, base: u8, disp: i32, src: u8) {
        self.code.push(Self::rex(true, src, 0, base));
        self.code.push(0x89);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub(crate) fn load_u8_idx(&mut self, dst: u8, base: u8, idx: u8) {
        let rx = Self::rex(false, dst, idx, base);
        if rx != 0x40 {
            self.code.push(rx);
        }
        self.code.extend_from_slice(&[0x0F, 0xB6]);
        self.emit_modrm_sib(dst, base, idx, 0);
    }

    pub(crate) fn load_u32_idx4(&mut self, dst: u8, base: u8, idx: u8) {
        let rx = Self::rex(false, dst, idx, base);
        if rx != 0x40 {
            self.code.push(rx);
        }
        self.code.push(0x8B);
        self.emit_modrm_sib(dst, base, idx, 2);
    }

    pub(crate) fn store_u8_idx(&mut self, base: u8, idx: u8, src: u8) {
        self.code.push(Self::rex(false, src, idx, base));
        self.code.push(0x88);
        self.emit_modrm_sib(src, base, idx, 0);
    }

    pub(crate) fn read_cpl_to_eax(&mut self) {
        // mov ax, cs; movzx eax, ax; and eax, 3
        self.code
            .extend_from_slice(&[0x66, 0x8C, 0xC8, 0x0F, 0xB7, 0xC0, 0x83, 0xE0, 0x03]);
    }

    pub(crate) fn int81(&mut self) {
        self.code.extend_from_slice(&[0xCD, 0x81]);
    }

    pub(crate) fn ud2(&mut self) {
        self.code.extend_from_slice(&[0x0F, 0x0B]);
    }

    pub(crate) fn cli(&mut self) {
        self.code.push(0xFA);
    }

    pub(crate) fn null_deref(&mut self) {
        // xor eax, eax; mov rax, [rax]
        self.code.extend_from_slice(&[0x31, 0xC0, 0x48, 0x8B, 0x00]);
    }

    pub(crate) fn infinite_loop(&mut self) {
        self.code.extend_from_slice(&[0xEB, 0xFE]);
    }

    pub(crate) fn jmp(&mut self, target: Label) {
        self.code.push(0xE9);
        let pos = self.code.len();
        self.code.extend_from_slice(&[0, 0, 0, 0]);
        self.fixups.push((pos, target));
    }

    pub(crate) fn jcc(&mut self, cc: u8, target: Label) {
        self.code.push(0x0F);
        self.code.push(0x80 | cc);
        let pos = self.code.len();
        self.code.extend_from_slice(&[0, 0, 0, 0]);
        self.fixups.push((pos, target));
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        for (pos, lbl) in self.fixups {
            let target = self.labels[lbl.0].expect("unbound x86_64 label");
            let next_rip = pos + 4;
            let rel = (target as isize - next_rip as isize) as i32;
            self.code[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
        }
        self.code
    }
}

fn emit_service_preamble(
    a: &mut X64Asm,
    forbidden_drv_op: u64,
    allow_ro_probe: bool,
) -> (Label, Label, Label) {
    emit_service_preamble_at(
        a,
        SVC_REQ_VA,
        SVC_REP_VA,
        SVC_SCRATCH_VA,
        forbidden_drv_op,
        allow_ro_probe,
    )
}

pub(crate) fn emit_service_preamble_at(
    a: &mut X64Asm,
    req_va: u64,
    rep_va: u64,
    scratch_va: u64,
    forbidden_drv_op: u64,
    allow_ro_probe: bool,
) -> (Label, Label, Label) {
    let loop_poll = a.label();
    let send_reply = a.label();
    let err_einval = a.label();
    let lbl_pf = a.label();
    let lbl_ud = a.label();
    let lbl_gp = a.label();
    let lbl_loop = a.label();
    let lbl_drv = a.label();
    let lbl_ro = a.label();
    let lbl_dispatch = a.label();

    a.mov_r64_imm64(R12, req_va);
    a.mov_r64_imm64(R13, rep_va);
    a.mov_r64_imm64(R14, scratch_va);

    a.bind(loop_poll);
    a.xor_r32_r32(RDI, RDI);
    a.mov_r32_imm32(RSI, DRV_OP_SVC_POLL_REQ as u32);
    a.mov_r64_r64(RDX, R12);
    a.mov_r32_imm32(R10, (SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN) as u32);
    a.mov_r32_imm32(RAX, SYS_DRV_OP as u32);
    a.int81();
    a.cmp_r64_imm32(RAX, SVC_IPC_HDR_LEN as i32);
    a.jcc(CC_L, loop_poll);

    // Copy req_id into reply header and extract payload_len into R15.
    a.load_u64_disp(RAX, R12, 0);
    a.store_u64_disp(R13, 0, RAX);
    a.load_u32_disp(R15, R12, 12);
    a.cmp_r64_imm32(R15, 1);
    a.jcc(CC_B, err_einval);
    a.cmp_r64_imm32(R15, SVC_MAX_PAYLOAD_LEN as i32);
    a.jcc(CC_A, err_einval);

    // Opcode byte at [r12 + 16].
    a.load_u8_disp(RAX, R12, 16);
    a.cmp_r64_imm32(RAX, i32::from(OP_FAULT_PF));
    a.jcc(CC_E, lbl_pf);
    a.cmp_r64_imm32(RAX, i32::from(OP_FAULT_UD));
    a.jcc(CC_E, lbl_ud);
    a.cmp_r64_imm32(RAX, i32::from(OP_FAULT_GP));
    a.jcc(CC_E, lbl_gp);
    a.cmp_r64_imm32(RAX, i32::from(OP_FAULT_LOOP));
    a.jcc(CC_E, lbl_loop);
    a.cmp_r64_imm32(RAX, i32::from(OP_PROBE_FORBIDDEN_DRV));
    a.jcc(CC_E, lbl_drv);
    if allow_ro_probe {
        a.cmp_r64_imm32(RAX, i32::from(OP_PROBE_READONLY_WRITE));
        a.jcc(CC_E, lbl_ro);
    }
    a.jmp(lbl_dispatch);

    a.bind(lbl_pf);
    a.null_deref();
    a.bind(lbl_ud);
    a.ud2();
    a.bind(lbl_gp);
    a.cli();
    a.ud2();
    a.bind(lbl_loop);
    a.infinite_loop();

    // Probe unauthorized hardware DRV_OP with handle=1 (empty GrantTable -> -EACCES).
    a.bind(lbl_drv);
    a.mov_r32_imm32(RDI, 1);
    a.mov_r32_imm32(RSI, forbidden_drv_op as u32);
    if forbidden_drv_op == DRV_OP_PCI_MMIO_READ {
        // Stage a valid 16-byte PciMmioReq { offset: 0, width: 4, value: 0 } at SCRATCH_VA so
        // driver_host reaches `grants.check_pci_mmio_read` and denies strictly with -EACCES.
        a.mov_r64_imm64(RAX, 4u64 << 32);
        a.store_u64_disp(R14, 0, RAX);
        a.xor_r32_r32(RAX, RAX);
        a.store_u64_disp(R14, 8, RAX);
        a.mov_r64_r64(RDX, R14);
        a.mov_r32_imm32(R10, PCI_MMIO_REQ_WIRE_LEN as u32);
    } else {
        a.xor_r32_r32(RDX, RDX);
        a.xor_r32_r32(R10, R10);
    }
    a.mov_r32_imm32(RAX, SYS_DRV_OP as u32);
    a.int81();
    a.store_u32_disp(R13, 8, RAX); // status = errno (-EACCES)
    a.mov_r32_imm32(RCX, 4);
    a.store_u32_disp(R13, 12, RCX);
    a.read_cpl_to_eax();
    a.store_u32_disp(R13, 16, RAX);
    a.jmp(send_reply);

    if allow_ro_probe {
        // Probe writable SYS_OPEN inside read-only service ("ro.txt", O_WRONLY|O_CREAT -> -EACCES).
        a.bind(lbl_ro);
        let name: [u8; 6] = *b"ro.txt";
        for (i, &b) in name.iter().enumerate() {
            a.mov_r32_imm32(RCX, u32::from(b));
            a.store_u8_disp(R14, i as i32, RCX);
        }
        a.mov_r64_r64(RDI, R14);
        a.mov_r32_imm32(RSI, name.len() as u32);
        a.mov_r32_imm32(RDX, (O_WRONLY | O_CREAT) as u32);
        a.mov_r32_imm32(RAX, SYS_OPEN as u32);
        a.int81();
        a.store_u32_disp(R13, 8, RAX);
        a.mov_r32_imm32(RCX, 4);
        a.store_u32_disp(R13, 12, RCX);
        a.read_cpl_to_eax();
        a.store_u32_disp(R13, 16, RAX);
        a.jmp(send_reply);
    }

    a.bind(err_einval);
    a.mov_r32_imm32(RAX, EINVAL as u32);
    a.store_u32_disp(R13, 8, RAX);
    a.xor_r32_r32(RCX, RCX);
    a.store_u32_disp(R13, 12, RCX);
    // Fall through into send_reply.

    a.bind(send_reply);
    a.xor_r32_r32(RDI, RDI);
    a.mov_r32_imm32(RSI, DRV_OP_SVC_REPLY as u32);
    a.mov_r64_r64(RDX, R13);
    a.load_u32_disp(R10, R13, 12);
    a.add_r64_imm32(R10, SVC_IPC_HDR_LEN as i32);
    a.mov_r32_imm32(RAX, SYS_DRV_OP as u32);
    a.int81();
    a.jmp(loop_poll);

    a.bind(lbl_dispatch);
    (loop_poll, send_reply, err_einval)
}

fn wrap_service_elf(code_bytes: &[u8]) -> Vec<u8> {
    wrap_service_elf_pages(code_bytes, 1, SVC_DATA_PAGES)
}

pub(crate) fn wrap_service_elf_pages(
    code_bytes: &[u8],
    code_pages: usize,
    data_pages: usize,
) -> Vec<u8> {
    let code_seg_len = code_pages * WORKER_PAGE;
    assert!(
        code_bytes.len() <= code_seg_len,
        "Ring-3 service code exceeds strict W^X text segment"
    );
    let code_file_off = WORKER_PAGE;
    let data_file_off = (1 + code_pages) * WORKER_PAGE;
    let data_va = SVC_CODE_VA + ((code_pages + 1) * WORKER_PAGE) as u64;
    let total_file_len = (1 + code_pages + data_pages) * WORKER_PAGE;
    let mut elf = vec![0u8; total_file_len];

    // ELF64 header: ET_EXEC, EM_X86_64, entry = SVC_CODE_VA, 2 PT_LOAD PHDRs.
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&62u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&SVC_CODE_VA.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&2u16.to_le_bytes());

    // PHDR 0: RX text segment (strict W^X: W=0, X=1).
    write_phdr(
        &mut elf[64..120],
        5,
        code_file_off as u64,
        SVC_CODE_VA,
        code_seg_len as u64,
        code_seg_len as u64,
    );
    // PHDR 1: RW NX data/IPC segment separated by 1 unmapped guard page (strict W^X: W=1, X=0).
    let data_len = (data_pages * WORKER_PAGE) as u64;
    write_phdr(
        &mut elf[120..176],
        6,
        data_file_off as u64,
        data_va,
        data_len,
        data_len,
    );

    elf[code_file_off..code_file_off + code_bytes.len()].copy_from_slice(code_bytes);
    elf
}

fn write_phdr(dst: &mut [u8], flags: u32, offset: u64, vaddr: u64, filesz: u64, memsz: u64) {
    dst[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    dst[4..8].copy_from_slice(&flags.to_le_bytes());
    dst[8..16].copy_from_slice(&offset.to_le_bytes());
    dst[16..24].copy_from_slice(&vaddr.to_le_bytes());
    dst[24..32].copy_from_slice(&vaddr.to_le_bytes());
    dst[32..40].copy_from_slice(&filesz.to_le_bytes());
    dst[40..48].copy_from_slice(&memsz.to_le_bytes());
    dst[48..56].copy_from_slice(&(WORKER_PAGE as u64).to_le_bytes());
}

/// Builds the strict-`W^X` Ring-3 HTTP parser service ELF64 binary.
///
/// Parses untrusted HTTP request lines and headers inside CPL=3, validates method tokens,
/// rejects control characters and `..` path traversal in `path_base`, computes 32-bit FNV-1a
/// over the parsed path, and returns hardware `CS & 3` (`3`) proof with every reply.
pub fn build_ring3_http_service_elf() -> Vec<u8> {
    let mut a = X64Asm::new();
    let (_, send_reply, err_einval) = emit_service_preamble(&mut a, DRV_OP_REG_READ, false);

    let method_loop = a.label();
    let method_done = a.label();
    let method_classify_done = a.label();
    let path_loop = a.label();
    let path_check_dot = a.label();
    let path_not_q = a.label();
    let path_done = a.label();
    let nl_loop = a.label();
    let nl_next = a.label();
    let nl_done = a.label();
    let traversal_hit = a.label();

    // Must be OP_HTTP_PARSE and payload_len >= 4.
    a.cmp_r64_imm32(RAX, i32::from(OP_HTTP_PARSE));
    a.jcc(CC_NE, err_einval);
    a.cmp_r64_imm32(R15, 4);
    a.jcc(CC_B, err_einval);

    // R8 = raw_len, R9 = raw_ptr = R12 + 20.
    a.load_u16_disp(R8, R12, 18);
    a.mov_r64_r64(RAX, R8);
    a.add_r64_imm32(RAX, 4);
    a.cmp_r64_r64(RAX, R15);
    a.jcc(CC_A, err_einval);
    a.cmp_r64_imm32(R8, 0);
    a.jcc(CC_E, err_einval);
    a.mov_r64_r64(R9, R12);
    a.add_r64_imm32(R9, 20);

    // 1. Scan method [0..method_len] until ' ' (0x20), enforcing uppercase ASCII [A-Z] and len 1..=16.
    // RCX = cursor i.
    a.xor_r32_r32(RCX, RCX);
    a.bind(method_loop);
    a.cmp_r64_r64(RCX, R8);
    a.jcc(CC_AE, err_einval);
    a.load_u8_idx(RAX, R9, RCX);
    a.cmp_r64_imm32(RAX, 0x20);
    a.jcc(CC_E, method_done);
    a.cmp_r64_imm32(RAX, b'A' as i32);
    a.jcc(CC_B, err_einval);
    a.cmp_r64_imm32(RAX, b'Z' as i32);
    a.jcc(CC_A, err_einval);
    a.add_r64_imm32(RCX, 1);
    a.cmp_r64_imm32(RCX, 16);
    a.jcc(CC_A, err_einval);
    a.jmp(method_loop);

    a.bind(method_done);
    a.cmp_r64_imm32(RCX, 1);
    a.jcc(CC_B, err_einval);
    // Save method_len at [R14 + 0].
    a.store_u16_disp(R14, 0, RCX);
    // Classify method code into RDX using first byte + length.
    a.load_u8_disp(RAX, R9, 0);
    a.mov_r32_imm32(RDX, 7); // other valid uppercase method
    let try_post = a.label();
    let try_head = a.label();
    let try_opt = a.label();
    let try_put = a.label();
    let try_del = a.label();
    a.cmp_r64_imm32(RAX, b'G' as i32);
    a.jcc(CC_NE, try_post);
    a.cmp_r64_imm32(RCX, 3);
    a.jcc(CC_NE, try_post);
    a.mov_r32_imm32(RDX, 1);
    a.jmp(method_classify_done);

    a.bind(try_post);
    a.cmp_r64_imm32(RAX, b'P' as i32);
    a.jcc(CC_NE, try_head);
    a.cmp_r64_imm32(RCX, 4);
    a.jcc(CC_NE, try_put);
    a.mov_r32_imm32(RDX, 2);
    a.jmp(method_classify_done);

    a.bind(try_put);
    a.cmp_r64_imm32(RCX, 3);
    a.jcc(CC_NE, try_head);
    a.mov_r32_imm32(RDX, 5);
    a.jmp(method_classify_done);

    a.bind(try_head);
    a.cmp_r64_imm32(RAX, b'H' as i32);
    a.jcc(CC_NE, try_opt);
    a.cmp_r64_imm32(RCX, 4);
    a.jcc(CC_NE, try_opt);
    a.mov_r32_imm32(RDX, 3);
    a.jmp(method_classify_done);

    a.bind(try_opt);
    a.cmp_r64_imm32(RAX, b'O' as i32);
    a.jcc(CC_NE, try_del);
    a.cmp_r64_imm32(RCX, 7);
    a.jcc(CC_NE, try_del);
    a.mov_r32_imm32(RDX, 4);
    a.jmp(method_classify_done);

    a.bind(try_del);
    a.cmp_r64_imm32(RAX, b'D' as i32);
    a.jcc(CC_NE, method_classify_done);
    a.cmp_r64_imm32(RCX, 6);
    a.jcc(CC_NE, method_classify_done);
    a.mov_r32_imm32(RDX, 6);

    a.bind(method_classify_done);
    a.store_u8_disp(R14, 2, RDX); // method_code

    // 2. Scan path starting at path_off = RCX + 1.
    // R10 = path_off, RCX = current index, RBX = flags_out (bit0=has_query, bit1=traversal),
    // RBP = path_base_len (u64::MAX until '?'), R11 = fnv32, RSI = prev byte in path_base.
    a.add_r64_imm32(RCX, 1);
    a.cmp_r64_r64(RCX, R8);
    a.jcc(CC_AE, err_einval);
    a.mov_r64_r64(R10, RCX);
    // Require leading '/'.
    a.load_u8_idx(RAX, R9, RCX);
    a.cmp_r64_imm32(RAX, b'/' as i32);
    a.jcc(CC_NE, err_einval);

    a.xor_r32_r32(RBX, RBX);
    a.mov_r32_imm32(RBP, 0xFFFF); // sentinel: no '?' seen yet
    a.mov_r32_imm32(R11, 0x811c_9dc5); // FNV-1a 32-bit offset basis
    a.xor_r32_r32(RSI, RSI); // prev byte

    a.bind(path_loop);
    a.cmp_r64_r64(RCX, R8);
    a.jcc(CC_AE, path_done);
    a.load_u8_idx(RAX, R9, RCX);
    a.cmp_r64_imm32(RAX, 0x20);
    a.jcc(CC_E, path_done);
    a.cmp_r64_imm32(RAX, b'\r' as i32);
    a.jcc(CC_E, path_done);
    a.cmp_r64_imm32(RAX, b'\n' as i32);
    a.jcc(CC_E, path_done);
    // Reject control bytes < 0x20 or DEL (0x7F).
    a.cmp_r64_imm32(RAX, 0x20);
    a.jcc(CC_B, err_einval);
    a.cmp_r64_imm32(RAX, 0x7F);
    a.jcc(CC_E, err_einval);

    // Update FNV-1a 32-bit checksum in R11 over path byte in RAX.
    a.xor_r32_r32(R11, RAX);
    a.imul_r32_imm32(R11, R11, 0x0100_0193);

    // Only check '?' and ".." traversal while still in path_base (RBP == 0xFFFF).
    a.cmp_r64_imm32(RBP, 0xFFFF);
    a.jcc(CC_NE, path_not_q);
    a.cmp_r64_imm32(RAX, b'?' as i32);
    a.jcc(CC_NE, path_check_dot);
    // Found first '?': path_base_len = RCX - R10, flags |= 1.
    a.mov_r64_r64(RBP, RCX);
    a.sub_r64_r64(RBP, R10);
    a.or_r32_imm8(RBX, 1);
    a.jmp(path_not_q);

    a.bind(path_check_dot);
    a.cmp_r64_imm32(RAX, b'.' as i32);
    a.jcc(CC_NE, path_not_q);
    a.cmp_r64_imm32(RSI, b'.' as i32);
    a.jcc(CC_E, traversal_hit);

    a.bind(path_not_q);
    a.mov_r64_r64(RSI, RAX);
    a.add_r64_imm32(RCX, 1);
    a.jmp(path_loop);

    // Reject ".." path traversal in path_base with -EACCES and flags bit 1 set.
    a.bind(traversal_hit);
    a.or_r32_imm8(RBX, 2);
    a.mov_r32_imm32(RAX, EACCES as u32);
    a.store_u32_disp(R13, 8, RAX);
    a.mov_r32_imm32(RAX, Ring3HttpParseReply::WIRE_LEN as u32);
    a.store_u32_disp(R13, 12, RAX);
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX);
    a.load_u8_disp(RAX, R14, 2);
    a.store_u8_disp(R13, 18, RAX);
    a.store_u8_disp(R13, 19, RBX);
    a.load_u16_disp(RAX, R14, 0);
    a.store_u16_disp(R13, 20, RAX);
    a.store_u16_disp(R13, 22, R10);
    a.xor_r32_r32(RAX, RAX);
    a.store_u16_disp(R13, 24, RAX);
    a.store_u16_disp(R13, 26, RAX);
    a.store_u16_disp(R13, 28, RAX);
    a.store_u16_disp(R13, 30, RAX);
    a.store_u32_disp(R13, 32, R11);
    a.jmp(send_reply);

    a.bind(path_done);
    // path_len = RCX - R10; if RBP == 0xFFFF then path_base_len = path_len.
    a.mov_r64_r64(RDX, RCX);
    a.sub_r64_r64(RDX, R10);
    a.cmp_r64_imm32(RDX, 1);
    a.jcc(CC_B, err_einval);
    let base_ok = a.label();
    a.cmp_r64_imm32(RBP, 0xFFFF);
    a.jcc(CC_NE, base_ok);
    a.mov_r64_r64(RBP, RDX);
    a.bind(base_ok);

    // 3. Count header lines ('\n' bytes across raw[0..raw_len]) in RDI.
    a.xor_r32_r32(RDI, RDI);
    a.xor_r32_r32(RCX, RCX);
    a.bind(nl_loop);
    a.cmp_r64_r64(RCX, R8);
    a.jcc(CC_AE, nl_done);
    a.load_u8_idx(RAX, R9, RCX);
    a.cmp_r64_imm32(RAX, b'\n' as i32);
    a.jcc(CC_NE, nl_next);
    a.add_r64_imm32(RDI, 1);
    a.bind(nl_next);
    a.add_r64_imm32(RCX, 1);
    a.jmp(nl_loop);

    a.bind(nl_done);
    // Populate 20-byte Ring3HttpParseReply at [R13 + 16..36].
    a.xor_r32_r32(RAX, RAX);
    a.store_u32_disp(R13, 8, RAX); // status = 0
    a.mov_r32_imm32(RAX, Ring3HttpParseReply::WIRE_LEN as u32);
    a.store_u32_disp(R13, 12, RAX);
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX); // cpl = 3
    a.load_u8_disp(RAX, R14, 2);
    a.store_u8_disp(R13, 18, RAX); // method_code
    a.store_u8_disp(R13, 19, RBX); // flags
    a.load_u16_disp(RAX, R14, 0);
    a.store_u16_disp(R13, 20, RAX); // method_len
    a.store_u16_disp(R13, 22, R10); // path_off
    a.store_u16_disp(R13, 24, RDX); // path_len
    a.store_u16_disp(R13, 26, RBP); // path_base_len
    a.store_u16_disp(R13, 28, RDI); // header_lines
    a.xor_r32_r32(RAX, RAX);
    a.store_u16_disp(R13, 30, RAX); // reserved
    a.store_u32_disp(R13, 32, R11); // path_fnv32
    a.jmp(send_reply);

    let code = a.finish();
    wrap_service_elf(&code)
}

/// Builds the strict-`W^X` Ring-3 Xapian search & top-K document ranking service ELF64 binary.
///
/// Runs inside a read-only workspace with zero device/disk grants: tokenizes untrusted queries in
/// CPL=3, matches case-insensitively against bounded read-only document windows, computes
/// relevance + prefix scores, maintains a sorted top-K hit list, and returns `CS & 3` proof.
pub fn build_ring3_xapian_service_elf() -> Vec<u8> {
    let mut a = X64Asm::new();
    let (_, send_reply, err_einval) = emit_service_preamble(&mut a, DRV_OP_REG_READ, true);

    // Scratch layout at R14 (SVC_SCRATCH_VA):
    // +0x000..+0x080: up to 8 tokens, 16 bytes each: [len: u8, bytes[0..15]]
    // +0x100: tok_count (u64)
    // +0x108: hit_count (u64)
    // +0x110: docs_scanned (u64)
    // +0x118: limit (u64)
    // +0x120: doc_count (u64)
    // +0x128: doc_cursor (u64, offset from R12 + 16)
    // +0x130: cur_doc_id (u32)
    // +0x138: cur_score (u32)
    // +0x140: cur_path_ptr (u64)
    // +0x148: cur_path_len (u64)
    // +0x150: cur_tok_idx (u64)
    // +0x158: cur_matched (u64)
    // +0x160: cur_prefix_bonus (u64)
    const OFF_TOK_COUNT: i32 = 0x100;
    const OFF_HIT_COUNT: i32 = 0x108;
    const OFF_DOCS_SCANNED: i32 = 0x110;
    const OFF_LIMIT: i32 = 0x118;
    const OFF_DOC_COUNT: i32 = 0x120;
    const OFF_DOC_CURSOR: i32 = 0x128;
    const OFF_CUR_DOC_ID: i32 = 0x130;
    const OFF_CUR_SCORE: i32 = 0x138;
    const OFF_CUR_PATH_PTR: i32 = 0x140;
    const OFF_CUR_PATH_LEN: i32 = 0x148;
    const OFF_CUR_TOK_IDX: i32 = 0x150;
    const OFF_CUR_MATCHED: i32 = 0x158;
    const OFF_CUR_PREFIX: i32 = 0x160;

    a.cmp_r64_imm32(RAX, i32::from(OP_XAPIAN_RANK));
    a.jcc(CC_NE, err_einval);
    a.cmp_r64_imm32(R15, 8);
    a.jcc(CC_B, err_einval);

    // limit = [R12 + 17] (clamped 1..=16), query_len = u16 [R12 + 18], doc_count = u16 [R12 + 20].
    a.load_u8_disp(RAX, R12, 17);
    a.cmp_r64_imm32(RAX, 1);
    a.jcc(CC_B, err_einval);
    a.cmp_r64_imm32(RAX, RING3_XAPIAN_MAX_LIMIT as i32);
    a.jcc(CC_A, err_einval);
    a.store_u64_disp(R14, OFF_LIMIT, RAX);

    a.load_u16_disp(R8, R12, 18); // query_len
    a.cmp_r64_imm32(R8, RING3_XAPIAN_MAX_QUERY_BYTES as i32);
    a.jcc(CC_A, err_einval);
    a.mov_r64_r64(RAX, R8);
    a.add_r64_imm32(RAX, 8);
    a.cmp_r64_r64(RAX, R15);
    a.jcc(CC_A, err_einval);
    a.store_u64_disp(R14, OFF_DOC_CURSOR, RAX);

    a.load_u16_disp(RAX, R12, 20); // doc_count
    a.cmp_r64_imm32(RAX, RING3_XAPIAN_MAX_DOCS as i32);
    a.jcc(CC_A, err_einval);
    a.store_u64_disp(R14, OFF_DOC_COUNT, RAX);

    // 1. Tokenize query [R12 + 24 .. R12 + 24 + R8] into up to 8 lowercase ASCII tokens at R14.
    // R9 = query_ptr, RCX = q_idx, RBX = tok_count, RDX = cur_tok_len, RSI = cur_tok_base.
    a.mov_r64_r64(R9, R12);
    a.add_r64_imm32(R9, 24);
    a.xor_r32_r32(RCX, RCX);
    a.xor_r32_r32(RBX, RBX);
    a.xor_r32_r32(RDX, RDX);

    let q_loop = a.label();
    let q_check_lower = a.label();
    let q_check_digit = a.label();
    let q_is_alnum = a.label();
    let q_sep = a.label();
    let q_next = a.label();
    let q_done = a.label();

    a.bind(q_loop);
    a.cmp_r64_r64(RCX, R8);
    a.jcc(CC_AE, q_done);
    a.load_u8_idx(RAX, R9, RCX);
    // Uppercase 'A'..='Z' -> lowercase.
    a.cmp_r64_imm32(RAX, b'A' as i32);
    a.jcc(CC_B, q_check_digit);
    a.cmp_r64_imm32(RAX, b'Z' as i32);
    a.jcc(CC_A, q_check_lower);
    a.add_r64_imm32(RAX, 32);
    a.jmp(q_is_alnum);

    a.bind(q_check_lower);
    a.cmp_r64_imm32(RAX, b'a' as i32);
    a.jcc(CC_B, q_sep);
    a.cmp_r64_imm32(RAX, b'z' as i32);
    a.jcc(CC_A, q_sep);
    a.jmp(q_is_alnum);

    a.bind(q_check_digit);
    a.cmp_r64_imm32(RAX, b'0' as i32);
    a.jcc(CC_B, q_sep);
    a.cmp_r64_imm32(RAX, b'9' as i32);
    a.jcc(CC_A, q_sep);

    a.bind(q_is_alnum);
    a.cmp_r64_imm32(RBX, 8);
    a.jcc(CC_AE, q_next);
    a.cmp_r64_imm32(RDX, 15);
    a.jcc(CC_AE, q_next);
    // Store byte at R14 + (RBX << 4) + 1 + RDX.
    a.mov_r64_r64(RSI, RBX);
    a.shl_r64_imm8(RSI, 4);
    a.add_r64_r64(RSI, RDX);
    a.add_r64_imm32(RSI, 1);
    a.store_u8_idx(R14, RSI, RAX);
    a.add_r64_imm32(RDX, 1);
    a.jmp(q_next);

    a.bind(q_sep);
    a.cmp_r64_imm32(RDX, 0);
    a.jcc(CC_E, q_next);
    a.mov_r64_r64(RSI, RBX);
    a.shl_r64_imm8(RSI, 4);
    a.store_u8_idx(R14, RSI, RDX);
    a.add_r64_imm32(RBX, 1);
    a.xor_r32_r32(RDX, RDX);

    a.bind(q_next);
    a.add_r64_imm32(RCX, 1);
    a.jmp(q_loop);

    a.bind(q_done);
    let q_flush_done = a.label();
    a.cmp_r64_imm32(RDX, 0);
    a.jcc(CC_E, q_flush_done);
    a.cmp_r64_imm32(RBX, 8);
    a.jcc(CC_AE, q_flush_done);
    a.mov_r64_r64(RSI, RBX);
    a.shl_r64_imm8(RSI, 4);
    a.store_u8_idx(R14, RSI, RDX);
    a.add_r64_imm32(RBX, 1);
    a.bind(q_flush_done);
    a.store_u64_disp(R14, OFF_TOK_COUNT, RBX);
    a.xor_r32_r32(RAX, RAX);
    a.store_u64_disp(R14, OFF_HIT_COUNT, RAX);
    a.store_u64_disp(R14, OFF_DOCS_SCANNED, RAX);

    // 2. Scan each candidate document entry and rank top-K into [R13 + 24..].
    let doc_loop = a.label();
    let doc_done = a.label();
    let tok_loop = a.label();
    let tok_done = a.label();
    let pos_loop = a.label();
    let cmp_loop = a.label();
    let cmp_char_ready = a.label();
    let pos_next = a.label();
    let tok_matched = a.label();
    let tok_next = a.label();
    let doc_skip = a.label();
    let insert_full = a.label();
    let insert_bubble = a.label();
    let insert_done = a.label();

    a.bind(doc_loop);
    a.load_u64_disp(RAX, R14, OFF_DOCS_SCANNED);
    a.load_u64_disp(RCX, R14, OFF_DOC_COUNT);
    a.cmp_r64_r64(RAX, RCX);
    a.jcc(CC_AE, doc_done);

    // Validate cursor + 10 <= R15.
    a.load_u64_disp(R8, R14, OFF_DOC_CURSOR);
    a.mov_r64_r64(RAX, R8);
    a.add_r64_imm32(RAX, 10);
    a.cmp_r64_r64(RAX, R15);
    a.jcc(CC_A, err_einval);

    // R9 = entry_ptr = R12 + 16 + R8.
    a.mov_r64_r64(R9, R12);
    a.add_r64_imm32(R9, 16);
    a.add_r64_r64(R9, R8);

    a.load_u32_disp(RAX, R9, 0);
    a.store_u32_disp(R14, OFF_CUR_DOC_ID, RAX);
    a.load_u32_disp(RAX, R9, 4);
    a.store_u32_disp(R14, OFF_CUR_SCORE, RAX);
    a.load_u16_disp(R10, R9, 8); // path_len

    // Validate cursor + 10 + path_len <= R15.
    a.mov_r64_r64(RAX, R8);
    a.add_r64_imm32(RAX, 10);
    a.add_r64_r64(RAX, R10);
    a.cmp_r64_r64(RAX, R15);
    a.jcc(CC_A, err_einval);
    a.store_u64_disp(R14, OFF_DOC_CURSOR, RAX);

    a.load_u64_disp(RAX, R14, OFF_DOCS_SCANNED);
    a.add_r64_imm32(RAX, 1);
    a.store_u64_disp(R14, OFF_DOCS_SCANNED, RAX);

    a.add_r64_imm32(R9, 10); // path_ptr
    a.store_u64_disp(R14, OFF_CUR_PATH_PTR, R9);
    a.store_u64_disp(R14, OFF_CUR_PATH_LEN, R10);
    a.xor_r32_r32(RAX, RAX);
    a.store_u64_disp(R14, OFF_CUR_TOK_IDX, RAX);
    a.store_u64_disp(R14, OFF_CUR_MATCHED, RAX);
    a.store_u64_disp(R14, OFF_CUR_PREFIX, RAX);

    // Match each token against cur_path case-insensitively.
    a.bind(tok_loop);
    a.load_u64_disp(RAX, R14, OFF_CUR_TOK_IDX);
    a.load_u64_disp(RCX, R14, OFF_TOK_COUNT);
    a.cmp_r64_r64(RAX, RCX);
    a.jcc(CC_AE, tok_done);

    // RDI = tok_base = R14 + (tok_idx << 4), R11 = tok_len = [RDI + 0].
    a.mov_r64_r64(RDI, RAX);
    a.shl_r64_imm8(RDI, 4);
    a.add_r64_r64(RDI, R14);
    a.load_u8_disp(R11, RDI, 0);
    a.cmp_r64_imm32(R11, 0);
    a.jcc(CC_E, tok_next);
    a.load_u64_disp(R10, R14, OFF_CUR_PATH_LEN);
    a.cmp_r64_r64(R11, R10);
    a.jcc(CC_A, tok_next);

    // R8 = max_pos = path_len - tok_len, RBX = pos = 0, R9 = path_ptr.
    a.mov_r64_r64(R8, R10);
    a.sub_r64_r64(R8, R11);
    a.xor_r32_r32(RBX, RBX);
    a.load_u64_disp(R9, R14, OFF_CUR_PATH_PTR);

    a.bind(pos_loop);
    a.cmp_r64_r64(RBX, R8);
    a.jcc(CC_A, tok_next);
    // Compare j = 0..R11: path[RBX + j] (lowercased) vs tok[1 + j].
    a.xor_r32_r32(RCX, RCX);
    a.bind(cmp_loop);
    a.cmp_r64_r64(RCX, R11);
    a.jcc(CC_AE, tok_matched);
    a.mov_r64_r64(RSI, RBX);
    a.add_r64_r64(RSI, RCX);
    a.load_u8_idx(RAX, R9, RSI);
    a.cmp_r64_imm32(RAX, b'A' as i32);
    a.jcc(CC_B, cmp_char_ready);
    a.cmp_r64_imm32(RAX, b'Z' as i32);
    a.jcc(CC_A, cmp_char_ready);
    a.add_r64_imm32(RAX, 32);
    a.bind(cmp_char_ready);
    a.mov_r64_r64(RDX, RCX);
    a.add_r64_imm32(RDX, 1);
    a.load_u8_idx(RBP, RDI, RDX);
    a.cmp_r64_r64(RAX, RBP);
    a.jcc(CC_NE, pos_next);
    a.add_r64_imm32(RCX, 1);
    a.jmp(cmp_loop);

    a.bind(pos_next);
    a.add_r64_imm32(RBX, 1);
    a.jmp(pos_loop);

    a.bind(tok_matched);
    a.load_u64_disp(RAX, R14, OFF_CUR_MATCHED);
    a.add_r64_imm32(RAX, 1);
    a.store_u64_disp(R14, OFF_CUR_MATCHED, RAX);
    // Award prefix bonus (50) when token 0 matches at pos == 0 or right after '/'.
    a.load_u64_disp(RAX, R14, OFF_CUR_TOK_IDX);
    a.cmp_r64_imm32(RAX, 0);
    a.jcc(CC_NE, tok_next);
    let award_prefix = a.label();
    a.cmp_r64_imm32(RBX, 0);
    a.jcc(CC_E, award_prefix);
    a.mov_r64_r64(RSI, RBX);
    a.sub_r64_imm32(RSI, 1);
    a.load_u8_idx(RAX, R9, RSI);
    a.cmp_r64_imm32(RAX, b'/' as i32);
    a.jcc(CC_NE, tok_next);
    a.bind(award_prefix);
    a.mov_r32_imm32(RAX, 50);
    a.store_u64_disp(R14, OFF_CUR_PREFIX, RAX);

    a.bind(tok_next);
    a.load_u64_disp(RAX, R14, OFF_CUR_TOK_IDX);
    a.add_r64_imm32(RAX, 1);
    a.store_u64_disp(R14, OFF_CUR_TOK_IDX, RAX);
    a.jmp(tok_loop);

    a.bind(tok_done);
    // score = base_score + matched * 100 + prefix_bonus; skip if matched == 0 && base_score == 0.
    a.load_u64_disp(RCX, R14, OFF_CUR_MATCHED);
    a.load_u32_disp(RAX, R14, OFF_CUR_SCORE);
    let keep_doc = a.label();
    a.cmp_r64_imm32(RCX, 0);
    a.jcc(CC_NE, keep_doc);
    a.cmp_r64_imm32(RAX, 0);
    a.jcc(CC_E, doc_skip);
    a.bind(keep_doc);
    a.imul_r32_imm32(RCX, RCX, 100);
    a.add_r64_r64(RAX, RCX);
    a.load_u64_disp(RDX, R14, OFF_CUR_PREFIX);
    a.add_r64_r64(RAX, RDX);
    a.store_u32_disp(R14, OFF_CUR_SCORE, RAX); // RAX = final score

    // Insert (cur_doc_id, score) into sorted top-K table at [R13 + 24 + idx*8].
    // R8 = hit_count, R9 = limit, R10 = cur_doc_id, RAX = cur_score.
    a.load_u64_disp(R8, R14, OFF_HIT_COUNT);
    a.load_u64_disp(R9, R14, OFF_LIMIT);
    a.load_u32_disp(R10, R14, OFF_CUR_DOC_ID);
    a.cmp_r64_r64(R8, R9);
    a.jcc(CC_AE, insert_full);
    // Append at slot idx = R8, hit_count = R8 + 1.
    a.mov_r64_r64(RBX, R8);
    a.add_r64_imm32(R8, 1);
    a.store_u64_disp(R14, OFF_HIT_COUNT, R8);
    a.mov_r64_r64(RDI, RBX);
    a.shl_r64_imm8(RDI, 3);
    a.add_r64_r64(RDI, R13);
    a.store_u32_disp(RDI, 24, R10);
    a.store_u32_disp(RDI, 28, RAX);
    a.jmp(insert_bubble);

    a.bind(insert_full);
    // Replace last slot (idx = R9 - 1) only if better (score > last.score || (eq && doc_id < last.id)).
    a.mov_r64_r64(RBX, R9);
    a.sub_r64_imm32(RBX, 1);
    a.mov_r64_r64(RDI, RBX);
    a.shl_r64_imm8(RDI, 3);
    a.add_r64_r64(RDI, R13);
    a.load_u32_disp(RDX, RDI, 28); // last.score
    let replace_last = a.label();
    a.cmp_r32_r32(RAX, RDX);
    a.jcc(CC_A, replace_last);
    a.jcc(CC_B, insert_done);
    a.load_u32_disp(RSI, RDI, 24); // last.doc_id
    a.cmp_r32_r32(R10, RSI);
    a.jcc(CC_AE, insert_done);
    a.bind(replace_last);
    a.store_u32_disp(RDI, 24, R10);
    a.store_u32_disp(RDI, 28, RAX);

    // Bubble slot RBX backwards while RBX > 0 and slot[RBX] outranks slot[RBX - 1].
    a.bind(insert_bubble);
    a.cmp_r64_imm32(RBX, 0);
    a.jcc(CC_E, insert_done);
    a.mov_r64_r64(RDI, RBX);
    a.shl_r64_imm8(RDI, 3);
    a.add_r64_r64(RDI, R13);
    // cur = [RDI + 24..32], prev = [RDI + 16..24].
    a.load_u32_disp(RAX, RDI, 28); // cur.score
    a.load_u32_disp(RDX, RDI, 20); // prev.score
    let do_swap = a.label();
    a.cmp_r32_r32(RAX, RDX);
    a.jcc(CC_A, do_swap);
    a.jcc(CC_B, insert_done);
    a.load_u32_disp(RCX, RDI, 24); // cur.doc_id
    a.load_u32_disp(RSI, RDI, 16); // prev.doc_id
    a.cmp_r32_r32(RCX, RSI);
    a.jcc(CC_AE, insert_done);
    a.bind(do_swap);
    a.load_u64_disp(R8, RDI, 24);
    a.load_u64_disp(R9, RDI, 16);
    a.store_u64_disp(RDI, 16, R8);
    a.store_u64_disp(RDI, 24, R9);
    a.sub_r64_imm32(RBX, 1);
    a.jmp(insert_bubble);

    a.bind(insert_done);
    a.bind(doc_skip);
    a.jmp(doc_loop);

    // 3. Emit reply header [cpl: u16, tok_count: u16, hit_count: u16, docs_scanned: u16].
    a.bind(doc_done);
    a.xor_r32_r32(RAX, RAX);
    a.store_u32_disp(R13, 8, RAX); // status = 0
    a.load_u64_disp(RCX, R14, OFF_HIT_COUNT);
    a.mov_r64_r64(RDX, RCX);
    a.shl_r64_imm8(RDX, 3);
    a.add_r64_imm32(RDX, 8);
    a.store_u32_disp(R13, 12, RDX); // payload_len = 8 + hit_count * 8
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX);
    a.load_u64_disp(RAX, R14, OFF_TOK_COUNT);
    a.store_u16_disp(R13, 18, RAX);
    a.store_u16_disp(R13, 20, RCX);
    a.load_u64_disp(RAX, R14, OFF_DOCS_SCANNED);
    a.store_u16_disp(R13, 22, RAX);
    a.jmp(send_reply);

    let code = a.finish();
    wrap_service_elf(&code)
}

/// Builds the strict-`W^X` Ring-3 Qwen inference orchestration, chunk-planning, and greedy argmax
/// token-sampling service ELF64 binary.
///
/// Runs inside a private CR3 with zero raw PCI/BAR0/VRAM grants: computes bounded deadline-paced
/// GPU chunk splits, runs signed 32-bit greedy argmax sampling over quantized logits, supports
/// a rogue-unchunked probe proving Ring-0 fail-closed validation, and returns `CS & 3` proof.
pub fn build_ring3_qwen_service_elf() -> Vec<u8> {
    let mut a = X64Asm::new();
    let (_, send_reply, err_einval) = emit_service_preamble(&mut a, DRV_OP_PCI_MMIO_READ, false);

    let op_plan = a.label();
    let op_argmax = a.label();
    let op_rogue = a.label();

    a.cmp_r64_imm32(RAX, i32::from(OP_QWEN_PLAN_CHUNKS));
    a.jcc(CC_E, op_plan);
    a.cmp_r64_imm32(RAX, i32::from(OP_QWEN_ARGMAX));
    a.jcc(CC_E, op_argmax);
    a.cmp_r64_imm32(RAX, i32::from(OP_QWEN_ROGUE_UNCHUNKED));
    a.jcc(CC_E, op_rogue);
    a.jmp(err_einval);

    // ---- OP_QWEN_PLAN_CHUNKS (20 bytes) ----
    // [R12+17]=compositor_active, [R12+20]=total_units, [R12+24]=max_units_per_chunk,
    // [R12+28]=deadline_us, [R12+32]=us_per_unit.
    a.bind(op_plan);
    a.cmp_r64_imm32(R15, 20);
    a.jcc(CC_B, err_einval);
    a.load_u8_disp(R11, R12, 17); // compositor_active
    a.load_u32_disp(R8, R12, 20); // total_work_units
    a.load_u32_disp(R9, R12, 24); // max_units_per_chunk
    a.load_u32_disp(RAX, R12, 28); // deadline_us
    a.load_u32_disp(RCX, R12, 32); // us_per_unit
    a.cmp_r64_imm32(R8, 0);
    a.jcc(CC_E, err_einval);
    a.cmp_r64_imm32(R9, 0);
    a.jcc(CC_E, err_einval);
    // Clamp us_per_unit >= 1.
    let us_ok = a.label();
    a.cmp_r64_imm32(RCX, 0);
    a.jcc(CC_NE, us_ok);
    a.mov_r32_imm32(RCX, 1);
    a.bind(us_ok);
    // budget_units = max(1, deadline_us / us_per_unit).
    a.xor_r32_r32(RDX, RDX);
    a.div_r32(RCX);
    let budget_ok = a.label();
    a.cmp_r64_imm32(RAX, 0);
    a.jcc(CC_NE, budget_ok);
    a.mov_r32_imm32(RAX, 1);
    a.bind(budget_ok);
    // eff_chunk (R10) = min(max_units_per_chunk, budget_units if compositor_active else max).
    a.mov_r64_r64(R10, R9);
    let eff_ready = a.label();
    a.cmp_r64_imm32(R11, 0);
    a.jcc(CC_E, eff_ready);
    a.cmp_r64_r64(RAX, R10);
    a.jcc(CC_AE, eff_ready);
    a.mov_r64_r64(R10, RAX);
    a.bind(eff_ready);

    // Emit chunk descriptors at [R13 + 24 + chunk_idx * 12]:
    // offset = RBX, chunk_count = RCX, write_ptr = RDI.
    a.xor_r32_r32(RBX, RBX);
    a.xor_r32_r32(RCX, RCX);
    a.mov_r64_r64(RDI, R13);
    a.add_r64_imm32(RDI, 24);
    let chunk_loop = a.label();
    let chunk_done = a.label();
    a.bind(chunk_loop);
    a.cmp_r64_r64(RBX, R8);
    a.jcc(CC_AE, chunk_done);
    a.cmp_r64_imm32(RCX, RING3_QWEN_MAX_CHUNKS as i32);
    a.jcc(CC_AE, chunk_done);
    // units (RDX) = min(R10, R8 - RBX).
    a.mov_r64_r64(RDX, R8);
    a.sub_r64_r64(RDX, RBX);
    let units_ok = a.label();
    a.cmp_r64_r64(RDX, R10);
    a.jcc(CC_BE, units_ok);
    a.mov_r64_r64(RDX, R10);
    a.bind(units_ok);
    a.store_u32_disp(RDI, 0, RBX); // offset
    a.store_u32_disp(RDI, 4, RDX); // units
    // yield_after = 1 if offset + units < total else 0.
    a.mov_r64_r64(RSI, RBX);
    a.add_r64_r64(RSI, RDX);
    a.xor_r32_r32(RBP, RBP);
    let no_yield = a.label();
    a.cmp_r64_r64(RSI, R8);
    a.jcc(CC_AE, no_yield);
    a.mov_r32_imm32(RBP, 1);
    a.bind(no_yield);
    a.store_u32_disp(RDI, 8, RBP);
    a.add_r64_r64(RBX, RDX);
    a.add_r64_imm32(RCX, 1);
    a.add_r64_imm32(RDI, 12);
    a.jmp(chunk_loop);

    a.bind(chunk_done);
    a.xor_r32_r32(RAX, RAX);
    a.store_u32_disp(R13, 8, RAX); // status = 0
    // payload_len = 8 + chunk_count * 12.
    a.imul_r32_imm32(RDX, RCX, 12);
    a.add_r64_imm32(RDX, 8);
    a.store_u32_disp(R13, 12, RDX);
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX);
    a.store_u16_disp(R13, 18, RCX);
    a.store_u32_disp(R13, 20, R10);
    a.jmp(send_reply);

    // ---- OP_QWEN_ARGMAX (4 + vocab_count * 4 bytes) ----
    a.bind(op_argmax);
    a.cmp_r64_imm32(R15, 8);
    a.jcc(CC_B, err_einval);
    a.load_u16_disp(R8, R12, 18); // vocab_count
    a.cmp_r64_imm32(R8, 1);
    a.jcc(CC_B, err_einval);
    a.cmp_r64_imm32(R8, RING3_QWEN_MAX_LOGITS as i32);
    a.jcc(CC_A, err_einval);
    a.mov_r64_r64(RAX, R8);
    a.shl_r64_imm8(RAX, 2);
    a.add_r64_imm32(RAX, 4);
    a.cmp_r64_r64(RAX, R15);
    a.jcc(CC_A, err_einval);

    // R9 = logits_ptr = R12 + 20, R10 = best_idx = 0, R11 = best_val = logits[0], RCX = 1.
    a.mov_r64_r64(R9, R12);
    a.add_r64_imm32(R9, 20);
    a.xor_r32_r32(R10, R10);
    a.load_u32_disp(R11, R9, 0);
    a.mov_r32_imm32(RCX, 1);
    let argmax_loop = a.label();
    let argmax_next = a.label();
    let argmax_done = a.label();
    a.bind(argmax_loop);
    a.cmp_r64_r64(RCX, R8);
    a.jcc(CC_AE, argmax_done);
    a.load_u32_idx4(RDX, R9, RCX);
    // Signed 32-bit comparison: if RDX > R11 then update best.
    a.cmp_r32_r32(RDX, R11);
    a.jcc(CC_LE, argmax_next);
    a.mov_r64_r64(R11, RDX);
    a.mov_r64_r64(R10, RCX);
    a.bind(argmax_next);
    a.add_r64_imm32(RCX, 1);
    a.jmp(argmax_loop);

    a.bind(argmax_done);
    a.xor_r32_r32(RAX, RAX);
    a.store_u32_disp(R13, 8, RAX);
    a.mov_r32_imm32(RAX, 12);
    a.store_u32_disp(R13, 12, RAX);
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX);
    a.store_u16_disp(R13, 18, R8);
    a.store_u32_disp(R13, 20, R10);
    a.store_u32_disp(R13, 24, R11);
    a.jmp(send_reply);

    // ---- OP_QWEN_ROGUE_UNCHUNKED (emits 1 oversized unchunked entry of 9999 units) ----
    a.bind(op_rogue);
    a.xor_r32_r32(RAX, RAX);
    a.store_u32_disp(R13, 8, RAX);
    a.mov_r32_imm32(RAX, 20);
    a.store_u32_disp(R13, 12, RAX);
    a.read_cpl_to_eax();
    a.store_u16_disp(R13, 16, RAX);
    a.mov_r32_imm32(RAX, 1);
    a.store_u16_disp(R13, 18, RAX); // chunk_count = 1
    a.mov_r32_imm32(RAX, 9999);
    a.store_u32_disp(R13, 20, RAX); // eff_chunk = 9999
    a.xor_r32_r32(RAX, RAX);
    a.store_u32_disp(R13, 24, RAX); // offset = 0
    a.mov_r32_imm32(RAX, 9999);
    a.store_u32_disp(R13, 28, RAX); // units = 9999 (> hard ceiling!)
    a.xor_r32_r32(RAX, RAX);
    a.store_u32_disp(R13, 32, RAX); // yield_after = 0
    a.jmp(send_reply);

    let code = a.finish();
    wrap_service_elf(&code)
}

// ============================================================================
// Zero-`format!` Telemetry JSON Encoders
// ============================================================================

/// Read-only status view for one isolated Ring-3 core service.
#[derive(Clone, Copy, Debug)]
pub struct CoreServiceStatusView {
    pub kind: CoreRing3ServiceKind,
    pub state: ServiceHealthState,
    pub persistent: bool,
    pub instance_id: u64,
    pub cr3: u64,
    pub cpl_verified: bool,
    pub memory_limit: usize,
    pub bytes: usize,
    pub peak_bytes: usize,
    pub requests_served: u64,
    pub faults_trapped: u64,
    pub timeouts_trapped: u64,
    pub oversized_rejected: u64,
    pub unauthorized_denied: u64,
    pub restarts_completed: u64,
    pub last_fault_vector: Option<u64>,
    pub leaked_bytes_total: u64,
    pub active_grants_after: usize,
    pub last_cpu_ns: u64,
}

/// Appends `"true"` or `"false"` into `out` without `format!`.
#[inline]
pub fn push_json_bool(out: &mut String, v: bool) {
    push_bool(out, v);
}

/// Appends `"0x"` followed by 16 lowercase hex digits into `out` without `format!`.
#[inline]
pub fn push_json_hex_u64(out: &mut String, v: u64) {
    push_hex_u64_0x16(out, v);
}

/// Appends one Ring-3 core service JSON object into `out` without `format!`.
pub fn push_core_service_status_json_into(out: &mut String, v: &CoreServiceStatusView) {
    out.push_str("{\"name\":\"");
    out.push_str(v.kind.as_str());
    out.push_str("\",\"state\":\"");
    out.push_str(v.state.as_str());
    out.push_str("\",\"persistent\":");
    push_bool(out, v.persistent);
    out.push_str(",\"instance_id\":");
    write_u64_dec_into(out, v.instance_id);
    out.push_str(",\"cr3\":\"");
    push_hex_u64_0x16(out, v.cr3);
    out.push_str("\",\"cpl_verified\":");
    push_bool(out, v.cpl_verified);
    out.push_str(",\"memory_limit\":");
    write_u64_dec_into(out, v.memory_limit as u64);
    out.push_str(",\"bytes\":");
    write_u64_dec_into(out, v.bytes as u64);
    out.push_str(",\"peak_bytes\":");
    write_u64_dec_into(out, v.peak_bytes as u64);
    out.push_str(",\"requests_served\":");
    write_u64_dec_into(out, v.requests_served);
    out.push_str(",\"faults_trapped\":");
    write_u64_dec_into(out, v.faults_trapped);
    out.push_str(",\"timeouts_trapped\":");
    write_u64_dec_into(out, v.timeouts_trapped);
    out.push_str(",\"oversized_rejected\":");
    write_u64_dec_into(out, v.oversized_rejected);
    out.push_str(",\"unauthorized_denied\":");
    write_u64_dec_into(out, v.unauthorized_denied);
    out.push_str(",\"restarts_completed\":");
    write_u64_dec_into(out, v.restarts_completed);
    out.push_str(",\"last_fault_vector\":");
    match v.last_fault_vector {
        Some(vec) => write_u64_dec_into(out, vec),
        None => out.push_str("null"),
    }
    out.push_str(",\"leaked_bytes_total\":");
    write_u64_dec_into(out, v.leaked_bytes_total);
    out.push_str(",\"active_grants_after\":");
    write_u64_dec_into(out, v.active_grants_after as u64);
    out.push_str(",\"last_cpu_ns\":");
    write_u64_dec_into(out, v.last_cpu_ns);
    out.push('}');
}

/// Appends the `ChunkedGpuTelemetry` JSON object into `out` without `format!`.
pub fn push_chunked_gpu_telemetry_json_into(
    out: &mut String,
    t: &ChunkedGpuTelemetry,
    policy: &GpuChunkPolicy,
    nvgpu_submitted: u64,
    nvgpu_rejected: u64,
) {
    out.push_str("{\"max_work_units_per_chunk\":");
    write_u64_dec_into(out, u64::from(policy.max_work_units_per_chunk));
    out.push_str(",\"max_chunk_deadline_us\":");
    write_u64_dec_into(out, policy.max_chunk_deadline_us);
    out.push_str(",\"max_total_work_units\":");
    write_u64_dec_into(out, u64::from(policy.max_total_work_units));
    out.push_str(",\"max_inflight_chunks\":");
    write_u64_dec_into(out, u64::from(policy.max_inflight_chunks));
    out.push_str(",\"jobs_admitted\":");
    write_u64_dec_into(out, t.jobs_admitted);
    out.push_str(",\"jobs_completed\":");
    write_u64_dec_into(out, t.jobs_completed);
    out.push_str(",\"chunks_dispatched\":");
    write_u64_dec_into(out, t.chunks_dispatched);
    out.push_str(",\"chunks_completed\":");
    write_u64_dec_into(out, t.chunks_completed);
    out.push_str(",\"compositor_yields\":");
    write_u64_dec_into(out, t.compositor_yields);
    out.push_str(",\"unchunked_rejected\":");
    write_u64_dec_into(out, t.unchunked_rejected);
    out.push_str(",\"oversized_rejected\":");
    write_u64_dec_into(out, t.oversized_rejected);
    out.push_str(",\"chunks_revoked\":");
    write_u64_dec_into(out, t.chunks_revoked);
    out.push_str(",\"active_jobs\":");
    write_u64_dec_into(out, t.active_jobs as u64);
    out.push_str(",\"active_inflight_chunks\":");
    write_u64_dec_into(out, t.active_inflight_chunks as u64);
    out.push_str(",\"ewma_us_per_unit\":");
    write_u64_dec_into(out, t.ewma_us_per_unit);
    out.push_str(",\"nvgpu_chunks_submitted\":");
    write_u64_dec_into(out, nvgpu_submitted);
    out.push_str(",\"nvgpu_chunks_rejected\":");
    write_u64_dec_into(out, nvgpu_rejected);
    out.push('}');
}
