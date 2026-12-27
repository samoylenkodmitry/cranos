//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 27 runtime:
//! - **Shared-GPU Time-Sliced Arbiter** ([`VtxSharedGpuArbiter`]): mediates concurrent GPU work
//!   across `VrFrame` (90–120 Hz), `InteractiveDisplay` (60 Hz / `16.6 ms`), and preemptible
//!   `LlmCompute` quanta without exclusive lock starvation, enforcing per-container VRAM quotas,
//!   command-ring bounds, watchdog timeout detection, and deterministic
//!   `hang -> preempt/reset -> VRAM reclaim -> restart` recovery (`0` steady-state heap allocs).
//! - **Calibrated Dual-Sensor Thermal Governor** ([`VtxDualSensorThermalGovernor`]): maps a fast
//!   BAR0 die sensor onto the board EC thermal scale via an online calibrated offset + EC lag
//!   guard, producing smooth micro-rest duty ratios (`work_share_bps: 0..=10000`) with `0` pauses
//!   `>= 1 s`, calibrated peak `<= 89.0 °C`, and fail-closed rejection of spoofed/stale/oob sensors.
//! - **Capability-Gated Zero-Copy Capture Ring** ([`VtxCapabilityCaptureRing`]): enforces
//!   generation-tagged `DesktopSurface`, `SingleWindow(id)`, and `VrEyeBuffer` capture leases,
//!   failing closed on unauthorized VRAM reads, revoked grants, scope escalations, and forged tokens.
//! - **`CRNVTX27` Authenticated Telemetry Receipt** ([`CrnVtx27ReceiptSealer`]) & fail-closed
//!   [`VtxGpuArbiterCaptureSummary`] with cached pre-expanded AES-256-GCM schedule and zero-alloc
//!   JSON serialization (`write_json_into`).

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;
use crate::vtx_ipc_build_budget::VTX_INTERACTIVE_FRAME_BUDGET_US;

// ============================================================================
// Phase 27 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 27 telemetry receipts (`"CRNVTX27"`).
pub const CRNVTX27_MAGIC: [u8; 8] = *b"CRNVTX27";
/// Wire format version for `CRNVTX27` receipts.
pub const CRNVTX27_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX27` telemetry receipt (`160 B`).
pub const CRNVTX27_RECEIPT_BYTES: usize = 160;

/// Maximum concurrent GPU clients tracked inline by [`VtxSharedGpuArbiter`].
pub const VTX_GPU_MAX_CLIENTS: usize = 8;
/// Maximum concurrent VRAM allocation handles tracked inline by [`VtxSharedGpuArbiter`].
pub const VTX_GPU_MAX_VRAM_HANDLES: usize = 32;
/// Minimum VRAM allocation granularity (`4 KiB`).
pub const VTX_GPU_VRAM_PAGE_BYTES: u64 = 4096;

/// VR frame preemption guard: LLM quanta yield when CranVR has `<= 2.5 ms` before deadline.
pub const VTX_VR_PREEMPT_GUARD_US: u64 = 2_500;
/// Display preemption guard: LLM quanta yield when 60 Hz display has `<= 4.0 ms` before deadline.
pub const VTX_DISPLAY_PREEMPT_GUARD_US: u64 = 4_000;

/// Minimum physically valid sensor reading (`-10.0 °C`, tenths of a degree Celsius).
pub const VTX_THERMAL_SENSOR_MIN_TENTHS: i32 = -100;
/// Maximum physically valid sensor reading (`125.0 °C`, tenths of a degree Celsius).
pub const VTX_THERMAL_SENSOR_MAX_TENTHS: i32 = 1_250;
/// Smooth pacing ramp start threshold (`76.0 °C`, tenths of a degree Celsius).
pub const VTX_THERMAL_PACE_START_C_TENTHS: i32 = 760;
/// Calibrated thermal ceiling (`89.0 °C`, tenths of a degree Celsius).
pub const VTX_THERMAL_MAX_SAFE_C_TENTHS: i32 = 890;
/// Maximum allowed sensor sample gap before stale-sensor fail-closed rejection (`500 ms`).
pub const VTX_THERMAL_MAX_STALE_MS: u64 = 500;
/// Maximum allowed calibration offset magnitude (`±15.0 °C`, tenths of a degree Celsius).
pub const VTX_THERMAL_MAX_OFFSET_TENTHS: i32 = 150;
/// Maximum physical delta between BAR0 die and EC readings (`25.0 °C`, tenths).
pub const VTX_THERMAL_MAX_DIE_EC_DELTA_TENTHS: i32 = 250;
/// Micro-rest pacing window (`20 ms`) ensuring every thermal rest pause is far below `1 s`.
pub const VTX_THERMAL_MICRO_CYCLE_US: u64 = 20_000;
/// Minimum duty ratio in basis points (`15%` trickle = `1,500 bps`) preventing hard stalls.
pub const VTX_THERMAL_MIN_WORK_SHARE_BPS: u16 = 1_500;
/// Full-speed duty ratio in basis points (`100%` = `10,000 bps`).
pub const VTX_THERMAL_FULL_WORK_SHARE_BPS: u16 = 10_000;

/// Maximum inline capability capture grants tracked by [`VtxCapabilityCaptureRing`].
pub const VTX_CAPTURE_MAX_GRANTS: usize = 16;

/// Minimum valid capture operations required by Phase 27 verification.
pub const VTX_MIN_VALID_CAPTURES: u64 = 300;
/// Minimum invalid capture/GPU probes rejected by Phase 27 verification.
pub const VTX_MIN_INVALID_CAPTURE_PROBES: u64 = 1_000;
/// Minimum deterministic GPU fault recoveries required by Phase 27 verification.
pub const VTX_MIN_GPU_FAULT_RECOVERIES: u32 = 100;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

#[inline]
fn range_contains(base: u64, size: u64, addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let Some(g_end) = base.checked_add(size) else {
        return false;
    };
    addr >= base && end <= g_end
}

// ============================================================================
// Part 1: Shared-GPU Time-Sliced Arbiter (`VtxSharedGpuArbiter`)
// ============================================================================

/// GPU submission priority class mediated by [`VtxSharedGpuArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GpuPriorityClass {
    /// CranVR 90–120 Hz stereo eye rendering (`8.3–11.1 ms` deadline).
    VrFrame = 0,
    /// Linux/desktop 60 Hz interactive compositor (`16.6 ms` deadline).
    InteractiveDisplay = 1,
    /// Preemptible LLM compute token quanta yielding immediately for VR/Display deadlines.
    LlmCompute = 2,
}

/// Lifecycle state of a registered GPU client container.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum GpuClientState {
    #[default]
    Detached = 0,
    Active = 1,
    Hung = 2,
    Resetting = 3,
}

/// Outcome of one mediated GPU work submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuSubmitOutcome {
    /// Work quantum executed within ring, quota, and watchdog bounds.
    Executed,
    /// Preemptible LLM quantum yielded cleanly to preserve an approaching Display/VR deadline.
    PreemptedForInteractive,
}

/// Fail-closed error returned by [`VtxSharedGpuArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuArbiterError {
    InvalidParams,
    TableFull,
    DuplicateClient,
    ClientNotFound,
    ClientNotActive,
    VramQuotaExceeded,
    GlobalVramExhausted,
    VramHandleTableFull,
    VramHandleNotFound,
    VramHandleWrongOwner,
    CommandRingExceeded,
    WatchdogTimeout,
}

/// Registration configuration for one shared-GPU container client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuClientConfig {
    pub client_id: u32,
    pub priority: GpuPriorityClass,
    pub vram_quota_bytes: u64,
    pub cmd_ring_capacity: u32,
    pub watchdog_budget_us: u64,
}

/// Audit receipt returned after deterministic GPU hang recovery or client detach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuRecoveryReceipt {
    pub client_id: u32,
    pub generation: u32,
    pub reclaimed_handles: u32,
    pub reclaimed_vram_bytes: u64,
    pub preempt_reset_issued: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GpuClientSlot {
    occupied: bool,
    client_id: u32,
    priority: GpuPriorityClass,
    state: GpuClientState,
    generation: u32,
    vram_quota_bytes: u64,
    vram_used_bytes: u64,
    cmd_ring_capacity: u32,
    watchdog_budget_us: u64,
    hang_count: u32,
}

impl Default for GpuClientSlot {
    fn default() -> Self {
        Self {
            occupied: false,
            client_id: 0,
            priority: GpuPriorityClass::InteractiveDisplay,
            state: GpuClientState::Detached,
            generation: 0,
            vram_quota_bytes: 0,
            vram_used_bytes: 0,
            cmd_ring_capacity: 0,
            watchdog_budget_us: 0,
            hang_count: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct VramHandleSlot {
    active: bool,
    handle: u64,
    owner_client: u32,
    size_bytes: u64,
}

/// Time-sliced shared-GPU arbiter enforcing VR/Display deadline preemption over LLM compute,
/// per-container VRAM quotas, watchdog hang detection, and zero-leak fault recovery (`0` allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxSharedGpuArbiter {
    total_vram_bytes: u64,
    clients: [GpuClientSlot; VTX_GPU_MAX_CLIENTS],
    vram_handles: [VramHandleSlot; VTX_GPU_MAX_VRAM_HANDLES],
    next_handle_seq: u64,
    pub display_frames_ok: u64,
    pub vr_frames_ok: u64,
    pub llm_quanta_ok: u64,
    pub llm_preemptions: u64,
    pub invalid_submits_rejected: u64,
    pub fault_recoveries_ok: u32,
    pub active_vram_handles: u32,
    pub total_vram_allocated_bytes: u64,
}

impl VtxSharedGpuArbiter {
    /// Creates a shared-GPU arbiter managing `total_vram_bytes` with `0` heap allocations.
    pub fn new(total_vram_bytes: u64) -> Result<Self, GpuArbiterError> {
        if total_vram_bytes < VTX_GPU_VRAM_PAGE_BYTES
            || !total_vram_bytes.is_multiple_of(VTX_GPU_VRAM_PAGE_BYTES)
        {
            return Err(GpuArbiterError::InvalidParams);
        }
        Ok(Self {
            total_vram_bytes,
            clients: [GpuClientSlot::default(); VTX_GPU_MAX_CLIENTS],
            vram_handles: [VramHandleSlot::default(); VTX_GPU_MAX_VRAM_HANDLES],
            next_handle_seq: 1,
            display_frames_ok: 0,
            vr_frames_ok: 0,
            llm_quanta_ok: 0,
            llm_preemptions: 0,
            invalid_submits_rejected: 0,
            fault_recoveries_ok: 0,
            active_vram_handles: 0,
            total_vram_allocated_bytes: 0,
        })
    }

    /// Returns the number of currently registered GPU clients.
    #[inline]
    pub fn active_client_count(&self) -> usize {
        self.clients.iter().filter(|c| c.occupied).count()
    }

    /// Returns the lifecycle state and generation of `client_id` if registered.
    #[inline]
    pub fn client_state(&self, client_id: u32) -> Option<(GpuClientState, u32)> {
        self.clients
            .iter()
            .find(|c| c.occupied && c.client_id == client_id)
            .map(|c| (c.state, c.generation))
    }

    /// Registers one GPU client container with its priority class, VRAM quota, and watchdog budget.
    pub fn register_client(&mut self, cfg: GpuClientConfig) -> Result<(), GpuArbiterError> {
        if cfg.client_id == 0
            || cfg.vram_quota_bytes == 0
            || !cfg.vram_quota_bytes.is_multiple_of(VTX_GPU_VRAM_PAGE_BYTES)
            || cfg.vram_quota_bytes > self.total_vram_bytes
            || cfg.cmd_ring_capacity == 0
            || cfg.watchdog_budget_us == 0
        {
            return Err(GpuArbiterError::InvalidParams);
        }
        if self
            .clients
            .iter()
            .any(|c| c.occupied && c.client_id == cfg.client_id)
        {
            return Err(GpuArbiterError::DuplicateClient);
        }
        let Some(slot) = self.clients.iter_mut().find(|c| !c.occupied) else {
            return Err(GpuArbiterError::TableFull);
        };
        *slot = GpuClientSlot {
            occupied: true,
            client_id: cfg.client_id,
            priority: cfg.priority,
            state: GpuClientState::Active,
            generation: 1,
            vram_quota_bytes: cfg.vram_quota_bytes,
            vram_used_bytes: 0,
            cmd_ring_capacity: cfg.cmd_ring_capacity,
            watchdog_budget_us: cfg.watchdog_budget_us,
            hang_count: 0,
        };
        Ok(())
    }

    /// Allocates a page-aligned VRAM buffer handle charged against `client_id`'s quota.
    pub fn alloc_vram(&mut self, client_id: u32, size_bytes: u64) -> Result<u64, GpuArbiterError> {
        if size_bytes == 0 || !size_bytes.is_multiple_of(VTX_GPU_VRAM_PAGE_BYTES) {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::InvalidParams);
        }
        let Some(cidx) = self
            .clients
            .iter()
            .position(|c| c.occupied && c.client_id == client_id)
        else {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::ClientNotFound);
        };
        if self.clients[cidx].state != GpuClientState::Active {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::ClientNotActive);
        }
        let Some(new_client_used) = self.clients[cidx].vram_used_bytes.checked_add(size_bytes)
        else {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::VramQuotaExceeded);
        };
        if new_client_used > self.clients[cidx].vram_quota_bytes {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::VramQuotaExceeded);
        }
        let Some(new_global) = self.total_vram_allocated_bytes.checked_add(size_bytes) else {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::GlobalVramExhausted);
        };
        if new_global > self.total_vram_bytes {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::GlobalVramExhausted);
        }
        let Some(hslot) = self.vram_handles.iter_mut().find(|h| !h.active) else {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::VramHandleTableFull);
        };
        let seq = self.next_handle_seq;
        self.next_handle_seq = self.next_handle_seq.wrapping_add(1).max(1);
        let handle = (seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xC4A0_2700_0000_0001) | 1;
        *hslot = VramHandleSlot {
            active: true,
            handle,
            owner_client: client_id,
            size_bytes,
        };
        self.clients[cidx].vram_used_bytes = new_client_used;
        self.total_vram_allocated_bytes = new_global;
        self.active_vram_handles = self.active_vram_handles.saturating_add(1);
        Ok(handle)
    }

    /// Frees one VRAM handle strictly owned by `client_id`.
    pub fn free_vram(&mut self, client_id: u32, handle: u64) -> Result<u64, GpuArbiterError> {
        let Some(hidx) = self
            .vram_handles
            .iter()
            .position(|h| h.active && h.handle == handle)
        else {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::VramHandleNotFound);
        };
        if self.vram_handles[hidx].owner_client != client_id {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::VramHandleWrongOwner);
        }
        let bytes = self.vram_handles[hidx].size_bytes;
        self.vram_handles[hidx] = VramHandleSlot::default();
        self.active_vram_handles = self.active_vram_handles.saturating_sub(1);
        self.total_vram_allocated_bytes = self.total_vram_allocated_bytes.saturating_sub(bytes);
        if let Some(c) = self
            .clients
            .iter_mut()
            .find(|c| c.occupied && c.client_id == client_id)
        {
            c.vram_used_bytes = c.vram_used_bytes.saturating_sub(bytes);
        }
        Ok(bytes)
    }

    /// Mediates one GPU submission across VR, Interactive Display, and preemptible LLM compute.
    pub fn submit_work(
        &mut self,
        client_id: u32,
        cmd_bytes: u32,
        exec_us: u64,
        display_deadline_rem_us: u64,
        vr_deadline_rem_us: u64,
    ) -> Result<GpuSubmitOutcome, GpuArbiterError> {
        if cmd_bytes == 0 || exec_us == 0 {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::InvalidParams);
        }
        let Some(cidx) = self
            .clients
            .iter()
            .position(|c| c.occupied && c.client_id == client_id)
        else {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::ClientNotFound);
        };
        if self.clients[cidx].state != GpuClientState::Active {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::ClientNotActive);
        }
        if cmd_bytes > self.clients[cidx].cmd_ring_capacity {
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::CommandRingExceeded);
        }
        if exec_us >= self.clients[cidx].watchdog_budget_us {
            self.clients[cidx].state = GpuClientState::Hung;
            self.clients[cidx].hang_count = self.clients[cidx].hang_count.saturating_add(1);
            self.invalid_submits_rejected = self.invalid_submits_rejected.saturating_add(1);
            return Err(GpuArbiterError::WatchdogTimeout);
        }
        match self.clients[cidx].priority {
            GpuPriorityClass::LlmCompute
                if vr_deadline_rem_us <= VTX_VR_PREEMPT_GUARD_US
                    || display_deadline_rem_us <= VTX_DISPLAY_PREEMPT_GUARD_US =>
            {
                self.llm_preemptions = self.llm_preemptions.saturating_add(1);
                Ok(GpuSubmitOutcome::PreemptedForInteractive)
            }
            GpuPriorityClass::LlmCompute => {
                self.llm_quanta_ok = self.llm_quanta_ok.saturating_add(1);
                Ok(GpuSubmitOutcome::Executed)
            }
            GpuPriorityClass::InteractiveDisplay => {
                self.display_frames_ok = self.display_frames_ok.saturating_add(1);
                Ok(GpuSubmitOutcome::Executed)
            }
            GpuPriorityClass::VrFrame => {
                self.vr_frames_ok = self.vr_frames_ok.saturating_add(1);
                Ok(GpuSubmitOutcome::Executed)
            }
        }
    }

    /// Executes deterministic `hang -> preempt/reset -> VRAM reclaim -> restart` for `client_id`.
    pub fn recover_hung_client(
        &mut self,
        client_id: u32,
    ) -> Result<GpuRecoveryReceipt, GpuArbiterError> {
        let Some(cidx) = self
            .clients
            .iter()
            .position(|c| c.occupied && c.client_id == client_id)
        else {
            return Err(GpuArbiterError::ClientNotFound);
        };
        self.clients[cidx].state = GpuClientState::Resetting;
        let (reclaimed_handles, reclaimed_bytes) = self.reclaim_client_vram(client_id);
        self.clients[cidx].vram_used_bytes = 0;
        self.clients[cidx].generation = self.clients[cidx].generation.saturating_add(1);
        let generation = self.clients[cidx].generation;
        self.clients[cidx].state = GpuClientState::Active;
        self.fault_recoveries_ok = self.fault_recoveries_ok.saturating_add(1);
        Ok(GpuRecoveryReceipt {
            client_id,
            generation,
            reclaimed_handles,
            reclaimed_vram_bytes: reclaimed_bytes,
            preempt_reset_issued: true,
        })
    }

    /// Cleanly detaches `client_id`, reclaiming all VRAM handles and releasing its slot.
    pub fn detach_client(&mut self, client_id: u32) -> Result<GpuRecoveryReceipt, GpuArbiterError> {
        let Some(cidx) = self
            .clients
            .iter()
            .position(|c| c.occupied && c.client_id == client_id)
        else {
            return Err(GpuArbiterError::ClientNotFound);
        };
        let generation = self.clients[cidx].generation;
        let (reclaimed_handles, reclaimed_bytes) = self.reclaim_client_vram(client_id);
        self.clients[cidx] = GpuClientSlot::default();
        Ok(GpuRecoveryReceipt {
            client_id,
            generation,
            reclaimed_handles,
            reclaimed_vram_bytes: reclaimed_bytes,
            preempt_reset_issued: true,
        })
    }

    fn reclaim_client_vram(&mut self, client_id: u32) -> (u32, u64) {
        let mut handles = 0u32;
        let mut bytes = 0u64;
        for h in &mut self.vram_handles {
            if h.active && h.owner_client == client_id {
                handles = handles.saturating_add(1);
                bytes = bytes.saturating_add(h.size_bytes);
                *h = VramHandleSlot::default();
            }
        }
        self.active_vram_handles = self.active_vram_handles.saturating_sub(handles);
        self.total_vram_allocated_bytes = self.total_vram_allocated_bytes.saturating_sub(bytes);
        (handles, bytes)
    }
}

// ============================================================================
// Part 2: Calibrated Dual-Sensor Thermal Governor (`VtxDualSensorThermalGovernor`)
// ============================================================================

/// Fail-closed error returned by [`VtxDualSensorThermalGovernor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThermalError {
    InvalidParams,
    OutOfRangeSensor,
    SensorSpoofDelta,
    NonMonotonicTime,
    StaleSensor,
}

/// Smooth micro-rest pacing decision emitted by [`VtxDualSensorThermalGovernor::update`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalDecision {
    pub calibrated_c_tenths: i32,
    pub ec_offset_tenths: i32,
    pub ec_lag_guard_tenths: i32,
    pub work_share_bps: u16,
    pub micro_rest_us: u64,
    pub active_pacing: bool,
}

/// Calibrated dual-sensor thermal governor mapping fast BAR0 die telemetry onto the board EC
/// thermal scale with smooth micro-rest pacing (`0` pauses `>= 1 s`, `0` heap allocations).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxDualSensorThermalGovernor {
    ec_offset_tenths: i32,
    last_sample_ms: u64,
    last_ec_ms: u64,
    has_sample: bool,
    pub samples_accepted: u64,
    pub samples_rejected: u64,
    pub max_calibrated_c_tenths: i32,
    pub min_work_share_bps: u16,
    pub max_work_share_bps: u16,
    pub pauses_ge_1s: u32,
    pub active_pacing_steps: u64,
    pub cool_full_speed_steps: u64,
}

impl VtxDualSensorThermalGovernor {
    /// Initializes a dual-sensor thermal governor with an initial calibrated die->EC offset.
    pub fn new(initial_offset_tenths: i32) -> Result<Self, ThermalError> {
        if initial_offset_tenths.abs() > VTX_THERMAL_MAX_OFFSET_TENTHS {
            return Err(ThermalError::InvalidParams);
        }
        Ok(Self {
            ec_offset_tenths: initial_offset_tenths,
            last_sample_ms: 0,
            last_ec_ms: 0,
            has_sample: false,
            samples_accepted: 0,
            samples_rejected: 0,
            max_calibrated_c_tenths: i32::MIN,
            min_work_share_bps: VTX_THERMAL_FULL_WORK_SHARE_BPS,
            max_work_share_bps: 0,
            pauses_ge_1s: 0,
            active_pacing_steps: 0,
            cool_full_speed_steps: 0,
        })
    }

    /// Returns the current calibrated die-to-EC offset in tenths of a degree Celsius.
    #[inline]
    pub const fn ec_offset_tenths(&self) -> i32 {
        self.ec_offset_tenths
    }

    /// Ingests one BAR0 die temperature sample (and optional board EC sample), returning a smooth
    /// micro-rest duty ratio (`0..=10000 bps`) or failing closed on spoofed/stale/oob inputs.
    pub fn update(
        &mut self,
        now_ms: u64,
        die_c_tenths: i32,
        ec_c_tenths: Option<i32>,
    ) -> Result<ThermalDecision, ThermalError> {
        if !(VTX_THERMAL_SENSOR_MIN_TENTHS..=VTX_THERMAL_SENSOR_MAX_TENTHS).contains(&die_c_tenths)
        {
            self.samples_rejected = self.samples_rejected.saturating_add(1);
            return Err(ThermalError::OutOfRangeSensor);
        }
        if let Some(ec) = ec_c_tenths {
            if !(VTX_THERMAL_SENSOR_MIN_TENTHS..=VTX_THERMAL_SENSOR_MAX_TENTHS).contains(&ec) {
                self.samples_rejected = self.samples_rejected.saturating_add(1);
                return Err(ThermalError::OutOfRangeSensor);
            }
            if (ec - die_c_tenths).abs() > VTX_THERMAL_MAX_DIE_EC_DELTA_TENTHS {
                self.samples_rejected = self.samples_rejected.saturating_add(1);
                return Err(ThermalError::SensorSpoofDelta);
            }
        }
        if self.has_sample {
            if now_ms < self.last_sample_ms {
                self.samples_rejected = self.samples_rejected.saturating_add(1);
                return Err(ThermalError::NonMonotonicTime);
            }
            if now_ms - self.last_sample_ms > VTX_THERMAL_MAX_STALE_MS {
                self.samples_rejected = self.samples_rejected.saturating_add(1);
                return Err(ThermalError::StaleSensor);
            }
        } else {
            self.last_ec_ms = now_ms;
        }

        let ec_lag_guard_tenths = if let Some(ec) = ec_c_tenths {
            let observed_offset = (ec - die_c_tenths).clamp(
                -VTX_THERMAL_MAX_OFFSET_TENTHS,
                VTX_THERMAL_MAX_OFFSET_TENTHS,
            );
            self.ec_offset_tenths = ((self.ec_offset_tenths * 3) + observed_offset) / 4;
            self.last_ec_ms = now_ms;
            0
        } else {
            let lag_ms = now_ms.saturating_sub(self.last_ec_ms);
            ((lag_ms / 50).min(6) as i32) * 5
        };

        self.has_sample = true;
        self.last_sample_ms = now_ms;
        self.samples_accepted = self.samples_accepted.saturating_add(1);

        let calibrated_c_tenths = die_c_tenths
            .saturating_add(self.ec_offset_tenths)
            .saturating_add(ec_lag_guard_tenths);
        if calibrated_c_tenths > self.max_calibrated_c_tenths {
            self.max_calibrated_c_tenths = calibrated_c_tenths;
        }

        let (work_share_bps, active_pacing) =
            if calibrated_c_tenths <= VTX_THERMAL_PACE_START_C_TENTHS {
                self.cool_full_speed_steps = self.cool_full_speed_steps.saturating_add(1);
                (VTX_THERMAL_FULL_WORK_SHARE_BPS, false)
            } else if calibrated_c_tenths >= VTX_THERMAL_MAX_SAFE_C_TENTHS {
                self.active_pacing_steps = self.active_pacing_steps.saturating_add(1);
                (VTX_THERMAL_MIN_WORK_SHARE_BPS, true)
            } else {
                let span = (VTX_THERMAL_MAX_SAFE_C_TENTHS - VTX_THERMAL_PACE_START_C_TENTHS) as u64;
                let above = (calibrated_c_tenths - VTX_THERMAL_PACE_START_C_TENTHS) as u64;
                let drop_span =
                    u64::from(VTX_THERMAL_FULL_WORK_SHARE_BPS - VTX_THERMAL_MIN_WORK_SHARE_BPS);
                let drop = (above * drop_span) / span;
                let bps = VTX_THERMAL_FULL_WORK_SHARE_BPS.saturating_sub(drop as u16);
                self.active_pacing_steps = self.active_pacing_steps.saturating_add(1);
                (bps.max(VTX_THERMAL_MIN_WORK_SHARE_BPS), true)
            };

        if work_share_bps < self.min_work_share_bps {
            self.min_work_share_bps = work_share_bps;
        }
        if work_share_bps > self.max_work_share_bps {
            self.max_work_share_bps = work_share_bps;
        }

        let rest_bps = u64::from(VTX_THERMAL_FULL_WORK_SHARE_BPS.saturating_sub(work_share_bps));
        let micro_rest_us =
            (VTX_THERMAL_MICRO_CYCLE_US * rest_bps) / u64::from(VTX_THERMAL_FULL_WORK_SHARE_BPS);
        if micro_rest_us >= 1_000_000 {
            self.pauses_ge_1s = self.pauses_ge_1s.saturating_add(1);
        }

        Ok(ThermalDecision {
            calibrated_c_tenths,
            ec_offset_tenths: self.ec_offset_tenths,
            ec_lag_guard_tenths,
            work_share_bps,
            micro_rest_us,
            active_pacing,
        })
    }

    /// Returns `true` iff both cool full-speed (`10,000 bps`) and active hot pacing (`< 10,000 bps`)
    /// were observed with `0` pauses `>= 1 s` and calibrated peak `<= 89.0 °C`.
    #[inline]
    pub fn pacing_contract_verified(&self) -> bool {
        self.samples_accepted > 0
            && self.pauses_ge_1s == 0
            && self.max_calibrated_c_tenths <= VTX_THERMAL_MAX_SAFE_C_TENTHS
            && self.cool_full_speed_steps > 0
            && self.active_pacing_steps > 0
            && self.max_work_share_bps == VTX_THERMAL_FULL_WORK_SHARE_BPS
            && self.min_work_share_bps < VTX_THERMAL_FULL_WORK_SHARE_BPS
    }
}

// ============================================================================
// Part 3: Capability-Gated Zero-Copy Capture Ring (`VtxCapabilityCaptureRing`)
// ============================================================================

/// Capture capability scope restricting what a holder container may sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureScope {
    /// Entire desktop compositor scanout surface.
    DesktopSurface,
    /// One explicitly authorized individual window ID.
    SingleWindow(u32),
    /// Dedicated CranVR stereo eye buffer.
    VrEyeBuffer,
}

/// Parameters required to issue one generation-tagged zero-copy capture capability lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureGrantSpec {
    pub holder_container: u32,
    pub owner_container: u32,
    pub scope: CaptureScope,
    pub generation: u32,
    pub vram_base: u64,
    pub vram_size: u64,
}

/// Fail-closed error returned by [`VtxCapabilityCaptureRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureError {
    InvalidParams,
    GrantTableFull,
    GrantNotFound,
    GrantRevoked,
    WrongHolder,
    ScopeEscalationDenied,
    StaleGeneration,
    VramOutOfBounds,
}

/// Receipt emitted after a verified zero-copy capture sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureLeaseReceipt {
    pub token: u64,
    pub generation: u32,
    pub bytes: u64,
    pub frame_seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CaptureGrantSlot {
    active: bool,
    revoked: bool,
    token: u64,
    holder_container: u32,
    owner_container: u32,
    scope: CaptureScope,
    generation: u32,
    vram_base: u64,
    vram_size: u64,
    captures_ok: u64,
}

impl Default for CaptureGrantSlot {
    fn default() -> Self {
        Self {
            active: false,
            revoked: false,
            token: 0,
            holder_container: 0,
            owner_container: 0,
            scope: CaptureScope::DesktopSurface,
            generation: 0,
            vram_base: 0,
            vram_size: 0,
            captures_ok: 0,
        }
    }
}

/// Generation-tagged capability-gated capture ring isolating `DesktopSurface`, `SingleWindow`,
/// and `VrEyeBuffer` VRAM leases fail-closed (`0` steady-state heap allocations).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxCapabilityCaptureRing {
    grants: [CaptureGrantSlot; VTX_CAPTURE_MAX_GRANTS],
    next_token_seq: u64,
    next_frame_seq: u64,
    pub valid_captures_ok: u64,
    pub invalid_probes_rejected: u64,
    pub unauthorized_accesses: u64,
    pub grants_revoked: u64,
}

impl Default for VtxCapabilityCaptureRing {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxCapabilityCaptureRing {
    /// Creates an empty zero-allocation capability capture ring.
    pub fn new() -> Self {
        Self {
            grants: [CaptureGrantSlot::default(); VTX_CAPTURE_MAX_GRANTS],
            next_token_seq: 1,
            next_frame_seq: 1,
            valid_captures_ok: 0,
            invalid_probes_rejected: 0,
            unauthorized_accesses: 0,
            grants_revoked: 0,
        }
    }

    /// Returns the number of currently active (non-revoked) capture capability leases.
    #[inline]
    pub fn active_grant_count(&self) -> usize {
        self.grants
            .iter()
            .filter(|g| g.active && !g.revoked)
            .count()
    }

    /// Issues one scoped, generation-tagged capture capability token.
    pub fn issue_grant(&mut self, spec: CaptureGrantSpec) -> Result<u64, CaptureError> {
        if spec.holder_container == 0
            || spec.owner_container == 0
            || spec.generation == 0
            || spec.vram_base == 0
            || spec.vram_size == 0
            || !spec.vram_base.is_multiple_of(VTX_GPU_VRAM_PAGE_BYTES)
            || !spec.vram_size.is_multiple_of(VTX_GPU_VRAM_PAGE_BYTES)
            || spec.vram_base.checked_add(spec.vram_size).is_none()
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CaptureError::InvalidParams);
        }
        if let CaptureScope::SingleWindow(0) = spec.scope {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CaptureError::InvalidParams);
        }
        let Some(slot) = self.grants.iter_mut().find(|g| !g.active || g.revoked) else {
            return Err(CaptureError::GrantTableFull);
        };
        let seq = self.next_token_seq;
        self.next_token_seq = self.next_token_seq.wrapping_add(1).max(1);
        let token = (seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xCA97_2700_0000_0001) | 1;
        *slot = CaptureGrantSlot {
            active: true,
            revoked: false,
            token,
            holder_container: spec.holder_container,
            owner_container: spec.owner_container,
            scope: spec.scope,
            generation: spec.generation,
            vram_base: spec.vram_base,
            vram_size: spec.vram_size,
            captures_ok: 0,
        };
        Ok(token)
    }

    /// Mediates one zero-copy capture request against token ownership, scope, generation, and VRAM bounds.
    pub fn capture_frame(
        &mut self,
        holder_container: u32,
        token: u64,
        req_scope: CaptureScope,
        req_vram_addr: u64,
        req_len: u64,
        expected_generation: u32,
    ) -> Result<CaptureLeaseReceipt, CaptureError> {
        if holder_container == 0 || token == 0 || req_len == 0 || expected_generation == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CaptureError::InvalidParams);
        }
        let Some(gidx) = self
            .grants
            .iter()
            .position(|g| g.active && g.token == token)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CaptureError::GrantNotFound);
        };
        let g = self.grants[gidx];
        if g.revoked {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CaptureError::GrantRevoked);
        }
        if g.holder_container != holder_container {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CaptureError::WrongHolder);
        }
        if g.scope != req_scope {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CaptureError::ScopeEscalationDenied);
        }
        if g.generation != expected_generation {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CaptureError::StaleGeneration);
        }
        if !range_contains(g.vram_base, g.vram_size, req_vram_addr, req_len) {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CaptureError::VramOutOfBounds);
        }
        let frame_seq = self.next_frame_seq;
        self.next_frame_seq = self.next_frame_seq.wrapping_add(1).max(1);
        self.grants[gidx].captures_ok = self.grants[gidx].captures_ok.saturating_add(1);
        self.valid_captures_ok = self.valid_captures_ok.saturating_add(1);
        Ok(CaptureLeaseReceipt {
            token,
            generation: g.generation,
            bytes: req_len,
            frame_seq,
        })
    }

    /// Explicitly revokes one capture capability token.
    pub fn revoke_grant(&mut self, token: u64) -> Result<(), CaptureError> {
        let Some(slot) = self
            .grants
            .iter_mut()
            .find(|g| g.active && !g.revoked && g.token == token)
        else {
            return Err(CaptureError::GrantNotFound);
        };
        slot.revoked = true;
        self.grants_revoked = self.grants_revoked.saturating_add(1);
        Ok(())
    }

    /// Revokes every capture capability grant held by or targeting `container_id`.
    pub fn revoke_all_for_container(&mut self, container_id: u32) -> u32 {
        let mut count = 0u32;
        for g in &mut self.grants {
            if g.active
                && !g.revoked
                && (g.holder_container == container_id || g.owner_container == container_id)
            {
                g.revoked = true;
                count = count.saturating_add(1);
                self.grants_revoked = self.grants_revoked.saturating_add(1);
            }
        }
        count
    }
}

// ============================================================================
// Part 4: `CRNVTX27` AEAD Authenticated Receipt Sealer & Fail-Closed Summary
// ============================================================================

/// Fail-closed error returned by `CRNVTX27` receipt encoding and verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt27Error {
    InvalidParams,
    BufferTooSmall,
    ReceiptTampered,
    CryptoAuthFailed,
}

/// Telemetry payload authenticated inside a 160-byte `CRNVTX27` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx27Telemetry {
    pub all_4_simultaneous: bool,
    pub active_pacing_verified: bool,
    pub max_calibrated_c_tenths: i32,
    pub min_work_share_bps: u16,
    pub max_work_share_bps: u16,
    pub display_frames_ok: u64,
    pub vr_frames_ok: u64,
    pub llm_quanta_ok: u64,
    pub valid_captures_ok: u64,
    pub invalid_probes_rejected: u64,
    pub gpu_fault_recoveries_ok: u32,
    pub thermal_pauses_ge_1s: u32,
    pub leaked_vram_handles: u32,
    pub workload_sha256: [u8; 32],
    pub peer_digest_lo: [u8; 16],
}

/// Cached pre-expanded AES-256-GCM sealer/verifier for 160-byte `CRNVTX27` receipts (`0` allocs).
pub struct CrnVtx27ReceiptSealer {
    seal_key: [u8; 32],
    cipher: Aes256Gcm,
    receipt_seq: u64,
}

impl Clone for CrnVtx27ReceiptSealer {
    fn clone(&self) -> Self {
        Self {
            seal_key: self.seal_key,
            cipher: Aes256Gcm::new((&self.seal_key).into()),
            receipt_seq: self.receipt_seq,
        }
    }
}

impl core::fmt::Debug for CrnVtx27ReceiptSealer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CrnVtx27ReceiptSealer")
            .field("receipt_seq", &self.receipt_seq)
            .finish()
    }
}

impl CrnVtx27ReceiptSealer {
    /// Creates a cached-cipher `CRNVTX27` sealer from a non-zero 256-bit key.
    pub fn new(seal_key: [u8; 32]) -> Result<Self, Receipt27Error> {
        if is_all_zero(&seal_key) {
            return Err(Receipt27Error::InvalidParams);
        }
        Ok(Self {
            seal_key,
            cipher: Aes256Gcm::new((&seal_key).into()),
            receipt_seq: 1,
        })
    }

    /// Encodes and authenticates a 160-byte `CRNVTX27` receipt into `out` with `0` heap allocs.
    pub fn encode_receipt_into(
        &mut self,
        t: &CrnVtx27Telemetry,
        out: &mut [u8; CRNVTX27_RECEIPT_BYTES],
    ) -> Result<(), Receipt27Error> {
        if is_all_zero(&t.workload_sha256) || is_all_zero(&t.peer_digest_lo) {
            return Err(Receipt27Error::InvalidParams);
        }
        let seq = self.receipt_seq;
        self.receipt_seq = self.receipt_seq.wrapping_add(1).max(1);
        out.fill(0);
        out[0..8].copy_from_slice(&CRNVTX27_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX27_VERSION.to_le_bytes());
        let mut flags = 0u32;
        if t.all_4_simultaneous {
            flags |= 1 << 0;
        }
        if t.active_pacing_verified {
            flags |= 1 << 1;
        }
        if t.thermal_pauses_ge_1s == 0 {
            flags |= 1 << 2;
        }
        if t.leaked_vram_handles == 0 {
            flags |= 1 << 3;
        }
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..20].copy_from_slice(&t.max_calibrated_c_tenths.to_le_bytes());
        out[20..22].copy_from_slice(&t.min_work_share_bps.to_le_bytes());
        out[22..24].copy_from_slice(&t.max_work_share_bps.to_le_bytes());
        out[24..32].copy_from_slice(&t.display_frames_ok.to_le_bytes());
        out[32..40].copy_from_slice(&t.vr_frames_ok.to_le_bytes());
        out[40..48].copy_from_slice(&t.llm_quanta_ok.to_le_bytes());
        out[48..56].copy_from_slice(&t.valid_captures_ok.to_le_bytes());
        out[56..64].copy_from_slice(&t.invalid_probes_rejected.to_le_bytes());
        out[64..68].copy_from_slice(&t.gpu_fault_recoveries_ok.to_le_bytes());
        out[68..72].copy_from_slice(&t.thermal_pauses_ge_1s.to_le_bytes());
        out[72..76].copy_from_slice(&t.leaked_vram_handles.to_le_bytes());
        out[76..80].copy_from_slice(&0u32.to_le_bytes());
        out[80..112].copy_from_slice(&t.workload_sha256);
        out[112..128].copy_from_slice(&t.peer_digest_lo);
        let crc = crc32_ieee_fast(&out[0..128]);
        out[128..132].copy_from_slice(&crc.to_le_bytes());
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(b"GP27");
        nonce[4..12].copy_from_slice(&seq.to_le_bytes());
        out[132..144].copy_from_slice(&nonce);

        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &out[0..144], &mut empty)
            .map_err(|_| Receipt27Error::CryptoAuthFailed)?;
        out[144..160].copy_from_slice(&tag);
        Ok(())
    }

    /// Zero-allocation verifier reusing the cached pre-expanded AES-256-GCM cipher schedule.
    #[inline]
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx27Telemetry, Receipt27Error> {
        verify_crnvtx27_receipt_with_cipher(&self.cipher, receipt)
    }
}

#[inline]
fn verify_crnvtx27_receipt_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx27Telemetry, Receipt27Error> {
    if receipt.len() != CRNVTX27_RECEIPT_BYTES {
        return Err(Receipt27Error::BufferTooSmall);
    }
    if receipt[0..8] != CRNVTX27_MAGIC {
        return Err(Receipt27Error::ReceiptTampered);
    }
    let ver = u32::from_le_bytes(receipt[8..12].try_into().unwrap());
    let reserved = u32::from_le_bytes(receipt[76..80].try_into().unwrap());
    if ver != CRNVTX27_VERSION || reserved != 0 {
        return Err(Receipt27Error::ReceiptTampered);
    }
    let expected_crc = u32::from_le_bytes(receipt[128..132].try_into().unwrap());
    if crc32_ieee_fast(&receipt[0..128]) != expected_crc {
        return Err(Receipt27Error::ReceiptTampered);
    }
    let nonce = &receipt[132..144];
    if is_all_zero(nonce) {
        return Err(Receipt27Error::ReceiptTampered);
    }
    let tag = &receipt[144..160];
    let mut empty = [0u8; 0];
    cipher
        .decrypt_in_place_detached(
            Nonce::from_slice(nonce),
            &receipt[0..144],
            &mut empty,
            Tag::from_slice(tag),
        )
        .map_err(|_| Receipt27Error::CryptoAuthFailed)?;

    let flags = u32::from_le_bytes(receipt[12..16].try_into().unwrap());
    if (flags & !0b1111) != 0 {
        return Err(Receipt27Error::ReceiptTampered);
    }
    let mut workload_sha256 = [0u8; 32];
    workload_sha256.copy_from_slice(&receipt[80..112]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&receipt[112..128]);
    if is_all_zero(&workload_sha256) || is_all_zero(&peer_digest_lo) {
        return Err(Receipt27Error::ReceiptTampered);
    }
    Ok(CrnVtx27Telemetry {
        all_4_simultaneous: (flags & (1 << 0)) != 0,
        active_pacing_verified: (flags & (1 << 1)) != 0,
        max_calibrated_c_tenths: i32::from_le_bytes(receipt[16..20].try_into().unwrap()),
        min_work_share_bps: u16::from_le_bytes(receipt[20..22].try_into().unwrap()),
        max_work_share_bps: u16::from_le_bytes(receipt[22..24].try_into().unwrap()),
        display_frames_ok: u64::from_le_bytes(receipt[24..32].try_into().unwrap()),
        vr_frames_ok: u64::from_le_bytes(receipt[32..40].try_into().unwrap()),
        llm_quanta_ok: u64::from_le_bytes(receipt[40..48].try_into().unwrap()),
        valid_captures_ok: u64::from_le_bytes(receipt[48..56].try_into().unwrap()),
        invalid_probes_rejected: u64::from_le_bytes(receipt[56..64].try_into().unwrap()),
        gpu_fault_recoveries_ok: u32::from_le_bytes(receipt[64..68].try_into().unwrap()),
        thermal_pauses_ge_1s: u32::from_le_bytes(receipt[68..72].try_into().unwrap()),
        leaked_vram_handles: u32::from_le_bytes(receipt[72..76].try_into().unwrap()),
        workload_sha256,
        peer_digest_lo,
    })
}

/// Stateless zero-allocation verifier for 160-byte AEAD `CRNVTX27` telemetry receipts.
#[inline]
pub fn verify_crnvtx27_receipt_noalloc(
    seal_key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx27Telemetry, Receipt27Error> {
    if is_all_zero(seal_key) {
        return Err(Receipt27Error::InvalidParams);
    }
    let cipher = Aes256Gcm::new(seal_key.into());
    verify_crnvtx27_receipt_with_cipher(&cipher, receipt)
}

/// Complete fail-closed live silicon telemetry summary for Intel VT-x Phase 27 (`Probe #26`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxGpuArbiterCaptureSummary {
    pub real_linux_present: bool,
    pub ovmf_present: bool,
    pub arena_bytes_mid: u64,
    pub all_4_simultaneous: bool,
    pub interactive_host_apic: u32,
    pub ovmf_host_apic: u32,
    pub thermal_llm_host_apic: u32,
    pub capture_fault_host_apic: u32,
    pub interactive_vpid: u16,
    pub ovmf_vpid: u16,
    pub interactive_ok: bool,
    pub ovmf_ok: bool,
    pub ovmf_pid: u32,
    pub interactive_p99_us: u64,
    pub interactive_budget_violations: u32,
    pub display_frames_ok: u64,
    pub vr_frames_ok: u64,
    pub llm_quanta_ok: u64,
    pub llm_preemptions: u64,
    pub thermal_pauses_ge_1s: u32,
    pub max_calibrated_c_tenths: i32,
    pub min_work_share_bps: u16,
    pub max_work_share_bps: u16,
    pub active_pacing_verified: bool,
    pub thermal_invalid_rejected: u64,
    pub crnvtx27_receipt_ok: bool,
    pub crnvtx27_tamper_rejected: bool,
    pub valid_captures_ok: u64,
    pub invalid_probes_rejected: u64,
    pub unauthorized_accesses: u64,
    pub gpu_fault_recoveries_ok: u32,
    pub gpu_crash_trapped: bool,
    pub leaked_vram_handles: u32,
    pub leaked_capture_grants: u32,
    pub arena_bytes_after: u64,
}

impl VtxGpuArbiterCaptureSummary {
    /// Returns `true` iff every Phase 27 4-core GPU arbiter, thermal governor, capture ring,
    /// AEAD `CRNVTX27` receipt, fault-recovery, and zero-leak invariant passed strictly.
    pub fn verify(&self) -> bool {
        let apics = [
            self.interactive_host_apic,
            self.ovmf_host_apic,
            self.thermal_llm_host_apic,
            self.capture_fault_host_apic,
        ];
        let mut distinct_apics = true;
        for i in 0..apics.len() {
            for j in (i + 1)..apics.len() {
                if apics[i] == apics[j] {
                    distinct_apics = false;
                }
            }
        }
        self.arena_bytes_mid == 0
            && self.all_4_simultaneous
            && distinct_apics
            && self.interactive_vpid != 0
            && self.ovmf_vpid != 0
            && self.interactive_vpid != self.ovmf_vpid
            && self.interactive_ok
            && self.ovmf_ok
            && self.ovmf_pid == 4001
            && self.interactive_p99_us > 0
            && self.interactive_p99_us < VTX_INTERACTIVE_FRAME_BUDGET_US
            && self.interactive_budget_violations == 0
            && self.display_frames_ok >= 60
            && self.vr_frames_ok >= 90
            && self.llm_quanta_ok >= 60
            && self.llm_preemptions >= 10
            && self.thermal_pauses_ge_1s == 0
            && self.max_calibrated_c_tenths > 0
            && self.max_calibrated_c_tenths <= VTX_THERMAL_MAX_SAFE_C_TENTHS
            && self.min_work_share_bps < VTX_THERMAL_FULL_WORK_SHARE_BPS
            && self.max_work_share_bps == VTX_THERMAL_FULL_WORK_SHARE_BPS
            && self.active_pacing_verified
            && self.thermal_invalid_rejected >= 4
            && self.crnvtx27_receipt_ok
            && self.crnvtx27_tamper_rejected
            && self.valid_captures_ok >= VTX_MIN_VALID_CAPTURES
            && self.invalid_probes_rejected >= VTX_MIN_INVALID_CAPTURE_PROBES
            && self.unauthorized_accesses == 0
            && self.gpu_fault_recoveries_ok >= VTX_MIN_GPU_FAULT_RECOVERIES
            && self.gpu_crash_trapped
            && self.leaked_vram_handles == 0
            && self.leaked_capture_grants == 0
            && self.arena_bytes_after == 0
    }

    /// Serializes this summary directly into `out` as newline-terminated JSON with `0` heap allocs.
    pub fn write_json_into(&self, out: &mut [u8]) -> Option<usize> {
        let mut w = JsonSliceWriter::new(out);
        w.push_str("{\"supported\": true, \"ok\": ")?;
        w.push_bool(self.verify())?;
        w.push_str(", \"real_linux_present\": ")?;
        w.push_bool(self.real_linux_present)?;
        w.push_str(", \"ovmf_present\": ")?;
        w.push_bool(self.ovmf_present)?;
        w.push_str(", \"arena_bytes_mid\": ")?;
        w.push_u64(self.arena_bytes_mid)?;
        w.push_str(", \"all_4_simultaneous\": ")?;
        w.push_bool(self.all_4_simultaneous)?;
        w.push_str(", \"interactive_host_apic\": ")?;
        w.push_u64(u64::from(self.interactive_host_apic))?;
        w.push_str(", \"ovmf_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_host_apic))?;
        w.push_str(", \"thermal_llm_host_apic\": ")?;
        w.push_u64(u64::from(self.thermal_llm_host_apic))?;
        w.push_str(", \"capture_fault_host_apic\": ")?;
        w.push_u64(u64::from(self.capture_fault_host_apic))?;
        w.push_str(", \"interactive_vpid\": ")?;
        w.push_u64(u64::from(self.interactive_vpid))?;
        w.push_str(", \"ovmf_vpid\": ")?;
        w.push_u64(u64::from(self.ovmf_vpid))?;
        w.push_str(", \"interactive_ok\": ")?;
        w.push_bool(self.interactive_ok)?;
        w.push_str(", \"ovmf_ok\": ")?;
        w.push_bool(self.ovmf_ok)?;
        w.push_str(", \"ovmf_pid\": ")?;
        w.push_u64(u64::from(self.ovmf_pid))?;
        w.push_str(", \"interactive_p99_us\": ")?;
        w.push_u64(self.interactive_p99_us)?;
        w.push_str(", \"interactive_budget_violations\": ")?;
        w.push_u64(u64::from(self.interactive_budget_violations))?;
        w.push_str(", \"display_frames_ok\": ")?;
        w.push_u64(self.display_frames_ok)?;
        w.push_str(", \"vr_frames_ok\": ")?;
        w.push_u64(self.vr_frames_ok)?;
        w.push_str(", \"llm_quanta_ok\": ")?;
        w.push_u64(self.llm_quanta_ok)?;
        w.push_str(", \"llm_preemptions\": ")?;
        w.push_u64(self.llm_preemptions)?;
        w.push_str(", \"thermal_pauses_ge_1s\": ")?;
        w.push_u64(u64::from(self.thermal_pauses_ge_1s))?;
        w.push_str(", \"max_calibrated_c_tenths\": ")?;
        w.push_i64(i64::from(self.max_calibrated_c_tenths))?;
        w.push_str(", \"min_work_share_bps\": ")?;
        w.push_u64(u64::from(self.min_work_share_bps))?;
        w.push_str(", \"max_work_share_bps\": ")?;
        w.push_u64(u64::from(self.max_work_share_bps))?;
        w.push_str(", \"active_pacing_verified\": ")?;
        w.push_bool(self.active_pacing_verified)?;
        w.push_str(", \"thermal_invalid_rejected\": ")?;
        w.push_u64(self.thermal_invalid_rejected)?;
        w.push_str(", \"crnvtx27_receipt_ok\": ")?;
        w.push_bool(self.crnvtx27_receipt_ok)?;
        w.push_str(", \"crnvtx27_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx27_tamper_rejected)?;
        w.push_str(", \"valid_captures_ok\": ")?;
        w.push_u64(self.valid_captures_ok)?;
        w.push_str(", \"invalid_probes_rejected\": ")?;
        w.push_u64(self.invalid_probes_rejected)?;
        w.push_str(", \"unauthorized_accesses\": ")?;
        w.push_u64(self.unauthorized_accesses)?;
        w.push_str(", \"gpu_fault_recoveries_ok\": ")?;
        w.push_u64(u64::from(self.gpu_fault_recoveries_ok))?;
        w.push_str(", \"gpu_crash_trapped\": ")?;
        w.push_bool(self.gpu_crash_trapped)?;
        w.push_str(", \"leaked_vram_handles\": ")?;
        w.push_u64(u64::from(self.leaked_vram_handles))?;
        w.push_str(", \"leaked_capture_grants\": ")?;
        w.push_u64(u64::from(self.leaked_capture_grants))?;
        w.push_str(", \"arena_bytes_after\": ")?;
        w.push_u64(self.arena_bytes_after)?;
        w.push_str(", \"error\": null}\n")?;
        Some(w.pos)
    }
}

struct JsonSliceWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> JsonSliceWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn push_str(&mut self, s: &str) -> Option<()> {
        let b = s.as_bytes();
        let end = self.pos.checked_add(b.len())?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(b);
        self.pos = end;
        Some(())
    }

    fn push_bool(&mut self, v: bool) -> Option<()> {
        self.push_str(if v { "true" } else { "false" })
    }

    fn push_i64(&mut self, v: i64) -> Option<()> {
        if v < 0 {
            self.push_str("-")?;
            self.push_u64(v.unsigned_abs())
        } else {
            self.push_u64(v as u64)
        }
    }

    fn push_u64(&mut self, mut n: u64) -> Option<()> {
        let mut tmp = [0u8; 20];
        let mut i = tmp.len();
        if n == 0 {
            i -= 1;
            tmp[i] = b'0';
        } else {
            while n > 0 {
                i -= 1;
                tmp[i] = b'0' + (n % 10) as u8;
                n /= 10;
            }
        }
        let slice = &tmp[i..];
        let end = self.pos.checked_add(slice.len())?;
        if end > self.buf.len() {
            return None;
        }
        self.buf[self.pos..end].copy_from_slice(slice);
        self.pos = end;
        Some(())
    }
}
