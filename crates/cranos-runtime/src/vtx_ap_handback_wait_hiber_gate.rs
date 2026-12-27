//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 35 runtime:
//! - **Drained vCPU Pool AP Reaping, Dekker CC6/HLT Handback Sleep & Post-Release P-State
//!   Reconciliation Gate** ([`VtxDrainedApHandbackReaperGate`]): models an 8-vCPU guest detaching
//!   while a resident storage-service VM keeps `pooled_vms >= 1`, enforcing that every
//!   done-but-unreleased AP enters deep sleep (`AP_IN_CC6 = true`, `max_awake_handback_spin_aps == 0`),
//!   wakes deterministically via Dekker `SeqCst` `begin_release` + IPI, reconciles
//!   `pstate_ctl == P2` and `cpb_dis == true` after release observation and before handback
//!   acknowledgment, and blocks stale `P0` cores, busy-spin loops, missed Dekker wakes, or idle
//!   power jumps `> 1,500 mW` (`0` steady-state allocs).
//! - **Warm Guest Start Wait-Budget Decomposition Gate** ([`VtxWarmStartWaitBudgetGate`]):
//!   decomposes warm start `wall_us` into `cpu_active_us`, `disk_read_us`, `desktop_core_wait_us`,
//!   and `unattributed_guest_wait_us`, enforcing `desktop_core_wait_us <= 12,000 us`,
//!   `unattributed_guest_wait_us <= 220,000 us`, and exact `cpu + wait <= wall` accounting while
//!   rejecting hidden guest-timer/IPC stalls, forged negative wait intervals, and unaccounted
//!   wall-time gaps (`0` allocs).
//! - **Non-Blocking Files-Window Hibernation Probe Isolation Gate**
//!   ([`VtxFilesHiberProbeIsolationGate`]): restricts hibernation file probing strictly to disks
//!   actively shared with Windows, guarantees non-blocking desktop responsiveness (`<= 5,000 us`
//!   max stall vs rejecting `> 50 ms` synchronous disk stalls), and atomically revokes pending
//!   probes on USB/NVMe eject (`0` leaked probes, `0` allocs).
//! - **`CRNVTX35` Authenticated Telemetry Receipt** ([`CrnVtx35ReceiptSealer`]) & fail-closed
//!   [`VtxApHandbackWaitHiberSummary`] with cached AES-256-GCM schedule, clearing
//!   `write_json_into`, and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;
use crate::vtx_vr_zygote_dual_workload::VTX_XR_120HZ_BUDGET_US;

// ============================================================================
// Phase 35 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 35 telemetry receipts (`"CRNVTX35"`).
pub const CRNVTX35_MAGIC: [u8; 8] = *b"CRNVTX35";
/// Wire format version for `CRNVTX35` receipts.
pub const CRNVTX35_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX35` telemetry receipt (`160 B`).
pub const CRNVTX35_RECEIPT_BYTES: usize = 160;

/// Maximum tracked AP workers in the vCPU handback pool table.
pub const VTX_MAX_POOL_WORKERS: usize = 16;
/// Active boost P-state (`P0`) while running guest vCPU workloads.
pub const VTX_ACTIVE_PSTATE_P0: u8 = 0;
/// Idle target P-state (`P2`) reconciled after release observation and before handback ack.
pub const VTX_IDLE_PSTATE_P2: u8 = 2;
/// Maximum permitted post-handback idle wattage jump above boot-idle baseline (`1,500 mW`).
pub const VTX_MAX_HANDBACK_IDLE_DELTA_MW: u32 = 1_500;

/// Maximum Core 0 desktop wait budget during warm guest start (`12,000 us`).
pub const VTX_MAX_DESKTOP_CORE_WAIT_US: u64 = 12_000;
/// Maximum unattributed guest wait budget during warm guest start (`220,000 us`).
pub const VTX_MAX_UNATTRIBUTED_GUEST_WAIT_US: u64 = 220_000;
/// Maximum tolerated wall-time accounting residual (`5,000 us`) before failing closed.
pub const VTX_MAX_WALL_ACCOUNTING_GAP_US: u64 = 5_000;

/// Maximum permitted Core 0 desktop stall during non-blocking hibernation probing (`5,000 us`).
pub const VTX_MAX_HIBER_DESKTOP_STALL_US: u64 = 5_000;
/// Threshold characterizing severe synchronous disk-stall regressions (`50,000 us`).
pub const VTX_SYNC_HIBER_STALL_THRESHOLD_US: u64 = 50_000;
/// Maximum concurrently pending hibernation probes tracked in fixed inline storage.
pub const VTX_MAX_PENDING_HIBER_PROBES: usize = 16;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

// ============================================================================
// Part 1: Drained vCPU Pool AP Reaping & Dekker CC6/HLT Handback Sleep Gate
// ============================================================================

/// Attachment descriptor for an AP worker joining a pooled guest (e.g. 8-vCPU guest).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApPoolAttachSpec {
    /// Physical APIC/worker ID (non-zero).
    pub ap_id: u16,
    /// Guest VM identifier (non-zero).
    pub vm_id: u32,
    /// Active pooled VMs count including resident storage-service VM (`>= 1`).
    pub pooled_vms_active: u16,
    /// P-state programmed while actively serving guest vCPU work.
    pub pstate_ctl: u8,
    /// Whether Core Performance Boost is disabled while running guest work.
    pub cpb_dis: bool,
}

/// Drain/park descriptor when an 8-vCPU guest detaches while `pooled_vms >= 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApDrainParkSpec {
    /// Physical APIC/worker ID being parked after detach.
    pub ap_id: u16,
    /// Remaining pooled VMs (e.g., resident storage-service VM keeping `pooled_vms >= 1`).
    pub pooled_vms_remaining: u16,
    /// Whether the done-but-unreleased AP entered deep sleep (`AP_IN_CC6 = true`).
    pub ap_in_cc6: bool,
    /// Whether the AP stayed in a busy-spin wait loop (must be `false`).
    pub busy_spinning: bool,
}

/// Dekker `SeqCst` release + post-release P-state reconciliation + handback ack descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApDekkerReleaseSpec {
    /// Physical APIC/worker ID undergoing release & handback.
    pub ap_id: u16,
    /// Whether the AP observed `begin_release` under Dekker `SeqCst` ordering.
    pub dekker_seqcst_observed: bool,
    /// Whether the wake IPI was delivered to bring the AP out of CC6/HLT.
    pub ipi_delivered: bool,
    /// Whether P-state/CPB reconciliation executed *after* release observation and *before* ack.
    pub pstate_reconciled_after_release: bool,
    /// Resulting `pstate_ctl` programmed before `acknowledge_handback` (must be `P2`).
    pub pstate_ctl_after: u8,
    /// Resulting `cpb_dis` bit before `acknowledge_handback` (must be `true`).
    pub cpb_dis_after: bool,
    /// Package idle wattage measured after handback ack (milliwatts).
    pub post_handback_idle_mw: u32,
    /// Boot-idle package wattage baseline (milliwatts).
    pub baseline_idle_mw: u32,
}

/// Fail-closed error returned by [`VtxDrainedApHandbackReaperGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApHandbackError {
    /// Zero/invalid parameter or invalid baseline wattage.
    InvalidParams,
    /// Fixed-capacity worker slot table is full.
    WorkerTableFull,
    /// Duplicate active worker ID already registered.
    DuplicateWorker,
    /// Referenced worker ID is not present.
    WorkerNotFound,
    /// Transition attempted out of order (e.g. releasing before CC6 drain park).
    InvalidStateTransition,
    /// Done-but-unreleased AP failed to enter CC6/HLT deep sleep or busy-spun.
    UnreleasedApSpinForbidden,
    /// Dekker `SeqCst` release flag or wake IPI was missed.
    DekkerWakeMissed,
    /// AP returned to pool with stale `P0`/boost or reconciled before release observation.
    StalePstateOrBoost,
    /// Post-handback package idle power jumped beyond `1,500 mW`.
    IdlePowerJumpExceeded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum ApSlotPhase {
    #[default]
    Unused,
    ActiveGuest,
    DoneSleepingCc6,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct ApPoolSlot {
    phase: ApSlotPhase,
    ap_id: u16,
    vm_id: u32,
    pstate_ctl: u8,
    cpb_dis: bool,
}

/// Enforces drained vCPU pool AP reaping, Dekker CC6/HLT handback sleep, and post-release
/// P-state/boost reconciliation before `acknowledge_handback` (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxDrainedApHandbackReaperGate {
    baseline_idle_mw: u32,
    slots: [ApPoolSlot; VTX_MAX_POOL_WORKERS],
    /// Total drained APs reaped cleanly with CC6 sleep + Dekker wake + P2/CPB reconciliation.
    pub reaped_aps_ok: u32,
    /// Total Dekker `SeqCst` + IPI handback wakes verified.
    pub dekker_wakes_ok: u32,
    /// Total APs reconciled to `P2` + `cpb_dis = true` after release and before ack.
    pub pstate_reconciled_aps: u32,
    /// High-water mark of awake busy-spinning done-but-unreleased APs (must remain `0`).
    pub max_awake_handback_spin_aps: u32,
    /// Maximum observed post-handback idle delta above baseline (milliwatts, must be `<= 1,500`).
    pub max_post_handback_idle_delta_mw: u32,
    /// Count of rejected busy-spin / non-CC6 drain attempts.
    pub unreleased_spin_rejects: u32,
    /// Count of rejected missed Dekker `SeqCst` / IPI wake attempts.
    pub dekker_wake_miss_rejects: u32,
    /// Count of rejected stale `P0` / boost / pre-release reconciliation attempts.
    pub stale_pstate_rejects: u32,
    /// Count of rejected `> 1,500 mW` post-handback idle wattage jumps.
    pub idle_power_jump_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl VtxDrainedApHandbackReaperGate {
    /// Creates a new handback reaper gate anchored to `baseline_idle_mw` (`0` allocs).
    pub fn new(baseline_idle_mw: u32) -> Result<Self, ApHandbackError> {
        if baseline_idle_mw == 0 || baseline_idle_mw > 200_000 {
            return Err(ApHandbackError::InvalidParams);
        }
        Ok(Self {
            baseline_idle_mw,
            slots: [ApPoolSlot::default(); VTX_MAX_POOL_WORKERS],
            reaped_aps_ok: 0,
            dekker_wakes_ok: 0,
            pstate_reconciled_aps: 0,
            max_awake_handback_spin_aps: 0,
            max_post_handback_idle_delta_mw: 0,
            unreleased_spin_rejects: 0,
            dekker_wake_miss_rejects: 0,
            stale_pstate_rejects: 0,
            idle_power_jump_rejects: 0,
            invalid_probes_rejected: 0,
        })
    }

    /// Returns count of currently active or parked-but-unreaped AP slots (`0` when fully reaped).
    #[inline]
    pub fn active_unreaped_aps(&self) -> u32 {
        self.slots
            .iter()
            .filter(|s| s.phase != ApSlotPhase::Unused)
            .count() as u32
    }

    /// Returns count of APs currently parked in CC6 deep sleep awaiting Dekker release.
    #[inline]
    pub fn sleeping_cc6_aps(&self) -> u32 {
        self.slots
            .iter()
            .filter(|s| s.phase == ApSlotPhase::DoneSleepingCc6)
            .count() as u32
    }

    /// Registers an AP worker actively running a pooled guest vCPU (e.g. 8-vCPU guest at `P0`).
    pub fn attach_guest_worker(&mut self, spec: ApPoolAttachSpec) -> Result<(), ApHandbackError> {
        if spec.ap_id == 0 || spec.vm_id == 0 || spec.pooled_vms_active == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::InvalidParams);
        }
        if self
            .slots
            .iter()
            .any(|s| s.phase != ApSlotPhase::Unused && s.ap_id == spec.ap_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::DuplicateWorker);
        }
        let Some(slot) = self
            .slots
            .iter_mut()
            .find(|s| s.phase == ApSlotPhase::Unused)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::WorkerTableFull);
        };
        *slot = ApPoolSlot {
            phase: ApSlotPhase::ActiveGuest,
            ap_id: spec.ap_id,
            vm_id: spec.vm_id,
            pstate_ctl: spec.pstate_ctl,
            cpb_dis: spec.cpb_dis,
        };
        Ok(())
    }

    /// Transitions a detaching AP worker into CC6/HLT deep sleep while `pooled_vms >= 1`.
    /// Rejects any non-CC6 or busy-spinning worker fail-closed.
    pub fn park_drained_worker_cc6(
        &mut self,
        spec: ApDrainParkSpec,
    ) -> Result<(), ApHandbackError> {
        if spec.ap_id == 0 || spec.pooled_vms_remaining == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::InvalidParams);
        }
        let Some(idx) = self
            .slots
            .iter()
            .position(|s| s.phase != ApSlotPhase::Unused && s.ap_id == spec.ap_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::WorkerNotFound);
        };
        if self.slots[idx].phase != ApSlotPhase::ActiveGuest {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::InvalidStateTransition);
        }
        if !spec.ap_in_cc6 || spec.busy_spinning {
            self.unreleased_spin_rejects = self.unreleased_spin_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::UnreleasedApSpinForbidden);
        }
        self.slots[idx].phase = ApSlotPhase::DoneSleepingCc6;
        Ok(())
    }

    /// Wakes a CC6-parked AP via Dekker `SeqCst` `begin_release` + IPI, verifies post-release
    /// `P2` + `cpb_dis = true` reconciliation prior to `acknowledge_handback`, and validates
    /// idle wattage within `<= 1,500 mW` of baseline.
    pub fn release_and_reconcile_handback(
        &mut self,
        spec: ApDekkerReleaseSpec,
    ) -> Result<u32, ApHandbackError> {
        if spec.ap_id == 0
            || spec.post_handback_idle_mw == 0
            || spec.baseline_idle_mw != self.baseline_idle_mw
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::InvalidParams);
        }
        let Some(idx) = self
            .slots
            .iter()
            .position(|s| s.phase != ApSlotPhase::Unused && s.ap_id == spec.ap_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::WorkerNotFound);
        };
        if self.slots[idx].phase != ApSlotPhase::DoneSleepingCc6 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::InvalidStateTransition);
        }
        if !spec.dekker_seqcst_observed || !spec.ipi_delivered {
            self.dekker_wake_miss_rejects = self.dekker_wake_miss_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::DekkerWakeMissed);
        }
        if !spec.pstate_reconciled_after_release
            || spec.pstate_ctl_after != VTX_IDLE_PSTATE_P2
            || !spec.cpb_dis_after
        {
            self.stale_pstate_rejects = self.stale_pstate_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::StalePstateOrBoost);
        }
        let delta_mw = spec
            .post_handback_idle_mw
            .saturating_sub(self.baseline_idle_mw);
        if delta_mw > VTX_MAX_HANDBACK_IDLE_DELTA_MW {
            self.idle_power_jump_rejects = self.idle_power_jump_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ApHandbackError::IdlePowerJumpExceeded);
        }
        self.slots[idx] = ApPoolSlot::default();
        self.reaped_aps_ok = self.reaped_aps_ok.saturating_add(1);
        self.dekker_wakes_ok = self.dekker_wakes_ok.saturating_add(1);
        self.pstate_reconciled_aps = self.pstate_reconciled_aps.saturating_add(1);
        if delta_mw > self.max_post_handback_idle_delta_mw {
            self.max_post_handback_idle_delta_mw = delta_mw;
        }
        Ok(delta_mw)
    }

    /// Clearing zero-allocation JSON writer for AP handback reaper status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"reaped\":")?;
        w.push_u64(u64::from(self.reaped_aps_ok))?;
        w.push_str(",\"dekker\":")?;
        w.push_u64(u64::from(self.dekker_wakes_ok))?;
        w.push_str(",\"spin\":")?;
        w.push_u64(u64::from(self.max_awake_handback_spin_aps))?;
        w.push_str(",\"delta_mw\":")?;
        w.push_u64(u64::from(self.max_post_handback_idle_delta_mw))?;
        w.push_str(",\"unreaped\":")?;
        w.push_u64(u64::from(self.active_unreaped_aps()))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 2: Warm Guest Start Wait-Budget Decomposition Gate
// ============================================================================

/// Warm guest start wall-time decomposition sample (non-CPU wait attribution).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarmStartWaitSample {
    /// Guest identifier (non-zero).
    pub guest_id: u32,
    /// Total measured warm-start wall time in microseconds.
    pub wall_us: u64,
    /// Attributed active vCPU execution time in microseconds.
    pub cpu_active_us: u64,
    /// Attributed backing disk read time in microseconds.
    pub disk_read_us: u64,
    /// Attributed Core 0 desktop-core wait time in microseconds (`<= 12,000 us`).
    pub desktop_core_wait_us: u64,
    /// Unattributed guest timer/IPC/reply wait time in microseconds (`<= 220,000 us`).
    pub unattributed_guest_wait_us: u64,
    /// True if any raw timer interval inverted (`end < start`, forged negative wait).
    pub signed_interval_underflow: bool,
}

/// Fail-closed error returned by [`VtxWarmStartWaitBudgetGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmWaitError {
    /// Zero guest ID, zero wall time, or zero CPU time.
    InvalidParams,
    /// Forged negative wait interval or inverted monotonic timestamps.
    ForgedNegativeWaitInterval,
    /// Component sum exceeded `wall_us` or left an unaccounted gap `> 5,000 us`.
    AccountingOverflowOrGap,
    /// Core 0 desktop wait exceeded `12,000 us`.
    DesktopCoreWaitExceeded,
    /// Unattributed guest timer/IPC wait exceeded `220,000 us`.
    UnattributedGuestWaitExceeded,
}

/// Audits warm guest start wall-time decomposition and enforces non-CPU wait budgets
/// (`desktop_core_wait_us <= 12,000 us`, `unattributed_guest_wait_us <= 220,000 us`,
/// exact `cpu + wait <= wall` accounting, `0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxWarmStartWaitBudgetGate {
    /// Total warm starts passing all wait-decomposition invariants.
    pub warm_starts_audited_ok: u32,
    /// Maximum observed Core 0 desktop wait in microseconds (`<= 12,000 us`).
    pub max_desktop_core_wait_us: u64,
    /// Maximum observed unattributed guest wait in microseconds (`<= 220,000 us`).
    pub max_unattributed_guest_wait_us: u64,
    /// Cumulative attributed non-CPU wait microseconds across passing starts.
    pub total_attributed_wait_us: u64,
    /// Count of rejected Core 0 desktop-wait overruns (`> 12,000 us`).
    pub desktop_wait_budget_rejects: u32,
    /// Count of rejected hidden guest-timer/IPC stall regressions (`> 220,000 us`).
    pub unattributed_stall_rejects: u32,
    /// Count of rejected forged negative wait intervals.
    pub forged_negative_wait_rejects: u32,
    /// Count of rejected `cpu + wait > wall` overflows or unaccounted wall-time gaps.
    pub unaccounted_gap_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxWarmStartWaitBudgetGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxWarmStartWaitBudgetGate {
    /// Creates an empty zero-allocation warm-start wait-budget gate.
    pub fn new() -> Self {
        Self {
            warm_starts_audited_ok: 0,
            max_desktop_core_wait_us: 0,
            max_unattributed_guest_wait_us: 0,
            total_attributed_wait_us: 0,
            desktop_wait_budget_rejects: 0,
            unattributed_stall_rejects: 0,
            forged_negative_wait_rejects: 0,
            unaccounted_gap_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one warm guest start decomposition sample, returning total non-CPU wait microseconds
    /// on success or a fail-closed [`WarmWaitError`].
    pub fn audit_warm_start(&mut self, sample: WarmStartWaitSample) -> Result<u64, WarmWaitError> {
        if sample.signed_interval_underflow {
            self.forged_negative_wait_rejects = self.forged_negative_wait_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmWaitError::ForgedNegativeWaitInterval);
        }
        if sample.guest_id == 0 || sample.wall_us == 0 || sample.cpu_active_us == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmWaitError::InvalidParams);
        }
        let Some(total_wait) = sample
            .disk_read_us
            .checked_add(sample.desktop_core_wait_us)
            .and_then(|v| v.checked_add(sample.unattributed_guest_wait_us))
        else {
            self.unaccounted_gap_rejects = self.unaccounted_gap_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmWaitError::AccountingOverflowOrGap);
        };
        let Some(accounted_sum) = sample.cpu_active_us.checked_add(total_wait) else {
            self.unaccounted_gap_rejects = self.unaccounted_gap_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmWaitError::AccountingOverflowOrGap);
        };
        if accounted_sum > sample.wall_us
            || sample.wall_us.saturating_sub(accounted_sum) > VTX_MAX_WALL_ACCOUNTING_GAP_US
        {
            self.unaccounted_gap_rejects = self.unaccounted_gap_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmWaitError::AccountingOverflowOrGap);
        }
        if sample.desktop_core_wait_us > VTX_MAX_DESKTOP_CORE_WAIT_US {
            self.desktop_wait_budget_rejects = self.desktop_wait_budget_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmWaitError::DesktopCoreWaitExceeded);
        }
        if sample.unattributed_guest_wait_us > VTX_MAX_UNATTRIBUTED_GUEST_WAIT_US {
            self.unattributed_stall_rejects = self.unattributed_stall_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmWaitError::UnattributedGuestWaitExceeded);
        }
        self.warm_starts_audited_ok = self.warm_starts_audited_ok.saturating_add(1);
        self.total_attributed_wait_us = self.total_attributed_wait_us.saturating_add(total_wait);
        if sample.desktop_core_wait_us > self.max_desktop_core_wait_us {
            self.max_desktop_core_wait_us = sample.desktop_core_wait_us;
        }
        if sample.unattributed_guest_wait_us > self.max_unattributed_guest_wait_us {
            self.max_unattributed_guest_wait_us = sample.unattributed_guest_wait_us;
        }
        Ok(total_wait)
    }

    /// Clearing zero-allocation JSON writer for warm-start wait-decomposition status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"starts\":")?;
        w.push_u64(u64::from(self.warm_starts_audited_ok))?;
        w.push_str(",\"max_desk_us\":")?;
        w.push_u64(self.max_desktop_core_wait_us)?;
        w.push_str(",\"max_unattr_us\":")?;
        w.push_u64(self.max_unattributed_guest_wait_us)?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 3: Non-Blocking Files-Window Hibernation Probe Isolation Gate
// ============================================================================

/// Disk sharing class governing whether Files-window hibernation probing is permitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskShareKind {
    /// Disk actively shared with a Windows guest (ONLY allowed hibernation probe target).
    WindowsShared,
    /// Linux-only data or container disk (hibernation probe forbidden).
    LinuxOnly,
    /// CranOS system volume (hibernation probe forbidden).
    CranosSystem,
    /// Removable USB/NVMe volume not shared with Windows (hibernation probe forbidden).
    ExternalUsbNonWindows,
}

/// Non-blocking Files-window hibernation probe request descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HiberProbeSpec {
    /// Unique probe identifier (non-zero).
    pub probe_id: u32,
    /// Target disk identifier (non-zero).
    pub disk_id: u16,
    /// Disk sharing class (must be [`DiskShareKind::WindowsShared`]).
    pub share_kind: DiskShareKind,
    /// True if executed asynchronously off Core 0 (must be `true`).
    pub non_blocking_worker: bool,
    /// Observed Core 0 desktop tick stall in microseconds (must be `<= 5,000 us`).
    pub desktop_stall_us: u64,
}

/// Disk eject/unplug event occurring while hibernation probes may be inflight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HiberEjectEvent {
    /// Ejected disk identifier (non-zero).
    pub disk_id: u16,
    /// Observed Core 0 desktop stall during eject cleanup (`<= 5,000 us`).
    pub desktop_stall_us: u64,
    /// True if eject waited synchronously on Core 0 (must be `false`).
    pub sync_blocked_desktop: bool,
}

/// Fail-closed error returned by [`VtxFilesHiberProbeIsolationGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiberProbeError {
    /// Zero probe/disk ID.
    InvalidParams,
    /// Pending probe table is full.
    PendingTableFull,
    /// Duplicate active probe ID.
    DuplicateProbe,
    /// Probe ID not found in pending table.
    ProbeNotFound,
    /// Attempted hibernation probe on a disk not actively shared with Windows.
    NonWindowsDiskProbeForbidden,
    /// Probe or eject synchronously stalled Core 0 beyond `5,000 us`.
    SyncDesktopStallForbidden,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct PendingHiberSlot {
    active: bool,
    probe_id: u32,
    disk_id: u16,
}

/// Enforces non-blocking Files-window hibernation probe isolation strictly on Windows-shared
/// disks (`<= 5,000 us` Core 0 stall, atomic eject revocation, `0` leaked probes, `0` allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxFilesHiberProbeIsolationGate {
    pending: [PendingHiberSlot; VTX_MAX_PENDING_HIBER_PROBES],
    /// Completed non-blocking hibernation probes on Windows-shared disks.
    pub hiber_probes_ok: u32,
    /// Clean eject events that revoked inflight probes within `<= 5,000 us`.
    pub hiber_eject_cleanups_ok: u32,
    /// Total inflight hibernation probes revoked on eject.
    pub revoked_pending_hiber_probes: u32,
    /// Maximum observed Core 0 desktop stall in microseconds (`<= 5,000 us`).
    pub max_hiber_desktop_stall_us: u64,
    /// Count of rejected hibernation probes targeting non-Windows disks.
    pub non_windows_disk_rejects: u32,
    /// Count of rejected synchronous or `> 5,000 us` (including `> 50 ms`) desktop stalls.
    pub sync_desktop_stall_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxFilesHiberProbeIsolationGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxFilesHiberProbeIsolationGate {
    /// Creates an empty zero-allocation Files-window hibernation probe isolation gate.
    pub fn new() -> Self {
        Self {
            pending: [PendingHiberSlot::default(); VTX_MAX_PENDING_HIBER_PROBES],
            hiber_probes_ok: 0,
            hiber_eject_cleanups_ok: 0,
            revoked_pending_hiber_probes: 0,
            max_hiber_desktop_stall_us: 0,
            non_windows_disk_rejects: 0,
            sync_desktop_stall_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Returns count of currently pending hibernation probes (must reach `0` after completion/eject).
    #[inline]
    pub fn active_pending_probes(&self) -> u32 {
        self.pending.iter().filter(|s| s.active).count() as u32
    }

    /// Starts a non-blocking hibernation probe on a Windows-shared disk (`<= 5,000 us` Core 0 stall).
    pub fn start_hiber_probe(&mut self, spec: HiberProbeSpec) -> Result<(), HiberProbeError> {
        if spec.probe_id == 0 || spec.disk_id == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HiberProbeError::InvalidParams);
        }
        if spec.share_kind != DiskShareKind::WindowsShared {
            self.non_windows_disk_rejects = self.non_windows_disk_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HiberProbeError::NonWindowsDiskProbeForbidden);
        }
        if !spec.non_blocking_worker || spec.desktop_stall_us > VTX_MAX_HIBER_DESKTOP_STALL_US {
            self.sync_desktop_stall_rejects = self.sync_desktop_stall_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HiberProbeError::SyncDesktopStallForbidden);
        }
        if self
            .pending
            .iter()
            .any(|s| s.active && s.probe_id == spec.probe_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HiberProbeError::DuplicateProbe);
        }
        let Some(slot) = self.pending.iter_mut().find(|s| !s.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HiberProbeError::PendingTableFull);
        };
        *slot = PendingHiberSlot {
            active: true,
            probe_id: spec.probe_id,
            disk_id: spec.disk_id,
        };
        if spec.desktop_stall_us > self.max_hiber_desktop_stall_us {
            self.max_hiber_desktop_stall_us = spec.desktop_stall_us;
        }
        Ok(())
    }

    /// Completes one pending hibernation probe and frees its slot cleanly.
    pub fn complete_hiber_probe(
        &mut self,
        probe_id: u32,
        hiber_present: bool,
    ) -> Result<bool, HiberProbeError> {
        let Some(slot) = self
            .pending
            .iter_mut()
            .find(|s| s.active && s.probe_id == probe_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HiberProbeError::ProbeNotFound);
        };
        *slot = PendingHiberSlot::default();
        self.hiber_probes_ok = self.hiber_probes_ok.saturating_add(1);
        Ok(hiber_present)
    }

    /// Handles USB/NVMe disk ejection during active hibernation probing, rejecting synchronous
    /// desktop stalls (`> 5,000 us`) and atomically revoking all pending probes for `ev.disk_id`.
    pub fn handle_disk_eject_during_probe(
        &mut self,
        ev: HiberEjectEvent,
    ) -> Result<u32, HiberProbeError> {
        if ev.disk_id == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HiberProbeError::InvalidParams);
        }
        if ev.sync_blocked_desktop || ev.desktop_stall_us > VTX_MAX_HIBER_DESKTOP_STALL_US {
            self.sync_desktop_stall_rejects = self.sync_desktop_stall_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HiberProbeError::SyncDesktopStallForbidden);
        }
        let mut revoked = 0u32;
        for s in &mut self.pending {
            if s.active && s.disk_id == ev.disk_id {
                *s = PendingHiberSlot::default();
                revoked = revoked.saturating_add(1);
            }
        }
        self.hiber_eject_cleanups_ok = self.hiber_eject_cleanups_ok.saturating_add(1);
        self.revoked_pending_hiber_probes =
            self.revoked_pending_hiber_probes.saturating_add(revoked);
        if ev.desktop_stall_us > self.max_hiber_desktop_stall_us {
            self.max_hiber_desktop_stall_us = ev.desktop_stall_us;
        }
        Ok(revoked)
    }

    /// Clearing zero-allocation JSON writer for hibernation probe isolation status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"hiber_ok\":")?;
        w.push_u64(u64::from(self.hiber_probes_ok))?;
        w.push_str(",\"ejects\":")?;
        w.push_u64(u64::from(self.hiber_eject_cleanups_ok))?;
        w.push_str(",\"max_stall_us\":")?;
        w.push_u64(self.max_hiber_desktop_stall_us)?;
        w.push_str(",\"pending\":")?;
        w.push_u64(u64::from(self.active_pending_probes()))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 4: `CRNVTX35` AEAD Receipt Sealer (160 B, Cached AES-256-GCM, 0 Allocs)
// ============================================================================

/// Telemetry payload sealed inside one 160-byte `CRNVTX35` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx35Telemetry {
    /// True when all 4 physical Intel cores passed the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// True when Dekker CC6/HLT handback sleep and post-release P2/CPB reconciliation passed.
    pub dekker_cc6_verified: bool,
    /// True when prefix-safe `append_json_into` preserved prior bytes intact.
    pub prefix_json_preserved_ok: bool,
    /// True when hibernation probing ran exclusively on Windows-shared disks.
    pub hiber_windows_only_verified: bool,
    /// Count of drained APs cleanly reaped.
    pub reaped_aps_ok: u32,
    /// Count of Dekker `SeqCst` + IPI wakes verified.
    pub dekker_wakes_ok: u32,
    /// Count of APs reconciled to `P2` + `cpb_dis = true` after release observation.
    pub pstate_reconciled_aps: u32,
    /// Max awake busy-spinning done-but-unreleased APs (must be `0`).
    pub max_awake_handback_spin_aps: u32,
    /// Max post-handback idle wattage delta in milliwatts (`<= 1,500 mW`).
    pub max_post_handback_idle_delta_mw: u32,
    /// Warm starts audited cleanly on Core 1.
    pub warm_starts_audited_ok: u32,
    /// Max Core 0 desktop wait in microseconds (`<= 12,000 us`).
    pub max_desktop_core_wait_us: u32,
    /// Max unattributed guest wait in microseconds (`<= 220,000 us`).
    pub max_unattributed_guest_wait_us: u32,
    /// Completed non-blocking hibernation probes on Core 2.
    pub hiber_probes_ok: u32,
    /// Eject cleanups completed during hibernation probing.
    pub hiber_eject_cleanups_ok: u32,
    /// Max Core 0 desktop stall during hibernation probing/eject (`<= 5,000 us`).
    pub max_hiber_desktop_stall_us: u32,
    /// Real Linux 6.18.65 interactive p99 latency on Core 3 (`< 8,333 us`).
    pub interactive_p99_us: u64,
    /// Total fail-closed adversarial rejections across Cores 0–2.
    pub total_invalid_probes_rejected: u64,
    /// SHA-256 digest of the Linux Zygote workload.
    pub workload_sha256: [u8; 32],
    /// Lower 16 bytes of the OVMF Zygote digest.
    pub peer_digest_lo: [u8; 16],
}

/// Fail-closed error returned by [`CrnVtx35ReceiptSealer`] and [`verify_crnvtx35_receipt_noalloc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt35Error {
    /// All-zero encryption key rejected.
    InvalidKey,
    /// Caller buffer does not match `CRNVTX35_RECEIPT_BYTES` (`160 B`).
    InvalidBufferLen,
    /// Nonce counter reached saturation.
    NonceExhausted,
    /// Missing or mismatched `"CRNVTX35"` magic header.
    BadMagic,
    /// Unsupported wire version.
    UnsupportedVersion,
    /// AEAD authentication tag verification failed.
    AuthFailed,
    /// Inner CRC32 or reserved-field check failed after decryption.
    CorruptPayload,
}

/// Cached AES-256-GCM sealer & verifier for 160-byte `CRNVTX35` receipts (`0` steady-state allocs).
pub struct CrnVtx35ReceiptSealer {
    cipher: Aes256Gcm,
    nonce_seq: u64,
}

impl CrnVtx35ReceiptSealer {
    /// Initializes a cached AES-256-GCM receipt sealer, rejecting an all-zero key.
    pub fn new(key: [u8; 32]) -> Result<Self, Receipt35Error> {
        if is_all_zero(&key) {
            return Err(Receipt35Error::InvalidKey);
        }
        Ok(Self {
            cipher: Aes256Gcm::new_from_slice(&key).map_err(|_| Receipt35Error::InvalidKey)?,
            nonce_seq: 1,
        })
    }

    /// Seals `telem` into a 160-byte AEAD `CRNVTX35` receipt in place (`0` allocs).
    pub fn encode_receipt_into(
        &mut self,
        telem: &CrnVtx35Telemetry,
        out: &mut [u8],
    ) -> Result<usize, Receipt35Error> {
        if out.len() != CRNVTX35_RECEIPT_BYTES {
            return Err(Receipt35Error::InvalidBufferLen);
        }
        let seq = self.nonce_seq;
        self.nonce_seq = seq.checked_add(1).ok_or(Receipt35Error::NonceExhausted)?;

        out[0..8].copy_from_slice(&CRNVTX35_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX35_VERSION.to_le_bytes());
        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[0..8].copy_from_slice(&seq.to_le_bytes());
        nonce_bytes[8..12].copy_from_slice(b"VX35");
        out[12..24].copy_from_slice(&nonce_bytes);

        let mut plain = [0u8; 120];
        pack_telemetry(telem, &mut plain);
        let mut aad = [0u8; 24];
        aad.copy_from_slice(&out[0..24]);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let tag = self
            .cipher
            .encrypt_in_place_detached(nonce, &aad, &mut plain)
            .map_err(|_| Receipt35Error::AuthFailed)?;
        out[24..144].copy_from_slice(&plain);
        out[144..160].copy_from_slice(tag.as_slice());
        Ok(CRNVTX35_RECEIPT_BYTES)
    }

    /// Authenticates and decodes a 160-byte `CRNVTX35` receipt using the cached schedule (`0` allocs).
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx35Telemetry, Receipt35Error> {
        verify_with_cipher(&self.cipher, receipt)
    }
}

/// One-shot cold verification of a 160-byte `CRNVTX35` AEAD receipt (`0` allocs).
pub fn verify_crnvtx35_receipt_noalloc(
    key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx35Telemetry, Receipt35Error> {
    if is_all_zero(key) {
        return Err(Receipt35Error::InvalidKey);
    }
    let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| Receipt35Error::InvalidKey)?;
    verify_with_cipher(&cipher, receipt)
}

fn pack_telemetry(t: &CrnVtx35Telemetry, plain: &mut [u8; 120]) {
    let flags = u8::from(t.all_4_simultaneous)
        | (u8::from(t.dekker_cc6_verified) << 1)
        | (u8::from(t.prefix_json_preserved_ok) << 2)
        | (u8::from(t.hiber_windows_only_verified) << 3);
    plain[0] = flags;
    plain[1..4].fill(0);
    plain[4..8].copy_from_slice(&t.reaped_aps_ok.to_le_bytes());
    plain[8..12].copy_from_slice(&t.dekker_wakes_ok.to_le_bytes());
    plain[12..16].copy_from_slice(&t.pstate_reconciled_aps.to_le_bytes());
    plain[16..20].copy_from_slice(&t.max_awake_handback_spin_aps.to_le_bytes());
    plain[20..24].copy_from_slice(&t.max_post_handback_idle_delta_mw.to_le_bytes());
    plain[24..28].copy_from_slice(&t.warm_starts_audited_ok.to_le_bytes());
    plain[28..32].copy_from_slice(&t.max_desktop_core_wait_us.to_le_bytes());
    plain[32..36].copy_from_slice(&t.max_unattributed_guest_wait_us.to_le_bytes());
    plain[36..40].copy_from_slice(&t.hiber_probes_ok.to_le_bytes());
    plain[40..44].copy_from_slice(&t.hiber_eject_cleanups_ok.to_le_bytes());
    plain[44..48].copy_from_slice(&t.max_hiber_desktop_stall_us.to_le_bytes());
    plain[48..56].copy_from_slice(&t.interactive_p99_us.to_le_bytes());
    plain[56..64].copy_from_slice(&t.total_invalid_probes_rejected.to_le_bytes());
    plain[64..96].copy_from_slice(&t.workload_sha256);
    plain[96..112].copy_from_slice(&t.peer_digest_lo);
    plain[112..116].fill(0);
    let crc = crc32_ieee_fast(&plain[0..116]);
    plain[116..120].copy_from_slice(&crc.to_le_bytes());
}

fn verify_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx35Telemetry, Receipt35Error> {
    if receipt.len() != CRNVTX35_RECEIPT_BYTES {
        return Err(Receipt35Error::InvalidBufferLen);
    }
    if receipt[0..8] != CRNVTX35_MAGIC {
        return Err(Receipt35Error::BadMagic);
    }
    let ver = u32::from_le_bytes([receipt[8], receipt[9], receipt[10], receipt[11]]);
    if ver != CRNVTX35_VERSION {
        return Err(Receipt35Error::UnsupportedVersion);
    }
    let nonce = Nonce::from_slice(&receipt[12..24]);
    let tag = Tag::from_slice(&receipt[144..160]);
    let mut plain = [0u8; 120];
    plain.copy_from_slice(&receipt[24..144]);
    cipher
        .decrypt_in_place_detached(nonce, &receipt[0..24], &mut plain, tag)
        .map_err(|_| Receipt35Error::AuthFailed)?;

    if plain[1] != 0
        || plain[2] != 0
        || plain[3] != 0
        || (plain[0] & !0x0F) != 0
        || plain[112..116] != [0u8; 4]
    {
        return Err(Receipt35Error::CorruptPayload);
    }
    let stored_crc = u32::from_le_bytes([plain[116], plain[117], plain[118], plain[119]]);
    if stored_crc != crc32_ieee_fast(&plain[0..116]) {
        return Err(Receipt35Error::CorruptPayload);
    }
    let mut workload_sha256 = [0u8; 32];
    workload_sha256.copy_from_slice(&plain[64..96]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&plain[96..112]);
    let flags = plain[0];
    Ok(CrnVtx35Telemetry {
        all_4_simultaneous: (flags & 1) != 0,
        dekker_cc6_verified: (flags & 2) != 0,
        prefix_json_preserved_ok: (flags & 4) != 0,
        hiber_windows_only_verified: (flags & 8) != 0,
        reaped_aps_ok: u32::from_le_bytes([plain[4], plain[5], plain[6], plain[7]]),
        dekker_wakes_ok: u32::from_le_bytes([plain[8], plain[9], plain[10], plain[11]]),
        pstate_reconciled_aps: u32::from_le_bytes([plain[12], plain[13], plain[14], plain[15]]),
        max_awake_handback_spin_aps: u32::from_le_bytes([
            plain[16], plain[17], plain[18], plain[19],
        ]),
        max_post_handback_idle_delta_mw: u32::from_le_bytes([
            plain[20], plain[21], plain[22], plain[23],
        ]),
        warm_starts_audited_ok: u32::from_le_bytes([plain[24], plain[25], plain[26], plain[27]]),
        max_desktop_core_wait_us: u32::from_le_bytes([plain[28], plain[29], plain[30], plain[31]]),
        max_unattributed_guest_wait_us: u32::from_le_bytes([
            plain[32], plain[33], plain[34], plain[35],
        ]),
        hiber_probes_ok: u32::from_le_bytes([plain[36], plain[37], plain[38], plain[39]]),
        hiber_eject_cleanups_ok: u32::from_le_bytes([plain[40], plain[41], plain[42], plain[43]]),
        max_hiber_desktop_stall_us: u32::from_le_bytes([
            plain[44], plain[45], plain[46], plain[47],
        ]),
        interactive_p99_us: u64::from_le_bytes([
            plain[48], plain[49], plain[50], plain[51], plain[52], plain[53], plain[54], plain[55],
        ]),
        total_invalid_probes_rejected: u64::from_le_bytes([
            plain[56], plain[57], plain[58], plain[59], plain[60], plain[61], plain[62], plain[63],
        ]),
        workload_sha256,
        peer_digest_lo,
    })
}

// ============================================================================
// Part 5: End-to-End Phase 35 Summary & Prefix-Safe Zero-Alloc JSON Serializer
// ============================================================================

/// Fail-closed 4-core simultaneous Phase 35 summary (`CRNVTX35`, Probe #34).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxApHandbackWaitHiberSummary {
    /// True if embedded real Linux 6.18.65 `bzImage` booted in Stage 1.
    pub real_linux_present: bool,
    /// True if embedded unmodified 4 MiB EDK2 `OVMF.4m.fd` booted in Stage 1.
    pub ovmf_present: bool,
    /// VM arena bytes after Stage 1 teardown (`== 0`).
    pub arena_bytes_mid: u64,
    /// True when all 4 physical Intel cores entered the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// Physical LAPIC ID executing Core 0 drained-AP handback gate.
    pub handback_host_apic: u32,
    /// Physical LAPIC ID executing Core 1 OVMF + warm-start wait decomposition gate.
    pub ovmf_wait_host_apic: u32,
    /// Physical LAPIC ID executing Core 2 non-blocking hibernation probe isolation gate.
    pub hiber_host_apic: u32,
    /// Physical LAPIC ID executing Core 3 real Linux 6.18.65 interactive pacing.
    pub linux_interactive_host_apic: u32,
    /// Distinct VPID assigned to the Core 3 Linux guest.
    pub interactive_vpid: u16,
    /// Distinct VPID assigned to the Core 1 OVMF guest.
    pub ovmf_vpid: u16,
    /// True if Core 3 Linux interactive clone succeeded.
    pub interactive_ok: bool,
    /// True if Core 1 OVMF clone succeeded.
    pub ovmf_ok: bool,
    /// Live PID reported by OVMF Windows-agent clone (`== 4001`).
    pub ovmf_pid: u32,
    /// Measured 120 Hz interactive p99 latency in microseconds (`< 8,333 us`).
    pub interactive_p99_us: u64,
    /// Count of interactive 120 Hz budget violations (`== 0`).
    pub interactive_budget_violations: u32,
    /// Drained AP workers cleanly reaped via CC6 sleep + Dekker release + P2 reconciliation.
    pub reaped_aps_ok: u32,
    /// Verified Dekker `SeqCst` + IPI handback wakes.
    pub dekker_wakes_ok: u32,
    /// APs reconciled to `P2` + `cpb_dis = true` after release observation and before ack.
    pub pstate_reconciled_aps: u32,
    /// Max awake busy-spinning done-but-unreleased APs (`== 0`).
    pub max_awake_handback_spin_aps: u32,
    /// Max observed post-handback idle wattage jump (`<= 1,500 mW`).
    pub max_post_handback_idle_delta_mw: u32,
    /// Rejected non-CC6 / busy-spin drain probes.
    pub unreleased_spin_rejects: u32,
    /// Rejected missed Dekker `SeqCst` / IPI wake probes.
    pub dekker_wake_miss_rejects: u32,
    /// Rejected stale `P0` / boost / pre-release reconciliation probes.
    pub stale_pstate_rejects: u32,
    /// Rejected `> 1,500 mW` idle power jump probes.
    pub idle_power_jump_rejects: u32,
    /// Unreaped AP slots remaining at end of probe (`== 0`).
    pub leaked_unreaped_aps: u32,
    /// Warm guest starts passing wait-budget decomposition.
    pub warm_starts_audited_ok: u32,
    /// Max Core 0 desktop wait during warm starts (`<= 12,000 us`).
    pub max_desktop_core_wait_us: u64,
    /// Max unattributed guest wait during warm starts (`<= 220,000 us`).
    pub max_unattributed_guest_wait_us: u64,
    /// Rejected `> 12,000 us` Core 0 desktop-wait probes.
    pub desktop_wait_budget_rejects: u32,
    /// Rejected `> 220,000 us` unattributed guest-timer/IPC stall probes.
    pub unattributed_stall_rejects: u32,
    /// Rejected forged negative wait interval probes.
    pub forged_negative_wait_rejects: u32,
    /// Rejected `cpu + wait > wall` / unaccounted wall-time gap probes.
    pub unaccounted_gap_rejects: u32,
    /// Completed non-blocking hibernation probes on Windows-shared disks.
    pub hiber_probes_ok: u32,
    /// Clean eject cleanups revoking pending hibernation probes within `<= 5,000 us`.
    pub hiber_eject_cleanups_ok: u32,
    /// Total pending hibernation probes revoked on disk eject.
    pub revoked_pending_hiber_probes: u32,
    /// Max Core 0 desktop stall during hibernation probe/eject (`<= 5,000 us`).
    pub max_hiber_desktop_stall_us: u64,
    /// Rejected hibernation probes targeting non-Windows disks.
    pub non_windows_disk_rejects: u32,
    /// Rejected synchronous or `> 5,000 us` (`> 50 ms`) desktop stalls.
    pub sync_desktop_stall_rejects: u32,
    /// Leaked pending hibernation probes remaining after completion/eject (`== 0`).
    pub leaked_pending_hiber_probes: u32,
    /// Total fail-closed adversarial rejections across Cores 0–2 (`>= 1,000`).
    pub total_invalid_probes_rejected: u64,
    /// True when prefix-safe `append_json_into` preserved existing prefix bytes.
    pub prefix_json_preserved_ok: bool,
    /// True when 160-byte AEAD `CRNVTX35` receipt sealed & verified (cached + cold).
    pub crnvtx35_receipt_ok: bool,
    /// True when 1-bit tamper on `CRNVTX35` receipt was rejected fail-closed.
    pub crnvtx35_tamper_rejected: bool,
    /// VM arena bytes remaining after full teardown (`== 0`).
    pub arena_bytes_after: u64,
}

impl VtxApHandbackWaitHiberSummary {
    /// Fail-closed verification across every Phase 35 bare-metal invariant.
    pub fn verify(&self) -> bool {
        let apics = [
            self.handback_host_apic,
            self.ovmf_wait_host_apic,
            self.hiber_host_apic,
            self.linux_interactive_host_apic,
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
            && self.interactive_p99_us < VTX_XR_120HZ_BUDGET_US
            && self.interactive_budget_violations == 0
            && self.reaped_aps_ok >= 120
            && self.dekker_wakes_ok == self.reaped_aps_ok
            && self.pstate_reconciled_aps == self.reaped_aps_ok
            && self.max_awake_handback_spin_aps == 0
            && self.max_post_handback_idle_delta_mw <= VTX_MAX_HANDBACK_IDLE_DELTA_MW
            && self.unreleased_spin_rejects >= 80
            && self.dekker_wake_miss_rejects >= 80
            && self.stale_pstate_rejects >= 80
            && self.idle_power_jump_rejects >= 80
            && self.leaked_unreaped_aps == 0
            && self.warm_starts_audited_ok >= 120
            && self.max_desktop_core_wait_us > 0
            && self.max_desktop_core_wait_us <= VTX_MAX_DESKTOP_CORE_WAIT_US
            && self.max_unattributed_guest_wait_us > 0
            && self.max_unattributed_guest_wait_us <= VTX_MAX_UNATTRIBUTED_GUEST_WAIT_US
            && self.desktop_wait_budget_rejects >= 80
            && self.unattributed_stall_rejects >= 80
            && self.forged_negative_wait_rejects >= 80
            && self.unaccounted_gap_rejects >= 80
            && self.hiber_probes_ok >= 120
            && self.hiber_eject_cleanups_ok >= 60
            && self.revoked_pending_hiber_probes >= 60
            && self.max_hiber_desktop_stall_us > 0
            && self.max_hiber_desktop_stall_us <= VTX_MAX_HIBER_DESKTOP_STALL_US
            && self.non_windows_disk_rejects >= 160
            && self.sync_desktop_stall_rejects >= 160
            && self.leaked_pending_hiber_probes == 0
            && self.total_invalid_probes_rejected >= 1_000
            && self.prefix_json_preserved_ok
            && self.crnvtx35_receipt_ok
            && self.crnvtx35_tamper_rejected
            && self.arena_bytes_after == 0
    }

    /// Clearing zero-allocation JSON writer into `out` starting at byte 0.
    pub fn write_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, leaving `out[..offset]` intact.
    pub fn append_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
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
        w.push_str(", \"handback_host_apic\": ")?;
        w.push_u64(u64::from(self.handback_host_apic))?;
        w.push_str(", \"ovmf_wait_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_wait_host_apic))?;
        w.push_str(", \"hiber_host_apic\": ")?;
        w.push_u64(u64::from(self.hiber_host_apic))?;
        w.push_str(", \"linux_interactive_host_apic\": ")?;
        w.push_u64(u64::from(self.linux_interactive_host_apic))?;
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
        w.push_str(", \"reaped_aps_ok\": ")?;
        w.push_u64(u64::from(self.reaped_aps_ok))?;
        w.push_str(", \"dekker_wakes_ok\": ")?;
        w.push_u64(u64::from(self.dekker_wakes_ok))?;
        w.push_str(", \"pstate_reconciled_aps\": ")?;
        w.push_u64(u64::from(self.pstate_reconciled_aps))?;
        w.push_str(", \"max_awake_handback_spin_aps\": ")?;
        w.push_u64(u64::from(self.max_awake_handback_spin_aps))?;
        w.push_str(", \"max_post_handback_idle_delta_mw\": ")?;
        w.push_u64(u64::from(self.max_post_handback_idle_delta_mw))?;
        w.push_str(", \"unreleased_spin_rejects\": ")?;
        w.push_u64(u64::from(self.unreleased_spin_rejects))?;
        w.push_str(", \"dekker_wake_miss_rejects\": ")?;
        w.push_u64(u64::from(self.dekker_wake_miss_rejects))?;
        w.push_str(", \"stale_pstate_rejects\": ")?;
        w.push_u64(u64::from(self.stale_pstate_rejects))?;
        w.push_str(", \"idle_power_jump_rejects\": ")?;
        w.push_u64(u64::from(self.idle_power_jump_rejects))?;
        w.push_str(", \"leaked_unreaped_aps\": ")?;
        w.push_u64(u64::from(self.leaked_unreaped_aps))?;
        w.push_str(", \"warm_starts_audited_ok\": ")?;
        w.push_u64(u64::from(self.warm_starts_audited_ok))?;
        w.push_str(", \"max_desktop_core_wait_us\": ")?;
        w.push_u64(self.max_desktop_core_wait_us)?;
        w.push_str(", \"max_unattributed_guest_wait_us\": ")?;
        w.push_u64(self.max_unattributed_guest_wait_us)?;
        w.push_str(", \"desktop_wait_budget_rejects\": ")?;
        w.push_u64(u64::from(self.desktop_wait_budget_rejects))?;
        w.push_str(", \"unattributed_stall_rejects\": ")?;
        w.push_u64(u64::from(self.unattributed_stall_rejects))?;
        w.push_str(", \"forged_negative_wait_rejects\": ")?;
        w.push_u64(u64::from(self.forged_negative_wait_rejects))?;
        w.push_str(", \"unaccounted_gap_rejects\": ")?;
        w.push_u64(u64::from(self.unaccounted_gap_rejects))?;
        w.push_str(", \"hiber_probes_ok\": ")?;
        w.push_u64(u64::from(self.hiber_probes_ok))?;
        w.push_str(", \"hiber_eject_cleanups_ok\": ")?;
        w.push_u64(u64::from(self.hiber_eject_cleanups_ok))?;
        w.push_str(", \"revoked_pending_hiber_probes\": ")?;
        w.push_u64(u64::from(self.revoked_pending_hiber_probes))?;
        w.push_str(", \"max_hiber_desktop_stall_us\": ")?;
        w.push_u64(self.max_hiber_desktop_stall_us)?;
        w.push_str(", \"non_windows_disk_rejects\": ")?;
        w.push_u64(u64::from(self.non_windows_disk_rejects))?;
        w.push_str(", \"sync_desktop_stall_rejects\": ")?;
        w.push_u64(u64::from(self.sync_desktop_stall_rejects))?;
        w.push_str(", \"leaked_pending_hiber_probes\": ")?;
        w.push_u64(u64::from(self.leaked_pending_hiber_probes))?;
        w.push_str(", \"total_invalid_probes_rejected\": ")?;
        w.push_u64(self.total_invalid_probes_rejected)?;
        w.push_str(", \"prefix_json_preserved_ok\": ")?;
        w.push_bool(self.prefix_json_preserved_ok)?;
        w.push_str(", \"crnvtx35_receipt_ok\": ")?;
        w.push_bool(self.crnvtx35_receipt_ok)?;
        w.push_str(", \"crnvtx35_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx35_tamper_rejected)?;
        w.push_str(", \"arena_bytes_after\": ")?;
        w.push_u64(self.arena_bytes_after)?;
        w.push_str(", \"error\": null}\n")?;
        offset.checked_add(w.pos)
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
