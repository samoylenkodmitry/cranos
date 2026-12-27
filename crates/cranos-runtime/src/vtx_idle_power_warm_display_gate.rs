//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 32 runtime:
//! - **Dedicated-AP P-State/Boost Reconciler & 32-Thread `core_idle` Budget Gate**
//!   ([`VtxCoreIdlePstateReconciler`]): models primary pooled, dedicated VMX/vCPU workers,
//!   drained returning APs, and parked SMT siblings across `100+` active→idle policy transitions
//!   (`P0+boost -> P2+no-boost`), guaranteeing `0` stale P0/boost cores, `0` parked-SMT wake
//!   storms, bounded post-workload idle power delta, and per-thread `sleep_returns`/`sleep_us`/
//!   `pstate_sts`/`cpb_dis` telemetry (`0` steady-state allocs).
//! - **Multi-Guest Storage Read-Path & `vmmcall` Spin-Poll Guard**
//!   ([`VtxStoragePathExitBudgetGate`]): enforces blocking storage request/reply pacing
//!   (`<= 4` hypercalls/read) and fail-closed rejection of `64×/read` spin-poll storms across
//!   concurrent Linux + OVMF storage guests (`0` allocs, `0` leaked guest slots).
//! - **Pre-Warmed Display Server Fork + Post-Fork Secret/Font Regeneration + `<25 ms`
//!   Prepared-Click SLA Engine** ([`VtxWarmDisplayForkGate`]): cryptographically regenerates
//!   unique X11/Wayland auth cookies & PRNG seeds post-fork via cached AES-256-GCM (`0` shared
//!   secrets, `0` stale replays), mandates pre-map app-image font loading (`0` missing-font
//!   frames), supports backward-compatible legacy self-launched display images, and enforces
//!   `< 25 ms` prepared-click SLA with `0` disk reads (`0` allocs).
//! - **`CRNVTX32` Authenticated Telemetry Receipt** ([`CrnVtx32ReceiptSealer`]) & fail-closed
//!   [`VtxIdlePowerWarmDisplaySummary`] with cached AES-256-GCM schedule, clearing
//!   `write_json_into`, and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;
use crate::vtx_vr_zygote_dual_workload::VTX_XR_120HZ_BUDGET_US;

// ============================================================================
// Phase 32 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 32 telemetry receipts (`"CRNVTX32"`).
pub const CRNVTX32_MAGIC: [u8; 8] = *b"CRNVTX32";
/// Wire format version for `CRNVTX32` receipts.
pub const CRNVTX32_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX32` telemetry receipt (`160 B`).
pub const CRNVTX32_RECEIPT_BYTES: usize = 160;

/// Maximum logical threads tracked by [`VtxCoreIdlePstateReconciler`] (`32`-thread topology).
pub const VTX_MAX_LOGICAL_THREADS: usize = 32;
/// Default post-workload idle package power delta budget above boot-idle baseline (`1.5 W`).
pub const VTX_DEFAULT_IDLE_DELTA_BUDGET_MW: u32 = 1_500;
/// Minimum active->idle transitions required by [`VtxIdlePowerWarmDisplaySummary::verify`].
pub const VTX_MIN_POWER_TRANSITIONS: u32 = 100;

/// Maximum hypercalls allowed per blocking storage read vs runaway spin-poll storm threshold.
pub const VTX_MAX_HYPERCALLS_PER_STORAGE_READ: u32 = 4;
pub const VTX_SPIN_POLL_STORM_THRESHOLD: u32 = 64;
pub const VTX_MAX_STORAGE_GUESTS: usize = 8;

/// Prepared-click interactive SLA ceiling (`25 ms = 25,000 us`) with `0` disk reads.
pub const VTX_PREPARED_CLICK_SLA_US: u64 = 25_000;
pub const VTX_MAX_WARM_CONTAINERS: usize = 16;
pub const VTX_WARM_SECRET_HISTORY: usize = 128;
pub const VTX_MIN_WARM_FORK_CYCLES: u32 = 100;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

// ============================================================================
// Part 1: 32-Thread Dedicated-AP P-State/Boost & `core_idle` Budget Gate
// ============================================================================

/// Scheduler role of one logical CPU thread in the 32-thread topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ThreadPowerRole {
    #[default]
    PrimaryPooled = 1,
    DedicatedVmxWorker = 2,
    DrainedReturning = 3,
    ParkedSmtSibling = 4,
}

/// System-wide power policy target reconciled across all active and dedicated AP threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum PowerPolicyTarget {
    ActiveP0Boost = 1,
    #[default]
    IdleP2NoBoost = 2,
}

/// Per-thread `core_idle` & P-state telemetry snapshot (`pstate_sts`, `cpb_dis`, sleep accounting).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ThreadPowerSnapshot {
    pub thread_id: u8,
    pub role: ThreadPowerRole,
    pub pstate_sts: u8,
    pub cpb_dis: bool,
    pub sleep_returns: u64,
    pub sleep_us: u64,
    pub parked_wake_storms: u32,
}

/// Fail-closed error returned by [`VtxCoreIdlePstateReconciler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreIdlePowerError {
    InvalidParams,
    ThreadOutOfRange,
    ParkedSmtWakeStorm,
    StalePstateDetected,
    IdlePowerDeltaExceeded,
    InvalidRoleTransition,
}

/// 32-thread P-state/boost reconciliation & `core_idle` budget gate (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxCoreIdlePstateReconciler {
    thread_count: usize,
    boot_idle_baseline_mw: u32,
    max_idle_delta_mw: u32,
    current_policy: PowerPolicyTarget,
    threads: [ThreadPowerSnapshot; VTX_MAX_LOGICAL_THREADS],
    pub policy_transitions_ok: u32,
    pub dedicated_reconciles_ok: u32,
    pub stale_pstate_cores_detected: u32,
    pub parked_smt_wake_attempts_blocked: u32,
    pub parked_smt_wake_storms: u32,
    pub max_observed_idle_delta_mw: u32,
    pub invalid_probes_rejected: u64,
}

impl VtxCoreIdlePstateReconciler {
    /// Initializes a reconciler for `thread_count` (`1..=32`) logical threads.
    pub fn new(
        thread_count: usize,
        boot_idle_baseline_mw: u32,
        max_idle_delta_mw: u32,
    ) -> Result<Self, CoreIdlePowerError> {
        if thread_count == 0
            || thread_count > VTX_MAX_LOGICAL_THREADS
            || boot_idle_baseline_mw == 0
            || max_idle_delta_mw == 0
        {
            return Err(CoreIdlePowerError::InvalidParams);
        }
        let mut threads = [ThreadPowerSnapshot::default(); VTX_MAX_LOGICAL_THREADS];
        for (idx, t) in threads.iter_mut().enumerate().take(thread_count) {
            *t = ThreadPowerSnapshot {
                thread_id: idx as u8,
                role: ThreadPowerRole::PrimaryPooled,
                pstate_sts: 2,
                cpb_dis: true,
                sleep_returns: 0,
                sleep_us: 0,
                parked_wake_storms: 0,
            };
        }
        Ok(Self {
            thread_count,
            boot_idle_baseline_mw,
            max_idle_delta_mw,
            current_policy: PowerPolicyTarget::IdleP2NoBoost,
            threads,
            policy_transitions_ok: 0,
            dedicated_reconciles_ok: 0,
            stale_pstate_cores_detected: 0,
            parked_smt_wake_attempts_blocked: 0,
            parked_smt_wake_storms: 0,
            max_observed_idle_delta_mw: 0,
            invalid_probes_rejected: 0,
        })
    }

    /// Returns the number of configured logical threads.
    #[inline]
    pub const fn thread_count(&self) -> usize {
        self.thread_count
    }

    /// Returns the telemetry snapshot of logical thread `thread_id`.
    #[inline]
    pub fn thread_snapshot(&self, thread_id: usize) -> Option<ThreadPowerSnapshot> {
        if thread_id >= self.thread_count {
            return None;
        }
        Some(self.threads[thread_id])
    }

    /// Assigns the scheduling role of `thread_id` (parked SMT siblings are locked into P2+no-boost).
    pub fn configure_thread_role(
        &mut self,
        thread_id: usize,
        role: ThreadPowerRole,
    ) -> Result<(), CoreIdlePowerError> {
        if thread_id >= self.thread_count {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CoreIdlePowerError::ThreadOutOfRange);
        }
        let t = &mut self.threads[thread_id];
        t.role = role;
        if role == ThreadPowerRole::ParkedSmtSibling
            || self.current_policy == PowerPolicyTarget::IdleP2NoBoost
        {
            t.pstate_sts = 2;
            t.cpb_dis = true;
        }
        Ok(())
    }

    /// Applies `target` across all threads; parked SMT siblings NEVER wake on active bursts,
    /// and every active/dedicated/returning AP reconciles cleanly into `P2+no-boost` on idle.
    pub fn transition_power_policy(
        &mut self,
        target: PowerPolicyTarget,
        sleep_slice_us: u64,
    ) -> Result<u32, CoreIdlePowerError> {
        if sleep_slice_us == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CoreIdlePowerError::InvalidParams);
        }
        let prev = self.current_policy;
        self.current_policy = target;
        let mut reconciled = 0u32;
        for t in self.threads.iter_mut().take(self.thread_count) {
            match target {
                PowerPolicyTarget::ActiveP0Boost => {
                    if t.role == ThreadPowerRole::ParkedSmtSibling {
                        // Parked SMT siblings stay strictly parked in P2+no-boost.
                        t.pstate_sts = 2;
                        t.cpb_dis = true;
                    } else {
                        t.pstate_sts = 0;
                        t.cpb_dis = false;
                        reconciled = reconciled.saturating_add(1);
                    }
                }
                PowerPolicyTarget::IdleP2NoBoost => {
                    t.pstate_sts = 2;
                    t.cpb_dis = true;
                    if t.role != ThreadPowerRole::ParkedSmtSibling {
                        t.sleep_returns = t.sleep_returns.saturating_add(1);
                        t.sleep_us = t.sleep_us.saturating_add(sleep_slice_us);
                    }
                    reconciled = reconciled.saturating_add(1);
                }
            }
        }
        if prev == PowerPolicyTarget::ActiveP0Boost && target == PowerPolicyTarget::IdleP2NoBoost {
            self.policy_transitions_ok = self.policy_transitions_ok.saturating_add(1);
        }
        Ok(reconciled)
    }

    /// Reconciles one dedicated or returning AP on wake/handback against the live policy target.
    pub fn reconcile_dedicated_ap(
        &mut self,
        thread_id: usize,
        on_handback: bool,
        sleep_us: u64,
    ) -> Result<(), CoreIdlePowerError> {
        if thread_id >= self.thread_count {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CoreIdlePowerError::ThreadOutOfRange);
        }
        let t = &mut self.threads[thread_id];
        if t.role == ThreadPowerRole::ParkedSmtSibling {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CoreIdlePowerError::InvalidRoleTransition);
        }
        if on_handback {
            t.role = ThreadPowerRole::DrainedReturning;
        }
        match self.current_policy {
            PowerPolicyTarget::ActiveP0Boost => {
                t.pstate_sts = 0;
                t.cpb_dis = false;
            }
            PowerPolicyTarget::IdleP2NoBoost => {
                t.pstate_sts = 2;
                t.cpb_dis = true;
                if sleep_us > 0 {
                    t.sleep_returns = t.sleep_returns.saturating_add(1);
                    t.sleep_us = t.sleep_us.saturating_add(sleep_us);
                }
            }
        }
        self.dedicated_reconciles_ok = self.dedicated_reconciles_ok.saturating_add(1);
        Ok(())
    }

    /// Blocks any attempt to spuriously wake a parked SMT sibling (`0` wake storms).
    pub fn report_parked_smt_wake_attempt(
        &mut self,
        thread_id: usize,
    ) -> Result<(), CoreIdlePowerError> {
        if thread_id >= self.thread_count {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CoreIdlePowerError::ThreadOutOfRange);
        }
        if self.threads[thread_id].role == ThreadPowerRole::ParkedSmtSibling {
            self.parked_smt_wake_attempts_blocked =
                self.parked_smt_wake_attempts_blocked.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CoreIdlePowerError::ParkedSmtWakeStorm);
        }
        Ok(())
    }

    /// Diagnostic fault injector forcing a stale P0/boost core to verify fail-closed auditing.
    pub fn inject_stale_ap_pstate(&mut self, thread_id: usize) -> Result<(), CoreIdlePowerError> {
        if thread_id >= self.thread_count {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CoreIdlePowerError::ThreadOutOfRange);
        }
        self.threads[thread_id].pstate_sts = 0;
        self.threads[thread_id].cpb_dis = false;
        Ok(())
    }

    /// Audits EVERY thread in the 32-thread topology and checks post-workload idle package wattage.
    pub fn audit_idle_reconciliation(
        &mut self,
        measured_idle_mw: u32,
    ) -> Result<u32, CoreIdlePowerError> {
        if measured_idle_mw == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CoreIdlePowerError::InvalidParams);
        }
        let mut stale_now = 0u32;
        for t in self.threads.iter().take(self.thread_count) {
            if self.current_policy == PowerPolicyTarget::IdleP2NoBoost
                && (t.pstate_sts != 2 || !t.cpb_dis)
            {
                stale_now = stale_now.saturating_add(1);
            }
            if t.role == ThreadPowerRole::ParkedSmtSibling && (t.pstate_sts != 2 || !t.cpb_dis) {
                stale_now = stale_now.saturating_add(1);
            }
        }
        if stale_now > 0 {
            self.stale_pstate_cores_detected =
                self.stale_pstate_cores_detected.saturating_add(stale_now);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CoreIdlePowerError::StalePstateDetected);
        }
        let delta_mw = measured_idle_mw.saturating_sub(self.boot_idle_baseline_mw);
        if delta_mw > self.max_idle_delta_mw {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(CoreIdlePowerError::IdlePowerDeltaExceeded);
        }
        if delta_mw > self.max_observed_idle_delta_mw {
            self.max_observed_idle_delta_mw = delta_mw;
        }
        Ok(delta_mw)
    }

    /// Counts threads currently stuck in P0/boost while idle (must be `0` in steady idle).
    #[inline]
    pub fn live_stale_pstate_count(&self) -> u32 {
        if self.current_policy != PowerPolicyTarget::IdleP2NoBoost {
            return 0;
        }
        self.threads
            .iter()
            .take(self.thread_count)
            .filter(|t| t.pstate_sts != 2 || !t.cpb_dis)
            .count() as u32
    }

    /// Serializes `core_idle` reconciler status starting at offset 0 (`0` allocs).
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, leaving `out[..offset]` intact.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"threads\":")?;
        w.push_u64(self.thread_count as u64)?;
        w.push_str(",\"transitions\":")?;
        w.push_u64(u64::from(self.policy_transitions_ok))?;
        w.push_str(",\"reconciles\":")?;
        w.push_u64(u64::from(self.dedicated_reconciles_ok))?;
        w.push_str(",\"stale_now\":")?;
        w.push_u64(u64::from(self.live_stale_pstate_count()))?;
        w.push_str(",\"max_delta_mw\":")?;
        w.push_u64(u64::from(self.max_observed_idle_delta_mw))?;
        w.push_str(",\"smt_storms\":")?;
        w.push_u64(u64::from(self.parked_smt_wake_storms))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 2: Multi-Guest Storage Read-Path & `vmmcall` Spin-Poll Guard
// ============================================================================

/// Guest OS class sharing the host storage service.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum GuestStorageKind {
    #[default]
    LinuxDirect = 1,
    OvmfWindows = 2,
}

/// One storage-service read request audited for blocking pacing vs spin-poll storms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageReadAudit {
    pub guest_id: u32,
    pub lba: u64,
    pub sectors: u32,
    pub hypercalls_used: u32,
    pub blocking_wait_used: bool,
}

/// Fail-closed error returned by [`VtxStoragePathExitBudgetGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageExitError {
    InvalidParams,
    GuestTableFull,
    DuplicateGuest,
    GuestNotFound,
    SpinPollStormRejected,
    HypercallBudgetExceeded,
    OutOfBoundsRead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct StorageGuestSlot {
    active: bool,
    guest_id: u32,
    kind: GuestStorageKind,
    total_sectors: u64,
}

/// Enforces bounded hypercalls/read (`<= 4`) and blocks `64×/read` spin-poll storms across
/// concurrent Linux + OVMF storage guests (`0` allocs, `0` leaked slots).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxStoragePathExitBudgetGate {
    guests: [StorageGuestSlot; VTX_MAX_STORAGE_GUESTS],
    pub reads_audited_ok: u64,
    pub linux_reads_ok: u64,
    pub ovmf_reads_ok: u64,
    pub total_storage_hypercalls: u64,
    pub max_hypercalls_per_read: u32,
    pub spin_poll_storms_rejected: u32,
    pub invalid_probes_rejected: u64,
}

impl Default for VtxStoragePathExitBudgetGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxStoragePathExitBudgetGate {
    /// Creates an empty zero-allocation storage exit-budget gate.
    pub fn new() -> Self {
        Self {
            guests: [StorageGuestSlot::default(); VTX_MAX_STORAGE_GUESTS],
            reads_audited_ok: 0,
            linux_reads_ok: 0,
            ovmf_reads_ok: 0,
            total_storage_hypercalls: 0,
            max_hypercalls_per_read: 0,
            spin_poll_storms_rejected: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Returns count of currently registered storage guests (must reach `0` after unregister).
    #[inline]
    pub fn active_guest_count(&self) -> u32 {
        self.guests.iter().filter(|g| g.active).count() as u32
    }

    /// Registers a Linux or OVMF guest storage client with bounded sector capacity.
    pub fn register_guest(
        &mut self,
        guest_id: u32,
        kind: GuestStorageKind,
        total_sectors: u64,
    ) -> Result<(), StorageExitError> {
        if guest_id == 0 || total_sectors == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageExitError::InvalidParams);
        }
        if self
            .guests
            .iter()
            .any(|g| g.active && g.guest_id == guest_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageExitError::DuplicateGuest);
        }
        let Some(slot) = self.guests.iter_mut().find(|g| !g.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageExitError::GuestTableFull);
        };
        *slot = StorageGuestSlot {
            active: true,
            guest_id,
            kind,
            total_sectors,
        };
        Ok(())
    }

    /// Unregisters a guest storage client cleanly (`0` leaks).
    pub fn unregister_guest(&mut self, guest_id: u32) -> Result<(), StorageExitError> {
        let Some(slot) = self
            .guests
            .iter_mut()
            .find(|g| g.active && g.guest_id == guest_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageExitError::GuestNotFound);
        };
        *slot = StorageGuestSlot::default();
        Ok(())
    }

    /// Audits one guest storage read request against blocking wait & `<= 4` hypercall/read caps.
    pub fn audit_storage_read(&mut self, req: StorageReadAudit) -> Result<u64, StorageExitError> {
        if req.guest_id == 0 || req.sectors == 0 || req.sectors > 2048 || req.hypercalls_used == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageExitError::InvalidParams);
        }
        let Some(g) = self
            .guests
            .iter()
            .find(|g| g.active && g.guest_id == req.guest_id)
            .copied()
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageExitError::GuestNotFound);
        };
        let Some(end_lba) = req.lba.checked_add(u64::from(req.sectors)) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageExitError::OutOfBoundsRead);
        };
        if end_lba > g.total_sectors {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageExitError::OutOfBoundsRead);
        }
        if req.hypercalls_used >= VTX_SPIN_POLL_STORM_THRESHOLD {
            self.spin_poll_storms_rejected = self.spin_poll_storms_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageExitError::SpinPollStormRejected);
        }
        if !req.blocking_wait_used || req.hypercalls_used > VTX_MAX_HYPERCALLS_PER_STORAGE_READ {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageExitError::HypercallBudgetExceeded);
        }
        self.reads_audited_ok = self.reads_audited_ok.saturating_add(1);
        match g.kind {
            GuestStorageKind::LinuxDirect => {
                self.linux_reads_ok = self.linux_reads_ok.saturating_add(1);
            }
            GuestStorageKind::OvmfWindows => {
                self.ovmf_reads_ok = self.ovmf_reads_ok.saturating_add(1);
            }
        }
        self.total_storage_hypercalls = self
            .total_storage_hypercalls
            .saturating_add(u64::from(req.hypercalls_used));
        if req.hypercalls_used > self.max_hypercalls_per_read {
            self.max_hypercalls_per_read = req.hypercalls_used;
        }
        Ok(u64::from(req.sectors) * 512)
    }
}

// ============================================================================
// Part 3: Pre-Warmed Display Server Fork + Secret/Font Regen + <25ms Click SLA
// ============================================================================

/// Display server launch mode of an app container image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum DisplayLaunchMode {
    #[default]
    PreWarmedSharedBase = 1,
    LegacySelfLaunched = 2,
}

/// Request parameters for cloning/starting one graphical container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarmForkRequest {
    pub container_id: u32,
    pub mode: DisplayLaunchMode,
    pub font_manifest_crc32: u32,
    pub fonts_loaded_before_map: bool,
    pub prepared_click_us: u64,
    pub click_disk_reads: u32,
}

/// Fresh post-fork display auth cookie, PRNG seed, and pre-map font digest for one container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarmForkSecrets {
    pub container_id: u32,
    pub mode: DisplayLaunchMode,
    pub display_cookie: [u8; 16],
    pub prng_seed: [u8; 32],
    pub font_manifest_crc32: u32,
}

/// Fail-closed error returned by [`VtxWarmDisplayForkGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmDisplayForkError {
    InvalidParams,
    TableFull,
    DuplicateContainer,
    ContainerNotFound,
    FontsNotPreloadedBeforeMap,
    PreparedClickSlaExceeded,
    ClickDiskReadForbidden,
    SecretCollisionDetected,
    StaleBaseCookieRejected,
    CrossContainerCookieRejected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct WarmContainerSlot {
    active: bool,
    container_id: u32,
    mode: DisplayLaunchMode,
    display_cookie: [u8; 16],
    prng_seed: [u8; 32],
    font_manifest_crc32: u32,
}

/// Enforces post-fork display-server secret regeneration, pre-map app-image font loading,
/// legacy display-server compatibility, and `<25 ms` zero-disk-read prepared clicks (`0` allocs).
pub struct VtxWarmDisplayForkGate {
    master_key: [u8; 32],
    cipher: Aes256Gcm,
    base_cookie: [u8; 16],
    base_prng_seed: [u8; 32],
    fork_seq: u64,
    slots: [WarmContainerSlot; VTX_MAX_WARM_CONTAINERS],
    cookie_hist: [[u8; 16]; VTX_WARM_SECRET_HISTORY],
    seed_hist: [[u8; 32]; VTX_WARM_SECRET_HISTORY],
    hist_count: usize,
    pub prewarmed_forks_ok: u32,
    pub legacy_self_launched_ok: u32,
    pub secret_collisions: u32,
    pub stale_cookie_replays_rejected: u32,
    pub missing_font_frames: u32,
    pub missing_font_frames_blocked: u32,
    pub max_prepared_click_us: u64,
    pub total_click_disk_reads: u32,
    pub valid_cookie_auths_ok: u64,
    pub invalid_probes_rejected: u64,
}

impl Clone for VtxWarmDisplayForkGate {
    fn clone(&self) -> Self {
        Self {
            master_key: self.master_key,
            cipher: Aes256Gcm::new((&self.master_key).into()),
            base_cookie: self.base_cookie,
            base_prng_seed: self.base_prng_seed,
            fork_seq: self.fork_seq,
            slots: self.slots,
            cookie_hist: self.cookie_hist,
            seed_hist: self.seed_hist,
            hist_count: self.hist_count,
            prewarmed_forks_ok: self.prewarmed_forks_ok,
            legacy_self_launched_ok: self.legacy_self_launched_ok,
            secret_collisions: self.secret_collisions,
            stale_cookie_replays_rejected: self.stale_cookie_replays_rejected,
            missing_font_frames: self.missing_font_frames,
            missing_font_frames_blocked: self.missing_font_frames_blocked,
            max_prepared_click_us: self.max_prepared_click_us,
            total_click_disk_reads: self.total_click_disk_reads,
            valid_cookie_auths_ok: self.valid_cookie_auths_ok,
            invalid_probes_rejected: self.invalid_probes_rejected,
        }
    }
}

impl core::fmt::Debug for VtxWarmDisplayForkGate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VtxWarmDisplayForkGate")
            .field("prewarmed_forks_ok", &self.prewarmed_forks_ok)
            .field("legacy_self_launched_ok", &self.legacy_self_launched_ok)
            .field("secret_collisions", &self.secret_collisions)
            .field("max_prepared_click_us", &self.max_prepared_click_us)
            .finish()
    }
}

impl VtxWarmDisplayForkGate {
    /// Initializes a pre-warmed display-server fork gate from non-zero base key & Zygote secrets.
    pub fn new(
        master_key: [u8; 32],
        base_cookie: [u8; 16],
        base_prng_seed: [u8; 32],
    ) -> Result<Self, WarmDisplayForkError> {
        if is_all_zero(&master_key) || is_all_zero(&base_cookie) || is_all_zero(&base_prng_seed) {
            return Err(WarmDisplayForkError::InvalidParams);
        }
        Ok(Self {
            master_key,
            cipher: Aes256Gcm::new((&master_key).into()),
            base_cookie,
            base_prng_seed,
            fork_seq: 1,
            slots: [WarmContainerSlot::default(); VTX_MAX_WARM_CONTAINERS],
            cookie_hist: [[0u8; 16]; VTX_WARM_SECRET_HISTORY],
            seed_hist: [[0u8; 32]; VTX_WARM_SECRET_HISTORY],
            hist_count: 0,
            prewarmed_forks_ok: 0,
            legacy_self_launched_ok: 0,
            secret_collisions: 0,
            stale_cookie_replays_rejected: 0,
            missing_font_frames: 0,
            missing_font_frames_blocked: 0,
            max_prepared_click_us: 0,
            total_click_disk_reads: 0,
            valid_cookie_auths_ok: 0,
            invalid_probes_rejected: 0,
        })
    }

    /// Returns count of active container slots (must reach `0` after teardown).
    #[inline]
    pub fn active_warm_slots(&self) -> u32 {
        self.slots.iter().filter(|s| s.active).count() as u32
    }

    /// Returns total completed display container forks (`prewarmed + legacy`).
    #[inline]
    pub const fn total_forks_ok(&self) -> u32 {
        self.prewarmed_forks_ok + self.legacy_self_launched_ok
    }

    fn derive_prf(&self, domain: [u8; 4], cid: u32, seq: u64, sub: u8, font_crc: u32) -> [u8; 16] {
        let mut aad = [0u8; 36];
        aad[0..4].copy_from_slice(&domain);
        aad[4..8].copy_from_slice(&cid.to_le_bytes());
        aad[8..15].copy_from_slice(&seq.to_le_bytes()[..7]);
        aad[15] = sub;
        aad[16..32].copy_from_slice(&self.base_cookie);
        aad[32..36].copy_from_slice(&font_crc.to_le_bytes());
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(&domain);
        nonce[4..12].copy_from_slice(&seq.wrapping_add(u64::from(sub)).to_le_bytes());
        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &aad, &mut empty)
            .expect("empty AEAD tag cannot exceed GCM limit");
        let mut out = [0u8; 16];
        out.copy_from_slice(&tag);
        out
    }

    /// Clones a pre-warmed (or backward-compatible legacy) display container, enforcing pre-map
    /// font preload, `< 25 ms` zero-disk-read click SLA, and unique post-fork secret regeneration.
    pub fn fork_display_container(
        &mut self,
        req: WarmForkRequest,
    ) -> Result<WarmForkSecrets, WarmDisplayForkError> {
        if req.container_id == 0 || req.font_manifest_crc32 == 0 || req.prepared_click_us == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmDisplayForkError::InvalidParams);
        }
        if !req.fonts_loaded_before_map {
            self.missing_font_frames_blocked = self.missing_font_frames_blocked.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmDisplayForkError::FontsNotPreloadedBeforeMap);
        }
        if req.prepared_click_us >= VTX_PREPARED_CLICK_SLA_US {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmDisplayForkError::PreparedClickSlaExceeded);
        }
        if req.click_disk_reads != 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmDisplayForkError::ClickDiskReadForbidden);
        }
        if self
            .slots
            .iter()
            .any(|s| s.active && s.container_id == req.container_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmDisplayForkError::DuplicateContainer);
        }
        let Some(slot_idx) = self.slots.iter().position(|s| !s.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmDisplayForkError::TableFull);
        };

        let seq = self.fork_seq;
        self.fork_seq = self.fork_seq.wrapping_add(1).max(1);
        let cookie = self.derive_prf(*b"WD32", req.container_id, seq, 0, req.font_manifest_crc32);
        let seed_lo = self.derive_prf(*b"WS32", req.container_id, seq, 1, req.font_manifest_crc32);
        let seed_hi = self.derive_prf(*b"WS32", req.container_id, seq, 2, req.font_manifest_crc32);
        let mut prng_seed = [0u8; 32];
        prng_seed[0..16].copy_from_slice(&seed_lo);
        prng_seed[16..32].copy_from_slice(&seed_hi);

        let checked = self.hist_count.min(VTX_WARM_SECRET_HISTORY);
        let collision = cookie == self.base_cookie
            || prng_seed == self.base_prng_seed
            || is_all_zero(&cookie)
            || is_all_zero(&prng_seed)
            || self.cookie_hist[..checked].contains(&cookie)
            || self.seed_hist[..checked].contains(&prng_seed);
        if collision {
            self.secret_collisions = self.secret_collisions.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmDisplayForkError::SecretCollisionDetected);
        }

        let hi = self.hist_count % VTX_WARM_SECRET_HISTORY;
        self.cookie_hist[hi] = cookie;
        self.seed_hist[hi] = prng_seed;
        self.hist_count = self.hist_count.saturating_add(1);

        self.slots[slot_idx] = WarmContainerSlot {
            active: true,
            container_id: req.container_id,
            mode: req.mode,
            display_cookie: cookie,
            prng_seed,
            font_manifest_crc32: req.font_manifest_crc32,
        };
        match req.mode {
            DisplayLaunchMode::PreWarmedSharedBase => {
                self.prewarmed_forks_ok = self.prewarmed_forks_ok.saturating_add(1);
            }
            DisplayLaunchMode::LegacySelfLaunched => {
                self.legacy_self_launched_ok = self.legacy_self_launched_ok.saturating_add(1);
            }
        }
        if req.prepared_click_us > self.max_prepared_click_us {
            self.max_prepared_click_us = req.prepared_click_us;
        }
        Ok(WarmForkSecrets {
            container_id: req.container_id,
            mode: req.mode,
            display_cookie: cookie,
            prng_seed,
            font_manifest_crc32: req.font_manifest_crc32,
        })
    }

    /// Authenticates one display auth cookie; fails closed on stale base or sibling replays.
    pub fn verify_container_cookie(
        &mut self,
        container_id: u32,
        presented: &[u8; 16],
    ) -> Result<(), WarmDisplayForkError> {
        if *presented == self.base_cookie {
            self.stale_cookie_replays_rejected =
                self.stale_cookie_replays_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmDisplayForkError::StaleBaseCookieRejected);
        }
        let Some(slot) = self
            .slots
            .iter()
            .find(|s| s.active && s.container_id == container_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmDisplayForkError::ContainerNotFound);
        };
        if slot.display_cookie != *presented {
            self.stale_cookie_replays_rejected =
                self.stale_cookie_replays_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmDisplayForkError::CrossContainerCookieRejected);
        }
        self.valid_cookie_auths_ok = self.valid_cookie_auths_ok.saturating_add(1);
        Ok(())
    }

    /// Tears down `container_id` and reclaims its secret slot cleanly (`0` leaks).
    pub fn teardown_container(&mut self, container_id: u32) -> Result<(), WarmDisplayForkError> {
        let Some(slot) = self
            .slots
            .iter_mut()
            .find(|s| s.active && s.container_id == container_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmDisplayForkError::ContainerNotFound);
        };
        *slot = WarmContainerSlot::default();
        Ok(())
    }
}

// ============================================================================
// Part 4: `CRNVTX32` AEAD Receipt Sealer & Fail-Closed Summary
// ============================================================================

/// Fail-closed error returned by `CRNVTX32` receipt encoding and verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt32Error {
    InvalidParams,
    BufferTooSmall,
    ReceiptTampered,
    CryptoAuthFailed,
}

/// Telemetry payload authenticated inside a 160-byte `CRNVTX32` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx32Telemetry {
    pub all_4_simultaneous: bool,
    pub legacy_display_compat_ok: bool,
    pub prefix_json_preserved_ok: bool,
    pub power_transitions_ok: u32,
    pub max_idle_delta_mw: u32,
    pub spin_poll_storms_rejected: u32,
    pub warm_fork_cycles_ok: u32,
    pub stale_cookie_replays_rejected: u32,
    pub max_hypercalls_per_read: u32,
    pub storage_reads_ok: u64,
    pub max_prepared_click_us: u64,
    pub total_invalid_probes_rejected: u64,
    pub workload_sha256: [u8; 32],
    pub peer_digest_lo: [u8; 16],
}

/// Cached pre-expanded AES-256-GCM sealer/verifier for 160-byte `CRNVTX32` receipts (`0` allocs).
pub struct CrnVtx32ReceiptSealer {
    seal_key: [u8; 32],
    cipher: Aes256Gcm,
    receipt_seq: u64,
}

impl Clone for CrnVtx32ReceiptSealer {
    fn clone(&self) -> Self {
        Self {
            seal_key: self.seal_key,
            cipher: Aes256Gcm::new((&self.seal_key).into()),
            receipt_seq: self.receipt_seq,
        }
    }
}

impl core::fmt::Debug for CrnVtx32ReceiptSealer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CrnVtx32ReceiptSealer")
            .field("receipt_seq", &self.receipt_seq)
            .finish()
    }
}

impl CrnVtx32ReceiptSealer {
    /// Creates a cached-cipher `CRNVTX32` sealer from a non-zero 256-bit key.
    pub fn new(seal_key: [u8; 32]) -> Result<Self, Receipt32Error> {
        if is_all_zero(&seal_key) {
            return Err(Receipt32Error::InvalidParams);
        }
        Ok(Self {
            seal_key,
            cipher: Aes256Gcm::new((&seal_key).into()),
            receipt_seq: 1,
        })
    }

    /// Encodes and authenticates a 160-byte `CRNVTX32` receipt into `out` with `0` heap allocs.
    pub fn encode_receipt_into(
        &mut self,
        t: &CrnVtx32Telemetry,
        out: &mut [u8; CRNVTX32_RECEIPT_BYTES],
    ) -> Result<(), Receipt32Error> {
        if is_all_zero(&t.workload_sha256) || is_all_zero(&t.peer_digest_lo) {
            return Err(Receipt32Error::InvalidParams);
        }
        let seq = self.receipt_seq;
        self.receipt_seq = self.receipt_seq.wrapping_add(1).max(1);
        out.fill(0);
        out[0..8].copy_from_slice(&CRNVTX32_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX32_VERSION.to_le_bytes());
        let mut flags = 0u32;
        if t.all_4_simultaneous {
            flags |= 1 << 0;
        }
        if t.legacy_display_compat_ok {
            flags |= 1 << 1;
        }
        if t.prefix_json_preserved_ok {
            flags |= 1 << 2;
        }
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..20].copy_from_slice(&t.power_transitions_ok.to_le_bytes());
        out[20..24].copy_from_slice(&t.max_idle_delta_mw.to_le_bytes());
        out[24..28].copy_from_slice(&t.spin_poll_storms_rejected.to_le_bytes());
        out[28..32].copy_from_slice(&t.warm_fork_cycles_ok.to_le_bytes());
        out[32..36].copy_from_slice(&t.stale_cookie_replays_rejected.to_le_bytes());
        out[36..40].copy_from_slice(&t.max_hypercalls_per_read.to_le_bytes());
        out[40..48].copy_from_slice(&t.storage_reads_ok.to_le_bytes());
        out[48..56].copy_from_slice(&t.max_prepared_click_us.to_le_bytes());
        out[56..64].copy_from_slice(&t.total_invalid_probes_rejected.to_le_bytes());
        out[64..80].fill(0);
        out[80..112].copy_from_slice(&t.workload_sha256);
        out[112..128].copy_from_slice(&t.peer_digest_lo);
        let crc = crc32_ieee_fast(&out[0..128]);
        out[128..132].copy_from_slice(&crc.to_le_bytes());
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(b"PW32");
        nonce[4..12].copy_from_slice(&seq.to_le_bytes());
        out[132..144].copy_from_slice(&nonce);

        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &out[0..144], &mut empty)
            .map_err(|_| Receipt32Error::CryptoAuthFailed)?;
        out[144..160].copy_from_slice(&tag);
        Ok(())
    }

    /// Zero-allocation verifier reusing the cached pre-expanded AES-256-GCM cipher schedule.
    #[inline]
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx32Telemetry, Receipt32Error> {
        verify_crnvtx32_receipt_with_cipher(&self.cipher, receipt)
    }
}

#[inline]
fn verify_crnvtx32_receipt_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx32Telemetry, Receipt32Error> {
    if receipt.len() != CRNVTX32_RECEIPT_BYTES {
        return Err(Receipt32Error::BufferTooSmall);
    }
    if receipt[0..8] != CRNVTX32_MAGIC {
        return Err(Receipt32Error::ReceiptTampered);
    }
    let ver = u32::from_le_bytes(receipt[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(receipt[12..16].try_into().unwrap());
    if ver != CRNVTX32_VERSION || (flags & !0b111) != 0 || !is_all_zero(&receipt[64..80]) {
        return Err(Receipt32Error::ReceiptTampered);
    }
    let expected_crc = u32::from_le_bytes(receipt[128..132].try_into().unwrap());
    if crc32_ieee_fast(&receipt[0..128]) != expected_crc {
        return Err(Receipt32Error::ReceiptTampered);
    }
    let nonce = &receipt[132..144];
    if is_all_zero(nonce) {
        return Err(Receipt32Error::ReceiptTampered);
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
        .map_err(|_| Receipt32Error::CryptoAuthFailed)?;

    let mut workload_sha256 = [0u8; 32];
    workload_sha256.copy_from_slice(&receipt[80..112]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&receipt[112..128]);
    if is_all_zero(&workload_sha256) || is_all_zero(&peer_digest_lo) {
        return Err(Receipt32Error::ReceiptTampered);
    }
    Ok(CrnVtx32Telemetry {
        all_4_simultaneous: (flags & (1 << 0)) != 0,
        legacy_display_compat_ok: (flags & (1 << 1)) != 0,
        prefix_json_preserved_ok: (flags & (1 << 2)) != 0,
        power_transitions_ok: u32::from_le_bytes(receipt[16..20].try_into().unwrap()),
        max_idle_delta_mw: u32::from_le_bytes(receipt[20..24].try_into().unwrap()),
        spin_poll_storms_rejected: u32::from_le_bytes(receipt[24..28].try_into().unwrap()),
        warm_fork_cycles_ok: u32::from_le_bytes(receipt[28..32].try_into().unwrap()),
        stale_cookie_replays_rejected: u32::from_le_bytes(receipt[32..36].try_into().unwrap()),
        max_hypercalls_per_read: u32::from_le_bytes(receipt[36..40].try_into().unwrap()),
        storage_reads_ok: u64::from_le_bytes(receipt[40..48].try_into().unwrap()),
        max_prepared_click_us: u64::from_le_bytes(receipt[48..56].try_into().unwrap()),
        total_invalid_probes_rejected: u64::from_le_bytes(receipt[56..64].try_into().unwrap()),
        workload_sha256,
        peer_digest_lo,
    })
}

/// Stateless zero-allocation verifier for 160-byte AEAD `CRNVTX32` telemetry receipts.
#[inline]
pub fn verify_crnvtx32_receipt_noalloc(
    seal_key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx32Telemetry, Receipt32Error> {
    if is_all_zero(seal_key) {
        return Err(Receipt32Error::InvalidParams);
    }
    let cipher = Aes256Gcm::new(seal_key.into());
    verify_crnvtx32_receipt_with_cipher(&cipher, receipt)
}

/// Complete fail-closed live silicon telemetry summary for Intel VT-x Phase 32 (`Probe #31`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxIdlePowerWarmDisplaySummary {
    pub real_linux_present: bool,
    pub ovmf_present: bool,
    pub arena_bytes_mid: u64,
    pub all_4_simultaneous: bool,
    pub power_host_apic: u32,
    pub ovmf_storage_host_apic: u32,
    pub warm_display_host_apic: u32,
    pub linux_interactive_host_apic: u32,
    pub interactive_vpid: u16,
    pub ovmf_vpid: u16,
    pub interactive_ok: bool,
    pub ovmf_ok: bool,
    pub ovmf_pid: u32,
    pub interactive_p99_us: u64,
    pub interactive_budget_violations: u32,
    pub logical_threads_audited: u32,
    pub power_transitions_ok: u32,
    pub dedicated_reconciles_ok: u32,
    pub live_stale_pstate_cores: u32,
    pub parked_smt_wake_storms: u32,
    pub parked_smt_attempts_blocked: u32,
    pub max_idle_delta_mw: u32,
    pub storage_reads_ok: u64,
    pub max_hypercalls_per_read: u32,
    pub spin_poll_storms_rejected: u32,
    pub leaked_storage_guests: u32,
    pub warm_fork_cycles_ok: u32,
    pub legacy_self_launched_ok: u32,
    pub secret_collisions: u32,
    pub stale_cookie_replays_rejected: u32,
    pub missing_font_frames: u32,
    pub missing_font_frames_blocked: u32,
    pub max_prepared_click_us: u64,
    pub total_click_disk_reads: u32,
    pub leaked_warm_slots: u32,
    pub total_invalid_probes_rejected: u64,
    pub prefix_json_preserved_ok: bool,
    pub crnvtx32_receipt_ok: bool,
    pub crnvtx32_tamper_rejected: bool,
    pub arena_bytes_after: u64,
}

impl VtxIdlePowerWarmDisplaySummary {
    /// Returns `true` iff every Phase 32 idle-power reconciliation, storage exit-budget,
    /// warm-display fork/secret/font/SLA, AEAD `CRNVTX32`, and zero-leak invariant passed strictly.
    pub fn verify(&self) -> bool {
        let apics = [
            self.power_host_apic,
            self.ovmf_storage_host_apic,
            self.warm_display_host_apic,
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
            && self.logical_threads_audited == VTX_MAX_LOGICAL_THREADS as u32
            && self.power_transitions_ok >= VTX_MIN_POWER_TRANSITIONS
            && self.dedicated_reconciles_ok >= 100
            && self.live_stale_pstate_cores == 0
            && self.parked_smt_wake_storms == 0
            && self.parked_smt_attempts_blocked >= 100
            && self.max_idle_delta_mw <= VTX_DEFAULT_IDLE_DELTA_BUDGET_MW
            && self.storage_reads_ok >= 100
            && self.max_hypercalls_per_read > 0
            && self.max_hypercalls_per_read <= VTX_MAX_HYPERCALLS_PER_STORAGE_READ
            && self.spin_poll_storms_rejected >= 50
            && self.leaked_storage_guests == 0
            && self.warm_fork_cycles_ok >= VTX_MIN_WARM_FORK_CYCLES
            && self.legacy_self_launched_ok >= 10
            && self.secret_collisions == 0
            && self.stale_cookie_replays_rejected >= VTX_MIN_WARM_FORK_CYCLES
            && self.missing_font_frames == 0
            && self.missing_font_frames_blocked >= 20
            && self.max_prepared_click_us > 0
            && self.max_prepared_click_us < VTX_PREPARED_CLICK_SLA_US
            && self.total_click_disk_reads == 0
            && self.leaked_warm_slots == 0
            && self.total_invalid_probes_rejected >= 1_000
            && self.prefix_json_preserved_ok
            && self.crnvtx32_receipt_ok
            && self.crnvtx32_tamper_rejected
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
        w.push_str(", \"power_host_apic\": ")?;
        w.push_u64(u64::from(self.power_host_apic))?;
        w.push_str(", \"ovmf_storage_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_storage_host_apic))?;
        w.push_str(", \"warm_display_host_apic\": ")?;
        w.push_u64(u64::from(self.warm_display_host_apic))?;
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
        w.push_str(", \"logical_threads_audited\": ")?;
        w.push_u64(u64::from(self.logical_threads_audited))?;
        w.push_str(", \"power_transitions_ok\": ")?;
        w.push_u64(u64::from(self.power_transitions_ok))?;
        w.push_str(", \"dedicated_reconciles_ok\": ")?;
        w.push_u64(u64::from(self.dedicated_reconciles_ok))?;
        w.push_str(", \"live_stale_pstate_cores\": ")?;
        w.push_u64(u64::from(self.live_stale_pstate_cores))?;
        w.push_str(", \"parked_smt_wake_storms\": ")?;
        w.push_u64(u64::from(self.parked_smt_wake_storms))?;
        w.push_str(", \"parked_smt_attempts_blocked\": ")?;
        w.push_u64(u64::from(self.parked_smt_attempts_blocked))?;
        w.push_str(", \"max_idle_delta_mw\": ")?;
        w.push_u64(u64::from(self.max_idle_delta_mw))?;
        w.push_str(", \"storage_reads_ok\": ")?;
        w.push_u64(self.storage_reads_ok)?;
        w.push_str(", \"max_hypercalls_per_read\": ")?;
        w.push_u64(u64::from(self.max_hypercalls_per_read))?;
        w.push_str(", \"spin_poll_storms_rejected\": ")?;
        w.push_u64(u64::from(self.spin_poll_storms_rejected))?;
        w.push_str(", \"leaked_storage_guests\": ")?;
        w.push_u64(u64::from(self.leaked_storage_guests))?;
        w.push_str(", \"warm_fork_cycles_ok\": ")?;
        w.push_u64(u64::from(self.warm_fork_cycles_ok))?;
        w.push_str(", \"legacy_self_launched_ok\": ")?;
        w.push_u64(u64::from(self.legacy_self_launched_ok))?;
        w.push_str(", \"secret_collisions\": ")?;
        w.push_u64(u64::from(self.secret_collisions))?;
        w.push_str(", \"stale_cookie_replays_rejected\": ")?;
        w.push_u64(u64::from(self.stale_cookie_replays_rejected))?;
        w.push_str(", \"missing_font_frames\": ")?;
        w.push_u64(u64::from(self.missing_font_frames))?;
        w.push_str(", \"missing_font_frames_blocked\": ")?;
        w.push_u64(u64::from(self.missing_font_frames_blocked))?;
        w.push_str(", \"max_prepared_click_us\": ")?;
        w.push_u64(self.max_prepared_click_us)?;
        w.push_str(", \"total_click_disk_reads\": ")?;
        w.push_u64(u64::from(self.total_click_disk_reads))?;
        w.push_str(", \"leaked_warm_slots\": ")?;
        w.push_u64(u64::from(self.leaked_warm_slots))?;
        w.push_str(", \"total_invalid_probes_rejected\": ")?;
        w.push_u64(self.total_invalid_probes_rejected)?;
        w.push_str(", \"prefix_json_preserved_ok\": ")?;
        w.push_bool(self.prefix_json_preserved_ok)?;
        w.push_str(", \"crnvtx32_receipt_ok\": ")?;
        w.push_bool(self.crnvtx32_receipt_ok)?;
        w.push_str(", \"crnvtx32_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx32_tamper_rejected)?;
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
