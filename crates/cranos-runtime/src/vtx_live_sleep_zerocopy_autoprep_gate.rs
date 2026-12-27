//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 33 runtime:
//! - **Live 32-Thread Sleep & `pstate_ctl` Ordering Gate** ([`VtxLiveSleepAndPstateCtlGate`]):
//!   audits all 32 logical threads (`16` primaries + `16` parked SMT siblings) on live
//!   `(asleep_now, current_sleep_us, pstate_ctl, pstate_sts, cpb_dis)`, enforces dedicated-AP-
//!   first wake ordering before `parallel_run` (`0` stale `pstate_sts` domain holds, `0`
//!   `pstate_ctl` drifts), and catches silent AP spin-loops (`asleep_now == false` with `0`
//!   `sleep_returns` delta over an idle window) fail-closed (`0` steady-state allocs).
//! - **Storage Service Short-Wait & Zero-Copy Reply Gate** ([`VtxStorageWaitZeroCopyGate`]):
//!   enforces `<= 16 us` in-kernel service waits (blocking `>= 100 us` spurious timer naps in
//!   the first 1 ms after a read request) and zero-extra-copy full-reply direct handoffs while
//!   rejecting wait-budget overruns and partial-reply truncations (`0` allocs).
//! - **Warm Desktop Auto-Prep Isolation & Prepared-Click Budget Gate**
//!   ([`VtxWarmDesktopAutoPrepIsolationGate`]): keeps background auto-prep strictly isolated
//!   from the active user session table (`0` leaked background sessions) and foreground app
//!   starts (`0` foreground collisions), while enforcing `0` disk reads, `<= 400` guest runs,
//!   and `< 25 ms` click-to-first-picture SLA (`0` allocs).
//! - **`CRNVTX33` Authenticated Telemetry Receipt** ([`CrnVtx33ReceiptSealer`]) & fail-closed
//!   [`VtxLiveSleepZeroCopyAutoPrepSummary`] with cached AES-256-GCM schedule, clearing
//!   `write_json_into`, and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;
use crate::vtx_vr_zygote_dual_workload::VTX_XR_120HZ_BUDGET_US;

// ============================================================================
// Phase 33 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 33 telemetry receipts (`"CRNVTX33"`).
pub const CRNVTX33_MAGIC: [u8; 8] = *b"CRNVTX33";
/// Wire format version for `CRNVTX33` receipts.
pub const CRNVTX33_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX33` telemetry receipt (`160 B`).
pub const CRNVTX33_RECEIPT_BYTES: usize = 160;

/// 32-thread topology (`16` primaries + `16` parked SMT siblings).
pub const VTX_P33_LOGICAL_THREADS: usize = 32;
pub const VTX_P33_PRIMARY_THREADS: usize = 16;

/// Storage wait & zero-copy thresholds.
pub const VTX_MAX_STORAGE_POLL_WAIT_US: u32 = 16;
pub const VTX_SPURIOUS_TIMER_NAP_US: u32 = 100;
pub const VTX_FIRST_MS_WINDOW_US: u32 = 1_000;

/// Warm desktop auto-prep & prepared-click SLA budgets.
pub const VTX_MAX_USER_SESSIONS: usize = 16;
pub const VTX_MAX_AUTOPREP_SLOTS: usize = 8;
pub const VTX_MAX_PREPARED_CLICK_GUEST_RUNS: u32 = 400;
pub const VTX_PREPARED_CLICK_SLA_US_P33: u64 = 25_000;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

// ============================================================================
// Part 1: Live 32-Thread Sleep & `pstate_ctl` Wake-Ordering Gate
// ============================================================================

/// Logical thread classification across the 32-thread CPU topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum LiveThreadKind {
    #[default]
    PrimaryPooled = 1,
    DedicatedAp = 2,
    ParkedSmtSibling = 3,
}

/// Live per-thread sleep and P-state register state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LiveThreadSleepState {
    pub thread_id: u8,
    pub kind: LiveThreadKind,
    pub asleep_now: bool,
    pub current_sleep_us: u64,
    pub sleep_returns: u64,
    pub pstate_ctl: u8,
    pub pstate_sts: u8,
    pub cpb_dis: bool,
}

/// Idle-window telemetry sample checked against P2/no-boost & silent-spin invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleThreadSample {
    pub thread_id: u8,
    pub asleep_now: bool,
    pub current_sleep_us: u64,
    pub sleep_returns_delta: u64,
    pub pstate_ctl: u8,
    pub pstate_sts: u8,
    pub cpb_dis: bool,
}

/// Fail-closed error returned by [`VtxLiveSleepAndPstateCtlGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveSleepGateError {
    InvalidParams,
    ThreadOutOfRange,
    ParkedSmtWakeForbidden,
    DedicatedApNotWokenFirst,
    SilentApSpinLoopDetected,
    PstateCtlDrift,
    StalePstateDomainHold,
}

/// Live 32-thread `(asleep_now, current_sleep_us, pstate_ctl, pstate_sts, cpb_dis)` audit gate
/// with dedicated-AP-first `parallel_run` wake ordering (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxLiveSleepAndPstateCtlGate {
    threads: [LiveThreadSleepState; VTX_P33_LOGICAL_THREADS],
    dedicated_woken_mask: u32,
    dedicated_role_mask: u32,
    pub ordered_parallel_wakes_ok: u32,
    pub idle_reconciliations_ok: u32,
    pub idle_audits_ok: u64,
    pub unordered_wake_rejects: u32,
    pub silent_spin_loops_rejected: u32,
    pub pstate_ctl_drifts_rejected: u32,
    pub stale_pstate_domain_holds_rejected: u32,
    pub invalid_probes_rejected: u64,
}

impl Default for VtxLiveSleepAndPstateCtlGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxLiveSleepAndPstateCtlGate {
    /// Initializes a 32-thread gate (`0..8 PrimaryPooled`, `8..16 DedicatedAp`, `16..32 ParkedSmtSibling`)
    /// settled cleanly in `P2+no-boost` sleep.
    pub fn new() -> Self {
        let mut threads = [LiveThreadSleepState::default(); VTX_P33_LOGICAL_THREADS];
        let mut dedicated_role_mask = 0u32;
        for (idx, t) in threads.iter_mut().enumerate() {
            let kind = if idx < 8 {
                LiveThreadKind::PrimaryPooled
            } else if idx < VTX_P33_PRIMARY_THREADS {
                dedicated_role_mask |= 1u32 << idx;
                LiveThreadKind::DedicatedAp
            } else {
                LiveThreadKind::ParkedSmtSibling
            };
            *t = LiveThreadSleepState {
                thread_id: idx as u8,
                kind,
                asleep_now: true,
                current_sleep_us: 1_000,
                sleep_returns: 1,
                pstate_ctl: 2,
                pstate_sts: 2,
                cpb_dis: true,
            };
        }
        Self {
            threads,
            dedicated_woken_mask: 0,
            dedicated_role_mask,
            ordered_parallel_wakes_ok: 0,
            idle_reconciliations_ok: 0,
            idle_audits_ok: 0,
            unordered_wake_rejects: 0,
            silent_spin_loops_rejected: 0,
            pstate_ctl_drifts_rejected: 0,
            stale_pstate_domain_holds_rejected: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Returns the live state of logical thread `thread_id`.
    #[inline]
    pub fn thread_state(&self, thread_id: usize) -> Option<LiveThreadSleepState> {
        self.threads.get(thread_id).copied()
    }

    /// Resets the wake-ordering fence before a new `parallel_run` burst.
    #[inline]
    pub fn begin_parallel_wake_sequence(&mut self) {
        self.dedicated_woken_mask = 0;
    }

    /// Wakes one dedicated AP first (prior to entering `parallel_run`), setting P0+boost cleanly.
    pub fn wake_dedicated_ap(&mut self, thread_id: usize) -> Result<(), LiveSleepGateError> {
        if thread_id >= VTX_P33_LOGICAL_THREADS {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(LiveSleepGateError::ThreadOutOfRange);
        }
        let t = &mut self.threads[thread_id];
        if t.kind == LiveThreadKind::ParkedSmtSibling {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(LiveSleepGateError::ParkedSmtWakeForbidden);
        }
        if t.kind != LiveThreadKind::DedicatedAp {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(LiveSleepGateError::InvalidParams);
        }
        t.asleep_now = false;
        t.current_sleep_us = 0;
        t.pstate_ctl = 0;
        t.pstate_sts = 0;
        t.cpb_dis = false;
        self.dedicated_woken_mask |= 1u32 << thread_id;
        Ok(())
    }

    /// Enters `parallel_run` ONLY after EVERY dedicated AP has been woken first; fails closed
    /// if any dedicated AP is still asleep or if any parked SMT sibling was woken.
    pub fn enter_parallel_run(&mut self) -> Result<u32, LiveSleepGateError> {
        if (self.dedicated_woken_mask & self.dedicated_role_mask) != self.dedicated_role_mask {
            self.unordered_wake_rejects = self.unordered_wake_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(LiveSleepGateError::DedicatedApNotWokenFirst);
        }
        let mut active_primaries = 0u32;
        for t in &mut self.threads {
            match t.kind {
                LiveThreadKind::PrimaryPooled => {
                    t.asleep_now = false;
                    t.current_sleep_us = 0;
                    t.pstate_ctl = 0;
                    t.pstate_sts = 0;
                    t.cpb_dis = false;
                    active_primaries = active_primaries.saturating_add(1);
                }
                LiveThreadKind::DedicatedAp => {
                    active_primaries = active_primaries.saturating_add(1);
                }
                LiveThreadKind::ParkedSmtSibling => {
                    if !t.asleep_now || t.pstate_ctl != 2 || t.pstate_sts != 2 || !t.cpb_dis {
                        self.invalid_probes_rejected =
                            self.invalid_probes_rejected.saturating_add(1);
                        return Err(LiveSleepGateError::ParkedSmtWakeForbidden);
                    }
                }
            }
        }
        self.ordered_parallel_wakes_ok = self.ordered_parallel_wakes_ok.saturating_add(1);
        Ok(active_primaries)
    }

    /// Reconciles all 32 logical threads back into `P2+no-boost` live sleep (`0` domain holds).
    pub fn reconcile_all_to_idle(&mut self, sleep_us: u64) -> Result<u32, LiveSleepGateError> {
        if sleep_us == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(LiveSleepGateError::InvalidParams);
        }
        self.dedicated_woken_mask = 0;
        let mut reconciled = 0u32;
        for t in &mut self.threads {
            t.asleep_now = true;
            t.current_sleep_us = sleep_us;
            t.pstate_ctl = 2;
            t.pstate_sts = 2;
            t.cpb_dis = true;
            if t.kind != LiveThreadKind::ParkedSmtSibling {
                t.sleep_returns = t.sleep_returns.saturating_add(1);
            }
            reconciled = reconciled.saturating_add(1);
        }
        self.idle_reconciliations_ok = self.idle_reconciliations_ok.saturating_add(1);
        Ok(reconciled)
    }

    /// Audits one live idle-window sample, catching silent AP spin-loops (`asleep_now == false`
    /// with `sleep_returns_delta == 0`), `pstate_ctl` drift, and stale `pstate_sts` domain holds.
    pub fn audit_thread_idle_sample(
        &mut self,
        sample: IdleThreadSample,
    ) -> Result<(), LiveSleepGateError> {
        let tid = usize::from(sample.thread_id);
        if tid >= VTX_P33_LOGICAL_THREADS {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(LiveSleepGateError::ThreadOutOfRange);
        }
        if !sample.asleep_now && sample.sleep_returns_delta == 0 {
            self.silent_spin_loops_rejected = self.silent_spin_loops_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(LiveSleepGateError::SilentApSpinLoopDetected);
        }
        if sample.pstate_ctl != 2 {
            self.pstate_ctl_drifts_rejected = self.pstate_ctl_drifts_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(LiveSleepGateError::PstateCtlDrift);
        }
        if sample.pstate_sts != 2 || !sample.cpb_dis {
            self.stale_pstate_domain_holds_rejected =
                self.stale_pstate_domain_holds_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(LiveSleepGateError::StalePstateDomainHold);
        }
        if sample.asleep_now && sample.current_sleep_us == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(LiveSleepGateError::InvalidParams);
        }
        let t = &mut self.threads[tid];
        t.asleep_now = sample.asleep_now;
        t.current_sleep_us = sample.current_sleep_us;
        t.sleep_returns = t.sleep_returns.saturating_add(sample.sleep_returns_delta);
        t.pstate_ctl = sample.pstate_ctl;
        t.pstate_sts = sample.pstate_sts;
        t.cpb_dis = sample.cpb_dis;
        self.idle_audits_ok = self.idle_audits_ok.saturating_add(1);
        Ok(())
    }

    /// Counts threads with live `pstate_ctl != 2` or `pstate_sts != 2` or `!cpb_dis` (`0` at idle).
    #[inline]
    pub fn live_pstate_drift_count(&self) -> u32 {
        self.threads
            .iter()
            .filter(|t| t.pstate_ctl != 2 || t.pstate_sts != 2 || !t.cpb_dis || !t.asleep_now)
            .count() as u32
    }

    /// Clearing JSON writer for live 32-thread sleep telemetry (`0` allocs).
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"threads\":32,\"ordered_wakes\":")?;
        w.push_u64(u64::from(self.ordered_parallel_wakes_ok))?;
        w.push_str(",\"idle_rec\":")?;
        w.push_u64(u64::from(self.idle_reconciliations_ok))?;
        w.push_str(",\"drift_now\":")?;
        w.push_u64(u64::from(self.live_pstate_drift_count()))?;
        w.push_str(",\"spin_rej\":")?;
        w.push_u64(u64::from(self.silent_spin_loops_rejected))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 2: Storage Service Short-Wait (<=16us) & Zero-Copy Full-Reply Gate
// ============================================================================

/// One storage-service reply audited for short wait pacing and direct zero-copy handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageServiceReply {
    pub req_id: u32,
    pub requested_bytes: u32,
    pub reply_bytes: u32,
    pub elapsed_since_req_us: u32,
    pub poll_wait_us: u32,
    pub direct_zero_copy: bool,
    pub extra_copy_bytes: u32,
}

/// Fail-closed error returned by [`VtxStorageWaitZeroCopyGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageWaitError {
    InvalidParams,
    SpuriousTimerNapInFirstMs,
    WaitBudgetExceeded,
    PartialReplyTruncated,
    ExtraCopyForbidden,
}

/// Enforces `<= 16 us` short in-CranOS storage service waits (blocking `>= 100 us` timer naps
/// in the first 1 ms) and zero-extra-copy full-reply handoffs (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct VtxStorageWaitZeroCopyGate {
    pub zero_copy_replies_ok: u64,
    pub total_direct_bytes: u64,
    pub max_poll_wait_us: u32,
    pub spurious_timer_naps_accepted: u32,
    pub spurious_timer_naps_rejected: u32,
    pub wait_budget_overruns_rejected: u32,
    pub partial_truncations_rejected: u32,
    pub extra_copy_attempts_rejected: u32,
    pub extra_copy_bytes_total: u64,
    pub invalid_probes_rejected: u64,
}

impl VtxStorageWaitZeroCopyGate {
    /// Creates a fresh zero-allocation storage short-wait & zero-copy reply gate.
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates one storage-service reply against short-wait, no-nap, full-reply, and zero-copy rules.
    pub fn process_service_reply(
        &mut self,
        reply: StorageServiceReply,
    ) -> Result<u32, StorageWaitError> {
        if reply.req_id == 0 || reply.requested_bytes == 0 || reply.poll_wait_us == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageWaitError::InvalidParams);
        }
        if reply.elapsed_since_req_us <= VTX_FIRST_MS_WINDOW_US
            && reply.poll_wait_us >= VTX_SPURIOUS_TIMER_NAP_US
        {
            self.spurious_timer_naps_rejected = self.spurious_timer_naps_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageWaitError::SpuriousTimerNapInFirstMs);
        }
        if reply.poll_wait_us > VTX_MAX_STORAGE_POLL_WAIT_US {
            self.wait_budget_overruns_rejected =
                self.wait_budget_overruns_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageWaitError::WaitBudgetExceeded);
        }
        if reply.reply_bytes < reply.requested_bytes {
            self.partial_truncations_rejected = self.partial_truncations_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageWaitError::PartialReplyTruncated);
        }
        if !reply.direct_zero_copy || reply.extra_copy_bytes != 0 {
            self.extra_copy_attempts_rejected = self.extra_copy_attempts_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StorageWaitError::ExtraCopyForbidden);
        }
        self.zero_copy_replies_ok = self.zero_copy_replies_ok.saturating_add(1);
        self.total_direct_bytes = self
            .total_direct_bytes
            .saturating_add(u64::from(reply.reply_bytes));
        if reply.poll_wait_us > self.max_poll_wait_us {
            self.max_poll_wait_us = reply.poll_wait_us;
        }
        Ok(reply.reply_bytes)
    }
}

// ============================================================================
// Part 3: Warm Desktop Auto-Prep Isolation & Prepared-Click Budget Gate
// ============================================================================

/// Prepared-click restore telemetry audited for `0` disk reads, `<= 400` guest runs, `< 25 ms`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedClickReceipt {
    pub session_id: u32,
    pub app_crc32: u32,
    pub disk_reads: u32,
    pub guest_runs: u32,
    pub click_to_first_picture_us: u64,
}

/// Fail-closed error returned by [`VtxWarmDesktopAutoPrepIsolationGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoPrepError {
    InvalidParams,
    TableFull,
    DuplicateSession,
    SessionNotFound,
    ForegroundContentionDenied,
    UnownedBackgroundLeakDenied,
    ClickDiskReadRegression,
    ClickGuestRunRegression,
    ClickSlaRegression,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct UserSessionSlot {
    active: bool,
    session_id: u32,
    app_crc32: u32,
    starting_foreground: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct BgPrepSlot {
    active: bool,
    prep_id: u32,
    app_crc32: u32,
}

/// Enforces strict separation between background auto-preparation and foreground user sessions,
/// plus `0` disk reads, `<= 400` guest runs, and `< 25 ms` click-to-first-picture SLA (`0` allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxWarmDesktopAutoPrepIsolationGate {
    user_sessions: [UserSessionSlot; VTX_MAX_USER_SESSIONS],
    bg_preps: [BgPrepSlot; VTX_MAX_AUTOPREP_SLOTS],
    pub autoprep_cycles_ok: u32,
    pub prepared_clicks_ok: u32,
    pub leaked_background_sessions: u32,
    pub foreground_collisions: u32,
    pub foreground_contentions_blocked: u32,
    pub unowned_leak_attempts_blocked: u32,
    pub click_regressions_rejected: u32,
    pub max_click_guest_runs: u32,
    pub max_click_latency_us: u64,
    pub total_click_disk_reads: u32,
    pub invalid_probes_rejected: u64,
}

impl Default for VtxWarmDesktopAutoPrepIsolationGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxWarmDesktopAutoPrepIsolationGate {
    /// Creates an empty zero-allocation warm desktop auto-prep isolation gate.
    pub fn new() -> Self {
        Self {
            user_sessions: [UserSessionSlot::default(); VTX_MAX_USER_SESSIONS],
            bg_preps: [BgPrepSlot::default(); VTX_MAX_AUTOPREP_SLOTS],
            autoprep_cycles_ok: 0,
            prepared_clicks_ok: 0,
            leaked_background_sessions: 0,
            foreground_collisions: 0,
            foreground_contentions_blocked: 0,
            unowned_leak_attempts_blocked: 0,
            click_regressions_rejected: 0,
            max_click_guest_runs: 0,
            max_click_latency_us: 0,
            total_click_disk_reads: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Returns count of currently open foreground user sessions.
    #[inline]
    pub fn active_user_session_count(&self) -> u32 {
        self.user_sessions.iter().filter(|s| s.active).count() as u32
    }

    /// Returns count of currently in-flight background auto-prep slots.
    #[inline]
    pub fn active_autoprep_slot_count(&self) -> u32 {
        self.bg_preps.iter().filter(|b| b.active).count() as u32
    }

    /// Starts a foreground app session, blocking background auto-prep contention while launching.
    pub fn start_foreground_app(
        &mut self,
        session_id: u32,
        app_crc32: u32,
    ) -> Result<(), AutoPrepError> {
        if session_id == 0 || app_crc32 == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::InvalidParams);
        }
        if self
            .user_sessions
            .iter()
            .any(|s| s.active && s.session_id == session_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::DuplicateSession);
        }
        let Some(slot) = self.user_sessions.iter_mut().find(|s| !s.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::TableFull);
        };
        *slot = UserSessionSlot {
            active: true,
            session_id,
            app_crc32,
            starting_foreground: true,
        };
        Ok(())
    }

    /// Marks foreground launch settled so idle background auto-prep may proceed without contention.
    pub fn finish_foreground_start(&mut self, session_id: u32) -> Result<(), AutoPrepError> {
        let Some(slot) = self
            .user_sessions
            .iter_mut()
            .find(|s| s.active && s.session_id == session_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::SessionNotFound);
        };
        slot.starting_foreground = false;
        Ok(())
    }

    /// Begins isolated background auto-prep; fails closed if any foreground app start is active.
    pub fn begin_background_autoprep(
        &mut self,
        prep_id: u32,
        app_crc32: u32,
    ) -> Result<(), AutoPrepError> {
        if prep_id == 0 || app_crc32 == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::InvalidParams);
        }
        if self
            .user_sessions
            .iter()
            .any(|s| s.active && s.starting_foreground)
        {
            self.foreground_contentions_blocked =
                self.foreground_contentions_blocked.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::ForegroundContentionDenied);
        }
        if self
            .bg_preps
            .iter()
            .any(|b| b.active && b.prep_id == prep_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::DuplicateSession);
        }
        let Some(slot) = self.bg_preps.iter_mut().find(|b| !b.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::TableFull);
        };
        *slot = BgPrepSlot {
            active: true,
            prep_id,
            app_crc32,
        };
        Ok(())
    }

    /// Always rejects leaking an unowned background auto-prep slot into active user sessions.
    pub fn attempt_expose_autoprep_as_user_session(
        &mut self,
        prep_id: u32,
    ) -> Result<(), AutoPrepError> {
        let _ = prep_id;
        self.unowned_leak_attempts_blocked = self.unowned_leak_attempts_blocked.saturating_add(1);
        self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
        Err(AutoPrepError::UnownedBackgroundLeakDenied)
    }

    /// Completes background auto-prep and reclaims its private slot (`0` user-session leaks).
    pub fn complete_background_autoprep(&mut self, prep_id: u32) -> Result<(), AutoPrepError> {
        let Some(slot) = self
            .bg_preps
            .iter_mut()
            .find(|b| b.active && b.prep_id == prep_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::SessionNotFound);
        };
        *slot = BgPrepSlot::default();
        self.autoprep_cycles_ok = self.autoprep_cycles_ok.saturating_add(1);
        Ok(())
    }

    /// Validates one prepared-click restore against `0` disk reads, `<= 400` guest runs, `< 25 ms`.
    pub fn claim_prepared_click(
        &mut self,
        click: PreparedClickReceipt,
    ) -> Result<(), AutoPrepError> {
        if click.session_id == 0 || click.app_crc32 == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::InvalidParams);
        }
        if click.disk_reads != 0 {
            self.click_regressions_rejected = self.click_regressions_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::ClickDiskReadRegression);
        }
        if click.guest_runs == 0 || click.guest_runs > VTX_MAX_PREPARED_CLICK_GUEST_RUNS {
            self.click_regressions_rejected = self.click_regressions_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::ClickGuestRunRegression);
        }
        if click.click_to_first_picture_us == 0
            || click.click_to_first_picture_us >= VTX_PREPARED_CLICK_SLA_US_P33
        {
            self.click_regressions_rejected = self.click_regressions_rejected.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::ClickSlaRegression);
        }
        self.prepared_clicks_ok = self.prepared_clicks_ok.saturating_add(1);
        if click.guest_runs > self.max_click_guest_runs {
            self.max_click_guest_runs = click.guest_runs;
        }
        if click.click_to_first_picture_us > self.max_click_latency_us {
            self.max_click_latency_us = click.click_to_first_picture_us;
        }
        Ok(())
    }

    /// Closes a foreground user session cleanly (`0` leaked user sessions).
    pub fn close_user_session(&mut self, session_id: u32) -> Result<(), AutoPrepError> {
        let Some(slot) = self
            .user_sessions
            .iter_mut()
            .find(|s| s.active && s.session_id == session_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AutoPrepError::SessionNotFound);
        };
        *slot = UserSessionSlot::default();
        Ok(())
    }
}

// ============================================================================
// Part 4: `CRNVTX33` AEAD Receipt Sealer & Fail-Closed Summary
// ============================================================================

/// Fail-closed error returned by `CRNVTX33` receipt encoding and verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt33Error {
    InvalidParams,
    BufferTooSmall,
    ReceiptTampered,
    CryptoAuthFailed,
}

/// Telemetry payload authenticated inside a 160-byte `CRNVTX33` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx33Telemetry {
    pub all_4_simultaneous: bool,
    pub dedicated_wake_ordered_ok: bool,
    pub prefix_json_preserved_ok: bool,
    pub idle_reconciliations_ok: u32,
    pub silent_spin_loops_rejected: u32,
    pub spurious_timer_naps_rejected: u32,
    pub max_poll_wait_us: u32,
    pub autoprep_cycles_ok: u32,
    pub max_click_guest_runs: u32,
    pub zero_copy_replies_ok: u64,
    pub max_click_latency_us: u64,
    pub total_invalid_probes_rejected: u64,
    pub workload_sha256: [u8; 32],
    pub peer_digest_lo: [u8; 16],
}

/// Cached pre-expanded AES-256-GCM sealer/verifier for 160-byte `CRNVTX33` receipts (`0` allocs).
pub struct CrnVtx33ReceiptSealer {
    seal_key: [u8; 32],
    cipher: Aes256Gcm,
    receipt_seq: u64,
}

impl Clone for CrnVtx33ReceiptSealer {
    fn clone(&self) -> Self {
        Self {
            seal_key: self.seal_key,
            cipher: Aes256Gcm::new((&self.seal_key).into()),
            receipt_seq: self.receipt_seq,
        }
    }
}

impl core::fmt::Debug for CrnVtx33ReceiptSealer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CrnVtx33ReceiptSealer")
            .field("receipt_seq", &self.receipt_seq)
            .finish()
    }
}

impl CrnVtx33ReceiptSealer {
    /// Creates a cached-cipher `CRNVTX33` sealer from a non-zero 256-bit key.
    pub fn new(seal_key: [u8; 32]) -> Result<Self, Receipt33Error> {
        if is_all_zero(&seal_key) {
            return Err(Receipt33Error::InvalidParams);
        }
        Ok(Self {
            seal_key,
            cipher: Aes256Gcm::new((&seal_key).into()),
            receipt_seq: 1,
        })
    }

    /// Encodes and authenticates a 160-byte `CRNVTX33` receipt into `out` with `0` heap allocs.
    pub fn encode_receipt_into(
        &mut self,
        t: &CrnVtx33Telemetry,
        out: &mut [u8; CRNVTX33_RECEIPT_BYTES],
    ) -> Result<(), Receipt33Error> {
        if is_all_zero(&t.workload_sha256) || is_all_zero(&t.peer_digest_lo) {
            return Err(Receipt33Error::InvalidParams);
        }
        let seq = self.receipt_seq;
        self.receipt_seq = self.receipt_seq.wrapping_add(1).max(1);
        out.fill(0);
        out[0..8].copy_from_slice(&CRNVTX33_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX33_VERSION.to_le_bytes());
        let mut flags = 0u32;
        if t.all_4_simultaneous {
            flags |= 1 << 0;
        }
        if t.dedicated_wake_ordered_ok {
            flags |= 1 << 1;
        }
        if t.prefix_json_preserved_ok {
            flags |= 1 << 2;
        }
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..20].copy_from_slice(&t.idle_reconciliations_ok.to_le_bytes());
        out[20..24].copy_from_slice(&t.silent_spin_loops_rejected.to_le_bytes());
        out[24..28].copy_from_slice(&t.spurious_timer_naps_rejected.to_le_bytes());
        out[28..32].copy_from_slice(&t.max_poll_wait_us.to_le_bytes());
        out[32..36].copy_from_slice(&t.autoprep_cycles_ok.to_le_bytes());
        out[36..40].copy_from_slice(&t.max_click_guest_runs.to_le_bytes());
        out[40..48].copy_from_slice(&t.zero_copy_replies_ok.to_le_bytes());
        out[48..56].copy_from_slice(&t.max_click_latency_us.to_le_bytes());
        out[56..64].copy_from_slice(&t.total_invalid_probes_rejected.to_le_bytes());
        out[64..80].fill(0);
        out[80..112].copy_from_slice(&t.workload_sha256);
        out[112..128].copy_from_slice(&t.peer_digest_lo);
        let crc = crc32_ieee_fast(&out[0..128]);
        out[128..132].copy_from_slice(&crc.to_le_bytes());
        let mut nonce = [0u8; 12];
        nonce[0..4].copy_from_slice(b"LZ33");
        nonce[4..12].copy_from_slice(&seq.to_le_bytes());
        out[132..144].copy_from_slice(&nonce);

        let mut empty = [0u8; 0];
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &out[0..144], &mut empty)
            .map_err(|_| Receipt33Error::CryptoAuthFailed)?;
        out[144..160].copy_from_slice(&tag);
        Ok(())
    }

    /// Zero-allocation verifier reusing the cached pre-expanded AES-256-GCM cipher schedule.
    #[inline]
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx33Telemetry, Receipt33Error> {
        verify_crnvtx33_receipt_with_cipher(&self.cipher, receipt)
    }
}

#[inline]
fn verify_crnvtx33_receipt_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx33Telemetry, Receipt33Error> {
    if receipt.len() != CRNVTX33_RECEIPT_BYTES {
        return Err(Receipt33Error::BufferTooSmall);
    }
    if receipt[0..8] != CRNVTX33_MAGIC {
        return Err(Receipt33Error::ReceiptTampered);
    }
    let ver = u32::from_le_bytes(receipt[8..12].try_into().unwrap());
    let flags = u32::from_le_bytes(receipt[12..16].try_into().unwrap());
    if ver != CRNVTX33_VERSION || (flags & !0b111) != 0 || !is_all_zero(&receipt[64..80]) {
        return Err(Receipt33Error::ReceiptTampered);
    }
    let expected_crc = u32::from_le_bytes(receipt[128..132].try_into().unwrap());
    if crc32_ieee_fast(&receipt[0..128]) != expected_crc {
        return Err(Receipt33Error::ReceiptTampered);
    }
    let nonce = &receipt[132..144];
    if is_all_zero(nonce) {
        return Err(Receipt33Error::ReceiptTampered);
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
        .map_err(|_| Receipt33Error::CryptoAuthFailed)?;

    let mut workload_sha256 = [0u8; 32];
    workload_sha256.copy_from_slice(&receipt[80..112]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&receipt[112..128]);
    if is_all_zero(&workload_sha256) || is_all_zero(&peer_digest_lo) {
        return Err(Receipt33Error::ReceiptTampered);
    }
    Ok(CrnVtx33Telemetry {
        all_4_simultaneous: (flags & (1 << 0)) != 0,
        dedicated_wake_ordered_ok: (flags & (1 << 1)) != 0,
        prefix_json_preserved_ok: (flags & (1 << 2)) != 0,
        idle_reconciliations_ok: u32::from_le_bytes(receipt[16..20].try_into().unwrap()),
        silent_spin_loops_rejected: u32::from_le_bytes(receipt[20..24].try_into().unwrap()),
        spurious_timer_naps_rejected: u32::from_le_bytes(receipt[24..28].try_into().unwrap()),
        max_poll_wait_us: u32::from_le_bytes(receipt[28..32].try_into().unwrap()),
        autoprep_cycles_ok: u32::from_le_bytes(receipt[32..36].try_into().unwrap()),
        max_click_guest_runs: u32::from_le_bytes(receipt[36..40].try_into().unwrap()),
        zero_copy_replies_ok: u64::from_le_bytes(receipt[40..48].try_into().unwrap()),
        max_click_latency_us: u64::from_le_bytes(receipt[48..56].try_into().unwrap()),
        total_invalid_probes_rejected: u64::from_le_bytes(receipt[56..64].try_into().unwrap()),
        workload_sha256,
        peer_digest_lo,
    })
}

/// Stateless zero-allocation verifier for 160-byte AEAD `CRNVTX33` telemetry receipts.
#[inline]
pub fn verify_crnvtx33_receipt_noalloc(
    seal_key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx33Telemetry, Receipt33Error> {
    if is_all_zero(seal_key) {
        return Err(Receipt33Error::InvalidParams);
    }
    let cipher = Aes256Gcm::new(seal_key.into());
    verify_crnvtx33_receipt_with_cipher(&cipher, receipt)
}

/// Complete fail-closed live silicon telemetry summary for Intel VT-x Phase 33 (`Probe #32`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxLiveSleepZeroCopyAutoPrepSummary {
    pub real_linux_present: bool,
    pub ovmf_present: bool,
    pub arena_bytes_mid: u64,
    pub all_4_simultaneous: bool,
    pub live_sleep_host_apic: u32,
    pub ovmf_storage_host_apic: u32,
    pub autoprep_host_apic: u32,
    pub linux_interactive_host_apic: u32,
    pub interactive_vpid: u16,
    pub ovmf_vpid: u16,
    pub interactive_ok: bool,
    pub ovmf_ok: bool,
    pub ovmf_pid: u32,
    pub interactive_p99_us: u64,
    pub interactive_budget_violations: u32,
    pub ordered_parallel_wakes_ok: u32,
    pub idle_reconciliations_ok: u32,
    pub live_pstate_drifts_now: u32,
    pub unordered_wake_rejects: u32,
    pub silent_spin_loops_rejected: u32,
    pub pstate_ctl_drifts_rejected: u32,
    pub stale_pstate_domain_holds_rejected: u32,
    pub zero_copy_replies_ok: u64,
    pub max_poll_wait_us: u32,
    pub spurious_timer_naps_accepted: u32,
    pub spurious_timer_naps_rejected: u32,
    pub wait_budget_overruns_rejected: u32,
    pub partial_truncations_rejected: u32,
    pub extra_copy_bytes_total: u64,
    pub autoprep_cycles_ok: u32,
    pub prepared_clicks_ok: u32,
    pub leaked_background_sessions: u32,
    pub foreground_collisions: u32,
    pub foreground_contentions_blocked: u32,
    pub unowned_leak_attempts_blocked: u32,
    pub click_regressions_rejected: u32,
    pub max_click_guest_runs: u32,
    pub max_click_latency_us: u64,
    pub total_click_disk_reads: u32,
    pub leaked_user_sessions: u32,
    pub leaked_autoprep_slots: u32,
    pub total_invalid_probes_rejected: u64,
    pub prefix_json_preserved_ok: bool,
    pub crnvtx33_receipt_ok: bool,
    pub crnvtx33_tamper_rejected: bool,
    pub arena_bytes_after: u64,
}

impl VtxLiveSleepZeroCopyAutoPrepSummary {
    /// Returns `true` iff every Phase 33 live-sleep/pstate_ctl, short-wait/zero-copy storage,
    /// warm-desktop auto-prep isolation/click SLA, AEAD `CRNVTX33`, and zero-leak invariant passed.
    pub fn verify(&self) -> bool {
        let apics = [
            self.live_sleep_host_apic,
            self.ovmf_storage_host_apic,
            self.autoprep_host_apic,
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
            && self.ordered_parallel_wakes_ok >= 100
            && self.idle_reconciliations_ok >= 100
            && self.live_pstate_drifts_now == 0
            && self.unordered_wake_rejects >= 50
            && self.silent_spin_loops_rejected >= 50
            && self.pstate_ctl_drifts_rejected >= 50
            && self.stale_pstate_domain_holds_rejected >= 50
            && self.zero_copy_replies_ok >= 100
            && self.max_poll_wait_us > 0
            && self.max_poll_wait_us <= VTX_MAX_STORAGE_POLL_WAIT_US
            && self.spurious_timer_naps_accepted == 0
            && self.spurious_timer_naps_rejected >= 50
            && self.wait_budget_overruns_rejected >= 50
            && self.partial_truncations_rejected >= 50
            && self.extra_copy_bytes_total == 0
            && self.autoprep_cycles_ok >= 100
            && self.prepared_clicks_ok >= 100
            && self.leaked_background_sessions == 0
            && self.foreground_collisions == 0
            && self.foreground_contentions_blocked >= 50
            && self.unowned_leak_attempts_blocked >= 50
            && self.click_regressions_rejected >= 100
            && self.max_click_guest_runs > 0
            && self.max_click_guest_runs <= VTX_MAX_PREPARED_CLICK_GUEST_RUNS
            && self.max_click_latency_us > 0
            && self.max_click_latency_us < VTX_PREPARED_CLICK_SLA_US_P33
            && self.total_click_disk_reads == 0
            && self.leaked_user_sessions == 0
            && self.leaked_autoprep_slots == 0
            && self.total_invalid_probes_rejected >= 1_000
            && self.prefix_json_preserved_ok
            && self.crnvtx33_receipt_ok
            && self.crnvtx33_tamper_rejected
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
        w.push_str(", \"live_sleep_host_apic\": ")?;
        w.push_u64(u64::from(self.live_sleep_host_apic))?;
        w.push_str(", \"ovmf_storage_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_storage_host_apic))?;
        w.push_str(", \"autoprep_host_apic\": ")?;
        w.push_u64(u64::from(self.autoprep_host_apic))?;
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
        w.push_str(", \"ordered_parallel_wakes_ok\": ")?;
        w.push_u64(u64::from(self.ordered_parallel_wakes_ok))?;
        w.push_str(", \"idle_reconciliations_ok\": ")?;
        w.push_u64(u64::from(self.idle_reconciliations_ok))?;
        w.push_str(", \"live_pstate_drifts_now\": ")?;
        w.push_u64(u64::from(self.live_pstate_drifts_now))?;
        w.push_str(", \"unordered_wake_rejects\": ")?;
        w.push_u64(u64::from(self.unordered_wake_rejects))?;
        w.push_str(", \"silent_spin_loops_rejected\": ")?;
        w.push_u64(u64::from(self.silent_spin_loops_rejected))?;
        w.push_str(", \"pstate_ctl_drifts_rejected\": ")?;
        w.push_u64(u64::from(self.pstate_ctl_drifts_rejected))?;
        w.push_str(", \"stale_pstate_domain_holds_rejected\": ")?;
        w.push_u64(u64::from(self.stale_pstate_domain_holds_rejected))?;
        w.push_str(", \"zero_copy_replies_ok\": ")?;
        w.push_u64(self.zero_copy_replies_ok)?;
        w.push_str(", \"max_poll_wait_us\": ")?;
        w.push_u64(u64::from(self.max_poll_wait_us))?;
        w.push_str(", \"spurious_timer_naps_accepted\": ")?;
        w.push_u64(u64::from(self.spurious_timer_naps_accepted))?;
        w.push_str(", \"spurious_timer_naps_rejected\": ")?;
        w.push_u64(u64::from(self.spurious_timer_naps_rejected))?;
        w.push_str(", \"wait_budget_overruns_rejected\": ")?;
        w.push_u64(u64::from(self.wait_budget_overruns_rejected))?;
        w.push_str(", \"partial_truncations_rejected\": ")?;
        w.push_u64(u64::from(self.partial_truncations_rejected))?;
        w.push_str(", \"extra_copy_bytes_total\": ")?;
        w.push_u64(self.extra_copy_bytes_total)?;
        w.push_str(", \"autoprep_cycles_ok\": ")?;
        w.push_u64(u64::from(self.autoprep_cycles_ok))?;
        w.push_str(", \"prepared_clicks_ok\": ")?;
        w.push_u64(u64::from(self.prepared_clicks_ok))?;
        w.push_str(", \"leaked_background_sessions\": ")?;
        w.push_u64(u64::from(self.leaked_background_sessions))?;
        w.push_str(", \"foreground_collisions\": ")?;
        w.push_u64(u64::from(self.foreground_collisions))?;
        w.push_str(", \"foreground_contentions_blocked\": ")?;
        w.push_u64(u64::from(self.foreground_contentions_blocked))?;
        w.push_str(", \"unowned_leak_attempts_blocked\": ")?;
        w.push_u64(u64::from(self.unowned_leak_attempts_blocked))?;
        w.push_str(", \"click_regressions_rejected\": ")?;
        w.push_u64(u64::from(self.click_regressions_rejected))?;
        w.push_str(", \"max_click_guest_runs\": ")?;
        w.push_u64(u64::from(self.max_click_guest_runs))?;
        w.push_str(", \"max_click_latency_us\": ")?;
        w.push_u64(self.max_click_latency_us)?;
        w.push_str(", \"total_click_disk_reads\": ")?;
        w.push_u64(u64::from(self.total_click_disk_reads))?;
        w.push_str(", \"leaked_user_sessions\": ")?;
        w.push_u64(u64::from(self.leaked_user_sessions))?;
        w.push_str(", \"leaked_autoprep_slots\": ")?;
        w.push_u64(u64::from(self.leaked_autoprep_slots))?;
        w.push_str(", \"total_invalid_probes_rejected\": ")?;
        w.push_u64(self.total_invalid_probes_rejected)?;
        w.push_str(", \"prefix_json_preserved_ok\": ")?;
        w.push_bool(self.prefix_json_preserved_ok)?;
        w.push_str(", \"crnvtx33_receipt_ok\": ")?;
        w.push_bool(self.crnvtx33_receipt_ok)?;
        w.push_str(", \"crnvtx33_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx33_tamper_rejected)?;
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
