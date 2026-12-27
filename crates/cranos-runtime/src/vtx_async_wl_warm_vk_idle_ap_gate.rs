//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 38 runtime:
//! - **Intel VT-x Program-Guest Start-Wait Attribution & Warm-Card Readiness Summary**
//!   ([`VtxStartWaitSummary`]): zero-allocation attribution contract tracking `first_read_us`,
//!   `rcu_mount_wait_us`, `vk_instance_wait_us`, `vk_device_wait_us`, `wl_socket_open_us`,
//!   `warm_vk_standby_active`, `awake_idle_aps_after_exit`, and `pstate_ctl_mismatch_count`.
//! - **Async Wayland Display Socket & Parallel Background Vulkan Init Gate**
//!   ([`VtxAsyncWlSocketGate`]): enforces `wl_socket_open_us <= 2,000 us`, allows SHM clients to
//!   connect and paint immediately without blocking behind `200+ ms` Vulkan init, blocks GPU
//!   format queries cleanly until background card readiness, enforces exit code `1` on failed
//!   cards, and guarantees `0` leaked sockets or orphaned init threads (`0` steady-state allocs).
//! - **Warm Render-Server Vulkan Instance Standby & Last-Client Teardown Gate**
//!   ([`VtxWarmVkStandbyGate`]): verifies warm `vkCreateInstance <= 15 ms` vs cold `>= 140 ms`,
//!   standby RSS `<= 32 MiB`, and strict `0` standby processes remaining once the last client
//!   closes (`0` allocs).
//! - **Expedited RCU + Stored-Base Auto-Recapture + Post-Workload Zero-Awake-AP Gate**
//!   ([`VtxRcuCmdlinePostWorkloadApGate`]): enforces `first_read_us <= 12,000 us`,
//!   `rcu_mount_wait_us <= 8,000 us`, Dekker CC6 handback sleep (`awake_idle_aps == 0`), and
//!   `pstate_ctl == P2` + `cpb_dis == true` (`pstate_ctl_mismatch_count == 0`, `0` allocs).
//! - **`CRNVTX38` Authenticated Telemetry Receipt** ([`CrnVtx38ReceiptSealer`]) & fail-closed
//!   [`VtxAsyncWlWarmVkIdleApSummary`] with cached AES-256-GCM schedule, clearing
//!   `write_json_into`, and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;

// ============================================================================
// Phase 38 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 38 telemetry receipts (`"CRNVTX38"`).
pub const CRNVTX38_MAGIC: [u8; 8] = *b"CRNVTX38";
/// Wire format version for `CRNVTX38` receipts.
pub const CRNVTX38_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX38` telemetry receipt (`160 B`).
pub const CRNVTX38_RECEIPT_BYTES: usize = 160;

/// Strict interactive p99 frame-pacing cap for Phase 38 (`< 8,330 us`).
pub const VTX_P38_INTERACTIVE_P99_BUDGET_US: u64 = 8_330;

/// Maximum permitted async Wayland display socket open latency (`2,000 us`).
pub const VTX_MAX_WL_SOCKET_OPEN_US: u64 = 2_000;
/// Minimum background cold-card Vulkan init time (`200 ms`) bypassed by SHM clients.
pub const VTX_COLD_CARD_BG_INIT_MIN_MS: u32 = 200;
/// Maximum tracked concurrent async Wayland sessions in fixed inline storage.
pub const VTX_MAX_ASYNC_WL_SOCKETS: usize = 16;

/// Maximum permitted warm render-server `vkCreateInstance` latency (`15,000 us`).
pub const VTX_MAX_WARM_VK_INSTANCE_US: u64 = 15_000;
/// Minimum cold `vkCreateInstance` baseline (`140,000 us`) proving genuine warm speedup.
pub const VTX_MIN_COLD_VK_INSTANCE_US: u64 = 140_000;
/// Maximum permitted standby render-server RSS (`32 MiB` = `32,768 KiB`).
pub const VTX_MAX_STANDBY_RSS_KIB: u32 = 32_768;

/// Maximum permitted `first_read_us` under expedited RCU (`12,000 us`).
pub const VTX_MAX_FIRST_READ_US: u64 = 12_000;
/// Maximum permitted expedited RCU mount wait (`8,000 us`).
pub const VTX_MAX_RCU_MOUNT_WAIT_US: u64 = 8_000;
/// Target idle P-state (`P2`) reconciled after workload exit.
pub const VTX_POST_WORKLOAD_IDLE_PSTATE_P2: u8 = 2;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

// ============================================================================
// Part A: Intel VT-x Program-Guest Start-Wait & Warm-Card Attribution Summary
// ============================================================================

/// Zero-allocation start-wait attribution and post-exit idle-AP summary for Intel VT-x
/// program-guest sessions (matching SOTA #10, #936, and #926 observability).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VtxStartWaitSummary {
    /// Latency to first guest disk/app read in microseconds (`<= 12,000 us`).
    pub first_read_us: u64,
    /// Expedited RCU mount grace-period wait in microseconds (`<= 8,000 us`).
    pub rcu_mount_wait_us: u64,
    /// Attributed `vkCreateInstance` handshake time in microseconds.
    pub vk_instance_wait_us: u64,
    /// Attributed `vkCreateDevice` handshake time in microseconds.
    pub vk_device_wait_us: u64,
    /// Async Wayland socket open latency in microseconds (`<= 2,000 us`).
    pub wl_socket_open_us: u64,
    /// True if warm render-server Vulkan instance standby served this session.
    pub warm_vk_standby_active: bool,
    /// Count of awake/spinning APs left after guest exit (must be `0`).
    pub awake_idle_aps_after_exit: u32,
    /// Count of idle APs whose `pstate_ctl` mismatched idle `P2` after exit (must be `0`).
    pub pstate_ctl_mismatch_count: u32,
}

impl VtxStartWaitSummary {
    /// Fail-closed check ensuring start-wait budgets and post-exit idle-AP hygiene hold.
    pub fn is_within_budgets(&self) -> bool {
        self.first_read_us > 0
            && self.first_read_us <= VTX_MAX_FIRST_READ_US
            && self.rcu_mount_wait_us > 0
            && self.rcu_mount_wait_us <= VTX_MAX_RCU_MOUNT_WAIT_US
            && self.wl_socket_open_us > 0
            && self.wl_socket_open_us <= VTX_MAX_WL_SOCKET_OPEN_US
            && (!self.warm_vk_standby_active
                || (self.vk_instance_wait_us > 0
                    && self.vk_instance_wait_us <= VTX_MAX_WARM_VK_INSTANCE_US))
            && self.awake_idle_aps_after_exit == 0
            && self.pstate_ctl_mismatch_count == 0
    }

    /// Clearing zero-allocation JSON writer into `out` starting at byte 0.
    pub fn write_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"first_read_us\":")?;
        w.push_u64(self.first_read_us)?;
        w.push_str(",\"rcu_mount_wait_us\":")?;
        w.push_u64(self.rcu_mount_wait_us)?;
        w.push_str(",\"vk_instance_wait_us\":")?;
        w.push_u64(self.vk_instance_wait_us)?;
        w.push_str(",\"vk_device_wait_us\":")?;
        w.push_u64(self.vk_device_wait_us)?;
        w.push_str(",\"wl_socket_open_us\":")?;
        w.push_u64(self.wl_socket_open_us)?;
        w.push_str(",\"warm_vk_standby_active\":")?;
        w.push_bool(self.warm_vk_standby_active)?;
        w.push_str(",\"awake_idle_aps_after_exit\":")?;
        w.push_u64(u64::from(self.awake_idle_aps_after_exit))?;
        w.push_str(",\"pstate_ctl_mismatch_count\":")?;
        w.push_u64(u64::from(self.pstate_ctl_mismatch_count))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 1: Async Wayland Display Socket & Parallel Background Vulkan Init Gate
// ============================================================================

/// Background Vulkan card initialization state during async Wayland session startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardBgInitState {
    /// Background thread is still initializing the GPU device.
    Pending,
    /// Background GPU device initialization completed cleanly.
    Ready,
    /// Background GPU device failed; compositor must exit cleanly with status `1`.
    FailedExit1,
}

/// Opening descriptor for an async Wayland display socket with parallel background Vulkan init.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsyncWlSessionSpec {
    /// Unique session identifier (non-zero).
    pub session_id: u32,
    /// Time to open and accept on the Wayland socket in microseconds (`<= 2,000 us`).
    pub wl_socket_open_us: u64,
    /// Duration of parallel background cold-card Vulkan init in milliseconds (`>= 200 ms`).
    pub bg_vk_init_ms: u32,
    /// True if an SHM client connected and painted while background Vulkan init was still pending.
    pub shm_client_painted_while_vk_pending: bool,
    /// True if SHM client paint blocked waiting for background Vulkan init (must be `false`).
    pub shm_blocked_on_vk_init: bool,
}

/// GPU format/buffer query descriptor synchronized against background Vulkan readiness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuFormatQuerySpec {
    /// Active session identifier.
    pub session_id: u32,
    /// State of background Vulkan card initialization.
    pub card_state: CardBgInitState,
    /// True if the GPU format query waited cleanly on the background card-ready fence.
    pub waited_for_card_ready: bool,
    /// True if GPU formats were exposed before background card readiness (must be `false`).
    pub exposed_gpu_formats_early: bool,
    /// Process exit code emitted when `card_state == CardBgInitState::FailedExit1` (must be `1`).
    pub failed_card_exit_code: u8,
}

/// Fail-closed error returned by [`VtxAsyncWlSocketGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsyncWlError {
    /// Zero session ID or invalid timing parameter.
    InvalidParams,
    /// Fixed-capacity async socket table is full.
    SocketTableFull,
    /// Duplicate active session ID.
    DuplicateSession,
    /// Referenced session ID is not active.
    SessionNotFound,
    /// Wayland display socket open exceeded `2,000 us`.
    SocketOpenBudgetExceeded,
    /// SHM client was blocked behind `200+ ms` Vulkan init instead of painting immediately.
    ShmBlockedBehindCardInit,
    /// GPU formats were exposed prematurely before background Vulkan device became ready.
    PrematureGpuFormatExposure,
    /// Failed card did not exit with status `1`.
    FailedCardBadExitStatus,
    /// Session teardown leaked an open socket or orphaned background init thread.
    OrphanedInitThreadOrSocketLeak,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct AsyncWlSlot {
    active: bool,
    session_id: u32,
    card_ready: bool,
}

/// Enforces async Wayland socket opening (`<= 2 ms`), unblocked SHM client painting during
/// `200+ ms` parallel Vulkan init, clean synchronization of GPU format queries, exit status `1`
/// on failed cards, and `0` leaked sockets or orphaned threads (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxAsyncWlSocketGate {
    slots: [AsyncWlSlot; VTX_MAX_ASYNC_WL_SOCKETS],
    /// Async Wayland sessions opened within `<= 2,000 us` while SHM painted unblocked.
    pub async_sessions_opened_ok: u32,
    /// SHM fast-paint cycles completed without waiting on `200+ ms` Vulkan init.
    pub shm_fast_paints_ok: u32,
    /// GPU format queries synchronized cleanly on background device readiness.
    pub gpu_queries_synchronized_ok: u32,
    /// Failed-card sessions exiting cleanly with status `1`.
    pub failed_card_exit1_ok: u32,
    /// Clean teardowns joining background init thread and closing socket (`0` leaks).
    pub clean_closes_ok: u32,
    /// Maximum accepted Wayland socket open latency (`<= 2,000 us`).
    pub max_wl_socket_open_us: u64,
    /// Rejected SHM-blocked-behind-card-init probes.
    pub shm_blocked_rejects: u32,
    /// Rejected premature GPU format exposure probes.
    pub premature_gpu_format_rejects: u32,
    /// Rejected failed-card non-1 exit status probes.
    pub failed_card_bad_exit_rejects: u32,
    /// Rejected socket-leak / orphaned-init-thread teardown probes.
    pub leaked_socket_or_thread_rejects: u32,
    /// Rejected `> 2,000 us` socket-open latency probes.
    pub slow_socket_open_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxAsyncWlSocketGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxAsyncWlSocketGate {
    /// Creates an empty zero-allocation async Wayland socket & background Vulkan init gate.
    pub fn new() -> Self {
        Self {
            slots: [AsyncWlSlot::default(); VTX_MAX_ASYNC_WL_SOCKETS],
            async_sessions_opened_ok: 0,
            shm_fast_paints_ok: 0,
            gpu_queries_synchronized_ok: 0,
            failed_card_exit1_ok: 0,
            clean_closes_ok: 0,
            max_wl_socket_open_us: 0,
            shm_blocked_rejects: 0,
            premature_gpu_format_rejects: 0,
            failed_card_bad_exit_rejects: 0,
            leaked_socket_or_thread_rejects: 0,
            slow_socket_open_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Returns count of currently open async Wayland sockets / live init threads (`0` when clean).
    #[inline]
    pub fn active_sockets(&self) -> u32 {
        self.slots.iter().filter(|s| s.active).count() as u32
    }

    /// Opens an async Wayland socket (`<= 2,000 us`) while SHM paints concurrently with
    /// `200+ ms` background Vulkan initialization.
    pub fn open_async_session(&mut self, spec: AsyncWlSessionSpec) -> Result<(), AsyncWlError> {
        if spec.session_id == 0
            || spec.wl_socket_open_us == 0
            || spec.bg_vk_init_ms < VTX_COLD_CARD_BG_INIT_MIN_MS
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AsyncWlError::InvalidParams);
        }
        if spec.wl_socket_open_us > VTX_MAX_WL_SOCKET_OPEN_US {
            self.slow_socket_open_rejects = self.slow_socket_open_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AsyncWlError::SocketOpenBudgetExceeded);
        }
        if spec.shm_blocked_on_vk_init || !spec.shm_client_painted_while_vk_pending {
            self.shm_blocked_rejects = self.shm_blocked_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AsyncWlError::ShmBlockedBehindCardInit);
        }
        if self
            .slots
            .iter()
            .any(|s| s.active && s.session_id == spec.session_id)
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AsyncWlError::DuplicateSession);
        }
        let Some(slot) = self.slots.iter_mut().find(|s| !s.active) else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AsyncWlError::SocketTableFull);
        };
        *slot = AsyncWlSlot {
            active: true,
            session_id: spec.session_id,
            card_ready: false,
        };
        self.async_sessions_opened_ok = self.async_sessions_opened_ok.saturating_add(1);
        self.shm_fast_paints_ok = self.shm_fast_paints_ok.saturating_add(1);
        if spec.wl_socket_open_us > self.max_wl_socket_open_us {
            self.max_wl_socket_open_us = spec.wl_socket_open_us;
        }
        Ok(())
    }

    /// Synchronizes a GPU format query against background Vulkan init readiness or failed-card exit.
    pub fn handle_gpu_format_query(
        &mut self,
        spec: GpuFormatQuerySpec,
    ) -> Result<(), AsyncWlError> {
        let Some(slot) = self
            .slots
            .iter_mut()
            .find(|s| s.active && s.session_id == spec.session_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AsyncWlError::SessionNotFound);
        };
        if spec.exposed_gpu_formats_early {
            self.premature_gpu_format_rejects = self.premature_gpu_format_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AsyncWlError::PrematureGpuFormatExposure);
        }
        match spec.card_state {
            CardBgInitState::Pending => {
                if !spec.waited_for_card_ready {
                    self.premature_gpu_format_rejects =
                        self.premature_gpu_format_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(AsyncWlError::PrematureGpuFormatExposure);
                }
                self.gpu_queries_synchronized_ok =
                    self.gpu_queries_synchronized_ok.saturating_add(1);
                Ok(())
            }
            CardBgInitState::Ready => {
                if !spec.waited_for_card_ready {
                    self.premature_gpu_format_rejects =
                        self.premature_gpu_format_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(AsyncWlError::PrematureGpuFormatExposure);
                }
                slot.card_ready = true;
                self.gpu_queries_synchronized_ok =
                    self.gpu_queries_synchronized_ok.saturating_add(1);
                Ok(())
            }
            CardBgInitState::FailedExit1 => {
                if spec.failed_card_exit_code != 1 {
                    self.failed_card_bad_exit_rejects =
                        self.failed_card_bad_exit_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(AsyncWlError::FailedCardBadExitStatus);
                }
                self.failed_card_exit1_ok = self.failed_card_exit1_ok.saturating_add(1);
                Ok(())
            }
        }
    }

    /// Closes an async Wayland session, rejecting unjoined init threads or leaked sockets.
    pub fn close_async_session(
        &mut self,
        session_id: u32,
        bg_thread_joined: bool,
        socket_closed: bool,
    ) -> Result<(), AsyncWlError> {
        let Some(idx) = self
            .slots
            .iter()
            .position(|s| s.active && s.session_id == session_id)
        else {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AsyncWlError::SessionNotFound);
        };
        if !bg_thread_joined || !socket_closed {
            self.leaked_socket_or_thread_rejects =
                self.leaked_socket_or_thread_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(AsyncWlError::OrphanedInitThreadOrSocketLeak);
        }
        self.slots[idx] = AsyncWlSlot::default();
        self.clean_closes_ok = self.clean_closes_ok.saturating_add(1);
        Ok(())
    }

    /// Clearing zero-allocation JSON writer for async Wayland socket gate status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"opened\":")?;
        w.push_u64(u64::from(self.async_sessions_opened_ok))?;
        w.push_str(",\"shm_ok\":")?;
        w.push_u64(u64::from(self.shm_fast_paints_ok))?;
        w.push_str(",\"max_sock_us\":")?;
        w.push_u64(self.max_wl_socket_open_us)?;
        w.push_str(",\"active\":")?;
        w.push_u64(u64::from(self.active_sockets()))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 2: Warm Render-Server Vulkan Instance Standby & Last-Client Teardown
// ============================================================================

/// Audit sample comparing warm standby `vkCreateInstance` (`<= 15 ms`) vs cold (`>= 140 ms`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarmVkInstanceSample {
    /// Client identifier (non-zero).
    pub client_id: u32,
    /// Cold `vkCreateInstance` baseline in microseconds (`>= 140,000 us`).
    pub cold_vk_instance_us: u64,
    /// Warm standby `vkCreateInstance` latency in microseconds (`<= 15,000 us`).
    pub warm_vk_instance_us: u64,
    /// Render-server standby resident memory in KiB (`<= 32,768 KiB` = `32 MiB`).
    pub standby_rss_kib: u32,
}

/// Last-client close audit ensuring `0` standby processes remain alive at rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LastClientCloseEvent {
    /// Number of active graphics clients remaining (`0` triggers full standby teardown).
    pub remaining_clients: u32,
    /// Number of warm standby render-server processes still alive after close (must be `0`).
    pub standby_procs_remaining: u32,
}

/// Fail-closed error returned by [`VtxWarmVkStandbyGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmVkStandbyError {
    /// Zero client ID or zero latency/RSS.
    InvalidParams,
    /// Warm `vkCreateInstance` exceeded `15 ms` or cold baseline was `< 140 ms`.
    WarmInstanceColdRegression,
    /// Warm standby render-server RSS exceeded `32 MiB` (`32,768 KiB`).
    StandbyRssBudgetExceeded,
    /// Warm standby process leaked alive after the last client closed.
    LeakedStandbyProcessAtRest,
}

/// Enforces warm render-server Vulkan instance acceleration (`<= 15 ms` vs `>= 140 ms` cold),
/// standby RSS `<= 32 MiB`, and strict `0` standby processes remaining when the last client
/// closes (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxWarmVkStandbyGate {
    /// Warm render-server Vulkan instance handoffs passing all budgets.
    pub warm_vk_instances_ok: u32,
    /// Last-client close teardowns verified with `0` standby processes at rest.
    pub last_client_teardowns_ok: u32,
    /// Maximum accepted warm `vkCreateInstance` latency (`<= 15,000 us`).
    pub max_warm_vk_instance_us: u64,
    /// Minimum observed cold `vkCreateInstance` baseline (`>= 140,000 us`).
    pub min_cold_vk_instance_us: u64,
    /// Maximum accepted standby RSS in KiB (`<= 32,768 KiB`).
    pub max_standby_rss_kib: u32,
    /// Standby processes currently alive at rest (must remain `0`).
    pub standby_procs_at_rest: u32,
    /// Rejected warm-instance cold regressions.
    pub warm_cold_regression_rejects: u32,
    /// Rejected `> 32 MiB` standby RSS overruns.
    pub standby_rss_overrun_rejects: u32,
    /// Rejected leaked standby processes at rest.
    pub leaked_standby_proc_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxWarmVkStandbyGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxWarmVkStandbyGate {
    /// Creates an empty zero-allocation warm Vulkan instance standby gate.
    pub fn new() -> Self {
        Self {
            warm_vk_instances_ok: 0,
            last_client_teardowns_ok: 0,
            max_warm_vk_instance_us: 0,
            min_cold_vk_instance_us: u64::MAX,
            max_standby_rss_kib: 0,
            standby_procs_at_rest: 0,
            warm_cold_regression_rejects: 0,
            standby_rss_overrun_rejects: 0,
            leaked_standby_proc_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one warm standby Vulkan instance handoff, returning saved microseconds (`cold - warm`).
    pub fn audit_warm_instance(
        &mut self,
        sample: WarmVkInstanceSample,
    ) -> Result<u64, WarmVkStandbyError> {
        if sample.client_id == 0
            || sample.cold_vk_instance_us == 0
            || sample.warm_vk_instance_us == 0
            || sample.standby_rss_kib == 0
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmVkStandbyError::InvalidParams);
        }
        if sample.standby_rss_kib > VTX_MAX_STANDBY_RSS_KIB {
            self.standby_rss_overrun_rejects = self.standby_rss_overrun_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmVkStandbyError::StandbyRssBudgetExceeded);
        }
        if sample.cold_vk_instance_us < VTX_MIN_COLD_VK_INSTANCE_US
            || sample.warm_vk_instance_us > VTX_MAX_WARM_VK_INSTANCE_US
            || sample.warm_vk_instance_us >= sample.cold_vk_instance_us
        {
            self.warm_cold_regression_rejects = self.warm_cold_regression_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmVkStandbyError::WarmInstanceColdRegression);
        }
        self.warm_vk_instances_ok = self.warm_vk_instances_ok.saturating_add(1);
        if sample.warm_vk_instance_us > self.max_warm_vk_instance_us {
            self.max_warm_vk_instance_us = sample.warm_vk_instance_us;
        }
        if sample.cold_vk_instance_us < self.min_cold_vk_instance_us {
            self.min_cold_vk_instance_us = sample.cold_vk_instance_us;
        }
        if sample.standby_rss_kib > self.max_standby_rss_kib {
            self.max_standby_rss_kib = sample.standby_rss_kib;
        }
        Ok(sample
            .cold_vk_instance_us
            .saturating_sub(sample.warm_vk_instance_us))
    }

    /// Verifies that closing the last graphics client tears down every warm standby process (`0`).
    pub fn audit_last_client_close(
        &mut self,
        ev: LastClientCloseEvent,
    ) -> Result<(), WarmVkStandbyError> {
        if ev.remaining_clients == 0 && ev.standby_procs_remaining != 0 {
            self.leaked_standby_proc_rejects = self.leaked_standby_proc_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(WarmVkStandbyError::LeakedStandbyProcessAtRest);
        }
        if ev.remaining_clients == 0 {
            self.standby_procs_at_rest = 0;
            self.last_client_teardowns_ok = self.last_client_teardowns_ok.saturating_add(1);
        }
        Ok(())
    }

    /// Clearing zero-allocation JSON writer for warm Vulkan standby gate status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"warm_ok\":")?;
        w.push_u64(u64::from(self.warm_vk_instances_ok))?;
        w.push_str(",\"max_warm_us\":")?;
        w.push_u64(self.max_warm_vk_instance_us)?;
        w.push_str(",\"max_rss_kib\":")?;
        w.push_u64(u64::from(self.max_standby_rss_kib))?;
        w.push_str(",\"standby_rest\":")?;
        w.push_u64(u64::from(self.standby_procs_at_rest))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 3: Expedited RCU + Stored-Base Auto-Recapture + Zero-Awake-AP Gate
// ============================================================================

/// Combined expedited RCU start, cmdline auto-recapture, and post-workload idle-AP audit sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RcuIdleApAudit {
    /// Session identifier (non-zero).
    pub session_id: u32,
    /// First-read latency under expedited RCU in microseconds (`<= 12,000 us`).
    pub first_read_us: u64,
    /// Expedited RCU mount wait in microseconds (`<= 8,000 us`).
    pub rcu_mount_wait_us: u64,
    /// True if stored base digest matched the active command line.
    pub cmdline_digest_matches: bool,
    /// True if loader attempted to reuse a stale stored base when digests differed (rejected!).
    pub reused_stale_cmdline: bool,
    /// True if exiting AP workers entered Dekker CC6/HLT handback sleep cleanly.
    pub dekker_handback_sleep_ok: bool,
    /// Count of awake/spinning idle APs observed after workload exit (must be `0`).
    pub awake_idle_aps: u32,
    /// Observed `pstate_ctl` after handback reconciliation (must be `P2`).
    pub pstate_ctl_after: u8,
    /// Observed Core Performance Boost disable bit after reconciliation (must be `true`).
    pub cpb_dis_after: bool,
    /// Count of idle threads whose `pstate_ctl` mismatched target `P2` (must be `0`).
    pub pstate_ctl_mismatch_count: u32,
}

/// Fail-closed error returned by [`VtxRcuCmdlinePostWorkloadApGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RcuIdleApError {
    /// Zero session ID or zero latency.
    InvalidParams,
    /// `first_read_us` exceeded `12,000 us`.
    FirstReadBudgetExceeded,
    /// `rcu_mount_wait_us` exceeded `8,000 us`.
    RcuMountWaitExceeded,
    /// Loader reused a stale stored base across a cmdline mismatch instead of auto-recapturing.
    StaleCmdlineReuseForbidden,
    /// Post-workload AP stayed awake/spinning or missed Dekker CC6 handback sleep.
    AwakeSpunIdleApForbidden,
    /// Idle thread stayed stuck at `P0`/boost or had non-zero `pstate_ctl_mismatch_count`.
    P0StuckIdleThreadForbidden,
}

/// Enforces expedited RCU (`first_read_us <= 12 ms`, `rcu_mount_wait_us <= 8 ms`), stored-base
/// cmdline auto-recapture, and post-workload CC6/P2 return (`awake_idle_aps == 0`,
/// `pstate_ctl_mismatch_count == 0`, `0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxRcuCmdlinePostWorkloadApGate {
    /// Passing expedited RCU + post-workload AP return cycles.
    pub post_workload_ap_audits_ok: u32,
    /// Clean cmdline-mismatch auto-recaptures verified.
    pub auto_recaptures_ok: u32,
    /// Maximum accepted `first_read_us` (`<= 12,000 us`).
    pub max_first_read_us: u64,
    /// Maximum accepted `rcu_mount_wait_us` (`<= 8,000 us`).
    pub max_rcu_mount_wait_us: u64,
    /// High-water mark of accepted awake idle APs after exit (must remain `0`).
    pub max_awake_idle_aps_accepted: u32,
    /// High-water mark of accepted `pstate_ctl` mismatches after exit (must remain `0`).
    pub max_pstate_mismatch_accepted: u32,
    /// Rejected stale-cmdline reuse probes.
    pub stale_cmdline_reuse_rejects: u32,
    /// Rejected post-workload awake/spun AP probes.
    pub awake_ap_rejects: u32,
    /// Rejected `P0`-stuck idle thread / `pstate_ctl` mismatch probes.
    pub p0_stuck_rejects: u32,
    /// Rejected `first_read_us` / `rcu_mount_wait_us` budget overruns.
    pub rcu_wait_budget_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxRcuCmdlinePostWorkloadApGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxRcuCmdlinePostWorkloadApGate {
    /// Creates an empty zero-allocation RCU + post-workload idle-AP gate.
    pub fn new() -> Self {
        Self {
            post_workload_ap_audits_ok: 0,
            auto_recaptures_ok: 0,
            max_first_read_us: 0,
            max_rcu_mount_wait_us: 0,
            max_awake_idle_aps_accepted: 0,
            max_pstate_mismatch_accepted: 0,
            stale_cmdline_reuse_rejects: 0,
            awake_ap_rejects: 0,
            p0_stuck_rejects: 0,
            rcu_wait_budget_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one expedited RCU + cmdline recapture + post-workload CC6/P2 return cycle.
    pub fn audit_post_workload_cycle(
        &mut self,
        audit: RcuIdleApAudit,
    ) -> Result<bool, RcuIdleApError> {
        if audit.session_id == 0 || audit.first_read_us == 0 || audit.rcu_mount_wait_us == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuIdleApError::InvalidParams);
        }
        if !audit.cmdline_digest_matches && audit.reused_stale_cmdline {
            self.stale_cmdline_reuse_rejects = self.stale_cmdline_reuse_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuIdleApError::StaleCmdlineReuseForbidden);
        }
        if audit.first_read_us > VTX_MAX_FIRST_READ_US {
            self.rcu_wait_budget_rejects = self.rcu_wait_budget_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuIdleApError::FirstReadBudgetExceeded);
        }
        if audit.rcu_mount_wait_us > VTX_MAX_RCU_MOUNT_WAIT_US {
            self.rcu_wait_budget_rejects = self.rcu_wait_budget_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuIdleApError::RcuMountWaitExceeded);
        }
        if !audit.dekker_handback_sleep_ok || audit.awake_idle_aps != 0 {
            self.awake_ap_rejects = self.awake_ap_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuIdleApError::AwakeSpunIdleApForbidden);
        }
        if audit.pstate_ctl_after != VTX_POST_WORKLOAD_IDLE_PSTATE_P2
            || !audit.cpb_dis_after
            || audit.pstate_ctl_mismatch_count != 0
        {
            self.p0_stuck_rejects = self.p0_stuck_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuIdleApError::P0StuckIdleThreadForbidden);
        }
        self.post_workload_ap_audits_ok = self.post_workload_ap_audits_ok.saturating_add(1);
        let recaptured = !audit.cmdline_digest_matches;
        if recaptured {
            self.auto_recaptures_ok = self.auto_recaptures_ok.saturating_add(1);
        }
        if audit.first_read_us > self.max_first_read_us {
            self.max_first_read_us = audit.first_read_us;
        }
        if audit.rcu_mount_wait_us > self.max_rcu_mount_wait_us {
            self.max_rcu_mount_wait_us = audit.rcu_mount_wait_us;
        }
        Ok(recaptured)
    }

    /// Clearing zero-allocation JSON writer for RCU + post-workload idle-AP status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"ap_ok\":")?;
        w.push_u64(u64::from(self.post_workload_ap_audits_ok))?;
        w.push_str(",\"recap\":")?;
        w.push_u64(u64::from(self.auto_recaptures_ok))?;
        w.push_str(",\"awake\":")?;
        w.push_u64(u64::from(self.max_awake_idle_aps_accepted))?;
        w.push_str(",\"pstate_mis\":")?;
        w.push_u64(u64::from(self.max_pstate_mismatch_accepted))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 4: `CRNVTX38` AEAD Receipt Sealer (160 B, Cached AES-256-GCM, 0 Allocs)
// ============================================================================

/// Telemetry payload sealed inside one 160-byte `CRNVTX38` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx38Telemetry {
    /// True when all 4 physical Intel cores passed the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// True when real Intel `vtx.rs` `VtxStartWaitSummary` attribution passed all budgets.
    pub vtx_start_wait_parity_ok: bool,
    /// True when prefix-safe `append_json_into` preserved prior bytes intact.
    pub prefix_json_preserved_ok: bool,
    /// True when zero standby processes and zero awake idle APs held at rest.
    pub zero_rest_leaks_verified: bool,
    /// Async Wayland sessions opened cleanly (`<= 2 ms`).
    pub async_sessions_opened_ok: u32,
    /// Maximum accepted async Wayland socket open latency (`<= 2,000 us`).
    pub max_wl_socket_open_us: u32,
    /// Warm Vulkan instance handoffs passing (`<= 15 ms` vs `>= 140 ms` cold).
    pub warm_vk_instances_ok: u32,
    /// Maximum accepted warm `vkCreateInstance` latency (`<= 15,000 us`).
    pub max_warm_vk_instance_us: u32,
    /// Maximum accepted standby RSS in KiB (`<= 32,768 KiB`).
    pub max_standby_rss_kib: u32,
    /// Passing expedited RCU + post-workload idle-AP cycles.
    pub post_workload_ap_audits_ok: u32,
    /// Auto-recaptures verified across cmdline upgrades.
    pub auto_recaptures_ok: u32,
    /// Maximum accepted `first_read_us` (`<= 12,000 us`).
    pub max_first_read_us: u32,
    /// Maximum accepted `rcu_mount_wait_us` (`<= 8,000 us`).
    pub max_rcu_mount_wait_us: u32,
    /// Real Linux 6.18.65 interactive p99 latency on Core 3 (`< 8,330 us`).
    pub interactive_p99_us: u64,
    /// Total fail-closed adversarial rejections across Cores 0–2.
    pub total_invalid_probes_rejected: u64,
    /// Cmdline-bound stored-base SHA-256 identity digest.
    pub base_identity_sha256: [u8; 32],
    /// Lower 16 bytes of the OVMF Zygote digest.
    pub peer_digest_lo: [u8; 16],
}

/// Fail-closed error returned by [`CrnVtx38ReceiptSealer`] and [`verify_crnvtx38_receipt_noalloc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt38Error {
    /// All-zero encryption key rejected.
    InvalidKey,
    /// Caller buffer does not match `CRNVTX38_RECEIPT_BYTES` (`160 B`).
    InvalidBufferLen,
    /// Nonce counter reached saturation.
    NonceExhausted,
    /// Missing or mismatched `"CRNVTX38"` magic header.
    BadMagic,
    /// Unsupported wire version.
    UnsupportedVersion,
    /// AEAD authentication tag verification failed.
    AuthFailed,
    /// Inner CRC32 or reserved-field check failed after decryption.
    CorruptPayload,
}

/// Cached AES-256-GCM sealer & verifier for 160-byte `CRNVTX38` receipts (`0` steady-state allocs).
pub struct CrnVtx38ReceiptSealer {
    cipher: Aes256Gcm,
    nonce_seq: u64,
}

impl CrnVtx38ReceiptSealer {
    /// Initializes a cached AES-256-GCM receipt sealer, rejecting an all-zero key.
    pub fn new(key: [u8; 32]) -> Result<Self, Receipt38Error> {
        if is_all_zero(&key) {
            return Err(Receipt38Error::InvalidKey);
        }
        Ok(Self {
            cipher: Aes256Gcm::new_from_slice(&key).map_err(|_| Receipt38Error::InvalidKey)?,
            nonce_seq: 1,
        })
    }

    /// Seals `telem` into a 160-byte AEAD `CRNVTX38` receipt in place (`0` allocs).
    pub fn encode_receipt_into(
        &mut self,
        telem: &CrnVtx38Telemetry,
        out: &mut [u8],
    ) -> Result<usize, Receipt38Error> {
        if out.len() != CRNVTX38_RECEIPT_BYTES {
            return Err(Receipt38Error::InvalidBufferLen);
        }
        let seq = self.nonce_seq;
        self.nonce_seq = seq.checked_add(1).ok_or(Receipt38Error::NonceExhausted)?;

        out[0..8].copy_from_slice(&CRNVTX38_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX38_VERSION.to_le_bytes());
        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[0..8].copy_from_slice(&seq.to_le_bytes());
        nonce_bytes[8..12].copy_from_slice(b"VX38");
        out[12..24].copy_from_slice(&nonce_bytes);

        let mut plain = [0u8; 120];
        pack_telemetry(telem, &mut plain);
        let mut aad = [0u8; 24];
        aad.copy_from_slice(&out[0..24]);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let tag = self
            .cipher
            .encrypt_in_place_detached(nonce, &aad, &mut plain)
            .map_err(|_| Receipt38Error::AuthFailed)?;
        out[24..144].copy_from_slice(&plain);
        out[144..160].copy_from_slice(tag.as_slice());
        Ok(CRNVTX38_RECEIPT_BYTES)
    }

    /// Authenticates and decodes a 160-byte `CRNVTX38` receipt using the cached schedule (`0` allocs).
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx38Telemetry, Receipt38Error> {
        verify_with_cipher(&self.cipher, receipt)
    }
}

/// One-shot cold verification of a 160-byte `CRNVTX38` AEAD receipt (`0` allocs).
pub fn verify_crnvtx38_receipt_noalloc(
    key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx38Telemetry, Receipt38Error> {
    if is_all_zero(key) {
        return Err(Receipt38Error::InvalidKey);
    }
    let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| Receipt38Error::InvalidKey)?;
    verify_with_cipher(&cipher, receipt)
}

fn pack_telemetry(t: &CrnVtx38Telemetry, plain: &mut [u8; 120]) {
    let flags = u8::from(t.all_4_simultaneous)
        | (u8::from(t.vtx_start_wait_parity_ok) << 1)
        | (u8::from(t.prefix_json_preserved_ok) << 2)
        | (u8::from(t.zero_rest_leaks_verified) << 3);
    plain[0] = flags;
    plain[1..4].fill(0);
    plain[4..8].copy_from_slice(&t.async_sessions_opened_ok.to_le_bytes());
    plain[8..12].copy_from_slice(&t.max_wl_socket_open_us.to_le_bytes());
    plain[12..16].copy_from_slice(&t.warm_vk_instances_ok.to_le_bytes());
    plain[16..20].copy_from_slice(&t.max_warm_vk_instance_us.to_le_bytes());
    plain[20..24].copy_from_slice(&t.max_standby_rss_kib.to_le_bytes());
    plain[24..28].copy_from_slice(&t.post_workload_ap_audits_ok.to_le_bytes());
    plain[28..32].copy_from_slice(&t.auto_recaptures_ok.to_le_bytes());
    plain[32..36].copy_from_slice(&t.max_first_read_us.to_le_bytes());
    plain[36..40].copy_from_slice(&t.max_rcu_mount_wait_us.to_le_bytes());
    plain[40..48].fill(0);
    plain[48..56].copy_from_slice(&t.interactive_p99_us.to_le_bytes());
    plain[56..64].copy_from_slice(&t.total_invalid_probes_rejected.to_le_bytes());
    plain[64..96].copy_from_slice(&t.base_identity_sha256);
    plain[96..112].copy_from_slice(&t.peer_digest_lo);
    plain[112..116].fill(0);
    let crc = crc32_ieee_fast(&plain[0..116]);
    plain[116..120].copy_from_slice(&crc.to_le_bytes());
}

fn verify_with_cipher(
    cipher: &Aes256Gcm,
    receipt: &[u8],
) -> Result<CrnVtx38Telemetry, Receipt38Error> {
    if receipt.len() != CRNVTX38_RECEIPT_BYTES {
        return Err(Receipt38Error::InvalidBufferLen);
    }
    if receipt[0..8] != CRNVTX38_MAGIC {
        return Err(Receipt38Error::BadMagic);
    }
    let ver = u32::from_le_bytes([receipt[8], receipt[9], receipt[10], receipt[11]]);
    if ver != CRNVTX38_VERSION {
        return Err(Receipt38Error::UnsupportedVersion);
    }
    let nonce = Nonce::from_slice(&receipt[12..24]);
    let tag = Tag::from_slice(&receipt[144..160]);
    let mut plain = [0u8; 120];
    plain.copy_from_slice(&receipt[24..144]);
    cipher
        .decrypt_in_place_detached(nonce, &receipt[0..24], &mut plain, tag)
        .map_err(|_| Receipt38Error::AuthFailed)?;

    if plain[1..4] != [0u8; 3]
        || (plain[0] & !0x0F) != 0
        || plain[40..48] != [0u8; 8]
        || plain[112..116] != [0u8; 4]
    {
        return Err(Receipt38Error::CorruptPayload);
    }
    let stored_crc = u32::from_le_bytes([plain[116], plain[117], plain[118], plain[119]]);
    if stored_crc != crc32_ieee_fast(&plain[0..116]) {
        return Err(Receipt38Error::CorruptPayload);
    }
    let mut base_identity_sha256 = [0u8; 32];
    base_identity_sha256.copy_from_slice(&plain[64..96]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&plain[96..112]);
    let flags = plain[0];
    Ok(CrnVtx38Telemetry {
        all_4_simultaneous: (flags & 1) != 0,
        vtx_start_wait_parity_ok: (flags & 2) != 0,
        prefix_json_preserved_ok: (flags & 4) != 0,
        zero_rest_leaks_verified: (flags & 8) != 0,
        async_sessions_opened_ok: u32::from_le_bytes([plain[4], plain[5], plain[6], plain[7]]),
        max_wl_socket_open_us: u32::from_le_bytes([plain[8], plain[9], plain[10], plain[11]]),
        warm_vk_instances_ok: u32::from_le_bytes([plain[12], plain[13], plain[14], plain[15]]),
        max_warm_vk_instance_us: u32::from_le_bytes([plain[16], plain[17], plain[18], plain[19]]),
        max_standby_rss_kib: u32::from_le_bytes([plain[20], plain[21], plain[22], plain[23]]),
        post_workload_ap_audits_ok: u32::from_le_bytes([
            plain[24], plain[25], plain[26], plain[27],
        ]),
        auto_recaptures_ok: u32::from_le_bytes([plain[28], plain[29], plain[30], plain[31]]),
        max_first_read_us: u32::from_le_bytes([plain[32], plain[33], plain[34], plain[35]]),
        max_rcu_mount_wait_us: u32::from_le_bytes([plain[36], plain[37], plain[38], plain[39]]),
        interactive_p99_us: u64::from_le_bytes([
            plain[48], plain[49], plain[50], plain[51], plain[52], plain[53], plain[54], plain[55],
        ]),
        total_invalid_probes_rejected: u64::from_le_bytes([
            plain[56], plain[57], plain[58], plain[59], plain[60], plain[61], plain[62], plain[63],
        ]),
        base_identity_sha256,
        peer_digest_lo,
    })
}

// ============================================================================
// Part 5: End-to-End Phase 38 Summary & Prefix-Safe Zero-Alloc JSON Serializer
// ============================================================================

/// Fail-closed 4-core simultaneous Phase 38 summary (`CRNVTX38`, Probe #37).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxAsyncWlWarmVkIdleApSummary {
    /// True if embedded real Linux 6.18.65 `bzImage` booted in Stage 1.
    pub real_linux_present: bool,
    /// True if embedded unmodified 4 MiB EDK2 `OVMF.4m.fd` booted in Stage 1.
    pub ovmf_present: bool,
    /// True if live Intel `vtx.rs` `VtxStartWaitSummary` attribution passed all budgets.
    pub vtx_start_wait_parity_ok: bool,
    /// VM arena bytes after Stage 1 teardown (`== 0`).
    pub arena_bytes_mid: u64,
    /// True when all 4 physical Intel cores entered the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// Physical LAPIC ID executing Core 0 async Wayland socket gate.
    pub async_wl_host_apic: u32,
    /// Physical LAPIC ID executing Core 1 OVMF + warm Vulkan instance standby gate.
    pub ovmf_warm_vk_host_apic: u32,
    /// Physical LAPIC ID executing Core 2 expedited RCU + post-workload idle-AP gate.
    pub rcu_idle_ap_host_apic: u32,
    /// Physical LAPIC ID executing Core 3 real Linux 6.18.65 interactive pacing.
    pub linux_interactive_host_apic: u32,
    /// Distinct VPID assigned to Core 3 Linux guest.
    pub interactive_vpid: u16,
    /// Distinct VPID assigned to Core 1 OVMF guest.
    pub ovmf_vpid: u16,
    /// True if Core 3 Linux interactive clone succeeded.
    pub interactive_ok: bool,
    /// True if Core 1 OVMF clone succeeded.
    pub ovmf_ok: bool,
    /// Live PID reported by OVMF Windows-agent clone (`== 4001`).
    pub ovmf_pid: u32,
    /// Measured 120 Hz interactive p99 latency in microseconds (`< 8,330 us`).
    pub interactive_p99_us: u64,
    /// Count of interactive 120 Hz budget violations (`== 0`).
    pub interactive_budget_violations: u32,
    /// Async Wayland sessions opened within `<= 2,000 us`.
    pub async_sessions_opened_ok: u32,
    /// SHM client fast-paint cycles completed without waiting on `200+ ms` Vulkan init.
    pub shm_fast_paints_ok: u32,
    /// GPU format queries cleanly synchronized on background device readiness.
    pub gpu_queries_synchronized_ok: u32,
    /// Failed-card sessions cleanly exiting with status `1`.
    pub failed_card_exit1_ok: u32,
    /// Maximum accepted async Wayland socket open latency (`<= 2,000 us`).
    pub max_wl_socket_open_us: u64,
    /// Rejected SHM-blocked-behind-card-init probes.
    pub shm_blocked_rejects: u32,
    /// Rejected premature GPU format exposure probes.
    pub premature_gpu_format_rejects: u32,
    /// Rejected leaked socket / orphaned init thread probes.
    pub leaked_socket_or_thread_rejects: u32,
    /// Active leaked async sockets remaining (`== 0`).
    pub leaked_async_sockets: u32,
    /// Warm render-server Vulkan instance handoffs verified.
    pub warm_vk_instances_ok: u32,
    /// Last-client close teardowns verified with `0` standby processes remaining.
    pub last_client_teardowns_ok: u32,
    /// Maximum accepted warm `vkCreateInstance` latency (`<= 15,000 us`).
    pub max_warm_vk_instance_us: u64,
    /// Minimum observed cold `vkCreateInstance` baseline (`>= 140,000 us`).
    pub min_cold_vk_instance_us: u64,
    /// Maximum accepted standby RSS in KiB (`<= 32,768 KiB`).
    pub max_standby_rss_kib: u32,
    /// Standby render-server processes remaining at rest (`== 0`).
    pub standby_procs_at_rest: u32,
    /// Rejected warm-instance cold regression probes.
    pub warm_cold_regression_rejects: u32,
    /// Rejected standby RSS overrun probes.
    pub standby_rss_overrun_rejects: u32,
    /// Rejected leaked standby process probes at rest.
    pub leaked_standby_proc_rejects: u32,
    /// Passing expedited RCU + post-workload idle-AP cycles.
    pub post_workload_ap_audits_ok: u32,
    /// Auto-recaptures verified across cmdline upgrades.
    pub auto_recaptures_ok: u32,
    /// Maximum accepted `first_read_us` (`<= 12,000 us`).
    pub max_first_read_us: u64,
    /// Maximum accepted `rcu_mount_wait_us` (`<= 8,000 us`).
    pub max_rcu_mount_wait_us: u64,
    /// Accepted awake idle APs after exit (`== 0`).
    pub awake_idle_aps_after_exit: u32,
    /// Accepted `pstate_ctl` mismatches after exit (`== 0`).
    pub pstate_ctl_mismatch_count: u32,
    /// Rejected stale-cmdline reuse probes.
    pub stale_cmdline_reuse_rejects: u32,
    /// Rejected post-workload awake/spun AP probes.
    pub awake_ap_rejects: u32,
    /// Rejected `P0`-stuck idle thread probes.
    pub p0_stuck_rejects: u32,
    /// Total fail-closed adversarial rejections across Cores 0–2 (`>= 1,200`).
    pub total_invalid_probes_rejected: u64,
    /// True when prefix-safe `append_json_into` preserved prior prefix bytes.
    pub prefix_json_preserved_ok: bool,
    /// True when 160-byte AEAD `CRNVTX38` receipt sealed & verified (cached + cold).
    pub crnvtx38_receipt_ok: bool,
    /// True when 1-bit tamper on `CRNVTX38` receipt was rejected fail-closed.
    pub crnvtx38_tamper_rejected: bool,
    /// VM arena bytes remaining after full teardown (`== 0`).
    pub arena_bytes_after: u64,
}

impl VtxAsyncWlWarmVkIdleApSummary {
    /// Fail-closed verification across every Phase 38 bare-metal invariant.
    pub fn verify(&self) -> bool {
        let apics = [
            self.async_wl_host_apic,
            self.ovmf_warm_vk_host_apic,
            self.rcu_idle_ap_host_apic,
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
        self.vtx_start_wait_parity_ok
            && self.arena_bytes_mid == 0
            && self.all_4_simultaneous
            && distinct_apics
            && self.interactive_vpid != 0
            && self.ovmf_vpid != 0
            && self.interactive_vpid != self.ovmf_vpid
            && self.interactive_ok
            && self.ovmf_ok
            && self.ovmf_pid == 4001
            && self.interactive_p99_us > 0
            && self.interactive_p99_us < VTX_P38_INTERACTIVE_P99_BUDGET_US
            && self.interactive_budget_violations == 0
            && self.async_sessions_opened_ok >= 120
            && self.shm_fast_paints_ok >= 120
            && self.gpu_queries_synchronized_ok >= 120
            && self.failed_card_exit1_ok >= 40
            && self.max_wl_socket_open_us > 0
            && self.max_wl_socket_open_us <= VTX_MAX_WL_SOCKET_OPEN_US
            && self.shm_blocked_rejects >= 80
            && self.premature_gpu_format_rejects >= 80
            && self.leaked_socket_or_thread_rejects >= 80
            && self.leaked_async_sockets == 0
            && self.warm_vk_instances_ok >= 120
            && self.last_client_teardowns_ok >= 80
            && self.max_warm_vk_instance_us > 0
            && self.max_warm_vk_instance_us <= VTX_MAX_WARM_VK_INSTANCE_US
            && self.min_cold_vk_instance_us >= VTX_MIN_COLD_VK_INSTANCE_US
            && self.max_warm_vk_instance_us < self.min_cold_vk_instance_us
            && self.max_standby_rss_kib > 0
            && self.max_standby_rss_kib <= VTX_MAX_STANDBY_RSS_KIB
            && self.standby_procs_at_rest == 0
            && self.warm_cold_regression_rejects >= 80
            && self.standby_rss_overrun_rejects >= 80
            && self.leaked_standby_proc_rejects >= 80
            && self.post_workload_ap_audits_ok >= 160
            && self.auto_recaptures_ok >= 80
            && self.max_first_read_us > 0
            && self.max_first_read_us <= VTX_MAX_FIRST_READ_US
            && self.max_rcu_mount_wait_us > 0
            && self.max_rcu_mount_wait_us <= VTX_MAX_RCU_MOUNT_WAIT_US
            && self.awake_idle_aps_after_exit == 0
            && self.pstate_ctl_mismatch_count == 0
            && self.stale_cmdline_reuse_rejects >= 80
            && self.awake_ap_rejects >= 80
            && self.p0_stuck_rejects >= 80
            && self.total_invalid_probes_rejected >= 1_200
            && self.prefix_json_preserved_ok
            && self.crnvtx38_receipt_ok
            && self.crnvtx38_tamper_rejected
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
        w.push_str(", \"vtx_start_wait_parity_ok\": ")?;
        w.push_bool(self.vtx_start_wait_parity_ok)?;
        w.push_str(", \"arena_bytes_mid\": ")?;
        w.push_u64(self.arena_bytes_mid)?;
        w.push_str(", \"all_4_simultaneous\": ")?;
        w.push_bool(self.all_4_simultaneous)?;
        w.push_str(", \"async_wl_host_apic\": ")?;
        w.push_u64(u64::from(self.async_wl_host_apic))?;
        w.push_str(", \"ovmf_warm_vk_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_warm_vk_host_apic))?;
        w.push_str(", \"rcu_idle_ap_host_apic\": ")?;
        w.push_u64(u64::from(self.rcu_idle_ap_host_apic))?;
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
        w.push_str(", \"async_sessions_opened_ok\": ")?;
        w.push_u64(u64::from(self.async_sessions_opened_ok))?;
        w.push_str(", \"shm_fast_paints_ok\": ")?;
        w.push_u64(u64::from(self.shm_fast_paints_ok))?;
        w.push_str(", \"gpu_queries_synchronized_ok\": ")?;
        w.push_u64(u64::from(self.gpu_queries_synchronized_ok))?;
        w.push_str(", \"failed_card_exit1_ok\": ")?;
        w.push_u64(u64::from(self.failed_card_exit1_ok))?;
        w.push_str(", \"max_wl_socket_open_us\": ")?;
        w.push_u64(self.max_wl_socket_open_us)?;
        w.push_str(", \"shm_blocked_rejects\": ")?;
        w.push_u64(u64::from(self.shm_blocked_rejects))?;
        w.push_str(", \"premature_gpu_format_rejects\": ")?;
        w.push_u64(u64::from(self.premature_gpu_format_rejects))?;
        w.push_str(", \"leaked_socket_or_thread_rejects\": ")?;
        w.push_u64(u64::from(self.leaked_socket_or_thread_rejects))?;
        w.push_str(", \"leaked_async_sockets\": ")?;
        w.push_u64(u64::from(self.leaked_async_sockets))?;
        w.push_str(", \"warm_vk_instances_ok\": ")?;
        w.push_u64(u64::from(self.warm_vk_instances_ok))?;
        w.push_str(", \"last_client_teardowns_ok\": ")?;
        w.push_u64(u64::from(self.last_client_teardowns_ok))?;
        w.push_str(", \"max_warm_vk_instance_us\": ")?;
        w.push_u64(self.max_warm_vk_instance_us)?;
        w.push_str(", \"min_cold_vk_instance_us\": ")?;
        w.push_u64(self.min_cold_vk_instance_us)?;
        w.push_str(", \"max_standby_rss_kib\": ")?;
        w.push_u64(u64::from(self.max_standby_rss_kib))?;
        w.push_str(", \"standby_procs_at_rest\": ")?;
        w.push_u64(u64::from(self.standby_procs_at_rest))?;
        w.push_str(", \"warm_cold_regression_rejects\": ")?;
        w.push_u64(u64::from(self.warm_cold_regression_rejects))?;
        w.push_str(", \"standby_rss_overrun_rejects\": ")?;
        w.push_u64(u64::from(self.standby_rss_overrun_rejects))?;
        w.push_str(", \"leaked_standby_proc_rejects\": ")?;
        w.push_u64(u64::from(self.leaked_standby_proc_rejects))?;
        w.push_str(", \"post_workload_ap_audits_ok\": ")?;
        w.push_u64(u64::from(self.post_workload_ap_audits_ok))?;
        w.push_str(", \"auto_recaptures_ok\": ")?;
        w.push_u64(u64::from(self.auto_recaptures_ok))?;
        w.push_str(", \"max_first_read_us\": ")?;
        w.push_u64(self.max_first_read_us)?;
        w.push_str(", \"max_rcu_mount_wait_us\": ")?;
        w.push_u64(self.max_rcu_mount_wait_us)?;
        w.push_str(", \"awake_idle_aps_after_exit\": ")?;
        w.push_u64(u64::from(self.awake_idle_aps_after_exit))?;
        w.push_str(", \"pstate_ctl_mismatch_count\": ")?;
        w.push_u64(u64::from(self.pstate_ctl_mismatch_count))?;
        w.push_str(", \"stale_cmdline_reuse_rejects\": ")?;
        w.push_u64(u64::from(self.stale_cmdline_reuse_rejects))?;
        w.push_str(", \"awake_ap_rejects\": ")?;
        w.push_u64(u64::from(self.awake_ap_rejects))?;
        w.push_str(", \"p0_stuck_rejects\": ")?;
        w.push_u64(u64::from(self.p0_stuck_rejects))?;
        w.push_str(", \"total_invalid_probes_rejected\": ")?;
        w.push_u64(self.total_invalid_probes_rejected)?;
        w.push_str(", \"prefix_json_preserved_ok\": ")?;
        w.push_bool(self.prefix_json_preserved_ok)?;
        w.push_str(", \"crnvtx38_receipt_ok\": ")?;
        w.push_bool(self.crnvtx38_receipt_ok)?;
        w.push_str(", \"crnvtx38_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx38_tamper_rejected)?;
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
