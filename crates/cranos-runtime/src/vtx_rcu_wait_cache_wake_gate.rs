//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 36 runtime:
//! - **Guest Startup Coalesced Idle-Wait Classification & RCU Mount Grace-Period Gate**
//!   ([`VtxRcuCoalescedWaitGate`]): coalesces `< 500 us` inter-wait work gaps so long guest
//!   stalls cannot hide behind fragmented micro-intervals, distinguishes `<= 15 ms` expedited RCU
//!   mount waits from unexpedited `> 30 ms` / `>= 50 ms` timer or interrupt stalls, and bounds
//!   total coalesced idle wait per warm launch (`<= 80 ms`, `0` steady-state allocs).
//! - **Container Fontconfig & Icon Cache Pre-Build Verification Gate**
//!   ([`VtxContainerFontIconCacheGate`]): enforces pre-built fresh fontconfig & icon caches,
//!   bounded container font count (`<= 128` fonts, rejecting host `75dpi` leakage `> 256`), and
//!   bounded font-scan latency (`<= 15,000 us`, rejecting `> 25 ms` uncached scan spikes, `0` allocs).
//! - **Resident Service-VM Tickless Idle Wakeup Budget Gate**
//!   ([`VtxResidentServiceTicklessGate`]): enforces tickless idle bounds on resident
//!   `gpu-service` and `storage-service` APs (`<= 15 Hz` / `<= 900` wakes per 60 s, CC6 deep-sleep
//!   residency `>= 99.0%`, `pstate_ctl == P2` + `cpb_dis == true`, `0` unretired periodic timers,
//!   rejecting `>= 50 Hz` / `67 Hz` polling storms, `0` allocs).
//! - **`CRNVTX36` Authenticated Telemetry Receipt** ([`CrnVtx36ReceiptSealer`]) & fail-closed
//!   [`VtxRcuWaitCacheWakeSummary`] with cached AES-256-GCM schedule, clearing `write_json_into`,
//!   and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;
use crate::vtx_vr_zygote_dual_workload::VTX_XR_120HZ_BUDGET_US;

// ============================================================================
// Phase 36 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 36 telemetry receipts (`"CRNVTX36"`).
pub const CRNVTX36_MAGIC: [u8; 8] = *b"CRNVTX36";
/// Wire format version for `CRNVTX36` receipts.
pub const CRNVTX36_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX36` telemetry receipt (`160 B`).
pub const CRNVTX36_RECEIPT_BYTES: usize = 160;

/// Inter-wait work gap threshold (`< 500 us`) that coalesces adjacent idle waits into one stall.
pub const VTX_COALESCE_INTER_WAIT_US: u64 = 500;
/// Maximum permitted expedited RCU mount wait (`15,000 us`).
pub const VTX_MAX_EXPEDITED_RCU_MOUNT_WAIT_US: u64 = 15_000;
/// Unexpedited grace-period / timer-stall rejection threshold (`30,000 us`).
pub const VTX_UNEXPEDITED_MOUNT_REJECT_US: u64 = 30_000;
/// Maximum total coalesced idle wait permitted during one warm guest launch (`80,000 us`).
pub const VTX_MAX_TOTAL_COALESCED_IDLE_WAIT_US: u64 = 80_000;

/// Maximum permitted container font count (`128`; host `75dpi` bloat `>= 512` is rejected).
pub const VTX_MAX_CONTAINER_FONT_COUNT: u32 = 128;
/// Host font-tree leakage threshold (`> 256` fonts).
pub const VTX_HOST_FONT_LEAK_THRESHOLD: u32 = 256;
/// Maximum permitted pre-built container font-scan latency (`15,000 us`).
pub const VTX_MAX_FONT_SCAN_US: u64 = 15_000;
/// Uncached font-scan spike threshold (`25,000 us`).
pub const VTX_UNCACHED_SCAN_SPIKE_US: u64 = 25_000;

/// Standard idle wakeup audit window in seconds (`60 s`).
pub const VTX_IDLE_AUDIT_WINDOW_SECS: u32 = 60;
/// Maximum permitted resident service AP idle wakeup rate (`15 Hz`, `<= 900` wakes / 60 s).
pub const VTX_MAX_RESIDENT_WAKE_HZ: u32 = 15;
/// Maximum permitted resident service AP idle wakeup rate in tenths of Hz (`150` = `15.0 Hz`).
pub const VTX_MAX_RESIDENT_WAKE_HZ_TENTHS: u32 = 150;
/// Maximum permitted wakeups in a 60-second idle window (`900`).
pub const VTX_MAX_RESIDENT_WAKES_PER_60S: u32 = 900;
/// Polling-storm rate threshold (`50 Hz`; catches `67 Hz` periodic tick leaks).
pub const VTX_POLL_STORM_HZ_THRESHOLD: u32 = 50;
/// Minimum required CC6 deep-sleep residency in basis points (`9,900` = `99.00%`).
pub const VTX_MIN_CC6_RESIDENCY_BPS: u32 = 9_900;
/// Required idle P-state (`P2`) on resident service APs.
pub const VTX_RESIDENT_IDLE_PSTATE_P2: u8 = 2;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

// ============================================================================
// Part 1: Coalesced Idle-Wait Classification & RCU Mount Grace-Period Gate
// ============================================================================

/// Attributed wake cause for a guest startup idle-wait interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitWakeCause {
    /// Expedited RCU mount grace-period wait (`<= 15 ms` when expedited).
    ExpeditedRcuMount,
    /// Timer or interrupt wakeup (`<= 30 ms` coalesced; catches `>= 50 ms` unexpedited stalls).
    TimerOrInterrupt,
    /// Backing storage completion wait.
    VirtioBlkCompletion,
    /// Missing wake-cause attribution (rejected fail-closed).
    MissingAttribution,
}

/// One measured idle-wait segment within a warm guest startup trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleWaitSegment {
    /// Launch identifier (must match active launch).
    pub launch_id: u32,
    /// Duration of this idle wait in microseconds (non-zero).
    pub idle_us: u64,
    /// Inter-wait work duration since previous idle wait (`< 500 us` forces coalescing).
    pub gap_since_prev_us: u64,
    /// Attributed wakeup cause.
    pub wake_cause: WaitWakeCause,
    /// Whether expedited RCU grace periods (`rcupdate.rcu_expedited=1`) are active.
    pub expedited_rcu_enabled: bool,
    /// True if caller attempts to claim fragmented micro-waits should NOT coalesce (rejected!).
    pub claimed_fragmented_ok: bool,
}

/// Fail-closed error returned by [`VtxRcuCoalescedWaitGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RcuWaitError {
    /// Invalid launch ID, zero wait duration, or no active launch.
    InvalidParams,
    /// Segment lacks wake-cause attribution.
    MissingWakeCauseAttribution,
    /// Caller attempted to hide a stall via `< 500 us` uncoalesced fragmentation bypass.
    FragmentationBypassForbidden,
    /// Unexpedited RCU mount grace-period stall or `> 30 ms` coalesced timer/interrupt stall.
    UnexpeditedMountGracePeriodStall,
    /// Total coalesced idle wait for the warm launch exceeded `80 ms`.
    TotalCoalescedIdleWaitExceeded,
}

/// Coalesces `< 500 us` inter-wait gaps during guest startup and enforces expedited RCU mount
/// grace-period and `<= 80 ms` total coalesced idle-wait budgets (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxRcuCoalescedWaitGate {
    active_launch_id: u32,
    launch_has_segment: bool,
    current_coalesced_us: u64,
    launch_total_coalesced_us: u64,
    /// Warm launches completed within all coalesced idle-wait & RCU grace-period budgets.
    pub launches_verified_ok: u32,
    /// Individual wait segments verified cleanly.
    pub coalesced_segments_ok: u64,
    /// Count of adjacent `< 500 us` micro-waits properly coalesced into one stall window.
    pub coalesced_merges_ok: u64,
    /// Maximum observed coalesced stall duration across accepted launches (microseconds).
    pub max_coalesced_stall_us: u64,
    /// Maximum total coalesced idle wait observed across accepted launches (`<= 80,000 us`).
    pub max_launch_total_idle_wait_us: u64,
    /// Count of rejected uncoalesced fragmentation bypass attempts.
    pub fragmentation_bypass_rejects: u32,
    /// Count of rejected unexpedited RCU mount / `> 30 ms` coalesced stall probes.
    pub unexpedited_rcu_stall_rejects: u32,
    /// Count of rejected missing wake-cause attribution probes.
    pub missing_attribution_rejects: u32,
    /// Count of rejected `> 80 ms` total coalesced idle-wait budget breaches.
    pub total_idle_budget_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxRcuCoalescedWaitGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxRcuCoalescedWaitGate {
    /// Creates an empty zero-allocation coalesced idle-wait & RCU mount gate.
    pub fn new() -> Self {
        Self {
            active_launch_id: 0,
            launch_has_segment: false,
            current_coalesced_us: 0,
            launch_total_coalesced_us: 0,
            launches_verified_ok: 0,
            coalesced_segments_ok: 0,
            coalesced_merges_ok: 0,
            max_coalesced_stall_us: 0,
            max_launch_total_idle_wait_us: 0,
            fragmentation_bypass_rejects: 0,
            unexpedited_rcu_stall_rejects: 0,
            missing_attribution_rejects: 0,
            total_idle_budget_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Returns `1` while a warm launch trace is open, `0` when all launches are cleanly closed.
    #[inline]
    pub fn active_open_launches(&self) -> u32 {
        u32::from(self.active_launch_id != 0)
    }

    /// Opens a warm launch trace for `launch_id`.
    pub fn begin_launch(&mut self, launch_id: u32) -> Result<(), RcuWaitError> {
        if launch_id == 0 || self.active_launch_id != 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuWaitError::InvalidParams);
        }
        self.active_launch_id = launch_id;
        self.launch_has_segment = false;
        self.current_coalesced_us = 0;
        self.launch_total_coalesced_us = 0;
        Ok(())
    }

    /// Records one idle-wait segment, coalescing `< 500 us` inter-wait gaps and enforcing
    /// expedited RCU mount (`<= 15 ms`), unexpedited stall (`<= 30 ms`), and launch total (`<= 80 ms`) bounds.
    pub fn record_wait_segment(&mut self, seg: IdleWaitSegment) -> Result<u64, RcuWaitError> {
        if seg.launch_id == 0 || seg.launch_id != self.active_launch_id || seg.idle_us == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuWaitError::InvalidParams);
        }
        if seg.wake_cause == WaitWakeCause::MissingAttribution {
            self.missing_attribution_rejects = self.missing_attribution_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuWaitError::MissingWakeCauseAttribution);
        }

        let is_coalesced =
            self.launch_has_segment && seg.gap_since_prev_us < VTX_COALESCE_INTER_WAIT_US;
        if is_coalesced && seg.claimed_fragmented_ok {
            self.fragmentation_bypass_rejects = self.fragmentation_bypass_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuWaitError::FragmentationBypassForbidden);
        }

        let new_run = if is_coalesced {
            self.current_coalesced_us.saturating_add(seg.idle_us)
        } else {
            seg.idle_us
        };

        match seg.wake_cause {
            WaitWakeCause::ExpeditedRcuMount => {
                if !seg.expedited_rcu_enabled || new_run > VTX_MAX_EXPEDITED_RCU_MOUNT_WAIT_US {
                    self.unexpedited_rcu_stall_rejects =
                        self.unexpedited_rcu_stall_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(RcuWaitError::UnexpeditedMountGracePeriodStall);
                }
            }
            WaitWakeCause::TimerOrInterrupt | WaitWakeCause::VirtioBlkCompletion => {
                if new_run > VTX_UNEXPEDITED_MOUNT_REJECT_US {
                    self.unexpedited_rcu_stall_rejects =
                        self.unexpedited_rcu_stall_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(RcuWaitError::UnexpeditedMountGracePeriodStall);
                }
            }
            WaitWakeCause::MissingAttribution => unreachable!(),
        }

        let new_total = self.launch_total_coalesced_us.saturating_add(seg.idle_us);
        if new_total > VTX_MAX_TOTAL_COALESCED_IDLE_WAIT_US {
            self.total_idle_budget_rejects = self.total_idle_budget_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuWaitError::TotalCoalescedIdleWaitExceeded);
        }

        self.launch_has_segment = true;
        self.current_coalesced_us = new_run;
        self.launch_total_coalesced_us = new_total;
        self.coalesced_segments_ok = self.coalesced_segments_ok.saturating_add(1);
        if is_coalesced {
            self.coalesced_merges_ok = self.coalesced_merges_ok.saturating_add(1);
        }
        if new_run > self.max_coalesced_stall_us {
            self.max_coalesced_stall_us = new_run;
        }
        Ok(new_run)
    }

    /// Finalizes the active warm launch trace and updates the high-water total wait mark.
    pub fn finish_launch(&mut self) -> Result<u64, RcuWaitError> {
        if self.active_launch_id == 0 || !self.launch_has_segment {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(RcuWaitError::InvalidParams);
        }
        let total = self.launch_total_coalesced_us;
        self.active_launch_id = 0;
        self.launch_has_segment = false;
        self.current_coalesced_us = 0;
        self.launch_total_coalesced_us = 0;
        self.launches_verified_ok = self.launches_verified_ok.saturating_add(1);
        if total > self.max_launch_total_idle_wait_us {
            self.max_launch_total_idle_wait_us = total;
        }
        Ok(total)
    }

    /// Clearing zero-allocation JSON writer for coalesced RCU wait gate status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"launches\":")?;
        w.push_u64(u64::from(self.launches_verified_ok))?;
        w.push_str(",\"merges\":")?;
        w.push_u64(self.coalesced_merges_ok)?;
        w.push_str(",\"max_stall_us\":")?;
        w.push_u64(self.max_coalesced_stall_us)?;
        w.push_str(",\"max_total_us\":")?;
        w.push_u64(self.max_launch_total_idle_wait_us)?;
        w.push_str(",\"open\":")?;
        w.push_u64(u64::from(self.active_open_launches()))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 2: Container Fontconfig & Icon Cache Pre-Build Verification Gate
// ============================================================================

/// Pre-built container fontconfig & icon cache audit sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContainerCacheAudit {
    /// Container identifier (non-zero).
    pub container_id: u32,
    /// Number of visible fonts in the container font tree (`<= 128`).
    pub font_count: u32,
    /// True if pre-built fontconfig binary cache exists inside the container image.
    pub fontconfig_cache_present: bool,
    /// True if fontconfig cache timestamps/checksums match the container font directory.
    pub fontconfig_cache_fresh: bool,
    /// True if pre-built desktop icon theme cache exists.
    pub icon_cache_present: bool,
    /// True if desktop icon cache matches installed icon themes.
    pub icon_cache_fresh: bool,
    /// True if host legacy font directories (e.g. `75dpi`) leaked into the container.
    pub host_75dpi_tree_leaked: bool,
    /// Measured container font-scan startup latency in microseconds (`<= 15,000 us`).
    pub font_scan_us: u64,
}

/// Fail-closed error returned by [`VtxContainerFontIconCacheGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontIconCacheError {
    /// Zero container ID, zero font count, or zero scan time.
    InvalidParams,
    /// Fontconfig cache is missing or stale.
    FontCacheMissingOrStale,
    /// Desktop icon cache is missing or stale.
    IconCacheMissingOrStale,
    /// Host font-tree leakage (`host_75dpi_tree_leaked` or `font_count > 128`).
    HostFontTreeLeakage,
    /// Uncached font-scan latency spike (`> 15,000 us`).
    UncachedFontScanSpike,
}

/// Verifies pre-built container fontconfig & icon caches, bounded font counts (`<= 128`),
/// and fast `<= 15 ms` font-scan startup latency (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxContainerFontIconCacheGate {
    /// Container launches verified with fresh pre-built fontconfig + icon caches.
    pub cached_starts_verified_ok: u32,
    /// Maximum accepted container font count (`<= 128`).
    pub max_font_count_accepted: u32,
    /// Maximum accepted font-scan latency in microseconds (`<= 15,000 us`).
    pub max_font_scan_us: u64,
    /// Count of rejected missing or stale fontconfig caches.
    pub stale_font_cache_rejects: u32,
    /// Count of rejected missing or stale icon caches.
    pub missing_icon_cache_rejects: u32,
    /// Count of rejected host `75dpi` / `> 128` font-tree leakage probes.
    pub host_font_leak_rejects: u32,
    /// Count of rejected slow uncached font-scan spikes (`> 15 ms` / `> 25 ms`).
    pub scan_spike_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxContainerFontIconCacheGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxContainerFontIconCacheGate {
    /// Creates an empty zero-allocation container fontconfig & icon cache gate.
    pub fn new() -> Self {
        Self {
            cached_starts_verified_ok: 0,
            max_font_count_accepted: 0,
            max_font_scan_us: 0,
            stale_font_cache_rejects: 0,
            missing_icon_cache_rejects: 0,
            host_font_leak_rejects: 0,
            scan_spike_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one container start's fontconfig & icon caches, returning `font_scan_us` on success.
    pub fn audit_container_caches(
        &mut self,
        audit: ContainerCacheAudit,
    ) -> Result<u64, FontIconCacheError> {
        if audit.container_id == 0 || audit.font_count == 0 || audit.font_scan_us == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(FontIconCacheError::InvalidParams);
        }
        if !audit.fontconfig_cache_present || !audit.fontconfig_cache_fresh {
            self.stale_font_cache_rejects = self.stale_font_cache_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(FontIconCacheError::FontCacheMissingOrStale);
        }
        if !audit.icon_cache_present || !audit.icon_cache_fresh {
            self.missing_icon_cache_rejects = self.missing_icon_cache_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(FontIconCacheError::IconCacheMissingOrStale);
        }
        if audit.host_75dpi_tree_leaked || audit.font_count > VTX_MAX_CONTAINER_FONT_COUNT {
            self.host_font_leak_rejects = self.host_font_leak_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(FontIconCacheError::HostFontTreeLeakage);
        }
        if audit.font_scan_us > VTX_MAX_FONT_SCAN_US {
            self.scan_spike_rejects = self.scan_spike_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(FontIconCacheError::UncachedFontScanSpike);
        }
        self.cached_starts_verified_ok = self.cached_starts_verified_ok.saturating_add(1);
        if audit.font_count > self.max_font_count_accepted {
            self.max_font_count_accepted = audit.font_count;
        }
        if audit.font_scan_us > self.max_font_scan_us {
            self.max_font_scan_us = audit.font_scan_us;
        }
        Ok(audit.font_scan_us)
    }

    /// Clearing zero-allocation JSON writer for container font/icon cache status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"cached_ok\":")?;
        w.push_u64(u64::from(self.cached_starts_verified_ok))?;
        w.push_str(",\"max_fonts\":")?;
        w.push_u64(u64::from(self.max_font_count_accepted))?;
        w.push_str(",\"max_scan_us\":")?;
        w.push_u64(self.max_font_scan_us)?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 3: Resident Service-VM Tickless Idle Wakeup Budget Gate
// ============================================================================

/// Resident system service VM role audited for tickless idle discipline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentServiceRole {
    /// Dedicated GPU service VM AP.
    GpuService,
    /// Dedicated storage service VM AP.
    StorageService,
}

/// Idle wakeup rate, CC6 residency, and P-state telemetry sample for a resident service AP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentApIdleSample {
    /// Physical APIC/worker ID (non-zero).
    pub ap_id: u16,
    /// Resident service VM role (`gpu-service` or `storage-service`).
    pub role: ResidentServiceRole,
    /// Audit window duration in seconds (typically `60`).
    pub window_secs: u32,
    /// Total wakeups observed in `window_secs` (`<= 15 Hz`, i.e. `<= 900` per 60 s).
    pub wakeups_in_window: u32,
    /// CC6 deep-sleep residency in basis points (`9,900..=10,000` -> `99.00%..=100.00%`).
    pub cc6_residency_bps: u32,
    /// Observed hardware `pstate_ctl` (must be `P2`).
    pub pstate_ctl: u8,
    /// Observed Core Performance Boost disable bit (must be `true`).
    pub cpb_dis: bool,
    /// Count of unretired periodic polling timers still armed at idle (must be `0`).
    pub unretired_periodic_timers: u32,
}

/// Fail-closed error returned by [`VtxResidentServiceTicklessGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentTicklessError {
    /// Zero AP ID, zero audit window, or residency > 10,000 bps.
    InvalidParams,
    /// Wakeup rate exceeded `15 Hz` (catches `>= 50 Hz` / `67 Hz` polling storms).
    IdleWakeupRateExceeded,
    /// CC6 deep-sleep residency fell below `99.00%` (`< 9,900` bps).
    Cc6ResidencyBelowBudget,
    /// Stale `P0`/`P1` control bits or boost still enabled on idle resident AP.
    StalePstateOrBoost,
    /// Unretired periodic timer still armed on idle resident AP.
    UnretiredPeriodicTimer,
}

/// Enforces tickless idle discipline (`<= 15 Hz` wakeups, `>= 99.0%` CC6 residency, `P2` +
/// `cpb_dis = true`, `0` unretired timers) across resident `gpu-service` and `storage-service` APs
/// (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxResidentServiceTicklessGate {
    /// Passing idle audits for `gpu-service` APs.
    pub gpu_service_audits_ok: u32,
    /// Passing idle audits for `storage-service` APs.
    pub storage_service_audits_ok: u32,
    /// Maximum accepted wakeup rate in tenths of Hz (`<= 150` = `15.0 Hz`).
    pub max_resident_wake_hz_tenths: u32,
    /// Minimum accepted CC6 residency in basis points (`>= 9,900` = `99.00%`).
    pub min_cc6_residency_bps: u32,
    /// Count of rejected `> 15 Hz` / `>= 50 Hz` (`67 Hz`) polling-storm probes.
    pub poll_storm_rejects: u32,
    /// Count of rejected `< 99.0%` CC6 residency drop probes.
    pub residency_drop_rejects: u32,
    /// Count of rejected stale `P0`/`P1` / boost probes.
    pub stale_pstate_rejects: u32,
    /// Count of rejected unretired periodic timer probes.
    pub unretired_timer_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxResidentServiceTicklessGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxResidentServiceTicklessGate {
    /// Creates an empty zero-allocation resident service tickless idle gate.
    pub fn new() -> Self {
        Self {
            gpu_service_audits_ok: 0,
            storage_service_audits_ok: 0,
            max_resident_wake_hz_tenths: 0,
            min_cc6_residency_bps: 10_000,
            poll_storm_rejects: 0,
            residency_drop_rejects: 0,
            stale_pstate_rejects: 0,
            unretired_timer_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one resident service AP idle window, returning wakeup rate in tenths of Hz on pass.
    pub fn audit_resident_idle(
        &mut self,
        sample: ResidentApIdleSample,
    ) -> Result<u32, ResidentTicklessError> {
        if sample.ap_id == 0 || sample.window_secs == 0 || sample.cc6_residency_bps > 10_000 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ResidentTicklessError::InvalidParams);
        }
        if sample.unretired_periodic_timers != 0 {
            self.unretired_timer_rejects = self.unretired_timer_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ResidentTicklessError::UnretiredPeriodicTimer);
        }
        let max_allowed_wakes =
            u64::from(sample.window_secs).saturating_mul(u64::from(VTX_MAX_RESIDENT_WAKE_HZ));
        if u64::from(sample.wakeups_in_window) > max_allowed_wakes {
            self.poll_storm_rejects = self.poll_storm_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ResidentTicklessError::IdleWakeupRateExceeded);
        }
        if sample.cc6_residency_bps < VTX_MIN_CC6_RESIDENCY_BPS {
            self.residency_drop_rejects = self.residency_drop_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ResidentTicklessError::Cc6ResidencyBelowBudget);
        }
        if sample.pstate_ctl != VTX_RESIDENT_IDLE_PSTATE_P2 || !sample.cpb_dis {
            self.stale_pstate_rejects = self.stale_pstate_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(ResidentTicklessError::StalePstateOrBoost);
        }
        let rate_tenths =
            ((u64::from(sample.wakeups_in_window) * 10) + u64::from(sample.window_secs) - 1)
                / u64::from(sample.window_secs);
        let rate_tenths_u32 = u32::try_from(rate_tenths).unwrap_or(u32::MAX);
        match sample.role {
            ResidentServiceRole::GpuService => {
                self.gpu_service_audits_ok = self.gpu_service_audits_ok.saturating_add(1);
            }
            ResidentServiceRole::StorageService => {
                self.storage_service_audits_ok = self.storage_service_audits_ok.saturating_add(1);
            }
        }
        if rate_tenths_u32 > self.max_resident_wake_hz_tenths {
            self.max_resident_wake_hz_tenths = rate_tenths_u32;
        }
        if sample.cc6_residency_bps < self.min_cc6_residency_bps {
            self.min_cc6_residency_bps = sample.cc6_residency_bps;
        }
        Ok(rate_tenths_u32)
    }

    /// Clearing zero-allocation JSON writer for resident service tickless idle status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"gpu_ok\":")?;
        w.push_u64(u64::from(self.gpu_service_audits_ok))?;
        w.push_str(",\"stor_ok\":")?;
        w.push_u64(u64::from(self.storage_service_audits_ok))?;
        w.push_str(",\"max_hz_x10\":")?;
        w.push_u64(u64::from(self.max_resident_wake_hz_tenths))?;
        w.push_str(",\"min_cc6_bps\":")?;
        w.push_u64(u64::from(self.min_cc6_residency_bps))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 4: `CRNVTX36` AEAD Receipt Sealer (160 B, Cached AES-256-GCM, 0 Allocs)
// ============================================================================

/// Telemetry payload sealed inside one 160-byte `CRNVTX36` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx36Telemetry {
    /// True when all 4 physical Intel cores passed the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// True when expedited RCU mount & `< 500 us` wait coalescing verified cleanly.
    pub rcu_coalescing_verified: bool,
    /// True when prefix-safe `append_json_into` preserved prior bytes intact.
    pub prefix_json_preserved_ok: bool,
    /// True when resident `gpu-service` & `storage-service` APs stayed tickless (`<= 15 Hz`, `>= 99%` CC6).
    pub tickless_resident_verified: bool,
    /// Warm launches verified within coalesced idle-wait & RCU grace-period budgets.
    pub launches_verified_ok: u32,
    /// Maximum coalesced stall observed in microseconds.
    pub max_coalesced_stall_us: u32,
    /// Maximum total coalesced launch idle wait in microseconds (`<= 80,000 us`).
    pub max_launch_total_idle_wait_us: u32,
    /// Container starts verified with fresh pre-built fontconfig + icon caches.
    pub cached_starts_verified_ok: u32,
    /// Maximum accepted container font count (`<= 128`).
    pub max_font_count_accepted: u32,
    /// Maximum accepted container font-scan latency (`<= 15,000 us`).
    pub max_font_scan_us: u32,
    /// Passing `gpu-service` idle audits.
    pub gpu_service_audits_ok: u32,
    /// Passing `storage-service` idle audits.
    pub storage_service_audits_ok: u32,
    /// Maximum accepted resident AP wakeup rate in tenths of Hz (`<= 150`).
    pub max_resident_wake_hz_tenths: u32,
    /// Minimum accepted CC6 deep-sleep residency in basis points (`>= 9,900`).
    pub min_cc6_residency_bps: u32,
    /// Real Linux 6.18.65 interactive p99 latency on Core 3 (`< 8,333 us`).
    pub interactive_p99_us: u64,
    /// Total fail-closed adversarial rejections across Cores 0–2.
    pub total_invalid_probes_rejected: u64,
    /// SHA-256 digest of the Linux Zygote workload.
    pub workload_sha256: [u8; 32],
    /// Lower 16 bytes of the OVMF Zygote digest.
    pub peer_digest_lo: [u8; 16],
}

/// Fail-closed error returned by [`CrnVtx36ReceiptSealer`] and [`verify_crnvtx36_receipt_noalloc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt36Error {
    /// All-zero encryption key rejected.
    InvalidKey,
    /// Caller buffer does not match `CRNVTX36_RECEIPT_BYTES` (`160 B`).
    InvalidBufferLen,
    /// Nonce counter reached saturation.
    NonceExhausted,
    /// Missing or mismatched `"CRNVTX36"` magic header.
    BadMagic,
    /// Unsupported wire version.
    UnsupportedVersion,
    /// AEAD authentication tag verification failed.
    AuthFailed,
    /// Inner CRC32 or reserved-field check failed after decryption.
    CorruptPayload,
}

/// Cached AES-256-GCM sealer & verifier for 160-byte `CRNVTX36` receipts (`0` steady-state allocs).
pub struct CrnVtx36ReceiptSealer {
    cipher: Aes256Gcm,
    nonce_seq: u64,
}

impl CrnVtx36ReceiptSealer {
    /// Initializes a cached AES-256-GCM receipt sealer, rejecting an all-zero key.
    pub fn new(key: [u8; 32]) -> Result<Self, Receipt36Error> {
        if is_all_zero(&key) {
            return Err(Receipt36Error::InvalidKey);
        }
        Ok(Self {
            cipher: Aes256Gcm::new_from_slice(&key).map_err(|_| Receipt36Error::InvalidKey)?,
            nonce_seq: 1,
        })
    }

    /// Seals `telem` into a 160-byte AEAD `CRNVTX36` receipt in place (`0` allocs).
    pub fn encode_receipt_into(
        &mut self,
        telem: &CrnVtx36Telemetry,
        out: &mut [u8],
    ) -> Result<usize, Receipt36Error> {
        if out.len() != CRNVTX36_RECEIPT_BYTES {
            return Err(Receipt36Error::InvalidBufferLen);
        }
        let seq = self.nonce_seq;
        self.nonce_seq = seq.checked_add(1).ok_or(Receipt36Error::NonceExhausted)?;

        out[0..8].copy_from_slice(&CRNVTX36_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX36_VERSION.to_le_bytes());
        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[0..8].copy_from_slice(&seq.to_le_bytes());
        nonce_bytes[8..12].copy_from_slice(b"VX36");
        out[12..24].copy_from_slice(&nonce_bytes);

        let mut plain = [0u8; 120];
        pack_telemetry(telem, &mut plain);
        let mut aad = [0u8; 24];
        aad.copy_from_slice(&out[0..24]);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let tag = self
            .cipher
            .encrypt_in_place_detached(nonce, &aad, &mut plain)
            .map_err(|_| Receipt36Error::AuthFailed)?;
        out[24..144].copy_from_slice(&plain);
        out[144..160].copy_from_slice(tag.as_slice());
        Ok(CRNVTX36_RECEIPT_BYTES)
    }

    /// Authenticates and decodes a 160-byte `CRNVTX36` receipt using the cached schedule (`0` allocs).
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx36Telemetry, Receipt36Error> {
        verify_with_cipher(&self.cipher, receipt)
    }
}

/// One-shot cold verification of a 160-byte `CRNVTX36` AEAD receipt (`0` allocs).
pub fn verify_crnvtx36_receipt_noalloc(
    key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx36Telemetry, Receipt36Error> {
    if is_all_zero(key) {
        return Err(Receipt36Error::InvalidKey);
    }
    let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| Receipt36Error::InvalidKey)?;
    verify_with_cipher(&cipher, receipt)
}

fn pack_telemetry(t: &CrnVtx36Telemetry, plain: &mut [u8; 120]) {
    let flags = u8::from(t.all_4_simultaneous)
        | (u8::from(t.rcu_coalescing_verified) << 1)
        | (u8::from(t.prefix_json_preserved_ok) << 2)
        | (u8::from(t.tickless_resident_verified) << 3);
    plain[0] = flags;
    plain[1..4].fill(0);
    plain[4..8].copy_from_slice(&t.launches_verified_ok.to_le_bytes());
    plain[8..12].copy_from_slice(&t.max_coalesced_stall_us.to_le_bytes());
    plain[12..16].copy_from_slice(&t.max_launch_total_idle_wait_us.to_le_bytes());
    plain[16..20].copy_from_slice(&t.cached_starts_verified_ok.to_le_bytes());
    plain[20..24].copy_from_slice(&t.max_font_count_accepted.to_le_bytes());
    plain[24..28].copy_from_slice(&t.max_font_scan_us.to_le_bytes());
    plain[28..32].copy_from_slice(&t.gpu_service_audits_ok.to_le_bytes());
    plain[32..36].copy_from_slice(&t.storage_service_audits_ok.to_le_bytes());
    plain[36..40].copy_from_slice(&t.max_resident_wake_hz_tenths.to_le_bytes());
    plain[40..44].copy_from_slice(&t.min_cc6_residency_bps.to_le_bytes());
    plain[44..48].fill(0);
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
) -> Result<CrnVtx36Telemetry, Receipt36Error> {
    if receipt.len() != CRNVTX36_RECEIPT_BYTES {
        return Err(Receipt36Error::InvalidBufferLen);
    }
    if receipt[0..8] != CRNVTX36_MAGIC {
        return Err(Receipt36Error::BadMagic);
    }
    let ver = u32::from_le_bytes([receipt[8], receipt[9], receipt[10], receipt[11]]);
    if ver != CRNVTX36_VERSION {
        return Err(Receipt36Error::UnsupportedVersion);
    }
    let nonce = Nonce::from_slice(&receipt[12..24]);
    let tag = Tag::from_slice(&receipt[144..160]);
    let mut plain = [0u8; 120];
    plain.copy_from_slice(&receipt[24..144]);
    cipher
        .decrypt_in_place_detached(nonce, &receipt[0..24], &mut plain, tag)
        .map_err(|_| Receipt36Error::AuthFailed)?;

    if plain[1..4] != [0u8; 3]
        || (plain[0] & !0x0F) != 0
        || plain[44..48] != [0u8; 4]
        || plain[112..116] != [0u8; 4]
    {
        return Err(Receipt36Error::CorruptPayload);
    }
    let stored_crc = u32::from_le_bytes([plain[116], plain[117], plain[118], plain[119]]);
    if stored_crc != crc32_ieee_fast(&plain[0..116]) {
        return Err(Receipt36Error::CorruptPayload);
    }
    let mut workload_sha256 = [0u8; 32];
    workload_sha256.copy_from_slice(&plain[64..96]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&plain[96..112]);
    let flags = plain[0];
    Ok(CrnVtx36Telemetry {
        all_4_simultaneous: (flags & 1) != 0,
        rcu_coalescing_verified: (flags & 2) != 0,
        prefix_json_preserved_ok: (flags & 4) != 0,
        tickless_resident_verified: (flags & 8) != 0,
        launches_verified_ok: u32::from_le_bytes([plain[4], plain[5], plain[6], plain[7]]),
        max_coalesced_stall_us: u32::from_le_bytes([plain[8], plain[9], plain[10], plain[11]]),
        max_launch_total_idle_wait_us: u32::from_le_bytes([
            plain[12], plain[13], plain[14], plain[15],
        ]),
        cached_starts_verified_ok: u32::from_le_bytes([plain[16], plain[17], plain[18], plain[19]]),
        max_font_count_accepted: u32::from_le_bytes([plain[20], plain[21], plain[22], plain[23]]),
        max_font_scan_us: u32::from_le_bytes([plain[24], plain[25], plain[26], plain[27]]),
        gpu_service_audits_ok: u32::from_le_bytes([plain[28], plain[29], plain[30], plain[31]]),
        storage_service_audits_ok: u32::from_le_bytes([plain[32], plain[33], plain[34], plain[35]]),
        max_resident_wake_hz_tenths: u32::from_le_bytes([
            plain[36], plain[37], plain[38], plain[39],
        ]),
        min_cc6_residency_bps: u32::from_le_bytes([plain[40], plain[41], plain[42], plain[43]]),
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
// Part 5: End-to-End Phase 36 Summary & Prefix-Safe Zero-Alloc JSON Serializer
// ============================================================================

/// Fail-closed 4-core simultaneous Phase 36 summary (`CRNVTX36`, Probe #35).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxRcuWaitCacheWakeSummary {
    /// True if embedded real Linux 6.18.65 `bzImage` booted in Stage 1.
    pub real_linux_present: bool,
    /// True if embedded unmodified 4 MiB EDK2 `OVMF.4m.fd` booted in Stage 1.
    pub ovmf_present: bool,
    /// VM arena bytes after Stage 1 teardown (`== 0`).
    pub arena_bytes_mid: u64,
    /// True when all 4 physical Intel cores entered the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// Physical LAPIC ID executing Core 0 coalesced RCU mount wait gate.
    pub rcu_wait_host_apic: u32,
    /// Physical LAPIC ID executing Core 1 OVMF + fontconfig/icon cache gate.
    pub ovmf_cache_host_apic: u32,
    /// Physical LAPIC ID executing Core 2 resident service tickless wakeup gate.
    pub tickless_host_apic: u32,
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
    /// Measured 120 Hz interactive p99 latency in microseconds (`< 8,333 us`).
    pub interactive_p99_us: u64,
    /// Count of interactive 120 Hz budget violations (`== 0`).
    pub interactive_budget_violations: u32,
    /// Warm launches verified within coalesced idle-wait & RCU grace-period budgets.
    pub launches_verified_ok: u32,
    /// Count of adjacent `< 500 us` micro-waits properly coalesced.
    pub coalesced_merges_ok: u64,
    /// Max observed coalesced stall in microseconds (`<= 30,000 us`).
    pub max_coalesced_stall_us: u64,
    /// Max total coalesced idle wait per warm launch (`<= 80,000 us`).
    pub max_launch_total_idle_wait_us: u64,
    /// Rejected uncoalesced fragmentation bypass attempts.
    pub fragmentation_bypass_rejects: u32,
    /// Rejected unexpedited RCU mount / `> 30 ms` coalesced stall probes.
    pub unexpedited_rcu_stall_rejects: u32,
    /// Rejected missing wake-cause attribution probes.
    pub missing_attribution_rejects: u32,
    /// Rejected `> 80 ms` total idle-wait budget breaches.
    pub total_idle_budget_rejects: u32,
    /// Open launch traces remaining (`== 0`).
    pub leaked_open_launches: u32,
    /// Container starts verified with fresh pre-built fontconfig + icon caches.
    pub cached_starts_verified_ok: u32,
    /// Max accepted container font count (`<= 128`).
    pub max_font_count_accepted: u32,
    /// Max accepted font-scan latency (`<= 15,000 us`).
    pub max_font_scan_us: u64,
    /// Rejected missing/stale fontconfig cache probes.
    pub stale_font_cache_rejects: u32,
    /// Rejected missing/stale icon cache probes.
    pub missing_icon_cache_rejects: u32,
    /// Rejected host `75dpi` / `> 128` font-tree leakage probes.
    pub host_font_leak_rejects: u32,
    /// Rejected slow uncached font-scan spike probes.
    pub scan_spike_rejects: u32,
    /// Passing `gpu-service` AP tickless idle audits.
    pub gpu_service_audits_ok: u32,
    /// Passing `storage-service` AP tickless idle audits.
    pub storage_service_audits_ok: u32,
    /// Max accepted resident AP wakeup rate in tenths of Hz (`<= 150` = `15.0 Hz`).
    pub max_resident_wake_hz_tenths: u32,
    /// Min accepted resident AP CC6 residency in basis points (`>= 9,900` = `99.00%`).
    pub min_cc6_residency_bps: u32,
    /// Rejected `> 15 Hz` / `>= 50 Hz` (`67 Hz`) polling-storm probes.
    pub poll_storm_rejects: u32,
    /// Rejected `< 99.0%` CC6 residency drop probes.
    pub residency_drop_rejects: u32,
    /// Rejected stale `P0`/`P1` / boost probes on resident service APs.
    pub stale_pstate_rejects: u32,
    /// Rejected unretired periodic timer probes on resident service APs.
    pub unretired_timer_rejects: u32,
    /// Total fail-closed adversarial rejections across Cores 0–2 (`>= 1,000`).
    pub total_invalid_probes_rejected: u64,
    /// True when prefix-safe `append_json_into` preserved prior prefix bytes.
    pub prefix_json_preserved_ok: bool,
    /// True when 160-byte AEAD `CRNVTX36` receipt sealed & verified (cached + cold).
    pub crnvtx36_receipt_ok: bool,
    /// True when 1-bit tamper on `CRNVTX36` receipt was rejected fail-closed.
    pub crnvtx36_tamper_rejected: bool,
    /// VM arena bytes remaining after full teardown (`== 0`).
    pub arena_bytes_after: u64,
}

impl VtxRcuWaitCacheWakeSummary {
    /// Fail-closed verification across every Phase 36 bare-metal invariant.
    pub fn verify(&self) -> bool {
        let apics = [
            self.rcu_wait_host_apic,
            self.ovmf_cache_host_apic,
            self.tickless_host_apic,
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
            && self.launches_verified_ok >= 120
            && self.coalesced_merges_ok >= 120
            && self.max_coalesced_stall_us > 0
            && self.max_coalesced_stall_us <= VTX_UNEXPEDITED_MOUNT_REJECT_US
            && self.max_launch_total_idle_wait_us > 0
            && self.max_launch_total_idle_wait_us <= VTX_MAX_TOTAL_COALESCED_IDLE_WAIT_US
            && self.fragmentation_bypass_rejects >= 80
            && self.unexpedited_rcu_stall_rejects >= 160
            && self.missing_attribution_rejects >= 80
            && self.total_idle_budget_rejects >= 80
            && self.leaked_open_launches == 0
            && self.cached_starts_verified_ok >= 120
            && self.max_font_count_accepted > 0
            && self.max_font_count_accepted <= VTX_MAX_CONTAINER_FONT_COUNT
            && self.max_font_scan_us > 0
            && self.max_font_scan_us <= VTX_MAX_FONT_SCAN_US
            && self.stale_font_cache_rejects >= 80
            && self.missing_icon_cache_rejects >= 80
            && self.host_font_leak_rejects >= 160
            && self.scan_spike_rejects >= 80
            && self.gpu_service_audits_ok >= 80
            && self.storage_service_audits_ok >= 80
            && self.max_resident_wake_hz_tenths > 0
            && self.max_resident_wake_hz_tenths <= VTX_MAX_RESIDENT_WAKE_HZ_TENTHS
            && self.min_cc6_residency_bps >= VTX_MIN_CC6_RESIDENCY_BPS
            && self.min_cc6_residency_bps <= 10_000
            && self.poll_storm_rejects >= 80
            && self.residency_drop_rejects >= 80
            && self.stale_pstate_rejects >= 80
            && self.unretired_timer_rejects >= 80
            && self.total_invalid_probes_rejected >= 1_000
            && self.prefix_json_preserved_ok
            && self.crnvtx36_receipt_ok
            && self.crnvtx36_tamper_rejected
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
        w.push_str(", \"rcu_wait_host_apic\": ")?;
        w.push_u64(u64::from(self.rcu_wait_host_apic))?;
        w.push_str(", \"ovmf_cache_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_cache_host_apic))?;
        w.push_str(", \"tickless_host_apic\": ")?;
        w.push_u64(u64::from(self.tickless_host_apic))?;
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
        w.push_str(", \"launches_verified_ok\": ")?;
        w.push_u64(u64::from(self.launches_verified_ok))?;
        w.push_str(", \"coalesced_merges_ok\": ")?;
        w.push_u64(self.coalesced_merges_ok)?;
        w.push_str(", \"max_coalesced_stall_us\": ")?;
        w.push_u64(self.max_coalesced_stall_us)?;
        w.push_str(", \"max_launch_total_idle_wait_us\": ")?;
        w.push_u64(self.max_launch_total_idle_wait_us)?;
        w.push_str(", \"fragmentation_bypass_rejects\": ")?;
        w.push_u64(u64::from(self.fragmentation_bypass_rejects))?;
        w.push_str(", \"unexpedited_rcu_stall_rejects\": ")?;
        w.push_u64(u64::from(self.unexpedited_rcu_stall_rejects))?;
        w.push_str(", \"missing_attribution_rejects\": ")?;
        w.push_u64(u64::from(self.missing_attribution_rejects))?;
        w.push_str(", \"total_idle_budget_rejects\": ")?;
        w.push_u64(u64::from(self.total_idle_budget_rejects))?;
        w.push_str(", \"leaked_open_launches\": ")?;
        w.push_u64(u64::from(self.leaked_open_launches))?;
        w.push_str(", \"cached_starts_verified_ok\": ")?;
        w.push_u64(u64::from(self.cached_starts_verified_ok))?;
        w.push_str(", \"max_font_count_accepted\": ")?;
        w.push_u64(u64::from(self.max_font_count_accepted))?;
        w.push_str(", \"max_font_scan_us\": ")?;
        w.push_u64(self.max_font_scan_us)?;
        w.push_str(", \"stale_font_cache_rejects\": ")?;
        w.push_u64(u64::from(self.stale_font_cache_rejects))?;
        w.push_str(", \"missing_icon_cache_rejects\": ")?;
        w.push_u64(u64::from(self.missing_icon_cache_rejects))?;
        w.push_str(", \"host_font_leak_rejects\": ")?;
        w.push_u64(u64::from(self.host_font_leak_rejects))?;
        w.push_str(", \"scan_spike_rejects\": ")?;
        w.push_u64(u64::from(self.scan_spike_rejects))?;
        w.push_str(", \"gpu_service_audits_ok\": ")?;
        w.push_u64(u64::from(self.gpu_service_audits_ok))?;
        w.push_str(", \"storage_service_audits_ok\": ")?;
        w.push_u64(u64::from(self.storage_service_audits_ok))?;
        w.push_str(", \"max_resident_wake_hz_tenths\": ")?;
        w.push_u64(u64::from(self.max_resident_wake_hz_tenths))?;
        w.push_str(", \"min_cc6_residency_bps\": ")?;
        w.push_u64(u64::from(self.min_cc6_residency_bps))?;
        w.push_str(", \"poll_storm_rejects\": ")?;
        w.push_u64(u64::from(self.poll_storm_rejects))?;
        w.push_str(", \"residency_drop_rejects\": ")?;
        w.push_u64(u64::from(self.residency_drop_rejects))?;
        w.push_str(", \"stale_pstate_rejects\": ")?;
        w.push_u64(u64::from(self.stale_pstate_rejects))?;
        w.push_str(", \"unretired_timer_rejects\": ")?;
        w.push_u64(u64::from(self.unretired_timer_rejects))?;
        w.push_str(", \"total_invalid_probes_rejected\": ")?;
        w.push_u64(self.total_invalid_probes_rejected)?;
        w.push_str(", \"prefix_json_preserved_ok\": ")?;
        w.push_bool(self.prefix_json_preserved_ok)?;
        w.push_str(", \"crnvtx36_receipt_ok\": ")?;
        w.push_bool(self.crnvtx36_receipt_ok)?;
        w.push_str(", \"crnvtx36_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx36_tamper_rejected)?;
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
