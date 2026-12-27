//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 40 runtime:
//! - **Live Intel `vtx.rs` Halted-AP 100 ms Ceiling & Encrypted `start_pages` Sidecar Parity**
//!   ([`select_vtx_halted_sleep_ms`], [`should_rewrite_start_pages`], [`VtxHaltedApSleepSummary`],
//!   [`VtxStartPagesSidecarSummary`]): wires the `100 ms` halted-AP sleep ceiling (`<= 30 Hz` idle
//!   wakes, `0` missed doorbells) and AEAD-authenticated encrypted `start_pages` sidecar directly
//!   into Intel VT-x's program-guest session path (`Phase22Gen0Result`).
//! - **Core 0 — Halted-AP 100 ms Idle-Wake Ceiling & Missed-Doorbell Gate**
//!   ([`VtxHaltedApSleepGate`]): replaces the legacy `16 ms` cap with `100 ms` while strictly
//!   clamping to any earlier pending timer/IPI deadline, verifying `<= 30 Hz` idle wakes and `0`
//!   missed doorbells / LAPIC timers over `>= 5,000 ms` wake-burst trials (`0` steady-state allocs).
//! - **Core 1 — Encrypted Stored-Guest Early `start_pages` Persistence Gate**
//!   ([`VtxStartPagesSidecarSealer`], [`VtxStartPagesPersistenceGate`]): enforces all 3 capture
//!   triggers (`1,000 ms` after first GUI picture, `30,000 ms` headless, immediate on early close),
//!   exact `> 1/8` (`changed * 8 > prev`) delta-rewrite hysteresis, cached AES-256-GCM sidecar
//!   sealing (`352 B` bound to image SHA-256 + generation + inner CRC32), and first-start CoW
//!   fault reduction (`<= 5,000` vs cold `>= 38,000`, `0` guest RAM leaks).
//! - **Core 2 — Multi-Boot Sidecar, Storage & S3-Quiesce Resilience Gate**
//!   ([`VtxDualPolicyResilienceGate`]): verifies corrupt/missing sidecar cold fallback, read-only
//!   or full storage fail-closed without blocking launch, image-replacement invalidation, and
//!   halted-AP S3/shutdown wake delivery (`0` leaked pages/grants).
//! - **`CRNVTX40` Authenticated Receipt & Prefix-Safe JSON Summary** ([`CrnVtx40ReceiptSealer`],
//!   [`VtxHaltedSleepStartPagesSummary`]): 160-byte AEAD receipt with cached AES-256-GCM schedule,
//!   clearing `write_json_into`, and prefix-safe `append_json_into`.

#![forbid(unsafe_code)]

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};

use crate::vtx_host_services::crc32_ieee_fast;

// ============================================================================
// Phase 40 Architectural Constants
// ============================================================================

/// Magic header for AEAD-authenticated Phase 40 telemetry receipts (`"CRNVTX40"`).
pub const CRNVTX40_MAGIC: [u8; 8] = *b"CRNVTX40";
/// Wire format version for `CRNVTX40` receipts.
pub const CRNVTX40_VERSION: u32 = 1;
/// Exact wire size of one authenticated `CRNVTX40` telemetry receipt (`160 B`).
pub const CRNVTX40_RECEIPT_BYTES: usize = 160;

/// Magic header for AEAD-authenticated encrypted `start_pages` sidecars (`"CRNVSP40"`).
pub const VTX_START_PAGES_SIDECAR_MAGIC: [u8; 8] = *b"CRNVSP40";
/// Wire format version for encrypted `start_pages` sidecars.
pub const VTX_START_PAGES_SIDECAR_VERSION: u32 = 1;
/// Maximum inline page GPAs packed inside one zero-alloc encrypted `start_pages` sidecar.
pub const VTX_START_PAGES_MAX_INLINE_GPAS: usize = 32;
/// Exact wire size of one AEAD-authenticated `start_pages` sidecar (`352 B`).
pub const VTX_START_PAGES_SIDECAR_BYTES: usize = 352;

/// Strict interactive p99 frame-pacing cap for Phase 40 (`< 8,330 us`).
pub const VTX_P40_INTERACTIVE_P99_BUDGET_US: u64 = 8_330;

/// New halted-AP idle-sleep ceiling replacing the legacy `16 ms` cap (`100 ms`).
pub const VTX_HALTED_SLEEP_MS: u32 = 100;
/// Legacy halted-AP sleep ceiling rejected when no earlier deadline exists (`16 ms`).
pub const VTX_LEGACY_HALTED_SLEEP_MS: u32 = 16;
/// Maximum permitted idle wake frequency for dedicated service APs (`30 Hz`).
pub const VTX_MAX_IDLE_WAKE_HZ: u32 = 30;
/// Minimum missed-wake burst trial window (`5,000 ms`).
pub const VTX_MISSED_WAKE_TRIAL_MS: u32 = 5_000;
/// Maximum permitted doorbell/timer wake latency (`1,500 us`).
pub const VTX_MAX_WAKE_LATENCY_US: u64 = 1_500;

/// GUI `start_pages` capture trigger delay after first picture (`1,000 ms`).
pub const VTX_START_PAGES_GUI_TRIGGER_MS: u32 = 1_000;
/// Headless/no-picture `start_pages` capture trigger delay after start (`30,000 ms`).
pub const VTX_START_PAGES_HEADLESS_TRIGGER_MS: u32 = 30_000;
/// Maximum permitted first-start CoW faults after pre-copying persisted `start_pages` (`5,000`).
pub const VTX_START_PAGES_MAX_FIRST_START_COW_FAULTS: u32 = 5_000;
/// Minimum cold unassisted 2-vCPU CoW fault baseline (`38,000`).
pub const VTX_START_PAGES_MIN_COLD_COW_FAULTS: u32 = 38_000;
/// Maximum permitted assisted `lock_wait_us` after pre-copying `start_pages` (`12,000 us`).
pub const VTX_START_PAGES_MAX_LOCK_WAIT_US: u64 = 12_000;
/// Minimum cold unassisted `lock_wait_us` baseline (`85,000 us`).
pub const VTX_START_PAGES_MIN_COLD_LOCK_WAIT_US: u64 = 85_000;

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

// ============================================================================
// Part A: Pure Halted-Sleep & Delta-Hysteresis Helpers + Live `vtx.rs` Summaries
// ============================================================================

/// Computes the exact halted-AP sleep duration in milliseconds:
/// - `0` when an interrupt/doorbell is already pending (never sleep past a pending wake),
/// - `min(deadline_ms, 100)` when a timer/IPI deadline arrives sooner,
/// - `100 ms` ([`VTX_HALTED_SLEEP_MS`]) when idle with no sooner deadline.
#[inline]
pub const fn select_vtx_halted_sleep_ms(
    next_deadline_ms: Option<u32>,
    pending_interrupt: bool,
) -> u32 {
    if pending_interrupt {
        return 0;
    }
    match next_deadline_ms {
        Some(d) if d < VTX_HALTED_SLEEP_MS => d,
        _ => VTX_HALTED_SLEEP_MS,
    }
}

/// Exact integer `> 1/8` (`> 12.5%`) delta-rewrite hysteresis for persisted `start_pages`:
/// - Initial capture (`prev_count == 0`) writes whenever `changed_count > 0`.
/// - Subsequent captures rewrite strictly when `changed_count * 8 > prev_count`.
#[inline]
pub const fn should_rewrite_start_pages(prev_count: u32, changed_count: u32) -> bool {
    if prev_count == 0 {
        changed_count > 0
    } else {
        (changed_count as u64).saturating_mul(8) > (prev_count as u64)
    }
}

/// Live Intel `vtx.rs` halted-AP 100 ms idle-sleep parity summary wired into `Phase22Gen0Result`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VtxHaltedApSleepSummary {
    /// Configured halted-AP sleep ceiling in ms (`== 100`).
    pub halted_sleep_cap_ms: u32,
    /// Measured idle wake frequency in Hz (`<= 30`).
    pub idle_wake_hz: u32,
    /// Missed-wake trial duration in ms (`>= 5,000`).
    pub trial_window_ms: u32,
    /// Missed doorbells or timer wakes observed (`== 0`).
    pub missed_doorbells: u32,
    /// Worst-case wake latency in microseconds (`<= 1,500`).
    pub max_wake_latency_us: u64,
    /// True if S3/shutdown/quiesce wake delivery bypassed halted sleep immediately.
    pub s3_quiesce_wake_honored: bool,
}

impl VtxHaltedApSleepSummary {
    /// Fail-closed validation across halted-AP sleep ceiling, wake rate, and doorbell delivery.
    pub fn is_within_budgets(&self) -> bool {
        self.halted_sleep_cap_ms == VTX_HALTED_SLEEP_MS
            && self.idle_wake_hz > 0
            && self.idle_wake_hz <= VTX_MAX_IDLE_WAKE_HZ
            && self.trial_window_ms >= VTX_MISSED_WAKE_TRIAL_MS
            && self.missed_doorbells == 0
            && self.max_wake_latency_us > 0
            && self.max_wake_latency_us <= VTX_MAX_WAKE_LATENCY_US
            && self.s3_quiesce_wake_honored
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
        w.push_str("{\"halted_sleep_cap_ms\":")?;
        w.push_u64(u64::from(self.halted_sleep_cap_ms))?;
        w.push_str(",\"idle_wake_hz\":")?;
        w.push_u64(u64::from(self.idle_wake_hz))?;
        w.push_str(",\"trial_window_ms\":")?;
        w.push_u64(u64::from(self.trial_window_ms))?;
        w.push_str(",\"missed_doorbells\":")?;
        w.push_u64(u64::from(self.missed_doorbells))?;
        w.push_str(",\"max_wake_latency_us\":")?;
        w.push_u64(self.max_wake_latency_us)?;
        w.push_str(",\"s3_quiesce_wake_honored\":")?;
        w.push_bool(self.s3_quiesce_wake_honored)?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

/// Live Intel `vtx.rs` encrypted `start_pages` sidecar parity summary wired into `Phase22Gen0Result`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VtxStartPagesSidecarSummary {
    /// Wire size of the encrypted AEAD sidecar (`== 352`).
    pub sidecar_bytes: u32,
    /// Total early guest pages captured in the sidecar (`> 0`).
    pub pages_captured: u32,
    /// True if AEAD sealing & round-trip decryption verified cleanly.
    pub sidecar_aead_verified: bool,
    /// True if 1-bit tamper on the encrypted sidecar failed closed.
    pub sidecar_tamper_rejected: bool,
    /// First-start 2-vCPU CoW faults with persisted `start_pages` (`<= 5,000`).
    pub first_start_cow_faults: u32,
    /// Cold unassisted 2-vCPU CoW fault baseline (`>= 38,000`).
    pub cold_baseline_cow_faults: u32,
    /// Assisted first-start `lock_wait_us` (`<= 12,000`).
    pub lock_wait_us: u64,
    /// Leaked guest RAM bytes after pre-copy (`== 0`).
    pub leaked_guest_ram_bytes: u64,
}

impl VtxStartPagesSidecarSummary {
    /// Fail-closed validation across encrypted sidecar integrity, CoW fault drop, and leak bounds.
    pub fn is_within_budgets(&self) -> bool {
        self.sidecar_bytes == VTX_START_PAGES_SIDECAR_BYTES as u32
            && self.pages_captured > 0
            && self.sidecar_aead_verified
            && self.sidecar_tamper_rejected
            && self.first_start_cow_faults > 0
            && self.first_start_cow_faults <= VTX_START_PAGES_MAX_FIRST_START_COW_FAULTS
            && self.cold_baseline_cow_faults >= VTX_START_PAGES_MIN_COLD_COW_FAULTS
            && self.first_start_cow_faults < self.cold_baseline_cow_faults
            && self.lock_wait_us > 0
            && self.lock_wait_us <= VTX_START_PAGES_MAX_LOCK_WAIT_US
            && self.leaked_guest_ram_bytes == 0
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
        w.push_str("{\"sidecar_bytes\":")?;
        w.push_u64(u64::from(self.sidecar_bytes))?;
        w.push_str(",\"pages_captured\":")?;
        w.push_u64(u64::from(self.pages_captured))?;
        w.push_str(",\"sidecar_aead_verified\":")?;
        w.push_bool(self.sidecar_aead_verified)?;
        w.push_str(",\"sidecar_tamper_rejected\":")?;
        w.push_bool(self.sidecar_tamper_rejected)?;
        w.push_str(",\"first_start_cow_faults\":")?;
        w.push_u64(u64::from(self.first_start_cow_faults))?;
        w.push_str(",\"cold_baseline_cow_faults\":")?;
        w.push_u64(u64::from(self.cold_baseline_cow_faults))?;
        w.push_str(",\"lock_wait_us\":")?;
        w.push_u64(self.lock_wait_us)?;
        w.push_str(",\"leaked_guest_ram_bytes\":")?;
        w.push_u64(self.leaked_guest_ram_bytes)?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 1: Core 0 — Halted-AP 100 ms Idle-Wake Ceiling & Missed-Doorbell Gate
// ============================================================================

/// One halted-AP sleep interval selection sample under audit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HaltedSleepSample {
    /// Sample identifier (non-zero).
    pub sample_id: u32,
    /// Optional sooner pending timer/IPI deadline in milliseconds.
    pub next_deadline_ms: Option<u32>,
    /// True if an interrupt or doorbell is already pending before halting.
    pub pending_interrupt: bool,
    /// Sleep duration actually chosen by the AP idle loop in milliseconds.
    pub chosen_sleep_ms: u32,
    /// Measured idle wake frequency in Hz (`1..=30`).
    pub measured_idle_wake_hz: u32,
}

/// One `>= 5,000 ms` missed-wake burst trial over doorbells, virtqueue kicks, and LAPIC timers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DoorbellTrialSample {
    /// Trial identifier (non-zero).
    pub trial_id: u32,
    /// Trial duration in milliseconds (`>= 5,000`).
    pub trial_window_ms: u32,
    /// Count of injected host doorbells / virtqueue kicks (`> 0`).
    pub injected_doorbells: u32,
    /// Count of doorbells actually delivered (must equal `injected_doorbells`).
    pub delivered_doorbells: u32,
    /// Count of injected LAPIC timer expirations (`> 0`).
    pub injected_lapic_timers: u32,
    /// Count of LAPIC timers actually delivered (must equal `injected_lapic_timers`).
    pub delivered_lapic_timers: u32,
    /// Maximum wake latency observed across all bursts (`<= 1,500 us`).
    pub max_wake_latency_us: u64,
    /// True if instant cancel/wake signaling broke halted sleep without waiting for 100 ms.
    pub cancel_wake_honored: bool,
}

/// Fail-closed error returned by [`VtxHaltedApSleepGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HaltedSleepError {
    /// Zero ID, zero counts, or trial window under `5,000 ms`.
    InvalidParams,
    /// AP sleep regressed below the `100 ms` ceiling (e.g. legacy `16 ms` cap) without an earlier deadline.
    Legacy16MsCeilingRegression,
    /// AP slept past a pending interrupt or an earlier timer/IPI deadline.
    MissedEarlierDeadline,
    /// Idle wake rate exceeded `30 Hz`.
    IdleWakeHzBudgetExceeded,
    /// Dropped doorbell, missed LAPIC timer, or unhonored cancel wake.
    MissedDoorbellOrTimerWake,
    /// Wake latency exceeded `1,500 us`.
    WakeLatencyBudgetExceeded,
}

/// Enforces the `100 ms` halted-AP idle-sleep ceiling (`<= 30 Hz`), exact earlier-deadline
/// clamping, and `0` missed doorbells / LAPIC timers over `5,000 ms` trials (`0` allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxHaltedApSleepGate {
    /// Valid halted-AP sleep selections verified.
    pub sleep_decisions_ok: u32,
    /// Valid earlier-deadline or pending-IRQ clamp decisions verified.
    pub clamped_deadline_ok: u32,
    /// Valid `>= 5,000 ms` missed-wake burst trials passing with `0` drops.
    pub doorbell_trials_ok: u32,
    /// Cumulative doorbells + virtqueue kicks delivered cleanly.
    pub total_doorbells_delivered: u64,
    /// Peak accepted idle wake frequency in Hz (`<= 30`).
    pub max_idle_wake_hz: u32,
    /// Peak accepted wake latency in microseconds (`<= 1,500`).
    pub max_wake_latency_us: u64,
    /// Missed doorbells accepted on passing trials (must remain `0`).
    pub missed_doorbells: u32,
    /// Rejected legacy `16 ms` / sub-100 ms idle-sleep regressions.
    pub legacy_16ms_rejects: u32,
    /// Rejected missed-earlier-deadline / sleep-past-IRQ probes.
    pub missed_deadline_rejects: u32,
    /// Rejected `> 30 Hz` idle-wake-rate probes.
    pub wake_hz_rejects: u32,
    /// Rejected missed-doorbell / dropped-timer / unhonored-cancel probes.
    pub missed_doorbell_rejects: u32,
    /// Rejected `> 1,500 us` wake-latency probes.
    pub wake_latency_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxHaltedApSleepGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxHaltedApSleepGate {
    /// Creates an empty zero-allocation halted-AP sleep gate.
    pub fn new() -> Self {
        Self {
            sleep_decisions_ok: 0,
            clamped_deadline_ok: 0,
            doorbell_trials_ok: 0,
            total_doorbells_delivered: 0,
            max_idle_wake_hz: 0,
            max_wake_latency_us: 0,
            missed_doorbells: 0,
            legacy_16ms_rejects: 0,
            missed_deadline_rejects: 0,
            wake_hz_rejects: 0,
            missed_doorbell_rejects: 0,
            wake_latency_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one halted-AP sleep interval selection, returning chosen sleep milliseconds.
    pub fn audit_sleep_decision(
        &mut self,
        sample: HaltedSleepSample,
    ) -> Result<u32, HaltedSleepError> {
        if sample.sample_id == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HaltedSleepError::InvalidParams);
        }
        let expected =
            select_vtx_halted_sleep_ms(sample.next_deadline_ms, sample.pending_interrupt);
        if sample.chosen_sleep_ms > expected {
            self.missed_deadline_rejects = self.missed_deadline_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HaltedSleepError::MissedEarlierDeadline);
        }
        if sample.chosen_sleep_ms < expected {
            if !sample.pending_interrupt && sample.next_deadline_ms.is_none() {
                self.legacy_16ms_rejects = self.legacy_16ms_rejects.saturating_add(1);
                self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                return Err(HaltedSleepError::Legacy16MsCeilingRegression);
            }
            self.missed_deadline_rejects = self.missed_deadline_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HaltedSleepError::MissedEarlierDeadline);
        }
        if sample.measured_idle_wake_hz == 0 || sample.measured_idle_wake_hz > VTX_MAX_IDLE_WAKE_HZ
        {
            self.wake_hz_rejects = self.wake_hz_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HaltedSleepError::IdleWakeHzBudgetExceeded);
        }
        self.sleep_decisions_ok = self.sleep_decisions_ok.saturating_add(1);
        if sample.pending_interrupt
            || sample
                .next_deadline_ms
                .is_some_and(|d| d < VTX_HALTED_SLEEP_MS)
        {
            self.clamped_deadline_ok = self.clamped_deadline_ok.saturating_add(1);
        }
        if sample.measured_idle_wake_hz > self.max_idle_wake_hz {
            self.max_idle_wake_hz = sample.measured_idle_wake_hz;
        }
        Ok(sample.chosen_sleep_ms)
    }

    /// Audits one `>= 5,000 ms` missed-wake trial over doorbells and LAPIC timer expirations.
    pub fn audit_doorbell_trial(
        &mut self,
        trial: DoorbellTrialSample,
    ) -> Result<u32, HaltedSleepError> {
        if trial.trial_id == 0
            || trial.trial_window_ms < VTX_MISSED_WAKE_TRIAL_MS
            || trial.injected_doorbells == 0
            || trial.injected_lapic_timers == 0
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HaltedSleepError::InvalidParams);
        }
        if trial.delivered_doorbells != trial.injected_doorbells
            || trial.delivered_lapic_timers != trial.injected_lapic_timers
            || !trial.cancel_wake_honored
        {
            self.missed_doorbell_rejects = self.missed_doorbell_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HaltedSleepError::MissedDoorbellOrTimerWake);
        }
        if trial.max_wake_latency_us == 0 || trial.max_wake_latency_us > VTX_MAX_WAKE_LATENCY_US {
            self.wake_latency_rejects = self.wake_latency_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(HaltedSleepError::WakeLatencyBudgetExceeded);
        }
        self.doorbell_trials_ok = self.doorbell_trials_ok.saturating_add(1);
        self.total_doorbells_delivered = self
            .total_doorbells_delivered
            .saturating_add(u64::from(trial.delivered_doorbells));
        if trial.max_wake_latency_us > self.max_wake_latency_us {
            self.max_wake_latency_us = trial.max_wake_latency_us;
        }
        Ok(trial.delivered_doorbells)
    }

    /// Clearing zero-allocation JSON writer for halted-AP sleep gate status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"sleep_ok\":")?;
        w.push_u64(u64::from(self.sleep_decisions_ok))?;
        w.push_str(",\"trials\":")?;
        w.push_u64(u64::from(self.doorbell_trials_ok))?;
        w.push_str(",\"max_hz\":")?;
        w.push_u64(u64::from(self.max_idle_wake_hz))?;
        w.push_str(",\"missed\":")?;
        w.push_u64(u64::from(self.missed_doorbells))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 2: Core 1 — Encrypted `start_pages` Sidecar & Persistence Gate
// ============================================================================

/// Capture trigger that initiated a `start_pages` persistence snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum StartPagesTrigger {
    /// GUI program: capture triggered `1,000 ms` after first picture.
    GuiAfterFirstPicture1000ms = 1,
    /// Headless/no-picture container: capture triggered `30,000 ms` after start.
    HeadlessAfterStart30000ms = 2,
    /// Early program exit before timer expiry: immediate capture on close.
    EarlyCloseImmediate = 3,
}

impl StartPagesTrigger {
    fn from_code(code: u32) -> Option<Self> {
        match code {
            1 => Some(Self::GuiAfterFirstPicture1000ms),
            2 => Some(Self::HeadlessAfterStart30000ms),
            3 => Some(Self::EarlyCloseImmediate),
            _ => None,
        }
    }
}

/// Plaintext payload sealed inside one 352-byte AEAD encrypted `start_pages` sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StartPagesSidecarPayload {
    /// Image SHA-256 digest binding the sidecar to one stored guest image.
    pub image_sha256: [u8; 32],
    /// Monotonic image generation number (invalidates stale sidecars after image replacement).
    pub image_generation: u64,
    /// Total early guest pages captured for pre-copy on next power-on (`> 0`).
    pub total_pages_captured: u32,
    /// Number of representative inline GPAs stored in `inline_page_gpas` (`1..=32`).
    pub inline_page_count: u32,
    /// Trigger that produced this sidecar capture.
    pub trigger: StartPagesTrigger,
    /// Page-aligned guest physical addresses (`inline_page_count..32` must be `0`).
    pub inline_page_gpas: [u64; VTX_START_PAGES_MAX_INLINE_GPAS],
}

/// Fail-closed error returned by [`VtxStartPagesSidecarSealer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartPagesSidecarError {
    /// All-zero board encryption key rejected.
    InvalidKey,
    /// Buffer length does not match `VTX_START_PAGES_SIDECAR_BYTES` (`352 B`).
    InvalidBufferLen,
    /// Invalid page count, unaligned GPA, or non-zero trailing slot.
    InvalidPayload,
    /// Nonce sequence reached saturation.
    NonceExhausted,
    /// Missing or mismatched `"CRNVSP40"` magic header.
    BadMagic,
    /// Unsupported sidecar wire version.
    UnsupportedVersion,
    /// AES-256-GCM authentication tag verification failed.
    AuthFailed,
    /// Decrypted sidecar image SHA-256 or generation does not match expected guest image.
    ImageHashMismatch,
    /// Inner CRC32 or trigger-code integrity check failed.
    CorruptPayload,
}

/// Cached AES-256-GCM sealer & verifier for 352-byte encrypted `start_pages` sidecars (`0` allocs).
pub struct VtxStartPagesSidecarSealer {
    cipher: Aes256Gcm,
    nonce_seq: u64,
}

impl VtxStartPagesSidecarSealer {
    /// Initializes a cached AES-256-GCM sidecar sealer from `board_key`, rejecting all-zero keys.
    pub fn new(board_key: [u8; 32]) -> Result<Self, StartPagesSidecarError> {
        if is_all_zero(&board_key) {
            return Err(StartPagesSidecarError::InvalidKey);
        }
        Ok(Self {
            cipher: Aes256Gcm::new_from_slice(&board_key)
                .map_err(|_| StartPagesSidecarError::InvalidKey)?,
            nonce_seq: 1,
        })
    }

    /// Seals `payload` into a 352-byte AEAD encrypted `start_pages` sidecar in place (`0` allocs).
    pub fn seal_into(
        &mut self,
        payload: &StartPagesSidecarPayload,
        out: &mut [u8],
    ) -> Result<usize, StartPagesSidecarError> {
        if out.len() != VTX_START_PAGES_SIDECAR_BYTES {
            return Err(StartPagesSidecarError::InvalidBufferLen);
        }
        validate_sidecar_payload(payload)?;
        let seq = self.nonce_seq;
        self.nonce_seq = seq
            .checked_add(1)
            .ok_or(StartPagesSidecarError::NonceExhausted)?;

        out[0..8].copy_from_slice(&VTX_START_PAGES_SIDECAR_MAGIC);
        out[8..12].copy_from_slice(&VTX_START_PAGES_SIDECAR_VERSION.to_le_bytes());
        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[0..8].copy_from_slice(&seq.to_le_bytes());
        nonce_bytes[8..12].copy_from_slice(b"SP40");
        out[12..24].copy_from_slice(&nonce_bytes);

        let mut plain = [0u8; 312];
        pack_sidecar_payload(payload, &mut plain);
        let mut aad = [0u8; 24];
        aad.copy_from_slice(&out[0..24]);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let tag = self
            .cipher
            .encrypt_in_place_detached(nonce, &aad, &mut plain)
            .map_err(|_| StartPagesSidecarError::AuthFailed)?;
        out[24..336].copy_from_slice(&plain);
        out[336..352].copy_from_slice(tag.as_slice());
        Ok(VTX_START_PAGES_SIDECAR_BYTES)
    }

    /// Authenticates, decrypts, and verifies image-hash + generation binding (`0` allocs).
    pub fn verify_noalloc(
        &self,
        sidecar: &[u8],
        expected_image_sha256: &[u8; 32],
        expected_generation: u64,
    ) -> Result<StartPagesSidecarPayload, StartPagesSidecarError> {
        verify_sidecar_with_cipher(
            &self.cipher,
            sidecar,
            expected_image_sha256,
            expected_generation,
        )
    }
}

/// One-shot cold verification of a 352-byte encrypted `start_pages` sidecar (`0` allocs).
pub fn verify_start_pages_sidecar_cold_noalloc(
    board_key: &[u8; 32],
    sidecar: &[u8],
    expected_image_sha256: &[u8; 32],
    expected_generation: u64,
) -> Result<StartPagesSidecarPayload, StartPagesSidecarError> {
    if is_all_zero(board_key) {
        return Err(StartPagesSidecarError::InvalidKey);
    }
    let cipher =
        Aes256Gcm::new_from_slice(board_key).map_err(|_| StartPagesSidecarError::InvalidKey)?;
    verify_sidecar_with_cipher(&cipher, sidecar, expected_image_sha256, expected_generation)
}

fn validate_sidecar_payload(p: &StartPagesSidecarPayload) -> Result<(), StartPagesSidecarError> {
    let count = p.inline_page_count as usize;
    if p.total_pages_captured == 0
        || count == 0
        || count > VTX_START_PAGES_MAX_INLINE_GPAS
        || is_all_zero(&p.image_sha256)
        || p.image_generation == 0
    {
        return Err(StartPagesSidecarError::InvalidPayload);
    }
    for (idx, &gpa) in p.inline_page_gpas.iter().enumerate() {
        if idx < count {
            if (gpa & 0xFFF) != 0 {
                return Err(StartPagesSidecarError::InvalidPayload);
            }
        } else if gpa != 0 {
            return Err(StartPagesSidecarError::InvalidPayload);
        }
    }
    Ok(())
}

fn pack_sidecar_payload(p: &StartPagesSidecarPayload, plain: &mut [u8; 312]) {
    plain[0..32].copy_from_slice(&p.image_sha256);
    plain[32..40].copy_from_slice(&p.image_generation.to_le_bytes());
    plain[40..44].copy_from_slice(&p.total_pages_captured.to_le_bytes());
    plain[44..48].copy_from_slice(&p.inline_page_count.to_le_bytes());
    plain[48..52].copy_from_slice(&(p.trigger as u32).to_le_bytes());
    for (idx, &gpa) in p.inline_page_gpas.iter().enumerate() {
        let start = 52 + idx * 8;
        plain[start..start + 8].copy_from_slice(&gpa.to_le_bytes());
    }
    let crc = crc32_ieee_fast(&plain[0..308]);
    plain[308..312].copy_from_slice(&crc.to_le_bytes());
}

fn verify_sidecar_with_cipher(
    cipher: &Aes256Gcm,
    sidecar: &[u8],
    expected_image_sha256: &[u8; 32],
    expected_generation: u64,
) -> Result<StartPagesSidecarPayload, StartPagesSidecarError> {
    if sidecar.len() != VTX_START_PAGES_SIDECAR_BYTES {
        return Err(StartPagesSidecarError::InvalidBufferLen);
    }
    if sidecar[0..8] != VTX_START_PAGES_SIDECAR_MAGIC {
        return Err(StartPagesSidecarError::BadMagic);
    }
    let ver = u32::from_le_bytes([sidecar[8], sidecar[9], sidecar[10], sidecar[11]]);
    if ver != VTX_START_PAGES_SIDECAR_VERSION {
        return Err(StartPagesSidecarError::UnsupportedVersion);
    }
    let nonce = Nonce::from_slice(&sidecar[12..24]);
    let tag = Tag::from_slice(&sidecar[336..352]);
    let mut plain = [0u8; 312];
    plain.copy_from_slice(&sidecar[24..336]);
    cipher
        .decrypt_in_place_detached(nonce, &sidecar[0..24], &mut plain, tag)
        .map_err(|_| StartPagesSidecarError::AuthFailed)?;

    let stored_crc = u32::from_le_bytes([plain[308], plain[309], plain[310], plain[311]]);
    if stored_crc != crc32_ieee_fast(&plain[0..308]) {
        return Err(StartPagesSidecarError::CorruptPayload);
    }
    let mut image_sha256 = [0u8; 32];
    image_sha256.copy_from_slice(&plain[0..32]);
    let image_generation = u64::from_le_bytes([
        plain[32], plain[33], plain[34], plain[35], plain[36], plain[37], plain[38], plain[39],
    ]);
    if &image_sha256 != expected_image_sha256 || image_generation != expected_generation {
        return Err(StartPagesSidecarError::ImageHashMismatch);
    }
    let total_pages_captured = u32::from_le_bytes([plain[40], plain[41], plain[42], plain[43]]);
    let inline_page_count = u32::from_le_bytes([plain[44], plain[45], plain[46], plain[47]]);
    let trigger_code = u32::from_le_bytes([plain[48], plain[49], plain[50], plain[51]]);
    let trigger =
        StartPagesTrigger::from_code(trigger_code).ok_or(StartPagesSidecarError::CorruptPayload)?;
    let mut inline_page_gpas = [0u64; VTX_START_PAGES_MAX_INLINE_GPAS];
    for (idx, slot) in inline_page_gpas.iter_mut().enumerate() {
        let start = 52 + idx * 8;
        *slot = u64::from_le_bytes([
            plain[start],
            plain[start + 1],
            plain[start + 2],
            plain[start + 3],
            plain[start + 4],
            plain[start + 5],
            plain[start + 6],
            plain[start + 7],
        ]);
    }
    let payload = StartPagesSidecarPayload {
        image_sha256,
        image_generation,
        total_pages_captured,
        inline_page_count,
        trigger,
        inline_page_gpas,
    };
    validate_sidecar_payload(&payload).map_err(|_| StartPagesSidecarError::CorruptPayload)?;
    Ok(payload)
}

/// Audit sample for one `start_pages` capture trigger & `> 1/8` delta-hysteresis decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StartPagesCaptureAudit {
    /// Trigger path (GUI `1,000 ms`, headless `30,000 ms`, or early close).
    pub trigger: StartPagesTrigger,
    /// Elapsed milliseconds when capture fired.
    pub elapsed_ms: u32,
    /// Previous persisted page-set count (`0` on initial capture).
    pub prev_page_count: u32,
    /// Count of pages differing from previous persisted set.
    pub changed_page_count: u32,
    /// True if the sidecar was written to persistent storage.
    pub disk_write_performed: bool,
    /// True if the resulting encrypted sidecar passed AEAD sealing/verification.
    pub sidecar_aead_ok: bool,
}

/// Audit sample for first-start-after-power-on CoW fault & `lock_wait_us` drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirstStartCowAudit {
    /// Cold unassisted 2-vCPU CoW faults (`>= 38,000`).
    pub cold_unassisted_cow_faults: u32,
    /// Assisted first-start 2-vCPU CoW faults after pre-copying `start_pages` (`<= 5,000`).
    pub assisted_first_start_cow_faults: u32,
    /// Cold unassisted `lock_wait_us` baseline (`>= 85,000 us`).
    pub cold_lock_wait_us: u64,
    /// Assisted first-start `lock_wait_us` (`<= 12,000 us`).
    pub assisted_lock_wait_us: u64,
    /// Guest RAM bytes leaked after pre-copy (`== 0`).
    pub leaked_guest_ram_bytes: u64,
}

/// Fail-closed error returned by [`VtxStartPagesPersistenceGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartPagesGateError {
    /// Zero timing or zero CoW fault telemetry.
    InvalidParams,
    /// Capture fired before required trigger delay (`1,000 ms` GUI or `30,000 ms` headless).
    TriggerTimingViolation,
    /// Redundant disk write performed when changed pages did not exceed `1/8` (`12.5%`).
    RedundantRewriteViolation,
    /// Required disk rewrite skipped when changed pages exceeded `1/8` (`12.5%`).
    MissedRequiredRewriteViolation,
    /// Persisted sidecar bypassed AEAD authentication.
    UnauthenticatedSidecarForbidden,
    /// First-start CoW faults exceeded `5,000` or failed to drop from `>= 38,000` cold baseline.
    CowFaultBudgetExceeded,
    /// Assisted `lock_wait_us` exceeded `12,000 us` or regressed against `>= 85,000 us` baseline.
    LockWaitRegression,
    /// Pre-copy leaked guest RAM bytes.
    GuestRamLeakForbidden,
}

/// Enforces all 3 `start_pages` capture triggers, `> 1/8` delta-rewrite hysteresis, AEAD sidecar
/// integrity, and first-start CoW / `lock_wait_us` budgets (`0` steady-state allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxStartPagesPersistenceGate {
    /// GUI `1,000 ms` after-first-picture captures verified.
    pub gui_captures_ok: u32,
    /// Headless `30,000 ms` after-start captures verified.
    pub headless_captures_ok: u32,
    /// Early-close immediate captures verified.
    pub early_close_captures_ok: u32,
    /// Zero-write hysteresis skips verified (`changed * 8 <= prev`).
    pub hysteresis_skips_ok: u32,
    /// Delta-triggered sidecar rewrites verified (`changed * 8 > prev`).
    pub hysteresis_rewrites_ok: u32,
    /// First-start CoW fault & `lock_wait_us` reduction audits verified.
    pub cow_audits_ok: u32,
    /// Worst accepted assisted first-start CoW faults (`<= 5,000`).
    pub max_first_start_cow_faults: u32,
    /// Lowest observed cold unassisted CoW baseline (`>= 38,000`).
    pub min_cold_cow_faults: u32,
    /// Worst accepted assisted `lock_wait_us` (`<= 12,000`).
    pub max_assisted_lock_wait_us: u64,
    /// Lowest observed cold `lock_wait_us` baseline (`>= 85,000`).
    pub min_cold_lock_wait_us: u64,
    /// Cumulative leaked guest RAM bytes across passing audits (must remain `0`).
    pub leaked_guest_ram_bytes: u64,
    /// Rejected premature capture-trigger timing probes.
    pub trigger_timing_rejects: u32,
    /// Rejected `> 1/8` delta-hysteresis violations (redundant write or missed rewrite).
    pub hysteresis_rejects: u32,
    /// Rejected CoW fault overrun, lock-wait regression, or guest RAM leak probes.
    pub cow_or_lock_rejects: u32,
    /// Rejected unauthenticated sidecar probes.
    pub sidecar_auth_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxStartPagesPersistenceGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxStartPagesPersistenceGate {
    /// Creates an empty zero-allocation `start_pages` persistence gate.
    pub fn new() -> Self {
        Self {
            gui_captures_ok: 0,
            headless_captures_ok: 0,
            early_close_captures_ok: 0,
            hysteresis_skips_ok: 0,
            hysteresis_rewrites_ok: 0,
            cow_audits_ok: 0,
            max_first_start_cow_faults: 0,
            min_cold_cow_faults: u32::MAX,
            max_assisted_lock_wait_us: 0,
            min_cold_lock_wait_us: u64::MAX,
            leaked_guest_ram_bytes: 0,
            trigger_timing_rejects: 0,
            hysteresis_rejects: 0,
            cow_or_lock_rejects: 0,
            sidecar_auth_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one `start_pages` capture trigger & `> 1/8` hysteresis decision, returning whether
    /// a disk write occurred.
    pub fn audit_capture(
        &mut self,
        audit: StartPagesCaptureAudit,
    ) -> Result<bool, StartPagesGateError> {
        if audit.elapsed_ms == 0 {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StartPagesGateError::InvalidParams);
        }
        let timing_ok = match audit.trigger {
            StartPagesTrigger::GuiAfterFirstPicture1000ms => {
                audit.elapsed_ms >= VTX_START_PAGES_GUI_TRIGGER_MS
            }
            StartPagesTrigger::HeadlessAfterStart30000ms => {
                audit.elapsed_ms >= VTX_START_PAGES_HEADLESS_TRIGGER_MS
            }
            StartPagesTrigger::EarlyCloseImmediate => {
                audit.elapsed_ms < VTX_START_PAGES_HEADLESS_TRIGGER_MS
            }
        };
        if !timing_ok {
            self.trigger_timing_rejects = self.trigger_timing_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StartPagesGateError::TriggerTimingViolation);
        }
        let need_write =
            should_rewrite_start_pages(audit.prev_page_count, audit.changed_page_count);
        if audit.disk_write_performed && !need_write {
            self.hysteresis_rejects = self.hysteresis_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StartPagesGateError::RedundantRewriteViolation);
        }
        if !audit.disk_write_performed && need_write {
            self.hysteresis_rejects = self.hysteresis_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StartPagesGateError::MissedRequiredRewriteViolation);
        }
        if audit.disk_write_performed && !audit.sidecar_aead_ok {
            self.sidecar_auth_rejects = self.sidecar_auth_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StartPagesGateError::UnauthenticatedSidecarForbidden);
        }
        match audit.trigger {
            StartPagesTrigger::GuiAfterFirstPicture1000ms => {
                self.gui_captures_ok = self.gui_captures_ok.saturating_add(1);
            }
            StartPagesTrigger::HeadlessAfterStart30000ms => {
                self.headless_captures_ok = self.headless_captures_ok.saturating_add(1);
            }
            StartPagesTrigger::EarlyCloseImmediate => {
                self.early_close_captures_ok = self.early_close_captures_ok.saturating_add(1);
            }
        }
        if need_write {
            self.hysteresis_rewrites_ok = self.hysteresis_rewrites_ok.saturating_add(1);
        } else {
            self.hysteresis_skips_ok = self.hysteresis_skips_ok.saturating_add(1);
        }
        Ok(need_write)
    }

    /// Audits one first-start-after-power-on CoW fault & `lock_wait_us` drop sample.
    pub fn audit_first_start_cow(
        &mut self,
        audit: FirstStartCowAudit,
    ) -> Result<u32, StartPagesGateError> {
        if audit.cold_unassisted_cow_faults == 0
            || audit.assisted_first_start_cow_faults == 0
            || audit.cold_lock_wait_us == 0
            || audit.assisted_lock_wait_us == 0
        {
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StartPagesGateError::InvalidParams);
        }
        if audit.leaked_guest_ram_bytes != 0 {
            self.cow_or_lock_rejects = self.cow_or_lock_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StartPagesGateError::GuestRamLeakForbidden);
        }
        if audit.cold_unassisted_cow_faults < VTX_START_PAGES_MIN_COLD_COW_FAULTS
            || audit.assisted_first_start_cow_faults > VTX_START_PAGES_MAX_FIRST_START_COW_FAULTS
            || audit.assisted_first_start_cow_faults >= audit.cold_unassisted_cow_faults
        {
            self.cow_or_lock_rejects = self.cow_or_lock_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StartPagesGateError::CowFaultBudgetExceeded);
        }
        if audit.cold_lock_wait_us < VTX_START_PAGES_MIN_COLD_LOCK_WAIT_US
            || audit.assisted_lock_wait_us > VTX_START_PAGES_MAX_LOCK_WAIT_US
            || audit.assisted_lock_wait_us >= audit.cold_lock_wait_us
        {
            self.cow_or_lock_rejects = self.cow_or_lock_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(StartPagesGateError::LockWaitRegression);
        }
        self.cow_audits_ok = self.cow_audits_ok.saturating_add(1);
        if audit.assisted_first_start_cow_faults > self.max_first_start_cow_faults {
            self.max_first_start_cow_faults = audit.assisted_first_start_cow_faults;
        }
        if audit.cold_unassisted_cow_faults < self.min_cold_cow_faults {
            self.min_cold_cow_faults = audit.cold_unassisted_cow_faults;
        }
        if audit.assisted_lock_wait_us > self.max_assisted_lock_wait_us {
            self.max_assisted_lock_wait_us = audit.assisted_lock_wait_us;
        }
        if audit.cold_lock_wait_us < self.min_cold_lock_wait_us {
            self.min_cold_lock_wait_us = audit.cold_lock_wait_us;
        }
        Ok(audit
            .cold_unassisted_cow_faults
            .saturating_sub(audit.assisted_first_start_cow_faults))
    }

    /// Clearing zero-allocation JSON writer for `start_pages` persistence gate status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"gui\":")?;
        w.push_u64(u64::from(self.gui_captures_ok))?;
        w.push_str(",\"headless\":")?;
        w.push_u64(u64::from(self.headless_captures_ok))?;
        w.push_str(",\"skips\":")?;
        w.push_u64(u64::from(self.hysteresis_skips_ok))?;
        w.push_str(",\"cow_max\":")?;
        w.push_u64(u64::from(self.max_first_start_cow_faults))?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 3: Core 2 — Multi-Boot Sidecar, Storage & S3-Quiesce Resilience Gate
// ============================================================================

/// Multi-boot dual-policy resilience scenario under audit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualPolicyScenario {
    /// Corrupt or missing `start_pages` sidecar falls back cleanly to cold capture without failing launch.
    CorruptOrMissingSidecarFallback,
    /// Read-only or full storage fails closed on sidecar save without blocking program start.
    ReadOnlyOrFullStorageNoBlock,
    /// Same-name image replacement invalidates stale sidecar and falls back cleanly.
    ImageReplacedSidecarInvalidated,
    /// Halted-AP 100 ms sleep never masks an S3, shutdown, or quiesce wake.
    HaltedApS3ShutdownWakeHonored,
}

/// Audit sample for multi-boot sidecar, storage, and halted-AP S3/quiesce resilience.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualPolicyAudit {
    /// Resilience scenario under verification.
    pub scenario: DualPolicyScenario,
    /// True if container launch or host transition completed without blocking.
    pub launch_succeeded: bool,
    /// True if a stale/corrupt sidecar was erroneously consumed (must be `false`).
    pub used_stale_sidecar: bool,
    /// True if read-only/full storage write failed closed without partial corruption.
    pub storage_write_failed_closed: bool,
    /// True if missing/corrupt/replaced sidecar fell back cleanly to cold capture.
    pub fell_back_to_cold_capture: bool,
    /// True if halted AP woke immediately for S3/shutdown/quiesce.
    pub s3_or_shutdown_wake_honored: bool,
    /// Count of leaked pages or capability grants (must be `0`).
    pub leaked_pages_or_grants: u32,
}

/// Fail-closed error returned by [`VtxDualPolicyResilienceGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualPolicyError {
    /// Sidecar/storage error blocked program launch or skipped cold fallback.
    LaunchBlockedBySidecarOrStorage,
    /// Stale or corrupt sidecar poisoned guest startup after image replacement or corruption.
    StaleSidecarPoisoning,
    /// Read-only or full storage error failed to fail closed cleanly.
    StorageErrorNotFailClosed,
    /// Halted-AP 100 ms sleep masked an S3, shutdown, or quiesce wake.
    HaltedApMaskedS3ShutdownWake,
    /// Pages or capability grants leaked during fallback or teardown.
    LeakedPagesOrGrants,
}

/// Enforces corrupt/missing sidecar cold fallback, non-blocking read-only/full storage fail-closed
/// behavior, image-replacement invalidation, and halted-AP S3/shutdown wake delivery (`0` allocs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxDualPolicyResilienceGate {
    /// Corrupt or missing sidecar cold fallbacks verified.
    pub corrupt_sidecar_fallbacks_ok: u32,
    /// Non-blocking read-only/full storage fail-closed runs verified.
    pub ro_storage_nonblocking_ok: u32,
    /// Image-replacement stale sidecar invalidations verified.
    pub image_replaced_invalidations_ok: u32,
    /// Halted-AP S3/shutdown/quiesce wake deliveries verified.
    pub s3_shutdown_wakes_ok: u32,
    /// Cumulative leaked pages or grants across passing runs (must remain `0`).
    pub leaked_pages_or_grants_total: u64,
    /// Rejected launch-blocked / storage-not-fail-closed probes.
    pub launch_blocked_rejects: u32,
    /// Rejected stale-sidecar poisoning probes.
    pub stale_sidecar_rejects: u32,
    /// Rejected masked S3/shutdown wake probes.
    pub s3_masked_wake_rejects: u32,
    /// Rejected page/grant leak probes.
    pub leak_rejects: u32,
    /// Cumulative fail-closed rejections across all checks.
    pub invalid_probes_rejected: u64,
}

impl Default for VtxDualPolicyResilienceGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxDualPolicyResilienceGate {
    /// Creates an empty zero-allocation dual-policy resilience gate.
    pub fn new() -> Self {
        Self {
            corrupt_sidecar_fallbacks_ok: 0,
            ro_storage_nonblocking_ok: 0,
            image_replaced_invalidations_ok: 0,
            s3_shutdown_wakes_ok: 0,
            leaked_pages_or_grants_total: 0,
            launch_blocked_rejects: 0,
            stale_sidecar_rejects: 0,
            s3_masked_wake_rejects: 0,
            leak_rejects: 0,
            invalid_probes_rejected: 0,
        }
    }

    /// Audits one multi-boot dual-policy resilience scenario.
    pub fn audit_resilience(&mut self, audit: DualPolicyAudit) -> Result<(), DualPolicyError> {
        if audit.leaked_pages_or_grants != 0 {
            self.leak_rejects = self.leak_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DualPolicyError::LeakedPagesOrGrants);
        }
        if audit.used_stale_sidecar {
            self.stale_sidecar_rejects = self.stale_sidecar_rejects.saturating_add(1);
            self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
            return Err(DualPolicyError::StaleSidecarPoisoning);
        }
        match audit.scenario {
            DualPolicyScenario::CorruptOrMissingSidecarFallback => {
                if !audit.launch_succeeded || !audit.fell_back_to_cold_capture {
                    self.launch_blocked_rejects = self.launch_blocked_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(DualPolicyError::LaunchBlockedBySidecarOrStorage);
                }
                self.corrupt_sidecar_fallbacks_ok =
                    self.corrupt_sidecar_fallbacks_ok.saturating_add(1);
            }
            DualPolicyScenario::ReadOnlyOrFullStorageNoBlock => {
                if !audit.launch_succeeded {
                    self.launch_blocked_rejects = self.launch_blocked_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(DualPolicyError::LaunchBlockedBySidecarOrStorage);
                }
                if !audit.storage_write_failed_closed {
                    self.launch_blocked_rejects = self.launch_blocked_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(DualPolicyError::StorageErrorNotFailClosed);
                }
                self.ro_storage_nonblocking_ok = self.ro_storage_nonblocking_ok.saturating_add(1);
            }
            DualPolicyScenario::ImageReplacedSidecarInvalidated => {
                if !audit.launch_succeeded || !audit.fell_back_to_cold_capture {
                    self.stale_sidecar_rejects = self.stale_sidecar_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(DualPolicyError::StaleSidecarPoisoning);
                }
                self.image_replaced_invalidations_ok =
                    self.image_replaced_invalidations_ok.saturating_add(1);
            }
            DualPolicyScenario::HaltedApS3ShutdownWakeHonored => {
                if !audit.s3_or_shutdown_wake_honored || !audit.launch_succeeded {
                    self.s3_masked_wake_rejects = self.s3_masked_wake_rejects.saturating_add(1);
                    self.invalid_probes_rejected = self.invalid_probes_rejected.saturating_add(1);
                    return Err(DualPolicyError::HaltedApMaskedS3ShutdownWake);
                }
                self.s3_shutdown_wakes_ok = self.s3_shutdown_wakes_ok.saturating_add(1);
            }
        }
        Ok(())
    }

    /// Clearing zero-allocation JSON writer for dual-policy resilience status.
    pub fn write_status_json_into(&self, out: &mut [u8]) -> Option<usize> {
        self.append_status_json_into(out, 0)
    }

    /// Prefix-safe zero-allocation JSON append starting at `offset`, preserving `out[..offset]`.
    pub fn append_status_json_into(&self, out: &mut [u8], offset: usize) -> Option<usize> {
        if offset > out.len() {
            return None;
        }
        let mut w = JsonSliceWriter::new(&mut out[offset..]);
        w.push_str("{\"corrupt\":")?;
        w.push_u64(u64::from(self.corrupt_sidecar_fallbacks_ok))?;
        w.push_str(",\"ro\":")?;
        w.push_u64(u64::from(self.ro_storage_nonblocking_ok))?;
        w.push_str(",\"repl\":")?;
        w.push_u64(u64::from(self.image_replaced_invalidations_ok))?;
        w.push_str(",\"s3\":")?;
        w.push_u64(u64::from(self.s3_shutdown_wakes_ok))?;
        w.push_str(",\"leaks\":")?;
        w.push_u64(self.leaked_pages_or_grants_total)?;
        w.push_str("}")?;
        offset.checked_add(w.pos)
    }
}

// ============================================================================
// Part 4: `CRNVTX40` AEAD Receipt Sealer (160 B, Cached AES-256-GCM, 0 Allocs)
// ============================================================================

/// Telemetry payload sealed inside one 160-byte `CRNVTX40` AEAD receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnVtx40Telemetry {
    /// True when all 4 physical Intel cores passed the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// True when live Intel `vtx.rs` halted-AP 100 ms & encrypted `start_pages` parity passed.
    pub vtx_phase40_parity_ok: bool,
    /// True when prefix-safe `append_json_into` preserved prior bytes intact.
    pub prefix_json_preserved_ok: bool,
    /// True when zero missed doorbells, zero guest RAM leaks, and zero grant leaks held.
    pub zero_wake_and_ram_leaks: bool,
    /// Halted-AP sleep selections verified on Core 0.
    pub sleep_decisions_ok: u32,
    /// `>= 5,000 ms` missed-wake burst trials verified on Core 0.
    pub doorbell_trials_ok: u32,
    /// Peak accepted idle wake frequency in Hz (`<= 30`).
    pub max_idle_wake_hz: u32,
    /// Peak accepted wake latency in microseconds (`<= 1,500`).
    pub max_wake_latency_us: u32,
    /// Total `start_pages` captures (GUI + headless + early close) verified on Core 1.
    pub start_pages_captures_ok: u32,
    /// Hysteresis zero-write skips verified on Core 1.
    pub hysteresis_skips_ok: u32,
    /// Worst accepted assisted first-start CoW faults (`<= 5,000`).
    pub max_first_start_cow_faults: u32,
    /// Worst accepted assisted `lock_wait_us` (`<= 12,000`).
    pub max_assisted_lock_wait_us: u32,
    /// Total dual-policy resilience cycles verified on Core 2.
    pub resilience_cycles_ok: u32,
    /// Real Linux 6.18.65 interactive p99 latency on Core 3 (`< 8,330 us`).
    pub interactive_p99_us: u64,
    /// Total fail-closed adversarial rejections across Cores 0–2.
    pub total_invalid_probes_rejected: u64,
    /// Cmdline-bound stored-base SHA-256 identity digest.
    pub base_identity_sha256: [u8; 32],
    /// Lower 16 bytes of the OVMF Zygote digest.
    pub peer_digest_lo: [u8; 16],
}

/// Fail-closed error returned by [`CrnVtx40ReceiptSealer`] and [`verify_crnvtx40_receipt_noalloc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt40Error {
    /// All-zero encryption key rejected.
    InvalidKey,
    /// Caller buffer does not match `CRNVTX40_RECEIPT_BYTES` (`160 B`).
    InvalidBufferLen,
    /// Nonce counter reached saturation.
    NonceExhausted,
    /// Missing or mismatched `"CRNVTX40"` magic header.
    BadMagic,
    /// Unsupported wire version.
    UnsupportedVersion,
    /// AEAD authentication tag verification failed.
    AuthFailed,
    /// Inner CRC32 or reserved-field check failed after decryption.
    CorruptPayload,
}

/// Cached AES-256-GCM sealer & verifier for 160-byte `CRNVTX40` receipts (`0` steady-state allocs).
pub struct CrnVtx40ReceiptSealer {
    cipher: Aes256Gcm,
    nonce_seq: u64,
}

impl CrnVtx40ReceiptSealer {
    /// Initializes a cached AES-256-GCM receipt sealer, rejecting an all-zero key.
    pub fn new(key: [u8; 32]) -> Result<Self, Receipt40Error> {
        if is_all_zero(&key) {
            return Err(Receipt40Error::InvalidKey);
        }
        Ok(Self {
            cipher: Aes256Gcm::new_from_slice(&key).map_err(|_| Receipt40Error::InvalidKey)?,
            nonce_seq: 1,
        })
    }

    /// Seals `telem` into a 160-byte AEAD `CRNVTX40` receipt in place (`0` allocs).
    pub fn encode_receipt_into(
        &mut self,
        telem: &CrnVtx40Telemetry,
        out: &mut [u8],
    ) -> Result<usize, Receipt40Error> {
        if out.len() != CRNVTX40_RECEIPT_BYTES {
            return Err(Receipt40Error::InvalidBufferLen);
        }
        let seq = self.nonce_seq;
        self.nonce_seq = seq.checked_add(1).ok_or(Receipt40Error::NonceExhausted)?;

        out[0..8].copy_from_slice(&CRNVTX40_MAGIC);
        out[8..12].copy_from_slice(&CRNVTX40_VERSION.to_le_bytes());
        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[0..8].copy_from_slice(&seq.to_le_bytes());
        nonce_bytes[8..12].copy_from_slice(b"VX40");
        out[12..24].copy_from_slice(&nonce_bytes);

        let mut plain = [0u8; 120];
        pack_telemetry(telem, &mut plain);
        let mut aad = [0u8; 24];
        aad.copy_from_slice(&out[0..24]);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let tag = self
            .cipher
            .encrypt_in_place_detached(nonce, &aad, &mut plain)
            .map_err(|_| Receipt40Error::AuthFailed)?;
        out[24..144].copy_from_slice(&plain);
        out[144..160].copy_from_slice(tag.as_slice());
        Ok(CRNVTX40_RECEIPT_BYTES)
    }

    /// Authenticates and decodes a 160-byte `CRNVTX40` receipt using the cached schedule (`0` allocs).
    pub fn verify_receipt_noalloc(
        &self,
        receipt: &[u8],
    ) -> Result<CrnVtx40Telemetry, Receipt40Error> {
        verify_with_cipher(&self.cipher, receipt)
    }
}

/// One-shot cold verification of a 160-byte `CRNVTX40` AEAD receipt (`0` allocs).
pub fn verify_crnvtx40_receipt_noalloc(
    key: &[u8; 32],
    receipt: &[u8],
) -> Result<CrnVtx40Telemetry, Receipt40Error> {
    if is_all_zero(key) {
        return Err(Receipt40Error::InvalidKey);
    }
    let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| Receipt40Error::InvalidKey)?;
    verify_with_cipher(&cipher, receipt)
}

fn pack_telemetry(t: &CrnVtx40Telemetry, plain: &mut [u8; 120]) {
    let flags = u8::from(t.all_4_simultaneous)
        | (u8::from(t.vtx_phase40_parity_ok) << 1)
        | (u8::from(t.prefix_json_preserved_ok) << 2)
        | (u8::from(t.zero_wake_and_ram_leaks) << 3);
    plain[0] = flags;
    plain[1..4].fill(0);
    plain[4..8].copy_from_slice(&t.sleep_decisions_ok.to_le_bytes());
    plain[8..12].copy_from_slice(&t.doorbell_trials_ok.to_le_bytes());
    plain[12..16].copy_from_slice(&t.max_idle_wake_hz.to_le_bytes());
    plain[16..20].copy_from_slice(&t.max_wake_latency_us.to_le_bytes());
    plain[20..24].copy_from_slice(&t.start_pages_captures_ok.to_le_bytes());
    plain[24..28].copy_from_slice(&t.hysteresis_skips_ok.to_le_bytes());
    plain[28..32].copy_from_slice(&t.max_first_start_cow_faults.to_le_bytes());
    plain[32..36].copy_from_slice(&t.max_assisted_lock_wait_us.to_le_bytes());
    plain[36..40].copy_from_slice(&t.resilience_cycles_ok.to_le_bytes());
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
) -> Result<CrnVtx40Telemetry, Receipt40Error> {
    if receipt.len() != CRNVTX40_RECEIPT_BYTES {
        return Err(Receipt40Error::InvalidBufferLen);
    }
    if receipt[0..8] != CRNVTX40_MAGIC {
        return Err(Receipt40Error::BadMagic);
    }
    let ver = u32::from_le_bytes([receipt[8], receipt[9], receipt[10], receipt[11]]);
    if ver != CRNVTX40_VERSION {
        return Err(Receipt40Error::UnsupportedVersion);
    }
    let nonce = Nonce::from_slice(&receipt[12..24]);
    let tag = Tag::from_slice(&receipt[144..160]);
    let mut plain = [0u8; 120];
    plain.copy_from_slice(&receipt[24..144]);
    cipher
        .decrypt_in_place_detached(nonce, &receipt[0..24], &mut plain, tag)
        .map_err(|_| Receipt40Error::AuthFailed)?;

    if plain[1..4] != [0u8; 3]
        || (plain[0] & !0x0F) != 0
        || plain[40..48] != [0u8; 8]
        || plain[112..116] != [0u8; 4]
    {
        return Err(Receipt40Error::CorruptPayload);
    }
    let stored_crc = u32::from_le_bytes([plain[116], plain[117], plain[118], plain[119]]);
    if stored_crc != crc32_ieee_fast(&plain[0..116]) {
        return Err(Receipt40Error::CorruptPayload);
    }
    let mut base_identity_sha256 = [0u8; 32];
    base_identity_sha256.copy_from_slice(&plain[64..96]);
    let mut peer_digest_lo = [0u8; 16];
    peer_digest_lo.copy_from_slice(&plain[96..112]);
    let flags = plain[0];
    Ok(CrnVtx40Telemetry {
        all_4_simultaneous: (flags & 1) != 0,
        vtx_phase40_parity_ok: (flags & 2) != 0,
        prefix_json_preserved_ok: (flags & 4) != 0,
        zero_wake_and_ram_leaks: (flags & 8) != 0,
        sleep_decisions_ok: u32::from_le_bytes([plain[4], plain[5], plain[6], plain[7]]),
        doorbell_trials_ok: u32::from_le_bytes([plain[8], plain[9], plain[10], plain[11]]),
        max_idle_wake_hz: u32::from_le_bytes([plain[12], plain[13], plain[14], plain[15]]),
        max_wake_latency_us: u32::from_le_bytes([plain[16], plain[17], plain[18], plain[19]]),
        start_pages_captures_ok: u32::from_le_bytes([plain[20], plain[21], plain[22], plain[23]]),
        hysteresis_skips_ok: u32::from_le_bytes([plain[24], plain[25], plain[26], plain[27]]),
        max_first_start_cow_faults: u32::from_le_bytes([
            plain[28], plain[29], plain[30], plain[31],
        ]),
        max_assisted_lock_wait_us: u32::from_le_bytes([plain[32], plain[33], plain[34], plain[35]]),
        resilience_cycles_ok: u32::from_le_bytes([plain[36], plain[37], plain[38], plain[39]]),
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
// Part 5: End-to-End Phase 40 Summary & Prefix-Safe Zero-Alloc JSON Serializer
// ============================================================================

/// Fail-closed 4-core simultaneous Phase 40 summary (`CRNVTX40`, Probe #39).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxHaltedSleepStartPagesSummary {
    /// True if embedded real Linux 6.18.65 `bzImage` booted in Stage 1.
    pub real_linux_present: bool,
    /// True if embedded unmodified 4 MiB EDK2 `OVMF.4m.fd` booted in Stage 1.
    pub ovmf_present: bool,
    /// True if live Intel `vtx.rs` halted-AP 100 ms & encrypted `start_pages` sidecar parity passed.
    pub vtx_phase40_parity_ok: bool,
    /// VM arena bytes after Stage 1 teardown (`== 0`).
    pub arena_bytes_mid: u64,
    /// True when all 4 physical Intel cores entered the live simultaneous barrier.
    pub all_4_simultaneous: bool,
    /// Physical LAPIC ID executing Core 0 halted-AP 100 ms idle-wake gate.
    pub halted_sleep_host_apic: u32,
    /// Physical LAPIC ID executing Core 1 OVMF + encrypted `start_pages` persistence gate.
    pub ovmf_start_pages_host_apic: u32,
    /// Physical LAPIC ID executing Core 2 dual-policy sidecar/storage/S3 resilience gate.
    pub resilience_host_apic: u32,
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
    /// Valid halted-AP 100 ms sleep decisions verified on Core 0.
    pub sleep_decisions_ok: u32,
    /// Valid earlier-deadline / pending-IRQ clamp decisions verified on Core 0.
    pub clamped_deadline_ok: u32,
    /// Valid `>= 5,000 ms` missed-wake burst trials passing on Core 0.
    pub doorbell_trials_ok: u32,
    /// Cumulative doorbells / virtqueue kicks delivered cleanly on Core 0.
    pub total_doorbells_delivered: u64,
    /// Peak accepted idle wake frequency in Hz (`<= 30`).
    pub max_idle_wake_hz: u32,
    /// Peak accepted wake latency in microseconds (`<= 1,500`).
    pub max_wake_latency_us: u64,
    /// Missed doorbells observed (`== 0`).
    pub missed_doorbells: u32,
    /// Rejected legacy `16 ms` ceiling regression probes.
    pub legacy_16ms_rejects: u32,
    /// Rejected missed-earlier-deadline / sleep-past-IRQ probes.
    pub missed_deadline_rejects: u32,
    /// Rejected `> 30 Hz` idle-wake-rate probes.
    pub wake_hz_rejects: u32,
    /// Rejected missed-doorbell / dropped-timer probes.
    pub missed_doorbell_rejects: u32,
    /// GUI `1,000 ms` after-first-picture `start_pages` captures verified.
    pub gui_captures_ok: u32,
    /// Headless `30,000 ms` after-start `start_pages` captures verified.
    pub headless_captures_ok: u32,
    /// Early-close immediate `start_pages` captures verified.
    pub early_close_captures_ok: u32,
    /// Zero-write `> 1/8` hysteresis skips verified.
    pub hysteresis_skips_ok: u32,
    /// Delta-triggered `> 1/8` sidecar rewrites verified.
    pub hysteresis_rewrites_ok: u32,
    /// True if encrypted 352-byte AEAD `start_pages` sidecar round-tripped cleanly.
    pub sidecar_aead_ok: bool,
    /// True if 1-bit tamper & wrong image-hash probes on the sidecar failed closed.
    pub sidecar_tamper_rejected: bool,
    /// First-start CoW fault & `lock_wait_us` drop audits verified.
    pub cow_audits_ok: u32,
    /// Worst accepted assisted first-start CoW faults (`<= 5,000`).
    pub max_first_start_cow_faults: u32,
    /// Lowest observed cold unassisted CoW baseline (`>= 38,000`).
    pub min_cold_cow_faults: u32,
    /// Worst accepted assisted `lock_wait_us` (`<= 12,000`).
    pub max_assisted_lock_wait_us: u64,
    /// Lowest observed cold `lock_wait_us` baseline (`>= 85,000`).
    pub min_cold_lock_wait_us: u64,
    /// Leaked guest RAM bytes after pre-copy (`== 0`).
    pub leaked_guest_ram_bytes: u64,
    /// Rejected premature capture-trigger timing probes.
    pub trigger_timing_rejects: u32,
    /// Rejected `> 1/8` delta-hysteresis violations.
    pub hysteresis_rejects: u32,
    /// Rejected CoW fault overrun / lock-wait regression / RAM leak probes.
    pub cow_or_lock_rejects: u32,
    /// Corrupt or missing sidecar cold fallbacks verified on Core 2.
    pub corrupt_sidecar_fallbacks_ok: u32,
    /// Non-blocking read-only/full storage fail-closed runs verified on Core 2.
    pub ro_storage_nonblocking_ok: u32,
    /// Image-replacement stale sidecar invalidations verified on Core 2.
    pub image_replaced_invalidations_ok: u32,
    /// Halted-AP S3/shutdown/quiesce wake deliveries verified on Core 2.
    pub s3_shutdown_wakes_ok: u32,
    /// Leaked pages or capability grants across Core 2 (`== 0`).
    pub leaked_pages_or_grants: u64,
    /// Rejected launch-blocked / storage-not-fail-closed probes.
    pub launch_blocked_rejects: u32,
    /// Rejected stale-sidecar poisoning probes.
    pub stale_sidecar_rejects: u32,
    /// Rejected masked S3/shutdown wake probes.
    pub s3_masked_wake_rejects: u32,
    /// Rejected page/grant leak probes.
    pub leak_rejects: u32,
    /// Total fail-closed adversarial rejections across Cores 0–2 (`>= 1,280`).
    pub total_invalid_probes_rejected: u64,
    /// True when prefix-safe `append_json_into` preserved prior prefix bytes.
    pub prefix_json_preserved_ok: bool,
    /// True when 160-byte AEAD `CRNVTX40` receipt sealed & verified (cached + cold).
    pub crnvtx40_receipt_ok: bool,
    /// True when 1-bit tamper on `CRNVTX40` receipt was rejected fail-closed.
    pub crnvtx40_tamper_rejected: bool,
    /// VM arena bytes remaining after full teardown (`== 0`).
    pub arena_bytes_after: u64,
}

impl VtxHaltedSleepStartPagesSummary {
    /// Fail-closed verification across every Phase 40 bare-metal invariant.
    pub fn verify(&self) -> bool {
        let apics = [
            self.halted_sleep_host_apic,
            self.ovmf_start_pages_host_apic,
            self.resilience_host_apic,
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
        self.vtx_phase40_parity_ok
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
            && self.interactive_p99_us < VTX_P40_INTERACTIVE_P99_BUDGET_US
            && self.interactive_budget_violations == 0
            && self.sleep_decisions_ok >= 120
            && self.clamped_deadline_ok >= 60
            && self.doorbell_trials_ok >= 40
            && self.total_doorbells_delivered >= 4_000
            && self.max_idle_wake_hz > 0
            && self.max_idle_wake_hz <= VTX_MAX_IDLE_WAKE_HZ
            && self.max_wake_latency_us > 0
            && self.max_wake_latency_us <= VTX_MAX_WAKE_LATENCY_US
            && self.missed_doorbells == 0
            && self.legacy_16ms_rejects >= 80
            && self.missed_deadline_rejects >= 80
            && self.wake_hz_rejects >= 80
            && self.missed_doorbell_rejects >= 160
            && self.gui_captures_ok >= 40
            && self.headless_captures_ok >= 40
            && self.early_close_captures_ok >= 40
            && self.hysteresis_skips_ok >= 60
            && self.hysteresis_rewrites_ok >= 60
            && self.sidecar_aead_ok
            && self.sidecar_tamper_rejected
            && self.cow_audits_ok >= 80
            && self.max_first_start_cow_faults > 0
            && self.max_first_start_cow_faults <= VTX_START_PAGES_MAX_FIRST_START_COW_FAULTS
            && self.min_cold_cow_faults >= VTX_START_PAGES_MIN_COLD_COW_FAULTS
            && self.max_first_start_cow_faults < self.min_cold_cow_faults
            && self.max_assisted_lock_wait_us > 0
            && self.max_assisted_lock_wait_us <= VTX_START_PAGES_MAX_LOCK_WAIT_US
            && self.min_cold_lock_wait_us >= VTX_START_PAGES_MIN_COLD_LOCK_WAIT_US
            && self.max_assisted_lock_wait_us < self.min_cold_lock_wait_us
            && self.leaked_guest_ram_bytes == 0
            && self.trigger_timing_rejects >= 160
            && self.hysteresis_rejects >= 160
            && self.cow_or_lock_rejects >= 160
            && self.corrupt_sidecar_fallbacks_ok >= 60
            && self.ro_storage_nonblocking_ok >= 60
            && self.image_replaced_invalidations_ok >= 60
            && self.s3_shutdown_wakes_ok >= 60
            && self.leaked_pages_or_grants == 0
            && self.launch_blocked_rejects >= 160
            && self.stale_sidecar_rejects >= 80
            && self.s3_masked_wake_rejects >= 80
            && self.leak_rejects >= 80
            && self.total_invalid_probes_rejected >= 1_280
            && self.prefix_json_preserved_ok
            && self.crnvtx40_receipt_ok
            && self.crnvtx40_tamper_rejected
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
        w.push_str(", \"vtx_phase40_parity_ok\": ")?;
        w.push_bool(self.vtx_phase40_parity_ok)?;
        w.push_str(", \"arena_bytes_mid\": ")?;
        w.push_u64(self.arena_bytes_mid)?;
        w.push_str(", \"all_4_simultaneous\": ")?;
        w.push_bool(self.all_4_simultaneous)?;
        w.push_str(", \"halted_sleep_host_apic\": ")?;
        w.push_u64(u64::from(self.halted_sleep_host_apic))?;
        w.push_str(", \"ovmf_start_pages_host_apic\": ")?;
        w.push_u64(u64::from(self.ovmf_start_pages_host_apic))?;
        w.push_str(", \"resilience_host_apic\": ")?;
        w.push_u64(u64::from(self.resilience_host_apic))?;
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
        w.push_str(", \"sleep_decisions_ok\": ")?;
        w.push_u64(u64::from(self.sleep_decisions_ok))?;
        w.push_str(", \"clamped_deadline_ok\": ")?;
        w.push_u64(u64::from(self.clamped_deadline_ok))?;
        w.push_str(", \"doorbell_trials_ok\": ")?;
        w.push_u64(u64::from(self.doorbell_trials_ok))?;
        w.push_str(", \"total_doorbells_delivered\": ")?;
        w.push_u64(self.total_doorbells_delivered)?;
        w.push_str(", \"max_idle_wake_hz\": ")?;
        w.push_u64(u64::from(self.max_idle_wake_hz))?;
        w.push_str(", \"max_wake_latency_us\": ")?;
        w.push_u64(self.max_wake_latency_us)?;
        w.push_str(", \"missed_doorbells\": ")?;
        w.push_u64(u64::from(self.missed_doorbells))?;
        w.push_str(", \"legacy_16ms_rejects\": ")?;
        w.push_u64(u64::from(self.legacy_16ms_rejects))?;
        w.push_str(", \"missed_deadline_rejects\": ")?;
        w.push_u64(u64::from(self.missed_deadline_rejects))?;
        w.push_str(", \"wake_hz_rejects\": ")?;
        w.push_u64(u64::from(self.wake_hz_rejects))?;
        w.push_str(", \"missed_doorbell_rejects\": ")?;
        w.push_u64(u64::from(self.missed_doorbell_rejects))?;
        w.push_str(", \"gui_captures_ok\": ")?;
        w.push_u64(u64::from(self.gui_captures_ok))?;
        w.push_str(", \"headless_captures_ok\": ")?;
        w.push_u64(u64::from(self.headless_captures_ok))?;
        w.push_str(", \"early_close_captures_ok\": ")?;
        w.push_u64(u64::from(self.early_close_captures_ok))?;
        w.push_str(", \"hysteresis_skips_ok\": ")?;
        w.push_u64(u64::from(self.hysteresis_skips_ok))?;
        w.push_str(", \"hysteresis_rewrites_ok\": ")?;
        w.push_u64(u64::from(self.hysteresis_rewrites_ok))?;
        w.push_str(", \"sidecar_aead_ok\": ")?;
        w.push_bool(self.sidecar_aead_ok)?;
        w.push_str(", \"sidecar_tamper_rejected\": ")?;
        w.push_bool(self.sidecar_tamper_rejected)?;
        w.push_str(", \"cow_audits_ok\": ")?;
        w.push_u64(u64::from(self.cow_audits_ok))?;
        w.push_str(", \"max_first_start_cow_faults\": ")?;
        w.push_u64(u64::from(self.max_first_start_cow_faults))?;
        w.push_str(", \"min_cold_cow_faults\": ")?;
        w.push_u64(u64::from(self.min_cold_cow_faults))?;
        w.push_str(", \"max_assisted_lock_wait_us\": ")?;
        w.push_u64(self.max_assisted_lock_wait_us)?;
        w.push_str(", \"min_cold_lock_wait_us\": ")?;
        w.push_u64(self.min_cold_lock_wait_us)?;
        w.push_str(", \"leaked_guest_ram_bytes\": ")?;
        w.push_u64(self.leaked_guest_ram_bytes)?;
        w.push_str(", \"trigger_timing_rejects\": ")?;
        w.push_u64(u64::from(self.trigger_timing_rejects))?;
        w.push_str(", \"hysteresis_rejects\": ")?;
        w.push_u64(u64::from(self.hysteresis_rejects))?;
        w.push_str(", \"cow_or_lock_rejects\": ")?;
        w.push_u64(u64::from(self.cow_or_lock_rejects))?;
        w.push_str(", \"corrupt_sidecar_fallbacks_ok\": ")?;
        w.push_u64(u64::from(self.corrupt_sidecar_fallbacks_ok))?;
        w.push_str(", \"ro_storage_nonblocking_ok\": ")?;
        w.push_u64(u64::from(self.ro_storage_nonblocking_ok))?;
        w.push_str(", \"image_replaced_invalidations_ok\": ")?;
        w.push_u64(u64::from(self.image_replaced_invalidations_ok))?;
        w.push_str(", \"s3_shutdown_wakes_ok\": ")?;
        w.push_u64(u64::from(self.s3_shutdown_wakes_ok))?;
        w.push_str(", \"leaked_pages_or_grants\": ")?;
        w.push_u64(self.leaked_pages_or_grants)?;
        w.push_str(", \"launch_blocked_rejects\": ")?;
        w.push_u64(u64::from(self.launch_blocked_rejects))?;
        w.push_str(", \"stale_sidecar_rejects\": ")?;
        w.push_u64(u64::from(self.stale_sidecar_rejects))?;
        w.push_str(", \"s3_masked_wake_rejects\": ")?;
        w.push_u64(u64::from(self.s3_masked_wake_rejects))?;
        w.push_str(", \"leak_rejects\": ")?;
        w.push_u64(u64::from(self.leak_rejects))?;
        w.push_str(", \"total_invalid_probes_rejected\": ")?;
        w.push_u64(self.total_invalid_probes_rejected)?;
        w.push_str(", \"prefix_json_preserved_ok\": ")?;
        w.push_bool(self.prefix_json_preserved_ok)?;
        w.push_str(", \"crnvtx40_receipt_ok\": ")?;
        w.push_bool(self.crnvtx40_receipt_ok)?;
        w.push_str(", \"crnvtx40_tamper_rejected\": ")?;
        w.push_bool(self.crnvtx40_tamper_rejected)?;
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
