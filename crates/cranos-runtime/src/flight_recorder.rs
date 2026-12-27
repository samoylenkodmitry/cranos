#![forbid(unsafe_code)]
//! Bare-metal kernel flight recorder, watchdog post-mortem store, and boot-loop Safe-Mode guard
//! (`#2`, `#602`, `#1`).
//!
//! Pure safe `no_std + alloc` post-mortem diagnostics engine with zero hot-path allocations:
//! - Fixed 256-slot overwrite ring buffer (`FlightRecorder`) capturing compact timestamped kernel
//!   milestones, display mode changes, GPU faults, desktop pause spikes, thermal throttles,
//!   watchdog pre-timeouts, kernel panics, S3 suspend/resume, warm handoffs, and clean shutdowns.
//! - Deterministic previous-boot classification (`CleanShutdown`, `WarmHandoff`, `KernelPanic`,
//!   `WatchdogReset`, `UnexpectedPowerLoss`) and rolling-window boot-loop Safe-Mode guard
//!   (`unclean_streak >= 3` within `300 s` disables auto-start, forces safe display mode, and
//!   defers GPU service; a single healthy boot reaching stability dwell clears the streak).
//! - Two-bank CRC32-authenticated crash-survival store (`CRNFLT01`) with strict PII/secret
//!   scrubbing so mid-write power loss never destroys the previous valid post-mortem record.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;
use crate::openai_sse::push_u64_dec;

/// Flight recorder schema and telemetry version.
pub const FLIGHT_RECORDER_VERSION: u32 = 1;
/// Binary magic header for CRC32-authenticated two-bank crash-survival blobs.
pub const FLIGHT_STORE_MAGIC: &[u8; 8] = b"CRNFLT01";
/// Current on-disk binary format version for `CRNFLT01`.
pub const FLIGHT_STORE_VERSION: u32 = 1;
/// Alternating two-bank ESP paths guaranteeing atomic crash-safe replacement.
pub const FLIGHT_STORE_BANKS: [&str; 2] = ["/esp/CRANFLT0.DAT", "/esp/CRANFLT1.DAT"];
/// Fixed capacity of the zero-allocation flight event overwrite ring.
pub const FLIGHT_RING_CAPACITY: usize = 256;
const _: () = assert!(FLIGHT_RING_CAPACITY.is_power_of_two());
/// Maximum retained completed boot history entries in a persisted snapshot.
pub const MAX_RETAINED_BOOT_RECORDS: usize = 32;
/// Maximum retained consecutive unclean timestamps tracked for rolling-window boot-loop guard.
pub const MAX_UNCLEAN_TIMESTAMPS: usize = 32;
/// Maximum encoded size of one `CRNFLT01` bank blob.
pub const MAX_FLIGHT_STORE_BYTES: usize = 64 * 1024;
/// Default consecutive unclean boots within window required to trigger Safe Mode.
pub const DEFAULT_BOOT_LOOP_THRESHOLD: u8 = 3;
/// Default rolling boot-loop detection window in seconds (`300 s` = 5 minutes).
pub const DEFAULT_BOOT_LOOP_WINDOW_SECS: u64 = 300;
/// Default healthy desktop stability dwell required before clearing `unclean_streak` (`15 s`).
pub const DEFAULT_STABILITY_DWELL_US: u64 = 15_000_000;
/// Maximum length of a sanitized diagnostic tag string.
pub const MAX_SANITIZED_TAG_LEN: usize = 32;

/// Event classification recorded in the zero-allocation kernel flight ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FlightEventKind {
    /// Boot initialization stage milestone.
    BootMilestone = 1,
    /// Display mode, resolution, or connector change.
    DisplayModeChange = 2,
    /// GPU fault, MMU error, or PCIe FLR reset event.
    GpuFaultOrReset = 3,
    /// Desktop compositor frame-time stall or pause spike.
    DesktopPauseSpike = 4,
    /// CPU/GPU thermal back-off or hard pause transition.
    ThermalThrottle = 5,
    /// Isolated Linux/Windows container fault or restart.
    ContainerFault = 6,
    /// Hardware watchdog pre-timeout NMI/warning before reset.
    WatchdogPreTimeout = 7,
    /// Unrecoverable kernel panic with code and hashed PC.
    KernelPanic = 8,
    /// ACPI S3 suspend entry or resume milestone.
    S3SuspendResume = 9,
    /// Warm kernel handoff (kexec-style self-reboot).
    WarmHandoff = 10,
    /// Clean kernel shutdown or deliberate cold reboot.
    CleanShutdown = 11,
}

impl FlightEventKind {
    /// Decodes a wire `u8` discriminant.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::BootMilestone),
            2 => Some(Self::DisplayModeChange),
            3 => Some(Self::GpuFaultOrReset),
            4 => Some(Self::DesktopPauseSpike),
            5 => Some(Self::ThermalThrottle),
            6 => Some(Self::ContainerFault),
            7 => Some(Self::WatchdogPreTimeout),
            8 => Some(Self::KernelPanic),
            9 => Some(Self::S3SuspendResume),
            10 => Some(Self::WarmHandoff),
            11 => Some(Self::CleanShutdown),
            _ => None,
        }
    }

    /// Canonical lowercase event kind string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BootMilestone => "boot_milestone",
            Self::DisplayModeChange => "display_mode_change",
            Self::GpuFaultOrReset => "gpu_fault_or_reset",
            Self::DesktopPauseSpike => "desktop_pause_spike",
            Self::ThermalThrottle => "thermal_throttle",
            Self::ContainerFault => "container_fault",
            Self::WatchdogPreTimeout => "watchdog_pre_timeout",
            Self::KernelPanic => "kernel_panic",
            Self::S3SuspendResume => "s3_suspend_resume",
            Self::WarmHandoff => "warm_handoff",
            Self::CleanShutdown => "clean_shutdown",
        }
    }
}

/// Compact fixed-size flight event stored in the 256-slot overwrite ring with zero allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlightEvent {
    /// Strictly monotonic 1-based sequence number within the current boot.
    pub seq: u64,
    /// Kernel monotonic uptime in microseconds when recorded.
    pub uptime_us: u64,
    /// Logical CPU core identifier that emitted the event.
    pub cpu_id: u16,
    /// Event kind discriminant.
    pub kind: FlightEventKind,
    /// Subsystem-specific numeric status or error code.
    pub code: u32,
    /// Compact numeric argument 0 (for example hashed symbol/PC or duration).
    pub arg0: u64,
    /// Compact numeric argument 1.
    pub arg1: u64,
}

impl FlightEvent {
    const EMPTY: Self = Self {
        seq: 0,
        uptime_us: 0,
        cpu_id: 0,
        kind: FlightEventKind::BootMilestone,
        code: 0,
        arg0: 0,
        arg1: 0,
    };
}

/// Fixed-capacity 256-slot zero-allocation overwrite ring buffer for bare-metal diagnostics.
#[derive(Clone, Debug)]
pub struct FlightRecorder {
    boot_id: u64,
    slots: Vec<FlightEvent>,
    head: usize,
    len: usize,
    next_seq: u64,
    dropped_events_before_wrap: u64,
}

impl FlightRecorder {
    /// Allocates the fixed 256-slot ring once upfront so every subsequent [`Self::record`] call
    /// performs zero heap allocations.
    pub fn new(boot_id: u64) -> Self {
        Self {
            boot_id,
            slots: vec![FlightEvent::EMPTY; FLIGHT_RING_CAPACITY],
            head: 0,
            len: 0,
            next_seq: 1,
            dropped_events_before_wrap: 0,
        }
    }

    /// Reinitializes this recorder for `boot_id` reusing the existing 256-slot ring allocation.
    pub fn reset(&mut self, boot_id: u64) {
        self.boot_id = boot_id;
        self.head = 0;
        self.len = 0;
        self.next_seq = 1;
        self.dropped_events_before_wrap = 0;
    }

    /// Monotonic boot identifier associated with this recorder instance.
    pub const fn boot_id(&self) -> u64 {
        self.boot_id
    }

    /// Number of currently retained events (`0..=256`).
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no events have been recorded yet.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total events evicted due to ring wrap-around during this boot.
    pub const fn dropped_events_before_wrap(&self) -> u64 {
        self.dropped_events_before_wrap
    }

    /// Total events recorded during this boot (retained + dropped).
    pub const fn total_recorded(&self) -> u64 {
        self.next_seq.saturating_sub(1)
    }

    /// Records one compact timestamped event into the fixed 256-slot ring with zero allocations.
    pub fn record(
        &mut self,
        uptime_us: u64,
        cpu_id: u16,
        kind: FlightEventKind,
        code: u32,
        arg0: u64,
        arg1: u64,
    ) -> FlightEvent {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let ev = FlightEvent {
            seq,
            uptime_us,
            cpu_id,
            kind,
            code,
            arg0,
            arg1,
        };
        if self.len == FLIGHT_RING_CAPACITY {
            self.dropped_events_before_wrap = self.dropped_events_before_wrap.saturating_add(1);
        } else {
            self.len += 1;
        }
        self.slots[self.head] = ev;
        self.head = (self.head + 1) & (FLIGHT_RING_CAPACITY - 1);
        ev
    }

    /// Writes all retained events in chronological oldest-to-newest order into caller-owned `out`
    /// with zero steady-state allocations.
    pub fn ordered_events_into(&self, out: &mut Vec<FlightEvent>) {
        self.latest_events_into(self.len, out);
    }

    /// Returns all retained events in exact chronological oldest-to-newest order.
    pub fn ordered_events(&self) -> Vec<FlightEvent> {
        let mut out = Vec::with_capacity(self.len);
        self.ordered_events_into(&mut out);
        out
    }

    /// Writes the newest `max_count` retained events in chronological order into caller-owned `out`
    /// with zero steady-state allocations.
    pub fn latest_events_into(&self, max_count: usize, out: &mut Vec<FlightEvent>) {
        out.clear();
        let take = self.len.min(max_count);
        if take == 0 {
            return;
        }
        out.reserve(take);
        let oldest = if self.len == FLIGHT_RING_CAPACITY {
            self.head
        } else {
            0
        };
        let start = (oldest + (self.len - take)) & (FLIGHT_RING_CAPACITY - 1);
        let first = (FLIGHT_RING_CAPACITY - start).min(take);
        out.extend_from_slice(&self.slots[start..start + first]);
        if first < take {
            out.extend_from_slice(&self.slots[..take - first]);
        }
    }

    /// Returns the newest `max_count` retained events in chronological order.
    pub fn latest_events(&self, max_count: usize) -> Vec<FlightEvent> {
        let mut out = Vec::with_capacity(self.len.min(max_count));
        self.latest_events_into(max_count, &mut out);
        out
    }
}

/// Deterministic post-mortem classification of a completed or interrupted boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BootOutcome {
    /// Boot started and is currently running (unclosed on next startup => `UnexpectedPowerLoss`).
    InProgress,
    /// Boot exited via deliberate clean shutdown or cold reboot.
    CleanShutdown,
    /// Boot transitioned cleanly via warm kernel handoff (`#602`).
    WarmHandoff,
    /// Boot halted due to a recorded kernel panic (numeric code + hashed instruction pointer).
    KernelPanic {
        /// Numeric panic/exception code.
        code: u32,
        /// One-way 64-bit hash of the faulting symbol/PC (never raw secret memory).
        pc_hash: u64,
    },
    /// Boot was reset by the hardware watchdog after a pre-timeout event.
    WatchdogReset,
    /// Previous boot marker was never closed with shutdown, handoff, panic, or watchdog record.
    UnexpectedPowerLoss,
}

impl BootOutcome {
    /// Returns `true` for abnormal terminations that count toward the boot-loop Safe-Mode guard.
    pub const fn is_unclean(self) -> bool {
        matches!(
            self,
            Self::KernelPanic { .. } | Self::WatchdogReset | Self::UnexpectedPowerLoss
        )
    }

    /// Canonical lowercase outcome label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::CleanShutdown => "clean_shutdown",
            Self::WarmHandoff => "warm_handoff",
            Self::KernelPanic { .. } => "kernel_panic",
            Self::WatchdogReset => "watchdog_reset",
            Self::UnexpectedPowerLoss => "unexpected_power_loss",
        }
    }
}

/// Configurable thresholds for the rolling-window boot-loop Safe-Mode guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SafeModePolicy {
    /// Consecutive unclean boots inside `window_secs` required to enter Safe Mode (`default = 3`).
    pub unclean_streak_threshold: u8,
    /// Rolling window duration in seconds (`default = 300 s`).
    pub window_secs: u64,
    /// Healthy interactive desktop dwell in microseconds required before clearing streak (`default = 15 s`).
    pub stability_dwell_us: u64,
}

impl Default for SafeModePolicy {
    fn default() -> Self {
        Self {
            unclean_streak_threshold: DEFAULT_BOOT_LOOP_THRESHOLD,
            window_secs: DEFAULT_BOOT_LOOP_WINDOW_SECS,
            stability_dwell_us: DEFAULT_STABILITY_DWELL_US,
        }
    }
}

impl SafeModePolicy {
    /// Validates threshold ranges so Safe-Mode guard cannot be disabled or overflow.
    pub fn validate(self) -> Result<(), FlightError> {
        if self.unclean_streak_threshold == 0 || self.unclean_streak_threshold > 16 {
            return Err(FlightError::InvalidPolicy(
                "unclean_streak_threshold must be in 1..=16",
            ));
        }
        if self.window_secs < 10 || self.window_secs > 86_400 {
            return Err(FlightError::InvalidPolicy(
                "window_secs must be in 10..=86400",
            ));
        }
        if self.stability_dwell_us < 1_000 || self.stability_dwell_us > 300_000_000 {
            return Err(FlightError::InvalidPolicy(
                "stability_dwell_us must be in 1_000..=300_000_000",
            ));
        }
        Ok(())
    }
}

/// Action returned on startup by [`BootHistoryLedger::begin_boot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafeModeDecision {
    /// Proceed with normal boot configuration.
    NormalBoot,
    /// Consecutive unclean reset loop detected: enter fail-safe recovery configuration.
    EnterSafeMode {
        /// Number of recent consecutive unclean boots inside the rolling window.
        unclean_streak: u8,
        /// Classification of the most recent unclean boot.
        last_outcome: BootOutcome,
        /// Disable auto-starting third-party or user apps on boot.
        disable_boot_autostart: bool,
        /// Force safe conservative GOP/fallback display mode.
        force_safe_display_mode: bool,
        /// Defer GPU service VM and heavy GPU driver startup until user intervention.
        defer_gpu_service: bool,
    },
}

/// Persisted post-mortem summary for one boot cycle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootRecord {
    /// Strictly monotonic 1-based boot identifier.
    pub boot_id: u64,
    /// Boot start timestamp in Unix/RTC epoch seconds.
    pub started_epoch_secs: u64,
    /// Final recorded kernel uptime in microseconds.
    pub ended_uptime_us: u64,
    /// Classified outcome of this boot.
    pub outcome: BootOutcome,
    /// Whether this boot entered Safe Mode.
    pub safe_mode_entered: bool,
    /// Strictly sanitized bounded ASCII tag (never raw paths or secrets).
    pub sanitized_tag: String,
}

/// Stateful cross-boot ledger classifying previous boots and enforcing boot-loop Safe Mode.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BootHistoryLedger {
    last_boot_id: u64,
    active_boot: Option<BootRecord>,
    history: Vec<BootRecord>,
    unclean_streak: u8,
    unclean_timestamps_secs: Vec<u64>,
}

impl BootHistoryLedger {
    /// Creates an empty boot history ledger for first-ever startup.
    pub const fn new() -> Self {
        Self {
            last_boot_id: 0,
            active_boot: None,
            history: Vec::new(),
            unclean_streak: 0,
            unclean_timestamps_secs: Vec::new(),
        }
    }

    /// Most recently assigned boot identifier (`0` before first boot).
    pub const fn last_boot_id(&self) -> u64 {
        self.last_boot_id
    }

    /// Current consecutive unclean-boot streak inside the active rolling window.
    pub const fn unclean_streak(&self) -> u8 {
        self.unclean_streak
    }

    /// Currently running boot record, if `begin_boot` has been invoked.
    pub const fn active_boot(&self) -> Option<&BootRecord> {
        self.active_boot.as_ref()
    }

    /// Retained completed boot history (oldest to newest, bounded to 32 entries).
    pub fn history(&self) -> &[BootRecord] {
        &self.history
    }

    /// Classifies any unclosed prior boot using both its persisted marker and `prev_events`,
    /// updates the rolling-window `unclean_streak`, computes [`SafeModeDecision`], and opens a
    /// fresh `InProgress` boot record.
    pub fn begin_boot(
        &mut self,
        now_epoch_secs: u64,
        prev_events: &[FlightEvent],
        policy: SafeModePolicy,
    ) -> Result<(u64, Option<BootOutcome>, SafeModeDecision), FlightError> {
        policy.validate()?;

        let mut recycled_tag = String::new();
        let mut prev_classified: Option<BootOutcome> = None;
        if let Some(mut prev) = self.active_boot.take() {
            let classified = if prev.outcome == BootOutcome::InProgress {
                classify_from_events(prev_events)
            } else {
                prev.outcome
            };
            prev.outcome = classified;
            if prev.ended_uptime_us == 0
                && let Some(last_ev) = prev_events.last()
            {
                prev.ended_uptime_us = last_ev.uptime_us;
            }
            prev_classified = Some(classified);
            if self.history.len() >= MAX_RETAINED_BOOT_RECORDS {
                self.history.rotate_left(1);
                if let Some(slot) = self.history.last_mut() {
                    recycled_tag = core::mem::take(&mut slot.sanitized_tag);
                    recycled_tag.clear();
                    *slot = prev;
                }
            } else {
                self.history.push(prev);
            }

            if classified.is_unclean() {
                self.unclean_timestamps_secs.push(now_epoch_secs);
                let cutoff = now_epoch_secs.saturating_sub(policy.window_secs);
                self.unclean_timestamps_secs.retain(|&ts| ts >= cutoff);
                let excess = self
                    .unclean_timestamps_secs
                    .len()
                    .saturating_sub(MAX_UNCLEAN_TIMESTAMPS);
                if excess > 0 {
                    self.unclean_timestamps_secs.drain(..excess);
                }
                self.unclean_streak = self.unclean_timestamps_secs.len().min(255) as u8;
            } else {
                self.unclean_timestamps_secs.clear();
                self.unclean_streak = 0;
            }
        } else {
            let cutoff = now_epoch_secs.saturating_sub(policy.window_secs);
            self.unclean_timestamps_secs.retain(|&ts| ts >= cutoff);
            self.unclean_streak = self.unclean_timestamps_secs.len().min(255) as u8;
        }

        let decision = if self.unclean_streak >= policy.unclean_streak_threshold {
            let last_outcome = prev_classified
                .or_else(|| self.history.last().map(|r| r.outcome))
                .unwrap_or(BootOutcome::UnexpectedPowerLoss);
            SafeModeDecision::EnterSafeMode {
                unclean_streak: self.unclean_streak,
                last_outcome,
                disable_boot_autostart: true,
                force_safe_display_mode: true,
                defer_gpu_service: true,
            }
        } else {
            SafeModeDecision::NormalBoot
        };

        let boot_id = self.last_boot_id.saturating_add(1);
        self.last_boot_id = boot_id;
        self.active_boot = Some(BootRecord {
            boot_id,
            started_epoch_secs: now_epoch_secs,
            ended_uptime_us: 0,
            outcome: BootOutcome::InProgress,
            safe_mode_entered: matches!(decision, SafeModeDecision::EnterSafeMode { .. }),
            sanitized_tag: recycled_tag,
        });
        Ok((boot_id, prev_classified, decision))
    }

    /// Marks the active boot as healthy once interactive desktop stability dwell is met,
    /// clearing `unclean_streak` back to `0`.
    pub fn mark_healthy_desktop_dwell(&mut self, uptime_us: u64, policy: SafeModePolicy) -> bool {
        if self.active_boot.is_none() || uptime_us < policy.stability_dwell_us {
            return false;
        }
        self.unclean_streak = 0;
        self.unclean_timestamps_secs.clear();
        if let Some(active) = &mut self.active_boot {
            active.ended_uptime_us = uptime_us;
        }
        true
    }

    /// Records a clean or abnormal termination marker on the active boot before reset/shutdown.
    pub fn record_boot_termination(&mut self, outcome: BootOutcome, uptime_us: u64, raw_tag: &str) {
        if let Some(active) = &mut self.active_boot {
            active.outcome = outcome;
            active.ended_uptime_us = uptime_us;
            sanitize_diagnostic_tag_into(raw_tag, &mut active.sanitized_tag);
        }
    }

    fn copy_into(&self, dst: &mut Self) {
        dst.last_boot_id = self.last_boot_id;
        match (&self.active_boot, &mut dst.active_boot) {
            (Some(src), Some(existing)) => copy_boot_record(src, existing),
            (Some(src), None) => dst.active_boot = Some(src.clone()),
            (None, _) => dst.active_boot = None,
        }
        dst.history.truncate(self.history.len());
        for (slot, src) in dst.history.iter_mut().zip(&self.history) {
            copy_boot_record(src, slot);
        }
        for src in self.history.iter().skip(dst.history.len()) {
            dst.history.push(src.clone());
        }
        dst.unclean_streak = self.unclean_streak;
        dst.unclean_timestamps_secs
            .clone_from(&self.unclean_timestamps_secs);
    }
}

fn copy_boot_record(src: &BootRecord, dst: &mut BootRecord) {
    dst.boot_id = src.boot_id;
    dst.started_epoch_secs = src.started_epoch_secs;
    dst.ended_uptime_us = src.ended_uptime_us;
    dst.outcome = src.outcome;
    dst.safe_mode_entered = src.safe_mode_entered;
    dst.sanitized_tag.clone_from(&src.sanitized_tag);
}

/// Complete crash-survival snapshot persisted across alternating two-bank ESP storage (`CRNFLT01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlightSnapshot {
    /// Strictly monotonic two-bank persistence generation (`>= 1` once committed).
    pub generation: u64,
    /// Active Safe-Mode guard thresholds.
    pub policy: SafeModePolicy,
    /// Cross-boot classification and boot-loop ledger.
    pub ledger: BootHistoryLedger,
    /// Chronological retained flight events (up to 256).
    pub events: Vec<FlightEvent>,
    /// Events dropped before wrap in the active/captured boot ring.
    pub dropped_events_before_wrap: u64,
}

impl FlightSnapshot {
    /// Captures a snapshot combining `ledger`, `recorder`, and `policy`.
    pub fn capture(
        generation: u64,
        policy: SafeModePolicy,
        ledger: &BootHistoryLedger,
        recorder: &FlightRecorder,
    ) -> Self {
        Self {
            generation,
            policy,
            ledger: ledger.clone(),
            events: recorder.ordered_events(),
            dropped_events_before_wrap: recorder.dropped_events_before_wrap(),
        }
    }

    /// Updates an existing `FlightSnapshot` in place from `ledger` and `recorder`, reusing
    /// existing `Vec`/`String` capacities with zero steady-state allocations.
    pub fn capture_into(
        &mut self,
        generation: u64,
        policy: SafeModePolicy,
        ledger: &BootHistoryLedger,
        recorder: &FlightRecorder,
    ) {
        self.generation = generation;
        self.policy = policy;
        ledger.copy_into(&mut self.ledger);
        recorder.ordered_events_into(&mut self.events);
        self.dropped_events_before_wrap = recorder.dropped_events_before_wrap();
    }

    /// Validates all snapshot bounds and encodes into caller-owned `out` with zero steady-state
    /// allocations once `out` has capacity.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), FlightError> {
        self.encode_with_generation_into(self.generation, out)
    }

    /// Validates all snapshot bounds and encodes into a CRC32-authenticated `CRNFLT01` binary blob.
    pub fn encode(&self) -> Result<Vec<u8>, FlightError> {
        let mut out = Vec::with_capacity(512 + self.events.len() * 40);
        self.encode_into(&mut out)?;
        Ok(out)
    }

    fn encode_with_generation_into(
        &self,
        generation: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), FlightError> {
        self.policy.validate()?;
        if self.events.len() > FLIGHT_RING_CAPACITY {
            return Err(FlightError::CorruptStore(String::from(
                "event count exceeds FLIGHT_RING_CAPACITY",
            )));
        }
        if self.ledger.history.len() > MAX_RETAINED_BOOT_RECORDS {
            return Err(FlightError::CorruptStore(String::from(
                "boot history exceeds MAX_RETAINED_BOOT_RECORDS",
            )));
        }
        if self.ledger.unclean_timestamps_secs.len() > MAX_UNCLEAN_TIMESTAMPS {
            return Err(FlightError::CorruptStore(String::from(
                "unclean timestamp list exceeds limit",
            )));
        }
        out.clear();
        out.reserve(512 + self.events.len() * 40);
        out.extend_from_slice(FLIGHT_STORE_MAGIC);
        out.extend_from_slice(&FLIGHT_STORE_VERSION.to_le_bytes());
        out.extend_from_slice(&generation.to_le_bytes());
        out.push(self.policy.unclean_streak_threshold);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&self.policy.window_secs.to_le_bytes());
        out.extend_from_slice(&self.policy.stability_dwell_us.to_le_bytes());
        out.extend_from_slice(&self.ledger.last_boot_id.to_le_bytes());
        out.push(self.ledger.unclean_streak);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&(self.ledger.unclean_timestamps_secs.len() as u16).to_le_bytes());
        for &ts in &self.ledger.unclean_timestamps_secs {
            out.extend_from_slice(&ts.to_le_bytes());
        }
        write_opt_boot_record(out, self.ledger.active_boot.as_ref());
        out.extend_from_slice(&(self.ledger.history.len() as u16).to_le_bytes());
        for rec in &self.ledger.history {
            write_boot_record(out, rec);
        }
        out.extend_from_slice(&self.dropped_events_before_wrap.to_le_bytes());
        out.extend_from_slice(&(self.events.len() as u16).to_le_bytes());
        out.reserve(self.events.len() * 40);
        let mut slot = [0u8; 40];
        for ev in &self.events {
            slot[0..8].copy_from_slice(&ev.seq.to_le_bytes());
            slot[8..16].copy_from_slice(&ev.uptime_us.to_le_bytes());
            slot[16..18].copy_from_slice(&ev.cpu_id.to_le_bytes());
            slot[18] = ev.kind as u8;
            slot[19] = 0;
            slot[20..24].copy_from_slice(&ev.code.to_le_bytes());
            slot[24..32].copy_from_slice(&ev.arg0.to_le_bytes());
            slot[32..40].copy_from_slice(&ev.arg1.to_le_bytes());
            out.extend_from_slice(&slot);
        }
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        if out.len() > MAX_FLIGHT_STORE_BYTES {
            return Err(FlightError::CorruptStore(String::from(
                "encoded flight snapshot exceeds MAX_FLIGHT_STORE_BYTES",
            )));
        }
        Ok(())
    }

    /// Creates an empty snapshot with zero-capacity collections suitable for reuse via
    /// [`Self::decode_into`] or [`Self::capture_into`].
    pub const fn empty() -> Self {
        Self {
            generation: 0,
            policy: SafeModePolicy {
                unclean_streak_threshold: DEFAULT_BOOT_LOOP_THRESHOLD,
                window_secs: DEFAULT_BOOT_LOOP_WINDOW_SECS,
                stability_dwell_us: DEFAULT_STABILITY_DWELL_US,
            },
            ledger: BootHistoryLedger::new(),
            events: Vec::new(),
            dropped_events_before_wrap: 0,
        }
    }

    /// Strictly decodes and validates a CRC32-authenticated `CRNFLT01` binary envelope into
    /// caller-owned `out`, reusing existing `Vec`/`String` buffer capacities for zero steady-state
    /// heap allocations.
    pub fn decode_into(raw: &[u8], out: &mut Self) -> Result<(), FlightError> {
        let res = Self::decode_into_inner(raw, out, true);
        if res.is_err() {
            out.generation = 0;
            out.ledger.last_boot_id = 0;
            out.ledger.unclean_streak = 0;
            out.ledger.active_boot = None;
            out.ledger.history.clear();
            out.ledger.unclean_timestamps_secs.clear();
            out.events.clear();
            out.dropped_events_before_wrap = 0;
        }
        res
    }

    fn decode_verified_into(raw: &[u8], out: &mut Self) -> Result<(), FlightError> {
        let res = Self::decode_into_inner(raw, out, false);
        if res.is_err() {
            out.generation = 0;
            out.ledger.last_boot_id = 0;
            out.ledger.unclean_streak = 0;
            out.ledger.active_boot = None;
            out.ledger.history.clear();
            out.ledger.unclean_timestamps_secs.clear();
            out.events.clear();
            out.dropped_events_before_wrap = 0;
        }
        res
    }

    fn decode_into_inner(raw: &[u8], out: &mut Self, verify_crc: bool) -> Result<(), FlightError> {
        if raw.len() < 64 || raw.len() > MAX_FLIGHT_STORE_BYTES {
            return Err(FlightError::CorruptStore(String::from(
                "flight snapshot length out of bounds",
            )));
        }
        let body = &raw[..raw.len() - 4];
        if verify_crc {
            let want_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
            if crc32_ieee(body) != want_crc {
                return Err(FlightError::CorruptStore(String::from(
                    "flight snapshot CRC32 mismatch",
                )));
            }
        }
        let mut cur = WireCursor::new(body);
        if cur.take(8)? != FLIGHT_STORE_MAGIC {
            return Err(FlightError::CorruptStore(String::from(
                "flight snapshot magic mismatch",
            )));
        }
        let version = cur.u32()?;
        if version != FLIGHT_STORE_VERSION {
            let mut msg = String::with_capacity(48);
            msg.push_str("unsupported flight store version ");
            push_u64_dec(&mut msg, u64::from(version));
            return Err(FlightError::CorruptStore(msg));
        }
        let generation = cur.u64()?;
        let unclean_streak_threshold = cur.u8()?;
        if cur.take(3)? != [0, 0, 0] {
            return Err(FlightError::CorruptStore(String::from(
                "non-zero policy padding bytes",
            )));
        }
        let window_secs = cur.u64()?;
        let stability_dwell_us = cur.u64()?;
        let policy = SafeModePolicy {
            unclean_streak_threshold,
            window_secs,
            stability_dwell_us,
        };
        policy.validate()?;

        let last_boot_id = cur.u64()?;
        let unclean_streak = cur.u8()?;
        if cur.take(3)? != [0, 0, 0] {
            return Err(FlightError::CorruptStore(String::from(
                "non-zero ledger padding bytes",
            )));
        }
        let ts_count = usize::from(cur.u16()?);
        if ts_count > MAX_UNCLEAN_TIMESTAMPS {
            return Err(FlightError::CorruptStore(String::from(
                "unclean timestamp count out of bounds",
            )));
        }
        out.ledger.unclean_timestamps_secs.clear();
        out.ledger.unclean_timestamps_secs.reserve(ts_count);
        for _ in 0..ts_count {
            out.ledger.unclean_timestamps_secs.push(cur.u64()?);
        }
        match cur.u8()? {
            0 => out.ledger.active_boot = None,
            1 => match &mut out.ledger.active_boot {
                Some(existing) => read_boot_record_into(&mut cur, existing)?,
                None => out.ledger.active_boot = Some(read_boot_record(&mut cur)?),
            },
            _ => {
                return Err(FlightError::CorruptStore(String::from(
                    "invalid optional boot record tag",
                )));
            }
        }
        let hist_count = usize::from(cur.u16()?);
        if hist_count > MAX_RETAINED_BOOT_RECORDS {
            return Err(FlightError::CorruptStore(String::from(
                "boot history count out of bounds",
            )));
        }
        out.ledger.history.truncate(hist_count);
        out.ledger
            .history
            .reserve(hist_count.saturating_sub(out.ledger.history.len()));
        for idx in 0..hist_count {
            if let Some(slot) = out.ledger.history.get_mut(idx) {
                read_boot_record_into(&mut cur, slot)?;
            } else {
                out.ledger.history.push(read_boot_record(&mut cur)?);
            }
        }
        let dropped_events_before_wrap = cur.u64()?;
        let ev_count = usize::from(cur.u16()?);
        if ev_count > FLIGHT_RING_CAPACITY {
            return Err(FlightError::CorruptStore(String::from(
                "flight event count out of bounds",
            )));
        }
        out.events.clear();
        out.events.reserve(ev_count);
        for _ in 0..ev_count {
            let seq = cur.u64()?;
            let uptime_us = cur.u64()?;
            let cpu_id = cur.u16()?;
            let kind = FlightEventKind::from_u8(cur.u8()?)
                .ok_or_else(|| FlightError::CorruptStore(String::from("invalid event kind")))?;
            if cur.u8()? != 0 {
                return Err(FlightError::CorruptStore(String::from(
                    "non-zero event padding byte",
                )));
            }
            let code = cur.u32()?;
            let arg0 = cur.u64()?;
            let arg1 = cur.u64()?;
            out.events.push(FlightEvent {
                seq,
                uptime_us,
                cpu_id,
                kind,
                code,
                arg0,
                arg1,
            });
        }
        if cur.remaining() != 0 {
            return Err(FlightError::CorruptStore(String::from(
                "trailing bytes in flight snapshot",
            )));
        }
        out.generation = generation;
        out.policy = policy;
        out.ledger.last_boot_id = last_boot_id;
        out.ledger.unclean_streak = unclean_streak;
        out.dropped_events_before_wrap = dropped_events_before_wrap;
        Ok(())
    }

    /// Strictly decodes and validates a CRC32-authenticated `CRNFLT01` binary envelope.
    pub fn decode(raw: &[u8]) -> Result<Self, FlightError> {
        let mut snap = Self::empty();
        Self::decode_into(raw, &mut snap)?;
        Ok(snap)
    }

    /// Populates `out` with a scrubbed post-mortem summary using a single pass over retained events
    /// and reusing `out.last_completed_tag` capacity with zero steady-state allocations.
    pub fn export_sanitized_summary_into(&self, out: &mut SanitizedPostMortem) {
        let mut panic_count = 0u32;
        let mut watchdog_count = 0u32;
        let mut gpu_fault_count = 0u32;
        for ev in &self.events {
            match ev.kind {
                FlightEventKind::KernelPanic => panic_count += 1,
                FlightEventKind::WatchdogPreTimeout => watchdog_count += 1,
                FlightEventKind::GpuFaultOrReset => gpu_fault_count += 1,
                _ => {}
            }
        }
        out.generation = self.generation;
        out.last_boot_id = self.ledger.last_boot_id;
        out.unclean_streak = self.ledger.unclean_streak;
        if let Some(last) = self.ledger.history.last() {
            out.last_completed_outcome = Some(last.outcome);
            sanitize_diagnostic_tag_into(&last.sanitized_tag, &mut out.last_completed_tag);
        } else {
            out.last_completed_outcome = None;
            out.last_completed_tag.clear();
        }
        out.retained_event_count = self.events.len() as u16;
        out.dropped_events_before_wrap = self.dropped_events_before_wrap;
        out.panic_event_count = panic_count;
        out.watchdog_event_count = watchdog_count;
        out.gpu_fault_event_count = gpu_fault_count;
    }

    /// Exports a strictly scrubbed post-mortem summary safe for external diagnostic bundles
    /// (numeric IDs, hashed symbols, and sanitized bounded ASCII tags only).
    pub fn export_sanitized_summary(&self) -> SanitizedPostMortem {
        let mut out = SanitizedPostMortem::default();
        self.export_sanitized_summary_into(&mut out);
        out
    }
}

/// Strictly PII/secret-free diagnostic bundle summary exported from [`FlightSnapshot`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SanitizedPostMortem {
    /// Persisted two-bank generation number.
    pub generation: u64,
    /// Highest boot identifier recorded.
    pub last_boot_id: u64,
    /// Active consecutive unclean boot streak.
    pub unclean_streak: u8,
    /// Outcome of the most recently completed boot, if any.
    pub last_completed_outcome: Option<BootOutcome>,
    /// Strictly sanitized ASCII tag (only `[A-Za-z0-9_.-]`, max 32 bytes).
    pub last_completed_tag: String,
    /// Number of retained flight events in the snapshot.
    pub retained_event_count: u16,
    /// Number of events evicted due to ring wrap.
    pub dropped_events_before_wrap: u64,
    /// Count of `KernelPanic` events in the retained ring.
    pub panic_event_count: u32,
    /// Count of `WatchdogPreTimeout` events in the retained ring.
    pub watchdog_event_count: u32,
    /// Count of `GpuFaultOrReset` events in the retained ring.
    pub gpu_fault_event_count: u32,
}

impl SanitizedPostMortem {
    /// Appends this scrubbed post-mortem summary as a compact JSON object onto `out` WITHOUT
    /// clearing `out`, safe for embedding inside a larger JSON payload.
    pub fn append_json_object_into(&self, out: &mut String) {
        out.reserve(256);
        out.push_str("{\"generation\":");
        push_u64_dec(out, self.generation);
        out.push_str(",\"last_boot_id\":");
        push_u64_dec(out, self.last_boot_id);
        out.push_str(",\"unclean_streak\":");
        push_u64_dec(out, u64::from(self.unclean_streak));
        out.push_str(",\"last_completed_outcome\":");
        match self.last_completed_outcome {
            Some(o) => {
                out.push('"');
                out.push_str(o.as_str());
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"last_completed_tag\":\"");
        let (buf, len) = sanitize_tag_bytes(&self.last_completed_tag);
        if len > 0 {
            out.push_str(core::str::from_utf8(&buf[..len]).unwrap_or("redacted"));
        }
        out.push_str("\",\"retained_event_count\":");
        push_u64_dec(out, u64::from(self.retained_event_count));
        out.push_str(",\"dropped_events_before_wrap\":");
        push_u64_dec(out, self.dropped_events_before_wrap);
        out.push_str(",\"panic_event_count\":");
        push_u64_dec(out, u64::from(self.panic_event_count));
        out.push_str(",\"watchdog_event_count\":");
        push_u64_dec(out, u64::from(self.watchdog_event_count));
        out.push_str(",\"gpu_fault_event_count\":");
        push_u64_dec(out, u64::from(self.gpu_fault_event_count));
        out.push('}');
    }

    /// Clears `out` and writes this scrubbed post-mortem summary as a compact JSON object.
    pub fn write_json_object(&self, out: &mut String) {
        out.clear();
        self.append_json_object_into(out);
    }
}

/// Abstract two-bank ESP storage backend for crash-safe flight snapshot persistence.
pub trait FlightStoreIo {
    /// Reads one bank blob (`Ok(None)` when absent on fresh media).
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String>;
    /// Writes one bank blob.
    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String>;
}

/// Outcome of restoring two-bank `CRNFLT01` crash-survival storage on startup.
#[derive(Clone, Debug)]
pub struct RestoredFlightStore {
    /// Highest-generation valid snapshot, or `None` on fresh/all-corrupt media.
    pub snapshot: Option<FlightSnapshot>,
    /// Active bank index (`Some(0)` or `Some(1)`), or `None` when no valid bank exists.
    pub active_bank: Option<usize>,
    /// Number of present banks that failed CRC32 or structural decoding.
    pub corrupt_banks: usize,
    /// Number of banks that encountered I/O read errors.
    pub unreadable_banks: usize,
}

impl RestoredFlightStore {
    /// Returns `true` when media held persisted banks yet every single one failed validation.
    pub const fn all_present_corrupt(&self) -> bool {
        self.snapshot.is_none() && (self.corrupt_banks > 0 || self.unreadable_banks > 0)
    }
}

/// Fail-closed error returned by policy validation, codec decoding, or two-bank commits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlightError {
    /// Safe-Mode policy threshold was invalid.
    InvalidPolicy(&'static str),
    /// Binary decoding, CRC32, magic, version, or structural check failed.
    CorruptStore(String),
    /// Two-bank write or readback verification failed cleanly without touching the prior active bank.
    PersistFailed(String),
    /// Built-in selftest observed an invariant violation.
    SelftestFailed(String),
}

impl FlightError {
    /// Machine-readable diagnostic error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidPolicy(_) => "invalid_policy",
            Self::CorruptStore(_) => "corrupt_store",
            Self::PersistFailed(_) => "persist_failed",
            Self::SelftestFailed(_) => "selftest_failed",
        }
    }
}

impl fmt::Display for FlightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolicy(msg) => write!(f, "invalid flight recorder policy: {msg}"),
            Self::CorruptStore(msg) => write!(f, "corrupt flight recorder store: {msg}"),
            Self::PersistFailed(msg) => write!(f, "flight recorder persist failed: {msg}"),
            Self::SelftestFailed(msg) => write!(f, "flight recorder selftest failed: {msg}"),
        }
    }
}

/// Persists `snapshot` atomically to the **inactive** alternating bank (`1 - active_bank`, or bank
/// `0` on fresh media) with incremented generation and byte-exact readback verification, so a power
/// loss mid-write never corrupts the previous known-good post-mortem bank.
pub fn commit_two_bank<IO: FlightStoreIo>(
    io: &IO,
    snapshot: &FlightSnapshot,
    active_bank: Option<usize>,
) -> Result<(usize, u64), FlightError> {
    let mut encoded = Vec::with_capacity(512 + snapshot.events.len() * 40);
    commit_two_bank_into(io, snapshot, active_bank, &mut encoded)
}

/// Scratch-reusing variant of [`commit_two_bank`] that encodes the next-generation blob directly
/// into `encode_scratch` without cloning `snapshot`.
pub fn commit_two_bank_into<IO: FlightStoreIo>(
    io: &IO,
    snapshot: &FlightSnapshot,
    active_bank: Option<usize>,
    encode_scratch: &mut Vec<u8>,
) -> Result<(usize, u64), FlightError> {
    let target_bank = match active_bank {
        Some(cur) => 1 - cur,
        None => 0,
    };
    let next_gen = snapshot
        .generation
        .checked_add(1)
        .ok_or_else(|| FlightError::PersistFailed(String::from("generation overflow")))?;
    snapshot.encode_with_generation_into(next_gen, encode_scratch)?;
    let path = FLIGHT_STORE_BANKS[target_bank];
    io.write_bank(path, encode_scratch).map_err(|e| {
        let mut msg = String::with_capacity(8 + path.len() + e.len());
        msg.push_str("write ");
        msg.push_str(path);
        msg.push_str(": ");
        msg.push_str(&e);
        FlightError::PersistFailed(msg)
    })?;
    match io.read_bank(path) {
        Ok(Some(readback)) if readback == *encode_scratch => Ok((target_bank, next_gen)),
        Ok(Some(_)) => {
            let mut msg = String::with_capacity(22 + path.len());
            msg.push_str("readback mismatch on ");
            msg.push_str(path);
            Err(FlightError::PersistFailed(msg))
        }
        Ok(None) => {
            let mut msg = String::with_capacity(26 + path.len());
            msg.push_str("bank ");
            msg.push_str(path);
            msg.push_str(" missing after write");
            Err(FlightError::PersistFailed(msg))
        }
        Err(e) => {
            let mut msg = String::with_capacity(22 + path.len() + e.len());
            msg.push_str("readback failed on ");
            msg.push_str(path);
            msg.push_str(": ");
            msg.push_str(&e);
            Err(FlightError::PersistFailed(msg))
        }
    }
}

fn validate_boot_record_slice(buf: &[u8], pos: &mut usize) -> bool {
    // 3x u64 (24) + u8 tag + u32 code + u64 pc_hash + u8 safe_mode + u8 tag_len = 39 bytes
    let Some(hdr_end) = pos.checked_add(39) else {
        return false;
    };
    if hdr_end > buf.len() {
        return false;
    }
    let tag = buf[*pos + 24];
    if tag > 5 {
        return false;
    }
    let safe_mode = buf[*pos + 37];
    if safe_mode > 1 {
        return false;
    }
    let tag_len = usize::from(buf[*pos + 38]);
    if tag_len > MAX_SANITIZED_TAG_LEN {
        return false;
    }
    let Some(end) = hdr_end.checked_add(tag_len) else {
        return false;
    };
    if end > buf.len() || core::str::from_utf8(&buf[hdr_end..end]).is_err() {
        return false;
    }
    *pos = end;
    true
}

fn validate_encoded_generation(raw: &[u8]) -> Option<u64> {
    if raw.len() < 64 || raw.len() > MAX_FLIGHT_STORE_BYTES {
        return None;
    }
    let body = &raw[..raw.len() - 4];
    let want_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().ok()?);
    if crc32_ieee(body) != want_crc {
        return None;
    }
    if body.len() < 54 || &body[..8] != FLIGHT_STORE_MAGIC {
        return None;
    }
    if u32::from_le_bytes(body[8..12].try_into().ok()?) != FLIGHT_STORE_VERSION {
        return None;
    }
    let generation = u64::from_le_bytes(body[12..20].try_into().ok()?);
    let unclean_streak_threshold = body[20];
    if body[21..24] != [0, 0, 0] {
        return None;
    }
    let window_secs = u64::from_le_bytes(body[24..32].try_into().ok()?);
    let stability_dwell_us = u64::from_le_bytes(body[32..40].try_into().ok()?);
    let policy = SafeModePolicy {
        unclean_streak_threshold,
        window_secs,
        stability_dwell_us,
    };
    if policy.validate().is_err() {
        return None;
    }
    // last_boot_id: 40..48, unclean_streak: 48, padding: 49..52, ts_count: 52..54
    if body[49..52] != [0, 0, 0] {
        return None;
    }
    let ts_count = usize::from(u16::from_le_bytes(body[52..54].try_into().ok()?));
    if ts_count > MAX_UNCLEAN_TIMESTAMPS {
        return None;
    }
    let mut pos = 54usize.checked_add(ts_count.checked_mul(8)?)?;
    if pos >= body.len() {
        return None;
    }
    match body[pos] {
        0 => pos += 1,
        1 => {
            pos += 1;
            if !validate_boot_record_slice(body, &mut pos) {
                return None;
            }
        }
        _ => return None,
    }
    if pos.checked_add(2)? > body.len() {
        return None;
    }
    let hist_count = usize::from(u16::from_le_bytes(body[pos..pos + 2].try_into().ok()?));
    pos += 2;
    if hist_count > MAX_RETAINED_BOOT_RECORDS {
        return None;
    }
    for _ in 0..hist_count {
        if !validate_boot_record_slice(body, &mut pos) {
            return None;
        }
    }
    // dropped_events_before_wrap (8) + ev_count (2)
    if pos.checked_add(10)? > body.len() {
        return None;
    }
    let ev_count = usize::from(u16::from_le_bytes(body[pos + 8..pos + 10].try_into().ok()?));
    pos += 10;
    if ev_count > FLIGHT_RING_CAPACITY {
        return None;
    }
    let ev_bytes = ev_count.checked_mul(40)?;
    if pos.checked_add(ev_bytes)? != body.len() {
        return None;
    }
    for i in 0..ev_count {
        let base = pos + i * 40;
        if FlightEventKind::from_u8(body[base + 18]).is_none() || body[base + 19] != 0 {
            return None;
        }
    }
    Some(generation)
}

/// Validates two borrowed `CRNFLT01` bank slices and decodes only the highest-generation valid
/// snapshot into caller-owned `out` with zero steady-state heap allocations.
///
/// Returns `(active_bank, corrupt_banks)`.
pub fn restore_two_bank_from_slices_into(
    bank0: Option<&[u8]>,
    bank1: Option<&[u8]>,
    out: &mut FlightSnapshot,
) -> (Option<usize>, usize) {
    let banks = [bank0, bank1];
    let mut best: Option<(usize, u64, &[u8])> = None;
    let mut corrupt_banks = 0usize;
    for (bank, slot) in banks.into_iter().enumerate() {
        let Some(raw) = slot else { continue };
        match validate_encoded_generation(raw) {
            Some(generation) => {
                if best.is_none_or(|(_, cur_gen, _)| generation > cur_gen) {
                    best = Some((bank, generation, raw));
                }
            }
            None => {
                corrupt_banks += 1;
            }
        }
    }
    if let Some((bank, _, raw)) = best {
        if FlightSnapshot::decode_verified_into(raw, out).is_ok() {
            return (Some(bank), corrupt_banks);
        }
        corrupt_banks += 1;
    }
    out.generation = 0;
    out.ledger.last_boot_id = 0;
    out.ledger.unclean_streak = 0;
    out.ledger.active_boot = None;
    out.ledger.history.clear();
    out.ledger.unclean_timestamps_secs.clear();
    out.events.clear();
    out.dropped_events_before_wrap = 0;
    (None, corrupt_banks)
}

/// Reads both alternating `CRNFLT01` ESP banks and returns the highest-generation CRC-verified
/// snapshot, transparently recovering the older bank if the newer bank was torn mid-write.
pub fn restore_two_bank<IO: FlightStoreIo>(io: &IO) -> RestoredFlightStore {
    let mut raw_banks: [Option<Vec<u8>>; 2] = [None, None];
    let mut unreadable_banks = 0usize;
    for (bank, path) in FLIGHT_STORE_BANKS.iter().enumerate() {
        match io.read_bank(path) {
            Ok(Some(raw)) => raw_banks[bank] = Some(raw),
            Ok(None) => {}
            Err(_) => {
                unreadable_banks += 1;
            }
        }
    }
    let mut snap = FlightSnapshot::empty();
    let (active_bank, corrupt_banks) = restore_two_bank_from_slices_into(
        raw_banks[0].as_deref(),
        raw_banks[1].as_deref(),
        &mut snap,
    );
    RestoredFlightStore {
        snapshot: active_bank.map(|_| snap),
        active_bank,
        corrupt_banks,
        unreadable_banks,
    }
}

/// Computes a deterministic non-reversible 64-bit hash of a kernel symbol or instruction pointer
/// so post-mortem records never expose raw addresses or host paths.
pub fn hash_symbol(symbol: &str) -> u64 {
    let digest = Sha256::digest(symbol.as_bytes());
    u64::from_le_bytes(digest[0..8].try_into().unwrap())
}

fn contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack.len() >= needle.len()
        && haystack
            .windows(needle.len())
            .any(|w| w.eq_ignore_ascii_case(needle))
}

fn sanitize_tag_bytes(raw: &str) -> ([u8; MAX_SANITIZED_TAG_LEN], usize) {
    let mut buf = [0u8; MAX_SANITIZED_TAG_LEN];
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (buf, 0);
    }
    let bytes = trimmed.as_bytes();
    if trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('@')
        || trimmed.contains('=')
        || contains_ascii_ci(bytes, b"token")
        || contains_ascii_ci(bytes, b"secret")
        || contains_ascii_ci(bytes, b"password")
        || contains_ascii_ci(bytes, b"bearer")
    {
        const REDACTED: &[u8] = b"redacted";
        buf[..REDACTED.len()].copy_from_slice(REDACTED);
        return (buf, REDACTED.len());
    }
    let mut len = 0usize;
    for &b in bytes {
        if len >= MAX_SANITIZED_TAG_LEN {
            break;
        }
        buf[len] = if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.') {
            b
        } else {
            b'_'
        };
        len += 1;
    }
    (buf, len)
}

/// Writes strictly scrubbed diagnostic tag text (max 32 safe ASCII bytes) into `out` without
/// allocating when `out` has capacity.
pub fn sanitize_diagnostic_tag_into(raw: &str, out: &mut String) {
    out.clear();
    let (buf, len) = sanitize_tag_bytes(raw);
    if len == 0 {
        return;
    }
    out.push_str(core::str::from_utf8(&buf[..len]).unwrap_or("redacted"));
}

/// Strictly scrubs diagnostic tag text to bounded safe ASCII (`[A-Za-z0-9_.-]`, max 32 bytes),
/// redacting any input containing path separators, secrets, tokens, or credentials.
pub fn sanitize_diagnostic_tag(raw: &str) -> String {
    let (buf, len) = sanitize_tag_bytes(raw);
    if len == 0 {
        return String::new();
    }
    String::from(core::str::from_utf8(&buf[..len]).unwrap_or("redacted"))
}

/// Summary produced by [`run_selftest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlightSelftestReport {
    /// Total events recorded in the ring-wrap check (`1000`).
    pub ring_events_recorded: u64,
    /// Events retained in the fixed 256-slot ring (`256`).
    pub ring_retained: usize,
    /// Events dropped before wrap (`744`).
    pub ring_dropped: u64,
    /// Whether 3 consecutive unclean boots inside `300 s` triggered Safe Mode automatically.
    pub boot_loop_safe_mode_verified: bool,
    /// Whether healthy desktop stability dwell cleared `unclean_streak` back to `0`.
    pub healthy_dwell_reset_verified: bool,
    /// Whether spaced-out crashes (`> 300 s` apart) avoided false Safe Mode entry.
    pub spaced_crashes_no_false_safe_mode: bool,
    /// Whether two-bank `CRNFLT01` torn-write recovery restored the prior intact bank.
    pub two_bank_recovery_verified: bool,
    /// Whether PII/secret scrubbing redacted paths and tokens cleanly.
    pub pii_scrubbing_verified: bool,
}

fn bank_index(path: &str) -> Result<usize, String> {
    if path == FLIGHT_STORE_BANKS[0] {
        Ok(0)
    } else if path == FLIGHT_STORE_BANKS[1] {
        Ok(1)
    } else {
        Err(String::from("unknown bank path"))
    }
}

struct MutFlightIo {
    banks: core::cell::RefCell<[Option<Vec<u8>>; 2]>,
}

impl MutFlightIo {
    const fn new() -> Self {
        Self {
            banks: core::cell::RefCell::new([None, None]),
        }
    }

    fn corrupt_bank(&self, idx: usize) {
        let mut guard = self.banks.borrow_mut();
        if let Some(bytes) = &mut guard[idx]
            && bytes.len() > 10
        {
            bytes[10] ^= 0xFF;
        }
    }
}

impl FlightStoreIo for MutFlightIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.banks.borrow()[bank_index(path)?].clone())
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        let idx = bank_index(path)?;
        let mut guard = self.banks.borrow_mut();
        match &mut guard[idx] {
            Some(buf) => {
                buf.clear();
                buf.extend_from_slice(data);
            }
            slot @ None => *slot = Some(data.to_vec()),
        }
        Ok(())
    }
}

/// Runs a deterministic end-to-end verification of the 256-slot overwrite ring, post-mortem
/// classification, rolling-window boot-loop Safe-Mode guard, two-bank `CRNFLT01` torn-write
/// recovery, and PII scrubbing.
pub fn run_selftest() -> Result<FlightSelftestReport, FlightError> {
    let policy = SafeModePolicy::default();

    // 1. 1,000-event overwrite ring wrap verification.
    let mut rec = FlightRecorder::new(1);
    for i in 0..1_000u64 {
        rec.record(
            i * 100,
            (i % 4) as u16,
            FlightEventKind::BootMilestone,
            (i as u32) & 0xFFFF,
            i,
            0,
        );
    }
    let mut ordered = Vec::with_capacity(FLIGHT_RING_CAPACITY);
    rec.ordered_events_into(&mut ordered);
    let ring_events_recorded = rec.total_recorded();
    let ring_retained = rec.len();
    let ring_dropped = rec.dropped_events_before_wrap();
    if ordered.len() != FLIGHT_RING_CAPACITY
        || ring_dropped != 744
        || ordered[0].seq != 745
        || ordered[FLIGHT_RING_CAPACITY - 1].seq != 1_000
    {
        return Err(FlightError::SelftestFailed(String::from(
            "flight ring wrap ordering mismatch",
        )));
    }

    // 2. Three consecutive unclean boots within 300 s -> Safe Mode, then healthy dwell clears streak.
    let mut ledger = BootHistoryLedger::new();
    let (_, _, d1) = ledger.begin_boot(1_000, &[], policy)?;
    if d1 != SafeModeDecision::NormalBoot {
        return Err(FlightError::SelftestFailed(String::from(
            "first boot must be normal",
        )));
    }
    rec.reset(1);
    rec.record(
        500_000,
        0,
        FlightEventKind::KernelPanic,
        0xDEAD,
        hash_symbol("gpu_hang_handler"),
        0,
    );
    rec.ordered_events_into(&mut ordered);
    let (_, prev1, d2) = ledger.begin_boot(1_060, &ordered, policy)?;

    let io = MutFlightIo::new();
    let mut snap = FlightSnapshot::empty();
    let mut encode_scratch = Vec::with_capacity(1024);

    // Save panic snapshot after dwell check below; first finish boot-loop checks reusing `rec`.
    rec.reset(2);
    rec.record(600_000, 0, FlightEventKind::WatchdogPreTimeout, 1, 0, 0);
    rec.ordered_events_into(&mut ordered);
    let (_, prev2, d3) = ledger.begin_boot(1_120, &ordered, policy)?;
    let (_, prev3, d4) = ledger.begin_boot(1_180, &[], policy)?;

    let boot_loop_safe_mode_verified =
        matches!(prev1, Some(BootOutcome::KernelPanic { code: 0xDEAD, .. }))
            && prev2 == Some(BootOutcome::WatchdogReset)
            && prev3 == Some(BootOutcome::UnexpectedPowerLoss)
            && d2 == SafeModeDecision::NormalBoot
            && d3 == SafeModeDecision::NormalBoot
            && matches!(
                d4,
                SafeModeDecision::EnterSafeMode {
                    unclean_streak: 3,
                    disable_boot_autostart: true,
                    force_safe_display_mode: true,
                    defer_gpu_service: true,
                    ..
                }
            );
    if !boot_loop_safe_mode_verified {
        return Err(FlightError::SelftestFailed(String::from(
            "boot-loop safe mode trigger check failed",
        )));
    }
    let dwell_ok = ledger.mark_healthy_desktop_dwell(policy.stability_dwell_us, policy);
    let healthy_dwell_reset_verified = dwell_ok && ledger.unclean_streak() == 0;
    if !healthy_dwell_reset_verified {
        return Err(FlightError::SelftestFailed(String::from(
            "healthy desktop dwell failed to clear streak",
        )));
    }

    // 3. Spaced-out crashes (> 300 s apart) must NOT falsely enter Safe Mode.
    let mut spaced = BootHistoryLedger::new();
    let _ = spaced.begin_boot(1_000, &[], policy)?;
    let _ = spaced.begin_boot(1_400, &[], policy)?;
    let _ = spaced.begin_boot(1_800, &[], policy)?;
    let (_, _, spaced_dec) = spaced.begin_boot(2_200, &[], policy)?;
    let spaced_crashes_no_false_safe_mode =
        spaced_dec == SafeModeDecision::NormalBoot && spaced.unclean_streak() == 1;
    if !spaced_crashes_no_false_safe_mode {
        return Err(FlightError::SelftestFailed(String::from(
            "spaced crashes falsely entered safe mode",
        )));
    }

    // 4. Two-bank CRNFLT01 commit + corrupt newer bank restores intact older bank cleanly.
    rec.reset(1);
    rec.record(
        500_000,
        0,
        FlightEventKind::KernelPanic,
        0xDEAD,
        hash_symbol("gpu_hang_handler"),
        0,
    );
    snap.capture_into(0, policy, &ledger, &rec);
    let (bank0, gen1) = commit_two_bank_into(&io, &snap, None, &mut encode_scratch)?;
    rec.reset(2);
    rec.record(600_000, 0, FlightEventKind::WatchdogPreTimeout, 1, 0, 0);
    snap.capture_into(gen1, policy, &ledger, &rec);
    let (bank1, gen2) = commit_two_bank_into(&io, &snap, Some(bank0), &mut encode_scratch)?;
    io.corrupt_bank(bank1);
    let restored = restore_two_bank(&io);
    let two_bank_recovery_verified = restored.active_bank == Some(bank0)
        && restored.corrupt_banks == 1
        && restored.snapshot.as_ref().map(|s| s.generation) == Some(gen1)
        && gen2 == gen1 + 1;
    if !two_bank_recovery_verified {
        return Err(FlightError::SelftestFailed(String::from(
            "two-bank torn-write fallback recovery failed",
        )));
    }

    // 5. PII/secret scrubbing check (stack-only zero-alloc tag verification).
    let (b1, l1) = sanitize_tag_bytes("gpu_reset_ok");
    let (b2, l2) = sanitize_tag_bytes("/var/private/secret.key");
    let (b3, l3) = sanitize_tag_bytes("Bearer_token_12345");
    let pii_scrubbing_verified =
        &b1[..l1] == b"gpu_reset_ok" && &b2[..l2] == b"redacted" && &b3[..l3] == b"redacted";
    if !pii_scrubbing_verified {
        return Err(FlightError::SelftestFailed(String::from(
            "PII scrubbing check failed",
        )));
    }

    Ok(FlightSelftestReport {
        ring_events_recorded,
        ring_retained,
        ring_dropped,
        boot_loop_safe_mode_verified,
        healthy_dwell_reset_verified,
        spaced_crashes_no_false_safe_mode,
        two_bank_recovery_verified,
        pii_scrubbing_verified,
    })
}

fn classify_from_events(events: &[FlightEvent]) -> BootOutcome {
    for ev in events.iter().rev() {
        match ev.kind {
            FlightEventKind::KernelPanic => {
                return BootOutcome::KernelPanic {
                    code: ev.code,
                    pc_hash: ev.arg0,
                };
            }
            FlightEventKind::WatchdogPreTimeout => return BootOutcome::WatchdogReset,
            FlightEventKind::CleanShutdown => return BootOutcome::CleanShutdown,
            FlightEventKind::WarmHandoff => return BootOutcome::WarmHandoff,
            _ => {}
        }
    }
    BootOutcome::UnexpectedPowerLoss
}

fn write_opt_boot_record(out: &mut Vec<u8>, opt: Option<&BootRecord>) {
    match opt {
        None => out.push(0),
        Some(rec) => {
            out.push(1);
            write_boot_record(out, rec);
        }
    }
}

fn write_boot_record(out: &mut Vec<u8>, rec: &BootRecord) {
    let (tag, code, pc_hash) = match rec.outcome {
        BootOutcome::InProgress => (0u8, 0u32, 0u64),
        BootOutcome::CleanShutdown => (1, 0, 0),
        BootOutcome::WarmHandoff => (2, 0, 0),
        BootOutcome::KernelPanic { code, pc_hash } => (3, code, pc_hash),
        BootOutcome::WatchdogReset => (4, 0, 0),
        BootOutcome::UnexpectedPowerLoss => (5, 0, 0),
    };
    let (tag_buf, tag_len) = sanitize_tag_bytes(&rec.sanitized_tag);
    let mut buf = [0u8; 39 + MAX_SANITIZED_TAG_LEN];
    buf[0..8].copy_from_slice(&rec.boot_id.to_le_bytes());
    buf[8..16].copy_from_slice(&rec.started_epoch_secs.to_le_bytes());
    buf[16..24].copy_from_slice(&rec.ended_uptime_us.to_le_bytes());
    buf[24] = tag;
    buf[25..29].copy_from_slice(&code.to_le_bytes());
    buf[29..37].copy_from_slice(&pc_hash.to_le_bytes());
    buf[37] = u8::from(rec.safe_mode_entered);
    buf[38] = tag_len as u8;
    buf[39..39 + tag_len].copy_from_slice(&tag_buf[..tag_len]);
    out.extend_from_slice(&buf[..39 + tag_len]);
}

fn read_boot_record_into(
    cur: &mut WireCursor<'_>,
    out: &mut BootRecord,
) -> Result<(), FlightError> {
    let boot_id = cur.u64()?;
    let started_epoch_secs = cur.u64()?;
    let ended_uptime_us = cur.u64()?;
    let tag = cur.u8()?;
    let code = cur.u32()?;
    let pc_hash = cur.u64()?;
    let outcome = match tag {
        0 => BootOutcome::InProgress,
        1 => BootOutcome::CleanShutdown,
        2 => BootOutcome::WarmHandoff,
        3 => BootOutcome::KernelPanic { code, pc_hash },
        4 => BootOutcome::WatchdogReset,
        5 => BootOutcome::UnexpectedPowerLoss,
        _ => {
            return Err(FlightError::CorruptStore(String::from(
                "invalid BootOutcome discriminant",
            )));
        }
    };
    let safe_mode_entered = cur.bool()?;
    let tag_len = usize::from(cur.u8()?);
    if tag_len > MAX_SANITIZED_TAG_LEN {
        return Err(FlightError::CorruptStore(String::from(
            "boot record tag length out of bounds",
        )));
    }
    let tag_bytes = cur.take(tag_len)?;
    let raw_tag = core::str::from_utf8(tag_bytes)
        .map_err(|_| FlightError::CorruptStore(String::from("non-UTF-8 boot tag")))?;
    out.boot_id = boot_id;
    out.started_epoch_secs = started_epoch_secs;
    out.ended_uptime_us = ended_uptime_us;
    out.outcome = outcome;
    out.safe_mode_entered = safe_mode_entered;
    sanitize_diagnostic_tag_into(raw_tag, &mut out.sanitized_tag);
    Ok(())
}

fn read_boot_record(cur: &mut WireCursor<'_>) -> Result<BootRecord, FlightError> {
    let mut rec = BootRecord {
        boot_id: 0,
        started_epoch_secs: 0,
        ended_uptime_us: 0,
        outcome: BootOutcome::InProgress,
        safe_mode_entered: false,
        sanitized_tag: String::new(),
    };
    read_boot_record_into(cur, &mut rec)?;
    Ok(rec)
}

struct WireCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], FlightError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| FlightError::CorruptStore(String::from("truncated flight snapshot")))?;
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, FlightError> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, FlightError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(FlightError::CorruptStore(String::from(
                "invalid boolean byte in flight store",
            ))),
        }
    }

    fn u16(&mut self) -> Result<u16, FlightError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, FlightError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, FlightError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}
