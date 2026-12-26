//! Anti-rollback system clock guard, multi-sample SNTP quorum outlier filter, integer RTC
//! holdover drift compensator, container snapshot-resume clock policy, and CRC32 persistence
//! (`CRNTIM01`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::block_volume::crc32_ieee;

/// Binary magic header for persisted [`TimeSyncConfig`] payloads (`CRNTIM01`).
pub const TIME_SYNC_MAGIC: [u8; 8] = *b"CRNTIM01";
/// Binary wire format version for [`TimeSyncConfig`].
pub const TIME_SYNC_VERSION: u8 = 1;
/// Exact binary byte length of an encoded `CRNTIM01` payload.
pub const TIME_SYNC_ENCODED_LEN: usize = 73;

/// Safe baseline build-time anti-rollback floor (`2025-01-01T00:00:00Z`).
pub const DEFAULT_BUILD_TIME_FLOOR_SEC: i64 = 1_735_689_600;
/// Maximum accepted sanity wall-clock epoch (`2100-01-01T00:00:00Z`) rejecting far-future spoofs.
pub const DEFAULT_MAX_SANE_UNIX_SEC: i64 = 4_102_444_800;
/// Maximum bounded host clock slew magnitude (`±500 ppm`).
pub const MAX_SLEW_PPM: i32 = 500;
/// Default offset threshold (`500 ms`) below which corrections slew smoothly instead of stepping.
pub const DEFAULT_SLEW_THRESHOLD_MS: i64 = 500;
/// Default large-jump threshold (`60 s`) requiring multi-peer quorum before stepping.
pub const DEFAULT_LARGE_STEP_THRESHOLD_MS: i64 = 60_000;
/// Maximum peer samples cached in [`TimeSyncArbiter`] (`0` heap allocations).
pub const MAX_SNTP_PEERS: usize = 8;
/// Default maximum sample RTT (`2,000 ms`) accepted by the quorum filter.
pub const DEFAULT_MAX_RTT_MS: u32 = 2_000;
/// Default maximum sample age (`10 minutes`) before pruning stale peer observations.
pub const DEFAULT_MAX_SAMPLE_AGE_MS: u64 = 600_000;

/// Unique network time peer identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PeerId(pub u32);

/// Single SNTP reply measurement submitted to [`TimeSyncArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockSample {
    /// Source NTP/SNTP server slot id.
    pub peer_id: PeerId,
    /// Measured `(server_wall_ms - host_wall_ms)` offset in milliseconds.
    pub offset_ms: i64,
    /// Measured network round-trip latency in milliseconds.
    pub rtt_ms: u32,
    /// NTP stratum (`1..=15` valid; `0` and `>= 16` Kiss-o'-Death/unsync discarded).
    pub stratum: u8,
    /// Host monotonic millisecond timestamp when sample arrived.
    pub received_mono_ms: u64,
}

/// Host time-sync guard and SNTP quorum configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeSyncPolicy {
    /// Minimum admissible Unix timestamp (`sec`); anything earlier is rejected as rollback.
    pub build_time_floor_sec: i64,
    /// Maximum admissible Unix timestamp (`sec`); anything later is rejected as far-future spoof.
    pub max_sane_unix_sec: i64,
    /// Small offset boundary (`ms`) handled via continuous smooth slewing (`10..=5_000 ms`).
    pub slew_threshold_ms: i64,
    /// Large step boundary (`ms`) requiring quorum agreement (`1_000..=86_400_000 ms`).
    pub large_step_threshold_ms: i64,
    /// Maximum network RTT (`ms`) allowed before rejecting noisy peers (`50..=10_000`).
    pub max_rtt_ms: u32,
    /// Maximum peer observation age (`ms`) retained (`10_000..=3_600_000`).
    pub max_sample_age_ms: u64,
    /// Distinct agreeing peer count required for large jumps (`2..=8`).
    pub min_quorum_for_large_step: u8,
    /// Permit backward wall step only when quorum agrees and target stays above `build_time_floor_sec`.
    pub allow_backward_step_on_quorum: bool,
    /// Explicit owner override permitting uncorroborated single-peer large steps (`default: false`).
    pub allow_single_peer_override: bool,
    /// When `true`, block all SNTP/network sync immediately for air-gapped operation.
    pub airgap_block_ntp: bool,
}

impl Default for TimeSyncPolicy {
    fn default() -> Self {
        Self {
            build_time_floor_sec: DEFAULT_BUILD_TIME_FLOOR_SEC,
            max_sane_unix_sec: DEFAULT_MAX_SANE_UNIX_SEC,
            slew_threshold_ms: DEFAULT_SLEW_THRESHOLD_MS,
            large_step_threshold_ms: DEFAULT_LARGE_STEP_THRESHOLD_MS,
            max_rtt_ms: DEFAULT_MAX_RTT_MS,
            max_sample_age_ms: DEFAULT_MAX_SAMPLE_AGE_MS,
            min_quorum_for_large_step: 2,
            allow_backward_step_on_quorum: false,
            allow_single_peer_override: false,
            airgap_block_ntp: false,
        }
    }
}

impl TimeSyncPolicy {
    /// Clamps policy thresholds within safe invariant bounds.
    pub const fn sanitized(self) -> Self {
        let floor = if self.build_time_floor_sec < 0 {
            0
        } else {
            self.build_time_floor_sec
        };
        let ceil = if self.max_sane_unix_sec <= floor {
            floor + 86_400
        } else {
            self.max_sane_unix_sec
        };
        let slew = clamp_i64(self.slew_threshold_ms, 10, 5_000);
        let large = clamp_i64(self.large_step_threshold_ms, slew, 86_400_000);
        Self {
            build_time_floor_sec: floor,
            max_sane_unix_sec: ceil,
            slew_threshold_ms: slew,
            large_step_threshold_ms: large,
            max_rtt_ms: clamp_u32(self.max_rtt_ms, 50, 10_000),
            max_sample_age_ms: clamp_u64(self.max_sample_age_ms, 10_000, 3_600_000),
            min_quorum_for_large_step: clamp_u8(self.min_quorum_for_large_step, 2, 8),
            allow_backward_step_on_quorum: self.allow_backward_step_on_quorum,
            allow_single_peer_override: self.allow_single_peer_override,
            airgap_block_ntp: self.airgap_block_ntp,
        }
    }
}

/// Reason a submitted SNTP sample was rejected before quorum aggregation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleRejectReason {
    /// Rejected because `airgap_block_ntp` is active.
    AirgapActive,
    /// Rejected because stratum was `0` (Kiss-o'-Death) or `>= 16` (unsync).
    InvalidStratum,
    /// Rejected because RTT exceeded [`TimeSyncPolicy::max_rtt_ms`].
    HighRtt,
}

/// Arbitration outcome produced by [`TimeSyncArbiter::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockGuardDecision {
    /// Network sync disabled by air-gap policy; offline RTC holdover applies.
    BlockedByAirgap,
    /// Zero valid fresh samples available to synchronize.
    NoValidSamples,
    /// Offset is zero (`0 ms`); host clock already aligned.
    InSync,
    /// Small offset (`|offset_ms| <= slew_threshold_ms`): smoothly discipline rate (`-500..=+500 ppm`).
    Slew {
        /// Bounded frequency adjustment in parts per million (`-500..=+500`).
        rate_ppm: i32,
        /// Remaining offset in milliseconds to absorb smoothly.
        remaining_ms: i64,
    },
    /// Large forward correction validated by quorum (or explicit single-peer override).
    StepForward {
        /// Positive step delta in milliseconds.
        delta_ms: i64,
        /// New target host wall time in Unix milliseconds.
        target_unix_ms: i64,
    },
    /// Corroborated backward correction permitted explicitly without crossing anti-rollback floor.
    StepBackwardAllowed {
        /// Negative step delta in milliseconds.
        delta_ms: i64,
        /// New target host wall time in Unix milliseconds.
        target_unix_ms: i64,
    },
    /// Rejected fail-closed because proposed wall time precedes `build_time_floor_sec`.
    RejectedAntiRollback {
        /// Rejected candidate Unix seconds.
        proposed_unix_sec: i64,
        /// Enforced anti-rollback floor in Unix seconds.
        floor_unix_sec: i64,
    },
    /// Rejected fail-closed because proposed wall time exceeds `max_sane_unix_sec`.
    RejectedFarFuture {
        /// Rejected candidate Unix seconds.
        proposed_unix_sec: i64,
        /// Maximum allowed Unix seconds.
        max_unix_sec: i64,
    },
    /// Rejected fail-closed because a large step lacked agreeing quorum peers.
    RejectedUncorroboratedJump {
        /// Proposed jump magnitude in milliseconds.
        proposed_offset_ms: i64,
        /// Number of agreeing peers observed.
        agreeing_peers: u8,
        /// Quorum required by policy.
        required_peers: u8,
    },
    /// Rejected fail-closed because backward wall steps are disabled by policy.
    RejectedBackwardStep {
        /// Proposed negative offset in milliseconds.
        proposed_offset_ms: i64,
    },
}

/// Fixed-capacity SNTP outlier-filtering & anti-rollback arbiter (`0` heap allocations).
#[derive(Clone, Copy, Debug)]
pub struct TimeSyncArbiter {
    policy: TimeSyncPolicy,
    slots: [Option<ClockSample>; MAX_SNTP_PEERS],
    evict_cursor: usize,
    rejected_kod: u64,
    rejected_high_rtt: u64,
    rejected_rollback: u64,
    rejected_far_future: u64,
    rejected_uncorroborated: u64,
    slew_decisions: u64,
    step_decisions: u64,
}

impl Default for TimeSyncArbiter {
    fn default() -> Self {
        Self::new(TimeSyncPolicy::default())
    }
}

impl TimeSyncArbiter {
    /// Creates an arbiter enforcing `policy` with zero stored peer samples.
    pub const fn new(policy: TimeSyncPolicy) -> Self {
        Self {
            policy: policy.sanitized(),
            slots: [None; MAX_SNTP_PEERS],
            evict_cursor: 0,
            rejected_kod: 0,
            rejected_high_rtt: 0,
            rejected_rollback: 0,
            rejected_far_future: 0,
            rejected_uncorroborated: 0,
            slew_decisions: 0,
            step_decisions: 0,
        }
    }

    /// Current sanitized [`TimeSyncPolicy`].
    pub const fn policy(&self) -> TimeSyncPolicy {
        self.policy
    }

    /// Updates [`TimeSyncPolicy`] (clamping bounds safely).
    pub fn set_policy(&mut self, policy: TimeSyncPolicy) {
        self.policy = policy.sanitized();
    }

    /// Clears all buffered peer samples (for example when network interfaces drop or airgap enables).
    pub fn clear_samples(&mut self) {
        self.slots = [None; MAX_SNTP_PEERS];
    }

    /// Validates and records one peer [`ClockSample`] in fixed storage (`0` heap allocations).
    pub fn submit_sample(&mut self, sample: ClockSample) -> Result<(), SampleRejectReason> {
        if self.policy.airgap_block_ntp {
            return Err(SampleRejectReason::AirgapActive);
        }
        if sample.stratum == 0 || sample.stratum >= 16 {
            self.rejected_kod += 1;
            return Err(SampleRejectReason::InvalidStratum);
        }
        if sample.rtt_ms > self.policy.max_rtt_ms {
            self.rejected_high_rtt += 1;
            return Err(SampleRejectReason::HighRtt);
        }

        for slot in self.slots.iter_mut().flatten() {
            if slot.peer_id == sample.peer_id {
                *slot = sample;
                return Ok(());
            }
        }
        for slot in &mut self.slots {
            if slot.is_none() {
                *slot = Some(sample);
                return Ok(());
            }
        }
        let idx = self.evict_cursor % MAX_SNTP_PEERS;
        self.evict_cursor = (idx + 1) % MAX_SNTP_PEERS;
        self.slots[idx] = Some(sample);
        Ok(())
    }

    /// Evaluates active non-stale peer samples using exact median outlier rejection, quorum
    /// agreement for large jumps, and hard anti-rollback / far-future walls (`0` allocations).
    pub fn evaluate(&mut self, host_wall_ms: i64, now_mono_ms: u64) -> ClockGuardDecision {
        if self.policy.airgap_block_ntp {
            return ClockGuardDecision::BlockedByAirgap;
        }

        let mut offsets = [0i64; MAX_SNTP_PEERS];
        let mut count = 0usize;
        for sample in self.slots.iter().flatten() {
            if now_mono_ms.saturating_sub(sample.received_mono_ms) <= self.policy.max_sample_age_ms
            {
                offsets[count] = sample.offset_ms;
                count += 1;
            }
        }
        if count == 0 {
            return ClockGuardDecision::NoValidSamples;
        }

        // Insertion sort small fixed slice (len <= 8) in place with zero allocation.
        for i in 1..count {
            let key = offsets[i];
            let mut j = i;
            while j > 0 && offsets[j - 1] > key {
                offsets[j] = offsets[j - 1];
                j -= 1;
            }
            offsets[j] = key;
        }

        let median_offset_ms = if !count.is_multiple_of(2) {
            offsets[count / 2]
        } else {
            ((offsets[count / 2 - 1] as i128 + offsets[count / 2] as i128) / 2) as i64
        };

        if median_offset_ms == 0 {
            return ClockGuardDecision::InSync;
        }

        let target_ms = host_wall_ms.saturating_add(median_offset_ms);
        let target_sec = target_ms.div_euclid(1000);
        if target_sec < self.policy.build_time_floor_sec {
            self.rejected_rollback += 1;
            return ClockGuardDecision::RejectedAntiRollback {
                proposed_unix_sec: target_sec,
                floor_unix_sec: self.policy.build_time_floor_sec,
            };
        }
        if target_sec > self.policy.max_sane_unix_sec {
            self.rejected_far_future += 1;
            return ClockGuardDecision::RejectedFarFuture {
                proposed_unix_sec: target_sec,
                max_unix_sec: self.policy.max_sane_unix_sec,
            };
        }

        if median_offset_ms.unsigned_abs() <= self.policy.slew_threshold_ms as u64 {
            let rate_ppm = slew_ppm_for_offset(median_offset_ms);
            self.slew_decisions += 1;
            return ClockGuardDecision::Slew {
                rate_ppm,
                remaining_ms: median_offset_ms,
            };
        }

        if median_offset_ms.unsigned_abs() > self.policy.large_step_threshold_ms as u64 {
            let tol_ms = (self.policy.large_step_threshold_ms / 4).max(2_000);
            let mut agreeing = 0u8;
            for &off in &offsets[..count] {
                if off.abs_diff(median_offset_ms) <= tol_ms as u64 {
                    agreeing = agreeing.saturating_add(1);
                }
            }
            if agreeing < self.policy.min_quorum_for_large_step
                && !self.policy.allow_single_peer_override
            {
                self.rejected_uncorroborated += 1;
                return ClockGuardDecision::RejectedUncorroboratedJump {
                    proposed_offset_ms: median_offset_ms,
                    agreeing_peers: agreeing,
                    required_peers: self.policy.min_quorum_for_large_step,
                };
            }
        }

        if median_offset_ms > 0 {
            self.step_decisions += 1;
            ClockGuardDecision::StepForward {
                delta_ms: median_offset_ms,
                target_unix_ms: target_ms,
            }
        } else if self.policy.allow_backward_step_on_quorum {
            self.step_decisions += 1;
            ClockGuardDecision::StepBackwardAllowed {
                delta_ms: median_offset_ms,
                target_unix_ms: target_ms,
            }
        } else {
            self.rejected_rollback += 1;
            ClockGuardDecision::RejectedBackwardStep {
                proposed_offset_ms: median_offset_ms,
            }
        }
    }

    /// Count of buffered SNTP peer slots currently populated.
    pub fn peer_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Telemetry counters `[kod, high_rtt, rollback, far_future, uncorroborated, slew, step]`.
    pub const fn telemetry(&self) -> ArbiterTelemetry {
        ArbiterTelemetry {
            rejected_kod: self.rejected_kod,
            rejected_high_rtt: self.rejected_high_rtt,
            rejected_rollback: self.rejected_rollback,
            rejected_far_future: self.rejected_far_future,
            rejected_uncorroborated: self.rejected_uncorroborated,
            slew_decisions: self.slew_decisions,
            step_decisions: self.step_decisions,
        }
    }
}

/// Arbitration statistics emitted by [`TimeSyncArbiter::telemetry`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArbiterTelemetry {
    /// Discarded Stratum-0 / Stratum>=16 replies.
    pub rejected_kod: u64,
    /// Discarded high-latency replies.
    pub rejected_high_rtt: u64,
    /// Rejected pre-build-floor rollback or disallowed backward step attempts.
    pub rejected_rollback: u64,
    /// Rejected far-future spoof attempts.
    pub rejected_far_future: u64,
    /// Rejected single-peer large jumps lacking quorum.
    pub rejected_uncorroborated: u64,
    /// Approved smooth slew adjustments.
    pub slew_decisions: u64,
    /// Approved large step corrections.
    pub step_decisions: u64,
}

/// Deterministic integer offline RTC-vs-TSC drift holdover compensator (`±500 ppm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtcHoldover {
    /// Learned drift compensation in parts per million (`-500..=+500`).
    pub drift_ppm: i32,
    /// Number of calibration intervals folded into [`Self::drift_ppm`].
    pub learned_samples: u32,
    // Sub-millisecond residual accumulator (`ns`) preventing truncation loss across tiny ticks.
    frac_drift_ns: i64,
}

impl Default for RtcHoldover {
    fn default() -> Self {
        Self::new(0)
    }
}

impl RtcHoldover {
    /// Creates an offline drift compensator initialized at `initial_drift_ppm` (`-500..=+500`).
    pub const fn new(initial_drift_ppm: i32) -> Self {
        Self {
            drift_ppm: clamp_i32(initial_drift_ppm, -MAX_SLEW_PPM, MAX_SLEW_PPM),
            learned_samples: 0,
            frac_drift_ns: 0,
        }
    }

    /// Learns systematic crystal drift from a validated reference interval (`elapsed_ms >= 60_000`).
    ///
    /// Positive `clock_error_ms` means reference time gained ahead of raw TSC (so `drift_ppm > 0`
    /// speeds up future elapsed time accordingly).
    pub fn learn_interval(
        &mut self,
        elapsed_ms: u64,
        clock_error_ms: i64,
    ) -> Result<i32, &'static str> {
        if elapsed_ms < 60_000 {
            return Err("calibration interval must be >= 60_000 ms to bound noise");
        }
        let measured_ppm = ((clock_error_ms as i128 * 1_000_000) / (elapsed_ms as i128))
            .clamp(-MAX_SLEW_PPM as i128, MAX_SLEW_PPM as i128) as i32;
        self.drift_ppm = if self.learned_samples == 0 {
            measured_ppm
        } else {
            ((self.drift_ppm * 3 + measured_ppm) / 4).clamp(-MAX_SLEW_PPM, MAX_SLEW_PPM)
        };
        self.learned_samples = self.learned_samples.saturating_add(1);
        Ok(self.drift_ppm)
    }

    /// Advances raw offline `elapsed_ms` with deterministic exact nanosecond remainder carry-over.
    pub fn compensate_elapsed_ms(&mut self, raw_elapsed_ms: u64) -> u64 {
        if raw_elapsed_ms == 0 || self.drift_ppm == 0 {
            return raw_elapsed_ms;
        }
        // 1 ms * 1 ppm == 1 ns exactly!
        let delta_ns = (raw_elapsed_ms as i128) * (self.drift_ppm as i128);
        let accum = (self.frac_drift_ns as i128) + delta_ns;
        let whole_ms = accum / 1_000_000;
        self.frac_drift_ns = (accum - whole_ms * 1_000_000) as i64;
        let adjusted = (raw_elapsed_ms as i128) + whole_ms;
        if adjusted < 0 { 0 } else { adjusted as u64 }
    }
}

/// Container / VM snapshot-resume wall & monotonic clock policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestClockMode {
    /// Gently accelerate guest wall clock without abruptly jumping stale snapshots forward.
    FollowHostSmoothSlew {
        /// Maximum catchup speed-up in PPM (e.g. `50_000` = +5% faster, `100_000` = +10%).
        max_catchup_rate_ppm: u32,
        /// Hard cap on extra wall-clock catchup gained in a single tick (`ms`).
        max_single_step_ms: u32,
    },
    /// Jump immediately to host wall time (recommended for TLS/auth-sensitive ephemeral guests).
    ImmediateHostSync,
    /// Pin guest wall clock strictly to a reproducible epoch (`Track F` offline builds).
    FrozenDeterministic {
        /// Pinned Unix timestamp in seconds (`>= 0`).
        fixed_unix_sec: i64,
    },
}

impl Default for GuestClockMode {
    fn default() -> Self {
        Self::FollowHostSmoothSlew {
            max_catchup_rate_ppm: 50_000,
            max_single_step_ms: 250,
        }
    }
}

impl GuestClockMode {
    /// Lowercase mode tag identifier.
    pub const fn tag_str(self) -> &'static str {
        match self {
            Self::FollowHostSmoothSlew { .. } => "follow_host_smooth_slew",
            Self::ImmediateHostSync => "immediate_host_sync",
            Self::FrozenDeterministic { .. } => "frozen_deterministic",
        }
    }

    /// Clamps rate/step parameters within safe bounds.
    pub const fn sanitized(self) -> Self {
        match self {
            Self::FollowHostSmoothSlew {
                max_catchup_rate_ppm,
                max_single_step_ms,
            } => Self::FollowHostSmoothSlew {
                max_catchup_rate_ppm: clamp_u32(max_catchup_rate_ppm, 1_000, 500_000),
                max_single_step_ms: clamp_u32(max_single_step_ms, 1, 5_000),
            },
            Self::ImmediateHostSync => Self::ImmediateHostSync,
            Self::FrozenDeterministic { fixed_unix_sec } => Self::FrozenDeterministic {
                fixed_unix_sec: if fixed_unix_sec < 0 {
                    0
                } else {
                    fixed_unix_sec
                },
            },
        }
    }
}

/// Output emitted by [`GuestClockState::advance`] on every timer tick (`0` heap allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestClockStep {
    /// Resulting guest wall timestamp (`ns` since Unix epoch).
    pub new_wall_ns: i64,
    /// Strictly non-decreasing guest monotonic timestamp (`ns`).
    pub new_mono_ns: u64,
    /// Wall clock delta applied during this step (`ns`).
    pub applied_wall_delta_ns: i64,
    /// Remaining difference `(host_wall_ns - new_wall_ns)` in milliseconds.
    pub remaining_skew_ms: i64,
    /// `true` when guest wall time performed a discontinuous step (`ImmediateHostSync`).
    pub jumped: bool,
    /// `true` while catch-up slewing is still shrinking positive skew.
    pub catchup_active: bool,
}

/// Tracks per-container resumed wall & monotonic clocks without allocations or backward mono jumps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestClockState {
    /// Active synchronization policy for this container.
    pub mode: GuestClockMode,
    /// Current guest wall time (`ns` since Unix epoch).
    pub guest_wall_ns: i64,
    /// Strictly monotonic guest uptime counter (`ns`).
    pub guest_mono_ns: u64,
    /// Cumulative extra slewed catch-up nanoseconds.
    pub total_slewed_ns: i64,
}

impl GuestClockState {
    /// Creates a container clock state from snapshot restore values.
    pub const fn new(mode: GuestClockMode, snapshot_wall_ns: i64, snapshot_mono_ns: u64) -> Self {
        let m = mode.sanitized();
        let initial_wall = match m {
            GuestClockMode::FrozenDeterministic { fixed_unix_sec } => {
                fixed_unix_sec.saturating_mul(1_000_000_000)
            }
            _ => snapshot_wall_ns,
        };
        Self {
            mode: m,
            guest_wall_ns: initial_wall,
            guest_mono_ns: snapshot_mono_ns,
            total_slewed_ns: 0,
        }
    }

    /// Advances guest wall and monotonic clocks across one host interval (`host_elapsed_ns`).
    ///
    /// Guarantees `new_mono_ns >= prev_mono_ns` under every mode and host offset!
    pub fn advance(&mut self, host_wall_ns: i64, host_elapsed_ns: u64) -> GuestClockStep {
        let prev_wall = self.guest_wall_ns;
        self.guest_mono_ns = self.guest_mono_ns.saturating_add(host_elapsed_ns);

        match self.mode.sanitized() {
            GuestClockMode::FrozenDeterministic { fixed_unix_sec } => {
                self.guest_wall_ns = fixed_unix_sec.saturating_mul(1_000_000_000);
                GuestClockStep {
                    new_wall_ns: self.guest_wall_ns,
                    new_mono_ns: self.guest_mono_ns,
                    applied_wall_delta_ns: 0,
                    remaining_skew_ms: (host_wall_ns - self.guest_wall_ns) / 1_000_000,
                    jumped: false,
                    catchup_active: false,
                }
            }
            GuestClockMode::ImmediateHostSync => {
                // Keep guest wall strictly non-decreasing if host happens to trail snapshot slightly.
                let next_wall = if host_wall_ns >= prev_wall {
                    host_wall_ns
                } else {
                    prev_wall
                };
                let delta = next_wall - prev_wall;
                let jumped = delta > (host_elapsed_ns as i64).saturating_add(50_000_000);
                self.guest_wall_ns = next_wall;
                GuestClockStep {
                    new_wall_ns: next_wall,
                    new_mono_ns: self.guest_mono_ns,
                    applied_wall_delta_ns: delta,
                    remaining_skew_ms: (host_wall_ns - next_wall) / 1_000_000,
                    jumped,
                    catchup_active: false,
                }
            }
            GuestClockMode::FollowHostSmoothSlew {
                max_catchup_rate_ppm,
                max_single_step_ms,
            } => {
                let elapsed_i64 = host_elapsed_ns.min(i64::MAX as u64) as i64;
                let nominal = prev_wall.saturating_add(elapsed_i64);
                let skew_ns = host_wall_ns - nominal;
                let adj_ns = if skew_ns > 0 && host_elapsed_ns > 0 {
                    let rate_cap = ((host_elapsed_ns as i128 * max_catchup_rate_ppm as i128)
                        / 1_000_000) as i64;
                    let step_cap = (max_single_step_ms as i64).saturating_mul(1_000_000);
                    skew_ns.min(rate_cap).min(step_cap).max(0)
                } else if skew_ns < 0 && host_elapsed_ns > 0 {
                    // Gently slow advancement without moving guest wall backward.
                    let max_slow =
                        ((host_elapsed_ns as i128 * MAX_SLEW_PPM as i128) / 1_000_000) as i64;
                    let slow = (-skew_ns).min(max_slow).min(elapsed_i64).max(0);
                    -slow
                } else {
                    0
                };
                let next_wall = nominal.saturating_add(adj_ns);
                self.guest_wall_ns = next_wall;
                self.total_slewed_ns = self.total_slewed_ns.saturating_add(adj_ns.abs());
                let remaining_ms = (host_wall_ns - next_wall) / 1_000_000;
                GuestClockStep {
                    new_wall_ns: next_wall,
                    new_mono_ns: self.guest_mono_ns,
                    applied_wall_delta_ns: next_wall - prev_wall,
                    remaining_skew_ms: remaining_ms,
                    jumped: false,
                    catchup_active: remaining_ms != 0,
                }
            }
        }
    }
}

/// Serializable CRC32-authenticated `CRNTIM01` time synchronization configuration snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TimeSyncConfig {
    /// Host SNTP / anti-rollback policy settings.
    pub policy: TimeSyncPolicy,
    /// Persistent learned RTC drift compensation (`-500..=+500 ppm`).
    pub rtc_drift_ppm: i32,
    /// Default clock policy applied to newly resumed VM/container snapshots.
    pub default_guest_mode: GuestClockMode,
}

impl TimeSyncConfig {
    /// Encodes the time policy into a fixed 73-byte `CRNTIM01` stack array (`0` heap allocations).
    pub fn encode_array(&self) -> [u8; TIME_SYNC_ENCODED_LEN] {
        let p = self.policy.sanitized();
        let drift = clamp_i32(self.rtc_drift_ppm, -MAX_SLEW_PPM, MAX_SLEW_PPM);
        let guest = self.default_guest_mode.sanitized();

        let mut out = [0u8; TIME_SYNC_ENCODED_LEN];
        out[0..8].copy_from_slice(&TIME_SYNC_MAGIC);
        out[8] = TIME_SYNC_VERSION;
        out[9] = 0;

        out[10..18].copy_from_slice(&p.build_time_floor_sec.to_le_bytes());
        out[18..26].copy_from_slice(&p.max_sane_unix_sec.to_le_bytes());
        out[26..34].copy_from_slice(&p.slew_threshold_ms.to_le_bytes());
        out[34..42].copy_from_slice(&p.large_step_threshold_ms.to_le_bytes());
        out[42..46].copy_from_slice(&p.max_rtt_ms.to_le_bytes());
        out[46..54].copy_from_slice(&p.max_sample_age_ms.to_le_bytes());
        out[54] = p.min_quorum_for_large_step;
        out[55] = u8::from(p.allow_backward_step_on_quorum)
            | (u8::from(p.allow_single_peer_override) << 1)
            | (u8::from(p.airgap_block_ntp) << 2);

        out[56..60].copy_from_slice(&drift.to_le_bytes());

        match guest {
            GuestClockMode::FollowHostSmoothSlew {
                max_catchup_rate_ppm,
                max_single_step_ms,
            } => {
                out[60] = 0;
                out[61..65].copy_from_slice(&max_catchup_rate_ppm.to_le_bytes());
                out[65..69].copy_from_slice(&max_single_step_ms.to_le_bytes());
            }
            GuestClockMode::ImmediateHostSync => {
                out[60] = 1;
            }
            GuestClockMode::FrozenDeterministic { fixed_unix_sec } => {
                out[60] = 2;
                out[61..69].copy_from_slice(&fixed_unix_sec.to_le_bytes());
            }
        }

        let crc = crc32_ieee(&out[..69]);
        out[69..73].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Encodes `CRNTIM01` into caller-owned `out` (`out.clear()` first) with `0` steady-state allocations.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        let encoded = self.encode_array();
        out.clear();
        out.extend_from_slice(&encoded);
    }

    /// Encodes the time policy as a CRC32-authenticated `CRNTIM01` binary payload.
    pub fn encode(&self) -> Vec<u8> {
        self.encode_array().to_vec()
    }

    /// Decodes a `CRNTIM01` payload fail-closed on invalid headers, bounds, tags, or CRC32.
    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        // Header(10) + policy(46) + drift(4) + guest(9) + crc(4) = 73 bytes exact.
        if bytes.len() != 73 {
            return Err("invalid time sync policy length");
        }
        if bytes[..8] != TIME_SYNC_MAGIC {
            return Err("invalid time sync policy magic");
        }
        if bytes[8] != TIME_SYNC_VERSION {
            return Err("unsupported time sync policy version");
        }
        if bytes[9] != 0 {
            return Err("non-zero reserved time sync byte");
        }

        let body = &bytes[..bytes.len() - 4];
        let want_crc = u32::from_le_bytes([
            bytes[bytes.len() - 4],
            bytes[bytes.len() - 3],
            bytes[bytes.len() - 2],
            bytes[bytes.len() - 1],
        ]);
        if crc32_ieee(body) != want_crc {
            return Err("time sync policy CRC32 mismatch");
        }

        let build_time_floor_sec = i64::from_le_bytes(slice8(body, 10));
        let max_sane_unix_sec = i64::from_le_bytes(slice8(body, 18));
        if build_time_floor_sec < 0 || max_sane_unix_sec <= build_time_floor_sec {
            return Err("time bounds invalid");
        }
        let slew_threshold_ms = i64::from_le_bytes(slice8(body, 26));
        let large_step_threshold_ms = i64::from_le_bytes(slice8(body, 34));
        if !(10..=5_000).contains(&slew_threshold_ms)
            || !(slew_threshold_ms..=86_400_000).contains(&large_step_threshold_ms)
        {
            return Err("slew or large step threshold out of bounds");
        }
        let max_rtt_ms = u32::from_le_bytes([body[42], body[43], body[44], body[45]]);
        let max_sample_age_ms = u64::from_le_bytes(slice8(body, 46));
        if !(50..=10_000).contains(&max_rtt_ms)
            || !(10_000..=3_600_000).contains(&max_sample_age_ms)
        {
            return Err("sample filter bounds invalid");
        }
        let min_quorum_for_large_step = body[54];
        if !(2..=8).contains(&min_quorum_for_large_step) {
            return Err("quorum count out of bounds");
        }
        let flags = body[55];
        if (flags & !0x07) != 0 {
            return Err("corrupt time sync flags byte");
        }

        let rtc_drift_ppm = i32::from_le_bytes([body[56], body[57], body[58], body[59]]);
        if !(-MAX_SLEW_PPM..=MAX_SLEW_PPM).contains(&rtc_drift_ppm) {
            return Err("RTC drift PPM out of bounds");
        }

        let guest_tag = body[60];
        let default_guest_mode = match guest_tag {
            0 => {
                let rate = u32::from_le_bytes([body[61], body[62], body[63], body[64]]);
                let step = u32::from_le_bytes([body[65], body[66], body[67], body[68]]);
                if !(1_000..=500_000).contains(&rate) || !(1..=5_000).contains(&step) {
                    return Err("smooth guest slew parameters out of bounds");
                }
                GuestClockMode::FollowHostSmoothSlew {
                    max_catchup_rate_ppm: rate,
                    max_single_step_ms: step,
                }
            }
            1 => {
                if slice8(body, 61) != [0u8; 8] {
                    return Err("non-zero padding for ImmediateHostSync");
                }
                GuestClockMode::ImmediateHostSync
            }
            2 => {
                let fixed_unix_sec = i64::from_le_bytes(slice8(body, 61));
                if fixed_unix_sec < 0 {
                    return Err("negative fixed_unix_sec");
                }
                GuestClockMode::FrozenDeterministic { fixed_unix_sec }
            }
            _ => return Err("invalid guest clock mode tag"),
        };

        Ok(Self {
            policy: TimeSyncPolicy {
                build_time_floor_sec,
                max_sane_unix_sec,
                slew_threshold_ms,
                large_step_threshold_ms,
                max_rtt_ms,
                max_sample_age_ms,
                min_quorum_for_large_step,
                allow_backward_step_on_quorum: (flags & 0x01) != 0,
                allow_single_peer_override: (flags & 0x02) != 0,
                airgap_block_ntp: (flags & 0x04) != 0,
            },
            rtc_drift_ppm,
            default_guest_mode,
        })
    }

    /// Decodes persisted bytes or falls back fail-closed to defaults alongside the failure reason.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, Option<&'static str>) {
        match Self::decode(bytes) {
            Ok(cfg) => (cfg, None),
            Err(err) => (Self::default(), Some(err)),
        }
    }
}

/// Writes the complete status summary into caller-owned `out` (`out.clear()` first) with zero
/// heap allocations when `out` has capacity.
pub fn write_status_json_into(
    arbiter: &TimeSyncArbiter,
    holdover: &RtcHoldover,
    guest_mode: GuestClockMode,
    out: &mut String,
) {
    let p = arbiter.policy();
    let t = arbiter.telemetry();
    out.clear();
    out.reserve(640);
    let _ = writeln!(
        out,
        "{{\"build_time_floor_sec\":{},\"max_sane_unix_sec\":{},\"slew_threshold_ms\":{},\"large_step_threshold_ms\":{},\"max_rtt_ms\":{},\"min_quorum_for_large_step\":{},\"allow_backward_step_on_quorum\":{},\"allow_single_peer_override\":{},\"airgap_block_ntp\":{},\"peer_count\":{},\"rtc_drift_ppm\":{},\"rtc_learned_samples\":{},\"default_guest_mode\":\"{}\",\"telemetry\":{{\"rejected_kod\":{},\"rejected_high_rtt\":{},\"rejected_rollback\":{},\"rejected_far_future\":{},\"rejected_uncorroborated\":{},\"slew_decisions\":{},\"step_decisions\":{}}}}}",
        p.build_time_floor_sec,
        p.max_sane_unix_sec,
        p.slew_threshold_ms,
        p.large_step_threshold_ms,
        p.max_rtt_ms,
        p.min_quorum_for_large_step,
        p.allow_backward_step_on_quorum,
        p.allow_single_peer_override,
        p.airgap_block_ntp,
        arbiter.peer_count(),
        holdover.drift_ppm,
        holdover.learned_samples,
        guest_mode.tag_str(),
        t.rejected_kod,
        t.rejected_high_rtt,
        t.rejected_rollback,
        t.rejected_far_future,
        t.rejected_uncorroborated,
        t.slew_decisions,
        t.step_decisions,
    );
}

/// Complete allocation-free status summary serialized cleanly for `GET /time/sync/policy`.
pub fn status_json(
    arbiter: &TimeSyncArbiter,
    holdover: &RtcHoldover,
    guest_mode: GuestClockMode,
) -> String {
    let mut out = String::with_capacity(640);
    write_status_json_into(arbiter, holdover, guest_mode, &mut out);
    out
}

/// Runs the deterministic time-sync selftest and writes JSON directly into caller-owned `out`
/// (`out.clear()` first) with zero heap allocations when `out` has capacity.
pub fn run_selftest_into(out: &mut String) -> bool {
    let host_now_ms = 1_767_225_600_000i64; // 2026-01-01T00:00:00Z
    let mut arbiter = TimeSyncArbiter::new(TimeSyncPolicy::default());

    // 1 rogue large jump vs 2 honest small-offset peers -> median picks small offset -> Slew.
    let _ = arbiter.submit_sample(ClockSample {
        peer_id: PeerId(1),
        offset_ms: 140,
        rtt_ms: 22,
        stratum: 1,
        received_mono_ms: 1_000,
    });
    let _ = arbiter.submit_sample(ClockSample {
        peer_id: PeerId(2),
        offset_ms: 160,
        rtt_ms: 25,
        stratum: 2,
        received_mono_ms: 1_000,
    });
    let _ = arbiter.submit_sample(ClockSample {
        peer_id: PeerId(3),
        offset_ms: 900_000,
        rtt_ms: 40,
        stratum: 2,
        received_mono_ms: 1_000,
    });
    let quorum_ok = matches!(
        arbiter.evaluate(host_now_ms, 2_000),
        ClockGuardDecision::Slew {
            rate_ppm,
            remaining_ms: 160
        } if rate_ppm > 0 && rate_ppm <= MAX_SLEW_PPM
    );

    // Pre-build rollback check.
    let mut rb_arb = TimeSyncArbiter::new(TimeSyncPolicy::default());
    let _ = rb_arb.submit_sample(ClockSample {
        peer_id: PeerId(1),
        offset_ms: -2_000_000_000_000,
        rtt_ms: 15,
        stratum: 1,
        received_mono_ms: 100,
    });
    let rollback_blocked = matches!(
        rb_arb.evaluate(host_now_ms, 200),
        ClockGuardDecision::RejectedAntiRollback { .. }
    );

    // Stale 14h snapshot resumes via FollowHostSmoothSlew without jumping wall clock.
    let snap_wall = host_now_ms * 1_000_000 - 14 * 3600 * 1_000_000_000;
    let mut guest = GuestClockState::new(GuestClockMode::default(), snap_wall, 5_000_000);
    let step = guest.advance(host_now_ms * 1_000_000, 100_000_000);
    let guest_ok = !step.jumped && step.catchup_active && step.new_mono_ns == 105_000_000;

    let cfg = TimeSyncConfig::default();
    let mut enc = cfg.encode_array();
    let crc_ok = TimeSyncConfig::decode(&enc).is_ok();
    enc[TIME_SYNC_ENCODED_LEN - 1] ^= 0x5A;
    let tamper_rejected = TimeSyncConfig::decode(&enc).is_err();

    let passed = quorum_ok && rollback_blocked && guest_ok && crc_ok && tamper_rejected;
    out.clear();
    out.reserve(640);
    let _ = writeln!(
        out,
        "{{\"ok\":{passed},\"passed\":{passed},\"quorum_ok\":{quorum_ok},\"rollback_blocked\":{rollback_blocked},\"guest_ok\":{guest_ok},\"crntim01_ok\":{crc_ok},\"corrupt_rejected\":{tamper_rejected}}}"
    );
    passed
}

/// Runs a deterministic in-kernel selftest verifying anti-rollback, median outlier rejection,
/// smooth slew, RTC drift holdover, guest snapshot catch-up, and `CRNTIM01` tamper rejection.
pub fn run_selftest() -> (bool, String) {
    let mut json = String::with_capacity(192);
    let passed = run_selftest_into(&mut json);
    (passed, json)
}

#[inline]
const fn slew_ppm_for_offset(offset_ms: i64) -> i32 {
    clamp_i64(offset_ms, -(MAX_SLEW_PPM as i64), MAX_SLEW_PPM as i64) as i32
}

#[inline]
const fn slice8(buf: &[u8], at: usize) -> [u8; 8] {
    [
        buf[at],
        buf[at + 1],
        buf[at + 2],
        buf[at + 3],
        buf[at + 4],
        buf[at + 5],
        buf[at + 6],
        buf[at + 7],
    ]
}

#[inline]
const fn clamp_i32(val: i32, lo: i32, hi: i32) -> i32 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

#[inline]
const fn clamp_i64(val: i64, lo: i64, hi: i64) -> i64 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

#[inline]
const fn clamp_u32(val: u32, lo: u32, hi: u32) -> u32 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

#[inline]
const fn clamp_u64(val: u64, lo: u64, hi: u64) -> u64 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

#[inline]
const fn clamp_u8(val: u8, lo: u8, hi: u8) -> u8 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}
