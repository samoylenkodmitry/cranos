use alloc::string::String;

use crate::openai_sse::push_u64_dec;

/// Fixed rolling frame count retained for MTP percentiles (`128` frames, zero heap traffic).
pub const MTP_WINDOW_FRAMES: usize = 128;
/// Target maximum p99 Motion-to-Photon latency at 120 Hz (`35_000 us` = `35 ms`).
pub const TARGET_120HZ_MTP_US: u64 = 35_000;

/// Temporal synthesis mode protecting Beat Saber smoothness when render/encode misses budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReprojectionMode {
    /// Native locked full-refresh presentation (`120 Hz` native frames).
    #[default]
    Off,
    /// Temporary half-rate Async Spacewarp / motion reprojection to preserve smooth head turn.
    HalfRateAsw,
}

impl ReprojectionMode {
    /// Lowercase status label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::HalfRateAsw => "half_rate_asw",
        }
    }
}

/// Per-frame timing and congestion telemetry ingested by [`AdaptiveStreamController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamFrameMetrics {
    /// Frame timestamp in microseconds.
    pub timestamp_us: u64,
    /// Game + compositor render duration in microseconds.
    pub render_us: u32,
    /// NVENC stereo encode duration in microseconds.
    pub encode_us: u32,
    /// Host-to-headset wire delivery latency in microseconds.
    pub transport_us: u32,
    /// Headset hardware decode latency in microseconds.
    pub decode_us: u32,
    /// Headset scanout/vsync wait in microseconds.
    pub display_wait_us: u32,
    /// Pending unacknowledged socket/ring queue depth in frames.
    pub queue_depth: u16,
    /// Current interval packet loss in ppm (`0..=1_000_000`).
    pub packet_loss_ppm: u32,
    /// `true` if a frame dropped before reaching scanout.
    pub frame_dropped: bool,
}

impl StreamFrameMetrics {
    /// Total end-to-end Motion-to-Photon latency in microseconds.
    pub const fn total_mtp_us(self) -> u64 {
        (self.render_us as u64)
            .saturating_add(self.encode_us as u64)
            .saturating_add(self.transport_us as u64)
            .saturating_add(self.decode_us as u64)
            .saturating_add(self.display_wait_us as u64)
    }

    /// Host GPU + encode pipeline time compared against `1_000_000 / refresh_hz`.
    pub const fn host_pipeline_us(self) -> u64 {
        (self.render_us as u64).saturating_add(self.encode_us as u64)
    }
}

/// Snapshot of adaptive bitrate, reprojection mode, and MTP latency percentiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaptiveStreamState {
    /// Active target video bitrate in kbps.
    pub bitrate_kbps: u32,
    /// Active temporal reprojection mode.
    pub reprojection: ReprojectionMode,
    /// Rolling window sample count (`<= 128`).
    pub sample_count: usize,
    /// Median MTP latency in microseconds.
    pub p50_mtp_us: u64,
    /// 95th-percentile MTP latency in microseconds.
    pub p95_mtp_us: u64,
    /// 99th-percentile MTP latency in microseconds.
    pub p99_mtp_us: u64,
    /// Maximum MTP latency inside the rolling window, in microseconds.
    pub max_mtp_us: u64,
    /// Whether `sample_count > 0 && p99_mtp_us <= TARGET_120HZ_MTP_US`.
    pub mtp_budget_passed: bool,
    /// Total congestion backoff steps executed.
    pub backoffs: u64,
    /// Total conservative bitrate recovery steps executed.
    pub recoveries: u64,
    /// Total ASW reprojection state transitions executed.
    pub asw_transitions: u64,
}

impl AdaptiveStreamState {
    /// Writes a compact JSON representation of this state snapshot into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"bitrate_kbps\":");
        push_u64_dec(out, u64::from(self.bitrate_kbps));
        out.push_str(",\"reprojection\":\"");
        out.push_str(self.reprojection.as_str());
        out.push_str("\",\"sample_count\":");
        push_u64_dec(out, self.sample_count as u64);
        out.push_str(",\"p50_mtp_us\":");
        push_u64_dec(out, self.p50_mtp_us);
        out.push_str(",\"p95_mtp_us\":");
        push_u64_dec(out, self.p95_mtp_us);
        out.push_str(",\"p99_mtp_us\":");
        push_u64_dec(out, self.p99_mtp_us);
        out.push_str(",\"max_mtp_us\":");
        push_u64_dec(out, self.max_mtp_us);
        out.push_str(",\"mtp_budget_passed\":");
        out.push_str(if self.mtp_budget_passed {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"backoffs\":");
        push_u64_dec(out, self.backoffs);
        out.push_str(",\"recoveries\":");
        push_u64_dec(out, self.recoveries);
        out.push_str(",\"asw_transitions\":");
        push_u64_dec(out, self.asw_transitions);
        out.push('}');
    }
}

/// Adaptive 120 Hz bitrate congestion controller, fixed-ring MTP tracker, and ASW scheduler.
#[derive(Clone, Debug)]
pub struct AdaptiveStreamController {
    refresh_hz: u32,
    min_bitrate_kbps: u32,
    max_bitrate_kbps: u32,
    current_bitrate_kbps: u32,
    reprojection: ReprojectionMode,
    mtp_ring: [u64; MTP_WINDOW_FRAMES],
    sorted_mtp: [u64; MTP_WINDOW_FRAMES],
    write_idx: usize,
    count: usize,
    backoff_cooldown: u32,
    healthy_recovery_streak: u32,
    asw_overrun_streak: u32,
    asw_recovery_streak: u32,
    backoffs: u64,
    recoveries: u64,
    asw_transitions: u64,
}

impl AdaptiveStreamController {
    /// Creates a controller targeting `refresh_hz` within `[min_bitrate_kbps, max_bitrate_kbps]`.
    pub fn new(refresh_hz: u32, min_bitrate_kbps: u32, max_bitrate_kbps: u32) -> Self {
        let lo = min_bitrate_kbps.clamp(10_000, 250_000);
        let hi = max_bitrate_kbps.max(lo).min(300_000);
        Self {
            refresh_hz: refresh_hz.max(60),
            min_bitrate_kbps: lo,
            max_bitrate_kbps: hi,
            current_bitrate_kbps: hi,
            reprojection: ReprojectionMode::Off,
            mtp_ring: [0; MTP_WINDOW_FRAMES],
            sorted_mtp: [0; MTP_WINDOW_FRAMES],
            write_idx: 0,
            count: 0,
            backoff_cooldown: 0,
            healthy_recovery_streak: 0,
            asw_overrun_streak: 0,
            asw_recovery_streak: 0,
            backoffs: 0,
            recoveries: 0,
            asw_transitions: 0,
        }
    }

    /// Current adaptive target bitrate in kbps.
    pub const fn current_bitrate_kbps(&self) -> u32 {
        self.current_bitrate_kbps
    }

    /// Active ASW reprojection mode.
    pub const fn reprojection_mode(&self) -> ReprojectionMode {
        self.reprojection
    }

    /// Frame interval budget in microseconds (e.g. `8_333 us` at `120 Hz`).
    pub const fn frame_budget_us(&self) -> u64 {
        1_000_000 / (self.refresh_hz as u64)
    }

    #[inline]
    fn record_mtp_sample(&mut self, mtp: u64) {
        if self.count < MTP_WINDOW_FRAMES {
            let old_count = self.count;
            self.mtp_ring[self.write_idx] = mtp;
            self.write_idx = (self.write_idx + 1) & (MTP_WINDOW_FRAMES - 1);
            self.count = old_count + 1;

            let ins = self.sorted_mtp[..old_count].partition_point(|&v| v < mtp);
            self.sorted_mtp.copy_within(ins..old_count, ins + 1);
            self.sorted_mtp[ins] = mtp;
        } else {
            let evicted = self.mtp_ring[self.write_idx];
            self.mtp_ring[self.write_idx] = mtp;
            self.write_idx = (self.write_idx + 1) & (MTP_WINDOW_FRAMES - 1);
            if evicted == mtp {
                return;
            }
            let rem = self.sorted_mtp.binary_search(&evicted).unwrap_or(0);
            if mtp > evicted {
                let ins = rem + 1 + self.sorted_mtp[rem + 1..].partition_point(|&v| v < mtp);
                let dst = ins - 1;
                self.sorted_mtp.copy_within((rem + 1)..ins, rem);
                self.sorted_mtp[dst] = mtp;
            } else {
                let ins = self.sorted_mtp[..rem].partition_point(|&v| v < mtp);
                self.sorted_mtp.copy_within(ins..rem, ins + 1);
                self.sorted_mtp[ins] = mtp;
            }
        }
    }

    /// Ingests completed frame telemetry, adjusting bitrate and ASW reprojection with hysteresis.
    pub fn observe_frame(&mut self, metrics: StreamFrameMetrics) -> AdaptiveStreamState {
        let mtp = metrics.total_mtp_us();
        self.record_mtp_sample(mtp);

        if self.backoff_cooldown > 0 {
            self.backoff_cooldown -= 1;
        }

        // 1. Fast multiplicative congestion backoff before dropped frames snowball.
        let congested =
            metrics.frame_dropped || metrics.packet_loss_ppm >= 5_000 || metrics.queue_depth >= 3;
        if congested {
            self.healthy_recovery_streak = 0;
            if self.backoff_cooldown == 0 && self.current_bitrate_kbps > self.min_bitrate_kbps {
                let scale_pct = if metrics.packet_loss_ppm >= 25_000 || metrics.frame_dropped {
                    65u64
                } else {
                    78u64
                };
                let next = ((u64::from(self.current_bitrate_kbps) * scale_pct) / 100) as u32;
                let clamped = next.clamp(self.min_bitrate_kbps, self.max_bitrate_kbps);
                if clamped < self.current_bitrate_kbps {
                    self.current_bitrate_kbps = clamped;
                    self.backoffs = self.backoffs.saturating_add(1);
                }
                self.backoff_cooldown = 4;
            }
        } else if metrics.packet_loss_ppm <= 1_000 && metrics.queue_depth <= 1 {
            self.healthy_recovery_streak = self.healthy_recovery_streak.saturating_add(1);
            if self.healthy_recovery_streak >= 24
                && self.current_bitrate_kbps < self.max_bitrate_kbps
            {
                let step = (self.current_bitrate_kbps / 12).max(2_000);
                let next = self
                    .current_bitrate_kbps
                    .saturating_add(step)
                    .min(self.max_bitrate_kbps);
                if next > self.current_bitrate_kbps {
                    self.current_bitrate_kbps = next;
                    self.recoveries = self.recoveries.saturating_add(1);
                }
                self.healthy_recovery_streak = 0;
            }
        } else {
            self.healthy_recovery_streak = 0;
        }

        // 2. Hysteresis-protected HalfRateAsw toggle when host pipeline outruns frame interval.
        let budget_us = self.frame_budget_us();
        let host_us = metrics.host_pipeline_us();
        match self.reprojection {
            ReprojectionMode::Off => {
                if host_us > (budget_us * 105) / 100 {
                    self.asw_overrun_streak = self.asw_overrun_streak.saturating_add(1);
                    if self.asw_overrun_streak >= 4 {
                        self.reprojection = ReprojectionMode::HalfRateAsw;
                        self.asw_overrun_streak = 0;
                        self.asw_recovery_streak = 0;
                        self.asw_transitions = self.asw_transitions.saturating_add(1);
                    }
                } else {
                    self.asw_overrun_streak = 0;
                }
            }
            ReprojectionMode::HalfRateAsw => {
                if host_us <= (budget_us * 80) / 100 && !metrics.frame_dropped {
                    self.asw_recovery_streak = self.asw_recovery_streak.saturating_add(1);
                    if self.asw_recovery_streak >= 16 {
                        self.reprojection = ReprojectionMode::Off;
                        self.asw_recovery_streak = 0;
                        self.asw_overrun_streak = 0;
                        self.asw_transitions = self.asw_transitions.saturating_add(1);
                    }
                } else {
                    self.asw_recovery_streak = 0;
                }
            }
        }

        self.snapshot()
    }

    /// Computes O(1) zero-allocation rolling MTP percentiles and current stream state.
    #[inline]
    pub fn snapshot(&self) -> AdaptiveStreamState {
        if self.count == 0 {
            return AdaptiveStreamState {
                bitrate_kbps: self.current_bitrate_kbps,
                reprojection: self.reprojection,
                sample_count: 0,
                p50_mtp_us: 0,
                p95_mtp_us: 0,
                p99_mtp_us: 0,
                max_mtp_us: 0,
                mtp_budget_passed: false,
                backoffs: self.backoffs,
                recoveries: self.recoveries,
                asw_transitions: self.asw_transitions,
            };
        }
        let window = &self.sorted_mtp[..self.count];
        let pct = |num: usize| -> u64 {
            let idx = (num * self.count).div_ceil(100).saturating_sub(1);
            window[idx.min(self.count - 1)]
        };
        let p50 = pct(50);
        let p95 = pct(95);
        let p99 = pct(99);
        let max_mtp = window[self.count - 1];
        AdaptiveStreamState {
            bitrate_kbps: self.current_bitrate_kbps,
            reprojection: self.reprojection,
            sample_count: self.count,
            p50_mtp_us: p50,
            p95_mtp_us: p95,
            p99_mtp_us: p99,
            max_mtp_us: max_mtp,
            mtp_budget_passed: p99 <= TARGET_120HZ_MTP_US,
            backoffs: self.backoffs,
            recoveries: self.recoveries,
            asw_transitions: self.asw_transitions,
        }
    }

    /// Writes the current adaptive stream state JSON into `out` with zero heap allocations once
    /// `out` has capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        self.snapshot().write_json_into(out);
    }
}
