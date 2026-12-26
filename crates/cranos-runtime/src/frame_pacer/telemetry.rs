use alloc::string::String;

use crate::openai_sse::push_u64_dec;

use super::cadence::{DisplayId, DisplaySpec, FramePacer};
use super::coalescer::{DragMotionCoalescer, PointerSample};
use super::glass_lod::{GlassLodConfig, GlassLodController, GlassLodTier};

/// Number of completed frames retained in the rolling latency ring buffer.
pub const TELEMETRY_WINDOW_FRAMES: usize = 128;
/// Track F input-to-present `p99` responsiveness ceiling (`50 ms` = `50_000 us`).
pub const P99_INPUT_TO_PRESENT_BUDGET_US: u64 = 50_000;

/// Aggregate responsiveness and coalescing summary computed over recent frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentLatencyStats {
    /// Number of samples currently inside the rolling window (`<= 128`).
    pub sample_count: usize,
    /// Median input-to-present latency in microseconds.
    pub p50_us: u64,
    /// 95th-percentile input-to-present latency in microseconds.
    pub p95_us: u64,
    /// 99th-percentile input-to-present latency in microseconds.
    pub p99_us: u64,
    /// Maximum observed input-to-present latency in the window, in microseconds.
    pub max_us: u64,
    /// Arithmetic mean latency in the window, in microseconds.
    pub mean_us: u64,
    /// Cumulative presented frames recorded across all sessions.
    pub total_frames: u64,
    /// Cumulative missed hardware vblank deadlines.
    pub missed_vblanks: u64,
    /// Cumulative raw pointer events ingested.
    pub raw_input_events: u64,
    /// Cumulative coalesced drag frames flushed.
    pub coalesced_frames: u64,
    /// Cumulative glass-LOD downgrade transitions.
    pub lod_downgrades: u64,
    /// Cumulative glass-LOD upgrade transitions.
    pub lod_upgrades: u64,
    /// `true` when at least one sample is recorded and `p99_us < 50_000 us`.
    pub p99_budget_passed: bool,
}

impl PresentLatencyStats {
    /// Writes a compact JSON representation of these frame-pacer stats into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"sample_count\":");
        push_u64_dec(out, self.sample_count as u64);
        out.push_str(",\"p50_us\":");
        push_u64_dec(out, self.p50_us);
        out.push_str(",\"p95_us\":");
        push_u64_dec(out, self.p95_us);
        out.push_str(",\"p99_us\":");
        push_u64_dec(out, self.p99_us);
        out.push_str(",\"max_us\":");
        push_u64_dec(out, self.max_us);
        out.push_str(",\"mean_us\":");
        push_u64_dec(out, self.mean_us);
        out.push_str(",\"total_frames\":");
        push_u64_dec(out, self.total_frames);
        out.push_str(",\"missed_vblanks\":");
        push_u64_dec(out, self.missed_vblanks);
        out.push_str(",\"raw_input_events\":");
        push_u64_dec(out, self.raw_input_events);
        out.push_str(",\"coalesced_frames\":");
        push_u64_dec(out, self.coalesced_frames);
        out.push_str(",\"lod_downgrades\":");
        push_u64_dec(out, self.lod_downgrades);
        out.push_str(",\"lod_upgrades\":");
        push_u64_dec(out, self.lod_upgrades);
        out.push_str(",\"p99_budget_passed\":");
        out.push_str(if self.p99_budget_passed {
            "true"
        } else {
            "false"
        });
        out.push('}');
    }
}

/// Zero-allocation fixed-capacity 128-frame rolling input-to-present latency tracker.
#[derive(Clone, Debug)]
pub struct PresentLatencyRing {
    samples_us: [u64; TELEMETRY_WINDOW_FRAMES],
    sorted_us: [u64; TELEMETRY_WINDOW_FRAMES],
    sum_us: u128,
    write_idx: usize,
    count: usize,
    total_frames: u64,
    missed_vblanks: u64,
}

impl Default for PresentLatencyRing {
    fn default() -> Self {
        Self::new()
    }
}

impl PresentLatencyRing {
    /// Creates an empty 128-frame rolling latency buffer.
    pub const fn new() -> Self {
        Self {
            samples_us: [0; TELEMETRY_WINDOW_FRAMES],
            sorted_us: [0; TELEMETRY_WINDOW_FRAMES],
            sum_us: 0,
            write_idx: 0,
            count: 0,
            total_frames: 0,
            missed_vblanks: 0,
        }
    }

    /// Records one completed frame's input-to-present latency and deadline outcome.
    #[inline]
    pub fn record_present(&mut self, input_to_present_us: u64, missed_vblank: bool) {
        if self.count < TELEMETRY_WINDOW_FRAMES {
            let old_count = self.count;
            self.samples_us[self.write_idx] = input_to_present_us;
            self.write_idx = (self.write_idx + 1) & (TELEMETRY_WINDOW_FRAMES - 1);
            self.count = old_count + 1;
            self.sum_us += u128::from(input_to_present_us);

            let ins = self.sorted_us[..old_count].partition_point(|&v| v < input_to_present_us);
            self.sorted_us.copy_within(ins..old_count, ins + 1);
            self.sorted_us[ins] = input_to_present_us;
        } else {
            let evicted = self.samples_us[self.write_idx];
            self.samples_us[self.write_idx] = input_to_present_us;
            self.write_idx = (self.write_idx + 1) & (TELEMETRY_WINDOW_FRAMES - 1);
            if evicted != input_to_present_us {
                self.sum_us = self.sum_us - u128::from(evicted) + u128::from(input_to_present_us);
                let rem = self.sorted_us.binary_search(&evicted).unwrap_or(0);
                if input_to_present_us > evicted {
                    let ins = rem
                        + 1
                        + self.sorted_us[rem + 1..].partition_point(|&v| v < input_to_present_us);
                    let dst = ins - 1;
                    self.sorted_us.copy_within((rem + 1)..ins, rem);
                    self.sorted_us[dst] = input_to_present_us;
                } else {
                    let ins = self.sorted_us[..rem].partition_point(|&v| v < input_to_present_us);
                    self.sorted_us.copy_within(ins..rem, ins + 1);
                    self.sorted_us[ins] = input_to_present_us;
                }
            }
        }
        self.total_frames = self.total_frames.saturating_add(1);
        if missed_vblank {
            self.missed_vblanks = self.missed_vblanks.saturating_add(1);
        }
    }

    /// Computes O(1) exact nearest-rank percentiles and responsiveness verdict with zero
    /// allocation.
    #[inline]
    pub fn snapshot(
        &self,
        coalescer: &DragMotionCoalescer,
        lod: &GlassLodController,
    ) -> PresentLatencyStats {
        if self.count == 0 {
            return PresentLatencyStats {
                sample_count: 0,
                p50_us: 0,
                p95_us: 0,
                p99_us: 0,
                max_us: 0,
                mean_us: 0,
                total_frames: self.total_frames,
                missed_vblanks: self.missed_vblanks,
                raw_input_events: coalescer.total_raw_samples(),
                coalesced_frames: coalescer.total_coalesced_frames(),
                lod_downgrades: lod.downgrade_count(),
                lod_upgrades: lod.upgrade_count(),
                p99_budget_passed: false,
            };
        }

        let window = &self.sorted_us[..self.count];
        let mean_us = (self.sum_us / (self.count as u128)) as u64;
        let pct = |num: usize| -> u64 {
            let idx = (num * self.count).div_ceil(100).saturating_sub(1);
            window[idx.min(self.count - 1)]
        };
        let p50_us = pct(50);
        let p95_us = pct(95);
        let p99_us = pct(99);
        let max_us = window[self.count - 1];

        PresentLatencyStats {
            sample_count: self.count,
            p50_us,
            p95_us,
            p99_us,
            max_us,
            mean_us,
            total_frames: self.total_frames,
            missed_vblanks: self.missed_vblanks,
            raw_input_events: coalescer.total_raw_samples(),
            coalesced_frames: coalescer.total_coalesced_frames(),
            lod_downgrades: lod.downgrade_count(),
            lod_upgrades: lod.upgrade_count(),
            p99_budget_passed: p99_us < P99_INPUT_TO_PRESENT_BUDGET_US,
        }
    }
}

/// Self-contained verification summary returned by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramePacerSelftestReport {
    /// Overall pass verdict covering mixed-refresh independence, drag coalescing, glass-LOD, and p99.
    pub passed: bool,
    /// Frames emitted on a 144.014 Hz primary display in a 1-second simulation.
    pub edp_frames_in_1s: u64,
    /// Frames emitted concurrently on a 60.000 Hz secondary display in the same 1-second simulation.
    pub hdmi_frames_in_1s: u64,
    /// Raw 1000 Hz drag samples ingested.
    pub raw_drag_samples: u64,
    /// Coalesced drag frames produced over the 1-second 144 Hz drag window.
    pub coalesced_drag_frames: u64,
    /// Whether glass-LOD stepped down under heavy render load.
    pub lod_stepped_down: bool,
    /// Whether glass-LOD returned cleanly to `FullBackdropBlur` once headroom returned.
    pub lod_recovered_to_full: bool,
    /// Computed 99th-percentile input-to-present latency in microseconds.
    pub p99_input_to_present_us: u64,
    /// Whether `p99_input_to_present_us < P99_INPUT_TO_PRESENT_BUDGET_US` passed.
    pub p99_budget_passed: bool,
}

impl FramePacerSelftestReport {
    /// Writes a compact JSON representation of this selftest report into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        let push_bool = |buf: &mut String, v: bool| buf.push_str(if v { "true" } else { "false" });
        out.clear();
        out.push_str("{\"passed\":");
        push_bool(out, self.passed);
        out.push_str(",\"edp_frames_in_1s\":");
        push_u64_dec(out, self.edp_frames_in_1s);
        out.push_str(",\"hdmi_frames_in_1s\":");
        push_u64_dec(out, self.hdmi_frames_in_1s);
        out.push_str(",\"raw_drag_samples\":");
        push_u64_dec(out, self.raw_drag_samples);
        out.push_str(",\"coalesced_drag_frames\":");
        push_u64_dec(out, self.coalesced_drag_frames);
        out.push_str(",\"lod_stepped_down\":");
        push_bool(out, self.lod_stepped_down);
        out.push_str(",\"lod_recovered_to_full\":");
        push_bool(out, self.lod_recovered_to_full);
        out.push_str(",\"p99_input_to_present_us\":");
        push_u64_dec(out, self.p99_input_to_present_us);
        out.push_str(",\"p99_budget_passed\":");
        push_bool(out, self.p99_budget_passed);
        out.push('}');
    }
}

/// Executes a deterministic self-test of mixed-refresh cadence, 1000 Hz drag coalescing,
/// adaptive glass-LOD hysteresis, and the `< 50 ms` `p99` input-to-present gate.
pub fn run_selftest() -> FramePacerSelftestReport {
    let mut pacer = FramePacer::default();
    let edp = DisplayId(1);
    let hdmi = DisplayId(2);
    let _ = pacer.add_or_update_display(DisplaySpec {
        id: edp,
        connector: String::from("eDP-1"),
        refresh_mhz: 144_014,
        vrr_range_mhz: None,
        vblank_phase_us: 0,
    });
    let _ = pacer.add_or_update_display(DisplaySpec {
        id: hdmi,
        connector: String::from("HDMI-A-1"),
        refresh_mhz: 60_000,
        vrr_range_mhz: None,
        vblank_phase_us: 1_500,
    });

    let mut coalescer = DragMotionCoalescer::default();
    let mut lod = GlassLodController::new(GlassLodConfig::default());
    let mut ring = PresentLatencyRing::new();
    let mut stepped_down = false;

    for ms in 1..=1000u64 {
        let now_us = ms * 1_000;
        let _ = coalescer.push_sample(PointerSample {
            x: 100.0 + (ms as f32) * 0.8,
            y: 120.0 + (ms as f32) * 0.2,
            timestamp_us: now_us - 400,
        });
        let _ = pacer.mark_display_dirty(edp, Some(now_us - 400));
        let _ = pacer.mark_display_dirty(hdmi, Some(now_us - 400));

        for grant in pacer.poll_due_presents(now_us, true) {
            if grant.display_id == edp
                && let Some(drag) =
                    coalescer.flush_for_vblank(grant.target_vblank_us, grant.frame_budget_us)
            {
                let simulated_render_us = if (200..=380).contains(&ms) {
                    7_200
                } else {
                    2_500
                };
                let tier = lod.observe_frame(
                    simulated_render_us,
                    grant.frame_budget_us,
                    true,
                    simulated_render_us > grant.frame_budget_us,
                );
                if tier != GlassLodTier::FullBackdropBlur {
                    stepped_down = true;
                }
                let present_us = now_us.saturating_add(simulated_render_us);
                let latency_us = present_us.saturating_sub(drag.latest_input_ts_us);
                ring.record_present(latency_us, grant.missed_deadline);
            }
        }
    }

    // Exercise recovery period once heavy GPU/render spike clears.
    for _ in 0..60 {
        lod.observe_frame(2_200, 6_943, false, false);
    }
    let recovered = lod.current_tier() == GlassLodTier::FullBackdropBlur;

    let edp_frames = pacer.display(edp).map_or(0, |d| d.presented_frames());
    let hdmi_frames = pacer.display(hdmi).map_or(0, |d| d.presented_frames());
    let stats = ring.snapshot(&coalescer, &lod);

    let passed = (143..=145).contains(&edp_frames)
        && (59..=61).contains(&hdmi_frames)
        && stats.raw_input_events == 1000
        && (143..=145).contains(&stats.coalesced_frames)
        && stepped_down
        && recovered
        && stats.p99_budget_passed;

    FramePacerSelftestReport {
        passed,
        edp_frames_in_1s: edp_frames,
        hdmi_frames_in_1s: hdmi_frames,
        raw_drag_samples: stats.raw_input_events,
        coalesced_drag_frames: stats.coalesced_frames,
        lod_stepped_down: stepped_down,
        lod_recovered_to_full: recovered,
        p99_input_to_present_us: stats.p99_us,
        p99_budget_passed: stats.p99_budget_passed,
    }
}
