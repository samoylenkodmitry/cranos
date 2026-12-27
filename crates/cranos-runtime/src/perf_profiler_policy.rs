#![forbid(unsafe_code)]

//! Bare-metal self-profiling span ring, automatic frame-jank overlap attribution,
//! steady-frame regression ledger gate, and paired ABAB verdict engine (`#274`, `#173`, `#1`).
//!
//! Designed for bare-metal CranOS without Linux `perf`:
//! - **Zero-allocation hot path**: [`PerfProfilerRing::record_span`], [`PerfProfilerRing::subsystem_stats`],
//!   and [`PerfProfilerRing::attribute_jank_into`] perform zero heap allocations.
//! - **Exact overlap attribution**: intersects spans overlapping a slow frame window
//!   `[start_us, end_us]`, clamps partial overlaps, merges concurrent intervals to compute
//!   true covered time and unexplained residual microseconds, and identifies both the dominant
//!   blocking subsystem and dominant call-site hash.
//! - **Fail-closed regression gating**: evaluates candidate steady-frame metrics against pinned
//!   ledger budgets and computes deterministic integer-only paired ABAB early-stop verdicts.
//! - **CRC32-authenticated persistence (`CRNPRF01`)**: encodes/decodes steady-frame ledger rows
//!   and frame-budget thresholds with IEEE CRC32 integrity verification.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::{crc32_ieee, crc32_ieee_update};

/// Fixed number of span samples retained in [`PerfProfilerRing`].
pub const SPAN_RING_CAPACITY: usize = 512;
const SPAN_RING_MASK: usize = SPAN_RING_CAPACITY - 1;
/// Number of distinct tracked CranOS runtime/kernel subsystems.
pub const SUBSYSTEM_COUNT: usize = 10;
/// Default 60 Hz frame budget in microseconds (`16.667 ms`).
pub const DEFAULT_FRAME_BUDGET_60HZ_US: u64 = 16_667;
/// Default 144 Hz frame budget in microseconds (`6.944 ms`).
pub const DEFAULT_FRAME_BUDGET_144HZ_US: u64 = 6_944;
/// Default severe pause / jank threshold in microseconds (`50 ms`).
pub const DEFAULT_JANK_SEVERE_US: u64 = 50_000;
/// Default minimum effect size for paired ABAB confirmation (`30_000 ppm` = `3.0%`).
pub const DEFAULT_ABAB_MIN_EFFECT_PPM: u64 = 30_000;
/// Default noise floor for paired ABAB equivalence confirmation (`10_000 ppm` = `1.0%`).
pub const DEFAULT_ABAB_NOISE_FLOOR_PPM: u64 = 10_000;
/// Magic header for CRC32-authenticated profiler policy & ledger blobs.
pub const PERF_POLICY_MAGIC: [u8; 8] = *b"CRNPRF01";
/// Binary schema version for `CRNPRF01` payloads.
pub const PERF_POLICY_VERSION: u16 = 1;
/// Maximum number of steady-frame ledger rows permitted in one policy blob.
pub const MAX_LEDGER_ROWS: usize = 64;
/// Maximum ASCII byte length of one ledger `row_id`.
pub const MAX_ROW_ID_LEN: usize = 48;

/// Kernel or runtime subsystem tagged on each [`SpanSample`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PerfSubsystem {
    /// Core 0 Cranpose/framebuffer compositor and presentation pass.
    #[default]
    DesktopCompositor = 0,
    /// Keyboard, mouse, touch, and HID input polling/dispatch.
    InputDispatch = 1,
    /// Shared SVM/VT-x AP vCPU pool guest execution slices.
    VcpuPoolRun = 2,
    /// Storage service VM RPC and VirtIO block servicing.
    StorageServiceRpc = 3,
    /// Venus / GPU bridge command submission and present synchronization.
    GpuBridgeVenus = 4,
    /// Local LLM hybrid/CPU prefill and speculative decode steps.
    LlmPrefillDecode = 5,
    /// CranVR frame capture, NVENC encode, and transport streaming.
    VrEncodeStream = 6,
    /// Real-time HDA/USB audio mixing and ring delivery.
    AudioMix = 7,
    /// NIC/Wi-Fi packet RX/TX and HTTP/TCP stack processing.
    NetworkRxTx = 8,
    /// Native in-OS compiler / package builder worker slices.
    NativeBuildWorker = 9,
}

impl PerfSubsystem {
    /// All tracked subsystems in discriminant order.
    pub const ALL: [Self; SUBSYSTEM_COUNT] = [
        Self::DesktopCompositor,
        Self::InputDispatch,
        Self::VcpuPoolRun,
        Self::StorageServiceRpc,
        Self::GpuBridgeVenus,
        Self::LlmPrefillDecode,
        Self::VrEncodeStream,
        Self::AudioMix,
        Self::NetworkRxTx,
        Self::NativeBuildWorker,
    ];

    /// Zero-based dense array index (`0..SUBSYSTEM_COUNT`).
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Converts a raw wire byte into [`PerfSubsystem`].
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::DesktopCompositor),
            1 => Some(Self::InputDispatch),
            2 => Some(Self::VcpuPoolRun),
            3 => Some(Self::StorageServiceRpc),
            4 => Some(Self::GpuBridgeVenus),
            5 => Some(Self::LlmPrefillDecode),
            6 => Some(Self::VrEncodeStream),
            7 => Some(Self::AudioMix),
            8 => Some(Self::NetworkRxTx),
            9 => Some(Self::NativeBuildWorker),
            _ => None,
        }
    }

    /// Stable machine-readable snake_case identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DesktopCompositor => "desktop_compositor",
            Self::InputDispatch => "input_dispatch",
            Self::VcpuPoolRun => "vcpu_pool_run",
            Self::StorageServiceRpc => "storage_service_rpc",
            Self::GpuBridgeVenus => "gpu_bridge_venus",
            Self::LlmPrefillDecode => "llm_prefill_decode",
            Self::VrEncodeStream => "vr_encode_stream",
            Self::AudioMix => "audio_mix",
            Self::NetworkRxTx => "network_rx_tx",
            Self::NativeBuildWorker => "native_build_worker",
        }
    }
}

/// Compact fixed-size span sample stored in [`PerfProfilerRing`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpanSample {
    /// Strictly monotonic 1-based sequence number.
    pub seq: u64,
    /// Physical CPU core index that recorded the span.
    pub cpu_id: u16,
    /// Subsystem tag.
    pub subsystem: PerfSubsystem,
    /// Non-reversible 64-bit hash identifying the instrumented call site.
    pub site_hash: u64,
    /// Span start timestamp in microseconds.
    pub start_us: u64,
    /// Span elapsed duration in microseconds.
    pub duration_us: u64,
}

impl SpanSample {
    /// Span end timestamp (`start_us + duration_us`, saturating).
    #[inline]
    pub const fn end_us(&self) -> u64 {
        self.start_us.saturating_add(self.duration_us)
    }
}

/// Exact per-subsystem latency summary computed over retained ring spans without heap allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubsystemStats {
    /// Subsystem represented by this summary.
    pub subsystem: PerfSubsystem,
    /// Number of retained spans belonging to this subsystem.
    pub count: usize,
    /// Sum of durations across all retained spans for this subsystem in microseconds.
    pub total_us: u64,
    /// Nearest-rank 50th percentile duration in microseconds.
    pub p50_us: u64,
    /// Nearest-rank 95th percentile duration in microseconds.
    pub p95_us: u64,
    /// Nearest-rank 99th percentile duration in microseconds.
    pub p99_us: u64,
    /// Maximum single span duration in microseconds.
    pub max_us: u64,
}

/// Desktop or VR frame time window evaluated for frame-jank blame attribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameWindow {
    /// Monotonic frame sequence identifier.
    pub frame_id: u64,
    /// Frame start timestamp in microseconds.
    pub start_us: u64,
    /// Frame completion timestamp in microseconds.
    pub end_us: u64,
    /// Target frame budget in microseconds (e.g. `16_667` at 60 Hz or `6_944` at 144 Hz).
    pub budget_us: u64,
}

impl FrameWindow {
    /// Elapsed frame duration (`end_us - start_us`, saturating at `0`).
    #[inline]
    pub const fn duration_us(&self) -> u64 {
        self.end_us.saturating_sub(self.start_us)
    }

    /// Returns `true` when the frame exceeded `budget_us`.
    #[inline]
    pub const fn is_jank(&self) -> bool {
        self.duration_us() > self.budget_us
    }
}

/// Blame attribution output for one [`FrameWindow`], computed with zero heap allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JankAttribution {
    /// Frame identifier from [`FrameWindow::frame_id`].
    pub frame_id: u64,
    /// Total elapsed duration of the frame window in microseconds.
    pub frame_duration_us: u64,
    /// Target budget of the frame window in microseconds.
    pub budget_us: u64,
    /// Whether `frame_duration_us > budget_us`.
    pub is_jank: bool,
    /// Count of retained spans with non-empty overlap against `[start_us, end_us]`.
    pub overlapping_spans: u32,
    /// Aggregated clamped overlap microseconds indexed by [`PerfSubsystem::index`].
    pub subsystem_overlap_us: [u64; SUBSYSTEM_COUNT],
    /// Dominant blocking subsystem (highest aggregated overlap), or `None` if zero spans overlapped.
    pub dominant_subsystem: Option<PerfSubsystem>,
    /// Aggregated overlap microseconds of `dominant_subsystem`.
    pub dominant_overlap_us: u64,
    /// Call-site hash with the highest aggregated overlap inside this frame window (`0` if none).
    pub dominant_site_hash: u64,
    /// Aggregated overlap microseconds of `dominant_site_hash`.
    pub dominant_site_overlap_us: u64,
    /// Merged time-interval union covered by overlapping spans inside the frame window.
    pub union_attributed_us: u64,
    /// Unexplained residual frame time (`frame_duration_us - union_attributed_us`).
    pub unexplained_residual_us: u64,
}

/// Fixed 512-slot zero-allocation overwrite ring buffer of profiling spans.
#[derive(Clone, Debug)]
pub struct PerfProfilerRing {
    slots: [SpanSample; SPAN_RING_CAPACITY],
    head: usize,
    len: usize,
    next_seq: u64,
    dropped_before_wrap: u64,
}

impl Default for PerfProfilerRing {
    fn default() -> Self {
        Self::new()
    }
}

impl PerfProfilerRing {
    /// Creates an empty 512-slot span ring.
    pub const fn new() -> Self {
        Self {
            slots: [SpanSample {
                seq: 0,
                cpu_id: 0,
                subsystem: PerfSubsystem::DesktopCompositor,
                site_hash: 0,
                start_us: 0,
                duration_us: 0,
            }; SPAN_RING_CAPACITY],
            head: 0,
            len: 0,
            next_seq: 1,
            dropped_before_wrap: 0,
        }
    }

    /// Number of retained spans currently stored (`0..=SPAN_RING_CAPACITY`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero spans are retained.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total spans ever recorded since creation or [`Self::clear`].
    #[inline]
    pub const fn total_recorded(&self) -> u64 {
        self.next_seq.saturating_sub(1)
    }

    /// Number of older spans overwritten after ring saturation.
    #[inline]
    pub const fn dropped_before_wrap(&self) -> u64 {
        self.dropped_before_wrap
    }

    /// Clears retained spans while keeping monotonic sequence numbering.
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Records one profiling span in `O(1)` time with zero heap allocations and returns its
    /// monotonic 1-based sequence number.
    pub fn record_span(
        &mut self,
        cpu_id: u16,
        subsystem: PerfSubsystem,
        site_hash: u64,
        start_us: u64,
        duration_us: u64,
    ) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        if self.len == SPAN_RING_CAPACITY {
            self.dropped_before_wrap = self.dropped_before_wrap.saturating_add(1);
        } else {
            self.len += 1;
        }
        self.slots[self.head] = SpanSample {
            seq,
            cpu_id,
            subsystem,
            site_hash,
            start_us,
            duration_us,
        };
        self.head = (self.head + 1) & SPAN_RING_MASK;
        seq
    }

    #[inline]
    fn ordered_slice_pair(&self) -> (&[SpanSample], &[SpanSample]) {
        if self.len < SPAN_RING_CAPACITY {
            (&self.slots[..self.len], &[])
        } else {
            (&self.slots[self.head..], &self.slots[..self.head])
        }
    }

    /// Computes exact per-subsystem `count`, `total_us`, `p50_us`, `p95_us`, `p99_us`, and
    /// `max_us` over retained spans without allocating on the heap.
    pub fn subsystem_stats(&self, subsystem: PerfSubsystem) -> SubsystemStats {
        let mut scratch = [0u64; SPAN_RING_CAPACITY];
        let mut count = 0usize;
        let mut total_us = 0u64;
        let (s1, s2) = self.ordered_slice_pair();
        for sample in s1.iter().chain(s2.iter()) {
            if sample.subsystem == subsystem {
                scratch[count] = sample.duration_us;
                total_us = total_us.saturating_add(sample.duration_us);
                count += 1;
            }
        }
        if count == 0 {
            return SubsystemStats {
                subsystem,
                ..SubsystemStats::default()
            };
        }
        let values = &mut scratch[..count];
        values.sort_unstable();
        SubsystemStats {
            subsystem,
            count,
            total_us,
            p50_us: nearest_rank(values, 50),
            p95_us: nearest_rank(values, 95),
            p99_us: nearest_rank(values, 99),
            max_us: values[count - 1],
        }
    }

    /// Computes exact per-subsystem statistics for every tracked subsystem in a single partition
    /// pass using one stack scratch buffer and zero heap allocations.
    pub fn all_subsystem_stats(&self) -> [SubsystemStats; SUBSYSTEM_COUNT] {
        let mut out = [SubsystemStats::default(); SUBSYSTEM_COUNT];
        for (idx, sub) in PerfSubsystem::ALL.iter().enumerate() {
            out[idx].subsystem = *sub;
        }
        if self.len == 0 {
            return out;
        }

        let (s1, s2) = self.ordered_slice_pair();
        let mut counts = [0usize; SUBSYSTEM_COUNT];
        let mut totals = [0u64; SUBSYSTEM_COUNT];
        for sample in s1.iter().chain(s2.iter()) {
            let sub_idx = sample.subsystem.index();
            counts[sub_idx] += 1;
            totals[sub_idx] = totals[sub_idx].saturating_add(sample.duration_us);
        }

        let mut offsets = [0usize; SUBSYSTEM_COUNT];
        let mut acc = 0usize;
        for i in 0..SUBSYSTEM_COUNT {
            offsets[i] = acc;
            acc += counts[i];
        }
        let mut cursors = offsets;
        let mut scratch = [0u64; SPAN_RING_CAPACITY];
        for sample in s1.iter().chain(s2.iter()) {
            let sub_idx = sample.subsystem.index();
            let pos = cursors[sub_idx];
            scratch[pos] = sample.duration_us;
            cursors[sub_idx] = pos + 1;
        }

        for sub_idx in 0..SUBSYSTEM_COUNT {
            let count = counts[sub_idx];
            if count == 0 {
                continue;
            }
            let values = &mut scratch[offsets[sub_idx]..cursors[sub_idx]];
            values.sort_unstable();
            out[sub_idx] = SubsystemStats {
                subsystem: PerfSubsystem::ALL[sub_idx],
                count,
                total_us: totals[sub_idx],
                p50_us: nearest_rank(values, 50),
                p95_us: nearest_rank(values, 95),
                p99_us: nearest_rank(values, 99),
                max_us: values[count - 1],
            };
        }
        out
    }

    /// Attributes overlap blame for `window` into `out` with zero heap allocations.
    ///
    /// Every retained span overlapping `[window.start_us, window.end_us]` is clamped to the frame
    /// boundaries, aggregated by subsystem and call-site hash, and interval-merged to compute
    /// exact covered duration and unexplained residual microseconds.
    pub fn attribute_jank_into(&self, window: FrameWindow, out: &mut JankAttribution) {
        let frame_duration_us = window.duration_us();
        *out = JankAttribution {
            frame_id: window.frame_id,
            frame_duration_us,
            budget_us: window.budget_us,
            is_jank: window.is_jank(),
            ..JankAttribution::default()
        };
        if frame_duration_us == 0 || self.len == 0 {
            return;
        }
        if self.len <= 32 {
            self.attribute_jank_with_cap::<32>(window, frame_duration_us, out);
        } else if self.len <= 128 {
            self.attribute_jank_with_cap::<128>(window, frame_duration_us, out);
        } else {
            self.attribute_jank_with_cap::<SPAN_RING_CAPACITY>(window, frame_duration_us, out);
        }
    }

    fn attribute_jank_with_cap<const CAP: usize>(
        &self,
        window: FrameWindow,
        frame_duration_us: u64,
        out: &mut JankAttribution,
    ) {
        let mut intervals = [(0u64, 0u64); CAP];
        let mut sites = [(0u64, 0u64); CAP];
        let mut iv_count = 0usize;

        let (s1, s2) = self.ordered_slice_pair();
        for sample in s1.iter().chain(s2.iter()) {
            let lo = sample.start_us.max(window.start_us);
            let hi = sample.end_us().min(window.end_us);
            if hi <= lo {
                continue;
            }
            let overlap = hi - lo;
            out.overlapping_spans = out.overlapping_spans.saturating_add(1);
            let sub_idx = sample.subsystem.index();
            out.subsystem_overlap_us[sub_idx] =
                out.subsystem_overlap_us[sub_idx].saturating_add(overlap);

            intervals[iv_count] = (lo, hi);
            sites[iv_count] = (sample.site_hash, overlap);
            iv_count += 1;
        }

        if iv_count == 0 {
            out.unexplained_residual_us = frame_duration_us;
            return;
        }

        // Fast path for single overlapping span: skip both sorts and interval merge loop.
        if iv_count == 1 {
            let union_us = intervals[0].1 - intervals[0].0;
            out.union_attributed_us = union_us.min(frame_duration_us);
            out.unexplained_residual_us = frame_duration_us.saturating_sub(out.union_attributed_us);
            for sub in PerfSubsystem::ALL {
                let ov = out.subsystem_overlap_us[sub.index()];
                if ov > 0 {
                    out.dominant_subsystem = Some(sub);
                    out.dominant_overlap_us = ov;
                    break;
                }
            }
            out.dominant_site_hash = sites[0].0;
            out.dominant_site_overlap_us = sites[0].1;
            return;
        }

        // Merge overlapping intervals to compute exact covered wall-time union inside the window.
        let ivs = &mut intervals[..iv_count];
        ivs.sort_unstable_by_key(|&(s, e)| (s, e));
        let mut cur_s = ivs[0].0;
        let mut cur_e = ivs[0].1;
        let mut union_us = 0u64;
        for &(s, e) in &ivs[1..] {
            if s <= cur_e {
                if e > cur_e {
                    cur_e = e;
                }
            } else {
                union_us = union_us.saturating_add(cur_e - cur_s);
                cur_s = s;
                cur_e = e;
            }
        }
        union_us = union_us.saturating_add(cur_e - cur_s);
        out.union_attributed_us = union_us.min(frame_duration_us);
        out.unexplained_residual_us = frame_duration_us.saturating_sub(out.union_attributed_us);

        // Dominant blocking subsystem (deterministic tie-break by earliest discriminant).
        let mut best_sub: Option<PerfSubsystem> = None;
        let mut best_sub_us = 0u64;
        for sub in PerfSubsystem::ALL {
            let ov = out.subsystem_overlap_us[sub.index()];
            if ov > best_sub_us {
                best_sub_us = ov;
                best_sub = Some(sub);
            }
        }
        out.dominant_subsystem = best_sub;
        out.dominant_overlap_us = best_sub_us;

        // Sort site overlaps in O(K log K) and accumulate consecutive matching site hashes.
        // Ascending `site_hash` order preserves smallest-hash tie-break automatically on strict `>`.
        let site_slice = &mut sites[..iv_count];
        site_slice.sort_unstable_by_key(|&(h, _)| h);
        let mut best_site = 0u64;
        let mut best_site_us = 0u64;
        let mut run_hash = site_slice[0].0;
        let mut run_ov = site_slice[0].1;
        for &(hash, ov) in &site_slice[1..] {
            if hash == run_hash {
                run_ov = run_ov.saturating_add(ov);
            } else {
                if run_ov > best_site_us {
                    best_site_us = run_ov;
                    best_site = run_hash;
                }
                run_hash = hash;
                run_ov = ov;
            }
        }
        if run_ov > best_site_us {
            best_site_us = run_ov;
            best_site = run_hash;
        }
        out.dominant_site_hash = best_site;
        out.dominant_site_overlap_us = best_site_us;
    }

    /// Convenience wrapper returning a freshly computed [`JankAttribution`] without heap allocation.
    pub fn attribute_jank(&self, window: FrameWindow) -> JankAttribution {
        let mut out = JankAttribution::default();
        self.attribute_jank_into(window, &mut out);
        out
    }

    /// Appends all retained spans in chronological order into caller-owned `out` (`out.clear()` first),
    /// allocating zero times when `out` has capacity.
    pub fn ordered_spans_into(&self, out: &mut Vec<SpanSample>) {
        out.clear();
        out.reserve(self.len);
        let (s1, s2) = self.ordered_slice_pair();
        out.extend_from_slice(s1);
        out.extend_from_slice(s2);
    }

    /// Returns all retained spans in chronological order (oldest to newest).
    pub fn ordered_spans(&self) -> Vec<SpanSample> {
        let mut out = Vec::with_capacity(self.len);
        self.ordered_spans_into(&mut out);
        out
    }

    /// Copies up to `limit` most recent spans in chronological order into caller-owned `out`
    /// (`out.clear()` first), performing zero allocations when `out` has capacity.
    pub fn latest_spans_into(&self, limit: usize, out: &mut Vec<SpanSample>) {
        out.clear();
        let take = self.len.min(limit);
        if take == 0 {
            return;
        }
        out.reserve(take);
        let skip = self.len - take;
        let (s1, s2) = self.ordered_slice_pair();
        if skip < s1.len() {
            out.extend_from_slice(&s1[skip..]);
            out.extend_from_slice(s2);
        } else {
            out.extend_from_slice(&s2[skip - s1.len()..]);
        }
    }

    /// Returns up to `limit` most recent spans in chronological order.
    pub fn latest_spans(&self, limit: usize) -> Vec<SpanSample> {
        let mut out = Vec::with_capacity(self.len.min(limit));
        self.latest_spans_into(limit, &mut out);
        out
    }
}

/// Pinned steady-frame baseline and fail-closed budget ceiling for one benchmark/layout row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerfLedgerRow {
    /// Stable bounded ASCII identifier for this workload/layout row (max 48 bytes).
    pub row_id: String,
    /// Baseline steady-state p99 latency in microseconds.
    pub baseline_p99_us: u64,
    /// Maximum allowed p99 latency in microseconds before failing the gate.
    pub max_p99_budget_us: u64,
    /// Baseline maximum single-frame pause in microseconds.
    pub baseline_max_us: u64,
    /// Maximum allowed single-frame pause in microseconds before failing the gate.
    pub max_pause_budget_us: u64,
    /// Baseline resident memory usage in KiB.
    pub baseline_rss_kib: u64,
    /// Maximum allowed resident memory usage in KiB before failing the gate.
    pub max_rss_budget_kib: u64,
    /// Baseline minimum steady FPS scaled by `100` (e.g. `5950` = `59.50 fps`).
    pub baseline_min_fps_x100: u32,
    /// Minimum acceptable steady FPS scaled by `100` before failing the gate.
    pub min_fps_budget_x100: u32,
}

impl PerfLedgerRow {
    /// Validates structural invariants of this ledger row.
    pub fn validate(&self) -> Result<(), PerfProfilerError> {
        if self.row_id.is_empty() || self.row_id.len() > MAX_ROW_ID_LEN {
            return Err(PerfProfilerError::InvalidPolicy(
                "row_id must be 1..=48 ASCII bytes",
            ));
        }
        if !self
            .row_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            return Err(PerfProfilerError::InvalidPolicy(
                "row_id contains disallowed characters",
            ));
        }
        if self.max_p99_budget_us == 0
            || self.max_pause_budget_us == 0
            || self.max_rss_budget_kib == 0
        {
            return Err(PerfProfilerError::InvalidPolicy(
                "latency and RSS budgets must be > 0",
            ));
        }
        if self.max_p99_budget_us > self.max_pause_budget_us {
            return Err(PerfProfilerError::InvalidPolicy(
                "max_p99_budget_us cannot exceed max_pause_budget_us",
            ));
        }
        if self.min_fps_budget_x100 > self.baseline_min_fps_x100 && self.baseline_min_fps_x100 > 0 {
            return Err(PerfProfilerError::InvalidPolicy(
                "min_fps_budget_x100 cannot exceed baseline_min_fps_x100",
            ));
        }
        Ok(())
    }
}

/// Measured candidate steady-frame metrics submitted to the ledger regression gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidatePerfSample {
    /// Candidate p99 latency in microseconds.
    pub p99_us: u64,
    /// Candidate maximum single-frame pause in microseconds.
    pub max_us: u64,
    /// Candidate resident memory usage in KiB.
    pub rss_kib: u64,
    /// Candidate minimum steady FPS scaled by `100`.
    pub min_fps_x100: u32,
}

/// Specific metric that breached a steady-frame ledger budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedgerMetric {
    /// `p99_us` exceeded `max_p99_budget_us`.
    P99Us,
    /// `max_us` exceeded `max_pause_budget_us`.
    MaxUs,
    /// `rss_kib` exceeded `max_rss_budget_kib`.
    RssKib,
    /// `min_fps_x100` dropped below `min_fps_budget_x100`.
    MinFpsX100,
}

impl LedgerMetric {
    /// Machine-readable metric name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::P99Us => "p99_us",
            Self::MaxUs => "max_us",
            Self::RssKib => "rss_kib",
            Self::MinFpsX100 => "min_fps_x100",
        }
    }
}

/// Fail-closed verdict returned by steady-frame regression ledger evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LedgerGateVerdict {
    /// Every evaluated metric satisfied its pinned ledger budget.
    Passed,
    /// At least one metric breached its allowed budget ceiling/floor.
    Regressed {
        /// Identifier of the failing row.
        row_id: String,
        /// Metric that breached budget.
        metric: LedgerMetric,
        /// Baseline value recorded in the ledger.
        baseline: u64,
        /// Observed candidate value.
        candidate: u64,
        /// Budget threshold that was violated.
        budget: u64,
    },
    /// Candidate referenced a row missing from the pinned baseline ledger (fail-closed).
    MissingBaseline {
        /// Unknown row identifier.
        row_id: String,
    },
}

/// Zero-allocation borrowed verdict returned by [`evaluate_ledger_row_ref`] and
/// [`evaluate_ledger_ref`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedgerGateVerdictRef<'a> {
    /// Every evaluated metric satisfied its pinned ledger budget.
    Passed,
    /// At least one metric breached its allowed budget ceiling/floor.
    Regressed {
        /// Identifier of the failing row.
        row_id: &'a str,
        /// Metric that breached budget.
        metric: LedgerMetric,
        /// Baseline value recorded in the ledger.
        baseline: u64,
        /// Observed candidate value.
        candidate: u64,
        /// Budget threshold that was violated.
        budget: u64,
    },
    /// Candidate referenced a row missing from the pinned baseline ledger (fail-closed).
    MissingBaseline {
        /// Unknown row identifier.
        row_id: &'a str,
    },
}

impl LedgerGateVerdictRef<'_> {
    /// Converts this borrowed verdict into an owned [`LedgerGateVerdict`].
    pub fn to_owned_verdict(self) -> LedgerGateVerdict {
        match self {
            Self::Passed => LedgerGateVerdict::Passed,
            Self::Regressed {
                row_id,
                metric,
                baseline,
                candidate,
                budget,
            } => LedgerGateVerdict::Regressed {
                row_id: String::from(row_id),
                metric,
                baseline,
                candidate,
                budget,
            },
            Self::MissingBaseline { row_id } => LedgerGateVerdict::MissingBaseline {
                row_id: String::from(row_id),
            },
        }
    }
}

/// Evaluates one candidate sample against its pinned [`PerfLedgerRow`] fail-closed with zero heap
/// allocations even on regression.
pub fn evaluate_ledger_row_ref<'a>(
    row: &'a PerfLedgerRow,
    candidate: CandidatePerfSample,
) -> LedgerGateVerdictRef<'a> {
    if candidate.p99_us > row.max_p99_budget_us {
        return LedgerGateVerdictRef::Regressed {
            row_id: row.row_id.as_str(),
            metric: LedgerMetric::P99Us,
            baseline: row.baseline_p99_us,
            candidate: candidate.p99_us,
            budget: row.max_p99_budget_us,
        };
    }
    if candidate.max_us > row.max_pause_budget_us {
        return LedgerGateVerdictRef::Regressed {
            row_id: row.row_id.as_str(),
            metric: LedgerMetric::MaxUs,
            baseline: row.baseline_max_us,
            candidate: candidate.max_us,
            budget: row.max_pause_budget_us,
        };
    }
    if candidate.rss_kib > row.max_rss_budget_kib {
        return LedgerGateVerdictRef::Regressed {
            row_id: row.row_id.as_str(),
            metric: LedgerMetric::RssKib,
            baseline: row.baseline_rss_kib,
            candidate: candidate.rss_kib,
            budget: row.max_rss_budget_kib,
        };
    }
    if candidate.min_fps_x100 < row.min_fps_budget_x100 {
        return LedgerGateVerdictRef::Regressed {
            row_id: row.row_id.as_str(),
            metric: LedgerMetric::MinFpsX100,
            baseline: u64::from(row.baseline_min_fps_x100),
            candidate: u64::from(candidate.min_fps_x100),
            budget: u64::from(row.min_fps_budget_x100),
        };
    }
    LedgerGateVerdictRef::Passed
}

/// Evaluates a batch of `(row_id, CandidatePerfSample)` pairs against `rows` fail-closed with
/// zero heap allocations even on regression or missing baselines.
pub fn evaluate_ledger_ref<'a>(
    rows: &'a [PerfLedgerRow],
    candidates: &[(&'a str, CandidatePerfSample)],
) -> LedgerGateVerdictRef<'a> {
    for &(row_id, sample) in candidates {
        let Some(row) = rows.iter().find(|r| r.row_id == row_id) else {
            return LedgerGateVerdictRef::MissingBaseline { row_id };
        };
        let verdict = evaluate_ledger_row_ref(row, sample);
        if verdict != LedgerGateVerdictRef::Passed {
            return verdict;
        }
    }
    LedgerGateVerdictRef::Passed
}

/// Evaluates one candidate sample against its pinned [`PerfLedgerRow`] fail-closed.
pub fn evaluate_ledger_row(
    row: &PerfLedgerRow,
    candidate: CandidatePerfSample,
) -> LedgerGateVerdict {
    evaluate_ledger_row_ref(row, candidate).to_owned_verdict()
}

/// Evaluates a batch of `(row_id, CandidatePerfSample)` pairs against `rows` fail-closed.
pub fn evaluate_ledger(
    rows: &[PerfLedgerRow],
    candidates: &[(&str, CandidatePerfSample)],
) -> LedgerGateVerdict {
    evaluate_ledger_ref(rows, candidates).to_owned_verdict()
}

/// One paired `(A, B)` measurement where lower values are better (e.g. latency `us` or RSS `KiB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbabPair {
    /// Baseline measurement `A` (must be `> 0`).
    pub baseline_a: u64,
    /// Candidate measurement `B`.
    pub candidate_b: u64,
}

/// Deterministic early-stop verdict from [`evaluate_abab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbabVerdict {
    /// Every pair agreed on a clear improvement past `min_effect_ppm` and twice the spread.
    ConfirmedImprovement {
        /// Number of AB pairs evaluated.
        pairs_used: usize,
        /// Median relative change in parts-per-million (`< 0` means faster/smaller).
        median_delta_ppm: i64,
        /// Full range (`max - min`) across pair deltas in parts-per-million.
        spread_ppm: u64,
    },
    /// Every pair agreed on a clear regression past `min_effect_ppm` and twice the spread.
    ConfirmedRegression {
        /// Number of AB pairs evaluated.
        pairs_used: usize,
        /// Median relative change in parts-per-million (`> 0` means slower/larger).
        median_delta_ppm: i64,
        /// Full range (`max - min`) across pair deltas in parts-per-million.
        spread_ppm: u64,
    },
    /// At least 3 pairs clustered tightly inside `noise_floor_ppm` with no meaningful effect.
    NoMeaningfulDifference {
        /// Number of AB pairs evaluated.
        pairs_used: usize,
        /// Median relative change in parts-per-million.
        median_delta_ppm: i64,
        /// Full range (`max - min`) across pair deltas in parts-per-million.
        spread_ppm: u64,
    },
    /// Evidence is under-sampled or too noisy/conflicting to stop early.
    NeedMorePairs {
        /// Number of AB pairs evaluated so far.
        pairs_seen: usize,
        /// Current median relative change in parts-per-million.
        median_delta_ppm: i64,
        /// Current full range (`max - min`) across pair deltas in parts-per-million.
        spread_ppm: u64,
    },
    /// Input thresholds or baseline measurements were invalid.
    InvalidInput(&'static str),
}

/// Evaluates paired ABAB runs using deterministic integer arithmetic (`ppm = 10^-6`) for
/// lower-is-better metrics (negative delta = improvement, positive delta = regression).
pub fn evaluate_abab(pairs: &[AbabPair], min_effect_ppm: u64, noise_floor_ppm: u64) -> AbabVerdict {
    if min_effect_ppm == 0 {
        return AbabVerdict::InvalidInput("min_effect_ppm must be > 0");
    }
    if pairs.is_empty() {
        return AbabVerdict::NeedMorePairs {
            pairs_seen: 0,
            median_delta_ppm: 0,
            spread_ppm: 0,
        };
    }

    if pairs.len() <= 32 {
        let mut stack_deltas = [0i64; 32];
        let slice = &mut stack_deltas[..pairs.len()];
        for (dst, p) in slice.iter_mut().zip(pairs.iter()) {
            if p.baseline_a == 0 {
                return AbabVerdict::InvalidInput("baseline_a must be > 0");
            }
            let diff = (p.candidate_b as i128) - (p.baseline_a as i128);
            let ppm = diff.saturating_mul(1_000_000i128) / (p.baseline_a as i128);
            *dst = ppm.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        }
        return evaluate_abab_deltas(slice, min_effect_ppm, noise_floor_ppm);
    }

    let mut deltas = Vec::with_capacity(pairs.len());
    for p in pairs {
        if p.baseline_a == 0 {
            return AbabVerdict::InvalidInput("baseline_a must be > 0");
        }
        let diff = (p.candidate_b as i128) - (p.baseline_a as i128);
        let ppm = diff.saturating_mul(1_000_000i128) / (p.baseline_a as i128);
        deltas.push(ppm.clamp(i64::MIN as i128, i64::MAX as i128) as i64);
    }
    evaluate_abab_deltas(&mut deltas, min_effect_ppm, noise_floor_ppm)
}

fn evaluate_abab_deltas(
    deltas: &mut [i64],
    min_effect_ppm: u64,
    noise_floor_ppm: u64,
) -> AbabVerdict {
    deltas.sort_unstable();
    let n = deltas.len();
    let median_delta_ppm = if n % 2 == 1 {
        deltas[n / 2]
    } else {
        (((deltas[n / 2 - 1] as i128) + (deltas[n / 2] as i128)) / 2) as i64
    };
    let min_d = deltas[0];
    let max_d = deltas[n - 1];
    let spread_ppm = (max_d as i128 - min_d as i128).unsigned_abs() as u64;
    let max_abs_ppm = min_d.unsigned_abs().max(max_d.unsigned_abs());

    if n < 2 {
        return AbabVerdict::NeedMorePairs {
            pairs_seen: n,
            median_delta_ppm,
            spread_ppm,
        };
    }

    let all_negative = max_d < 0;
    let all_positive = min_d > 0;
    let abs_median = median_delta_ppm.unsigned_abs();
    let signal_bar = spread_ppm.saturating_mul(2).max(noise_floor_ppm);

    if all_negative && abs_median >= min_effect_ppm && abs_median >= signal_bar {
        return AbabVerdict::ConfirmedImprovement {
            pairs_used: n,
            median_delta_ppm,
            spread_ppm,
        };
    }
    if all_positive && abs_median >= min_effect_ppm && abs_median >= signal_bar {
        return AbabVerdict::ConfirmedRegression {
            pairs_used: n,
            median_delta_ppm,
            spread_ppm,
        };
    }
    if n >= 3
        && max_abs_ppm <= noise_floor_ppm
        && abs_median < min_effect_ppm
        && spread_ppm <= min_effect_ppm
    {
        return AbabVerdict::NoMeaningfulDifference {
            pairs_used: n,
            median_delta_ppm,
            spread_ppm,
        };
    }

    AbabVerdict::NeedMorePairs {
        pairs_seen: n,
        median_delta_ppm,
        spread_ppm,
    }
}

/// Persisted profiler thresholds and steady-frame regression ledger rows (`CRNPRF01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerfProfilerPolicy {
    /// Monotonic policy generation counter.
    pub generation: u64,
    /// Target steady frame budget in microseconds.
    pub frame_budget_us: u64,
    /// Severe frame pause threshold in microseconds.
    pub severe_jank_us: u64,
    /// Minimum relative effect size (ppm) for paired ABAB confirmation.
    pub abab_min_effect_ppm: u64,
    /// Noise floor (ppm) for paired ABAB flat-equivalence confirmation.
    pub abab_noise_floor_ppm: u64,
    /// Pinned steady-frame baseline and budget rows.
    pub ledger_rows: Vec<PerfLedgerRow>,
}

impl Default for PerfProfilerPolicy {
    fn default() -> Self {
        Self {
            generation: 1,
            frame_budget_us: DEFAULT_FRAME_BUDGET_60HZ_US,
            severe_jank_us: DEFAULT_JANK_SEVERE_US,
            abab_min_effect_ppm: DEFAULT_ABAB_MIN_EFFECT_PPM,
            abab_noise_floor_ppm: DEFAULT_ABAB_NOISE_FLOOR_PPM,
            ledger_rows: alloc::vec![
                PerfLedgerRow {
                    row_id: String::from("desktop_60hz_steady"),
                    baseline_p99_us: 8_500,
                    max_p99_budget_us: 16_667,
                    baseline_max_us: 14_000,
                    max_pause_budget_us: 30_000,
                    baseline_rss_kib: 131_072,
                    max_rss_budget_kib: 163_840,
                    baseline_min_fps_x100: 5_950,
                    min_fps_budget_x100: 5_500,
                },
                PerfLedgerRow {
                    row_id: String::from("two_moving_windows_llm"),
                    baseline_p99_us: 11_000,
                    max_p99_budget_us: 16_667,
                    baseline_max_us: 22_000,
                    max_pause_budget_us: 30_000,
                    baseline_rss_kib: 262_144,
                    max_rss_budget_kib: 327_680,
                    baseline_min_fps_x100: 5_800,
                    min_fps_budget_x100: 5_200,
                },
                PerfLedgerRow {
                    row_id: String::from("vr_144hz_stream"),
                    baseline_p99_us: 5_200,
                    max_p99_budget_us: 6_944,
                    baseline_max_us: 8_000,
                    max_pause_budget_us: 12_000,
                    baseline_rss_kib: 196_608,
                    max_rss_budget_kib: 262_144,
                    baseline_min_fps_x100: 14_000,
                    min_fps_budget_x100: 13_200,
                },
            ],
        }
    }
}

impl PerfProfilerPolicy {
    /// Validates thresholds and every pinned ledger row.
    pub fn validate(&self) -> Result<(), PerfProfilerError> {
        if self.frame_budget_us == 0 || self.severe_jank_us < self.frame_budget_us {
            return Err(PerfProfilerError::InvalidPolicy(
                "frame_budget_us must be > 0 and <= severe_jank_us",
            ));
        }
        if self.abab_min_effect_ppm == 0 {
            return Err(PerfProfilerError::InvalidPolicy(
                "abab_min_effect_ppm must be > 0",
            ));
        }
        if self.ledger_rows.len() > MAX_LEDGER_ROWS {
            return Err(PerfProfilerError::InvalidPolicy(
                "ledger_rows exceeds MAX_LEDGER_ROWS",
            ));
        }
        let mut hashes = [0u64; MAX_LEDGER_ROWS];
        for (i, row) in self.ledger_rows.iter().enumerate() {
            row.validate()?;
            let h = fnv1a_bytes(row.row_id.as_bytes());
            for j in 0..i {
                if hashes[j] == h && self.ledger_rows[j].row_id == row.row_id {
                    return Err(PerfProfilerError::InvalidPolicy("duplicate ledger row_id"));
                }
            }
            hashes[i] = h;
        }
        Ok(())
    }

    /// Returns exact encoded byte length of this policy in `CRNPRF01` wire format.
    pub fn encoded_len(&self) -> usize {
        58 + self
            .ledger_rows
            .iter()
            .map(|r| 57 + r.row_id.len())
            .sum::<usize>()
    }

    fn header_bytes(&self) -> [u8; 54] {
        let mut hdr = [0u8; 54];
        hdr[0..8].copy_from_slice(&PERF_POLICY_MAGIC);
        hdr[8..10].copy_from_slice(&PERF_POLICY_VERSION.to_le_bytes());
        hdr[10..12].copy_from_slice(&0u16.to_le_bytes());
        hdr[12..20].copy_from_slice(&self.generation.to_le_bytes());
        hdr[20..28].copy_from_slice(&self.frame_budget_us.to_le_bytes());
        hdr[28..36].copy_from_slice(&self.severe_jank_us.to_le_bytes());
        hdr[36..44].copy_from_slice(&self.abab_min_effect_ppm.to_le_bytes());
        hdr[44..52].copy_from_slice(&self.abab_noise_floor_ppm.to_le_bytes());
        hdr[52..54].copy_from_slice(&(self.ledger_rows.len() as u16).to_le_bytes());
        hdr
    }

    fn row_metrics_bytes(row: &PerfLedgerRow) -> [u8; 56] {
        let mut buf = [0u8; 56];
        buf[0..8].copy_from_slice(&row.baseline_p99_us.to_le_bytes());
        buf[8..16].copy_from_slice(&row.max_p99_budget_us.to_le_bytes());
        buf[16..24].copy_from_slice(&row.baseline_max_us.to_le_bytes());
        buf[24..32].copy_from_slice(&row.max_pause_budget_us.to_le_bytes());
        buf[32..40].copy_from_slice(&row.baseline_rss_kib.to_le_bytes());
        buf[40..48].copy_from_slice(&row.max_rss_budget_kib.to_le_bytes());
        buf[48..52].copy_from_slice(&row.baseline_min_fps_x100.to_le_bytes());
        buf[52..56].copy_from_slice(&row.min_fps_budget_x100.to_le_bytes());
        buf
    }

    /// Computes the `CRNPRF01` IEEE CRC32 digest on the stack with zero heap allocations.
    pub fn crc32(&self) -> Result<u32, PerfProfilerError> {
        self.validate()?;
        let hdr = self.header_bytes();
        let mut crc = crc32_ieee_update(0, &hdr);
        for row in &self.ledger_rows {
            let id_len = [row.row_id.len() as u8];
            crc = crc32_ieee_update(crc, &id_len);
            crc = crc32_ieee_update(crc, row.row_id.as_bytes());
            let metrics = Self::row_metrics_bytes(row);
            crc = crc32_ieee_update(crc, &metrics);
        }
        Ok(crc)
    }

    /// Encodes this policy directly into caller-owned `out` (`out.clear()` first) with zero heap
    /// allocations when `out` has capacity for [`Self::encoded_len`].
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), PerfProfilerError> {
        self.validate()?;
        let exact = self.encoded_len();
        out.clear();
        out.reserve(exact);
        out.extend_from_slice(&self.header_bytes());
        for row in &self.ledger_rows {
            out.push(row.row_id.len() as u8);
            out.extend_from_slice(row.row_id.as_bytes());
            out.extend_from_slice(&Self::row_metrics_bytes(row));
        }
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(out.len(), exact);
        Ok(())
    }

    /// Encodes this policy and its steady-frame ledger rows into a CRC32-authenticated `CRNPRF01`
    /// binary blob.
    pub fn encode(&self) -> Result<Vec<u8>, PerfProfilerError> {
        let mut out = Vec::with_capacity(self.encoded_len());
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Atomically decodes and verifies a `CRNPRF01` blob directly into `self`, reusing
    /// `self.ledger_rows` and inner `row_id` `String` capacities for zero steady-state heap
    /// allocations. On any error, `self` is left completely unchanged.
    pub fn decode_into(&mut self, bytes: &[u8]) -> Result<(), PerfProfilerError> {
        if bytes.len() < 58 {
            return Err(PerfProfilerError::CorruptPolicy(String::from(
                "truncated CRNPRF01 blob",
            )));
        }
        let body_len = bytes.len() - 4;
        let expected_crc = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
        let actual_crc = crc32_ieee(&bytes[..body_len]);
        if actual_crc != expected_crc {
            return Err(PerfProfilerError::CorruptPolicy(fmt_crc_mismatch(
                expected_crc,
                actual_crc,
            )));
        }

        let mut cur = WireCursor::new(&bytes[..body_len]);
        if cur.take(8)? != PERF_POLICY_MAGIC {
            return Err(PerfProfilerError::CorruptPolicy(String::from(
                "invalid CRNPRF01 magic",
            )));
        }
        let version = cur.u16()?;
        if version != PERF_POLICY_VERSION {
            return Err(PerfProfilerError::CorruptPolicy(fmt_unsupported_version(
                version,
            )));
        }
        if cur.u16()? != 0 {
            return Err(PerfProfilerError::CorruptPolicy(String::from(
                "non-zero reserved header bytes",
            )));
        }
        let generation = cur.u64()?;
        let frame_budget_us = cur.u64()?;
        let severe_jank_us = cur.u64()?;
        let abab_min_effect_ppm = cur.u64()?;
        let abab_noise_floor_ppm = cur.u64()?;
        let row_count = usize::from(cur.u16()?);
        if row_count > MAX_LEDGER_ROWS {
            return Err(PerfProfilerError::CorruptPolicy(String::from(
                "ledger row count exceeds MAX_LEDGER_ROWS",
            )));
        }

        // Pass 1: parse wire bounds, UTF-8, and row slices onto the stack without mutating `self`.
        let mut parsed_rows: [(&str, [u8; 56]); MAX_LEDGER_ROWS] =
            [("", [0u8; 56]); MAX_LEDGER_ROWS];
        for slot in parsed_rows.iter_mut().take(row_count) {
            let id_len = usize::from(cur.u8()?);
            if id_len == 0 || id_len > MAX_ROW_ID_LEN {
                return Err(PerfProfilerError::CorruptPolicy(String::from(
                    "ledger row_id length out of bounds",
                )));
            }
            let id_bytes = cur.take(id_len)?;
            let row_id = core::str::from_utf8(id_bytes).map_err(|_| {
                PerfProfilerError::CorruptPolicy(String::from("non-UTF-8 ledger row_id"))
            })?;
            let metrics: [u8; 56] = cur.take(56)?.try_into().unwrap();
            *slot = (row_id, metrics);
        }
        if cur.remaining() != 0 {
            return Err(PerfProfilerError::CorruptPolicy(String::from(
                "trailing bytes in CRNPRF01 payload",
            )));
        }

        // Pass 1b: validate policy + row invariants before touching `self` (identical order to `validate`).
        if frame_budget_us == 0 || severe_jank_us < frame_budget_us {
            return Err(PerfProfilerError::InvalidPolicy(
                "frame_budget_us must be > 0 and <= severe_jank_us",
            ));
        }
        if abab_min_effect_ppm == 0 {
            return Err(PerfProfilerError::InvalidPolicy(
                "abab_min_effect_ppm must be > 0",
            ));
        }
        let mut hashes = [0u64; MAX_LEDGER_ROWS];
        for i in 0..row_count {
            let (row_id, ref m) = parsed_rows[i];
            validate_ledger_row_parts(
                row_id,
                u64::from_le_bytes(m[8..16].try_into().unwrap()),
                u64::from_le_bytes(m[24..32].try_into().unwrap()),
                u64::from_le_bytes(m[40..48].try_into().unwrap()),
                u32::from_le_bytes(m[48..52].try_into().unwrap()),
                u32::from_le_bytes(m[52..56].try_into().unwrap()),
            )?;
            let h = fnv1a_bytes(row_id.as_bytes());
            for j in 0..i {
                if hashes[j] == h && parsed_rows[j].0 == row_id {
                    return Err(PerfProfilerError::InvalidPolicy("duplicate ledger row_id"));
                }
            }
            hashes[i] = h;
        }

        // Pass 2: commit validated policy into `self`, reusing `ledger_rows` and inner `String`s.
        self.generation = generation;
        self.frame_budget_us = frame_budget_us;
        self.severe_jank_us = severe_jank_us;
        self.abab_min_effect_ppm = abab_min_effect_ppm;
        self.abab_noise_floor_ppm = abab_noise_floor_ppm;
        self.ledger_rows
            .reserve(row_count.saturating_sub(self.ledger_rows.len()));
        for (i, &(row_id, ref m)) in parsed_rows.iter().take(row_count).enumerate() {
            let baseline_p99_us = u64::from_le_bytes(m[0..8].try_into().unwrap());
            let max_p99_budget_us = u64::from_le_bytes(m[8..16].try_into().unwrap());
            let baseline_max_us = u64::from_le_bytes(m[16..24].try_into().unwrap());
            let max_pause_budget_us = u64::from_le_bytes(m[24..32].try_into().unwrap());
            let baseline_rss_kib = u64::from_le_bytes(m[32..40].try_into().unwrap());
            let max_rss_budget_kib = u64::from_le_bytes(m[40..48].try_into().unwrap());
            let baseline_min_fps_x100 = u32::from_le_bytes(m[48..52].try_into().unwrap());
            let min_fps_budget_x100 = u32::from_le_bytes(m[52..56].try_into().unwrap());
            if let Some(existing) = self.ledger_rows.get_mut(i) {
                existing.row_id.clear();
                existing.row_id.push_str(row_id);
                existing.baseline_p99_us = baseline_p99_us;
                existing.max_p99_budget_us = max_p99_budget_us;
                existing.baseline_max_us = baseline_max_us;
                existing.max_pause_budget_us = max_pause_budget_us;
                existing.baseline_rss_kib = baseline_rss_kib;
                existing.max_rss_budget_kib = max_rss_budget_kib;
                existing.baseline_min_fps_x100 = baseline_min_fps_x100;
                existing.min_fps_budget_x100 = min_fps_budget_x100;
            } else {
                self.ledger_rows.push(PerfLedgerRow {
                    row_id: String::from(row_id),
                    baseline_p99_us,
                    max_p99_budget_us,
                    baseline_max_us,
                    max_pause_budget_us,
                    baseline_rss_kib,
                    max_rss_budget_kib,
                    baseline_min_fps_x100,
                    min_fps_budget_x100,
                });
            }
        }
        self.ledger_rows.truncate(row_count);
        Ok(())
    }

    /// Decodes a `CRNPRF01` blob into `self` reusing existing buffer capacities, or resets `self`
    /// in place to [`Self::default`] on corruption. Returns `true` when the default fallback ran.
    pub fn decode_or_default_into(&mut self, bytes: &[u8]) -> bool {
        if self.decode_into(bytes).is_ok() {
            return false;
        }
        self.reset_to_default_in_place();
        true
    }

    fn reset_to_default_in_place(&mut self) {
        struct DefaultRowSpec {
            row_id: &'static str,
            baseline_p99_us: u64,
            max_p99_budget_us: u64,
            baseline_max_us: u64,
            max_pause_budget_us: u64,
            baseline_rss_kib: u64,
            max_rss_budget_kib: u64,
            baseline_min_fps_x100: u32,
            min_fps_budget_x100: u32,
        }
        const DEFAULT_ROWS: [DefaultRowSpec; 3] = [
            DefaultRowSpec {
                row_id: "desktop_60hz_steady",
                baseline_p99_us: 8_500,
                max_p99_budget_us: 16_667,
                baseline_max_us: 14_000,
                max_pause_budget_us: 30_000,
                baseline_rss_kib: 131_072,
                max_rss_budget_kib: 163_840,
                baseline_min_fps_x100: 5_950,
                min_fps_budget_x100: 5_500,
            },
            DefaultRowSpec {
                row_id: "two_moving_windows_llm",
                baseline_p99_us: 11_000,
                max_p99_budget_us: 16_667,
                baseline_max_us: 22_000,
                max_pause_budget_us: 30_000,
                baseline_rss_kib: 262_144,
                max_rss_budget_kib: 327_680,
                baseline_min_fps_x100: 5_800,
                min_fps_budget_x100: 5_200,
            },
            DefaultRowSpec {
                row_id: "vr_144hz_stream",
                baseline_p99_us: 5_200,
                max_p99_budget_us: 6_944,
                baseline_max_us: 8_000,
                max_pause_budget_us: 12_000,
                baseline_rss_kib: 196_608,
                max_rss_budget_kib: 262_144,
                baseline_min_fps_x100: 14_000,
                min_fps_budget_x100: 13_200,
            },
        ];
        self.generation = 1;
        self.frame_budget_us = DEFAULT_FRAME_BUDGET_60HZ_US;
        self.severe_jank_us = DEFAULT_JANK_SEVERE_US;
        self.abab_min_effect_ppm = DEFAULT_ABAB_MIN_EFFECT_PPM;
        self.abab_noise_floor_ppm = DEFAULT_ABAB_NOISE_FLOOR_PPM;
        self.ledger_rows
            .reserve(DEFAULT_ROWS.len().saturating_sub(self.ledger_rows.len()));
        for (i, spec) in DEFAULT_ROWS.iter().enumerate() {
            if let Some(existing) = self.ledger_rows.get_mut(i) {
                existing.row_id.clear();
                existing.row_id.push_str(spec.row_id);
                existing.baseline_p99_us = spec.baseline_p99_us;
                existing.max_p99_budget_us = spec.max_p99_budget_us;
                existing.baseline_max_us = spec.baseline_max_us;
                existing.max_pause_budget_us = spec.max_pause_budget_us;
                existing.baseline_rss_kib = spec.baseline_rss_kib;
                existing.max_rss_budget_kib = spec.max_rss_budget_kib;
                existing.baseline_min_fps_x100 = spec.baseline_min_fps_x100;
                existing.min_fps_budget_x100 = spec.min_fps_budget_x100;
            } else {
                self.ledger_rows.push(PerfLedgerRow {
                    row_id: String::from(spec.row_id),
                    baseline_p99_us: spec.baseline_p99_us,
                    max_p99_budget_us: spec.max_p99_budget_us,
                    baseline_max_us: spec.baseline_max_us,
                    max_pause_budget_us: spec.max_pause_budget_us,
                    baseline_rss_kib: spec.baseline_rss_kib,
                    max_rss_budget_kib: spec.max_rss_budget_kib,
                    baseline_min_fps_x100: spec.baseline_min_fps_x100,
                    min_fps_budget_x100: spec.min_fps_budget_x100,
                });
            }
        }
        self.ledger_rows.truncate(DEFAULT_ROWS.len());
    }

    /// Decodes and verifies a `CRNPRF01` blob fail-closed on any magic, version, CRC32, length,
    /// or structural error.
    pub fn decode(bytes: &[u8]) -> Result<Self, PerfProfilerError> {
        let mut policy = Self {
            generation: 0,
            frame_budget_us: 0,
            severe_jank_us: 0,
            abab_min_effect_ppm: 0,
            abab_noise_floor_ppm: 0,
            ledger_rows: Vec::new(),
        };
        policy.decode_into(bytes)?;
        Ok(policy)
    }

    /// Decodes a `CRNPRF01` blob or falls back cleanly to [`Self::default`] on corruption,
    /// returning `(policy, used_default_fallback)`.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, bool) {
        match Self::decode(bytes) {
            Ok(policy) => (policy, false),
            Err(_) => (Self::default(), true),
        }
    }
}

/// Fail-closed error returned by policy validation, `CRNPRF01` decoding, or selftest verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PerfProfilerError {
    /// Policy threshold or ledger row failed structural validation.
    InvalidPolicy(&'static str),
    /// `CRNPRF01` binary payload failed magic, version, CRC32, or bounds verification.
    CorruptPolicy(String),
    /// Built-in selftest observed an invariant violation.
    SelftestFailed(String),
}

impl PerfProfilerError {
    /// Machine-readable diagnostic error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidPolicy(_) => "invalid_policy",
            Self::CorruptPolicy(_) => "corrupt_policy",
            Self::SelftestFailed(_) => "selftest_failed",
        }
    }
}

impl fmt::Display for PerfProfilerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolicy(msg) => write!(f, "invalid profiler policy: {msg}"),
            Self::CorruptPolicy(msg) => write!(f, "corrupt profiler policy: {msg}"),
            Self::SelftestFailed(msg) => write!(f, "profiler selftest failed: {msg}"),
        }
    }
}

/// Deterministic summary produced by [`run_selftest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PerfProfilerSelftestReport {
    /// Total spans recorded in the ring wrap check (`1000`).
    pub ring_spans_recorded: u64,
    /// Retained spans after ring wrap (`512`).
    pub ring_retained: usize,
    /// Dropped older spans (`488`).
    pub ring_dropped: u64,
    /// Whether per-subsystem `p50`/`p95`/`p99`/`max` percentile computation passed.
    pub percentiles_verified: bool,
    /// Whether frame-jank overlap blame and boundary clamping passed.
    pub jank_attribution_verified: bool,
    /// Whether steady-frame ledger pass/regression detection passed.
    pub ledger_gate_verified: bool,
    /// Whether paired ABAB improvement/regression/flat/noisy verdicts passed.
    pub abab_verdicts_verified: bool,
    /// Whether `CRNPRF01` round-trip and tamper fail-closed fallback passed.
    pub codec_verified: bool,
}

/// Runs a deterministic end-to-end self-verification covering the 512-slot span ring,
/// per-subsystem percentiles, frame-jank overlap attribution, steady-frame ledger gating,
/// paired ABAB verdicts, and `CRNPRF01` CRC32 codec integrity.
pub fn run_selftest() -> Result<PerfProfilerSelftestReport, PerfProfilerError> {
    // 1. 1,000-span wrap-around and exact per-subsystem percentiles.
    let mut ring = PerfProfilerRing::new();
    for i in 0..1_000u64 {
        let sub = if i % 2 == 0 {
            PerfSubsystem::DesktopCompositor
        } else {
            PerfSubsystem::StorageServiceRpc
        };
        let dur = 100 + (i % 100) * 10;
        ring.record_span((i % 4) as u16, sub, 0xA000 + (i % 8), i * 1_000, dur);
    }
    let retained = ring.ordered_spans();
    let comp_stats = ring.subsystem_stats(PerfSubsystem::DesktopCompositor);
    let percentiles_verified = retained.len() == SPAN_RING_CAPACITY
        && ring.dropped_before_wrap() == 488
        && retained[0].seq == 489
        && retained[SPAN_RING_CAPACITY - 1].seq == 1_000
        && comp_stats.count == 256
        && comp_stats.p50_us <= comp_stats.p95_us
        && comp_stats.p95_us <= comp_stats.p99_us
        && comp_stats.p99_us <= comp_stats.max_us
        && comp_stats.max_us == 1_080;
    if !percentiles_verified {
        return Err(PerfProfilerError::SelftestFailed(String::from(
            "ring wrap or percentile check failed",
        )));
    }

    // 2. Frame-jank overlap blame with partial boundary clamping.
    let mut jank_ring = PerfProfilerRing::new();
    jank_ring.record_span(0, PerfSubsystem::DesktopCompositor, 0x1001, 10_000, 3_000);
    // Partially starts before frame window (8_000..26_000 -> clamped to 10_000..26_000 = 16_000 us).
    jank_ring.record_span(0, PerfSubsystem::LlmPrefillDecode, 0xBEEF, 8_000, 18_000);
    // Extends past frame window (28_000..35_000 -> clamped to 28_000..30_000 = 2_000 us).
    jank_ring.record_span(1, PerfSubsystem::StorageServiceRpc, 0x2002, 28_000, 7_000);

    let frame = FrameWindow {
        frame_id: 42,
        start_us: 10_000,
        end_us: 30_000,
        budget_us: DEFAULT_FRAME_BUDGET_60HZ_US,
    };
    let blame = jank_ring.attribute_jank(frame);
    let jank_attribution_verified = blame.is_jank
        && blame.frame_duration_us == 20_000
        && blame.dominant_subsystem == Some(PerfSubsystem::LlmPrefillDecode)
        && blame.dominant_overlap_us == 16_000
        && blame.dominant_site_hash == 0xBEEF
        && blame.subsystem_overlap_us[PerfSubsystem::StorageServiceRpc.index()] == 2_000
        && blame.union_attributed_us == 18_000
        && blame.unexplained_residual_us == 2_000;
    if !jank_attribution_verified {
        return Err(PerfProfilerError::SelftestFailed(String::from(
            "jank overlap attribution check failed",
        )));
    }

    // 3. Steady-frame ledger gate pass + fail-closed regression detection.
    let policy = PerfProfilerPolicy::default();
    let ok_verdict = evaluate_ledger(
        &policy.ledger_rows,
        &[(
            "desktop_60hz_steady",
            CandidatePerfSample {
                p99_us: 9_000,
                max_us: 15_000,
                rss_kib: 135_000,
                min_fps_x100: 5_900,
            },
        )],
    );
    let bad_verdict = evaluate_ledger(
        &policy.ledger_rows,
        &[(
            "desktop_60hz_steady",
            CandidatePerfSample {
                p99_us: 19_500,
                max_us: 25_000,
                rss_kib: 135_000,
                min_fps_x100: 5_900,
            },
        )],
    );
    let ledger_gate_verified = ok_verdict == LedgerGateVerdict::Passed
        && matches!(
            bad_verdict,
            LedgerGateVerdict::Regressed {
                metric: LedgerMetric::P99Us,
                ..
            }
        );
    if !ledger_gate_verified {
        return Err(PerfProfilerError::SelftestFailed(String::from(
            "ledger regression gate check failed",
        )));
    }

    // 4. Paired ABAB early-stop verdicts.
    let imp = evaluate_abab(
        &[
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 8_000,
            },
            AbabPair {
                baseline_a: 10_100,
                candidate_b: 8_050,
            },
        ],
        DEFAULT_ABAB_MIN_EFFECT_PPM,
        DEFAULT_ABAB_NOISE_FLOOR_PPM,
    );
    let reg = evaluate_abab(
        &[
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 11_500,
            },
            AbabPair {
                baseline_a: 10_050,
                candidate_b: 11_600,
            },
        ],
        DEFAULT_ABAB_MIN_EFFECT_PPM,
        DEFAULT_ABAB_NOISE_FLOOR_PPM,
    );
    let flat = evaluate_abab(
        &[
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 10_020,
            },
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 9_980,
            },
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 10_010,
            },
        ],
        DEFAULT_ABAB_MIN_EFFECT_PPM,
        DEFAULT_ABAB_NOISE_FLOOR_PPM,
    );
    let noisy = evaluate_abab(
        &[
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 9_100,
            },
            AbabPair {
                baseline_a: 10_000,
                candidate_b: 10_800,
            },
        ],
        DEFAULT_ABAB_MIN_EFFECT_PPM,
        DEFAULT_ABAB_NOISE_FLOOR_PPM,
    );
    let abab_verdicts_verified = matches!(imp, AbabVerdict::ConfirmedImprovement { .. })
        && matches!(reg, AbabVerdict::ConfirmedRegression { .. })
        && matches!(flat, AbabVerdict::NoMeaningfulDifference { .. })
        && matches!(noisy, AbabVerdict::NeedMorePairs { .. });
    if !abab_verdicts_verified {
        return Err(PerfProfilerError::SelftestFailed(String::from(
            "paired ABAB verdict check failed",
        )));
    }

    // 5. CRNPRF01 round-trip + tamper fallback check.
    let encoded = policy.encode()?;
    let decoded = PerfProfilerPolicy::decode(&encoded)?;
    let mut tampered = encoded;
    tampered[12] ^= 0xFF;
    let (_, fell_back) = PerfProfilerPolicy::decode_or_default(&tampered);
    let codec_verified = decoded == policy && fell_back;
    if !codec_verified {
        return Err(PerfProfilerError::SelftestFailed(String::from(
            "CRNPRF01 codec round-trip or tamper check failed",
        )));
    }

    Ok(PerfProfilerSelftestReport {
        ring_spans_recorded: ring.total_recorded(),
        ring_retained: ring.len(),
        ring_dropped: ring.dropped_before_wrap(),
        percentiles_verified,
        jank_attribution_verified,
        ledger_gate_verified,
        abab_verdicts_verified,
        codec_verified,
    })
}

#[inline]
fn nearest_rank(sorted: &[u64], pct: usize) -> u64 {
    let n = sorted.len();
    let rank = (n.saturating_mul(pct)).div_ceil(100);
    sorted[rank.saturating_sub(1).min(n - 1)]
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

    fn take(&mut self, n: usize) -> Result<&'a [u8], PerfProfilerError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| {
                PerfProfilerError::CorruptPolicy(String::from("truncated CRNPRF01 field"))
            })?;
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, PerfProfilerError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, PerfProfilerError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, PerfProfilerError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn validate_ledger_row_parts(
    row_id: &str,
    max_p99_budget_us: u64,
    max_pause_budget_us: u64,
    max_rss_budget_kib: u64,
    baseline_min_fps_x100: u32,
    min_fps_budget_x100: u32,
) -> Result<(), PerfProfilerError> {
    if row_id.is_empty() || row_id.len() > MAX_ROW_ID_LEN {
        return Err(PerfProfilerError::InvalidPolicy(
            "row_id must be 1..=48 ASCII bytes",
        ));
    }
    if !row_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(PerfProfilerError::InvalidPolicy(
            "row_id contains disallowed characters",
        ));
    }
    if max_p99_budget_us == 0 || max_pause_budget_us == 0 || max_rss_budget_kib == 0 {
        return Err(PerfProfilerError::InvalidPolicy(
            "latency and RSS budgets must be > 0",
        ));
    }
    if max_p99_budget_us > max_pause_budget_us {
        return Err(PerfProfilerError::InvalidPolicy(
            "max_p99_budget_us cannot exceed max_pause_budget_us",
        ));
    }
    if min_fps_budget_x100 > baseline_min_fps_x100 && baseline_min_fps_x100 > 0 {
        return Err(PerfProfilerError::InvalidPolicy(
            "min_fps_budget_x100 cannot exceed baseline_min_fps_x100",
        ));
    }
    Ok(())
}

fn push_hex_u32_0x(out: &mut String, v: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 10];
    buf[0] = b'0';
    buf[1] = b'x';
    for i in 0..8 {
        let shift = (7 - i) * 4;
        buf[2 + i] = HEX[((v >> shift) & 0xF) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn push_u64_dec(out: &mut String, mut n: u64) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while n > 0 {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn fmt_crc_mismatch(expected_crc: u32, actual_crc: u32) -> String {
    let mut out = String::with_capacity(52);
    out.push_str("CRC32 mismatch: expected ");
    push_hex_u32_0x(&mut out, expected_crc);
    out.push_str(", got ");
    push_hex_u32_0x(&mut out, actual_crc);
    out
}

fn fmt_unsupported_version(version: u16) -> String {
    let mut out = String::with_capacity(36);
    out.push_str("unsupported CRNPRF01 version ");
    push_u64_dec(&mut out, u64::from(version));
    out
}
