use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::gpu_protocol::NvencInitReq;
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::fill_synthetic_nvenc_frame_bgrx8;
use cranvr_host_core::recommend::{BenchmarkReport, LinkSnapshot, ProfileScore, Recommendation};

use super::profiles::{
    BENCH_CHANNEL, BenchProfileSpec, MAX_BENCH_FRAME_BYTES, MEASURED_FRAMES, PROFILES,
    WARMUP_FRAMES, bench_err,
};
use crate::gpu_bridge;
use crate::{cpu, kprintln};

pub(super) enum BenchPhase {
    WaitingLease,
    InitPending,
    AllocPending,
    Encoding {
        frame_idx: usize,
        submit_ns: u64,
        durations_ns: [u64; MEASURED_FRAMES],
        measured_count: usize,
        total_bytes: u64,
    },
    FreePending,
    ShutdownPending,
}

/// Non-blocking hardware NVENC benchmark runner owned by `VrHostState`.
pub struct RecommendBench {
    pub(super) gpu_name: String,
    pub(super) link: LinkSnapshot,
    pub(super) profile_idx: usize,
    pub(super) phase: BenchPhase,
    pub(super) scores: Vec<ProfileScore>,
    pub(super) pattern_row: Vec<u8>,
}

/// Terminal outcome emitted once [`RecommendBench`] finishes or fails.
#[expect(clippy::large_enum_variant)]
pub enum BenchOutcome {
    Running,
    Done(Recommendation, BenchmarkReport),
    Failed(String),
}

impl RecommendBench {
    pub fn start(gpu_name: String, link: LinkSnapshot) -> Self {
        kprintln!(
            "[vr-bench] Starting hardware NVENC recommended-settings test ({} profiles, {} frames each)",
            PROFILES.len(),
            MEASURED_FRAMES
        );
        Self {
            gpu_name,
            link,
            profile_idx: 0,
            phase: BenchPhase::WaitingLease,
            scores: Vec::with_capacity(PROFILES.len() + 2),
            pattern_row: Vec::new(),
        }
    }

    /// Drives the next step once the GPU-service NVENC co-processor is online.
    pub fn poll(&mut self) -> BenchOutcome {
        if !gpu_bridge::is_host_nvenc_available() {
            return BenchOutcome::Running;
        }
        if matches!(self.phase, BenchPhase::WaitingLease) {
            return self.start_current_profile();
        }
        BenchOutcome::Running
    }

    pub(super) fn start_current_profile(&mut self) -> BenchOutcome {
        let spec = PROFILES[self.profile_idx];
        let req = NvencInitReq {
            width: spec.enc_w,
            height: spec.enc_h,
            fps_num: 120,
            fps_den: 1,
            bitrate_bps: spec.bitrate_bps,
            max_bitrate_bps: spec.bitrate_bps.saturating_add(spec.bitrate_bps / 2),
            codec: 0,  // HEVC
            format: 0, // BGRX8
        };
        if let Err(err) = gpu_bridge::host_nvenc_init(BENCH_CHANNEL, req) {
            return BenchOutcome::Failed(bench_err(
                "Could not start NVENC benchmark channel for ",
                Some(spec.id),
                &err,
            ));
        }
        self.phase = BenchPhase::InitPending;
        BenchOutcome::Running
    }

    pub(super) fn fill_synthetic_frame(&mut self, spec: BenchProfileSpec) -> Result<(), String> {
        // Fill a tiled high-contrast synthetic frame into the pinned NVENC slot so hardware
        // rate control exercises realistic texture entropy rather than an all-zero skip frame.
        let w = spec.enc_w as usize;
        let h = spec.enc_h as usize;
        let row_bytes = w * 4;
        let total_bytes = row_bytes.saturating_mul(h);
        if self.pattern_row.capacity() < MAX_BENCH_FRAME_BYTES {
            self.pattern_row
                .reserve_exact(MAX_BENCH_FRAME_BYTES - self.pattern_row.len());
        }
        self.pattern_row.resize(total_bytes, 0);
        let _ = fill_synthetic_nvenc_frame_bgrx8(&mut self.pattern_row, w, h);
        gpu_bridge::host_nvenc_write_slot_rows(
            BENCH_CHANNEL,
            0,
            row_bytes,
            row_bytes,
            &self.pattern_row,
        )
    }

    pub(super) fn submit_frame(
        &mut self,
        frame_idx: usize,
        durations_ns: [u64; MEASURED_FRAMES],
        measured_count: usize,
        total_bytes: u64,
    ) -> BenchOutcome {
        let submit_ns = cpu::now_nanos();
        let force_idr = frame_idx == 0 || frame_idx == WARMUP_FRAMES;
        if let Err(err) =
            gpu_bridge::host_nvenc_encode_slot(BENCH_CHANNEL, 0, frame_idx as u64, force_idr)
        {
            let _ = gpu_bridge::host_nvenc_free_slot(BENCH_CHANNEL, 0);
            let _ = gpu_bridge::host_nvenc_shutdown(BENCH_CHANNEL);
            return BenchOutcome::Failed(bench_err("NVENC benchmark submit failed: ", None, &err));
        }
        self.phase = BenchPhase::Encoding {
            frame_idx,
            submit_ns,
            durations_ns,
            measured_count,
            total_bytes,
        };
        BenchOutcome::Running
    }
}
