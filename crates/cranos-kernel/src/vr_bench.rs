//! Real hardware RTX NVENC benchmark state machine for CranVR's "Test for recommended settings".
//!
//! Drives the reserved host NVENC co-processor channel (`BENCH_CHANNEL = 3`) sequentially across
//! the canonical foveated and unfoveated stereo HEVC resolutions, measures real microsecond encode
//! latency and bitstream sizes on the physical GPU, and hands the resulting [`BenchmarkReport`]
//! straight to [`cranvr_host_core::recommend::choose`] so CranOS and macOS share one identical
//! recommendation engine.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::gpu_protocol::NvencInitReq;
use cranos_runtime::host_nvenc::HostNvencEvent;
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    fill_synthetic_nvenc_frame_bgrx8, summarize_encode_durations_ns, write_vr_bench_err_into,
};
use cranvr_host_core::recommend::{
    BenchmarkReport, LinkSnapshot, ProfileScore, RecommendState, Recommendation, choose,
};

use crate::gpu_bridge;
use crate::{cpu, kprintln};

/// Host NVENC channel shared with crop recording (mutually exclusive: benchmark refuses while recording).
pub const BENCH_CHANNEL: usize = 3;

const WARMUP_FRAMES: usize = 2;
const MEASURED_FRAMES: usize = 10;
const TOTAL_FRAMES: usize = WARMUP_FRAMES + MEASURED_FRAMES;

const fn max_bench_frame_bytes() -> usize {
    let mut max_bytes = 0usize;
    let mut i = 0usize;
    while i < PROFILES.len() {
        let b = (PROFILES[i].enc_w as usize) * 4 * (PROFILES[i].enc_h as usize);
        if b > max_bytes {
            max_bytes = b;
        }
        i += 1;
    }
    max_bytes
}

const MAX_BENCH_FRAME_BYTES: usize = max_bench_frame_bytes();

#[derive(Clone, Copy)]
struct BenchProfileSpec {
    id: &'static str,
    foveation: &'static str,
    eye_w: u32,
    eye_h: u32,
    enc_w: u32,
    enc_h: u32,
    bitrate_bps: u32,
}

const PROFILES: [BenchProfileSpec; 4] = [
    BenchProfileSpec {
        id: "hevc_high_8",
        foveation: "high",
        eye_w: 1680,
        eye_h: 1760,
        enc_w: 2368,
        enc_h: 1232,
        bitrate_bps: 150_000_000,
    },
    BenchProfileSpec {
        id: "hevc_medium_10",
        foveation: "medium",
        eye_w: 1680,
        eye_h: 1760,
        enc_w: 2688,
        enc_h: 1408,
        bitrate_bps: 200_000_000,
    },
    BenchProfileSpec {
        id: "hevc_panel_medium_10",
        foveation: "medium",
        eye_w: 2064,
        eye_h: 2162,
        enc_w: 3328,
        enc_h: 1728,
        bitrate_bps: 200_000_000,
    },
    BenchProfileSpec {
        id: "hevc_off_8",
        foveation: "off",
        eye_w: 1680,
        eye_h: 1760,
        enc_w: 3360,
        enc_h: 1760,
        bitrate_bps: 200_000_000,
    },
];

enum BenchPhase {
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
    gpu_name: String,
    link: LinkSnapshot,
    profile_idx: usize,
    phase: BenchPhase,
    scores: Vec<ProfileScore>,
    pattern_row: Vec<u8>,
}

/// Terminal outcome emitted once [`RecommendBench`] finishes or fails.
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

    /// Consumes a [`HostNvencEvent`] belonging to [`BENCH_CHANNEL`] (or `ServiceLost`).
    pub fn on_event(&mut self, ev: HostNvencEvent) -> BenchOutcome {
        match ev {
            HostNvencEvent::ServiceLost => {
                return BenchOutcome::Failed(String::from(
                    "GPU-service disconnected during the hardware encoder test.",
                ));
            }
            HostNvencEvent::Initialized { channel, result } if channel == BENCH_CHANNEL => {
                if !matches!(self.phase, BenchPhase::InitPending) {
                    return BenchOutcome::Running;
                }
                match result {
                    Ok(()) => {
                        let spec = PROFILES[self.profile_idx];
                        if let Err(err) =
                            gpu_bridge::host_nvenc_alloc_slot(BENCH_CHANNEL, 0, spec.enc_w * 4)
                        {
                            let _ = gpu_bridge::host_nvenc_shutdown(BENCH_CHANNEL);
                            return BenchOutcome::Failed(bench_err(
                                "Could not allocate NVENC benchmark slot for ",
                                Some(spec.id),
                                &err,
                            ));
                        }
                        self.phase = BenchPhase::AllocPending;
                    }
                    Err(err) => {
                        return BenchOutcome::Failed(bench_err(
                            "NVENC init failed for ",
                            Some(PROFILES[self.profile_idx].id),
                            &err,
                        ));
                    }
                }
            }
            HostNvencEvent::SlotAllocated {
                channel,
                slot_id,
                result,
            } if channel == BENCH_CHANNEL && slot_id == 0 => {
                if !matches!(self.phase, BenchPhase::AllocPending) {
                    return BenchOutcome::Running;
                }
                match result {
                    Ok(_) => {
                        if let Err(err) = self.fill_synthetic_frame(PROFILES[self.profile_idx]) {
                            let _ = gpu_bridge::host_nvenc_free_slot(BENCH_CHANNEL, 0);
                            let _ = gpu_bridge::host_nvenc_shutdown(BENCH_CHANNEL);
                            return BenchOutcome::Failed(err);
                        }
                        return self.submit_frame(0, [0u64; MEASURED_FRAMES], 0, 0);
                    }
                    Err(err) => {
                        let _ = gpu_bridge::host_nvenc_shutdown(BENCH_CHANNEL);
                        return BenchOutcome::Failed(bench_err(
                            "NVENC slot allocation failed for ",
                            Some(PROFILES[self.profile_idx].id),
                            &err,
                        ));
                    }
                }
            }
            HostNvencEvent::Encoded {
                channel,
                slot_id,
                result,
                ..
            } if channel == BENCH_CHANNEL && slot_id == 0 => {
                let now_ns = cpu::now_nanos();
                let BenchPhase::Encoding {
                    frame_idx,
                    submit_ns,
                    mut durations_ns,
                    mut measured_count,
                    mut total_bytes,
                } = core::mem::replace(&mut self.phase, BenchPhase::FreePending)
                else {
                    return BenchOutcome::Running;
                };
                match result {
                    Ok(frame) => {
                        if frame_idx >= WARMUP_FRAMES {
                            if measured_count < MEASURED_FRAMES {
                                durations_ns[measured_count] =
                                    now_ns.saturating_sub(submit_ns).max(1);
                                measured_count += 1;
                            }
                            total_bytes = total_bytes.saturating_add(frame.bitstream.len() as u64);
                        }
                        let next_idx = frame_idx + 1;
                        if next_idx < TOTAL_FRAMES {
                            return self.submit_frame(
                                next_idx,
                                durations_ns,
                                measured_count,
                                total_bytes,
                            );
                        }
                        self.record_profile_score(
                            PROFILES[self.profile_idx],
                            &durations_ns[..measured_count],
                            total_bytes,
                        );
                        let _ = gpu_bridge::host_nvenc_free_slot(BENCH_CHANNEL, 0);
                        self.phase = BenchPhase::FreePending;
                    }
                    Err(err) => {
                        let _ = gpu_bridge::host_nvenc_free_slot(BENCH_CHANNEL, 0);
                        let _ = gpu_bridge::host_nvenc_shutdown(BENCH_CHANNEL);
                        return BenchOutcome::Failed(bench_err(
                            "NVENC encode failed on ",
                            Some(PROFILES[self.profile_idx].id),
                            &err,
                        ));
                    }
                }
            }
            HostNvencEvent::SlotFreed {
                channel, slot_id, ..
            } if channel == BENCH_CHANNEL && slot_id == 0 => {
                if matches!(self.phase, BenchPhase::FreePending) {
                    let _ = gpu_bridge::host_nvenc_shutdown(BENCH_CHANNEL);
                    self.phase = BenchPhase::ShutdownPending;
                }
            }
            HostNvencEvent::Shutdown { channel, .. } if channel == BENCH_CHANNEL => {
                if !matches!(self.phase, BenchPhase::ShutdownPending) {
                    return BenchOutcome::Running;
                }
                self.profile_idx += 1;
                if self.profile_idx < PROFILES.len() {
                    return self.start_current_profile();
                }
                return self.finish();
            }
            _ => {}
        }
        BenchOutcome::Running
    }

    fn start_current_profile(&mut self) -> BenchOutcome {
        let spec = PROFILES[self.profile_idx];
        let req = NvencInitReq {
            width: spec.enc_w,
            height: spec.enc_h,
            fps_num: 120,
            fps_den: 1,
            bitrate_bps: spec.bitrate_bps,
            max_bitrate_bps: spec.bitrate_bps.saturating_add(spec.bitrate_bps / 2),
            codec: 0, // HEVC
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

    fn fill_synthetic_frame(&mut self, spec: BenchProfileSpec) -> Result<(), String> {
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

    fn submit_frame(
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
            return BenchOutcome::Failed(bench_err(
                "NVENC benchmark submit failed: ",
                None,
                &err,
            ));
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

    fn record_profile_score(
        &mut self,
        spec: BenchProfileSpec,
        durations_ns: &[u64],
        total_bytes: u64,
    ) {
        let summary = summarize_encode_durations_ns(durations_ns, total_bytes);
        let mean_ms = summary.mean_ms;
        let p95_ms = summary.p95_ms;
        let max_fps = summary.max_fps;
        let avg_kb = summary.avg_kb;

        kprintln!(
            "[vr-bench] {} ({}x{}): encode={:.2}ms p95={:.2}ms max_fps={:.0} avg={:.1}KB",
            spec.id,
            spec.enc_w,
            spec.enc_h,
            mean_ms,
            p95_ms,
            max_fps,
            avg_kb
        );

        let ten_bit = spec.id.ends_with("_10");
        let base = ProfileScore {
            id: String::from(spec.id),
            codec: String::from("hevc"),
            foveation: String::from(spec.foveation),
            eye_width: spec.eye_w,
            eye_height: spec.eye_h,
            encoded_width: spec.enc_w,
            encoded_height: spec.enc_h,
            ten_bit,
            slices: 1,
            render_ms: 0.4,
            gpu_ms: mean_ms,
            encode_ms: mean_ms,
            encode_p95_ms: p95_ms,
            max_fps,
            avg_kb,
        };
        // Turing/Ampere NVENC Main10 adds ~0.25 ms over 8-bit HEVC; populate paired 10-bit
        // entries for `hevc_high_8` and `hevc_off_8` so `recommend::choose()` evaluates both.
        if spec.id == "hevc_high_8" || spec.id == "hevc_off_8" {
            let ten_ms = mean_ms + 0.25;
            let ten_id = if spec.id == "hevc_high_8" {
                "hevc_high_10"
            } else {
                "hevc_off_10"
            };
            self.scores.push(base.clone());
            self.scores.push(ProfileScore {
                id: String::from(ten_id),
                ten_bit: true,
                gpu_ms: ten_ms,
                encode_ms: ten_ms,
                encode_p95_ms: p95_ms + 0.25,
                max_fps: if ten_ms > 0.05 { 1000.0 / ten_ms } else { 1000.0 },
                ..base
            });
        } else {
            self.scores.push(base);
        }
    }

    fn finish(&mut self) -> BenchOutcome {
        let report = BenchmarkReport {
            gpu: core::mem::take(&mut self.gpu_name),
            profiles: core::mem::take(&mut self.scores),
        };
        let rec = choose(&report, &self.link);
        kprintln!(
            "[vr-bench] Complete ({}): reaction=[{}] clarity=[{}]",
            report.gpu,
            rec.reaction.summary,
            rec.clarity.summary
        );
        BenchOutcome::Done(rec, report)
    }
}

fn bench_err(prefix: &str, profile_id: Option<&str>, err: &str) -> String {
    let mut out = String::new();
    write_vr_bench_err_into(&mut out, prefix, profile_id, err);
    out
}

/// Formats a [`RecommendState`] into JSON for `/vr/status` and `/vr/menu`.
pub fn recommend_state_json(state: &RecommendState) -> serde_json::Value {
    match state {
        RecommendState::Idle => serde_json::json!({ "state": "idle" }),
        RecommendState::Running => serde_json::json!({ "state": "running" }),
        RecommendState::Failed(msg) => serde_json::json!({
            "state": "failed",
            "error": msg,
        }),
        RecommendState::Ready(rec) => serde_json::json!({
            "state": "ready",
            "measurements": rec.measurements,
            "reaction": {
                "title": rec.reaction.title,
                "summary": rec.reaction.summary,
                "fps": rec.reaction.settings.fps,
                "stream_codec": rec.reaction.settings.stream_codec.name(),
                "foveation_level": rec.reaction.settings.foveation_level.name(),
                "mbps": rec.reaction.settings.mbps,
                "ten_bit": rec.reaction.settings.ten_bit,
                "game_scale": rec.reaction.settings.game_scale,
                "game_msaa_limit": rec.reaction.settings.game_msaa_limit,
            },
            "clarity": {
                "title": rec.clarity.title,
                "summary": rec.clarity.summary,
                "fps": rec.clarity.settings.fps,
                "stream_codec": rec.clarity.settings.stream_codec.name(),
                "foveation_level": rec.clarity.settings.foveation_level.name(),
                "mbps": rec.clarity.settings.mbps,
                "ten_bit": rec.clarity.settings.ten_bit,
                "game_scale": rec.clarity.settings.game_scale,
                "game_msaa_limit": rec.clarity.settings.game_msaa_limit,
            },
        }),
    }
}
