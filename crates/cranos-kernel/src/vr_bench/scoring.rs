use alloc::string::String;

use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::summarize_encode_durations_ns;
use cranvr_host_core::recommend::{BenchmarkReport, ProfileScore, choose};

use super::profiles::BenchProfileSpec;
use super::runner::{BenchOutcome, RecommendBench};
use crate::kprintln;

impl RecommendBench {
    pub(super) fn record_profile_score(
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
                max_fps: if ten_ms > 0.05 {
                    1000.0 / ten_ms
                } else {
                    1000.0
                },
                ..base
            });
        } else {
            self.scores.push(base);
        }
    }

    pub(super) fn finish(&mut self) -> BenchOutcome {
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
