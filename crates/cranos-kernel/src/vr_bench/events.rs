use alloc::string::String;

use cranos_runtime::host_nvenc::HostNvencEvent;

use super::profiles::{
    BENCH_CHANNEL, MEASURED_FRAMES, PROFILES, TOTAL_FRAMES, WARMUP_FRAMES, bench_err,
};
use super::runner::{BenchOutcome, BenchPhase, RecommendBench};
use crate::cpu;
use crate::gpu_bridge;

impl RecommendBench {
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
}
