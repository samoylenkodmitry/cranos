use alloc::boxed::Box;
use alloc::string::String;

use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::config::HeadMode;
use crate::nvgpu_qwen4::graph::{GraphBuildJob, GraphSelectOutcome};
use crate::nvgpu_qwen4::state::NvGpuQwen4;
use crate::nvgpu_qwen4::upload::stages::Q4UploadStage;
use crate::{cpu, kprintln};

use super::lifecycle::Qwen4UploadJob;

const PREWARM_SPECS: [(usize, bool, HeadMode); 3] = [
    (1, true, HeadMode::All),
    (2, true, HeadMode::None),
    (1, true, HeadMode::Last),
];

impl Qwen4UploadJob {
    pub(super) fn step_prewarm_graphs(
        &mut self,
        st: &mut ComputeState,
        mut eng: Box<NvGpuQwen4>,
        mut plan_idx: u8,
        mut active: Option<Box<GraphBuildJob>>,
        deadline: u64,
    ) -> Result<Option<Box<NvGpuQwen4>>, String> {
        let step_t0 = cpu::now_nanos();
        let rem_budget = deadline.saturating_sub(step_t0).max(500_000);
        if active.is_none() {
            if (plan_idx as usize) >= PREWARM_SPECS.len() {
                eng.prof.rebuilds = 0;
                eng.upload_ms = (cpu::now_nanos() - self.t0) / 1_000_000;
                kprintln!(
                    "[nvgpu-qwen4] READY in {}ms: dense={} {} cached exp slots ({} MiB) dflash2={} ctx={} {}MiB VRAM used ({}MiB free)",
                    eng.upload_ms,
                    if self.cfg.dense_q4 { "Q4_0" } else { "Q8_0" },
                    eng.cache.stats.total_slots,
                    eng.cache.stats.total_mib,
                    eng.dflash.is_some(),
                    eng.max_seq_len,
                    eng.vram_used_mib,
                    st.vram_free_mib()
                );
                st.set_perf_boost(false);
                self.boosted = false;
                return Ok(Some(eng));
            }
            let (bt, cm, hm) = PREWARM_SPECS[plan_idx as usize];
            match eng.begin_select_graph(bt, cm, hm, false) {
                GraphSelectOutcome::Ready(_) => {
                    plan_idx += 1;
                }
                GraphSelectOutcome::Building(gb) => {
                    active = Some(gb);
                }
            }
        }
        if let Some(gb) = active.as_mut()
            && eng.step_graph_build(st, gb, step_t0, rem_budget)?.is_some()
        {
            active = None;
            plan_idx += 1;
        }
        self.stage = Q4UploadStage::PrewarmGraphs {
            eng,
            plan_idx,
            active,
        };
        Ok(None)
    }
}
