use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::Qwen4ExpModel;
use cranos_runtime::vram_layout::{FencePollDecision, decide_fence_poll};

use crate::cpu;
use crate::nvgpu_exec::ComputeState;

use super::super::types::{DFlash2DraftJob, DFlash2FenceStage, NvGpuDFlash2};

impl NvGpuDFlash2 {
    pub(crate) fn step_draft(
        &mut self,
        st: &mut ComputeState,
        job: &mut DFlash2DraftJob,
        tick_t0: u64,
        budget_ns: u64,
        out_tokens: &mut Vec<u32>,
    ) -> Result<bool, String> {
        loop {
            match job.stage {
                DFlash2FenceStage::WaitDma { copy_sem, deadline } => {
                    if !st.poll_copy_sem_with_deadline(copy_sem, deadline, "df2_draft_dma")? {
                        if decide_fence_poll(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
                            == FencePollDecision::YieldPending
                        {
                            return Ok(false);
                        }
                        core::hint::spin_loop();
                        continue;
                    }
                    let (_, expected) = st.peek_next_compute_sem();
                    if expected != job.target {
                        let off = job.sem_abs_off;
                        self.graph_sys.write_u32(off, expected)?;
                        self.graph_sys.flush(off, 4);
                        let copy_sem = st.dma_copy_batch_async(&[(
                            self.graph_vram_va + off as u64,
                            self.graph_sys.gpu_va() + off as u64,
                            4,
                        )])?;
                        job.target = expected;
                        job.stage = DFlash2FenceStage::WaitDma {
                            copy_sem,
                            deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                        };
                        continue;
                    }
                    let (_, committed) = st.next_compute_sem();
                    debug_assert_eq!(committed, job.target);
                    st.submit_qmd_chain_checked(job.dv, job.target, "df2_draft")?;
                    job.stage = DFlash2FenceStage::WaitCompute {
                        deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                    };
                }
                DFlash2FenceStage::WaitCompute { deadline } => {
                    if !st.poll_compute_sem(job.target, deadline, "df2_draft")? {
                        if decide_fence_poll(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
                            == FencePollDecision::YieldPending
                        {
                            return Ok(false);
                        }
                        core::hint::spin_loop();
                        continue;
                    }
                    out_tokens.clear();
                    let nc = job.n_draft * self.top_k;
                    let ng = job.n_draft * self.rank;
                    let ids_bytes = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.cand_ids_host.as_mut_ptr() as *mut u8,
                            nc * 4,
                        )
                    };
                    self.cand_ids_sys.read_bytes(0, ids_bytes)?;
                    self.cand_vals_sys
                        .read_f32_slice(0, &mut self.cand_vals_host[..nc])?;
                    self.gates_sys
                        .read_f32_slice(0, &mut self.gates_host[..ng])?;
                    self.model.select_greedy_draft(
                        job.anchor_tok,
                        job.n_draft,
                        &self.cand_ids_host[..nc],
                        &self.cand_vals_host[..nc],
                        &self.gates_host[..ng],
                        job.p_min,
                        out_tokens,
                    );
                    self.draft_ns += cpu::now_nanos().saturating_sub(job.t0);
                    self.draft_calls += 1;
                    job.stage = DFlash2FenceStage::Done;
                    return Ok(true);
                }
                DFlash2FenceStage::Done => return Ok(true),
            }
        }
    }

    #[expect(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft(
        &mut self,
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
        anchor_tok: u32,
        pos0: usize,
        n_draft: usize,
        p_min: f32,
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        out_tokens.clear();
        let Some(mut job) = self.begin_draft(st, target, anchor_tok, pos0, n_draft, p_min)? else {
            return Ok(());
        };
        let t0 = cpu::now_nanos();
        while !self.step_draft(st, &mut job, t0, u64::MAX, out_tokens)? {}
        Ok(())
    }
}
