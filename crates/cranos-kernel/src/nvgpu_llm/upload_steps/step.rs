use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_llm::Model;

use crate::{cpu, nvgpu_exec};

use super::super::upload::{DenseStage, DenseUploadJob, UploadStep};
use super::super::{ACTIVE_LLM, GPU_LLM_ACTIVE, NvGpuLlm};

impl DenseUploadJob {
    pub fn step(&mut self, model: &Model<'_>, budget_ns: u64) -> Result<UploadStep, String> {
        if self.streaming_mode {
            self.step_inner(None, u64::MAX, budget_ns)
        } else {
            self.step_inner(Some(model), u64::MAX, budget_ns)
        }
    }

    /// Advances an overlapped streaming upload up to `ready_bytes` within `budget_ns`.
    pub fn step_streaming(
        &mut self,
        ready_bytes: u64,
        budget_ns: u64,
    ) -> Result<UploadStep, String> {
        self.step_inner(None, ready_bytes, budget_ns)
    }

    fn step_inner(
        &mut self,
        model: Option<&Model<'_>>,
        ready_bytes: u64,
        budget_ns: u64,
    ) -> Result<UploadStep, String> {
        let view = match model {
            Some(m) => Some(
                m.dense_q8_view()
                    .ok_or_else(|| String::from("dense Q8_0 view missing during upload"))?,
            ),
            None => None,
        };
        self.waiting_card_rpc = false;
        let deadline = cpu::now_nanos().saturating_add(budget_ns.max(500_000));
        let res: Result<Option<Box<NvGpuLlm>>, String> = nvgpu_exec::with_compute(|st| {
            if self.boosted {
                st.set_perf_boost(true);
            }
            loop {
                let sub_label = self.stage_label();
                let sub_t0 = cpu::now_nanos();
                match self.stage {
                    DenseStage::Finished => return Ok(None),
                    DenseStage::ResetArena => {
                        if !self.step_reset_arena(st)? {
                            self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                            return Ok(None);
                        }
                    }
                    DenseStage::MapArena { waiting } => {
                        if !self.step_map_arena(st, waiting) {
                            self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                            return Ok(None);
                        }
                        self.map_done_ms =
                            (cpu::now_nanos().saturating_sub(self.t0) / 1_000_000) as u32;
                    }
                    DenseStage::AllocSlab { idx, waiting } => {
                        if !self.step_alloc_slab(st, view.as_ref(), idx, waiting)? {
                            return Ok(None);
                        }
                    }
                    DenseStage::UploadBaseF32 { which } => {
                        self.step_upload_base_f32(st, view.as_ref(), which)?;
                    }
                    DenseStage::ZeroKv { off } => {
                        self.step_zero_kv(st, off)?;
                    }
                    DenseStage::UploadStreamItems { idx, blk_done } => {
                        if idx >= self.stream_items.len() {
                            self.norm_scratch = Vec::new();
                            self.stage = DenseStage::BuildGraph;
                        } else if !self.step_stream_item(st, idx, blk_done, ready_bytes)? {
                            self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                            return Ok(None);
                        }
                    }
                    DenseStage::UploadBase { which, blk_done } => {
                        self.step_upload_base_q8(st, view.as_ref(), which, blk_done)?;
                    }
                    DenseStage::UploadLayer {
                        li,
                        which,
                        blk_done,
                    } => {
                        self.step_upload_layer(st, view.as_ref(), li, which, blk_done)?;
                    }
                    DenseStage::BuildGraph => {
                        let llm = self.finish_graph(st)?;
                        self.built_llm = Some(llm);
                        self.stage = DenseStage::CloseWindow;
                    }
                    DenseStage::CloseWindow => {
                        let done = self.step_close_window(st)?;
                        self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                        return Ok(done);
                    }
                }
                self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                if cpu::now_nanos() >= deadline {
                    return Ok(None);
                }
            }
        });
        match res {
            Ok(Some(llm)) => {
                self.finished = true;
                unsafe {
                    ACTIVE_LLM = Some(llm);
                }
                GPU_LLM_ACTIVE.store(true, Ordering::Release);
                Ok(UploadStep::Done(true))
            }
            Ok(None) => {
                if matches!(self.stage, DenseStage::Finished) {
                    Ok(UploadStep::Done(true))
                } else {
                    let (done, total) = self.progress();
                    Ok(UploadStep::Pending { done, total })
                }
            }
            Err(e) => Err(e),
        }
    }
}
