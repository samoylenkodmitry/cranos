use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_llm::Qwen4ExpModel;

use crate::cpu;
use crate::nvgpu_exec;
use crate::nvgpu_llm::UploadStep;
use crate::nvgpu_qwen4::kernels::Q4Kernels;
use crate::nvgpu_qwen4::state::{
    ACTIVE_FLAG, ACTIVE_Q4, LAST_RECONCILED_VENUS_CLIENTS, NvGpuQwen4,
};
use crate::nvgpu_qwen4::upload::stages::{Q4_ZERO_STEP_BYTES, Q4UploadStage};

use super::lifecycle::Qwen4UploadJob;

impl Qwen4UploadJob {
    pub fn step(&mut self, m: &Qwen4ExpModel<'_>, budget_ns: u64) -> Result<UploadStep, String> {
        self.waiting_card_rpc = false;
        let deadline = cpu::now_nanos().saturating_add(budget_ns.max(500_000));
        // Handle async NVMe streaming of DFlash2 outside `nvgpu_exec::with_compute` so the GPU isn't locked.
        if let Q4UploadStage::DFlash2Disk(loader) = &mut self.stage {
            if loader.poll(budget_ns) {
                self.stage = Q4UploadStage::DFlash2Start;
            }
            let (done, total) = self.progress();
            return Ok(UploadStep::Pending { done, total });
        }

        let res: Result<Option<Box<NvGpuQwen4>>, String> = nvgpu_exec::with_compute(|st| {
            if self.boosted {
                st.set_perf_boost(true);
            }
            loop {
                match core::mem::replace(&mut self.stage, Q4UploadStage::Done) {
                    Q4UploadStage::Done => return Ok(None),
                    Q4UploadStage::ResetArena => {
                        if !st.step_reset_model_arena(true)? {
                            self.waiting_card_rpc = true;
                            self.stage = Q4UploadStage::ResetArena;
                            return Ok(None);
                        }
                        st.set_perf_boost(true);
                        self.boosted = true;
                        self.stage = Q4UploadStage::UploadKernels {
                            addrs: Vec::with_capacity(Q4Kernels::BLOBS.len()),
                        };
                    }
                    Q4UploadStage::UploadKernels { mut addrs } => {
                        match Q4Kernels::upload_step(st, &mut addrs, deadline)? {
                            Some(q4k) => {
                                self.q4k = Some(q4k);
                                let alloc = self.prepare_slab_alloc(st, m)?;
                                self.stage = Q4UploadStage::AllocSlabs(alloc);
                            }
                            None => {
                                self.stage = Q4UploadStage::UploadKernels { addrs };
                                return Ok(None);
                            }
                        }
                    }
                    Q4UploadStage::AllocSlabs(mut alloc) => {
                        match self.step_alloc_slabs(st, m, &mut alloc, deadline)? {
                            Some(slabs) => {
                                self.slabs = Some(slabs);
                                self.stage = Q4UploadStage::ZeroState { off: 0 };
                            }
                            None => {
                                self.waiting_card_rpc = alloc.waiting;
                                self.stage = Q4UploadStage::AllocSlabs(alloc);
                                return Ok(None);
                            }
                        }
                    }
                    Q4UploadStage::ZeroState { mut off } => {
                        let slabs = self.slabs.as_ref().expect("q4 slabs missing");
                        if off < slabs.state_total {
                            off = st.step_zero_vram_range(
                                slabs.state_slab_va,
                                slabs.state_total,
                                off,
                                Q4_ZERO_STEP_BYTES,
                            )?;
                        }
                        self.stage = if off >= slabs.state_total {
                            Q4UploadStage::ZeroKv { off: 0 }
                        } else {
                            Q4UploadStage::ZeroState { off }
                        };
                    }
                    Q4UploadStage::ZeroKv { mut off } => {
                        let slabs = self.slabs.as_ref().expect("q4 slabs missing");
                        let kv_tot = slabs.kv_total as usize;
                        if off < kv_tot {
                            off = st.step_zero_vram_range(
                                slabs.kv_slab_va,
                                kv_tot,
                                off,
                                Q4_ZERO_STEP_BYTES,
                            )?;
                        }
                        self.stage = if off >= kv_tot {
                            Q4UploadStage::UploadBase
                        } else {
                            Q4UploadStage::ZeroKv { off }
                        };
                    }
                    Q4UploadStage::UploadBase => {
                        self.stage = self.upload_base_weights(st, m)?;
                    }
                    Q4UploadStage::UploadLmHead { r_done } => {
                        self.stage = self.step_upload_lm_head(st, m, r_done)?;
                    }
                    Q4UploadStage::UploadLayer { li, sub, partial } => {
                        self.stage = self.step_upload_layer(st, m, li, sub, partial)?;
                    }
                    Q4UploadStage::DFlash2Disk(loader) => {
                        self.stage = Q4UploadStage::DFlash2Disk(loader);
                        return Ok(None);
                    }
                    Q4UploadStage::DFlash2Start => self.step_dflash2_start(st, m),
                    Q4UploadStage::DFlash2Upload(job) => {
                        if self.step_dflash2_upload(st, m, job, deadline) {
                            return Ok(None);
                        }
                    }
                    Q4UploadStage::CacheStart => self.step_cache_start(st, m)?,
                    Q4UploadStage::CacheBuild(cache_job) => {
                        if self.step_cache_build(st, m, cache_job, deadline)? {
                            return Ok(None);
                        }
                    }
                    Q4UploadStage::CacheResize(resize_job) => {
                        if self.step_cache_resize(st, resize_job)? {
                            return Ok(None);
                        }
                    }
                    Q4UploadStage::Finish => {
                        let eng = self.finish_engine(st, m)?;
                        self.stage = Q4UploadStage::PrewarmGraphs {
                            eng,
                            plan_idx: 0,
                            active: None,
                        };
                    }
                    Q4UploadStage::PrewarmGraphs {
                        eng,
                        plan_idx,
                        active,
                    } => {
                        if let Some(done_eng) =
                            self.step_prewarm_graphs(st, eng, plan_idx, active, deadline)?
                        {
                            return Ok(Some(done_eng));
                        }
                    }
                }
                if cpu::now_nanos() >= deadline {
                    return Ok(None);
                }
            }
        });
        match res {
            Ok(Some(eng)) => {
                self.finished = true;
                let vc = eng.last_venus_clients;
                unsafe {
                    ACTIVE_Q4 = Some(eng);
                }
                LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
                ACTIVE_FLAG.store(true, Ordering::Release);
                Ok(UploadStep::Done(true))
            }
            Ok(None) => {
                if matches!(self.stage, Q4UploadStage::Done) {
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
