use alloc::string::String;

use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::DflashOffsetList;
use cranos_runtime::vram_layout::{FencePollDecision, decide_fence_poll};

use crate::cpu;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::{ChainBuilder, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE, wr32, wr64, wrf32};
use crate::nvgpu_qwen4_b_kernels as qkb;

use super::types::{DFlash2FenceStage, DFlash2InjectJob, MAX_BLOCK, NvGpuDFlash2};

impl NvGpuDFlash2 {
    pub(crate) fn begin_inject(
        &mut self,
        st: &mut ComputeState,
        tap_va: u64,
        pos0: usize,
        n_tok: usize,
    ) -> Result<Option<DFlash2InjectJob>, String> {
        if n_tok == 0 || n_tok > MAX_BLOCK {
            return Ok(None);
        }
        let t0 = cpu::now_nanos();
        if pos0 != self.kv_next_pos {
            self.kv_len = 0;
        }
        let bt = n_tok as u32;
        let dim = self.embed_dim as u32;
        let enc = self.enc_dim as u32;
        let (sva, target) = st.peek_next_compute_sem();
        let slot_idx = n_tok - 1;
        let inj_off = slot_idx * self.inj_cap * SLOT_STRIDE;
        let iv = self.graph_vram_va + inj_off as u64;
        let (sem_abs_off, copy_sem) = if !self.inj_cache[slot_idx].built {
            let inj_sys = self.graph_sys.slice(inj_off, self.inj_cap * SLOT_STRIDE);
            let mut pos_abs_offs = DflashOffsetList::new();
            let mut cb = ChainBuilder::new(iv, &inj_sys, self.inj_cap);
            self.push_quant(&mut cb, tap_va, bt == 1 && self.fc.is_q4, bt * (enc / 32));
            let tap_abs_off = inj_off + cb.param_off(0, 0);
            self.push_dense(&mut cb, self.fc, self.hid_a, dim, enc, bt);
            let kv_dsum = if bt == 1 && self.layers.first().is_some_and(|l| l.wqkv.is_q4) {
                self.act_dsum
            } else {
                0
            };
            self.push_rmsnorm_q(
                &mut cb,
                (self.hid_a, self.enc_output_norm),
                (0, kv_dsum),
                dim,
                bt,
            );
            for l in &self.layers {
                self.push_dense(&mut cb, l.wqkv, self.qkv_va, 512, dim, bt);
                let mut rp = [0u8; 92];
                wr64(&mut rp, 0, 0);
                wr64(&mut rp, 8, self.qkv_va);
                wr64(&mut rp, 16, self.qkv_va + (256 * 4) as u64);
                wr64(&mut rp, 24, 0);
                wr64(&mut rp, 32, l.k_norm);
                wr64(&mut rp, 40, l.kc_ring);
                wr64(&mut rp, 48, l.vc_ring);
                wr64(&mut rp, 56, self.cos_va);
                wr64(&mut rp, 64, self.sin_va);
                wr32(&mut rp, 72, pos0 as u32);
                wr32(&mut rp, 76, self.win_cap as u32);
                wr32(&mut rp, 80, bt);
                wr32(&mut rp, 84, 1);
                wrf32(&mut rp, 88, self.eps);
                let sl = cb.push(
                    &qkb::K_Q4_DFLASH2_QK_NORM_ROPE_KV,
                    self.k.qk_rope_kv,
                    bt * 2,
                    128,
                    &rp,
                );
                let _ = pos_abs_offs.push(inj_off + cb.param_off(sl, 72));
            }
            cb.check()?;
            let last = cb.end_segment();
            inj_sys.patch_qmd(last * SLOT_STRIDE, |q| {
                q.set_release0(sva, target);
            })?;
            let gbytes = cb.count * SLOT_STRIDE;
            inj_sys.flush(0, gbytes);
            let copy_sem = st.dma_copy_batch_async(&[(iv, inj_sys.gpu_va(), gbytes)])?;
            let sem_abs_off = inj_off + last * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
            let ent = &mut self.inj_cache[slot_idx];
            ent.sem_abs_off = sem_abs_off;
            ent.tap_abs_off = tap_abs_off;
            ent.pos_abs_offs = pos_abs_offs;
            ent.built = true;
            (sem_abs_off, copy_sem)
        } else {
            let ent = &self.inj_cache[slot_idx];
            let gsys = &self.graph_sys;
            let gv = self.graph_vram_va;
            let sv = gsys.gpu_va();
            let pc = &mut self.patch_copies;
            pc.clear();
            let shared = st.is_shared_card();
            gsys.write_u64(ent.tap_abs_off, tap_va)?;
            if !shared {
                gsys.flush(ent.tap_abs_off, 8);
            }
            let _ = pc.push(gv + ent.tap_abs_off as u64, sv + ent.tap_abs_off as u64, 8);
            let pos_u = pos0 as u32;
            for &off in ent.pos_abs_offs.as_slice() {
                gsys.write_u32(off, pos_u)?;
                if !shared {
                    gsys.flush(off, 4);
                }
                let _ = pc.push(gv + off as u64, sv + off as u64, 4);
            }
            gsys.write_u32(ent.sem_abs_off, target)?;
            if !shared {
                gsys.flush(ent.sem_abs_off, 4);
            } else {
                gsys.flush(0, 4);
            }
            let _ = pc.push(gv + ent.sem_abs_off as u64, sv + ent.sem_abs_off as u64, 4);
            let copy_sem = st.dma_copy_batch_async(pc.as_slice())?;
            (ent.sem_abs_off, copy_sem)
        };
        let deadline = cpu::now_nanos().saturating_add(4_000_000_000);
        Ok(Some(DFlash2InjectJob {
            iv,
            sem_abs_off,
            target,
            pos0,
            n_tok,
            t0,
            stage: DFlash2FenceStage::WaitDma { copy_sem, deadline },
        }))
    }

    pub(crate) fn step_inject(
        &mut self,
        st: &mut ComputeState,
        job: &mut DFlash2InjectJob,
        tick_t0: u64,
        budget_ns: u64,
    ) -> Result<bool, String> {
        loop {
            match job.stage {
                DFlash2FenceStage::WaitDma { copy_sem, deadline } => {
                    if !st.poll_copy_sem_with_deadline(copy_sem, deadline, "df2_inject_dma")? {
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
                    st.submit_qmd_chain_checked(job.iv, job.target, "df2_inject")?;
                    job.stage = DFlash2FenceStage::WaitCompute {
                        deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                    };
                }
                DFlash2FenceStage::WaitCompute { deadline } => {
                    if !st.poll_compute_sem(job.target, deadline, "df2_inject")? {
                        if decide_fence_poll(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
                            == FencePollDecision::YieldPending
                        {
                            return Ok(false);
                        }
                        core::hint::spin_loop();
                        continue;
                    }
                    self.kv_len = (self.kv_len + job.n_tok).min(self.win_cap);
                    self.kv_next_pos = job.pos0 + job.n_tok;
                    self.inject_ns += cpu::now_nanos().saturating_sub(job.t0);
                    job.stage = DFlash2FenceStage::Done;
                    return Ok(true);
                }
                DFlash2FenceStage::Done => return Ok(true),
            }
        }
    }

    #[expect(dead_code)]
    pub(crate) fn inject(
        &mut self,
        st: &mut ComputeState,
        tap_va: u64,
        pos0: usize,
        n_tok: usize,
    ) -> Result<(), String> {
        let Some(mut job) = self.begin_inject(st, tap_va, pos0, n_tok)? else {
            return Ok(());
        };
        let t0 = cpu::now_nanos();
        while !self.step_inject(st, &mut job, t0, u64::MAX)? {}
        Ok(())
    }
}
