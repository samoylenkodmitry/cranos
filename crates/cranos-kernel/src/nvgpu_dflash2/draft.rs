use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::Qwen4ExpModel;
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::DflashOffsetList;
use cranos_runtime::vram_layout::{FencePollDecision, decide_fence_poll};

use crate::cpu;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::{ChainBuilder, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE, wr32, wr64, wrf32};
use crate::nvgpu_qwen4_b_kernels as qkb;
use crate::nvgpu_qwen4_v2_kernels as qk2;

use super::types::{DFlash2DraftJob, DFlash2FenceStage, MAX_BLOCK, NvGpuDFlash2, TOPK_CHUNKS};

impl NvGpuDFlash2 {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_draft(
        &mut self,
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
        anchor_tok: u32,
        pos0: usize,
        n_draft: usize,
        p_min: f32,
    ) -> Result<Option<DFlash2DraftJob>, String> {
        let n_draft = n_draft.min(self.max_draft);
        if n_draft == 0 || pos0 != self.kv_next_pos {
            return Ok(None);
        }
        let t0 = cpu::now_nanos();
        let bs = n_draft + 1;
        let bs_u = bs as u32;
        let nd_u = n_draft as u32;
        let dim = self.embed_dim;
        let dim_u = dim as u32;
        let ff_u = self.ff_dim as u32;

        // Only row 0 (`anchor_tok`, 8 KiB) changes per draft; rows `1..MAX_BLOCK` hold constant
        // pre-populated MASK embeddings written once during `finish()`.
        target.lookup_token_embd(anchor_tok, &mut self.emb_host[..dim]);
        let anchor_bytes = dim * 4;
        let emb_bytes = bs * anchor_bytes;
        self.emb_sys.write_f32_slice(0, &self.emb_host[..dim])?;
        self.emb_sys.flush(0, anchor_bytes);

        let win_len = self.kv_len.min(self.win_cap);
        let win_start = (self.kv_next_pos.saturating_sub(win_len)) % self.win_cap;

        let (sva, sem_t) = st.peek_next_compute_sem();
        let slot_idx = n_draft - 1;
        let dft_base = MAX_BLOCK * self.inj_cap + slot_idx * self.dft_cap;
        let dft_off = dft_base * SLOT_STRIDE;
        let dv = self.graph_vram_va + dft_off as u64;
        let (sem_abs_off, copy_sem) = if !self.dft_cache[slot_idx].built {
            let dft_sys = self.graph_sys.slice(dft_off, self.dft_cap * SLOT_STRIDE);
            let mut pos_abs_offs = DflashOffsetList::new();
            let mut win_abs_offs = DflashOffsetList::new();
            let mut cb = ChainBuilder::new(dv, &dft_sys, self.dft_cap);

            for l in &self.layers {
                // Attention block (bs_u = n_draft + 1 >= 2 uses IMMA without dsum)
                self.push_rmsnorm_q(
                    &mut cb,
                    (self.hid_a, l.attn_norm),
                    (self.norm_va, 0),
                    dim_u,
                    bs_u,
                );
                self.push_dense(&mut cb, l.attn_conv_proj, self.dyn_va, 512, dim_u, bs_u);
                self.push_conv(
                    &mut cb,
                    (self.norm_va, l.attn_conv_base),
                    (self.act_qs, self.act_ds),
                    bs_u,
                    0,
                );
                self.push_dense(&mut cb, l.wqkv, self.qkv_va, 2560, dim_u, bs_u);

                let q_va = self.qkv_va + (512 * 4) as u64;
                let k_va = self.qkv_va;
                let v_va = self.qkv_va + (256 * 4) as u64;
                let mut rp = [0u8; 92];
                wr64(&mut rp, 0, q_va);
                wr64(&mut rp, 8, k_va);
                wr64(&mut rp, 16, v_va);
                wr64(&mut rp, 24, l.q_norm);
                wr64(&mut rp, 32, l.k_norm);
                wr64(&mut rp, 40, 0);
                wr64(&mut rp, 48, 0);
                wr64(&mut rp, 56, self.cos_va);
                wr64(&mut rp, 64, self.sin_va);
                wr32(&mut rp, 72, pos0 as u32);
                wr32(&mut rp, 76, self.win_cap as u32);
                wr32(&mut rp, 80, bs_u);
                wr32(&mut rp, 84, 0);
                wrf32(&mut rp, 88, self.eps);
                let sl_rp = cb.push(
                    &qkb::K_Q4_DFLASH2_QK_NORM_ROPE_KV,
                    self.k.qk_rope_kv,
                    bs_u * 18,
                    128,
                    &rp,
                );
                let _ = pos_abs_offs.push(dft_off + cb.param_off(sl_rp, 72));

                let mut ap = [0u8; 80];
                wr64(&mut ap, 0, q_va);
                wr64(&mut ap, 8, l.kc_ring);
                wr64(&mut ap, 16, l.vc_ring);
                wr64(&mut ap, 24, k_va);
                wr64(&mut ap, 32, v_va);
                wr64(&mut ap, 40, self.act_qs);
                wr64(&mut ap, 48, self.act_ds);
                wr32(&mut ap, 56, win_start as u32);
                wr32(&mut ap, 60, win_len as u32);
                wr32(&mut ap, 64, self.win_cap as u32);
                wr32(&mut ap, 68, bs_u);
                wr32(&mut ap, 72, self.causal);
                wrf32(&mut ap, 76, self.attn_scale);
                let sl_ap = cb.push(
                    &qk2::K_Q4_DFLASH2_ATTN_F16,
                    self.k.attn_f16,
                    bs_u * 16,
                    256,
                    &ap,
                );
                let _ = win_abs_offs.push(dft_off + cb.param_off(sl_ap, 56));

                self.push_dense(&mut cb, l.wo, self.conv_va, dim_u, dim_u, bs_u);
                self.push_conv(
                    &mut cb,
                    (self.conv_va, l.attn_conv_base),
                    (self.hid_a, 0),
                    bs_u,
                    1,
                );

                // FFN block (fused conv0+quant, [gate; up] + interleaved SwiGLU quant, conv1+residual add)
                self.push_rmsnorm_q(
                    &mut cb,
                    (self.hid_a, l.ffn_norm),
                    (self.norm_va, 0),
                    dim_u,
                    bs_u,
                );
                self.push_dense(&mut cb, l.ffn_conv_proj, self.dyn_va, 512, dim_u, bs_u);
                self.push_conv(
                    &mut cb,
                    (self.norm_va, l.ffn_conv_base),
                    (self.act_qs, self.act_ds),
                    bs_u,
                    0,
                );
                self.push_dense(&mut cb, l.ffn_gu, self.ffn_gu_va, ff_u * 2, dim_u, bs_u);
                let nb_ff = bs_u * (ff_u / 32);
                let mut sp = [0u8; 52];
                wr64(&mut sp, 0, self.ffn_gu_va);
                wr64(&mut sp, 8, self.act_qs);
                wr64(&mut sp, 16, self.act_ds);
                wr64(&mut sp, 24, 0);
                wr64(&mut sp, 32, 0);
                wr32(&mut sp, 40, 0);
                wr32(&mut sp, 44, ff_u);
                wr32(&mut sp, 48, bs_u);
                cb.push(
                    &qk2::K_Q4_SWIGLU_INTERLEAVED_QUANT,
                    self.k.swiglu_ilv_q,
                    nb_ff.div_ceil(4),
                    128,
                    &sp,
                );
                self.push_dense(&mut cb, l.ffn_down, self.conv_va, dim_u, ff_u, bs_u);
                self.push_conv(
                    &mut cb,
                    (self.conv_va, l.ffn_conv_base),
                    (self.hid_a, 0),
                    bs_u,
                    1,
                );
            }

            // Tail: only mask rows 1..=n_draft (anchor row 0 is unused by DFlash2 selector!).
            let src_tail = self.hid_a + (dim * 4) as u64;
            let dsum_va = if nd_u == 1 && self.lm_head.is_q4 {
                self.act_dsum
            } else {
                0
            };
            self.push_rmsnorm_q(
                &mut cb,
                (src_tail, self.output_norm),
                (0, dsum_va),
                dim_u,
                nd_u,
            );
            self.push_dense(
                &mut cb,
                self.selector_hidden,
                self.gates_sys.gpu_va(),
                self.rank as u32,
                dim_u,
                nd_u,
            );

            let vocab_u = self.vocab_size as u32;
            self.push_dense(&mut cb, self.lm_head, self.logits_va, vocab_u, dim_u, nd_u);

            let mut t1 = [0u8; 32];
            wr64(&mut t1, 0, self.logits_va);
            wr64(&mut t1, 8, self.part_ids_va);
            wr64(&mut t1, 16, self.part_vals_va);
            wr32(&mut t1, 24, vocab_u);
            wr32(&mut t1, 28, TOPK_CHUNKS);
            cb.push(
                &qk2::K_Q4_TOPK16_STAGE1,
                self.k.topk1,
                nd_u * TOPK_CHUNKS,
                256,
                &t1,
            );

            let mut t2 = [0u8; 36];
            wr64(&mut t2, 0, self.part_ids_va);
            wr64(&mut t2, 8, self.part_vals_va);
            wr64(&mut t2, 16, self.cand_ids_sys.gpu_va());
            wr64(&mut t2, 24, self.cand_vals_sys.gpu_va());
            wr32(&mut t2, 32, TOPK_CHUNKS * 16);
            cb.push(&qk2::K_Q4_TOPK16_STAGE2, self.k.topk2, nd_u, 32, &t2);

            cb.check()?;
            let last = cb.end_segment();
            dft_sys.patch_qmd(last * SLOT_STRIDE, |q| {
                q.set_release0(sva, sem_t);
            })?;
            let gbytes = cb.count * SLOT_STRIDE;
            dft_sys.flush(0, gbytes);
            let copy_sem = st.dma_copy_batch_async(&[
                (self.hid_a, self.emb_sys.gpu_va(), emb_bytes),
                (dv, dft_sys.gpu_va(), gbytes),
            ])?;
            let sem_abs_off = dft_off + last * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
            let ent = &mut self.dft_cache[slot_idx];
            ent.sem_abs_off = sem_abs_off;
            ent.pos_abs_offs = pos_abs_offs;
            ent.win_abs_offs = win_abs_offs;
            ent.built = true;
            (sem_abs_off, copy_sem)
        } else {
            let ent = &self.dft_cache[slot_idx];
            let gsys = &self.graph_sys;
            let gv = self.graph_vram_va;
            let sv = gsys.gpu_va();
            let pc = &mut self.patch_copies;
            pc.clear();
            let _ = pc.push(self.hid_a, self.emb_sys.gpu_va(), emb_bytes);
            let shared = st.is_shared_card();
            let pos_u = pos0 as u32;
            for &off in ent.pos_abs_offs.as_slice() {
                gsys.write_u32(off, pos_u)?;
                if !shared {
                    gsys.flush(off, 4);
                }
                let _ = pc.push(gv + off as u64, sv + off as u64, 4);
            }
            let ws_u = win_start as u32;
            let wl_u = win_len as u32;
            for &off in ent.win_abs_offs.as_slice() {
                gsys.write_u32(off, ws_u)?;
                gsys.write_u32(off + 4, wl_u)?;
                if !shared {
                    gsys.flush(off, 8);
                }
                let _ = pc.push(gv + off as u64, sv + off as u64, 8);
            }
            gsys.write_u32(ent.sem_abs_off, sem_t)?;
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
        Ok(Some(DFlash2DraftJob {
            dv,
            sem_abs_off,
            target: sem_t,
            anchor_tok,
            n_draft,
            p_min,
            t0,
            stage: DFlash2FenceStage::WaitDma { copy_sem, deadline },
        }))
    }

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
