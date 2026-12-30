use alloc::string::String;

use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::DflashOffsetList;

use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::{ChainBuilder, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE, wr32, wr64, wrf32};
use crate::nvgpu_qwen4_b_kernels as qkb;
use crate::nvgpu_qwen4_v2_kernels as qk2;

use super::super::types::{NvGpuDFlash2, TOPK_CHUNKS};
use super::patch::DraftLaunchParams;

impl NvGpuDFlash2 {
    pub(super) fn build_draft_chain(
        &mut self,
        st: &mut ComputeState,
        p: &DraftLaunchParams,
    ) -> Result<(usize, u32), String> {
        let bs_u = (p.n_draft + 1) as u32;
        let nd_u = p.n_draft as u32;
        let dim = self.embed_dim;
        let dim_u = dim as u32;
        let ff_u = self.ff_dim as u32;

        let dft_sys = self.graph_sys.slice(p.dft_off, self.dft_cap * SLOT_STRIDE);
        let mut pos_abs_offs = DflashOffsetList::new();
        let mut win_abs_offs = DflashOffsetList::new();
        let mut cb = ChainBuilder::new(p.dv, &dft_sys, self.dft_cap);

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
            wr32(&mut rp, 72, p.pos0 as u32);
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
            let _ = pos_abs_offs.push(p.dft_off + cb.param_off(sl_rp, 72));

            let mut ap = [0u8; 80];
            wr64(&mut ap, 0, q_va);
            wr64(&mut ap, 8, l.kc_ring);
            wr64(&mut ap, 16, l.vc_ring);
            wr64(&mut ap, 24, k_va);
            wr64(&mut ap, 32, v_va);
            wr64(&mut ap, 40, self.act_qs);
            wr64(&mut ap, 48, self.act_ds);
            wr32(&mut ap, 56, p.win_start as u32);
            wr32(&mut ap, 60, p.win_len as u32);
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
            let _ = win_abs_offs.push(p.dft_off + cb.param_off(sl_ap, 56));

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
            q.set_release0(p.sva, p.sem_t);
        })?;
        let gbytes = cb.count * SLOT_STRIDE;
        dft_sys.flush(0, gbytes);
        let copy_sem = st.dma_copy_batch_async(&[
            (self.hid_a, self.emb_sys.gpu_va(), p.emb_bytes),
            (p.dv, dft_sys.gpu_va(), gbytes),
        ])?;
        let sem_abs_off = p.dft_off + last * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
        let ent = &mut self.dft_cache[p.slot_idx];
        ent.sem_abs_off = sem_abs_off;
        ent.pos_abs_offs = pos_abs_offs;
        ent.win_abs_offs = win_abs_offs;
        ent.built = true;
        Ok((sem_abs_off, copy_sem))
    }
}
