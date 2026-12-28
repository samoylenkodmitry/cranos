use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;

use cranos_llm::Qwen4ExpModel;
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    DflashPatchBatch, dflash2_validate_target_layers,
};

use crate::cpu;
use crate::kprintln;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::SLOT_STRIDE;

use super::types::{DftCached, InjCached, MAX_BLOCK, NvGpuDFlash2, TOPK_CHUNKS};
use super::upload::DFlash2UploadJob;

impl DFlash2UploadJob {
    #[inline(never)]
    pub(super) fn finish(
        &mut self,
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
    ) -> Result<Box<NvGpuDFlash2>, String> {
        let dm = self
            .model
            .take()
            .ok_or_else(|| String::from("dflash2 model missing in finish"))?;
        let mut scr = self
            .scr
            .take()
            .ok_or_else(|| String::from("dflash2 scr slab missing in finish"))?;
        let graph_sys = self
            .graph_sys
            .take()
            .ok_or_else(|| String::from("dflash2 graph_sys missing in finish"))?;
        let sys = self
            .sys
            .take()
            .ok_or_else(|| String::from("dflash2 sys missing in finish"))?;
        let c = &dm.config;
        let dim = c.embed_dim;
        let ff = c.ff_dim;
        let enc_dim = c.target_layers.len() * dim;
        let n_layers = c.n_layers;
        let inj_cap = 4 + 2 * n_layers;
        let dft_cap = 8 + 15 * n_layers;
        let graph_cap = MAX_BLOCK * (inj_cap + dft_cap);
        let graph_bytes = graph_cap * SLOT_STRIDE;

        let hid_a = scr.alloc((MAX_BLOCK * dim * 4) as u64, 256)?;
        let norm_va = scr.alloc((MAX_BLOCK * dim * 4) as u64, 256)?;
        let conv_va = scr.alloc((MAX_BLOCK * dim * 4) as u64, 256)?;
        let dyn_va = scr.alloc((MAX_BLOCK * 512 * 4) as u64, 256)?;
        let qkv_va = scr.alloc((MAX_BLOCK * 2560 * 4) as u64, 256)?;
        let ffn_gu_va = scr.alloc((MAX_BLOCK * 2 * ff * 4) as u64, 256)?;
        let max_cols = enc_dim.max(ff).max(dim);
        let act_qs = scr.alloc((MAX_BLOCK * max_cols) as u64, 256)?;
        let act_ds = scr.alloc(((MAX_BLOCK * max_cols / 32) * 4) as u64, 256)?;
        let act_dsum = scr.alloc(((MAX_BLOCK * max_cols / 32) * 4) as u64, 256)?;
        let part_ids_va = scr.alloc((MAX_BLOCK * (TOPK_CHUNKS as usize) * 16 * 4) as u64, 256)?;
        let part_vals_va = scr.alloc((MAX_BLOCK * (TOPK_CHUNKS as usize) * 16 * 4) as u64, 256)?;
        let graph_vram_va = scr.alloc(graph_bytes as u64, 256)?;
        let emb_sys = sys.slice(0, 65536);
        let gates_sys = sys.slice(65536, 8192);
        let cand_ids_sys = sys.slice(73728, 2048);
        let cand_vals_sys = sys.slice(75776, 2048);

        let mut emb_host = vec![0.0f32; dim];
        target.lookup_token_embd(c.mask_token_id, &mut emb_host);
        // Pre-populate constant MASK embedding rows `1..MAX_BLOCK` once in coherent `emb_sys` so
        // each `draft()` call only writes and flushes row 0 (`anchor_tok`, 8 KiB instead of 64 KiB).
        for t in 1..MAX_BLOCK {
            emb_sys.write_f32_slice(t * dim * 4, &emb_host)?;
        }
        emb_sys.flush(dim * 4, (MAX_BLOCK - 1) * dim * 4);
        emb_host.fill(0.0);

        let vram_mib = st.vram_used_mib().saturating_sub(self.before_mib);
        let target_layers = dflash2_validate_target_layers(&c.target_layers)
            .ok_or_else(|| String::from("dflash2 invalid target layer taps"))?;
        let max_draft = c.block_size - 1;
        let rank = c.selector_rank;
        let top_k = c.selector_top_k;
        let vocab_size = c.vocab_size;
        let causal = if c.causal { 1 } else { 0 };
        let eps = c.rms_eps;
        let attn_scale = 0.088388346f32;
        let ms = (cpu::now_nanos() - self.t0) / 1_000_000;
        kprintln!(
            "[nvgpu-dflash2] READY '{}' in {}ms: {}L dense={} win={} max_draft={} {}MiB VRAM",
            self.filename,
            ms,
            n_layers,
            if self.fc.is_q4 { "Q4_0" } else { "Q8_0" },
            self.win_cap,
            max_draft,
            vram_mib
        );
        Ok(Box::new(NvGpuDFlash2 {
            target_layers,
            win_cap: self.win_cap,
            max_draft,
            vram_mib,
            is_q4: self.fc.is_q4,
            model: dm,
            embed_dim: dim,
            ff_dim: ff,
            enc_dim,
            rank,
            top_k,
            vocab_size,
            causal,
            eps,
            attn_scale,
            k: self.k,
            lm_head: self.lm_head,
            logits_va: self.logits_va,
            fc: self.fc,
            enc_output_norm: self.enc_output_norm,
            output_norm: self.output_norm,
            selector_hidden: self.selector_hidden,
            cos_va: self.cos_va,
            sin_va: self.sin_va,
            layers: core::mem::take(&mut self.layers),
            kv_slab_va: self.kv_slab_va,
            kv_slab_bytes: self.kv_total as usize,
            kv_len: 0,
            kv_next_pos: 0,
            hid_a,
            norm_va,
            conv_va,
            dyn_va,
            qkv_va,
            ffn_gu_va,
            act_qs,
            act_ds,
            act_dsum,
            part_ids_va,
            part_vals_va,
            graph_vram_va,
            graph_sys,
            inj_cap,
            dft_cap,
            inj_cache: [InjCached::new(); MAX_BLOCK],
            dft_cache: [DftCached::new(); MAX_BLOCK],
            patch_copies: DflashPatchBatch::new(),
            emb_sys,
            gates_sys,
            cand_ids_sys,
            cand_vals_sys,
            emb_host,
            cand_ids_host: vec![0u32; MAX_BLOCK * top_k],
            cand_vals_host: vec![0.0f32; MAX_BLOCK * top_k],
            gates_host: vec![0.0f32; MAX_BLOCK * rank],
            inject_ns: 0,
            draft_ns: 0,
            draft_calls: 0,
        }))
    }
}
