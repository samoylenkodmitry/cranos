use crate::nvgpu_exec::ComputeState;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use cranos_llm::{MoeDispatchScratch, Qwen4ExpModel, Qwen4GroupedMoeScratch, Qwen4MoeScratch};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::QmdProfTable;

use super::super::kernels::MAX_BATCH;
use super::super::state::{MtpRuntime, NvGpuQwen4, Qwen4Prof};
use super::job::Qwen4UploadJob;

impl Qwen4UploadJob {
    #[inline(never)]
    pub(super) fn finish_engine(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
    ) -> Result<Box<NvGpuQwen4>, String> {
        let c = &m.config;
        let dim = c.embed_dim;
        let hc_dim = c.hc_dim;
        let vocab = c.vocab_size;
        let max_seq = self.effective_max_seq;
        let kpool = c.idx_kpool.max(1);
        let max_pools = (max_seq / kpool).max(1);
        let sel_stride = c.idx_top_k + kpool + 4;
        let slabs = self.slabs.take().expect("q4 slabs missing in finish");
        let q4k = self.q4k.expect("q4k missing in finish");
        let cache = self.cache.take().expect("q4 cache missing in finish");
        let sem_va = st.compute_sem_va();
        let eng = Box::new(NvGpuQwen4 {
            n_layers: c.n_layers,
            dense_q4: self.cfg.dense_q4,
            embed_dim: dim,
            hc_dim,
            hc_low_rank: c.hc_low_rank,
            ssm_conv_dim: c.ssm_conv_dim,
            ssm_d_inner: c.ssm_d_inner,
            vocab_size: vocab,
            max_seq_len: max_seq,
            max_pools,
            sel_stride,
            idx_top_k: c.idx_top_k,
            idx_kpool: kpool,
            rms_eps: c.rms_norm_eps,
            upload_ms: 0,
            base_vram_mib: self.base_vram_mib,
            last_venus_clients: self.last_venus_clients,
            vram_used_mib: st.vram_used_mib(),
            q4k,
            sem_va,
            lgpus: core::mem::take(&mut self.lgpus),
            a: slabs.a,
            cache,
            dflash: self.dflash.take(),
            mtp: m.mtp.as_ref().map(|_| MtpRuntime::new(m)),
            prof: Qwen4Prof::default(),
            state_slab_va: slabs.state_slab_va,
            state_slab_bytes: slabs.state_total,
            token_history: Vec::with_capacity(max_seq.min(256)),
            ple_hist_pos: 0,
            pending_pos0: 0,
            pending_hpos: 0,
            pending_btok: 0,
            graph_cap: slabs.graph_cap,
            graph_lru_tick: 0,
            graphs: slabs.graphs,
            ts_sys: slabs.ts_sys,
            ts_cap: slabs.ts_cap,
            qmd_prof_batches: 0,
            qmd_prof_tokens: 0,
            qmd_prof_stats: QmdProfTable::new(),
            commit_sys: slabs.commit_sys,
            commit_vram_va: slabs.commit_vram_va,
            commit_cap: slabs.commit_cap,
            commit_built: false,
            commit_last_slot: 0,
            commit_ple_hpos_off: None,
            commit_ku_offs: Vec::with_capacity(64),
            commit_qsa_offs: Vec::with_capacity(c.n_attn_layers),
            emb_sys: slabs.emb_sys,
            ple_sys: slabs.ple_sys,
            cur_sys: slabs.cur_sys,
            moe_out_sys: slabs.moe_out_sys,
            top_idx_sys: slabs.top_idx_sys,
            top_w_sys: slabs.top_w_sys,
            argmax_sys: slabs.argmax_sys,
            exp_desc_sys: slabs.exp_desc_sys,
            patch_copies: Vec::with_capacity(224),
            moe_dispatch: Box::new(MoeDispatchScratch::new()),
            moe_scratch: Qwen4MoeScratch::new(dim, c.ff_exp, c.n_experts_used),
            grouped_scratch: Qwen4GroupedMoeScratch::new(
                dim,
                c.ff_exp,
                crate::smp::online_cores().max(1),
            ),
            cur_host: vec![0.0; MAX_BATCH * dim],
            moe_host: vec![0.0; MAX_BATCH * dim],
            active_batch: None,
            active_draft: None,
            active_commit: None,
            pending_vram_resize: None,
            pending_reset: None,
            draining_compute_sem: None,
            draining_copy_sem: None,
            state_dirty: false,
            logged_cpu_workers: false,
        });
        Ok(eng)
    }
}
