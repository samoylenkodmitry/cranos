use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_qwen4::graph::cache::GraphBuildJob;
use crate::nvgpu_qwen4::kernels::HC_COUNT;
use crate::nvgpu_qwen4::state::NvGpuQwen4;

pub(in super::super) struct GraphEmitCtx<'a> {
    pub(in super::super) eng: &'a NvGpuQwen4,
    pub(in super::super) b_tok: usize,
    pub(in super::super) bt: u32,
    pub(in super::super) cm_u: u32,
    pub(in super::super) dim: u32,
    pub(in super::super) hc_dim: u32,
    pub(in super::super) lr: u32,
    pub(in super::super) lo_stride: u32,
    pub(in super::super) cdim: u32,
    pub(in super::super) zdim: u32,
    pub(in super::super) vocab: u32,
    pub(in super::super) eps: f32,
    pub(in super::super) kpool_u: u32,
    pub(in super::super) top_pools_u: u32,
    pub(in super::super) gv: u64,
    pub(in super::super) gsys: &'a GpuSysBuf,
    pub(in super::super) msys: &'a GpuSysBuf,
    pub(in super::super) ts_va: u64,
    pub(in super::super) qmd_prof: bool,
}

impl<'a> GraphEmitCtx<'a> {
    pub(in super::super) fn new(eng: &'a NvGpuQwen4, job: &GraphBuildJob) -> Self {
        let b_tok = job.b_tok;
        let bt = b_tok as u32;
        let cm_u: u32 = if job.commit { bt } else { 0 };
        let lr = eng.hc_low_rank as u32;
        let slot = job.slot;
        Self {
            eng,
            b_tok,
            bt,
            cm_u,
            dim: eng.embed_dim as u32,
            hc_dim: eng.hc_dim as u32,
            lr,
            lo_stride: lr + HC_COUNT as u32,
            cdim: eng.ssm_conv_dim as u32,
            zdim: eng.ssm_d_inner as u32,
            vocab: eng.vocab_size as u32,
            eps: eng.rms_eps,
            kpool_u: eng.idx_kpool as u32,
            top_pools_u: (eng.idx_top_k / eng.idx_kpool) as u32,
            gv: eng.graphs[slot].vram_va,
            gsys: &eng.graphs[slot].sys,
            msys: &eng.graphs[slot].moe_sys,
            ts_va: if job.qmd_prof { eng.ts_sys.gpu_va() } else { 0 },
            qmd_prof: job.qmd_prof,
        }
    }
}
