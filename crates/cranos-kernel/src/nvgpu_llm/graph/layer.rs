use super::super::LayerGpu;
use super::super::repack::{wr_f32_le, wr32_le, wr64_le};
use super::super::upload::DenseUploadJob;
use super::builder::{GraphBuilder, MatVecCtx};
use crate::nvgpu_exec::LoadedKernels;
use crate::nvgpu_kernels;

fn sqrt_approx(val: f32) -> f32 {
    // Exact IEEE sqrt for head_dim=128 without libm.
    let mut x = val * 0.5;
    for _ in 0..8 {
        x = 0.5 * (x + val / x);
    }
    x
}

pub(super) struct LayerGraphCtx {
    ks: LoadedKernels,
    mv: MatVecCtx,
    dim: usize,
    ffn: usize,
    nh: usize,
    nkvh: usize,
    hd: usize,
    kv_dim: usize,
    nb_dim: u32,
    nb_ffn: u32,
    rms_norm_eps: f32,
    attn_scale: f32,
    rope_pairs: u32,
    rope_neox: u32,
    x_va: u64,
    q_va: u64,
    k_va: u64,
    v_va: u64,
    aout_va: u64,
    gate_va: u64,
    up_va: u64,
    rope_cos_va: u64,
    rope_sin_va: u64,
}

impl LayerGraphCtx {
    pub(super) fn from_job(job: &DenseUploadJob, ks: LoadedKernels, mv: MatVecCtx) -> Self {
        let c = &job.config;
        let dim = c.embed_dim;
        let ffn = c.ffn_dim;
        let nh = c.n_heads;
        let nkvh = c.n_kv_heads;
        let hd = c.head_dim;
        Self {
            ks,
            mv,
            dim,
            ffn,
            nh,
            nkvh,
            hd,
            kv_dim: nkvh * hd,
            nb_dim: (dim / 32) as u32,
            nb_ffn: (ffn / 32) as u32,
            rms_norm_eps: c.rms_norm_eps,
            attn_scale: 1.0f32 / sqrt_approx(128.0f32),
            rope_pairs: ((nh + nkvh) * (hd / 2)) as u32,
            rope_neox: u32::from(c.rope_neox),
            x_va: job.x_va,
            q_va: job.q_va,
            k_va: job.k_va,
            v_va: job.v_va,
            aout_va: job.aout_va,
            gate_va: job.gate_va,
            up_va: job.up_va,
            rope_cos_va: job.rope_cos_va,
            rope_sin_va: job.rope_sin_va,
        }
    }
}

pub(super) struct LayerSlots {
    pub rope_pos_off: usize,
    pub attn_seq_off: usize,
    pub down_slot: usize,
}

pub(super) fn push_layer(
    gb: &mut GraphBuilder<'_>,
    ctx: &LayerGraphCtx,
    lg: &LayerGpu,
) -> LayerSlots {
    let ks = &ctx.ks;
    let mut rp = [0u8; 40];
    wr64_le(&mut rp, 0, ctx.x_va);
    wr64_le(&mut rp, 8, lg.attn_norm);
    wr64_le(&mut rp, 16, ctx.mv.act_qs_va);
    wr64_le(&mut rp, 24, ctx.mv.act_ds_va);
    wr32_le(&mut rp, 32, ctx.dim as u32);
    wr_f32_le(&mut rp, 36, ctx.rms_norm_eps);
    gb.push(
        &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0,
        ks.rms_norm_quant_q8_0,
        1,
        256,
        &rp,
    );

    gb.push_matvec(&ctx.mv, lg.q, ctx.q_va, ctx.nh * ctx.hd, ctx.nb_dim, 0);
    gb.push_matvec(&ctx.mv, lg.k, ctx.k_va, ctx.kv_dim, ctx.nb_dim, 0);
    gb.push_matvec(&ctx.mv, lg.v, ctx.v_va, ctx.kv_dim, ctx.nb_dim, 0);

    let mut kp = [0u8; 76];
    wr64_le(&mut kp, 0, ctx.q_va);
    wr64_le(&mut kp, 8, ctx.k_va);
    wr64_le(&mut kp, 16, ctx.v_va);
    wr64_le(&mut kp, 24, lg.kc);
    wr64_le(&mut kp, 32, lg.vc);
    wr64_le(&mut kp, 40, ctx.rope_cos_va);
    wr64_le(&mut kp, 48, ctx.rope_sin_va);
    wr32_le(&mut kp, 56, ctx.nh as u32);
    wr32_le(&mut kp, 60, ctx.nkvh as u32);
    wr32_le(&mut kp, 64, ctx.hd as u32);
    wr32_le(&mut kp, 68, 0);
    wr32_le(&mut kp, 72, ctx.rope_neox);
    let rs = gb.push(
        &nvgpu_kernels::K_ROPE_KV_STORE_F16,
        ks.rope_kv_store_f16,
        ctx.rope_pairs.div_ceil(128),
        128,
        &kp,
    );
    let rope_pos_off = gb.param_byte_off(rs, 68);

    let mut ap = [0u8; 48];
    wr64_le(&mut ap, 0, ctx.q_va);
    wr64_le(&mut ap, 8, lg.kc);
    wr64_le(&mut ap, 16, lg.vc);
    wr64_le(&mut ap, 24, ctx.aout_va);
    wr32_le(&mut ap, 32, (ctx.nh / ctx.nkvh) as u32);
    wr32_le(&mut ap, 36, ctx.kv_dim as u32);
    wr32_le(&mut ap, 40, 1);
    wr_f32_le(&mut ap, 44, ctx.attn_scale);
    let aslot = gb.push(
        &nvgpu_kernels::K_GQA_ATTN_F16_HD128,
        ks.gqa_attn_f16_hd128,
        ctx.nh as u32,
        1024,
        &ap,
    );
    let attn_seq_off = gb.param_byte_off(aslot, 40);

    let mut qp = [0u8; 28];
    wr64_le(&mut qp, 0, ctx.aout_va);
    wr64_le(&mut qp, 8, ctx.mv.act_qs_va);
    wr64_le(&mut qp, 16, ctx.mv.act_ds_va);
    wr32_le(&mut qp, 24, ((ctx.nh * ctx.hd) / 32) as u32);
    gb.push(
        &nvgpu_kernels::K_QUANT_F32_TO_Q8_0,
        ks.quant_f32_to_q8_0,
        (((ctx.nh * ctx.hd) / 32) as u32).div_ceil(4),
        128,
        &qp,
    );

    gb.push_matvec(
        &ctx.mv,
        lg.o,
        ctx.x_va,
        ctx.dim,
        ((ctx.nh * ctx.hd) / 32) as u32,
        1,
    );

    wr64_le(&mut rp, 8, lg.ffn_norm);
    gb.push(
        &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0,
        ks.rms_norm_quant_q8_0,
        1,
        256,
        &rp,
    );

    gb.push_matvec(&ctx.mv, lg.gate, ctx.gate_va, ctx.ffn, ctx.nb_dim, 0);
    gb.push_matvec(&ctx.mv, lg.up, ctx.up_va, ctx.ffn, ctx.nb_dim, 0);

    let mut sp = [0u8; 36];
    wr64_le(&mut sp, 0, ctx.gate_va);
    wr64_le(&mut sp, 8, ctx.up_va);
    wr64_le(&mut sp, 16, ctx.mv.act_qs_va);
    wr64_le(&mut sp, 24, ctx.mv.act_ds_va);
    wr32_le(&mut sp, 32, ctx.nb_ffn);
    gb.push(
        &nvgpu_kernels::K_SWIGLU_QUANT_Q8_0,
        ks.swiglu_quant_q8_0,
        ctx.nb_ffn.div_ceil(4),
        128,
        &sp,
    );

    let down_slot = gb.push_matvec(&ctx.mv, lg.down, ctx.x_va, ctx.dim, ctx.nb_ffn, 1);
    LayerSlots {
        rope_pos_off,
        attn_seq_off,
        down_slot,
    }
}
