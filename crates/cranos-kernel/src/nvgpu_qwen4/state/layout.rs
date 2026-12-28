use cranos_llm::GgmlType;

use super::super::kernels::DenseMat;

#[derive(Clone, Copy)]
pub(in crate::nvgpu_qwen4) struct HcGpu {
    pub(in crate::nvgpu_qwen4) norm: u64,
    pub(in crate::nvgpu_qwen4) di: DenseMat,
    pub(in crate::nvgpu_qwen4) up: DenseMat,
}

#[derive(Clone, Copy)]
pub(in crate::nvgpu_qwen4) struct PleGpu {
    pub(in crate::nvgpu_qwen4) key: DenseMat,
    pub(in crate::nvgpu_qwen4) val: DenseMat,
    pub(in crate::nvgpu_qwen4) nk: u64,
    pub(in crate::nvgpu_qwen4) nq: u64,
    pub(in crate::nvgpu_qwen4) nc: u64,
    pub(in crate::nvgpu_qwen4) conv: u64,
}

#[derive(Clone, Copy)]
pub(in crate::nvgpu_qwen4) enum MixerGpu {
    DeltaNet {
        qkvz: DenseMat,
        ba: u64,
        conv: u64,
        dt: u64,
        a: u64,
        norm: u64,
        out: DenseMat,
        cstate: u64,
        sstate: u64,
        save_qkvz: u64,
        save_conv: u64,
        save_ba: u64,
    },
    Qsa {
        wqkv: DenseMat,
        wo: DenseMat,
        qn: u64,
        kn: u64,
        ik_proj: u64,
        iq_proj: u64,
        iq_norm: u64,
        ik_norm: u64,
        kc: u64,
        vc: u64,
        idx_acc: u64,
        idx_pool: u64,
        save_k: u64,
    },
}

#[derive(Clone, Copy)]
pub(in crate::nvgpu_qwen4) struct LayerGpu {
    pub(in crate::nvgpu_qwen4) hc_attn: HcGpu,
    pub(in crate::nvgpu_qwen4) hc_ffn: HcGpu,
    pub(in crate::nvgpu_qwen4) ple: Option<PleGpu>,
    pub(in crate::nvgpu_qwen4) mixer: MixerGpu,
    pub(in crate::nvgpu_qwen4) router: u64,
    pub(in crate::nvgpu_qwen4) shexp_inp: u64,
    pub(in crate::nvgpu_qwen4) shexp_gu: DenseMat,
    pub(in crate::nvgpu_qwen4) shexp_d: DenseMat,
    pub(in crate::nvgpu_qwen4) gate_ty: GgmlType,
    pub(in crate::nvgpu_qwen4) up_ty: GgmlType,
    pub(in crate::nvgpu_qwen4) down_ty: GgmlType,
    pub(in crate::nvgpu_qwen4) has_gpu_cache: bool,
    pub(in crate::nvgpu_qwen4) tap_slot: Option<usize>,
}

pub(in crate::nvgpu_qwen4) struct ActAddrs {
    pub(in crate::nvgpu_qwen4) res_hc: u64,
    pub(in crate::nvgpu_qwen4) hc_xn: u64,
    pub(in crate::nvgpu_qwen4) hc_lo: u64,
    pub(in crate::nvgpu_qwen4) hc_lo_silu: u64,
    pub(in crate::nvgpu_qwen4) hc_gate: u64,
    pub(in crate::nvgpu_qwen4) cur: u64,
    pub(in crate::nvgpu_qwen4) block_out: u64,
    pub(in crate::nvgpu_qwen4) ple_key: u64,
    pub(in crate::nvgpu_qwen4) ple_val: u64,
    pub(in crate::nvgpu_qwen4) ple_hist: u64,
    pub(in crate::nvgpu_qwen4) ple_tmp_norm: u64,
    pub(in crate::nvgpu_qwen4) z_out: u64,
    pub(in crate::nvgpu_qwen4) q_full: u64,
    pub(in crate::nvgpu_qwen4) q_out: u64,
    pub(in crate::nvgpu_qwen4) idx_q_raw: u64,
    pub(in crate::nvgpu_qwen4) idx_scores: u64,
    pub(in crate::nvgpu_qwen4) idx_sel: u64,
    pub(in crate::nvgpu_qwen4) router: u64,
    pub(in crate::nvgpu_qwen4) moe_gate: u64,
    pub(in crate::nvgpu_qwen4) moe_up: u64,
    pub(in crate::nvgpu_qwen4) moe_qs: u64,
    pub(in crate::nvgpu_qwen4) moe_ds: u64,
    pub(in crate::nvgpu_qwen4) shexp_gu: u64,
    pub(in crate::nvgpu_qwen4) shexp_qs: u64,
    pub(in crate::nvgpu_qwen4) shexp_ds: u64,
    pub(in crate::nvgpu_qwen4) shexp_out: u64,
    pub(in crate::nvgpu_qwen4) shexp_scalar: u64,
    pub(in crate::nvgpu_qwen4) act_qs: u64,
    pub(in crate::nvgpu_qwen4) act_ds: u64,
    pub(in crate::nvgpu_qwen4) act_dsum: u64,
    pub(in crate::nvgpu_qwen4) tap_va: u64,
    pub(in crate::nvgpu_qwen4) logits: u64,
    pub(in crate::nvgpu_qwen4) rope_cos: u64,
    pub(in crate::nvgpu_qwen4) rope_sin: u64,
    pub(in crate::nvgpu_qwen4) out_hc_norm: u64,
    pub(in crate::nvgpu_qwen4) out_hc_down: u64,
    pub(in crate::nvgpu_qwen4) out_hc_up: u64,
    pub(in crate::nvgpu_qwen4) lm_head: DenseMat,
    pub(in crate::nvgpu_qwen4) emb_sys_va: u64,
    pub(in crate::nvgpu_qwen4) ple_sys_va: u64,
    pub(in crate::nvgpu_qwen4) cur_sys_va: u64,
    pub(in crate::nvgpu_qwen4) moe_out_sys_va: u64,
    pub(in crate::nvgpu_qwen4) top_idx_sys_va: u64,
    pub(in crate::nvgpu_qwen4) top_w_sys_va: u64,
    pub(in crate::nvgpu_qwen4) argmax_sys_va: u64,
    pub(in crate::nvgpu_qwen4) slot_g_sys_va: u64,
    pub(in crate::nvgpu_qwen4) slot_u_sys_va: u64,
    pub(in crate::nvgpu_qwen4) slot_d_sys_va: u64,
    pub(in crate::nvgpu_qwen4) slot_mask_sys_va: u64,
    pub(in crate::nvgpu_qwen4) slot_tokw_sys_va: u64,
}

pub(in crate::nvgpu_qwen4) struct LayerHandoff {
    pub(in crate::nvgpu_qwen4) layer_idx: usize,
    pub(in crate::nvgpu_qwen4) has_gpu_cache: bool,
    pub(in crate::nvgpu_qwen4) merged_gu: bool,
    pub(in crate::nvgpu_qwen4) g_cta: u32,
    pub(in crate::nvgpu_qwen4) u_cta: u32,
    pub(in crate::nvgpu_qwen4) d_cta: u32,
    pub(in crate::nvgpu_qwen4) pre_first_add: usize,
    pub(in crate::nvgpu_qwen4) pre_first_skip: usize,
    pub(in crate::nvgpu_qwen4) pre_last: usize,
    pub(in crate::nvgpu_qwen4) shexp_first: usize,
    pub(in crate::nvgpu_qwen4) shexp_last_nocache: usize,
}

pub(in crate::nvgpu_qwen4) struct QsaPatch {
    pub(in crate::nvgpu_qwen4) norm_rope_slot: usize,
    pub(in crate::nvgpu_qwen4) idx_q_slot: usize,
    pub(in crate::nvgpu_qwen4) idx_sc_slot: usize,
    pub(in crate::nvgpu_qwen4) idx_top_slot: usize,
    pub(in crate::nvgpu_qwen4) attn_slot: usize,
    pub(in crate::nvgpu_qwen4) sk_part_slot: Option<usize>,
    pub(in crate::nvgpu_qwen4) idx_pos_off: usize,
    pub(in crate::nvgpu_qwen4) norm_pos_off: usize,
    pub(in crate::nvgpu_qwen4) idx_sc_pos_off: usize,
    pub(in crate::nvgpu_qwen4) idx_top_pos_off: usize,
    pub(in crate::nvgpu_qwen4) attn_sel_off: usize,
    pub(in crate::nvgpu_qwen4) attn_pos_off: usize,
    pub(in crate::nvgpu_qwen4) sk_sel_off: usize,
    pub(in crate::nvgpu_qwen4) sk_pos_off: usize,
}
