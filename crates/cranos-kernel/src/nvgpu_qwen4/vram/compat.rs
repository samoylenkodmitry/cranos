use cranos_llm::{GgmlType, Qwen4ExpModel, Qwen4Mixer};

fn is_supported_dense_ty(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q8_0
            | GgmlType::Q6K
            | GgmlType::Q5K
            | GgmlType::Q4K
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q2K
            | GgmlType::Iq4Xs
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::F32
    )
}

pub(in super::super) fn check_compat(m: &Qwen4ExpModel<'_>) -> Option<&'static str> {
    let c = &m.config;
    if c.embed_dim != 2048 || c.hc_count != 4 || c.hc_low_rank != 256 {
        return Some("unsupported embed/hc dims");
    }
    if c.n_heads != 16 || c.n_kv_heads != 2 || c.head_dim != 256 || c.rope_dim != 64 {
        return Some("unsupported QSA head dims");
    }
    if c.ssm_d_conv != 4 || c.ssm_d_state != 128 || c.ssm_n_k_heads != 16 || c.ssm_n_v_heads != 32 {
        return Some("unsupported DeltaNet dims");
    }
    if c.n_experts != 256 || c.n_experts_used != 8 || c.ff_exp != 512 || c.ff_shexp != 512 {
        return Some("unsupported MoE dims");
    }
    if !is_supported_dense_ty(m.output.ty)
        || m.output_hc
            .down
            .is_none_or(|w| !is_supported_dense_ty(w.ty))
        || !is_supported_dense_ty(m.output_hc.up.ty)
    {
        return Some("unsupported output head quant");
    }
    for l in &m.layers {
        if l.hc_attn
            .down_inject
            .is_none_or(|w| !is_supported_dense_ty(w.ty))
            || !is_supported_dense_ty(l.hc_attn.up.ty)
            || l.hc_ffn
                .down_inject
                .is_none_or(|w| !is_supported_dense_ty(w.ty))
            || !is_supported_dense_ty(l.hc_ffn.up.ty)
        {
            return Some("unsupported HC quant");
        }
        if let Some(p) = &l.ple
            && (!is_supported_dense_ty(p.key.ty)
                || !is_supported_dense_ty(p.value.ty)
                || c.ple_conv_kernel != 4
                || c.ple_ngram_size != 3)
        {
            return Some("unsupported PLE shape/quant");
        }
        match &l.mixer {
            Qwen4Mixer::DeltaNet(d) => {
                if d.qkv_gate.is_none_or(|w| !is_supported_dense_ty(w.ty))
                    || d.beta_alpha.is_none_or(|w| !is_supported_dense_ty(w.ty))
                    || !is_supported_dense_ty(d.ssm_out.ty)
                {
                    return Some("unsupported DeltaNet quant");
                }
            }
            Qwen4Mixer::Qsa(q) => {
                if !is_supported_dense_ty(q.wq.ty)
                    || !is_supported_dense_ty(q.wk.ty)
                    || !is_supported_dense_ty(q.wv.ty)
                    || !is_supported_dense_ty(q.wo.ty)
                    || q.idx_k_proj.is_none_or(|w| !is_supported_dense_ty(w.ty))
                    || q.idx_q_proj.is_none_or(|w| !is_supported_dense_ty(w.ty))
                {
                    return Some("unsupported QSA quant");
                }
            }
        }
        if !is_supported_dense_ty(l.ffn_gate_inp.ty)
            || l.ffn_gate_shexp
                .is_none_or(|w| !is_supported_dense_ty(w.ty))
            || l.ffn_up_shexp.is_none_or(|w| !is_supported_dense_ty(w.ty))
            || l.ffn_down_shexp
                .is_none_or(|w| !is_supported_dense_ty(w.ty))
            || l.ffn_gate_inp_shexp.is_none()
        {
            return Some("unsupported FFN/shexp quant");
        }
    }
    None
}
