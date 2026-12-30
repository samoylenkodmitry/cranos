use alloc::string::String;
use alloc::vec::Vec;

use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::quant::dequantize_row;

/// File byte span of one raw `Q8_0` weight matrix inside a streaming GGUF file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamTensorSpan {
    pub file_offset: usize,
    pub byte_len: usize,
}

/// File byte span and element metadata of one 1D norm tensor inside a streaming GGUF file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamNormSpan {
    pub file_offset: usize,
    pub byte_len: usize,
    pub elems: usize,
    pub ty: GgmlType,
}

/// Per-layer tensor spans for a pure-`Q8_0` dense transformer (`head_dim == 128`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseQ8LayerSpan {
    pub attn_norm: StreamNormSpan,
    pub attn_q: StreamTensorSpan,
    pub attn_k: StreamTensorSpan,
    pub attn_v: StreamTensorSpan,
    pub attn_output: StreamTensorSpan,
    pub ffn_norm: StreamNormSpan,
    pub ffn_gate: StreamTensorSpan,
    pub ffn_up: StreamTensorSpan,
    pub ffn_down: StreamTensorSpan,
}

/// Metadata and tensor file spans extracted from a GGUF header prefix so GPU weight upload
/// can overlap with ongoing NVMe streaming before the rest of the file finishes landing in RAM.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseQ8StreamPlan {
    pub name: String,
    pub arch: String,
    pub n_layers: usize,
    pub embed_dim: usize,
    pub ffn_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_neox: bool,
    pub tied_output: bool,
    pub token_embd: StreamTensorSpan,
    pub output_norm: StreamNormSpan,
    pub output: StreamTensorSpan,
    pub layers: Vec<DenseQ8LayerSpan>,
}

fn q8_span(info: &TensorInfo) -> Option<StreamTensorSpan> {
    if info.ty != GgmlType::Q8_0 || !info.byte_len.is_multiple_of(34) {
        return None;
    }
    Some(StreamTensorSpan {
        file_offset: info.data_offset,
        byte_len: info.byte_len,
    })
}

fn norm_span(info: &TensorInfo) -> StreamNormSpan {
    StreamNormSpan {
        file_offset: info.data_offset,
        byte_len: info.byte_len,
        elems: info.dims[0],
        ty: info.ty,
    }
}

/// Decodes a 1D GGUF norm tensor (`F32`, `F16`, `BF16`, or quantized) into `out`.
pub fn dequant_1d_f32_into(ty: GgmlType, elems: usize, data: &[u8], out: &mut Vec<f32>) {
    out.clear();
    if ty == GgmlType::F32 && data.len() >= elems.saturating_mul(4) {
        out.reserve(elems);
        for c in data[..elems * 4].as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*c));
        }
        return;
    }
    out.resize(elems, 0.0);
    dequantize_row(ty, data, out);
}

/// Probes a materialized GGUF prefix `[0..prefix.len())` to determine whether the model is a
/// pure-`Q8_0` dense transformer eligible for overlapped Turing `dp4a` GPU upload.
///
/// - `Ok(None)`: GGUF header/tensor directory is not yet completely inside `prefix`.
/// - `Ok(Some(None))`: header parsed cleanly, but the model is not pure-`Q8_0` dense `head_dim == 128`.
/// - `Ok(Some(Some(plan)))`: header parsed and eligible; all spans lie inside `0..total_file_len`.
pub fn probe_dense_q8_stream_plan(
    prefix: &[u8],
    total_file_len: usize,
    max_seq_len: usize,
) -> Result<Option<Option<DenseQ8StreamPlan>>, &'static str> {
    let Some(gguf) = GgufFile::parse_prefix_without_tokenizer(prefix, total_file_len)? else {
        return Ok(None);
    };
    let arch = gguf.get_str("general.architecture").unwrap_or("qwen3");
    if matches!(arch, "inkling2" | "inkling2_loop" | "qwen4exp") {
        return Ok(Some(None));
    }

    let Some(n_layers) = gguf.get_arch_u64(arch, "block_count").map(|v| v as usize) else {
        return Ok(Some(None));
    };
    let Some(embed_dim) = gguf
        .get_arch_u64(arch, "embedding_length")
        .map(|v| v as usize)
    else {
        return Ok(Some(None));
    };
    let Some(ffn_dim) = gguf
        .get_arch_u64(arch, "feed_forward_length")
        .map(|v| v as usize)
    else {
        return Ok(Some(None));
    };
    let Some(n_heads) = gguf
        .get_arch_u64(arch, "attention.head_count")
        .map(|v| v as usize)
    else {
        return Ok(Some(None));
    };
    let n_kv_heads = gguf
        .get_arch_u64(arch, "attention.head_count_kv")
        .unwrap_or(n_heads as u64) as usize;
    if n_layers == 0
        || n_layers > gguf.tensors.len() / 6
        || embed_dim == 0
        || ffn_dim == 0
        || n_heads == 0
        || n_kv_heads == 0
        || !n_heads.is_multiple_of(n_kv_heads)
        || !embed_dim.is_multiple_of(512)
        || !ffn_dim.is_multiple_of(512)
    {
        return Ok(Some(None));
    }

    let Some(tok_info) = gguf.tensor_info("token_embd.weight") else {
        return Ok(Some(None));
    };
    let Some(token_embd) = q8_span(tok_info) else {
        return Ok(Some(None));
    };
    let vocab_size = if tok_info.n_dims >= 2 {
        tok_info.dims[1]
    } else {
        1
    };
    if vocab_size == 0 {
        return Ok(Some(None));
    }
    let Some(out_norm_info) = gguf.tensor_info("output_norm.weight") else {
        return Ok(Some(None));
    };
    let output_norm = norm_span(out_norm_info);
    let (tied_output, output) = match gguf.tensor_info("output.weight") {
        Some(info) => {
            let Some(span) = q8_span(info) else {
                return Ok(Some(None));
            };
            (false, span)
        }
        None => (true, token_embd),
    };

    let Some(q0_info) = gguf.tensor_info_layer(0, "attn_q.weight") else {
        return Ok(Some(None));
    };
    let q0_rows = if q0_info.n_dims >= 2 {
        q0_info.dims[1]
    } else {
        1
    };
    let head_dim = gguf
        .get_arch_u64(arch, "attention.key_length")
        .map(|v| v as usize)
        .unwrap_or_else(|| q0_rows / n_heads);
    if head_dim != 128 {
        return Ok(Some(None));
    }

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        if gguf.tensor_info_layer(l, "attn_q.bias").is_some()
            || gguf.tensor_info_layer(l, "attn_k.bias").is_some()
            || gguf.tensor_info_layer(l, "attn_v.bias").is_some()
            || gguf.tensor_info_layer(l, "attn_q_norm.weight").is_some()
            || gguf.tensor_info_layer(l, "attn_k_norm.weight").is_some()
        {
            return Ok(Some(None));
        }
        let (
            Some(an),
            Some(q),
            Some(k),
            Some(v),
            Some(o),
            Some(fnm),
            Some(gate),
            Some(up),
            Some(down),
        ) = (
            gguf.tensor_info_layer(l, "attn_norm.weight"),
            gguf.tensor_info_layer(l, "attn_q.weight").and_then(q8_span),
            gguf.tensor_info_layer(l, "attn_k.weight").and_then(q8_span),
            gguf.tensor_info_layer(l, "attn_v.weight").and_then(q8_span),
            gguf.tensor_info_layer(l, "attn_output.weight")
                .and_then(q8_span),
            gguf.tensor_info_layer(l, "ffn_norm.weight"),
            gguf.tensor_info_layer(l, "ffn_gate.weight")
                .and_then(q8_span),
            gguf.tensor_info_layer(l, "ffn_up.weight").and_then(q8_span),
            gguf.tensor_info_layer(l, "ffn_down.weight")
                .and_then(q8_span),
        )
        else {
            return Ok(Some(None));
        };
        layers.push(DenseQ8LayerSpan {
            attn_norm: norm_span(an),
            attn_q: q,
            attn_k: k,
            attn_v: v,
            attn_output: o,
            ffn_norm: norm_span(fnm),
            ffn_gate: gate,
            ffn_up: up,
            ffn_down: down,
        });
    }

    let rms_norm_eps = gguf
        .get_arch_f32(arch, "attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-6);
    let rope_freq_base = gguf
        .get_arch_f32(arch, "rope.freq_base")
        .unwrap_or(1_000_000.0);
    let rope_neox =
        arch.starts_with("qwen") || arch.starts_with("gemma") || arch.starts_with("phi");
    let ctx_len = gguf
        .get_arch_u64(arch, "context_length")
        .map(|v| (v as usize).min(max_seq_len))
        .unwrap_or(max_seq_len);
    let name = String::from(gguf.get_str("general.name").unwrap_or("Qwen3"));

    Ok(Some(Some(DenseQ8StreamPlan {
        name,
        arch: String::from(arch),
        n_layers,
        embed_dim,
        ffn_dim,
        n_heads,
        n_kv_heads,
        head_dim,
        vocab_size,
        max_seq_len: ctx_len,
        rms_norm_eps,
        rope_freq_base,
        rope_neox,
        tied_output,
        token_embd,
        output_norm,
        output,
        layers,
    })))
}
