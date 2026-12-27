//! Native `#![no_std]` parser and CPU selector lattice walk for DFlash2 block-diffusion drafters.
//!
//! Matches `RadixArk/Qwen4-35B-A3B-Dflash2` (`foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`, `Q8_0`):
//! 5 causal GQA layers (`16Q/2KV, hd=128, swa=2048`), 2-tap grouped dynamic depthwise conv
//! (`group_size=16`), target hidden-state taps (`[20, 24, 28, 32, 36]`, `attn_mix.cur`),
//! and low-rank (`256`) predecessor/successor candidate selector (`top_k=16`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::gguf::{GgmlType, GgufFile, GgufValue, push_u64_dec};
use crate::math::exp_sub_sum_in_place;
use crate::quant::{SimdCaps, dequantize_row, dot_row_f32};

/// Zero-allocation query parameters for [`DFlash2Model::select_greedy_draft_into`].
#[derive(Clone, Copy)]
pub struct DFlash2DraftQuery<'a> {
    pub anchor_token: u32,
    pub n_draft: usize,
    pub cand_ids: &'a [u32],
    pub cand_unary: &'a [f32],
    pub gates: &'a [f32],
    pub p_min: f32,
}

#[derive(Clone, Copy)]
pub struct DFlash2Mat<'a> {
    pub data: &'a [u8],
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Clone, Copy)]
pub struct DFlash2Layer<'a> {
    pub attn_norm: &'a [f32],
    pub attn_conv_base: &'a [f32], // [2, 2, dim]
    pub attn_conv_proj: DFlash2Mat<'a>,
    pub wq: DFlash2Mat<'a>,
    pub wk: DFlash2Mat<'a>,
    pub wv: DFlash2Mat<'a>,
    pub wo: DFlash2Mat<'a>,
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub ffn_conv_base: &'a [f32], // [2, 2, dim]
    pub ffn_conv_proj: DFlash2Mat<'a>,
    pub ffn_gate: DFlash2Mat<'a>,
    pub ffn_up: DFlash2Mat<'a>,
    pub ffn_down: DFlash2Mat<'a>,
}

pub struct DFlash2Config {
    pub n_layers: usize,
    pub embed_dim: usize,
    pub ff_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub block_size: usize,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub sliding_window: usize,
    pub causal: bool,
    pub mask_token_id: u32,
    pub vocab_size: usize,
    pub target_layers: Vec<usize>,
}

impl DFlash2Config {
    /// Appends a compact JSON summary of this DFlash2 configuration into `out` without clearing
    /// existing contents or performing extra allocations when capacity suffices.
    pub fn append_summary_json_into(&self, out: &mut String) {
        out.push_str("{\"n_layers\":");
        push_u64_dec(out, self.n_layers as u64);
        out.push_str(",\"embed_dim\":");
        push_u64_dec(out, self.embed_dim as u64);
        out.push_str(",\"block_size\":");
        push_u64_dec(out, self.block_size as u64);
        out.push_str(",\"selector_rank\":");
        push_u64_dec(out, self.selector_rank as u64);
        out.push_str(",\"selector_top_k\":");
        push_u64_dec(out, self.selector_top_k as u64);
        out.push_str(",\"vocab_size\":");
        push_u64_dec(out, self.vocab_size as u64);
        out.push_str(",\"causal\":");
        out.push_str(if self.causal { "true" } else { "false" });
        out.push('}');
    }

    /// Writes a compact JSON summary of this DFlash2 configuration into `out` with zero heap allocations.
    pub fn write_summary_json_into(&self, out: &mut String) {
        out.clear();
        self.append_summary_json_into(out);
    }
}

pub struct DFlash2Model<'a> {
    pub config: DFlash2Config,
    pub fc: DFlash2Mat<'a>,
    pub enc_output_norm: &'a [f32],
    pub output_norm: &'a [f32],
    pub layers: Vec<DFlash2Layer<'a>>,
    pub selector_hidden: DFlash2Mat<'a>, // [rank, dim]
    pub selector_prev: DFlash2Mat<'a>,   // [vocab, rank] (stays in RAM!)
    pub selector_next: DFlash2Mat<'a>,   // [vocab, rank] (stays in RAM!)
    caps: SimdCaps,
}

fn load_mat_from<'a>(info: &crate::gguf::TensorInfo, data: &'a [u8]) -> DFlash2Mat<'a> {
    let cols = info.dims[0];
    let rows = if info.n_dims >= 2 && info.dims[1] > 0 {
        info.dims[1]
    } else {
        1
    };
    DFlash2Mat {
        data,
        ty: info.ty,
        rows,
        cols,
    }
}

#[cold]
fn err_prefix_name_quote(prefix: &str, name: &str) -> String {
    let mut s = String::with_capacity(prefix.len() + name.len() + 1);
    s.push_str(prefix);
    s.push_str(name);
    s.push('\'');
    s
}

#[cold]
fn err_prefix_layer_quote(prefix: &str, il: usize, suffix: &str) -> String {
    let mut s = String::with_capacity(prefix.len() + suffix.len() + 16);
    s.push_str(prefix);
    s.push_str("blk.");
    push_u64_dec(&mut s, il as u64);
    s.push('.');
    s.push_str(suffix);
    s.push('\'');
    s
}

#[cold]
fn err_layer_name(il: usize, suffix: &str) -> String {
    let mut s = String::with_capacity(suffix.len() + 16);
    s.push_str("blk.");
    push_u64_dec(&mut s, il as u64);
    s.push('.');
    s.push_str(suffix);
    s
}

#[cold]
fn err_block_count(n_layers: usize, tensor_count: usize) -> String {
    let mut s = String::with_capacity(64);
    s.push_str("dflash2: block_count ");
    push_u64_dec(&mut s, n_layers as u64);
    s.push_str(" exceeds GGUF tensor count ");
    push_u64_dec(&mut s, tensor_count as u64);
    s
}

fn load_mat<'a>(gguf: &GgufFile<'a>, name: &str) -> Result<DFlash2Mat<'a>, String> {
    let (info, data) = gguf
        .tensor_bytes(name)
        .ok_or_else(|| err_prefix_name_quote("dflash2: missing tensor '", name))?;
    Ok(load_mat_from(info, data))
}

fn load_layer_mat<'a>(
    gguf: &GgufFile<'a>,
    il: usize,
    suffix: &str,
) -> Result<DFlash2Mat<'a>, String> {
    let (info, data) = gguf
        .tensor_bytes_layer(il, suffix)
        .ok_or_else(|| err_prefix_layer_quote("dflash2: missing tensor '", il, suffix))?;
    Ok(load_mat_from(info, data))
}

fn load_f32_from<'a>(
    info: &crate::gguf::TensorInfo,
    data: &'a [u8],
    name_err: impl FnOnce() -> String,
) -> Result<&'a [f32], String> {
    if info.ty != GgmlType::F32 {
        return Err(err_prefix_name_quote(
            "dflash2: expected F32 for '",
            &name_err(),
        ));
    }
    if !(data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<f32>())
        || !data.len().is_multiple_of(4)
    {
        return Err(err_prefix_name_quote(
            "dflash2: misaligned F32 tensor '",
            &name_err(),
        ));
    }
    let count = data.len() / 4;
    Ok(unsafe { core::slice::from_raw_parts(data.as_ptr() as *const f32, count) })
}

fn load_f32<'a>(gguf: &GgufFile<'a>, name: &str) -> Result<&'a [f32], String> {
    let (info, data) = gguf
        .tensor_bytes(name)
        .ok_or_else(|| err_prefix_name_quote("dflash2: missing tensor '", name))?;
    load_f32_from(info, data, || String::from(name))
}

fn load_layer_f32<'a>(gguf: &GgufFile<'a>, il: usize, suffix: &str) -> Result<&'a [f32], String> {
    let (info, data) = gguf
        .tensor_bytes_layer(il, suffix)
        .ok_or_else(|| err_prefix_layer_quote("dflash2: missing tensor '", il, suffix))?;
    load_f32_from(info, data, || err_layer_name(il, suffix))
}

fn map_slice_to_usize<T: Copy>(arr: &[T], to_usize: impl Fn(T) -> usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(arr.len());
    for &v in arr {
        out.push(to_usize(v));
    }
    out
}

fn load_target_layers(gguf: &GgufFile<'_>) -> Result<Vec<usize>, String> {
    if let Some(arr) = gguf.get_u64_slice("dflash.target_layers") {
        return Ok(map_slice_to_usize(arr, |v| v as usize));
    }
    if let Some(arr) = gguf.get_i64_slice("dflash.target_layers") {
        return Ok(map_slice_to_usize(arr, |v| (v as u64) as usize));
    }
    if let Some(arr) = gguf.get_u32_slice("dflash.target_layers") {
        return Ok(map_slice_to_usize(arr, |v| v as usize));
    }
    if let Some(arr) = gguf.get_i32_slice("dflash.target_layers") {
        return Ok(map_slice_to_usize(arr, |v| (v as u64) as usize));
    }
    if let Some(GgufValue::BoolArray(_)) | None = gguf.kv.get("dflash.target_layers") {
        return Err(String::from("dflash2: missing dflash.target_layers"));
    }
    let val = gguf
        .kv
        .get("dflash.target_layers")
        .and_then(GgufValue::as_u64)
        .ok_or_else(|| String::from("dflash2: missing dflash.target_layers"))?;
    Ok(alloc::vec![(val as u32) as usize; 5])
}

impl<'a> DFlash2Model<'a> {
    pub fn from_gguf(gguf: &GgufFile<'a>) -> Result<Self, String> {
        let arch = gguf.get_str("general.architecture").unwrap_or("");
        if arch != "dflash" {
            return Err(err_prefix_name_quote("expected dflash GGUF, got '", arch));
        }
        let n_layers = gguf.get_u64("dflash.block_count").unwrap_or(5) as usize;
        let embed_dim = gguf.get_u64("dflash.embedding_length").unwrap_or(2048) as usize;
        let ff_dim = gguf.get_u64("dflash.feed_forward_length").unwrap_or(6144) as usize;
        let n_heads = gguf.get_u64("dflash.attention.head_count").unwrap_or(16) as usize;
        let n_kv_heads = gguf.get_u64("dflash.attention.head_count_kv").unwrap_or(2) as usize;
        let head_dim = gguf.get_u64("dflash.attention.key_length").unwrap_or(128) as usize;
        let rope_dim = gguf.get_u64("dflash.rope.dimension_count").unwrap_or(128) as usize;
        let rope_base = gguf
            .get_f32("dflash.rope.freq_base")
            .unwrap_or(10_000_000.0);
        let rms_eps = gguf
            .get_f32("dflash.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let block_size = gguf.get_u64("dflash.block_size").unwrap_or(8) as usize;
        let conv_kernel = gguf.get_u64("dflash.conv_kernel_size").unwrap_or(2) as usize;
        let conv_group = gguf.get_u64("dflash.conv_group_size").unwrap_or(16) as usize;
        let selector_rank = gguf.get_u64("dflash.selector_rank").unwrap_or(256) as usize;
        let selector_top_k = gguf.get_u64("dflash.selector_top_k").unwrap_or(16) as usize;
        let sliding_window = gguf
            .get_u64("dflash.attention.sliding_window")
            .unwrap_or(2048) as usize;
        let causal = gguf.get_bool("dflash.attention.causal").unwrap_or(true);
        let mask_token_id = gguf
            .get_u64("tokenizer.ggml.mask_token_id")
            .unwrap_or(248077) as u32;

        let target_layers = load_target_layers(gguf)?;
        if n_layers > gguf.tensors.len() / 15 {
            return Err(err_block_count(n_layers, gguf.tensors.len()));
        }

        let selector_hidden = load_mat(gguf, "selector_hidden.weight")?;
        let selector_prev = load_mat(gguf, "selector_predecessor.weight")?;
        let selector_next = load_mat(gguf, "selector_successor.weight")?;
        let fc = load_mat(gguf, "fc.weight")?;
        let enc_output_norm = load_f32(gguf, "enc.output_norm.weight")?;
        let output_norm = load_f32(gguf, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            layers.push(DFlash2Layer {
                attn_norm: load_layer_f32(gguf, il, "attn_norm.weight")?,
                attn_conv_base: load_layer_f32(gguf, il, "attn_conv_base")?,
                attn_conv_proj: load_layer_mat(gguf, il, "attn_conv_proj.weight")?,
                wq: load_layer_mat(gguf, il, "attn_q.weight")?,
                wk: load_layer_mat(gguf, il, "attn_k.weight")?,
                wv: load_layer_mat(gguf, il, "attn_v.weight")?,
                wo: load_layer_mat(gguf, il, "attn_output.weight")?,
                q_norm: load_layer_f32(gguf, il, "attn_q_norm.weight")?,
                k_norm: load_layer_f32(gguf, il, "attn_k_norm.weight")?,
                ffn_norm: load_layer_f32(gguf, il, "ffn_norm.weight")?,
                ffn_conv_base: load_layer_f32(gguf, il, "ffn_conv_base")?,
                ffn_conv_proj: load_layer_mat(gguf, il, "ffn_conv_proj.weight")?,
                ffn_gate: load_layer_mat(gguf, il, "ffn_gate.weight")?,
                ffn_up: load_layer_mat(gguf, il, "ffn_up.weight")?,
                ffn_down: load_layer_mat(gguf, il, "ffn_down.weight")?,
            });
        }

        let vocab_size = selector_prev.rows;
        Ok(Self {
            config: DFlash2Config {
                n_layers,
                embed_dim,
                ff_dim,
                n_heads,
                n_kv_heads,
                head_dim,
                rope_dim,
                rope_base,
                rms_eps,
                block_size,
                conv_kernel,
                conv_group,
                selector_rank,
                selector_top_k,
                sliding_window,
                causal,
                mask_token_id,
                vocab_size,
                target_layers,
            },
            fc,
            enc_output_norm,
            output_norm,
            layers,
            selector_hidden,
            selector_prev,
            selector_next,
            caps: SimdCaps::detect(),
        })
    }

    /// Greedy left-to-right DFlash2 candidate selector walk matching `llama.cpp/common/speculative.cpp`.
    /// `cand_ids` / `cand_unary`: `[n_draft * top_k]` for positions `1..=n_draft`.
    /// `gates`: `[n_draft * rank]` (`selector_hidden @ h[1..=n_draft]`).
    /// Stops early whenever `softmax(scores)[best] < p_min` (`p_min == 0.0` disables truncation).
    #[allow(clippy::too_many_arguments)]
    pub fn select_greedy_draft(
        &self,
        anchor_token: u32,
        n_draft: usize,
        cand_ids: &[u32],
        cand_unary: &[f32],
        gates: &[f32],
        p_min: f32,
        out_tokens: &mut Vec<u32>,
    ) {
        out_tokens.clear();
        let query = DFlash2DraftQuery {
            anchor_token,
            n_draft,
            cand_ids,
            cand_unary,
            gates,
            p_min,
        };
        self.select_greedy_draft_with(&query, |tok| out_tokens.push(tok));
    }

    /// Zero-allocation slice variant of [`DFlash2Model::select_greedy_draft`].
    /// Writes up to `out_tokens.len()` tokens and returns the number written.
    pub fn select_greedy_draft_into(
        &self,
        query: &DFlash2DraftQuery<'_>,
        out_tokens: &mut [u32],
    ) -> usize {
        let mut written = 0usize;
        let max_out = out_tokens.len();
        if max_out == 0 {
            return 0;
        }
        let limited = DFlash2DraftQuery {
            n_draft: query.n_draft.min(max_out),
            ..*query
        };
        self.select_greedy_draft_with(&limited, |tok| {
            if written < max_out {
                out_tokens[written] = tok;
                written += 1;
            }
        });
        written
    }

    fn select_greedy_draft_with(&self, query: &DFlash2DraftQuery<'_>, emit: impl FnMut(u32)) {
        let n_draft = query.n_draft;
        let rank = self.config.selector_rank;
        let top_k = self.config.selector_top_k;
        if n_draft == 0 || rank == 0 || rank > 512 || top_k == 0 || top_k > 32 {
            return;
        }
        let Some(need_cands) = n_draft.checked_mul(top_k) else {
            return;
        };
        let Some(need_gates) = n_draft.checked_mul(rank) else {
            return;
        };
        if query.cand_ids.len() < need_cands
            || query.cand_unary.len() < need_cands
            || query.gates.len() < need_gates
        {
            return;
        }
        let prev_rb = self.selector_prev.ty.row_bytes(rank);
        let next_rb = self.selector_next.ty.row_bytes(rank);
        let prev_ty = self.selector_prev.ty;
        let next_ty = self.selector_next.ty;
        let prev_data = self.selector_prev.data;
        let next_data = self.selector_next.data;
        let valid_prev_rows = prev_data
            .len()
            .checked_div(prev_rb)
            .map_or(self.config.vocab_size, |r| r.min(self.config.vocab_size));
        let valid_next_rows = next_data
            .len()
            .checked_div(next_rb)
            .map_or(0, |r| r.min(self.config.vocab_size));
        let caps = self.caps;
        if rank <= 256 {
            let mut cond_buf = [0.0f32; 256];
            self.run_selector_walk(
                query,
                rank,
                top_k,
                prev_rb,
                next_rb,
                prev_ty,
                next_ty,
                prev_data,
                next_data,
                valid_prev_rows,
                valid_next_rows,
                caps,
                &mut cond_buf[..rank],
                emit,
            );
        } else {
            let mut cond_buf = [0.0f32; 512];
            self.run_selector_walk(
                query,
                rank,
                top_k,
                prev_rb,
                next_rb,
                prev_ty,
                next_ty,
                prev_data,
                next_data,
                valid_prev_rows,
                valid_next_rows,
                caps,
                &mut cond_buf[..rank],
                emit,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn run_selector_walk(
        &self,
        query: &DFlash2DraftQuery<'_>,
        rank: usize,
        top_k: usize,
        prev_rb: usize,
        next_rb: usize,
        prev_ty: GgmlType,
        next_ty: GgmlType,
        prev_data: &[u8],
        next_data: &[u8],
        valid_prev_rows: usize,
        valid_next_rows: usize,
        caps: SimdCaps,
        cond: &mut [f32],
        mut emit: impl FnMut(u32),
    ) {
        let mut scores = [0.0f32; 32];
        let mut prev_tok = query.anchor_token as usize;
        for p in 0..query.n_draft {
            if prev_tok >= valid_prev_rows {
                break;
            }
            let prev_off = prev_tok * prev_rb;
            let pr = &prev_data[prev_off..prev_off + prev_rb];
            dequantize_row(prev_ty, pr, cond);
            let g = &query.gates[p * rank..(p + 1) * rank];
            let (c_chunks, c_rem) = cond.as_chunks_mut::<4>();
            let (g_chunks, g_rem) = g.as_chunks::<4>();
            for (cc, gc) in c_chunks.iter_mut().zip(g_chunks) {
                cc[0] *= gc[0];
                cc[1] *= gc[1];
                cc[2] *= gc[2];
                cc[3] *= gc[3];
            }
            for (dst, &gv) in c_rem.iter_mut().zip(g_rem) {
                *dst *= gv;
            }

            let c_ids = &query.cand_ids[p * top_k..(p + 1) * top_k];
            let c_uni = &query.cand_unary[p * top_k..(p + 1) * top_k];
            let mut best_k = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for k in 0..top_k {
                let cid = c_ids[k] as usize;
                let dot = if cid < valid_next_rows {
                    let off = cid * next_rb;
                    dot_row_f32(next_ty, &next_data[off..off + next_rb], cond, caps)
                } else {
                    0.0
                };
                let s = c_uni[k] + dot;
                scores[k] = s;
                if s > best_s {
                    best_s = s;
                    best_k = k;
                }
            }
            if query.p_min > 0.0 {
                if !best_s.is_finite() {
                    break;
                }
                let sum_e = exp_sub_sum_in_place(&mut scores[..top_k], best_s, caps);
                if !sum_e.is_finite() || sum_e <= 0.0 || 1.0 / sum_e < query.p_min {
                    break;
                }
            }
            let picked = c_ids[best_k];
            emit(picked);
            prev_tok = picked as usize;
        }
    }
}
