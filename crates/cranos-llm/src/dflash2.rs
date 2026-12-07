//! Native `#![no_std]` parser and CPU selector lattice walk for DFlash2 block-diffusion drafters.
//!
//! Matches `RadixArk/Qwen4-35B-A3B-Dflash2` (`foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`, `Q8_0`):
//! 5 causal GQA layers (`16Q/2KV, hd=128, swa=2048`), 2-tap grouped dynamic depthwise conv
//! (`group_size=16`), target hidden-state taps (`[20, 24, 28, 32, 36]`, `attn_mix.cur`),
//! and low-rank (`256`) predecessor/successor candidate selector (`top_k=16`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::gguf::{GgmlType, GgufFile};
use crate::math::f32_exp;
use crate::quant::dequantize_row;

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

pub struct DFlash2Model<'a> {
    pub config: DFlash2Config,
    pub fc: DFlash2Mat<'a>,
    pub enc_output_norm: &'a [f32],
    pub output_norm: &'a [f32],
    pub layers: Vec<DFlash2Layer<'a>>,
    pub selector_hidden: DFlash2Mat<'a>, // [rank, dim]
    pub selector_prev: DFlash2Mat<'a>,   // [vocab, rank] (stays in RAM!)
    pub selector_next: DFlash2Mat<'a>,   // [vocab, rank] (stays in RAM!)
}

fn load_mat<'a>(gguf: &GgufFile<'a>, name: &str) -> Result<DFlash2Mat<'a>, String> {
    let (info, data) = gguf
        .tensor_bytes(name)
        .ok_or_else(|| format!("dflash2: missing tensor '{name}'"))?;
    let cols = info.dims[0] as usize;
    let rows = if info.dims.len() >= 2 && info.dims[1] > 0 {
        info.dims[1] as usize
    } else {
        1
    };
    Ok(DFlash2Mat {
        data,
        ty: info.ty,
        rows,
        cols,
    })
}

fn load_f32<'a>(gguf: &GgufFile<'a>, name: &str) -> Result<&'a [f32], String> {
    let (info, data) = gguf
        .tensor_bytes(name)
        .ok_or_else(|| format!("dflash2: missing tensor '{name}'"))?;
    if info.ty != GgmlType::F32 {
        return Err(format!("dflash2: expected F32 for '{name}'"));
    }
    let count = data.len() / 4;
    Ok(unsafe { core::slice::from_raw_parts(data.as_ptr() as *const f32, count) })
}

impl<'a> DFlash2Model<'a> {
    pub fn from_gguf(gguf: &GgufFile<'a>) -> Result<Self, String> {
        let arch = gguf.get_str("general.architecture").unwrap_or("");
        if arch != "dflash" {
            return Err(format!("expected dflash GGUF, got '{arch}'"));
        }
        let n_layers = gguf.get_u64("dflash.block_count").unwrap_or(5) as usize;
        let embed_dim = gguf.get_u64("dflash.embedding_length").unwrap_or(2048) as usize;
        let ff_dim = gguf.get_u64("dflash.feed_forward_length").unwrap_or(6144) as usize;
        let n_heads = gguf.get_u64("dflash.attention.head_count").unwrap_or(16) as usize;
        let n_kv_heads = gguf.get_u64("dflash.attention.head_count_kv").unwrap_or(2) as usize;
        let head_dim = gguf.get_u64("dflash.attention.key_length").unwrap_or(128) as usize;
        let rope_dim = gguf.get_u64("dflash.rope.dimension_count").unwrap_or(128) as usize;
        let rope_base = gguf.get_f32("dflash.rope.freq_base").unwrap_or(10_000_000.0);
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
        let mask_token_id = gguf.get_u64("tokenizer.ggml.mask_token_id").unwrap_or(248077) as u32;

        let target_layers: Vec<usize> = gguf
            .get_u64_array("dflash.target_layers")
            .map(|a| a.into_iter().map(|v| v as usize).collect())
            .or_else(|| {
                gguf.get_u32_or_array("dflash.target_layers", 5)
                    .map(|a| a.into_iter().map(|v| v as usize).collect())
            })
            .ok_or_else(|| String::from("dflash2: missing dflash.target_layers"))?;

        let selector_hidden = load_mat(gguf, "selector_hidden.weight")?;
        let selector_prev = load_mat(gguf, "selector_predecessor.weight")?;
        let selector_next = load_mat(gguf, "selector_successor.weight")?;
        let fc = load_mat(gguf, "fc.weight")?;
        let enc_output_norm = load_f32(gguf, "enc.output_norm.weight")?;
        let output_norm = load_f32(gguf, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            layers.push(DFlash2Layer {
                attn_norm: load_f32(gguf, &format!("blk.{il}.attn_norm.weight"))?,
                attn_conv_base: load_f32(gguf, &format!("blk.{il}.attn_conv_base"))?,
                attn_conv_proj: load_mat(gguf, &format!("blk.{il}.attn_conv_proj.weight"))?,
                wq: load_mat(gguf, &format!("blk.{il}.attn_q.weight"))?,
                wk: load_mat(gguf, &format!("blk.{il}.attn_k.weight"))?,
                wv: load_mat(gguf, &format!("blk.{il}.attn_v.weight"))?,
                wo: load_mat(gguf, &format!("blk.{il}.attn_output.weight"))?,
                q_norm: load_f32(gguf, &format!("blk.{il}.attn_q_norm.weight"))?,
                k_norm: load_f32(gguf, &format!("blk.{il}.attn_k_norm.weight"))?,
                ffn_norm: load_f32(gguf, &format!("blk.{il}.ffn_norm.weight"))?,
                ffn_conv_base: load_f32(gguf, &format!("blk.{il}.ffn_conv_base"))?,
                ffn_conv_proj: load_mat(gguf, &format!("blk.{il}.ffn_conv_proj.weight"))?,
                ffn_gate: load_mat(gguf, &format!("blk.{il}.ffn_gate.weight"))?,
                ffn_up: load_mat(gguf, &format!("blk.{il}.ffn_up.weight"))?,
                ffn_down: load_mat(gguf, &format!("blk.{il}.ffn_down.weight"))?,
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
        })
    }

    /// Greedy left-to-right DFlash2 candidate selector walk matching `llama.cpp/common/speculative.cpp`.
    /// `cand_ids` / `cand_unary`: `[n_draft * top_k]` for positions `1..=n_draft`.
    /// `gates`: `[n_draft * rank]` (`selector_hidden @ h[1..=n_draft]`).
    /// Stops early whenever `softmax(scores)[best] < p_min` (`p_min == 0.0` disables truncation).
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
        let rank = self.config.selector_rank;
        let top_k = self.config.selector_top_k;
        if rank > 512 || top_k > 32 {
            return;
        }
        let prev_rb = self.selector_prev.ty.row_bytes(rank);
        let next_rb = self.selector_next.ty.row_bytes(rank);
        let mut prev_buf = [0.0f32; 512];
        let mut cond_buf = [0.0f32; 512];
        let mut next_buf = [0.0f32; 512];
        let mut scores = [0.0f32; 32];

        let mut prev_tok = anchor_token as usize;
        for p in 0..n_draft {
            if prev_tok >= self.config.vocab_size {
                break;
            }
            let pr = &self.selector_prev.data[prev_tok * prev_rb..(prev_tok + 1) * prev_rb];
            dequantize_row(self.selector_prev.ty, pr, &mut prev_buf[..rank]);
            let g = &gates[p * rank..(p + 1) * rank];
            for r in 0..rank {
                cond_buf[r] = prev_buf[r] * g[r];
            }

            let c_ids = &cand_ids[p * top_k..(p + 1) * top_k];
            let c_uni = &cand_unary[p * top_k..(p + 1) * top_k];
            let mut best_k = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for k in 0..top_k {
                let cid = c_ids[k] as usize;
                let mut dot = 0.0f32;
                if cid < self.config.vocab_size {
                    let nr = &self.selector_next.data[cid * next_rb..(cid + 1) * next_rb];
                    dequantize_row(self.selector_next.ty, nr, &mut next_buf[..rank]);
                    for r in 0..rank {
                        dot += cond_buf[r] * next_buf[r];
                    }
                }
                let s = c_uni[k] + dot;
                scores[k] = s;
                if s > best_s {
                    best_s = s;
                    best_k = k;
                }
            }
            if p_min > 0.0 {
                let mut sum_e = 0.0f32;
                for k in 0..top_k {
                    sum_e += f32_exp(scores[k] - best_s);
                }
                if 1.0 / sum_e < p_min {
                    break;
                }
            }
            let picked = c_ids[best_k];
            out_tokens.push(picked);
            prev_tok = picked as usize;
        }
    }
}
