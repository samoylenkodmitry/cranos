//! Native bare-metal TU106M (RTX 2070) GPU engine for DFlash2 block-diffusion speculative decoding.
//!
//! Runs `RadixArk/Qwen4-35B-A3B-Dflash2` (`Q8_0`, 5 causal GQA layers, 2-tap grouped dynamic
//! depthwise conv, 2048-slot F16 SWA ring KV, shared target `token_embd` and `lm_head`, and
//! RAM-resident low-rank 256 predecessor/successor candidate selector).

use alloc::alloc::{Layout, alloc};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

use cranos_llm::math::{f64_pow, f64_sin_cos};
use cranos_llm::{DFlash2Mat, DFlash2Model, GgufFile, Qwen4ExpModel, Qwen4Mat};

use crate::cpu;
use crate::ext4;
use crate::kprintln;
use crate::nvgpu::flush_dma_pub;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::{
    ChainBuilder, DenseMat, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE, UploadStage, VramSlab,
    dense_aligned, f32_aligned, patch_qmd_raw, record_patch, upload_dense_mat, upload_dense_pair,
    upload_f32, wr32, wr64, wrf32,
};
use crate::nvgpu_qwen4_b_kernels as qkb;
use crate::nvgpu_qwen4_v2_kernels as qk2;

const MAX_BLOCK: usize = 8;
const TOPK_CHUNKS: u32 = 64;
const INJ_CAP: usize = 24;
const DFT_BASE: usize = INJ_CAP;
const DFT_CAP: usize = 136;

/// Cached companion drafter GGUF bytes in identity-mapped RAM (survives target model reloads).
static mut CACHED_DRAFTER: Option<(&'static [u8], String)> = None;

fn load_or_reuse_drafter_bytes() -> Option<(&'static [u8], String)> {
    unsafe {
        if let Some((slice, ref name)) = *core::ptr::addr_of!(CACHED_DRAFTER) {
            return Some((slice, name.clone()));
        }
    }
    let drafters = ext4::discovered_drafters();
    let picked = drafters
        .iter()
        .find(|d| {
            let n = d.filename.to_ascii_lowercase();
            n.contains("qwen4") && n.contains("dflash")
        })
        .or_else(|| drafters.first())?;
    let sz = picked.size_bytes as usize;
    if sz < 1024 * 1024 || sz > (1024 << 20) {
        return None;
    }
    let aligned = (sz + 4095) & !4095;
    let layout = Layout::from_size_align(aligned, 4096).ok()?;
    let ptr = unsafe { alloc(layout) };
    if ptr.is_null() {
        kprintln!(
            "[nvgpu-dflash2] skipped '{}': heap alloc {} MiB failed",
            picked.filename,
            sz >> 20
        );
        return None;
    }
    let t0 = cpu::now_nanos();
    let mut noop = |_, _| {};
    if let Err(e) = ext4::load_model_to_phys(picked, ptr as u64, &mut noop) {
        kprintln!("[nvgpu-dflash2] NVMe load '{}' failed: {}", picked.filename, e);
        unsafe { alloc::alloc::dealloc(ptr, layout) };
        return None;
    }
    let ms = (cpu::now_nanos() - t0) / 1_000_000;
    let slice: &'static [u8] = unsafe { core::slice::from_raw_parts(ptr, sz) };
    kprintln!(
        "[nvgpu-dflash2] loaded '{}' ({} MiB) from NVMe in {}ms",
        picked.filename,
        sz >> 20,
        ms
    );
    unsafe {
        CACHED_DRAFTER = Some((slice, picked.filename.clone()));
    }
    Some((slice, picked.filename.clone()))
}

#[inline]
fn as_q4(m: DFlash2Mat<'_>) -> Qwen4Mat<'_> {
    Qwen4Mat {
        data: m.data,
        ty: m.ty,
        rows: m.rows,
        cols: m.cols,
    }
}

#[derive(Clone, Copy)]
struct DfKernels {
    quant_q8: u64,
    mm_q8_b: u64,
    mm_q4_b: u64,
    rmsnorm_q_b: u64,
    swiglu_ilv_q: u64,
    conv: u64,
    qk_rope_kv: u64,
    attn_f16: u64,
    f32_add_b: u64,
    topk1: u64,
    topk2: u64,
}

#[derive(Clone, Copy)]
struct DfLayerGpu {
    attn_norm: u64,
    attn_conv_base: u64,
    attn_conv_proj: DenseMat,
    wq: DenseMat,
    wk: DenseMat,
    wv: DenseMat,
    wo: DenseMat,
    q_norm: u64,
    k_norm: u64,
    ffn_norm: u64,
    ffn_conv_base: u64,
    ffn_conv_proj: DenseMat,
    ffn_gu: DenseMat,
    ffn_down: DenseMat,
    kc_ring: u64,
    vc_ring: u64,
}

pub(crate) struct NvGpuDFlash2 {
    pub(crate) filename: String,
    pub(crate) target_layers: Vec<usize>,
    pub(crate) win_cap: usize,
    pub(crate) max_draft: usize,
    pub(crate) vram_mib: u64,
    pub(crate) is_q4: bool,
    model: DFlash2Model<'static>,
    mask_embd: Vec<f32>,
    embed_dim: usize,
    ff_dim: usize,
    enc_dim: usize,
    rank: usize,
    top_k: usize,
    vocab_size: usize,
    causal: u32,
    eps: f32,
    attn_scale: f32,
    k: DfKernels,
    lm_head: DenseMat,
    logits_va: u64,
    fc: DenseMat,
    enc_output_norm: u64,
    output_norm: u64,
    selector_hidden: DenseMat,
    cos_va: u64,
    sin_va: u64,
    layers: Vec<DfLayerGpu>,
    kv_slab_va: u64,
    kv_slab_bytes: usize,
    pub(crate) kv_len: usize,
    pub(crate) kv_next_pos: usize,
    // VRAM activation scratch + dynamic QMD chain buffer.
    hid_a: u64,
    norm_va: u64,
    conv_va: u64,
    dyn_va: u64,
    q_va: u64,
    k_va: u64,
    v_va: u64,
    ffn_gu_va: u64,
    act_qs: u64,
    act_ds: u64,
    act_dsum: u64,
    part_ids_va: u64,
    part_vals_va: u64,
    graph_vram_va: u64,
    graph_sys_va: u64,
    graph_sys_pa: u64,
    inj_cached_bt: usize,
    inj_last: usize,
    inj_tap_off: usize,
    inj_pos_offs: Vec<usize>,
    dft_cached_nd: usize,
    dft_last: usize,
    dft_pos_offs: Vec<usize>,
    dft_win_offs: Vec<usize>,
    patch_copies: Vec<(u64, u64, usize)>,
    // Coherent sysmem handoff cluster (emb + gates + top-16 candidates).
    emb_sys_va: u64,
    emb_sys_pa: u64,
    gates_sys_va: u64,
    gates_sys_pa: u64,
    cand_ids_sys_va: u64,
    cand_ids_sys_pa: u64,
    cand_vals_sys_va: u64,
    cand_vals_sys_pa: u64,
    // Reusable CPU buffers for selector walk.
    cand_ids_host: Vec<u32>,
    cand_vals_host: Vec<f32>,
    gates_host: Vec<f32>,
    // Counters.
    pub(crate) inject_ns: u64,
    pub(crate) draft_ns: u64,
    pub(crate) draft_calls: u64,
}

impl NvGpuDFlash2 {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_load(
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
        lm_head: DenseMat,
        logits_va: u64,
        max_seq_len: usize,
        df_q4: bool,
        stg: &mut UploadStage,
        quant_q8: u64,
        mm_q8_b: u64,
        mm_q4_b: u64,
        rmsnorm_q_b: u64,
        swiglu_ilv_q: u64,
        f32_add_b: u64,
    ) -> Option<Self> {
        let (bytes, filename) = load_or_reuse_drafter_bytes()?;
        let gguf = match GgufFile::parse(bytes) {
            Ok(g) => g,
            Err(e) => {
                kprintln!("[nvgpu-dflash2] GGUF parse failed: {}", e);
                return None;
            }
        };
        let dm = match DFlash2Model::from_gguf(&gguf) {
            Ok(m) => m,
            Err(e) => {
                kprintln!("[nvgpu-dflash2] model parse failed: {}", e);
                return None;
            }
        };
        let c = &dm.config;
        if c.embed_dim != target.config.embed_dim
            || c.n_heads != 16
            || c.n_kv_heads != 2
            || c.head_dim != 128
            || c.rope_dim != 128
            || c.conv_kernel != 2
            || c.conv_group != 16
            || c.selector_top_k != 16
            || c.block_size < 2
            || c.block_size > MAX_BLOCK
            || c.target_layers.len() != 5
            || c.vocab_size != target.config.vocab_size
        {
            kprintln!(
                "[nvgpu-dflash2] incompatible dims in '{}' (dim={}, heads={}/{}, hd={}, bs={}, taps={})",
                filename,
                c.embed_dim,
                c.n_heads,
                c.n_kv_heads,
                c.head_dim,
                c.block_size,
                c.target_layers.len()
            );
            return None;
        }

        let dim = c.embed_dim;
        let ff = c.ff_dim;
        let enc_dim = c.target_layers.len() * dim;
        let win_cap = c.sliding_window.max(64);
        let rope_half = c.rope_dim / 2; // 64
        let rope_elems = max_seq_len * rope_half;

        let mut w_bytes: u64 = 0;
        w_bytes += f32_aligned(rope_elems) * 2;
        w_bytes += dense_aligned(as_q4(dm.fc), df_q4)
            + f32_aligned(dm.enc_output_norm.len())
            + f32_aligned(dm.output_norm.len())
            + dense_aligned(as_q4(dm.selector_hidden), false);
        for l in &dm.layers {
            w_bytes += f32_aligned(l.attn_norm.len())
                + f32_aligned(l.attn_conv_base.len())
                + dense_aligned(as_q4(l.attn_conv_proj), false)
                + dense_aligned(as_q4(l.wq), df_q4)
                + dense_aligned(as_q4(l.wk), df_q4)
                + dense_aligned(as_q4(l.wv), df_q4)
                + dense_aligned(as_q4(l.wo), df_q4)
                + f32_aligned(l.q_norm.len())
                + f32_aligned(l.k_norm.len())
                + f32_aligned(l.ffn_norm.len())
                + f32_aligned(l.ffn_conv_base.len())
                + dense_aligned(as_q4(l.ffn_conv_proj), false)
                + dense_aligned(as_q4(l.ffn_gate), df_q4)
                + dense_aligned(as_q4(l.ffn_up), df_q4)
                + dense_aligned(as_q4(l.ffn_down), df_q4);
        }
        w_bytes += 1 << 20;

        let kv_layer_bytes = (win_cap * c.n_kv_heads * c.head_dim * 2) as u64;
        let kv_total = (c.n_layers as u64) * 2 * kv_layer_bytes;
        let need_mib = ((w_bytes + kv_total + (4 << 20)) >> 20) + 64;
        if st.vram_free_mib() < need_mib {
            kprintln!(
                "[nvgpu-dflash2] skipped: needs {} MiB headroom, {} MiB free",
                need_mib,
                st.vram_free_mib()
            );
            return None;
        }

        let t0 = cpu::now_nanos();
        let before_mib = st.vram_used_mib();
        let res: Result<Self, String> = (|| {
            let c = &dm.config;
            let k = DfKernels {
                quant_q8,
                mm_q8_b,
                mm_q4_b,
                rmsnorm_q_b,
                swiglu_ilv_q,
                conv: st.upload_kernel_blob(&qk2::K_Q4_DFLASH2_CONV)?,
                qk_rope_kv: st.upload_kernel_blob(&qkb::K_Q4_DFLASH2_QK_NORM_ROPE_KV)?,
                attn_f16: st.upload_kernel_blob(&qk2::K_Q4_DFLASH2_ATTN_F16)?,
                f32_add_b,
                topk1: st.upload_kernel_blob(&qk2::K_Q4_TOPK16_STAGE1)?,
                topk2: st.upload_kernel_blob(&qk2::K_Q4_TOPK16_STAGE2)?,
            };

            let mut w_slab = VramSlab::new(st, w_bytes)?;
            let (kv_slab_va, _) = st.alloc_vram_mapped(kv_total, 2 << 20)?;
            let mut scr = VramSlab::new(st, 2 << 20)?;
            st.flush_tlb();
            st.zero_vram_range(kv_slab_va, kv_total as usize)?;

            // Exact f64 NeoX RoPE table (theta=1e7, head_dim=128 -> 64 pairs) for zero long-ctx drift.
            let mut inv_freq = vec![0.0f64; rope_half];
            let base_f64 = c.rope_base as f64;
            for i in 0..rope_half {
                inv_freq[i] = 1.0 / f64_pow(base_f64, (2 * i) as f64 / (c.rope_dim as f64));
            }
            let mut cos_tbl = vec![0.0f32; rope_elems];
            let mut sin_tbl = vec![0.0f32; rope_elems];
            for pos in 0..max_seq_len {
                let pf = pos as f64;
                let row = pos * rope_half;
                for i in 0..rope_half {
                    let (sv, cv) = f64_sin_cos(pf * inv_freq[i]);
                    cos_tbl[row + i] = cv as f32;
                    sin_tbl[row + i] = sv as f32;
                }
            }
            let cos_va = upload_f32(st, &mut w_slab, &cos_tbl)?;
            let sin_va = upload_f32(st, &mut w_slab, &sin_tbl)?;
            drop(cos_tbl);
            drop(sin_tbl);

            let fc = upload_dense_mat(st, &mut w_slab, as_q4(dm.fc), df_q4, stg)?;
            let enc_output_norm = upload_f32(st, &mut w_slab, dm.enc_output_norm)?;
            let output_norm = upload_f32(st, &mut w_slab, dm.output_norm)?;
            let selector_hidden =
                upload_dense_mat(st, &mut w_slab, as_q4(dm.selector_hidden), false, stg)?;

            let mut layers = Vec::with_capacity(c.n_layers);
            for (il, l) in dm.layers.iter().enumerate() {
                let kb = kv_slab_va + (il as u64) * 2 * kv_layer_bytes;
                layers.push(DfLayerGpu {
                    attn_norm: upload_f32(st, &mut w_slab, l.attn_norm)?,
                    attn_conv_base: upload_f32(st, &mut w_slab, l.attn_conv_base)?,
                    attn_conv_proj: upload_dense_mat(
                        st,
                        &mut w_slab,
                        as_q4(l.attn_conv_proj),
                        false,
                        stg,
                    )?,
                    wq: upload_dense_mat(st, &mut w_slab, as_q4(l.wq), df_q4, stg)?,
                    wk: upload_dense_mat(st, &mut w_slab, as_q4(l.wk), df_q4, stg)?,
                    wv: upload_dense_mat(st, &mut w_slab, as_q4(l.wv), df_q4, stg)?,
                    wo: upload_dense_mat(st, &mut w_slab, as_q4(l.wo), df_q4, stg)?,
                    q_norm: upload_f32(st, &mut w_slab, l.q_norm)?,
                    k_norm: upload_f32(st, &mut w_slab, l.k_norm)?,
                    ffn_norm: upload_f32(st, &mut w_slab, l.ffn_norm)?,
                    ffn_conv_base: upload_f32(st, &mut w_slab, l.ffn_conv_base)?,
                    ffn_conv_proj: upload_dense_mat(
                        st,
                        &mut w_slab,
                        as_q4(l.ffn_conv_proj),
                        false,
                        stg,
                    )?,
                    ffn_gu: upload_dense_pair(
                        st,
                        &mut w_slab,
                        as_q4(l.ffn_gate),
                        as_q4(l.ffn_up),
                        df_q4,
                        stg,
                    )?,
                    ffn_down: upload_dense_mat(st, &mut w_slab, as_q4(l.ffn_down), df_q4, stg)?,
                    kc_ring: kb,
                    vc_ring: kb + kv_layer_bytes,
                });
            }

            let hid_a = scr.alloc((MAX_BLOCK * dim * 4) as u64, 256)?;
            let norm_va = scr.alloc((MAX_BLOCK * dim * 4) as u64, 256)?;
            let conv_va = scr.alloc((MAX_BLOCK * dim * 4) as u64, 256)?;
            let dyn_va = scr.alloc((MAX_BLOCK * 512 * 4) as u64, 256)?;
            let q_va = scr.alloc((MAX_BLOCK * dim * 4) as u64, 256)?;
            let k_va = scr.alloc((MAX_BLOCK * 256 * 4) as u64, 256)?;
            let v_va = scr.alloc((MAX_BLOCK * 256 * 4) as u64, 256)?;
            let ffn_gu_va = scr.alloc((MAX_BLOCK * 2 * ff * 4) as u64, 256)?;
            let max_cols = enc_dim.max(ff).max(dim);
            let act_qs = scr.alloc((MAX_BLOCK * max_cols) as u64, 256)?;
            let act_ds = scr.alloc(((MAX_BLOCK * max_cols / 32) * 4) as u64, 256)?;
            let act_dsum = scr.alloc(((MAX_BLOCK * max_cols / 32) * 4) as u64, 256)?;
            let part_ids_va = scr.alloc((MAX_BLOCK * (TOPK_CHUNKS as usize) * 16 * 4) as u64, 256)?;
            let part_vals_va =
                scr.alloc((MAX_BLOCK * (TOPK_CHUNKS as usize) * 16 * 4) as u64, 256)?;
            let graph_cap = INJ_CAP + DFT_CAP;
            let graph_bytes = graph_cap * SLOT_STRIDE;
            let graph_vram_va = scr.alloc(graph_bytes as u64, 256)?;
            let (graph_sys_va, graph_sys_pa) = st.alloc_sysmem_mapped(graph_bytes as u64, 4096)?;

            // 80 KiB coherent sysmem cluster: emb (64K) + gates (8K) + cand_ids (1K) + cand_vals (1K).
            let (sys_va, sys_pa) = st.alloc_sysmem_mapped(81920, 4096)?;
            let emb_sys_va = sys_va;
            let emb_sys_pa = sys_pa;
            let gates_sys_va = sys_va + 65536;
            let gates_sys_pa = sys_pa + 65536;
            let cand_ids_sys_va = sys_va + 73728;
            let cand_ids_sys_pa = sys_pa + 73728;
            let cand_vals_sys_va = sys_va + 75776;
            let cand_vals_sys_pa = sys_pa + 75776;

            let mut mask_embd = vec![0.0f32; dim];
            target.lookup_token_embd(c.mask_token_id, &mut mask_embd);

            let vram_mib = st.vram_used_mib().saturating_sub(before_mib);
            let target_layers = c.target_layers.clone();
            let max_draft = c.block_size - 1;
            let rank = c.selector_rank;
            let top_k = c.selector_top_k;
            let vocab_size = c.vocab_size;
            let causal = if c.causal { 1 } else { 0 };
            let eps = c.rms_eps;
            let attn_scale = 0.08838834764831845f32; // 1 / sqrt(128)
            Ok(Self {
                filename: filename.clone(),
                target_layers,
                win_cap,
                max_draft,
                vram_mib,
                is_q4: fc.is_q4,
                model: dm,
                mask_embd,
                embed_dim: dim,
                ff_dim: ff,
                enc_dim,
                rank,
                top_k,
                vocab_size,
                causal,
                eps,
                attn_scale,
                k,
                lm_head,
                logits_va,
                fc,
                enc_output_norm,
                output_norm,
                selector_hidden,
                cos_va,
                sin_va,
                layers,
                kv_slab_va,
                kv_slab_bytes: kv_total as usize,
                kv_len: 0,
                kv_next_pos: 0,
                hid_a,
                norm_va,
                conv_va,
                dyn_va,
                q_va,
                k_va,
                v_va,
                ffn_gu_va,
                act_qs,
                act_ds,
                act_dsum,
                part_ids_va,
                part_vals_va,
                graph_vram_va,
                graph_sys_va,
                graph_sys_pa,
                inj_cached_bt: 0,
                inj_last: 0,
                inj_tap_off: 0,
                inj_pos_offs: Vec::with_capacity(8),
                dft_cached_nd: 0,
                dft_last: 0,
                dft_pos_offs: Vec::with_capacity(8),
                dft_win_offs: Vec::with_capacity(8),
                patch_copies: Vec::with_capacity(16),
                emb_sys_va,
                emb_sys_pa,
                gates_sys_va,
                gates_sys_pa,
                cand_ids_sys_va,
                cand_ids_sys_pa,
                cand_vals_sys_va,
                cand_vals_sys_pa,
                cand_ids_host: vec![0u32; MAX_BLOCK * top_k],
                cand_vals_host: vec![0.0f32; MAX_BLOCK * top_k],
                gates_host: vec![0.0f32; MAX_BLOCK * rank],
                inject_ns: 0,
                draft_ns: 0,
                draft_calls: 0,
            })
        })();

        match res {
            Ok(df) => {
                let ms = (cpu::now_nanos() - t0) / 1_000_000;
                kprintln!(
                    "[nvgpu-dflash2] READY '{}' in {}ms: {}L {} taps={:?} swa={} bs={} causal={} mask={} ({} MiB VRAM, selector in RAM)",
                    df.filename,
                    ms,
                    df.layers.len(),
                    if df.is_q4 { "Q4_0" } else { "Q8_0" },
                    df.target_layers,
                    df.win_cap,
                    df.max_draft + 1,
                    df.causal != 0,
                    df.model.config.mask_token_id,
                    df.vram_mib,
                );
                Some(df)
            }
            Err(e) => {
                kprintln!("[nvgpu-dflash2] upload failed: {}", e);
                None
            }
        }
    }

    pub(crate) fn reset_state(&mut self, st: &mut ComputeState) -> Result<(), String> {
        self.kv_len = 0;
        self.kv_next_pos = 0;
        st.zero_vram_range(self.kv_slab_va, self.kv_slab_bytes)
    }

    pub(crate) fn reset_prof(&mut self) {
        self.inject_ns = 0;
        self.draft_ns = 0;
        self.draft_calls = 0;
    }

    #[inline]
    fn push_dense(&self, cb: &mut ChainBuilder, mat: DenseMat, out: u64, rows: u32, cols: u32, bt: u32) {
        if mat.is_q4 {
            let mut p = [0u8; 60];
            wr64(&mut p, 0, mat.qs);
            wr64(&mut p, 8, mat.ds);
            wr64(&mut p, 16, self.act_qs);
            wr64(&mut p, 24, self.act_ds);
            wr64(&mut p, 32, self.act_dsum);
            wr64(&mut p, 40, out);
            wr32(&mut p, 48, rows);
            wr32(&mut p, 52, cols);
            wr32(&mut p, 56, bt);
            let gx = if bt == 1 { rows.div_ceil(8) } else { rows.div_ceil(32) };
            cb.push(&qk2::K_MATMUL_Q4_0_DP4A_B, self.k.mm_q4_b, gx, 128, &p);
        } else {
            let mut p = [0u8; 52];
            wr64(&mut p, 0, mat.qs);
            wr64(&mut p, 8, mat.ds);
            wr64(&mut p, 16, self.act_qs);
            wr64(&mut p, 24, self.act_ds);
            wr64(&mut p, 32, out);
            wr32(&mut p, 40, rows);
            wr32(&mut p, 44, cols);
            wr32(&mut p, 48, bt);
            let gx = if bt == 1 { rows.div_ceil(8) } else { rows.div_ceil(16) };
            cb.push(&qk2::K_MATMUL_Q8_0_DP4A_B, self.k.mm_q8_b, gx, 128, &p);
        }
    }

    #[inline]
    fn push_quant(&self, cb: &mut ChainBuilder, src: u64, need_dsum: bool, nblk: u32) {
        let mut p = [0u8; 36];
        wr64(&mut p, 0, src);
        wr64(&mut p, 8, self.act_qs);
        wr64(&mut p, 16, self.act_ds);
        wr64(&mut p, 24, if need_dsum { self.act_dsum } else { 0 });
        wr32(&mut p, 32, nblk);
        cb.push(&qk2::K_Q4_QUANT_Q8_0_ROWS, self.k.quant_q8, nblk.div_ceil(4), 128, &p);
    }

    #[inline]
    fn push_rmsnorm_q(
        &self,
        cb: &mut ChainBuilder,
        src: u64,
        w: u64,
        of32: u64,
        dsum: u64,
        dim: u32,
        bt: u32,
    ) {
        let mut p = [0u8; 60];
        wr64(&mut p, 0, src);
        wr64(&mut p, 8, w);
        wr64(&mut p, 16, of32);
        wr64(&mut p, 24, self.act_qs);
        wr64(&mut p, 32, self.act_ds);
        wr64(&mut p, 40, dsum);
        wr32(&mut p, 48, dim);
        wr32(&mut p, 52, bt);
        wrf32(&mut p, 56, self.eps);
        cb.push(&qkb::K_Q4_RMSNORM_QUANT_B, self.k.rmsnorm_q_b, bt, 256, &p);
    }

    #[inline]
    fn push_conv(&self, cb: &mut ChainBuilder, hid: u64, base: u64, out: u64, bs: u32, side: u32) {
        let dim = self.embed_dim as u32;
        let mut p = [0u8; 44];
        wr64(&mut p, 0, hid);
        wr64(&mut p, 8, self.dyn_va);
        wr64(&mut p, 16, base);
        wr64(&mut p, 24, out);
        wr32(&mut p, 32, dim);
        wr32(&mut p, 36, bs);
        wr32(&mut p, 40, side);
        cb.push(&qk2::K_Q4_DFLASH2_CONV, self.k.conv, (dim * bs).div_ceil(128), 128, &p);
    }

    /// Encodes `n_tok` (`1..=8`) target `attn_mix.cur` tap rows (`[n_tok, 10240]` f32 at `tap_va`)
    /// through `fc -> enc.output_norm -> per-layer wk/wv -> k_norm -> NeoX RoPE` into the F16 ring KV.
    pub(crate) fn inject(
        &mut self,
        st: &mut ComputeState,
        tap_va: u64,
        pos0: usize,
        n_tok: usize,
    ) -> Result<(), String> {
        if n_tok == 0 || n_tok > MAX_BLOCK {
            return Ok(());
        }
        let t0 = cpu::now_nanos();
        if pos0 != self.kv_next_pos {
            self.kv_len = 0;
        }
        let bt = n_tok as u32;
        let dim = self.embed_dim as u32;
        let enc = self.enc_dim as u32;
        let (sva, target) = st.next_compute_sem();
        let iv = self.graph_vram_va;
        let isv = self.graph_sys_va;
        let isp = self.graph_sys_pa;
        if self.inj_cached_bt != n_tok {
            self.inj_pos_offs.clear();
            let mut cb = ChainBuilder {
                base_va: iv,
                base_pa: isp,
                count: 0,
                cap: INJ_CAP,
                chain_open: false,
            };
            self.push_quant(&mut cb, tap_va, bt == 1 && self.fc.is_q4, bt * (enc / 32));
            self.inj_tap_off = cb.param_off(0, 0);
            self.push_dense(&mut cb, self.fc, self.hid_a, dim, enc, bt);
            let kv_dsum = if bt == 1 && self.layers.first().is_some_and(|l| l.wk.is_q4 || l.wv.is_q4) {
                self.act_dsum
            } else {
                0
            };
            self.push_rmsnorm_q(&mut cb, self.hid_a, self.enc_output_norm, 0, kv_dsum, dim, bt);
            for l in &self.layers {
                self.push_dense(&mut cb, l.wk, self.k_va, 256, dim, bt);
                self.push_dense(&mut cb, l.wv, self.v_va, 256, dim, bt);
                let mut rp = [0u8; 92];
                wr64(&mut rp, 0, 0);
                wr64(&mut rp, 8, self.k_va);
                wr64(&mut rp, 16, self.v_va);
                wr64(&mut rp, 24, 0);
                wr64(&mut rp, 32, l.k_norm);
                wr64(&mut rp, 40, l.kc_ring);
                wr64(&mut rp, 48, l.vc_ring);
                wr64(&mut rp, 56, self.cos_va);
                wr64(&mut rp, 64, self.sin_va);
                wr32(&mut rp, 72, pos0 as u32);
                wr32(&mut rp, 76, self.win_cap as u32);
                wr32(&mut rp, 80, bt);
                wr32(&mut rp, 84, 1);
                wrf32(&mut rp, 88, self.eps);
                let sl = cb.push(
                    &qkb::K_Q4_DFLASH2_QK_NORM_ROPE_KV,
                    self.k.qk_rope_kv,
                    bt * 2,
                    128,
                    &rp,
                );
                self.inj_pos_offs.push(cb.param_off(sl, 72));
            }
            let last = cb.end_segment();
            self.inj_last = last;
            patch_qmd_raw(isp + (last * SLOT_STRIDE) as u64, |q| {
                q.set_release0(sva, target);
            });
            let gbytes = cb.count * SLOT_STRIDE;
            flush_dma_pub(isp, gbytes);
            st.dma_copy_sync(iv, isv, gbytes)?;
            self.inj_cached_bt = n_tok;
        } else {
            let pc = &mut self.patch_copies;
            pc.clear();
            unsafe { write_volatile((isp + self.inj_tap_off as u64) as *mut u64, tap_va) };
            record_patch(pc, iv, isv, isp, self.inj_tap_off, 8);
            let pos_u = pos0 as u32;
            for &off in &self.inj_pos_offs {
                unsafe { write_volatile((isp + off as u64) as *mut u32, pos_u) };
                record_patch(pc, iv, isv, isp, off, 4);
            }
            let soff = self.inj_last * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
            unsafe { write_volatile((isp + soff as u64) as *mut u32, target) };
            record_patch(pc, iv, isv, isp, soff, 4);
            st.dma_copy_batch_sync(pc)?;
        }
        st.submit_qmd_chain_sync(iv, target, 4000, "df2_inject")?;

        self.kv_len = (self.kv_len + n_tok).min(self.win_cap);
        self.kv_next_pos = pos0 + n_tok;
        self.inject_ns += cpu::now_nanos().saturating_sub(t0);
        Ok(())
    }

    /// Runs the 5-layer DFlash2 block-diffusion drafter on `[anchor_tok, MASK * n_draft]` at
    /// positions `pos0..=pos0+n_draft`, computes top-16 candidates via target `lm_head`, and
    /// performs the low-rank CPU selector walk with optional `p_min` early truncation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft(
        &mut self,
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
        anchor_tok: u32,
        pos0: usize,
        n_draft: usize,
        p_min: f32,
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        out_tokens.clear();
        let n_draft = n_draft.min(self.max_draft);
        if n_draft == 0 || pos0 != self.kv_next_pos {
            return Ok(());
        }
        let t0 = cpu::now_nanos();
        let bs = n_draft + 1;
        let bs_u = bs as u32;
        let nd_u = n_draft as u32;
        let dim = self.embed_dim;
        let dim_u = dim as u32;
        let ff_u = self.ff_dim as u32;

        // Fill [anchor, MASK, ..., MASK] embeddings in coherent sysmem and DMA into VRAM hid_a.
        let emb_dst = unsafe { core::slice::from_raw_parts_mut(self.emb_sys_pa as *mut f32, bs * dim) };
        target.lookup_token_embd(anchor_tok, &mut emb_dst[..dim]);
        for t in 1..bs {
            emb_dst[t * dim..(t + 1) * dim].copy_from_slice(&self.mask_embd);
        }
        let emb_bytes = bs * dim * 4;
        flush_dma_pub(self.emb_sys_pa, emb_bytes);

        let win_len = self.kv_len.min(self.win_cap);
        let win_start = (self.kv_next_pos.saturating_sub(win_len)) % self.win_cap;

        let (sva, sem_t) = st.next_compute_sem();
        let dft_off = (DFT_BASE * SLOT_STRIDE) as u64;
        let dv = self.graph_vram_va + dft_off;
        let dsv = self.graph_sys_va + dft_off;
        let dsp = self.graph_sys_pa + dft_off;
        if self.dft_cached_nd != n_draft {
            self.dft_pos_offs.clear();
            self.dft_win_offs.clear();
            let mut cb = ChainBuilder {
                base_va: dv,
                base_pa: dsp,
                count: 0,
                cap: DFT_CAP,
                chain_open: false,
            };

            for l in &self.layers {
                // Attention block (bs_u = n_draft + 1 >= 2 uses IMMA without dsum)
                self.push_rmsnorm_q(&mut cb, self.hid_a, l.attn_norm, self.norm_va, 0, dim_u, bs_u);
                self.push_dense(&mut cb, l.attn_conv_proj, self.dyn_va, 512, dim_u, bs_u);
                self.push_conv(&mut cb, self.norm_va, l.attn_conv_base, self.conv_va, bs_u, 0);
                self.push_quant(&mut cb, self.conv_va, false, bs_u * (dim_u / 32));
                self.push_dense(&mut cb, l.wq, self.q_va, dim_u, dim_u, bs_u);
                self.push_dense(&mut cb, l.wk, self.k_va, 256, dim_u, bs_u);
                self.push_dense(&mut cb, l.wv, self.v_va, 256, dim_u, bs_u);

                let mut rp = [0u8; 92];
                wr64(&mut rp, 0, self.q_va);
                wr64(&mut rp, 8, self.k_va);
                wr64(&mut rp, 16, self.v_va);
                wr64(&mut rp, 24, l.q_norm);
                wr64(&mut rp, 32, l.k_norm);
                wr64(&mut rp, 40, 0);
                wr64(&mut rp, 48, 0);
                wr64(&mut rp, 56, self.cos_va);
                wr64(&mut rp, 64, self.sin_va);
                wr32(&mut rp, 72, pos0 as u32);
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
                self.dft_pos_offs.push(cb.param_off(sl_rp, 72));

                let mut ap = [0u8; 72];
                wr64(&mut ap, 0, self.q_va);
                wr64(&mut ap, 8, l.kc_ring);
                wr64(&mut ap, 16, l.vc_ring);
                wr64(&mut ap, 24, self.k_va);
                wr64(&mut ap, 32, self.v_va);
                wr64(&mut ap, 40, self.norm_va);
                wr32(&mut ap, 48, win_start as u32);
                wr32(&mut ap, 52, win_len as u32);
                wr32(&mut ap, 56, self.win_cap as u32);
                wr32(&mut ap, 60, bs_u);
                wr32(&mut ap, 64, self.causal);
                wrf32(&mut ap, 68, self.attn_scale);
                let sl_ap = cb.push(
                    &qk2::K_Q4_DFLASH2_ATTN_F16,
                    self.k.attn_f16,
                    bs_u * 16,
                    256,
                    &ap,
                );
                self.dft_win_offs.push(cb.param_off(sl_ap, 48));

                self.push_quant(&mut cb, self.norm_va, false, bs_u * (dim_u / 32));
                self.push_dense(&mut cb, l.wo, self.conv_va, dim_u, dim_u, bs_u);
                self.push_conv(&mut cb, self.conv_va, l.attn_conv_base, self.norm_va, bs_u, 1);
                let mut ad = [0u8; 20];
                wr64(&mut ad, 0, self.hid_a);
                wr64(&mut ad, 8, self.norm_va);
                wr32(&mut ad, 16, bs_u * dim_u);
                cb.push(&qk2::K_Q4_F32_ADD_B, self.k.f32_add_b, (bs_u * dim_u).div_ceil(128), 128, &ad);

                // FFN block (fused [gate; up] + interleaved SwiGLU quant)
                self.push_rmsnorm_q(&mut cb, self.hid_a, l.ffn_norm, self.norm_va, 0, dim_u, bs_u);
                self.push_dense(&mut cb, l.ffn_conv_proj, self.dyn_va, 512, dim_u, bs_u);
                self.push_conv(&mut cb, self.norm_va, l.ffn_conv_base, self.conv_va, bs_u, 0);
                self.push_quant(&mut cb, self.conv_va, false, bs_u * (dim_u / 32));
                self.push_dense(&mut cb, l.ffn_gu, self.ffn_gu_va, ff_u * 2, dim_u, bs_u);
                let nb_ff = bs_u * (ff_u / 32);
                let mut sp = [0u8; 40];
                wr64(&mut sp, 0, self.ffn_gu_va);
                wr64(&mut sp, 8, self.act_qs);
                wr64(&mut sp, 16, self.act_ds);
                wr64(&mut sp, 24, 0);
                wr32(&mut sp, 32, ff_u);
                wr32(&mut sp, 36, bs_u);
                cb.push(&qk2::K_Q4_SWIGLU_INTERLEAVED_QUANT, self.k.swiglu_ilv_q, nb_ff.div_ceil(4), 128, &sp);
                self.push_dense(&mut cb, l.ffn_down, self.conv_va, dim_u, ff_u, bs_u);
                self.push_conv(&mut cb, self.conv_va, l.ffn_conv_base, self.norm_va, bs_u, 1);
                cb.push(&qk2::K_Q4_F32_ADD_B, self.k.f32_add_b, (bs_u * dim_u).div_ceil(128), 128, &ad);
            }

            // Tail: only mask rows 1..=n_draft (anchor row 0 is unused by DFlash2 selector!).
            let src_tail = self.hid_a + (dim * 4) as u64;
            let dsum_va = if nd_u == 1 && self.lm_head.is_q4 { self.act_dsum } else { 0 };
            self.push_rmsnorm_q(&mut cb, src_tail, self.output_norm, 0, dsum_va, dim_u, nd_u);
            self.push_dense(&mut cb, self.selector_hidden, self.gates_sys_va, self.rank as u32, dim_u, nd_u);

            let vocab_u = self.vocab_size as u32;
            self.push_dense(&mut cb, self.lm_head, self.logits_va, vocab_u, dim_u, nd_u);

            let mut t1 = [0u8; 32];
            wr64(&mut t1, 0, self.logits_va);
            wr64(&mut t1, 8, self.part_ids_va);
            wr64(&mut t1, 16, self.part_vals_va);
            wr32(&mut t1, 24, vocab_u);
            wr32(&mut t1, 28, TOPK_CHUNKS);
            cb.push(&qk2::K_Q4_TOPK16_STAGE1, self.k.topk1, nd_u * TOPK_CHUNKS, 256, &t1);

            let mut t2 = [0u8; 36];
            wr64(&mut t2, 0, self.part_ids_va);
            wr64(&mut t2, 8, self.part_vals_va);
            wr64(&mut t2, 16, self.cand_ids_sys_va);
            wr64(&mut t2, 24, self.cand_vals_sys_va);
            wr32(&mut t2, 32, TOPK_CHUNKS * 16);
            cb.push(&qk2::K_Q4_TOPK16_STAGE2, self.k.topk2, nd_u, 32, &t2);

            let last = cb.end_segment();
            self.dft_last = last;
            patch_qmd_raw(dsp + (last * SLOT_STRIDE) as u64, |q| {
                q.set_release0(sva, sem_t);
            });
            let gbytes = cb.count * SLOT_STRIDE;
            flush_dma_pub(dsp, gbytes);
            st.dma_copy_batch_sync(&[
                (self.hid_a, self.emb_sys_va, emb_bytes),
                (dv, dsv, gbytes),
            ])?;
            self.dft_cached_nd = n_draft;
        } else {
            let pc = &mut self.patch_copies;
            pc.clear();
            pc.push((self.hid_a, self.emb_sys_va, emb_bytes));
            let pos_u = pos0 as u32;
            for &off in &self.dft_pos_offs {
                unsafe { write_volatile((dsp + off as u64) as *mut u32, pos_u) };
                record_patch(pc, dv, dsv, dsp, off, 4);
            }
            let ws_u = win_start as u32;
            let wl_u = win_len as u32;
            for &off in &self.dft_win_offs {
                unsafe {
                    let p = (dsp + off as u64) as *mut u32;
                    write_volatile(p, ws_u);
                    write_volatile(p.add(1), wl_u);
                }
                record_patch(pc, dv, dsv, dsp, off, 8);
            }
            let soff = self.dft_last * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
            unsafe { write_volatile((dsp + soff as u64) as *mut u32, sem_t) };
            record_patch(pc, dv, dsv, dsp, soff, 4);
            st.dma_copy_batch_sync(pc)?;
        }
        st.submit_qmd_chain_sync(dv, sem_t, 4000, "df2_draft")?;

        fence(Ordering::Acquire);
        let nc = n_draft * self.top_k;
        let ng = n_draft * self.rank;
        unsafe {
            for i in 0..nc {
                self.cand_ids_host[i] = read_volatile((self.cand_ids_sys_pa as *const u32).add(i));
                self.cand_vals_host[i] = read_volatile((self.cand_vals_sys_pa as *const f32).add(i));
            }
            for i in 0..ng {
                self.gates_host[i] = read_volatile((self.gates_sys_pa as *const f32).add(i));
            }
        }
        self.model.select_greedy_draft(
            anchor_tok,
            n_draft,
            &self.cand_ids_host[..nc],
            &self.cand_vals_host[..nc],
            &self.gates_host[..ng],
            p_min,
            out_tokens,
        );
        self.draft_ns += cpu::now_nanos().saturating_sub(t0);
        self.draft_calls += 1;
        Ok(())
    }
}
