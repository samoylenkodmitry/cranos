//! Hybrid bare-metal TU106M (RTX 2070) + Ryzen CPU inference engine for `Qwen4-35B-A3B` (`qwen4exp`).
//!
//! Layout on an 8 GiB RTX 2070 Mobile (`~7,898 MiB` free GDDR6 @ `338 GB/s`):
//! - ALL 40 layers' always-active weights (`Q8_0` repacked, `F32`, `BF16`) + `output.weight` `lm_head`
//!   + `output_hc_down/up` packed inside one 2 MiB-huge-page VRAM slab (`~2,438 MiB`, zero alignment waste).
//! - All DeltaNet recurrent/conv states, PLE dilated conv history, and QSA F16 KV + indexer pools in VRAM (`~228 MiB`).
//! - Up to **12 contiguous pure-`Q4_K` routed-expert layers** (`432 MiB` each, native 16B-aligned GGML blocks
//!   with zero repacking!) resident in VRAM and executed as one unbroken hardware-chained QMD pipeline.
//! - Remaining routed-expert layers stay in the 64 GiB RAM arena and run via AVX2 `ParallelRunner`
//!   **concurrently overlapped** with the GPU executing the layer's shared expert (`ffn_*_shexp`).
//! - `token_embd.weight` (`515 MiB`) and `per_layer_token_embd.weight` (`13.4 GiB Q5_0`) stay in RAM arena
//!   (only `8 KiB` + `1,408 B` read per token).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, Ordering, fence};

use cranos_llm::{
    GgmlType, ParallelRunner, Qwen4ExpModel, Qwen4Mat, Qwen4Mixer, Qwen4MoeScratch,
};

use crate::cpu;
use crate::kprintln;
use crate::nvgpu::flush_dma_pub;
use crate::nvgpu_exec::{self, ComputeState, QmdV203, init_cbuf0_header};
use crate::nvgpu_kernels::{self, NvKernelBlob};
use crate::nvgpu_qwen4_kernels as qk;

const SLOT_STRIDE: usize = 768; // 256B QMDV02_03 + 512B cbuf0
const HC_COUNT: usize = 4;

#[derive(Clone, Copy)]
struct Q8Mat {
    qs: u64,
    ds: u64,
}

#[derive(Clone, Copy)]
struct Q4Kernels {
    init_hc: u64,
    mv_q8_k8: u64,
    mv_f32: u64,
    mv_bf16: u64,
    mv_q4k_gu: u64,
    mv_q4k_dn: u64,
    hc_norm_q: u64,
    scale_silu_q: u64,
    hc_pre_mix_q: u64,
    hc_combine: u64,
    ple_conv: u64,
    gdn_conv: u64,
    gdn_l2: u64,
    gdn_step: u64,
    qsa_norm_rope: u64,
    qsa_attn: u64,
    idx_pool_upd: u64,
    idx_score: u64,
    router_top8: u64,
}

impl Q4Kernels {
    fn upload(st: &mut ComputeState) -> Result<Self, String> {
        Ok(Self {
            init_hc: st.upload_kernel_blob(&qk::K_Q4_INIT_HC)?,
            mv_q8_k8: st.upload_kernel_blob(&qk::K_MATVEC_Q8_0_DP4A_K8)?,
            mv_f32: st.upload_kernel_blob(&qk::K_MATVEC_F32)?,
            mv_bf16: st.upload_kernel_blob(&qk::K_MATVEC_BF16)?,
            mv_q4k_gu: st.upload_kernel_blob(&qk::K_MATVEC_Q4_K_MOE_GU)?,
            mv_q4k_dn: st.upload_kernel_blob(&qk::K_MATVEC_Q4_K_MOE_DOWN_SUM)?,
            hc_norm_q: st.upload_kernel_blob(&qk::K_Q4_HC_NORM_QUANT)?,
            scale_silu_q: st.upload_kernel_blob(&qk::K_Q4_SCALE_SILU_QUANT)?,
            hc_pre_mix_q: st.upload_kernel_blob(&qk::K_Q4_HC_PRE_MIX_QUANT)?,
            hc_combine: st.upload_kernel_blob(&qk::K_Q4_HC_COMBINE)?,
            ple_conv: st.upload_kernel_blob(&qk::K_Q4_PLE_GATE_CONV_ADD)?,
            gdn_conv: st.upload_kernel_blob(&qk::K_Q4_GDN_CONV_SILU)?,
            gdn_l2: st.upload_kernel_blob(&qk::K_Q4_GDN_L2_NORM_128)?,
            gdn_step: st.upload_kernel_blob(&qk::K_Q4_GDN_STEP_NORM_GATE)?,
            qsa_norm_rope: st.upload_kernel_blob(&qk::K_Q4_QSA_NORM_ROPE_KV)?,
            qsa_attn: st.upload_kernel_blob(&qk::K_Q4_QSA_ATTN_F16_HD256)?,
            idx_pool_upd: st.upload_kernel_blob(&qk::K_Q4_IDX_POOL_UPDATE)?,
            idx_score: st.upload_kernel_blob(&qk::K_Q4_IDX_SCORE_POOLS)?,
            router_top8: st.upload_kernel_blob(&qk::K_Q4_ROUTER_TOP8_SOFTMAX)?,
        })
    }
}

/// Bump sub-allocator inside one contiguous 2 MiB-huge-page VRAM slab (zero alignment waste).
struct VramSlab {
    base: u64,
    cur: u64,
    end: u64,
}

impl VramSlab {
    fn new(st: &mut ComputeState, bytes: u64) -> Result<Self, String> {
        let sz = (bytes + (2 << 20) - 1) & !((2 << 20) - 1);
        let (base, _) = st.alloc_vram_mapped(sz, 2 << 20)?;
        Ok(Self {
            base,
            cur: base,
            end: base + sz,
        })
    }

    fn alloc(&mut self, bytes: u64, align: u64) -> Result<u64, String> {
        let a = align.max(256);
        let p = (self.cur + a - 1) & !(a - 1);
        let next = p + bytes;
        if next > self.end {
            return Err(format!(
                "VramSlab overflow: need {}B, cap {}B",
                next - self.base,
                self.end - self.base
            ));
        }
        self.cur = next;
        Ok(p)
    }
}

#[inline]
fn wr32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wrf32(buf: &mut [u8], off: usize, v: f32) {
    wr32(buf, off, v.to_bits());
}

fn upload_raw(st: &mut ComputeState, slab: &mut VramSlab, data: &[u8]) -> Result<u64, String> {
    let va = slab.alloc(data.len() as u64, 256)?;
    st.upload_bytes_to_vram(va, data)?;
    Ok(va)
}

fn upload_f32(st: &mut ComputeState, slab: &mut VramSlab, data: &[f32]) -> Result<u64, String> {
    let bytes = unsafe { core::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    upload_raw(st, slab, bytes)
}

fn upload_q8(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    raw: &[u8],
    stage_va: u64,
    stage_blocks: usize,
) -> Result<Q8Mat, String> {
    if (raw.len() % 34) != 0 {
        return Err(format!("invalid Q8_0 len {}", raw.len()));
    }
    let total = raw.len() / 34;
    let qs = slab.alloc((total as u64) * 32, 256)?;
    let ds = slab.alloc((total as u64) * 2, 256)?;
    let prog = st.kernels.repack_q8_0;
    let mut done = 0usize;
    while done < total {
        let take = (total - done).min(stage_blocks);
        st.upload_bytes_to_vram(stage_va, &raw[done * 34..(done + take) * 34])?;
        let mut p = [0u8; 28];
        wr64(&mut p, 0, stage_va);
        wr64(&mut p, 8, qs + (done as u64) * 32);
        wr64(&mut p, 16, ds + (done as u64) * 2);
        wr32(&mut p, 24, take as u32);
        st.launch_single_sync(
            &nvgpu_kernels::K_REPACK_Q8_0,
            prog,
            (take as u32).div_ceil(128),
            128,
            &p,
        )?;
        done += take;
    }
    Ok(Q8Mat { qs, ds })
}

struct ChainBuilder {
    base_va: u64,
    base_pa: u64,
    count: usize,
    cap: usize,
    chain_open: bool,
}

impl ChainBuilder {
    fn push(
        &mut self,
        kern: &NvKernelBlob,
        prog_va: u64,
        grid_x: u32,
        block_x: u32,
        params: &[u8],
    ) -> usize {
        let idx = self.count;
        assert!(idx < self.cap, "qwen4 QMD capacity exceeded");
        self.count += 1;
        let off = idx * SLOT_STRIDE;
        let qmd_va = self.base_va + off as u64;
        let cbuf_va = qmd_va + 256;
        let mut cbuf = [0u8; 512];
        init_cbuf0_header(&mut cbuf, grid_x, block_x);
        let poff = kern.param_off as usize;
        cbuf[poff..poff + params.len()].copy_from_slice(params);
        let qmd = QmdV203::build_kernel(kern, prog_va, cbuf_va, grid_x, block_x);
        let pa = self.base_pa + off as u64;
        unsafe {
            core::ptr::copy_nonoverlapping(qmd.bytes.as_ptr(), pa as *mut u8, 256);
            core::ptr::copy_nonoverlapping(cbuf.as_ptr(), (pa + 256) as *mut u8, 512);
        }
        if self.chain_open && idx > 0 {
            let prev_pa = self.base_pa + ((idx - 1) * SLOT_STRIDE) as u64;
            patch_qmd_raw(prev_pa, |q| q.set_dependent(qmd_va));
        }
        self.chain_open = true;
        idx
    }

    fn end_segment(&mut self) -> usize {
        assert!(self.count > 0);
        self.chain_open = false;
        self.count - 1
    }

    fn param_off(&self, slot: usize, rel: usize) -> usize {
        slot * SLOT_STRIDE + 256 + 0x160 + rel
    }
}

#[inline]
fn patch_qmd_raw(pa: u64, f: impl FnOnce(&mut QmdV203)) {
    let mut q = QmdV203::zeroed();
    unsafe {
        core::ptr::copy_nonoverlapping(pa as *const u8, q.bytes.as_mut_ptr(), 256);
    }
    f(&mut q);
    unsafe {
        core::ptr::copy_nonoverlapping(q.bytes.as_ptr(), pa as *mut u8, 256);
    }
}

/// Execution step in the pre-built hybrid Qwen4-35B-A3B QMD schedule.
struct HybridHandoff {
    layer_idx: usize,
    /// Pre-MoE segment ending right after `q4_router_top8_softmax`.
    pre_first: usize,
    pre_last: usize,
    /// Shared-expert segment launched ASYNC while Ryzen runs the 8 routed experts!
    shexp_first: usize,
    shexp_last: usize,
}

struct QsaPatch {
    norm_rope_slot: usize,
    attn_slot: usize,
    norm_pos_off: usize,
    idx_pos_off: usize,
    attn_sel_off: usize,
    attn_natt_off: usize,
    idx_q_proj_va: u64,
    idx_q_norm_va: u64,
    idx_pooled_k_va: u64,
}

struct NvGpuQwen4 {
    n_layers: usize,
    gpu_exp_layers: usize,
    embed_dim: usize,
    vocab_size: usize,
    max_seq_len: usize,
    eps: f32,
    idx_top_k: usize,
    idx_kpool: usize,
    upload_ms: u64,
    vram_used_mib: u64,
    q4k: Q4Kernels,
    // Recurrent + PLE + indexer accumulators zeroed on reset_state().
    state_slab_va: u64,
    state_slab_bytes: usize,
    // Token history + PLE conv ring pointer (tracks exact position modulo 9).
    token_history: Vec<u32>,
    ple_hist_pos: usize,
    // QMD pipeline shadow (sysmem) + active copy (VRAM/L2).
    graph_sys_va: u64,
    graph_sys_pa: u64,
    graph_vram_va: u64,
    graph_bytes: usize,
    handoffs: Vec<HybridHandoff>,
    tail_first: usize,
    tail_last_no_logits: usize,
    tail_head_start: usize,
    tail_last_logits: usize,
    tail_with_logits: bool,
    // Patch offsets inside `graph_sys_pa`.
    ple_hpos_off: Option<usize>,
    qsa_patches: Vec<QsaPatch>,
    qsa_sparse_armed: bool,
    // VRAM buffers needed by optional >2048 sparse indexer helper and logits download.
    cur_va: u64,
    idx_q_raw_va: u64,
    rope_cos_va: u64,
    rope_sin_va: u64,
    logits_va: u64,
    // Coherent sysmem handoff buffers (one 64 KiB page cluster).
    emb_sys_pa: u64,
    ple_sys_pa: u64,
    cur_sys_pa: u64,
    top_idx_sys_pa: u64,
    top_w_sys_pa: u64,
    moe_out_sys_pa: u64,
    argmax_sys_pa: u64,
    idx_scores_sys_va: u64,
    idx_scores_sys_pa: u64,
    idx_sel_sys_va: u64,
    idx_sel_sys_pa: u64,
    // Reusable CPU scratch for the hybrid routed-expert layers (zero per-token alloc!).
    moe_scratch: Qwen4MoeScratch,
    cur_host: Vec<f32>,
    moe_host: Vec<f32>,
    idx_rank: Vec<(f32, usize)>,
    idx_sel_host: Vec<u32>,
}

static ACTIVE_FLAG: AtomicBool = AtomicBool::new(false);
static mut ACTIVE_Q4: Option<NvGpuQwen4> = None;

pub fn is_active() -> bool {
    ACTIVE_FLAG.load(Ordering::Acquire)
}

pub fn status_line() -> String {
    if let Some(m) = unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() } {
        format!(
            "active hybrid qwen4exp ({}L, {} GPU-Q4K exp layers, {}MiB VRAM, upload={}ms)",
            m.n_layers, m.gpu_exp_layers, m.vram_used_mib, m.upload_ms
        )
    } else {
        String::from("inactive")
    }
}

pub fn unload_active() {
    ACTIVE_FLAG.store(false, Ordering::Release);
    let had = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).take().is_some() };
    if had {
        let _ = nvgpu_exec::with_compute(|st| {
            st.reset_model_arena();
            Ok(())
        });
        kprintln!("[nvgpu-qwen4] unloaded hybrid GPU weights and reclaimed VRAM");
    }
}

pub fn reset_state() {
    if let Some(m) = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() } {
        m.token_history.clear();
        m.ple_hist_pos = 0;
        let va = m.state_slab_va;
        let len = m.state_slab_bytes;
        let _ = nvgpu_exec::with_compute(|st| st.zero_vram_range(va, len));
    }
}

fn check_compat(m: &Qwen4ExpModel<'_>) -> Option<&'static str> {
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
    if m.output.ty != GgmlType::Q8_0
        || m.output_hc.down.is_none_or(|w| w.ty != GgmlType::Bf16)
        || m.output_hc.up.ty != GgmlType::Bf16
    {
        return Some("unsupported output head quant");
    }
    for l in &m.layers {
        if l.hc_attn.down_inject.is_none_or(|w| w.ty != GgmlType::Q8_0)
            || l.hc_attn.up.ty != GgmlType::Q8_0
            || l.hc_ffn.down_inject.is_none_or(|w| w.ty != GgmlType::Q8_0)
            || l.hc_ffn.up.ty != GgmlType::Q8_0
        {
            return Some("unsupported HC quant");
        }
        if let Some(p) = &l.ple
            && (p.key.ty != GgmlType::Q8_0 || p.value.ty != GgmlType::Q8_0 || c.ple_conv_kernel != 4 || c.ple_ngram_size != 3)
        {
            return Some("unsupported PLE shape/quant");
        }
        match &l.mixer {
            Qwen4Mixer::DeltaNet(d) => {
                if d.qkv_gate.is_none_or(|w| w.ty != GgmlType::Q8_0)
                    || d.beta_alpha.is_none_or(|w| w.ty != GgmlType::F32)
                    || d.ssm_out.ty != GgmlType::Q8_0
                {
                    return Some("unsupported DeltaNet quant");
                }
            }
            Qwen4Mixer::Qsa(q) => {
                if q.wq.ty != GgmlType::Q8_0
                    || q.wk.ty != GgmlType::Q8_0
                    || q.wv.ty != GgmlType::Q8_0
                    || q.wo.ty != GgmlType::Q8_0
                    || q.idx_k_proj.is_none_or(|w| w.ty != GgmlType::Bf16)
                    || q.idx_q_proj.is_none_or(|w| w.ty != GgmlType::Bf16)
                {
                    return Some("unsupported QSA quant");
                }
            }
        }
        if l.ffn_gate_inp.ty != GgmlType::F32
            || l.ffn_gate_shexp.is_none_or(|w| w.ty != GgmlType::Q8_0)
            || l.ffn_up_shexp.is_none_or(|w| w.ty != GgmlType::Q8_0)
            || l.ffn_down_shexp.is_none_or(|w| w.ty != GgmlType::Q8_0)
            || l.ffn_gate_inp_shexp.is_none()
        {
            return Some("unsupported FFN/shexp quant");
        }
    }
    None
}

fn mat_aligned(m: Qwen4Mat<'_>) -> u64 {
    let raw = m.data.len() as u64;
    if m.ty == GgmlType::Q8_0 {
        let nb = raw / 34;
        ((nb * 32 + 255) & !255) + ((nb * 2 + 255) & !255)
    } else {
        (raw + 255) & !255
    }
}

fn f32_aligned(n: usize) -> u64 {
    ((n as u64) * 4 + 255) & !255
}

pub fn try_load(m: &Qwen4ExpModel<'_>) -> Result<bool, String> {
    unload_active();
    if !nvgpu_exec::is_compute_ready() {
        return Ok(false);
    }
    if let Some(reason) = check_compat(m) {
        kprintln!("[nvgpu-qwen4] skipping GPU offload: {}", reason);
        return Ok(false);
    }

    let c = &m.config;
    let dim = c.embed_dim;
    let hc_dim = c.hc_dim;
    let vocab = c.vocab_size;
    let max_seq = c.max_seq_len;
    let max_pools = max_seq / c.idx_kpool.max(1);
    let t0 = cpu::now_nanos();

    let engine = nvgpu_exec::with_compute(|st| {
        st.reset_model_arena();
        let q4k = Q4Kernels::upload(st)?;

        // Compute exact packed slab size for ALL always-active weights + RoPE + lm_head.
        let mut w_bytes: u64 = 0;
        w_bytes += f32_aligned(m.rope_cos.len()) + f32_aligned(m.rope_sin.len());
        w_bytes += f32_aligned(m.output_hc.norm.len())
            + mat_aligned(m.output_hc.down.unwrap())
            + mat_aligned(m.output_hc.up)
            + mat_aligned(m.output);
        for l in &m.layers {
            for hc in [&l.hc_attn, &l.hc_ffn] {
                w_bytes += f32_aligned(hc.norm.len())
                    + mat_aligned(hc.down_inject.unwrap())
                    + mat_aligned(hc.up);
            }
            if let Some(p) = &l.ple {
                w_bytes += mat_aligned(p.key)
                    + mat_aligned(p.value)
                    + f32_aligned(p.norm_key.len())
                    + f32_aligned(p.norm_query.len())
                    + f32_aligned(p.norm_conv.len())
                    + f32_aligned(p.conv1d.len());
            }
            match &l.mixer {
                Qwen4Mixer::DeltaNet(d) => {
                    w_bytes += mat_aligned(d.qkv_gate.unwrap())
                        + mat_aligned(d.beta_alpha.unwrap())
                        + f32_aligned(d.conv1d.len())
                        + f32_aligned(d.dt_bias.len())
                        + f32_aligned(d.ssm_a.len())
                        + f32_aligned(d.ssm_norm.len())
                        + mat_aligned(d.ssm_out);
                }
                Qwen4Mixer::Qsa(q) => {
                    w_bytes += mat_aligned(q.wq)
                        + mat_aligned(q.wk)
                        + mat_aligned(q.wv)
                        + mat_aligned(q.wo)
                        + f32_aligned(q.q_norm.len())
                        + f32_aligned(q.k_norm.len())
                        + mat_aligned(q.idx_k_proj.unwrap())
                        + mat_aligned(q.idx_q_proj.unwrap())
                        + f32_aligned(q.idx_q_norm.len())
                        + f32_aligned(q.idx_k_norm.len());
                }
            }
            w_bytes += mat_aligned(l.ffn_gate_inp)
                + f32_aligned(l.ffn_gate_inp_shexp.as_ref().unwrap().len())
                + mat_aligned(l.ffn_gate_shexp.unwrap())
                + mat_aligned(l.ffn_up_shexp.unwrap())
                + mat_aligned(l.ffn_down_shexp.unwrap());
        }
        w_bytes += 2 << 20; // small safety cushion

        let state_ssm_bytes = (c.n_recr_layers * 32 * 128 * 128 * 4) as u64;
        let state_conv_bytes = (c.n_recr_layers * c.ssm_conv_dim * 3 * 4) as u64;
        let state_ple_bytes = (9 * hc_dim * 4) as u64;
        let state_idx_acc_bytes = (c.n_attn_layers * 128 * 4) as u64;
        let state_total =
            ((state_ssm_bytes + state_conv_bytes + state_ple_bytes + state_idx_acc_bytes + 4095)
                & !4095) as usize;
        let kv_layer_bytes = (max_seq * 512 * 2) as u64;
        let idx_pool_layer_bytes = (max_pools * 128 * 2) as u64;
        let kv_total = (c.n_attn_layers as u64) * (2 * kv_layer_bytes + idx_pool_layer_bytes);

        let min_need_mib = ((w_bytes + state_total as u64 + kv_total) >> 20) + 32;
        if min_need_mib > st.vram_free_mib() {
            return Err(format!(
                "qwen4exp needs >= {} MiB VRAM for always-active weights, only {} MiB free",
                min_need_mib,
                st.vram_free_mib()
            ));
        }

        kprintln!(
            "[nvgpu-qwen4] uploading '{}' ({}L always-active={}MiB state+kv={}MiB, free={}MiB)...",
            c.name,
            c.n_layers,
            w_bytes >> 20,
            (state_total as u64 + kv_total) >> 20,
            st.vram_free_mib()
        );

        let mut w_slab = VramSlab::new(st, w_bytes)?;
        let (state_slab_va, _) = st.alloc_vram_mapped(state_total as u64, 2 << 20)?;
        let (kv_slab_va, _) = st.alloc_vram_mapped(kv_total, 2 << 20)?;

        // Activation scratch + logits + QMD graph (allocated BEFORE Q4_K expert loop!).
        let mut act_slab = VramSlab::new(st, 8 << 20)?;
        let res_hc_va = act_slab.alloc((hc_dim * 4) as u64, 256)?;
        let hc_xn_va = act_slab.alloc((hc_dim * 4) as u64, 256)?;
        let hc_lo_va = act_slab.alloc(((c.hc_low_rank + HC_COUNT) * 4) as u64, 256)?;
        let hc_lo_silu_va = act_slab.alloc((c.hc_low_rank * 4) as u64, 256)?;
        let hc_gate_va = act_slab.alloc((hc_dim * 4) as u64, 256)?;
        let cur_va = act_slab.alloc((dim * 4) as u64, 256)?;
        let block_out_va = act_slab.alloc((dim * 4) as u64, 256)?;
        let ple_key_va = act_slab.alloc((hc_dim * 4) as u64, 256)?;
        let ple_val_va = act_slab.alloc((dim * 4) as u64, 256)?;
        let qkvz_va = act_slab.alloc(((c.ssm_conv_dim + c.ssm_d_inner) * 4) as u64, 256)?;
        let z_va = qkvz_va + (c.ssm_conv_dim * 4) as u64;
        let ba_va = act_slab.alloc((64 * 4) as u64, 256)?;
        let conv_out_va = act_slab.alloc((c.ssm_conv_dim * 4) as u64, 256)?;
        let ssm_out_va = act_slab.alloc((c.ssm_d_inner * 4) as u64, 256)?;
        let q_full_va = act_slab.alloc((16 * 512 * 4) as u64, 256)?;
        let q_out_va = act_slab.alloc((16 * 256 * 4) as u64, 256)?;
        let k_va = act_slab.alloc((512 * 4) as u64, 256)?;
        let v_va = act_slab.alloc((512 * 4) as u64, 256)?;
        let attn_out_va = act_slab.alloc((16 * 256 * 4) as u64, 256)?;
        let idx_k_raw_va = act_slab.alloc((128 * 4) as u64, 256)?;
        let idx_q_raw_va = act_slab.alloc((512 * 4) as u64, 256)?;
        let router_va = act_slab.alloc((256 * 4) as u64, 256)?;
        let top_idx_gpu_va = act_slab.alloc(64, 256)?;
        let top_w_gpu_va = act_slab.alloc(64, 256)?;
        let moe_gate_va = act_slab.alloc((8 * 512 * 4) as u64, 256)?;
        let moe_up_va = act_slab.alloc((8 * 512 * 4) as u64, 256)?;
        let moe_qs_va = act_slab.alloc((8 * 512) as u64, 256)?;
        let moe_ds_va = act_slab.alloc(((8 * 512 / 32) * 4) as u64, 256)?;
        let shexp_gate_va = act_slab.alloc((512 * 4) as u64, 256)?;
        let shexp_up_va = act_slab.alloc((512 * 4) as u64, 256)?;
        let shexp_out_va = act_slab.alloc((dim * 4) as u64, 256)?;
        let shexp_scalar_va = act_slab.alloc(256, 256)?;
        let act_qs_va = act_slab.alloc(hc_dim as u64, 256)?;
        let act_ds_va = act_slab.alloc(((hc_dim / 32) * 4) as u64, 256)?;
        let logits_va = act_slab.alloc((vocab * 4) as u64, 256)?;

        let max_slots = 1280usize;
        let graph_bytes_cap = max_slots * SLOT_STRIDE;
        let (graph_sys_va, graph_sys_pa) = st.alloc_sysmem_mapped(graph_bytes_cap as u64, 4096)?;
        let graph_vram_va = act_slab.alloc(graph_bytes_cap as u64, 256)?;

        // Coherent sysmem handoff cluster (64 KiB, all sub-buffers 256B-aligned).
        let (sys_va, sys_pa) = st.alloc_sysmem_mapped(65536, 4096)?;
        let emb_sys_va = sys_va;
        let emb_sys_pa = sys_pa;
        let ple_sys_va = sys_va + 8192;
        let ple_sys_pa = sys_pa + 8192;
        let cur_sys_va = sys_va + 16384;
        let cur_sys_pa = sys_pa + 16384;
        let moe_out_sys_va = sys_va + 24576;
        let moe_out_sys_pa = sys_pa + 24576;
        let top_idx_sys_va = sys_va + 32768;
        let top_idx_sys_pa = sys_pa + 32768;
        let top_w_sys_va = sys_va + 32768 + 256;
        let top_w_sys_pa = sys_pa + 32768 + 256;
        let argmax_sys_va = sys_va + 32768 + 512;
        let argmax_sys_pa = sys_pa + 32768 + 512;
        let idx_scores_sys_va = sys_va + 40960; // up to 2048 floats = 8 KiB
        let idx_scores_sys_pa = sys_pa + 40960;
        let idx_sel_sys_va = sys_va + 49152; // up to 2051 u32 = 8.2 KiB (< 16 KiB)
        let idx_sel_sys_pa = sys_pa + 49152;

        // Temporary 16 MiB raw Q8_0 staging buffer carved out for repacking (reclaimed before Q4_K loop!).
        let stage_vram_mark = st.vram_cursor();
        let stage_blocks = (st.stage_bytes) / 34;
        let (raw_stage_va, _) = st.alloc_vram_mapped((stage_blocks * 34) as u64, 2 << 20)?;
        st.flush_tlb();

        // Fast DMA-zero recurrent & KV state slabs.
        st.zero_vram_range(state_slab_va, state_total)?;
        st.zero_vram_range(kv_slab_va, kv_total as usize)?;

        let rope_cos_va = upload_f32(st, &mut w_slab, &m.rope_cos)?;
        let rope_sin_va = upload_f32(st, &mut w_slab, &m.rope_sin)?;
        let out_hc_norm = upload_f32(st, &mut w_slab, &m.output_hc.norm)?;
        let out_hc_down = upload_raw(st, &mut w_slab, m.output_hc.down.unwrap().data)?;
        let out_hc_up = upload_raw(st, &mut w_slab, m.output_hc.up.data)?;
        let lm_head = upload_q8(st, &mut w_slab, m.output.data, raw_stage_va, stage_blocks)?;

        struct HcGpu {
            norm: u64,
            di: Q8Mat,
            up: Q8Mat,
        }
        struct PleGpu {
            key: Q8Mat,
            val: Q8Mat,
            nk: u64,
            nq: u64,
            nc: u64,
            conv: u64,
        }
        enum MixerGpu {
            DeltaNet {
                qkvz: Q8Mat,
                ba: u64,
                conv: u64,
                dt: u64,
                a: u64,
                norm: u64,
                out: Q8Mat,
                cstate: u64,
                sstate: u64,
            },
            Qsa {
                wq: Q8Mat,
                wk: Q8Mat,
                wv: Q8Mat,
                wo: Q8Mat,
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
            },
        }
        struct Q4ExpGpu {
            gate: u64,
            up: u64,
            down: u64,
            stride: u64,
        }
        struct LayerGpu {
            hc_attn: HcGpu,
            hc_ffn: HcGpu,
            ple: Option<PleGpu>,
            mixer: MixerGpu,
            router: u64,
            shexp_inp: u64,
            shexp_g: Q8Mat,
            shexp_u: Q8Mat,
            shexp_d: Q8Mat,
            gpu_exps: Option<Q4ExpGpu>,
        }

        let conv_base = state_slab_va + state_ssm_bytes;
        let ple_hist_va = conv_base + state_conv_bytes;
        let idx_acc_base = ple_hist_va + state_ple_bytes;

        let mut lgpus = Vec::with_capacity(c.n_layers);
        for (il, l) in m.layers.iter().enumerate() {
            let hc_attn = HcGpu {
                norm: upload_f32(st, &mut w_slab, &l.hc_attn.norm)?,
                di: upload_q8(st, &mut w_slab, l.hc_attn.down_inject.unwrap().data, raw_stage_va, stage_blocks)?,
                up: upload_q8(st, &mut w_slab, l.hc_attn.up.data, raw_stage_va, stage_blocks)?,
            };
            let hc_ffn = HcGpu {
                norm: upload_f32(st, &mut w_slab, &l.hc_ffn.norm)?,
                di: upload_q8(st, &mut w_slab, l.hc_ffn.down_inject.unwrap().data, raw_stage_va, stage_blocks)?,
                up: upload_q8(st, &mut w_slab, l.hc_ffn.up.data, raw_stage_va, stage_blocks)?,
            };
            let ple = if let Some(p) = &l.ple {
                Some(PleGpu {
                    key: upload_q8(st, &mut w_slab, p.key.data, raw_stage_va, stage_blocks)?,
                    val: upload_q8(st, &mut w_slab, p.value.data, raw_stage_va, stage_blocks)?,
                    nk: upload_f32(st, &mut w_slab, &p.norm_key)?,
                    nq: upload_f32(st, &mut w_slab, &p.norm_query)?,
                    nc: upload_f32(st, &mut w_slab, &p.norm_conv)?,
                    conv: upload_f32(st, &mut w_slab, &p.conv1d)?,
                })
            } else {
                None
            };
            let mixer = match &l.mixer {
                Qwen4Mixer::DeltaNet(d) => MixerGpu::DeltaNet {
                    qkvz: upload_q8(st, &mut w_slab, d.qkv_gate.unwrap().data, raw_stage_va, stage_blocks)?,
                    ba: upload_raw(st, &mut w_slab, d.beta_alpha.unwrap().data)?,
                    conv: upload_f32(st, &mut w_slab, &d.conv1d)?,
                    dt: upload_f32(st, &mut w_slab, &d.dt_bias)?,
                    a: upload_f32(st, &mut w_slab, &d.ssm_a)?,
                    norm: upload_f32(st, &mut w_slab, &d.ssm_norm)?,
                    out: upload_q8(st, &mut w_slab, d.ssm_out.data, raw_stage_va, stage_blocks)?,
                    cstate: conv_base + (l.recr_slot * c.ssm_conv_dim * 3 * 4) as u64,
                    sstate: state_slab_va + (l.recr_slot * 32 * 128 * 128 * 4) as u64,
                },
                Qwen4Mixer::Qsa(q) => {
                    let slot_base =
                        kv_slab_va + (l.attn_slot as u64) * (2 * kv_layer_bytes + idx_pool_layer_bytes);
                    MixerGpu::Qsa {
                        wq: upload_q8(st, &mut w_slab, q.wq.data, raw_stage_va, stage_blocks)?,
                        wk: upload_q8(st, &mut w_slab, q.wk.data, raw_stage_va, stage_blocks)?,
                        wv: upload_q8(st, &mut w_slab, q.wv.data, raw_stage_va, stage_blocks)?,
                        wo: upload_q8(st, &mut w_slab, q.wo.data, raw_stage_va, stage_blocks)?,
                        qn: upload_f32(st, &mut w_slab, &q.q_norm)?,
                        kn: upload_f32(st, &mut w_slab, &q.k_norm)?,
                        ik_proj: upload_raw(st, &mut w_slab, q.idx_k_proj.unwrap().data)?,
                        iq_proj: upload_raw(st, &mut w_slab, q.idx_q_proj.unwrap().data)?,
                        iq_norm: upload_f32(st, &mut w_slab, &q.idx_q_norm)?,
                        ik_norm: upload_f32(st, &mut w_slab, &q.idx_k_norm)?,
                        kc: slot_base,
                        vc: slot_base + kv_layer_bytes,
                        idx_pool: slot_base + 2 * kv_layer_bytes,
                        idx_acc: idx_acc_base + (l.attn_slot * 128 * 4) as u64,
                    }
                }
            };
            let router = upload_raw(st, &mut w_slab, l.ffn_gate_inp.data)?;
            let shexp_inp = upload_f32(st, &mut w_slab, l.ffn_gate_inp_shexp.as_ref().unwrap())?;
            let shexp_g = upload_q8(st, &mut w_slab, l.ffn_gate_shexp.unwrap().data, raw_stage_va, stage_blocks)?;
            let shexp_u = upload_q8(st, &mut w_slab, l.ffn_up_shexp.unwrap().data, raw_stage_va, stage_blocks)?;
            let shexp_d = upload_q8(st, &mut w_slab, l.ffn_down_shexp.unwrap().data, raw_stage_va, stage_blocks)?;
            lgpus.push(LayerGpu {
                hc_attn,
                hc_ffn,
                ple,
                mixer,
                router,
                shexp_inp,
                shexp_g,
                shexp_u,
                shexp_d,
                gpu_exps: None,
            });
            if (il + 1) % 8 == 0 {
                crate::fb::pump_live_mid_inference();
            }
        }

        // Reclaim the 16 MiB Q8_0 repacking staging buffer before filling VRAM with Q4_K experts!
        st.restore_vram_cursor(stage_vram_mark);

        // Fill remaining GDDR6 with full contiguous pure-Q4_K routed-expert layers (zero repacking!).
        let mut gpu_exp_layers = 0usize;
        let mut first_gpu_exp = usize::MAX;
        let mut last_gpu_exp = 0usize;
        for (il, l) in m.layers.iter().enumerate() {
            if l.ffn_gate_exps.ty != GgmlType::Q4K
                || l.ffn_up_exps.ty != GgmlType::Q4K
                || l.ffn_down_exps.ty != GgmlType::Q4K
            {
                continue;
            }
            let need_bytes = (l.ffn_gate_exps.data.len()
                + l.ffn_up_exps.data.len()
                + l.ffn_down_exps.data.len()) as u64;
            let need_mib = (need_bytes >> 20) + 2;
            if st.vram_free_mib() < need_mib {
                break;
            }
            let (eg, _) = st.alloc_vram_mapped(l.ffn_gate_exps.data.len() as u64, 2 << 20)?;
            let (eu, _) = st.alloc_vram_mapped(l.ffn_up_exps.data.len() as u64, 2 << 20)?;
            let (ed, _) = st.alloc_vram_mapped(l.ffn_down_exps.data.len() as u64, 2 << 20)?;
            st.flush_tlb();
            st.upload_bytes_to_vram(eg, l.ffn_gate_exps.data)?;
            st.upload_bytes_to_vram(eu, l.ffn_up_exps.data)?;
            st.upload_bytes_to_vram(ed, l.ffn_down_exps.data)?;
            lgpus[il].gpu_exps = Some(Q4ExpGpu {
                gate: eg,
                up: eu,
                down: ed,
                stride: l.ffn_gate_exps.expert_bytes as u64,
            });
            if first_gpu_exp == usize::MAX {
                first_gpu_exp = il;
            }
            last_gpu_exp = il;
            gpu_exp_layers += 1;
            crate::fb::pump_live_mid_inference();
        }

        // Pre-build hardware-chained QMD segments covering all 40 layers + output head.
        let ks = st.kernels;
        let mut cb = ChainBuilder {
            base_va: graph_vram_va,
            base_pa: graph_sys_pa,
            count: 0,
            cap: max_slots,
            chain_open: false,
        };

        let push_mv_q8 = |cb: &mut ChainBuilder, mat: Q8Mat, out_va: u64, rows: u32, nb: u32| -> usize {
            let mut p = [0u8; 52];
            wr64(&mut p, 0, mat.qs);
            wr64(&mut p, 8, mat.ds);
            wr64(&mut p, 16, act_qs_va);
            wr64(&mut p, 24, act_ds_va);
            wr64(&mut p, 32, out_va);
            wr32(&mut p, 40, rows);
            wr32(&mut p, 44, nb);
            wr32(&mut p, 48, 0);
            cb.push(&nvgpu_kernels::K_MATVEC_Q8_0_DP4A, ks.matvec_q8_0_dp4a, rows.div_ceil(4), 128, &p)
        };
        let push_mv_f32 = |cb: &mut ChainBuilder, w_va: u64, x_va: u64, out_va: u64, rows: u32, cols: u32| -> usize {
            let mut p = [0u8; 32];
            wr64(&mut p, 0, w_va);
            wr64(&mut p, 8, x_va);
            wr64(&mut p, 16, out_va);
            wr32(&mut p, 24, rows);
            wr32(&mut p, 28, cols);
            cb.push(&qk::K_MATVEC_F32, q4k.mv_f32, rows.div_ceil(4), 128, &p)
        };
        let push_mv_bf16 = |cb: &mut ChainBuilder, w_va: u64, x_va: u64, out_va: u64, rows: u32, cols: u32| -> usize {
            let mut p = [0u8; 32];
            wr64(&mut p, 0, w_va);
            wr64(&mut p, 8, x_va);
            wr64(&mut p, 16, out_va);
            wr32(&mut p, 24, rows);
            wr32(&mut p, 28, cols);
            cb.push(&qk::K_MATVEC_BF16, q4k.mv_bf16, rows.div_ceil(4), 128, &p)
        };
        let push_hc_mix = |cb: &mut ChainBuilder, hc: &HcGpu, out_sys: u64| {
            let mut p = [0u8; 48];
            wr64(&mut p, 0, res_hc_va);
            wr64(&mut p, 8, hc.norm);
            wr64(&mut p, 16, hc_xn_va);
            wr64(&mut p, 24, act_qs_va);
            wr64(&mut p, 32, act_ds_va);
            wr32(&mut p, 40, dim as u32);
            wrf32(&mut p, 44, c.rms_norm_eps);
            cb.push(&qk::K_Q4_HC_NORM_QUANT, q4k.hc_norm_q, 4, 256, &p);

            push_mv_q8(cb, hc.di, hc_lo_va, (c.hc_low_rank + HC_COUNT) as u32, (hc_dim / 32) as u32);

            let mut sp = [0u8; 40];
            wr64(&mut sp, 0, hc_lo_va);
            wr64(&mut sp, 8, 0);
            wr64(&mut sp, 16, act_qs_va);
            wr64(&mut sp, 24, act_ds_va);
            wr32(&mut sp, 32, (c.hc_low_rank / 32) as u32);
            wrf32(&mut sp, 36, 0.25);
            cb.push(&qk::K_Q4_SCALE_SILU_QUANT, q4k.scale_silu_q, 2, 128, &sp);

            let mut kp = [0u8; 44];
            wr64(&mut kp, 0, hc.up.qs);
            wr64(&mut kp, 8, hc.up.ds);
            wr64(&mut kp, 16, act_qs_va);
            wr64(&mut kp, 24, act_ds_va);
            wr64(&mut kp, 32, hc_gate_va);
            wr32(&mut kp, 40, hc_dim as u32);
            cb.push(&qk::K_MATVEC_Q8_0_DP4A_K8, q4k.mv_q8_k8, (hc_dim as u32) / 8, 128, &kp);

            let mut mp = [0u8; 52];
            wr64(&mut mp, 0, hc_xn_va);
            wr64(&mut mp, 8, hc_gate_va);
            wr64(&mut mp, 16, cur_va);
            wr64(&mut mp, 24, act_qs_va);
            wr64(&mut mp, 32, act_ds_va);
            wr64(&mut mp, 40, out_sys);
            wr32(&mut mp, 48, dim as u32);
            cb.push(&qk::K_Q4_HC_PRE_MIX_QUANT, q4k.hc_pre_mix_q, (dim as u32 / 32) / 4, 128, &mp);
        };
        let push_combine = |cb: &mut ChainBuilder, bout: u64, extra: u64, egate: u64| -> usize {
            // PTX aligns u64 p_extra to 8 bytes after f32 p_iscale at +24 -> offset +32.
            let mut pa = [0u8; 52];
            wr64(&mut pa, 0, res_hc_va);
            wr64(&mut pa, 8, bout);
            wr64(&mut pa, 16, hc_lo_va + (c.hc_low_rank * 4) as u64);
            wrf32(&mut pa, 24, 0.25);
            wr64(&mut pa, 32, extra);
            wr64(&mut pa, 40, egate);
            wr32(&mut pa, 48, dim as u32);
            cb.push(&qk::K_Q4_HC_COMBINE, q4k.hc_combine, (dim as u32) / 128, 128, &pa)
        };
        let push_quant = |cb: &mut ChainBuilder, x_va: u64, qs: u64, ds: u64, nb: u32| {
            let mut p = [0u8; 28];
            wr64(&mut p, 0, x_va);
            wr64(&mut p, 8, qs);
            wr64(&mut p, 16, ds);
            wr32(&mut p, 24, nb);
            cb.push(&nvgpu_kernels::K_QUANT_F32_TO_Q8_0, ks.quant_f32_to_q8_0, nb.div_ceil(4), 128, &p);
        };
        let push_swiglu_q = |cb: &mut ChainBuilder, g: u64, u: u64, qs: u64, ds: u64, nb: u32| {
            let mut p = [0u8; 36];
            wr64(&mut p, 0, g);
            wr64(&mut p, 8, u);
            wr64(&mut p, 16, qs);
            wr64(&mut p, 24, ds);
            wr32(&mut p, 32, nb);
            cb.push(&nvgpu_kernels::K_SWIGLU_QUANT_Q8_0, ks.swiglu_quant_q8_0, nb.div_ceil(4), 128, &p);
        };

        // Slot 0: broadcast CPU-looked-up token embedding into res_hc[4 * 2048].
        let mut seg_first = {
            let mut p = [0u8; 20];
            wr64(&mut p, 0, emb_sys_va);
            wr64(&mut p, 8, res_hc_va);
            wr32(&mut p, 16, dim as u32);
            cb.push(&qk::K_Q4_INIT_HC, q4k.init_hc, (dim as u32) / 128, 128, &p)
        };

        let mut handoffs = Vec::with_capacity(c.n_layers);
        let mut ple_hpos_off = None;
        let mut qsa_patches = Vec::with_capacity(c.n_attn_layers);
        let mut last_combine_slot = 0usize;

        for (il, lg) in lgpus.iter().enumerate() {
            if let Some(ple) = &lg.ple {
                push_quant(&mut cb, ple_sys_va, act_qs_va, act_ds_va, 64);
                push_mv_q8(&mut cb, ple.key, ple_key_va, hc_dim as u32, 64);
                push_mv_q8(&mut cb, ple.val, ple_val_va, dim as u32, 64);
                let mut pp = [0u8; 76];
                wr64(&mut pp, 0, res_hc_va);
                wr64(&mut pp, 8, ple_key_va);
                wr64(&mut pp, 16, ple_val_va);
                wr64(&mut pp, 24, ple.nk);
                wr64(&mut pp, 32, ple.nq);
                wr64(&mut pp, 40, ple.nc);
                wr64(&mut pp, 48, ple.conv);
                wr64(&mut pp, 56, ple_hist_va);
                wr32(&mut pp, 64, 0); // patched per token: hpos
                wr32(&mut pp, 68, dim as u32);
                wrf32(&mut pp, 72, c.rms_norm_eps);
                let ps = cb.push(&qk::K_Q4_PLE_GATE_CONV_ADD, q4k.ple_conv, 4, 256, &pp);
                ple_hpos_off = Some(cb.param_off(ps, 64));
            }

            // Attention / DeltaNet HC mix
            push_hc_mix(&mut cb, &lg.hc_attn, 0);

            match &lg.mixer {
                MixerGpu::DeltaNet {
                    qkvz, ba, conv, dt, a, norm, out, cstate, sstate,
                } => {
                    push_mv_q8(&mut cb, *qkvz, qkvz_va, (c.ssm_conv_dim + c.ssm_d_inner) as u32, 64);
                    push_mv_f32(&mut cb, *ba, cur_va, ba_va, 64, dim as u32);
                    let mut cp = [0u8; 36];
                    wr64(&mut cp, 0, qkvz_va);
                    wr64(&mut cp, 8, *cstate);
                    wr64(&mut cp, 16, *conv);
                    wr64(&mut cp, 24, conv_out_va);
                    wr32(&mut cp, 32, c.ssm_conv_dim as u32);
                    cb.push(&qk::K_Q4_GDN_CONV_SILU, q4k.gdn_conv, (c.ssm_conv_dim as u32) / 128, 128, &cp);
                    let mut lp = [0u8; 16];
                    wr64(&mut lp, 0, conv_out_va);
                    wr32(&mut lp, 8, 32); // 16 Q + 16 K heads
                    wrf32(&mut lp, 12, c.rms_norm_eps);
                    cb.push(&qk::K_Q4_GDN_L2_NORM_128, q4k.gdn_l2, 32, 32, &lp);
                    let mut gp = [0u8; 68];
                    wr64(&mut gp, 0, conv_out_va);
                    wr64(&mut gp, 8, z_va);
                    wr64(&mut gp, 16, ba_va);
                    wr64(&mut gp, 24, *dt);
                    wr64(&mut gp, 32, *a);
                    wr64(&mut gp, 40, *norm);
                    wr64(&mut gp, 48, *sstate);
                    wr64(&mut gp, 56, ssm_out_va);
                    wrf32(&mut gp, 64, c.rms_norm_eps);
                    cb.push(&qk::K_Q4_GDN_STEP_NORM_GATE, q4k.gdn_step, 32, 128, &gp);
                    push_quant(&mut cb, ssm_out_va, act_qs_va, act_ds_va, 128);
                    push_mv_q8(&mut cb, *out, block_out_va, dim as u32, 128);
                }
                MixerGpu::Qsa {
                    wq, wk, wv, wo, qn, kn, ik_proj, iq_proj, iq_norm, ik_norm, kc, vc, idx_acc, idx_pool,
                } => {
                    // Always maintain 4-token pooled QSA indexer key cache.
                    push_mv_bf16(&mut cb, *ik_proj, cur_va, idx_k_raw_va, 128, dim as u32);
                    let mut ip = [0u8; 56];
                    wr64(&mut ip, 0, idx_k_raw_va);
                    wr64(&mut ip, 8, *idx_acc);
                    wr64(&mut ip, 16, *idx_pool);
                    wr64(&mut ip, 24, *ik_norm);
                    wr64(&mut ip, 32, rope_cos_va);
                    wr64(&mut ip, 40, rope_sin_va);
                    wr32(&mut ip, 48, 0); // patched: pos
                    wrf32(&mut ip, 52, c.rms_norm_eps);
                    let idx_slot = cb.push(&qk::K_Q4_IDX_POOL_UPDATE, q4k.idx_pool_upd, 1, 128, &ip);

                    push_mv_q8(&mut cb, *wq, q_full_va, 8192, 64);
                    push_mv_q8(&mut cb, *wk, k_va, 512, 64);
                    push_mv_q8(&mut cb, *wv, v_va, 512, 64);

                    let mut np = [0u8; 88];
                    wr64(&mut np, 0, q_full_va);
                    wr64(&mut np, 8, k_va);
                    wr64(&mut np, 16, v_va);
                    wr64(&mut np, 24, *qn);
                    wr64(&mut np, 32, *kn);
                    wr64(&mut np, 40, q_out_va);
                    wr64(&mut np, 48, *kc);
                    wr64(&mut np, 56, *vc);
                    wr64(&mut np, 64, rope_cos_va);
                    wr64(&mut np, 72, rope_sin_va);
                    wr32(&mut np, 80, 0); // patched: pos
                    wrf32(&mut np, 84, c.rms_norm_eps);
                    let nr_slot = cb.push(&qk::K_Q4_QSA_NORM_ROPE_KV, q4k.qsa_norm_rope, 18, 256, &np);

                    let mut ap = [0u8; 52];
                    wr64(&mut ap, 0, q_out_va);
                    wr64(&mut ap, 8, q_full_va);
                    wr64(&mut ap, 16, *kc);
                    wr64(&mut ap, 24, *vc);
                    wr64(&mut ap, 32, attn_out_va);
                    wr64(&mut ap, 40, 0); // patched: sel_idx (0 for dense <=2048)
                    wr32(&mut ap, 48, 1); // patched: n_att
                    let att_slot = cb.push(&qk::K_Q4_QSA_ATTN_F16_HD256, q4k.qsa_attn, 16, 128, &ap);

                    qsa_patches.push(QsaPatch {
                        norm_rope_slot: nr_slot,
                        attn_slot: att_slot,
                        norm_pos_off: cb.param_off(nr_slot, 80),
                        idx_pos_off: cb.param_off(idx_slot, 48),
                        attn_sel_off: cb.param_off(att_slot, 40),
                        attn_natt_off: cb.param_off(att_slot, 48),
                        idx_q_proj_va: *iq_proj,
                        idx_q_norm_va: *iq_norm,
                        idx_pooled_k_va: *idx_pool,
                    });

                    push_quant(&mut cb, attn_out_va, act_qs_va, act_ds_va, 128);
                    push_mv_q8(&mut cb, *wo, block_out_va, dim as u32, 128);
                }
            }

            push_combine(&mut cb, block_out_va, 0, 0);

            if let Some(ex) = &lg.gpu_exps {
                // 100% GPU-RESIDENT LAYER (zero CPU round-trip!)
                push_hc_mix(&mut cb, &lg.hc_ffn, 0);
                push_mv_f32(&mut cb, lg.router, cur_va, router_va, 256, dim as u32);
                let mut rp = [0u8; 24];
                wr64(&mut rp, 0, router_va);
                wr64(&mut rp, 8, top_idx_gpu_va);
                wr64(&mut rp, 16, top_w_gpu_va);
                cb.push(&qk::K_Q4_ROUTER_TOP8_SOFTMAX, q4k.router_top8, 1, 256, &rp);

                // Both routed gate/up AND shared expert gate/up reuse act_qs/ds of `cur`!
                let mut gup = [0u8; 56];
                wr64(&mut gup, 0, ex.gate);
                wr64(&mut gup, 8, ex.stride);
                wr64(&mut gup, 16, top_idx_gpu_va);
                wr64(&mut gup, 24, act_qs_va);
                wr64(&mut gup, 32, act_ds_va);
                wr64(&mut gup, 40, moe_gate_va);
                wr32(&mut gup, 48, 512);
                wr32(&mut gup, 52, 8);
                cb.push(&qk::K_MATVEC_Q4_K_MOE_GU, q4k.mv_q4k_gu, (512 / 4) * 8, 128, &gup);
                wr64(&mut gup, 0, ex.up);
                wr64(&mut gup, 40, moe_up_va);
                cb.push(&qk::K_MATVEC_Q4_K_MOE_GU, q4k.mv_q4k_gu, (512 / 4) * 8, 128, &gup);

                push_mv_q8(&mut cb, lg.shexp_g, shexp_gate_va, 512, 64);
                push_mv_q8(&mut cb, lg.shexp_u, shexp_up_va, 512, 64);

                push_swiglu_q(&mut cb, moe_gate_va, moe_up_va, moe_qs_va, moe_ds_va, 128);
                let mut dnp = [0u8; 64];
                wr64(&mut dnp, 0, ex.down);
                wr64(&mut dnp, 8, ex.stride);
                wr64(&mut dnp, 16, top_idx_gpu_va);
                wr64(&mut dnp, 24, top_w_gpu_va);
                wr64(&mut dnp, 32, moe_qs_va);
                wr64(&mut dnp, 40, moe_ds_va);
                wr64(&mut dnp, 48, block_out_va);
                wr32(&mut dnp, 56, dim as u32);
                wr32(&mut dnp, 60, 2);
                cb.push(&qk::K_MATVEC_Q4_K_MOE_DOWN_SUM, q4k.mv_q4k_dn, (dim as u32) / 4, 128, &dnp);

                push_swiglu_q(&mut cb, shexp_gate_va, shexp_up_va, act_qs_va, act_ds_va, 16);
                push_mv_q8(&mut cb, lg.shexp_d, shexp_out_va, dim as u32, 16);
                push_mv_f32(&mut cb, lg.shexp_inp, cur_va, shexp_scalar_va, 1, dim as u32);

                last_combine_slot = push_combine(&mut cb, block_out_va, shexp_out_va, shexp_scalar_va);
            } else {
                // HYBRID LAYER: mirror `cur` + router top-8 into coherent sysmem, end segment,
                // run shared expert ASYNC while Ryzen 3950X runs the 8 routed experts in parallel!
                push_hc_mix(&mut cb, &lg.hc_ffn, cur_sys_va);
                push_mv_f32(&mut cb, lg.router, cur_va, router_va, 256, dim as u32);
                let mut rp = [0u8; 24];
                wr64(&mut rp, 0, router_va);
                wr64(&mut rp, 8, top_idx_sys_va);
                wr64(&mut rp, 16, top_w_sys_va);
                cb.push(&qk::K_Q4_ROUTER_TOP8_SOFTMAX, q4k.router_top8, 1, 256, &rp);
                let pre_last = cb.end_segment();

                // Shared expert segment (launched ASYNC during CPU MoE!)
                let shexp_first = push_mv_q8(&mut cb, lg.shexp_g, shexp_gate_va, 512, 64);
                push_mv_q8(&mut cb, lg.shexp_u, shexp_up_va, 512, 64);
                push_swiglu_q(&mut cb, shexp_gate_va, shexp_up_va, act_qs_va, act_ds_va, 16);
                push_mv_q8(&mut cb, lg.shexp_d, shexp_out_va, dim as u32, 16);
                push_mv_f32(&mut cb, lg.shexp_inp, cur_va, shexp_scalar_va, 1, dim as u32);
                let shexp_last = cb.end_segment();

                handoffs.push(HybridHandoff {
                    layer_idx: il,
                    pre_first: seg_first,
                    pre_last,
                    shexp_first,
                    shexp_last,
                });

                // Next segment starts by combining CPU `moe_out_sys_va` + GPU `shexp_out_va`!
                last_combine_slot = push_combine(&mut cb, moe_out_sys_va, shexp_out_va, shexp_scalar_va);
                seg_first = last_combine_slot;
            }
        }

        // Tail: output_hc (BF16) -> output.weight (248,320 x 2048 Q8_0) -> argmax_f32.
        let mut onp = [0u8; 48];
        wr64(&mut onp, 0, res_hc_va);
        wr64(&mut onp, 8, out_hc_norm);
        wr64(&mut onp, 16, hc_xn_va);
        wr64(&mut onp, 24, act_qs_va);
        wr64(&mut onp, 32, act_ds_va);
        wr32(&mut onp, 40, dim as u32);
        wrf32(&mut onp, 44, c.rms_norm_eps);
        let tail_head_start = cb.push(&qk::K_Q4_HC_NORM_QUANT, q4k.hc_norm_q, 4, 256, &onp);
        push_mv_bf16(&mut cb, out_hc_down, hc_xn_va, hc_lo_va, 256, hc_dim as u32);
        let mut osp = [0u8; 40];
        wr64(&mut osp, 0, hc_lo_va);
        wr64(&mut osp, 8, hc_lo_silu_va);
        wr64(&mut osp, 16, act_qs_va);
        wr64(&mut osp, 24, act_ds_va);
        wr32(&mut osp, 32, 8);
        wrf32(&mut osp, 36, 0.25);
        cb.push(&qk::K_Q4_SCALE_SILU_QUANT, q4k.scale_silu_q, 2, 128, &osp);
        push_mv_bf16(&mut cb, out_hc_up, hc_lo_silu_va, hc_gate_va, hc_dim as u32, 256);
        let mut omp = [0u8; 52];
        wr64(&mut omp, 0, hc_xn_va);
        wr64(&mut omp, 8, hc_gate_va);
        wr64(&mut omp, 16, cur_va);
        wr64(&mut omp, 24, act_qs_va);
        wr64(&mut omp, 32, act_ds_va);
        wr64(&mut omp, 40, 0);
        wr32(&mut omp, 48, dim as u32);
        cb.push(&qk::K_Q4_HC_PRE_MIX_QUANT, q4k.hc_pre_mix_q, 16, 128, &omp);
        push_mv_q8(&mut cb, lm_head, logits_va, vocab as u32, 64);
        let mut amp = [0u8; 20];
        wr64(&mut amp, 0, logits_va);
        wr64(&mut amp, 8, argmax_sys_va);
        wr32(&mut amp, 16, vocab as u32);
        let tail_last_logits = cb.push(&nvgpu_kernels::K_ARGMAX_F32, ks.argmax_f32, 1, 256, &amp);

        let graph_bytes = cb.count * SLOT_STRIDE;
        let upload_ms = (cpu::now_nanos() - t0) / 1_000_000;
        let vram_used_mib = st.vram_used_mib();
        kprintln!(
            "[nvgpu-qwen4] READY in {}ms: {} QMDs ({} hybrid handoffs, {} GPU-Q4K exp layers [{}..={}]), {}MiB VRAM used, {}MiB free",
            upload_ms,
            cb.count,
            handoffs.len(),
            gpu_exp_layers,
            if gpu_exp_layers > 0 { first_gpu_exp } else { 0 },
            if gpu_exp_layers > 0 { last_gpu_exp } else { 0 },
            vram_used_mib,
            st.vram_free_mib()
        );

        Ok(NvGpuQwen4 {
            n_layers: c.n_layers,
            gpu_exp_layers,
            embed_dim: dim,
            vocab_size: vocab,
            max_seq_len: max_seq,
            eps: c.rms_norm_eps,
            idx_top_k: c.idx_top_k,
            idx_kpool: c.idx_kpool.max(1),
            upload_ms,
            vram_used_mib,
            q4k,
            state_slab_va,
            state_slab_bytes: state_total,
            token_history: Vec::with_capacity(max_seq.min(64)),
            ple_hist_pos: 0,
            graph_sys_va,
            graph_sys_pa,
            graph_vram_va,
            graph_bytes,
            handoffs,
            tail_first: seg_first,
            tail_last_no_logits: last_combine_slot,
            tail_head_start,
            tail_last_logits,
            tail_with_logits: true,
            ple_hpos_off,
            qsa_patches,
            qsa_sparse_armed: false,
            cur_va,
            idx_q_raw_va,
            rope_cos_va,
            rope_sin_va,
            logits_va,
            emb_sys_pa,
            ple_sys_pa,
            cur_sys_pa,
            top_idx_sys_pa,
            top_w_sys_pa,
            moe_out_sys_pa,
            argmax_sys_pa,
            idx_scores_sys_va,
            idx_scores_sys_pa,
            idx_sel_sys_va,
            idx_sel_sys_pa,
            moe_scratch: Qwen4MoeScratch::new(dim, c.ff_exp, c.n_experts_used),
            cur_host: vec![0.0; dim],
            moe_host: vec![0.0; dim],
            idx_rank: Vec::with_capacity(max_pools),
            idx_sel_host: Vec::with_capacity(c.idx_top_k + c.idx_kpool),
        })
    })?;

    unsafe {
        ACTIVE_Q4 = Some(engine);
    }
    ACTIVE_FLAG.store(true, Ordering::Release);
    Ok(true)
}

pub fn forward_token(
    model: &Qwen4ExpModel<'_>,
    token: u32,
    pos: usize,
    compute_logits: bool,
    out_logits: Option<&mut [f32]>,
    runner: &dyn ParallelRunner,
) -> Result<Option<u32>, String> {
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if pos >= g.max_seq_len {
        return Err(String::from("GPU KV cache context limit reached"));
    }

    // 1. CPU lookup of token_embd (8 KiB) and PLE n-gram Q5_0 hash rows (1,408 B -> 8 KiB).
    let emb_dst = unsafe { core::slice::from_raw_parts_mut(g.emb_sys_pa as *mut f32, g.embed_dim) };
    model.lookup_token_embd(token, emb_dst);
    flush_dma_pub(g.emb_sys_pa, g.embed_dim * 4);

    if model.config.ple_layer.is_some() {
        let ple_dst =
            unsafe { core::slice::from_raw_parts_mut(g.ple_sys_pa as *mut f32, g.embed_dim) };
        model.lookup_ple_embd(&g.token_history, token, ple_dst);
        flush_dma_pub(g.ple_sys_pa, g.embed_dim * 4);
    }
    g.token_history.push(token);

    let pos_u32 = pos as u32;
    let seq_len = pos + 1;
    let n_pool = seq_len / g.idx_kpool;
    let top_pools = g.idx_top_k / g.idx_kpool;
    let use_sparse = n_pool > top_pools;
    let n_sel_u32 = if use_sparse {
        (top_pools * g.idx_kpool + (seq_len - n_pool * g.idx_kpool)) as u32
    } else {
        seq_len as u32
    };

    // 2. Patch dynamic per-token fields in coherent sysmem QMD shadow.
    if let Some(off) = g.ple_hpos_off {
        unsafe {
            write_volatile((g.graph_sys_pa + off as u64) as *mut u32, g.ple_hist_pos as u32);
        }
        g.ple_hist_pos = (g.ple_hist_pos + 1) % 9;
    }
    for qp in &g.qsa_patches {
        unsafe {
            write_volatile((g.graph_sys_pa + qp.norm_pos_off as u64) as *mut u32, pos_u32);
            write_volatile((g.graph_sys_pa + qp.idx_pos_off as u64) as *mut u32, pos_u32);
            write_volatile(
                (g.graph_sys_pa + qp.attn_sel_off as u64) as *mut u64,
                if use_sparse { g.idx_sel_sys_va } else { 0 },
            );
            write_volatile((g.graph_sys_pa + qp.attn_natt_off as u64) as *mut u32, n_sel_u32);
        }
    }

    nvgpu_exec::with_compute(|st| {
        // Helper to re-stamp one tail QMD's release0 payload in VRAM when sparse launches bump sem_seq.
        let restamp_tail = |st: &mut ComputeState, slot: usize| -> Result<u32, String> {
            let (sva, t) = st.next_compute_sem();
            let off = (slot * SLOT_STRIDE) as u64;
            patch_qmd_raw(g.graph_sys_pa + off, |q| q.set_release0(sva, t));
            flush_dma_pub(g.graph_sys_pa + off, 256);
            st.dma_copy_sync(g.graph_vram_va + off, g.graph_sys_va + off, 256)?;
            Ok(t)
        };

        // Optional sparse QSA breakpoint wiring (only active when seq_len > 2048).
        if use_sparse && !g.qsa_sparse_armed {
            for qp in &g.qsa_patches {
                patch_qmd_raw(g.graph_sys_pa + (qp.norm_rope_slot * SLOT_STRIDE) as u64, |q| {
                    q.clear_dependent();
                });
            }
            g.qsa_sparse_armed = true;
        } else if !use_sparse && g.qsa_sparse_armed {
            for qp in &g.qsa_patches {
                let att_va = g.graph_vram_va + (qp.attn_slot * SLOT_STRIDE) as u64;
                patch_qmd_raw(g.graph_sys_pa + (qp.norm_rope_slot * SLOT_STRIDE) as u64, |q| {
                    q.clear_release0();
                    q.set_dependent(att_va);
                });
            }
            g.qsa_sparse_armed = false;
        }

        // Fast dense path reserves all semaphore payloads upfront -> ONE single ~46 us DMA/token!
        let mut pre_targets = [0u32; 48];
        let mut sh_targets = [0u32; 48];
        let mut tail_target = 0u32;
        if !use_sparse {
            for (i, h) in g.handoffs.iter().enumerate() {
                let (sva, pt) = st.next_compute_sem();
                pre_targets[i] = pt;
                patch_qmd_raw(g.graph_sys_pa + (h.pre_last * SLOT_STRIDE) as u64, |q| {
                    q.set_release0(sva, pt);
                });
                let (sva2, shtt) = st.next_compute_sem();
                sh_targets[i] = shtt;
                patch_qmd_raw(g.graph_sys_pa + (h.shexp_last * SLOT_STRIDE) as u64, |q| {
                    q.set_release0(sva2, shtt);
                });
            }
        }

        let last_comb_pa = g.graph_sys_pa + (g.tail_last_no_logits * SLOT_STRIDE) as u64;
        let head_va = g.graph_vram_va + (g.tail_head_start * SLOT_STRIDE) as u64;
        if compute_logits {
            if !g.tail_with_logits {
                patch_qmd_raw(last_comb_pa, |q| {
                    q.clear_release0();
                    q.set_dependent(head_va);
                });
                g.tail_with_logits = true;
            }
            if !use_sparse {
                let (tail_sva, tt) = st.next_compute_sem();
                tail_target = tt;
                patch_qmd_raw(g.graph_sys_pa + (g.tail_last_logits * SLOT_STRIDE) as u64, |q| {
                    q.set_release0(tail_sva, tt);
                });
            }
        } else {
            g.tail_with_logits = false;
            patch_qmd_raw(last_comb_pa, |q| {
                q.clear_dependent();
            });
            if !use_sparse {
                let (tail_sva, tt) = st.next_compute_sem();
                tail_target = tt;
                patch_qmd_raw(last_comb_pa, |q| {
                    q.set_release0(tail_sva, tt);
                });
            }
        }

        flush_dma_pub(g.graph_sys_pa, g.graph_bytes);
        st.dma_copy_sync(g.graph_vram_va, g.graph_sys_va, g.graph_bytes)?;

        // Helper to execute a segment [first..=last], transparently running QSA top-k indexer if >2048.
        let run_segment = |st: &mut ComputeState,
                           first: usize,
                           last: usize,
                           prebaked_target: u32,
                           qsa_rank: &mut Vec<(f32, usize)>,
                           qsa_sel: &mut Vec<u32>|
         -> Result<(), String> {
            let mut cur_start = first;
            if use_sparse {
                for qp in &g.qsa_patches {
                    if qp.norm_rope_slot >= cur_start && qp.norm_rope_slot <= last {
                        let qt = restamp_tail(st, qp.norm_rope_slot)?;
                        st.submit_qmd_chain_sync(
                            g.graph_vram_va + (cur_start * SLOT_STRIDE) as u64,
                            qt,
                            4000,
                            "q4_qsa_pre",
                        )?;
                        let mut mp = [0u8; 32];
                        wr64(&mut mp, 0, qp.idx_q_proj_va);
                        wr64(&mut mp, 8, g.cur_va);
                        wr64(&mut mp, 16, g.idx_q_raw_va);
                        wr32(&mut mp, 24, 512);
                        wr32(&mut mp, 28, g.embed_dim as u32);
                        st.launch_single_sync(&qk::K_MATVEC_BF16, g.q4k.mv_bf16, 512 / 4, 128, &mp)?;

                        let mut sp = [0u8; 60];
                        wr64(&mut sp, 0, g.idx_q_raw_va);
                        wr64(&mut sp, 8, qp.idx_q_norm_va);
                        wr64(&mut sp, 16, qp.idx_pooled_k_va);
                        wr64(&mut sp, 24, g.rope_cos_va);
                        wr64(&mut sp, 32, g.rope_sin_va);
                        wr64(&mut sp, 40, g.idx_scores_sys_va);
                        wr32(&mut sp, 48, pos_u32);
                        wr32(&mut sp, 52, n_pool as u32);
                        wrf32(&mut sp, 56, g.eps);
                        st.launch_single_sync(
                            &qk::K_Q4_IDX_SCORE_POOLS,
                            g.q4k.idx_score,
                            (n_pool as u32).div_ceil(4),
                            128,
                            &sp,
                        )?;
                        fence(Ordering::Acquire);
                        qsa_rank.clear();
                        for b in 0..n_pool {
                            let s = unsafe { read_volatile((g.idx_scores_sys_pa as *const f32).add(b)) };
                            qsa_rank.push((s, b));
                        }
                        qsa_rank.select_nth_unstable_by(top_pools, |a, b| {
                            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                        });
                        qsa_sel.clear();
                        for &(_, b) in &qsa_rank[..top_pools] {
                            let bt = (b * g.idx_kpool) as u32;
                            for o in 0..g.idx_kpool as u32 {
                                qsa_sel.push(bt + o);
                            }
                        }
                        for t in (n_pool * g.idx_kpool)..seq_len {
                            qsa_sel.push(t as u32);
                        }
                        qsa_sel.sort_unstable();
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                qsa_sel.as_ptr(),
                                g.idx_sel_sys_pa as *mut u32,
                                qsa_sel.len(),
                            );
                        }
                        flush_dma_pub(g.idx_sel_sys_pa, qsa_sel.len() * 4);
                        cur_start = qp.attn_slot;
                    }
                }
            }
            let end_t = if use_sparse {
                restamp_tail(st, last)?
            } else {
                prebaked_target
            };
            st.submit_qmd_chain_sync(
                g.graph_vram_va + (cur_start * SLOT_STRIDE) as u64,
                end_t,
                4000,
                "q4_seg",
            )
        };

        // 3. Execute all 40 layers with CPU+GPU overlap on every hybrid layer!
        for (i, h) in g.handoffs.iter().enumerate() {
            run_segment(
                st,
                h.pre_first,
                h.pre_last,
                pre_targets[i],
                &mut g.idx_rank,
                &mut g.idx_sel_host,
            )?;

            fence(Ordering::Acquire);
            let mut top_idx = [0usize; 8];
            let mut top_w = [0.0f32; 8];
            unsafe {
                for s in 0..8 {
                    top_idx[s] = read_volatile((g.top_idx_sys_pa as *const u32).add(s)) as usize;
                    top_w[s] = read_volatile((g.top_w_sys_pa as *const f32).add(s));
                }
                core::ptr::copy_nonoverlapping(
                    g.cur_sys_pa as *const f32,
                    g.cur_host.as_mut_ptr(),
                    g.embed_dim,
                );
            }

            // Launch GPU shared expert ASYNC while Ryzen evaluates the 8 routed experts!
            let sh_t = if use_sparse {
                restamp_tail(st, h.shexp_last)?
            } else {
                sh_targets[i]
            };
            st.submit_qmd_chain_async(g.graph_vram_va + (h.shexp_first * SLOT_STRIDE) as u64);

            model.eval_routed_experts(
                h.layer_idx,
                &g.cur_host,
                &top_idx,
                &top_w,
                &mut g.moe_host,
                runner,
                &mut g.moe_scratch,
            );
            unsafe {
                core::ptr::copy_nonoverlapping(
                    g.moe_host.as_ptr(),
                    g.moe_out_sys_pa as *mut f32,
                    g.embed_dim,
                );
            }
            flush_dma_pub(g.moe_out_sys_pa, g.embed_dim * 4);

            st.wait_compute_sem(sh_t, 4000, "q4_shexp")?;
        }

        // 4. Final combine (+ optional output_hc + 248,320-row lm_head + argmax).
        let tail_end = if compute_logits {
            g.tail_last_logits
        } else {
            g.tail_last_no_logits
        };
        run_segment(
            st,
            g.tail_first,
            tail_end,
            tail_target,
            &mut g.idx_rank,
            &mut g.idx_sel_host,
        )?;

        if !compute_logits {
            return Ok(None);
        }
        fence(Ordering::Acquire);
        let greedy = unsafe { read_volatile(g.argmax_sys_pa as *const u32) };
        if let Some(dst) = out_logits {
            let n = dst.len().min(g.vocab_size);
            let bytes = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4) };
            st.download_bytes_from_vram(g.logits_va, bytes)?;
        }
        Ok(Some(greedy))
    })
}
