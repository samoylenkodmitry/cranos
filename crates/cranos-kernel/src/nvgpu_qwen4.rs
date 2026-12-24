//! Hybrid bare-metal TU106M (RTX 2070) + Ryzen CPU inference engine for `Qwen4-35B-A3B` (`qwen4exp`).
//!
//! CranOS v0.14 architecture on an 8 GiB RTX 2070 Mobile (`~7,898 MiB` usable GDDR6 @ `339 GB/s`):
//! - Unified `B = 1..=8` batched hardware-chained `QMDV02_03` pipeline powering both fast
//!   long-context prefill and speculative draft verification with fused `dsum` quantization.
//! - Companion native `DFlash2` 5-layer GPU block-diffusion drafter (`nvgpu_dflash2.rs`) sharing
//!   target `token_embd` and `lm_head`, with zero-copy `attn_mix.cur` tap capture (`[20,24,28,32,36]`),
//!   2048-slot F16 SWA ring KV, and zero-copy DeltaNet/PLE/indexer rollback (`commit_batch`).
//! - Always-active dense weights + `output.weight` `lm_head` packed in one 2 MiB-huge-page VRAM
//!   slab (`Q8_0` exact, or optional `Q4_0` dense repack saving `~1,063 MiB` VRAM).
//! - Universal per-expert LFU-LRU VRAM slot cache (`ExpertVramCache`) across all 40 layers with
//!   dynamic `hit_cnt` indirect sysmem MoE QMDs and overlapped 16-core zero-alloc CPU misses.
//! - 8-warp split-K batched QSA attention (`1.88 ms` `B=1` / `2.81 ms` `B=8` at `ctx=2048`) with
//!   per-token dense/sparse selection and parallel in-chain GPU binary-search top-512 pooling.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering, fence};

use cranos_llm::quant::{SimdCaps, dequantize_row, f32_to_f16_slice};
use cranos_llm::{
    GgmlType, ParallelRunner, Qwen4ExpModel, Qwen4ExpState, Qwen4GroupedMoeScratch, Qwen4Mat,
    Qwen4Mixer, Qwen4MoeScratch,
};

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::nvgpu::flush_dma_pub;
use crate::nvgpu_dflash2::NvGpuDFlash2;
use crate::nvgpu_exec::{self, ComputeState, QmdV203, init_cbuf0_header};
use crate::nvgpu_kernels::{self, NvKernelBlob};
use crate::nvgpu_qwen4_b_kernels as qkb;
use crate::nvgpu_qwen4_cache::ExpertVramCache;
use crate::nvgpu_qwen4_v2_kernels as qk2;

pub(crate) const SLOT_STRIDE: usize = 768; // 256B QMDV02_03 + 512B cbuf0
const GRAPH_CACHE_SLOTS: usize = 6;
const HC_COUNT: usize = 4;
const MAX_BATCH: usize = 8;
const MTP_HEAD_SLOT: usize = 76;
const MAX_UNIQ_EXP: usize = 64;
const QMD_GRID_X_OFF: usize = 48; // CTA_RASTER_WIDTH MW(415:384)
pub(crate) const QMD_REL0_PAYLOAD_OFF: usize = 100; // RELEASE0_PAYLOAD MW(831:800)
const CBUF_GRID_X_OFF: usize = 256 + 0x0C; // %nctaid.x

/// Logit extraction mode for batched GPU `forward_batch` execution.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BatchLogitsMode {
    None,
    Last,
    AllGreedy,
    AllLogits,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadMode {
    None,
    Last,
    All,
}

impl BatchLogitsMode {
    fn head_mode(self) -> HeadMode {
        match self {
            Self::None => HeadMode::None,
            Self::Last => HeadMode::Last,
            Self::AllGreedy | Self::AllLogits => HeadMode::All,
        }
    }
}

// Runtime tunable config (updated via `POST /gpu/config`).
static CFG_DENSE_Q4: AtomicBool = AtomicBool::new(false);
static CFG_PROMOTE_MIN_FREQ: AtomicU16 = AtomicU16::new(2);
static CFG_MAX_PROMOTE: AtomicUsize = AtomicUsize::new(1);
static CFG_MAX_INFLIGHT_CE: AtomicUsize = AtomicUsize::new(2);
static CFG_CTX_OVERRIDE: AtomicUsize = AtomicUsize::new(0);
static CFG_MOE_SPEC_BUDGET: AtomicUsize = AtomicUsize::new(0);
static CFG_DFLASH_ENABLED: AtomicBool = AtomicBool::new(true);
static CFG_DFLASH_Q4: AtomicBool = AtomicBool::new(true);
static CFG_DFLASH_ADAPTIVE: AtomicBool = AtomicBool::new(true);
static CFG_DFLASH_DRAFT_MAX: AtomicUsize = AtomicUsize::new(7);
static CFG_DFLASH_P_MIN_X100: AtomicUsize = AtomicUsize::new(0);
static CFG_MTP_ENABLED: AtomicBool = AtomicBool::new(true);
static CFG_MTP_DRAFT_MAX: AtomicUsize = AtomicUsize::new(2);
static CFG_CPU_WORKERS: AtomicUsize = AtomicUsize::new(0);
static CFG_QMD_PROF: AtomicBool = AtomicBool::new(false);
static CFG_CACHE_MIB: AtomicUsize = AtomicUsize::new(0);

fn eff_cpu_runner() -> crate::llm_session::SmpRunner {
    let cfg = CFG_CPU_WORKERS.load(Ordering::Relaxed);
    let n = if cfg == 0 {
        crate::smp::physical_cores().min(crate::smp::online_cores()).max(1)
    } else {
        cfg.min(crate::smp::physical_cores()).max(1)
    };
    crate::llm_session::SmpRunner::new(n)
}

pub struct Qwen4ConfigSnapshot {
    pub dense_q4: bool,
    pub promote_min_freq: u16,
    pub max_promote_per_layer: usize,
    pub max_inflight_ce: usize,
    pub ctx_override: usize,
    pub moe_spec_budget: usize,
    pub dflash_enabled: bool,
    pub dflash_q4: bool,
    pub dflash_adaptive: bool,
    pub dflash_draft_max: usize,
    pub dflash_p_min_x100: usize,
    pub mtp_enabled: bool,
    pub mtp_draft_max: usize,
    pub cpu_workers: usize,
    pub qmd_prof: bool,
    /// The memory for the experts on the card. 0: all of it.
    pub cache_mib: usize,
}

#[derive(Default)]
pub struct Qwen4ConfigUpdate {
    pub dense_q4: Option<bool>,
    pub promote_min_freq: Option<u16>,
    pub max_promote_per_layer: Option<usize>,
    pub max_inflight_ce: Option<usize>,
    pub ctx_override: Option<usize>,
    pub moe_spec_budget: Option<usize>,
    pub dflash_enabled: Option<bool>,
    pub dflash_q4: Option<bool>,
    pub dflash_adaptive: Option<bool>,
    pub dflash_draft_max: Option<usize>,
    pub dflash_p_min_x100: Option<usize>,
    pub mtp_enabled: Option<bool>,
    pub mtp_draft_max: Option<usize>,
    pub cpu_workers: Option<usize>,
    pub qmd_prof: Option<bool>,
    pub cache_mib: Option<usize>,
}

pub fn get_config() -> Qwen4ConfigSnapshot {
    Qwen4ConfigSnapshot {
        dense_q4: CFG_DENSE_Q4.load(Ordering::Relaxed),
        promote_min_freq: CFG_PROMOTE_MIN_FREQ.load(Ordering::Relaxed),
        max_promote_per_layer: CFG_MAX_PROMOTE.load(Ordering::Relaxed),
        max_inflight_ce: CFG_MAX_INFLIGHT_CE.load(Ordering::Relaxed),
        ctx_override: CFG_CTX_OVERRIDE.load(Ordering::Relaxed),
        moe_spec_budget: CFG_MOE_SPEC_BUDGET.load(Ordering::Relaxed),
        dflash_enabled: CFG_DFLASH_ENABLED.load(Ordering::Relaxed),
        dflash_q4: CFG_DFLASH_Q4.load(Ordering::Relaxed),
        dflash_adaptive: CFG_DFLASH_ADAPTIVE.load(Ordering::Relaxed),
        dflash_draft_max: CFG_DFLASH_DRAFT_MAX.load(Ordering::Relaxed),
        dflash_p_min_x100: CFG_DFLASH_P_MIN_X100.load(Ordering::Relaxed),
        mtp_enabled: CFG_MTP_ENABLED.load(Ordering::Relaxed),
        mtp_draft_max: CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed),
        cpu_workers: CFG_CPU_WORKERS.load(Ordering::Relaxed),
        qmd_prof: CFG_QMD_PROF.load(Ordering::Relaxed),
        cache_mib: CFG_CACHE_MIB.load(Ordering::Relaxed),
    }
}

pub fn dflash_adaptive() -> bool {
    CFG_DFLASH_ADAPTIVE.load(Ordering::Relaxed)
        && unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref().is_some_and(NvGpuQwen4::dflash_ready) }
}

pub fn set_config(u: Qwen4ConfigUpdate) {
    if let Some(v) = u.dense_q4 {
        CFG_DENSE_Q4.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.promote_min_freq {
        CFG_PROMOTE_MIN_FREQ.store(v.max(1), Ordering::Relaxed);
    }
    if let Some(v) = u.max_promote_per_layer {
        CFG_MAX_PROMOTE.store(v.min(8), Ordering::Relaxed);
    }
    if let Some(v) = u.max_inflight_ce {
        CFG_MAX_INFLIGHT_CE.store(v.clamp(1, 8), Ordering::Relaxed);
    }
    if let Some(v) = u.ctx_override {
        CFG_CTX_OVERRIDE.store(if v == 0 { 0 } else { v.clamp(512, 32768) }, Ordering::Relaxed);
    }
    if let Some(v) = u.moe_spec_budget {
        CFG_MOE_SPEC_BUDGET.store(v.min(64), Ordering::Relaxed);
    }
    if let Some(v) = u.dflash_enabled {
        CFG_DFLASH_ENABLED.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.dflash_q4 {
        CFG_DFLASH_Q4.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.dflash_adaptive {
        CFG_DFLASH_ADAPTIVE.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.dflash_draft_max {
        CFG_DFLASH_DRAFT_MAX.store(v.min(7), Ordering::Relaxed);
    }
    if let Some(v) = u.dflash_p_min_x100 {
        CFG_DFLASH_P_MIN_X100.store(v.min(99), Ordering::Relaxed);
    }
    if let Some(v) = u.mtp_enabled {
        CFG_MTP_ENABLED.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.mtp_draft_max {
        CFG_MTP_DRAFT_MAX.store(v.clamp(1, 4), Ordering::Relaxed);
    }
    if let Some(v) = u.cpu_workers {
        CFG_CPU_WORKERS.store(v.min(64), Ordering::Relaxed);
    }
    if let Some(v) = u.qmd_prof {
        CFG_QMD_PROF.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.cache_mib {
        CFG_CACHE_MIB.store(v, Ordering::Relaxed);
    }
    if let Some(g) = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() } {
        g.cache.set_tuning(
            CFG_PROMOTE_MIN_FREQ.load(Ordering::Relaxed),
            CFG_MAX_PROMOTE.load(Ordering::Relaxed),
            CFG_MAX_INFLIGHT_CE.load(Ordering::Relaxed),
        );
        if u.cache_mib.is_some() {
            g.cache.set_limit(CFG_CACHE_MIB.load(Ordering::Relaxed) as u64);
        }
    }
}

pub fn effective_max_seq_len(default_seq: usize) -> usize {
    let ov = CFG_CTX_OVERRIDE.load(Ordering::Relaxed);
    if ov > 0 { ov } else { default_seq }
}

#[derive(Clone, Copy)]
pub(crate) struct DenseMat {
    pub(crate) qs: u64,
    pub(crate) ds: u64,
    pub(crate) is_q4: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct DenseMmKernels {
    pub(crate) mm_q8_b: u64,
    pub(crate) mm_q4_b: u64,
    pub(crate) mm_q4_16r: u64,
    pub(crate) mm_q4_8r: u64,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn push_mm_dense_qmd(
    cb: &mut ChainBuilder,
    mk: DenseMmKernels,
    mat: DenseMat,
    xqs: u64,
    xds: u64,
    xdsum: u64,
    out: u64,
    rows: u32,
    cols: u32,
    b: u32,
) -> usize {
    if mat.is_q4 {
        let mut p = [0u8; 60];
        wr64(&mut p, 0, mat.qs);
        wr64(&mut p, 8, mat.ds);
        wr64(&mut p, 16, xqs);
        wr64(&mut p, 24, xds);
        wr64(&mut p, 32, xdsum);
        wr64(&mut p, 40, out);
        wr32(&mut p, 48, rows);
        wr32(&mut p, 52, cols);
        wr32(&mut p, 56, b);
        if b == 1 {
            cb.push(&qk2::K_MATMUL_Q4_0_DP4A_B, mk.mm_q4_b, rows.div_ceil(8), 128, &p)
        } else if rows <= 512 && cols >= 2048 {
            cb.push(&qk2::K_MATMUL_Q4_0_DP4A_B_8R, mk.mm_q4_8r, rows.div_ceil(8), 256, &p)
        } else if rows < 12288 {
            cb.push(&qk2::K_MATMUL_Q4_0_DP4A_B_16R, mk.mm_q4_16r, rows.div_ceil(16), 128, &p)
        } else {
            cb.push(&qk2::K_MATMUL_Q4_0_DP4A_B, mk.mm_q4_b, rows.div_ceil(32), 128, &p)
        }
    } else {
        let gx = if b == 1 { rows.div_ceil(8) } else { rows.div_ceil(16) };
        let mut p = [0u8; 52];
        wr64(&mut p, 0, mat.qs);
        wr64(&mut p, 8, mat.ds);
        wr64(&mut p, 16, xqs);
        wr64(&mut p, 24, xds);
        wr64(&mut p, 32, out);
        wr32(&mut p, 40, rows);
        wr32(&mut p, 44, cols);
        wr32(&mut p, 48, b);
        cb.push(&qk2::K_MATMUL_Q8_0_DP4A_B, mk.mm_q8_b, gx, 128, &p)
    }
}

#[derive(Clone, Copy)]
struct Q4Kernels {
    init_hc_b: u64,
    hc_norm_q_b: u64,
    hc_lo_silu_q_b: u64,
    hc_pre_mix_q_b: u64,
    hc_combine_b: u64,
    hc_combine_nq_b: u64,
    ple_conv_b: u64,
    gdn_conv_b: u64,
    gdn_step_b: u64,
    qsa_norm_rope_b: u64,
    qsa_attn_b: u64,
    qsa_attn_sk_part: u64,
    qsa_attn_sk_reduce: u64,
    idx_pool_upd_b: u64,
    idx_score_b: u64,
    idx_top_b: u64,
    router_top8_b: u64,
    argmax_b: u64,
    rmsnorm_q_b: u64,
    repack_q4: u64,
    quant_q8_rows: u64,
    mm: DenseMmKernels,
    mm_bf16_b: u64,
    mm_bf16_b_sk4: u64,
    moe_q4k_gu: u64,
    moe_q4k_dn: u64,
    moe_q5k_gu: u64,
    moe_q5k_dn: u64,
    moe_q2k_gu: u64,
    moe_q2k_dn: u64,
    moe_q6k_gu: u64,
    moe_q6k_dn: u64,
    moe_q8raw_gu: u64,
    moe_q8raw_dn: u64,
    moe_iq4xs_gu: u64,
    moe_iq4xs_dn: u64,
    silu_mul_q_slot: u64,
    swiglu_ilv_q: u64,
    f32_add_b: u64,
}

impl Q4Kernels {
    fn upload(st: &mut ComputeState) -> Result<Self, String> {
        Ok(Self {
            init_hc_b: st.upload_kernel_blob(&qkb::K_Q4_INIT_HC_B)?,
            hc_norm_q_b: st.upload_kernel_blob(&qkb::K_Q4_HC_NORM_QUANT_B)?,
            hc_lo_silu_q_b: st.upload_kernel_blob(&qkb::K_Q4_HC_LO_SILU_QUANT_B)?,
            hc_pre_mix_q_b: st.upload_kernel_blob(&qkb::K_Q4_HC_PRE_MIX_QUANT_B)?,
            hc_combine_b: st.upload_kernel_blob(&qkb::K_Q4_HC_COMBINE_B)?,
            hc_combine_nq_b: st.upload_kernel_blob(&qkb::K_Q4_HC_COMBINE_NORM_QUANT_B)?,
            ple_conv_b: st.upload_kernel_blob(&qkb::K_Q4_PLE_GATE_CONV_ADD_B)?,
            gdn_conv_b: st.upload_kernel_blob(&qkb::K_Q4_GDN_CONV_SILU_B)?,
            gdn_step_b: st.upload_kernel_blob(&qk2::K_Q4_GDN_STEP_B)?,
            qsa_norm_rope_b: st.upload_kernel_blob(&qkb::K_Q4_QSA_NORM_ROPE_KV_B)?,
            qsa_attn_b: st.upload_kernel_blob(&qkb::K_Q4_QSA_ATTN_F16_HD256_B)?,
            qsa_attn_sk_part: st.upload_kernel_blob(&qkb::K_Q4_QSA_ATTN_F16_HD256_SK_PART)?,
            qsa_attn_sk_reduce: st.upload_kernel_blob(&qkb::K_Q4_QSA_ATTN_F16_HD256_SK_REDUCE)?,
            idx_pool_upd_b: st.upload_kernel_blob(&qkb::K_Q4_IDX_POOL_UPDATE_B)?,
            idx_score_b: st.upload_kernel_blob(&qkb::K_Q4_IDX_SCORE_POOLS_B)?,
            idx_top_b: st.upload_kernel_blob(&qkb::K_Q4_IDX_TOP_POOLS_B)?,
            router_top8_b: st.upload_kernel_blob(&qkb::K_Q4_ROUTER_TOP8_SOFTMAX_B)?,
            argmax_b: st.upload_kernel_blob(&qkb::K_Q4_ARGMAX_F32_B)?,
            rmsnorm_q_b: st.upload_kernel_blob(&qkb::K_Q4_RMSNORM_QUANT_B)?,
            repack_q4: st.upload_kernel_blob(&qk2::K_REPACK_Q8_0_TO_Q4_0)?,
            quant_q8_rows: st.upload_kernel_blob(&qk2::K_Q4_QUANT_Q8_0_ROWS)?,
            mm: DenseMmKernels {
                mm_q8_b: st.upload_kernel_blob(&qk2::K_MATMUL_Q8_0_DP4A_B)?,
                mm_q4_b: st.upload_kernel_blob(&qk2::K_MATMUL_Q4_0_DP4A_B)?,
                mm_q4_16r: st.upload_kernel_blob(&qk2::K_MATMUL_Q4_0_DP4A_B_16R)?,
                mm_q4_8r: st.upload_kernel_blob(&qk2::K_MATMUL_Q4_0_DP4A_B_8R)?,
            },
            mm_bf16_b: st.upload_kernel_blob(&qk2::K_MATMUL_BF16_B)?,
            mm_bf16_b_sk4: st.upload_kernel_blob(&qk2::K_MATMUL_BF16_B_SK4)?,
            moe_q4k_gu: st.upload_kernel_blob(&qk2::K_MOE_Q4_K_GU_SLOT)?,
            moe_q4k_dn: st.upload_kernel_blob(&qk2::K_MOE_Q4_K_DN_SLOT)?,
            moe_q5k_gu: st.upload_kernel_blob(&qk2::K_MOE_Q5_K_GU_SLOT)?,
            moe_q5k_dn: st.upload_kernel_blob(&qk2::K_MOE_Q5_K_DN_SLOT)?,
            moe_q2k_gu: st.upload_kernel_blob(&qk2::K_MOE_Q2_K_GU_SLOT)?,
            moe_q2k_dn: st.upload_kernel_blob(&qk2::K_MOE_Q2_K_DN_SLOT)?,
            moe_q6k_gu: st.upload_kernel_blob(&qk2::K_MOE_Q6_K_GU_SLOT)?,
            moe_q6k_dn: st.upload_kernel_blob(&qk2::K_MOE_Q6_K_DN_SLOT)?,
            moe_q8raw_gu: st.upload_kernel_blob(&qk2::K_MOE_Q8_0_RAW_GU_SLOT)?,
            moe_q8raw_dn: st.upload_kernel_blob(&qk2::K_MOE_Q8_0_RAW_DN_SLOT)?,
            moe_iq4xs_gu: st.upload_kernel_blob(&qk2::K_MOE_IQ4_XS_GU_SLOT)?,
            moe_iq4xs_dn: st.upload_kernel_blob(&qk2::K_MOE_IQ4_XS_DN_SLOT)?,
            silu_mul_q_slot: st.upload_kernel_blob(&qk2::K_Q4_SILU_MUL_QUANT_SLOT)?,
            swiglu_ilv_q: st.upload_kernel_blob(&qk2::K_Q4_SWIGLU_INTERLEAVED_QUANT)?,
            f32_add_b: st.upload_kernel_blob(&qk2::K_Q4_F32_ADD_B)?,
        })
    }

    fn moe_gu(&self, ty: GgmlType, ncols: u32) -> (&'static NvKernelBlob, u64, u32, u32) {
        match ty {
            GgmlType::Q4K => (&qk2::K_MOE_Q4_K_GU_SLOT, self.moe_q4k_gu, ncols / 256, 16),
            GgmlType::Q5K => (&qk2::K_MOE_Q5_K_GU_SLOT, self.moe_q5k_gu, ncols / 256, 16),
            GgmlType::Q2K => (&qk2::K_MOE_Q2_K_GU_SLOT, self.moe_q2k_gu, ncols / 256, 16),
            GgmlType::Q6K => (&qk2::K_MOE_Q6_K_GU_SLOT, self.moe_q6k_gu, ncols / 256, 4),
            GgmlType::Q8_0 => (&qk2::K_MOE_Q8_0_RAW_GU_SLOT, self.moe_q8raw_gu, ncols / 32, 4),
            GgmlType::Iq4Xs => (&qk2::K_MOE_IQ4_XS_GU_SLOT, self.moe_iq4xs_gu, ncols / 256, 16),
            _ => unreachable!("checked by ExpertVramCache"),
        }
    }

    fn moe_dn(&self, ty: GgmlType, ncols: u32) -> (&'static NvKernelBlob, u64, u32, u32) {
        match ty {
            GgmlType::Q4K => (&qk2::K_MOE_Q4_K_DN_SLOT, self.moe_q4k_dn, ncols / 256, 16),
            GgmlType::Q5K => (&qk2::K_MOE_Q5_K_DN_SLOT, self.moe_q5k_dn, ncols / 256, 16),
            GgmlType::Q2K => (&qk2::K_MOE_Q2_K_DN_SLOT, self.moe_q2k_dn, ncols / 256, 16),
            GgmlType::Q6K => (&qk2::K_MOE_Q6_K_DN_SLOT, self.moe_q6k_dn, ncols / 256, 4),
            GgmlType::Q8_0 => (&qk2::K_MOE_Q8_0_RAW_DN_SLOT, self.moe_q8raw_dn, ncols / 32, 4),
            GgmlType::Iq4Xs => (&qk2::K_MOE_IQ4_XS_DN_SLOT, self.moe_iq4xs_dn, ncols / 256, 16),
            _ => unreachable!("checked by ExpertVramCache"),
        }
    }
}

/// Bump sub-allocator inside one contiguous 2 MiB-huge-page VRAM slab (zero alignment waste).
pub(crate) struct VramSlab {
    base: u64,
    cur: u64,
    end: u64,
}

impl VramSlab {
    pub(crate) fn new(st: &mut ComputeState, bytes: u64) -> Result<Self, String> {
        let sz = (bytes + (2 << 20) - 1) & !((2 << 20) - 1);
        let (base, _) = st.alloc_vram_mapped(sz, 2 << 20)?;
        Ok(Self {
            base,
            cur: base,
            end: base + sz,
        })
    }

    pub(crate) fn alloc(&mut self, bytes: u64, align: u64) -> Result<u64, String> {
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
pub(crate) fn wr32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(crate) fn wr64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(crate) fn wrf32(buf: &mut [u8], off: usize, v: f32) {
    wr32(buf, off, v.to_bits());
}

#[inline]
fn round_f32_to_i8(v: f32) -> i8 {
    let r = if v >= 0.0 {
        (v + 0.5) as i32
    } else {
        (v - 0.5) as i32
    };
    r.clamp(-127, 127) as i8
}

#[inline]
fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

fn upload_raw(st: &mut ComputeState, slab: &mut VramSlab, data: &[u8]) -> Result<u64, String> {
    let va = slab.alloc(data.len() as u64, 256)?;
    st.upload_bytes_to_vram(va, data)?;
    Ok(va)
}

pub(crate) fn upload_f32(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    data: &[f32],
) -> Result<u64, String> {
    let bytes = unsafe { core::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    upload_raw(st, slab, bytes)
}

fn upload_as_bf16(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    mat: Qwen4Mat<'_>,
    row_f32: &mut Vec<f32>,
) -> Result<u64, String> {
    if mat.ty == GgmlType::Bf16 {
        return upload_raw(st, slab, mat.data);
    }
    let total = mat.rows * mat.cols;
    let va = slab.alloc((total as u64) * 2, 256)?;
    let row_bytes = mat.data.len() / mat.rows.max(1);
    row_f32.resize(mat.cols, 0.0);
    let mut tmp = vec![0u8; total * 2];
    for r in 0..mat.rows {
        dequantize_row(mat.ty, &mat.data[r * row_bytes..(r + 1) * row_bytes], row_f32);
        let dst = &mut tmp[r * mat.cols * 2..(r + 1) * mat.cols * 2];
        for (c, &v) in row_f32.iter().enumerate() {
            dst[c * 2..c * 2 + 2].copy_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
        }
    }
    st.upload_bytes_to_vram(va, &tmp)?;
    Ok(va)
}

fn upload_f32_as_bf16(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    data: &[f32],
) -> Result<u64, String> {
    let va = slab.alloc((data.len() as u64) * 2, 256)?;
    let mut tmp = vec![0u8; data.len() * 2];
    for (i, &v) in data.iter().enumerate() {
        tmp[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    st.upload_bytes_to_vram(va, &tmp)?;
    Ok(va)
}

pub(crate) struct UploadStage {
    raw_va: u64,
    q8_qs_va: u64,
    q8_ds_va: u64,
    chunk_blocks: usize,
    repack_q4_prog: u64,
    row_f32: Vec<f32>,
    q8_buf: Vec<u8>,
}

fn repack_raw_q8_chunk(
    st: &mut ComputeState,
    stg: &UploadStage,
    raw_q8: &[u8],
    dst_qs: u64,
    dst_ds: u64,
    blk_offset: usize,
    want_q4: bool,
) -> Result<(), String> {
    let take = raw_q8.len() / 34;
    if take == 0 {
        return Ok(());
    }
    st.upload_bytes_to_vram(stg.raw_va, raw_q8)?;
    let prog_q8 = st.kernels.repack_q8_0;
    if !want_q4 {
        let mut p = [0u8; 28];
        wr64(&mut p, 0, stg.raw_va);
        wr64(&mut p, 8, dst_qs + (blk_offset as u64) * 32);
        wr64(&mut p, 16, dst_ds + (blk_offset as u64) * 2);
        wr32(&mut p, 24, take as u32);
        st.launch_single_sync(
            &nvgpu_kernels::K_REPACK_Q8_0,
            prog_q8,
            (take as u32).div_ceil(128),
            128,
            &p,
        )?;
    } else {
        let mut p = [0u8; 28];
        wr64(&mut p, 0, stg.raw_va);
        wr64(&mut p, 8, stg.q8_qs_va);
        wr64(&mut p, 16, stg.q8_ds_va);
        wr32(&mut p, 24, take as u32);
        st.launch_single_sync(
            &nvgpu_kernels::K_REPACK_Q8_0,
            prog_q8,
            (take as u32).div_ceil(128),
            128,
            &p,
        )?;
        let mut p4 = [0u8; 36];
        wr64(&mut p4, 0, stg.q8_qs_va);
        wr64(&mut p4, 8, stg.q8_ds_va);
        wr64(&mut p4, 16, dst_qs + (blk_offset as u64) * 16);
        wr64(&mut p4, 24, dst_ds + (blk_offset as u64) * 2);
        wr32(&mut p4, 32, take as u32);
        st.launch_single_sync(
            &qk2::K_REPACK_Q8_0_TO_Q4_0,
            stg.repack_q4_prog,
            (take as u32).div_ceil(4),
            128,
            &p4,
        )?;
    }
    Ok(())
}

fn upload_dense_mat_into(
    st: &mut ComputeState,
    mat: Qwen4Mat<'_>,
    use_q4: bool,
    qs: u64,
    ds: u64,
    base_blk: usize,
    stg: &mut UploadStage,
) -> Result<(), String> {
    let blks_per_row = mat.cols / 32;
    let total = mat.rows * blks_per_row;
    let chunk_cap = if use_q4 {
        stg.chunk_blocks & !3
    } else {
        stg.chunk_blocks
    };
    if mat.ty == GgmlType::Q8_0 {
        if mat.data.len() != total * 34 {
            return Err(format!(
                "invalid Q8_0 len {} for {}x{}",
                mat.data.len(),
                mat.rows,
                mat.cols
            ));
        }
        let mut done = 0usize;
        while done < total {
            let take = (total - done).min(chunk_cap);
            repack_raw_q8_chunk(
                st,
                stg,
                &mat.data[done * 34..(done + take) * 34],
                qs,
                ds,
                base_blk + done,
                use_q4,
            )?;
            done += take;
        }
    } else {
        let row_bytes = mat.data.len() / mat.rows.max(1);
        stg.row_f32.resize(mat.cols, 0.0);
        let rows_per_chunk = (chunk_cap / blks_per_row).max(1).min(mat.rows);
        let need_buf = rows_per_chunk * blks_per_row * 34;
        if stg.q8_buf.len() < need_buf {
            stg.q8_buf.resize(need_buf, 0);
        }
        let caps = SimdCaps::detect();
        let mut r_done = 0usize;
        let mut d_vals = vec![0.0f32; blks_per_row];
        let mut d_f16 = vec![0u16; blks_per_row];
        while r_done < mat.rows {
            let r_take = (mat.rows - r_done).min(rows_per_chunk);
            for ri in 0..r_take {
                let r = r_done + ri;
                dequantize_row(
                    mat.ty,
                    &mat.data[r * row_bytes..(r + 1) * row_bytes],
                    &mut stg.row_f32,
                );
                for b in 0..blks_per_row {
                    let s = &stg.row_f32[b * 32..b * 32 + 32];
                    let mut amax = 0.0f32;
                    for &v in s {
                        let a = v.abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                    d_vals[b] = amax / 127.0;
                }
                f32_to_f16_slice(&d_vals, &mut d_f16, caps);
                for b in 0..blks_per_row {
                    let off = (ri * blks_per_row + b) * 34;
                    stg.q8_buf[off..off + 2].copy_from_slice(&d_f16[b].to_le_bytes());
                    let inv = if d_vals[b] > 0.0 { 1.0 / d_vals[b] } else { 0.0 };
                    let s = &stg.row_f32[b * 32..b * 32 + 32];
                    for i in 0..32 {
                        stg.q8_buf[off + 2 + i] = round_f32_to_i8(s[i] * inv) as u8;
                    }
                }
            }
            let chunk_bytes = r_take * blks_per_row * 34;
            repack_raw_q8_chunk(
                st,
                stg,
                &stg.q8_buf[..chunk_bytes],
                qs,
                ds,
                base_blk + r_done * blks_per_row,
                use_q4,
            )?;
            r_done += r_take;
        }
    }
    Ok(())
}

pub(crate) fn upload_dense_group(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    mats: &[Qwen4Mat<'_>],
    want_q4: bool,
    stg: &mut UploadStage,
) -> Result<DenseMat, String> {
    let cols = mats.first().ok_or_else(|| String::from("empty dense group"))?.cols;
    if (cols % 32) != 0 {
        return Err(format!("dense mat cols {} not multiple of 32", cols));
    }
    for m in mats {
        if m.cols != cols {
            return Err(format!("dense group incompatible cols {} vs {}", cols, m.cols));
        }
    }
    let use_q4 = want_q4 && (cols % 128) == 0;
    let blks_per_row = cols / 32;
    let total: usize = mats.iter().map(|m| m.rows * blks_per_row).sum();
    let qs_stride = if use_q4 { 16u64 } else { 32u64 };
    let qs = slab.alloc((total as u64) * qs_stride, 256)?;
    let ds = slab.alloc((total as u64) * 2, 256)?;
    let mut base_blk = 0usize;
    for &m in mats {
        upload_dense_mat_into(st, m, use_q4, qs, ds, base_blk, stg)?;
        base_blk += m.rows * blks_per_row;
    }
    Ok(DenseMat {
        qs,
        ds,
        is_q4: use_q4,
    })
}

pub(crate) fn upload_dense_mat(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    mat: Qwen4Mat<'_>,
    want_q4: bool,
    stg: &mut UploadStage,
) -> Result<DenseMat, String> {
    upload_dense_group(st, slab, &[mat], want_q4, stg)
}

pub(crate) struct ChainBuilder {
    pub(crate) base_va: u64,
    pub(crate) base_pa: u64,
    pub(crate) count: usize,
    pub(crate) cap: usize,
    pub(crate) chain_open: bool,
    ts_base_va: u64,
    ts_tag_base: u32,
    names: Vec<&'static str>,
}

impl ChainBuilder {
    pub(crate) fn new(base_va: u64, base_pa: u64, cap: usize) -> Self {
        Self {
            base_va,
            base_pa,
            count: 0,
            cap,
            chain_open: false,
            ts_base_va: 0,
            ts_tag_base: 0,
            names: Vec::new(),
        }
    }

    fn with_prof(base_va: u64, base_pa: u64, cap: usize, ts_base_va: u64, ts_tag_base: u32) -> Self {
        Self {
            base_va,
            base_pa,
            count: 0,
            cap,
            chain_open: false,
            ts_base_va,
            ts_tag_base,
            names: if ts_base_va != 0 {
                Vec::with_capacity(cap)
            } else {
                Vec::new()
            },
        }
    }

    pub(crate) fn push(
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
        let mut qmd = QmdV203::build_kernel(kern, prog_va, cbuf_va, grid_x, block_x);
        if self.ts_base_va != 0 {
            qmd.set_release1_timestamp(
                self.ts_base_va + (idx as u64) * 16,
                self.ts_tag_base + idx as u32,
            );
            self.names.push(kern.name);
        }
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

    pub(crate) fn end_segment(&mut self) -> usize {
        assert!(self.count > 0);
        self.chain_open = false;
        self.count - 1
    }

    pub(crate) fn param_off(&self, slot: usize, rel: usize) -> usize {
        slot * SLOT_STRIDE + 256 + 0x160 + rel
    }
}

#[inline]
pub(crate) fn patch_qmd_raw(pa: u64, f: impl FnOnce(&mut QmdV203)) {
    let mut q = QmdV203::zeroed();
    unsafe {
        core::ptr::copy_nonoverlapping(pa as *const u8, q.bytes.as_mut_ptr(), 256);
    }
    f(&mut q);
    unsafe {
        core::ptr::copy_nonoverlapping(q.bytes.as_ptr(), pa as *mut u8, 256);
    }
}

#[inline]
fn set_slot_grid_x(pa: u64, gx: u32) {
    patch_qmd_raw(pa, |q| q.set_grid_x(gx));
    unsafe {
        write_volatile((pa + CBUF_GRID_X_OFF as u64) as *mut u32, gx);
    }
}

#[derive(Clone, Copy)]
struct HcGpu {
    norm: u64,
    di: DenseMat,
    up: DenseMat,
}

#[derive(Clone, Copy)]
struct PleGpu {
    key: DenseMat,
    val: DenseMat,
    nk: u64,
    nq: u64,
    nc: u64,
    conv: u64,
}

#[derive(Clone, Copy)]
enum MixerGpu {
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
struct LayerGpu {
    hc_attn: HcGpu,
    hc_ffn: HcGpu,
    ple: Option<PleGpu>,
    mixer: MixerGpu,
    router: u64,
    shexp_inp: u64,
    shexp_gu: DenseMat,
    shexp_d: DenseMat,
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    has_gpu_cache: bool,
    tap_slot: Option<usize>,
}

struct ActAddrs {
    res_hc: u64,
    hc_xn: u64,
    hc_lo: u64,
    hc_lo_silu: u64,
    hc_gate: u64,
    cur: u64,
    block_out: u64,
    ple_key: u64,
    ple_val: u64,
    ple_hist: u64,
    ple_tmp_norm: u64,
    z_out: u64,
    q_full: u64,
    q_out: u64,
    idx_q_raw: u64,
    idx_scores: u64,
    idx_sel: u64,
    router: u64,
    moe_gate: u64,
    moe_up: u64,
    moe_qs: u64,
    moe_ds: u64,
    shexp_gu: u64,
    shexp_qs: u64,
    shexp_ds: u64,
    shexp_out: u64,
    shexp_scalar: u64,
    act_qs: u64,
    act_ds: u64,
    act_dsum: u64,
    tap_va: u64,
    logits: u64,
    rope_cos: u64,
    rope_sin: u64,
    out_hc_norm: u64,
    out_hc_down: u64,
    out_hc_up: u64,
    lm_head: DenseMat,
    emb_sys_va: u64,
    ple_sys_va: u64,
    cur_sys_va: u64,
    moe_out_sys_va: u64,
    top_idx_sys_va: u64,
    top_w_sys_va: u64,
    argmax_sys_va: u64,
    slot_g_sys_va: u64,
    slot_u_sys_va: u64,
    slot_d_sys_va: u64,
    slot_mask_sys_va: u64,
    slot_tokw_sys_va: u64,
}

struct LayerHandoff {
    layer_idx: usize,
    has_gpu_cache: bool,
    merged_gu: bool,
    g_cta: u32,
    u_cta: u32,
    d_cta: u32,
    pre_first_add: usize,
    pre_first_skip: usize,
    pre_last: usize,
    shexp_first: usize,
    shexp_last_nocache: usize,
}

struct QsaPatch {
    norm_rope_slot: usize,
    idx_q_slot: usize,
    idx_sc_slot: usize,
    idx_top_slot: usize,
    attn_slot: usize,
    sk_part_slot: Option<usize>,
    idx_pos_off: usize,
    norm_pos_off: usize,
    idx_sc_pos_off: usize,
    idx_top_pos_off: usize,
    attn_sel_off: usize,
    attn_pos_off: usize,
    sk_sel_off: usize,
    sk_pos_off: usize,
}

#[derive(Default, Clone, Copy)]
struct Qwen4Prof {
    tokens: u64,
    batches: u64,
    emb_ns: u64,
    patch_dma_ns: u64,
    gpu_pre_ns: u64,
    overlap_cpu_ns: u64,
    overlap_wait_ns: u64,
    tail_ns: u64,
    commit_ns: u64,
    gpu_only_layers: u64,
    total_layers: u64,
    sparse_tokens: u64,
    rebuilds: u64,
}

struct MtpRuntime {
    state: Qwen4ExpState,
    hc_dim: usize,
    pos: usize,
    has_prev: bool,
    h_prev: Vec<f32>,
    h_tmp: Vec<f32>,
    cur: Vec<f32>,
    saved_acc: Vec<f32>,
    pending_h: Vec<f32>,
    pending_toks: [u32; MAX_BATCH],
    pending_btok: usize,
    sync_toks: Vec<u32>,
    sync_h: Vec<f32>,
    head_built: bool,
    draft_calls: u64,
    draft_ns: u64,
    observe_ns: u64,
}

impl MtpRuntime {
    fn new(m: &Qwen4ExpModel<'_>) -> Self {
        let c = &m.config;
        Self {
            state: Qwen4ExpState::new_mtp(c),
            hc_dim: c.hc_dim,
            pos: 0,
            has_prev: false,
            h_prev: vec![0.0; c.hc_dim],
            h_tmp: vec![0.0; c.hc_dim],
            cur: vec![0.0; c.embed_dim],
            saved_acc: vec![0.0; c.idx_head_dim],
            pending_h: vec![0.0; MAX_BATCH * c.hc_dim],
            pending_toks: [0; MAX_BATCH],
            pending_btok: 0,
            sync_toks: Vec::with_capacity(MAX_BATCH),
            sync_h: Vec::with_capacity(MAX_BATCH * c.hc_dim),
            head_built: false,
            draft_calls: 0,
            draft_ns: 0,
            observe_ns: 0,
        }
    }

    fn reset(&mut self) {
        self.state.reset();
        self.pos = 0;
        self.has_prev = false;
        self.pending_btok = 0;
        self.sync_toks.clear();
        self.sync_h.clear();
    }

    fn observe_step(
        model: &Qwen4ExpModel<'_>,
        state: &mut Qwen4ExpState,
        pos: &mut usize,
        has_prev: &mut bool,
        h_prev: &mut [f32],
        tok: u32,
        h: &[f32],
        runner: &dyn ParallelRunner,
    ) -> Result<(), String> {
        if *has_prev {
            model
                .mtp_step_hidden(tok, h_prev, *pos, state, runner, None)
                .map_err(String::from)?;
            *pos += 1;
        }
        h_prev.copy_from_slice(h);
        *has_prev = true;
        Ok(())
    }

    fn flush_sync(
        &mut self,
        model: &Qwen4ExpModel<'_>,
        runner: &dyn ParallelRunner,
    ) -> Result<(), String> {
        if self.sync_toks.is_empty() {
            return Ok(());
        }
        let t0 = cpu::now_nanos();
        let hc_dim = self.hc_dim;
        for (i, &tok) in self.sync_toks.iter().enumerate() {
            let off = i * hc_dim;
            Self::observe_step(
                model,
                &mut self.state,
                &mut self.pos,
                &mut self.has_prev,
                &mut self.h_prev,
                tok,
                &self.sync_h[off..off + hc_dim],
                runner,
            )?;
        }
        self.sync_toks.clear();
        self.sync_h.clear();
        self.observe_ns += cpu::now_nanos().saturating_sub(t0);
        Ok(())
    }

    fn observe_pending(
        &mut self,
        model: &Qwen4ExpModel<'_>,
        tokens: &[u32],
        count: usize,
        runner: &dyn ParallelRunner,
    ) -> Result<(), String> {
        let t0 = cpu::now_nanos();
        let hc_dim = self.hc_dim;
        for (i, &tok) in tokens.iter().take(count).enumerate() {
            let off = i * hc_dim;
            Self::observe_step(
                model,
                &mut self.state,
                &mut self.pos,
                &mut self.has_prev,
                &mut self.h_prev,
                tok,
                &self.pending_h[off..off + hc_dim],
                runner,
            )?;
        }
        self.observe_ns += cpu::now_nanos().saturating_sub(t0);
        Ok(())
    }
}

struct NvGpuQwen4 {
    n_layers: usize,
    dense_q4: bool,
    embed_dim: usize,
    hc_dim: usize,
    hc_low_rank: usize,
    ssm_conv_dim: usize,
    ssm_d_inner: usize,
    vocab_size: usize,
    max_seq_len: usize,
    max_pools: usize,
    sel_stride: usize,
    idx_top_k: usize,
    idx_kpool: usize,
    rms_eps: f32,
    upload_ms: u64,
    vram_used_mib: u64,
    q4k: Q4Kernels,
    sem_va: u64,
    lgpus: Vec<LayerGpu>,
    a: ActAddrs,
    cache: ExpertVramCache,
    dflash: Option<NvGpuDFlash2>,
    mtp: Option<MtpRuntime>,
    prof: Qwen4Prof,
    state_slab_va: u64,
    state_slab_bytes: usize,
    token_history: Vec<u32>,
    ple_hist_pos: usize,
    // Pending un-committed speculative verification batch coordinates.
    pending_pos0: usize,
    pending_hpos: usize,
    pending_btok: usize,
    // Multi-slot LRU QMD pipeline cache keyed by `(btok, commit, head, qmd_prof)`.
    graph_cap: usize,
    graph_lru_tick: u64,
    graphs: Vec<CachedGraph>,
    // Optional 4-word RELEASE1 hardware GPU nanosecond timestamp buffer (24 KiB host RAM, zero overhead when off).
    ts_sys_va: u64,
    ts_sys_pa: u64,
    ts_cap: usize,
    qmd_prof_batches: u64,
    qmd_prof_tokens: u64,
    qmd_prof_stats: Vec<(&'static str, u64, u64)>,
    // Small 72-QMD selective state commit pipeline (`commit_batch(k_acc)`), cached after first build.
    commit_sys_va: u64,
    commit_sys_pa: u64,
    commit_vram_va: u64,
    commit_cap: usize,
    commit_built: bool,
    commit_last_slot: usize,
    commit_ple_hpos_off: Option<usize>,
    commit_ku_offs: Vec<usize>,
    commit_qsa_offs: Vec<usize>,
    // Coherent sysmem handoff PAs.
    emb_sys_pa: u64,
    ple_sys_pa: u64,
    cur_sys_pa: u64,
    moe_out_sys_pa: u64,
    top_idx_sys_pa: u64,
    top_w_sys_pa: u64,
    argmax_sys_pa: u64,
    exp_desc_sys_pa: u64,
    slot_g_sys_pa: u64,
    slot_u_sys_pa: u64,
    slot_d_sys_pa: u64,
    slot_mask_sys_pa: u64,
    slot_tokw_sys_pa: u64,
    // Reusable CPU scratch (zero per-token alloc!).
    patch_copies: Vec<(u64, u64, usize)>,
    moe_scratch: Qwen4MoeScratch,
    grouped_scratch: Qwen4GroupedMoeScratch,
    cur_host: Vec<f32>,
    moe_host: Vec<f32>,
}

static ACTIVE_FLAG: AtomicBool = AtomicBool::new(false);
static mut ACTIVE_Q4: Option<NvGpuQwen4> = None;

impl NvGpuQwen4 {
    fn dflash_ready(&self) -> bool {
        CFG_DFLASH_ENABLED.load(Ordering::Relaxed) && self.dflash.is_some()
    }

    fn mtp_ready(&self) -> bool {
        !self.dflash_ready() && CFG_MTP_ENABLED.load(Ordering::Relaxed) && self.mtp.is_some()
    }
}

pub fn is_active() -> bool {
    ACTIVE_FLAG.load(Ordering::Acquire)
}

pub fn has_dflash() -> bool {
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4))
            .as_ref()
            .is_some_and(|g| g.dflash_ready() || g.mtp_ready())
    }
}

pub fn dflash_max_draft() -> usize {
    let cfg = CFG_DFLASH_DRAFT_MAX.load(Ordering::Relaxed);
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref().map_or(0, |g| {
            if g.dflash_ready() {
                g.dflash.as_ref().map_or(0, |d| d.max_draft.min(cfg))
            } else if g.mtp_ready() {
                CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed)
            } else {
                0
            }
        })
    }
}

pub fn dflash_win_cap() -> usize {
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4))
            .as_ref()
            .and_then(|g| g.dflash.as_ref())
            .map_or(0, |d| d.win_cap)
    }
}

pub fn reset_prof() {
    if let Some(g) = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() } {
        g.prof = Qwen4Prof::default();
        g.qmd_prof_batches = 0;
        g.qmd_prof_tokens = 0;
        g.qmd_prof_stats.clear();
        if let Some(mtp) = g.mtp.as_mut() {
            mtp.draft_calls = 0;
            mtp.draft_ns = 0;
            mtp.observe_ns = 0;
        }
        g.cache.stats.reset_counters();
        if let Some(df) = g.dflash.as_mut() {
            df.reset_prof();
        }
    }
}

pub fn qmd_prof_json() -> String {
    let enabled = CFG_QMD_PROF.load(Ordering::Relaxed);
    let Some(g) = (unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() }) else {
        return format!(
            "{{\"ok\":true,\"enabled\":{},\"active\":false,\"batches\":0,\"tokens\":0,\"total_us\":0,\"kernels\":[]}}\n",
            enabled
        );
    };
    let mut rows = g.qmd_prof_stats.clone();
    rows.sort_by(|a, b| b.2.cmp(&a.2));
    let total_ns: u64 = rows.iter().map(|r| r.2).sum();
    let mut out = format!(
        "{{\"ok\":true,\"enabled\":{},\"active\":true,\"batches\":{},\"tokens\":{},\"total_us\":{},\"kernels\":[",
        enabled,
        g.qmd_prof_batches,
        g.qmd_prof_tokens,
        total_ns / 1000
    );
    for (i, (name, calls, ns)) in rows.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let c = (*calls).max(1);
        let pct_x10 = if total_ns > 0 {
            (*ns as u128 * 1000 / total_ns as u128) as u64
        } else {
            0
        };
        let avg_x10 = (*ns as u128 / (c as u128 * 100)) as u64;
        out.push_str(&format!(
            "{{\"name\":\"{}\",\"calls\":{},\"total_us\":{},\"avg_us\":{}.{},\"pct\":{}.{}}}",
            name,
            calls,
            ns / 1000,
            avg_x10 / 10,
            avg_x10 % 10,
            pct_x10 / 10,
            pct_x10 % 10
        ));
    }
    out.push_str("]}\n");
    out
}

pub fn prof_line() -> Option<String> {
    let g = unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() }?;
    let t = g.prof.tokens.max(1);
    let hit_x10 = (g.cache.stats.hit_rate_pct() * 10.0) as u32;
    let all_gpu_pct = if g.prof.total_layers > 0 {
        (g.prof.gpu_only_layers * 100) / g.prof.total_layers
    } else {
        0
    };
    let df_str = if let Some(df) = g.dflash.as_ref() {
        let dc = df.draft_calls.max(1);
        format!(
            " df2[{} inj={}us dft={}us/c calls={}]",
            if df.is_q4 { "Q4" } else { "Q8" },
            df.inject_ns / (t * 1000),
            df.draft_ns / (dc * 1000),
            df.draft_calls
        )
    } else if let Some(mtp) = g.mtp.as_ref()
        && (mtp.draft_calls > 0 || mtp.observe_ns > 0)
    {
        let dc = mtp.draft_calls.max(1);
        format!(
            " mtp[k={} obs={}us dft={}us/c calls={}]",
            CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed),
            mtp.observe_ns / (t * 1000),
            mtp.draft_ns / (dc * 1000),
            mtp.draft_calls
        )
    } else {
        String::new()
    };
    Some(format!(
        "dense={} cache={}/{} ({}.{}% hit, prom={}, inflight={}, allgpu={}% | {} slots {}MiB) us/tok[emb={} dma={} pre={} cpu={} wait={} tail={} cmt={}] b={} rb={} sparse={}{}",
        if g.dense_q4 { "Q4_0" } else { "Q8_0" },
        g.cache.stats.hits,
        g.cache.stats.hits + g.cache.stats.misses,
        hit_x10 / 10,
        hit_x10 % 10,
        g.cache.stats.promotions,
        g.cache.stats.inflight_misses,
        all_gpu_pct,
        g.cache.stats.total_slots,
        g.cache.stats.total_mib,
        g.prof.emb_ns / (t * 1000),
        g.prof.patch_dma_ns / (t * 1000),
        g.prof.gpu_pre_ns / (t * 1000),
        g.prof.overlap_cpu_ns / (t * 1000),
        g.prof.overlap_wait_ns / (t * 1000),
        g.prof.tail_ns / (t * 1000),
        g.prof.commit_ns / (t * 1000),
        g.prof.batches,
        g.prof.rebuilds,
        g.prof.sparse_tokens,
        df_str,
    ))
}

pub fn status_line() -> String {
    if let Some(m) = unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() } {
        let hit_x10 = (m.cache.stats.hit_rate_pct() * 10.0) as u32;
        let df_tag = if let Some(df) = m.dflash.as_ref() {
            format!(
                ", dflash2={}/{}MiB",
                if df.is_q4 { "Q4_0" } else { "Q8_0" },
                df.vram_mib
            )
        } else {
            String::new()
        };
        format!(
            "active hybrid qwen4exp ({}L, dense={}, {} cached exp slots [{}MiB, {}.{}% hit]{}, ctx={}, {}MiB VRAM, upload={}ms)",
            m.n_layers,
            if m.dense_q4 { "Q4_0" } else { "Q8_0" },
            m.cache.stats.total_slots,
            m.cache.stats.total_mib,
            hit_x10 / 10,
            hit_x10 % 10,
            df_tag,
            m.max_seq_len,
            m.vram_used_mib,
            m.upload_ms
        )
    } else {
        String::from("inactive")
    }
}

pub fn unload_active() {
    ACTIVE_FLAG.store(false, Ordering::Release);
    let mut old = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).take() };
    if let Some(ref mut g) = old {
        let _ = nvgpu_exec::with_compute(|st| {
            g.cache.flush_pending(st);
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
        m.pending_btok = 0;
        if let Some(mtp) = m.mtp.as_mut() {
            mtp.reset();
        }
        let va = m.state_slab_va;
        let len = m.state_slab_bytes;
        let _ = nvgpu_exec::with_compute(|st| {
            m.cache.flush_pending(st);
            st.zero_vram_range(va, len)?;
            if let Some(df) = m.dflash.as_mut() {
                df.reset_state(st)?;
            }
            Ok(())
        });
    }
}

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
    if !is_supported_dense_ty(m.output.ty)
        || m.output_hc.down.is_none_or(|w| !is_supported_dense_ty(w.ty))
        || !is_supported_dense_ty(m.output_hc.up.ty)
    {
        return Some("unsupported output head quant");
    }
    for l in &m.layers {
        if l.hc_attn.down_inject.is_none_or(|w| !is_supported_dense_ty(w.ty))
            || !is_supported_dense_ty(l.hc_attn.up.ty)
            || l.hc_ffn.down_inject.is_none_or(|w| !is_supported_dense_ty(w.ty))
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
            || l.ffn_gate_shexp.is_none_or(|w| !is_supported_dense_ty(w.ty))
            || l.ffn_up_shexp.is_none_or(|w| !is_supported_dense_ty(w.ty))
            || l.ffn_down_shexp.is_none_or(|w| !is_supported_dense_ty(w.ty))
            || l.ffn_gate_inp_shexp.is_none()
        {
            return Some("unsupported FFN/shexp quant");
        }
    }
    None
}

pub(crate) fn dense_aligned(m: Qwen4Mat<'_>, want_q4: bool) -> u64 {
    let use_q4 = want_q4 && (m.cols % 128) == 0;
    let nb = ((m.rows as u64) * (m.cols as u64)) / 32;
    let qs = if use_q4 { nb * 16 } else { nb * 32 };
    ((qs + 255) & !255) + ((nb * 2 + 255) & !255)
}

fn bf16_aligned(m: Qwen4Mat<'_>) -> u64 {
    ((m.rows as u64) * (m.cols as u64) * 2 + 255) & !255
}

fn bf16_slice_aligned(n: usize) -> u64 {
    ((n as u64) * 2 + 255) & !255
}

pub(crate) fn f32_aligned(n: usize) -> u64 {
    ((n as u64) * 4 + 255) & !255
}

struct CachedGraph {
    vram_va: u64,
    sys_va: u64,
    sys_pa: u64,
    moe_sys_va: u64,
    moe_sys_pa: u64,
    btok: usize,
    commit: bool,
    head: HeadMode,
    qmd_prof: bool,
    last_use: u64,
    handoffs: Vec<LayerHandoff>,
    tail_first_add: usize,
    tail_first_skip: usize,
    tail_last_slot: usize,
    ple_hpos_off: Option<usize>,
    qsa_patches: Vec<QsaPatch>,
    qsa_sparse_armed: bool,
    qsa_sk_armed: bool,
    prof_names: Vec<&'static str>,
    moe_names: Vec<&'static str>,
}

fn add_prof_ns(stats: &mut Vec<(&'static str, u64, u64)>, name: &'static str, delta_ns: u64) {
    for ent in stats.iter_mut() {
        if ent.0 == name {
            ent.1 += 1;
            ent.2 += delta_ns;
            return;
        }
    }
    stats.push((name, 1, delta_ns));
}

#[inline]
fn read_ts_ns(ts_sys_pa: u64, idx: usize) -> u64 {
    unsafe { read_volatile((ts_sys_pa + (idx as u64) * 16 + 8) as *const u64) }
}

impl NvGpuQwen4 {
    /// Selects a cached target QMD graph slot matching `(b_tok, commit, head, qmd_prof)`,
    /// or evicts the least-recently-used slot and rebuilds it into VRAM once.
    fn select_graph(
        &mut self,
        st: &mut ComputeState,
        b_tok: usize,
        commit: bool,
        head: HeadMode,
        qmd_prof: bool,
    ) -> Result<usize, String> {
        self.graph_lru_tick += 1;
        let tick = self.graph_lru_tick;
        for (idx, cg) in self.graphs.iter_mut().enumerate() {
            if cg.btok == b_tok && cg.commit == commit && cg.head == head && cg.qmd_prof == qmd_prof {
                cg.last_use = tick;
                return Ok(idx);
            }
        }
        let victim = self
            .graphs
            .iter()
            .enumerate()
            .min_by_key(|(_, cg)| if cg.btok == 0 { 0 } else { cg.last_use })
            .map_or(0, |(i, _)| i);
        self.rebuild_graph_slot(st, victim, b_tok, commit, head, qmd_prof)?;
        self.graphs[victim].last_use = tick;
        Ok(victim)
    }

    fn record_qmd_prof(&mut self, slot: usize, layer_added: &[bool], tail_added: bool, b_tok: usize) {
        fence(Ordering::Acquire);
        let ts_pa = self.ts_sys_pa;
        let gcap = self.graph_cap;
        let cg = &self.graphs[slot];
        let stats = &mut self.qmd_prof_stats;
        let mut accum_range = |prev: &mut u64, start: usize, end_incl: usize, names: &[&'static str], ts_off: usize| {
            for s in start..=end_incl {
                let ts = read_ts_ns(ts_pa, ts_off + s);
                if ts == 0 {
                    continue;
                }
                if *prev != 0 && ts >= *prev
                    && let Some(&name) = names.get(s)
                {
                    add_prof_ns(stats, name, ts - *prev);
                }
                *prev = ts;
            }
        };
        for (i, h) in cg.handoffs.iter().enumerate() {
            let entry = if layer_added[i] { h.pre_first_add } else { h.pre_first_skip };
            let mut prev = 0u64;
            accum_range(&mut prev, entry, h.pre_last, &cg.prof_names, 0);
            prev = 0;
            accum_range(&mut prev, h.shexp_first, h.shexp_last_nocache, &cg.prof_names, 0);
            if h.has_gpu_cache {
                let mb = h.layer_idx * 4;
                let end = if h.merged_gu { 2 } else { 3 };
                accum_range(&mut prev, 0, end, &cg.moe_names[mb..mb + 4], gcap + mb);
            }
        }
        let tail_entry = if tail_added { cg.tail_first_add } else { cg.tail_first_skip };
        let mut prev = 0u64;
        accum_range(&mut prev, tail_entry, cg.tail_last_slot, &cg.prof_names, 0);
        self.qmd_prof_batches += 1;
        self.qmd_prof_tokens += b_tok as u64;
    }

    /// Builds the full 40-layer hardware-chained `QMDV02_03` pipeline for `(b_tok, commit, head)`
    /// into `graphs[slot]` and uploads to VRAM once.
    fn rebuild_graph_slot(
        &mut self,
        st: &mut ComputeState,
        slot: usize,
        b_tok: usize,
        commit: bool,
        head: HeadMode,
        qmd_prof: bool,
    ) -> Result<(), String> {
        let bt = b_tok as u32;
        let cm_u: u32 = if commit { bt } else { 0 };
        let dim = self.embed_dim as u32;
        let hc_dim = self.hc_dim as u32;
        let lr = self.hc_low_rank as u32;
        let lo_stride = lr + HC_COUNT as u32;
        let cdim = self.ssm_conv_dim as u32;
        let zdim = self.ssm_d_inner as u32;
        let vocab = self.vocab_size as u32;
        let eps = self.rms_eps;
        let kpool_u = self.idx_kpool as u32;
        let top_pools_u = (self.idx_top_k / self.idx_kpool) as u32;
        let q4k = self.q4k;
        let a = &self.a;
        let sem_va = self.sem_va;
        let dense_q4 = self.dense_q4;
        let gv = self.graphs[slot].vram_va;
        let gsv = self.graphs[slot].sys_va;
        let gsp = self.graphs[slot].sys_pa;
        let msv = self.graphs[slot].moe_sys_va;
        let msp = self.graphs[slot].moe_sys_pa;
        let ts_va = if qmd_prof { self.ts_sys_va } else { 0 };

        let mut cb = ChainBuilder::with_prof(gv, gsp, self.graph_cap, ts_va, 0);

        let push_quant = |cb: &mut ChainBuilder, src: u64, dsum: u64, nblk: u32| -> usize {
            let mut p = [0u8; 36];
            wr64(&mut p, 0, src);
            wr64(&mut p, 8, a.act_qs);
            wr64(&mut p, 16, a.act_ds);
            wr64(&mut p, 24, dsum);
            wr32(&mut p, 32, nblk);
            cb.push(&qk2::K_Q4_QUANT_Q8_0_ROWS, q4k.quant_q8_rows, nblk.div_ceil(4), 128, &p)
        };
        let push_mm_dense = |cb: &mut ChainBuilder,
                             mat: DenseMat,
                             xqs: u64,
                             xds: u64,
                             xdsum: u64,
                             out: u64,
                             rows: u32,
                             cols: u32,
                             b: u32|
         -> usize {
            push_mm_dense_qmd(cb, q4k.mm, mat, xqs, xds, xdsum, out, rows, cols, b)
        };
        let push_mm_bf16_ex = |cb: &mut ChainBuilder,
                               w: u64,
                               x: u64,
                               out: u64,
                               w_extra: u64,
                               out_extra: u64,
                               rows: u32,
                               cols: u32,
                               b: u32|
         -> usize {
            if w_extra != 0 || (cols >= 512 && rows < 512) {
                let mut p = [0u8; 52];
                wr64(&mut p, 0, w);
                wr64(&mut p, 8, x);
                wr64(&mut p, 16, out);
                wr64(&mut p, 24, w_extra);
                wr64(&mut p, 32, out_extra);
                wr32(&mut p, 40, rows);
                wr32(&mut p, 44, cols);
                wr32(&mut p, 48, b);
                let gx = rows.div_ceil(2) + u32::from(w_extra != 0);
                cb.push(&qk2::K_MATMUL_BF16_B_SK4, q4k.mm_bf16_b_sk4, gx, 128, &p)
            } else {
                let mut p = [0u8; 36];
                wr64(&mut p, 0, w);
                wr64(&mut p, 8, x);
                wr64(&mut p, 16, out);
                wr32(&mut p, 24, rows);
                wr32(&mut p, 28, cols);
                wr32(&mut p, 32, b);
                cb.push(&qk2::K_MATMUL_BF16_B, q4k.mm_bf16_b, rows.div_ceil(8), 128, &p)
            }
        };
        let push_mm_bf16 = |cb: &mut ChainBuilder, w: u64, x: u64, out: u64, rows: u32, cols: u32, b: u32| -> usize {
            push_mm_bf16_ex(cb, w, x, out, 0, 0, rows, cols, b)
        };
        // Fused dsum inside norm/silu/pre_mix eliminates 240 extra quantize QMDs in Q4_0 mode!
        let push_hc_mix_tail = |cb: &mut ChainBuilder, hc: &HcGpu, out_tap: u64, tap_stride: u32| -> usize {
            let di_slot = push_mm_dense(cb, hc.di, a.act_qs, a.act_ds, a.act_dsum, a.hc_lo, lo_stride, hc_dim, bt);

            let nb_lo = bt * (lr / 32);
            let mut sp = [0u8; 56];
            wr64(&mut sp, 0, a.hc_lo);
            wr64(&mut sp, 8, 0);
            wr64(&mut sp, 16, a.act_qs);
            wr64(&mut sp, 24, a.act_ds);
            wr64(&mut sp, 32, if hc.up.is_q4 { a.act_dsum } else { 0 });
            wr32(&mut sp, 40, lr);
            wr32(&mut sp, 44, lo_stride);
            wr32(&mut sp, 48, bt);
            wrf32(&mut sp, 52, 0.25);
            cb.push(&qkb::K_Q4_HC_LO_SILU_QUANT_B, q4k.hc_lo_silu_q_b, nb_lo.div_ceil(4), 128, &sp);

            push_mm_dense(cb, hc.up, a.act_qs, a.act_ds, a.act_dsum, a.hc_gate, hc_dim, lr, bt);

            let nb_dim = bt * (dim / 32);
            let mut mp = [0u8; 68];
            wr64(&mut mp, 0, a.hc_xn);
            wr64(&mut mp, 8, a.hc_gate);
            wr64(&mut mp, 16, a.cur);
            wr64(&mut mp, 24, a.act_qs);
            wr64(&mut mp, 32, a.act_ds);
            wr64(&mut mp, 40, if dense_q4 { a.act_dsum } else { 0 });
            wr64(&mut mp, 48, out_tap);
            wr32(&mut mp, 56, tap_stride);
            wr32(&mut mp, 60, dim);
            wr32(&mut mp, 64, bt);
            cb.push(&qkb::K_Q4_HC_PRE_MIX_QUANT_B, q4k.hc_pre_mix_q_b, nb_dim.div_ceil(4), 128, &mp);
            di_slot
        };
        let push_hc_mix = |cb: &mut ChainBuilder, hc: &HcGpu, out_tap: u64, tap_stride: u32| {
            let mut p = [0u8; 60];
            wr64(&mut p, 0, a.res_hc);
            wr64(&mut p, 8, hc.norm);
            wr64(&mut p, 16, a.hc_xn);
            wr64(&mut p, 24, a.act_qs);
            wr64(&mut p, 32, a.act_ds);
            wr64(&mut p, 40, if hc.di.is_q4 { a.act_dsum } else { 0 });
            wr32(&mut p, 48, dim);
            wr32(&mut p, 52, bt);
            wrf32(&mut p, 56, eps);
            cb.push(&qkb::K_Q4_HC_NORM_QUANT_B, q4k.hc_norm_q_b, bt * 4, 256, &p);
            push_hc_mix_tail(cb, hc, out_tap, tap_stride);
        };
        let push_combine_nq = |cb: &mut ChainBuilder,
                               bout: u64,
                               miss: u64,
                               extra: u64,
                               egate: u64,
                               w_norm: u64,
                               need_dsum: bool,
                               out_tok0: u32|
         -> usize {
            let mut pa = [0u8; 120];
            wr64(&mut pa, 0, a.res_hc);
            wr64(&mut pa, 8, bout);
            wr64(&mut pa, 16, miss);
            wr64(&mut pa, 24, a.hc_lo);
            wr32(&mut pa, 32, lo_stride);
            wr32(&mut pa, 36, lr);
            wrf32(&mut pa, 40, 0.25);
            wr64(&mut pa, 48, extra);
            wr64(&mut pa, 56, egate);
            wr64(&mut pa, 64, w_norm);
            wr64(&mut pa, 72, a.hc_xn);
            wr64(&mut pa, 80, a.act_qs);
            wr64(&mut pa, 88, a.act_ds);
            wr64(&mut pa, 96, if need_dsum { a.act_dsum } else { 0 });
            wr32(&mut pa, 104, dim);
            wr32(&mut pa, 108, bt);
            wr32(&mut pa, 112, out_tok0);
            wrf32(&mut pa, 116, eps);
            cb.push(&qkb::K_Q4_HC_COMBINE_NORM_QUANT_B, q4k.hc_combine_nq_b, bt * 4, 256, &pa)
        };
        let push_combine = |cb: &mut ChainBuilder, bout: u64, extra: u64, egate: u64| -> usize {
            let mut pa = [0u8; 64];
            wr64(&mut pa, 0, a.res_hc);
            wr64(&mut pa, 8, bout);
            wr64(&mut pa, 16, a.hc_lo);
            wr32(&mut pa, 24, lo_stride);
            wr32(&mut pa, 28, lr);
            wrf32(&mut pa, 32, 0.25);
            // pad @ 36..40 (8-byte alignment for p_extra)
            wr64(&mut pa, 40, extra);
            wr64(&mut pa, 48, egate);
            wr32(&mut pa, 56, dim);
            wr32(&mut pa, 60, bt);
            cb.push(&qkb::K_Q4_HC_COMBINE_B, q4k.hc_combine_b, (bt * dim).div_ceil(128), 128, &pa)
        };

        let init_slot = {
            let mut p = [0u8; 24];
            wr64(&mut p, 0, a.emb_sys_va);
            wr64(&mut p, 8, a.res_hc);
            wr32(&mut p, 16, dim);
            wr32(&mut p, 20, bt);
            cb.push(&qkb::K_Q4_INIT_HC_B, q4k.init_hc_b, (bt * dim).div_ceil(128), 128, &p)
        };
        let mut seg_first_add = init_slot;
        let mut seg_first_skip = init_slot;

        let mut handoffs = core::mem::take(&mut self.graphs[slot].handoffs);
        handoffs.clear();
        let mut qsa_patches = core::mem::take(&mut self.graphs[slot].qsa_patches);
        qsa_patches.clear();
        let mut moe_names = core::mem::take(&mut self.graphs[slot].moe_names);
        moe_names.clear();
        if qmd_prof {
            moe_names.resize(self.n_layers * 4, "");
        }
        let mut ple_hpos_off = None;
        let mut last_combine_slot = 0usize;
        let mut prev_fused_add: Option<usize> = None;

        for (il, lg) in self.lgpus.iter().enumerate() {
            if let Some(ple) = &lg.ple {
                push_quant(&mut cb, a.ple_sys_va, if dense_q4 { a.act_dsum } else { 0 }, bt * (dim / 32));
                push_mm_dense(&mut cb, ple.key, a.act_qs, a.act_ds, a.act_dsum, a.ple_key, hc_dim, dim, bt);
                push_mm_dense(&mut cb, ple.val, a.act_qs, a.act_ds, a.act_dsum, a.ple_val, dim, dim, bt);
                let mut pp = [0u8; 92];
                wr64(&mut pp, 0, a.res_hc);
                wr64(&mut pp, 8, a.ple_key);
                wr64(&mut pp, 16, a.ple_val);
                wr64(&mut pp, 24, ple.nk);
                wr64(&mut pp, 32, ple.nq);
                wr64(&mut pp, 40, ple.nc);
                wr64(&mut pp, 48, ple.conv);
                wr64(&mut pp, 56, a.ple_hist);
                wr64(&mut pp, 64, a.ple_tmp_norm);
                wr32(&mut pp, 72, 0); // patched: hpos
                wr32(&mut pp, 76, dim);
                wr32(&mut pp, 80, bt);
                wr32(&mut pp, 84, cm_u);
                wrf32(&mut pp, 88, eps);
                let ps = cb.push(&qkb::K_Q4_PLE_GATE_CONV_ADD_B, q4k.ple_conv_b, 4, 256, &pp);
                ple_hpos_off = Some(cb.param_off(ps, 72));
            }

            // Attention / DeltaNet HC mix (+ zero-copy DFlash2 attn_mix.cur tap capture!)
            let (tap_va, tap_stride) = match lg.tap_slot {
                Some(ts) => (a.tap_va + (ts * self.embed_dim * 4) as u64, dim * 5),
                None => (0, 0),
            };
            if let Some(add_slot) = prev_fused_add.take() {
                let di_slot = push_hc_mix_tail(&mut cb, &lg.hc_attn, tap_va, tap_stride);
                let di_va = gv + (di_slot * SLOT_STRIDE) as u64;
                patch_qmd_raw(gsp + (add_slot * SLOT_STRIDE) as u64, |q| {
                    q.set_dependent(di_va);
                });
            } else {
                push_hc_mix(&mut cb, &lg.hc_attn, tap_va, tap_stride);
            }

            match &lg.mixer {
                MixerGpu::DeltaNet {
                    qkvz, ba, conv, dt, a: sa, norm, out, cstate, sstate, save_qkvz, save_conv, save_ba,
                } => {
                    push_mm_dense(&mut cb, *qkvz, a.act_qs, a.act_ds, a.act_dsum, *save_qkvz, cdim + zdim, dim, bt);
                    push_mm_bf16(&mut cb, *ba, a.cur, *save_ba, 64, dim, bt);
                    let mut cp = [0u8; 60];
                    wr64(&mut cp, 0, *save_qkvz);
                    wr64(&mut cp, 8, *cstate);
                    wr64(&mut cp, 16, *conv);
                    wr64(&mut cp, 24, *save_conv);
                    wr64(&mut cp, 32, a.z_out);
                    wr32(&mut cp, 40, cdim);
                    wr32(&mut cp, 44, zdim);
                    wr32(&mut cp, 48, bt);
                    wr32(&mut cp, 52, cm_u);
                    wrf32(&mut cp, 56, eps);
                    cb.push(&qkb::K_Q4_GDN_CONV_SILU_B, q4k.gdn_conv_b, cdim.div_ceil(128), 128, &cp);

                    let mut gp = [0u8; 92];
                    wr64(&mut gp, 0, *save_conv);
                    wr64(&mut gp, 8, a.z_out);
                    wr64(&mut gp, 16, *save_ba);
                    wr64(&mut gp, 24, *dt);
                    wr64(&mut gp, 32, *sa);
                    wr64(&mut gp, 40, *norm);
                    wr64(&mut gp, 48, *sstate);
                    wr64(&mut gp, 56, a.act_qs);
                    wr64(&mut gp, 64, a.act_ds);
                    wr64(&mut gp, 72, if out.is_q4 && bt == 1 { a.act_dsum } else { 0 });
                    wr32(&mut gp, 80, bt);
                    wr32(&mut gp, 84, cm_u);
                    wrf32(&mut gp, 88, eps);
                    cb.push(&qk2::K_Q4_GDN_STEP_B, q4k.gdn_step_b, 32, 512, &gp);

                    push_mm_dense(&mut cb, *out, a.act_qs, a.act_ds, a.act_dsum, a.block_out, dim, zdim, bt);
                }
                MixerGpu::Qsa {
                    wqkv, wo, qn, kn, ik_proj, iq_proj, iq_norm, ik_norm, kc, vc, idx_acc, idx_pool, save_k,
                } => {
                    push_mm_bf16(&mut cb, *ik_proj, a.cur, *save_k, 128, dim, bt);
                    let mut ip = [0u8; 64];
                    wr64(&mut ip, 0, *save_k);
                    wr64(&mut ip, 8, *idx_acc);
                    wr64(&mut ip, 16, *idx_pool);
                    wr64(&mut ip, 24, *ik_norm);
                    wr64(&mut ip, 32, a.rope_cos);
                    wr64(&mut ip, 40, a.rope_sin);
                    wr32(&mut ip, 48, 0); // patched: pos0
                    wr32(&mut ip, 52, bt);
                    wr32(&mut ip, 56, cm_u);
                    wrf32(&mut ip, 60, eps);
                    let idx_slot = cb.push(&qkb::K_Q4_IDX_POOL_UPDATE_B, q4k.idx_pool_upd_b, 1, 128, &ip);

                    push_mm_dense(&mut cb, *wqkv, a.act_qs, a.act_ds, a.act_dsum, a.q_full, 9216, dim, bt);

                    let mut np = [0u8; 92];
                    wr64(&mut np, 0, a.q_full);
                    wr64(&mut np, 8, a.q_full + (8192 * 4) as u64);
                    wr64(&mut np, 16, a.q_full + (8704 * 4) as u64);
                    wr64(&mut np, 24, *qn);
                    wr64(&mut np, 32, *kn);
                    wr64(&mut np, 40, a.q_out);
                    wr64(&mut np, 48, *kc);
                    wr64(&mut np, 56, *vc);
                    wr64(&mut np, 64, a.rope_cos);
                    wr64(&mut np, 72, a.rope_sin);
                    wr32(&mut np, 80, 0); // patched: pos0
                    wr32(&mut np, 84, bt);
                    wrf32(&mut np, 88, eps);
                    let nr_slot = cb.push(&qkb::K_Q4_QSA_NORM_ROPE_KV_B, q4k.qsa_norm_rope_b, bt * 18, 256, &np);

                    // Parallel in-chain GPU sparse indexer (bypassed when pos0 + bt <= 2048).
                    let idx_q_slot = push_mm_bf16(&mut cb, *iq_proj, a.cur, a.idx_q_raw, 512, dim, bt);
                    let mut sp = [0u8; 68];
                    wr64(&mut sp, 0, a.idx_q_raw);
                    wr64(&mut sp, 8, *iq_norm);
                    wr64(&mut sp, 16, *idx_pool);
                    wr64(&mut sp, 24, a.rope_cos);
                    wr64(&mut sp, 32, a.rope_sin);
                    wr64(&mut sp, 40, a.idx_scores);
                    wr32(&mut sp, 48, self.max_pools as u32);
                    wr32(&mut sp, 52, 0); // patched: pos0
                    wr32(&mut sp, 56, 1); // patched: n_pool_max
                    wr32(&mut sp, 60, bt);
                    wrf32(&mut sp, 64, eps);
                    let idx_sc_slot = cb.push(&qkb::K_Q4_IDX_SCORE_POOLS_B, q4k.idx_score_b, bt, 128, &sp);

                    let mut tp = [0u8; 44];
                    wr64(&mut tp, 0, a.idx_scores);
                    wr32(&mut tp, 8, self.max_pools as u32);
                    // pad @ 12..16 (8-byte alignment for p_sel!)
                    wr64(&mut tp, 16, a.idx_sel);
                    wr32(&mut tp, 24, self.sel_stride as u32);
                    wr32(&mut tp, 28, 0); // patched: pos0
                    wr32(&mut tp, 32, top_pools_u);
                    wr32(&mut tp, 36, kpool_u);
                    wr32(&mut tp, 40, bt);
                    let idx_top_slot = cb.push(&qkb::K_Q4_IDX_TOP_POOLS_B, q4k.idx_top_b, bt, 256, &tp);

                    let mut ap = [0u8; 84];
                    wr64(&mut ap, 0, a.q_out);
                    wr64(&mut ap, 8, a.q_full);
                    wr64(&mut ap, 16, *kc);
                    wr64(&mut ap, 24, *vc);
                    wr64(&mut ap, 32, a.act_qs);
                    wr64(&mut ap, 40, a.act_ds);
                    wr64(&mut ap, 48, if wo.is_q4 && bt == 1 { a.act_dsum } else { 0 });
                    wr64(&mut ap, 56, 0); // patched: sel_idx (0 dense / idx_sel sparse)
                    wr32(&mut ap, 64, self.sel_stride as u32);
                    wr32(&mut ap, 68, 0); // patched: pos0
                    wr32(&mut ap, 72, top_pools_u);
                    wr32(&mut ap, 76, kpool_u);
                    wr32(&mut ap, 80, bt);
                    let att_slot = cb.push(&qkb::K_Q4_QSA_ATTN_F16_HD256_B, q4k.qsa_attn_b, bt * 16, 256, &ap);
                    // Cross-CTA split-K (sk=8, 128 CTAs reusing dead `a.hc_xn`) armed for B=1 seq_len >= 512.
                    let (sk_part_slot, sk_sel_off, sk_pos_off) = if bt == 1 {
                        let mut skp = [0u8; 56];
                        wr64(&mut skp, 0, a.q_out);
                        wr64(&mut skp, 8, *kc);
                        wr64(&mut skp, 16, *vc);
                        wr64(&mut skp, 24, a.hc_xn);
                        wr64(&mut skp, 32, 0); // patched: sel_idx
                        wr32(&mut skp, 40, 0); // patched: pos0
                        wr32(&mut skp, 44, top_pools_u);
                        wr32(&mut skp, 48, kpool_u);
                        wr32(&mut skp, 52, 3); // sk = 8
                        let sp_slot = cb.push(&qkb::K_Q4_QSA_ATTN_F16_HD256_SK_PART, q4k.qsa_attn_sk_part, 16 * 8, 256, &skp);
                        let mut skr = [0u8; 44];
                        wr64(&mut skr, 0, a.hc_xn);
                        wr64(&mut skr, 8, a.q_full);
                        wr64(&mut skr, 16, a.act_qs);
                        wr64(&mut skr, 24, a.act_ds);
                        wr64(&mut skr, 32, if wo.is_q4 { a.act_dsum } else { 0 });
                        wr32(&mut skr, 40, 3); // sk = 8
                        cb.push(&qkb::K_Q4_QSA_ATTN_F16_HD256_SK_REDUCE, q4k.qsa_attn_sk_reduce, 16, 32, &skr);
                        (Some(sp_slot), cb.param_off(sp_slot, 32), cb.param_off(sp_slot, 40))
                    } else {
                        (None, 0, 0)
                    };
                    let wo_slot = push_mm_dense(&mut cb, *wo, a.act_qs, a.act_ds, a.act_dsum, a.block_out, dim, 4096, bt);

                    // Wire initially dense + single-CTA (nr_slot -> att_slot -> wo_slot).
                    let att_va = gv + (att_slot * SLOT_STRIDE) as u64;
                    let wo_va = gv + (wo_slot * SLOT_STRIDE) as u64;
                    patch_qmd_raw(gsp + (nr_slot * SLOT_STRIDE) as u64, |q| {
                        q.set_dependent(att_va);
                    });
                    if sk_part_slot.is_some() {
                        patch_qmd_raw(gsp + (att_slot * SLOT_STRIDE) as u64, |q| {
                            q.set_dependent(wo_va);
                        });
                    }
                    qsa_patches.push(QsaPatch {
                        norm_rope_slot: nr_slot,
                        idx_q_slot,
                        idx_sc_slot,
                        idx_top_slot,
                        attn_slot: att_slot,
                        sk_part_slot,
                        idx_pos_off: cb.param_off(idx_slot, 48),
                        norm_pos_off: cb.param_off(nr_slot, 80),
                        idx_sc_pos_off: cb.param_off(idx_sc_slot, 52),
                        idx_top_pos_off: cb.param_off(idx_top_slot, 28),
                        attn_sel_off: cb.param_off(att_slot, 56),
                        attn_pos_off: cb.param_off(att_slot, 68),
                        sk_sel_off,
                        sk_pos_off,
                    });
                }
            }

            // Fuse attention residual combine with FFN HC per-stream RMSNorm + Q8_0 quant (-40 drains/step).
            push_combine_nq(&mut cb, a.block_out, 0, 0, 0, lg.hc_ffn.norm, lg.hc_ffn.di.is_q4, 0);
            push_hc_mix_tail(&mut cb, &lg.hc_ffn, a.cur_sys_va, dim);
            push_mm_bf16_ex(
                &mut cb,
                lg.router,
                a.cur,
                a.router,
                lg.shexp_inp,
                a.shexp_scalar,
                256,
                dim,
                bt,
            );
            let mut rp = [0u8; 28];
            wr64(&mut rp, 0, a.router);
            wr64(&mut rp, 8, a.top_idx_sys_va);
            wr64(&mut rp, 16, a.top_w_sys_va);
            wr32(&mut rp, 24, bt);
            cb.push(&qkb::K_Q4_ROUTER_TOP8_SOFTMAX_B, q4k.router_top8_b, bt, 256, &rp);
            let pre_last = cb.end_segment();
            patch_qmd_raw(gsp + (pre_last * SLOT_STRIDE) as u64, |q| {
                q.set_release0(sem_va, 0);
            });

            // ASYNC shared-expert segment (chains directly into 4 dynamic sysmem MoE QMDs if cached!).
            let shexp_first =
                push_mm_dense(&mut cb, lg.shexp_gu, a.act_qs, a.act_ds, a.act_dsum, a.shexp_gu, 1024, dim, bt);
            let nb_sh = bt * 16;
            let mut swp = [0u8; 52];
            wr64(&mut swp, 0, a.shexp_gu);
            wr64(&mut swp, 8, a.shexp_qs);
            wr64(&mut swp, 16, a.shexp_ds);
            wr64(&mut swp, 24, 0);
            wr64(&mut swp, 32, a.block_out);
            wr32(&mut swp, 40, (bt * dim) / 4);
            wr32(&mut swp, 44, 512);
            wr32(&mut swp, 48, bt);
            cb.push(&qk2::K_Q4_SWIGLU_INTERLEAVED_QUANT, q4k.swiglu_ilv_q, nb_sh.div_ceil(4), 128, &swp);
            push_mm_dense(&mut cb, lg.shexp_d, a.shexp_qs, a.shexp_ds, 0, a.shexp_out, dim, 512, bt);
            let shexp_last = cb.end_segment();

            let (mut g_cta, mut u_cta, mut d_cta) = (0u32, 0u32, 0u32);
            if lg.has_gpu_cache {
                let moff = (il * 4 * SLOT_STRIDE) as u64;
                let mts_va = if qmd_prof {
                    ts_va + ((self.graph_cap + il * 4) * 16) as u64
                } else {
                    0
                };
                let mut mcb = ChainBuilder::with_prof(
                    msv + moff,
                    msp + moff,
                    4,
                    mts_va,
                    (self.graph_cap + il * 4) as u32,
                );
                let merged_gu = lg.gate_ty == lg.up_ty;
                let (gb, gp, gnsb, grpc) = q4k.moe_gu(lg.gate_ty, dim);
                g_cta = 512u32.div_ceil(grpc);
                let mut gup = [0u8; 52];
                wr64(&mut gup, 0, a.slot_g_sys_va);
                wr64(&mut gup, 8, a.slot_mask_sys_va);
                wr64(&mut gup, 16, a.act_qs);
                wr64(&mut gup, 24, a.act_ds);
                wr64(&mut gup, 32, a.moe_gate);
                wr32(&mut gup, 40, 512);
                wr32(&mut gup, 44, gnsb);
                wr32(&mut gup, 48, bt);
                mcb.push(gb, gp, g_cta, 128, &gup);

                if merged_gu {
                    u_cta = g_cta;
                } else {
                    let (ub, up, unsb, urpc) = q4k.moe_gu(lg.up_ty, dim);
                    u_cta = 512u32.div_ceil(urpc);
                    wr64(&mut gup, 0, a.slot_u_sys_va);
                    wr64(&mut gup, 32, a.moe_up);
                    wr32(&mut gup, 44, unsb);
                    mcb.push(ub, up, u_cta, 128, &gup);
                }

                let mut sqp = [0u8; 52];
                wr64(&mut sqp, 0, a.moe_gate);
                wr64(&mut sqp, 8, a.moe_up);
                wr64(&mut sqp, 16, a.moe_qs);
                wr64(&mut sqp, 24, a.moe_ds);
                wr64(&mut sqp, 32, a.slot_mask_sys_va);
                wr32(&mut sqp, 40, 512);
                wr32(&mut sqp, 44, bt);
                wr32(&mut sqp, 48, 1); // patched: hit_cnt
                mcb.push(&qk2::K_Q4_SILU_MUL_QUANT_SLOT, q4k.silu_mul_q_slot, (bt * 16).div_ceil(4), 128, &sqp);

                let (db, dp, dnsb, drpc) = q4k.moe_dn(lg.down_ty, 512);
                d_cta = dim.div_ceil(drpc);
                let mut dnp = [0u8; 60];
                wr64(&mut dnp, 0, a.slot_d_sys_va);
                wr64(&mut dnp, 8, a.slot_mask_sys_va);
                wr64(&mut dnp, 16, a.slot_tokw_sys_va);
                wr64(&mut dnp, 24, a.moe_qs);
                wr64(&mut dnp, 32, a.moe_ds);
                wr64(&mut dnp, 40, a.block_out);
                wr32(&mut dnp, 48, dim);
                wr32(&mut dnp, 52, dnsb);
                wr32(&mut dnp, 56, bt);
                mcb.push(db, dp, d_cta, 128, &dnp);
                let last_idx = if merged_gu { 2 } else { 3 };
                if qmd_prof {
                    moe_names[il * 4..il * 4 + last_idx + 1]
                        .copy_from_slice(&mcb.names[..=last_idx]);
                }
                patch_qmd_raw(msp + moff + (last_idx * SLOT_STRIDE) as u64, |q| {
                    q.set_release0(sem_va, 0);
                });
                patch_qmd_raw(gsp + (shexp_last * SLOT_STRIDE) as u64, |q| {
                    q.set_dependent(msv + moff);
                });
            } else {
                patch_qmd_raw(gsp + (shexp_last * SLOT_STRIDE) as u64, |q| {
                    q.set_release0(sem_va, 0);
                });
            }

            handoffs.push(LayerHandoff {
                layer_idx: il,
                has_gpu_cache: lg.has_gpu_cache,
                merged_gu: lg.has_gpu_cache && lg.gate_ty == lg.up_ty,
                g_cta,
                u_cta,
                d_cta,
                pre_first_add: seg_first_add,
                pre_first_skip: seg_first_skip,
                pre_last,
                shexp_first,
                shexp_last_nocache: shexp_last,
            });

            // Fuse optional CPU-miss add + FFN residual combine + next layer/tail HC RMSNorm + Q8_0 (-40 hit / -80 miss drains/step).
            let next_fuse = match self.lgpus.get(il + 1) {
                Some(next) if next.ple.is_none() => Some((next.hc_attn.norm, next.hc_attn.di.is_q4, 0u32)),
                None if head != HeadMode::None => {
                    let tok0 = if head == HeadMode::Last { bt - 1 } else { 0 };
                    Some((a.out_hc_norm, false, tok0))
                }
                _ => None,
            };
            if let Some((w_norm, need_dsum, tok0)) = next_fuse {
                seg_first_add = push_combine_nq(
                    &mut cb,
                    a.block_out,
                    a.moe_out_sys_va,
                    a.shexp_out,
                    a.shexp_scalar,
                    w_norm,
                    need_dsum,
                    tok0,
                );
                last_combine_slot = push_combine_nq(
                    &mut cb,
                    a.block_out,
                    0,
                    a.shexp_out,
                    a.shexp_scalar,
                    w_norm,
                    need_dsum,
                    tok0,
                );
                seg_first_skip = last_combine_slot;
                prev_fused_add = Some(seg_first_add);
            } else {
                let mut ad = [0u8; 20];
                wr64(&mut ad, 0, a.block_out);
                wr64(&mut ad, 8, a.moe_out_sys_va);
                wr32(&mut ad, 16, bt * dim);
                seg_first_add = cb.push(&qk2::K_Q4_F32_ADD_B, q4k.f32_add_b, (bt * dim).div_ceil(128), 128, &ad);
                last_combine_slot = push_combine(&mut cb, a.block_out, a.shexp_out, a.shexp_scalar);
                seg_first_skip = last_combine_slot;
            }
        }

        // Tail: optional output_hc + 248,320-row lm_head + batched argmax.
        let tail_first_add = seg_first_add;
        let tail_first_skip = seg_first_skip;
        let tail_last_slot = match head {
            HeadMode::None => last_combine_slot,
            HeadMode::Last | HeadMode::All => {
                let (b_head, res_off) = if head == HeadMode::Last {
                    (1u32, ((b_tok - 1) * self.hc_dim * 4) as u64)
                } else {
                    (bt, 0u64)
                };
                if let Some(add_slot) = prev_fused_add.take() {
                    let down_slot = push_mm_bf16(&mut cb, a.out_hc_down, a.hc_xn, a.hc_lo, lr, hc_dim, b_head);
                    let down_va = gv + (down_slot * SLOT_STRIDE) as u64;
                    patch_qmd_raw(gsp + (add_slot * SLOT_STRIDE) as u64, |q| {
                        q.set_dependent(down_va);
                    });
                } else {
                    let mut onp = [0u8; 60];
                    wr64(&mut onp, 0, a.res_hc + res_off);
                    wr64(&mut onp, 8, a.out_hc_norm);
                    wr64(&mut onp, 16, a.hc_xn);
                    wr64(&mut onp, 24, a.act_qs);
                    wr64(&mut onp, 32, a.act_ds);
                    wr64(&mut onp, 40, 0);
                    wr32(&mut onp, 48, dim);
                    wr32(&mut onp, 52, b_head);
                    wrf32(&mut onp, 56, eps);
                    cb.push(&qkb::K_Q4_HC_NORM_QUANT_B, q4k.hc_norm_q_b, b_head * 4, 256, &onp);
                    push_mm_bf16(&mut cb, a.out_hc_down, a.hc_xn, a.hc_lo, lr, hc_dim, b_head);
                }
                let nb_lo = b_head * (lr / 32);
                let mut osp = [0u8; 56];
                wr64(&mut osp, 0, a.hc_lo);
                wr64(&mut osp, 8, a.hc_lo_silu);
                wr64(&mut osp, 16, a.act_qs);
                wr64(&mut osp, 24, a.act_ds);
                wr64(&mut osp, 32, 0);
                wr32(&mut osp, 40, lr);
                wr32(&mut osp, 44, lr);
                wr32(&mut osp, 48, b_head);
                wrf32(&mut osp, 52, 0.25);
                cb.push(&qkb::K_Q4_HC_LO_SILU_QUANT_B, q4k.hc_lo_silu_q_b, nb_lo.div_ceil(4), 128, &osp);
                push_mm_bf16(&mut cb, a.out_hc_up, a.hc_lo_silu, a.hc_gate, hc_dim, lr, b_head);
                let nb_dim = b_head * (dim / 32);
                let mut omp = [0u8; 68];
                wr64(&mut omp, 0, a.hc_xn);
                wr64(&mut omp, 8, a.hc_gate);
                wr64(&mut omp, 16, a.cur);
                wr64(&mut omp, 24, a.act_qs);
                wr64(&mut omp, 32, a.act_ds);
                wr64(&mut omp, 40, if a.lm_head.is_q4 { a.act_dsum } else { 0 });
                wr64(&mut omp, 48, 0);
                wr32(&mut omp, 56, 0);
                wr32(&mut omp, 60, dim);
                wr32(&mut omp, 64, b_head);
                cb.push(&qkb::K_Q4_HC_PRE_MIX_QUANT_B, q4k.hc_pre_mix_q_b, nb_dim.div_ceil(4), 128, &omp);
                push_mm_dense(&mut cb, a.lm_head, a.act_qs, a.act_ds, a.act_dsum, a.logits, vocab, dim, b_head);
                let mut amp = [0u8; 24];
                wr64(&mut amp, 0, a.logits);
                wr64(&mut amp, 8, a.argmax_sys_va);
                wr32(&mut amp, 16, vocab);
                wr32(&mut amp, 20, b_head);
                cb.push(&qkb::K_Q4_ARGMAX_F32_B, q4k.argmax_b, b_head, 256, &amp)
            }
        };
        patch_qmd_raw(gsp + (tail_last_slot * SLOT_STRIDE) as u64, |q| {
            q.set_release0(sem_va, 0);
        });

        let gbytes = cb.count * SLOT_STRIDE;
        flush_dma_pub(gsp, gbytes);
        flush_dma_pub(msp, self.n_layers * 4 * SLOT_STRIDE);
        st.dma_copy_sync(gv, gsv, gbytes)?;

        let cg = &mut self.graphs[slot];
        cg.btok = b_tok;
        cg.commit = commit;
        cg.head = head;
        cg.qmd_prof = qmd_prof;
        cg.handoffs = handoffs;
        cg.tail_first_add = tail_first_add;
        cg.tail_first_skip = tail_first_skip;
        cg.tail_last_slot = tail_last_slot;
        cg.ple_hpos_off = ple_hpos_off;
        cg.qsa_patches = qsa_patches;
        cg.qsa_sparse_armed = false;
        cg.qsa_sk_armed = false;
        cg.prof_names = cb.names;
        cg.moe_names = moe_names;
        self.prof.rebuilds += 1;
        Ok(())
    }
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

    let cfg = get_config();
    let dense_q4 = cfg.dense_q4;
    let c = &m.config;
    let dim = c.embed_dim;
    let hc_dim = c.hc_dim;
    let vocab = c.vocab_size;
    let max_seq = c.max_seq_len;
    let kpool = c.idx_kpool.max(1);
    let max_pools = (max_seq / kpool).max(1);
    let sel_stride = c.idx_top_k + kpool + 4;
    let t0 = cpu::now_nanos();
    let (arena_pa, arena_cap) = mem::model_arena_cap_range();

    let engine = nvgpu_exec::with_compute(|st| {
        st.reset_model_arena();
        let q4k = Q4Kernels::upload(st)?;

        let arena_gpu_va = if arena_pa != 0 && arena_cap > 0 {
            match st.ensure_model_arena_ro(arena_pa, arena_cap as u64) {
                Ok(va) => {
                    kprintln!(
                        "[nvgpu-qwen4] mapped host Model Arena ({} MiB @ {:#x}) -> GPU VA {:#x}",
                        arena_cap >> 20,
                        arena_pa,
                        va
                    );
                    va
                }
                Err(e) => {
                    kprintln!("[nvgpu-qwen4] host arena map skipped ({}); using staged DMA", e);
                    0
                }
            }
        } else {
            0
        };

        let mut w_bytes: u64 = 0;
        w_bytes += f32_aligned(m.rope_cos.len()) + f32_aligned(m.rope_sin.len());
        w_bytes += f32_aligned(m.output_hc.norm.len())
            + bf16_aligned(m.output_hc.down.unwrap())
            + bf16_aligned(m.output_hc.up)
            + dense_aligned(m.output, dense_q4);
        for l in &m.layers {
            for hc in [&l.hc_attn, &l.hc_ffn] {
                w_bytes += f32_aligned(hc.norm.len())
                    + dense_aligned(hc.down_inject.unwrap(), dense_q4)
                    + dense_aligned(hc.up, dense_q4);
            }
            if let Some(p) = &l.ple {
                w_bytes += dense_aligned(p.key, dense_q4)
                    + dense_aligned(p.value, dense_q4)
                    + f32_aligned(p.norm_key.len())
                    + f32_aligned(p.norm_query.len())
                    + f32_aligned(p.norm_conv.len())
                    + f32_aligned(p.conv1d.len());
            }
            match &l.mixer {
                Qwen4Mixer::DeltaNet(d) => {
                    w_bytes += dense_aligned(d.qkv_gate.unwrap(), dense_q4)
                        + bf16_aligned(d.beta_alpha.unwrap())
                        + f32_aligned(d.conv1d.len())
                        + f32_aligned(d.dt_bias.len())
                        + f32_aligned(d.ssm_a.len())
                        + f32_aligned(d.ssm_norm.len())
                        + dense_aligned(d.ssm_out, dense_q4);
                }
                Qwen4Mixer::Qsa(q) => {
                    w_bytes += dense_aligned(q.wq, dense_q4)
                        + dense_aligned(q.wk, dense_q4)
                        + dense_aligned(q.wv, dense_q4)
                        + dense_aligned(q.wo, dense_q4)
                        + f32_aligned(q.q_norm.len())
                        + f32_aligned(q.k_norm.len())
                        + bf16_aligned(q.idx_k_proj.unwrap())
                        + bf16_aligned(q.idx_q_proj.unwrap())
                        + f32_aligned(q.idx_q_norm.len())
                        + f32_aligned(q.idx_k_norm.len());
                }
            }
            w_bytes += bf16_aligned(l.ffn_gate_inp)
                + bf16_slice_aligned(l.ffn_gate_inp_shexp.as_ref().unwrap().len())
                + dense_aligned(l.ffn_gate_shexp.unwrap(), dense_q4)
                + dense_aligned(l.ffn_up_shexp.unwrap(), dense_q4)
                + dense_aligned(l.ffn_down_shexp.unwrap(), false);
        }
        w_bytes += 2 << 20;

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

        let act_cap: u64 = 40 << 20;
        let min_need_mib = ((w_bytes + state_total as u64 + kv_total + act_cap) >> 20) + 32;
        if min_need_mib > st.vram_free_mib() {
            return Err(format!(
                "qwen4exp needs >= {} MiB VRAM (dense={}, ctx={}), only {} MiB free",
                min_need_mib,
                if dense_q4 { "Q4_0" } else { "Q8_0" },
                max_seq,
                st.vram_free_mib()
            ));
        }

        kprintln!(
            "[nvgpu-qwen4] uploading '{}' ({}L dense={} ctx={} always-active={}MiB state+kv={}MiB, free={}MiB)...",
            c.name,
            c.n_layers,
            if dense_q4 { "Q4_0" } else { "Q8_0" },
            max_seq,
            w_bytes >> 20,
            (state_total as u64 + kv_total) >> 20,
            st.vram_free_mib()
        );

        let mut w_slab = VramSlab::new(st, w_bytes)?;
        let (state_slab_va, _) = st.alloc_vram_mapped(state_total as u64, 2 << 20)?;
        let (kv_slab_va, _) = st.alloc_vram_mapped(kv_total, 2 << 20)?;
        let mut act = VramSlab::new(st, act_cap)?;

        // Batched B=1..=8 activation & rollback-save buffers.
        let res_hc = act.alloc((MAX_BATCH * hc_dim * 4) as u64, 256)?;
        let hc_xn = act.alloc((MAX_BATCH * hc_dim * 4) as u64, 256)?;
        let hc_lo = act.alloc((MAX_BATCH * (c.hc_low_rank + HC_COUNT) * 4) as u64, 256)?;
        let hc_lo_silu = act.alloc((MAX_BATCH * c.hc_low_rank * 4) as u64, 256)?;
        let hc_gate = act.alloc((MAX_BATCH * hc_dim * 4) as u64, 256)?;
        let cur = act.alloc((MAX_BATCH * dim * 4) as u64, 256)?;
        let block_out = act.alloc((MAX_BATCH * dim * 4) as u64, 256)?;
        let ple_key = act.alloc((MAX_BATCH * hc_dim * 4) as u64, 256)?;
        let ple_val = act.alloc((MAX_BATCH * dim * 4) as u64, 256)?;
        let ple_tmp_norm = act.alloc((MAX_BATCH * hc_dim * 4) as u64, 256)?;
        let z_out = act.alloc((MAX_BATCH * c.ssm_d_inner * 4) as u64, 256)?;
        let gdn_qkvz_stride = (MAX_BATCH * (c.ssm_conv_dim + c.ssm_d_inner) * 4) as u64;
        let gdn_conv_stride = (MAX_BATCH * c.ssm_conv_dim * 4) as u64;
        let gdn_ba_stride = (MAX_BATCH * 64 * 4) as u64;
        let gdn_save_qkvz_base = act.alloc((c.n_recr_layers as u64) * gdn_qkvz_stride, 256)?;
        let gdn_save_conv_base = act.alloc((c.n_recr_layers as u64) * gdn_conv_stride, 256)?;
        let gdn_save_ba_base = act.alloc((c.n_recr_layers as u64) * gdn_ba_stride, 256)?;
        let idx_k_stride = (MAX_BATCH * 128 * 4) as u64;
        let idx_save_k_base = act.alloc((c.n_attn_layers as u64) * idx_k_stride, 256)?;
        let q_full = act.alloc((MAX_BATCH * 9216 * 4) as u64, 256)?;
        let q_out = act.alloc((MAX_BATCH * 16 * 256 * 4) as u64, 256)?;
        let idx_q_raw = act.alloc((MAX_BATCH * 512 * 4) as u64, 256)?;
        let idx_scores = act.alloc((MAX_BATCH * max_pools * 4) as u64, 256)?;
        let idx_sel = act.alloc((MAX_BATCH * sel_stride * 4) as u64, 256)?;
        let router = act.alloc((MAX_BATCH * 256 * 4) as u64, 256)?;
        let moe_single_bytes = (MAX_UNIQ_EXP * MAX_BATCH * 512 * 4) as u64;
        let moe_gate = act.alloc(moe_single_bytes * 2, 256)?;
        let moe_up = moe_gate + moe_single_bytes;
        let moe_qs = act.alloc((MAX_UNIQ_EXP * MAX_BATCH * 512) as u64, 256)?;
        let moe_ds = act.alloc((MAX_UNIQ_EXP * MAX_BATCH * 16 * 4) as u64, 256)?;
        let shexp_gu = act.alloc((MAX_BATCH * 1024 * 4) as u64, 256)?;
        let shexp_qs = act.alloc((MAX_BATCH * 512) as u64, 256)?;
        let shexp_ds = act.alloc((MAX_BATCH * 16 * 4) as u64, 256)?;
        let shexp_out = act.alloc((MAX_BATCH * dim * 4) as u64, 256)?;
        let shexp_scalar = act.alloc(256, 256)?;
        let act_qs = act.alloc((MAX_BATCH * hc_dim) as u64, 256)?;
        let act_ds = act.alloc(((MAX_BATCH * hc_dim / 32) * 4) as u64, 256)?;
        let act_dsum = act.alloc(((MAX_BATCH * hc_dim / 32) * 4) as u64, 256)?;
        let tap_va = act.alloc((MAX_BATCH * 5 * dim * 4) as u64, 256)?;
        let logits = act.alloc((MAX_BATCH * vocab * 4) as u64, 256)?;

        let graph_cap = 1200usize;
        let graph_bytes_cap = (graph_cap * SLOT_STRIDE) as u64;
        let moe_qmd_bytes = (c.n_layers * 4 * SLOT_STRIDE) as u64;
        let (all_g_sys_va, all_g_sys_pa) =
            st.alloc_sysmem_mapped(graph_bytes_cap * GRAPH_CACHE_SLOTS as u64, 4096)?;
        let all_g_vram_va = act.alloc(graph_bytes_cap * GRAPH_CACHE_SLOTS as u64, 256)?;
        let (all_m_sys_va, all_m_sys_pa) =
            st.alloc_sysmem_mapped(moe_qmd_bytes * GRAPH_CACHE_SLOTS as u64, 4096)?;
        let mut graphs = Vec::with_capacity(GRAPH_CACHE_SLOTS);
        for s in 0..GRAPH_CACHE_SLOTS {
            let goff = graph_bytes_cap * s as u64;
            let moff = moe_qmd_bytes * s as u64;
            graphs.push(CachedGraph {
                vram_va: all_g_vram_va + goff,
                sys_va: all_g_sys_va + goff,
                sys_pa: all_g_sys_pa + goff,
                moe_sys_va: all_m_sys_va + moff,
                moe_sys_pa: all_m_sys_pa + moff,
                btok: 0,
                commit: false,
                head: HeadMode::None,
                qmd_prof: false,
                last_use: 0,
                handoffs: Vec::with_capacity(c.n_layers),
                tail_first_add: 0,
                tail_first_skip: 0,
                tail_last_slot: 0,
                ple_hpos_off: None,
                qsa_patches: Vec::with_capacity(c.n_attn_layers),
                qsa_sparse_armed: false,
                qsa_sk_armed: false,
                prof_names: Vec::new(),
                moe_names: Vec::new(),
            });
        }
        let ts_cap = graph_cap + c.n_layers * 4;
        let (ts_sys_va, ts_sys_pa) = st.alloc_sysmem_mapped((ts_cap * 16) as u64, 4096)?;

        let commit_cap = 80usize;
        let commit_bytes_cap = (commit_cap * SLOT_STRIDE) as u64;
        let (commit_sys_va, commit_sys_pa) = st.alloc_sysmem_mapped(commit_bytes_cap, 4096)?;
        let commit_vram_va = act.alloc(commit_bytes_cap, 256)?;

        // 288 KiB coherent sysmem handoff cluster (256B-aligned sub-buffers).
        let (sys_va, sys_pa) = st.alloc_sysmem_mapped(294_912, 4096)?;
        let emb_sys_va = sys_va;
        let emb_sys_pa = sys_pa;
        let ple_sys_va = sys_va + 65_536;
        let ple_sys_pa = sys_pa + 65_536;
        let cur_sys_va = sys_va + 131_072;
        let cur_sys_pa = sys_pa + 131_072;
        let moe_out_sys_va = sys_va + 196_608;
        let moe_out_sys_pa = sys_pa + 196_608;
        let top_idx_sys_va = sys_va + 262_144;
        let top_idx_sys_pa = sys_pa + 262_144;
        let top_w_sys_va = sys_va + 262_400;
        let top_w_sys_pa = sys_pa + 262_400;
        let argmax_sys_va = sys_va + 262_656;
        let argmax_sys_pa = sys_pa + 262_656;
        let exp_desc_sys_va = sys_va + 266_240; // 4096 B block for up to 64 unique experts
        let exp_desc_sys_pa = sys_pa + 266_240;
        let slot_g_sys_va = exp_desc_sys_va; // 512 B
        let slot_g_sys_pa = exp_desc_sys_pa;
        let slot_u_sys_va = exp_desc_sys_va + 512; // 512 B
        let slot_u_sys_pa = exp_desc_sys_pa + 512;
        let slot_d_sys_va = exp_desc_sys_va + 1024; // 512 B
        let slot_d_sys_pa = exp_desc_sys_pa + 1024;
        let slot_mask_sys_va = exp_desc_sys_va + 1536; // 512 B (up to 128 merged gate+up masks)
        let slot_mask_sys_pa = exp_desc_sys_pa + 1536;
        let slot_tokw_sys_va = exp_desc_sys_va + 2048; // 2048 B ([64][8] f32)
        let slot_tokw_sys_pa = exp_desc_sys_pa + 2048;

        // Temporary upload staging reclaimed before ExpertVramCache fills remaining VRAM!
        let stage_vram_mark = st.vram_cursor();
        let need_q4_stage = dense_q4 || (cfg.dflash_enabled && cfg.dflash_q4);
        let chunk_blocks = ((st.stage_bytes.min(8 << 20)) / 34) & !3;
        let (raw_va, _) = st.alloc_vram_mapped((chunk_blocks * 34) as u64, 2 << 20)?;
        let (q8_qs_va, q8_ds_va) = if need_q4_stage {
            let (q, _) = st.alloc_vram_mapped((chunk_blocks * 32) as u64, 2 << 20)?;
            let (d, _) = st.alloc_vram_mapped((chunk_blocks * 2) as u64, 4096)?;
            (q, d)
        } else {
            (0, 0)
        };
        st.flush_tlb();

        let mut stg = UploadStage {
            raw_va,
            q8_qs_va,
            q8_ds_va,
            chunk_blocks,
            repack_q4_prog: q4k.repack_q4,
            row_f32: Vec::with_capacity(hc_dim),
            q8_buf: Vec::new(),
        };

        st.zero_vram_range(state_slab_va, state_total)?;
        st.zero_vram_range(kv_slab_va, kv_total as usize)?;

        let rope_cos = upload_f32(st, &mut w_slab, &m.rope_cos)?;
        let rope_sin = upload_f32(st, &mut w_slab, &m.rope_sin)?;
        let out_hc_norm = upload_f32(st, &mut w_slab, &m.output_hc.norm)?;
        let out_hc_down = upload_as_bf16(st, &mut w_slab, m.output_hc.down.unwrap(), &mut stg.row_f32)?;
        let out_hc_up = upload_as_bf16(st, &mut w_slab, m.output_hc.up, &mut stg.row_f32)?;
        let lm_head = upload_dense_mat(st, &mut w_slab, m.output, dense_q4, &mut stg)?;

        let conv_base = state_slab_va + state_ssm_bytes;
        let ple_hist = conv_base + state_conv_bytes;
        let idx_acc_base = ple_hist + state_ple_bytes;

        let mut lgpus = Vec::with_capacity(c.n_layers);
        for (il, l) in m.layers.iter().enumerate() {
            let hc_attn = HcGpu {
                norm: upload_f32(st, &mut w_slab, &l.hc_attn.norm)?,
                di: upload_dense_mat(st, &mut w_slab, l.hc_attn.down_inject.unwrap(), dense_q4, &mut stg)?,
                up: upload_dense_mat(st, &mut w_slab, l.hc_attn.up, dense_q4, &mut stg)?,
            };
            let hc_ffn = HcGpu {
                norm: upload_f32(st, &mut w_slab, &l.hc_ffn.norm)?,
                di: upload_dense_mat(st, &mut w_slab, l.hc_ffn.down_inject.unwrap(), dense_q4, &mut stg)?,
                up: upload_dense_mat(st, &mut w_slab, l.hc_ffn.up, dense_q4, &mut stg)?,
            };
            let ple = if let Some(p) = &l.ple {
                Some(PleGpu {
                    key: upload_dense_mat(st, &mut w_slab, p.key, dense_q4, &mut stg)?,
                    val: upload_dense_mat(st, &mut w_slab, p.value, dense_q4, &mut stg)?,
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
                    qkvz: upload_dense_mat(st, &mut w_slab, d.qkv_gate.unwrap(), dense_q4, &mut stg)?,
                    ba: upload_as_bf16(st, &mut w_slab, d.beta_alpha.unwrap(), &mut stg.row_f32)?,
                    conv: upload_f32(st, &mut w_slab, &d.conv1d)?,
                    dt: upload_f32(st, &mut w_slab, &d.dt_bias)?,
                    a: upload_f32(st, &mut w_slab, &d.ssm_a)?,
                    norm: upload_f32(st, &mut w_slab, &d.ssm_norm)?,
                    out: upload_dense_mat(st, &mut w_slab, d.ssm_out, dense_q4, &mut stg)?,
                    cstate: conv_base + (l.recr_slot * c.ssm_conv_dim * 3 * 4) as u64,
                    sstate: state_slab_va + (l.recr_slot * 32 * 128 * 128 * 4) as u64,
                    save_qkvz: gdn_save_qkvz_base + (l.recr_slot as u64) * gdn_qkvz_stride,
                    save_conv: gdn_save_conv_base + (l.recr_slot as u64) * gdn_conv_stride,
                    save_ba: gdn_save_ba_base + (l.recr_slot as u64) * gdn_ba_stride,
                },
                Qwen4Mixer::Qsa(q) => {
                    let slot_base =
                        kv_slab_va + (l.attn_slot as u64) * (2 * kv_layer_bytes + idx_pool_layer_bytes);
                    MixerGpu::Qsa {
                        wqkv: upload_dense_group(st, &mut w_slab, &[q.wq, q.wk, q.wv], dense_q4, &mut stg)?,
                        wo: upload_dense_mat(st, &mut w_slab, q.wo, dense_q4, &mut stg)?,
                        qn: upload_f32(st, &mut w_slab, &q.q_norm)?,
                        kn: upload_f32(st, &mut w_slab, &q.k_norm)?,
                        ik_proj: upload_as_bf16(st, &mut w_slab, q.idx_k_proj.unwrap(), &mut stg.row_f32)?,
                        iq_proj: upload_as_bf16(st, &mut w_slab, q.idx_q_proj.unwrap(), &mut stg.row_f32)?,
                        iq_norm: upload_f32(st, &mut w_slab, &q.idx_q_norm)?,
                        ik_norm: upload_f32(st, &mut w_slab, &q.idx_k_norm)?,
                        kc: slot_base,
                        vc: slot_base + kv_layer_bytes,
                        idx_pool: slot_base + 2 * kv_layer_bytes,
                        idx_acc: idx_acc_base + (l.attn_slot * 128 * 4) as u64,
                        save_k: idx_save_k_base + (l.attn_slot as u64) * idx_k_stride,
                    }
                }
            };
            let router = upload_as_bf16(st, &mut w_slab, l.ffn_gate_inp, &mut stg.row_f32)?;
            let shexp_inp = upload_f32_as_bf16(st, &mut w_slab, l.ffn_gate_inp_shexp.as_ref().unwrap())?;
            let shexp_gu = upload_dense_group(
                st,
                &mut w_slab,
                &[l.ffn_gate_shexp.unwrap(), l.ffn_up_shexp.unwrap()],
                dense_q4,
                &mut stg,
            )?;
            let shexp_d = upload_dense_mat(st, &mut w_slab, l.ffn_down_shexp.unwrap(), false, &mut stg)?;
            lgpus.push(LayerGpu {
                hc_attn,
                hc_ffn,
                ple,
                mixer,
                router,
                shexp_inp,
                shexp_gu,
                shexp_d,
                gate_ty: l.ffn_gate_exps.ty,
                up_ty: l.ffn_up_exps.ty,
                down_ty: l.ffn_down_exps.ty,
                has_gpu_cache: false,
                tap_slot: None,
            });
            if (il + 1) % 4 == 0 {
                crate::fb::pump_live_mid_inference();
            }
        }

        // Upload companion DFlash2 drafter while upload staging is alive; reclaim staging after!
        // Note: allocate DFlash2 right after staging, so move staging reclaim cleanly after both?
        // Actually reuse `stg` for DFlash2, then keep DFlash2 permanently allocated in VRAM
        // (staging was only 8-16 MiB and gets bypassed only if DFlash2 loaded!).
        // Better: load DFlash2 BEFORE reclaiming staging (only 8 MiB gap when dense=Q8_0, 16 MiB when Q4_0).
        let dflash = if cfg.dflash_enabled {
            NvGpuDFlash2::try_load(
                st,
                m,
                lm_head,
                logits,
                max_seq,
                cfg.dflash_q4,
                &mut stg,
                q4k.quant_q8_rows,
                q4k.mm,
                q4k.rmsnorm_q_b,
                q4k.swiglu_ilv_q,
            )
        } else {
            None
        };
        drop(stg);
        if dflash.is_none() {
            st.restore_vram_cursor(stage_vram_mark);
        }
        if let Some(ref df) = dflash {
            for (slot, &lid) in df.target_layers.iter().enumerate() {
                if lid < lgpus.len() {
                    lgpus[lid].tap_slot = Some(slot);
                }
            }
        }

        let mut cache = ExpertVramCache::build(
            st,
            m,
            16,
            arena_pa,
            arena_cap as u64,
            arena_gpu_va,
        )?;
        cache.set_tuning(cfg.promote_min_freq, cfg.max_promote_per_layer, cfg.max_inflight_ce);
        cache.set_limit(cfg.cache_mib as u64);
        cache.last_ce_sem = 0;
        for (il, lg) in lgpus.iter_mut().enumerate() {
            lg.has_gpu_cache = cache.layer_bucket[il] != u8::MAX;
        }

        let sem_va = st.next_compute_sem().0;
        let mut eng = NvGpuQwen4 {
            n_layers: c.n_layers,
            dense_q4,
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
            vram_used_mib: st.vram_used_mib(),
            q4k,
            sem_va,
            lgpus,
            a: ActAddrs {
                res_hc,
                hc_xn,
                hc_lo,
                hc_lo_silu,
                hc_gate,
                cur,
                block_out,
                ple_key,
                ple_val,
                ple_hist,
                ple_tmp_norm,
                z_out,
                q_full,
                q_out,
                idx_q_raw,
                idx_scores,
                idx_sel,
                router,
                moe_gate,
                moe_up,
                moe_qs,
                moe_ds,
                shexp_gu,
                shexp_qs,
                shexp_ds,
                shexp_out,
                shexp_scalar,
                act_qs,
                act_ds,
                act_dsum,
                tap_va,
                logits,
                rope_cos,
                rope_sin,
                out_hc_norm,
                out_hc_down,
                out_hc_up,
                lm_head,
                emb_sys_va,
                ple_sys_va,
                cur_sys_va,
                moe_out_sys_va,
                top_idx_sys_va,
                top_w_sys_va,
                argmax_sys_va,
                slot_g_sys_va,
                slot_u_sys_va,
                slot_d_sys_va,
                slot_mask_sys_va,
                slot_tokw_sys_va,
            },
            cache,
            dflash,
            mtp: m.mtp.as_ref().map(|_| MtpRuntime::new(m)),
            prof: Qwen4Prof::default(),
            state_slab_va,
            state_slab_bytes: state_total,
            token_history: Vec::with_capacity(max_seq.min(256)),
            ple_hist_pos: 0,
            pending_pos0: 0,
            pending_hpos: 0,
            pending_btok: 0,
            graph_cap,
            graph_lru_tick: 0,
            graphs,
            ts_sys_va,
            ts_sys_pa,
            ts_cap,
            qmd_prof_batches: 0,
            qmd_prof_tokens: 0,
            qmd_prof_stats: Vec::with_capacity(48),
            commit_sys_va,
            commit_sys_pa,
            commit_vram_va,
            commit_cap,
            commit_built: false,
            commit_last_slot: 0,
            commit_ple_hpos_off: None,
            commit_ku_offs: Vec::with_capacity(64),
            commit_qsa_offs: Vec::with_capacity(c.n_attn_layers),
            emb_sys_pa,
            ple_sys_pa,
            cur_sys_pa,
            moe_out_sys_pa,
            top_idx_sys_pa,
            top_w_sys_pa,
            argmax_sys_pa,
            exp_desc_sys_pa,
            slot_g_sys_pa,
            slot_u_sys_pa,
            slot_d_sys_pa,
            slot_mask_sys_pa,
            slot_tokw_sys_pa,
            patch_copies: Vec::with_capacity(224),
            moe_scratch: Qwen4MoeScratch::new(dim, c.ff_exp, c.n_experts_used),
            grouped_scratch: Qwen4GroupedMoeScratch::new(dim, c.ff_exp, crate::smp::online_cores().max(1)),
            cur_host: vec![0.0; MAX_BATCH * dim],
            moe_host: vec![0.0; MAX_BATCH * dim],
        };

        // Pre-arm B=1 with logits for immediate parity check.
        eng.select_graph(st, 1, true, HeadMode::All, false)?;
        eng.prof.rebuilds = 0;
        eng.upload_ms = (cpu::now_nanos() - t0) / 1_000_000;
        kprintln!(
            "[nvgpu-qwen4] READY in {}ms: dense={} {} cached exp slots ({} MiB) dflash2={} ctx={} {}MiB VRAM used ({}MiB free)",
            eng.upload_ms,
            if dense_q4 { "Q4_0" } else { "Q8_0" },
            eng.cache.stats.total_slots,
            eng.cache.stats.total_mib,
            eng.dflash.is_some(),
            max_seq,
            eng.vram_used_mib,
            st.vram_free_mib()
        );
        Ok(eng)
    })?;

    unsafe {
        ACTIVE_Q4 = Some(engine);
    }
    ACTIVE_FLAG.store(true, Ordering::Release);
    Ok(true)
}

#[inline]
pub(crate) fn record_patch(
    copies: &mut Vec<(u64, u64, usize)>,
    vram_base: u64,
    sys_va_base: u64,
    sys_pa_base: u64,
    off: usize,
    len: usize,
) {
    flush_dma_pub(sys_pa_base + off as u64, len);
    copies.push((vram_base + off as u64, sys_va_base + off as u64, len));
}

fn project_mtp_argmax(
    st: &mut ComputeState,
    a: &ActAddrs,
    q4k: &Q4Kernels,
    embed_dim: usize,
    vocab_size: usize,
    commit_vram_va: u64,
    commit_sys_va: u64,
    commit_sys_pa: u64,
    commit_cap: usize,
    moe_out_sys_pa: u64,
    argmax_sys_pa: u64,
    cur: &[f32],
    head_built: &mut bool,
) -> Result<u32, String> {
    unsafe {
        core::ptr::copy_nonoverlapping(cur.as_ptr(), moe_out_sys_pa as *mut f32, embed_dim);
    }
    flush_dma_pub(moe_out_sys_pa, embed_dim * 4);
    let base_off = (MTP_HEAD_SLOT * SLOT_STRIDE) as u64;
    let hv = commit_vram_va + base_off;
    let hsv = commit_sys_va + base_off;
    let hsp = commit_sys_pa + base_off;
    let (sva, sem_t) = st.next_compute_sem();
    if !*head_built {
        let mut cb = ChainBuilder::new(hv, hsp, commit_cap - MTP_HEAD_SLOT);
        let dim = embed_dim as u32;
        let nblk = dim / 32;
        let mut qp = [0u8; 36];
        wr64(&mut qp, 0, a.moe_out_sys_va);
        wr64(&mut qp, 8, a.act_qs);
        wr64(&mut qp, 16, a.act_ds);
        wr64(&mut qp, 24, if a.lm_head.is_q4 { a.act_dsum } else { 0 });
        wr32(&mut qp, 32, nblk);
        cb.push(&qk2::K_Q4_QUANT_Q8_0_ROWS, q4k.quant_q8_rows, nblk.div_ceil(4), 128, &qp);
        push_mm_dense_qmd(
            &mut cb,
            q4k.mm,
            a.lm_head,
            a.act_qs,
            a.act_ds,
            a.act_dsum,
            a.logits,
            vocab_size as u32,
            dim,
            1,
        );
        let mut amp = [0u8; 24];
        wr64(&mut amp, 0, a.logits);
        wr64(&mut amp, 8, a.argmax_sys_va);
        wr32(&mut amp, 16, vocab_size as u32);
        wr32(&mut amp, 20, 1);
        let last = cb.push(&qkb::K_Q4_ARGMAX_F32_B, q4k.argmax_b, 1, 256, &amp);
        patch_qmd_raw(hsp + (last * SLOT_STRIDE) as u64, |q| {
            q.set_release0(sva, sem_t);
        });
        let bytes = cb.count * SLOT_STRIDE;
        flush_dma_pub(hsp, bytes);
        st.dma_copy_sync(hv, hsv, bytes)?;
        *head_built = true;
    } else {
        let rel_off = 2 * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
        unsafe { write_volatile((hsp + rel_off as u64) as *mut u32, sem_t) };
        flush_dma_pub(hsp + rel_off as u64, 4);
        st.dma_copy_sync(hv + rel_off as u64, hsv + rel_off as u64, 4)?;
    }
    st.submit_qmd_chain_sync(hv, sem_t, 4000, "q4_mtp_head")?;
    fence(Ordering::Acquire);
    Ok(unsafe { read_volatile(argmax_sys_pa as *const u32) })
}

/// Runs the companion DFlash2 GPU block-diffusion drafter (or built-in `blk.40` MTP fallback)
/// to propose `0..=max_draft` tokens.
pub fn draft_tokens(
    model: &Qwen4ExpModel<'_>,
    anchor_tok: u32,
    pos0: usize,
    max_draft: usize,
    out_tokens: &mut Vec<u32>,
) -> Result<(), String> {
    out_tokens.clear();
    if max_draft == 0 {
        return Ok(());
    }
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if g.dflash_ready() {
        let df = g.dflash.as_mut().unwrap();
        let cfg_max = CFG_DFLASH_DRAFT_MAX.load(Ordering::Relaxed);
        let n_draft = max_draft.min(cfg_max).min(df.max_draft);
        if n_draft == 0 {
            return Ok(());
        }
        let p_min = (CFG_DFLASH_P_MIN_X100.load(Ordering::Relaxed) as f32) * 0.01;
        return nvgpu_exec::with_compute(|st| {
            df.draft(st, model, anchor_tok, pos0, n_draft, p_min, out_tokens)
        });
    }
    if !g.mtp_ready() {
        return Ok(());
    }
    let n_draft = max_draft.min(CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed));
    if n_draft == 0 || pos0 + n_draft >= g.max_seq_len {
        return Ok(());
    }
    let runner = eff_cpu_runner();
    let mtp = g.mtp.as_mut().unwrap();
    mtp.flush_sync(model, &runner)?;
    if !mtp.has_prev || mtp.pos + 1 != pos0 {
        return Ok(());
    }
    let t0 = cpu::now_nanos();
    let a = &g.a;
    let q4k = &g.q4k;
    let dim = g.embed_dim;
    let vocab = g.vocab_size;
    let cv = g.commit_vram_va;
    let csv = g.commit_sys_va;
    let csp = g.commit_sys_pa;
    let ccap = g.commit_cap;
    let moe_pa = g.moe_out_sys_pa;
    let arg_pa = g.argmax_sys_pa;
    nvgpu_exec::with_compute(|st| {
        model
            .mtp_step_hidden(anchor_tok, &mtp.h_prev, mtp.pos, &mut mtp.state, &runner, Some(&mut mtp.cur))
            .map_err(String::from)?;
        mtp.pos += 1;
        mtp.has_prev = false;
        let first_tok = project_mtp_argmax(
            st, a, q4k, dim, vocab, cv, csv, csp, ccap, moe_pa, arg_pa, &mtp.cur, &mut mtp.head_built,
        )?;
        out_tokens.push(first_tok);
        if n_draft > 1 {
            mtp.saved_acc.copy_from_slice(mtp.state.idx_pool_acc());
            mtp.h_tmp.copy_from_slice(mtp.state.res_hc());
            let mut cur_tok = first_tok;
            for s in 1..n_draft {
                model
                    .mtp_step_hidden(
                        cur_tok,
                        &mtp.h_tmp,
                        mtp.pos + (s - 1),
                        &mut mtp.state,
                        &runner,
                        Some(&mut mtp.cur),
                    )
                    .map_err(String::from)?;
                cur_tok = project_mtp_argmax(
                    st, a, q4k, dim, vocab, cv, csv, csp, ccap, moe_pa, arg_pa, &mtp.cur, &mut mtp.head_built,
                )?;
                out_tokens.push(cur_tok);
                mtp.h_tmp.copy_from_slice(mtp.state.res_hc());
            }
            mtp.state.restore_idx_pool_acc(&mtp.saved_acc);
        }
        Ok(())
    })?;
    mtp.draft_calls += 1;
    mtp.draft_ns += cpu::now_nanos().saturating_sub(t0);
    Ok(())
}

/// Single-token convenience wrapper over `forward_batch`.
pub fn forward_token(
    model: &Qwen4ExpModel<'_>,
    token: u32,
    pos: usize,
    compute_logits: bool,
    out_logits: Option<&mut [f32]>,
    runner: &dyn ParallelRunner,
) -> Result<Option<u32>, String> {
    let mode = if !compute_logits {
        BatchLogitsMode::None
    } else if out_logits.is_some() {
        BatchLogitsMode::AllLogits
    } else {
        BatchLogitsMode::AllGreedy
    };
    let mut greedy = [0u32; MAX_BATCH];
    forward_batch(model, &[token], pos, mode, true, 0, out_logits, &mut greedy, runner)?;
    Ok(if compute_logits { Some(greedy[0]) } else { None })
}

/// Executes a batch of `1..=8` tokens through the hybrid GPU+CPU Qwen4-35B-A3B engine.
///
/// - When `commit == true` (prefill or single-token decode): commits PLE/DeltaNet/indexer state
///   in-place and injects target `attn_mix.cur` taps `tokens[inject_skip..]` into DFlash2.
/// - When `commit == false` (speculative verify): leaves recurrent/conv/PLE/indexer states
///   read-only and records coordinates for a subsequent `commit_batch(k_acc)` call.
#[allow(clippy::too_many_arguments)]
pub fn forward_batch(
    model: &Qwen4ExpModel<'_>,
    tokens: &[u32],
    pos0: usize,
    mode: BatchLogitsMode,
    commit: bool,
    inject_skip: usize,
    out_logits: Option<&mut [f32]>,
    out_greedy: &mut [u32; MAX_BATCH],
    _runner: &dyn ParallelRunner,
) -> Result<(), String> {
    let cpu_runner = eff_cpu_runner();
    let runner: &dyn ParallelRunner = &cpu_runner;
    let b_tok = tokens.len();
    if b_tok == 0 || b_tok > MAX_BATCH {
        return Err(format!("invalid GPU batch size {}", b_tok));
    }
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if pos0 + b_tok > g.max_seq_len {
        return Err(String::from("GPU KV cache context limit reached"));
    }

    let t_emb = cpu::now_nanos();
    let dim = g.embed_dim;
    let emb_dst = unsafe { core::slice::from_raw_parts_mut(g.emb_sys_pa as *mut f32, b_tok * dim) };
    let has_ple = model.config.ple_layer.is_some();
    let ple_dst = unsafe { core::slice::from_raw_parts_mut(g.ple_sys_pa as *mut f32, b_tok * dim) };
    g.token_history.truncate(pos0);
    for (t, &tok) in tokens.iter().enumerate() {
        model.lookup_token_embd(tok, &mut emb_dst[t * dim..(t + 1) * dim]);
        if has_ple {
            model.lookup_ple_embd(&g.token_history, tok, &mut ple_dst[t * dim..(t + 1) * dim]);
        }
        g.token_history.push(tok);
    }
    flush_dma_pub(g.emb_sys_pa, b_tok * dim * 4);
    if has_ple {
        flush_dma_pub(g.ple_sys_pa, b_tok * dim * 4);
    }
    g.cache.begin_step();

    let hpos_start = g.ple_hist_pos;
    if commit {
        if has_ple {
            g.ple_hist_pos = (g.ple_hist_pos + b_tok) % 9;
        }
        g.pending_btok = 0;
    } else {
        g.pending_pos0 = pos0;
        g.pending_hpos = hpos_start;
        g.pending_btok = b_tok;
    }

    let pos0_u32 = pos0 as u32;
    let max_seq_in_b = pos0 + b_tok;
    let n_pool_max = max_seq_in_b / g.idx_kpool;
    let top_pools = g.idx_top_k / g.idx_kpool;
    let any_sparse = n_pool_max > top_pools;

    let t_patch = cpu::now_nanos();
    g.prof.emb_ns += t_patch.saturating_sub(t_emb);
    g.prof.tokens += b_tok as u64;
    g.prof.batches += 1;
    if any_sparse {
        g.prof.sparse_tokens += b_tok as u64;
    }

    let head = mode.head_mode();
    let spec_budget = if !commit && b_tok > 1 {
        CFG_MOE_SPEC_BUDGET.load(Ordering::Relaxed)
    } else {
        0
    };

    nvgpu_exec::with_compute(|st| {
        let qmd_prof = CFG_QMD_PROF.load(Ordering::Relaxed);
        let g_slot = g.select_graph(st, b_tok, commit, head, qmd_prof)?;
        if qmd_prof {
            unsafe {
                core::ptr::write_bytes(g.ts_sys_pa as *mut u8, 0, g.ts_cap * 16);
            }
            flush_dma_pub(g.ts_sys_pa, g.ts_cap * 16);
        }

        let (gv, gsv, gsp, msp, tail_first_add, tail_first_skip, tail_last_slot, n_handoffs) = {
            let cg = &mut g.graphs[g_slot];
            let gv = cg.vram_va;
            let gsv = cg.sys_va;
            let gsp = cg.sys_pa;
            let pc = &mut g.patch_copies;
            pc.clear();

            if let Some(off) = cg.ple_hpos_off {
                unsafe { write_volatile((gsp + off as u64) as *mut u32, hpos_start as u32) };
                record_patch(pc, gv, gsv, gsp, off, 4);
            }

            let use_sk = b_tok == 1 && (pos0 + 1) >= 512;
            let flip_sparse = any_sparse != cg.qsa_sparse_armed;
            let flip_sk = use_sk != cg.qsa_sk_armed;
            let sc_gx = (b_tok as u32) * (n_pool_max as u32).div_ceil(4).max(1);
            for qp in &cg.qsa_patches {
                let sel_va = if any_sparse { g.a.idx_sel } else { 0 };
                let (sel_off, pos_off) = if use_sk && qp.sk_part_slot.is_some() {
                    (qp.sk_sel_off, qp.sk_pos_off)
                } else {
                    (qp.attn_sel_off, qp.attn_pos_off)
                };
                unsafe {
                    write_volatile((gsp + qp.idx_pos_off as u64) as *mut u32, pos0_u32);
                    write_volatile((gsp + qp.norm_pos_off as u64) as *mut u32, pos0_u32);
                    write_volatile((gsp + sel_off as u64) as *mut u64, sel_va);
                    write_volatile((gsp + pos_off as u64) as *mut u32, pos0_u32);
                }
                record_patch(pc, gv, gsv, gsp, qp.idx_pos_off, 4);
                record_patch(pc, gv, gsv, gsp, qp.norm_pos_off, 4);
                record_patch(pc, gv, gsv, gsp, sel_off, 8);
                record_patch(pc, gv, gsv, gsp, pos_off, 4);

                if any_sparse {
                    let sc_base = qp.idx_sc_slot * SLOT_STRIDE;
                    set_slot_grid_x(gsp + sc_base as u64, sc_gx);
                    unsafe {
                        write_volatile((gsp + qp.idx_sc_pos_off as u64) as *mut u32, pos0_u32);
                        write_volatile(
                            (gsp + (qp.idx_sc_pos_off + 4) as u64) as *mut u32,
                            n_pool_max as u32,
                        );
                        write_volatile((gsp + qp.idx_top_pos_off as u64) as *mut u32, pos0_u32);
                    }
                    record_patch(pc, gv, gsv, gsp, sc_base + QMD_GRID_X_OFF, 4);
                    record_patch(pc, gv, gsv, gsp, sc_base + CBUF_GRID_X_OFF, 4);
                    record_patch(pc, gv, gsv, gsp, qp.idx_sc_pos_off, 8);
                    record_patch(pc, gv, gsv, gsp, qp.idx_top_pos_off, 4);
                }
                if flip_sparse || flip_sk {
                    let attn_entry = if use_sk {
                        qp.sk_part_slot.unwrap_or(qp.attn_slot)
                    } else {
                        qp.attn_slot
                    };
                    let nr_off = qp.norm_rope_slot * SLOT_STRIDE;
                    let nr_target = if any_sparse { qp.idx_q_slot } else { attn_entry };
                    let nr_va = gv + (nr_target * SLOT_STRIDE) as u64;
                    patch_qmd_raw(gsp + nr_off as u64, |q| q.set_dependent(nr_va));
                    record_patch(pc, gv, gsv, gsp, nr_off, 256);
                    if flip_sk && qp.sk_part_slot.is_some() {
                        let top_off = qp.idx_top_slot * SLOT_STRIDE;
                        let att_va = gv + (attn_entry * SLOT_STRIDE) as u64;
                        patch_qmd_raw(gsp + top_off as u64, |q| q.set_dependent(att_va));
                        record_patch(pc, gv, gsv, gsp, top_off, 256);
                    }
                }
            }
            cg.qsa_sparse_armed = any_sparse;
            cg.qsa_sk_armed = use_sk;
            (
                gv,
                gsv,
                gsp,
                cg.moe_sys_pa,
                cg.tail_first_add,
                cg.tail_first_skip,
                cg.tail_last_slot,
                cg.handoffs.len(),
            )
        };

        let mut pre_targets = [0u32; 48];
        let mut sh_targets = [0u32; 48];
        for (i, h) in g.graphs[g_slot].handoffs.iter().enumerate() {
            let (_, pt) = st.next_compute_sem();
            pre_targets[i] = pt;
            let poff = h.pre_last * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
            unsafe { write_volatile((gsp + poff as u64) as *mut u32, pt) };
            record_patch(&mut g.patch_copies, gv, gsv, gsp, poff, 4);

            let (_, shtt) = st.next_compute_sem();
            sh_targets[i] = shtt;
            if !h.has_gpu_cache {
                let soff = h.shexp_last_nocache * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
                unsafe { write_volatile((gsp + soff as u64) as *mut u32, shtt) };
                record_patch(&mut g.patch_copies, gv, gsv, gsp, soff, 4);
            }
        }
        let (_, tail_target) = st.next_compute_sem();
        let toff = tail_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
        unsafe { write_volatile((gsp + toff as u64) as *mut u32, tail_target) };
        record_patch(&mut g.patch_copies, gv, gsv, gsp, toff, 4);

        st.dma_copy_batch_sync(&g.patch_copies)?;
        g.prof.patch_dma_ns += cpu::now_nanos().saturating_sub(t_patch);

        // Execute all 40 layers with grouped unique-expert union + dynamic hit_cnt GPU QMDs!
        let mut prev_had_cpu_miss = false;
        let mut layer_added = [false; 48];
        let bt_u = b_tok as u32;
        for i in 0..n_handoffs {
            let h = &g.graphs[g_slot].handoffs[i];
            let h_layer_idx = h.layer_idx;
            let h_has_gpu_cache = h.has_gpu_cache;
            let h_merged_gu = h.merged_gu;
            let h_g_cta = h.g_cta;
            let h_u_cta = h.u_cta;
            let h_d_cta = h.d_cta;
            let h_pre_first_add = h.pre_first_add;
            let h_pre_first_skip = h.pre_first_skip;
            let h_shexp_first = h.shexp_first;
            layer_added[i] = prev_had_cpu_miss;
            let t0 = cpu::now_nanos();
            let entry_slot = if prev_had_cpu_miss {
                h_pre_first_add
            } else {
                h_pre_first_skip
            };
            st.submit_qmd_chain_sync(
                gv + (entry_slot * SLOT_STRIDE) as u64,
                pre_targets[i],
                4000,
                "q4_pre_b",
            )?;
            let t1 = cpu::now_nanos();
            g.prof.gpu_pre_ns += t1.saturating_sub(t0);

            fence(Ordering::Acquire);
            let mut eid_to_u = [-1i8; 256];
            let mut u_eid = [0usize; MAX_UNIQ_EXP];
            let mut u_mask = [0u32; MAX_UNIQ_EXP];
            let mut u_w = [[0.0f32; MAX_BATCH]; MAX_UNIQ_EXP];
            let mut u_wsum = [0.0f32; MAX_UNIQ_EXP];
            let mut u_hit: [Option<(u64, u64, u64)>; MAX_UNIQ_EXP] = [None; MAX_UNIQ_EXP];
            let mut n_uniq = 0usize;

            unsafe {
                for t in 0..b_tok {
                    let row = t * 8;
                    for s in 0..8 {
                        let eid = read_volatile((g.top_idx_sys_pa as *const u32).add(row + s)) as usize;
                        let w = read_volatile((g.top_w_sys_pa as *const f32).add(row + s));
                        let slot = eid_to_u[eid];
                        let u = if slot >= 0 {
                            slot as usize
                        } else {
                            let nu = n_uniq;
                            eid_to_u[eid] = nu as i8;
                            u_eid[nu] = eid;
                            n_uniq += 1;
                            nu
                        };
                        u_mask[u] |= 1u32 << t;
                        u_w[u][t] = w;
                        u_wsum[u] += w;
                    }
                }
            }

            for u in 0..n_uniq {
                if h_has_gpu_cache {
                    u_hit[u] = g.cache.lookup(st, h_layer_idx, u_eid[u], u_mask[u].count_ones() as u16);
                } else {
                    g.cache.stats.misses += 1;
                }
            }

            // Optional MoE-Spec approximate verification budget (OFF by default: spec_budget == 0).
            // Always pins every expert of token t=0 so rejected anchor tokens remain 100% exact!
            let mut keep = [true; MAX_UNIQ_EXP];
            if spec_budget > 0 && n_uniq > spec_budget {
                let mut pinned = 0usize;
                let mut cand = [0usize; MAX_UNIQ_EXP];
                let mut nc = 0usize;
                for u in 0..n_uniq {
                    if (u_mask[u] & 1) != 0 {
                        pinned += 1;
                    } else {
                        cand[nc] = u;
                        nc += 1;
                        keep[u] = false;
                    }
                }
                let extra = spec_budget.saturating_sub(pinned);
                // Partial selection of top `extra` by weight sum (tie-break: VRAM hit).
                for a_i in 0..extra.min(nc) {
                    let mut best = a_i;
                    for b_i in (a_i + 1)..nc {
                        let ub = cand[b_i];
                        let ubest = cand[best];
                        let better = u_wsum[ub] > u_wsum[ubest]
                            || (u_wsum[ub] == u_wsum[ubest] && u_hit[ub].is_some() && u_hit[ubest].is_none());
                        if better {
                            best = b_i;
                        }
                    }
                    cand.swap(a_i, best);
                    keep[cand[a_i]] = true;
                }
                // Renormalize remaining expert weights for draft tokens t = 1..b_tok.
                for t in 1..b_tok {
                    let mut sw = 0.0f32;
                    for u in 0..n_uniq {
                        if keep[u] && ((u_mask[u] >> t) & 1) != 0 {
                            sw += u_w[u][t];
                        }
                    }
                    if sw > 0.0 && (sw - 1.0).abs() > 1e-5 {
                        let inv = 1.0 / sw;
                        for u in 0..n_uniq {
                            if keep[u] && ((u_mask[u] >> t) & 1) != 0 {
                                u_w[u][t] *= inv;
                            }
                        }
                    }
                }
            }

            let mut hit_cnt = 0usize;
            let mut uva_tmp = [0u64; MAX_UNIQ_EXP];
            let mut msk_tmp = [0u32; MAX_UNIQ_EXP];
            let mut miss_eids = [0usize; MAX_UNIQ_EXP];
            let mut miss_masks = [0u32; MAX_UNIQ_EXP];
            let mut miss_w = [[0.0f32; MAX_BATCH]; MAX_UNIQ_EXP];
            let mut miss_cnt = 0usize;

            unsafe {
                for u in 0..n_uniq {
                    if !keep[u] {
                        continue;
                    }
                    if let Some((gva, uva, dva)) = u_hit[u] {
                        write_volatile((g.slot_g_sys_pa as *mut u64).add(hit_cnt), gva);
                        if h_merged_gu {
                            uva_tmp[hit_cnt] = uva;
                            msk_tmp[hit_cnt] = u_mask[u];
                        } else {
                            write_volatile((g.slot_u_sys_pa as *mut u64).add(hit_cnt), uva);
                        }
                        write_volatile((g.slot_d_sys_pa as *mut u64).add(hit_cnt), dva);
                        write_volatile((g.slot_mask_sys_pa as *mut u32).add(hit_cnt), u_mask[u]);
                        let tw_dst = (g.slot_tokw_sys_pa as *mut f32).add(hit_cnt * MAX_BATCH);
                        for t in 0..b_tok {
                            write_volatile(tw_dst.add(t), u_w[u][t]);
                        }
                        hit_cnt += 1;
                    } else {
                        miss_eids[miss_cnt] = u_eid[u];
                        miss_masks[miss_cnt] = u_mask[u];
                        miss_w[miss_cnt] = u_w[u];
                        miss_cnt += 1;
                    }
                }
                if h_has_gpu_cache {
                    let launch_e = (hit_cnt.max(1)) as u32;
                    let mpa = msp + (h_layer_idx * 4 * SLOT_STRIDE) as u64;
                    if h_merged_gu {
                        if hit_cnt == 0 {
                            write_volatile(g.slot_mask_sys_pa as *mut u32, 0u32);
                            write_volatile((g.slot_mask_sys_pa as *mut u32).add(1), 0u32);
                        } else {
                            for k in 0..hit_cnt {
                                write_volatile(
                                    (g.slot_g_sys_pa as *mut u64).add(hit_cnt + k),
                                    uva_tmp[k],
                                );
                                write_volatile(
                                    (g.slot_mask_sys_pa as *mut u32).add(hit_cnt + k),
                                    msk_tmp[k],
                                );
                            }
                        }
                        flush_dma_pub(g.exp_desc_sys_pa, 4096);
                        set_slot_grid_x(mpa, h_g_cta * launch_e * 2);
                        let silu_pa = mpa + SLOT_STRIDE as u64;
                        set_slot_grid_x(silu_pa, (launch_e * bt_u * 16).div_ceil(4));
                        let up_va = g.a.moe_gate + (launch_e as u64) * (bt_u as u64) * 512 * 4;
                        write_volatile((silu_pa + (256 + 0x160 + 8) as u64) as *mut u64, up_va);
                        write_volatile((silu_pa + (256 + 0x160 + 48) as u64) as *mut u32, launch_e);
                        let dn_pa = mpa + (2 * SLOT_STRIDE) as u64;
                        set_slot_grid_x(dn_pa, h_d_cta * launch_e);
                        write_volatile((dn_pa + QMD_REL0_PAYLOAD_OFF as u64) as *mut u32, sh_targets[i]);
                        flush_dma_pub(mpa, 3 * SLOT_STRIDE);
                    } else {
                        if hit_cnt == 0 {
                            write_volatile(g.slot_mask_sys_pa as *mut u32, 0u32);
                        }
                        flush_dma_pub(g.exp_desc_sys_pa, 4096);
                        set_slot_grid_x(mpa, h_g_cta * launch_e);
                        set_slot_grid_x(mpa + SLOT_STRIDE as u64, h_u_cta * launch_e);
                        let silu_pa = mpa + (2 * SLOT_STRIDE) as u64;
                        set_slot_grid_x(silu_pa, (launch_e * bt_u * 16).div_ceil(4));
                        write_volatile((silu_pa + (256 + 0x160 + 48) as u64) as *mut u32, launch_e);
                        let dn_pa = mpa + (3 * SLOT_STRIDE) as u64;
                        set_slot_grid_x(dn_pa, h_d_cta * launch_e);
                        write_volatile((dn_pa + QMD_REL0_PAYLOAD_OFF as u64) as *mut u32, sh_targets[i]);
                        flush_dma_pub(mpa, 4 * SLOT_STRIDE);
                    }
                }
            }

            // Launch GPU shared expert + exact `hit_cnt` cached routed experts ASYNC!
            st.submit_qmd_chain_async(gv + (h_shexp_first * SLOT_STRIDE) as u64);

            g.prof.total_layers += 1;
            let t2 = cpu::now_nanos();
            if miss_cnt > 0 {
                let n_elem = b_tok * dim;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        g.cur_sys_pa as *const f32,
                        g.cur_host.as_mut_ptr(),
                        n_elem,
                    );
                }
                if b_tok == 1 {
                    let mut mw1 = [0.0f32; 8];
                    for m_i in 0..miss_cnt {
                        mw1[m_i] = miss_w[m_i][0];
                    }
                    model.eval_routed_experts(
                        h_layer_idx,
                        &g.cur_host[..dim],
                        &miss_eids[..miss_cnt],
                        &mw1[..miss_cnt],
                        &mut g.moe_host[..dim],
                        runner,
                        &mut g.moe_scratch,
                    );
                } else {
                    g.moe_host[..n_elem].fill(0.0);
                    model.eval_routed_experts_grouped(
                        h_layer_idx,
                        &g.cur_host[..n_elem],
                        b_tok,
                        &miss_eids[..miss_cnt],
                        &miss_masks[..miss_cnt],
                        &miss_w[..miss_cnt],
                        &mut g.moe_host[..n_elem],
                        runner,
                        &mut g.grouped_scratch,
                    );
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        g.moe_host.as_ptr(),
                        g.moe_out_sys_pa as *mut f32,
                        n_elem,
                    );
                }
                flush_dma_pub(g.moe_out_sys_pa, n_elem * 4);
                g.cache.maybe_promote_missed(st, h_layer_idx, &miss_eids[..miss_cnt], b_tok);
                prev_had_cpu_miss = true;
            } else {
                g.prof.gpu_only_layers += 1;
                prev_had_cpu_miss = false;
            }
            let t3 = cpu::now_nanos();
            g.prof.overlap_cpu_ns += t3.saturating_sub(t2);

            st.wait_compute_sem(sh_targets[i], 4000, "q4_shexp_moe_b")?;
            g.prof.overlap_wait_ns += cpu::now_nanos().saturating_sub(t3);
        }

        let t_tail = cpu::now_nanos();
        let tail_entry = if prev_had_cpu_miss {
            tail_first_add
        } else {
            tail_first_skip
        };
        st.submit_qmd_chain_sync(
            gv + (tail_entry * SLOT_STRIDE) as u64,
            tail_target,
            4000,
            "q4_tail_b",
        )?;
        g.prof.tail_ns += cpu::now_nanos().saturating_sub(t_tail);
        if qmd_prof {
            g.record_qmd_prof(g_slot, &layer_added[..n_handoffs], prev_had_cpu_miss, b_tok);
        }

        if commit && inject_skip < b_tok && let Some(df) = g.dflash.as_mut() {
            let n_inj = b_tok - inject_skip;
            let tap_src = g.a.tap_va + (inject_skip * 5 * dim * 4) as u64;
            df.inject(st, tap_src, pos0 + inject_skip, n_inj)?;
        }
        if g.mtp_ready() && let Some(mtp) = g.mtp.as_mut() {
            let n_floats = b_tok * g.hc_dim;
            let bytes = unsafe {
                core::slice::from_raw_parts_mut(mtp.pending_h.as_mut_ptr() as *mut u8, n_floats * 4)
            };
            st.download_bytes_from_vram(g.a.res_hc, bytes)?;
            if commit {
                if pos0 == 0 {
                    mtp.reset();
                } else {
                    mtp.flush_sync(model, runner)?;
                }
                if mtp.pos + usize::from(mtp.has_prev) == pos0 {
                    mtp.observe_pending(model, tokens, b_tok, runner)?;
                }
            } else {
                mtp.pending_toks[..b_tok].copy_from_slice(tokens);
                mtp.pending_btok = b_tok;
            }
        }

        match mode {
            BatchLogitsMode::None => Ok(()),
            BatchLogitsMode::Last => {
                fence(Ordering::Acquire);
                out_greedy[0] = unsafe { read_volatile(g.argmax_sys_pa as *const u32) };
                if let Some(dst) = out_logits {
                    let n = dst.len().min(g.vocab_size);
                    let bytes = unsafe {
                        core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4)
                    };
                    st.download_bytes_from_vram(g.a.logits, bytes)?;
                }
                Ok(())
            }
            BatchLogitsMode::AllGreedy => {
                fence(Ordering::Acquire);
                unsafe {
                    for t in 0..b_tok {
                        out_greedy[t] = read_volatile((g.argmax_sys_pa as *const u32).add(t));
                    }
                }
                Ok(())
            }
            BatchLogitsMode::AllLogits => {
                fence(Ordering::Acquire);
                unsafe {
                    for t in 0..b_tok {
                        out_greedy[t] = read_volatile((g.argmax_sys_pa as *const u32).add(t));
                    }
                }
                if let Some(dst) = out_logits {
                    let n = dst.len().min(b_tok * g.vocab_size);
                    let bytes = unsafe {
                        core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4)
                    };
                    st.download_bytes_from_vram(g.a.logits, bytes)?;
                }
                Ok(())
            }
        }
    })
}

/// Zero-copy selective state commit after a read-only speculative verification batch (`commit = false`).
/// Commits exactly `k_acc` (`1..=pending_btok`) tokens into PLE history, all 30 DeltaNet conv+SSM
/// states (`p_out == 0` fast commit mode), all 10 QSA indexer accumulators, and DFlash2's ring KV.
pub fn commit_batch(k_acc: usize) -> Result<(), String> {
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if k_acc == 0 || k_acc > g.pending_btok {
        return Err(format!("invalid commit_batch k_acc={} pending={}", k_acc, g.pending_btok));
    }
    let t0 = cpu::now_nanos();
    let k_u = k_acc as u32;
    let dim = g.embed_dim as u32;
    let cdim = g.ssm_conv_dim as u32;
    let zdim = g.ssm_d_inner as u32;
    let pos0 = g.pending_pos0;
    let hpos = g.pending_hpos;
    let eps = g.rms_eps;
    let q4k = g.q4k;
    let a = &g.a;

    nvgpu_exec::with_compute(|st| {
        let (sva, sem_t) = st.next_compute_sem();
        if !g.commit_built {
            g.commit_ple_hpos_off = None;
            g.commit_ku_offs.clear();
            g.commit_qsa_offs.clear();
            let mut cb = ChainBuilder::new(g.commit_vram_va, g.commit_sys_pa, MTP_HEAD_SLOT);
            for lg in &g.lgpus {
                if lg.ple.is_some() {
                    let mut pp = [0u8; 92];
                    wr64(&mut pp, 0, 0); // p_res == 0 -> fast commit-only tmp_norm -> hist!
                    wr64(&mut pp, 56, a.ple_hist);
                    wr64(&mut pp, 64, a.ple_tmp_norm);
                    wr32(&mut pp, 72, hpos as u32);
                    wr32(&mut pp, 76, dim);
                    wr32(&mut pp, 80, k_u);
                    wr32(&mut pp, 84, k_u);
                    wrf32(&mut pp, 88, eps);
                    let sl = cb.push(&qkb::K_Q4_PLE_GATE_CONV_ADD_B, q4k.ple_conv_b, 4, 256, &pp);
                    g.commit_ple_hpos_off = Some(cb.param_off(sl, 72));
                    g.commit_ku_offs.push(cb.param_off(sl, 80));
                }
                match &lg.mixer {
                    MixerGpu::DeltaNet {
                        dt, a: sa, cstate, sstate, save_qkvz, save_conv, save_ba, ..
                    } => {
                        let mut cp = [0u8; 60];
                        wr64(&mut cp, 0, *save_qkvz);
                        wr64(&mut cp, 8, *cstate);
                        wr64(&mut cp, 16, 0);
                        wr64(&mut cp, 24, 0); // out_conv == 0 -> fast commit-only!
                        wr64(&mut cp, 32, 0);
                        wr32(&mut cp, 40, cdim);
                        wr32(&mut cp, 44, zdim);
                        wr32(&mut cp, 48, k_u);
                        wr32(&mut cp, 52, k_u);
                        wrf32(&mut cp, 56, eps);
                        let sl_c = cb.push(&qkb::K_Q4_GDN_CONV_SILU_B, q4k.gdn_conv_b, cdim.div_ceil(128), 128, &cp);
                        g.commit_ku_offs.push(cb.param_off(sl_c, 48));

                        let mut gp = [0u8; 92];
                        wr64(&mut gp, 0, *save_conv);
                        wr64(&mut gp, 8, 0);
                        wr64(&mut gp, 16, *save_ba);
                        wr64(&mut gp, 24, *dt);
                        wr64(&mut gp, 32, *sa);
                        wr64(&mut gp, 40, 0);
                        wr64(&mut gp, 48, *sstate);
                        wr64(&mut gp, 56, 0); // p_out == 0 -> fast commit-only!
                        wr64(&mut gp, 64, 0);
                        wr64(&mut gp, 72, 0);
                        wr32(&mut gp, 80, k_u);
                        wr32(&mut gp, 84, k_u);
                        wrf32(&mut gp, 88, eps);
                        let sl_g = cb.push(&qk2::K_Q4_GDN_STEP_B, q4k.gdn_step_b, 32, 512, &gp);
                        g.commit_ku_offs.push(cb.param_off(sl_g, 80));
                    }
                    MixerGpu::Qsa {
                        ik_norm, idx_acc, idx_pool, save_k, ..
                    } => {
                        let mut ip = [0u8; 64];
                        wr64(&mut ip, 0, *save_k);
                        wr64(&mut ip, 8, *idx_acc);
                        wr64(&mut ip, 16, *idx_pool);
                        wr64(&mut ip, 24, *ik_norm);
                        wr64(&mut ip, 32, a.rope_cos);
                        wr64(&mut ip, 40, a.rope_sin);
                        wr32(&mut ip, 48, pos0 as u32);
                        wr32(&mut ip, 52, k_u);
                        wr32(&mut ip, 56, k_u);
                        wrf32(&mut ip, 60, eps);
                        let sl_i = cb.push(&qkb::K_Q4_IDX_POOL_UPDATE_B, q4k.idx_pool_upd_b, 1, 128, &ip);
                        g.commit_qsa_offs.push(cb.param_off(sl_i, 48));
                    }
                }
            }
            let last = cb.end_segment();
            g.commit_last_slot = last;
            patch_qmd_raw(g.commit_sys_pa + (last * SLOT_STRIDE) as u64, |q| {
                q.set_release0(sva, sem_t);
            });
            let cbytes = cb.count * SLOT_STRIDE;
            flush_dma_pub(g.commit_sys_pa, cbytes);
            st.dma_copy_sync(g.commit_vram_va, g.commit_sys_va, cbytes)?;
            g.commit_built = true;
        } else {
            let cv = g.commit_vram_va;
            let csv = g.commit_sys_va;
            let csp = g.commit_sys_pa;
            let pc = &mut g.patch_copies;
            pc.clear();
            if let Some(off) = g.commit_ple_hpos_off {
                unsafe { write_volatile((csp + off as u64) as *mut u32, hpos as u32) };
                record_patch(pc, cv, csv, csp, off, 4);
            }
            for &off in &g.commit_ku_offs {
                unsafe {
                    let p = (csp + off as u64) as *mut u32;
                    write_volatile(p, k_u);
                    write_volatile(p.add(1), k_u);
                }
                record_patch(pc, cv, csv, csp, off, 8);
            }
            let pos_u = pos0 as u32;
            for &off in &g.commit_qsa_offs {
                unsafe {
                    let p = (csp + off as u64) as *mut u32;
                    write_volatile(p, pos_u);
                    write_volatile(p.add(1), k_u);
                    write_volatile(p.add(2), k_u);
                }
                record_patch(pc, cv, csv, csp, off, 12);
            }
            let soff = g.commit_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
            unsafe { write_volatile((csp + soff as u64) as *mut u32, sem_t) };
            record_patch(pc, cv, csv, csp, soff, 4);
            st.dma_copy_batch_sync(pc)?;
        }
        st.submit_qmd_chain_sync(g.commit_vram_va, sem_t, 4000, "q4_commit")?;

        if g.commit_ple_hpos_off.is_some() {
            g.ple_hist_pos = (hpos + k_acc) % 9;
        }
        g.token_history.truncate(pos0 + k_acc);
        g.pending_btok = 0;
        g.prof.commit_ns += cpu::now_nanos().saturating_sub(t0);

        if let Some(df) = g.dflash.as_mut() {
            df.inject(st, g.a.tap_va, pos0, k_acc)?;
        }
        if let Some(mtp) = g.mtp.as_mut()
            && mtp.pending_btok > 0
        {
            let n = k_acc.min(mtp.pending_btok);
            mtp.sync_toks.extend_from_slice(&mtp.pending_toks[..n]);
            mtp.sync_h.extend_from_slice(&mtp.pending_h[..n * mtp.hc_dim]);
            mtp.pending_btok = 0;
        }
        Ok(())
    })
}
