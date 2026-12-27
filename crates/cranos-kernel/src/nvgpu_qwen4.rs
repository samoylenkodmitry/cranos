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

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};

use cranos_llm::quant::{
    SimdCaps, dequantize_row, f32_slice_to_bf16_le, quantize_f32_row_to_raw_q8_0,
};
use cranos_llm::{
    GgmlType, MoeDispatchScratch, ParallelRunner, Qwen4ExpModel, Qwen4ExpState,
    Qwen4GroupedMoeScratch, Qwen4Mat, Qwen4Mixer, Qwen4MoeScratch,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    QmdProfTable, Qwen4GraphSlotKey, qwen4_moe_launch_grid, qwen4_qsa_sparse_params,
    select_qwen4_graph_slot, vram_slab_align_alloc, write_dense_cols_err_into,
    write_dense_group_cols_err_into, write_q8_len_err_into, write_qwen4_invalid_batch_err_into,
    write_qwen4_invalid_commit_err_into, write_qwen4_vram_insufficient_err_into,
    write_vram_slab_overflow_err_into,
};
use cranos_runtime::nvgpu_host_hotpath::{
    Qwen4DrafterProf, Qwen4ProfSnapshot, Qwen4StatusSnapshot, write_qmd_prof_json_into,
    write_qwen4_prof_line_into, write_qwen4_status_line_into,
};
use cranos_runtime::vram_layout::{
    CacheLimit, GPU_STATE_RESET_CHUNK_BYTES, GpuStateResetPhase, GpuStateResetState,
    KvCacheSizingRequest, ResumableBatchPhase, ResumableBatchState, SHARED_CACHE_HEADROOM_MIB,
    plan_remainder_kv_cache, shared_cache_limit_mib,
};

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_dflash2::{DFlash2DiskLoader, DFlash2UploadJob, NvGpuDFlash2};
use crate::nvgpu_exec::{self, ComputeState, QmdV203, init_cbuf0_header};
use crate::nvgpu_kernels::{self, NvKernelBlob};
use crate::nvgpu_llm::UploadStep;
use crate::nvgpu_qwen4_b_kernels as qkb;
use crate::nvgpu_qwen4_cache::{ExpertCacheBuildJob, ExpertVramCache};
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

/// Progress outcome of one frame-budgeted [`step_forward_batch`] tick.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ForwardStep {
    /// Batch yielded cleanly to Core 0 after exhausting its step budget; call [`step_forward_batch`]
    /// on the next main-loop tick to continue.
    Pending,
    /// Batch completed all layers and output-head readout, returning greedy argmax tokens.
    Done([u32; MAX_BATCH]),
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

pub fn desired_cpu_workers() -> usize {
    let cfg = CFG_CPU_WORKERS.load(Ordering::Relaxed);
    if cfg == 0 {
        crate::smp::physical_cores()
            .min(crate::smp::online_cores())
            .max(1)
    } else {
        cfg.min(crate::smp::physical_cores()).max(1)
    }
}

fn eff_cpu_runner() -> crate::llm_session::SmpRunner {
    crate::llm_session::SmpRunner::new(desired_cpu_workers())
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
        && unsafe {
            (*core::ptr::addr_of!(ACTIVE_Q4))
                .as_ref()
                .is_some_and(|g| g.dflash_ready())
        }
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
        CFG_CTX_OVERRIDE.store(
            if v == 0 { 0 } else { v.clamp(512, 32768) },
            Ordering::Relaxed,
        );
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
            let manual_mib = CFG_CACHE_MIB.load(Ordering::Relaxed) as u64;
            let manual_opt = (manual_mib > 0).then_some(manual_mib);
            if nvgpu_exec::with_compute(|st| {
                let limit = if st.is_shared_card() {
                    let vc = crate::gpu_bridge::active_venus_client_count();
                    g.last_venus_clients = vc;
                    LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
                    CacheLimit::MaxMib(shared_cache_limit_mib(
                        st.vram_total_mib(),
                        vc,
                        g.base_vram_mib,
                        SHARED_CACHE_HEADROOM_MIB,
                        manual_opt,
                    ))
                } else {
                    CacheLimit::from_config_mib(manual_mib)
                };
                g.cache.set_limit_reclaim(st, limit);
                g.vram_used_mib = st.vram_used_mib();
                Ok(())
            })
            .is_err()
            {
                g.cache.set_limit(CacheLimit::from_config_mib(manual_mib));
            }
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
    cb: &mut ChainBuilder<'_>,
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
            cb.push(
                &qk2::K_MATMUL_Q4_0_DP4A_B,
                mk.mm_q4_b,
                rows.div_ceil(8),
                128,
                &p,
            )
        } else if rows <= 512 && cols >= 2048 {
            cb.push(
                &qk2::K_MATMUL_Q4_0_DP4A_B_8R,
                mk.mm_q4_8r,
                rows.div_ceil(8),
                256,
                &p,
            )
        } else if rows < 12288 {
            cb.push(
                &qk2::K_MATMUL_Q4_0_DP4A_B_16R,
                mk.mm_q4_16r,
                rows.div_ceil(16),
                128,
                &p,
            )
        } else {
            cb.push(
                &qk2::K_MATMUL_Q4_0_DP4A_B,
                mk.mm_q4_b,
                rows.div_ceil(32),
                128,
                &p,
            )
        }
    } else {
        let gx = if b == 1 {
            rows.div_ceil(8)
        } else {
            rows.div_ceil(16)
        };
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
    const BLOBS: [&'static NvKernelBlob; 41] = [
        &qkb::K_Q4_INIT_HC_B,
        &qkb::K_Q4_HC_NORM_QUANT_B,
        &qkb::K_Q4_HC_LO_SILU_QUANT_B,
        &qkb::K_Q4_HC_PRE_MIX_QUANT_B,
        &qkb::K_Q4_HC_COMBINE_B,
        &qkb::K_Q4_HC_COMBINE_NORM_QUANT_B,
        &qkb::K_Q4_PLE_GATE_CONV_ADD_B,
        &qkb::K_Q4_GDN_CONV_SILU_B,
        &qk2::K_Q4_GDN_STEP_B,
        &qkb::K_Q4_QSA_NORM_ROPE_KV_B,
        &qkb::K_Q4_QSA_ATTN_F16_HD256_B,
        &qkb::K_Q4_QSA_ATTN_F16_HD256_SK_PART,
        &qkb::K_Q4_QSA_ATTN_F16_HD256_SK_REDUCE,
        &qkb::K_Q4_IDX_POOL_UPDATE_B,
        &qkb::K_Q4_IDX_SCORE_POOLS_B,
        &qkb::K_Q4_IDX_TOP_POOLS_B,
        &qkb::K_Q4_ROUTER_TOP8_SOFTMAX_B,
        &qkb::K_Q4_ARGMAX_F32_B,
        &qkb::K_Q4_RMSNORM_QUANT_B,
        &qk2::K_REPACK_Q8_0_TO_Q4_0,
        &qk2::K_Q4_QUANT_Q8_0_ROWS,
        &qk2::K_MATMUL_Q8_0_DP4A_B,
        &qk2::K_MATMUL_Q4_0_DP4A_B,
        &qk2::K_MATMUL_Q4_0_DP4A_B_16R,
        &qk2::K_MATMUL_Q4_0_DP4A_B_8R,
        &qk2::K_MATMUL_BF16_B,
        &qk2::K_MATMUL_BF16_B_SK4,
        &qk2::K_MOE_Q4_K_GU_SLOT,
        &qk2::K_MOE_Q4_K_DN_SLOT,
        &qk2::K_MOE_Q5_K_GU_SLOT,
        &qk2::K_MOE_Q5_K_DN_SLOT,
        &qk2::K_MOE_Q2_K_GU_SLOT,
        &qk2::K_MOE_Q2_K_DN_SLOT,
        &qk2::K_MOE_Q6_K_GU_SLOT,
        &qk2::K_MOE_Q6_K_DN_SLOT,
        &qk2::K_MOE_Q8_0_RAW_GU_SLOT,
        &qk2::K_MOE_Q8_0_RAW_DN_SLOT,
        &qk2::K_MOE_IQ4_XS_GU_SLOT,
        &qk2::K_MOE_IQ4_XS_DN_SLOT,
        &qk2::K_Q4_SILU_MUL_QUANT_SLOT,
        &qk2::K_Q4_SWIGLU_INTERLEAVED_QUANT,
    ];

    fn from_addrs(v: &[u64], f32_add_b: u64) -> Self {
        Self {
            init_hc_b: v[0],
            hc_norm_q_b: v[1],
            hc_lo_silu_q_b: v[2],
            hc_pre_mix_q_b: v[3],
            hc_combine_b: v[4],
            hc_combine_nq_b: v[5],
            ple_conv_b: v[6],
            gdn_conv_b: v[7],
            gdn_step_b: v[8],
            qsa_norm_rope_b: v[9],
            qsa_attn_b: v[10],
            qsa_attn_sk_part: v[11],
            qsa_attn_sk_reduce: v[12],
            idx_pool_upd_b: v[13],
            idx_score_b: v[14],
            idx_top_b: v[15],
            router_top8_b: v[16],
            argmax_b: v[17],
            rmsnorm_q_b: v[18],
            repack_q4: v[19],
            quant_q8_rows: v[20],
            mm: DenseMmKernels {
                mm_q8_b: v[21],
                mm_q4_b: v[22],
                mm_q4_16r: v[23],
                mm_q4_8r: v[24],
            },
            mm_bf16_b: v[25],
            mm_bf16_b_sk4: v[26],
            moe_q4k_gu: v[27],
            moe_q4k_dn: v[28],
            moe_q5k_gu: v[29],
            moe_q5k_dn: v[30],
            moe_q2k_gu: v[31],
            moe_q2k_dn: v[32],
            moe_q6k_gu: v[33],
            moe_q6k_dn: v[34],
            moe_q8raw_gu: v[35],
            moe_q8raw_dn: v[36],
            moe_iq4xs_gu: v[37],
            moe_iq4xs_dn: v[38],
            silu_mul_q_slot: v[39],
            swiglu_ilv_q: v[40],
            f32_add_b,
        }
    }

    fn upload_step(
        st: &mut ComputeState,
        addrs: &mut Vec<u64>,
        deadline: u64,
    ) -> Result<Option<Self>, String> {
        while addrs.len() < Self::BLOBS.len() {
            let va = st.upload_kernel_blob(Self::BLOBS[addrs.len()])?;
            addrs.push(va);
            if cpu::now_nanos() >= deadline {
                return Ok(None);
            }
        }
        let f32_add_b = st.upload_kernel_blob(&qk2::K_Q4_F32_ADD_B)?;
        Ok(Some(Self::from_addrs(addrs, f32_add_b)))
    }

    fn moe_gu(&self, ty: GgmlType, ncols: u32) -> (&'static NvKernelBlob, u64, u32, u32) {
        match ty {
            GgmlType::Q4K => (&qk2::K_MOE_Q4_K_GU_SLOT, self.moe_q4k_gu, ncols / 256, 16),
            GgmlType::Q5K => (&qk2::K_MOE_Q5_K_GU_SLOT, self.moe_q5k_gu, ncols / 256, 16),
            GgmlType::Q2K => (&qk2::K_MOE_Q2_K_GU_SLOT, self.moe_q2k_gu, ncols / 256, 16),
            GgmlType::Q6K => (&qk2::K_MOE_Q6_K_GU_SLOT, self.moe_q6k_gu, ncols / 256, 4),
            GgmlType::Q8_0 => (
                &qk2::K_MOE_Q8_0_RAW_GU_SLOT,
                self.moe_q8raw_gu,
                ncols / 32,
                4,
            ),
            GgmlType::Iq4Xs => (
                &qk2::K_MOE_IQ4_XS_GU_SLOT,
                self.moe_iq4xs_gu,
                ncols / 256,
                16,
            ),
            _ => unreachable!("checked by ExpertVramCache"),
        }
    }

    fn moe_dn(&self, ty: GgmlType, ncols: u32) -> (&'static NvKernelBlob, u64, u32, u32) {
        match ty {
            GgmlType::Q4K => (&qk2::K_MOE_Q4_K_DN_SLOT, self.moe_q4k_dn, ncols / 256, 16),
            GgmlType::Q5K => (&qk2::K_MOE_Q5_K_DN_SLOT, self.moe_q5k_dn, ncols / 256, 16),
            GgmlType::Q2K => (&qk2::K_MOE_Q2_K_DN_SLOT, self.moe_q2k_dn, ncols / 256, 16),
            GgmlType::Q6K => (&qk2::K_MOE_Q6_K_DN_SLOT, self.moe_q6k_dn, ncols / 256, 4),
            GgmlType::Q8_0 => (
                &qk2::K_MOE_Q8_0_RAW_DN_SLOT,
                self.moe_q8raw_dn,
                ncols / 32,
                4,
            ),
            GgmlType::Iq4Xs => (
                &qk2::K_MOE_IQ4_XS_DN_SLOT,
                self.moe_iq4xs_dn,
                ncols / 256,
                16,
            ),
            _ => unreachable!("checked by ExpertVramCache"),
        }
    }
}

pub(crate) struct VramSlab {
    base: u64,
    cur: u64,
    end: u64,
}

impl VramSlab {
    pub(crate) fn from_base(base: u64, size: u64) -> Self {
        Self {
            base,
            cur: base,
            end: base + size,
        }
    }

    pub(crate) fn alloc(&mut self, bytes: u64, align: u64) -> Result<u64, String> {
        match vram_slab_align_alloc(self.base, self.cur, self.end, bytes, align) {
            Ok((p, next)) => {
                self.cur = next;
                Ok(p)
            }
            Err((need, cap)) => {
                let mut err = String::with_capacity(64);
                write_vram_slab_overflow_err_into(&mut err, need, cap);
                Err(err)
            }
        }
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
    stg: &mut UploadStage,
) -> Result<u64, String> {
    if mat.ty == GgmlType::Bf16 {
        return upload_raw(st, slab, mat.data);
    }
    let total = mat.rows * mat.cols;
    let total_bytes = total * 2;
    let va = slab.alloc(total_bytes as u64, 256)?;
    let row_bytes = mat.data.len() / mat.rows.max(1);
    stg.row_f32.resize(mat.cols, 0.0);
    if stg.bf16_buf.len() < total_bytes {
        stg.bf16_buf.resize(total_bytes, 0);
    }
    let caps = stg.caps;
    for r in 0..mat.rows {
        dequantize_row(
            mat.ty,
            &mat.data[r * row_bytes..(r + 1) * row_bytes],
            &mut stg.row_f32,
        );
        let dst = &mut stg.bf16_buf[r * mat.cols * 2..(r + 1) * mat.cols * 2];
        f32_slice_to_bf16_le(&stg.row_f32, dst, caps);
    }
    st.upload_bytes_to_vram(va, &stg.bf16_buf[..total_bytes])?;
    Ok(va)
}

fn upload_f32_as_bf16(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    data: &[f32],
    stg: &mut UploadStage,
) -> Result<u64, String> {
    let total_bytes = data.len() * 2;
    let va = slab.alloc(total_bytes as u64, 256)?;
    if stg.bf16_buf.len() < total_bytes {
        stg.bf16_buf.resize(total_bytes, 0);
    }
    f32_slice_to_bf16_le(data, &mut stg.bf16_buf[..total_bytes], stg.caps);
    st.upload_bytes_to_vram(va, &stg.bf16_buf[..total_bytes])?;
    Ok(va)
}

pub(crate) struct UploadStage {
    raw_va: u64,
    q8_qs_va: u64,
    q8_ds_va: u64,
    chunk_blocks: usize,
    repack_q4_prog: u64,
    arena_pa: u64,
    arena_cap: u64,
    arena_gpu_va: u64,
    caps: SimdCaps,
    row_f32: Vec<f32>,
    bf16_buf: Vec<u8>,
    d_vals: Vec<f32>,
    d_f16: Vec<u16>,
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
    let slice_pa = raw_q8.as_ptr() as u64;
    if stg.arena_gpu_va != 0
        && slice_pa >= stg.arena_pa
        && slice_pa.saturating_add(raw_q8.len() as u64)
            <= stg.arena_pa.saturating_add(stg.arena_cap)
    {
        let src_va = stg.arena_gpu_va + (slice_pa - stg.arena_pa);
        st.dma_copy_sync(stg.raw_va, src_va, raw_q8.len())?;
    } else {
        st.upload_bytes_to_vram(stg.raw_va, raw_q8)?;
    }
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

#[derive(Clone, Copy)]
struct DenseMatDst {
    qs: u64,
    ds: u64,
    base_blk: usize,
}

fn upload_dense_mat_slice(
    st: &mut ComputeState,
    mat: Qwen4Mat<'_>,
    use_q4: bool,
    dst: DenseMatDst,
    row_range: core::ops::Range<usize>,
    stg: &mut UploadStage,
) -> Result<(), String> {
    let DenseMatDst { qs, ds, base_blk } = dst;
    let row_start = row_range.start;
    let row_count = row_range.end.saturating_sub(row_range.start);
    let blks_per_row = mat.cols / 32;
    let row_end = (row_start + row_count).min(mat.rows);
    let r_take = row_end.saturating_sub(row_start);
    if r_take == 0 {
        return Ok(());
    }
    let chunk_cap = if use_q4 {
        stg.chunk_blocks & !3
    } else {
        stg.chunk_blocks
    };
    if mat.ty == GgmlType::Q8_0 {
        let start_blk = row_start * blks_per_row;
        let total = r_take * blks_per_row;
        let mut done = 0usize;
        while done < total {
            let take = (total - done).min(chunk_cap);
            let b0 = start_blk + done;
            repack_raw_q8_chunk(
                st,
                stg,
                &mat.data[b0 * 34..(b0 + take) * 34],
                qs,
                ds,
                base_blk + b0,
                use_q4,
            )?;
            done += take;
        }
        return Ok(());
    }
    let row_bytes = mat.data.len() / mat.rows.max(1);
    stg.row_f32.resize(mat.cols, 0.0);
    let rows_per_chunk = (chunk_cap / blks_per_row).max(1).min(r_take);
    let row_q8_bytes = blks_per_row * 34;
    let need_buf = rows_per_chunk * row_q8_bytes;
    if stg.q8_buf.len() < need_buf {
        stg.q8_buf.resize(need_buf, 0);
    }
    if stg.d_vals.len() < blks_per_row {
        stg.d_vals.resize(blks_per_row, 0.0);
    }
    if stg.d_f16.len() < blks_per_row {
        stg.d_f16.resize(blks_per_row, 0);
    }
    let caps = stg.caps;
    let mut cur = row_start;
    while cur < row_end {
        let take_rows = (row_end - cur).min(rows_per_chunk);
        for ri in 0..take_rows {
            let r = cur + ri;
            dequantize_row(
                mat.ty,
                &mat.data[r * row_bytes..(r + 1) * row_bytes],
                &mut stg.row_f32,
            );
            let dst_off = ri * row_q8_bytes;
            quantize_f32_row_to_raw_q8_0(
                &stg.row_f32,
                &mut stg.q8_buf[dst_off..dst_off + row_q8_bytes],
                &mut stg.d_vals[..blks_per_row],
                &mut stg.d_f16[..blks_per_row],
                caps,
            );
        }
        let chunk_bytes = take_rows * row_q8_bytes;
        repack_raw_q8_chunk(
            st,
            stg,
            &stg.q8_buf[..chunk_bytes],
            qs,
            ds,
            base_blk + cur * blks_per_row,
            use_q4,
        )?;
        cur += take_rows;
    }
    Ok(())
}

fn alloc_dense_mat(
    slab: &mut VramSlab,
    mat: Qwen4Mat<'_>,
    want_q4: bool,
) -> Result<DenseMat, String> {
    if (mat.cols % 32) != 0 {
        let mut err = String::with_capacity(48);
        write_dense_cols_err_into(&mut err, mat.cols);
        return Err(err);
    }
    let use_q4 = want_q4 && (mat.cols % 128) == 0;
    let total = mat.rows * (mat.cols / 32);
    let qs_stride = if use_q4 { 16u64 } else { 32u64 };
    let qs = slab.alloc((total as u64) * qs_stride, 256)?;
    let ds = slab.alloc((total as u64) * 2, 256)?;
    Ok(DenseMat {
        qs,
        ds,
        is_q4: use_q4,
    })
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
    if mat.ty == GgmlType::Q8_0 {
        let total = mat.rows * (mat.cols / 32);
        if mat.data.len() != total * 34 {
            let mut err = String::with_capacity(64);
            write_q8_len_err_into(&mut err, mat.data.len(), mat.rows, mat.cols);
            return Err(err);
        }
    }
    upload_dense_mat_slice(
        st,
        mat,
        use_q4,
        DenseMatDst { qs, ds, base_blk },
        0..mat.rows,
        stg,
    )
}

pub(crate) fn upload_dense_group(
    st: &mut ComputeState,
    slab: &mut VramSlab,
    mats: &[Qwen4Mat<'_>],
    want_q4: bool,
    stg: &mut UploadStage,
) -> Result<DenseMat, String> {
    let cols = mats
        .first()
        .ok_or_else(|| String::from("empty dense group"))?
        .cols;
    if (cols % 32) != 0 {
        let mut err = String::with_capacity(48);
        write_dense_cols_err_into(&mut err, cols);
        return Err(err);
    }
    for m in mats {
        if m.cols != cols {
            let mut err = String::with_capacity(56);
            write_dense_group_cols_err_into(&mut err, cols, m.cols);
            return Err(err);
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

pub(crate) struct ChainBuilder<'a> {
    pub(crate) base_va: u64,
    pub(crate) sys: &'a GpuSysBuf,
    pub(crate) count: usize,
    pub(crate) cap: usize,
    pub(crate) chain_open: bool,
    ts_base_va: u64,
    ts_tag_base: u32,
    names: Vec<&'static str>,
    err: Option<String>,
}

impl<'a> ChainBuilder<'a> {
    pub(crate) fn new(base_va: u64, sys: &'a GpuSysBuf, cap: usize) -> Self {
        Self {
            base_va,
            sys,
            count: 0,
            cap,
            chain_open: false,
            ts_base_va: 0,
            ts_tag_base: 0,
            names: Vec::new(),
            err: None,
        }
    }

    fn with_prof(
        base_va: u64,
        sys: &'a GpuSysBuf,
        cap: usize,
        ts_base_va: u64,
        ts_tag_base: u32,
    ) -> Self {
        Self::with_prof_reusing(base_va, sys, cap, ts_base_va, ts_tag_base, Vec::new())
    }

    fn with_prof_reusing(
        base_va: u64,
        sys: &'a GpuSysBuf,
        cap: usize,
        ts_base_va: u64,
        ts_tag_base: u32,
        mut names: Vec<&'static str>,
    ) -> Self {
        names.clear();
        if ts_base_va != 0 && names.capacity() < cap {
            names.reserve(cap - names.len());
        }
        Self {
            base_va,
            sys,
            count: 0,
            cap,
            chain_open: false,
            ts_base_va,
            ts_tag_base,
            names,
            err: None,
        }
    }

    pub(crate) fn check(&self) -> Result<(), String> {
        if let Some(ref e) = self.err {
            Err(e.clone())
        } else {
            Ok(())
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
        if self.err.is_none()
            && let Err(e) = self
                .sys
                .write_bytes(off, &qmd.bytes)
                .and_then(|()| self.sys.write_bytes(off + 256, &cbuf))
        {
            self.err = Some(e);
        }
        if self.chain_open && idx > 0 && self.err.is_none() {
            let prev_off = (idx - 1) * SLOT_STRIDE;
            if let Err(e) = self.sys.patch_qmd(prev_off, |q| q.set_dependent(qmd_va)) {
                self.err = Some(e);
            }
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
fn set_slot_grid_x(buf: &GpuSysBuf, off: usize, gx: u32) -> Result<(), String> {
    // `CTA_RASTER_WIDTH` occupies exact 32-bit aligned word MW(415:384) at `QMD_GRID_X_OFF` (48).
    // Callers flush the patched words via `record_patch` or a single segment `flush`.
    buf.write_u32(off + QMD_GRID_X_OFF, gx)?;
    buf.write_u32(off + CBUF_GRID_X_OFF, gx)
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
        cursor: (&mut usize, &mut bool, &mut [f32]),
        tok: u32,
        h: &[f32],
        runner: &dyn ParallelRunner,
    ) -> Result<(), String> {
        let (pos, has_prev, h_prev) = cursor;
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
                (&mut self.pos, &mut self.has_prev, &mut self.h_prev),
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
                (&mut self.pos, &mut self.has_prev, &mut self.h_prev),
                tok,
                &self.pending_h[off..off + hc_dim],
                runner,
            )?;
        }
        self.observe_ns += cpu::now_nanos().saturating_sub(t0);
        Ok(())
    }
}

struct Qwen4BatchJob {
    tokens: [u32; MAX_BATCH],
    b_tok: usize,
    pos0: usize,
    mode: BatchLogitsMode,
    commit: bool,
    inject_skip: usize,
    head: HeadMode,
    has_ple: bool,
    hpos_start: usize,
    any_sparse: bool,
    n_pool_max: usize,
    spec_budget: usize,
    work_ns: u64,
    progress: ResumableBatchState,
    g_slot: usize,
    qmd_prof: bool,
    gv: u64,
    gsys: Option<GpuSysBuf>,
    msys: Option<GpuSysBuf>,
    tail_first_add: usize,
    tail_first_skip: usize,
    tail_last_slot: usize,
    n_handoffs: usize,
    prev_had_cpu_miss: bool,
    layer_added: [bool; 48],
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
    base_vram_mib: u64,
    last_venus_clients: usize,
    vram_used_mib: u64,
    q4k: Q4Kernels,
    sem_va: u64,
    lgpus: Vec<LayerGpu>,
    a: ActAddrs,
    cache: Box<ExpertVramCache>,
    dflash: Option<Box<NvGpuDFlash2>>,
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
    ts_sys: GpuSysBuf,
    ts_cap: usize,
    qmd_prof_batches: u64,
    qmd_prof_tokens: u64,
    qmd_prof_stats: QmdProfTable,
    // Small 72-QMD selective state commit pipeline (`commit_batch(k_acc)`), cached after first build.
    commit_sys: GpuSysBuf,
    commit_vram_va: u64,
    commit_cap: usize,
    commit_built: bool,
    commit_last_slot: usize,
    commit_ple_hpos_off: Option<usize>,
    commit_ku_offs: Vec<usize>,
    commit_qsa_offs: Vec<usize>,
    // Coherent sysmem handoff buffers.
    emb_sys: GpuSysBuf,
    ple_sys: GpuSysBuf,
    cur_sys: GpuSysBuf,
    moe_out_sys: GpuSysBuf,
    top_idx_sys: GpuSysBuf,
    top_w_sys: GpuSysBuf,
    argmax_sys: GpuSysBuf,
    exp_desc_sys: GpuSysBuf,
    // Reusable CPU scratch (zero per-token alloc!).
    patch_copies: Vec<(u64, u64, usize)>,
    moe_dispatch: Box<MoeDispatchScratch>,
    moe_scratch: Qwen4MoeScratch,
    grouped_scratch: Qwen4GroupedMoeScratch,
    cur_host: Vec<f32>,
    moe_host: Vec<f32>,
    // In-flight resumable forward batch yielding Core 0 between layer windows.
    active_batch: Option<Qwen4BatchJob>,
    // In-flight chunked GPU state reset yielding Core 0 between 4 MiB VRAM zeroing slices.
    pending_reset: Option<GpuStateResetState>,
    // One-shot diagnostic flag recording requested vs actual SMP worker count on first CPU miss.
    logged_cpu_workers: bool,
}

static ACTIVE_FLAG: AtomicBool = AtomicBool::new(false);
static LAST_RECONCILED_VENUS_CLIENTS: AtomicUsize = AtomicUsize::new(usize::MAX);
static mut ACTIVE_Q4: Option<Box<NvGpuQwen4>> = None;

fn apply_shared_vram_budget(g: &mut NvGpuQwen4, st: &mut ComputeState, vc: usize) {
    let manual_mib = CFG_CACHE_MIB.load(Ordering::Relaxed) as u64;
    let cap = shared_cache_limit_mib(
        st.vram_total_mib(),
        vc,
        g.base_vram_mib,
        SHARED_CACHE_HEADROOM_MIB,
        (manual_mib > 0).then_some(manual_mib),
    );
    g.cache.set_limit_reclaim(st, CacheLimit::MaxMib(cap));
    g.last_venus_clients = vc;
    g.vram_used_mib = st.vram_used_mib();
    LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
    kprintln!(
        "[nvgpu-qwen4] dynamic shared VRAM budget: venus_clients={} budget={}MiB cache={} slots ({}MiB) used={}MiB free={}MiB",
        vc,
        st.vram_budget_mib(),
        g.cache.stats.total_slots,
        g.cache.stats.total_mib,
        g.vram_used_mib,
        st.vram_free_mib()
    );
}

/// Adjusts shared-card expert cache slabs whenever the number of open Venus clients changes,
/// freeing 256 MiB slabs via `CardGive` when apps open and reclaiming solo VRAM when apps close.
pub fn reconcile_shared_vram_budget() {
    if !ACTIVE_FLAG.load(Ordering::Acquire) {
        return;
    }
    let vc = crate::gpu_bridge::active_venus_client_count();
    if vc == LAST_RECONCILED_VENUS_CLIENTS.load(Ordering::Relaxed) {
        return;
    }
    if !nvgpu_exec::is_shared_compute_ready() {
        return;
    }
    let Some(g) = (unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }) else {
        return;
    };
    if g.active_batch
        .as_ref()
        .is_some_and(|job| !job.progress.can_reconcile_vram())
        || g.pending_reset.is_some()
    {
        return;
    }
    if vc == g.last_venus_clients {
        LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
        return;
    }
    let _ = nvgpu_exec::with_compute(|st| {
        if st.is_shared_card() {
            apply_shared_vram_budget(g, st, vc);
        }
        Ok(())
    });
}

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
        let mut out = String::with_capacity(96);
        write_qmd_prof_json_into(&mut out, enabled, false, 0, 0, &[]);
        return out;
    };
    let n = g.qmd_prof_stats.len();
    let mut out = String::with_capacity(128 + n * 96);
    g.qmd_prof_stats.write_json_into(
        &mut out,
        enabled,
        true,
        g.qmd_prof_batches,
        g.qmd_prof_tokens,
    );
    out
}

pub fn prof_line() -> Option<String> {
    let g = unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() }?;
    let t = g.prof.tokens.max(1);
    let hit_x10 = (g.cache.stats.hit_rate_pct() * 10.0) as u32;
    let all_gpu_pct = (g.prof.gpu_only_layers * 100)
        .checked_div(g.prof.total_layers)
        .unwrap_or(0);
    let drafter = if let Some(df) = g.dflash.as_ref() {
        let dc = df.draft_calls.max(1);
        Qwen4DrafterProf::DFlash2 {
            is_q4: df.is_q4,
            inj_us: df.inject_ns / (t * 1000),
            dft_us: df.draft_ns / (dc * 1000),
            calls: df.draft_calls,
        }
    } else if let Some(mtp) = g.mtp.as_ref()
        && (mtp.draft_calls > 0 || mtp.observe_ns > 0)
    {
        let dc = mtp.draft_calls.max(1);
        Qwen4DrafterProf::Mtp {
            k: CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed),
            obs_us: mtp.observe_ns / (t * 1000),
            dft_us: mtp.draft_ns / (dc * 1000),
            calls: mtp.draft_calls,
        }
    } else {
        Qwen4DrafterProf::None
    };
    let snap = Qwen4ProfSnapshot {
        dense_q4: g.dense_q4,
        hits: g.cache.stats.hits,
        misses: g.cache.stats.misses,
        hit_x10,
        promotions: g.cache.stats.promotions,
        inflight_misses: g.cache.stats.inflight_misses,
        all_gpu_pct,
        total_slots: g.cache.stats.total_slots,
        total_mib: g.cache.stats.total_mib,
        emb_us: g.prof.emb_ns / (t * 1000),
        dma_us: g.prof.patch_dma_ns / (t * 1000),
        pre_us: g.prof.gpu_pre_ns / (t * 1000),
        cpu_us: g.prof.overlap_cpu_ns / (t * 1000),
        wait_us: g.prof.overlap_wait_ns / (t * 1000),
        tail_us: g.prof.tail_ns / (t * 1000),
        commit_us: g.prof.commit_ns / (t * 1000),
        batches: g.prof.batches,
        rebuilds: g.prof.rebuilds,
        sparse_tokens: g.prof.sparse_tokens,
        drafter,
    };
    let mut out = String::with_capacity(280);
    write_qwen4_prof_line_into(&mut out, &snap);
    Some(out)
}

pub fn status_line() -> String {
    if let Some(m) = unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() } {
        let hit_x10 = (m.cache.stats.hit_rate_pct() * 10.0) as u32;
        let snap = Qwen4StatusSnapshot {
            n_layers: m.n_layers,
            dense_q4: m.dense_q4,
            total_slots: m.cache.stats.total_slots,
            total_mib: m.cache.stats.total_mib,
            hit_x10,
            dflash2: m.dflash.as_ref().map(|df| (df.is_q4, df.vram_mib)),
            max_seq_len: m.max_seq_len,
            vram_used_mib: m.vram_used_mib,
            upload_ms: m.upload_ms,
        };
        let mut out = String::with_capacity(144);
        write_qwen4_status_line_into(&mut out, &snap);
        out
    } else {
        String::from("inactive")
    }
}

pub fn unload_active() {
    ACTIVE_FLAG.store(false, Ordering::Release);
    LAST_RECONCILED_VENUS_CLIENTS.store(usize::MAX, Ordering::Release);
    crate::vram_arbiter::set_active_kv_plan(None);
    let mut old = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).take() };
    if let Some(mut g) = old.take() {
        let _ = nvgpu_exec::with_compute(|st| {
            g.cache.flush_pending(st);
            Ok(())
        });
        // Drop every `GpuSysBuf` (`Arc<SharedMemory>`) BEFORE resetting/returning the shared arena.
        drop(g);
        let _ = nvgpu_exec::with_compute(|st| {
            st.reset_model_arena();
            Ok(())
        });
        kprintln!("[nvgpu-qwen4] unloaded hybrid GPU weights and reclaimed VRAM");
    }
}

/// Detaches any active hybrid Qwen4 handle without issuing blocking shared-card `CardGive` RPCs.
/// Native GSP rewinds its VRAM watermark immediately; shared-card teardown is performed
/// asynchronously by `mem::begin_release_model_arena` (`CardClose`).
pub fn detach_active_for_async_unload() {
    ACTIVE_FLAG.store(false, Ordering::Release);
    LAST_RECONCILED_VENUS_CLIENTS.store(usize::MAX, Ordering::Release);
    crate::vram_arbiter::set_active_kv_plan(None);
    let old = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).take() };
    if let Some(mut g) = old {
        if nvgpu_exec::is_compute_ready() {
            let _ = nvgpu_exec::with_compute(|st| {
                if st.is_native() {
                    g.cache.flush_pending(st);
                }
                Ok(())
            });
            drop(g);
            let _ = nvgpu_exec::with_compute(|st| {
                if st.is_native() {
                    st.reset_model_arena();
                }
                Ok(())
            });
            kprintln!("[nvgpu-qwen4] unloaded native hybrid GPU weights and reclaimed VRAM");
        } else {
            drop(g);
            kprintln!("[nvgpu-qwen4] detached shared hybrid GPU weights for async teardown");
        }
    }
}

pub(crate) fn clear_active_for_reupload() {
    ACTIVE_FLAG.store(false, Ordering::Release);
    LAST_RECONCILED_VENUS_CLIENTS.store(usize::MAX, Ordering::Release);
    unsafe {
        let _ = (*core::ptr::addr_of_mut!(ACTIVE_Q4)).take();
    }
}

fn step_reset_state_inner(
    m: &mut NvGpuQwen4,
    st: &mut ComputeState,
    reset: &mut GpuStateResetState,
    tick_t0: u64,
    budget_ns: u64,
) -> Result<bool, String> {
    if matches!(reset.phase(), GpuStateResetPhase::FlushPending) {
        m.cache.flush_pending(st);
        reset.finish_flush();
        if reset.should_yield_after_chunk(cpu::now_nanos().saturating_sub(tick_t0), budget_ns) {
            return Ok(false);
        }
    }
    let primary_va = m.state_slab_va;
    let drafter_va = m.dflash.as_ref().map_or(0, |df| df.kv_slab_range().0);
    while let Some(slice) = reset.next_zero_slice() {
        let base_va = if slice.is_drafter {
            drafter_va
        } else {
            primary_va
        };
        if base_va != 0 {
            st.zero_vram_range(base_va + slice.offset as u64, slice.len)?;
        }
        reset.advance_zero(slice.len);
        if reset.should_yield_after_chunk(cpu::now_nanos().saturating_sub(tick_t0), budget_ns) {
            return Ok(false);
        }
    }
    Ok(reset.is_done())
}

/// Arms an asynchronous, frame-budgeted GPU state reset in O(1) without stalling Core 0.
/// Repeated calls coalesce into a single reset; the VRAM zeroing drains incrementally via
/// [`step_reset_state`] (and is enforced before any [`step_forward_batch`] executes).
pub fn request_reset_state() {
    if let Some(m) = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() } {
        m.active_batch = None;
        m.token_history.clear();
        m.ple_hist_pos = 0;
        m.pending_btok = 0;
        if let Some(mtp) = m.mtp.as_mut() {
            mtp.reset();
        }
        let drafter_bytes = if let Some(df) = m.dflash.as_mut() {
            df.reset_host_cursors();
            df.kv_slab_range().1
        } else {
            0
        };
        m.pending_reset = Some(GpuStateResetState::new(
            m.state_slab_bytes,
            drafter_bytes,
            GPU_STATE_RESET_CHUNK_BYTES,
        ));
    }
}

/// Returns `true` while a chunked GPU state reset is waiting to finish zeroing VRAM slabs.
pub fn has_pending_reset() -> bool {
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4))
            .as_ref()
            .is_some_and(|m| m.pending_reset.is_some())
    }
}

/// Advances any pending GPU state reset for up to `budget_ns` nanoseconds, releasing
/// `nvgpu_exec::with_compute` cleanly on yield. Returns `Ok(true)` once reset is complete.
pub fn step_reset_state(budget_ns: u64) -> Result<bool, String> {
    let Some(m) = (unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }) else {
        return Ok(true);
    };
    let Some(mut reset) = m.pending_reset.take() else {
        return Ok(true);
    };
    let tick_t0 = cpu::now_nanos();
    let res = nvgpu_exec::with_compute(|st| {
        step_reset_state_inner(m, st, &mut reset, tick_t0, budget_ns)
    });
    match res {
        Ok(true) => Ok(true),
        Ok(false) => {
            m.pending_reset = Some(reset);
            Ok(false)
        }
        Err(e) => {
            if !nvgpu_exec::is_shared_compute_lost() {
                m.pending_reset = Some(reset);
            }
            Err(e)
        }
    }
}

/// Aborts any in-flight resumable GPU forward batch without blocking Core 0. Returns `true` if a
/// committing batch had already mutated GPU recurrent/KV state and a chunked state reset was armed.
pub fn abort_active_batch() -> bool {
    let Some(g) = (unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }) else {
        return false;
    };
    let Some(mut job) = g.active_batch.take() else {
        return false;
    };
    let outcome = job.progress.abort();
    if outcome.requires_gpu_state_reset {
        request_reset_state();
        true
    } else {
        g.token_history.truncate(job.pos0);
        if !job.commit {
            g.pending_btok = 0;
        }
        false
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
    sys: GpuSysBuf,
    moe_sys: GpuSysBuf,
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

#[inline]
fn read_ts_ns(ts_sys: &GpuSysBuf, idx: usize) -> u64 {
    ts_sys.read_u64(idx * 16 + 8).unwrap_or(0)
}

impl NvGpuQwen4 {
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
        let mut keys = [Qwen4GraphSlotKey {
            btok: 0,
            commit: false,
            head_tag: 0,
            qmd_prof: false,
            last_use: 0,
        }; GRAPH_CACHE_SLOTS];
        let count = self.graphs.len().min(GRAPH_CACHE_SLOTS);
        for (dst, cg) in keys.iter_mut().zip(self.graphs.iter()).take(count) {
            *dst = Qwen4GraphSlotKey {
                btok: cg.btok,
                commit: cg.commit,
                head_tag: cg.head as u8,
                qmd_prof: cg.qmd_prof,
                last_use: cg.last_use,
            };
        }
        match select_qwen4_graph_slot(&keys[..count], b_tok, commit, head as u8, qmd_prof) {
            Ok(idx) => {
                self.graphs[idx].last_use = tick;
                Ok(idx)
            }
            Err(victim) => {
                self.rebuild_graph_slot(st, victim, b_tok, commit, head, qmd_prof)?;
                self.graphs[victim].last_use = tick;
                Ok(victim)
            }
        }
    }

    fn record_qmd_prof(
        &mut self,
        slot: usize,
        layer_added: &[bool],
        tail_added: bool,
        b_tok: usize,
    ) {
        let ts_sys = &self.ts_sys;
        let gcap = self.graph_cap;
        let cg = &self.graphs[slot];
        let stats = &mut self.qmd_prof_stats;
        let mut accum_range = |prev: &mut u64,
                               start: usize,
                               end_incl: usize,
                               names: &[&'static str],
                               ts_off: usize| {
            for s in start..=end_incl {
                let ts = read_ts_ns(ts_sys, ts_off + s);
                if ts == 0 {
                    continue;
                }
                if *prev != 0
                    && ts >= *prev
                    && let Some(&name) = names.get(s)
                {
                    stats.record(name, ts - *prev);
                }
                *prev = ts;
            }
        };
        for (i, h) in cg.handoffs.iter().enumerate() {
            let entry = if layer_added[i] {
                h.pre_first_add
            } else {
                h.pre_first_skip
            };
            let mut prev = 0u64;
            accum_range(&mut prev, entry, h.pre_last, &cg.prof_names, 0);
            prev = 0;
            accum_range(
                &mut prev,
                h.shexp_first,
                h.shexp_last_nocache,
                &cg.prof_names,
                0,
            );
            if h.has_gpu_cache {
                let mb = h.layer_idx * 4;
                let end = if h.merged_gu { 2 } else { 3 };
                accum_range(&mut prev, 0, end, &cg.moe_names[mb..mb + 4], gcap + mb);
            }
        }
        let tail_entry = if tail_added {
            cg.tail_first_add
        } else {
            cg.tail_first_skip
        };
        let mut prev = 0u64;
        accum_range(&mut prev, tail_entry, cg.tail_last_slot, &cg.prof_names, 0);
        self.qmd_prof_batches += 1;
        self.qmd_prof_tokens += b_tok as u64;
    }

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
        let gsys = self.graphs[slot].sys.clone();
        let msys = self.graphs[slot].moe_sys.clone();
        let ts_va = if qmd_prof { self.ts_sys.gpu_va() } else { 0 };

        let prof_names_buf = core::mem::take(&mut self.graphs[slot].prof_names);
        let mut cb =
            ChainBuilder::with_prof_reusing(gv, &gsys, self.graph_cap, ts_va, 0, prof_names_buf);

        let push_quant = |cb: &mut ChainBuilder<'_>, src: u64, dsum: u64, nblk: u32| -> usize {
            let mut p = [0u8; 36];
            wr64(&mut p, 0, src);
            wr64(&mut p, 8, a.act_qs);
            wr64(&mut p, 16, a.act_ds);
            wr64(&mut p, 24, dsum);
            wr32(&mut p, 32, nblk);
            cb.push(
                &qk2::K_Q4_QUANT_Q8_0_ROWS,
                q4k.quant_q8_rows,
                nblk.div_ceil(4),
                128,
                &p,
            )
        };
        let push_mm_dense = |cb: &mut ChainBuilder<'_>,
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
        let push_mm_bf16_ex = |cb: &mut ChainBuilder<'_>,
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
                cb.push(
                    &qk2::K_MATMUL_BF16_B,
                    q4k.mm_bf16_b,
                    rows.div_ceil(8),
                    128,
                    &p,
                )
            }
        };
        let push_mm_bf16 =
            |cb: &mut ChainBuilder<'_>,
             w: u64,
             x: u64,
             out: u64,
             rows: u32,
             cols: u32,
             b: u32|
             -> usize { push_mm_bf16_ex(cb, w, x, out, 0, 0, rows, cols, b) };
        // Fused dsum inside norm/silu/pre_mix eliminates 240 extra quantize QMDs in Q4_0 mode!
        let push_hc_mix_tail =
            |cb: &mut ChainBuilder<'_>, hc: &HcGpu, out_tap: u64, tap_stride: u32| -> usize {
                let di_slot = push_mm_dense(
                    cb, hc.di, a.act_qs, a.act_ds, a.act_dsum, a.hc_lo, lo_stride, hc_dim, bt,
                );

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
                cb.push(
                    &qkb::K_Q4_HC_LO_SILU_QUANT_B,
                    q4k.hc_lo_silu_q_b,
                    nb_lo.div_ceil(4),
                    128,
                    &sp,
                );

                push_mm_dense(
                    cb, hc.up, a.act_qs, a.act_ds, a.act_dsum, a.hc_gate, hc_dim, lr, bt,
                );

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
                cb.push(
                    &qkb::K_Q4_HC_PRE_MIX_QUANT_B,
                    q4k.hc_pre_mix_q_b,
                    nb_dim.div_ceil(4),
                    128,
                    &mp,
                );
                di_slot
            };
        let push_hc_mix = |cb: &mut ChainBuilder<'_>, hc: &HcGpu, out_tap: u64, tap_stride: u32| {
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
        let push_combine_nq = |cb: &mut ChainBuilder<'_>,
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
            cb.push(
                &qkb::K_Q4_HC_COMBINE_NORM_QUANT_B,
                q4k.hc_combine_nq_b,
                bt * 4,
                256,
                &pa,
            )
        };
        let push_combine =
            |cb: &mut ChainBuilder<'_>, bout: u64, extra: u64, egate: u64| -> usize {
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
                cb.push(
                    &qkb::K_Q4_HC_COMBINE_B,
                    q4k.hc_combine_b,
                    (bt * dim).div_ceil(128),
                    128,
                    &pa,
                )
            };

        let init_slot = {
            let mut p = [0u8; 24];
            wr64(&mut p, 0, a.emb_sys_va);
            wr64(&mut p, 8, a.res_hc);
            wr32(&mut p, 16, dim);
            wr32(&mut p, 20, bt);
            cb.push(
                &qkb::K_Q4_INIT_HC_B,
                q4k.init_hc_b,
                (bt * dim).div_ceil(128),
                128,
                &p,
            )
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
                push_quant(
                    &mut cb,
                    a.ple_sys_va,
                    if dense_q4 { a.act_dsum } else { 0 },
                    bt * (dim / 32),
                );
                push_mm_dense(
                    &mut cb, ple.key, a.act_qs, a.act_ds, a.act_dsum, a.ple_key, hc_dim, dim, bt,
                );
                push_mm_dense(
                    &mut cb, ple.val, a.act_qs, a.act_ds, a.act_dsum, a.ple_val, dim, dim, bt,
                );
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
                gsys.patch_qmd(add_slot * SLOT_STRIDE, |q| {
                    q.set_dependent(di_va);
                })?;
            } else {
                push_hc_mix(&mut cb, &lg.hc_attn, tap_va, tap_stride);
            }

            match &lg.mixer {
                MixerGpu::DeltaNet {
                    qkvz,
                    ba,
                    conv,
                    dt,
                    a: sa,
                    norm,
                    out,
                    cstate,
                    sstate,
                    save_qkvz,
                    save_conv,
                    save_ba,
                } => {
                    push_mm_dense(
                        &mut cb,
                        *qkvz,
                        a.act_qs,
                        a.act_ds,
                        a.act_dsum,
                        *save_qkvz,
                        cdim + zdim,
                        dim,
                        bt,
                    );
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
                    cb.push(
                        &qkb::K_Q4_GDN_CONV_SILU_B,
                        q4k.gdn_conv_b,
                        cdim.div_ceil(128),
                        128,
                        &cp,
                    );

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
                    wr64(
                        &mut gp,
                        72,
                        if out.is_q4 && bt == 1 { a.act_dsum } else { 0 },
                    );
                    wr32(&mut gp, 80, bt);
                    wr32(&mut gp, 84, cm_u);
                    wrf32(&mut gp, 88, eps);
                    cb.push(&qk2::K_Q4_GDN_STEP_B, q4k.gdn_step_b, 32, 512, &gp);

                    push_mm_dense(
                        &mut cb,
                        *out,
                        a.act_qs,
                        a.act_ds,
                        a.act_dsum,
                        a.block_out,
                        dim,
                        zdim,
                        bt,
                    );
                }
                MixerGpu::Qsa {
                    wqkv,
                    wo,
                    qn,
                    kn,
                    ik_proj,
                    iq_proj,
                    iq_norm,
                    ik_norm,
                    kc,
                    vc,
                    idx_acc,
                    idx_pool,
                    save_k,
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
                    let idx_slot = cb.push(
                        &qkb::K_Q4_IDX_POOL_UPDATE_B,
                        q4k.idx_pool_upd_b,
                        1,
                        128,
                        &ip,
                    );

                    push_mm_dense(
                        &mut cb, *wqkv, a.act_qs, a.act_ds, a.act_dsum, a.q_full, 9216, dim, bt,
                    );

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
                    let nr_slot = cb.push(
                        &qkb::K_Q4_QSA_NORM_ROPE_KV_B,
                        q4k.qsa_norm_rope_b,
                        bt * 18,
                        256,
                        &np,
                    );

                    // Parallel in-chain GPU sparse indexer (bypassed when pos0 + bt <= 2048).
                    let idx_q_slot =
                        push_mm_bf16(&mut cb, *iq_proj, a.cur, a.idx_q_raw, 512, dim, bt);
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
                    let idx_sc_slot =
                        cb.push(&qkb::K_Q4_IDX_SCORE_POOLS_B, q4k.idx_score_b, bt, 128, &sp);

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
                    let idx_top_slot =
                        cb.push(&qkb::K_Q4_IDX_TOP_POOLS_B, q4k.idx_top_b, bt, 256, &tp);

                    let mut ap = [0u8; 84];
                    wr64(&mut ap, 0, a.q_out);
                    wr64(&mut ap, 8, a.q_full);
                    wr64(&mut ap, 16, *kc);
                    wr64(&mut ap, 24, *vc);
                    wr64(&mut ap, 32, a.act_qs);
                    wr64(&mut ap, 40, a.act_ds);
                    wr64(
                        &mut ap,
                        48,
                        if wo.is_q4 && bt == 1 { a.act_dsum } else { 0 },
                    );
                    wr64(&mut ap, 56, 0); // patched: sel_idx (0 dense / idx_sel sparse)
                    wr32(&mut ap, 64, self.sel_stride as u32);
                    wr32(&mut ap, 68, 0); // patched: pos0
                    wr32(&mut ap, 72, top_pools_u);
                    wr32(&mut ap, 76, kpool_u);
                    wr32(&mut ap, 80, bt);
                    let att_slot = cb.push(
                        &qkb::K_Q4_QSA_ATTN_F16_HD256_B,
                        q4k.qsa_attn_b,
                        bt * 16,
                        256,
                        &ap,
                    );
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
                        let sp_slot = cb.push(
                            &qkb::K_Q4_QSA_ATTN_F16_HD256_SK_PART,
                            q4k.qsa_attn_sk_part,
                            16 * 8,
                            256,
                            &skp,
                        );
                        let mut skr = [0u8; 44];
                        wr64(&mut skr, 0, a.hc_xn);
                        wr64(&mut skr, 8, a.q_full);
                        wr64(&mut skr, 16, a.act_qs);
                        wr64(&mut skr, 24, a.act_ds);
                        wr64(&mut skr, 32, if wo.is_q4 { a.act_dsum } else { 0 });
                        wr32(&mut skr, 40, 3); // sk = 8
                        cb.push(
                            &qkb::K_Q4_QSA_ATTN_F16_HD256_SK_REDUCE,
                            q4k.qsa_attn_sk_reduce,
                            16,
                            32,
                            &skr,
                        );
                        (
                            Some(sp_slot),
                            cb.param_off(sp_slot, 32),
                            cb.param_off(sp_slot, 40),
                        )
                    } else {
                        (None, 0, 0)
                    };
                    let wo_slot = push_mm_dense(
                        &mut cb,
                        *wo,
                        a.act_qs,
                        a.act_ds,
                        a.act_dsum,
                        a.block_out,
                        dim,
                        4096,
                        bt,
                    );

                    // Wire initially dense + single-CTA (nr_slot -> att_slot -> wo_slot).
                    let att_va = gv + (att_slot * SLOT_STRIDE) as u64;
                    let wo_va = gv + (wo_slot * SLOT_STRIDE) as u64;
                    gsys.patch_qmd(nr_slot * SLOT_STRIDE, |q| {
                        q.set_dependent(att_va);
                    })?;
                    if sk_part_slot.is_some() {
                        gsys.patch_qmd(att_slot * SLOT_STRIDE, |q| {
                            q.set_dependent(wo_va);
                        })?;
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
            push_combine_nq(
                &mut cb,
                a.block_out,
                0,
                0,
                0,
                lg.hc_ffn.norm,
                lg.hc_ffn.di.is_q4,
                0,
            );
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
            cb.push(
                &qkb::K_Q4_ROUTER_TOP8_SOFTMAX_B,
                q4k.router_top8_b,
                bt,
                256,
                &rp,
            );
            let pre_last = cb.end_segment();
            gsys.patch_qmd(pre_last * SLOT_STRIDE, |q| {
                q.set_release0(sem_va, 0);
            })?;

            // ASYNC shared-expert segment (chains directly into 4 dynamic sysmem MoE QMDs if cached!).
            let shexp_first = push_mm_dense(
                &mut cb,
                lg.shexp_gu,
                a.act_qs,
                a.act_ds,
                a.act_dsum,
                a.shexp_gu,
                1024,
                dim,
                bt,
            );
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
            cb.push(
                &qk2::K_Q4_SWIGLU_INTERLEAVED_QUANT,
                q4k.swiglu_ilv_q,
                nb_sh.div_ceil(4),
                128,
                &swp,
            );
            push_mm_dense(
                &mut cb,
                lg.shexp_d,
                a.shexp_qs,
                a.shexp_ds,
                0,
                a.shexp_out,
                dim,
                512,
                bt,
            );
            let shexp_last = cb.end_segment();

            let (mut g_cta, mut u_cta, mut d_cta) = (0u32, 0u32, 0u32);
            if lg.has_gpu_cache {
                let moff = il * 4 * SLOT_STRIDE;
                let mslice = msys.slice(moff, 4 * SLOT_STRIDE);
                let mts_va = if qmd_prof {
                    ts_va + ((self.graph_cap + il * 4) * 16) as u64
                } else {
                    0
                };
                let mut mcb = ChainBuilder::with_prof(
                    mslice.gpu_va(),
                    &mslice,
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
                mcb.push(
                    &qk2::K_Q4_SILU_MUL_QUANT_SLOT,
                    q4k.silu_mul_q_slot,
                    (bt * 16).div_ceil(4),
                    128,
                    &sqp,
                );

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
                mcb.check()?;
                let last_idx = if merged_gu { 2 } else { 3 };
                if qmd_prof {
                    moe_names[il * 4..il * 4 + last_idx + 1]
                        .copy_from_slice(&mcb.names[..=last_idx]);
                }
                mslice.patch_qmd(last_idx * SLOT_STRIDE, |q| {
                    q.set_release0(sem_va, 0);
                })?;
                gsys.patch_qmd(shexp_last * SLOT_STRIDE, |q| {
                    q.set_dependent(mslice.gpu_va());
                })?;
            } else {
                gsys.patch_qmd(shexp_last * SLOT_STRIDE, |q| {
                    q.set_release0(sem_va, 0);
                })?;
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
                Some(next) if next.ple.is_none() => {
                    Some((next.hc_attn.norm, next.hc_attn.di.is_q4, 0u32))
                }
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
                seg_first_add = cb.push(
                    &qk2::K_Q4_F32_ADD_B,
                    q4k.f32_add_b,
                    (bt * dim).div_ceil(128),
                    128,
                    &ad,
                );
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
                    let down_slot =
                        push_mm_bf16(&mut cb, a.out_hc_down, a.hc_xn, a.hc_lo, lr, hc_dim, b_head);
                    let down_va = gv + (down_slot * SLOT_STRIDE) as u64;
                    gsys.patch_qmd(add_slot * SLOT_STRIDE, |q| {
                        q.set_dependent(down_va);
                    })?;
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
                    cb.push(
                        &qkb::K_Q4_HC_NORM_QUANT_B,
                        q4k.hc_norm_q_b,
                        b_head * 4,
                        256,
                        &onp,
                    );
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
                cb.push(
                    &qkb::K_Q4_HC_LO_SILU_QUANT_B,
                    q4k.hc_lo_silu_q_b,
                    nb_lo.div_ceil(4),
                    128,
                    &osp,
                );
                push_mm_bf16(
                    &mut cb,
                    a.out_hc_up,
                    a.hc_lo_silu,
                    a.hc_gate,
                    hc_dim,
                    lr,
                    b_head,
                );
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
                cb.push(
                    &qkb::K_Q4_HC_PRE_MIX_QUANT_B,
                    q4k.hc_pre_mix_q_b,
                    nb_dim.div_ceil(4),
                    128,
                    &omp,
                );
                push_mm_dense(
                    &mut cb, a.lm_head, a.act_qs, a.act_ds, a.act_dsum, a.logits, vocab, dim,
                    b_head,
                );
                let mut amp = [0u8; 24];
                wr64(&mut amp, 0, a.logits);
                wr64(&mut amp, 8, a.argmax_sys_va);
                wr32(&mut amp, 16, vocab);
                wr32(&mut amp, 20, b_head);
                cb.push(&qkb::K_Q4_ARGMAX_F32_B, q4k.argmax_b, b_head, 256, &amp)
            }
        };
        cb.check()?;
        gsys.patch_qmd(tail_last_slot * SLOT_STRIDE, |q| {
            q.set_release0(sem_va, 0);
        })?;

        let gbytes = cb.count * SLOT_STRIDE;
        gsys.flush(0, gbytes);
        msys.flush(0, self.n_layers * 4 * SLOT_STRIDE);
        st.dma_copy_sync(gv, gsys.gpu_va(), gbytes)?;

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

const Q4_ZERO_STEP_BYTES: usize = 8 << 20;
const Q4_LM_HEAD_ROW_STEP: usize = 512;

struct Q4LayerPartial {
    hc_attn: Option<HcGpu>,
    hc_ffn: Option<HcGpu>,
    ple: Option<Option<PleGpu>>,
    mixer: Option<MixerGpu>,
}

struct Q4SlabAlloc {
    step: u8,
    waiting: bool,
    w_bytes: u64,
    state_ssm_bytes: u64,
    state_conv_bytes: u64,
    state_ple_bytes: u64,
    state_total: usize,
    kv_layer_bytes: u64,
    kv_total: u64,
    act_cap: u64,
    graph_cap: usize,
    graph_bytes_cap: u64,
    moe_qmd_bytes: u64,
    ts_cap: usize,
    commit_cap: usize,
    commit_bytes_cap: u64,
    need_q4_stage: bool,
    chunk_blocks: usize,
    arena_gpu_va: u64,
    w_slab: Option<VramSlab>,
    state_slab_va: u64,
    kv_slab_va: u64,
    act_slab: Option<VramSlab>,
    all_g_sys: Option<GpuSysBuf>,
    all_m_sys: Option<GpuSysBuf>,
    ts_sys: Option<GpuSysBuf>,
    commit_sys: Option<GpuSysBuf>,
    sys: Option<GpuSysBuf>,
    stage_vram_mark: u64,
    raw_va: u64,
    q8_qs_va: u64,
    q8_ds_va: u64,
}

enum Q4UploadStage {
    ResetArena,
    UploadKernels {
        addrs: Vec<u64>,
    },
    AllocSlabs(Box<Q4SlabAlloc>),
    ZeroState {
        off: usize,
    },
    ZeroKv {
        off: usize,
    },
    UploadBase,
    UploadLmHead {
        r_done: usize,
    },
    UploadLayer {
        li: usize,
        sub: u8,
        partial: Q4LayerPartial,
    },
    DFlash2Disk(DFlash2DiskLoader),
    DFlash2Start,
    DFlash2Upload(Box<DFlash2UploadJob>),
    CacheStart,
    CacheBuild(Box<ExpertCacheBuildJob>),
    Finish,
    Done,
}

struct Q4Slabs {
    w_slab: VramSlab,
    state_slab_va: u64,
    state_total: usize,
    kv_slab_va: u64,
    kv_total: u64,
    kv_layer_bytes: u64,
    conv_base: u64,
    idx_acc_base: u64,
    gdn_save_qkvz_base: u64,
    gdn_save_conv_base: u64,
    gdn_save_ba_base: u64,
    gdn_qkvz_stride: u64,
    gdn_conv_stride: u64,
    gdn_ba_stride: u64,
    idx_save_k_base: u64,
    idx_k_stride: u64,
    stage_vram_mark: u64,
    stg: Option<UploadStage>,
    a: ActAddrs,
    graphs: Vec<CachedGraph>,
    ts_sys: GpuSysBuf,
    ts_cap: usize,
    commit_sys: GpuSysBuf,
    commit_vram_va: u64,
    commit_cap: usize,
    graph_cap: usize,
    emb_sys: GpuSysBuf,
    ple_sys: GpuSysBuf,
    cur_sys: GpuSysBuf,
    moe_out_sys: GpuSysBuf,
    top_idx_sys: GpuSysBuf,
    top_w_sys: GpuSysBuf,
    argmax_sys: GpuSysBuf,
    exp_desc_sys: GpuSysBuf,
}

/// Stepped uploader for hybrid `Qwen4-35B-A3B` (`qwen4exp`), companion `DFlash2`, and `ExpertVramCache`.
pub struct Qwen4UploadJob {
    t0: u64,
    cfg: Qwen4ConfigSnapshot,
    n_layers: usize,
    effective_max_seq: usize,
    arena_pa: u64,
    arena_cap: usize,
    arena_gpu_va: u64,
    q4k: Option<Q4Kernels>,
    slabs: Option<Box<Q4Slabs>>,
    lgpus: Vec<LayerGpu>,
    dflash: Option<Box<NvGpuDFlash2>>,
    cache: Option<Box<ExpertVramCache>>,
    base_vram_mib: u64,
    last_venus_clients: usize,
    stage: Q4UploadStage,
    waiting_card_rpc: bool,
    boosted: bool,
    allocated: bool,
    finished: bool,
}

impl Qwen4UploadJob {
    #[inline(never)]
    fn start(m: &Qwen4ExpModel<'_>) -> Result<Option<Box<Self>>, String> {
        if let Some(reason) = check_compat(m) {
            kprintln!("[nvgpu-qwen4] skipping GPU offload: {}", reason);
            return Ok(None);
        }
        let cfg = get_config();
        let (arena_pa, arena_cap) = if let Some(w) = mem::model_weights_window() {
            (w.hpa(), w.bytes() as usize)
        } else {
            mem::model_arena_cap_range()
        };
        Ok(Some(Box::new(Self {
            t0: cpu::now_nanos(),
            cfg,
            n_layers: m.config.n_layers,
            effective_max_seq: m.config.max_seq_len,
            arena_pa,
            arena_cap,
            arena_gpu_va: 0,
            q4k: None,
            slabs: None,
            lgpus: Vec::with_capacity(m.config.n_layers),
            dflash: None,
            cache: None,
            base_vram_mib: 0,
            last_venus_clients: 0,
            stage: Q4UploadStage::ResetArena,
            waiting_card_rpc: false,
            boosted: false,
            allocated: false,
            finished: false,
        })))
    }

    /// True while awaiting an asynchronous GPU-service `CardTake`/`CardGive` RPC reply.
    pub fn is_waiting_card_rpc(&self) -> bool {
        self.waiting_card_rpc
    }

    pub fn progress(&self) -> (usize, usize) {
        let total = self.n_layers + 6;
        let done = match &self.stage {
            Q4UploadStage::ResetArena | Q4UploadStage::UploadKernels { .. } => 0,
            Q4UploadStage::AllocSlabs(_)
            | Q4UploadStage::ZeroState { .. }
            | Q4UploadStage::ZeroKv { .. } => 1,
            Q4UploadStage::UploadBase | Q4UploadStage::UploadLmHead { .. } => 2,
            Q4UploadStage::UploadLayer { li, .. } => 2 + *li,
            Q4UploadStage::DFlash2Disk(_)
            | Q4UploadStage::DFlash2Start
            | Q4UploadStage::DFlash2Upload(_) => self.n_layers + 3,
            Q4UploadStage::CacheStart | Q4UploadStage::CacheBuild(_) => self.n_layers + 4,
            Q4UploadStage::Finish => self.n_layers + 5,
            Q4UploadStage::Done => total,
        };
        (done, total)
    }

    pub fn step(&mut self, m: &Qwen4ExpModel<'_>, budget_ns: u64) -> Result<UploadStep, String> {
        self.waiting_card_rpc = false;
        let deadline = cpu::now_nanos().saturating_add(budget_ns.max(500_000));
        // Handle async NVMe streaming of DFlash2 outside `nvgpu_exec::with_compute` so the GPU isn't locked.
        if let Q4UploadStage::DFlash2Disk(loader) = &mut self.stage {
            if loader.poll(budget_ns) {
                self.stage = Q4UploadStage::DFlash2Start;
            }
            let (done, total) = self.progress();
            return Ok(UploadStep::Pending { done, total });
        }

        let res: Result<Option<Box<NvGpuQwen4>>, String> = nvgpu_exec::with_compute(|st| {
            if self.boosted {
                st.set_perf_boost(true);
            }
            loop {
                match core::mem::replace(&mut self.stage, Q4UploadStage::Done) {
                    Q4UploadStage::Done => return Ok(None),
                    Q4UploadStage::ResetArena => {
                        if !st.step_reset_model_arena(true)? {
                            self.waiting_card_rpc = true;
                            self.stage = Q4UploadStage::ResetArena;
                            return Ok(None);
                        }
                        st.set_perf_boost(true);
                        self.boosted = true;
                        self.stage = Q4UploadStage::UploadKernels {
                            addrs: Vec::with_capacity(Q4Kernels::BLOBS.len()),
                        };
                    }
                    Q4UploadStage::UploadKernels { mut addrs } => {
                        match Q4Kernels::upload_step(st, &mut addrs, deadline)? {
                            Some(q4k) => {
                                self.q4k = Some(q4k);
                                let alloc = self.prepare_slab_alloc(st, m)?;
                                self.stage = Q4UploadStage::AllocSlabs(alloc);
                            }
                            None => {
                                self.stage = Q4UploadStage::UploadKernels { addrs };
                                return Ok(None);
                            }
                        }
                    }
                    Q4UploadStage::AllocSlabs(mut alloc) => {
                        match self.step_alloc_slabs(st, m, &mut alloc, deadline)? {
                            Some(slabs) => {
                                self.slabs = Some(slabs);
                                self.stage = Q4UploadStage::ZeroState { off: 0 };
                            }
                            None => {
                                self.waiting_card_rpc = alloc.waiting;
                                self.stage = Q4UploadStage::AllocSlabs(alloc);
                                return Ok(None);
                            }
                        }
                    }
                    Q4UploadStage::ZeroState { mut off } => {
                        let slabs = self.slabs.as_ref().expect("q4 slabs missing");
                        if off < slabs.state_total {
                            let take = (slabs.state_total - off).min(Q4_ZERO_STEP_BYTES);
                            st.zero_vram_range(slabs.state_slab_va + off as u64, take)?;
                            off += take;
                        }
                        self.stage = if off >= slabs.state_total {
                            Q4UploadStage::ZeroKv { off: 0 }
                        } else {
                            Q4UploadStage::ZeroState { off }
                        };
                    }
                    Q4UploadStage::ZeroKv { mut off } => {
                        let slabs = self.slabs.as_ref().expect("q4 slabs missing");
                        let kv_tot = slabs.kv_total as usize;
                        if off < kv_tot {
                            let take = (kv_tot - off).min(Q4_ZERO_STEP_BYTES);
                            st.zero_vram_range(slabs.kv_slab_va + off as u64, take)?;
                            off += take;
                        }
                        self.stage = if off >= kv_tot {
                            Q4UploadStage::UploadBase
                        } else {
                            Q4UploadStage::ZeroKv { off }
                        };
                    }
                    Q4UploadStage::UploadBase => {
                        let slabs = self.slabs.as_mut().expect("q4 slabs missing");
                        let stg = slabs.stg.as_mut().expect("q4 upload stage missing");
                        slabs.a.rope_cos = upload_f32(st, &mut slabs.w_slab, &m.rope_cos)?;
                        slabs.a.rope_sin = upload_f32(st, &mut slabs.w_slab, &m.rope_sin)?;
                        slabs.a.out_hc_norm = upload_f32(st, &mut slabs.w_slab, &m.output_hc.norm)?;
                        slabs.a.out_hc_down =
                            upload_as_bf16(st, &mut slabs.w_slab, m.output_hc.down.unwrap(), stg)?;
                        slabs.a.out_hc_up =
                            upload_as_bf16(st, &mut slabs.w_slab, m.output_hc.up, stg)?;
                        slabs.a.lm_head =
                            alloc_dense_mat(&mut slabs.w_slab, m.output, self.cfg.dense_q4)?;
                        self.stage = Q4UploadStage::UploadLmHead { r_done: 0 };
                    }
                    Q4UploadStage::UploadLmHead { mut r_done } => {
                        let slabs = self.slabs.as_mut().expect("q4 slabs missing");
                        let stg = slabs.stg.as_mut().expect("q4 upload stage missing");
                        let lm = slabs.a.lm_head;
                        let rows = m.output.rows;
                        if r_done < rows {
                            let take = (rows - r_done).min(Q4_LM_HEAD_ROW_STEP);
                            upload_dense_mat_slice(
                                st,
                                m.output,
                                lm.is_q4,
                                DenseMatDst {
                                    qs: lm.qs,
                                    ds: lm.ds,
                                    base_blk: 0,
                                },
                                r_done..r_done + take,
                                stg,
                            )?;
                            r_done += take;
                        }
                        self.stage = if r_done >= rows {
                            Q4UploadStage::UploadLayer {
                                li: 0,
                                sub: 0,
                                partial: Q4LayerPartial {
                                    hc_attn: None,
                                    hc_ffn: None,
                                    ple: None,
                                    mixer: None,
                                },
                            }
                        } else {
                            Q4UploadStage::UploadLmHead { r_done }
                        };
                    }
                    Q4UploadStage::UploadLayer {
                        li,
                        sub,
                        mut partial,
                    } => {
                        if li >= m.layers.len() {
                            self.stage = if self.cfg.dflash_enabled {
                                if let Some(loader) = DFlash2DiskLoader::start_if_needed() {
                                    Q4UploadStage::DFlash2Disk(loader)
                                } else {
                                    Q4UploadStage::DFlash2Start
                                }
                            } else {
                                Q4UploadStage::CacheStart
                            };
                        } else {
                            let slabs = self.slabs.as_mut().expect("q4 slabs missing");
                            let stg = slabs.stg.as_mut().expect("q4 upload stage missing");
                            let dense_q4 = self.cfg.dense_q4;
                            let l = &m.layers[li];
                            let c = &m.config;
                            match sub {
                                0 => {
                                    partial.hc_attn = Some(HcGpu {
                                        norm: upload_f32(st, &mut slabs.w_slab, &l.hc_attn.norm)?,
                                        di: upload_dense_mat(
                                            st,
                                            &mut slabs.w_slab,
                                            l.hc_attn.down_inject.unwrap(),
                                            dense_q4,
                                            stg,
                                        )?,
                                        up: upload_dense_mat(
                                            st,
                                            &mut slabs.w_slab,
                                            l.hc_attn.up,
                                            dense_q4,
                                            stg,
                                        )?,
                                    });
                                    self.stage = Q4UploadStage::UploadLayer {
                                        li,
                                        sub: 1,
                                        partial,
                                    };
                                }
                                1 => {
                                    partial.hc_ffn = Some(HcGpu {
                                        norm: upload_f32(st, &mut slabs.w_slab, &l.hc_ffn.norm)?,
                                        di: upload_dense_mat(
                                            st,
                                            &mut slabs.w_slab,
                                            l.hc_ffn.down_inject.unwrap(),
                                            dense_q4,
                                            stg,
                                        )?,
                                        up: upload_dense_mat(
                                            st,
                                            &mut slabs.w_slab,
                                            l.hc_ffn.up,
                                            dense_q4,
                                            stg,
                                        )?,
                                    });
                                    self.stage = Q4UploadStage::UploadLayer {
                                        li,
                                        sub: 2,
                                        partial,
                                    };
                                }
                                2 => {
                                    let ple = if let Some(p) = &l.ple {
                                        Some(PleGpu {
                                            key: upload_dense_mat(
                                                st,
                                                &mut slabs.w_slab,
                                                p.key,
                                                dense_q4,
                                                stg,
                                            )?,
                                            val: upload_dense_mat(
                                                st,
                                                &mut slabs.w_slab,
                                                p.value,
                                                dense_q4,
                                                stg,
                                            )?,
                                            nk: upload_f32(st, &mut slabs.w_slab, &p.norm_key)?,
                                            nq: upload_f32(st, &mut slabs.w_slab, &p.norm_query)?,
                                            nc: upload_f32(st, &mut slabs.w_slab, &p.norm_conv)?,
                                            conv: upload_f32(st, &mut slabs.w_slab, &p.conv1d)?,
                                        })
                                    } else {
                                        None
                                    };
                                    partial.ple = Some(ple);
                                    self.stage = Q4UploadStage::UploadLayer {
                                        li,
                                        sub: 3,
                                        partial,
                                    };
                                }
                                3 => {
                                    let mixer = match &l.mixer {
                                        Qwen4Mixer::DeltaNet(d) => MixerGpu::DeltaNet {
                                            qkvz: upload_dense_mat(
                                                st,
                                                &mut slabs.w_slab,
                                                d.qkv_gate.unwrap(),
                                                dense_q4,
                                                stg,
                                            )?,
                                            ba: upload_as_bf16(
                                                st,
                                                &mut slabs.w_slab,
                                                d.beta_alpha.unwrap(),
                                                stg,
                                            )?,
                                            conv: upload_f32(st, &mut slabs.w_slab, &d.conv1d)?,
                                            dt: upload_f32(st, &mut slabs.w_slab, &d.dt_bias)?,
                                            a: upload_f32(st, &mut slabs.w_slab, &d.ssm_a)?,
                                            norm: upload_f32(st, &mut slabs.w_slab, &d.ssm_norm)?,
                                            out: upload_dense_mat(
                                                st,
                                                &mut slabs.w_slab,
                                                d.ssm_out,
                                                dense_q4,
                                                stg,
                                            )?,
                                            cstate: slabs.conv_base
                                                + (l.recr_slot * c.ssm_conv_dim * 3 * 4) as u64,
                                            sstate: slabs.state_slab_va
                                                + (l.recr_slot * 32 * 128 * 128 * 4) as u64,
                                            save_qkvz: slabs.gdn_save_qkvz_base
                                                + (l.recr_slot as u64) * slabs.gdn_qkvz_stride,
                                            save_conv: slabs.gdn_save_conv_base
                                                + (l.recr_slot as u64) * slabs.gdn_conv_stride,
                                            save_ba: slabs.gdn_save_ba_base
                                                + (l.recr_slot as u64) * slabs.gdn_ba_stride,
                                        },
                                        Qwen4Mixer::Qsa(q) => {
                                            let kpool = c.idx_kpool.max(1);
                                            let max_pools = (self.effective_max_seq / kpool).max(1);
                                            let idx_pool_layer_bytes = (max_pools * 128 * 2) as u64;
                                            let slot_base = slabs.kv_slab_va
                                                + (l.attn_slot as u64)
                                                    * (2 * slabs.kv_layer_bytes
                                                        + idx_pool_layer_bytes);
                                            MixerGpu::Qsa {
                                                wqkv: upload_dense_group(
                                                    st,
                                                    &mut slabs.w_slab,
                                                    &[q.wq, q.wk, q.wv],
                                                    dense_q4,
                                                    stg,
                                                )?,
                                                wo: upload_dense_mat(
                                                    st,
                                                    &mut slabs.w_slab,
                                                    q.wo,
                                                    dense_q4,
                                                    stg,
                                                )?,
                                                qn: upload_f32(st, &mut slabs.w_slab, &q.q_norm)?,
                                                kn: upload_f32(st, &mut slabs.w_slab, &q.k_norm)?,
                                                ik_proj: upload_as_bf16(
                                                    st,
                                                    &mut slabs.w_slab,
                                                    q.idx_k_proj.unwrap(),
                                                    stg,
                                                )?,
                                                iq_proj: upload_as_bf16(
                                                    st,
                                                    &mut slabs.w_slab,
                                                    q.idx_q_proj.unwrap(),
                                                    stg,
                                                )?,
                                                iq_norm: upload_f32(
                                                    st,
                                                    &mut slabs.w_slab,
                                                    &q.idx_q_norm,
                                                )?,
                                                ik_norm: upload_f32(
                                                    st,
                                                    &mut slabs.w_slab,
                                                    &q.idx_k_norm,
                                                )?,
                                                kc: slot_base,
                                                vc: slot_base + slabs.kv_layer_bytes,
                                                idx_pool: slot_base + 2 * slabs.kv_layer_bytes,
                                                idx_acc: slabs.idx_acc_base
                                                    + (l.attn_slot * 128 * 4) as u64,
                                                save_k: slabs.idx_save_k_base
                                                    + (l.attn_slot as u64) * slabs.idx_k_stride,
                                            }
                                        }
                                    };
                                    partial.mixer = Some(mixer);
                                    self.stage = Q4UploadStage::UploadLayer {
                                        li,
                                        sub: 4,
                                        partial,
                                    };
                                }
                                _ => {
                                    let router =
                                        upload_as_bf16(st, &mut slabs.w_slab, l.ffn_gate_inp, stg)?;
                                    let shexp_inp = upload_f32_as_bf16(
                                        st,
                                        &mut slabs.w_slab,
                                        l.ffn_gate_inp_shexp.as_ref().unwrap(),
                                        stg,
                                    )?;
                                    let shexp_gu = upload_dense_group(
                                        st,
                                        &mut slabs.w_slab,
                                        &[l.ffn_gate_shexp.unwrap(), l.ffn_up_shexp.unwrap()],
                                        dense_q4,
                                        stg,
                                    )?;
                                    let shexp_d = upload_dense_mat(
                                        st,
                                        &mut slabs.w_slab,
                                        l.ffn_down_shexp.unwrap(),
                                        false,
                                        stg,
                                    )?;
                                    self.lgpus.push(LayerGpu {
                                        hc_attn: partial.hc_attn.unwrap(),
                                        hc_ffn: partial.hc_ffn.unwrap(),
                                        ple: partial.ple.unwrap(),
                                        mixer: partial.mixer.unwrap(),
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
                                    self.stage = Q4UploadStage::UploadLayer {
                                        li: li + 1,
                                        sub: 0,
                                        partial: Q4LayerPartial {
                                            hc_attn: None,
                                            hc_ffn: None,
                                            ple: None,
                                            mixer: None,
                                        },
                                    };
                                }
                            }
                        }
                    }
                    Q4UploadStage::DFlash2Disk(loader) => {
                        self.stage = Q4UploadStage::DFlash2Disk(loader);
                        return Ok(None);
                    }
                    Q4UploadStage::DFlash2Start => {
                        let slabs = self.slabs.as_ref().expect("q4 slabs missing");
                        let q4k = self.q4k.expect("q4k missing");
                        if let Some(job) = DFlash2UploadJob::start(
                            st,
                            m,
                            slabs.a.lm_head,
                            slabs.a.logits,
                            m.config.max_seq_len,
                            self.cfg.dflash_q4,
                            q4k.quant_q8_rows,
                            q4k.mm,
                            q4k.rmsnorm_q_b,
                            q4k.swiglu_ilv_q,
                        ) {
                            self.stage = Q4UploadStage::DFlash2Upload(job);
                        } else {
                            self.stage = Q4UploadStage::CacheStart;
                        }
                    }
                    Q4UploadStage::DFlash2Upload(mut job) => {
                        let slabs = self.slabs.as_mut().expect("q4 slabs missing");
                        let stg = slabs.stg.as_mut().expect("q4 upload stage missing");
                        let rem = deadline.saturating_sub(cpu::now_nanos()).max(500_000);
                        match job.step(st, m, stg, rem) {
                            None => {
                                self.waiting_card_rpc = job.is_waiting_card_rpc();
                                self.stage = Q4UploadStage::DFlash2Upload(job);
                                return Ok(None);
                            }
                            Some(Ok(df)) => {
                                self.dflash = Some(df);
                                self.stage = Q4UploadStage::CacheStart;
                            }
                            Some(Err(e)) => {
                                kprintln!("[nvgpu-dflash2] upload failed: {}", e);
                                self.stage = Q4UploadStage::CacheStart;
                            }
                        }
                    }
                    Q4UploadStage::CacheStart => {
                        let slabs = self.slabs.as_mut().expect("q4 slabs missing");
                        slabs.stg = None;
                        if self.dflash.is_none() {
                            st.restore_vram_cursor(slabs.stage_vram_mark);
                        }
                        if let Some(ref df) = self.dflash {
                            for (slot, &lid) in df.target_layers.iter().enumerate() {
                                if lid < self.lgpus.len() {
                                    self.lgpus[lid].tap_slot = Some(slot);
                                }
                            }
                        }
                        self.base_vram_mib = st.vram_used_mib();
                        let cache_job = ExpertCacheBuildJob::start(
                            st,
                            m,
                            16,
                            self.arena_pa,
                            self.arena_cap as u64,
                            self.arena_gpu_va,
                        )?;
                        self.stage = Q4UploadStage::CacheBuild(cache_job);
                    }
                    Q4UploadStage::CacheBuild(mut cache_job) => {
                        let rem = deadline.saturating_sub(cpu::now_nanos()).max(500_000);
                        match cache_job.step(st, m, rem)? {
                            None => {
                                self.waiting_card_rpc = cache_job.is_waiting_card_rpc();
                                self.stage = Q4UploadStage::CacheBuild(cache_job);
                                return Ok(None);
                            }
                            Some(mut cache) => {
                                cache.set_tuning(
                                    self.cfg.promote_min_freq,
                                    self.cfg.max_promote_per_layer,
                                    self.cfg.max_inflight_ce,
                                );
                                let manual_mib = self.cfg.cache_mib as u64;
                                let limit = if st.is_shared_card() {
                                    let vc = crate::gpu_bridge::active_venus_client_count();
                                    self.last_venus_clients = vc;
                                    CacheLimit::MaxMib(shared_cache_limit_mib(
                                        st.vram_total_mib(),
                                        vc,
                                        self.base_vram_mib,
                                        SHARED_CACHE_HEADROOM_MIB,
                                        (manual_mib > 0).then_some(manual_mib),
                                    ))
                                } else {
                                    CacheLimit::from_config_mib(manual_mib)
                                };
                                cache.set_limit_reclaim(st, limit);
                                cache.last_ce_sem = 0;
                                for (il, lg) in self.lgpus.iter_mut().enumerate() {
                                    lg.has_gpu_cache = cache.has_layer(il);
                                }
                                self.cache = Some(cache);
                                self.stage = Q4UploadStage::Finish;
                            }
                        }
                    }
                    Q4UploadStage::Finish => {
                        let eng = self.finish_engine(st, m)?;
                        st.set_perf_boost(false);
                        self.boosted = false;
                        self.stage = Q4UploadStage::Done;
                        return Ok(Some(eng));
                    }
                }
                if cpu::now_nanos() >= deadline {
                    return Ok(None);
                }
            }
        });
        match res {
            Ok(Some(eng)) => {
                self.finished = true;
                let vc = eng.last_venus_clients;
                unsafe {
                    ACTIVE_Q4 = Some(eng);
                }
                LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
                ACTIVE_FLAG.store(true, Ordering::Release);
                Ok(UploadStep::Done(true))
            }
            Ok(None) => {
                if matches!(self.stage, Q4UploadStage::Done) {
                    Ok(UploadStep::Done(true))
                } else {
                    let (done, total) = self.progress();
                    Ok(UploadStep::Pending { done, total })
                }
            }
            Err(e) => Err(e),
        }
    }

    #[inline(never)]
    fn prepare_slab_alloc(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
    ) -> Result<Box<Q4SlabAlloc>, String> {
        let dense_q4 = self.cfg.dense_q4;
        let c = &m.config;
        let hc_dim = c.hc_dim;
        let kpool = c.idx_kpool.max(1);

        let arena_gpu_va = if self.arena_pa != 0 && self.arena_cap > 0 {
            if let Some(va) = st.weights_window_va(self.arena_pa, self.arena_cap as u64) {
                kprintln!(
                    "[nvgpu-qwen4] using mapped host Model Arena ({} MiB @ {:#x}) -> GPU VA {:#x}",
                    self.arena_cap >> 20,
                    self.arena_pa,
                    va
                );
                va
            } else if st.is_native() {
                match st.ensure_model_arena_ro(self.arena_pa, self.arena_cap as u64) {
                    Ok(va) => {
                        kprintln!(
                            "[nvgpu-qwen4] mapped host Model Arena ({} MiB @ {:#x}) -> GPU VA {:#x}",
                            self.arena_cap >> 20,
                            self.arena_pa,
                            va
                        );
                        va
                    }
                    Err(e) => {
                        kprintln!(
                            "[nvgpu-qwen4] host arena map skipped ({}); using staged DMA",
                            e
                        );
                        0
                    }
                }
            } else {
                0
            }
        } else {
            0
        };
        self.arena_gpu_va = arena_gpu_va;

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
        let act_cap: u64 = 40 << 20;
        let ui_budget = crate::vram_arbiter::current_ui_vram_budget();
        let kv_plan = match plan_remainder_kv_cache(KvCacheSizingRequest {
            budget: ui_budget,
            live_free_vram_bytes: st.vram_free_mib() << 20,
            weights_bytes: w_bytes,
            runtime_scratch_bytes: (state_total as u64).saturating_add(act_cap),
            headroom_bytes: 32 << 20,
            kv_bytes_per_token: (c.n_attn_layers as u64) * 2 * (512 * 2),
            pool_bytes_per_group: (c.n_attn_layers as u64) * (128 * 2),
            layer_align_overhead_bytes: 0,
            requested_max_seq: c.max_seq_len,
            min_seq: c.max_seq_len.min(kpool.max(256)).max(kpool),
            align_tokens: kpool,
        }) {
            Ok(plan) => plan,
            Err(_) => {
                let req_pools = (c.max_seq_len / kpool).max(1);
                let req_kv = (c.n_attn_layers as u64)
                    * (2 * ((c.max_seq_len * 512 * 2) as u64) + ((req_pools * 128 * 2) as u64));
                let min_need_mib = ((w_bytes + state_total as u64 + req_kv + act_cap) >> 20) + 32;
                let mut err = String::with_capacity(112);
                write_qwen4_vram_insufficient_err_into(
                    &mut err,
                    min_need_mib,
                    dense_q4,
                    c.max_seq_len,
                    st.vram_free_mib(),
                    ui_budget.ui_reserve_mib(),
                );
                return Err(err);
            }
        };
        let max_seq = kv_plan.effective_max_seq;
        self.effective_max_seq = max_seq;
        let max_pools = (max_seq / kpool).max(1);
        let kv_layer_bytes = (max_seq * 512 * 2) as u64;
        let idx_pool_layer_bytes = (max_pools * 128 * 2) as u64;
        let kv_total = (c.n_attn_layers as u64) * (2 * kv_layer_bytes + idx_pool_layer_bytes);
        crate::vram_arbiter::set_active_kv_plan(Some(kv_plan));
        if kv_plan.shrunk_from_requested {
            kprintln!(
                "[nvgpu-qwen4] remainder KV sizing shrunk context {} -> {} tokens (kv={}MiB inside remainder={}MiB, ui_reserve={}MiB)",
                kv_plan.requested_max_seq,
                max_seq,
                kv_total >> 20,
                kv_plan.remainder_bytes >> 20,
                ui_budget.ui_reserve_mib()
            );
        }

        kprintln!(
            "[nvgpu-qwen4] uploading '{}' ({}L dense={} ctx={} always-active={}MiB state+kv={}MiB, free={}MiB, ui_reserve={}MiB, kv_budget={}MiB)...",
            c.name,
            c.n_layers,
            if dense_q4 { "Q4_0" } else { "Q8_0" },
            max_seq,
            w_bytes >> 20,
            (state_total as u64 + kv_total) >> 20,
            st.vram_free_mib(),
            ui_budget.ui_reserve_mib(),
            kv_plan.remainder_bytes >> 20
        );

        let graph_cap = 1200usize;
        let graph_bytes_cap = (graph_cap * SLOT_STRIDE) as u64;
        let moe_qmd_bytes = (c.n_layers * 4 * SLOT_STRIDE) as u64;
        let ts_cap = graph_cap + c.n_layers * 4;
        let commit_cap = 80usize;
        let commit_bytes_cap = (commit_cap * SLOT_STRIDE) as u64;
        let need_q4_stage = dense_q4 || (self.cfg.dflash_enabled && self.cfg.dflash_q4);
        let chunk_blocks = ((st.stage_bytes.min(4 << 20)) / 34) & !3;

        Ok(Box::new(Q4SlabAlloc {
            step: 0,
            waiting: false,
            w_bytes,
            state_ssm_bytes,
            state_conv_bytes,
            state_ple_bytes,
            state_total,
            kv_layer_bytes,
            kv_total,
            act_cap,
            graph_cap,
            graph_bytes_cap,
            moe_qmd_bytes,
            ts_cap,
            commit_cap,
            commit_bytes_cap,
            need_q4_stage,
            chunk_blocks,
            arena_gpu_va,
            w_slab: None,
            state_slab_va: 0,
            kv_slab_va: 0,
            act_slab: None,
            all_g_sys: None,
            all_m_sys: None,
            ts_sys: None,
            commit_sys: None,
            sys: None,
            stage_vram_mark: 0,
            raw_va: 0,
            q8_qs_va: 0,
            q8_ds_va: 0,
        }))
    }

    #[inline(never)]
    fn step_alloc_slabs(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
        a: &mut Q4SlabAlloc,
        deadline: u64,
    ) -> Result<Option<Box<Q4Slabs>>, String> {
        let total_steps = if a.need_q4_stage { 12u8 } else { 10u8 };
        while a.step < total_steps {
            match a.step {
                0 => {
                    let sz = (a.w_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                    let Some((va, _)) = st.step_vram_slab(&mut a.waiting, sz, 2 << 20)? else {
                        return Ok(None);
                    };
                    self.allocated = true;
                    a.w_slab = Some(VramSlab::from_base(va, sz));
                }
                1 => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, a.state_total as u64, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.state_slab_va = va;
                }
                2 => {
                    let Some((va, _)) = st.step_vram_slab(&mut a.waiting, a.kv_total, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.kv_slab_va = va;
                }
                3 => {
                    let sz = (a.act_cap + (2 << 20) - 1) & !((2 << 20) - 1);
                    let Some((va, _)) = st.step_vram_slab(&mut a.waiting, sz, 2 << 20)? else {
                        return Ok(None);
                    };
                    a.act_slab = Some(VramSlab::from_base(va, sz));
                }
                4 => {
                    let Some(buf) = st.step_sys_buf(
                        &mut a.waiting,
                        a.graph_bytes_cap * GRAPH_CACHE_SLOTS as u64,
                        4096,
                    )?
                    else {
                        return Ok(None);
                    };
                    a.all_g_sys = Some(buf);
                }
                5 => {
                    let Some(buf) = st.step_sys_buf(
                        &mut a.waiting,
                        a.moe_qmd_bytes * GRAPH_CACHE_SLOTS as u64,
                        4096,
                    )?
                    else {
                        return Ok(None);
                    };
                    a.all_m_sys = Some(buf);
                }
                6 => {
                    let Some(buf) =
                        st.step_sys_buf(&mut a.waiting, (a.ts_cap * 16) as u64, 4096)?
                    else {
                        return Ok(None);
                    };
                    a.ts_sys = Some(buf);
                }
                7 => {
                    let Some(buf) = st.step_sys_buf(&mut a.waiting, a.commit_bytes_cap, 4096)?
                    else {
                        return Ok(None);
                    };
                    a.commit_sys = Some(buf);
                }
                8 => {
                    let Some(buf) = st.step_sys_buf(&mut a.waiting, 294_912, 4096)? else {
                        return Ok(None);
                    };
                    a.sys = Some(buf);
                    a.stage_vram_mark = st.vram_cursor();
                }
                9 => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, (a.chunk_blocks * 34) as u64, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.raw_va = va;
                }
                10 => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, (a.chunk_blocks * 32) as u64, 2 << 20)?
                    else {
                        return Ok(None);
                    };
                    a.q8_qs_va = va;
                }
                _ => {
                    let Some((va, _)) =
                        st.step_vram_slab(&mut a.waiting, (a.chunk_blocks * 2) as u64, 4096)?
                    else {
                        return Ok(None);
                    };
                    a.q8_ds_va = va;
                }
            }
            a.step += 1;
            if cpu::now_nanos() >= deadline {
                return Ok(None);
            }
        }

        let dense_q4 = self.cfg.dense_q4;
        let q4k = self.q4k.expect("q4k uploaded before alloc_slabs");
        let c = &m.config;
        let dim = c.embed_dim;
        let hc_dim = c.hc_dim;
        let vocab = c.vocab_size;
        let max_seq = self.effective_max_seq;
        let kpool = c.idx_kpool.max(1);
        let max_pools = (max_seq / kpool).max(1);
        let sel_stride = c.idx_top_k + kpool + 4;

        let w_slab = a.w_slab.take().expect("q4 w_slab missing");
        let mut act = a.act_slab.take().expect("q4 act_slab missing");
        let all_g_sys = a.all_g_sys.take().expect("q4 all_g_sys missing");
        let all_m_sys = a.all_m_sys.take().expect("q4 all_m_sys missing");
        let ts_sys = a.ts_sys.take().expect("q4 ts_sys missing");
        let commit_sys = a.commit_sys.take().expect("q4 commit_sys missing");
        let sys = a.sys.take().expect("q4 sys missing");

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

        let all_g_vram_va = act.alloc(a.graph_bytes_cap * GRAPH_CACHE_SLOTS as u64, 256)?;
        let mut graphs = Vec::with_capacity(GRAPH_CACHE_SLOTS);
        for s in 0..GRAPH_CACHE_SLOTS {
            let goff = (a.graph_bytes_cap as usize) * s;
            let moff = (a.moe_qmd_bytes as usize) * s;
            graphs.push(CachedGraph {
                vram_va: all_g_vram_va + goff as u64,
                sys: all_g_sys.slice(goff, a.graph_bytes_cap as usize),
                moe_sys: all_m_sys.slice(moff, a.moe_qmd_bytes as usize),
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
        let commit_vram_va = act.alloc(a.commit_bytes_cap, 256)?;

        let emb_sys = sys.slice(0, 65_536);
        let ple_sys = sys.slice(65_536, 65_536);
        let cur_sys = sys.slice(131_072, 65_536);
        let moe_out_sys = sys.slice(196_608, 65_536);
        let top_idx_sys = sys.slice(262_144, 256);
        let top_w_sys = sys.slice(262_400, 256);
        let argmax_sys = sys.slice(262_656, 256);
        let exp_desc_sys = sys.slice(266_240, 4096);
        let emb_sys_va = emb_sys.gpu_va();
        let ple_sys_va = ple_sys.gpu_va();
        let cur_sys_va = cur_sys.gpu_va();
        let moe_out_sys_va = moe_out_sys.gpu_va();
        let top_idx_sys_va = top_idx_sys.gpu_va();
        let top_w_sys_va = top_w_sys.gpu_va();
        let argmax_sys_va = argmax_sys.gpu_va();
        let exp_desc_sys_va = exp_desc_sys.gpu_va();

        st.flush_tlb();

        let stg = UploadStage {
            raw_va: a.raw_va,
            q8_qs_va: a.q8_qs_va,
            q8_ds_va: a.q8_ds_va,
            chunk_blocks: a.chunk_blocks,
            repack_q4_prog: q4k.repack_q4,
            arena_pa: self.arena_pa,
            arena_cap: self.arena_cap as u64,
            arena_gpu_va: a.arena_gpu_va,
            caps: SimdCaps::detect(),
            row_f32: Vec::with_capacity(hc_dim),
            bf16_buf: Vec::new(),
            d_vals: Vec::with_capacity(hc_dim / 32),
            d_f16: Vec::with_capacity(hc_dim / 32),
            q8_buf: Vec::new(),
        };

        let conv_base = a.state_slab_va + a.state_ssm_bytes;
        let ple_hist = conv_base + a.state_conv_bytes;
        let idx_acc_base = ple_hist + a.state_ple_bytes;

        Ok(Some(Box::new(Q4Slabs {
            w_slab,
            state_slab_va: a.state_slab_va,
            state_total: a.state_total,
            kv_slab_va: a.kv_slab_va,
            kv_total: a.kv_total,
            kv_layer_bytes: a.kv_layer_bytes,
            conv_base,
            idx_acc_base,
            gdn_save_qkvz_base,
            gdn_save_conv_base,
            gdn_save_ba_base,
            gdn_qkvz_stride,
            gdn_conv_stride,
            gdn_ba_stride,
            idx_save_k_base,
            idx_k_stride,
            stage_vram_mark: a.stage_vram_mark,
            stg: Some(stg),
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
                rope_cos: 0,
                rope_sin: 0,
                out_hc_norm: 0,
                out_hc_down: 0,
                out_hc_up: 0,
                lm_head: DenseMat {
                    qs: 0,
                    ds: 0,
                    is_q4: dense_q4,
                },
                emb_sys_va,
                ple_sys_va,
                cur_sys_va,
                moe_out_sys_va,
                top_idx_sys_va,
                top_w_sys_va,
                argmax_sys_va,
                slot_g_sys_va: exp_desc_sys_va,
                slot_u_sys_va: exp_desc_sys_va + 512,
                slot_d_sys_va: exp_desc_sys_va + 1024,
                slot_mask_sys_va: exp_desc_sys_va + 1536,
                slot_tokw_sys_va: exp_desc_sys_va + 2048,
            },
            graphs,
            ts_sys,
            ts_cap: a.ts_cap,
            commit_sys,
            commit_vram_va,
            commit_cap: a.commit_cap,
            graph_cap: a.graph_cap,
            emb_sys,
            ple_sys,
            cur_sys,
            moe_out_sys,
            top_idx_sys,
            top_w_sys,
            argmax_sys,
            exp_desc_sys,
        })))
    }

    #[inline(never)]
    fn finish_engine(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
    ) -> Result<Box<NvGpuQwen4>, String> {
        let c = &m.config;
        let dim = c.embed_dim;
        let hc_dim = c.hc_dim;
        let vocab = c.vocab_size;
        let max_seq = self.effective_max_seq;
        let kpool = c.idx_kpool.max(1);
        let max_pools = (max_seq / kpool).max(1);
        let sel_stride = c.idx_top_k + kpool + 4;
        let slabs = self.slabs.take().expect("q4 slabs missing in finish");
        let q4k = self.q4k.expect("q4k missing in finish");
        let cache = self.cache.take().expect("q4 cache missing in finish");
        let sem_va = st.compute_sem_va();
        let mut eng = Box::new(NvGpuQwen4 {
            n_layers: c.n_layers,
            dense_q4: self.cfg.dense_q4,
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
            base_vram_mib: self.base_vram_mib,
            last_venus_clients: self.last_venus_clients,
            vram_used_mib: st.vram_used_mib(),
            q4k,
            sem_va,
            lgpus: core::mem::take(&mut self.lgpus),
            a: slabs.a,
            cache,
            dflash: self.dflash.take(),
            mtp: m.mtp.as_ref().map(|_| MtpRuntime::new(m)),
            prof: Qwen4Prof::default(),
            state_slab_va: slabs.state_slab_va,
            state_slab_bytes: slabs.state_total,
            token_history: Vec::with_capacity(max_seq.min(256)),
            ple_hist_pos: 0,
            pending_pos0: 0,
            pending_hpos: 0,
            pending_btok: 0,
            graph_cap: slabs.graph_cap,
            graph_lru_tick: 0,
            graphs: slabs.graphs,
            ts_sys: slabs.ts_sys,
            ts_cap: slabs.ts_cap,
            qmd_prof_batches: 0,
            qmd_prof_tokens: 0,
            qmd_prof_stats: QmdProfTable::new(),
            commit_sys: slabs.commit_sys,
            commit_vram_va: slabs.commit_vram_va,
            commit_cap: slabs.commit_cap,
            commit_built: false,
            commit_last_slot: 0,
            commit_ple_hpos_off: None,
            commit_ku_offs: Vec::with_capacity(64),
            commit_qsa_offs: Vec::with_capacity(c.n_attn_layers),
            emb_sys: slabs.emb_sys,
            ple_sys: slabs.ple_sys,
            cur_sys: slabs.cur_sys,
            moe_out_sys: slabs.moe_out_sys,
            top_idx_sys: slabs.top_idx_sys,
            top_w_sys: slabs.top_w_sys,
            argmax_sys: slabs.argmax_sys,
            exp_desc_sys: slabs.exp_desc_sys,
            patch_copies: Vec::with_capacity(224),
            moe_dispatch: Box::new(MoeDispatchScratch::new()),
            moe_scratch: Qwen4MoeScratch::new(dim, c.ff_exp, c.n_experts_used),
            grouped_scratch: Qwen4GroupedMoeScratch::new(
                dim,
                c.ff_exp,
                crate::smp::online_cores().max(1),
            ),
            cur_host: vec![0.0; MAX_BATCH * dim],
            moe_host: vec![0.0; MAX_BATCH * dim],
            active_batch: None,
            pending_reset: None,
            logged_cpu_workers: false,
        });
        eng.select_graph(st, 1, true, HeadMode::All, false)?;
        eng.prof.rebuilds = 0;
        eng.upload_ms = (cpu::now_nanos() - self.t0) / 1_000_000;
        kprintln!(
            "[nvgpu-qwen4] READY in {}ms: dense={} {} cached exp slots ({} MiB) dflash2={} ctx={} {}MiB VRAM used ({}MiB free)",
            eng.upload_ms,
            if self.cfg.dense_q4 { "Q4_0" } else { "Q8_0" },
            eng.cache.stats.total_slots,
            eng.cache.stats.total_mib,
            eng.dflash.is_some(),
            max_seq,
            eng.vram_used_mib,
            st.vram_free_mib()
        );
        Ok(eng)
    }
}

impl Qwen4UploadJob {
    /// Suppresses synchronous `close_weights_window` / `reset_model_arena` in `Drop` when
    /// shared-card teardown is handed to asynchronous `mem::begin_release_model_arena`.
    pub fn detach_for_async_reclaim(&mut self) {
        self.allocated = false;
    }
}

impl Drop for Qwen4UploadJob {
    fn drop(&mut self) {
        if self.boosted && !self.finished {
            nvgpu_exec::set_compute_boost(false);
        }
        // Drop any DFlash2 disk streamer before clearing GPU state.
        self.stage = Q4UploadStage::Done;
        if self.allocated && !self.finished {
            let _ = nvgpu_exec::with_compute(|st| {
                st.close_weights_window();
                st.reset_model_arena();
                Ok(())
            });
        }
    }
}

pub fn begin_upload(m: &Qwen4ExpModel<'_>) -> Result<Option<Box<Qwen4UploadJob>>, String> {
    clear_active_for_reupload();
    if !nvgpu_exec::is_llm_compute_ready() {
        return Ok(None);
    }
    Qwen4UploadJob::start(m)
}

#[inline]
pub(crate) fn record_patch(
    copies: &mut Vec<(u64, u64, usize)>,
    vram_base: u64,
    sys: &GpuSysBuf,
    off: usize,
    len: usize,
) {
    sys.flush(off, len);
    copies.push((vram_base + off as u64, sys.gpu_va() + off as u64, len));
}

#[allow(clippy::too_many_arguments)]
fn project_mtp_argmax(
    st: &mut ComputeState,
    a: &ActAddrs,
    q4k: &Q4Kernels,
    embed_dim: usize,
    vocab_size: usize,
    commit_vram_va: u64,
    commit_sys: &GpuSysBuf,
    commit_cap: usize,
    moe_out_sys: &GpuSysBuf,
    argmax_sys: &GpuSysBuf,
    cur: &[f32],
    head_built: &mut bool,
) -> Result<u32, String> {
    moe_out_sys.write_f32_slice(0, &cur[..embed_dim])?;
    moe_out_sys.flush(0, embed_dim * 4);
    let base_off = MTP_HEAD_SLOT * SLOT_STRIDE;
    let hv = commit_vram_va + base_off as u64;
    let hsys = commit_sys.slice(base_off, (commit_cap - MTP_HEAD_SLOT) * SLOT_STRIDE);
    let (sva, sem_t) = st.next_compute_sem();
    if !*head_built {
        let mut cb = ChainBuilder::new(hv, &hsys, commit_cap - MTP_HEAD_SLOT);
        let dim = embed_dim as u32;
        let nblk = dim / 32;
        let mut qp = [0u8; 36];
        wr64(&mut qp, 0, a.moe_out_sys_va);
        wr64(&mut qp, 8, a.act_qs);
        wr64(&mut qp, 16, a.act_ds);
        wr64(&mut qp, 24, if a.lm_head.is_q4 { a.act_dsum } else { 0 });
        wr32(&mut qp, 32, nblk);
        cb.push(
            &qk2::K_Q4_QUANT_Q8_0_ROWS,
            q4k.quant_q8_rows,
            nblk.div_ceil(4),
            128,
            &qp,
        );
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
        cb.check()?;
        hsys.patch_qmd(last * SLOT_STRIDE, |q| {
            q.set_release0(sva, sem_t);
        })?;
        let bytes = cb.count * SLOT_STRIDE;
        hsys.flush(0, bytes);
        st.dma_copy_sync(hv, hsys.gpu_va(), bytes)?;
        *head_built = true;
    } else {
        let rel_off = 2 * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
        hsys.write_u32(rel_off, sem_t)?;
        hsys.flush(rel_off, 4);
        st.dma_copy_sync(hv + rel_off as u64, hsys.gpu_va() + rel_off as u64, 4)?;
    }
    st.submit_qmd_chain_sync(hv, sem_t, 4000, "q4_mtp_head")?;
    argmax_sys.read_u32(0)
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
    let csys = &g.commit_sys;
    let ccap = g.commit_cap;
    let moe_sys = &g.moe_out_sys;
    let arg_sys = &g.argmax_sys;
    nvgpu_exec::with_compute(|st| {
        model
            .mtp_step_hidden(
                anchor_tok,
                &mtp.h_prev,
                mtp.pos,
                &mut mtp.state,
                &runner,
                Some(&mut mtp.cur),
            )
            .map_err(String::from)?;
        mtp.pos += 1;
        mtp.has_prev = false;
        let first_tok = project_mtp_argmax(
            st,
            a,
            q4k,
            dim,
            vocab,
            cv,
            csys,
            ccap,
            moe_sys,
            arg_sys,
            &mtp.cur,
            &mut mtp.head_built,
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
                    st,
                    a,
                    q4k,
                    dim,
                    vocab,
                    cv,
                    csys,
                    ccap,
                    moe_sys,
                    arg_sys,
                    &mtp.cur,
                    &mut mtp.head_built,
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
#[expect(dead_code)]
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
    forward_batch(
        model,
        &[token],
        pos,
        mode,
        true,
        0,
        out_logits,
        &mut greedy,
        runner,
    )?;
    Ok(if compute_logits {
        Some(greedy[0])
    } else {
        None
    })
}

/// Executes a batch of tokens through the hybrid GPU+CPU Qwen4-35B-A3B engine.
///
/// - When `commit == true` (prefill or single-token decode): splits multi-token slices via
///   [`crate::vram_arbiter::plan_inference_chunk`] so active compositor frames stay within the
///   configured frame deadline (`<= 8 ms` by default) while Core 0 services input, audio, thermal
///   sensors, and Venus frames between chunks.
/// - When `commit == false` (speculative verify): runs `1..=8` tokens in one read-only batch so
///   `commit_batch(k_acc)` sees exact speculative state coordinates.
#[expect(dead_code)]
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
    runner: &dyn ParallelRunner,
) -> Result<(), String> {
    if tokens.is_empty() {
        return Err(String::from("invalid GPU batch size 0"));
    }
    if commit && tokens.len() > 1 && matches!(mode, BatchLogitsMode::None | BatchLogitsMode::Last) {
        let _ = forward_committed_chunks(
            model,
            tokens,
            pos0,
            mode,
            inject_skip,
            out_logits,
            out_greedy,
            runner,
            false,
        )?;
        return Ok(());
    }
    forward_batch_single(
        model,
        tokens,
        pos0,
        mode,
        commit,
        inject_skip,
        out_logits,
        out_greedy,
        runner,
    )
}

/// Prefills an arbitrary token slice in frame-deadline-bounded chunks, yielding back to Core 0
/// at every chunk boundary for input, thermal sampling, and early cancellation or thermal pause.
/// Returns the exact count of tokens committed into the GPU KV and recurrent state.
#[expect(dead_code)]
#[allow(clippy::too_many_arguments)]
pub fn forward_prefill_chunked(
    model: &Qwen4ExpModel<'_>,
    tokens: &[u32],
    pos0: usize,
    compute_last_logits: bool,
    inject_skip: usize,
    out_logits: Option<&mut [f32]>,
    out_greedy: &mut [u32; MAX_BATCH],
    runner: &dyn ParallelRunner,
) -> Result<usize, String> {
    let final_mode = if compute_last_logits {
        BatchLogitsMode::Last
    } else {
        BatchLogitsMode::None
    };
    forward_committed_chunks(
        model,
        tokens,
        pos0,
        final_mode,
        inject_skip,
        out_logits,
        out_greedy,
        runner,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_committed_chunks(
    model: &Qwen4ExpModel<'_>,
    tokens: &[u32],
    pos0: usize,
    final_mode: BatchLogitsMode,
    inject_skip: usize,
    mut out_logits: Option<&mut [f32]>,
    out_greedy: &mut [u32; MAX_BATCH],
    runner: &dyn ParallelRunner,
    allow_early_stop: bool,
) -> Result<usize, String> {
    let mut off = 0usize;
    while off < tokens.len() {
        let rem = tokens.len() - off;
        let plan = crate::vram_arbiter::plan_inference_chunk(rem.min(MAX_BATCH));
        let chunk_len = plan.chunk_tokens.clamp(1, rem.min(MAX_BATCH));
        let is_last = off + chunk_len >= tokens.len();
        let chunk_mode = if is_last {
            final_mode
        } else {
            BatchLogitsMode::None
        };
        let chunk_inject_skip = inject_skip.saturating_sub(off).min(chunk_len);
        let chunk_logits = if is_last { out_logits.take() } else { None };
        forward_batch_single(
            model,
            &tokens[off..off + chunk_len],
            pos0 + off,
            chunk_mode,
            true,
            chunk_inject_skip,
            chunk_logits,
            out_greedy,
            runner,
        )?;
        off += chunk_len;
        if !is_last || plan.yield_after_chunk {
            crate::vram_arbiter::cooperative_chunk_yield(nvgpu_exec::is_shared_compute_ready());
        }
        if allow_early_stop
            && !is_last
            && (crate::input::live_cancel_requested() || crate::power::is_gpu_cooling())
        {
            break;
        }
    }
    Ok(off)
}

/// Begins a resumable, frame-budgeted GPU forward batch (`1..=8` tokens).
///
/// Advances via [`step_forward_batch`] so Core 0 returns to the main desktop loop between layer
/// windows (keeping `/desktop/pause` within frame budget while Venus clients, input, thermal
/// checks, and cancellation stay responsive).
pub fn begin_forward_batch(
    model: &Qwen4ExpModel<'_>,
    tokens: &[u32],
    pos0: usize,
    mode: BatchLogitsMode,
    commit: bool,
    inject_skip: usize,
) -> Result<(), String> {
    let b_tok = tokens.len();
    if b_tok == 0 || b_tok > MAX_BATCH {
        let mut err = String::with_capacity(32);
        write_qwen4_invalid_batch_err_into(&mut err, b_tok);
        return Err(err);
    }
    let _ = abort_active_batch();
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if pos0 + b_tok > g.max_seq_len {
        return Err(String::from("GPU KV cache context limit reached"));
    }

    let t_emb = cpu::now_nanos();
    let dim = g.embed_dim;
    let has_ple = model.config.ple_layer.is_some();
    let mut tok_buf = [0u32; MAX_BATCH];
    tok_buf[..b_tok].copy_from_slice(tokens);
    g.token_history.truncate(pos0);
    for (t, &tok) in tokens.iter().enumerate() {
        model.lookup_token_embd(tok, &mut g.cur_host[t * dim..(t + 1) * dim]);
        if has_ple {
            model.lookup_ple_embd(
                &g.token_history,
                tok,
                &mut g.moe_host[t * dim..(t + 1) * dim],
            );
        }
        g.token_history.push(tok);
    }
    g.emb_sys.write_f32_slice(0, &g.cur_host[..b_tok * dim])?;
    g.emb_sys.flush(0, b_tok * dim * 4);
    if has_ple {
        g.ple_sys.write_f32_slice(0, &g.moe_host[..b_tok * dim])?;
        g.ple_sys.flush(0, b_tok * dim * 4);
    }
    g.cache.begin_step();

    let hpos_start = g.ple_hist_pos;
    let qsa = qwen4_qsa_sparse_params(b_tok, pos0, g.idx_kpool, g.idx_top_k);
    let n_pool_max = qsa.n_pool_max;
    let any_sparse = qsa.any_sparse;

    let emb_ns = cpu::now_nanos().saturating_sub(t_emb);
    g.prof.emb_ns += emb_ns;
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

    g.active_batch = Some(Qwen4BatchJob {
        tokens: tok_buf,
        b_tok,
        pos0,
        mode,
        commit,
        inject_skip,
        head,
        has_ple,
        hpos_start,
        any_sparse,
        n_pool_max,
        spec_budget,
        work_ns: emb_ns,
        progress: ResumableBatchState::new(g.n_layers, commit),
        g_slot: 0,
        qmd_prof: false,
        gv: 0,
        gsys: None,
        msys: None,
        tail_first_add: 0,
        tail_first_skip: 0,
        tail_last_slot: 0,
        n_handoffs: g.n_layers,
        prev_had_cpu_miss: false,
        layer_added: [false; 48],
    });
    Ok(())
}

/// Advances the active resumable GPU forward batch for up to `budget_ns` nanoseconds, releasing
/// `nvgpu_exec::with_compute` cleanly on yield so Core 0 services desktop frames and Venus work.
pub fn step_forward_batch(
    model: &Qwen4ExpModel<'_>,
    mut out_logits: Option<&mut [f32]>,
    budget_ns: u64,
) -> Result<ForwardStep, String> {
    let cpu_runner = eff_cpu_runner();
    let runner: &dyn ParallelRunner = &cpu_runner;
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    let mut job = g
        .active_batch
        .take()
        .ok_or_else(|| String::from("no active GPU qwen4exp batch"))?;
    let tick_t0 = cpu::now_nanos();
    let dim = g.embed_dim;
    let b_tok = job.b_tok;
    let pos0 = job.pos0;
    let pos0_u32 = pos0 as u32;
    let commit = job.commit;
    let bt_u = b_tok as u32;

    let step_res = nvgpu_exec::with_compute(|st| {
        if let Some(mut reset) = g.pending_reset.take() {
            match step_reset_state_inner(g, st, &mut reset, tick_t0, budget_ns) {
                Ok(true) => {}
                Ok(false) => {
                    g.pending_reset = Some(reset);
                    return Ok(ForwardStep::Pending);
                }
                Err(e) => {
                    if !nvgpu_exec::is_shared_compute_lost() {
                        g.pending_reset = Some(reset);
                    }
                    return Err(e);
                }
            }
        }
        if matches!(job.progress.phase(), ResumableBatchPhase::PrepareGraph) {
            let t_patch = cpu::now_nanos();
            if st.is_shared_card() {
                let vc = crate::gpu_bridge::active_venus_client_count();
                if vc != g.last_venus_clients {
                    apply_shared_vram_budget(g, st, vc);
                }
            }
            let qmd_prof = CFG_QMD_PROF.load(Ordering::Relaxed);
            let g_slot = g.select_graph(st, b_tok, commit, job.head, qmd_prof)?;
            if qmd_prof {
                g.ts_sys.zero(0, g.ts_cap * 16)?;
                g.ts_sys.flush(0, g.ts_cap * 16);
            }

            let (gv, gsys, msys, tail_first_add, tail_first_skip, tail_last_slot, n_handoffs) = {
                let cg = &mut g.graphs[g_slot];
                let gv = cg.vram_va;
                let gsys = cg.sys.clone();
                let pc = &mut g.patch_copies;
                pc.clear();

                if let Some(off) = cg.ple_hpos_off {
                    gsys.write_u32(off, job.hpos_start as u32)?;
                    record_patch(pc, gv, &gsys, off, 4);
                }

                let qsa = qwen4_qsa_sparse_params(b_tok, pos0, g.idx_kpool, g.idx_top_k);
                let use_sk = qsa.use_sk;
                let flip_sparse = job.any_sparse != cg.qsa_sparse_armed;
                let flip_sk = use_sk != cg.qsa_sk_armed;
                let sc_gx = qsa.sc_gx;
                for qp in &cg.qsa_patches {
                    let sel_va = if job.any_sparse { g.a.idx_sel } else { 0 };
                    let (sel_off, pos_off) = if use_sk && qp.sk_part_slot.is_some() {
                        (qp.sk_sel_off, qp.sk_pos_off)
                    } else {
                        (qp.attn_sel_off, qp.attn_pos_off)
                    };
                    gsys.write_u32(qp.idx_pos_off, pos0_u32)?;
                    gsys.write_u32(qp.norm_pos_off, pos0_u32)?;
                    gsys.write_u64(sel_off, sel_va)?;
                    gsys.write_u32(pos_off, pos0_u32)?;
                    record_patch(pc, gv, &gsys, qp.idx_pos_off, 4);
                    record_patch(pc, gv, &gsys, qp.norm_pos_off, 4);
                    record_patch(pc, gv, &gsys, sel_off, 8);
                    record_patch(pc, gv, &gsys, pos_off, 4);

                    if job.any_sparse {
                        let sc_base = qp.idx_sc_slot * SLOT_STRIDE;
                        set_slot_grid_x(&gsys, sc_base, sc_gx)?;
                        gsys.write_u32(qp.idx_sc_pos_off, pos0_u32)?;
                        gsys.write_u32(qp.idx_sc_pos_off + 4, job.n_pool_max as u32)?;
                        gsys.write_u32(qp.idx_top_pos_off, pos0_u32)?;
                        record_patch(pc, gv, &gsys, sc_base + QMD_GRID_X_OFF, 4);
                        record_patch(pc, gv, &gsys, sc_base + CBUF_GRID_X_OFF, 4);
                        record_patch(pc, gv, &gsys, qp.idx_sc_pos_off, 8);
                        record_patch(pc, gv, &gsys, qp.idx_top_pos_off, 4);
                    }
                    if flip_sparse || flip_sk {
                        let attn_entry = if use_sk {
                            qp.sk_part_slot.unwrap_or(qp.attn_slot)
                        } else {
                            qp.attn_slot
                        };
                        let nr_off = qp.norm_rope_slot * SLOT_STRIDE;
                        let nr_target = if job.any_sparse {
                            qp.idx_q_slot
                        } else {
                            attn_entry
                        };
                        let nr_va = gv + (nr_target * SLOT_STRIDE) as u64;
                        gsys.patch_qmd(nr_off, |q| q.set_dependent(nr_va))?;
                        record_patch(pc, gv, &gsys, nr_off, 256);
                        if flip_sk && qp.sk_part_slot.is_some() {
                            let top_off = qp.idx_top_slot * SLOT_STRIDE;
                            let att_va = gv + (attn_entry * SLOT_STRIDE) as u64;
                            gsys.patch_qmd(top_off, |q| q.set_dependent(att_va))?;
                            record_patch(pc, gv, &gsys, top_off, 256);
                        }
                    }
                }
                cg.qsa_sparse_armed = job.any_sparse;
                cg.qsa_sk_armed = use_sk;
                (
                    gv,
                    gsys,
                    cg.moe_sys.clone(),
                    cg.tail_first_add,
                    cg.tail_first_skip,
                    cg.tail_last_slot,
                    cg.handoffs.len(),
                )
            };

            if !g.patch_copies.is_empty() {
                st.dma_copy_batch_sync(&g.patch_copies)?;
            }
            g.prof.patch_dma_ns += cpu::now_nanos().saturating_sub(t_patch);

            job.g_slot = g_slot;
            job.qmd_prof = qmd_prof;
            job.gv = gv;
            job.gsys = Some(gsys);
            job.msys = Some(msys);
            job.tail_first_add = tail_first_add;
            job.tail_first_skip = tail_first_skip;
            job.tail_last_slot = tail_last_slot;
            job.n_handoffs = n_handoffs;
            job.progress = ResumableBatchState::new(n_handoffs, commit);
            job.progress.finish_prepare();
            if job
                .progress
                .should_yield_after_unit(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
            {
                return Ok(ForwardStep::Pending);
            }
        }

        let gv = job.gv;
        let gsys = job.gsys.as_ref().expect("q4 batch gsys missing");
        let msys = job.msys.as_ref().expect("q4 batch msys missing");
        let n_handoffs = job.n_handoffs;
        let layer_pump_interval_ns = crate::vram_arbiter::chunk_deadline_us().saturating_mul(1_000);
        let mut last_pump_ns = cpu::now_nanos();

        while let ResumableBatchPhase::Layers {
            next_layer,
            total_layers,
        } = job.progress.phase()
        {
            let max_win = if budget_ns == u64::MAX { 48 } else { 8 };
            let win = job.progress.next_layer_window(budget_ns, max_win);
            let lo = next_layer;
            let hi = (lo + win).min(total_layers);
            let win_t0 = cpu::now_nanos();

            // Allocate and patch semaphore targets ONLY for the `lo..hi` window we submit before
            // releasing `with_compute`, keeping compute semaphore order invariant across yields.
            let t_sem_patch = cpu::now_nanos();
            let mut pre_targets = [0u32; 48];
            let mut sh_targets = [0u32; 48];
            g.patch_copies.clear();
            for i in lo..hi {
                let h = &g.graphs[job.g_slot].handoffs[i];
                let (_, pt) = st.next_compute_sem();
                pre_targets[i - lo] = pt;
                let poff = h.pre_last * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
                gsys.write_u32(poff, pt)?;
                record_patch(&mut g.patch_copies, gv, gsys, poff, 4);

                let (_, shtt) = st.next_compute_sem();
                sh_targets[i - lo] = shtt;
                if !h.has_gpu_cache {
                    let soff = h.shexp_last_nocache * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
                    gsys.write_u32(soff, shtt)?;
                    record_patch(&mut g.patch_copies, gv, gsys, soff, 4);
                }
            }
            if !g.patch_copies.is_empty() {
                st.dma_copy_batch_sync(&g.patch_copies)?;
            }
            g.prof.patch_dma_ns += cpu::now_nanos().saturating_sub(t_sem_patch);

            for i in lo..hi {
                let h = &g.graphs[job.g_slot].handoffs[i];
                let h_layer_idx = h.layer_idx;
                let h_has_gpu_cache = h.has_gpu_cache;
                let h_merged_gu = h.merged_gu;
                let h_g_cta = h.g_cta;
                let h_u_cta = h.u_cta;
                let h_d_cta = h.d_cta;
                let h_pre_first_add = h.pre_first_add;
                let h_pre_first_skip = h.pre_first_skip;
                let h_shexp_first = h.shexp_first;
                job.layer_added[i] = job.prev_had_cpu_miss;
                let t0 = cpu::now_nanos();
                let entry_slot = if job.prev_had_cpu_miss {
                    h_pre_first_add
                } else {
                    h_pre_first_skip
                };
                if let Err(err) = st.submit_qmd_chain_sync(
                    gv + (entry_slot * SLOT_STRIDE) as u64,
                    pre_targets[i - lo],
                    4000,
                    "q4_pre_b",
                ) {
                    kprintln!(
                        "[nvgpu-qwen4] fault context: stage=q4_pre_b layer={i}/{n_handoffs} b_tok={b_tok} pos0={pos0} commit={commit} prev_miss={} entry={entry_slot} gv={gv:#x} gsys={:#x} msys={:#x} emb_sys={:#x} res_hc={:#x} state={:#x} rope={:#x} sem={:#x} init_prog={:#x} card=({})",
                        job.prev_had_cpu_miss,
                        gsys.gpu_va(),
                        msys.gpu_va(),
                        g.a.emb_sys_va,
                        g.a.res_hc,
                        g.state_slab_va,
                        g.a.rope_cos,
                        g.sem_va,
                        g.q4k.init_hc_b,
                        st.debug_va_summary(),
                    );
                    return Err(err);
                }
                let t1 = cpu::now_nanos();
                g.prof.gpu_pre_ns += t1.saturating_sub(t0);

                let mut top_idx_buf = [0u32; MAX_BATCH * 8];
                let mut top_w_buf = [0.0f32; MAX_BATCH * 8];
                let idx_bytes = unsafe {
                    core::slice::from_raw_parts_mut(
                        top_idx_buf.as_mut_ptr() as *mut u8,
                        b_tok * 8 * 4,
                    )
                };
                g.top_idx_sys.read_bytes(0, idx_bytes)?;
                g.top_w_sys.read_f32_slice(0, &mut top_w_buf[..b_tok * 8])?;

                let cache = &mut g.cache;
                let plan = g.moe_dispatch.plan_layer(
                    b_tok,
                    &top_idx_buf[..b_tok * 8],
                    &top_w_buf[..b_tok * 8],
                    job.spec_budget,
                    h_has_gpu_cache,
                    h_merged_gu,
                    |eid, weight| {
                        if h_has_gpu_cache {
                            cache.lookup(st, h_layer_idx, eid, weight)
                        } else {
                            cache.stats.misses += 1;
                            None
                        }
                    },
                );
                let hit_cnt = plan.hit_cnt;
                let miss_cnt = plan.miss_cnt;

                if h_has_gpu_cache {
                    let desc = g.moe_dispatch.exp_desc();
                    for &(off, len) in &plan.write_ranges[..plan.write_range_cnt] {
                        g.exp_desc_sys.write_bytes(off, &desc[off..off + len])?;
                    }
                    g.exp_desc_sys.flush(plan.flush_off, plan.flush_len);
                    let grid = qwen4_moe_launch_grid(
                        hit_cnt,
                        bt_u,
                        h_g_cta,
                        h_u_cta,
                        h_d_cta,
                        g.a.moe_gate,
                        h_merged_gu,
                    );
                    let moff = h_layer_idx * 4 * SLOT_STRIDE;
                    if h_merged_gu {
                        set_slot_grid_x(msys, moff, grid.gate_grid_x)?;
                        let silu_off = moff + SLOT_STRIDE;
                        set_slot_grid_x(msys, silu_off, grid.silu_grid_x)?;
                        msys.write_u64(silu_off + 256 + 0x160 + 8, grid.merged_up_va)?;
                        msys.write_u32(silu_off + 256 + 0x160 + 48, grid.launch_e)?;
                        let dn_off = moff + 2 * SLOT_STRIDE;
                        set_slot_grid_x(msys, dn_off, grid.down_grid_x)?;
                        msys.write_u32(dn_off + QMD_REL0_PAYLOAD_OFF, sh_targets[i - lo])?;
                        msys.flush(moff, 3 * SLOT_STRIDE);
                    } else {
                        set_slot_grid_x(msys, moff, grid.gate_grid_x)?;
                        set_slot_grid_x(msys, moff + SLOT_STRIDE, grid.up_grid_x)?;
                        let silu_off = moff + 2 * SLOT_STRIDE;
                        set_slot_grid_x(msys, silu_off, grid.silu_grid_x)?;
                        msys.write_u32(silu_off + 256 + 0x160 + 48, grid.launch_e)?;
                        let dn_off = moff + 3 * SLOT_STRIDE;
                        set_slot_grid_x(msys, dn_off, grid.down_grid_x)?;
                        msys.write_u32(dn_off + QMD_REL0_PAYLOAD_OFF, sh_targets[i - lo])?;
                        msys.flush(moff, 4 * SLOT_STRIDE);
                    }
                }

                // Launch GPU shared expert + exact `hit_cnt` cached routed experts ASYNC!
                st.submit_qmd_chain_async(gv + (h_shexp_first * SLOT_STRIDE) as u64)?;

                g.prof.total_layers += 1;
                let t2 = cpu::now_nanos();
                if miss_cnt > 0 {
                    if !g.logged_cpu_workers {
                        g.logged_cpu_workers = true;
                        let req = runner.worker_count();
                        let snap = crate::smp::parallel_worker_snapshot();
                        let pwr = crate::power::snapshot();
                        let actual = AtomicUsize::new(0);
                        runner.run_parallel(&|wid, total| {
                            if wid == 0 {
                                actual.store(total, Ordering::Relaxed);
                            }
                        });
                        kprintln!(
                            "[nvgpu-qwen4] cpu miss worker pool: requested={} unreserved={} actual={} phys={} reserved_mask={:#x} cpu_c={} cpu_mhz={} b_tok={} miss_cnt={}",
                            req,
                            snap.unreserved_cores,
                            actual.load(Ordering::Relaxed),
                            snap.phys_cores,
                            snap.reserved_mask,
                            pwr.temp_c.unwrap_or(0),
                            pwr.pstate_mhz,
                            b_tok,
                            miss_cnt,
                        );
                    }
                    let n_elem = b_tok * dim;
                    g.cur_sys.read_f32_slice(0, &mut g.cur_host[..n_elem])?;
                    let miss_eids = g.moe_dispatch.miss_eids(miss_cnt);
                    if b_tok == 1 {
                        model.eval_routed_experts(
                            h_layer_idx,
                            &g.cur_host[..dim],
                            miss_eids,
                            g.moe_dispatch.miss_weights_b1(miss_cnt),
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
                            miss_eids,
                            g.moe_dispatch.miss_masks(miss_cnt),
                            g.moe_dispatch.miss_weights(miss_cnt),
                            &mut g.moe_host[..n_elem],
                            runner,
                            &mut g.grouped_scratch,
                        );
                    }
                    g.moe_out_sys.write_f32_slice(0, &g.moe_host[..n_elem])?;
                    g.moe_out_sys.flush(0, n_elem * 4);
                    g.cache
                        .maybe_promote_missed(st, h_layer_idx, miss_eids, b_tok);
                    job.prev_had_cpu_miss = true;
                } else {
                    g.prof.gpu_only_layers += 1;
                    job.prev_had_cpu_miss = false;
                }
                let t3 = cpu::now_nanos();
                g.prof.overlap_cpu_ns += t3.saturating_sub(t2);

                if let Err(err) = st.wait_compute_sem(sh_targets[i - lo], 4000, "q4_shexp_moe_b") {
                    kprintln!(
                        "[nvgpu-qwen4] fault context: stage=q4_shexp_moe_b layer={i}/{n_handoffs} b_tok={b_tok} pos0={pos0} commit={commit} hit_cnt={hit_cnt} miss_cnt={miss_cnt} gv={gv:#x} msys={:#x} exp_desc={:#x} sem={:#x} card=({})",
                        msys.gpu_va(),
                        g.a.slot_g_sys_va,
                        g.sem_va,
                        st.debug_va_summary(),
                    );
                    return Err(err);
                }
                let now_layer = cpu::now_nanos();
                g.prof.overlap_wait_ns += now_layer.saturating_sub(t3);
                if budget_ns == u64::MAX
                    && i + 1 < n_handoffs
                    && now_layer.saturating_sub(last_pump_ns) >= layer_pump_interval_ns
                {
                    last_pump_ns = now_layer;
                    crate::fb::pump_live_without_net();
                }
            }

            job.progress
                .record_layers_done(hi - lo, cpu::now_nanos().saturating_sub(win_t0));
            if job
                .progress
                .should_yield_after_unit(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
            {
                return Ok(ForwardStep::Pending);
            }
        }

        let t_tail_patch = cpu::now_nanos();
        let (_, tail_target) = st.next_compute_sem();
        let toff = job.tail_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
        gsys.write_u32(toff, tail_target)?;
        gsys.flush(toff, 4);
        st.dma_copy_sync(gv + toff as u64, gsys.gpu_va() + toff as u64, 4)?;
        g.prof.patch_dma_ns += cpu::now_nanos().saturating_sub(t_tail_patch);

        let t_tail = cpu::now_nanos();
        let tail_entry = if job.prev_had_cpu_miss {
            job.tail_first_add
        } else {
            job.tail_first_skip
        };
        if let Err(err) = st.submit_qmd_chain_sync(
            gv + (tail_entry * SLOT_STRIDE) as u64,
            tail_target,
            4000,
            "q4_tail_b",
        ) {
            kprintln!(
                "[nvgpu-qwen4] fault context: stage=q4_tail_b b_tok={b_tok} pos0={pos0} commit={commit} prev_miss={} entry={tail_entry} gv={gv:#x} logits={:#x} argmax={:#x} sem={:#x} card=({})",
                job.prev_had_cpu_miss,
                g.a.logits,
                g.a.argmax_sys_va,
                g.sem_va,
                st.debug_va_summary(),
            );
            return Err(err);
        }
        g.prof.tail_ns += cpu::now_nanos().saturating_sub(t_tail);
        if job.qmd_prof {
            g.record_qmd_prof(
                job.g_slot,
                &job.layer_added[..n_handoffs],
                job.prev_had_cpu_miss,
                b_tok,
            );
        }

        if commit {
            if job.has_ple {
                g.ple_hist_pos = (job.hpos_start + b_tok) % 9;
            }
            g.pending_btok = 0;
        } else {
            g.pending_pos0 = pos0;
            g.pending_hpos = job.hpos_start;
            g.pending_btok = b_tok;
        }

        if commit
            && job.inject_skip < b_tok
            && let Some(df) = g.dflash.as_mut()
        {
            let n_inj = b_tok - job.inject_skip;
            let tap_src = g.a.tap_va + (job.inject_skip * 5 * dim * 4) as u64;
            df.inject(st, tap_src, pos0 + job.inject_skip, n_inj)?;
        }
        if g.mtp_ready()
            && let Some(mtp) = g.mtp.as_mut()
        {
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
                    mtp.observe_pending(model, &job.tokens[..b_tok], b_tok, runner)?;
                }
            } else {
                mtp.pending_toks[..b_tok].copy_from_slice(&job.tokens[..b_tok]);
                mtp.pending_btok = b_tok;
            }
        }

        let mut out_greedy = [0u32; MAX_BATCH];
        match job.mode {
            BatchLogitsMode::None => {}
            BatchLogitsMode::Last => {
                out_greedy[0] = g.argmax_sys.read_u32(0)?;
                if let Some(dst) = out_logits.take() {
                    let n = dst.len().min(g.vocab_size);
                    let bytes = unsafe {
                        core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4)
                    };
                    st.download_bytes_from_vram(g.a.logits, bytes)?;
                }
            }
            BatchLogitsMode::AllGreedy => {
                for (t, slot) in out_greedy.iter_mut().enumerate().take(b_tok) {
                    *slot = g.argmax_sys.read_u32(t * 4)?;
                }
            }
            BatchLogitsMode::AllLogits => {
                for (t, slot) in out_greedy.iter_mut().enumerate().take(b_tok) {
                    *slot = g.argmax_sys.read_u32(t * 4)?;
                }
                if let Some(dst) = out_logits.take() {
                    let n = dst.len().min(b_tok * g.vocab_size);
                    let bytes = unsafe {
                        core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4)
                    };
                    st.download_bytes_from_vram(g.a.logits, bytes)?;
                }
            }
        }
        job.progress.finish_tail();
        Ok(ForwardStep::Done(out_greedy))
    });

    job.work_ns = job
        .work_ns
        .saturating_add(cpu::now_nanos().saturating_sub(tick_t0));
    match step_res {
        Ok(ForwardStep::Pending) => {
            g.active_batch = Some(job);
            Ok(ForwardStep::Pending)
        }
        Ok(ForwardStep::Done(greedy)) => {
            crate::vram_arbiter::record_inference_chunk(job.b_tok, job.work_ns / 1_000);
            Ok(ForwardStep::Done(greedy))
        }
        Err(err) => {
            if job.progress.abort().requires_gpu_state_reset
                && !nvgpu_exec::is_shared_compute_lost()
            {
                request_reset_state();
            } else {
                g.token_history.truncate(job.pos0);
                if !job.commit {
                    g.pending_btok = 0;
                }
            }
            Err(err)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_batch_single(
    model: &Qwen4ExpModel<'_>,
    tokens: &[u32],
    pos0: usize,
    mode: BatchLogitsMode,
    commit: bool,
    inject_skip: usize,
    mut out_logits: Option<&mut [f32]>,
    out_greedy: &mut [u32; MAX_BATCH],
    _runner: &dyn ParallelRunner,
) -> Result<(), String> {
    begin_forward_batch(model, tokens, pos0, mode, commit, inject_skip)?;
    loop {
        if let ForwardStep::Done(greedy) =
            step_forward_batch(model, out_logits.as_deref_mut(), u64::MAX)?
        {
            *out_greedy = greedy;
            return Ok(());
        }
    }
}

/// Zero-copy selective state commit after a read-only speculative verification batch (`commit = false`).
/// Commits exactly `k_acc` (`1..=pending_btok`) tokens into PLE history, all 30 DeltaNet conv+SSM
/// states (`p_out == 0` fast commit mode), all 10 QSA indexer accumulators, and DFlash2's ring KV.
pub fn commit_batch(k_acc: usize) -> Result<(), String> {
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if k_acc == 0 || k_acc > g.pending_btok {
        let mut err = String::with_capacity(48);
        write_qwen4_invalid_commit_err_into(&mut err, k_acc, g.pending_btok);
        return Err(err);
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
            let mut cb = ChainBuilder::new(g.commit_vram_va, &g.commit_sys, MTP_HEAD_SLOT);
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
                        dt,
                        a: sa,
                        cstate,
                        sstate,
                        save_qkvz,
                        save_conv,
                        save_ba,
                        ..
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
                        let sl_c = cb.push(
                            &qkb::K_Q4_GDN_CONV_SILU_B,
                            q4k.gdn_conv_b,
                            cdim.div_ceil(128),
                            128,
                            &cp,
                        );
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
                        ik_norm,
                        idx_acc,
                        idx_pool,
                        save_k,
                        ..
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
                        let sl_i = cb.push(
                            &qkb::K_Q4_IDX_POOL_UPDATE_B,
                            q4k.idx_pool_upd_b,
                            1,
                            128,
                            &ip,
                        );
                        g.commit_qsa_offs.push(cb.param_off(sl_i, 48));
                    }
                }
            }
            cb.check()?;
            let last = cb.end_segment();
            g.commit_last_slot = last;
            g.commit_sys.patch_qmd(last * SLOT_STRIDE, |q| {
                q.set_release0(sva, sem_t);
            })?;
            let cbytes = cb.count * SLOT_STRIDE;
            g.commit_sys.flush(0, cbytes);
            st.dma_copy_sync(g.commit_vram_va, g.commit_sys.gpu_va(), cbytes)?;
            g.commit_built = true;
        } else {
            let cv = g.commit_vram_va;
            let csys = &g.commit_sys;
            let pc = &mut g.patch_copies;
            pc.clear();
            if let Some(off) = g.commit_ple_hpos_off {
                csys.write_u32(off, hpos as u32)?;
                record_patch(pc, cv, csys, off, 4);
            }
            for &off in &g.commit_ku_offs {
                csys.write_u32(off, k_u)?;
                csys.write_u32(off + 4, k_u)?;
                record_patch(pc, cv, csys, off, 8);
            }
            let pos_u = pos0 as u32;
            for &off in &g.commit_qsa_offs {
                csys.write_u32(off, pos_u)?;
                csys.write_u32(off + 4, k_u)?;
                csys.write_u32(off + 8, k_u)?;
                record_patch(pc, cv, csys, off, 12);
            }
            let soff = g.commit_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
            csys.write_u32(soff, sem_t)?;
            record_patch(pc, cv, csys, soff, 4);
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
            mtp.sync_h
                .extend_from_slice(&mtp.pending_h[..n * mtp.hc_dim]);
            mtp.pending_btok = 0;
        }
        Ok(())
    })
}
