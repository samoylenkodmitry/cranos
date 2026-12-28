use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_dflash2::{DFlash2DiskLoader, DFlash2UploadJob, NvGpuDFlash2};
use crate::nvgpu_exec::{self, ComputeState};
use crate::nvgpu_llm::UploadStep;
use crate::nvgpu_qwen4_cache::{ExpertCacheBuildJob, ExpertCacheResizeJob, ExpertVramCache};
use crate::{cpu, kprintln, mem};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_llm::quant::SimdCaps;
use cranos_llm::{
    MoeDispatchScratch, Qwen4ExpModel, Qwen4GroupedMoeScratch, Qwen4Mixer, Qwen4MoeScratch,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    QmdProfTable, write_qwen4_vram_insufficient_err_into,
};
use cranos_runtime::vram_layout::{
    CacheLimit, KvCacheSizingRequest, SHARED_CACHE_HEADROOM_MIB, plan_remainder_kv_cache,
    shared_cache_limit_mib,
};

use super::config::{HeadMode, Qwen4ConfigSnapshot, get_config};
use super::graph::{CachedGraph, GraphBuildJob, GraphSelectOutcome};
use super::kernels::{
    DenseMat, GRAPH_CACHE_SLOTS, HC_COUNT, MAX_BATCH, MAX_UNIQ_EXP, Q4Kernels, SLOT_STRIDE,
};
use super::state::{
    ACTIVE_FLAG, ACTIVE_Q4, ActAddrs, HcGpu, LAST_RECONCILED_VENUS_CLIENTS, LayerGpu, MixerGpu,
    MtpRuntime, NvGpuQwen4, PleGpu, Qwen4Prof, clear_active_for_reupload,
};
use super::vram::{
    DenseMatDst, UploadStage, VramSlab, alloc_dense_mat, bf16_aligned, bf16_slice_aligned,
    check_compat, dense_aligned, f32_aligned, upload_as_bf16, upload_dense_group, upload_dense_mat,
    upload_dense_mat_slice, upload_f32, upload_f32_as_bf16,
};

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
    CacheResize(ExpertCacheResizeJob),
    Finish,
    PrewarmGraphs {
        eng: Box<NvGpuQwen4>,
        plan_idx: u8,
        active: Option<Box<GraphBuildJob>>,
    },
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
            Q4UploadStage::CacheStart
            | Q4UploadStage::CacheBuild(_)
            | Q4UploadStage::CacheResize(_) => self.n_layers + 4,
            Q4UploadStage::Finish | Q4UploadStage::PrewarmGraphs { .. } => self.n_layers + 5,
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
                                if let Some(resize_job) = cache.begin_resize_reclaim(st, limit) {
                                    self.cache = Some(cache);
                                    self.stage = Q4UploadStage::CacheResize(resize_job);
                                } else {
                                    cache.last_ce_sem = 0;
                                    for (il, lg) in self.lgpus.iter_mut().enumerate() {
                                        lg.has_gpu_cache = cache.has_layer(il);
                                    }
                                    self.cache = Some(cache);
                                    self.stage = Q4UploadStage::Finish;
                                }
                            }
                        }
                    }
                    Q4UploadStage::CacheResize(ref mut resize_job) => {
                        let cache = self
                            .cache
                            .as_mut()
                            .ok_or_else(|| String::from("q4 cache missing during resize"))?;
                        if cache.step_resize_reclaim(st, resize_job)? {
                            cache.last_ce_sem = 0;
                            for (il, lg) in self.lgpus.iter_mut().enumerate() {
                                lg.has_gpu_cache = cache.has_layer(il);
                            }
                            self.stage = Q4UploadStage::Finish;
                        } else if resize_job.is_waiting_card_rpc() {
                            self.waiting_card_rpc = true;
                            return Ok(None);
                        }
                    }
                    Q4UploadStage::Finish => {
                        let eng = self.finish_engine(st, m)?;
                        self.stage = Q4UploadStage::PrewarmGraphs {
                            eng,
                            plan_idx: 0,
                            active: None,
                        };
                    }
                    Q4UploadStage::PrewarmGraphs {
                        ref mut eng,
                        ref mut plan_idx,
                        ref mut active,
                    } => {
                        const PREWARM_SPECS: [(usize, bool, HeadMode); 3] = [
                            (1, true, HeadMode::All),
                            (2, true, HeadMode::None),
                            (1, true, HeadMode::Last),
                        ];
                        let step_t0 = cpu::now_nanos();
                        let rem_budget = deadline.saturating_sub(step_t0).max(500_000);
                        if active.is_none() {
                            if (*plan_idx as usize) >= PREWARM_SPECS.len() {
                                let Q4UploadStage::PrewarmGraphs { mut eng, .. } =
                                    core::mem::replace(&mut self.stage, Q4UploadStage::Done)
                                else {
                                    unreachable!();
                                };
                                eng.prof.rebuilds = 0;
                                eng.upload_ms = (cpu::now_nanos() - self.t0) / 1_000_000;
                                kprintln!(
                                    "[nvgpu-qwen4] READY in {}ms: dense={} {} cached exp slots ({} MiB) dflash2={} ctx={} {}MiB VRAM used ({}MiB free)",
                                    eng.upload_ms,
                                    if self.cfg.dense_q4 { "Q4_0" } else { "Q8_0" },
                                    eng.cache.stats.total_slots,
                                    eng.cache.stats.total_mib,
                                    eng.dflash.is_some(),
                                    eng.max_seq_len,
                                    eng.vram_used_mib,
                                    st.vram_free_mib()
                                );
                                st.set_perf_boost(false);
                                self.boosted = false;
                                return Ok(Some(eng));
                            }
                            let (bt, cm, hm) = PREWARM_SPECS[*plan_idx as usize];
                            match eng.begin_select_graph(bt, cm, hm, false) {
                                GraphSelectOutcome::Ready(_) => {
                                    *plan_idx += 1;
                                }
                                GraphSelectOutcome::Building(gb) => {
                                    *active = Some(gb);
                                }
                            }
                        }
                        if let Some(gb) = active.as_mut()
                            && eng.step_graph_build(st, gb, step_t0, rem_budget)?.is_some()
                        {
                            *active = None;
                            *plan_idx += 1;
                        }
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
        let eng = Box::new(NvGpuQwen4 {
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
            active_draft: None,
            active_commit: None,
            pending_vram_resize: None,
            pending_reset: None,
            draining_compute_sem: None,
            draining_copy_sem: None,
            state_dirty: false,
            logged_cpu_workers: false,
        });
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
