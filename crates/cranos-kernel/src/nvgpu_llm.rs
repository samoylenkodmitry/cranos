//! Bare-metal TU106M (RTX 2070) GPU inference engine for dense pure-`Q8_0` LLMs (`ZeroApp-2B`).
//!
//! Repacks GGML 34-byte `Q8_0` blocks on GPU during load into 32-byte-aligned `qs` (`[i8]`) +
//! `ds` (`[f16]`) so `matvec_q8_0_dp4a` runs 128-bit coalesced `v4.u32` loads and Turing
//! `dp4a.s32.s32` at ~97% of GDDR6 hardware bandwidth (~342 GB/s).
//!
//! Pre-builds the entire 42-layer transformer as a single hardware-chained `QMDV02_03` pipeline
//! (~550 QMDs in coherent sysmem). Each token launch patches only `tok`, `pos`, and `seq_len`,
//! writes one GPFIFO entry, rings the `NV_USERMODE` doorbell, and awaits one sysmem semaphore.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use core::task::Poll;
use cranos_llm::Model;
use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::{
    append_invalid_q8_len_err_into, append_vram_shortfall_err_into,
};
use cranos_runtime::nvgpu_host_hotpath::write_dense_llm_status_line_into;

mod forward;
pub use forward::Output;

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::{self, ComputeState, QmdV203, init_cbuf0_header};
use crate::nvgpu_kernels::{self, NvKernelBlob};
use crate::nvgpu_qwen4::{QMD_REL0_PAYLOAD_OFF, VramSlab};
use cranos_runtime::vram_layout::{
    DenseQmdPatchArgs, DenseTailPatchKind, KvCacheSizingRequest, plan_dense_qmd_patches,
    plan_remainder_kv_cache,
};

const SLOT_STRIDE: usize = 768; // 256B QMDV02_03 + 512B cbuf0 (both 256-byte aligned!)
const KV_ZERO_STEP_BYTES: usize = 8 << 20;
const REPACK_CHUNK_MAX_BYTES: usize = 4 << 20;

/// Incremental progress returned by [`GpuUploadJob::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadStep {
    Pending { done: usize, total: usize },
    Done(bool),
}

/// Unified incremental GPU weight uploader for both dense `Q8_0` and hybrid `Qwen4Exp` models.
pub enum GpuUploadJob {
    Dense(Box<DenseUploadJob>),
    Qwen4(Box<crate::nvgpu_qwen4::Qwen4UploadJob>),
}

impl GpuUploadJob {
    /// True while awaiting an asynchronous GPU-service `CardTake`/`CardGive` RPC reply.
    pub fn is_waiting_card_rpc(&self) -> bool {
        match self {
            Self::Dense(job) => job.is_waiting_card_rpc(),
            Self::Qwen4(job) => job.is_waiting_card_rpc(),
        }
    }

    /// Suppresses synchronous shared-card teardown in `Drop` when the caller hands cleanup
    /// to asynchronous `mem::begin_release_model_arena`.
    pub fn detach_for_async_reclaim(&mut self) {
        match self {
            Self::Dense(job) => job.detach_for_async_reclaim(),
            Self::Qwen4(job) => job.detach_for_async_reclaim(),
        }
    }

    pub fn step(&mut self, model: &Model<'_>, budget_ns: u64) -> Result<UploadStep, String> {
        match self {
            Self::Dense(job) => job.step(model, budget_ns),
            Self::Qwen4(job) => {
                let q4 = model
                    .qwen4exp()
                    .ok_or_else(|| String::from("qwen4exp model missing during upload"))?;
                job.step(q4, budget_ns)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Q8MatGpu {
    qs_va: u64,
    ds_va: u64,
}

struct NvGpuLlm {
    n_layers: usize,
    vocab_size: usize,
    max_seq_len: usize,
    upload_ms: u64,
    vram_used_mib: u64,
    // Pre-built hardware-chained QMD pipeline: CPU shadow in coherent sysmem, executed from VRAM
    // (fits inside TU106M's 4 MiB L2 cache so SM cbuf0 reads never cross PCIe).
    graph_sys: GpuSysBuf,
    graph_vram_va: u64,
    last_layer_down_slot: usize,
    output_norm_slot: usize,
    argmax_slot: usize,
    // Byte offsets within `graph_sys` for fast per-token patching.
    tok_patch_off: usize,
    rope_pos_offs: Vec<usize>,
    attn_seq_offs: Vec<usize>,
    // Track cached tail wiring so consecutive decode/prefill tokens only update 4-byte semaphore payload.
    tail_with_logits: bool,
    down_release_armed: bool,
    patch_copies: Vec<(u64, u64, usize)>,
    forward: forward::Forward,
    // Output buffers.
    logits_va: u64,
    argmax_sys: GpuSysBuf,
}

static GPU_LLM_ACTIVE: AtomicBool = AtomicBool::new(false);
static mut ACTIVE_LLM: Option<Box<NvGpuLlm>> = None;

pub fn is_active() -> bool {
    GPU_LLM_ACTIVE.load(Ordering::Acquire) || crate::nvgpu_qwen4::is_active()
}

pub fn status_line() -> String {
    if crate::nvgpu_qwen4::is_active() {
        return crate::nvgpu_qwen4::status_line();
    }
    if let Some(m) = unsafe { (*core::ptr::addr_of!(ACTIVE_LLM)).as_deref() } {
        let mut out = String::with_capacity(64);
        write_dense_llm_status_line_into(&mut out, m.n_layers, m.vram_used_mib, m.upload_ms);
        out
    } else {
        String::from("inactive")
    }
}

/// Arms an asynchronous, frame-budgeted GPU state reset without blocking Core 0.
pub fn request_reset_state() {
    if crate::nvgpu_qwen4::is_active() {
        crate::nvgpu_qwen4::request_reset_state();
    }
}

pub fn unload_active() {
    crate::nvgpu_qwen4::unload_active();
    GPU_LLM_ACTIVE.store(false, Ordering::Release);
    crate::vram_arbiter::set_active_kv_plan(None);
    let had = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).take().is_some() };
    if had {
        let _ = nvgpu_exec::with_compute(|st| {
            st.reset_model_arena();
            Ok(())
        });
        kprintln!("[nvgpu-llm] unloaded GPU model weights and reclaimed VRAM");
    }
}

/// Detaches any active GPU model handle without issuing blocking shared-card RPCs.
/// Native GSP defers reuse until its last fence completes. Shared-card teardown uses
/// asynchronous `mem::begin_release_model_arena` (`CardClose`).
pub fn detach_active_for_async_unload() {
    crate::nvgpu_qwen4::detach_active_for_async_unload();
    GPU_LLM_ACTIVE.store(false, Ordering::Release);
    crate::vram_arbiter::set_active_kv_plan(None);
    let had = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).take().is_some() };
    if had {
        if nvgpu_exec::is_compute_ready() {
            let _ = nvgpu_exec::with_compute(|st| {
                if st.is_native() {
                    st.reset_model_arena();
                }
                Ok(())
            });
            kprintln!("[nvgpu-llm] detached native GPU model weights");
        } else {
            kprintln!("[nvgpu-llm] detached shared GPU model weights for async teardown");
        }
    }
}

fn clear_active_for_reupload() {
    crate::nvgpu_qwen4::clear_active_for_reupload();
    GPU_LLM_ACTIVE.store(false, Ordering::Release);
    unsafe {
        let _ = (*core::ptr::addr_of_mut!(ACTIVE_LLM)).take();
    }
}

#[inline]
fn wr32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr64_le(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr_f32_le(buf: &mut [u8], off: usize, v: f32) {
    wr32_le(buf, off, v.to_bits());
}

#[inline]
fn align256(n: u64) -> u64 {
    (n + 255) & !255
}

#[inline]
fn f32_slab_bytes(len: usize) -> u64 {
    align256((len as u64) * 4)
}

#[inline]
fn q8_block_count(raw: &[u8]) -> Result<u64, String> {
    if !raw.len().is_multiple_of(34) {
        let mut msg = String::with_capacity(44);
        append_invalid_q8_len_err_into(raw.len(), &mut msg);
        return Err(msg);
    }
    Ok((raw.len() / 34) as u64)
}

#[inline]
fn q8_slab_bytes(raw: &[u8]) -> Result<u64, String> {
    let blocks = q8_block_count(raw)?;
    Ok(align256(blocks * 32) + align256(blocks * 2))
}

fn alloc_q8_in_slab(slab: &mut VramSlab, raw: &[u8]) -> Result<Q8MatGpu, String> {
    let blocks = q8_block_count(raw)?;
    let qs_va = slab.alloc(blocks * 32, 256)?;
    let ds_va = slab.alloc(blocks * 2, 256)?;
    Ok(Q8MatGpu { qs_va, ds_va })
}

#[allow(clippy::too_many_arguments)]
fn repack_q8_chunk(
    st: &mut ComputeState,
    raw_q8: &[u8],
    mat: Q8MatGpu,
    blk_done: usize,
    take_blks: usize,
    raw_stage_va: u64,
    arena_pa: u64,
    arena_cap: u64,
    arena_gpu_va: u64,
) -> Result<(), String> {
    let byte_start = blk_done * 34;
    let byte_len = take_blks * 34;
    let slice = &raw_q8[byte_start..byte_start + byte_len];
    let slice_pa = slice.as_ptr() as u64;
    if arena_gpu_va != 0
        && slice_pa >= arena_pa
        && slice_pa.saturating_add(byte_len as u64) <= arena_pa.saturating_add(arena_cap)
    {
        let src_va = arena_gpu_va + (slice_pa - arena_pa);
        st.dma_copy_sync(raw_stage_va, src_va, byte_len)?;
    } else {
        st.upload_bytes_to_vram(raw_stage_va, slice)?;
    }
    let mut p = [0u8; 28];
    wr64_le(&mut p, 0, raw_stage_va);
    wr64_le(&mut p, 8, mat.qs_va + (blk_done as u64) * 32);
    wr64_le(&mut p, 16, mat.ds_va + (blk_done as u64) * 2);
    wr32_le(&mut p, 24, take_blks as u32);
    let repack_prog = st.kernels.repack_q8_0;
    let dst_qs = mat.qs_va + (blk_done as u64) * 32;
    let dst_ds = mat.ds_va + (blk_done as u64) * 2;
    let res = st.launch_single_sync(
        &nvgpu_kernels::K_REPACK_Q8_0,
        repack_prog,
        (take_blks as u32).div_ceil(128),
        128,
        &p,
    );
    if res.is_err() {
        kprintln!(
            "[nvgpu-llm] repack_q8_0 fault args: raw_stage_va={:#x} dst_qs={:#x} dst_ds={:#x} arena_gpu_va={:#x} blk_done={} take_blks={} prog_va={:#x}",
            raw_stage_va,
            dst_qs,
            dst_ds,
            arena_gpu_va,
            blk_done,
            take_blks,
            repack_prog
        );
    }
    res
}

struct GraphBuilder<'a> {
    base_va: u64,
    sys: &'a GpuSysBuf,
    count: usize,
    cap: usize,
    pending_qmd: Option<(usize, QmdV203)>,
    err: Option<String>,
}

impl<'a> GraphBuilder<'a> {
    fn push(
        &mut self,
        kern: &NvKernelBlob,
        prog_va: u64,
        grid_x: u32,
        block_x: u32,
        params: &[u8],
    ) -> usize {
        let idx = self.count;
        assert!(idx < self.cap, "QMD graph capacity exceeded");
        self.count += 1;

        let slot_off = idx * SLOT_STRIDE;
        let qmd_va = self.base_va + slot_off as u64;
        let cbuf_va = qmd_va + 256;

        // Flush previous QMD once with `dependent` already linked (zero 256B RMWs during build).
        if let Some((prev_off, mut prev_qmd)) = self.pending_qmd.take() {
            prev_qmd.set_dependent(qmd_va);
            if self.err.is_none()
                && let Err(e) = self.sys.write_bytes(prev_off, &prev_qmd.bytes)
            {
                self.err = Some(e);
            }
        }

        let mut cbuf = [0u8; 512];
        init_cbuf0_header(&mut cbuf, grid_x, block_x);
        let poff = kern.param_off as usize;
        cbuf[poff..poff + params.len()].copy_from_slice(params);
        if self.err.is_none()
            && let Err(e) = self.sys.write_bytes(slot_off + 256, &cbuf)
        {
            self.err = Some(e);
        }

        let qmd = QmdV203::build_kernel(kern, prog_va, cbuf_va, grid_x, block_x);
        self.pending_qmd = Some((slot_off, qmd));
        idx
    }

    fn finish(mut self, tail_sem_va: u64) -> Result<usize, String> {
        if let Some((last_off, mut last_qmd)) = self.pending_qmd.take() {
            last_qmd.set_release0(tail_sem_va, 0);
            if self.err.is_none()
                && let Err(e) = self.sys.write_bytes(last_off, &last_qmd.bytes)
            {
                self.err = Some(e);
            }
        }
        match self.err {
            Some(e) => Err(e),
            None => Ok(self.count),
        }
    }

    fn param_byte_off(&self, slot: usize, param_rel_off: usize) -> usize {
        slot * SLOT_STRIDE + 256 + 0x160 + param_rel_off
    }
}

#[derive(Clone, Copy)]
struct LayerGpu {
    attn_norm: u64,
    q: Q8MatGpu,
    k: Q8MatGpu,
    v: Q8MatGpu,
    o: Q8MatGpu,
    ffn_norm: u64,
    gate: Q8MatGpu,
    up: Q8MatGpu,
    down: Q8MatGpu,
    kc: u64,
    vc: u64,
}

enum DenseStage {
    ResetArena,
    MapArena,
    AllocSlab {
        idx: u8,
        waiting: bool,
    },
    UploadBaseF32 {
        which: u8,
    },
    ZeroKv {
        off: usize,
    },
    UploadBase {
        which: u8,
        blk_done: usize,
    },
    UploadLayer {
        li: usize,
        which: u8,
        blk_done: usize,
    },
    BuildGraph,
    CloseWindow,
    Finished,
}

/// Stepped dense `Q8_0` weight uploader backed by 3 contiguous VRAM slabs and optional `ReadWindow` DMA.
pub struct DenseUploadJob {
    t0: u64,
    n_layers: usize,
    max_seq_len: usize,
    arena_pa: u64,
    arena_cap: u64,
    arena_gpu_va: u64,
    w_bytes: u64,
    kv_layer_bytes: u64,
    kv_total_bytes: usize,
    act_bytes: u64,
    raw_stage_va: u64,
    chunk_blocks: usize,
    w_slab: Option<VramSlab>,
    kv_slab_va: u64,
    tok_embd: Q8MatGpu,
    out_norm_va: u64,
    lm_head: Q8MatGpu,
    rope_cos_va: u64,
    rope_sin_va: u64,
    layers_gpu: Vec<LayerGpu>,
    x_va: u64,
    q_va: u64,
    k_va: u64,
    v_va: u64,
    aout_va: u64,
    gate_va: u64,
    up_va: u64,
    act_qs_va: u64,
    act_ds_va: u64,
    logits_va: u64,
    argmax_sys: Option<GpuSysBuf>,
    graph_sys: Option<GpuSysBuf>,
    graph_vram_va: u64,
    graph_bytes: usize,
    built_llm: Option<Box<NvGpuLlm>>,
    stage: DenseStage,
    waiting_card_rpc: bool,
    boosted: bool,
    allocated: bool,
    finished: bool,
    max_substep_us: u64,
    max_substep: &'static str,
}

impl DenseUploadJob {
    #[inline(never)]
    fn start(model: &Model<'_>) -> Result<Option<Box<Self>>, String> {
        let Some(view) = model.dense_q8_view() else {
            kprintln!(
                "[nvgpu-llm] '{}' ({}) is not pure-Q8_0 head_dim=128; staying on CPU",
                model.config.name,
                model.config.arch
            );
            return Ok(None);
        };
        let c = &model.config;
        let dim = c.embed_dim;
        let ffn = c.ffn_dim;
        let nh = c.n_heads;
        let nkvh = c.n_kv_heads;
        let hd = c.head_dim;
        let kv_dim = nkvh * hd;
        let vocab = c.vocab_size;
        let max_seq = c.max_seq_len;
        let n_layers = view.layers.len();
        let kv_layer_bytes = align256((max_seq * kv_dim * 2) as u64);
        let kv_total_bytes = (n_layers as u64) * 2 * kv_layer_bytes;

        let mut w_bytes = f32_slab_bytes(view.output_norm.len())
            + f32_slab_bytes(view.rope_cos.len())
            + f32_slab_bytes(view.rope_sin.len())
            + q8_slab_bytes(view.token_embd)?
            + q8_slab_bytes(view.output)?;
        for l in &view.layers {
            w_bytes += f32_slab_bytes(l.attn_norm.len())
                + f32_slab_bytes(l.ffn_norm.len())
                + q8_slab_bytes(l.attn_q)?
                + q8_slab_bytes(l.attn_k)?
                + q8_slab_bytes(l.attn_v)?
                + q8_slab_bytes(l.attn_output)?
                + q8_slab_bytes(l.ffn_gate)?
                + q8_slab_bytes(l.ffn_up)?
                + q8_slab_bytes(l.ffn_down)?;
        }
        w_bytes += 2 << 20;

        let max_act = dim.max(ffn);
        let total_slots = 1 + n_layers * 13 + 3;
        let graph_bytes = total_slots * SLOT_STRIDE;
        let act_bytes = align256((dim * 4) as u64)
            + align256((nh * hd * 4) as u64) * 2
            + align256((kv_dim * 4) as u64) * 2
            + align256((ffn * 4) as u64) * 2
            + align256(max_act as u64)
            + align256(((max_act / 32) * 4) as u64)
            + align256((vocab * 4) as u64)
            + align256(graph_bytes as u64)
            + (1 << 20);

        let (arena_pa, arena_cap) = if let Some(w) = mem::model_weights_window() {
            (w.hpa(), w.bytes())
        } else {
            let (p, cap) = mem::model_arena_cap_range();
            (p, cap as u64)
        };

        let zero_mat = Q8MatGpu { qs_va: 0, ds_va: 0 };
        Ok(Some(Box::new(Self {
            t0: cpu::now_nanos(),
            n_layers,
            max_seq_len: max_seq,
            arena_pa,
            arena_cap,
            arena_gpu_va: 0,
            w_bytes,
            kv_layer_bytes,
            kv_total_bytes: kv_total_bytes as usize,
            act_bytes,
            raw_stage_va: 0,
            chunk_blocks: 1,
            w_slab: None,
            kv_slab_va: 0,
            tok_embd: zero_mat,
            out_norm_va: 0,
            lm_head: zero_mat,
            rope_cos_va: 0,
            rope_sin_va: 0,
            layers_gpu: Vec::with_capacity(n_layers),
            x_va: 0,
            q_va: 0,
            k_va: 0,
            v_va: 0,
            aout_va: 0,
            gate_va: 0,
            up_va: 0,
            act_qs_va: 0,
            act_ds_va: 0,
            logits_va: 0,
            argmax_sys: None,
            graph_sys: None,
            graph_vram_va: 0,
            graph_bytes,
            built_llm: None,
            stage: DenseStage::ResetArena,
            waiting_card_rpc: false,
            boosted: false,
            allocated: false,
            finished: false,
            max_substep_us: 0,
            max_substep: "none",
        })))
    }

    /// True while waiting on an asynchronous GPU-service `CardTake`/`CardGive` RPC.
    pub fn is_waiting_card_rpc(&self) -> bool {
        self.waiting_card_rpc
    }

    pub fn progress(&self) -> (usize, usize) {
        let total = self.n_layers + 2;
        let done = match self.stage {
            DenseStage::ResetArena
            | DenseStage::MapArena
            | DenseStage::AllocSlab { .. }
            | DenseStage::UploadBaseF32 { .. }
            | DenseStage::ZeroKv { .. } => 0,
            DenseStage::UploadBase { .. } => 1,
            DenseStage::UploadLayer { li, .. } => 1 + li,
            DenseStage::BuildGraph | DenseStage::CloseWindow => self.n_layers + 1,
            DenseStage::Finished => total,
        };
        (done, total)
    }

    fn stage_label(&self) -> &'static str {
        match self.stage {
            DenseStage::ResetArena => "reset_arena",
            DenseStage::MapArena => "map_arena",
            DenseStage::AllocSlab { idx: 0, .. } => "alloc_raw_stage",
            DenseStage::AllocSlab { idx: 1, .. } => "alloc_w_slab",
            DenseStage::AllocSlab { idx: 2, .. } => "alloc_kv_slab",
            DenseStage::AllocSlab { idx: 3, .. } => "alloc_act_slab",
            DenseStage::AllocSlab { idx: 4, .. } => "alloc_argmax_sys",
            DenseStage::AllocSlab { .. } => "alloc_graph_sys",
            DenseStage::UploadBaseF32 { .. } => "upload_base_f32",
            DenseStage::ZeroKv { .. } => "zero_kv",
            DenseStage::UploadBase { .. } => "upload_base_q8",
            DenseStage::UploadLayer { .. } => "upload_layer",
            DenseStage::BuildGraph => "build_graph",
            DenseStage::CloseWindow => "close_window",
            DenseStage::Finished => "finished",
        }
    }

    fn note_substep(&mut self, label: &'static str, dt_ns: u64) {
        let us = dt_ns / 1_000;
        if us > self.max_substep_us {
            self.max_substep_us = us;
            self.max_substep = label;
        }
    }

    pub fn step(&mut self, model: &Model<'_>, budget_ns: u64) -> Result<UploadStep, String> {
        let view = model
            .dense_q8_view()
            .ok_or_else(|| String::from("dense Q8_0 view missing during upload"))?;
        self.waiting_card_rpc = false;
        let deadline = cpu::now_nanos().saturating_add(budget_ns.max(500_000));
        let res: Result<Option<Box<NvGpuLlm>>, String> = nvgpu_exec::with_compute(|st| {
            if self.boosted {
                st.set_perf_boost(true);
            }
            loop {
                let sub_label = self.stage_label();
                let sub_t0 = cpu::now_nanos();
                match self.stage {
                    DenseStage::Finished => return Ok(None),
                    DenseStage::ResetArena => {
                        if !st.step_reset_model_arena(true)? {
                            self.waiting_card_rpc = true;
                            self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                            return Ok(None);
                        }
                        let c = &model.config;
                        let kv_dim = c.n_kv_heads * c.head_dim;
                        let ui_budget = crate::vram_arbiter::current_ui_vram_budget();
                        let kv_plan = plan_remainder_kv_cache(KvCacheSizingRequest {
                            budget: ui_budget,
                            live_free_vram_bytes: st.vram_free_mib() << 20,
                            weights_bytes: self.w_bytes,
                            runtime_scratch_bytes: self.act_bytes,
                            headroom_bytes: 32 << 20,
                            kv_bytes_per_token: (self.n_layers as u64) * 2 * (kv_dim as u64) * 2,
                            pool_bytes_per_group: 0,
                            layer_align_overhead_bytes: (self.n_layers as u64) * 2 * 256,
                            requested_max_seq: c.max_seq_len,
                            min_seq: c.max_seq_len.clamp(1, 256),
                            align_tokens: if c.max_seq_len >= 64 { 64 } else { 1 },
                        });
                        let kv_plan = match kv_plan {
                            Ok(plan) => plan,
                            Err(_) => {
                                let need_mib =
                                    ((self.w_bytes + self.kv_total_bytes as u64 + self.act_bytes)
                                        >> 20)
                                        + 32;
                                let mut msg = String::with_capacity(80);
                                append_vram_shortfall_err_into(
                                    need_mib,
                                    st.vram_free_mib(),
                                    ui_budget.ui_reserve_mib(),
                                    &mut msg,
                                );
                                return Err(msg);
                            }
                        };
                        self.max_seq_len = kv_plan.effective_max_seq;
                        self.kv_layer_bytes = align256((self.max_seq_len * kv_dim * 2) as u64);
                        self.kv_total_bytes =
                            ((self.n_layers as u64) * 2 * self.kv_layer_bytes) as usize;
                        crate::vram_arbiter::set_active_kv_plan(Some(kv_plan));
                        if kv_plan.shrunk_from_requested {
                            kprintln!(
                                "[nvgpu-llm] remainder KV sizing shrunk context {} -> {} tokens (kv={}MiB inside remainder={}MiB, ui_reserve={}MiB)",
                                kv_plan.requested_max_seq,
                                kv_plan.effective_max_seq,
                                self.kv_total_bytes >> 20,
                                kv_plan.remainder_bytes >> 20,
                                ui_budget.ui_reserve_mib()
                            );
                        }
                        st.set_perf_boost(true);
                        self.boosted = true;
                        self.chunk_blocks =
                            (st.stage_bytes.min(REPACK_CHUNK_MAX_BYTES) / 34).max(1);
                        kprintln!(
                            "[nvgpu-llm] uploading '{}' ({}L dim={} ffn={} heads={}/{} vocab={} ctx={} weights={}MiB kv={}MiB ui_reserve={}MiB kv_budget={}MiB) to RTX 2070 GDDR6...",
                            c.name,
                            self.n_layers,
                            c.embed_dim,
                            c.ffn_dim,
                            c.n_heads,
                            c.n_kv_heads,
                            c.vocab_size,
                            self.max_seq_len,
                            self.w_bytes >> 20,
                            self.kv_total_bytes >> 20,
                            ui_budget.ui_reserve_mib(),
                            kv_plan.remainder_bytes >> 20
                        );
                        self.stage = DenseStage::MapArena;
                    }
                    DenseStage::MapArena => {
                        self.arena_gpu_va = if self.arena_pa != 0 && self.arena_cap > 0 {
                            if let Some(va) = st.weights_window_va(self.arena_pa, self.arena_cap) {
                                va
                            } else if st.is_native() {
                                match st.ensure_model_arena_ro(self.arena_pa, self.arena_cap) {
                                    Ok(va) => va,
                                    Err(e) => {
                                        kprintln!(
                                            "[nvgpu-llm] host arena map skipped ({}); using staged DMA",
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
                        self.stage = DenseStage::AllocSlab {
                            idx: 0,
                            waiting: false,
                        };
                    }
                    DenseStage::AllocSlab { idx, mut waiting } => {
                        let c = &model.config;
                        let dim = c.embed_dim;
                        let ffn = c.ffn_dim;
                        let nh = c.n_heads;
                        let nkvh = c.n_kv_heads;
                        let hd = c.head_dim;
                        let kv_dim = nkvh * hd;
                        let vocab = c.vocab_size;
                        let max_act = dim.max(ffn);
                        match idx {
                            0 => {
                                let sz = ((self.chunk_blocks * 34) as u64 + (2 << 20) - 1)
                                    & !((2 << 20) - 1);
                                let Some((va, _)) = st.step_vram_slab(&mut waiting, sz, 2 << 20)?
                                else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                self.allocated = true;
                                self.raw_stage_va = va;
                                self.stage = DenseStage::AllocSlab {
                                    idx: 1,
                                    waiting: false,
                                };
                            }
                            1 => {
                                let sz = (self.w_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                                let Some((va, _)) = st.step_vram_slab(&mut waiting, sz, 2 << 20)?
                                else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                self.w_slab = Some(VramSlab::from_base(va, sz));
                                self.stage = DenseStage::AllocSlab {
                                    idx: 2,
                                    waiting: false,
                                };
                            }
                            2 => {
                                let kv_alloc = ((self.kv_total_bytes as u64).max(4096) + (2 << 20)
                                    - 1)
                                    & !((2 << 20) - 1);
                                let Some((va, _)) =
                                    st.step_vram_slab(&mut waiting, kv_alloc, 2 << 20)?
                                else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                self.kv_slab_va = va;
                                self.stage = DenseStage::AllocSlab {
                                    idx: 3,
                                    waiting: false,
                                };
                            }
                            3 => {
                                let sz = (self.act_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                                let Some((va, _)) = st.step_vram_slab(&mut waiting, sz, 2 << 20)?
                                else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                let mut act_slab = VramSlab::from_base(va, sz);
                                self.x_va = act_slab.alloc((dim * 4) as u64, 256)?;
                                self.q_va = act_slab.alloc((nh * hd * 4) as u64, 256)?;
                                self.k_va = act_slab.alloc((kv_dim * 4) as u64, 256)?;
                                self.v_va = act_slab.alloc((kv_dim * 4) as u64, 256)?;
                                self.aout_va = act_slab.alloc((nh * hd * 4) as u64, 256)?;
                                self.gate_va = act_slab.alloc((ffn * 4) as u64, 256)?;
                                self.up_va = act_slab.alloc((ffn * 4) as u64, 256)?;
                                self.act_qs_va = act_slab.alloc(max_act as u64, 256)?;
                                self.act_ds_va =
                                    act_slab.alloc(((max_act / 32) * 4) as u64, 256)?;
                                self.logits_va = act_slab.alloc((vocab * 4) as u64, 256)?;
                                self.graph_vram_va =
                                    act_slab.alloc(self.graph_bytes as u64, 256)?;
                                self.stage = DenseStage::AllocSlab {
                                    idx: 4,
                                    waiting: false,
                                };
                            }
                            4 => {
                                let Some(buf) = st.step_sys_buf(&mut waiting, 4096, 4096)? else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                self.argmax_sys = Some(buf);
                                self.stage = DenseStage::AllocSlab {
                                    idx: 5,
                                    waiting: false,
                                };
                            }
                            _ => {
                                let Some(buf) =
                                    st.step_sys_buf(&mut waiting, self.graph_bytes as u64, 4096)?
                                else {
                                    self.stage = DenseStage::AllocSlab { idx, waiting };
                                    self.waiting_card_rpc = true;
                                    return Ok(None);
                                };
                                self.graph_sys = Some(buf);
                                st.flush_tlb();
                                let mut w_slab = self
                                    .w_slab
                                    .take()
                                    .ok_or_else(|| String::from("dense upload missing w_slab"))?;
                                self.tok_embd = alloc_q8_in_slab(&mut w_slab, view.token_embd)?;
                                self.out_norm_va =
                                    w_slab.alloc((view.output_norm.len() * 4) as u64, 256)?;
                                self.lm_head = alloc_q8_in_slab(&mut w_slab, view.output)?;
                                self.rope_cos_va =
                                    w_slab.alloc((view.rope_cos.len() * 4) as u64, 256)?;
                                self.rope_sin_va =
                                    w_slab.alloc((view.rope_sin.len() * 4) as u64, 256)?;
                                let mut layers_gpu = Vec::with_capacity(self.n_layers);
                                for (li, l) in view.layers.iter().enumerate() {
                                    let kv_base =
                                        self.kv_slab_va + (li as u64) * 2 * self.kv_layer_bytes;
                                    layers_gpu.push(LayerGpu {
                                        attn_norm: w_slab
                                            .alloc((l.attn_norm.len() * 4) as u64, 256)?,
                                        q: alloc_q8_in_slab(&mut w_slab, l.attn_q)?,
                                        k: alloc_q8_in_slab(&mut w_slab, l.attn_k)?,
                                        v: alloc_q8_in_slab(&mut w_slab, l.attn_v)?,
                                        o: alloc_q8_in_slab(&mut w_slab, l.attn_output)?,
                                        ffn_norm: w_slab
                                            .alloc((l.ffn_norm.len() * 4) as u64, 256)?,
                                        gate: alloc_q8_in_slab(&mut w_slab, l.ffn_gate)?,
                                        up: alloc_q8_in_slab(&mut w_slab, l.ffn_up)?,
                                        down: alloc_q8_in_slab(&mut w_slab, l.ffn_down)?,
                                        kc: kv_base,
                                        vc: kv_base + self.kv_layer_bytes,
                                    });
                                }
                                self.layers_gpu = layers_gpu;
                                self.stage = DenseStage::UploadBaseF32 { which: 0 };
                            }
                        }
                    }
                    DenseStage::UploadBaseF32 { which } => {
                        let (dst_va, data): (u64, &[f32]) = match which {
                            0 => (self.out_norm_va, view.output_norm),
                            1 => (self.rope_cos_va, view.rope_cos),
                            _ => (self.rope_sin_va, view.rope_sin),
                        };
                        let bytes = unsafe {
                            core::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
                        };
                        st.upload_bytes_to_vram(dst_va, bytes)?;
                        self.stage = if which < 2 {
                            DenseStage::UploadBaseF32 { which: which + 1 }
                        } else {
                            DenseStage::ZeroKv { off: 0 }
                        };
                    }
                    DenseStage::ZeroKv { mut off } => {
                        if off >= self.kv_total_bytes {
                            self.stage = DenseStage::UploadBase {
                                which: 0,
                                blk_done: 0,
                            };
                        } else {
                            let take = (self.kv_total_bytes - off).min(KV_ZERO_STEP_BYTES);
                            st.zero_vram_range(self.kv_slab_va + off as u64, take)?;
                            off += take;
                            self.stage = if off >= self.kv_total_bytes {
                                DenseStage::UploadBase {
                                    which: 0,
                                    blk_done: 0,
                                }
                            } else {
                                DenseStage::ZeroKv { off }
                            };
                        }
                    }
                    DenseStage::UploadBase {
                        which,
                        mut blk_done,
                    } => {
                        let (raw, mat) = match which {
                            0 => (view.token_embd, self.tok_embd),
                            _ => (view.output, self.lm_head),
                        };
                        let total_blks = raw.len() / 34;
                        if blk_done < total_blks {
                            let take = (total_blks - blk_done).min(self.chunk_blocks);
                            repack_q8_chunk(
                                st,
                                raw,
                                mat,
                                blk_done,
                                take,
                                self.raw_stage_va,
                                self.arena_pa,
                                self.arena_cap,
                                self.arena_gpu_va,
                            )?;
                            blk_done += take;
                        }
                        if blk_done >= total_blks {
                            self.stage = if which == 0 {
                                DenseStage::UploadBase {
                                    which: 1,
                                    blk_done: 0,
                                }
                            } else {
                                DenseStage::UploadLayer {
                                    li: 0,
                                    which: 0,
                                    blk_done: 0,
                                }
                            };
                        } else {
                            self.stage = DenseStage::UploadBase { which, blk_done };
                        }
                    }
                    DenseStage::UploadLayer {
                        li,
                        which,
                        mut blk_done,
                    } => {
                        if li >= self.n_layers {
                            self.stage = DenseStage::BuildGraph;
                        } else {
                            let l = &view.layers[li];
                            let lg = self.layers_gpu[li];
                            if which == 0 && blk_done == 0 {
                                let an = unsafe {
                                    core::slice::from_raw_parts(
                                        l.attn_norm.as_ptr() as *const u8,
                                        l.attn_norm.len() * 4,
                                    )
                                };
                                st.upload_bytes_to_vram(lg.attn_norm, an)?;
                                let fnm = unsafe {
                                    core::slice::from_raw_parts(
                                        l.ffn_norm.as_ptr() as *const u8,
                                        l.ffn_norm.len() * 4,
                                    )
                                };
                                st.upload_bytes_to_vram(lg.ffn_norm, fnm)?;
                            }
                            let (raw, mat) = match which {
                                0 => (l.attn_q, lg.q),
                                1 => (l.attn_k, lg.k),
                                2 => (l.attn_v, lg.v),
                                3 => (l.attn_output, lg.o),
                                4 => (l.ffn_gate, lg.gate),
                                5 => (l.ffn_up, lg.up),
                                _ => (l.ffn_down, lg.down),
                            };
                            let total_blks = raw.len() / 34;
                            if blk_done < total_blks {
                                let take = (total_blks - blk_done).min(self.chunk_blocks);
                                repack_q8_chunk(
                                    st,
                                    raw,
                                    mat,
                                    blk_done,
                                    take,
                                    self.raw_stage_va,
                                    self.arena_pa,
                                    self.arena_cap,
                                    self.arena_gpu_va,
                                )?;
                                blk_done += take;
                            }
                            if blk_done >= total_blks {
                                self.stage = if which < 6 {
                                    DenseStage::UploadLayer {
                                        li,
                                        which: which + 1,
                                        blk_done: 0,
                                    }
                                } else if li + 1 < self.n_layers {
                                    DenseStage::UploadLayer {
                                        li: li + 1,
                                        which: 0,
                                        blk_done: 0,
                                    }
                                } else {
                                    DenseStage::BuildGraph
                                };
                            } else {
                                self.stage = DenseStage::UploadLayer {
                                    li,
                                    which,
                                    blk_done,
                                };
                            }
                        }
                    }
                    DenseStage::BuildGraph => {
                        let llm = self.finish_graph(st, model)?;
                        self.built_llm = Some(llm);
                        self.stage = DenseStage::CloseWindow;
                    }
                    DenseStage::CloseWindow => {
                        if !st.step_close_weights_window()? {
                            self.waiting_card_rpc = true;
                            self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                            return Ok(None);
                        }
                        st.set_perf_boost(false);
                        self.boosted = false;
                        self.stage = DenseStage::Finished;
                        let mut llm = self
                            .built_llm
                            .take()
                            .ok_or_else(|| String::from("dense upload missing built_llm"))?;
                        llm.upload_ms = (cpu::now_nanos() - self.t0) / 1_000_000;
                        let vram_used_mib = st.vram_used_mib();
                        llm.vram_used_mib = vram_used_mib;
                        kprintln!(
                            "[nvgpu-llm] READY on RTX 2070 in {} ms ({} MiB VRAM used, {} MiB free, max_substep={}us:{})",
                            llm.upload_ms,
                            vram_used_mib,
                            st.vram_free_mib(),
                            self.max_substep_us,
                            self.max_substep,
                        );
                        self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                        return Ok(Some(llm));
                    }
                }
                self.note_substep(sub_label, cpu::now_nanos().saturating_sub(sub_t0));
                if cpu::now_nanos() >= deadline {
                    return Ok(None);
                }
            }
        });
        match res {
            Ok(Some(llm)) => {
                self.finished = true;
                unsafe {
                    ACTIVE_LLM = Some(llm);
                }
                GPU_LLM_ACTIVE.store(true, Ordering::Release);
                Ok(UploadStep::Done(true))
            }
            Ok(None) => {
                if matches!(self.stage, DenseStage::Finished) {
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
    fn finish_graph(
        &mut self,
        st: &mut ComputeState,
        model: &Model<'_>,
    ) -> Result<Box<NvGpuLlm>, String> {
        let c = &model.config;
        let dim = c.embed_dim;
        let ffn = c.ffn_dim;
        let nh = c.n_heads;
        let nkvh = c.n_kv_heads;
        let hd = c.head_dim;
        let kv_dim = nkvh * hd;
        let vocab = c.vocab_size;
        let max_seq = self.max_seq_len;
        let n_layers = self.n_layers;
        let nb_dim = (dim / 32) as u32;
        let nb_ffn = (ffn / 32) as u32;
        let total_slots = 1 + n_layers * 13 + 3;

        let graph_sys = self
            .graph_sys
            .take()
            .ok_or_else(|| String::from("dense upload missing graph_sys"))?;
        let argmax_sys = self
            .argmax_sys
            .take()
            .ok_or_else(|| String::from("dense upload missing argmax_sys"))?;
        let argmax_sys_va = argmax_sys.gpu_va();

        let ks = st.kernels;
        let mut gb = GraphBuilder {
            base_va: self.graph_vram_va,
            sys: &graph_sys,
            count: 0,
            cap: total_slots,
            pending_qmd: None,
            err: None,
        };

        let mut ep = [0u8; 32];
        wr64_le(&mut ep, 0, self.tok_embd.qs_va);
        wr64_le(&mut ep, 8, self.tok_embd.ds_va);
        wr64_le(&mut ep, 16, self.x_va);
        wr32_le(&mut ep, 24, 0);
        wr32_le(&mut ep, 28, dim as u32);
        let emb_slot = gb.push(
            &nvgpu_kernels::K_EMBED_Q8_0_F32,
            ks.embed_q8_0_f32,
            (dim as u32).div_ceil(128),
            128,
            &ep,
        );
        let tok_patch_off = gb.param_byte_off(emb_slot, 24);

        let mut rope_pos_offs = Vec::with_capacity(n_layers);
        let mut attn_seq_offs = Vec::with_capacity(n_layers);
        let mut last_layer_down_slot = 0usize;

        let attn_scale = 1.0f32 / (128.0f32).sqrt_approx();
        let rope_pairs = ((nh + nkvh) * (hd / 2)) as u32;
        let rope_neox = if c.rope_neox { 1u32 } else { 0u32 };
        let act_qs_va = self.act_qs_va;
        let act_ds_va = self.act_ds_va;

        let push_mv = |gb: &mut GraphBuilder,
                       m: Q8MatGpu,
                       out_va: u64,
                       rows: usize,
                       nb: u32,
                       add_res: u32|
         -> usize {
            let mut mp = [0u8; 52];
            wr64_le(&mut mp, 0, m.qs_va);
            wr64_le(&mut mp, 8, m.ds_va);
            wr64_le(&mut mp, 16, act_qs_va);
            wr64_le(&mut mp, 24, act_ds_va);
            wr64_le(&mut mp, 32, out_va);
            wr32_le(&mut mp, 40, rows as u32);
            wr32_le(&mut mp, 44, nb);
            wr32_le(&mut mp, 48, add_res);
            gb.push(
                &nvgpu_kernels::K_MATVEC_Q8_0_DP4A,
                ks.matvec_q8_0_dp4a,
                (rows as u32).div_ceil(4),
                128,
                &mp,
            )
        };

        for lg in &self.layers_gpu {
            let mut rp = [0u8; 40];
            wr64_le(&mut rp, 0, self.x_va);
            wr64_le(&mut rp, 8, lg.attn_norm);
            wr64_le(&mut rp, 16, act_qs_va);
            wr64_le(&mut rp, 24, act_ds_va);
            wr32_le(&mut rp, 32, dim as u32);
            wr_f32_le(&mut rp, 36, c.rms_norm_eps);
            gb.push(
                &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0,
                ks.rms_norm_quant_q8_0,
                1,
                256,
                &rp,
            );

            push_mv(&mut gb, lg.q, self.q_va, nh * hd, nb_dim, 0);
            push_mv(&mut gb, lg.k, self.k_va, kv_dim, nb_dim, 0);
            push_mv(&mut gb, lg.v, self.v_va, kv_dim, nb_dim, 0);

            let mut kp = [0u8; 76];
            wr64_le(&mut kp, 0, self.q_va);
            wr64_le(&mut kp, 8, self.k_va);
            wr64_le(&mut kp, 16, self.v_va);
            wr64_le(&mut kp, 24, lg.kc);
            wr64_le(&mut kp, 32, lg.vc);
            wr64_le(&mut kp, 40, self.rope_cos_va);
            wr64_le(&mut kp, 48, self.rope_sin_va);
            wr32_le(&mut kp, 56, nh as u32);
            wr32_le(&mut kp, 60, nkvh as u32);
            wr32_le(&mut kp, 64, hd as u32);
            wr32_le(&mut kp, 68, 0);
            wr32_le(&mut kp, 72, rope_neox);
            let rs = gb.push(
                &nvgpu_kernels::K_ROPE_KV_STORE_F16,
                ks.rope_kv_store_f16,
                rope_pairs.div_ceil(128),
                128,
                &kp,
            );
            rope_pos_offs.push(gb.param_byte_off(rs, 68));

            let mut ap = [0u8; 48];
            wr64_le(&mut ap, 0, self.q_va);
            wr64_le(&mut ap, 8, lg.kc);
            wr64_le(&mut ap, 16, lg.vc);
            wr64_le(&mut ap, 24, self.aout_va);
            wr32_le(&mut ap, 32, (nh / nkvh) as u32);
            wr32_le(&mut ap, 36, kv_dim as u32);
            wr32_le(&mut ap, 40, 1);
            wr_f32_le(&mut ap, 44, attn_scale);
            let aslot = gb.push(
                &nvgpu_kernels::K_GQA_ATTN_F16_HD128,
                ks.gqa_attn_f16_hd128,
                nh as u32,
                1024,
                &ap,
            );
            attn_seq_offs.push(gb.param_byte_off(aslot, 40));

            let mut qp = [0u8; 28];
            wr64_le(&mut qp, 0, self.aout_va);
            wr64_le(&mut qp, 8, act_qs_va);
            wr64_le(&mut qp, 16, act_ds_va);
            wr32_le(&mut qp, 24, ((nh * hd) / 32) as u32);
            gb.push(
                &nvgpu_kernels::K_QUANT_F32_TO_Q8_0,
                ks.quant_f32_to_q8_0,
                (((nh * hd) / 32) as u32).div_ceil(4),
                128,
                &qp,
            );

            push_mv(&mut gb, lg.o, self.x_va, dim, ((nh * hd) / 32) as u32, 1);

            wr64_le(&mut rp, 8, lg.ffn_norm);
            gb.push(
                &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0,
                ks.rms_norm_quant_q8_0,
                1,
                256,
                &rp,
            );

            push_mv(&mut gb, lg.gate, self.gate_va, ffn, nb_dim, 0);
            push_mv(&mut gb, lg.up, self.up_va, ffn, nb_dim, 0);

            let mut sp = [0u8; 36];
            wr64_le(&mut sp, 0, self.gate_va);
            wr64_le(&mut sp, 8, self.up_va);
            wr64_le(&mut sp, 16, act_qs_va);
            wr64_le(&mut sp, 24, act_ds_va);
            wr32_le(&mut sp, 32, nb_ffn);
            gb.push(
                &nvgpu_kernels::K_SWIGLU_QUANT_Q8_0,
                ks.swiglu_quant_q8_0,
                nb_ffn.div_ceil(4),
                128,
                &sp,
            );

            last_layer_down_slot = push_mv(&mut gb, lg.down, self.x_va, dim, nb_ffn, 1);
        }

        let mut onp = [0u8; 40];
        wr64_le(&mut onp, 0, self.x_va);
        wr64_le(&mut onp, 8, self.out_norm_va);
        wr64_le(&mut onp, 16, act_qs_va);
        wr64_le(&mut onp, 24, act_ds_va);
        wr32_le(&mut onp, 32, dim as u32);
        wr_f32_le(&mut onp, 36, c.rms_norm_eps);
        let output_norm_slot = gb.push(
            &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0,
            ks.rms_norm_quant_q8_0,
            1,
            256,
            &onp,
        );
        push_mv(&mut gb, self.lm_head, self.logits_va, vocab, nb_dim, 0);

        let mut amp = [0u8; 20];
        wr64_le(&mut amp, 0, self.logits_va);
        wr64_le(&mut amp, 8, argmax_sys_va);
        wr32_le(&mut amp, 16, vocab as u32);
        let argmax_slot = gb.push(&nvgpu_kernels::K_ARGMAX_F32, ks.argmax_f32, 1, 256, &amp);
        let qmd_count = gb.finish(st.model_sem_va())?;

        graph_sys.flush(0, self.graph_bytes);
        st.dma_copy_sync(self.graph_vram_va, graph_sys.gpu_va(), self.graph_bytes)?;
        let upload_ms = (cpu::now_nanos() - self.t0) / 1_000_000;
        let vram_used_mib = st.vram_used_mib();
        kprintln!(
            "[nvgpu-llm] built {} chained QMDs in VRAM ({} ms so far)",
            qmd_count,
            upload_ms,
        );

        Ok(Box::new(NvGpuLlm {
            n_layers,
            vocab_size: vocab,
            max_seq_len: max_seq,
            upload_ms,
            vram_used_mib,
            graph_sys,
            graph_vram_va: self.graph_vram_va,
            last_layer_down_slot,
            output_norm_slot,
            argmax_slot,
            tok_patch_off,
            rope_pos_offs,
            attn_seq_offs,
            tail_with_logits: true,
            down_release_armed: false,
            patch_copies: Vec::with_capacity(n_layers * 2 + 4),
            forward: forward::Forward::default(),
            logits_va: self.logits_va,
            argmax_sys,
        }))
    }
}

impl DenseUploadJob {
    /// Suppresses synchronous `close_weights_window` / `reset_model_arena` in `Drop` when
    /// shared-card teardown is handed to asynchronous `mem::begin_release_model_arena`.
    pub fn detach_for_async_reclaim(&mut self) {
        self.allocated = false;
    }
}

impl Drop for DenseUploadJob {
    fn drop(&mut self) {
        if self.boosted && !self.finished {
            nvgpu_exec::set_compute_boost(false);
        }
        if self.allocated && !self.finished {
            let _ = nvgpu_exec::with_compute(|st| {
                st.close_weights_window();
                st.reset_model_arena();
                Ok(())
            });
        }
    }
}

/// Begins an incremental GPU weight upload for `model`, returning `Ok(None)` when GPU compute
/// is unavailable or the model architecture/quantization stays on CPU.
pub fn begin_upload(model: &Model<'_>) -> Result<Option<GpuUploadJob>, String> {
    clear_active_for_reupload();
    if !nvgpu_exec::is_llm_compute_ready() {
        return Ok(None);
    }
    if let Some(q4) = model.qwen4exp() {
        return Ok(crate::nvgpu_qwen4::begin_upload(q4)?.map(GpuUploadJob::Qwen4));
    }
    Ok(DenseUploadJob::start(model)?.map(GpuUploadJob::Dense))
}

/// Uploads and compiles the hardware-chained QMD graph for a supported GPU model synchronously.
pub fn try_load_model(model: &Model<'_>) -> Result<bool, String> {
    let Some(mut job) = begin_upload(model)? else {
        return Ok(false);
    };
    loop {
        match job.step(model, 50_000_000)? {
            UploadStep::Pending { .. } => {
                if job.is_waiting_card_rpc() {
                    crate::tools::tick_gpu_service_once();
                }
                crate::fb::pump_live_mid_inference();
            }
            UploadStep::Done(ok) => return Ok(ok),
        }
    }
}

trait SqrtApprox {
    fn sqrt_approx(self) -> f32;
}

impl SqrtApprox for f32 {
    fn sqrt_approx(self) -> f32 {
        // Exact IEEE sqrt for head_dim=128 without libm.
        let mut x = self * 0.5;
        for _ in 0..8 {
            x = 0.5 * (x + self / x);
        }
        x
    }
}

/// Submit a dense token. The session keeps the prompt cursor and KV position
/// unchanged until the desktop observes the fence in a later pass.
pub fn begin_token(token: u32, pos: usize, output: Output) -> Result<(), String> {
    let compute_logits = output != Output::Skip;
    let llm = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).as_deref_mut() }
        .ok_or_else(|| String::from("GPU LLM not loaded"))?;
    if llm.forward.pending() {
        return Err(String::from("dense GPU token already in flight"));
    }
    if pos >= llm.max_seq_len {
        return Err(String::from("GPU KV cache context limit reached"));
    }
    let tok = token.min((llm.vocab_size - 1) as u32);
    let pos_u32 = pos as u32;
    let seq_u32 = (pos + 1) as u32;

    // Patch only `tok`, `pos` (xN), `seq_len` (xN), and 4-byte semaphore payload in the sysmem
    // shadow, then batch-DMA only the patched spans (~344 B instead of 425 KiB) into VRAM/L2.
    llm.graph_sys.write_u32(llm.tok_patch_off, tok)?;
    for &off in &llm.rope_pos_offs {
        llm.graph_sys.write_u32(off, pos_u32)?;
    }
    for &off in &llm.attn_seq_offs {
        llm.graph_sys.write_u32(off, seq_u32)?;
    }

    let t0 = cpu::now_nanos();
    nvgpu_exec::with_compute(|st| {
        let (sem_va, target) = st.peek_next_model_sem();
        let down_off = llm.last_layer_down_slot * SLOT_STRIDE;
        let argmax_off = llm.argmax_slot * SLOT_STRIDE;
        let out_norm_va = llm.graph_vram_va + (llm.output_norm_slot * SLOT_STRIDE) as u64;

        let patch_args = DenseQmdPatchArgs {
            graph_vram_va: llm.graph_vram_va,
            graph_sys_va: llm.graph_sys.gpu_va(),
            tok_patch_off: llm.tok_patch_off,
            rope_pos_offs: &llm.rope_pos_offs,
            attn_seq_offs: &llm.attn_seq_offs,
            down_off,
            argmax_off,
            rel0_payload_off: QMD_REL0_PAYLOAD_OFF,
        };
        let patch_plan = plan_dense_qmd_patches(
            &patch_args,
            compute_logits,
            llm.tail_with_logits,
            llm.down_release_armed,
            &mut llm.patch_copies,
        );
        match patch_plan.kind {
            DenseTailPatchKind::PatchArgmaxSemOnly => {
                llm.graph_sys
                    .write_u32(argmax_off + QMD_REL0_PAYLOAD_OFF, target)?;
            }
            DenseTailPatchKind::WireLogitsAndArgmaxSem => {
                llm.graph_sys.patch_qmd(down_off, |q| {
                    q.clear_release0();
                    q.set_dependent(out_norm_va);
                })?;
                llm.graph_sys
                    .write_u32(argmax_off + QMD_REL0_PAYLOAD_OFF, target)?;
            }
            DenseTailPatchKind::WireNoLogitsDownSem => {
                llm.graph_sys.patch_qmd(down_off, |q| {
                    q.clear_dependent();
                    q.set_release0(sem_va, target);
                })?;
            }
            DenseTailPatchKind::PatchDownSemOnly => {
                llm.graph_sys
                    .write_u32(down_off + QMD_REL0_PAYLOAD_OFF, target)?;
            }
        }

        if st.is_shared_card() {
            llm.graph_sys.flush(0, 4);
        } else {
            let sys_base = llm.graph_sys.gpu_va();
            for &(_, src_va, len) in &llm.patch_copies {
                llm.graph_sys.flush((src_va - sys_base) as usize, len);
            }
        }
        let copy_sem = st.dma_copy_batch_async(&llm.patch_copies)?;
        llm.tail_with_logits = patch_plan.next_tail_with_logits;
        llm.down_release_armed = patch_plan.next_down_release_armed;
        // Brief 250 us fast-path spin launches compute in the same desktop pass when the copy
        // engine is warm; if the card is waking or busy with Venus frames, yield immediately.
        let now_after_dma = cpu::now_nanos();
        let dma_deadline = now_after_dma.saturating_add(4_000_000_000);
        let fast_spin_until = now_after_dma.saturating_add(250_000);
        loop {
            if st.poll_copy_sem_with_deadline(copy_sem, dma_deadline, "llm_patch_dma")? {
                let (_, committed) = st.next_model_sem();
                debug_assert_eq!(committed, target);
                return llm
                    .forward
                    .submit(committed, t0, cpu::now_nanos(), output, |deadline| {
                        st.submit_model_chain(llm.graph_vram_va, committed, deadline, "llm_token")
                    });
            }
            if cpu::now_nanos() >= fast_spin_until {
                llm.forward
                    .submit_dma(copy_sem, target, t0, now_after_dma, output);
                return Ok(());
            }
            core::hint::spin_loop();
        }
    })
}

pub fn token_pending() -> bool {
    unsafe { (*core::ptr::addr_of!(ACTIVE_LLM)).as_deref() }
        .is_some_and(|llm| llm.forward.pending())
}

pub fn cancel_token() {
    if let Some(llm) = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).as_deref_mut() } {
        llm.forward.cancel();
    }
}

/// Poll one fence per pass. Only a completed sampling step reads back full logits.
pub fn poll_token(logits: &mut [f32]) -> Result<Poll<Option<u32>>, String> {
    let llm = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).as_deref_mut() }
        .filter(|llm| llm.forward.pending())
        .ok_or_else(|| String::from("no dense GPU token in flight"))?;
    let done = llm.forward.poll_with_dma(
        cpu::now_nanos(),
        |copy_sem, deadline| {
            nvgpu_exec::with_compute(|st| {
                st.poll_copy_sem_with_deadline(copy_sem, deadline, "llm_patch_dma")
            })
        },
        |target, deadline| {
            nvgpu_exec::with_compute(|st| {
                let (_, committed) = st.next_model_sem();
                debug_assert_eq!(committed, target);
                st.submit_model_chain(llm.graph_vram_va, committed, deadline, "llm_token")
            })
        },
        |target, deadline| {
            nvgpu_exec::with_compute(|st| st.poll_model_sem(target, deadline, "llm_token"))
        },
        |output| {
            let greedy = llm.argmax_sys.read_u32(0)?;
            if output == Output::Logits {
                let n = logits.len().min(llm.vocab_size);
                // SAFETY: the destination covers exactly n initialized f32 values.
                let dst =
                    unsafe { core::slice::from_raw_parts_mut(logits.as_mut_ptr().cast(), n * 4) };
                nvgpu_exec::with_compute(|st| st.download_bytes_from_vram(llm.logits_va, dst))?;
            }
            Ok::<_, String>(greedy)
        },
    )?;
    let Poll::Ready((start, greedy)) = done else {
        return Ok(Poll::Pending);
    };
    crate::vram_arbiter::record_inference_chunk(1, cpu::now_nanos().saturating_sub(start) / 1_000);
    Ok(Poll::Ready(greedy))
}
