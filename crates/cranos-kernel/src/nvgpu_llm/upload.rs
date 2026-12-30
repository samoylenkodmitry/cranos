use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::Model;

use super::repack::{align256, f32_slab_bytes, q8_slab_bytes};
use super::{LayerGpu, NvGpuLlm, Q8MatGpu, SLOT_STRIDE, clear_active_for_reupload};
use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec;
use crate::nvgpu_qwen4::VramSlab;

use cranos_runtime::vram_layout::{VRAM_ZERO_BATCH_COPIES, VRAM_ZERO_SEED_BYTES};

pub(super) const KV_ZERO_STEP_BYTES: usize = VRAM_ZERO_SEED_BYTES * VRAM_ZERO_BATCH_COPIES;
pub(super) const REPACK_CHUNK_MAX_BYTES: usize = 4 << 20;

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

pub(super) enum DenseStage {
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
    pub(super) t0: u64,
    pub(super) n_layers: usize,
    pub(super) max_seq_len: usize,
    pub(super) arena_pa: u64,
    pub(super) arena_cap: u64,
    pub(super) arena_gpu_va: u64,
    pub(super) w_bytes: u64,
    pub(super) kv_layer_bytes: u64,
    pub(super) kv_total_bytes: usize,
    pub(super) act_bytes: u64,
    pub(super) raw_stage_va: u64,
    pub(super) chunk_blocks: usize,
    pub(super) w_slab: Option<VramSlab>,
    pub(super) kv_slab_va: u64,
    pub(super) tok_embd: Q8MatGpu,
    pub(super) out_norm_va: u64,
    pub(super) lm_head: Q8MatGpu,
    pub(super) rope_cos_va: u64,
    pub(super) rope_sin_va: u64,
    pub(super) layers_gpu: Vec<LayerGpu>,
    pub(super) x_va: u64,
    pub(super) q_va: u64,
    pub(super) k_va: u64,
    pub(super) v_va: u64,
    pub(super) aout_va: u64,
    pub(super) gate_va: u64,
    pub(super) up_va: u64,
    pub(super) act_qs_va: u64,
    pub(super) act_ds_va: u64,
    pub(super) logits_va: u64,
    pub(super) argmax_sys: Option<GpuSysBuf>,
    pub(super) graph_sys: Option<GpuSysBuf>,
    pub(super) graph_vram_va: u64,
    pub(super) graph_bytes: usize,
    pub(super) built_llm: Option<Box<NvGpuLlm>>,
    pub(super) stage: DenseStage,
    pub(super) waiting_card_rpc: bool,
    pub(super) boosted: bool,
    pub(super) allocated: bool,
    pub(super) finished: bool,
    pub(super) max_substep_us: u64,
    pub(super) max_substep: &'static str,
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

    pub(super) fn stage_label(&self) -> &'static str {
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

    pub(super) fn note_substep(&mut self, label: &'static str, dt_ns: u64) {
        let us = dt_ns / 1_000;
        if us > self.max_substep_us {
            self.max_substep_us = us;
            self.max_substep = label;
        }
    }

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
