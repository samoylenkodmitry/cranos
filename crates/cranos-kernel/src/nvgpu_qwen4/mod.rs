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

mod config;
mod forward;
mod graph;
mod kernels;
mod state;
mod upload;
mod vram;

pub use config::{
    BatchLogitsMode, ForwardStep, Qwen4ConfigUpdate, desired_cpu_workers, dflash_adaptive,
    effective_max_seq_len, get_config, set_config,
};
pub use forward::{
    CommitStep, DraftStep, begin_commit_batch, begin_draft_tokens, begin_forward_batch,
    step_commit_batch, step_draft_tokens, step_forward_batch,
};
pub use state::{
    abort_active_batch, detach_active_for_async_unload, dflash_max_draft, dflash_win_cap,
    has_dflash, has_draining_fences, has_pending_reset, is_active, poll_draining_fences, prof_line,
    qmd_prof_json, reconcile_shared_vram_budget, request_reset_state, reset_prof, status_line,
    step_reset_state, unload_active,
};
pub use upload::{Qwen4UploadJob, begin_upload};

pub(crate) use kernels::{
    DenseMat, DenseMmKernels, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE, push_mm_dense_qmd,
};
pub(crate) use state::clear_active_for_reupload;
pub(crate) use vram::{
    ChainBuilder, UploadStage, VramSlab, dense_aligned, f32_aligned, upload_dense_group,
    upload_dense_mat, upload_f32, wr32, wr64, wrf32,
};

#[expect(
    unused_imports,
    reason = "Qwen4 public API retained at crate::nvgpu_qwen4::*"
)]
pub use config::Qwen4ConfigSnapshot;
#[expect(
    unused_imports,
    reason = "Qwen4 crate-internal API retained at crate::nvgpu_qwen4::*"
)]
pub(crate) use forward::record_patch;
#[expect(
    unused_imports,
    reason = "Qwen4 public API retained at crate::nvgpu_qwen4::*"
)]
pub use forward::{
    commit_batch, draft_tokens, forward_batch, forward_prefill_chunked, forward_token,
};
