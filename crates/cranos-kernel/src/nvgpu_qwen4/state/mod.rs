mod budget;
mod engine;
mod jobs;
mod layout;
mod lifecycle;
mod mtp;
mod telemetry;

pub use budget::reconcile_shared_vram_budget;
pub(super) use budget::step_shared_vram_budget;
pub(super) use engine::{ACTIVE_FLAG, ACTIVE_Q4, LAST_RECONCILED_VENUS_CLIENTS, NvGpuQwen4};
pub(super) use jobs::{BatchSubStage, CommitSubStage, Qwen4BatchJob, Qwen4CommitJob};
pub(super) use layout::{ActAddrs, HcGpu, LayerGpu, LayerHandoff, MixerGpu, PleGpu, QsaPatch};
pub(crate) use lifecycle::clear_active_for_reupload;
pub(super) use lifecycle::step_reset_state_inner;
pub use lifecycle::{
    abort_active_batch, detach_active_for_async_unload, has_draining_fences, has_pending_reset,
    poll_draining_fences, request_reset_state, step_reset_state, unload_active,
};
pub(super) use mtp::MtpRuntime;
pub(super) use telemetry::Qwen4Prof;
pub use telemetry::{
    dflash_max_draft, dflash_win_cap, has_dflash, is_active, prof_line, qmd_prof_json, reset_prof,
    status_line,
};
