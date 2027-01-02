use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cell::UnsafeCell;

use cranos_llm::{InferenceState, LogitsMode, Model};
use cranos_runtime::llm_worker::{TeamBarrier, TeamMailbox};

/// CPU forward-pass operation dispatched to an off-BSP worker team.
pub enum CpuJobOp {
    PrefillBatch { tokens: Vec<u32>, mode: LogitsMode },
    ForwardToken { token: u32, compute_logits: bool },
    VerifyBatch { tokens: Vec<u32> },
}

pub(super) struct JobSlot {
    pub(super) state: Option<Box<InferenceState>>,
    pub(super) op: Option<CpuJobOp>,
    pub(super) result: Option<Result<(), &'static str>>,
}

pub(super) struct TeamPayload {
    pub(super) model: *const Model<'static>,
    pub(super) workers: usize,
    pub(super) mailbox: TeamMailbox,
    pub(super) slot: UnsafeCell<JobSlot>,
}

// SAFETY: `model` points to `LlmSession`'s heap-pinned `Model<'static>` which outlives
// `LlmCpuTeam` (enforced by `LlmSession::drop` joining any live/shutting-down team first);
// `slot` is exclusively accessed by Core 0 when `mailbox` is idle and by the leader AP between
// `submit_job` and `complete_job`.
unsafe impl Send for TeamPayload {}
unsafe impl Sync for TeamPayload {}

pub(super) struct HelperArg {
    pub(super) barrier: *const TeamBarrier,
    pub(super) worker_id: usize,
}

unsafe impl Send for HelperArg {}
unsafe impl Sync for HelperArg {}
