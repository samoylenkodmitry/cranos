//! Batched GPU+CPU forward pass, speculative drafting, and zero-copy selective state commit for
//! `Qwen4-35B-A3B`.

mod batch;
mod commit;
mod draft;
mod fence;
mod layers;
mod prepare;
mod tail;

pub use batch::{
    begin_forward_batch, forward_batch, forward_prefill_chunked, forward_token, step_forward_batch,
};
pub use commit::{CommitStep, begin_commit_batch, commit_batch, step_commit_batch};
pub use draft::{DraftStep, begin_draft_tokens, draft_tokens, step_draft_tokens};
pub(crate) use fence::record_patch;
