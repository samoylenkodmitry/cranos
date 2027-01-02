mod client;
mod golden;
mod promote;
mod types;

pub(in crate::nvgpu_exec) use client::gen_h;
pub(super) use client::{alloc_rm_client, unset_page_dir};
pub(super) use golden::setup_golden_gr_context;
pub(super) use promote::promote_ctx;
pub(super) use types::{GrCtxDesc, PromoteChan};
