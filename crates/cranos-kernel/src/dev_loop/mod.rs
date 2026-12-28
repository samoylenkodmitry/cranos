//! Track F Stage 5 structured autonomous LLM development loop (`#173`).
//!
//! Exposes the 11 structured operations (`hardware.inspect`, `source.search`, `source.patch`,
//! `build.submit`, `build.status`, `test.run`, `driver.trial`, `driver.install`, `kernel.trial`,
//! `kernel.promote`, `rollback`) backed by kernel-issued SHA-256 hash-chained durable two-bank ESP
//! receipts (`CRNDEV01`) and a user-authorized [`AutonomyPolicy`] that the LLM can never mutate.

mod build_test;
mod deploy;
mod dispatch;
mod lifecycle;
mod state;
mod store;

pub use dispatch::{exec_op_json, is_async_kernel_op, start_kernel_op_http};
pub(crate) use lifecycle::{
    authorize_llm_boot_slot_action, authorize_llm_driver_action, exec_llm_driver_tool,
};
pub use lifecycle::{
    cancel_json, poll, receipts_json, set_policy_user_json, status_json, test_status_json,
};
pub use store::restore;
