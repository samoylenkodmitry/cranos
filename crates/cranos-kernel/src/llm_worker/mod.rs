//! Bare-metal off-BSP CPU LLM worker team (`#415` point 92, Fault 3).
//!
//! Runs CPU `forward_batch` / `forward_token` on a turn-scoped team of dedicated AP cores
//! allocated via [`crate::smp::alloc_dedicated_ap`] with a private
//! [`cranos_runtime::llm_worker::TeamMailbox`] / [`cranos_runtime::llm_worker::TeamBarrier`],
//! never touching `smp::DISPATCH`/`smp::DONE`.
//!
//! When pooled containers hold all physical APs, [`CpuApReclaim`] reclaims a fair-share subset
//! non-blockingly via [`crate::svm_smp::reclaim_pool_aps_for_dedicated`] (always leaving active
//! workers in `vcpu_pool`), drops `DedicatedApClaim` immediately after allocating handles, and
//! calls [`crate::svm_smp::ensure_pool_workers_for_demand`] as soon as the team releases its APs.

mod pool;
mod runtime;
mod team;
mod types;

pub use pool::{CpuApReclaim, alloc_free_aps, plan_cpu_pool_budget};
pub use team::LlmCpuTeam;
pub use types::CpuJobOp;
