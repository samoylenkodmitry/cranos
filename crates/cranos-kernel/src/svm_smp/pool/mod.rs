//! Preemptive shared AP vCPU worker pool (`Phase 3C`).
//!
//! Multiplexes up to [`cranos_runtime::vcpu_sched::MAX_POOL_SLOTS`] concurrent guests across an
//! elastic set of physical AP cores reserved on demand from [`crate::smp`], releasing 100% of APs
//! back to `parallel_run` when idle and yielding APs on demand when `gpu-service` or a Direct-GPU
//! container requests dedicated physical cores. The guests are the non-IOMMU multi-vCPU Linux
//! containers and each other [`PooledGuest`].

mod ap_loop;
mod claims;
mod state;
mod turn;
mod vm_ops;
mod workers;

pub use claims::{
    LlmComputePoolClaim, reclaim_idle_pool_aps_nonblocking, reclaim_pool_aps_for_dedicated,
};
pub(crate) use state::{core_waits_json, vcpu_pool_stats_json};
pub use state::{guests_run, shared_pool_capacity_aps};
pub(super) use state::{is_worker_draining_fast, needs_worker, needs_worker_now};
pub(crate) use turn::{PooledGuest, Turn, wanted_clock};
pub(crate) use vm_ops::{Attached, wake_sleeper, wake_vm_vcpu};
pub(super) use vm_ops::{
    attach_pooled_vm, attach_pooled_vm_with_states, deliver_vm_sipi, freeze_pooled_vm,
    set_background, set_still, stop_and_detach_pooled_vm, unfreeze_pooled_vm,
    wake_running_vm_vcpus, works_now,
};
pub(crate) use workers::{
    ensure_pool_workers_for_demand, reap_drained_workers, reap_drained_workers_if_any,
};
