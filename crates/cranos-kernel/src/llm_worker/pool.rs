use alloc::vec::Vec;

use crate::read_later::Look;
use crate::smp::{self, ApHandle};
use cranos_runtime::llm_worker::{CpuPoolBudget, choose_cpu_worker_budget_with_pool};

/// Computes the current fair-share off-BSP AP budget for a CPU LLM turn.
pub fn plan_cpu_pool_budget(desired_workers: usize, reserve_audio_ap: bool) -> CpuPoolBudget {
    choose_cpu_worker_budget_with_pool(
        desired_workers,
        smp::available_dedicated_aps(),
        crate::svm_smp::shared_pool_capacity_aps(),
        reserve_audio_ap,
    )
}

/// Allocates up to `workers` dedicated APs synchronously from currently free APs.
pub fn alloc_free_aps(workers: usize) -> Vec<ApHandle> {
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        if let Some(h) = smp::alloc_dedicated_ap() {
            handles.push(h);
        } else {
            break;
        }
    }
    handles
}

/// Non-blocking reclamation of fair-share APs from `vcpu_pool` for an upcoming CPU LLM turn.
///
/// Drops `DedicatedApClaim` immediately after allocating handles so `dedicated_demand` is never
/// double-counted while the handles are owned by [`super::LlmCpuTeam`].
pub struct CpuApReclaim {
    task: Look<Vec<ApHandle>>,
}

impl CpuApReclaim {
    pub fn start(workers: usize, reclaim_needed: usize) -> Self {
        let mut task = Look::new();
        task.start(async move {
            let _claim = crate::svm_smp::reclaim_pool_aps_for_dedicated(reclaim_needed).await;
            alloc_free_aps(workers)
        });
        Self { task }
    }

    pub fn poll(&mut self) -> Option<Vec<ApHandle>> {
        self.task.poll()
    }
}
