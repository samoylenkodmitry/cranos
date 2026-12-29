use alloc::vec::Vec;

use cranos_llm::{InferenceState, Model, ParallelRunner};

use crate::llm_worker::{CpuApReclaim, LlmCpuTeam, alloc_free_aps, plan_cpu_pool_budget};
use crate::smp;

use super::super::types::{CpuTeamReady, LlmSession};

impl LlmSession {
    pub(in crate::llm_session) fn reap_cancelling(&mut self) {
        if let Some(team) = self.cancelling.take() {
            match team.try_finish_shutdown() {
                Ok(state) => {
                    if let Some(state) = state {
                        self.state = Some(state);
                    }
                }
                Err(still_running) => self.cancelling = Some(still_running),
            }
        }
    }

    pub(in crate::llm_session) fn retire_cpu_team_nonblocking(&mut self) {
        self.cpu_reclaim = None;
        self.inflight_kind = None;
        if let Some(mut team) = self.cpu_team.take() {
            team.request_shutdown();
            match team.try_finish_shutdown() {
                Ok(state) => {
                    if let Some(state) = state {
                        self.state = Some(state);
                    }
                }
                Err(still_running) => {
                    if let Some(prev) = self.cancelling.take()
                        && let Some(state) = prev.shutdown_and_join()
                    {
                        self.state = Some(state);
                    }
                    self.cancelling = Some(still_running);
                }
            }
        }
    }

    pub(in crate::llm_session) fn install_cpu_team(
        &mut self,
        handles: Vec<smp::ApHandle>,
    ) -> CpuTeamReady {
        let model_ptr: *const Model<'static> = &*self.model;
        match unsafe { LlmCpuTeam::spawn_with_handles(model_ptr, handles) } {
            Some(team) => {
                self.cpu_team = Some(team);
                CpuTeamReady::Ready
            }
            None => CpuTeamReady::FallbackBsp,
        }
    }

    pub(in crate::llm_session) fn ensure_cpu_team_for_step(
        &mut self,
        desired_workers: usize,
    ) -> CpuTeamReady {
        let audio = crate::hda::is_playing();
        if let Some(team) = self.cpu_team.as_ref() {
            let held = team.workers();
            let avail_now = smp::available_dedicated_aps();
            let pool_cap_other = crate::svm_smp::shared_pool_capacity_aps();
            let pool_now = pool_cap_other.saturating_sub(avail_now);
            let total_cap = pool_cap_other.saturating_add(held);
            let free_if_released = avail_now.saturating_add(held);
            let fair = cranos_runtime::llm_worker::choose_cpu_worker_budget_with_pool(
                desired_workers,
                free_if_released,
                total_cap,
                audio,
            );
            let target_pool_keep = (total_cap / 3).clamp(1, 4);
            let pool_starved = pool_now > 0
                && avail_now == 0
                && pool_now < target_pool_keep
                && held > total_cap.saturating_sub(target_pool_keep);
            if held > fair.workers || pool_starved {
                self.retire_cpu_team_nonblocking();
                return CpuTeamReady::Pending;
            }
            return CpuTeamReady::Ready;
        }
        if let Some(reclaim) = self.cpu_reclaim.as_mut() {
            let Some(handles) = reclaim.poll() else {
                return CpuTeamReady::Pending;
            };
            self.cpu_reclaim = None;
            return self.install_cpu_team(handles);
        }
        let budget = plan_cpu_pool_budget(desired_workers, audio);
        if budget.workers == 0 {
            return CpuTeamReady::FallbackBsp;
        }
        if budget.reclaim_needed == 0 {
            let handles = alloc_free_aps(budget.workers);
            return self.install_cpu_team(handles);
        }
        let mut reclaim = CpuApReclaim::start(budget.workers, budget.reclaim_needed);
        if let Some(handles) = reclaim.poll() {
            return self.install_cpu_team(handles);
        }
        self.cpu_reclaim = Some(reclaim);
        CpuTeamReady::Pending
    }

    pub(in crate::llm_session) fn desired_hybrid_parallel_aps(&self) -> usize {
        if self.use_cpu_backend()
            || !self.inference.gpu_attached()
            || (!crate::nvgpu_qwen4::is_active() && !self.is_moe())
        {
            return 0;
        }
        let workers = if crate::nvgpu_qwen4::is_active() {
            crate::nvgpu_qwen4::desired_cpu_workers()
        } else {
            self.prefill_runner
                .worker_count()
                .max(self.decode_runner.worker_count())
        };
        workers.saturating_sub(1)
    }

    pub(in crate::llm_session) fn ensure_hybrid_compute_claim_ready(&mut self) -> bool {
        let desired_aps = self.desired_hybrid_parallel_aps();
        if desired_aps == 0 {
            self.compute_pool_claim = None;
            return true;
        }
        let claim = self
            .compute_pool_claim
            .get_or_insert_with(|| crate::svm_smp::reclaim_idle_pool_aps_nonblocking(desired_aps));
        if !claim.is_ready_nonblocking() {
            return false;
        }
        claim.refresh_nonblocking();
        true
    }

    pub(in crate::llm_session) fn reclaim_any_job(&mut self) {
        self.abort_inflight_gpu();
        self.cpu_reclaim = None;
        self.compute_pool_claim = None;
        self.inflight_kind = None;
        if let Some(team) = self.cpu_team.take()
            && let Some(state) = team.shutdown_and_join()
        {
            self.state = Some(state);
        }
        if let Some(team) = self.cancelling.take()
            && let Some(state) = team.shutdown_and_join()
        {
            self.state = Some(state);
        }
    }

    pub(in crate::llm_session) fn state_mut(&mut self) -> &mut InferenceState {
        if self.state.is_none() {
            self.reclaim_any_job();
        }
        self.state
            .as_deref_mut()
            .expect("llm inference state missing")
    }

    pub(in crate::llm_session) fn state_pos(&self) -> usize {
        self.state
            .as_deref()
            .map_or(self.metrics.kv_pos, InferenceState::pos)
    }

    pub(in crate::llm_session) fn state_loopcd_label(&self) -> &'static str {
        self.state
            .as_deref()
            .map_or(self.active_loopcd.label(), |st| st.loopcd_mode().label())
    }

    pub(in crate::llm_session) fn use_cpu_backend(&self) -> bool {
        !(self.inference.gpu_attached()
            && (crate::nvgpu_qwen4::is_active() || crate::nvgpu_llm::is_active()))
    }
}
