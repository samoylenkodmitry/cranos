use alloc::string::String;

use cranos_llm::ParallelRunner;
use cranos_runtime::model_load::UploadPriority;
use cranos_runtime::vram_layout::remaining_step_budget_ns;

use super::super::super::types::{
    CpuTeamReady, InflightCpuKind, LlmSession, SessionPhase, StepResult,
};
use crate::cpu;
use crate::kprintln;
use crate::llm_worker::LlmCpuTeam;
use crate::tools;

impl LlmSession {
    /// Advances inference by one cooperative step (a batched prefill slice or one
    /// direct/RouteCrack 2.0 speculative decode round) so Core 0 keeps input polling
    /// and Cranpose UI rendering live and responsive at all times.
    pub fn step(&mut self) -> StepResult {
        let mut piece = String::new();
        let finished = self.step_inner(&mut piece);
        StepResult {
            piece: (!piece.is_empty()).then_some(piece),
            finished,
        }
    }

    pub(in super::super::super) fn step_inner(&mut self, piece: &mut String) -> bool {
        let tick_t0 = cpu::now_nanos();
        let step_budget_ns = crate::vram_arbiter::gpu_step_budget_ns();
        self.reap_cancelling();
        if self.cancelling.is_some() {
            return false;
        }
        if !self.is_busy() {
            self.compute_pool_claim = None;
        }
        if self.is_busy() {
            if crate::nvgpu_exec::is_compute_paused()
                && !crate::nvgpu_exec::is_shared_compute_lost()
                && (self.inference.gpu_attached()
                    || self.bg_gpu_reupload.is_some()
                    || self.can_proactively_attach_gpu())
            {
                self.compute_pool_claim = None;
                return false;
            }
            self.advance_bg_gpu_reupload(UploadPriority::Foreground);
            if self.bg_gpu_reupload.is_some() {
                return false;
            }
        }
        if let Some(kind) = self.inflight_kind.take() {
            let collected = self.cpu_team.as_mut().and_then(LlmCpuTeam::try_collect);
            let Some((state, res)) = collected else {
                self.inflight_kind = Some(kind);
                return false;
            };
            self.state = Some(state);
            return match kind {
                InflightCpuKind::Prefill {
                    slice_end,
                    total,
                    kv_base,
                    is_tool,
                } => self.finish_prefill_slice(slice_end, total, kv_base, is_tool, piece, res),
                InflightCpuKind::DecodeSingle { tok, tool_ready } => {
                    self.finish_decode_single(tok, tool_ready, piece, res)
                }
                InflightCpuKind::DecodeSpecVerify { base_pos } => {
                    self.finish_spec_verify(base_pos, piece, res)
                }
            };
        }
        if let Some(kind) = self.inflight_gpu.take() {
            if !self.ensure_hybrid_compute_claim_ready() {
                self.inflight_gpu = Some(kind);
                return false;
            }
            return self.advance_inflight_gpu(kind, piece, tick_t0, step_budget_ns);
        }
        // A cancelled request left its fence with the graph. Retire it
        // before repatching the graph. There is no longer a result to commit.
        if crate::nvgpu_llm::token_pending() {
            match crate::nvgpu_llm::poll_token(&mut []) {
                Ok(core::task::Poll::Pending) => return false,
                Ok(core::task::Poll::Ready(_)) => {}
                Err(err) => {
                    kprintln!("[nvgpu-llm] cancelled token: {}", err);
                    if crate::nvgpu_exec::is_shared_compute_lost() {
                        return self.recover_lost_shared_gpu(piece, None, true);
                    }
                    self.stop();
                    return true;
                }
            }
        }
        if self.is_busy()
            && self.inference.gpu_attached()
            && crate::nvgpu_qwen4::has_draining_fences()
        {
            let rem =
                remaining_step_budget_ns(cpu::now_nanos().saturating_sub(tick_t0), step_budget_ns);
            match crate::nvgpu_qwen4::poll_draining_fences(rem) {
                Ok(true) => {
                    if remaining_step_budget_ns(
                        cpu::now_nanos().saturating_sub(tick_t0),
                        step_budget_ns,
                    ) == 0
                    {
                        return false;
                    }
                }
                Ok(false) => return false,
                Err(e) => {
                    kprintln!("[nvgpu-qwen4] draining fence error: {}", e);
                    if crate::nvgpu_exec::is_shared_compute_lost() {
                        let from_prefill = matches!(self.phase, SessionPhase::Prefilling { .. });
                        return self.recover_lost_shared_gpu(piece, None, from_prefill);
                    }
                }
            }
        }
        if self
            .pending_build
            .as_ref()
            .is_some_and(tools::is_build_complete)
        {
            let receipt = self.pending_build.take().unwrap();
            if let Some((invocation, result)) = tools::take_completed_build(receipt) {
                return self.complete_tool(piece, invocation, result);
            }
            return false;
        }
        if self.pending_build.is_some() {
            self.compute_pool_claim = None;
            return false;
        }
        if self.is_busy() && self.reconcile_compute().is_err() {
            self.stop();
            self.kv_tokens.clear();
            piece.push_str("\n[This model requires GPU acceleration.]");
            return true;
        }
        // An upload or recovery can attach a GPU during this step. Check again before
        // submitting a batch. A pause keeps the channel, weights and KV cache intact.
        if self.is_busy() && self.inference.gpu_paused() {
            self.pace.look(cpu::now_nanos(), crate::power::card_c());
            let (share, rests_ns) = self.pace.share_and_rests();
            crate::power::set_model_pace(share, rests_ns);
            self.compute_pool_claim = None;
            return false;
        }
        // The card has no work of the model here. A warm card rests for some milliseconds.
        if self.is_busy() && self.inference.gpu_attached() {
            let begins = self.pace.may_begin(cpu::now_nanos(), crate::power::card_c);
            let (share, rests_ns) = self.pace.share_and_rests();
            crate::power::set_model_pace(share, rests_ns);
            if !begins {
                return false;
            }
        }
        if self.is_busy()
            && self.inference.gpu_attached()
            && crate::nvgpu_qwen4::has_pending_reset()
        {
            let rem =
                remaining_step_budget_ns(cpu::now_nanos().saturating_sub(tick_t0), step_budget_ns);
            match crate::nvgpu_qwen4::step_reset_state(rem) {
                Ok(true) => {
                    if remaining_step_budget_ns(
                        cpu::now_nanos().saturating_sub(tick_t0),
                        step_budget_ns,
                    ) == 0
                    {
                        return false;
                    }
                }
                Ok(false) => return false,
                Err(e) => {
                    kprintln!("[nvgpu-qwen4] chunked reset_state error: {}", e);
                    if crate::nvgpu_exec::is_shared_compute_lost() {
                        let from_prefill = matches!(self.phase, SessionPhase::Prefilling { .. });
                        return self.recover_lost_shared_gpu(piece, None, from_prefill);
                    }
                }
            }
        }
        if self.is_busy() {
            if !self.use_cpu_backend() {
                if self.cpu_team.is_some() || self.cpu_reclaim.is_some() {
                    self.retire_cpu_team_nonblocking();
                }
                if !self.ensure_hybrid_compute_claim_ready() {
                    return false;
                }
            } else {
                self.compute_pool_claim = None;
                let desired = match self.phase {
                    SessionPhase::Prefilling { .. } => self.prefill_runner.worker_count(),
                    SessionPhase::Generating => self.decode_runner.worker_count(),
                    SessionPhase::Idle => 0,
                };
                if desired > 0
                    && matches!(
                        self.ensure_cpu_team_for_step(desired),
                        CpuTeamReady::Pending
                    )
                {
                    return false;
                }
            }
        }
        match self.phase {
            SessionPhase::Idle => false,
            SessionPhase::Prefilling {
                total,
                kv_base,
                is_tool,
                ..
            } => self.step_prefill(total, kv_base, is_tool, piece, tick_t0, step_budget_ns),
            SessionPhase::Generating => self.step_generating(piece, tick_t0, step_budget_ns),
        }
    }
}
