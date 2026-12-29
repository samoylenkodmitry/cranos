use alloc::vec::Vec;

use cranos_llm::{LoopCdMode, ParallelRunner};

use super::super::types::{InferenceInfo, InklingStreamMode, LlmSession, SessionPhase};

impl LlmSession {
    pub fn model_name(&self) -> &str {
        &self.model.config.name
    }

    pub fn model_arch(&self) -> &str {
        &self.model.config.arch
    }

    pub fn model_size_mib(&self) -> u64 {
        self.model.config.total_weight_bytes / (1024 * 1024)
    }

    pub fn is_looped(&self) -> bool {
        self.model.config.is_looped
    }

    pub fn is_moe(&self) -> bool {
        self.model.config.is_moe
    }

    pub fn inference(&self) -> InferenceInfo {
        self.inference
    }

    pub fn backend(&self) -> &'static str {
        self.inference.current().0
    }

    pub fn supports_tools(&self) -> bool {
        self.inference.supports_tools
    }

    pub fn logical_layers(&self) -> usize {
        self.model.config.n_logical_layers
    }

    pub fn physical_layers(&self) -> usize {
        self.model.config.n_layers
    }

    pub fn experts_info(&self) -> (usize, usize) {
        (
            self.model.config.n_experts_used,
            self.model.config.n_experts,
        )
    }

    pub fn has_routecrack(&self) -> bool {
        self.routecrack.is_some()
    }

    pub fn cycle_loopcd_mode(&mut self) -> LoopCdMode {
        let state = self.state_mut();
        let next = match state.loopcd_mode() {
            LoopCdMode::Off => LoopCdMode::hidden_default(),
            LoopCdMode::Hidden { .. } => LoopCdMode::logits_adaptive_default(),
            _ => LoopCdMode::Off,
        };
        state.set_loopcd_mode(next);
        next
    }

    pub fn set_active_api_conn(&mut self, conn_idx: Option<usize>) {
        self.active_api_conn = conn_idx;
    }

    /// Returns `true` while an off-BSP AP worker team is actively executing a CPU step.
    pub fn has_inflight_cpu_job(&self) -> bool {
        self.inflight_kind.is_some()
    }

    /// Returns `true` when CPU inference is forced onto Core 0 because zero spare APs are free.
    pub fn is_waiting_on_busy_cores(&self) -> bool {
        self.waiting_busy_cores && self.is_busy()
    }

    pub fn worker_count(&self) -> usize {
        self.prefill_runner.worker_count()
    }

    pub fn decode_worker_count(&self) -> usize {
        self.decode_runner.worker_count()
    }

    pub fn phase(&self) -> SessionPhase {
        self.phase
    }

    pub fn is_busy(&self) -> bool {
        self.phase != SessionPhase::Idle
    }

    /// Keep the request live during a pause. Card loss still needs teardown and recovery.
    pub fn can_step(&self) -> bool {
        self.is_busy()
            && (!self.inference.gpu_paused() || crate::nvgpu_exec::is_shared_compute_lost())
    }

    pub fn is_hidden_thinking(&self) -> bool {
        self.phase == SessionPhase::Generating
            && self.stream_mode == InklingStreamMode::Thinking
            && !self.active_thinking
    }

    /// Drains any newly parsed external OpenAI tool calls (for SSE streaming or final JSON).
    pub fn drain_emitted_tool_calls(&mut self) -> Vec<crate::openai::EmittedToolCall> {
        core::mem::take(&mut self.emitted_tool_calls)
    }

    /// Returns whether the completed turn reached `max_gen_tokens` without a stop token.
    pub fn ended_by_length(&self) -> bool {
        self.hit_length && !self.hit_stop_seq
    }

    pub(crate) fn completion_token_ids(&self) -> &[u32] {
        &self.generated_tokens
    }
}
