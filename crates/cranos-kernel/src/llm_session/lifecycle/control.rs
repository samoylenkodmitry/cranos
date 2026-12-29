use crate::tools;

use super::super::prompt::Prompt;
use super::super::types::{BgGpuReupload, LlmSession, SessionPhase};

impl LlmSession {
    pub(in crate::llm_session) fn abort_inflight_gpu(&mut self) {
        let had = self.inflight_gpu.take().is_some();
        if had {
            // The dense graph writes one uncommitted KV slot. A subsequent
            // request can overwrite that slot only after the fence retires.
            crate::nvgpu_llm::cancel_token();
        }
        if crate::nvgpu_qwen4::abort_active_batch() && had {
            self.reset_cpu_state_if_needed();
            self.kv_tokens.clear();
            self.metrics.kv_pos = 0;
        }
    }

    pub(in crate::llm_session) fn reset_cpu_state_if_needed(&mut self) {
        if self.cpu_state_dirty {
            self.state_mut().reset();
            self.cpu_state_dirty = false;
        } else if self.state_pos() != 0 {
            self.state_mut().set_pos(0);
        }
    }

    pub(in crate::llm_session) fn cancel_pending_build(&mut self) {
        if let Some(ticket) = self.pending_build.take() {
            tools::cancel_build(ticket.inner.id);
        }
    }

    pub fn stop(&mut self) {
        crate::ring3_core_services::cancel_all_qwen_gpu_jobs();
        crate::nvgpu_exec::set_compute_boost(false);
        self.abort_inflight_gpu();
        self.prompt.cancel(&mut self.kv_tokens);
        self.cancel_pending_build();
        self.retire_cpu_team_nonblocking();
        self.compute_pool_claim = None;
        self.waiting_busy_cores = false;
        self.phase = SessionPhase::Idle;
        self.pending_tool_call = None;
    }

    pub fn clear_context(&mut self) {
        self.pending_gpu_kv_rebuild = false;
        self.cancel_pending_build();
        self.reclaim_any_job();
        self.waiting_busy_cores = false;
        self.phase = SessionPhase::Idle;
        self.reset_cpu_state_if_needed();
        if self.inference.gpu_attached() {
            crate::nvgpu_llm::request_reset_state();
        }
        self.kv_tokens.clear();
        if let Some(rc) = &mut self.routecrack {
            rc.clear();
        }
        self.prompt = Prompt::default();
        self.generated_tokens.clear();
        self.utf8_pending.clear();
        self.header_buf.clear();
        self.tool_name.clear();
        self.tool_json_buf.clear();
        self.xml_json_buf.clear();
        self.pending_tool_call = None;
        self.external_tools = false;
        self.emitted_tool_calls.clear();
        self.emitted_tc_count = 0;
        self.hit_length = false;
        self.hit_stop_seq = false;
        self.metrics.kv_pos = 0;
        self.metrics.tool_calls = 0;
        self.df2.reset();
    }

    /// Marks the active generation stopped due to a client-provided stop sequence.
    pub fn stop_for_sequence(&mut self) {
        self.hit_stop_seq = true;
        self.hit_length = false;
        self.abort_inflight_gpu();
        if self.phase != SessionPhase::Idle {
            self.finish_generation();
        }
    }
}

impl Drop for LlmSession {
    fn drop(&mut self) {
        let shared_active = crate::nvgpu_exec::is_shared_compute_ready()
            || crate::nvgpu_exec::is_shared_compute_lost();
        if let Some(bg) = self.bg_gpu_reupload.take() {
            match bg {
                BgGpuReupload::LeavingLostCard(leave_job) => {
                    crate::mem::adopt_pending_leave_job(leave_job);
                }
                BgGpuReupload::OpeningCard(open_job) => {
                    if let Some(leave_job) = (*open_job).into_leave_job() {
                        crate::mem::adopt_pending_leave_job(leave_job);
                    }
                }
                BgGpuReupload::Uploading(mut job) => {
                    if shared_active {
                        job.detach_for_async_reclaim();
                    }
                    drop(job);
                }
                BgGpuReupload::MappingWindow => {}
            }
        }
        crate::ring3_core_services::cancel_all_qwen_gpu_jobs();
        crate::nvgpu_exec::set_compute_boost(false);
        self.cancel_pending_build();
        self.reclaim_any_job();
        if self.inference.gpu_attached() {
            crate::nvgpu_llm::detach_active_for_async_unload();
        }
    }
}
