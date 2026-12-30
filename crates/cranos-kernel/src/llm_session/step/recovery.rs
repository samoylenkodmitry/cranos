use alloc::string::String;

use super::super::prompt::Prompt;
use super::super::types::*;
use crate::kprintln;

impl LlmSession {
    pub(in super::super) fn reconcile_compute(&mut self) -> Result<(), &'static str> {
        if crate::nvgpu_exec::is_shared_compute_lost() {
            crate::nvgpu_llm::detach_active_for_async_unload();
            if let Some(leave_job) = crate::nvgpu_exec::begin_teardown_shared() {
                self.bg_gpu_reupload = Some(BgGpuReupload::LeavingLostCard(leave_job));
            }
            self.shared_gpu_faulted = true;
        }
        let shared_faulted = self.shared_gpu_faulted;
        let previous = self.inference.compute;
        let rebuild = self.inference.compute.reconcile(
            crate::nvgpu_llm::is_active(),
            || {
                // Native reattachment: use only an existing native engine with a free arena.
                // Never take the display or start a bare-metal GSP driver to resume inference.
                let native_ok = crate::nvgpu_exec::is_compute_ready()
                    && !crate::iommu::is_gpu_assigned()
                    && crate::gpu_bridge::desktop_status() == crate::gpu_status::GpuStatus::Native
                    && crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty()))
                        .unwrap_or(false);
                if native_ok {
                    return true;
                }
                if shared_faulted {
                    return false;
                }
                // Shared GPU-service compute worker: attach when a healthy service runs and
                // its compute arena is empty (works for CPU rejoin and Venus-first order).
                if crate::nvgpu_exec::is_shared_compute_ready() {
                    return crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty()))
                        .unwrap_or(false);
                }
                !crate::nvgpu_exec::is_compute_ready()
                    && crate::nvgpu_exec::try_attach_shared_compute()
                    && crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty()))
                        .unwrap_or(false)
            },
            || upload_model(&self.model),
        ) || core::mem::take(&mut self.pending_gpu_kv_rebuild);
        if self.inference.compute != previous {
            crate::net::set_active_model(Some(self));
        }
        cranos_runtime::boot_profile::enforce_fallback_policy(
            self.profile,
            self.inference.gpu_attached(),
            self.inference.compute.cpu_reason(),
        )?;
        if !self.inference.gpu_attached()
            && let Some(state) = self.state.as_deref_mut()
            && !state.has_dense_kv()
        {
            state.attach_dense_kv(&self.model, |elements| {
                let cache = unsafe { crate::mem::reserve_dense_kv(elements)? };
                kprintln!(
                    "[llm] Dense KV cache attached on runtime CPU fallback: {} bytes",
                    core::mem::size_of_val(cache)
                );
                Ok(cache)
            })?;
        }
        if !rebuild {
            return Ok(());
        }
        self.gpu_greedy_tok = None;
        if self.inference.gpu_attached() {
            crate::nvgpu_llm::request_reset_state();
        }
        if self.kv_tokens.is_empty() {
            self.reset_cpu_state_if_needed();
            return Ok(());
        }
        let next = (self.phase == SessionPhase::Generating).then_some(self.next_token);
        let state = self.state.as_deref_mut().expect("llm state missing");
        kprintln!(
            "[llm] rebuilding {} tokens on {}",
            self.kv_tokens.len(),
            self.inference.current().0
        );
        self.prompt.rebuild(state, &mut self.kv_tokens, next);
        self.cpu_state_dirty = false;
        self.metrics.kv_pos = 0;
        self.phase = SessionPhase::Prefilling {
            done: 0,
            total: self.prompt.tokens.len(),
            kv_base: 0,
            is_tool: self.prefill_is_tool,
        };
        Ok(())
    }

    pub(in super::super) fn recover_lost_shared_gpu(
        &mut self,
        piece: &mut String,
        preserve_next: Option<u32>,
        from_prefill: bool,
    ) -> bool {
        self.inflight_gpu = None;
        self.compute_pool_claim = None;
        crate::nvgpu_llm::detach_active_for_async_unload();
        if let Some(leave_job) = crate::nvgpu_exec::begin_teardown_shared() {
            self.bg_gpu_reupload = Some(BgGpuReupload::LeavingLostCard(leave_job));
        }
        self.shared_gpu_faulted = true;
        if let Some(tok) = preserve_next {
            self.next_token = tok;
            self.phase = SessionPhase::Generating;
        } else if !from_prefill {
            self.prompt = Prompt::default();
            self.phase = SessionPhase::Prefilling {
                done: 0,
                total: 0,
                kv_base: 0,
                is_tool: self.prefill_is_tool,
            };
        }
        if self.reconcile_compute().is_err() {
            self.stop();
            self.kv_tokens.clear();
            piece.push_str("\n[This model requires GPU acceleration.]");
            return true;
        }
        false
    }
}
