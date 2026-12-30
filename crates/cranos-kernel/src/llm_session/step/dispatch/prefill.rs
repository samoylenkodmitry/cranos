use alloc::string::String;

use cranos_llm::{INKLING2_MAX_BATCH, LogitsMode};

use super::super::super::types::{BspFallbackRunner, InflightCpuKind, InflightGpuKind, LlmSession};
use crate::kprintln;
use crate::llm_worker::CpuJobOp;

impl LlmSession {
    pub(super) fn step_prefill(
        &mut self,
        total: usize,
        kv_base: usize,
        is_tool: bool,
        piece: &mut String,
        tick_t0: u64,
        step_budget_ns: u64,
    ) -> bool {
        let batch_limit = if self.model.supports_batched_spec() {
            INKLING2_MAX_BATCH
        } else {
            8
        };
        let slice_end = (self.prompt.cursor + batch_limit).min(total);
        let is_final_slice = slice_end >= total;
        let mode = if is_final_slice {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };

        if self.inference.gpu_attached()
            && crate::nvgpu_qwen4::is_active()
            && self.model.qwen4exp().is_some()
        {
            let rem = total.saturating_sub(self.prompt.cursor);
            let plan =
                crate::vram_arbiter::plan_inference_chunk_for_model(rem.min(batch_limit), true);
            let ring3_bound = crate::ring3_core_services::plan_qwen_inference_chunk(
                rem,
                plan.chunk_tokens.clamp(1, rem.min(batch_limit)),
            )
            .unwrap_or(plan.chunk_tokens);
            let chunk_len = plan
                .chunk_tokens
                .min(ring3_bound)
                .clamp(1, rem.min(batch_limit));
            let gpu_slice_end = self.prompt.cursor + chunk_len;
            let gpu_is_final = gpu_slice_end >= total;
            let slice = &self.prompt.tokens[self.prompt.cursor..gpu_slice_end];
            let pos0 = self.state_pos();
            let win_cap = crate::nvgpu_qwen4::dflash_win_cap();
            let inject_skip = if win_cap == 0 {
                slice.len()
            } else {
                let inj_start = total.saturating_sub(win_cap);
                inj_start
                    .saturating_sub(self.prompt.cursor)
                    .min(slice.len())
            };
            let greedy_only = gpu_is_final && self.use_greedy_sampling();
            let bmode = if gpu_is_final {
                crate::nvgpu_qwen4::BatchLogitsMode::Last
            } else {
                crate::nvgpu_qwen4::BatchLogitsMode::None
            };
            self.gpu_greedy_tok = None;
            let q4 = self.model.qwen4exp().unwrap();
            if let Err(e) =
                crate::nvgpu_qwen4::begin_forward_batch(q4, slice, pos0, bmode, true, inject_skip)
            {
                kprintln!("[nvgpu-qwen4] prefill begin_forward_batch error: {}", e);
                if crate::nvgpu_exec::is_shared_compute_lost() {
                    self.waiting_busy_cores = false;
                    return self.recover_lost_shared_gpu(piece, None, true);
                }
                self.waiting_busy_cores = false;
                return self.finish_prefill_slice(
                    gpu_slice_end,
                    total,
                    kv_base,
                    is_tool,
                    piece,
                    Err("nvgpu-qwen4 prefill failed"),
                );
            }
            let kind = InflightGpuKind::Prefill {
                slice_end: gpu_slice_end,
                total,
                kv_base,
                is_tool,
                pos0,
                slice_len: slice.len(),
                greedy_only,
                is_final_slice: gpu_is_final,
            };
            return self.advance_inflight_gpu(kind, piece, tick_t0, step_budget_ns);
        }

        // CPU backend: run the prefill slice off Core 0 on the turn-scoped AP team.
        let dense_gpu = self.inference.gpu_attached() && crate::nvgpu_llm::is_active();
        if !dense_gpu && let Some(team) = self.cpu_team.as_mut() {
            let tokens = self.prompt.tokens[self.prompt.cursor..slice_end].to_vec();
            let state = self.state.take().expect("llm state missing");
            self.cpu_state_dirty = true;
            team.dispatch(state, CpuJobOp::PrefillBatch { tokens, mode });
            self.waiting_busy_cores = false;
            self.inflight_kind = Some(InflightCpuKind::Prefill {
                slice_end,
                total,
                kv_base,
                is_tool,
            });
            return false;
        }
        let (slice, single_mode) = self.prompt.desktop_slice();
        let single_end = self.prompt.cursor + slice.len();
        self.waiting_busy_cores = !dense_gpu;
        if dense_gpu && let Some(&tok) = slice.first() {
            let rem = total.saturating_sub(self.prompt.cursor);
            let _ = crate::vram_arbiter::plan_inference_chunk(rem.min(batch_limit));
            let is_final_slice = single_mode == LogitsMode::Last;
            let kind = InflightGpuKind::Prefill {
                slice_end: single_end,
                total,
                kv_base,
                is_tool,
                pos0: self.state_pos(),
                slice_len: 1,
                greedy_only: is_final_slice && self.use_greedy_sampling(),
                is_final_slice,
            };
            return self.begin_dense_token(kind, tok, piece, tick_t0, step_budget_ns);
        }
        let res = if dense_gpu {
            Ok(())
        } else {
            self.cpu_state_dirty = true;
            let runner = BspFallbackRunner::new(self.active_api_conn);
            let st = self.state.as_deref_mut().expect("llm state missing");
            self.model
                .forward_batch(slice, st, &runner, single_mode, false)
        };
        self.finish_prefill_slice(single_end, total, kv_base, is_tool, piece, res)
    }
}
