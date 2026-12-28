use alloc::string::String;

use cranos_llm::CANCELLED_ERR;
use cranos_runtime::vram_layout::remaining_step_budget_ns;

use super::super::types::*;
use crate::cpu;
use crate::kprintln;

impl LlmSession {
    pub(in super::super) fn finish_prefill_slice(
        &mut self,
        slice_end: usize,
        total: usize,
        kv_base: usize,
        is_tool: bool,
        piece: &mut String,
        res: Result<(), &'static str>,
    ) -> bool {
        if res == Err(CANCELLED_ERR) {
            crate::input::acknowledge_live_cancel();
            self.stop();
            return true;
        }
        if res.is_err() {
            self.waiting_busy_cores = false;
            self.prompt.cancel(&mut self.kv_tokens);
            self.phase = SessionPhase::Idle;
            piece.push_str("\n[context limit reached]");
            return true;
        }
        let slice = &self.prompt.tokens[self.prompt.cursor..slice_end];
        self.kv_tokens.extend_from_slice(slice);
        self.metrics.kv_pos = self.state_pos();

        self.prompt.cursor = slice_end;
        if slice_end >= total {
            let now = cpu::now_nanos();
            if self.t_decode_start_ns == 0 {
                self.metrics.last_ttft_ms = now.saturating_sub(self.t_start_ns) / 1_000_000;
                self.t_decode_start_ns = now;
                if self.inference.gpu_attached()
                    && let Some(pl) = crate::nvgpu_qwen4::prof_line()
                {
                    kprintln!("[nvgpu-qwen4] prefill({} tok): {}", total, pl);
                    crate::nvgpu_qwen4::reset_prof();
                }
            }
            self.next_token = self
                .prompt
                .finish()
                .unwrap_or_else(|| self.sample_next_token());
            self.phase = SessionPhase::Generating;
        } else {
            self.phase = SessionPhase::Prefilling {
                done: self.prompt.cursor,
                total,
                kv_base,
                is_tool,
            };
        }
        false
    }

    pub(in super::super) fn continue_after_qwen4_draft(
        &mut self,
        anchor_tok: u32,
        piece: &mut String,
        tick_t0: u64,
        step_budget_ns: u64,
    ) -> bool {
        if self.draft_buf.is_empty() {
            return self.run_decode_single(anchor_tok, false, piece, tick_t0, step_budget_ns);
        }
        self.verify_batch.clear();
        self.verify_batch.push(anchor_tok);
        self.verify_batch.extend_from_slice(&self.draft_buf);
        let base_pos = self.state_pos();
        let b_tok = self.verify_batch.len();
        let greedy_only = self.use_greedy_sampling();
        let vocab = self.model.config.vocab_size;
        let bmode = if greedy_only {
            crate::nvgpu_qwen4::BatchLogitsMode::AllGreedy
        } else {
            crate::nvgpu_qwen4::BatchLogitsMode::AllLogits
        };
        if !greedy_only && self.qwen4_spec_logits.len() < b_tok * vocab {
            self.qwen4_spec_logits.resize(b_tok * vocab, 0.0);
        }
        let Some(q4) = self.model.qwen4exp() else {
            self.finish_generation();
            return true;
        };
        if let Err(e) = crate::nvgpu_qwen4::begin_forward_batch(
            q4,
            &self.verify_batch,
            base_pos,
            bmode,
            false,
            0,
        ) {
            kprintln!("[nvgpu-qwen4] verify begin_forward_batch error: {}", e);
            if crate::nvgpu_exec::is_shared_compute_lost() {
                self.kv_tokens.push(anchor_tok);
                return self.recover_lost_shared_gpu(piece, None, false);
            }
            self.finish_generation();
            return true;
        }
        let kind = InflightGpuKind::DecodeSpecVerify {
            base_pos,
            greedy_only,
        };
        if remaining_step_budget_ns(cpu::now_nanos().saturating_sub(tick_t0), step_budget_ns) == 0 {
            self.inflight_gpu = Some(kind);
            self.waiting_busy_cores = false;
            return false;
        }
        self.advance_inflight_gpu(kind, piece, tick_t0, step_budget_ns)
    }
}
