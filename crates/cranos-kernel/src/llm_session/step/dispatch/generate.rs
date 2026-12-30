use alloc::string::String;

use cranos_llm::LogitsMode;
use cranos_runtime::vram_layout::remaining_step_budget_ns;

use super::super::super::types::{
    BspFallbackRunner, InflightCpuKind, InflightGpuKind, InklingStreamMode, LlmSession,
};
use crate::cpu;
use crate::kprintln;
use crate::llm_worker::CpuJobOp;

impl LlmSession {
    pub(super) fn step_generating(
        &mut self,
        piece: &mut String,
        tick_t0: u64,
        step_budget_ns: u64,
    ) -> bool {
        let tok = self.next_token;
        if self.model.tokenizer.is_stop_token(tok)
            || self.generated_tokens.len() >= self.max_gen_tokens
        {
            if self.pending_tool_call.is_some()
                && let Some(finished) = self.dispatch_pending_tool(piece)
            {
                return finished;
            }
            self.hit_length = !self.model.tokenizer.is_stop_token(tok);
            self.finish_generation();
            return true;
        }

        self.generated_tokens.push(tok);
        self.metrics.tokens_generated = self.generated_tokens.len();
        self.metrics.total_tokens_ever += 1;
        if self.generated_tokens.len() == 1 {
            let now = cpu::now_nanos();
            let boot_ms = now / 1_000_000;
            crate::net::record_first_token(boot_ms);
            kprintln!(
                "[FIRST_TOKEN] boot_ms={} request_ms={} backend={}",
                boot_ms,
                now.saturating_sub(self.t_start_ns) / 1_000_000,
                self.backend()
            );
        }

        let tool_ready = self.consume_generated_token(tok, piece, 16);

        if self.generated_tokens.len() >= self.max_gen_tokens {
            self.hit_length = true;
            self.finish_generation();
            return true;
        }

        // If a tool call just closed on `<|end_message|>`, forward `tok` into KV
        // and immediately execute the native tool without speculative drafting.
        if tool_ready {
            return self.run_decode_single(tok, true, piece, tick_t0, step_budget_ns);
        }

        // DFlash2 GPU block-diffusion or RouteCrack 2.0 draftless speculative decode.
        self.draft_buf.clear();
        if self.inference.gpu_attached()
            && crate::nvgpu_qwen4::has_dflash()
            && let Some(q4) = self.model.qwen4exp()
        {
            let remaining = self
                .max_gen_tokens
                .saturating_sub(self.generated_tokens.len());
            let pos = self.state_pos();
            let max_ctx_left = self.model.config.max_seq_len.saturating_sub(pos + 1);
            let max_draft = self.df2.next_max_draft(
                crate::nvgpu_qwen4::dflash_adaptive(),
                crate::nvgpu_qwen4::dflash_max_draft(),
                remaining,
                max_ctx_left,
            );
            if max_draft > 0 {
                let rem = remaining_step_budget_ns(
                    cpu::now_nanos().saturating_sub(tick_t0),
                    step_budget_ns,
                );
                match crate::nvgpu_qwen4::begin_draft_tokens(
                    q4,
                    tok,
                    pos,
                    max_draft,
                    &mut self.draft_buf,
                    rem,
                ) {
                    Ok(crate::nvgpu_qwen4::DraftStep::Pending) => {
                        self.inflight_gpu = Some(InflightGpuKind::DraftTokens { anchor_tok: tok });
                        self.waiting_busy_cores = false;
                        return false;
                    }
                    Ok(crate::nvgpu_qwen4::DraftStep::Done) => {
                        return self.continue_after_qwen4_draft(
                            tok,
                            piece,
                            tick_t0,
                            step_budget_ns,
                        );
                    }
                    Err(e) => {
                        kprintln!("[nvgpu-dflash2] draft error: {}", e);
                        self.draft_buf.clear();
                        if crate::nvgpu_exec::is_shared_compute_lost() {
                            self.kv_tokens.push(tok);
                            return self.recover_lost_shared_gpu(piece, None, false);
                        }
                    }
                }
            }
            return self.run_decode_single(tok, false, piece, tick_t0, step_budget_ns);
        } else if let Some(rc) = &mut self.routecrack {
            rc.observe_tokens(&[tok]);
            if !matches!(
                self.stream_mode,
                InklingStreamMode::Header | InklingStreamMode::ToolJson
            ) {
                rc.propose_draft(&mut self.draft_buf);
                let remaining = self
                    .max_gen_tokens
                    .saturating_sub(self.generated_tokens.len());
                let max_ctx_left = self
                    .model
                    .config
                    .max_seq_len
                    .saturating_sub(self.state_pos() + 1);
                let max_draft = remaining.min(max_ctx_left);
                if self.draft_buf.len() > max_draft {
                    self.draft_buf.truncate(max_draft);
                }
            }
        }

        if self.draft_buf.is_empty() {
            self.run_decode_single(tok, false, piece, tick_t0, step_budget_ns)
        } else {
            self.verify_batch.clear();
            self.verify_batch.push(tok);
            self.verify_batch.extend_from_slice(&self.draft_buf);
            let base_pos = self.state_pos();
            if let Some(team) = self.cpu_team.as_mut() {
                let tokens = self.verify_batch.clone();
                let state = self.state.take().expect("llm state missing");
                self.cpu_state_dirty = true;
                team.dispatch(state, CpuJobOp::VerifyBatch { tokens });
                self.waiting_busy_cores = false;
                self.inflight_kind = Some(InflightCpuKind::DecodeSpecVerify { base_pos });
                return false;
            }
            self.waiting_busy_cores = true;
            self.cpu_state_dirty = true;
            let runner = BspFallbackRunner::new(self.active_api_conn);
            let st = self.state.as_deref_mut().expect("llm state missing");
            let res =
                self.model
                    .forward_batch(&self.verify_batch, st, &runner, LogitsMode::All, true);
            self.finish_spec_verify(base_pos, piece, res)
        }
    }
}
