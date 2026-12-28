use alloc::string::String;

use cranos_llm::CANCELLED_ERR;
use cranos_runtime::vram_layout::remaining_step_budget_ns;

use super::super::types::*;
use crate::cpu;
use crate::kprintln;

impl LlmSession {
    pub(in super::super) fn finish_qwen4_spec_verify(
        &mut self,
        base_pos: usize,
        greedy_only: bool,
        greedy_out: [u32; 8],
        piece: &mut String,
        tick_t0: u64,
        step_budget_ns: u64,
    ) -> bool {
        let vocab = self.model.config.vocab_size;
        let use_greedy = self.use_greedy_sampling();
        let draft_len = self.draft_buf.len();
        let mut accepted = 0usize;
        let mut final_next = 0u32;
        let mut hit_stop = false;
        let mut hit_tool = false;
        for i in 0..draft_len {
            let target_tok = if greedy_only {
                greedy_out[i]
            } else if use_greedy {
                self.sampler
                    .sample_greedy(&self.qwen4_spec_logits[i * vocab..(i + 1) * vocab])
            } else {
                self.sampler.sample(
                    &mut self.qwen4_spec_logits[i * vocab..(i + 1) * vocab],
                    &self.generated_tokens,
                )
            };
            if target_tok == self.draft_buf[i] {
                accepted += 1;
                if self.model.tokenizer.is_stop_token(target_tok) {
                    hit_stop = true;
                    final_next = target_tok;
                    break;
                }
                self.generated_tokens.push(target_tok);
                self.metrics.tokens_generated = self.generated_tokens.len();
                self.metrics.total_tokens_ever += 1;
                let text_hint = (draft_len - i).saturating_mul(8).max(16);
                if self.consume_generated_token(target_tok, piece, text_hint) {
                    hit_tool = true;
                    break;
                }
            } else {
                final_next = target_tok;
                break;
            }
        }

        if !hit_stop && !hit_tool && accepted == draft_len {
            let last = draft_len;
            final_next = if greedy_only {
                greedy_out[last]
            } else if use_greedy {
                self.sampler
                    .sample_greedy(&self.qwen4_spec_logits[last * vocab..(last + 1) * vocab])
            } else {
                self.sampler.sample(
                    &mut self.qwen4_spec_logits[last * vocab..(last + 1) * vocab],
                    &self.generated_tokens,
                )
            };
        }

        let rem =
            remaining_step_budget_ns(cpu::now_nanos().saturating_sub(tick_t0), step_budget_ns);
        match crate::nvgpu_qwen4::begin_commit_batch(accepted + 1, rem) {
            Ok(crate::nvgpu_qwen4::CommitStep::Pending) => {
                self.inflight_gpu = Some(InflightGpuKind::CommitSpec {
                    base_pos,
                    draft_len,
                    accepted,
                    final_next,
                    hit_stop,
                    hit_tool,
                    greedy_only,
                    greedy_out,
                });
                self.waiting_busy_cores = false;
                false
            }
            Ok(crate::nvgpu_qwen4::CommitStep::Done) => self.finish_qwen4_spec_commit(
                base_pos,
                draft_len,
                accepted,
                final_next,
                hit_stop,
                hit_tool,
                greedy_only,
                greedy_out,
                piece,
            ),
            Err(e) => {
                kprintln!("[nvgpu-qwen4] commit_batch error: {}", e);
                if crate::nvgpu_exec::is_shared_compute_lost() {
                    self.kv_tokens
                        .extend_from_slice(&self.verify_batch[..accepted + 1]);
                    let preserve = (!hit_stop && !hit_tool).then_some(final_next);
                    return self.recover_lost_shared_gpu(piece, preserve, false);
                }
                self.finish_generation();
                true
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn finish_qwen4_spec_commit(
        &mut self,
        base_pos: usize,
        draft_len: usize,
        accepted: usize,
        mut final_next: u32,
        hit_stop: bool,
        hit_tool: bool,
        greedy_only: bool,
        greedy_out: [u32; 8],
        piece: &mut String,
    ) -> bool {
        let vocab = self.model.config.vocab_size;
        self.state_mut().set_pos(base_pos + accepted + 1);
        self.kv_tokens
            .extend_from_slice(&self.verify_batch[..accepted + 1]);
        self.metrics.kv_pos = self.state_pos();
        self.metrics.spec_drafted += draft_len as u64;
        self.metrics.spec_accepted += accepted as u64;
        self.metrics.spec_accept_pct = (self.metrics.spec_accepted * 100)
            .checked_div(self.metrics.spec_drafted)
            .unwrap_or(0) as u32;
        // Adaptive DFlash2 draft depth with two-level hysteresis to avoid wasted
        // routed MoE experts on low-acceptance code while keeping k=7 on math/edits.
        self.df2
            .record_batch(crate::nvgpu_qwen4::dflash_adaptive(), draft_len, accepted);

        match cranos_runtime::tool_completion::resolve_speculative_tool_step(
            hit_tool,
            accepted,
            final_next,
            &mut (&mut *self, &mut *piece),
            |(sess, piece)| sess.dispatch_pending_tool(piece),
            |(sess, _), idx| {
                if greedy_only {
                    greedy_out[idx]
                } else if sess.use_greedy_sampling() {
                    sess.sampler
                        .sample_greedy(&sess.qwen4_spec_logits[idx * vocab..(idx + 1) * vocab])
                } else {
                    sess.sampler.sample(
                        &mut sess.qwen4_spec_logits[idx * vocab..(idx + 1) * vocab],
                        &sess.generated_tokens,
                    )
                }
            },
        ) {
            cranos_runtime::tool_completion::SpeculativeToolStep::Return(finished) => {
                return finished;
            }
            cranos_runtime::tool_completion::SpeculativeToolStep::Continue(tok) => {
                final_next = tok;
            }
        }

        self.next_token = final_next;
        if hit_stop || self.generated_tokens.len() >= self.max_gen_tokens {
            if hit_stop
                && self.pending_tool_call.is_some()
                && let Some(finished) = self.dispatch_pending_tool(piece)
            {
                return finished;
            }
            self.hit_length = !hit_stop && self.generated_tokens.len() >= self.max_gen_tokens;
            self.finish_generation();
            return true;
        }

        self.update_live_metrics();
        false
    }

    pub(in super::super) fn finish_spec_verify(
        &mut self,
        base_pos: usize,
        piece: &mut String,
        res: Result<(), &'static str>,
    ) -> bool {
        if res == Err(CANCELLED_ERR) {
            crate::input::acknowledge_live_cancel();
            self.stop();
            return true;
        }
        if res.is_err() {
            self.finish_generation();
            return true;
        }

        self.committed_buf.clear();
        let draft_len = self.draft_buf.len();
        let mut accepted = 0usize;
        let mut final_next = 0u32;
        let mut hit_stop = false;
        let mut hit_tool = false;

        for i in 0..draft_len {
            let target_tok = {
                let st = self.state.as_deref_mut().expect("llm state missing");
                self.sampler
                    .sample(st.batch_logits_mut(i), &self.generated_tokens)
            };
            if target_tok == self.draft_buf[i] {
                accepted += 1;
                if self.model.tokenizer.is_stop_token(target_tok) {
                    hit_stop = true;
                    final_next = target_tok;
                    break;
                }
                self.generated_tokens.push(target_tok);
                self.metrics.tokens_generated = self.generated_tokens.len();
                self.metrics.total_tokens_ever += 1;
                self.committed_buf.push(target_tok);
                let text_hint = (draft_len - i).saturating_mul(8).max(16);
                if self.consume_generated_token(target_tok, piece, text_hint) {
                    hit_tool = true;
                    break;
                }
            } else {
                final_next = target_tok;
                break;
            }
        }

        if !hit_stop && !hit_tool && accepted == draft_len {
            let st = self.state.as_deref_mut().expect("llm state missing");
            final_next = self
                .sampler
                .sample(st.batch_logits_mut(draft_len), &self.generated_tokens);
        } else {
            self.state_mut()
                .rollback_to_batch_step(accepted, base_pos + accepted + 1);
        }
        self.kv_tokens
            .extend_from_slice(&self.verify_batch[..accepted + 1]);
        self.metrics.kv_pos = self.state_pos();

        if let Some(rc) = &mut self.routecrack {
            rc.record_step(&self.draft_buf, accepted, &self.committed_buf);
            self.metrics.spec_drafted = rc.stats.total_drafted;
            self.metrics.spec_accepted = rc.stats.total_accepted;
            self.metrics.spec_accept_pct = rc.stats.accept_pct();
        }

        match cranos_runtime::tool_completion::resolve_speculative_tool_step(
            hit_tool,
            accepted,
            final_next,
            &mut (&mut *self, &mut *piece),
            |(sess, piece)| sess.dispatch_pending_tool(piece),
            |(sess, _), idx| {
                let greedy = sess.use_greedy_sampling();
                let st = sess.state.as_deref_mut().expect("llm state missing");
                let logits = st.batch_logits_mut(idx);
                if greedy {
                    sess.sampler.sample_greedy(logits)
                } else {
                    sess.sampler.sample(logits, &sess.generated_tokens)
                }
            },
        ) {
            cranos_runtime::tool_completion::SpeculativeToolStep::Return(finished) => {
                return finished;
            }
            cranos_runtime::tool_completion::SpeculativeToolStep::Continue(tok) => {
                final_next = tok;
            }
        }

        self.next_token = final_next;
        if hit_stop {
            if self.pending_tool_call.is_some()
                && let Some(finished) = self.dispatch_pending_tool(piece)
            {
                return finished;
            }
            self.finish_generation();
            return true;
        }

        self.update_live_metrics();
        false
    }
}
