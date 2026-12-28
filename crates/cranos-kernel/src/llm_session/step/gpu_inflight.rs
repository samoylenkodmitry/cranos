use alloc::string::String;

use cranos_runtime::vram_layout::remaining_step_budget_ns;

use super::super::types::*;
use crate::cpu;
use crate::kprintln;

impl LlmSession {
    pub(in super::super) fn begin_dense_token(
        &mut self,
        kind: InflightGpuKind,
        tok: u32,
        piece: &mut String,
        tick_t0: u64,
        step_budget_ns: u64,
    ) -> bool {
        use crate::nvgpu_llm::Output;
        let output = match &kind {
            InflightGpuKind::Prefill {
                is_final_slice: false,
                ..
            } => Output::Skip,
            InflightGpuKind::Prefill {
                greedy_only: true, ..
            }
            | InflightGpuKind::DecodeSingle {
                greedy_only: true, ..
            } => Output::Greedy,
            _ => Output::Logits,
        };
        self.gpu_greedy_tok = None;
        let step = crate::nvgpu_llm::begin_token(tok, self.state_pos(), output)
            .map(|()| crate::nvgpu_qwen4::ForwardStep::Pending);
        self.apply_gpu_step(kind, piece, step, tick_t0, step_budget_ns)
    }

    pub(in super::super) fn advance_inflight_gpu(
        &mut self,
        kind: InflightGpuKind,
        piece: &mut String,
        tick_t0: u64,
        step_budget_ns: u64,
    ) -> bool {
        if crate::nvgpu_llm::token_pending() {
            use crate::nvgpu_qwen4::ForwardStep;
            use core::task::Poll;
            let state = self.state.as_deref_mut().expect("llm state missing");
            let step = crate::nvgpu_llm::poll_token(&mut state.logits).map(|poll| match poll {
                Poll::Pending => ForwardStep::Pending,
                Poll::Ready(greedy) => {
                    let mut tokens = [0; _];
                    tokens[0] = greedy.unwrap_or_default();
                    ForwardStep::Done(tokens)
                }
            });
            return self.apply_gpu_step(kind, piece, step, tick_t0, step_budget_ns);
        }
        let budget_ns =
            remaining_step_budget_ns(cpu::now_nanos().saturating_sub(tick_t0), step_budget_ns);
        if budget_ns == 0 {
            self.inflight_gpu = Some(kind);
            self.waiting_busy_cores = false;
            return false;
        }
        match kind {
            InflightGpuKind::DraftTokens { anchor_tok } => {
                match crate::nvgpu_qwen4::step_draft_tokens(&mut self.draft_buf, budget_ns) {
                    Ok(crate::nvgpu_qwen4::DraftStep::Pending) => {
                        self.inflight_gpu = Some(InflightGpuKind::DraftTokens { anchor_tok });
                        self.waiting_busy_cores = false;
                        return false;
                    }
                    Ok(crate::nvgpu_qwen4::DraftStep::Done) => {
                        return self.continue_after_qwen4_draft(
                            anchor_tok,
                            piece,
                            tick_t0,
                            step_budget_ns,
                        );
                    }
                    Err(e) => {
                        kprintln!("[nvgpu-dflash2] step_draft_tokens error: {}", e);
                        self.draft_buf.clear();
                        self.waiting_busy_cores = false;
                        if crate::nvgpu_exec::is_shared_compute_lost() {
                            self.kv_tokens.push(anchor_tok);
                            return self.recover_lost_shared_gpu(piece, None, false);
                        }
                        return self.run_decode_single(
                            anchor_tok,
                            false,
                            piece,
                            tick_t0,
                            step_budget_ns,
                        );
                    }
                }
            }
            InflightGpuKind::CommitSpec {
                base_pos,
                draft_len,
                accepted,
                final_next,
                hit_stop,
                hit_tool,
                greedy_only,
                greedy_out,
            } => match crate::nvgpu_qwen4::step_commit_batch(budget_ns) {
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
                    return false;
                }
                Ok(crate::nvgpu_qwen4::CommitStep::Done) => {
                    return self.finish_qwen4_spec_commit(
                        base_pos,
                        draft_len,
                        accepted,
                        final_next,
                        hit_stop,
                        hit_tool,
                        greedy_only,
                        greedy_out,
                        piece,
                    );
                }
                Err(e) => {
                    kprintln!("[nvgpu-qwen4] step_commit_batch error: {}", e);
                    self.waiting_busy_cores = false;
                    if crate::nvgpu_exec::is_shared_compute_lost() {
                        self.kv_tokens
                            .extend_from_slice(&self.verify_batch[..accepted + 1]);
                        let preserve = (!hit_stop && !hit_tool).then_some(final_next);
                        return self.recover_lost_shared_gpu(piece, preserve, false);
                    }
                    self.finish_generation();
                    return true;
                }
            },
            _ => {}
        }
        let Some(q4) = self.model.qwen4exp() else {
            self.abort_inflight_gpu();
            self.waiting_busy_cores = false;
            return false;
        };
        let vocab = self.model.config.vocab_size;
        let b_tok_spec = self.verify_batch.len();
        let step_res = match &kind {
            InflightGpuKind::Prefill {
                is_final_slice,
                greedy_only,
                ..
            } => {
                let state = self.state.as_deref_mut().expect("llm state missing");
                let logits_dst = if *is_final_slice && !*greedy_only {
                    Some(state.logits.as_mut_slice())
                } else {
                    None
                };
                crate::nvgpu_qwen4::step_forward_batch(q4, logits_dst, budget_ns)
            }
            InflightGpuKind::DecodeSingle { greedy_only, .. } => {
                let state = self.state.as_deref_mut().expect("llm state missing");
                let logits_dst = if !*greedy_only {
                    Some(state.logits.as_mut_slice())
                } else {
                    None
                };
                crate::nvgpu_qwen4::step_forward_batch(q4, logits_dst, budget_ns)
            }
            InflightGpuKind::DecodeSpecVerify { greedy_only, .. } => {
                let logits_dst = if *greedy_only {
                    None
                } else {
                    Some(&mut self.qwen4_spec_logits[..b_tok_spec * vocab])
                };
                crate::nvgpu_qwen4::step_forward_batch(q4, logits_dst, budget_ns)
            }
            InflightGpuKind::DraftTokens { .. } | InflightGpuKind::CommitSpec { .. } => {
                unreachable!()
            }
        };

        self.apply_gpu_step(kind, piece, step_res, tick_t0, step_budget_ns)
    }

    pub(in super::super) fn apply_gpu_step(
        &mut self,
        kind: InflightGpuKind,
        piece: &mut String,
        step_res: Result<crate::nvgpu_qwen4::ForwardStep, String>,
        tick_t0: u64,
        step_budget_ns: u64,
    ) -> bool {
        match step_res {
            Ok(crate::nvgpu_qwen4::ForwardStep::Pending) => {
                self.inflight_gpu = Some(kind);
                self.waiting_busy_cores = false;
                false
            }
            Ok(crate::nvgpu_qwen4::ForwardStep::Done(greedy_out)) => {
                self.waiting_busy_cores = false;
                match kind {
                    InflightGpuKind::Prefill {
                        slice_end,
                        total,
                        kv_base,
                        is_tool,
                        pos0,
                        slice_len,
                        greedy_only,
                        ..
                    } => {
                        if greedy_only {
                            self.gpu_greedy_tok = Some(greedy_out[0]);
                        }
                        self.state_mut().set_pos(pos0 + slice_len);
                        self.finish_prefill_slice(slice_end, total, kv_base, is_tool, piece, Ok(()))
                    }
                    InflightGpuKind::DecodeSingle {
                        tok,
                        pos,
                        tool_ready,
                        greedy_only,
                    } => {
                        if greedy_only {
                            self.gpu_greedy_tok = Some(greedy_out[0]);
                        }
                        self.state_mut().set_pos(pos + 1);
                        self.finish_decode_single(tok, tool_ready, piece, Ok(()))
                    }
                    InflightGpuKind::DecodeSpecVerify {
                        base_pos,
                        greedy_only,
                    } => self.finish_qwen4_spec_verify(
                        base_pos,
                        greedy_only,
                        greedy_out,
                        piece,
                        tick_t0,
                        step_budget_ns,
                    ),
                    InflightGpuKind::DraftTokens { .. } | InflightGpuKind::CommitSpec { .. } => {
                        unreachable!()
                    }
                }
            }
            Err(e) => {
                self.waiting_busy_cores = false;
                match kind {
                    InflightGpuKind::Prefill {
                        slice_end,
                        total,
                        kv_base,
                        is_tool,
                        ..
                    } => {
                        kprintln!("[nvgpu-llm] prefill error: {}", e);
                        if crate::nvgpu_exec::is_shared_compute_lost() {
                            return self.recover_lost_shared_gpu(piece, None, true);
                        }
                        self.finish_prefill_slice(
                            slice_end,
                            total,
                            kv_base,
                            is_tool,
                            piece,
                            Err("nvgpu-qwen4 prefill failed"),
                        )
                    }
                    InflightGpuKind::DecodeSingle {
                        tok, tool_ready, ..
                    } => {
                        kprintln!("[nvgpu-llm] decode error: {}", e);
                        if crate::nvgpu_exec::is_shared_compute_lost() {
                            self.kv_tokens.push(tok);
                            return self.recover_lost_shared_gpu(piece, None, false);
                        }
                        self.finish_decode_single(tok, tool_ready, piece, Err("gpu forward failed"))
                    }
                    InflightGpuKind::DecodeSpecVerify { .. } => {
                        kprintln!("[nvgpu-qwen4] verify forward_batch error: {}", e);
                        if crate::nvgpu_exec::is_shared_compute_lost() {
                            if let Some(&tok) = self.verify_batch.first() {
                                self.kv_tokens.push(tok);
                            }
                            return self.recover_lost_shared_gpu(piece, None, false);
                        }
                        self.finish_generation();
                        true
                    }
                    InflightGpuKind::DraftTokens { .. } | InflightGpuKind::CommitSpec { .. } => {
                        unreachable!()
                    }
                }
            }
        }
    }
}
