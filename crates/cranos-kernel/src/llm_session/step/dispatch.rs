use alloc::string::String;

use cranos_llm::{INKLING2_MAX_BATCH, LogitsMode, ParallelRunner};
use cranos_runtime::model_load::UploadPriority;
use cranos_runtime::vram_layout::remaining_step_budget_ns;

use super::super::types::*;
use crate::cpu;
use crate::kprintln;
use crate::llm_worker::{CpuJobOp, LlmCpuTeam};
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

    pub(in super::super) fn step_inner(&mut self, piece: &mut String) -> bool {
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

    fn step_prefill(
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

    fn step_generating(&mut self, piece: &mut String, tick_t0: u64, step_budget_ns: u64) -> bool {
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
