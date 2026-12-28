use alloc::string::String;

use cranos_llm::{CANCELLED_ERR, INKLING2_MAX_BATCH, LogitsMode, ParallelRunner};
use cranos_runtime::model_load::UploadPriority;
use cranos_runtime::vram_layout::remaining_step_budget_ns;

use crate::cpu;
use crate::kprintln;
use crate::llm_worker::{CpuJobOp, LlmCpuTeam};
use crate::tools;

use super::prompt::Prompt;
use super::types::*;

impl LlmSession {
    pub(super) fn reconcile_compute(&mut self) -> Result<(), &'static str> {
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

    pub(super) fn recover_lost_shared_gpu(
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

    pub(super) fn step_inner(&mut self, piece: &mut String) -> bool {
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
            } => {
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
                    let plan = crate::vram_arbiter::plan_inference_chunk_for_model(
                        rem.min(batch_limit),
                        true,
                    );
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
                    if let Err(e) = crate::nvgpu_qwen4::begin_forward_batch(
                        q4,
                        slice,
                        pos0,
                        bmode,
                        true,
                        inject_skip,
                    ) {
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
            SessionPhase::Generating => {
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
                                self.inflight_gpu =
                                    Some(InflightGpuKind::DraftTokens { anchor_tok: tok });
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
                    let res = self.model.forward_batch(
                        &self.verify_batch,
                        st,
                        &runner,
                        LogitsMode::All,
                        true,
                    );
                    self.finish_spec_verify(base_pos, piece, res)
                }
            }
        }
    }

    pub(super) fn finish_prefill_slice(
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

    pub(super) fn continue_after_qwen4_draft(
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

    pub(super) fn begin_dense_token(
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

    pub(super) fn advance_inflight_gpu(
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

    pub(super) fn apply_gpu_step(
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

    pub(super) fn finish_qwen4_spec_verify(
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
    pub(super) fn finish_qwen4_spec_commit(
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

    pub(super) fn run_decode_single(
        &mut self,
        tok: u32,
        tool_ready: bool,
        piece: &mut String,
        tick_t0: u64,
        step_budget_ns: u64,
    ) -> bool {
        if !self.use_cpu_backend() {
            if self.inference.gpu_attached()
                && crate::nvgpu_qwen4::is_active()
                && self.model.qwen4exp().is_some()
            {
                let pos = self.state_pos();
                let greedy_only = self.use_greedy_sampling();
                let bmode = if greedy_only {
                    crate::nvgpu_qwen4::BatchLogitsMode::AllGreedy
                } else {
                    crate::nvgpu_qwen4::BatchLogitsMode::AllLogits
                };
                self.gpu_greedy_tok = None;
                let q4 = self.model.qwen4exp().unwrap();
                if let Err(e) =
                    crate::nvgpu_qwen4::begin_forward_batch(q4, &[tok], pos, bmode, true, 0)
                {
                    kprintln!("[nvgpu-qwen4] decode begin_forward_batch error: {}", e);
                    self.waiting_busy_cores = false;
                    if crate::nvgpu_exec::is_shared_compute_lost() {
                        self.kv_tokens.push(tok);
                        return self.recover_lost_shared_gpu(piece, None, false);
                    }
                    return self.finish_decode_single(
                        tok,
                        tool_ready,
                        piece,
                        Err("gpu forward failed"),
                    );
                }
                return self.advance_inflight_gpu(
                    InflightGpuKind::DecodeSingle {
                        tok,
                        pos,
                        tool_ready,
                        greedy_only,
                    },
                    piece,
                    tick_t0,
                    step_budget_ns,
                );
            }
            let kind = InflightGpuKind::DecodeSingle {
                tok,
                pos: self.state_pos(),
                tool_ready,
                greedy_only: self.use_greedy_sampling(),
            };
            return self.begin_dense_token(kind, tok, piece, tick_t0, step_budget_ns);
        }
        self.gpu_greedy_tok = None;
        if let Some(team) = self.cpu_team.as_mut() {
            let state = self.state.take().expect("llm state missing");
            self.cpu_state_dirty = true;
            team.dispatch(
                state,
                CpuJobOp::ForwardToken {
                    token: tok,
                    compute_logits: true,
                },
            );
            self.waiting_busy_cores = false;
            self.inflight_kind = Some(InflightCpuKind::DecodeSingle { tok, tool_ready });
            return false;
        }
        self.waiting_busy_cores = true;
        self.cpu_state_dirty = true;
        let runner = BspFallbackRunner::new(self.active_api_conn);
        let st = self.state.as_deref_mut().expect("llm state missing");
        let res = self.model.forward_token(tok, st, &runner, true);
        self.finish_decode_single(tok, tool_ready, piece, res)
    }

    pub(super) fn finish_decode_single(
        &mut self,
        tok: u32,
        tool_ready: bool,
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
        self.kv_tokens.push(tok);
        self.metrics.kv_pos = self.state_pos();
        if tool_ready {
            if let Some(finished) = self.dispatch_pending_tool(piece) {
                return finished;
            }
            // Tool hop limit or context limit reached: continue cleanly from sampled token
            // without ever double-forwarding `tok`.
            self.next_token = self.sample_next_token();
            return false;
        }
        self.next_token = self.sample_next_token();
        if let Some(rc) = &mut self.routecrack {
            rc.record_step(&[], 0, &[]);
        }
        self.update_live_metrics();
        false
    }

    pub(super) fn finish_spec_verify(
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

    pub(super) fn use_greedy_sampling(&self) -> bool {
        self.sampler.temperature <= 0.0
            || matches!(
                self.stream_mode,
                InklingStreamMode::Header
                    | InklingStreamMode::ToolJson
                    | InklingStreamMode::XmlTool
                    | InklingStreamMode::QwenTool
            )
    }

    pub(super) fn sample_next_token(&mut self) -> u32 {
        if let Some(t) = self.gpu_greedy_tok.take() {
            return t;
        }
        let st = self.state.as_deref_mut().expect("llm state missing");
        if matches!(
            self.stream_mode,
            InklingStreamMode::Header | InklingStreamMode::ToolJson | InklingStreamMode::XmlTool
        ) {
            self.sampler.sample_greedy(&st.logits)
        } else {
            self.sampler.sample(&mut st.logits, &self.generated_tokens)
        }
    }

    pub(super) fn finish_generation(&mut self) {
        self.retire_cpu_team_nonblocking();
        self.compute_pool_claim = None;
        self.waiting_busy_cores = false;
        self.phase = SessionPhase::Idle;
        self.update_live_metrics();
        self.metrics.kv_pos = self.state_pos();
        let spec_label = if self.inference.gpu_attached() && crate::nvgpu_qwen4::has_dflash() {
            "DF2"
        } else {
            "RC2"
        };
        kprintln!(
            "[llm] Done: {} tok | ctx={} | TTFT={}ms | {}.{} tok/s | {}.{} GB/s | gpu={} | {}={}/{} ({}%) | LoopCD={} | tools={}",
            self.metrics.tokens_generated,
            self.metrics.kv_pos,
            self.metrics.last_ttft_ms,
            self.metrics.last_tok_per_sec_x10 / 10,
            self.metrics.last_tok_per_sec_x10 % 10,
            self.metrics.last_gb_per_sec_x10 / 10,
            self.metrics.last_gb_per_sec_x10 % 10,
            self.inference.gpu_attached() && crate::nvgpu_llm::is_active(),
            spec_label,
            self.metrics.spec_accepted,
            self.metrics.spec_drafted,
            self.metrics.spec_accept_pct,
            self.state_loopcd_label(),
            self.metrics.tool_calls,
        );
        if self.inference.gpu_attached()
            && let Some(pl) = crate::nvgpu_qwen4::prof_line()
        {
            kprintln!("[nvgpu-qwen4] decode: {}", pl);
        }
    }

    pub(super) fn update_live_metrics(&mut self) {
        let elapsed_ns = cpu::now_nanos().saturating_sub(self.t_decode_start_ns);
        let n = self.generated_tokens.len() as u128;
        if elapsed_ns > 0 && n > 0 {
            let tok_x10 = (n * 10_000_000_000u128) / (elapsed_ns as u128);
            self.metrics.last_tok_per_sec_x10 = tok_x10 as u64;
            let bytes = n * (self.model.bytes_per_token() as u128);
            let gb_x10 = (bytes * 10u128) / (elapsed_ns as u128);
            self.metrics.last_gb_per_sec_x10 = gb_x10 as u64;
        }
    }
}
