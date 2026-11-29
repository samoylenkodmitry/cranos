use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::{
    INKLING2_MAX_BATCH, InferenceState, LogitsMode, LoopCdMode, Model, ParallelRunner,
    RouteCrackEngine, Sampler, Utf8StreamDecoder,
};

use crate::cpu;
use crate::kprintln;
use crate::smp;

pub struct SmpRunner {
    workers: usize,
}

impl SmpRunner {
    pub fn new(workers: usize) -> Self {
        Self {
            workers: workers.max(1),
        }
    }
}

impl ParallelRunner for SmpRunner {
    fn worker_count(&self) -> usize {
        self.workers
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        smp::parallel_run(self.workers, &|wid, total| work(wid, total));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionPhase {
    Idle,
    Prefilling { done: usize, total: usize },
    Generating,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PerfMetrics {
    pub last_ttft_ms: u64,
    pub last_tok_per_sec_x10: u64, // fixed-point tenths (e.g. 495 = 49.5 tok/s)
    pub last_gb_per_sec_x10: u64,  // fixed-point tenths
    pub tokens_generated: usize,
    pub prompt_tokens: usize,
    pub total_tokens_ever: usize,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
    pub spec_accept_pct: u32,
}

pub struct LlmSession {
    model: Model<'static>,
    state: InferenceState,
    prefill_runner: SmpRunner,
    decode_runner: SmpRunner,
    routecrack: Option<RouteCrackEngine>,
    draft_buf: Vec<u32>,
    verify_batch: Vec<u32>,
    committed_buf: Vec<u32>,
    sampler: Sampler,
    decoder: Utf8StreamDecoder,
    phase: SessionPhase,
    pending_prompt: Vec<u32>,
    prompt_cursor: usize,
    generated_tokens: Vec<u32>,
    max_gen_tokens: usize,
    next_token: u32,
    t_start_ns: u64,
    t_decode_start_ns: u64,
    pub metrics: PerfMetrics,
    pub parse_ms: u64,
}

impl LlmSession {
    /// Parses a GGUF buffer already resident in 1 GiB huge-page physical RAM.
    ///
    /// # Safety
    /// `phys_addr..phys_addr+size` must remain mapped and immutable for `'static`.
    pub unsafe fn load_from_phys(
        phys_addr: u64,
        size: u64,
        max_seq_len: usize,
    ) -> Result<Self, &'static str> {
        let t0 = cpu::now_nanos();
        let bytes: &'static [u8] =
            unsafe { core::slice::from_raw_parts(phys_addr as *const u8, size as usize) };
        let model = Model::load(bytes, max_seq_len)?;
        let state = model.new_state();
        let parse_ms = cpu::now_nanos().saturating_sub(t0) / 1_000_000;

        // Physical P-cores for batched prefill; for MoE models on >8-core dual-CCD CPUs
        // (such as Ryzen 9 3950X 16-core), cap N=1 decode at 8 physical cores to avoid
        // cross-CCD Infinity Fabric thrashing while keeping all P-cores for prefill!
        let all_phys = smp::physical_cores().min(smp::online_cores()).max(1);
        let decode_workers = if model.config.is_moe && all_phys > 8 {
            8
        } else {
            all_phys
        };

        let routecrack = if model.supports_batched_spec() {
            let heavy_moe = model.config.total_weight_bytes > 35 * 1024 * 1024 * 1024;
            Some(RouteCrackEngine::new(heavy_moe))
        } else {
            None
        };

        kprintln!(
            "[llm] Loaded {} ({}) in {}ms: {}P/{}L dim={} ffn={} experts={}/{} heads={}/{} bytes/tok={}MiB prefill={}c decode={}c rc2={}",
            model.config.name,
            model.config.arch,
            parse_ms,
            model.config.n_layers,
            model.config.n_logical_layers,
            model.config.embed_dim,
            model.config.ffn_dim,
            model.config.n_experts_used,
            model.config.n_experts,
            model.config.n_heads,
            model.config.n_kv_heads,
            model.bytes_per_token() / (1024 * 1024),
            all_phys,
            decode_workers,
            routecrack.is_some(),
        );

        Ok(Self {
            model,
            state,
            prefill_runner: SmpRunner::new(all_phys),
            decode_runner: SmpRunner::new(decode_workers),
            routecrack,
            draft_buf: Vec::with_capacity(8),
            verify_batch: Vec::with_capacity(8),
            committed_buf: Vec::with_capacity(8),
            sampler: Sampler::chat(cpu::now_nanos()),
            decoder: Utf8StreamDecoder::default(),
            phase: SessionPhase::Idle,
            pending_prompt: Vec::new(),
            prompt_cursor: 0,
            generated_tokens: Vec::new(),
            max_gen_tokens: 256,
            next_token: 0,
            t_start_ns: 0,
            t_decode_start_ns: 0,
            metrics: PerfMetrics::default(),
            parse_ms,
        })
    }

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

    pub fn logical_layers(&self) -> usize {
        self.model.config.n_logical_layers
    }

    pub fn physical_layers(&self) -> usize {
        self.model.config.n_layers
    }

    pub fn experts_info(&self) -> (usize, usize) {
        (self.model.config.n_experts_used, self.model.config.n_experts)
    }

    pub fn has_routecrack(&self) -> bool {
        self.routecrack.is_some()
    }

    pub fn cycle_loopcd_mode(&mut self) -> LoopCdMode {
        let next = match self.state.loopcd_mode() {
            LoopCdMode::Off => LoopCdMode::hidden_default(),
            LoopCdMode::Hidden { .. } => LoopCdMode::logits_adaptive_default(),
            _ => LoopCdMode::Off,
        };
        self.state.set_loopcd_mode(next);
        next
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

    pub fn stop(&mut self) {
        self.phase = SessionPhase::Idle;
    }

    pub fn clear_context(&mut self) {
        self.phase = SessionPhase::Idle;
        self.state.reset();
        if let Some(rc) = &mut self.routecrack {
            rc.clear();
        }
        self.pending_prompt.clear();
        self.generated_tokens.clear();
        self.decoder.clear();
    }

    pub fn start_chat(
        &mut self,
        turns: &[(bool, &str)],
        enable_thinking: bool,
        greedy: bool,
        max_tokens: usize,
    ) {
        self.state.reset();
        if let Some(rc) = &mut self.routecrack {
            rc.clear();
        }
        self.decoder.clear();
        self.generated_tokens.clear();
        self.sampler = if greedy {
            Sampler::greedy()
        } else {
            Sampler::chat(cpu::now_nanos())
        };
        let system = "You are CranOS, a bare-metal Rust AI operating system running directly on x86_64 hardware with Cranpose UI and zero Linux overhead. Be clear, technical, and concise.";
        let tokens = self
            .model
            .tokenizer
            .encode_chat_turns(system, turns, enable_thinking);

        if let Some(rc) = &mut self.routecrack {
            rc.observe_tokens(&tokens);
        }

        self.metrics.prompt_tokens = tokens.len();
        self.metrics.tokens_generated = 0;
        self.metrics.spec_drafted = 0;
        self.metrics.spec_accepted = 0;
        self.metrics.spec_accept_pct = 0;
        self.pending_prompt = tokens;
        self.prompt_cursor = 0;
        self.max_gen_tokens = max_tokens;
        self.t_start_ns = cpu::now_nanos();
        self.t_decode_start_ns = 0;
        self.phase = if self.pending_prompt.is_empty() {
            SessionPhase::Idle
        } else {
            SessionPhase::Prefilling {
                done: 0,
                total: self.pending_prompt.len(),
            }
        };
    }

    /// Advances inference by one cooperative step (a batched prefill slice or one
    /// direct/RouteCrack 2.0 speculative decode round) so Core 0 keeps input polling
    /// and Cranpose UI rendering live and responsive at all times.
    pub fn step(&mut self) -> (Option<String>, bool) {
        match self.phase {
            SessionPhase::Idle => (None, false),
            SessionPhase::Prefilling { total, .. } => {
                let batch_limit = if self.model.supports_batched_spec() {
                    INKLING2_MAX_BATCH
                } else {
                    4
                };
                let slice_end = (self.prompt_cursor + batch_limit).min(total);
                let is_final_slice = slice_end >= total;
                let mode = if is_final_slice {
                    LogitsMode::Last
                } else {
                    LogitsMode::None
                };

                if self
                    .model
                    .forward_batch(
                        &self.pending_prompt[self.prompt_cursor..slice_end],
                        &mut self.state,
                        &self.prefill_runner,
                        mode,
                        false,
                    )
                    .is_err()
                {
                    self.phase = SessionPhase::Idle;
                    return (Some(String::from("\n[context limit reached]")), true);
                }

                self.prompt_cursor = slice_end;
                if is_final_slice {
                    let now = cpu::now_nanos();
                    self.metrics.last_ttft_ms = now.saturating_sub(self.t_start_ns) / 1_000_000;
                    self.t_decode_start_ns = now;
                    self.next_token = self
                        .sampler
                        .sample(&mut self.state.logits, &self.generated_tokens);
                    self.phase = SessionPhase::Generating;
                } else {
                    self.phase = SessionPhase::Prefilling {
                        done: self.prompt_cursor,
                        total,
                    };
                }
                (None, false)
            }
            SessionPhase::Generating => {
                let tok = self.next_token;
                if self.model.tokenizer.is_stop_token(tok)
                    || self.generated_tokens.len() >= self.max_gen_tokens
                {
                    self.finish_generation();
                    return (None, true);
                }

                self.generated_tokens.push(tok);
                self.metrics.tokens_generated = self.generated_tokens.len();
                self.metrics.total_tokens_ever += 1;

                let mut piece = String::new();
                let bytes = self.model.tokenizer.decode_token_bytes(tok);
                piece.push_str(&self.decoder.push_bytes(&bytes));

                if self.generated_tokens.len() >= self.max_gen_tokens {
                    self.finish_generation();
                    return (if piece.is_empty() { None } else { Some(piece) }, true);
                }

                // RouteCrack 2.0 draftless speculative decode when supported
                self.draft_buf.clear();
                if let Some(rc) = &mut self.routecrack {
                    rc.observe_tokens(&[tok]);
                    rc.propose_draft(&mut self.draft_buf);
                    let remaining = self.max_gen_tokens.saturating_sub(self.generated_tokens.len());
                    let max_ctx_left = self
                        .model
                        .config
                        .max_seq_len
                        .saturating_sub(self.state.pos() + 1);
                    let max_draft = remaining.min(max_ctx_left);
                    if self.draft_buf.len() > max_draft {
                        self.draft_buf.truncate(max_draft);
                    }
                }

                if self.draft_buf.is_empty() {
                    if self
                        .model
                        .forward_token(tok, &mut self.state, &self.decode_runner, true)
                        .is_err()
                    {
                        self.finish_generation();
                        return (if piece.is_empty() { None } else { Some(piece) }, true);
                    }
                    self.next_token = self
                        .sampler
                        .sample(&mut self.state.logits, &self.generated_tokens);
                    if let Some(rc) = &mut self.routecrack {
                        rc.record_step(&[], 0, &[]);
                    }
                } else {
                    self.verify_batch.clear();
                    self.verify_batch.push(tok);
                    self.verify_batch.extend_from_slice(&self.draft_buf);
                    let base_pos = self.state.pos();
                    // Multi-token verification benefits from full physical core count.
                    if self
                        .model
                        .forward_batch(
                            &self.verify_batch,
                            &mut self.state,
                            &self.prefill_runner,
                            LogitsMode::All,
                            true,
                        )
                        .is_err()
                    {
                        self.finish_generation();
                        return (if piece.is_empty() { None } else { Some(piece) }, true);
                    }

                    self.committed_buf.clear();
                    let mut accepted = 0usize;
                    let mut final_next = 0u32;
                    let mut hit_stop = false;

                    for i in 0..self.draft_buf.len() {
                        let target_tok = self
                            .sampler
                            .sample(self.state.batch_logits_mut(i), &self.generated_tokens);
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
                            let b = self.model.tokenizer.decode_token_bytes(target_tok);
                            piece.push_str(&self.decoder.push_bytes(&b));
                        } else {
                            final_next = target_tok;
                            break;
                        }
                    }

                    if !hit_stop && accepted == self.draft_buf.len() {
                        final_next = self.sampler.sample(
                            self.state.batch_logits_mut(self.draft_buf.len()),
                            &self.generated_tokens,
                        );
                    } else {
                        self.state
                            .rollback_to_batch_step(accepted, base_pos + accepted + 1);
                    }

                    if let Some(rc) = &mut self.routecrack {
                        rc.record_step(&self.draft_buf, accepted, &self.committed_buf);
                        self.metrics.spec_drafted = rc.stats.total_drafted;
                        self.metrics.spec_accepted = rc.stats.total_accepted;
                        self.metrics.spec_accept_pct = rc.stats.accept_pct();
                    }

                    self.next_token = final_next;
                    if hit_stop {
                        self.finish_generation();
                        return (if piece.is_empty() { None } else { Some(piece) }, true);
                    }
                }

                self.update_live_metrics();
                (if piece.is_empty() { None } else { Some(piece) }, false)
            }
        }
    }

    fn finish_generation(&mut self) {
        self.phase = SessionPhase::Idle;
        self.update_live_metrics();
        kprintln!(
            "[llm] Done: {} tok | TTFT={}ms | {}.{} tok/s | {}.{} GB/s | RC2={}/{} ({}%) | LoopCD={}",
            self.metrics.tokens_generated,
            self.metrics.last_ttft_ms,
            self.metrics.last_tok_per_sec_x10 / 10,
            self.metrics.last_tok_per_sec_x10 % 10,
            self.metrics.last_gb_per_sec_x10 / 10,
            self.metrics.last_gb_per_sec_x10 % 10,
            self.metrics.spec_accepted,
            self.metrics.spec_drafted,
            self.metrics.spec_accept_pct,
            self.state.loopcd_mode().label(),
        );
    }

    fn update_live_metrics(&mut self) {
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
