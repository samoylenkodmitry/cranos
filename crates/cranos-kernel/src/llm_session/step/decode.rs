use alloc::string::String;

use cranos_llm::CANCELLED_ERR;

use super::super::types::*;
use crate::cpu;
use crate::kprintln;
use crate::llm_worker::CpuJobOp;

impl LlmSession {
    pub(in super::super) fn run_decode_single(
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

    pub(in super::super) fn finish_decode_single(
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

    pub(in super::super) fn use_greedy_sampling(&self) -> bool {
        self.sampler.temperature <= 0.0
            || matches!(
                self.stream_mode,
                InklingStreamMode::Header
                    | InklingStreamMode::ToolJson
                    | InklingStreamMode::XmlTool
                    | InklingStreamMode::QwenTool
            )
    }

    pub(in super::super) fn sample_next_token(&mut self) -> u32 {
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

    pub(in super::super) fn finish_generation(&mut self) {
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

    pub(in super::super) fn update_live_metrics(&mut self) {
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
