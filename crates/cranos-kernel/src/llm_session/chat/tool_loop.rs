use alloc::string::String;

use cranos_llm::ParallelRunner;
use cranos_runtime::kernel_session_docs_hotpath::push_tool_context_full_notice;

use crate::kprintln;
use crate::tools::{self, ToolContext};

use super::super::prompt::Prompt;
use super::super::types::*;

impl LlmSession {
    pub(in crate::llm_session) fn dispatch_pending_tool(
        &mut self,
        piece: &mut String,
    ) -> Option<bool> {
        let (mut name, mut json) = self.pending_tool_call.take()?;
        let ctx = ToolContext {
            model_name: &self.model.config.name,
            model_size_mib: self.model_size_mib(),
            kv_pos: self.state_pos(),
            max_seq_len: self.model.config.max_seq_len,
            is_looped: self.is_looped(),
            loopcd_label: self.state_loopcd_label(),
            prefill_cores: self.prefill_runner.worker_count(),
            decode_cores: self.decode_runner.worker_count(),
            caller: cranos_runtime::dev_loop::DevCaller::Llm,
        };
        let dispatched = cranos_runtime::tool_completion::dispatch_turn_tool(
            self.metrics.tool_calls,
            MAX_TOOL_HOPS_PER_TURN,
            tools::try_begin_invocation,
            || {
                let mut outcome = tools::execute_tool(&name, &json, &ctx);
                if let Some(receipt) = outcome.wait_for_build.take() {
                    cranos_runtime::tool_completion::DispatchedTool::PendingAsync((
                        receipt,
                        outcome.display_line,
                    ))
                } else {
                    cranos_runtime::tool_completion::DispatchedTool::Completed(outcome)
                }
            },
        );
        let result = match dispatched {
            cranos_runtime::tool_completion::TurnDispatchOutcome::RejectedHopLimit
            | cranos_runtime::tool_completion::TurnDispatchOutcome::RejectedQueueFull => None,
            cranos_runtime::tool_completion::TurnDispatchOutcome::PendingAsync {
                ticket,
                pending: (mut receipt, display_line),
            } => {
                receipt.attach_invocation(ticket);
                self.retire_cpu_team_nonblocking();
                self.pending_build = Some(receipt);
                piece.reserve(display_line.len() + 1);
                piece.push_str(&display_line);
                piece.push('\n');
                Some(false)
            }
            cranos_runtime::tool_completion::TurnDispatchOutcome::Completed {
                ticket,
                completed: outcome,
            } => {
                kprintln!(
                    "[tool] {}({}) -> {}",
                    outcome.resolved_name,
                    json,
                    outcome.result_text
                );
                Some(self.complete_tool(piece, ticket, outcome))
            }
        };
        if name.capacity() > self.tool_name.capacity() {
            name.clear();
            self.tool_name = name;
        }
        if json.capacity() > self.tool_json_buf.capacity() {
            json.clear();
            self.tool_json_buf = json;
        } else if json.capacity() > self.xml_json_buf.capacity() {
            json.clear();
            self.xml_json_buf = json;
        }
        result
    }

    pub(in crate::llm_session) fn complete_tool(
        &mut self,
        piece: &mut String,
        invocation: tools::PendingInvocation,
        outcome: tools::ToolOutcome,
    ) -> bool {
        if let Some(new_lcd) = outcome.loopcd_changed {
            self.state_mut().set_loopcd_mode(new_lcd);
            self.active_loopcd = new_lcd;
        }
        if let Some(pc) = outcome.prefill_cores_changed {
            self.prefill_runner = SmpRunner::new(pc);
        }
        if let Some(dc) = outcome.decode_cores_changed {
            self.decode_runner = SmpRunner::new(dc);
        }
        if let Some(mt) = outcome.max_tokens_changed {
            self.max_gen_tokens = mt;
        }

        piece.reserve(outcome.display_line.len() + 2);
        if !piece.is_empty() && !piece.ends_with('\n') {
            piece.push('\n');
        }
        piece.push_str(&outcome.display_line);
        piece.push('\n');

        // Commit authoritative completion, accounting, and UI effects exactly once before
        // deciding how the model continues in its remaining KV budget.
        let _ = tools::commit_outcome(invocation, &outcome);
        self.metrics.tool_calls += 1;

        let last_tok = self.kv_tokens.last().copied();
        let full_delta = self.model.tokenizer.encode_tool_result_delta(
            last_tok,
            &outcome.resolved_name,
            &outcome.result_text,
            self.active_thinking,
        );
        let action = tools::plan_model_continuation(
            self.model.config.max_seq_len,
            self.kv_tokens.len(),
            full_delta.len(),
            &outcome,
            |receipt| {
                self.model
                    .tokenizer
                    .encode_tool_result_delta(
                        last_tok,
                        &outcome.resolved_name,
                        receipt,
                        self.active_thinking,
                    )
                    .len()
            },
        );
        let next_delta = match action {
            cranos_runtime::tool_completion::ContinuationAction::FeedFull => Some(full_delta),
            cranos_runtime::tool_completion::ContinuationAction::FeedReceipt {
                receipt, ..
            } => Some(self.model.tokenizer.encode_tool_result_delta(
                last_tok,
                &outcome.resolved_name,
                &receipt,
                self.active_thinking,
            )),
            cranos_runtime::tool_completion::ContinuationAction::EndTurnContextFull {
                handle_id,
                ..
            } => {
                push_tool_context_full_notice(piece, handle_id);
                None
            }
        };
        if let Some(delta) = next_delta {
            if let Some(rc) = &mut self.routecrack {
                rc.observe_tokens(&delta);
            }
            self.stream_mode = if self.model.tokenizer.inkling2_user_id.is_some() {
                InklingStreamMode::Header
            } else {
                InklingStreamMode::Text
            };
            self.header_buf.clear();
            self.prefill_kv_base = self.state_pos();
            self.prefill_is_tool = true;
            self.prompt = Prompt::new(delta);
            self.phase = SessionPhase::Prefilling {
                done: 0,
                total: self.prompt.tokens.len(),
                kv_base: self.prefill_kv_base,
                is_tool: true,
            };
            false
        } else {
            self.hit_length = true;
            self.finish_generation();
            // A prefix ending inside a tool exchange is invalid on the next turn.
            self.kv_tokens.clear();
            true
        }
    }
}
