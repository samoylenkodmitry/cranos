use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::{ParallelRunner, Sampler};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    KvPrefixPlan, plan_kv_prefix_reuse, push_utf8_stream_with_min_reserve_into,
};
use cranos_runtime::kernel_session_docs_hotpath::{
    format_forced_tool_prompt_into, format_tool_call_id_into, parse_xml_function_call_into,
    push_tool_context_full_notice, token_prefix_lcp,
};
use cranos_runtime::vram_layout::{discard_utf8_stream, push_utf8_stream_into};

use crate::cpu;
use crate::kprintln;
use crate::tools::{self, ToolContext};

use super::prompt::Prompt;
use super::types::*;

impl LlmSession {
    /// Starts an OpenAI `/v1/chat/completions` turn with exact token-ID KV prefix reuse.
    /// Returns `(total_prompt_tokens, cached_prefix_tokens)`.
    pub fn start_openai_chat(
        &mut self,
        req: &crate::openai::OpenAiChatRequest,
        default_thinking: bool,
        max_tokens: usize,
    ) -> (usize, usize) {
        self.reclaim_any_job();
        self.waiting_busy_cores = false;
        self.utf8_pending.clear();
        self.generated_tokens.clear();
        self.header_buf.clear();
        self.tool_name.clear();
        self.tool_json_buf.clear();
        self.xml_json_buf.clear();
        self.pending_tool_call = None;
        self.cancel_pending_build();
        self.emitted_tool_calls.clear();
        self.emitted_tc_count = 0;
        self.hit_length = false;
        self.hit_stop_seq = false;
        self.metrics.tool_calls = 0;
        self.tool_call_seq = self.tool_call_seq.wrapping_add(1);

        let is_greedy = req
            .greedy
            .unwrap_or_else(|| req.temperature.is_some_and(|t| t <= 0.0));
        self.sampler = if is_greedy {
            Sampler::greedy()
        } else {
            let mut s = Sampler::chat(req.seed.unwrap_or_else(cpu::now_nanos));
            if let Some(t) = req.temperature {
                s.temperature = t.clamp(0.0, 2.0);
            }
            if let Some(p) = req.top_p {
                s.top_p = p.clamp(0.01, 1.0);
            }
            s
        };

        let enable_thinking = req.enable_thinking.unwrap_or(default_thinking);
        let (use_builtin, external, builtin_tools_owned, tools_opt) = match &req.tool_mode {
            crate::openai::ToolMode::None => (false, false, None, None),
            crate::openai::ToolMode::Builtin => {
                if self.supports_tools() {
                    (
                        true,
                        false,
                        Some(tools::build_core_tools_declare_json()),
                        None,
                    )
                } else {
                    (false, false, None, None)
                }
            }
            crate::openai::ToolMode::External {
                tools_json,
                forced_name: _,
            } => (false, true, None, Some(tools_json.as_str())),
        };
        let tools_opt = tools_opt.or(builtin_tools_owned.as_deref());
        self.external_tools = external;

        let forced_msgs;
        let msgs_slice: &[cranos_llm::ChatMessage] = if let crate::openai::ToolMode::External {
            forced_name: Some(fname),
            ..
        } = &req.tool_mode
        {
            let mut v = Vec::with_capacity(req.messages.len() + 1);
            let mut content = String::with_capacity(32 + fname.len());
            format_forced_tool_prompt_into(fname, &mut content);
            v.push(cranos_llm::ChatMessage {
                role: cranos_llm::ChatRole::System,
                content,
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            });
            v.extend(req.messages.iter().cloned());
            forced_msgs = v;
            &forced_msgs
        } else {
            &req.messages
        };

        let max_ctx = self.model.config.max_seq_len;
        let mut full_tokens = self.model.tokenizer.encode_openai_messages(
            msgs_slice,
            tools_opt,
            enable_thinking,
            req.reasoning_effort.as_deref(),
        );
        let total_prompt_tokens = full_tokens.len();

        let mut state_cleared = false;
        if req.clear {
            self.reset_cpu_state_if_needed();
            if self.inference.gpu_attached() {
                crate::nvgpu_llm::request_reset_state();
            }
            self.kv_tokens.clear();
            if let Some(rc) = &mut self.routecrack {
                rc.clear();
            }
            state_cleared = true;
        }

        // Exact token-ID longest common prefix (always leave >= 1 token to produce next logits).
        let lcp = token_prefix_lcp(&self.kv_tokens, &full_tokens);

        let cur_loopcd = self.state_mut().loopcd_mode();
        let state_pos = self.state_pos();
        let cpu_rewind_supported =
            !self.inference.gpu_attached() && !self.is_looped() && self.model.qwen4exp().is_none();
        let plan = plan_kv_prefix_reuse(
            self.kv_tokens.len(),
            state_pos,
            full_tokens.len(),
            max_ctx,
            lcp,
            self.active_loopcd == cur_loopcd,
            cpu_rewind_supported,
        );

        let (cached_tokens, tokens) = match plan {
            KvPrefixPlan::ExactExtend { lcp } => {
                let rem = full_tokens.len() - lcp;
                full_tokens.copy_within(lcp.., 0);
                full_tokens.truncate(rem);
                kprintln!(
                    "[llm] OpenAI KV prefix hit: reused {}/{} tokens, prefilling {} new tokens",
                    lcp,
                    total_prompt_tokens,
                    full_tokens.len()
                );
                (lcp, full_tokens)
            }
            KvPrefixPlan::CpuRewind { lcp } => {
                self.state_mut().set_pos(lcp);
                self.kv_tokens.truncate(lcp);
                let rem = full_tokens.len() - lcp;
                full_tokens.copy_within(lcp.., 0);
                full_tokens.truncate(rem);
                kprintln!(
                    "[llm] OpenAI KV rewind hit: reused {}/{} tokens, prefilling {} new tokens",
                    lcp,
                    total_prompt_tokens,
                    full_tokens.len()
                );
                (lcp, full_tokens)
            }
            KvPrefixPlan::ResetAndKeep { keep_tokens } => {
                if !state_cleared {
                    self.reset_cpu_state_if_needed();
                    if self.inference.gpu_attached() {
                        crate::nvgpu_llm::request_reset_state();
                    }
                    self.kv_tokens.clear();
                    if let Some(rc) = &mut self.routecrack {
                        rc.clear();
                    }
                }
                if full_tokens.len() > keep_tokens {
                    let drop_n = full_tokens.len() - keep_tokens;
                    full_tokens.copy_within(drop_n.., 0);
                    full_tokens.truncate(keep_tokens);
                }
                (0, full_tokens)
            }
        };

        self.active_thinking = enable_thinking;
        self.active_loopcd = cur_loopcd;
        self.active_tools = use_builtin;
        self.active_tools_rev = crate::cranscript::custom_tools_rev();

        if let Some(rc) = &mut self.routecrack {
            rc.observe_tokens(&tokens);
        }

        let effort_off = req.reasoning_effort.as_deref() == Some("off")
            || (req.reasoning_effort.is_none() && !enable_thinking);
        self.stream_mode = if self.model.tokenizer.inkling2_user_id.is_some()
            && (enable_thinking || use_builtin || external)
        {
            InklingStreamMode::Header
        } else if self.model.tokenizer.is_qwen4 && !effort_off {
            InklingStreamMode::Thinking
        } else {
            InklingStreamMode::Text
        };

        let cur_pos = self.state_pos();
        let avail_gen = max_ctx.saturating_sub(cur_pos + tokens.len()).max(1);
        self.metrics.prompt_tokens = tokens.len();
        self.metrics.kv_pos = cur_pos;
        self.metrics.tokens_generated = 0;
        self.metrics.spec_drafted = 0;
        self.metrics.spec_accepted = 0;
        self.metrics.spec_accept_pct = 0;
        self.df2.reset();
        self.prefill_kv_base = cur_pos;
        self.prefill_is_tool = false;
        self.prompt = Prompt::new(tokens);
        self.max_gen_tokens = max_tokens.min(avail_gen);
        self.t_start_ns = cpu::now_nanos();
        self.t_decode_start_ns = 0;
        if self.inference.gpu_attached() && crate::nvgpu_qwen4::is_active() {
            crate::nvgpu_qwen4::reset_prof();
        }
        self.phase = if self.prompt.tokens.is_empty() {
            SessionPhase::Idle
        } else {
            SessionPhase::Prefilling {
                done: 0,
                total: self.prompt.tokens.len(),
                kv_base: self.prefill_kv_base,
                is_tool: false,
            }
        };
        (total_prompt_tokens, cached_tokens)
    }

    /// Starts or incrementally extends a chat turn.
    /// Reuses the live KV cache + short-convolution state across turns whenever settings match
    /// and context headroom remains, avoiding re-prefilling earlier messages.
    pub fn start_chat(
        &mut self,
        turns: &[(bool, &str)],
        enable_thinking: bool,
        enable_tools: bool,
        greedy: bool,
        max_tokens: usize,
    ) {
        self.utf8_pending.clear();
        self.generated_tokens.clear();
        self.header_buf.clear();
        self.tool_name.clear();
        self.tool_json_buf.clear();
        self.xml_json_buf.clear();
        self.pending_tool_call = None;
        self.cancel_pending_build();
        self.external_tools = false;
        self.emitted_tool_calls.clear();
        self.emitted_tc_count = 0;
        self.hit_length = false;
        self.hit_stop_seq = false;
        self.metrics.tool_calls = 0;

        self.sampler = if greedy {
            Sampler::greedy()
        } else {
            Sampler::chat(cpu::now_nanos())
        };

        self.reclaim_any_job();
        self.waiting_busy_cores = false;
        let use_tools = enable_tools && self.supports_tools() && !greedy;
        let tools_rev = crate::cranscript::custom_tools_rev();
        let cur_loopcd = self.state_mut().loopcd_mode();
        let max_ctx = self.model.config.max_seq_len;
        let reserve_gen = max_tokens.min(160);

        let mut reused_kv = false;
        let mut tokens: Vec<u32> = Vec::new();

        if !self.kv_tokens.is_empty()
            && self.kv_tokens.len() == self.state_pos()
            && self.active_thinking == enable_thinking
            && self.active_loopcd == cur_loopcd
            && self.active_tools == use_tools
            && (!use_tools || self.active_tools_rev == tools_rev)
            && let Some(&(true, latest_user)) = turns.last()
        {
            let delta = self.model.tokenizer.encode_next_user_turn_delta(
                self.kv_tokens.last().copied(),
                latest_user,
                enable_thinking,
                use_tools,
            );
            if self.kv_tokens.len() + delta.len() + reserve_gen <= max_ctx {
                reused_kv = true;
                tokens = delta;
                kprintln!(
                    "[llm] KV prefix hit: reusing {} cached tokens, prefilling {} new tokens",
                    self.kv_tokens.len(),
                    tokens.len()
                );
            }
        }

        if !reused_kv {
            self.reset_cpu_state_if_needed();
            if self.inference.gpu_attached() {
                crate::nvgpu_llm::request_reset_state();
            }
            self.kv_tokens.clear();
            if let Some(rc) = &mut self.routecrack {
                rc.clear();
            }
            let system = if use_tools {
                "You are CranOS, a bare-metal Rust AI OS on x86_64 with Cranpose UI and zero always-on Linux. For monitoring use task: list and reuse existing samplers, run for background collection, open for a graph, query for latest or peak. Your core tools cover files, CranScript raw hardware access (call run_script with arg='hw_docs' for PCI/MMIO/mem/IO/MSR/ACPI/DMA/USB/ELF primitives and register_tool to save your own persistent tools), vm_exec plus sandbox_elf (disposable AMD SVM Linux compiler micro-VM and Ring-3 W^X ELF64), and compose_app (action='docs' for Jetpack-Compose-style live UI). Call find_tools to discover and fetch schemas for extra built-in or custom tools (hw, storage, net, web, zim, system, ui, vm, audio, boot, custom). Offline docs sit at /cranos/cranos-bootstrap-docs.txt. Inspect live hardware and docs before answering. Choose rust_app for stopwatches, timers and counters. The rust_app clock survives code edits. Call rust_app with action build for a new window. Write one line per button in source. An app with a Reset button must clear both numbers and stop. If preview fails, correct the Rust and retry. To add a button use action append with just the additional line and the existing name. To save a generated app in the launcher, call rust_app with action save and its name."
            } else {
                "You are CranOS, a bare-metal Rust AI operating system running directly on x86_64 hardware with Cranpose UI and zero always-on Linux daemon. On-demand disposable AMD SVM Linux micro-VMs and Cranpose desktop-demo are supported when tools are enabled or via the dock. Be clear, technical, and concise."
            };
            let tools_json_owned = if use_tools {
                Some(tools::build_core_tools_declare_json())
            } else {
                None
            };
            let tools_opt = tools_json_owned.as_deref();

            // Fit within context window on fresh/compacted rebuilds.
            let mut start_idx = 0usize;
            loop {
                tokens = self.model.tokenizer.encode_chat_turns_with_tools(
                    system,
                    tools_opt,
                    &turns[start_idx..],
                    enable_thinking,
                );
                if tokens.len() + reserve_gen <= max_ctx || start_idx + 1 >= turns.len() {
                    break;
                }
                start_idx += 1;
            }
            self.active_thinking = enable_thinking;
            self.active_loopcd = cur_loopcd;
            self.active_tools = use_tools;
            self.active_tools_rev = tools_rev;
        }

        if let Some(rc) = &mut self.routecrack {
            rc.observe_tokens(&tokens);
        }

        self.stream_mode =
            if self.model.tokenizer.inkling2_user_id.is_some() && (enable_thinking || use_tools) {
                InklingStreamMode::Header
            } else if self.model.tokenizer.is_qwen4 && enable_thinking {
                InklingStreamMode::Thinking
            } else {
                InklingStreamMode::Text
            };

        let cur_pos = self.state_pos();
        self.metrics.prompt_tokens = tokens.len();
        self.metrics.kv_pos = cur_pos;
        self.metrics.tokens_generated = 0;
        self.metrics.spec_drafted = 0;
        self.metrics.spec_accepted = 0;
        self.metrics.spec_accept_pct = 0;
        self.df2.reset();
        self.prefill_kv_base = cur_pos;
        self.prefill_is_tool = false;
        self.prompt = Prompt::new(tokens);
        self.max_gen_tokens = max_tokens;
        self.t_start_ns = cpu::now_nanos();
        self.t_decode_start_ns = 0;
        if self.inference.gpu_attached() && crate::nvgpu_qwen4::is_active() {
            crate::nvgpu_qwen4::reset_prof();
        }
        self.phase = if self.prompt.tokens.is_empty() {
            SessionPhase::Idle
        } else {
            SessionPhase::Prefilling {
                done: 0,
                total: self.prompt.tokens.len(),
                kv_base: self.prefill_kv_base,
                is_tool: false,
            }
        };
    }

    pub(super) fn consume_generated_token(
        &mut self,
        tok: u32,
        piece: &mut String,
        text_min_reserve: usize,
    ) -> bool {
        let tz = &self.model.tokenizer;
        if tz.inkling2_user_id.is_some() {
            if tz.inkling2_model_id == Some(tok) {
                self.utf8_pending.clear();
                self.header_buf.clear();
                self.stream_mode = InklingStreamMode::Header;
                return false;
            }
            if tz.inkling2_content_text_id == Some(tok) {
                self.utf8_pending.clear();
                self.header_buf.clear();
                self.stream_mode = InklingStreamMode::Text;
                return false;
            }
            if tz.inkling2_content_thinking_id == Some(tok) {
                self.utf8_pending.clear();
                self.header_buf.clear();
                self.stream_mode = InklingStreamMode::Thinking;
                if self.active_thinking {
                    if piece.capacity() < piece.len().saturating_add(text_min_reserve.max(11)) {
                        piece.reserve(text_min_reserve.max(11));
                    }
                    piece.push_str("[thinking] ");
                }
                return false;
            }
            if tz.inkling2_invoke_tool_json_id == Some(tok) {
                self.utf8_pending.clear();
                self.tool_name.clear();
                self.tool_name.push_str(self.header_buf.trim());
                self.header_buf.clear();
                self.tool_json_buf.clear();
                self.stream_mode = InklingStreamMode::ToolJson;
                return false;
            }
            if tz.inkling2_end_message_id == Some(tok) {
                self.utf8_pending.clear();
                match self.stream_mode {
                    InklingStreamMode::ToolJson => {
                        let name = core::mem::take(&mut self.tool_name);
                        let json = core::mem::take(&mut self.tool_json_buf);
                        self.pending_tool_call = Some((name, json));
                        self.stream_mode = InklingStreamMode::Text;
                        return true;
                    }
                    InklingStreamMode::Thinking => {
                        if self.active_thinking {
                            piece.push_str("\n\n");
                        }
                        self.stream_mode = InklingStreamMode::Text;
                        return false;
                    }
                    _ => {
                        self.stream_mode = InklingStreamMode::Text;
                        return false;
                    }
                }
            }
        }

        if (self.active_tools || self.external_tools) && tz.tool_call_open_id.is_some() {
            if tz.tool_call_open_id == Some(tok) {
                self.utf8_pending.clear();
                self.tool_json_buf.clear();
                self.stream_mode = InklingStreamMode::QwenTool;
                return false;
            }
            if tz.tool_call_close_id == Some(tok) && self.stream_mode == InklingStreamMode::QwenTool
            {
                self.utf8_pending.clear();
                let mut raw = core::mem::take(&mut self.tool_json_buf);
                self.stream_mode = InklingStreamMode::Text;
                let parsed = crate::openai::parse_single_tool_call_body(&raw);
                raw.clear();
                self.tool_json_buf = raw;
                if let Some((name, json)) = parsed {
                    if self.external_tools {
                        let idx = self.emitted_tc_count;
                        self.emitted_tc_count += 1;
                        let mut id = String::with_capacity(24);
                        format_tool_call_id_into(self.tool_call_seq, idx, &mut id);
                        self.emitted_tool_calls
                            .push(crate::openai::EmittedToolCall {
                                id,
                                name,
                                arguments_json: json,
                            });
                        return false;
                    }
                    self.pending_tool_call = Some((name, json));
                    return true;
                }
                return false;
            }
            if self.stream_mode == InklingStreamMode::QwenTool {
                self.decode_byte_buf.clear();
                tz.decode_token_bytes_into(tok, &mut self.decode_byte_buf);
                if self.decode_byte_buf.is_empty() {
                    if !tz.is_stop_token(tok) {
                        self.tool_json_buf.push_str(tz.token_str_raw(tok));
                    }
                } else {
                    push_utf8_stream_into(
                        &mut self.utf8_pending,
                        &self.decode_byte_buf,
                        &mut self.tool_json_buf,
                    );
                }
                return false;
            }
        }

        if tz.supports_xml_tools() && !self.external_tools {
            if tz.xml_func_open_id == Some(tok) {
                self.utf8_pending.clear();
                self.tool_json_buf.clear();
                self.stream_mode = InklingStreamMode::XmlTool;
                return false;
            }
            if tz.xml_func_close_id == Some(tok) && self.stream_mode == InklingStreamMode::XmlTool {
                self.utf8_pending.clear();
                let mut raw = core::mem::take(&mut self.tool_json_buf);
                let mut name = core::mem::take(&mut self.tool_name);
                let mut json = core::mem::take(&mut self.xml_json_buf);
                self.stream_mode = InklingStreamMode::Text;
                let ok = parse_xml_function_call_into(&raw, &mut name, &mut json);
                raw.clear();
                self.tool_json_buf = raw;
                if ok {
                    self.pending_tool_call = Some((name, json));
                    return true;
                }
                name.clear();
                json.clear();
                self.tool_name = name;
                self.xml_json_buf = json;
                return false;
            }
            if self.stream_mode == InklingStreamMode::XmlTool {
                if tz.xml_param_open_id == Some(tok) {
                    self.tool_json_buf.push_str("<param");
                    return false;
                }
                if tz.xml_param_close_id == Some(tok) {
                    self.tool_json_buf.push_str("</param>");
                    return false;
                }
            }
        }

        if tz.is_qwen4
            && self.stream_mode == InklingStreamMode::Thinking
            && tz.think_end_id == Some(tok)
        {
            self.utf8_pending.clear();
            if self.active_thinking {
                piece.push_str("\n\n");
            }
            self.stream_mode = InklingStreamMode::Text;
            return false;
        }

        self.decode_byte_buf.clear();
        tz.decode_token_bytes_into(tok, &mut self.decode_byte_buf);
        if !self.decode_byte_buf.is_empty() || !self.utf8_pending.is_empty() {
            match self.stream_mode {
                InklingStreamMode::Header => push_utf8_stream_into(
                    &mut self.utf8_pending,
                    &self.decode_byte_buf,
                    &mut self.header_buf,
                ),
                InklingStreamMode::ToolJson
                | InklingStreamMode::XmlTool
                | InklingStreamMode::QwenTool => push_utf8_stream_into(
                    &mut self.utf8_pending,
                    &self.decode_byte_buf,
                    &mut self.tool_json_buf,
                ),
                InklingStreamMode::Thinking => {
                    if self.active_thinking {
                        push_utf8_stream_with_min_reserve_into(
                            &mut self.utf8_pending,
                            &self.decode_byte_buf,
                            piece,
                            text_min_reserve,
                        );
                    } else {
                        discard_utf8_stream(&mut self.utf8_pending, &self.decode_byte_buf);
                    }
                }
                InklingStreamMode::Text => push_utf8_stream_with_min_reserve_into(
                    &mut self.utf8_pending,
                    &self.decode_byte_buf,
                    piece,
                    text_min_reserve,
                ),
            }
        }
        false
    }

    pub(super) fn dispatch_pending_tool(&mut self, piece: &mut String) -> Option<bool> {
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

    pub(super) fn complete_tool(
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
