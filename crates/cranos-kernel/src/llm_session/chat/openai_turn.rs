use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::Sampler;
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{KvPrefixPlan, plan_kv_prefix_reuse};
use cranos_runtime::kernel_session_docs_hotpath::{
    format_forced_tool_prompt_into, token_prefix_lcp,
};

use crate::cpu;
use crate::kprintln;
use crate::tools;

use super::super::types::*;

impl LlmSession {
    /// Starts an OpenAI `/v1/chat/completions` turn with exact token-ID KV prefix reuse.
    /// Returns `(total_prompt_tokens, cached_prefix_tokens)`.
    pub fn start_openai_chat(
        &mut self,
        req: &crate::openai::OpenAiChatRequest,
        default_thinking: bool,
        max_tokens: usize,
    ) -> (usize, usize) {
        self.reset_turn_buffers();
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
            self.clear_kv_and_state();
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
                    self.clear_kv_and_state();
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
        self.begin_prefill_turn(tokens, max_tokens.min(avail_gen));
        (total_prompt_tokens, cached_tokens)
    }
}
