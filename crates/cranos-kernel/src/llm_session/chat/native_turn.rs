use alloc::vec::Vec;

use cranos_llm::Sampler;

use crate::cpu;
use crate::kprintln;
use crate::tools;

use super::super::prompt::Prompt;
use super::super::types::*;

const TOOLS_SYSTEM_PROMPT: &str = "You are CranOS, a bare-metal Rust AI OS on x86_64 with Cranpose UI and zero always-on Linux. For monitoring use task: list and reuse existing samplers, run for background collection, open for a graph, query for latest or peak. Your core tools cover files, CranScript raw hardware access (call run_script with arg='hw_docs' for PCI/MMIO/mem/IO/MSR/ACPI/DMA/USB/ELF primitives and register_tool to save your own persistent tools), vm_exec plus sandbox_elf (disposable AMD SVM Linux compiler micro-VM and Ring-3 W^X ELF64), and compose_app (action='docs' for Jetpack-Compose-style live UI). Call find_tools to discover and fetch schemas for extra built-in or custom tools (hw, storage, net, web, zim, system, ui, vm, audio, boot, custom). Offline docs sit at /cranos/cranos-bootstrap-docs.txt. Inspect live hardware and docs before answering. Choose rust_app for stopwatches, timers and counters. The rust_app clock survives code edits. Call rust_app with action build for a new window. Write one line per button in source. An app with a Reset button must clear both numbers and stop. If preview fails, correct the Rust and retry. To add a button use action append with just the additional line and the existing name. To save a generated app in the launcher, call rust_app with action save and its name.";

const PLAIN_SYSTEM_PROMPT: &str = "You are CranOS, a bare-metal Rust AI operating system running directly on x86_64 hardware with Cranpose UI and zero always-on Linux daemon. On-demand disposable AMD SVM Linux micro-VMs and Cranpose desktop-demo are supported when tools are enabled or via the dock. Be clear, technical, and concise.";

impl LlmSession {
    pub(super) fn reset_turn_buffers(&mut self) {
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
    }

    pub(super) fn clear_kv_and_state(&mut self) {
        self.reset_cpu_state_if_needed();
        if self.inference.gpu_attached() {
            crate::nvgpu_llm::request_reset_state();
        }
        self.kv_tokens.clear();
        if let Some(rc) = &mut self.routecrack {
            rc.clear();
        }
    }

    pub(super) fn begin_prefill_turn(&mut self, tokens: Vec<u32>, max_gen_tokens: usize) {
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
        self.max_gen_tokens = max_gen_tokens;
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
        self.reset_turn_buffers();
        self.external_tools = false;

        self.sampler = if greedy {
            Sampler::greedy()
        } else {
            Sampler::chat(cpu::now_nanos())
        };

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
            self.clear_kv_and_state();
            let system = if use_tools {
                TOOLS_SYSTEM_PROMPT
            } else {
                PLAIN_SYSTEM_PROMPT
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

        self.begin_prefill_turn(tokens, max_tokens);
    }
}
