use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::{InferenceState, LoopCdMode, Model, RouteCrackEngine, Sampler};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::DflashAdaptiveState;
use cranos_runtime::power_policy::ModelPace;

use crate::cpu;
use crate::kprintln;
use crate::nvgpu_llm::UploadStep;
use crate::smp;

use super::super::compute::Compute;
use super::super::prompt::Prompt;
use super::super::types::*;

impl LlmSession {
    /// Parses a GGUF buffer already resident in physical RAM. Safe to run on a dedicated AP core
    /// because it performs only read-only parsing and heap allocation without touching kernel globals.
    ///
    /// # Safety
    /// `phys_addr..phys_addr+size` must remain mapped and immutable for `'static`.
    pub unsafe fn parse_from_phys(
        phys_addr: u64,
        size: u64,
        max_seq_len: usize,
    ) -> Result<ParsedModel, &'static str> {
        let t0 = cpu::now_nanos();
        let bytes: &'static [u8] =
            unsafe { core::slice::from_raw_parts(phys_addr as *const u8, size as usize) };
        let model = Model::load(bytes, max_seq_len)?;
        let dense_kv_elements = model.dense_kv_elements()?;
        // Non-dense models (Qwen4Exp, Inkling2) build their heap state completely off Core 0.
        let state = if dense_kv_elements == 0 {
            Some(Box::new(model.new_state()))
        } else {
            None
        };
        let parse_ms = cpu::now_nanos().saturating_sub(t0) / 1_000_000;
        Ok(ParsedModel {
            model: Box::new(model),
            state,
            dense_kv_elements,
            parse_ms,
        })
    }

    /// Completes session activation from a previously parsed model, initialized state, and GPU
    /// upload outcome without blocking Core 0 on weight upload or synchronous CPU parity passes.
    pub fn from_parts(
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        profile: cranos_runtime::boot_profile::BootProfile,
        compute: Compute,
    ) -> Result<Self, &'static str> {
        let all_phys = smp::physical_cores().min(smp::online_cores()).max(1);
        let prefill_workers = if model.config.is_moe && all_phys > 8 {
            8
        } else {
            all_phys
        };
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

        let inference = InferenceInfo {
            supports_tools: model.tokenizer.supports_any_tools(),
            compute,
        };
        let gpu_active = inference.gpu_attached();
        cranos_runtime::boot_profile::enforce_fallback_policy(
            profile,
            gpu_active,
            compute.cpu_reason(),
        )?;

        // In hybrid GPU+CPU MoE offload (qwen4exp), CPU runs at ~45% duty cycle on cold routed
        // experts; engaging both Zen 2 CCDs (16 cores) unlocks both Infinity Fabric read links.
        let decode_workers = if gpu_active && model.qwen4exp().is_some() {
            all_phys
        } else {
            decode_workers
        };

        kprintln!(
            "[llm] Loaded {} ({}) in {}ms: {}P/{}L dim={} ffn={} experts={}/{} heads={}/{} ctx={} bytes/tok={}MiB prefill={}c decode={}c rc2={} tools={} gpu={}",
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
            model.config.max_seq_len,
            model.bytes_per_token() / (1024 * 1024),
            prefill_workers,
            decode_workers,
            routecrack.is_some(),
            inference.supports_tools,
            gpu_active,
        );

        let max_seq_len = model.config.max_seq_len;
        Ok(Self {
            model,
            state: Some(state),
            cpu_state_dirty: false,
            cpu_team: None,
            inflight_kind: None,
            inflight_gpu: None,
            cpu_reclaim: None,
            compute_pool_claim: None,
            pace: ModelPace::default(),
            cancelling: None,
            bg_gpu_reupload: None,
            shared_gpu_faulted: false,
            pending_gpu_kv_rebuild: false,
            waiting_busy_cores: false,
            active_api_conn: None,
            prefill_runner: SmpRunner::new(prefill_workers),
            decode_runner: SmpRunner::new(decode_workers),
            routecrack,
            draft_buf: Vec::with_capacity(8),
            verify_batch: Vec::with_capacity(16),
            committed_buf: Vec::with_capacity(8),
            kv_tokens: Vec::with_capacity(max_seq_len),
            active_thinking: false,
            active_loopcd: LoopCdMode::Off,
            active_tools: false,
            active_tools_rev: 0,
            prefill_kv_base: 0,
            prefill_is_tool: false,
            stream_mode: InklingStreamMode::Text,
            header_buf: String::new(),
            tool_name: String::new(),
            tool_json_buf: String::new(),
            xml_json_buf: String::new(),
            pending_tool_call: None,
            pending_build: None,
            external_tools: false,
            emitted_tool_calls: Vec::new(),
            emitted_tc_count: 0,
            tool_call_seq: 1,
            hit_length: false,
            hit_stop_seq: false,
            inference,
            gpu_greedy_tok: None,
            qwen4_spec_logits: Vec::new(),
            df2: DflashAdaptiveState::default(),
            sampler: Sampler::chat(cpu::now_nanos()),
            decode_byte_buf: Vec::with_capacity(64),
            utf8_pending: Vec::with_capacity(16),
            phase: SessionPhase::Idle,
            prompt: Prompt::default(),
            profile,
            generated_tokens: Vec::with_capacity(256),
            max_gen_tokens: 256,
            next_token: 0,
            t_start_ns: 0,
            t_decode_start_ns: 0,
            metrics: PerfMetrics::default(),
            parse_ms,
        })
    }

    /// Parses a GGUF buffer already resident in 1 GiB huge-page physical RAM.
    ///
    /// # Safety
    /// `phys_addr..phys_addr+size` must remain mapped and immutable for `'static`.
    pub unsafe fn load_from_phys_with_profile(
        phys_addr: u64,
        size: u64,
        max_seq_len: usize,
        profile: cranos_runtime::boot_profile::BootProfile,
    ) -> Result<Self, &'static str> {
        let parsed = unsafe { Self::parse_from_phys(phys_addr, size, max_seq_len)? };
        let state = match parsed.state {
            Some(st) => st,
            None => Box::new(parsed.model.new_state_with_dense_kv(|elements| {
                let cache = unsafe { crate::mem::reserve_dense_kv(elements)? };
                kprintln!(
                    "[llm] Dense KV cache in model arena: {} bytes",
                    core::mem::size_of_val(cache)
                );
                Ok(cache)
            })?),
        };
        let compute = match begin_gpu_upload_for_model(&parsed.model, profile) {
            InitialGpuUpload::Immediate(c) => c,
            InitialGpuUpload::Job(mut job) => {
                let outcome = loop {
                    match job.step(&parsed.model, 50_000_000) {
                        Ok(UploadStep::Pending { .. }) => crate::fb::pump_live_mid_inference(),
                        Ok(UploadStep::Done(ok)) => break Ok(ok),
                        Err(e) => break Err(e),
                    }
                };
                compute_from_upload_result(outcome)
            }
        };
        Self::from_parts(parsed.model, state, parsed.parse_ms, profile, compute)
    }
}
