use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_llm::{
    CANCELLED_ERR, INKLING2_MAX_BATCH, InferenceState, LogitsMode, LoopCdMode, Model,
    ParallelRunner, RouteCrackEngine, Sampler,
};

use cranos_runtime::model_load::UploadPriority;
use cranos_runtime::vram_layout::{discard_utf8_stream, push_json_escaped, push_utf8_stream_into};

use crate::cpu;
use crate::kprintln;
use crate::llm_worker::{
    CpuApReclaim, CpuJobOp, LlmCpuTeam, alloc_free_aps, plan_cpu_pool_budget,
};
use crate::nvgpu_card::{SharedCardLeaveJob, SharedCardOpenJob};
use crate::nvgpu_llm::{GpuUploadJob, UploadStep};
use crate::smp;
use crate::tools::{self, ToolContext};

mod compute;
mod failed_upload;
mod prompt;
pub(crate) use compute::Compute;
pub(crate) use failed_upload::retire_failed_upload;
use prompt::Prompt;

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

    fn poll_progress(&self) {
        crate::fb::pump_live_mid_inference();
    }
}

/// 0-spare-AP fallback runner used only when every physical AP is already occupied by the Linux
/// vCPU pool or system services. Keeps Core 0 responsive by polling input, audio, thermal state,
/// non-blocking HTTP progress, and cancellation between transformer layers.
struct BspFallbackRunner {
    cancelled: AtomicBool,
    api_conn: Option<usize>,
}

impl BspFallbackRunner {
    fn new(api_conn: Option<usize>) -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            api_conn,
        }
    }
}

impl ParallelRunner for BspFallbackRunner {
    fn worker_count(&self) -> usize {
        1
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        work(0, 1);
    }

    fn poll_progress(&self) {
        crate::fb::pump_live_mid_inference();
        for _ in 0..4 {
            if !crate::net::poll_nonblocking_progress() {
                break;
            }
        }
        crate::input::poll_serial();
        let cancelled = match self.api_conn {
            Some(idx) => !crate::net::is_api_conn_alive(idx),
            None => crate::input::live_cancel_requested(),
        };
        if cancelled {
            self.cancelled.store(true, Ordering::Release);
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

enum InflightCpuKind {
    Prefill {
        slice_end: usize,
        total: usize,
        kv_base: usize,
        is_tool: bool,
    },
    DecodeSingle {
        tok: u32,
        tool_ready: bool,
    },
    DecodeSpecVerify {
        base_pos: usize,
    },
}

enum InflightGpuKind {
    Prefill {
        slice_end: usize,
        total: usize,
        kv_base: usize,
        is_tool: bool,
        pos0: usize,
        slice_len: usize,
        greedy_only: bool,
        is_final_slice: bool,
    },
    DecodeSingle {
        tok: u32,
        pos: usize,
        tool_ready: bool,
        greedy_only: bool,
    },
    DecodeSpecVerify {
        base_pos: usize,
        greedy_only: bool,
    },
}

enum CpuTeamReady {
    Ready,
    Pending,
    FallbackBsp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionPhase {
    Idle,
    Prefilling {
        done: usize,
        total: usize,
        kv_base: usize,
        is_tool: bool,
    },
    Generating,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InklingStreamMode {
    Text,
    Header,
    Thinking,
    ToolJson,
    XmlTool,
    QwenTool,
}

/// Parses a MiniCPM5 / ZeroApp-2B XML function call body:
/// ` name="exec_sandbox"><param name="code">mov rax, 42; ret</param>`
/// into `(tool_name, compact_json_payload)` (unwrapping `<![CDATA[...]]>` when present).
fn parse_xml_function_call(raw: &str) -> Option<(String, String)> {
    let name_marker = "name=\"";
    let n_pos = raw.find(name_marker)? + name_marker.len();
    let n_end = raw[n_pos..].find('"')? + n_pos;
    let tool_name = raw[n_pos..n_end].trim();
    if tool_name.is_empty() {
        return None;
    }
    let mut json = String::from("{");
    let mut rest = &raw[n_end..];
    let mut first = true;
    while let Some(p_idx) = rest.find("<param") {
        let after_tag = &rest[p_idx + 6..];
        let Some(gt) = after_tag.find('>') else {
            break;
        };
        let attrs = &after_tag[..gt];
        let body_start = &after_tag[gt + 1..];
        let Some(close_idx) = body_start.find("</param>") else {
            break;
        };
        let mut val = &body_start[..close_idx];
        if let Some(stripped) = val
            .trim()
            .strip_prefix("<![CDATA[")
            .and_then(|s| s.strip_suffix("]]>"))
        {
            val = stripped;
        }
        if let Some(pn_off) = attrs.find(name_marker) {
            let pn_s = pn_off + name_marker.len();
            if let Some(pn_e) = attrs[pn_s..].find('"') {
                let pname = attrs[pn_s..pn_s + pn_e].trim();
                if !pname.is_empty() {
                    if !first {
                        json.push(',');
                    }
                    first = false;
                    json.push('"');
                    push_json_escaped(&mut json, pname);
                    json.push_str("\":\"");
                    push_json_escaped(&mut json, val);
                    json.push('"');
                }
            }
        }
        rest = &body_start[close_idx + 8..];
    }
    json.push('}');
    Some((String::from(tool_name), json))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PerfMetrics {
    pub last_ttft_ms: u64,
    pub last_tok_per_sec_x10: u64, // fixed-point tenths (e.g. 495 = 49.5 tok/s)
    pub last_gb_per_sec_x10: u64,  // fixed-point tenths
    pub tokens_generated: usize,
    pub prompt_tokens: usize,
    pub kv_pos: usize,
    pub total_tokens_ever: usize,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
    pub spec_accept_pct: u32,
    pub tool_calls: u32,
}

pub struct StepResult {
    pub piece: Option<String>,
    pub finished: bool,
}

impl StepResult {
    fn empty() -> Self {
        Self {
            piece: None,
            finished: false,
        }
    }
}

const MAX_TOOL_HOPS_PER_TURN: u32 = 8;

/// Copyable session metadata for the network stack. GPU teardown can occur
/// after activation, so resolve the live backend when a client asks for it.
#[derive(Clone, Copy)]
pub struct InferenceInfo {
    pub supports_tools: bool,
    compute: Compute,
}

impl InferenceInfo {
    pub(crate) fn gpu_attached(self) -> bool {
        self.compute == Compute::Gpu
    }

    pub(crate) fn gpu_cooling(self) -> bool {
        self.gpu_attached() && crate::nvgpu_llm::is_active() && crate::power::is_gpu_cooling()
    }

    fn gpu_paused(self) -> bool {
        cranos_runtime::power_policy::gpu_inference_paused(
            self.gpu_attached(),
            crate::nvgpu_exec::is_compute_paused(),
            self.gpu_cooling(),
        )
    }

    pub fn current(self) -> (&'static str, Option<&'static str>) {
        if let Some(reason) = self.compute.cpu_reason() {
            ("cpu", Some(reason))
        } else if crate::nvgpu_qwen4::is_active() {
            ("hybrid", None)
        } else if crate::nvgpu_llm::is_active() {
            ("gpu", None)
        } else {
            ("cpu", Some("gpu_unloaded"))
        }
    }
}

/// Parsed GGUF model plus optional non-dense state built off Core 0 before GPU weight upload.
pub struct ParsedModel {
    pub model: Box<Model<'static>>,
    pub state: Option<Box<InferenceState>>,
    pub dense_kv_elements: usize,
    pub parse_ms: u64,
}

/// Initial GPU upload decision returned by [`begin_gpu_upload_for_model`].
pub enum InitialGpuUpload {
    Immediate(Compute),
    Job(GpuUploadJob),
}

pub(crate) fn begin_gpu_upload_for_model(
    model: &Model<'_>,
    profile: cranos_runtime::boot_profile::BootProfile,
) -> InitialGpuUpload {
    if profile.backend == cranos_runtime::boot_profile::PreferredBackend::Cpu {
        return InitialGpuUpload::Immediate(Compute::CpuOnly);
    }
    if !crate::nvgpu_exec::is_llm_compute_ready() {
        return InitialGpuUpload::Immediate(Compute::Unavailable);
    }
    match crate::nvgpu_llm::begin_upload(model) {
        Ok(Some(job)) => InitialGpuUpload::Job(job),
        Ok(None) => InitialGpuUpload::Immediate(Compute::Unsupported),
        Err(err) => {
            kprintln!("[nvgpu-llm] upload start failed: {}", err);
            InitialGpuUpload::Immediate(Compute::UploadFailed)
        }
    }
}

pub(crate) fn compute_from_upload_result(res: Result<bool, String>) -> Compute {
    match res {
        Ok(true) => Compute::Gpu,
        Ok(false) => Compute::Unsupported,
        Err(err) => {
            kprintln!("[nvgpu-llm] upload failed: {}", err);
            Compute::UploadFailed
        }
    }
}

fn upload_model(model: &Model<'_>) -> Compute {
    compute_from_upload_result(crate::nvgpu_llm::try_load_model(model))
}

enum BgGpuReupload {
    LeavingLostCard(SharedCardLeaveJob),
    OpeningCard(SharedCardOpenJob),
    MappingWindow,
    Uploading(GpuUploadJob),
}

pub struct LlmSession {
    model: Box<Model<'static>>,
    state: Option<Box<InferenceState>>,
    cpu_team: Option<LlmCpuTeam>,
    inflight_kind: Option<InflightCpuKind>,
    inflight_gpu: Option<InflightGpuKind>,
    cpu_reclaim: Option<CpuApReclaim>,
    compute_pool_claim: Option<crate::svm_smp::LlmComputePoolClaim>,
    cancelling: Option<LlmCpuTeam>,
    bg_gpu_reupload: Option<BgGpuReupload>,
    shared_gpu_faulted: bool,
    pending_gpu_kv_rebuild: bool,
    waiting_busy_cores: bool,
    active_api_conn: Option<usize>,
    prefill_runner: SmpRunner,
    decode_runner: SmpRunner,
    routecrack: Option<RouteCrackEngine>,
    draft_buf: Vec<u32>,
    verify_batch: Vec<u32>,
    committed_buf: Vec<u32>,
    kv_tokens: Vec<u32>,
    active_thinking: bool,
    active_loopcd: LoopCdMode,
    active_tools: bool,
    active_tools_rev: u64,
    prefill_kv_base: usize,
    prefill_is_tool: bool,
    stream_mode: InklingStreamMode,
    header_buf: String,
    tool_name: String,
    tool_json_buf: String,
    pending_tool_call: Option<(String, String)>,
    pending_build: Option<tools::BuildReceipt>,
    external_tools: bool,
    emitted_tool_calls: Vec<crate::openai::EmittedToolCall>,
    emitted_tc_count: usize,
    tool_call_seq: u64,
    hit_length: bool,
    hit_stop_seq: bool,
    inference: InferenceInfo,
    gpu_greedy_tok: Option<u32>,
    qwen4_spec_logits: Vec<f32>,
    df2_win_drafted: u32,
    df2_win_accepted: u32,
    df2_cooldown: u8,
    df2_dyn_draft: u8,
    sampler: Sampler,
    decode_byte_buf: Vec<u8>,
    utf8_pending: Vec<u8>,
    phase: SessionPhase,
    prompt: Prompt,
    profile: cranos_runtime::boot_profile::BootProfile,
    generated_tokens: Vec<u32>,
    max_gen_tokens: usize,
    next_token: u32,
    t_start_ns: u64,
    t_decode_start_ns: u64,
    pub metrics: PerfMetrics,
    pub parse_ms: u64,
}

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
            cpu_team: None,
            inflight_kind: None,
            inflight_gpu: None,
            cpu_reclaim: None,
            compute_pool_claim: None,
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
            verify_batch: Vec::with_capacity(8),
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
            df2_win_drafted: 0,
            df2_win_accepted: 0,
            df2_cooldown: 0,
            df2_dyn_draft: 0,
            sampler: Sampler::chat(cpu::now_nanos()),
            decode_byte_buf: Vec::with_capacity(64),
            utf8_pending: Vec::with_capacity(16),
            phase: SessionPhase::Idle,
            prompt: Prompt::default(),
            profile,
            generated_tokens: Vec::new(),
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
                kprintln!("[llm] Dense KV cache in model arena: {} bytes", core::mem::size_of_val(cache));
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

    pub fn inference(&self) -> InferenceInfo {
        self.inference
    }

    pub fn backend(&self) -> &'static str {
        self.inference.current().0
    }

    pub fn supports_tools(&self) -> bool {
        self.inference.supports_tools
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
        let state = self.state_mut();
        let next = match state.loopcd_mode() {
            LoopCdMode::Off => LoopCdMode::hidden_default(),
            LoopCdMode::Hidden { .. } => LoopCdMode::logits_adaptive_default(),
            _ => LoopCdMode::Off,
        };
        state.set_loopcd_mode(next);
        next
    }

    pub fn set_active_api_conn(&mut self, conn_idx: Option<usize>) {
        self.active_api_conn = conn_idx;
    }

    /// Returns `true` while an off-BSP AP worker team is actively executing a CPU step.
    pub fn has_inflight_cpu_job(&self) -> bool {
        self.inflight_kind.is_some()
    }

    /// Returns `true` when CPU inference is forced onto Core 0 because zero spare APs are free.
    pub fn is_waiting_on_busy_cores(&self) -> bool {
        self.waiting_busy_cores && self.is_busy()
    }

    /// Returns `true` when background GPU weight re-upload can make immediate progress on Core 0
    /// without violating "windows go first" or compute pause.
    pub fn wants_bg_upload_poll(&self) -> bool {
        let Some(ref bg) = self.bg_gpu_reupload else {
            return false;
        };
        if let BgGpuReupload::OpeningCard(job) = bg {
            return job.is_leaving() || job.wants_immediate_poll();
        }
        if matches!(bg, BgGpuReupload::MappingWindow) {
            return false;
        }
        let priority = if self.is_busy() {
            UploadPriority::Foreground
        } else {
            UploadPriority::Background
        };
        let paused = crate::nvgpu_exec::is_compute_paused();
        !paused
            && !priority.should_yield(
                cpu::now_nanos(),
                crate::gpu_bridge::last_venus_present_ns(),
                paused,
            )
    }

    fn can_proactively_attach_gpu(&self) -> bool {
        if self.profile.backend == cranos_runtime::boot_profile::PreferredBackend::Cpu
            || crate::nvgpu_llm::is_active()
            || !matches!(
                self.inference.compute,
                Compute::Gpu | Compute::Released | Compute::Unavailable
            )
        {
            return false;
        }
        let native_ok = crate::nvgpu_exec::is_compute_ready()
            && !crate::iommu::is_gpu_assigned()
            && crate::gpu_bridge::desktop_status() == crate::gpu_status::GpuStatus::Native
            && crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty())).unwrap_or(false);
        if native_ok {
            return true;
        }
        if !self.shared_gpu_faulted && crate::nvgpu_exec::is_shared_compute_ready() {
            return crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty())).unwrap_or(false);
        }
        !self.shared_gpu_faulted
            && !crate::nvgpu_exec::is_compute_ready()
            && crate::gpu_bridge::is_card_service_ready()
            && !crate::nvgpu_card::is_shared_card_unsupported()
    }

    fn reap_cancelling(&mut self) {
        if let Some(team) = self.cancelling.take() {
            match team.try_finish_shutdown() {
                Ok(state) => {
                    if let Some(state) = state {
                        self.state = Some(state);
                    }
                }
                Err(still_running) => self.cancelling = Some(still_running),
            }
        }
    }

    fn retire_cpu_team_nonblocking(&mut self) {
        self.cpu_reclaim = None;
        self.inflight_kind = None;
        if let Some(mut team) = self.cpu_team.take() {
            team.request_shutdown();
            match team.try_finish_shutdown() {
                Ok(state) => {
                    if let Some(state) = state {
                        self.state = Some(state);
                    }
                }
                Err(still_running) => {
                    if let Some(prev) = self.cancelling.take()
                        && let Some(state) = prev.shutdown_and_join()
                    {
                        self.state = Some(state);
                    }
                    self.cancelling = Some(still_running);
                }
            }
        }
    }

    fn install_cpu_team(&mut self, handles: Vec<smp::ApHandle>) -> CpuTeamReady {
        let model_ptr: *const Model<'static> = &*self.model;
        match unsafe { LlmCpuTeam::spawn_with_handles(model_ptr, handles) } {
            Some(team) => {
                self.cpu_team = Some(team);
                CpuTeamReady::Ready
            }
            None => CpuTeamReady::FallbackBsp,
        }
    }

    fn ensure_cpu_team_for_step(&mut self, desired_workers: usize) -> CpuTeamReady {
        let audio = crate::hda::is_playing();
        if let Some(team) = self.cpu_team.as_ref() {
            let held = team.workers();
            let avail_now = smp::available_dedicated_aps();
            let pool_cap_other = crate::svm_smp::shared_pool_capacity_aps();
            let pool_now = pool_cap_other.saturating_sub(avail_now);
            let total_cap = pool_cap_other.saturating_add(held);
            let free_if_released = avail_now.saturating_add(held);
            let fair = cranos_runtime::llm_worker::choose_cpu_worker_budget_with_pool(
                desired_workers,
                free_if_released,
                total_cap,
                audio,
            );
            let target_pool_keep = (total_cap / 3).clamp(1, 4);
            let pool_starved = pool_now > 0
                && avail_now == 0
                && pool_now < target_pool_keep
                && held > total_cap.saturating_sub(target_pool_keep);
            if held > fair.workers || pool_starved {
                self.retire_cpu_team_nonblocking();
                return CpuTeamReady::Pending;
            }
            return CpuTeamReady::Ready;
        }
        if let Some(reclaim) = self.cpu_reclaim.as_mut() {
            let Some(handles) = reclaim.poll() else {
                return CpuTeamReady::Pending;
            };
            self.cpu_reclaim = None;
            return self.install_cpu_team(handles);
        }
        let budget = plan_cpu_pool_budget(desired_workers, audio);
        if budget.workers == 0 {
            return CpuTeamReady::FallbackBsp;
        }
        if budget.reclaim_needed == 0 {
            let handles = alloc_free_aps(budget.workers);
            return self.install_cpu_team(handles);
        }
        let mut reclaim = CpuApReclaim::start(budget.workers, budget.reclaim_needed);
        if let Some(handles) = reclaim.poll() {
            return self.install_cpu_team(handles);
        }
        self.cpu_reclaim = Some(reclaim);
        CpuTeamReady::Pending
    }

    fn advance_bg_gpu_reupload(&mut self, priority: UploadPriority) {
        if crate::nvgpu_exec::is_shared_compute_lost() {
            crate::nvgpu_llm::detach_active_for_async_unload();
            let leave_job = crate::nvgpu_exec::begin_teardown_shared();
            self.bg_gpu_reupload = leave_job.map(BgGpuReupload::LeavingLostCard);
            self.shared_gpu_faulted = true;
            if self.inference.compute == Compute::Gpu {
                self.inference.compute = Compute::Released;
                if !self.kv_tokens.is_empty() {
                    self.pending_gpu_kv_rebuild = true;
                }
                crate::net::set_active_model(Some(self));
            }
        }
        if self.inflight_kind.is_some() || self.cancelling.is_some() {
            return;
        }

        let now = cpu::now_nanos();
        let paused = crate::nvgpu_exec::is_compute_paused();
        let yielded = paused
            || priority.should_yield(now, crate::gpu_bridge::last_venus_present_ns(), paused);

        if self.bg_gpu_reupload.is_none() {
            if yielded || !self.can_proactively_attach_gpu() {
                return;
            }
            if self.inference.compute == Compute::Gpu && !crate::nvgpu_llm::is_active() {
                self.inference.compute = Compute::Released;
                if !self.kv_tokens.is_empty() {
                    self.pending_gpu_kv_rebuild = true;
                }
                crate::net::set_active_model(Some(self));
            }
            if crate::nvgpu_exec::is_llm_compute_ready() {
                self.begin_bg_window_or_upload();
            } else if !self.shared_gpu_faulted
                && !crate::nvgpu_exec::is_compute_ready()
                && crate::gpu_bridge::is_card_service_ready()
                && !crate::nvgpu_card::is_shared_card_unsupported()
            {
                if !crate::gpu_bridge::is_card_link_closed() {
                    self.bg_gpu_reupload =
                        Some(BgGpuReupload::LeavingLostCard(SharedCardLeaveJob::start_link_only()));
                } else {
                    self.bg_gpu_reupload = Some(BgGpuReupload::OpeningCard(SharedCardOpenJob::start()));
                }
            }
        }

        let Some(bg) = self.bg_gpu_reupload.take() else {
            return;
        };
        match bg {
            BgGpuReupload::LeavingLostCard(mut leave_job) => {
                if !leave_job.poll() {
                    self.bg_gpu_reupload = Some(BgGpuReupload::LeavingLostCard(leave_job));
                }
            }
            BgGpuReupload::OpeningCard(mut job) => {
                if yielded && !job.is_leaving() {
                    self.bg_gpu_reupload = Some(BgGpuReupload::OpeningCard(job));
                    return;
                }
                match job.poll(priority.step_budget_ns()) {
                    None => {
                        self.bg_gpu_reupload = Some(BgGpuReupload::OpeningCard(job));
                    }
                    Some(Ok(shared)) => {
                        if crate::nvgpu_exec::install_shared_compute(shared) {
                            self.begin_bg_window_or_upload();
                        }
                    }
                    Some(Err(err)) => {
                        kprintln!("[nvgpu-card] background shared compute attach skipped: {}", err);
                    }
                }
            }
            BgGpuReupload::MappingWindow => {
                if !crate::nvgpu_exec::is_shared_compute_ready() {
                    return;
                }
                match crate::nvgpu_exec::with_compute(|st| Ok(st.poll_model_arena_ro())) {
                    Ok(None) => {
                        self.bg_gpu_reupload = Some(BgGpuReupload::MappingWindow);
                    }
                    Ok(Some(Ok(_))) => {
                        self.begin_bg_weight_upload();
                    }
                    Ok(Some(Err(err))) => {
                        kprintln!("[nvgpu-card] async weights ReadWindow skipped ({}); continuing staged upload", err);
                        self.begin_bg_weight_upload();
                    }
                    Err(_) => {}
                }
            }
            BgGpuReupload::Uploading(mut job) => {
                if yielded {
                    self.bg_gpu_reupload = Some(BgGpuReupload::Uploading(job));
                    return;
                }
                if !crate::nvgpu_exec::is_llm_compute_ready() {
                    // Card ownership changed mid-upload; drop job cleanly (closes ReadWindow).
                    return;
                }
                match job.step(&self.model, priority.step_budget_ns()) {
                    Ok(UploadStep::Pending { .. }) => {
                        self.bg_gpu_reupload = Some(BgGpuReupload::Uploading(job));
                    }
                    Ok(UploadStep::Done(ok)) => {
                        drop(job);
                        self.finish_bg_weight_upload(Ok(ok));
                    }
                    Err(err) => {
                        retire_failed_upload(job, Some(self));
                        self.finish_bg_weight_upload(Err(err));
                    }
                }
            }
        }
    }

    /// Non-blockingly reaps any cancelled off-BSP CPU job and, while idle, advances proactive
    /// background shared-card GPU re-upload (yielding whenever Venus windows are actively drawing).
    pub fn poll_background(&mut self) {
        self.reap_cancelling();
        if !self.is_busy() {
            self.advance_bg_gpu_reupload(UploadPriority::Background);
        }
    }

    fn begin_bg_window_or_upload(&mut self) {
        if crate::nvgpu_exec::is_shared_compute_ready()
            && let Some(win) = crate::mem::model_weights_window()
        {
            match crate::nvgpu_exec::with_compute(|st| {
                st.start_model_arena_ro(win.hpa(), win.bytes())
            }) {
                Ok(None) => {
                    self.bg_gpu_reupload = Some(BgGpuReupload::MappingWindow);
                    return;
                }
                Ok(Some(_)) => {}
                Err(err) => {
                    kprintln!(
                        "[nvgpu-card] async weights ReadWindow start skipped ({}); continuing staged upload",
                        err
                    );
                }
            }
        }
        self.begin_bg_weight_upload();
    }

    fn begin_bg_weight_upload(&mut self) {
        match begin_gpu_upload_for_model(&self.model, self.profile) {
            InitialGpuUpload::Job(job) => {
                self.bg_gpu_reupload = Some(BgGpuReupload::Uploading(job));
            }
            InitialGpuUpload::Immediate(compute) => {
                if self.inference.compute != compute {
                    self.inference.compute = compute;
                    crate::net::set_active_model(Some(self));
                }
            }
        }
    }

    fn finish_bg_weight_upload(&mut self, res: Result<bool, String>) {
        let next = compute_from_upload_result(res);
        let prev = self.inference.compute;
        self.inference.compute = next;
        if next == Compute::Gpu {
            self.gpu_greedy_tok = None;
            crate::nvgpu_llm::request_reset_state();
            if !self.kv_tokens.is_empty() {
                self.pending_gpu_kv_rebuild = true;
            }
            kprintln!(
                "[llm] background GPU re-upload ready ({})",
                self.inference.current().0
            );
        }
        if next != prev {
            crate::net::set_active_model(Some(self));
        }
    }

    fn abort_inflight_gpu(&mut self) {
        let had = self.inflight_gpu.take().is_some();
        if had {
            // The dense graph writes one uncommitted KV slot. A subsequent
            // request can overwrite that slot only after the fence retires.
            crate::nvgpu_llm::cancel_token();
        }
        if crate::nvgpu_qwen4::abort_active_batch() && had {
            if let Some(st) = self.state.as_deref_mut() {
                st.reset();
            }
            self.kv_tokens.clear();
            self.metrics.kv_pos = 0;
        }
    }

    fn desired_hybrid_parallel_aps(&self) -> usize {
        if self.use_cpu_backend()
            || !self.inference.gpu_attached()
            || (!crate::nvgpu_qwen4::is_active() && !self.is_moe())
        {
            return 0;
        }
        let workers = if crate::nvgpu_qwen4::is_active() {
            crate::nvgpu_qwen4::desired_cpu_workers()
        } else {
            self.prefill_runner
                .worker_count()
                .max(self.decode_runner.worker_count())
        };
        workers.saturating_sub(1)
    }

    fn ensure_hybrid_compute_claim_ready(&mut self) -> bool {
        let desired_aps = self.desired_hybrid_parallel_aps();
        if desired_aps == 0 {
            self.compute_pool_claim = None;
            return true;
        }
        let claim = self
            .compute_pool_claim
            .get_or_insert_with(|| crate::svm_smp::reclaim_idle_pool_aps_nonblocking(desired_aps));
        if !claim.is_ready_nonblocking() {
            return false;
        }
        claim.refresh_nonblocking();
        true
    }

    fn reclaim_any_job(&mut self) {
        self.abort_inflight_gpu();
        self.cpu_reclaim = None;
        self.compute_pool_claim = None;
        self.inflight_kind = None;
        if let Some(team) = self.cpu_team.take()
            && let Some(state) = team.shutdown_and_join()
        {
            self.state = Some(state);
        }
        if let Some(team) = self.cancelling.take()
            && let Some(state) = team.shutdown_and_join()
        {
            self.state = Some(state);
        }
    }

    fn state_mut(&mut self) -> &mut InferenceState {
        if self.state.is_none() {
            self.reclaim_any_job();
        }
        self.state
            .as_deref_mut()
            .expect("llm inference state missing")
    }

    fn state_pos(&self) -> usize {
        self.state
            .as_deref()
            .map_or(self.metrics.kv_pos, InferenceState::pos)
    }

    fn state_loopcd_label(&self) -> &'static str {
        self.state
            .as_deref()
            .map_or(self.active_loopcd.label(), |st| st.loopcd_mode().label())
    }

    fn use_cpu_backend(&self) -> bool {
        !(self.inference.gpu_attached()
            && (crate::nvgpu_qwen4::is_active() || crate::nvgpu_llm::is_active()))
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

    /// Keep the request live during a pause. Card loss still needs teardown and recovery.
    pub fn can_step(&self) -> bool {
        self.is_busy() && (!self.inference.gpu_paused() || crate::nvgpu_exec::is_shared_compute_lost())
    }

    pub fn is_hidden_thinking(&self) -> bool {
        self.phase == SessionPhase::Generating
            && self.stream_mode == InklingStreamMode::Thinking
            && !self.active_thinking
    }

    fn cancel_pending_build(&mut self) {
        if let Some(ticket) = self.pending_build.take() {
            tools::cancel_build(ticket.inner.id);
        }
    }

    pub fn stop(&mut self) {
        crate::nvgpu_exec::set_compute_boost(false);
        self.abort_inflight_gpu();
        self.prompt.cancel(&mut self.kv_tokens);
        self.cancel_pending_build();
        self.retire_cpu_team_nonblocking();
        self.compute_pool_claim = None;
        self.waiting_busy_cores = false;
        self.phase = SessionPhase::Idle;
        self.pending_tool_call = None;
    }

    pub fn clear_context(&mut self) {
        self.pending_gpu_kv_rebuild = false;
        self.cancel_pending_build();
        self.reclaim_any_job();
        self.waiting_busy_cores = false;
        self.phase = SessionPhase::Idle;
        self.state_mut().reset();
        if self.inference.gpu_attached() {
            crate::nvgpu_llm::request_reset_state();
        }
        self.kv_tokens.clear();
        if let Some(rc) = &mut self.routecrack {
            rc.clear();
        }
        self.prompt = Prompt::default();
        self.generated_tokens.clear();
        self.utf8_pending.clear();
        self.header_buf.clear();
        self.tool_name.clear();
        self.tool_json_buf.clear();
        self.pending_tool_call = None;
        self.external_tools = false;
        self.emitted_tool_calls.clear();
        self.emitted_tc_count = 0;
        self.hit_length = false;
        self.hit_stop_seq = false;
        self.metrics.kv_pos = 0;
        self.metrics.tool_calls = 0;
        self.df2_win_drafted = 0;
        self.df2_win_accepted = 0;
        self.df2_cooldown = 0;
        self.df2_dyn_draft = 0;
    }

    /// Drains any newly parsed external OpenAI tool calls (for SSE streaming or final JSON).
    pub fn drain_emitted_tool_calls(&mut self) -> Vec<crate::openai::EmittedToolCall> {
        core::mem::take(&mut self.emitted_tool_calls)
    }

    /// Returns whether the completed turn reached `max_gen_tokens` without a stop token.
    pub fn ended_by_length(&self) -> bool {
        self.hit_length && !self.hit_stop_seq
    }

    /// Generated IDs for this turn only. The model's prompt and KV cache are separate.
    pub(super) fn completion_token_ids(&self) -> &[u32] {
        &self.generated_tokens
    }

    /// Marks the active generation stopped due to a client-provided stop sequence.
    pub fn stop_for_sequence(&mut self) {
        self.hit_stop_seq = true;
        self.hit_length = false;
        self.abort_inflight_gpu();
        if self.phase != SessionPhase::Idle {
            self.finish_generation();
        }
    }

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
            v.push(cranos_llm::ChatMessage {
                role: cranos_llm::ChatRole::System,
                content: alloc::format!("You must call the function `{}`.", fname),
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
            self.state_mut().reset();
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
        let max_lcp = self
            .kv_tokens
            .len()
            .min(full_tokens.len().saturating_sub(1));
        let mut lcp = 0usize;
        while lcp < max_lcp && self.kv_tokens[lcp] == full_tokens[lcp] {
            lcp += 1;
        }

        let cur_loopcd = self.state_mut().loopcd_mode();
        let state_pos = self.state_pos();
        let can_exact_extend = !self.kv_tokens.is_empty()
            && self.kv_tokens.len() == state_pos
            && self.active_loopcd == cur_loopcd
            && lcp == self.kv_tokens.len()
            && full_tokens.len() < max_ctx;
        let can_pure_attn_rewind = !self.inference.gpu_attached()
            && !self.is_looped()
            && self.model.qwen4exp().is_none()
            && lcp > 0
            && lcp < self.kv_tokens.len()
            && self.kv_tokens.len() == state_pos
            && full_tokens.len() < max_ctx;

        let (cached_tokens, tokens) = if can_exact_extend {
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
        } else if can_pure_attn_rewind {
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
        } else {
            if !state_cleared {
                self.state_mut().reset();
                if self.inference.gpu_attached() {
                    crate::nvgpu_llm::request_reset_state();
                }
                self.kv_tokens.clear();
                if let Some(rc) = &mut self.routecrack {
                    rc.clear();
                }
            }
            let keep = full_tokens.len().min(max_ctx.saturating_sub(1));
            if full_tokens.len() > keep {
                let drop_n = full_tokens.len() - keep;
                full_tokens.copy_within(drop_n.., 0);
                full_tokens.truncate(keep);
            }
            (0, full_tokens)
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
        self.df2_win_drafted = 0;
        self.df2_win_accepted = 0;
        self.df2_cooldown = 0;
        self.df2_dyn_draft = 0;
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
            self.state_mut().reset();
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

        self.stream_mode = if self.model.tokenizer.inkling2_user_id.is_some()
            && (enable_thinking || use_tools)
        {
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
        self.df2_win_drafted = 0;
        self.df2_win_accepted = 0;
        self.df2_cooldown = 0;
        self.df2_dyn_draft = 0;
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

    /// Consumes one emitted model token through the Inkling-2 message/tool parser.
    /// Returns `true` when `<|end_message|>` just completed a tool call invocation.
    fn consume_generated_token(&mut self, tok: u32, piece: &mut String) -> bool {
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
                    piece.push_str("[thinking] ");
                }
                return false;
            }
            if tz.inkling2_invoke_tool_json_id == Some(tok) {
                self.utf8_pending.clear();
                self.tool_name = String::from(self.header_buf.trim());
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
                let raw = core::mem::take(&mut self.tool_json_buf);
                self.stream_mode = InklingStreamMode::Text;
                if let Some((name, json)) = crate::openai::parse_single_tool_call_body(&raw) {
                    if self.external_tools {
                        let idx = self.emitted_tc_count;
                        self.emitted_tc_count += 1;
                        self.emitted_tool_calls.push(crate::openai::EmittedToolCall {
                            id: alloc::format!("call_{}_{}", self.tool_call_seq, idx),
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
                let raw = core::mem::take(&mut self.tool_json_buf);
                self.stream_mode = InklingStreamMode::Text;
                if let Some((name, json)) = parse_xml_function_call(&raw) {
                    self.pending_tool_call = Some((name, json));
                    return true;
                }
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

        if tz.is_qwen4 && self.stream_mode == InklingStreamMode::Thinking && tz.think_end_id == Some(tok) {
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
                        push_utf8_stream_into(
                            &mut self.utf8_pending,
                            &self.decode_byte_buf,
                            piece,
                        );
                    } else {
                        discard_utf8_stream(&mut self.utf8_pending, &self.decode_byte_buf);
                    }
                }
                InklingStreamMode::Text => push_utf8_stream_into(
                    &mut self.utf8_pending,
                    &self.decode_byte_buf,
                    piece,
                ),
            }
        }
        false
    }

    fn dispatch_pending_tool(&mut self, piece: &mut String) -> Option<StepResult> {
        let (name, json) = self.pending_tool_call.take()?;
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
        match cranos_runtime::tool_completion::dispatch_turn_tool(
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
        ) {
            cranos_runtime::tool_completion::TurnDispatchOutcome::RejectedHopLimit
            | cranos_runtime::tool_completion::TurnDispatchOutcome::RejectedQueueFull => None,
            cranos_runtime::tool_completion::TurnDispatchOutcome::PendingAsync {
                ticket,
                pending: (mut receipt, display_line),
            } => {
                receipt.attach_invocation(ticket);
                self.retire_cpu_team_nonblocking();
                self.pending_build = Some(receipt);
                let mut step = StepResult::empty();
                piece.push_str(&display_line);
                piece.push('\n');
                step.piece = Some(core::mem::take(piece));
                Some(step)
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
                self.complete_tool(piece, ticket, outcome)
            }
        }
    }

    fn complete_tool(
        &mut self,
        piece: &mut String,
        invocation: tools::PendingInvocation,
        outcome: tools::ToolOutcome,
    ) -> Option<StepResult> {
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
            cranos_runtime::tool_completion::ContinuationAction::FeedReceipt { receipt, .. } => {
                Some(self.model.tokenizer.encode_tool_result_delta(
                    last_tok,
                    &outcome.resolved_name,
                    &receipt,
                    self.active_thinking,
                ))
            }
            cranos_runtime::tool_completion::ContinuationAction::EndTurnContextFull {
                handle_id,
                ..
            } => {
                piece.push_str(&format!(
                    "[Tool completed. Context full. Result stored as #{handle_id}. Turn ended.]\n"
                ));
                None
            }
        };
        let finished = if let Some(delta) = next_delta {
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
        };
        Some(StepResult {
            piece: if piece.is_empty() {
                None
            } else {
                Some(core::mem::take(piece))
            },
            finished,
        })
    }

    /// Runs between complete steps, after CPU workers return their state. The
    /// GPU leaves only a position in the CPU cache. Neither device can reuse
    /// the other device's attention or recurrent state at that position.
    fn reconcile_compute(&mut self) -> Result<(), &'static str> {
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
                    && crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty())).unwrap_or(false);
                if native_ok {
                    return true;
                }
                if shared_faulted {
                    return false;
                }
                // Shared GPU-service compute worker: attach when a healthy service runs and
                // its compute arena is empty (works for CPU rejoin and Venus-first order).
                if crate::nvgpu_exec::is_shared_compute_ready() {
                    return crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty())).unwrap_or(false);
                }
                !crate::nvgpu_exec::is_compute_ready()
                    && crate::nvgpu_exec::try_attach_shared_compute()
                    && crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty())).unwrap_or(false)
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
            self.state_mut().reset();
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
        self.metrics.kv_pos = 0;
        self.phase = SessionPhase::Prefilling {
            done: 0,
            total: self.prompt.tokens.len(),
            kv_base: 0,
            is_tool: self.prefill_is_tool,
        };
        Ok(())
    }

    /// Recovers cleanly when the shared compute worker dies mid-step: tears down the dead worker,
    /// triggers `#552` KV rebuild onto CPU (preserving any already-sampled `preserve_next` token),
    /// or ends the turn with an error under a strict GPU-only boot profile.
    fn recover_lost_shared_gpu(
        &mut self,
        piece: String,
        preserve_next: Option<u32>,
        from_prefill: bool,
    ) -> StepResult {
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
            let mut text = piece;
            text.push_str("\n[This model requires GPU acceleration.]");
            return StepResult {
                piece: Some(text),
                finished: true,
            };
        }
        StepResult {
            piece: if piece.is_empty() { None } else { Some(piece) },
            finished: false,
        }
    }

    /// Advances inference by one cooperative step (a batched prefill slice or one
    /// direct/RouteCrack 2.0 speculative decode round) so Core 0 keeps input polling
    /// and Cranpose UI rendering live and responsive at all times.
    pub fn step(&mut self) -> StepResult {
        self.reap_cancelling();
        if self.cancelling.is_some() {
            return StepResult::empty();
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
                return StepResult::empty();
            }
            self.advance_bg_gpu_reupload(UploadPriority::Foreground);
            if self.bg_gpu_reupload.is_some() {
                return StepResult::empty();
            }
        }
        if let Some(kind) = self.inflight_kind.take() {
            let collected = self.cpu_team.as_mut().and_then(LlmCpuTeam::try_collect);
            let Some((state, res)) = collected else {
                self.inflight_kind = Some(kind);
                return StepResult::empty();
            };
            self.state = Some(state);
            return match kind {
                InflightCpuKind::Prefill {
                    slice_end,
                    total,
                    kv_base,
                    is_tool,
                } => self.finish_prefill_slice(slice_end, total, kv_base, is_tool, res),
                InflightCpuKind::DecodeSingle { tok, tool_ready } => {
                    self.finish_decode_single(tok, tool_ready, String::new(), res)
                }
                InflightCpuKind::DecodeSpecVerify { base_pos } => {
                    self.finish_spec_verify(base_pos, String::new(), res)
                }
            };
        }
        if let Some(kind) = self.inflight_gpu.take() {
            if !self.ensure_hybrid_compute_claim_ready() {
                self.inflight_gpu = Some(kind);
                return StepResult::empty();
            }
            return self.advance_inflight_gpu(kind, String::new());
        }
        // A cancelled request left its fence with the graph. Retire it
        // before repatching the graph. There is no longer a result to commit.
        if crate::nvgpu_llm::token_pending() {
            match crate::nvgpu_llm::poll_token(&mut []) {
                Ok(core::task::Poll::Pending) => return StepResult::empty(),
                Ok(core::task::Poll::Ready(_)) => {}
                Err(err) => {
                    kprintln!("[nvgpu-llm] cancelled token: {}", err);
                    if crate::nvgpu_exec::is_shared_compute_lost() {
                        return self.recover_lost_shared_gpu(String::new(), None, true);
                    }
                    self.stop();
                    return StepResult { finished: true, piece: None };
                }
            }
        }
        if self.pending_build.as_ref().is_some_and(tools::is_build_complete) {
            let receipt = self.pending_build.take().unwrap();
            if let Some((invocation, result)) = tools::take_completed_build(receipt) {
                return self
                    .complete_tool(&mut String::new(), invocation, result)
                    .unwrap_or_else(StepResult::empty);
            }
            return StepResult::empty();
        }
        if self.pending_build.is_some() {
            self.compute_pool_claim = None;
            return StepResult::empty();
        }
        if self.is_busy() && self.reconcile_compute().is_err() {
            self.stop();
            self.kv_tokens.clear();
            return StepResult {
                piece: Some(String::from("\n[This model requires GPU acceleration.]")),
                finished: true,
            };
        }
        // An upload or recovery can attach a GPU during this step. Check again before
        // submitting a batch. A pause keeps the channel, weights and KV cache intact.
        if self.is_busy() && self.inference.gpu_paused() {
            self.compute_pool_claim = None;
            return StepResult::empty();
        }
        if self.is_busy()
            && self.inference.gpu_attached()
            && crate::nvgpu_qwen4::has_pending_reset()
        {
            match crate::nvgpu_qwen4::step_reset_state(crate::vram_arbiter::gpu_step_budget_ns()) {
                Ok(true) => {}
                Ok(false) => return StepResult::empty(),
                Err(e) => {
                    kprintln!("[nvgpu-qwen4] chunked reset_state error: {}", e);
                    if crate::nvgpu_exec::is_shared_compute_lost() {
                        let from_prefill = matches!(self.phase, SessionPhase::Prefilling { .. });
                        return self.recover_lost_shared_gpu(String::new(), None, from_prefill);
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
                    return StepResult::empty();
                }
            } else {
                self.compute_pool_claim = None;
                let desired = match self.phase {
                    SessionPhase::Prefilling { .. } => self.prefill_runner.worker_count(),
                    SessionPhase::Generating => self.decode_runner.worker_count(),
                    SessionPhase::Idle => 0,
                };
                if desired > 0
                    && matches!(self.ensure_cpu_team_for_step(desired), CpuTeamReady::Pending)
                {
                    return StepResult::empty();
                }
            }
        }
        match self.phase {
            SessionPhase::Idle => StepResult::empty(),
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
                    let plan = crate::vram_arbiter::plan_inference_chunk(rem.min(batch_limit));
                    let chunk_len = plan.chunk_tokens.clamp(1, rem.min(batch_limit));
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
                            return self.recover_lost_shared_gpu(String::new(), None, true);
                        }
                        self.waiting_busy_cores = false;
                        return self.finish_prefill_slice(
                            gpu_slice_end,
                            total,
                            kv_base,
                            is_tool,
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
                    return self.advance_inflight_gpu(kind, String::new());
                }

                // CPU backend: run the prefill slice off Core 0 on the turn-scoped AP team.
                let dense_gpu = self.inference.gpu_attached() && crate::nvgpu_llm::is_active();
                if !dense_gpu && let Some(team) = self.cpu_team.as_mut() {
                    let tokens = self.prompt.tokens[self.prompt.cursor..slice_end].to_vec();
                    let state = self.state.take().expect("llm state missing");
                    team.dispatch(state, CpuJobOp::PrefillBatch { tokens, mode });
                    self.waiting_busy_cores = false;
                    self.inflight_kind = Some(InflightCpuKind::Prefill {
                        slice_end,
                        total,
                        kv_base,
                        is_tool,
                    });
                    return StepResult::empty();
                }
                let (slice, single_mode) = self.prompt.desktop_slice();
                let single_end = self.prompt.cursor + slice.len();
                self.waiting_busy_cores = !dense_gpu;
                if dense_gpu && let Some(&tok) = slice.first() {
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
                    return self.begin_dense_token(kind, tok, String::new());
                }
                let res = if dense_gpu {
                    Ok(())
                } else {
                    let runner = BspFallbackRunner::new(self.active_api_conn);
                    let st = self.state.as_deref_mut().expect("llm state missing");
                    self.model.forward_batch(slice, st, &runner, single_mode, false)
                };
                self.finish_prefill_slice(single_end, total, kv_base, is_tool, res)
            }
            SessionPhase::Generating => {
                let tok = self.next_token;
                if self.model.tokenizer.is_stop_token(tok)
                    || self.generated_tokens.len() >= self.max_gen_tokens
                {
                    let mut piece = String::new();
                    if self.pending_tool_call.is_some()
                        && let Some(res) = self.dispatch_pending_tool(&mut piece)
                    {
                        return res;
                    }
                    self.hit_length = !self.model.tokenizer.is_stop_token(tok);
                    self.finish_generation();
                    let mut r = StepResult::empty();
                    r.finished = true;
                    return r;
                }

                self.generated_tokens.push(tok);
                self.metrics.tokens_generated = self.generated_tokens.len();
                self.metrics.total_tokens_ever += 1;
                if self.generated_tokens.len() == 1 {
                    let now = cpu::now_nanos();
                    let boot_ms = now / 1_000_000;
                    crate::net::record_first_token(boot_ms);
                    kprintln!("[FIRST_TOKEN] boot_ms={} request_ms={} backend={}",
                        boot_ms, now.saturating_sub(self.t_start_ns) / 1_000_000, self.backend());
                }

                let mut piece = String::new();
                let tool_ready = self.consume_generated_token(tok, &mut piece);

                if self.generated_tokens.len() >= self.max_gen_tokens {
                    self.hit_length = true;
                    self.finish_generation();
                    let mut r = StepResult::empty();
                    r.piece = if piece.is_empty() { None } else { Some(piece) };
                    r.finished = true;
                    return r;
                }

                // If a tool call just closed on `<|end_message|>`, forward `tok` into KV
                // and immediately execute the native tool without speculative drafting.
                if tool_ready {
                    return self.run_decode_single(tok, true, piece);
                }

                // DFlash2 GPU block-diffusion or RouteCrack 2.0 draftless speculative decode.
                self.draft_buf.clear();
                let mut used_dflash = false;
                if self.inference.gpu_attached()
                    && crate::nvgpu_qwen4::has_dflash()
                    && let Some(q4) = self.model.qwen4exp()
                {
                    if self.df2_cooldown > 0 {
                        self.df2_cooldown -= 1;
                    } else {
                        let remaining = self.max_gen_tokens.saturating_sub(self.generated_tokens.len());
                        let pos = self.state_pos();
                        let max_ctx_left = self
                            .model
                            .config
                            .max_seq_len
                            .saturating_sub(pos + 1);
                        let cap = crate::nvgpu_qwen4::dflash_max_draft();
                        let eff_cap = if crate::nvgpu_qwen4::dflash_adaptive() && self.df2_dyn_draft > 0 {
                            cap.min(self.df2_dyn_draft as usize)
                        } else {
                            cap
                        };
                        let max_draft = remaining.min(max_ctx_left).min(eff_cap);
                        if max_draft > 0 {
                            match crate::nvgpu_qwen4::draft_tokens(
                                q4,
                                tok,
                                pos,
                                max_draft,
                                &mut self.draft_buf,
                            ) {
                                Ok(()) => used_dflash = !self.draft_buf.is_empty(),
                                Err(e) => {
                                    kprintln!("[nvgpu-dflash2] draft error: {}", e);
                                    self.draft_buf.clear();
                                }
                            }
                        }
                    }
                } else if let Some(rc) = &mut self.routecrack {
                    rc.observe_tokens(&[tok]);
                    if !matches!(
                        self.stream_mode,
                        InklingStreamMode::Header | InklingStreamMode::ToolJson
                    ) {
                        rc.propose_draft(&mut self.draft_buf);
                        let remaining =
                            self.max_gen_tokens.saturating_sub(self.generated_tokens.len());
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
                    return self.run_decode_single(tok, false, piece);
                } else if used_dflash {
                    self.verify_batch.clear();
                    self.verify_batch.push(tok);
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
                    let q4 = self.model.qwen4exp().unwrap();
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
                            self.kv_tokens.push(tok);
                            return self.recover_lost_shared_gpu(piece, None, false);
                        }
                        self.finish_generation();
                        let mut r = StepResult::empty();
                        r.piece = if piece.is_empty() { None } else { Some(piece) };
                        r.finished = true;
                        return r;
                    }
                    return self.advance_inflight_gpu(
                        InflightGpuKind::DecodeSpecVerify {
                            base_pos,
                            greedy_only,
                        },
                        piece,
                    );
                } else {
                    self.verify_batch.clear();
                    self.verify_batch.push(tok);
                    self.verify_batch.extend_from_slice(&self.draft_buf);
                    let base_pos = self.state_pos();
                    if let Some(team) = self.cpu_team.as_mut() {
                        let tokens = self.verify_batch.clone();
                        let state = self.state.take().expect("llm state missing");
                        team.dispatch(state, CpuJobOp::VerifyBatch { tokens });
                        self.waiting_busy_cores = false;
                        self.inflight_kind = Some(InflightCpuKind::DecodeSpecVerify { base_pos });
                        return StepResult {
                            piece: if piece.is_empty() { None } else { Some(piece) },
                            finished: false,
                        };
                    }
                    self.waiting_busy_cores = true;
                    let runner = BspFallbackRunner::new(self.active_api_conn);
                    let st = self.state.as_deref_mut().expect("llm state missing");
                    let res = self.model.forward_batch(
                        &self.verify_batch,
                        st,
                        &runner,
                        LogitsMode::All,
                        true,
                    );
                    return self.finish_spec_verify(base_pos, piece, res);
                }
            }
        }
    }

    fn finish_prefill_slice(
        &mut self,
        slice_end: usize,
        total: usize,
        kv_base: usize,
        is_tool: bool,
        res: Result<(), &'static str>,
    ) -> StepResult {
        if res == Err(CANCELLED_ERR) {
            crate::input::acknowledge_live_cancel();
            self.stop();
            return StepResult {
                piece: None,
                finished: true,
            };
        }
        if res.is_err() {
            self.waiting_busy_cores = false;
            self.prompt.cancel(&mut self.kv_tokens);
            self.phase = SessionPhase::Idle;
            let mut r = StepResult::empty();
            r.piece = Some(String::from("\n[context limit reached]"));
            r.finished = true;
            return r;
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
            self.next_token = self.prompt.finish().unwrap_or_else(|| self.sample_next_token());
            self.phase = SessionPhase::Generating;
        } else {
            self.phase = SessionPhase::Prefilling {
                done: self.prompt.cursor,
                total,
                kv_base,
                is_tool,
            };
        }
        StepResult::empty()
    }

    fn begin_dense_token(&mut self, kind: InflightGpuKind, tok: u32, piece: String) -> StepResult {
        use crate::nvgpu_llm::Output;
        let output = match &kind {
            InflightGpuKind::Prefill { is_final_slice: false, .. } => Output::Skip,
            InflightGpuKind::Prefill { greedy_only: true, .. }
            | InflightGpuKind::DecodeSingle { greedy_only: true, .. } => Output::Greedy,
            _ => Output::Logits,
        };
        self.gpu_greedy_tok = None;
        let step = crate::nvgpu_llm::begin_token(tok, self.state_pos(), output)
            .map(|()| crate::nvgpu_qwen4::ForwardStep::Pending);
        self.apply_gpu_step(kind, piece, step)
    }

    fn advance_inflight_gpu(&mut self, kind: InflightGpuKind, piece: String) -> StepResult {
        if crate::nvgpu_llm::token_pending() {
            use core::task::Poll;
            use crate::nvgpu_qwen4::ForwardStep;
            let state = self.state.as_deref_mut().expect("llm state missing");
            let step = crate::nvgpu_llm::poll_token(&mut state.logits).map(|poll| match poll {
                Poll::Pending => ForwardStep::Pending,
                Poll::Ready(greedy) => {
                    let mut tokens = [0; _];
                    tokens[0] = greedy.unwrap_or_default();
                    ForwardStep::Done(tokens)
                }
            });
            return self.apply_gpu_step(kind, piece, step);
        }
        let Some(q4) = self.model.qwen4exp() else {
            self.abort_inflight_gpu();
            self.waiting_busy_cores = false;
            return StepResult::empty();
        };
        let budget_ns = crate::vram_arbiter::gpu_step_budget_ns();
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
        };

        self.apply_gpu_step(kind, piece, step_res)
    }

    fn apply_gpu_step(
        &mut self,
        kind: InflightGpuKind,
        piece: String,
        step_res: Result<crate::nvgpu_qwen4::ForwardStep, String>,
    ) -> StepResult {
        match step_res {
            Ok(crate::nvgpu_qwen4::ForwardStep::Pending) => {
                self.inflight_gpu = Some(kind);
                self.waiting_busy_cores = false;
                StepResult {
                    piece: if piece.is_empty() { None } else { Some(piece) },
                    finished: false,
                }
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
                        self.finish_prefill_slice(slice_end, total, kv_base, is_tool, Ok(()))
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
                    } => self.finish_qwen4_spec_verify(base_pos, greedy_only, greedy_out, piece),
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
                            return self.recover_lost_shared_gpu(String::new(), None, true);
                        }
                        self.finish_prefill_slice(
                            slice_end,
                            total,
                            kv_base,
                            is_tool,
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
                        let mut r = StepResult::empty();
                        r.piece = if piece.is_empty() { None } else { Some(piece) };
                        r.finished = true;
                        r
                    }
                }
            }
        }
    }

    fn finish_qwen4_spec_verify(
        &mut self,
        base_pos: usize,
        greedy_only: bool,
        greedy_out: [u32; 8],
        mut piece: String,
    ) -> StepResult {
        let vocab = self.model.config.vocab_size;
        let mut accepted = 0usize;
        let mut final_next = 0u32;
        let mut hit_stop = false;
        let mut hit_tool = false;
        for i in 0..self.draft_buf.len() {
            let target_tok = if greedy_only {
                greedy_out[i]
            } else if self.use_greedy_sampling() {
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
                if self.consume_generated_token(target_tok, &mut piece) {
                    hit_tool = true;
                    break;
                }
            } else {
                final_next = target_tok;
                break;
            }
        }

        if !hit_stop && !hit_tool && accepted == self.draft_buf.len() {
            let last = self.draft_buf.len();
            final_next = if greedy_only {
                greedy_out[last]
            } else if self.use_greedy_sampling() {
                self.sampler
                    .sample_greedy(&self.qwen4_spec_logits[last * vocab..(last + 1) * vocab])
            } else {
                self.sampler.sample(
                    &mut self.qwen4_spec_logits[last * vocab..(last + 1) * vocab],
                    &self.generated_tokens,
                )
            };
        }

        if let Err(e) = crate::nvgpu_qwen4::commit_batch(accepted + 1) {
            kprintln!("[nvgpu-qwen4] commit_batch error: {}", e);
            if crate::nvgpu_exec::is_shared_compute_lost() {
                self.kv_tokens
                    .extend_from_slice(&self.verify_batch[..accepted + 1]);
                let preserve = (!hit_stop && !hit_tool).then_some(final_next);
                return self.recover_lost_shared_gpu(piece, preserve, false);
            }
            self.finish_generation();
            let mut r = StepResult::empty();
            r.piece = if piece.is_empty() { None } else { Some(piece) };
            r.finished = true;
            return r;
        }
        self.state_mut().set_pos(base_pos + accepted + 1);
        self.kv_tokens
            .extend_from_slice(&self.verify_batch[..accepted + 1]);
        self.metrics.kv_pos = self.state_pos();
        self.metrics.spec_drafted += self.draft_buf.len() as u64;
        self.metrics.spec_accepted += accepted as u64;
        self.metrics.spec_accept_pct = if self.metrics.spec_drafted > 0 {
            ((self.metrics.spec_accepted * 100) / self.metrics.spec_drafted) as u32
        } else {
            0
        };
        // Adaptive DFlash2 draft depth with two-level hysteresis to avoid wasted
        // routed MoE experts on low-acceptance code while keeping k=7 on math/edits.
        self.df2_win_drafted += self.draft_buf.len() as u32;
        self.df2_win_accepted += accepted as u32;
        if crate::nvgpu_qwen4::dflash_adaptive() {
            if self.df2_win_drafted >= 20 {
                let acc = self.df2_win_accepted;
                let dft = self.df2_win_drafted;
                if acc * 5 < dft {
                    self.df2_cooldown = 12;
                    self.df2_dyn_draft = 4;
                } else if acc * 100 < dft * 35 {
                    self.df2_dyn_draft = 4;
                } else if acc * 100 >= dft * 45 {
                    self.df2_dyn_draft = 0;
                }
                self.df2_win_drafted = 0;
                self.df2_win_accepted = 0;
            }
        } else if self.df2_win_drafted >= 28 {
            if self.df2_win_accepted * 4 < self.df2_win_drafted {
                self.df2_cooldown = 16;
            }
            self.df2_win_drafted = 0;
            self.df2_win_accepted = 0;
        }

        match cranos_runtime::tool_completion::resolve_speculative_tool_step(
            hit_tool,
            accepted,
            final_next,
            &mut (&mut *self, &mut piece),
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
            cranos_runtime::tool_completion::SpeculativeToolStep::Return(res) => {
                return res;
            }
            cranos_runtime::tool_completion::SpeculativeToolStep::Continue(tok) => {
                final_next = tok;
            }
        }

        self.next_token = final_next;
        if hit_stop || self.generated_tokens.len() >= self.max_gen_tokens {
            if hit_stop
                && self.pending_tool_call.is_some()
                && let Some(res) = self.dispatch_pending_tool(&mut piece)
            {
                return res;
            }
            self.hit_length = !hit_stop && self.generated_tokens.len() >= self.max_gen_tokens;
            self.finish_generation();
            let mut r = StepResult::empty();
            r.piece = if piece.is_empty() { None } else { Some(piece) };
            r.finished = true;
            return r;
        }

        self.update_live_metrics();
        let mut r = StepResult::empty();
        r.piece = if piece.is_empty() { None } else { Some(piece) };
        r
    }

    fn run_decode_single(&mut self, tok: u32, tool_ready: bool, piece: String) -> StepResult {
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
                );
            }
            let kind = InflightGpuKind::DecodeSingle {
                tok,
                pos: self.state_pos(),
                tool_ready,
                greedy_only: self.use_greedy_sampling(),
            };
            return self.begin_dense_token(kind, tok, piece);
        }
        self.gpu_greedy_tok = None;
        if let Some(team) = self.cpu_team.as_mut() {
            let state = self.state.take().expect("llm state missing");
            team.dispatch(
                state,
                CpuJobOp::ForwardToken {
                    token: tok,
                    compute_logits: true,
                },
            );
            self.waiting_busy_cores = false;
            self.inflight_kind = Some(InflightCpuKind::DecodeSingle { tok, tool_ready });
            return StepResult {
                piece: if piece.is_empty() { None } else { Some(piece) },
                finished: false,
            };
        }
        self.waiting_busy_cores = true;
        let runner = BspFallbackRunner::new(self.active_api_conn);
        let st = self.state.as_deref_mut().expect("llm state missing");
        let res = self.model.forward_token(tok, st, &runner, true);
        self.finish_decode_single(tok, tool_ready, piece, res)
    }

    fn finish_decode_single(
        &mut self,
        tok: u32,
        tool_ready: bool,
        mut piece: String,
        res: Result<(), &'static str>,
    ) -> StepResult {
        if res == Err(CANCELLED_ERR) {
            crate::input::acknowledge_live_cancel();
            self.stop();
            return StepResult {
                piece: if piece.is_empty() { None } else { Some(piece) },
                finished: true,
            };
        }
        if res.is_err() {
            self.finish_generation();
            return StepResult {
                piece: if piece.is_empty() { None } else { Some(piece) },
                finished: true,
            };
        }
        self.kv_tokens.push(tok);
        self.metrics.kv_pos = self.state_pos();
        if tool_ready {
            if let Some(res) = self.dispatch_pending_tool(&mut piece) {
                return res;
            }
            // Tool hop limit or context limit reached: continue cleanly from sampled token
            // without ever double-forwarding `tok`.
            self.next_token = self.sample_next_token();
            return StepResult {
                piece: if piece.is_empty() { None } else { Some(piece) },
                finished: false,
            };
        }
        self.next_token = self.sample_next_token();
        if let Some(rc) = &mut self.routecrack {
            rc.record_step(&[], 0, &[]);
        }
        self.update_live_metrics();
        StepResult {
            piece: if piece.is_empty() { None } else { Some(piece) },
            finished: false,
        }
    }

    fn finish_spec_verify(
        &mut self,
        base_pos: usize,
        mut piece: String,
        res: Result<(), &'static str>,
    ) -> StepResult {
        if res == Err(CANCELLED_ERR) {
            crate::input::acknowledge_live_cancel();
            self.stop();
            return StepResult {
                piece: if piece.is_empty() { None } else { Some(piece) },
                finished: true,
            };
        }
        if res.is_err() {
            self.finish_generation();
            return StepResult {
                piece: if piece.is_empty() { None } else { Some(piece) },
                finished: true,
            };
        }

        self.committed_buf.clear();
        let mut accepted = 0usize;
        let mut final_next = 0u32;
        let mut hit_stop = false;
        let mut hit_tool = false;

        for i in 0..self.draft_buf.len() {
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
                if self.consume_generated_token(target_tok, &mut piece) {
                    hit_tool = true;
                    break;
                }
            } else {
                final_next = target_tok;
                break;
            }
        }

        if !hit_stop && !hit_tool && accepted == self.draft_buf.len() {
            let st = self.state.as_deref_mut().expect("llm state missing");
            final_next = self
                .sampler
                .sample(st.batch_logits_mut(self.draft_buf.len()), &self.generated_tokens);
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
            &mut (&mut *self, &mut piece),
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
            cranos_runtime::tool_completion::SpeculativeToolStep::Return(res) => {
                return res;
            }
            cranos_runtime::tool_completion::SpeculativeToolStep::Continue(tok) => {
                final_next = tok;
            }
        }

        self.next_token = final_next;
        if hit_stop {
            if self.pending_tool_call.is_some()
                && let Some(res) = self.dispatch_pending_tool(&mut piece)
            {
                return res;
            }
            self.finish_generation();
            return StepResult {
                piece: if piece.is_empty() { None } else { Some(piece) },
                finished: true,
            };
        }

        self.update_live_metrics();
        StepResult {
            piece: if piece.is_empty() { None } else { Some(piece) },
            finished: false,
        }
    }

    fn use_greedy_sampling(&self) -> bool {
        self.sampler.temperature <= 0.0
            || matches!(
                self.stream_mode,
                InklingStreamMode::Header
                    | InklingStreamMode::ToolJson
                    | InklingStreamMode::XmlTool
                    | InklingStreamMode::QwenTool
            )
    }

    /// Uses deterministic greedy sampling while generating Inkling-2 headers and tool JSON
    /// so JSON keys, quotes, and code payloads never suffer random token slips.
    fn sample_next_token(&mut self) -> u32 {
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
            self.sampler
                .sample(&mut st.logits, &self.generated_tokens)
        }
    }

    fn finish_generation(&mut self) {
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

impl Drop for LlmSession {
    fn drop(&mut self) {
        let shared_active = crate::nvgpu_exec::is_shared_compute_ready()
            || crate::nvgpu_exec::is_shared_compute_lost();
        if let Some(bg) = self.bg_gpu_reupload.take() {
            match bg {
                BgGpuReupload::LeavingLostCard(leave_job) => {
                    crate::mem::adopt_pending_leave_job(leave_job);
                }
                BgGpuReupload::OpeningCard(open_job) => {
                    if let Some(leave_job) = open_job.into_leave_job() {
                        crate::mem::adopt_pending_leave_job(leave_job);
                    }
                }
                BgGpuReupload::Uploading(mut job) => {
                    if shared_active {
                        job.detach_for_async_reclaim();
                    }
                    drop(job);
                }
                BgGpuReupload::MappingWindow => {}
            }
        }
        crate::nvgpu_exec::set_compute_boost(false);
        self.cancel_pending_build();
        self.reclaim_any_job();
        if self.inference.gpu_attached() {
            crate::nvgpu_llm::detach_active_for_async_unload();
        }
    }
}
