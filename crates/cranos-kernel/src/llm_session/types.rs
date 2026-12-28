use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_llm::{InferenceState, LoopCdMode, Model, ParallelRunner, RouteCrackEngine, Sampler};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::DflashAdaptiveState;
use cranos_runtime::power_policy::ModelPace;

use crate::kprintln;
use crate::llm_worker::{CpuApReclaim, LlmCpuTeam};
use crate::nvgpu_card::{SharedCardLeaveJob, SharedCardOpenJob};
use crate::nvgpu_llm::GpuUploadJob;
use crate::smp;
use crate::tools;

use super::compute::Compute;
use super::prompt::Prompt;

pub struct SmpRunner {
    pub(super) workers: usize,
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

pub(super) struct BspFallbackRunner {
    pub(super) cancelled: AtomicBool,
    pub(super) api_conn: Option<usize>,
}

impl BspFallbackRunner {
    pub(super) fn new(api_conn: Option<usize>) -> Self {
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

pub(super) enum InflightCpuKind {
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

pub(super) enum InflightGpuKind {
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
    DraftTokens {
        anchor_tok: u32,
    },
    DecodeSpecVerify {
        base_pos: usize,
        greedy_only: bool,
    },
    CommitSpec {
        base_pos: usize,
        draft_len: usize,
        accepted: usize,
        final_next: u32,
        hit_stop: bool,
        hit_tool: bool,
        greedy_only: bool,
        greedy_out: [u32; 8],
    },
}

pub(super) enum CpuTeamReady {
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
pub(super) enum InklingStreamMode {
    Text,
    Header,
    Thinking,
    ToolJson,
    XmlTool,
    QwenTool,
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

pub(super) const MAX_TOOL_HOPS_PER_TURN: u32 = 8;

/// Copyable session metadata for the network stack. GPU teardown can occur
/// after activation, so resolve the live backend when a client asks for it.
#[derive(Clone, Copy)]
pub struct InferenceInfo {
    pub supports_tools: bool,
    pub(super) compute: Compute,
}

impl InferenceInfo {
    pub(crate) fn gpu_attached(self) -> bool {
        self.compute == Compute::Gpu
    }

    pub(crate) fn gpu_cooling(self) -> bool {
        self.gpu_attached() && crate::nvgpu_llm::is_active() && crate::power::is_gpu_cooling()
    }

    pub(super) fn gpu_paused(self) -> bool {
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

pub(super) fn upload_model(model: &Model<'_>) -> Compute {
    compute_from_upload_result(crate::nvgpu_llm::try_load_model(model))
}

pub(super) enum BgGpuReupload {
    LeavingLostCard(SharedCardLeaveJob),
    OpeningCard(Box<SharedCardOpenJob>),
    MappingWindow,
    Uploading(GpuUploadJob),
}

pub struct LlmSession {
    pub(super) model: Box<Model<'static>>,
    pub(super) state: Option<Box<InferenceState>>,
    pub(super) cpu_state_dirty: bool,
    pub(super) cpu_team: Option<LlmCpuTeam>,
    pub(super) inflight_kind: Option<InflightCpuKind>,
    pub(super) inflight_gpu: Option<InflightGpuKind>,
    pub(super) cpu_reclaim: Option<CpuApReclaim>,
    pub(super) compute_pool_claim: Option<crate::svm_smp::LlmComputePoolClaim>,
    pub(super) pace: ModelPace,
    pub(super) cancelling: Option<LlmCpuTeam>,
    pub(super) bg_gpu_reupload: Option<BgGpuReupload>,
    pub(super) shared_gpu_faulted: bool,
    pub(super) pending_gpu_kv_rebuild: bool,
    pub(super) waiting_busy_cores: bool,
    pub(super) active_api_conn: Option<usize>,
    pub(super) prefill_runner: SmpRunner,
    pub(super) decode_runner: SmpRunner,
    pub(super) routecrack: Option<RouteCrackEngine>,
    pub(super) draft_buf: Vec<u32>,
    pub(super) verify_batch: Vec<u32>,
    pub(super) committed_buf: Vec<u32>,
    pub(super) kv_tokens: Vec<u32>,
    pub(super) active_thinking: bool,
    pub(super) active_loopcd: LoopCdMode,
    pub(super) active_tools: bool,
    pub(super) active_tools_rev: u64,
    pub(super) prefill_kv_base: usize,
    pub(super) prefill_is_tool: bool,
    pub(super) stream_mode: InklingStreamMode,
    pub(super) header_buf: String,
    pub(super) tool_name: String,
    pub(super) tool_json_buf: String,
    pub(super) xml_json_buf: String,
    pub(super) pending_tool_call: Option<(String, String)>,
    pub(super) pending_build: Option<tools::BuildReceipt>,
    pub(super) external_tools: bool,
    pub(super) emitted_tool_calls: Vec<crate::openai::EmittedToolCall>,
    pub(super) emitted_tc_count: usize,
    pub(super) tool_call_seq: u64,
    pub(super) hit_length: bool,
    pub(super) hit_stop_seq: bool,
    pub(super) inference: InferenceInfo,
    pub(super) gpu_greedy_tok: Option<u32>,
    pub(super) qwen4_spec_logits: Vec<f32>,
    pub(super) df2: DflashAdaptiveState,
    pub(super) sampler: Sampler,
    pub(super) decode_byte_buf: Vec<u8>,
    pub(super) utf8_pending: Vec<u8>,
    pub(super) phase: SessionPhase,
    pub(super) prompt: Prompt,
    pub(super) profile: cranos_runtime::boot_profile::BootProfile,
    pub(super) generated_tokens: Vec<u32>,
    pub(super) max_gen_tokens: usize,
    pub(super) next_token: u32,
    pub(super) t_start_ns: u64,
    pub(super) t_decode_start_ns: u64,
    pub metrics: PerfMetrics,
    pub parse_ms: u64,
}
