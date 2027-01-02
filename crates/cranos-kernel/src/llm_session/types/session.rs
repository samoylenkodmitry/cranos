use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::{InferenceState, LoopCdMode, Model, RouteCrackEngine, Sampler};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::DflashAdaptiveState;
use cranos_runtime::power_policy::ModelPace;

use crate::llm_worker::{CpuApReclaim, LlmCpuTeam};
use crate::tools;

use super::super::prompt::Prompt;
use super::inflight::{InflightCpuKind, InflightGpuKind, InklingStreamMode};
use super::metrics::{InferenceInfo, PerfMetrics, SessionPhase};
use super::runners::SmpRunner;
use super::upload::BgGpuReupload;

pub struct LlmSession {
    pub(in crate::llm_session) model: Box<Model<'static>>,
    pub(in crate::llm_session) state: Option<Box<InferenceState>>,
    pub(in crate::llm_session) cpu_state_dirty: bool,
    pub(in crate::llm_session) cpu_team: Option<LlmCpuTeam>,
    pub(in crate::llm_session) inflight_kind: Option<InflightCpuKind>,
    pub(in crate::llm_session) inflight_gpu: Option<InflightGpuKind>,
    pub(in crate::llm_session) cpu_reclaim: Option<CpuApReclaim>,
    pub(in crate::llm_session) compute_pool_claim: Option<crate::svm_smp::LlmComputePoolClaim>,
    pub(in crate::llm_session) pace: ModelPace,
    pub(in crate::llm_session) cancelling: Option<LlmCpuTeam>,
    pub(in crate::llm_session) bg_gpu_reupload: Option<BgGpuReupload>,
    pub(in crate::llm_session) shared_gpu_faulted: bool,
    pub(in crate::llm_session) pending_gpu_kv_rebuild: bool,
    pub(in crate::llm_session) waiting_busy_cores: bool,
    pub(in crate::llm_session) active_api_conn: Option<usize>,
    pub(in crate::llm_session) prefill_runner: SmpRunner,
    pub(in crate::llm_session) decode_runner: SmpRunner,
    pub(in crate::llm_session) routecrack: Option<RouteCrackEngine>,
    pub(in crate::llm_session) draft_buf: Vec<u32>,
    pub(in crate::llm_session) verify_batch: Vec<u32>,
    pub(in crate::llm_session) committed_buf: Vec<u32>,
    pub(in crate::llm_session) kv_tokens: Vec<u32>,
    pub(in crate::llm_session) active_thinking: bool,
    pub(in crate::llm_session) active_loopcd: LoopCdMode,
    pub(in crate::llm_session) active_tools: bool,
    pub(in crate::llm_session) active_tools_rev: u64,
    pub(in crate::llm_session) prefill_kv_base: usize,
    pub(in crate::llm_session) prefill_is_tool: bool,
    pub(in crate::llm_session) stream_mode: InklingStreamMode,
    pub(in crate::llm_session) header_buf: String,
    pub(in crate::llm_session) tool_name: String,
    pub(in crate::llm_session) tool_json_buf: String,
    pub(in crate::llm_session) xml_json_buf: String,
    pub(in crate::llm_session) pending_tool_call: Option<(String, String)>,
    pub(in crate::llm_session) pending_build: Option<tools::BuildReceipt>,
    pub(in crate::llm_session) external_tools: bool,
    pub(in crate::llm_session) emitted_tool_calls: Vec<crate::openai::EmittedToolCall>,
    pub(in crate::llm_session) emitted_tc_count: usize,
    pub(in crate::llm_session) tool_call_seq: u64,
    pub(in crate::llm_session) hit_length: bool,
    pub(in crate::llm_session) hit_stop_seq: bool,
    pub(in crate::llm_session) inference: InferenceInfo,
    pub(in crate::llm_session) gpu_greedy_tok: Option<u32>,
    pub(in crate::llm_session) qwen4_spec_logits: Vec<f32>,
    pub(in crate::llm_session) df2: DflashAdaptiveState,
    pub(in crate::llm_session) sampler: Sampler,
    pub(in crate::llm_session) decode_byte_buf: Vec<u8>,
    pub(in crate::llm_session) utf8_pending: Vec<u8>,
    pub(in crate::llm_session) phase: SessionPhase,
    pub(in crate::llm_session) prompt: Prompt,
    pub(in crate::llm_session) profile: cranos_runtime::boot_profile::BootProfile,
    pub(in crate::llm_session) generated_tokens: Vec<u32>,
    pub(in crate::llm_session) max_gen_tokens: usize,
    pub(in crate::llm_session) next_token: u32,
    pub(in crate::llm_session) t_start_ns: u64,
    pub(in crate::llm_session) t_decode_start_ns: u64,
    pub metrics: PerfMetrics,
    pub parse_ms: u64,
}
