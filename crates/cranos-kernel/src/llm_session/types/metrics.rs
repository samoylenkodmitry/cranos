use alloc::string::String;

use super::super::compute::Compute;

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

pub(in crate::llm_session) const MAX_TOOL_HOPS_PER_TURN: u32 = 8;

/// Copyable session metadata for the network stack. GPU teardown can occur
/// after activation, so resolve the live backend when a client asks for it.
#[derive(Clone, Copy)]
pub struct InferenceInfo {
    pub supports_tools: bool,
    pub(in crate::llm_session) compute: Compute,
}

impl InferenceInfo {
    pub(crate) fn gpu_attached(self) -> bool {
        self.compute == Compute::Gpu
    }

    pub(crate) fn gpu_cooling(self) -> bool {
        self.gpu_attached() && crate::nvgpu_llm::is_active() && crate::power::is_gpu_cooling()
    }

    pub(in crate::llm_session) fn gpu_paused(self) -> bool {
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
