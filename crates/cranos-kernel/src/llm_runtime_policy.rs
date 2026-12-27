//! Kernel status and selftest endpoints for the local LLM multi-model KV-prefix budgeter,
//! thermal/Venus/VR co-existence pacer, and lossless speculative-draft parity gate
//! (`GET /llm/policy/status`, `POST /llm/policy/selftest`, `#5` / `#1` / `#2`).

use alloc::string::String;

use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;

use cranos_runtime::kernel_policy_endpoints_hotpath::{
    LlmPolicyStatusView, write_llm_policy_selftest_json_into, write_llm_policy_status_json_into,
};
use cranos_runtime::llm_runtime_policy::{
    CoexistenceInput, LlmCoexistencePacer, LlmPolicySelftestReport, VENUS_MAX_STEP_BUDGET_US,
    run_selftest,
};

use crate::sync::SpinMutex;

const DEFAULT_VRAM_TOTAL_MIB: u32 = 8192;
const DEFAULT_VRAM_MODEL_BASE_MIB: u32 = 4096;

struct LlmRuntimePolicyState {
    pacer: LlmCoexistencePacer,
    selftest_runs: u64,
    last_report: Option<LlmPolicySelftestReport>,
}

impl LlmRuntimePolicyState {
    fn new() -> Self {
        Self {
            pacer: LlmCoexistencePacer::default(),
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static LLM_POLICY_STATE: SpinMutex<Option<LlmRuntimePolicyState>> = SpinMutex::new(None);

pub(crate) fn status_json() -> String {
    let pwr = crate::power::snapshot();
    let active_venus_clients =
        crate::gpu_bridge::active_venus_client_count().min(u16::MAX as usize) as u16;
    let vr_streaming_active = crate::gpu_bridge::has_vr_bus_clients();
    let gpu_temp_c = pwr.gpu_temp_c.unwrap_or(0);
    let cpu_temp_c = pwr.temp_c.unwrap_or(0);
    let gpu_power_mw = pwr.cpu_w.unwrap_or(0).saturating_mul(1000);

    let input = CoexistenceInput {
        gpu_temp_c,
        cpu_temp_c,
        gpu_power_mw,
        active_venus_clients,
        vr_streaming_active,
        vram_total_mib: DEFAULT_VRAM_TOTAL_MIB,
        vram_model_base_mib: DEFAULT_VRAM_MODEL_BASE_MIB,
    };

    let (budget, evaluations, hard_pause_entries, backoff_entries, runs, last) = {
        let mut guard = LLM_POLICY_STATE.lock();
        let st = guard.get_or_insert_with(LlmRuntimePolicyState::new);
        let budget = st.pacer.evaluate(input);
        (
            budget,
            st.pacer.evaluations(),
            st.pacer.hard_pause_entries(),
            st.pacer.backoff_entries(),
            st.selftest_runs,
            st.last_report,
        )
    };

    let view = LlmPolicyStatusView {
        gpu_temp_c: pwr.gpu_temp_c,
        cpu_temp_c: pwr.temp_c,
        active_venus_clients,
        vr_streaming_active,
        budget,
        evaluations,
        backoff_entries,
        hard_pause_entries,
        selftest_runs: runs,
        last_report: last,
    };
    let mut out = String::with_capacity(1024);
    write_llm_policy_status_json_into(&mut out, &view);
    out
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| display_to_string(&e, 96))?;
    if !report.thermal_hysteresis_verified
        || !report.parity_fault_fail_closed_verified
        || report.max_graphics_step_budget_us > VENUS_MAX_STEP_BUDGET_US
    {
        return Err(String::from(
            "llm runtime policy selftest failed invariants",
        ));
    }
    let runs = {
        let mut guard = LLM_POLICY_STATE.lock();
        let st = guard.get_or_insert_with(LlmRuntimePolicyState::new);
        st.selftest_runs = st.selftest_runs.saturating_add(1);
        st.last_report = Some(report);
        st.selftest_runs
    };
    let mut out = String::with_capacity(384);
    write_llm_policy_selftest_json_into(&mut out, runs, &report);
    Ok(out)
}
