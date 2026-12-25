//! Kernel status and selftest endpoints for the local LLM multi-model KV-prefix budgeter,
//! thermal/Venus/VR co-existence pacer, and lossless speculative-draft parity gate
//! (`GET /llm/policy/status`, `POST /llm/policy/selftest`, `#5` / `#1` / `#2`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::llm_runtime_policy::{
    CoexistenceInput, IDLE_MAX_STEP_BUDGET_US, LLM_POLICY_VERSION, LlmCoexistencePacer,
    LlmPolicySelftestReport, MAX_DRAFT_DEPTH, MIN_DRAFT_DEPTH, THERMAL_BACKOFF_START_C,
    THERMAL_HARD_PAUSE_C, THERMAL_RESUME_BELOW_C, VENUS_MAX_STEP_BUDGET_US, VR_MAX_STEP_BUDGET_US,
    run_selftest,
};
use serde_json::{Value, json};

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

fn report_json(r: LlmPolicySelftestReport) -> Value {
    json!({
        "pacer_checks_passed": r.pacer_checks_passed,
        "max_graphics_step_budget_us": r.max_graphics_step_budget_us,
        "thermal_hysteresis_verified": r.thermal_hysteresis_verified,
        "kv_queries_verified": r.kv_queries_verified,
        "kv_invalidations_verified": r.kv_invalidations_verified,
        "speculative_rounds_verified": r.speculative_rounds_verified,
        "peak_draft_depth_reached": r.peak_draft_depth_reached,
        "parity_fault_fail_closed_verified": r.parity_fault_fail_closed_verified,
    })
}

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

    let body = json!({
        "ok": true,
        "version": LLM_POLICY_VERSION,
        "live_sensors": {
            "gpu_temp_c": pwr.gpu_temp_c,
            "cpu_temp_c": pwr.temp_c,
            "active_venus_clients": active_venus_clients,
            "vr_streaming_active": vr_streaming_active,
        },
        "thresholds": {
            "idle_max_step_budget_us": IDLE_MAX_STEP_BUDGET_US,
            "venus_max_step_budget_us": VENUS_MAX_STEP_BUDGET_US,
            "vr_max_step_budget_us": VR_MAX_STEP_BUDGET_US,
            "thermal_backoff_start_c": THERMAL_BACKOFF_START_C,
            "thermal_hard_pause_c": THERMAL_HARD_PAUSE_C,
            "thermal_resume_below_c": THERMAL_RESUME_BELOW_C,
            "min_draft_depth": MIN_DRAFT_DEPTH,
            "max_draft_depth": MAX_DRAFT_DEPTH,
        },
        "active_budget": {
            "thermal_zone": budget.thermal_zone.as_str(),
            "step_budget_us": budget.step_budget_us,
            "max_prefill_chunk": budget.max_prefill_chunk,
            "cooling_pause_ms": budget.cooling_pause_ms,
            "allow_speculative_draft": budget.allow_speculative_draft,
            "expert_cache_target_mib": budget.expert_cache_target_mib,
            "preserve_model_weights": budget.preserve_model_weights,
            "preserve_venus_windows": budget.preserve_venus_windows,
        },
        "pacer_stats": {
            "evaluations": evaluations,
            "backoff_entries": backoff_entries,
            "hard_pause_entries": hard_pause_entries,
        },
        "selftest": {
            "runs": runs,
            "last": last.map(report_json),
        },
    })
    .to_string();
    format!("{body}\n")
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| format!("{e}"))?;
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
    let body = json!({
        "ok": true,
        "version": LLM_POLICY_VERSION,
        "selftest_runs": runs,
        "report": report_json(report),
    })
    .to_string();
    Ok(format!("{body}\n"))
}
