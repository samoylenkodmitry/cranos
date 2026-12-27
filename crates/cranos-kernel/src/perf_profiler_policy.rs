//! Kernel status and selftest endpoints for the bare-metal self-profiling span ring,
//! frame-jank overlap attribution, steady-frame regression ledger, and paired ABAB verdict engine
//! (`GET /diagnostics/profiler/status`, `POST /diagnostics/profiler/selftest`, `#274`, `#173`, `#1`).

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;

use cranos_runtime::kernel_policy_endpoints_hotpath::{
    PerfProfilerStatusView, write_perf_profiler_selftest_json_into,
    write_perf_profiler_status_json_into,
};
use cranos_runtime::perf_profiler_policy::{
    PerfProfilerPolicy, PerfProfilerRing, PerfProfilerSelftestReport, PerfSubsystem, SpanSample,
    run_selftest,
};

use crate::cpu;
use crate::sync::SpinMutex;

struct ProfilerKernelState {
    policy: PerfProfilerPolicy,
    ring: PerfProfilerRing,
    recent_scratch: Vec<SpanSample>,
    selftest_runs: u64,
    last_report: Option<PerfProfilerSelftestReport>,
}

impl ProfilerKernelState {
    fn new() -> Self {
        let mut ring = PerfProfilerRing::new();
        let now_us = cpu::now_nanos() / 1_000;
        ring.record_span(0, PerfSubsystem::DesktopCompositor, 0x1, now_us, 1);
        Self {
            policy: PerfProfilerPolicy::default(),
            ring,
            recent_scratch: Vec::with_capacity(8),
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static PROFILER_STATE: SpinMutex<Option<ProfilerKernelState>> = SpinMutex::new(None);

pub(crate) fn status_json() -> String {
    let mut guard = PROFILER_STATE.lock();
    let st = guard.get_or_insert_with(ProfilerKernelState::new);
    let subsystems = st.ring.all_subsystem_stats();
    st.ring.latest_spans_into(8, &mut st.recent_scratch);
    let view = PerfProfilerStatusView {
        policy_generation: st.policy.generation,
        frame_budget_us: st.policy.frame_budget_us,
        severe_jank_us: st.policy.severe_jank_us,
        abab_min_effect_ppm: st.policy.abab_min_effect_ppm,
        abab_noise_floor_ppm: st.policy.abab_noise_floor_ppm,
        ledger_rows: st.policy.ledger_rows.len(),
        total_recorded: st.ring.total_recorded(),
        retained: st.ring.len(),
        dropped_before_wrap: st.ring.dropped_before_wrap(),
        subsystems: &subsystems,
        recent_spans: &st.recent_scratch,
        selftest_runs: st.selftest_runs,
        last_report: st.last_report,
    };
    let mut out = String::with_capacity(1536);
    write_perf_profiler_status_json_into(&mut out, &view);
    out
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| display_to_string(&e, 96))?;
    let runs = {
        let mut guard = PROFILER_STATE.lock();
        let st = guard.get_or_insert_with(ProfilerKernelState::new);
        st.selftest_runs = st.selftest_runs.saturating_add(1);
        st.last_report = Some(report);
        st.selftest_runs
    };
    let mut out = String::with_capacity(320);
    write_perf_profiler_selftest_json_into(&mut out, runs, &report);
    Ok(out)
}
