//! Kernel status and selftest endpoints for the bare-metal self-profiling span ring,
//! frame-jank overlap attribution, steady-frame regression ledger, and paired ABAB verdict engine
//! (`GET /diagnostics/profiler/status`, `POST /diagnostics/profiler/selftest`, `#274`, `#173`, `#1`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::perf_profiler_policy::{
    PERF_POLICY_VERSION, PerfProfilerPolicy, PerfProfilerRing, PerfProfilerSelftestReport,
    PerfSubsystem, SPAN_RING_CAPACITY, run_selftest,
};
use serde_json::{Value, json};

use crate::cpu;
use crate::sync::SpinMutex;

struct ProfilerKernelState {
    policy: PerfProfilerPolicy,
    ring: PerfProfilerRing,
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
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static PROFILER_STATE: SpinMutex<Option<ProfilerKernelState>> = SpinMutex::new(None);

fn report_json(r: PerfProfilerSelftestReport) -> Value {
    json!({
        "ring_spans_recorded": r.ring_spans_recorded,
        "ring_retained": r.ring_retained,
        "ring_dropped": r.ring_dropped,
        "percentiles_verified": r.percentiles_verified,
        "jank_attribution_verified": r.jank_attribution_verified,
        "ledger_gate_verified": r.ledger_gate_verified,
        "abab_verdicts_verified": r.abab_verdicts_verified,
        "codec_verified": r.codec_verified,
    })
}

pub(crate) fn status_json() -> String {
    let (policy, total, retained, dropped, subsystems, recent, runs, last) = {
        let mut guard = PROFILER_STATE.lock();
        let st = guard.get_or_insert_with(ProfilerKernelState::new);
        let all = st.ring.all_subsystem_stats();
        let sub_vals: Vec<Value> = all
            .iter()
            .filter(|s| s.count > 0)
            .map(|s| {
                json!({
                    "subsystem": s.subsystem.as_str(),
                    "count": s.count,
                    "total_us": s.total_us,
                    "p50_us": s.p50_us,
                    "p95_us": s.p95_us,
                    "p99_us": s.p99_us,
                    "max_us": s.max_us,
                })
            })
            .collect();
        let recent_vals: Vec<Value> = st
            .ring
            .latest_spans(8)
            .into_iter()
            .map(|e| {
                json!({
                    "seq": e.seq,
                    "cpu_id": e.cpu_id,
                    "subsystem": e.subsystem.as_str(),
                    "site_hash": e.site_hash,
                    "start_us": e.start_us,
                    "duration_us": e.duration_us,
                })
            })
            .collect();
        (
            st.policy.clone(),
            st.ring.total_recorded(),
            st.ring.len(),
            st.ring.dropped_before_wrap(),
            sub_vals,
            recent_vals,
            st.selftest_runs,
            st.last_report,
        )
    };
    let body = json!({
        "ok": true,
        "version": PERF_POLICY_VERSION,
        "ring_capacity": SPAN_RING_CAPACITY,
        "ring": {
            "total_recorded": total,
            "retained": retained,
            "dropped_before_wrap": dropped,
        },
        "policy": {
            "generation": policy.generation,
            "frame_budget_us": policy.frame_budget_us,
            "severe_jank_us": policy.severe_jank_us,
            "abab_min_effect_ppm": policy.abab_min_effect_ppm,
            "abab_noise_floor_ppm": policy.abab_noise_floor_ppm,
            "ledger_rows": policy.ledger_rows.len(),
        },
        "subsystems": subsystems,
        "recent_spans": recent,
        "selftest": {
            "runs": runs,
            "last": last.map(report_json),
        },
    });
    format!("{body}\n")
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| format!("{e}"))?;
    let runs = {
        let mut guard = PROFILER_STATE.lock();
        let st = guard.get_or_insert_with(ProfilerKernelState::new);
        st.selftest_runs = st.selftest_runs.saturating_add(1);
        st.last_report = Some(report);
        st.selftest_runs
    };
    let body = json!({
        "ok": true,
        "runs": runs,
        "report": report_json(report),
    });
    Ok(format!("{body}\n"))
}
