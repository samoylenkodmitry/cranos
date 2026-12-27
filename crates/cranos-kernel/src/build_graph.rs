//! Kernel status and selftest endpoints for the offline incremental build graph and feature
//! unifier (`GET /build/graph/status` and `POST /build/graph/selftest`, `#173` / `#7`).

use alloc::string::String;

use cranos_runtime::build_graph::{BuildGraphSelftestReport, run_selftest};
use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::{
    append_build_graph_selftest_json_into, append_build_graph_status_json_into,
};

use crate::sync::SpinMutex;

#[derive(Clone, Default)]
struct BuildGraphKernelState {
    runs: u64,
    last_report: Option<BuildGraphSelftestReport>,
}

static BUILD_GRAPH_STATE: SpinMutex<BuildGraphKernelState> =
    SpinMutex::new(BuildGraphKernelState {
        runs: 0,
        last_report: None,
    });

// Returns read-only JSON status for `GET /build/graph/status`.
pub(crate) fn status_json() -> String {
    let guard = BUILD_GRAPH_STATE.lock();
    let mut out = String::with_capacity(
        256 + guard
            .last_report
            .as_ref()
            .map_or(4, |rep| 240 + rep.detail.len()),
    );
    append_build_graph_status_json_into(&mut out, guard.runs, guard.last_report.as_ref());
    out
}

// Runs `cranos_runtime::build_graph::run_selftest` inside kernel space, caches the verified
// result, and returns structured JSON for `POST /build/graph/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let mut out = String::with_capacity(240 + report.detail.len());
    {
        let mut guard = BUILD_GRAPH_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        let runs = guard.runs;
        append_build_graph_selftest_json_into(&mut out, &report, Some(runs), true);
        guard.last_report = Some(report);
    }
    if ok { Ok(out) } else { Err(out) }
}
