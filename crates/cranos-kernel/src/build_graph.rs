//! Kernel status and selftest endpoints for the offline incremental build graph and feature
//! unifier (`GET /build/graph/status` and `POST /build/graph/selftest`, `#173` / `#7`).

use alloc::{format, string::String};

use cranos_runtime::build_graph::{
    BuildGraphSelftestReport, DEFAULT_MAX_CFGS, DEFAULT_MAX_ENVS, DEFAULT_MAX_RERUN_PATHS,
    MAX_WORKSPACE_PACKAGES, run_selftest,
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
    let selftest_json = match &guard.last_report {
        Some(rep) => {
            let trimmed = rep.to_json();
            String::from(trimmed.trim_end())
        }
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"offline_only\":true,\"host_target_isolation\":true,\"sandboxed_build_scripts\":true,\"sandboxed_proc_macros\":true,\"max_workspace_packages\":{},\"limits\":{{\"max_cfgs\":{},\"max_envs\":{},\"max_rerun_paths\":{}}},\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        MAX_WORKSPACE_PACKAGES,
        DEFAULT_MAX_CFGS,
        DEFAULT_MAX_ENVS,
        DEFAULT_MAX_RERUN_PATHS,
        guard.runs,
        selftest_json,
    )
}

// Runs `cranos_runtime::build_graph::run_selftest` inside kernel space, caches the verified
// result, and returns structured JSON for `POST /build/graph/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let json = report.to_json();
    let runs = {
        let mut guard = BUILD_GRAPH_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.runs
    };
    let with_runs = match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    };
    if ok { Ok(with_runs) } else { Err(with_runs) }
}
