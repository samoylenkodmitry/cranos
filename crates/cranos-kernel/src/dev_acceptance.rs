//! Kernel status and execution endpoints for the Track F Stage 5 autonomous driver-development
//! acceptance suite (`GET /dev/acceptance/status` and `POST /dev/acceptance/run`, `#173`).

use alloc::{format, string::String};

use cranos_runtime::dev_acceptance::{
    ACCEPTANCE_TASK_COUNT, AcceptanceSuiteReport, run_acceptance_suite,
};

use crate::sync::SpinMutex;

#[derive(Clone, Default)]
struct DevAcceptanceState {
    runs: u64,
    last_report: Option<AcceptanceSuiteReport>,
}

static DEV_ACCEPTANCE_STATE: SpinMutex<DevAcceptanceState> = SpinMutex::new(DevAcceptanceState {
    runs: 0,
    last_report: None,
});

/// Returns read-only JSON status for `GET /dev/acceptance/status`, including the latest recorded
/// `POST /dev/acceptance/run` report when available.
pub(crate) fn status_json() -> String {
    let guard = DEV_ACCEPTANCE_STATE.lock();
    match &guard.last_report {
        Some(report) => inject_runs(&report.to_json(), guard.runs),
        None => format!(
            "{{\"ok\":true,\"acceptance_task_count\":{},\"offline_only\":true,\"runs\":{},\"last\":null}}\n",
            ACCEPTANCE_TASK_COUNT, guard.runs
        ),
    }
}

/// Runs [`cranos_runtime::dev_acceptance::run_acceptance_suite`] inside kernel space, stores the
/// verified report, and returns structured JSON for `POST /dev/acceptance/run`.
pub(crate) fn run_json() -> Result<String, String> {
    let report = run_acceptance_suite();
    let passed = report.all_passed();
    let raw_json = report.to_json();
    let runs = {
        let mut guard = DEV_ACCEPTANCE_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.runs
    };
    let with_runs = inject_runs(&raw_json, runs);
    if passed {
        Ok(with_runs)
    } else {
        Err(format!("acceptance suite failed: {with_runs}"))
    }
}

fn inject_runs(json: &str, runs: u64) -> String {
    let body = json.trim_end();
    if let Some(prefix) = body.strip_suffix('}') {
        format!("{prefix},\"runs\":{runs}}}\n")
    } else {
        format!("{body}\n")
    }
}
