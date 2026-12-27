//! Kernel status and execution endpoints for the Track F Stage 5 autonomous driver-development
//! acceptance suite (`GET /dev/acceptance/status` and `POST /dev/acceptance/run`, `#173`).

use alloc::string::String;

use cranos_runtime::dev_acceptance::{
    AcceptanceSuiteReport, run_acceptance_suite, write_status_json_into,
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
    let mut out = String::with_capacity(4096);
    let guard = DEV_ACCEPTANCE_STATE.lock();
    write_status_json_into(guard.last_report.as_ref(), guard.runs, &mut out);
    out
}

/// Runs [`cranos_runtime::dev_acceptance::run_acceptance_suite`] inside kernel space, stores the
/// verified report, and returns structured JSON for `POST /dev/acceptance/run`.
pub(crate) fn run_json() -> Result<String, String> {
    let report = run_acceptance_suite();
    let passed = report.all_passed();
    let mut out = String::with_capacity(4096);
    {
        let mut guard = DEV_ACCEPTANCE_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        let runs = guard.runs;
        report.write_report_with_runs_json_into(runs, &mut out);
        guard.last_report = Some(report);
    }
    if passed {
        Ok(out)
    } else {
        out.insert_str(0, "acceptance suite failed: ");
        Err(out)
    }
}
