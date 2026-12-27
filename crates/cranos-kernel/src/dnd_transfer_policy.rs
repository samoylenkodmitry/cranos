//! Kernel status and selftest endpoints for the host-mediated cross-container drag-and-drop
//! transfer broker (`GET /desktop/dnd-transfer/policy` and `POST /desktop/dnd-transfer/selftest`).

use alloc::string::String;

use cranos_runtime::dnd_transfer_policy::{DndSelftestSummary, run_selftest};
use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;
use cranos_runtime::kernel_policy_tail_hotpath::{
    write_dnd_policy_selftest_json, write_dnd_policy_status_json,
};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct DndPolicyKernelReport {
    selftest_runs: u64,
    last_summary: Option<DndSelftestSummary>,
}

static DND_POLICY_REPORT: SpinMutex<DndPolicyKernelReport> =
    SpinMutex::new(DndPolicyKernelReport {
        selftest_runs: 0,
        last_summary: None,
    });

// Returns read-only policy defaults, direction modes, safety limits, and latest selftest telemetry.
pub(crate) fn status_json() -> String {
    let report = *DND_POLICY_REPORT.lock();
    let mut out = String::with_capacity(512);
    write_dnd_policy_status_json(&mut out, report.selftest_runs, report.last_summary);
    out
}

// Executes [`cranos_runtime::dnd_transfer_policy::run_selftest`] inside kernel space and returns
// verified summary JSON for `POST /desktop/dnd-transfer/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_selftest().map_err(|e| display_to_string(&e, 96))?;
    let runs = {
        let mut guard = DND_POLICY_REPORT.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(256);
    write_dnd_policy_selftest_json(&mut out, runs, summary);
    Ok(out)
}
