//! Kernel state and HTTP telemetry/selftest endpoints for the native VR eye-view and
//! desktop hardware media capture pipeline (`GET /capture/pipeline/status` and
//! `POST /capture/pipeline/selftest`).

use alloc::string::String;

use cranos_runtime::capture_pipeline::{CaptureSelftestSummary, run_selftest};
use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    CapturePipelineStatusView, write_capture_pipeline_selftest_json_into,
    write_capture_pipeline_status_json_into,
};
use cranos_runtime::kernel_tail_13mod_hotpath::append_capture_pipeline_error_into;

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct CapturePipelineReport {
    selftest_runs: u64,
    last_summary: Option<CaptureSelftestSummary>,
}

static CAPTURE_PIPELINE_STATE: SpinMutex<CapturePipelineReport> =
    SpinMutex::new(CapturePipelineReport {
        selftest_runs: 0,
        last_summary: None,
    });

// Returns live desktop display geometry, capture bounds, direct-write policy status,
// and the latest recorded `POST /capture/pipeline/selftest` summary.
pub(crate) fn status_json() -> String {
    let (gw, gh) = crate::fb::screen_dims();
    let report = *CAPTURE_PIPELINE_STATE.lock();
    let mut out = String::with_capacity(768);
    write_capture_pipeline_status_json_into(
        &mut out,
        &CapturePipelineStatusView {
            gop_width: gw,
            gop_height: gh,
            selftest_runs: report.selftest_runs,
            last_summary: report.last_summary,
        },
    );
    out
}

// Executes [`cranos_runtime::capture_pipeline::run_selftest`] inside kernel space, stores the
// verified summary, and returns structured JSON for `POST /capture/pipeline/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_selftest().map_err(|e| {
        let mut msg = String::with_capacity(64);
        append_capture_pipeline_error_into(&e, &mut msg);
        msg
    })?;
    let runs = {
        let mut guard = CAPTURE_PIPELINE_STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(384);
    write_capture_pipeline_selftest_json_into(&mut out, runs, summary);
    Ok(out)
}
