//! Kernel state and HTTP telemetry/selftest endpoints for the native VR eye-view and
//! desktop hardware media capture pipeline (`GET /capture/pipeline/status` and
//! `POST /capture/pipeline/selftest`).

use alloc::{format, string::String};

use cranos_runtime::capture_pipeline::{
    CaptureSaveMode, CaptureSelftestSummary, DEFAULT_MIN_FREE_RESERVE_BYTES, MAX_ARTIFACT_BYTES,
    MAX_CAPTURE_HEIGHT, MAX_CAPTURE_WIDTH, MAX_LEDGER_ENTRIES, MP4_TRAILER_RESERVE_BYTES,
    run_selftest,
};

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
    let selftest_json = match report.last_summary {
        Some(s) => format!(
            "{{\"runs\":{},\"vr_eye_captures\":{},\"desktop_captures\":{},\"redaction_masks_verified\":{},\"low_disk_auto_finalizations\":{},\"concurrent_recording_screenshots\":{},\"ledger_roundtrips\":{},\"direct_host_write_only\":{},\"vr_fallback_blocked\":{}}}",
            report.selftest_runs,
            s.vr_eye_captures,
            s.desktop_captures,
            s.redaction_masks_verified,
            s.low_disk_auto_finalizations,
            s.concurrent_recording_screenshots,
            s.ledger_roundtrips,
            s.direct_host_write_only,
            s.vr_fallback_blocked,
        ),
        None => format!("{{\"runs\":{},\"last\":null}}", report.selftest_runs),
    };

    format!(
        "{{\"ok\":true,\"save_mode\":\"{}\",\"requires_external_permission\":{},\"vr_desktop_fallback_blocked\":true,\"ledger_format\":\"CRNCAP01\",\"gop_dims\":[{},{}],\"bounds\":{{\"max_width\":{},\"max_height\":{},\"max_artifact_bytes\":{},\"max_ledger_entries\":{},\"min_free_reserve_bytes\":{},\"mp4_trailer_reserve_bytes\":{}}},\"selftest\":{}}}\n",
        CaptureSaveMode::DirectHostWrite.as_str(),
        CaptureSaveMode::DirectHostWrite.requires_external_permission(),
        gw,
        gh,
        MAX_CAPTURE_WIDTH,
        MAX_CAPTURE_HEIGHT,
        MAX_ARTIFACT_BYTES,
        MAX_LEDGER_ENTRIES,
        DEFAULT_MIN_FREE_RESERVE_BYTES,
        MP4_TRAILER_RESERVE_BYTES,
        selftest_json,
    )
}

// Executes [`cranos_runtime::capture_pipeline::run_selftest`] inside kernel space, stores the
// verified summary, and returns structured JSON for `POST /capture/pipeline/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_selftest().map_err(|e| format!("{e}"))?;
    let runs = {
        let mut guard = CAPTURE_PIPELINE_STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    Ok(format!(
        "{{\"ok\":true,\"selftest_runs\":{},\"vr_eye_captures\":{},\"desktop_captures\":{},\"redaction_masks_verified\":{},\"low_disk_auto_finalizations\":{},\"concurrent_recording_screenshots\":{},\"ledger_roundtrips\":{},\"direct_host_write_only\":{},\"vr_fallback_blocked\":{}}}\n",
        runs,
        summary.vr_eye_captures,
        summary.desktop_captures,
        summary.redaction_masks_verified,
        summary.low_disk_auto_finalizations,
        summary.concurrent_recording_screenshots,
        summary.ledger_roundtrips,
        summary.direct_host_write_only,
        summary.vr_fallback_blocked,
    ))
}
