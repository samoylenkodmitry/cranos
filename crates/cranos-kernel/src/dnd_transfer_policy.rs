//! Kernel status and selftest endpoints for the host-mediated cross-container drag-and-drop
//! transfer broker (`GET /desktop/dnd-transfer/policy` and `POST /desktop/dnd-transfer/selftest`).

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::dnd_transfer_policy::{
    DndDirectionPolicy, DndGlobalPolicy, DndSelftestSummary, MAX_CONTAINER_DND_POLICIES,
    MAX_FILES_PER_DROP_LIMIT, MAX_SINGLE_FILE_LIMIT_BYTES, MAX_TOTAL_DROP_LIMIT_BYTES,
    run_selftest,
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
    let defaults = DndGlobalPolicy::default();
    let directions: Vec<String> = DndDirectionPolicy::ALL
        .iter()
        .map(|d| format!("\"{}\"", d.as_str()))
        .collect();
    let report = *DND_POLICY_REPORT.lock();
    let selftest_json = match report.last_summary {
        Some(s) => format!(
            "{{\"runs\":{},\"successful_drops\":{},\"blocked_sniff_and_replays\":{},\"blocked_disguised_payloads\":{},\"blocked_unsafe_filenames\":{},\"revocations\":{},\"ledger_checks\":{}}}",
            report.selftest_runs,
            s.successful_drops,
            s.blocked_sniff_and_replays,
            s.blocked_disguised_payloads,
            s.blocked_unsafe_filenames,
            s.revocations,
            s.ledger_checks,
        ),
        None => format!("{{\"runs\":{},\"last\":null}}", report.selftest_runs),
    };

    format!(
        "{{\"ok\":true,\"ledger_format\":\"CRNDRG01\",\"default_container_policy\":\"disabled\",\"host_brokered_cross_container\":true,\"defaults\":{{\"dnd_enabled\":{},\"abort_on_lock_screen\":{},\"require_owner_confirm_cross_container\":{},\"require_owner_confirm_executable\":{},\"max_files_per_drop\":{},\"max_single_file_bytes\":{},\"max_total_drop_bytes\":{}}},\"hard_limits\":{{\"max_files_per_drop\":{},\"max_single_file_bytes\":{},\"max_total_drop_bytes\":{},\"max_container_policies\":{}}},\"directions\":[{}],\"selftest\":{}}}\n",
        defaults.dnd_enabled,
        defaults.abort_on_lock_screen,
        defaults.require_owner_confirm_cross_container,
        defaults.require_owner_confirm_executable,
        defaults.max_files_per_drop,
        defaults.max_single_file_bytes,
        defaults.max_total_drop_bytes,
        MAX_FILES_PER_DROP_LIMIT,
        MAX_SINGLE_FILE_LIMIT_BYTES,
        MAX_TOTAL_DROP_LIMIT_BYTES,
        MAX_CONTAINER_DND_POLICIES,
        directions.join(","),
        selftest_json,
    )
}

// Executes [`cranos_runtime::dnd_transfer_policy::run_selftest`] inside kernel space and returns
// verified summary JSON for `POST /desktop/dnd-transfer/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_selftest().map_err(|e| format!("{e}"))?;
    let runs = {
        let mut guard = DND_POLICY_REPORT.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    Ok(format!(
        "{{\"ok\":true,\"selftest_runs\":{},\"successful_drops\":{},\"blocked_sniff_and_replays\":{},\"blocked_disguised_payloads\":{},\"blocked_unsafe_filenames\":{},\"revocations\":{},\"ledger_checks\":{}}}\n",
        runs,
        summary.successful_drops,
        summary.blocked_sniff_and_replays,
        summary.blocked_disguised_payloads,
        summary.blocked_unsafe_filenames,
        summary.revocations,
        summary.ledger_checks,
    ))
}
