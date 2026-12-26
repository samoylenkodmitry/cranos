//! Kernel status and selftest endpoints for the zero-hardcode cross-source app catalog and
//! container group placement policy (`GET /apps/catalog/policy` and `POST /apps/catalog/selftest`).

use alloc::{format, string::String};

use cranos_runtime::app_catalog_policy::{
    AppCatalogSelftestSummary, DEFAULT_GROUP_MAX_WINDOWS, MAX_BOOT_AUTOSTART_APPS,
    MAX_CATALOG_APPS, MAX_CONTAINER_GROUPS, RuntimeKind, run_selftest,
};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct AppCatalogKernelReport {
    selftest_runs: u64,
    last_summary: Option<AppCatalogSelftestSummary>,
}

static APP_CATALOG_REPORT: SpinMutex<AppCatalogKernelReport> =
    SpinMutex::new(AppCatalogKernelReport {
        selftest_runs: 0,
        last_summary: None,
    });

// Returns read-only policy capabilities, supported backends, bounds, and latest selftest telemetry.
pub(crate) fn status_json() -> String {
    let runtimes: alloc::vec::Vec<String> = RuntimeKind::ALL
        .iter()
        .map(|rt| format!("\"{}\"", rt.as_str()))
        .collect();
    let report = *APP_CATALOG_REPORT.lock();
    let selftest_json = match report.last_summary {
        Some(s) => format!(
            "{{\"runs\":{},\"ingested_apps\":{},\"rejected_unsafe_entries\":{},\"multi_window_attachments\":{},\"preserved_overrides_on_rediscovery\":{},\"ledger_roundtrips\":{},\"zero_hardcoded_app_names\":{}}}",
            report.selftest_runs,
            s.ingested_apps,
            s.rejected_unsafe_entries,
            s.multi_window_attachments,
            s.preserved_overrides_on_rediscovery,
            s.ledger_roundtrips,
            s.zero_hardcoded_app_names,
        ),
        None => format!("{{\"runs\":{},\"last\":null}}", report.selftest_runs),
    };

    format!(
        "{{\"ok\":true,\"zero_hardcoded_app_names\":true,\"ledger_format\":\"CRNCAT01\",\"supported_runtimes\":[{}],\"bounds\":{{\"max_catalog_apps\":{},\"max_container_groups\":{},\"max_boot_autostart_apps\":{},\"default_group_max_windows\":{}}},\"selftest\":{}}}\n",
        runtimes.join(","),
        MAX_CATALOG_APPS,
        MAX_CONTAINER_GROUPS,
        MAX_BOOT_AUTOSTART_APPS,
        DEFAULT_GROUP_MAX_WINDOWS,
        selftest_json,
    )
}

// Executes [`cranos_runtime::app_catalog_policy::run_selftest`] inside kernel space and returns
// verified summary JSON for `POST /apps/catalog/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_selftest().map_err(|e| format!("{e}"))?;
    let runs = {
        let mut guard = APP_CATALOG_REPORT.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    Ok(format!(
        "{{\"ok\":true,\"selftest_runs\":{},\"ingested_apps\":{},\"rejected_unsafe_entries\":{},\"multi_window_attachments\":{},\"preserved_overrides_on_rediscovery\":{},\"ledger_roundtrips\":{},\"zero_hardcoded_app_names\":{}}}\n",
        runs,
        summary.ingested_apps,
        summary.rejected_unsafe_entries,
        summary.multi_window_attachments,
        summary.preserved_overrides_on_rediscovery,
        summary.ledger_roundtrips,
        summary.zero_hardcoded_app_names,
    ))
}
