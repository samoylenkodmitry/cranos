//! Kernel status and selftest endpoints for the zero-hardcode cross-source app catalog and
//! container group placement policy (`GET /apps/catalog/policy` and `POST /apps/catalog/selftest`).

use alloc::string::{String, ToString};

use cranos_runtime::app_catalog_policy::{AppCatalogSelftestSummary, run_selftest};
use cranos_runtime::compose_shell_files_hotpath::{
    write_app_catalog_selftest_json_into, write_app_catalog_status_json_into,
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
    let report = *APP_CATALOG_REPORT.lock();
    let mut out = String::with_capacity(512);
    write_app_catalog_status_json_into(
        report.selftest_runs,
        report.last_summary.as_ref(),
        &mut out,
    );
    out
}

// Executes [`cranos_runtime::app_catalog_policy::run_selftest`] inside kernel space and returns
// verified summary JSON for `POST /apps/catalog/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_selftest().map_err(|e| e.to_string())?;
    let runs = {
        let mut guard = APP_CATALOG_REPORT.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(288);
    write_app_catalog_selftest_json_into(runs, &summary, &mut out);
    Ok(out)
}
