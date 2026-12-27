//! Kernel status and selftest endpoints for the cross-container URL & deep-link scheme router
//! (`GET /apps/url-router/policy` and `POST /apps/url-router/selftest`).

use alloc::string::String;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    write_url_router_selftest_json_into, write_url_router_status_json_into,
};
use cranos_runtime::kernel_tail_13mod_hotpath::url_deny_reason_str;
use cranos_runtime::url_scheme_router::{UrlRouterPolicy, UrlSelftestSummary, run_selftest};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct UrlRouterKernelReport {
    selftest_runs: u64,
    last_summary: Option<UrlSelftestSummary>,
}

static URL_ROUTER_REPORT: SpinMutex<UrlRouterKernelReport> =
    SpinMutex::new(UrlRouterKernelReport {
        selftest_runs: 0,
        last_summary: None,
    });

// Returns read-only default policy, dangerous-scheme shield settings, limits, and selftest telemetry.
pub(crate) fn status_json() -> String {
    let defaults = UrlRouterPolicy::default();
    let report = *URL_ROUTER_REPORT.lock();
    let mut out = String::with_capacity(768);
    write_url_router_status_json_into(
        &mut out,
        &defaults,
        report.selftest_runs,
        report.last_summary,
    );
    out
}

// Executes [`cranos_runtime::url_scheme_router::run_selftest`] inside kernel space and returns
// verified summary JSON for `POST /apps/url-router/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_selftest().map_err(|e| String::from(url_deny_reason_str(e)))?;
    let runs = {
        let mut guard = URL_ROUTER_REPORT.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(256);
    write_url_router_selftest_json_into(&mut out, runs, summary);
    Ok(out)
}
