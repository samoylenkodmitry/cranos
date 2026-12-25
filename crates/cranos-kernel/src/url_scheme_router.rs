//! Kernel status and selftest endpoints for the cross-container URL & deep-link scheme router
//! (`GET /apps/url-router/policy` and `POST /apps/url-router/selftest`).

use alloc::{format, string::String};

use cranos_runtime::url_scheme_router::{
    MAX_GROUP_NAME_BYTES, MAX_HOST_SUFFIX_BYTES, MAX_LAUNCHES_PER_WINDOW_LIMIT, MAX_ROUTE_RULES,
    MAX_SCHEME_BYTES, MAX_URL_BYTES, RATE_WINDOW_MS, UrlRouterPolicy, UrlSelftestSummary,
    run_selftest,
};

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
    let selftest_json = match report.last_summary {
        Some(s) => format!(
            "{{\"runs\":{},\"routed_count\":{},\"blocked_dangerous_and_spoofs\":{},\"blocked_gates_and_rate\":{},\"ledger_checks\":{}}}",
            report.selftest_runs,
            s.routed_count,
            s.blocked_dangerous_and_spoofs,
            s.blocked_gates_and_rate,
            s.ledger_checks,
        ),
        None => format!("{{\"runs\":{},\"last\":null}}", report.selftest_runs),
    };

    format!(
        "{{\"ok\":true,\"ledger_format\":\"CRNURL01\",\"blocked_schemes\":[\"javascript\",\"vbscript\",\"data\",\"blob\",\"about\",\"shell\"],\"container_file_scheme_blocked\":true,\"zero_alloc_hot_path\":true,\"defaults\":{{\"confirm_custom_schemes\":{},\"block_http_on_airgap\":{},\"block_all_while_locked\":{},\"max_launches_per_10s\":{}}},\"limits\":{{\"max_url_bytes\":{},\"max_scheme_bytes\":{},\"max_host_suffix_bytes\":{},\"max_group_name_bytes\":{},\"max_route_rules\":{},\"rate_window_ms\":{},\"max_launches_per_window\":{}}},\"selftest\":{}}}\n",
        defaults.confirm_custom_schemes,
        defaults.block_http_on_airgap,
        defaults.block_all_while_locked,
        defaults.max_launches_per_10s,
        MAX_URL_BYTES,
        MAX_SCHEME_BYTES,
        MAX_HOST_SUFFIX_BYTES,
        MAX_GROUP_NAME_BYTES,
        MAX_ROUTE_RULES,
        RATE_WINDOW_MS,
        MAX_LAUNCHES_PER_WINDOW_LIMIT,
        selftest_json,
    )
}

// Executes [`cranos_runtime::url_scheme_router::run_selftest`] inside kernel space and returns
// verified summary JSON for `POST /apps/url-router/selftest`.
pub(crate) fn selftest_json() -> Result<String, String> {
    let summary = run_selftest().map_err(|e| format!("{e}"))?;
    let runs = {
        let mut guard = URL_ROUTER_REPORT.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_summary = Some(summary);
        guard.selftest_runs
    };
    Ok(format!(
        "{{\"ok\":true,\"selftest_runs\":{},\"routed_count\":{},\"blocked_dangerous_and_spoofs\":{},\"blocked_gates_and_rate\":{},\"ledger_checks\":{}}}\n",
        runs,
        summary.routed_count,
        summary.blocked_dangerous_and_spoofs,
        summary.blocked_gates_and_rate,
        summary.ledger_checks,
    ))
}
