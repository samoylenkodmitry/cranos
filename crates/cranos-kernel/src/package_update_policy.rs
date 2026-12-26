//! Kernel status and self-test endpoints for the transactional package & container image update
//! policy, offline content-addressed cache, and layer ref-guard (`GET /packages/tx/policy`,
//! `POST /packages/tx/selftest`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::package_update_policy::{
    DEFAULT_CACHE_QUOTA_BYTES, MAX_CONCURRENT_TXS, MAX_INSTALLED_PACKAGES, MAX_LAYERS,
    MAX_OFFLINE_CACHE_ENTRIES, PACKAGE_UPDATE_POLICY_ABI_VERSION, PackageUpdateSelftestReport,
    run_selftest,
};

use crate::sync::SpinMutex;

struct PackageUpdateKernelState {
    selftest_runs: u64,
    last_selftest: Option<PackageUpdateSelftestReport>,
}

impl PackageUpdateKernelState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_selftest: None,
        }
    }
}

static STATE: SpinMutex<PackageUpdateKernelState> = SpinMutex::new(PackageUpdateKernelState::new());

fn format_selftest(report: &PackageUpdateSelftestReport) -> String {
    format!(
        "{{\"passed\":{},\"atomic_tx_verified\":{},\"offline_cache_verified\":{},\"layer_ref_guard_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_mutations\":{},\"churn_cycles_completed\":{},\"leaked_staging_slots\":{},\"ledger_roundtrip_verified\":{}}}",
        report.passed,
        report.atomic_tx_verified,
        report.offline_cache_verified,
        report.layer_ref_guard_verified,
        report.adversarial_probes_tested,
        report.adversarial_probes_denied,
        report.unauthorized_mutations,
        report.churn_cycles_completed,
        report.leaked_staging_slots,
        report.ledger_roundtrip_verified,
    )
}

/// JSON policy status payload for `GET /packages/tx/policy`.
pub fn status_json() -> String {
    let airgap_mode = crate::net::is_airgap();
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let last_json = match last_selftest {
        Some(ref report) => format_selftest(report),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"abi_version\":\"{PACKAGE_UPDATE_POLICY_ABI_VERSION:#018x}\",\"ledger_magic\":\"CRNPKG01\",\"atomic_staging\":true,\"anti_downgrade_default\":true,\"layer_ref_guard\":true,\"airgap_mode\":{airgap_mode},\"limits\":{{\"max_installed_packages\":{MAX_INSTALLED_PACKAGES},\"max_concurrent_txs\":{MAX_CONCURRENT_TXS},\"max_offline_cache_entries\":{MAX_OFFLINE_CACHE_ENTRIES},\"default_cache_quota_bytes\":{DEFAULT_CACHE_QUOTA_BYTES},\"max_layers\":{MAX_LAYERS}}},\"selftest_runs\":{selftest_runs},\"last_selftest\":{last_json}}}\n"
    )
}

/// Run the deterministic transactional package update policy self-test for
/// `POST /packages/tx/selftest`.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let selftest_runs = {
        let mut guard = STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_selftest = Some(report);
        guard.selftest_runs
    };
    let airgap_mode = crate::net::is_airgap();
    let report_json = format_selftest(&report);
    format!(
        "{{\"ok\":{},\"selftest_runs\":{selftest_runs},\"airgap_mode\":{airgap_mode},\"report\":{report_json}}}\n",
        report.passed
    )
}
