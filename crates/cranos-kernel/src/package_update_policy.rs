//! Kernel status and self-test endpoints for the transactional package & container image update
//! policy, offline content-addressed cache, and layer ref-guard (`GET /packages/tx/policy`,
//! `POST /packages/tx/selftest`).

use alloc::string::String;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    write_package_update_selftest_json_into, write_package_update_status_json_into,
};
use cranos_runtime::package_update_policy::{PackageUpdateSelftestReport, run_selftest};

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

/// JSON policy status payload for `GET /packages/tx/policy`.
pub fn status_json() -> String {
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let mut out = String::with_capacity(896);
    write_package_update_status_json_into(
        &mut out,
        crate::net::is_airgap(),
        selftest_runs,
        last_selftest.as_ref(),
    );
    out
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
    let mut out = String::with_capacity(512);
    write_package_update_selftest_json_into(
        &mut out,
        selftest_runs,
        crate::net::is_airgap(),
        &report,
    );
    out
}
