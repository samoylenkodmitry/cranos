//! Kernel status and self-test endpoints for the multi-interface MAC-bound network routing policy
//! (`GET /net/routes/policy`, `POST /net/routes/policy/selftest`).

use alloc::string::String;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    write_net_route_policy_selftest_json_into, write_net_route_policy_status_json_into,
};
use cranos_runtime::net_route_policy::{NetRouteSelftestReport, run_selftest};

use crate::sync::SpinMutex;

struct NetRoutePolicyState {
    selftest_runs: u64,
    last_selftest: Option<NetRouteSelftestReport>,
}

impl NetRoutePolicyState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_selftest: None,
        }
    }
}

static STATE: SpinMutex<NetRoutePolicyState> = SpinMutex::new(NetRoutePolicyState::new());

/// JSON policy status payload for `GET /net/routes/policy`.
pub fn status_json() -> String {
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let mut out = String::with_capacity(896);
    write_net_route_policy_status_json_into(
        &mut out,
        crate::net::is_ready(),
        crate::net::is_airgap(),
        selftest_runs,
        last_selftest.as_ref(),
    );
    out
}

/// Run the deterministic multi-interface routing policy self-test for
/// `POST /net/routes/policy/selftest`.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let selftest_runs = {
        let mut guard = STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_selftest = Some(report);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(512);
    write_net_route_policy_selftest_json_into(
        &mut out,
        selftest_runs,
        crate::net::is_ready(),
        crate::net::is_airgap(),
        &report,
    );
    out
}
