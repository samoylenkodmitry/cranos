//! Kernel status and self-test endpoints for per-app/container Energy Impact monitoring,
//! runaway-background App-Nap throttling, 8-sample monotonic leak-slope detection, and
//! non-destructive hang containment (`GET /system/app-watchdog/policy`,
//! `POST /system/app-watchdog/selftest`).

use alloc::string::String;

use cranos_runtime::app_watchdog_policy::{
    AppWatchdogSelftestReport, WatchdogPolicyConfig, run_selftest,
};
use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    write_app_watchdog_selftest_json_into, write_app_watchdog_status_json_into,
};

use crate::sync::SpinMutex;

struct AppWatchdogKernelState {
    selftest_runs: u64,
    last_selftest: Option<AppWatchdogSelftestReport>,
}

impl AppWatchdogKernelState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_selftest: None,
        }
    }
}

static STATE: SpinMutex<AppWatchdogKernelState> = SpinMutex::new(AppWatchdogKernelState::new());

/// JSON policy status payload for `GET /system/app-watchdog/policy`.
pub fn status_json() -> String {
    let default_crc32 = WatchdogPolicyConfig::default().crc32().unwrap_or(0);
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let mut out = String::with_capacity(896);
    write_app_watchdog_status_json_into(
        &mut out,
        default_crc32,
        selftest_runs,
        last_selftest.as_ref(),
    );
    out
}

/// Run the deterministic app watchdog policy self-test for `POST /system/app-watchdog/selftest`.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let selftest_runs = {
        let mut guard = STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_selftest = Some(report);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(512);
    write_app_watchdog_selftest_json_into(&mut out, selftest_runs, &report);
    out
}
