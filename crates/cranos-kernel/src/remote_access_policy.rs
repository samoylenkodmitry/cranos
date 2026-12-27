//! Kernel status and self-test endpoints for owner-controlled remote access (HTTP API / VNC /
//! KVM) scoped token rotation, subnet policy, brute-force backoff, and lock-screen privacy
//! curtain (`GET /security/remote/policy`, `POST /security/remote/selftest`).

use alloc::string::String;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    RemoteAccessStatusView, write_remote_access_selftest_json_into,
    write_remote_access_status_json_into,
};
use cranos_runtime::remote_access_policy::{
    PolicySnapshot, RemoteAccessSelftestReport, run_selftest,
};

use crate::sync::SpinMutex;

struct RemoteAccessKernelState {
    selftest_runs: u64,
    last_selftest: Option<RemoteAccessSelftestReport>,
}

impl RemoteAccessKernelState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_selftest: None,
        }
    }
}

static STATE: SpinMutex<RemoteAccessKernelState> = SpinMutex::new(RemoteAccessKernelState::new());

/// JSON status payload for `GET /security/remote/policy` (tokens strictly redacted).
pub fn status_json() -> String {
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let mut out = String::with_capacity(896);
    write_remote_access_status_json_into(
        &mut out,
        &RemoteAccessStatusView {
            screen_locked: crate::lock_screen::is_locked(),
            airgap_mode: crate::net::is_airgap(),
            default_crc32: PolicySnapshot::default().crc32().unwrap_or(0),
            selftest_runs,
            last_selftest,
        },
    );
    out
}

/// Run the deterministic remote-access policy self-test for `POST /security/remote/selftest`.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let selftest_runs = {
        let mut guard = STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_selftest = Some(report);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(512);
    write_remote_access_selftest_json_into(
        &mut out,
        selftest_runs,
        crate::lock_screen::is_locked(),
        &report,
    );
    out
}
