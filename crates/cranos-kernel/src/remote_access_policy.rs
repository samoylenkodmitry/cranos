//! Kernel status and self-test endpoints for owner-controlled remote access (HTTP API / VNC /
//! KVM) scoped token rotation, subnet policy, brute-force backoff, and lock-screen privacy
//! curtain (`GET /security/remote/policy`, `POST /security/remote/selftest`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::remote_access_policy::{
    DEFAULT_BASE_BACKOFF_MS, DEFAULT_MAX_BACKOFF_MS, DEFAULT_MAX_FAILED_ATTEMPTS,
    DEFAULT_SESSION_IDLE_TIMEOUT_MS, MAX_ALLOWLIST_CIDRS, PolicySnapshot,
    REMOTE_ACCESS_POLICY_ABI_VERSION, RemoteAccessSelftestReport, run_selftest,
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

fn format_selftest(report: &RemoteAccessSelftestReport) -> String {
    format!(
        "{{\"passed\":{},\"modes_and_subnets_verified\":{},\"token_rotation_verified\":{},\"peer_backoff_verified\":{},\"lock_screen_curtain_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_allows\":{},\"codec_and_audit_verified\":{}}}",
        report.passed,
        report.modes_and_subnets_verified,
        report.token_rotation_verified,
        report.peer_backoff_verified,
        report.lock_screen_curtain_verified,
        report.adversarial_probes_tested,
        report.adversarial_probes_denied,
        report.unauthorized_allows,
        report.codec_and_audit_verified,
    )
}

/// JSON status payload for `GET /security/remote/policy` (tokens strictly redacted).
pub fn status_json() -> String {
    let screen_locked = crate::lock_screen::is_locked();
    let airgap_mode = crate::net::is_airgap();
    let default_crc32 = PolicySnapshot::default().crc32().unwrap_or(0);
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let last_json = match last_selftest {
        Some(ref report) => format_selftest(report),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"abi_version\":\"{REMOTE_ACCESS_POLICY_ABI_VERSION:#018x}\",\"policy_magic\":\"CRNRMT01\",\"default_policy_crc32\":\"{default_crc32:#010x}\",\"tokens_redacted\":true,\"constant_time_sha256\":true,\"lock_screen_curtain\":true,\"screen_locked\":{screen_locked},\"airgap_mode\":{airgap_mode},\"defaults\":{{\"mode\":\"token_required_lan\",\"vnc_enabled\":false,\"session_idle_timeout_ms\":{DEFAULT_SESSION_IDLE_TIMEOUT_MS},\"max_failed_attempts\":{DEFAULT_MAX_FAILED_ATTEMPTS},\"base_backoff_ms\":{DEFAULT_BASE_BACKOFF_MS},\"max_backoff_ms\":{DEFAULT_MAX_BACKOFF_MS},\"max_allowlist_cidrs\":{MAX_ALLOWLIST_CIDRS}}},\"selftest_runs\":{selftest_runs},\"last_selftest\":{last_json}}}\n"
    )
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
    let screen_locked = crate::lock_screen::is_locked();
    let report_json = format_selftest(&report);
    format!(
        "{{\"ok\":{},\"selftest_runs\":{selftest_runs},\"screen_locked\":{screen_locked},\"tokens_redacted\":true,\"report\":{report_json}}}\n",
        report.passed
    )
}
