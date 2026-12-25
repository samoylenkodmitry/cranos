//! Kernel status and self-test endpoints for the bare-metal secret vault, scoped container
//! credential broker, clipboard TTL guard, and lock/sleep auto-seal policy
//! (`GET /security/vault/policy`, `POST /security/vault/selftest`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::secret_vault_policy::{
    DEFAULT_CLIPBOARD_TTL_MS, DEFAULT_IDLE_SEAL_TIMEOUT_MS, DEFAULT_LEASE_TTL_MS,
    DEFAULT_MAX_CONSECUTIVE_FAILURES, SECRET_VAULT_POLICY_ABI_VERSION, VaultPolicyConfig,
    VaultSelftestReport, run_selftest,
};

use crate::sync::SpinMutex;

struct SecretVaultKernelState {
    selftest_runs: u64,
    last_selftest: Option<VaultSelftestReport>,
}

impl SecretVaultKernelState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_selftest: None,
        }
    }
}

static STATE: SpinMutex<SecretVaultKernelState> = SpinMutex::new(SecretVaultKernelState::new());

fn format_selftest(report: &VaultSelftestReport) -> String {
    format!(
        "{{\"passed\":{},\"auto_seal_verified\":{},\"lockout_backoff_verified\":{},\"sign_only_enforced\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_disclosures\":{},\"redaction_verified\":{},\"codec_roundtrip_verified\":{},\"audit_chain_verified\":{}}}",
        report.passed,
        report.auto_seal_verified,
        report.lockout_backoff_verified,
        report.sign_only_enforced,
        report.adversarial_probes_tested,
        report.adversarial_probes_denied,
        report.unauthorized_disclosures,
        report.redaction_verified,
        report.codec_roundtrip_verified,
        report.audit_chain_verified,
    )
}

/// JSON policy status payload for `GET /security/vault/policy` (zero secret bytes emitted).
pub fn status_json() -> String {
    let screen_locked = crate::lock_screen::is_locked();
    let default_crc32 = VaultPolicyConfig::default().crc32().unwrap_or(0);
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let last_json = match last_selftest {
        Some(ref report) => format_selftest(report),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"abi_version\":\"{SECRET_VAULT_POLICY_ABI_VERSION:#018x}\",\"policy_magic\":\"CRNVLT01\",\"default_policy_crc32\":\"{default_crc32:#010x}\",\"secrets_redacted\":true,\"auto_seal_on_lock_screen\":true,\"auto_seal_on_suspend\":true,\"screen_locked\":{screen_locked},\"defaults\":{{\"idle_seal_timeout_ms\":{DEFAULT_IDLE_SEAL_TIMEOUT_MS},\"clipboard_ttl_ms\":{DEFAULT_CLIPBOARD_TTL_MS},\"lease_ttl_ms\":{DEFAULT_LEASE_TTL_MS},\"max_consecutive_failures\":{DEFAULT_MAX_CONSECUTIVE_FAILURES}}},\"selftest_runs\":{selftest_runs},\"last_selftest\":{last_json}}}\n"
    )
}

/// Run the deterministic secret vault policy self-test for `POST /security/vault/selftest`.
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
        "{{\"ok\":{},\"selftest_runs\":{selftest_runs},\"screen_locked\":{screen_locked},\"secrets_redacted\":true,\"report\":{report_json}}}\n",
        report.passed
    )
}
