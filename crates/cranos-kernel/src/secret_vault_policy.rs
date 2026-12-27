//! Kernel status and self-test endpoints for the bare-metal secret vault, scoped container
//! credential broker, clipboard TTL guard, and lock/sleep auto-seal policy
//! (`GET /security/vault/policy`, `POST /security/vault/selftest`).

use alloc::string::String;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    write_secret_vault_selftest_json_into, write_secret_vault_status_json_into,
};
use cranos_runtime::secret_vault_policy::{VaultPolicyConfig, VaultSelftestReport, run_selftest};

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

/// JSON policy status payload for `GET /security/vault/policy` (zero secret bytes emitted).
pub fn status_json() -> String {
    let screen_locked = crate::lock_screen::is_locked();
    let default_crc32 = VaultPolicyConfig::default().crc32().unwrap_or(0);
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let mut out = String::with_capacity(896);
    write_secret_vault_status_json_into(
        &mut out,
        screen_locked,
        default_crc32,
        selftest_runs,
        last_selftest.as_ref(),
    );
    out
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
    let mut out = String::with_capacity(512);
    write_secret_vault_selftest_json_into(
        &mut out,
        selftest_runs,
        crate::lock_screen::is_locked(),
        &report,
    );
    out
}
