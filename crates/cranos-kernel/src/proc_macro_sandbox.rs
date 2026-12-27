//! Kernel status and self-test endpoints for Track F Stage 3 hermetic Ring-3 proc-macro &
//! `build.rs` execution sandboxing, env-scrubbing determinism, and macro-expansion bomb guard
//! (`GET /toolchain/proc-macro/policy`, `POST /toolchain/proc-macro/selftest`).

use alloc::string::String;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    write_proc_macro_selftest_json_into, write_proc_macro_status_json_into,
};
use cranos_runtime::proc_macro_sandbox::{
    ProcMacroSandboxConfig, ProcMacroSandboxSelftestReport, run_selftest,
};

use crate::sync::SpinMutex;

struct ProcMacroSandboxKernelState {
    selftest_runs: u64,
    last_selftest: Option<ProcMacroSandboxSelftestReport>,
}

impl ProcMacroSandboxKernelState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_selftest: None,
        }
    }
}

static STATE: SpinMutex<ProcMacroSandboxKernelState> =
    SpinMutex::new(ProcMacroSandboxKernelState::new());

/// JSON policy status payload for `GET /toolchain/proc-macro/policy`.
pub fn status_json() -> String {
    let default_crc32 = ProcMacroSandboxConfig::default().crc32().unwrap_or(0);
    let (selftest_runs, last_selftest) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_selftest)
    };
    let mut out = String::with_capacity(896);
    write_proc_macro_status_json_into(
        &mut out,
        default_crc32,
        selftest_runs,
        last_selftest.as_ref(),
    );
    out
}

/// Run the deterministic proc-macro sandbox self-test for `POST /toolchain/proc-macro/selftest`.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let selftest_runs = {
        let mut guard = STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_selftest = Some(report);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(512);
    write_proc_macro_selftest_json_into(&mut out, selftest_runs, &report);
    out
}
