//! Kernel status and self-test endpoints for the Track F Section 9 differential compiler parity,
//! 3x clean-build determinism, 100-cancel zero-leak, and `<50 ms` desktop responsiveness harness
//! (`GET /toolchain/differential/status`, `POST /toolchain/differential/selftest`).

use alloc::string::String;

use cranos_runtime::compiler_differential::{DifferentialAcceptanceReport, run_selftest};
use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    write_compiler_differential_selftest_json_into, write_compiler_differential_status_json_into,
};

use crate::sync::SpinMutex;

struct CompilerDifferentialState {
    selftest_runs: u64,
    last_report: Option<DifferentialAcceptanceReport>,
}

impl CompilerDifferentialState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static STATE: SpinMutex<CompilerDifferentialState> =
    SpinMutex::new(CompilerDifferentialState::new());

/// JSON status payload for `GET /toolchain/differential/status`.
pub fn status_json() -> String {
    let (selftest_runs, last_report) = {
        let guard = STATE.lock();
        (guard.selftest_runs, guard.last_report)
    };
    let mut out = String::with_capacity(1280);
    write_compiler_differential_status_json_into(&mut out, selftest_runs, last_report.as_ref());
    out
}

/// Run the deterministic Section 9 compiler differential acceptance self-test for
/// `POST /toolchain/differential/selftest`.
pub fn selftest_json() -> String {
    let report = run_selftest();
    let selftest_runs = {
        let mut guard = STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(768);
    write_compiler_differential_selftest_json_into(&mut out, selftest_runs, &report);
    out
}
