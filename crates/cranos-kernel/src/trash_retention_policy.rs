// Kernel status and selftest endpoints for per-volume safe-trash retention, collision-safe
// undelete restore, protected system-path shield, and cross-container isolation
// (`GET /storage/trash/policy` and `POST /storage/trash/selftest`, #7 / #274 / #1).

use alloc::string::String;

use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::{
    append_trash_selftest_json_into, append_trash_status_json_into,
};
use cranos_runtime::trash_retention_policy::{TrashEngine, TrashSelftestReport, run_selftest};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct TrashKernelState {
    runs: u64,
    last_report: Option<TrashSelftestReport>,
}

static TRASH_POLICY_STATE: SpinMutex<TrashKernelState> = SpinMutex::new(TrashKernelState {
    runs: 0,
    last_report: None,
});

// Returns live lock-screen state and safe-trash policy limits for `GET /storage/trash/policy`.
pub(crate) fn status_json() -> String {
    let mut engine = TrashEngine::new();
    engine.set_lock_screen_active(crate::lock_screen::is_locked());
    let snap = engine.snapshot();

    let (runs, last_report) = {
        let guard = TRASH_POLICY_STATE.lock();
        (guard.runs, guard.last_report)
    };

    let mut out = String::with_capacity(512);
    append_trash_status_json_into(
        &mut out,
        &snap.policy,
        snap.lock_screen_active,
        runs,
        last_report.as_ref(),
    );
    out
}

// Runs `cranos_runtime::trash_retention_policy::run_selftest` in kernel space and returns JSON.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let runs = {
        let mut guard = TRASH_POLICY_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.runs
    };
    let mut out = String::with_capacity(160);
    append_trash_selftest_json_into(&mut out, &report, Some(runs), true);
    if ok { Ok(out) } else { Err(out) }
}
