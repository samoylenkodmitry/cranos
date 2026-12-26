// Kernel status and selftest endpoints for per-volume safe-trash retention, collision-safe
// undelete restore, protected system-path shield, and cross-container isolation
// (`GET /storage/trash/policy` and `POST /storage/trash/selftest`, #7 / #274 / #1).

use alloc::{format, string::String};

use cranos_runtime::trash_retention_policy::{
    MAX_RETENTION_DAYS, MAX_TRASH_MIB_PER_VOLUME, TrashEngine, TrashSelftestReport, run_selftest,
};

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

    let guard = TRASH_POLICY_STATE.lock();
    let last_selftest = match &guard.last_report {
        Some(rep) => {
            let trimmed = rep.to_json();
            String::from(trimmed.trim_end())
        }
        None => String::from("null"),
    };

    format!(
        "{{\"ok\":true,\"codec_magic\":\"CRNTRH01\",\"trash_enabled\":{},\"retention_days\":{},\"max_retention_days\":{},\"max_trash_mib_per_volume\":{},\"max_allowed_trash_mib\":{},\"auto_prune_on_quota\":{},\"require_confirm_empty\":{},\"block_empty_while_locked\":{},\"lock_screen_active\":{},\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        snap.policy.trash_enabled,
        snap.policy.retention_days,
        MAX_RETENTION_DAYS,
        snap.policy.max_trash_mib_per_volume,
        MAX_TRASH_MIB_PER_VOLUME,
        snap.policy.auto_prune_on_quota,
        snap.policy.require_confirm_empty,
        snap.policy.block_empty_while_locked,
        snap.lock_screen_active,
        guard.runs,
        last_selftest,
    )
}

// Runs `cranos_runtime::trash_retention_policy::run_selftest` in kernel space and returns JSON.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let json = report.to_json();
    let runs = {
        let mut guard = TRASH_POLICY_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.runs
    };
    let with_runs = match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    };
    if ok { Ok(with_runs) } else { Err(with_runs) }
}
