#![forbid(unsafe_code)]

use alloc::string::String;

use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    write_dnd_policy_json, write_dnd_selftest_json,
};
use cranos_runtime::notification_dnd_policy::{
    NotificationDndEngine, NotificationDndSelftestReport, run_selftest,
};

use crate::sync::SpinMutex;

struct NotificationDndKernelState {
    engine: Option<NotificationDndEngine>,
    last_selftest: Option<NotificationDndSelftestReport>,
    selftest_runs: u64,
}

impl NotificationDndKernelState {
    const fn new() -> Self {
        Self {
            engine: None,
            last_selftest: None,
            selftest_runs: 0,
        }
    }

    fn engine_mut(&mut self) -> &mut NotificationDndEngine {
        self.engine
            .get_or_insert_with(NotificationDndEngine::default)
    }
}

static DND_POLICY_STATE: SpinMutex<NotificationDndKernelState> =
    SpinMutex::new(NotificationDndKernelState::new());

/// Returns active Focus / Do-Not-Disturb policy, anti-spam/inbox telemetry, and unforgeable
/// system-bar privacy indicator snapshot (`GET /desktop/dnd/policy`).
pub fn policy_json() -> String {
    let mut guard = DND_POLICY_STATE.lock();
    let selftest_runs = guard.selftest_runs;
    let last_selftest = guard.last_selftest;
    let eng = guard.engine_mut();
    let mut out = String::new();
    write_dnd_policy_json(&mut out, eng, selftest_runs, last_selftest.as_ref());
    out
}

/// Runs deterministic Focus/DND, spoofing guard, anti-spam, privacy indicator, and `CRNDND01`
/// verification (`POST /desktop/dnd/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    let mut out = String::new();
    write_dnd_selftest_json(&mut out, &report);
    let mut guard = DND_POLICY_STATE.lock();
    guard.selftest_runs = guard.selftest_runs.saturating_add(1);
    guard.last_selftest = Some(report);
    out
}
