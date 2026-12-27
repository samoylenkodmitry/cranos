#![forbid(unsafe_code)]

use alloc::string::String;

use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::{
    SessionIdleStatusView, append_session_idle_policy_json_into,
    append_session_idle_selftest_json_into,
};
use cranos_runtime::session_idle_policy::{
    SessionIdleEngine, SessionIdleSelftestReport, run_selftest,
};

use crate::sync::SpinMutex;

struct IdleKernelState {
    engine: Option<SessionIdleEngine>,
    last_selftest: Option<SessionIdleSelftestReport>,
    selftest_runs: u64,
}

impl IdleKernelState {
    const fn new() -> Self {
        Self {
            engine: None,
            last_selftest: None,
            selftest_runs: 0,
        }
    }

    fn engine_mut(&mut self) -> &mut SessionIdleEngine {
        self.engine.get_or_insert_with(SessionIdleEngine::default)
    }
}

static IDLE_POLICY_STATE: SpinMutex<IdleKernelState> = SpinMutex::new(IdleKernelState::new());

/// Returns active AC/Battery staged idle ladders, expiring wake-inhibitor registry telemetry,
/// and critical-battery / manual-lock status (`GET /power/idle/policy`).
pub fn policy_json() -> String {
    let mut out = String::with_capacity(896);
    let mut guard = IDLE_POLICY_STATE.lock();
    let selftest_runs = guard.selftest_runs;
    let last_selftest = guard.last_selftest;
    let eng = guard.engine_mut();
    let cfg = eng.config();
    let reg = eng.inhibitors();
    append_session_idle_policy_json_into(
        &mut out,
        &SessionIdleStatusView {
            current_stage: eng.current_stage(),
            config: &cfg,
            active_inhibitors: reg.active_count(),
            total_acquired: reg.total_acquired(),
            total_expired: reg.total_expired(),
            spoofed_scope_denied: reg.spoofed_scope_denied(),
            ticks_evaluated: eng.ticks_evaluated(),
            critical_battery_overrides: eng.critical_battery_overrides(),
            selftest_runs,
            last_selftest: last_selftest.as_ref(),
        },
    );
    out
}

/// Runs deterministic staged idle ladder, scoped inhibitor, anti-leak, manual-lock/critical-battery
/// override, and `CRNIDL01` verification (`POST /power/idle/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    {
        let mut guard = IDLE_POLICY_STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_selftest = Some(report);
    }
    let mut out = String::with_capacity(200);
    append_session_idle_selftest_json_into(&mut out, &report, true);
    out
}
