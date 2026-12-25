#![forbid(unsafe_code)]

use alloc::{format, string::String};

use cranos_runtime::session_idle_policy::{
    IDLE_POLICY_WIRE_BYTES, MAX_INHIBITOR_LEASES, SessionIdleEngine, SessionIdleSelftestReport,
    run_selftest,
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

fn selftest_json_obj(report: &SessionIdleSelftestReport) -> serde_json::Value {
    serde_json::json!({
        "passed": report.passed,
        "staged_ladder_passed": report.staged_ladder_passed,
        "scoped_inhibitors_passed": report.scoped_inhibitors_passed,
        "anti_leak_security_passed": report.anti_leak_security_passed,
        "safety_overrides_passed": report.safety_overrides_passed,
        "persistence_passed": report.persistence_passed,
    })
}

/// Returns active AC/Battery staged idle ladders, expiring wake-inhibitor registry telemetry,
/// and critical-battery / manual-lock status (`GET /power/idle/policy`).
pub fn policy_json() -> String {
    let mut guard = IDLE_POLICY_STATE.lock();
    let selftest_runs = guard.selftest_runs;
    let last_selftest = guard.last_selftest;
    let eng = guard.engine_mut();
    let cfg = eng.config();
    let reg = eng.inhibitors();

    let out = serde_json::json!({
        "ok": true,
        "policy_wire_bytes": IDLE_POLICY_WIRE_BYTES,
        "max_inhibitor_leases": MAX_INHIBITOR_LEASES,
        "current_stage": eng.current_stage().as_str(),
        "config": {
            "ac_timers": {
                "dim_secs": cfg.ac_timers.dim_secs,
                "blank_secs": cfg.ac_timers.blank_secs,
                "lock_after_blank_secs": cfg.ac_timers.lock_after_blank_secs,
                "suspend_secs": cfg.ac_timers.suspend_secs,
            },
            "battery_timers": {
                "dim_secs": cfg.battery_timers.dim_secs,
                "blank_secs": cfg.battery_timers.blank_secs,
                "lock_after_blank_secs": cfg.battery_timers.lock_after_blank_secs,
                "suspend_secs": cfg.battery_timers.suspend_secs,
            },
            "lock_on_suspend": cfg.lock_on_suspend,
            "allow_container_display_inhibit": cfg.allow_container_display_inhibit,
            "max_inhibitor_ttl_secs": cfg.max_inhibitor_ttl_secs,
            "critical_battery_override_pct": cfg.critical_battery_override_pct,
        },
        "inhibitors": {
            "active_count": reg.active_count(),
            "total_acquired": reg.total_acquired(),
            "total_expired": reg.total_expired(),
            "spoofed_scope_denied": reg.spoofed_scope_denied(),
        },
        "telemetry": {
            "ticks_evaluated": eng.ticks_evaluated(),
            "critical_battery_overrides": eng.critical_battery_overrides(),
        },
        "selftest_runs": selftest_runs,
        "last_selftest": last_selftest.as_ref().map(selftest_json_obj),
    });
    format!("{out}\n")
}

/// Runs deterministic staged idle ladder, scoped inhibitor, anti-leak, manual-lock/critical-battery
/// override, and `CRNIDL01` verification (`POST /power/idle/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    let report_obj = selftest_json_obj(&report);
    let passed = report.passed;
    let mut guard = IDLE_POLICY_STATE.lock();
    guard.selftest_runs = guard.selftest_runs.saturating_add(1);
    guard.last_selftest = Some(report);
    format!(
        "{}\n",
        serde_json::json!({
            "ok": passed,
            "report": report_obj,
        })
    )
}
