// Kernel status and selftest endpoints for the idle/AC/thermal/VR-aware background
// maintenance scheduler (`GET /system/maintenance/policy` and
// `POST /system/maintenance/selftest`, #7 / #274 / #1).

use alloc::{format, string::String};

use cranos_runtime::maintenance_sched_policy::{
    DEFAULT_THERMAL_PAUSE_C, MaintScheduler, MaintSelftestReport, THERMAL_HYSTERESIS_C,
    run_selftest,
};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct MaintKernelState {
    runs: u64,
    last_report: Option<MaintSelftestReport>,
}

static MAINT_SCHED_STATE: SpinMutex<MaintKernelState> = SpinMutex::new(MaintKernelState {
    runs: 0,
    last_report: None,
});

// Returns live hardware environmental telemetry and maintenance scheduler policy for
// `GET /system/maintenance/policy`.
pub(crate) fn status_json() -> String {
    let pwr = crate::power::snapshot();
    let supply = crate::battery::supply();
    let (on_ac, battery_pct) = match supply {
        Some(s) => (s.plugged, s.battery.map_or(100, |b| b.percent)),
        None => (true, 100),
    };
    let cpu_c = pwr.temp_c.unwrap_or(0);
    let gpu_c = pwr.gpu_temp_c.unwrap_or(0);
    let vr_active = crate::vr_runtime::is_connected();

    let sched = MaintScheduler::new();
    let snap = sched.snapshot();

    let guard = MAINT_SCHED_STATE.lock();
    let last_selftest = match &guard.last_report {
        Some(rep) => {
            let trimmed = rep.to_json();
            String::from(trimmed.trim_end())
        }
        None => String::from("null"),
    };

    format!(
        "{{\"ok\":true,\"enabled\":{},\"max_concurrent_jobs\":{},\"thermal_pause_c\":{},\"thermal_hysteresis_c\":{},\"default_thermal_ceiling_c\":{},\"env\":{{\"on_ac_power\":{},\"battery_pct\":{},\"cpu_c\":{},\"gpu_c\":{},\"vr_active\":{}}},\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        snap.policy.enabled,
        snap.policy.max_concurrent_jobs,
        snap.policy.global_thermal_pause_c,
        THERMAL_HYSTERESIS_C,
        DEFAULT_THERMAL_PAUSE_C,
        on_ac,
        battery_pct,
        cpu_c,
        gpu_c,
        vr_active,
        guard.runs,
        last_selftest,
    )
}

// Runs `cranos_runtime::maintenance_sched_policy::run_selftest` in kernel space and returns JSON.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let json = report.to_json();
    let runs = {
        let mut guard = MAINT_SCHED_STATE.lock();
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
