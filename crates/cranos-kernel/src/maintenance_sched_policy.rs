// Kernel status and selftest endpoints for the idle/AC/thermal/VR-aware background
// maintenance scheduler (`GET /system/maintenance/policy` and
// `POST /system/maintenance/selftest`, #7 / #274 / #1).

use alloc::string::String;

use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::{
    MaintStatusView, append_maint_selftest_json_into, append_maint_status_json_into,
};
use cranos_runtime::maintenance_sched_policy::{MaintScheduler, MaintSelftestReport, run_selftest};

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

    let (runs, last_report) = {
        let guard = MAINT_SCHED_STATE.lock();
        (guard.runs, guard.last_report)
    };

    let mut out = String::with_capacity(480);
    append_maint_status_json_into(
        &mut out,
        &MaintStatusView {
            policy: &snap.policy,
            on_ac_power: on_ac,
            battery_pct,
            cpu_c,
            gpu_c,
            vr_active,
            selftest_runs: runs,
            last_report: last_report.as_ref(),
        },
    );
    out
}

// Runs `cranos_runtime::maintenance_sched_policy::run_selftest` in kernel space and returns JSON.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let runs = {
        let mut guard = MAINT_SCHED_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.runs
    };
    let mut out = String::with_capacity(176);
    append_maint_selftest_json_into(&mut out, &report, Some(runs), true);
    if ok { Ok(out) } else { Err(out) }
}
