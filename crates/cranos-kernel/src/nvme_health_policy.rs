// Kernel status and selftest endpoints for bare-metal NVMe SMART health monitoring,
// thermal hysteresis, media-error degradation escalation, and SSD endurance guard
// (`GET /storage/nvme-health/policy` and `POST /storage/nvme-health/selftest`, #7 / #274 / #1).

use alloc::string::String;

use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::{
    append_nvme_health_selftest_json_into, append_nvme_health_status_json_into,
};
use cranos_runtime::nvme_health_policy::{
    NvmeHealthMonitor, NvmeHealthSelftestReport, run_selftest,
};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Default)]
struct NvmeHealthKernelState {
    runs: u64,
    last_report: Option<NvmeHealthSelftestReport>,
}

static NVME_HEALTH_STATE: SpinMutex<NvmeHealthKernelState> =
    SpinMutex::new(NvmeHealthKernelState {
        runs: 0,
        last_report: None,
    });

// Returns active NVMe SMART health policy thresholds and selftest state for `GET /storage/nvme-health/policy`.
pub(crate) fn status_json() -> String {
    let monitor = NvmeHealthMonitor::new();
    let snap = monitor.snapshot();

    let (runs, last_report) = {
        let guard = NVME_HEALTH_STATE.lock();
        (guard.runs, guard.last_report)
    };

    let mut out = String::with_capacity(640);
    append_nvme_health_status_json_into(&mut out, &snap, runs, last_report.as_ref());
    out
}

// Runs `cranos_runtime::nvme_health_policy::run_selftest` in kernel space and returns JSON.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let runs = {
        let mut guard = NVME_HEALTH_STATE.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.runs
    };
    let mut out = String::with_capacity(208);
    append_nvme_health_selftest_json_into(&mut out, &report, Some(runs), true);
    if ok { Ok(out) } else { Err(out) }
}
