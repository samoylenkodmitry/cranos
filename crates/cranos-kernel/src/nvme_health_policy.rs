// Kernel status and selftest endpoints for bare-metal NVMe SMART health monitoring,
// thermal hysteresis, media-error degradation escalation, and SSD endurance guard
// (`GET /storage/nvme-health/policy` and `POST /storage/nvme-health/selftest`, #7 / #274 / #1).

use alloc::{format, string::String};

use cranos_runtime::nvme_health_policy::{
    MAX_NVME_DRIVES, NvmeHealthMonitor, NvmeHealthSelftestReport, run_selftest,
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
    let policy = snap.policy;

    let guard = NVME_HEALTH_STATE.lock();
    let last_selftest = match &guard.last_report {
        Some(rep) => {
            let trimmed = rep.to_json();
            String::from(trimmed.trim_end())
        }
        None => String::from("null"),
    };

    format!(
        "{{\"ok\":true,\"codec_magic\":\"CRNNVM01\",\"max_nvme_drives\":{},\"warn_temp_c\":{},\"critical_temp_c\":{},\"thermal_hysteresis_c\":{},\"warn_release_temp_c\":{},\"wear_warn_pct\":{},\"media_error_ro_threshold\":{},\"max_sustained_write_mib_per_min\":{},\"auto_disable_prewarm_on_degraded\":{},\"tracked_drives\":{},\"worst_tier\":\"{}\",\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        MAX_NVME_DRIVES,
        policy.warn_temp_c,
        policy.critical_temp_c,
        policy.thermal_hysteresis_c,
        policy.warn_release_temp_c(),
        policy.wear_warn_pct,
        policy.media_error_ro_threshold,
        policy.max_sustained_write_mib_per_min,
        policy.auto_disable_prewarm_on_degraded,
        snap.tracked_drives,
        snap.worst_tier.as_str(),
        guard.runs,
        last_selftest,
    )
}

// Runs `cranos_runtime::nvme_health_policy::run_selftest` in kernel space and returns JSON.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let json = report.to_json();
    let runs = {
        let mut guard = NVME_HEALTH_STATE.lock();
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
