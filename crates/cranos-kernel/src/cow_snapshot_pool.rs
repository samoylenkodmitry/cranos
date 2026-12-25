//! Kernel status and selftest endpoints for the multi-container Copy-on-Write shared snapshot
//! page pool (`GET /vm/cow-pool/status`, `POST /vm/cow-pool/selftest`, `#1` / `#7` / `#274`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::cow_snapshot_pool::{
    COW_POOL_VERSION, CowPoolSelftestReport, MAX_CONTAINER_FORKS, MAX_HOT_WORKING_SET,
    MAX_POOL_CAPACITY_FRAMES, MAX_SNAPSHOT_BASES, PAGE_SIZE_2M, PAGE_SIZE_4K, run_selftest,
};
use serde_json::{Value, json};

use crate::sync::SpinMutex;

struct CowSnapshotPoolState {
    selftest_runs: u64,
    last_report: Option<CowPoolSelftestReport>,
}

impl CowSnapshotPoolState {
    const fn new() -> Self {
        Self {
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static COW_POOL_STATE: SpinMutex<CowSnapshotPoolState> =
    SpinMutex::new(CowSnapshotPoolState::new());

fn report_json(r: CowPoolSelftestReport) -> Value {
    json!({
        "capacity_frames": r.capacity_frames,
        "linux_forks_tested": r.linux_forks_tested,
        "windows_forks_tested": r.windows_forks_tested,
        "peak_dedup_ratio_x100": r.peak_dedup_ratio_x100,
        "peak_dedup_savings_bps": r.peak_dedup_savings_bps,
        "cow_copies": r.cow_copies,
        "cow_splits": r.cow_splits,
        "clean_base_evictions": r.clean_base_evictions,
        "nvme_demand_loads": r.nvme_demand_loads,
        "blocked_invalid_probes": r.blocked_invalid_probes,
        "leaked_frames": r.leaked_frames,
        "conservation_verified": r.conservation_verified,
    })
}

pub(crate) fn status_json() -> String {
    let (runs, last) = {
        let st = COW_POOL_STATE.lock();
        (st.selftest_runs, st.last_report)
    };
    let body = json!({
        "ok": true,
        "version": COW_POOL_VERSION,
        "bounds": {
            "page_size_4k": PAGE_SIZE_4K,
            "page_size_2m": PAGE_SIZE_2M,
            "max_snapshot_bases": MAX_SNAPSHOT_BASES,
            "max_container_forks": MAX_CONTAINER_FORKS,
            "max_pool_capacity_frames": MAX_POOL_CAPACITY_FRAMES,
            "max_hot_working_set": MAX_HOT_WORKING_SET,
        },
        "selftest": {
            "runs": runs,
            "last": last.map(report_json),
        },
    })
    .to_string();
    format!("{body}\n")
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| format!("{e}"))?;
    if !report.conservation_verified || report.leaked_frames != 0 {
        return Err(format!(
            "cow snapshot pool selftest failed conservation: leaked_frames={}",
            report.leaked_frames
        ));
    }
    let runs = {
        let mut st = COW_POOL_STATE.lock();
        st.selftest_runs = st.selftest_runs.saturating_add(1);
        st.last_report = Some(report);
        st.selftest_runs
    };
    let body = json!({
        "ok": true,
        "version": COW_POOL_VERSION,
        "selftest_runs": runs,
        "report": report_json(report),
    })
    .to_string();
    Ok(format!("{body}\n"))
}
