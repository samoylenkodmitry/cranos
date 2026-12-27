//! Kernel status and selftest endpoints for the multi-container Copy-on-Write shared snapshot
//! page pool (`GET /vm/cow-pool/status`, `POST /vm/cow-pool/selftest`, `#1` / `#7` / `#274`).

use alloc::string::String;

use cranos_runtime::cow_snapshot_pool::{CowPoolSelftestReport, run_selftest};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    write_cow_pool_conservation_err_into, write_cow_pool_error_into,
    write_cow_pool_selftest_json_into, write_cow_pool_status_json_into,
};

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

pub(crate) fn status_json() -> String {
    let (runs, last) = {
        let st = COW_POOL_STATE.lock();
        (st.selftest_runs, st.last_report)
    };
    let mut out = String::with_capacity(if last.is_some() { 640 } else { 288 });
    write_cow_pool_status_json_into(&mut out, runs, last);
    out
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| {
        let mut msg = String::with_capacity(96);
        write_cow_pool_error_into(&mut msg, &e);
        msg
    })?;
    if !report.conservation_verified || report.leaked_frames != 0 {
        let mut msg = String::with_capacity(80);
        write_cow_pool_conservation_err_into(&mut msg, report.leaked_frames);
        return Err(msg);
    }
    let runs = {
        let mut st = COW_POOL_STATE.lock();
        st.selftest_runs = st.selftest_runs.saturating_add(1);
        st.last_report = Some(report);
        st.selftest_runs
    };
    let mut out = String::with_capacity(448);
    write_cow_pool_selftest_json_into(&mut out, runs, report);
    Ok(out)
}
