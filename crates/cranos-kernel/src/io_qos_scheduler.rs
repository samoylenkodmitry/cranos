//! Kernel status and selftest endpoints for the NVMe & storage I/O QoS scheduler
//! (`GET /storage/qos/status`, `POST /storage/qos/selftest`, `#7`, `#274`, `#1`).

use alloc::string::String;

use cranos_runtime::io_qos_scheduler::{
    IoQosPolicy, IoQosScheduler, IoQosSelftestReport, run_selftest,
};
use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;
use cranos_runtime::kernel_policy_endpoints_hotpath::{
    write_io_qos_selftest_json_into, write_io_qos_status_json_into,
};

use crate::sync::SpinMutex;

struct IoQosKernelState {
    scheduler: IoQosScheduler,
    selftest_runs: u64,
    last_report: Option<IoQosSelftestReport>,
}

impl IoQosKernelState {
    fn new() -> Self {
        let policy = IoQosPolicy::default();
        let scheduler = IoQosScheduler::new(policy).expect("default IoQosPolicy is valid");
        Self {
            scheduler,
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static IO_QOS_STATE: SpinMutex<Option<IoQosKernelState>> = SpinMutex::new(None);

pub(crate) fn status_json() -> String {
    let (policy, tel, runs, last) = {
        let mut guard = IO_QOS_STATE.lock();
        let st = guard.get_or_insert_with(IoQosKernelState::new);
        (
            st.scheduler.policy(),
            st.scheduler.telemetry(),
            st.selftest_runs,
            st.last_report,
        )
    };
    let mut out = String::with_capacity(1024);
    write_io_qos_status_json_into(&mut out, &policy, &tel, runs, last.as_ref());
    out
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| display_to_string(&e, 96))?;
    if !report.snapshot_p99_within_budget
        || !report.random_collapse_verified
        || !report.codec_verified
        || report.leaked_inflight_slots != 0
    {
        return Err(String::from("io qos scheduler selftest failed invariants"));
    }
    let runs = {
        let mut guard = IO_QOS_STATE.lock();
        let st = guard.get_or_insert_with(IoQosKernelState::new);
        st.selftest_runs = st.selftest_runs.saturating_add(1);
        st.last_report = Some(report);
        st.selftest_runs
    };
    let mut out = String::with_capacity(384);
    write_io_qos_selftest_json_into(&mut out, runs, &report);
    Ok(out)
}
