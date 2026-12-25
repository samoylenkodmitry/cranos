//! Kernel status and selftest endpoints for the NVMe & storage I/O QoS scheduler
//! (`GET /storage/qos/status`, `POST /storage/qos/selftest`, `#7`, `#274`, `#1`).

use alloc::format;
use alloc::string::String;

use cranos_runtime::io_qos_scheduler::{
    IO_QOS_VERSION, IoQosPolicy, IoQosScheduler, IoQosSelftestReport, run_selftest,
};
use serde_json::{Value, json};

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

fn report_json(r: IoQosSelftestReport) -> Value {
    json!({
        "reserved_slot_dispatches": r.reserved_slot_dispatches,
        "snapshot_p99_us": r.snapshot_p99_us,
        "snapshot_p99_within_budget": r.snapshot_p99_within_budget,
        "aged_promotions": r.aged_promotions,
        "peak_readahead_bytes": r.peak_readahead_bytes,
        "random_collapse_verified": r.random_collapse_verified,
        "suppressed_prefetches": r.suppressed_prefetches,
        "codec_verified": r.codec_verified,
        "leaked_inflight_slots": r.leaked_inflight_slots,
    })
}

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
    let body = json!({
        "ok": true,
        "version": IO_QOS_VERSION,
        "policy": {
            "max_inflight_cmds": policy.max_inflight_cmds,
            "reserved_snapshot_slots": policy.reserved_snapshot_slots,
            "tier_inflight_caps": policy.tier_inflight_caps,
            "starvation_age_us": policy.starvation_age_us,
            "aged_burst_limit": policy.aged_burst_limit,
            "readahead_min_bytes": policy.readahead_min_bytes,
            "readahead_max_bytes": policy.readahead_max_bytes,
            "snapshot_p99_budget_us": policy.snapshot_p99_budget_us,
            "elevated_latency_us": policy.elevated_latency_us,
            "saturated_latency_us": policy.saturated_latency_us,
        },
        "telemetry": {
            "congestion": tel.congestion.as_str(),
            "throttle_background": tel.throttle_background,
            "total_inflight": tel.total_inflight,
            "tier_inflight": tel.tier_inflight,
            "tier_pending": tel.tier_pending,
            "tier_dispatched": tel.tier_dispatched,
            "tier_completed": tel.tier_completed,
            "reserved_slot_dispatches": tel.reserved_slot_dispatches,
            "aged_promotions": tel.aged_promotions,
            "suppressed_prefetches": tel.suppressed_prefetches,
            "snapshot_p99_within_budget": tel.snapshot_p99_within_budget,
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
    let body = json!({
        "ok": true,
        "version": IO_QOS_VERSION,
        "selftest_runs": runs,
        "report": report_json(report),
    })
    .to_string();
    Ok(format!("{body}\n"))
}
