//! Kernel status and selftest endpoints for the bare-metal flight recorder, watchdog post-mortem
//! store, and boot-loop Safe-Mode guard (`GET /diagnostics/flight-recorder/status`,
//! `POST /diagnostics/flight-recorder/selftest`, `#2`, `#602`, `#1`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::flight_recorder::{
    BootHistoryLedger, FLIGHT_RECORDER_VERSION, FLIGHT_RING_CAPACITY, FLIGHT_STORE_BANKS,
    FlightEventKind, FlightRecorder, FlightSelftestReport, FlightSnapshot, SafeModeDecision,
    SafeModePolicy, run_selftest,
};
use serde_json::{Value, json};

use crate::cpu;
use crate::sync::SpinMutex;

struct FlightRecorderKernelState {
    policy: SafeModePolicy,
    ledger: BootHistoryLedger,
    recorder: FlightRecorder,
    decision: SafeModeDecision,
    selftest_runs: u64,
    last_report: Option<FlightSelftestReport>,
}

impl FlightRecorderKernelState {
    fn new() -> Self {
        let policy = SafeModePolicy::default();
        let mut ledger = BootHistoryLedger::new();
        let (boot_id, _, decision) = ledger
            .begin_boot(0, &[], policy)
            .expect("default SafeModePolicy is valid");
        let mut recorder = FlightRecorder::new(boot_id);
        let now_us = cpu::now_nanos() / 1_000;
        recorder.record(now_us, 0, FlightEventKind::BootMilestone, 1, boot_id, 0);
        Self {
            policy,
            ledger,
            recorder,
            decision,
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static FLIGHT_STATE: SpinMutex<Option<FlightRecorderKernelState>> = SpinMutex::new(None);

fn report_json(r: FlightSelftestReport) -> Value {
    json!({
        "ring_events_recorded": r.ring_events_recorded,
        "ring_retained": r.ring_retained,
        "ring_dropped": r.ring_dropped,
        "boot_loop_safe_mode_verified": r.boot_loop_safe_mode_verified,
        "healthy_dwell_reset_verified": r.healthy_dwell_reset_verified,
        "spaced_crashes_no_false_safe_mode": r.spaced_crashes_no_false_safe_mode,
        "two_bank_recovery_verified": r.two_bank_recovery_verified,
        "pii_scrubbing_verified": r.pii_scrubbing_verified,
    })
}

pub(crate) fn status_json() -> String {
    let (policy, summary, recent_events, safe_mode, runs, last) = {
        let mut guard = FLIGHT_STATE.lock();
        let st = guard.get_or_insert_with(FlightRecorderKernelState::new);
        let snap = FlightSnapshot::capture(0, st.policy, &st.ledger, &st.recorder);
        let summary = snap.export_sanitized_summary();
        let recent: Vec<Value> = st
            .recorder
            .latest_events(8)
            .into_iter()
            .map(|e| {
                json!({
                    "seq": e.seq,
                    "uptime_us": e.uptime_us,
                    "cpu_id": e.cpu_id,
                    "kind": e.kind.as_str(),
                    "code": e.code,
                    "arg0": e.arg0,
                    "arg1": e.arg1,
                })
            })
            .collect();
        let safe_mode = matches!(st.decision, SafeModeDecision::EnterSafeMode { .. });
        (
            st.policy,
            summary,
            recent,
            safe_mode,
            st.selftest_runs,
            st.last_report,
        )
    };
    let body = json!({
        "ok": true,
        "version": FLIGHT_RECORDER_VERSION,
        "ring_capacity": FLIGHT_RING_CAPACITY,
        "banks": FLIGHT_STORE_BANKS,
        "safe_mode_active": safe_mode,
        "policy": {
            "unclean_streak_threshold": policy.unclean_streak_threshold,
            "window_secs": policy.window_secs,
            "stability_dwell_us": policy.stability_dwell_us,
        },
        "summary": {
            "boot_id": summary.last_boot_id,
            "unclean_streak": summary.unclean_streak,
            "last_completed_outcome": summary.last_completed_outcome.map(|o| o.as_str()),
            "last_completed_tag": summary.last_completed_tag,
            "retained_event_count": summary.retained_event_count,
            "dropped_events_before_wrap": summary.dropped_events_before_wrap,
            "panic_event_count": summary.panic_event_count,
            "watchdog_event_count": summary.watchdog_event_count,
            "gpu_fault_event_count": summary.gpu_fault_event_count,
        },
        "recent_events": recent_events,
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
    if !report.boot_loop_safe_mode_verified
        || !report.healthy_dwell_reset_verified
        || !report.spaced_crashes_no_false_safe_mode
        || !report.two_bank_recovery_verified
        || !report.pii_scrubbing_verified
    {
        return Err(String::from("flight recorder selftest failed invariants"));
    }
    let runs = {
        let mut guard = FLIGHT_STATE.lock();
        let st = guard.get_or_insert_with(FlightRecorderKernelState::new);
        st.selftest_runs = st.selftest_runs.saturating_add(1);
        st.last_report = Some(report);
        st.selftest_runs
    };
    let body = json!({
        "ok": true,
        "version": FLIGHT_RECORDER_VERSION,
        "selftest_runs": runs,
        "report": report_json(report),
    })
    .to_string();
    Ok(format!("{body}\n"))
}
