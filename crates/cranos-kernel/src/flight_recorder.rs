//! Kernel status and selftest endpoints for the bare-metal flight recorder, watchdog post-mortem
//! store, and boot-loop Safe-Mode guard (`GET /diagnostics/flight-recorder/status`,
//! `POST /diagnostics/flight-recorder/selftest`, `#2`, `#602`, `#1`).

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::flight_recorder::{
    BootHistoryLedger, FLIGHT_RECORDER_VERSION, FLIGHT_RING_CAPACITY, FLIGHT_STORE_BANKS,
    FlightEvent, FlightEventKind, FlightRecorder, FlightSelftestReport, FlightSnapshot,
    SafeModeDecision, SafeModePolicy, run_selftest,
};
use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;
use cranos_runtime::kernel_core_loop_hotpath::{
    FlightRecorderStatusView, write_flight_recorder_selftest_json_into,
    write_flight_recorder_status_json_into,
};

use crate::cpu;
use crate::sync::SpinMutex;

struct FlightRecorderKernelState {
    policy: SafeModePolicy,
    ledger: BootHistoryLedger,
    recorder: FlightRecorder,
    recent_scratch: Vec<FlightEvent>,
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
            recent_scratch: Vec::with_capacity(8),
            decision,
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static FLIGHT_STATE: SpinMutex<Option<FlightRecorderKernelState>> = SpinMutex::new(None);

pub(crate) fn status_json() -> String {
    let mut out = String::with_capacity(1408);
    let mut guard = FLIGHT_STATE.lock();
    let st = guard.get_or_insert_with(FlightRecorderKernelState::new);
    let snap = FlightSnapshot::capture(0, st.policy, &st.ledger, &st.recorder);
    let summary = snap.export_sanitized_summary();
    st.recorder.latest_events_into(8, &mut st.recent_scratch);
    let safe_mode_active = matches!(st.decision, SafeModeDecision::EnterSafeMode { .. });
    let view = FlightRecorderStatusView {
        version: FLIGHT_RECORDER_VERSION,
        ring_capacity: FLIGHT_RING_CAPACITY,
        banks: FLIGHT_STORE_BANKS,
        safe_mode_active,
        policy: st.policy,
        summary: &summary,
        recent_events: &st.recent_scratch,
        selftest_runs: st.selftest_runs,
        last_report: st.last_report,
    };
    write_flight_recorder_status_json_into(&mut out, &view);
    out
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| display_to_string(&e, 96))?;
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
    let mut out = String::with_capacity(384);
    write_flight_recorder_selftest_json_into(&mut out, FLIGHT_RECORDER_VERSION, runs, report);
    Ok(out)
}
