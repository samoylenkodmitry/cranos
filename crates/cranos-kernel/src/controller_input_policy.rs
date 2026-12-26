#![forbid(unsafe_code)]

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::controller_input_policy::{
    AppControlProfile, CONTROLLER_POLICY_WIRE_BYTES, ControllerInputEngine,
    ControllerInputSelftestReport, MAX_APP_PROFILES, run_selftest,
};

use crate::sync::SpinMutex;

struct ControllerKernelState {
    engine: Option<ControllerInputEngine>,
    last_selftest: Option<ControllerInputSelftestReport>,
    selftest_runs: u64,
}

impl ControllerKernelState {
    const fn new() -> Self {
        Self {
            engine: None,
            last_selftest: None,
            selftest_runs: 0,
        }
    }

    fn engine_mut(&mut self) -> &mut ControllerInputEngine {
        self.engine
            .get_or_insert_with(ControllerInputEngine::default)
    }
}

static CONTROLLER_POLICY_STATE: SpinMutex<ControllerKernelState> =
    SpinMutex::new(ControllerKernelState::new());

fn selftest_json_obj(report: &ControllerInputSelftestReport) -> serde_json::Value {
    serde_json::json!({
        "passed": report.passed,
        "deadzone_curves_passed": report.deadzone_curves_passed,
        "vr_pointer_passed": report.vr_pointer_passed,
        "remap_no_stuck_passed": report.remap_no_stuck_passed,
        "haptics_safety_passed": report.haptics_safety_passed,
        "persistence_passed": report.persistence_passed,
    })
}

/// Returns active controller deadzone calibration, VR pointer arbitration config, stuck-safe
/// haptics bounds, and telemetry counters (`GET /input/controllers/policy`).
pub fn policy_json() -> String {
    let mut guard = CONTROLLER_POLICY_STATE.lock();
    let selftest_runs = guard.selftest_runs;
    let last_selftest = guard.last_selftest;
    let eng = guard.engine_mut();
    let stick = eng.default_stick();
    let haptics = eng.default_haptics();
    let pointer = *eng.pointer_arbitrator();

    let mut profiles: [Option<AppControlProfile>; MAX_APP_PROFILES] = [None; MAX_APP_PROFILES];
    let profile_count = eng.copy_app_profiles(&mut profiles);
    let mut app_ids = Vec::with_capacity(profile_count);
    for p in profiles[..profile_count].iter().flatten() {
        app_ids.push(p.app_id.0);
    }

    let out = serde_json::json!({
        "ok": true,
        "policy_wire_bytes": CONTROLLER_POLICY_WIRE_BYTES,
        "stick_calibration": {
            "inner_deadzone_permille": stick.inner_deadzone_permille,
            "outer_saturation_permille": stick.outer_saturation_permille,
            "center_bias_x": stick.center_bias_x,
            "center_bias_y": stick.center_bias_y,
            "axial_clamp_permille": stick.axial_clamp_permille,
            "curve": stick.curve.as_str(),
        },
        "vr_pointer": {
            "hand_preference": pointer.preference().as_str(),
            "handoff_dwell_ms": pointer.handoff_dwell_ms(),
        },
        "haptics_safety": {
            "enabled": haptics.enabled,
            "max_intensity_permille": haptics.max_intensity_permille,
            "max_pulse_ms": haptics.max_pulse_ms,
            "duty_window_ms": haptics.duty_window_ms,
            "max_active_ms_per_window": haptics.max_active_ms_per_window,
            "low_battery_threshold_pct": haptics.low_battery_threshold_pct,
        },
        "app_profile_ids": app_ids,
        "telemetry": {
            "registered_controllers": eng.controller_count(),
            "frames_processed": eng.frames_processed(),
            "stuck_buttons_flushed": eng.stuck_buttons_flushed(),
            "emergency_haptics_stops": eng.total_emergency_haptics_stops(),
        },
        "selftest_runs": selftest_runs,
        "last_selftest": last_selftest.as_ref().map(selftest_json_obj),
    });
    format!("{out}\n")
}

/// Runs deterministic anti-drift deadzone, VR pointer arbitration, anti-stuck remap flush,
/// haptics governor, and `CRNCTL01` verification (`POST /input/controllers/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    let report_obj = selftest_json_obj(&report);
    let passed = report.passed;
    let mut guard = CONTROLLER_POLICY_STATE.lock();
    guard.selftest_runs = guard.selftest_runs.saturating_add(1);
    guard.last_selftest = Some(report);
    format!(
        "{}\n",
        serde_json::json!({
            "ok": passed,
            "report": report_obj,
        })
    )
}
