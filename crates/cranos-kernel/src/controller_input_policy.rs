#![forbid(unsafe_code)]

use alloc::string::String;

use cranos_runtime::controller_input_policy::{
    AppControlProfile, ControllerInputEngine, ControllerInputSelftestReport, MAX_APP_PROFILES,
    run_selftest,
};
use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    ControllerPolicyView, write_controller_policy_json, write_controller_selftest_json,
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

    let mut out = String::with_capacity(1024);
    write_controller_policy_json(
        &mut out,
        &ControllerPolicyView {
            stick: &stick,
            hand_preference: pointer.preference().as_str(),
            handoff_dwell_ms: pointer.handoff_dwell_ms(),
            haptics: &haptics,
            app_profiles: &profiles[..profile_count],
            registered_controllers: eng.controller_count(),
            frames_processed: eng.frames_processed(),
            stuck_buttons_flushed: eng.stuck_buttons_flushed(),
            emergency_haptics_stops: eng.total_emergency_haptics_stops(),
            selftest_runs,
            last_selftest: last_selftest.as_ref(),
        },
    );
    out
}

/// Runs deterministic anti-drift deadzone, VR pointer arbitration, anti-stuck remap flush,
/// haptics governor, and `CRNCTL01` verification (`POST /input/controllers/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    let mut out = String::with_capacity(384);
    write_controller_selftest_json(&mut out, &report);
    let mut guard = CONTROLLER_POLICY_STATE.lock();
    guard.selftest_runs = guard.selftest_runs.saturating_add(1);
    guard.last_selftest = Some(report);
    out
}
