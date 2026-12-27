use alloc::string::String;

use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    VrStreamPolicyView, write_vr_stream_policy_json, write_vr_stream_selftest_json,
};
use cranos_runtime::vr_stream_policy::{
    AdaptiveStreamController, TransportArbiter, VrPlayspaceCalibration, VrRecommendedProfile,
    VrStreamPolicySelftestReport, run_selftest,
};

use crate::sync::SpinMutex;

struct VrStreamPolicyKernelState {
    arbiter: TransportArbiter,
    profile: VrRecommendedProfile,
    controller: AdaptiveStreamController,
    calibration: VrPlayspaceCalibration,
    last_selftest: Option<VrStreamPolicySelftestReport>,
}

impl VrStreamPolicyKernelState {
    fn new() -> Self {
        let profile = VrRecommendedProfile::default();
        let controller = AdaptiveStreamController::new(
            profile.refresh_hz,
            30_000,
            profile.target_bitrate_kbps.max(120_000),
        );
        Self {
            arbiter: TransportArbiter::default(),
            profile,
            controller,
            calibration: VrPlayspaceCalibration::default(),
            last_selftest: None,
        }
    }
}

static VR_STREAM_POLICY_STATE: SpinMutex<Option<VrStreamPolicyKernelState>> = SpinMutex::new(None);

/// Returns active CranVR multi-transport failover state, recommended stream profile, 120 Hz
/// adaptive bitrate/MTP snapshot, and playspace eye-height calibration guard (`GET /vr/stream/policy`).
pub fn policy_json() -> String {
    let mut guard = VR_STREAM_POLICY_STATE.lock();
    let st = guard.get_or_insert_with(VrStreamPolicyKernelState::new);
    let adaptive = st.controller.snapshot();
    let mut out = String::with_capacity(1024);
    write_vr_stream_policy_json(
        &mut out,
        &VrStreamPolicyView {
            active_transport: st.arbiter.active_transport().map(|k| k.as_str()),
            user_preferred: st.arbiter.user_preference().map(|k| k.as_str()),
            failover_count: st.arbiter.failover_count(),
            profile: &st.profile,
            adaptive: &adaptive,
            calibration_mode: st.calibration.mode().as_str(),
            eye_height_mm: st.calibration.eye_height_mm(),
            floor_y_mm: st.calibration.floor_y_mm(),
            last_valid_standing_mm: st.calibration.last_valid_standing_mm(),
            last_valid_seated_mm: st.calibration.last_valid_seated_mm(),
            guard_triggers: st.calibration.guard_triggers(),
            last_warning: st.calibration.last_warning(),
            last_selftest: st.last_selftest.as_ref(),
        },
    );
    out
}

/// Runs deterministic CranVR transport failover, auto-tuner, 120 Hz adaptive pacing, floor
/// calibration guard, and `CRNVRS01` persistence verification (`POST /vr/stream/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    let mut out = String::with_capacity(384);
    write_vr_stream_selftest_json(&mut out, &report);
    let mut guard = VR_STREAM_POLICY_STATE.lock();
    let st = guard.get_or_insert_with(VrStreamPolicyKernelState::new);
    st.last_selftest = Some(report);
    out
}
