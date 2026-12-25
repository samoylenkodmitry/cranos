use alloc::{format, string::String};

use cranos_runtime::vr_stream_policy::{
    AdaptiveStreamController, POLICY_WIRE_BYTES, TARGET_120HZ_MTP_US, TransportArbiter,
    VrPlayspaceCalibration, VrRecommendedProfile, VrStreamPolicySelftestReport, run_selftest,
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

fn selftest_json_obj(report: &VrStreamPolicySelftestReport) -> serde_json::Value {
    serde_json::json!({
        "passed": report.passed,
        "failover_passed": report.failover_passed,
        "auto_tuner_passed": report.auto_tuner_passed,
        "adaptive_120hz_passed": report.adaptive_120hz_passed,
        "calibration_guard_passed": report.calibration_guard_passed,
        "persistence_passed": report.persistence_passed,
        "p99_mtp_us": report.p99_mtp_us,
    })
}

/// Returns active CranVR multi-transport failover state, recommended stream profile, 120 Hz
/// adaptive bitrate/MTP snapshot, and playspace eye-height calibration guard (`GET /vr/stream/policy`).
pub fn policy_json() -> String {
    let mut guard = VR_STREAM_POLICY_STATE.lock();
    let st = guard.get_or_insert_with(VrStreamPolicyKernelState::new);
    let adaptive = st.controller.snapshot();

    let out = serde_json::json!({
        "ok": true,
        "policy_wire_bytes": POLICY_WIRE_BYTES,
        "transport": {
            "active": st.arbiter.active_transport().map(|k| k.as_str()),
            "user_preferred": st.arbiter.user_preference().map(|k| k.as_str()),
            "failover_count": st.arbiter.failover_count(),
        },
        "recommended_profile": {
            "refresh_hz": st.profile.refresh_hz,
            "resolution_scale_pct": st.profile.resolution_scale_pct,
            "codec": st.profile.codec.as_str(),
            "target_bitrate_kbps": st.profile.target_bitrate_kbps,
            "sliced_encoding": st.profile.sliced_encoding,
            "safety_margin_pct": st.profile.safety_margin_pct,
        },
        "adaptive": {
            "bitrate_kbps": adaptive.bitrate_kbps,
            "reprojection": adaptive.reprojection.as_str(),
            "sample_count": adaptive.sample_count,
            "p50_mtp_us": adaptive.p50_mtp_us,
            "p95_mtp_us": adaptive.p95_mtp_us,
            "p99_mtp_us": adaptive.p99_mtp_us,
            "max_mtp_us": adaptive.max_mtp_us,
            "mtp_budget_target_us": TARGET_120HZ_MTP_US,
            "mtp_budget_passed": adaptive.mtp_budget_passed,
            "backoffs": adaptive.backoffs,
            "recoveries": adaptive.recoveries,
            "asw_transitions": adaptive.asw_transitions,
        },
        "calibration": {
            "mode": st.calibration.mode().as_str(),
            "eye_height_mm": st.calibration.eye_height_mm(),
            "floor_y_mm": st.calibration.floor_y_mm(),
            "last_valid_standing_mm": st.calibration.last_valid_standing_mm(),
            "last_valid_seated_mm": st.calibration.last_valid_seated_mm(),
            "guard_triggers": st.calibration.guard_triggers(),
            "last_warning": st.calibration.last_warning(),
        },
        "last_selftest": st.last_selftest.as_ref().map(selftest_json_obj),
    });
    format!("{out}\n")
}

/// Runs deterministic CranVR transport failover, auto-tuner, 120 Hz adaptive pacing, floor
/// calibration guard, and `CRNVRS01` persistence verification (`POST /vr/stream/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    let report_obj = selftest_json_obj(&report);
    let passed = report.passed;
    let mut guard = VR_STREAM_POLICY_STATE.lock();
    let st = guard.get_or_insert_with(VrStreamPolicyKernelState::new);
    st.last_selftest = Some(report);
    format!(
        "{}\n",
        serde_json::json!({
            "ok": passed,
            "report": report_obj,
        })
    )
}
