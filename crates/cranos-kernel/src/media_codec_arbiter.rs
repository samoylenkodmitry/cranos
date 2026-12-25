use alloc::format;
use alloc::string::String;

use cranos_runtime::media_codec_arbiter::{
    EngineDirection, MEDIA_CODEC_VERSION, MediaArbiterSelftestReport, MediaCodecPolicy,
    MediaSiliconProfile, VideoCodec, run_selftest,
};
use serde_json::{Value, json};

use crate::nvgpu;
use crate::power;
use crate::sync::SpinMutex;

struct KernelMediaCodecState {
    policy: MediaCodecPolicy,
    selftest_runs: u64,
    last_report: Option<MediaArbiterSelftestReport>,
}

impl KernelMediaCodecState {
    const fn new() -> Self {
        Self {
            policy: MediaCodecPolicy {
                vr_reserved_mpps: 300,
                max_sessions_per_container: 4,
                prefer_hevc_over_h264: true,
                allow_software_fallback: true,
                thermal_throttle_c: 86,
            },
            selftest_runs: 0,
            last_report: None,
        }
    }
}

static MEDIA_CODEC_STATE: SpinMutex<KernelMediaCodecState> =
    SpinMutex::new(KernelMediaCodecState::new());

fn report_json(r: MediaArbiterSelftestReport) -> Value {
    json!({
        "turing_av1_fallback_verified": r.turing_av1_fallback_verified,
        "vr_120hz_admission_verified": r.vr_120hz_admission_verified,
        "container_quota_verified": r.container_quota_verified,
        "conservation_verified": r.conservation_verified,
        "codec_verified": r.codec_verified,
    })
}

pub(crate) fn status_json() -> String {
    let (policy, runs, last) = {
        let guard = MEDIA_CODEC_STATE.lock();
        (guard.policy, guard.selftest_runs, guard.last_report)
    };
    let has_gpu = nvgpu::has_supported_gpu();
    let profile = if has_gpu {
        MediaSiliconProfile::turing_sm75()
    } else {
        MediaSiliconProfile::software_only()
    };
    let pwr = power::snapshot();
    let preferred_vr = profile
        .preferred_vr_hardware_codec(policy.prefer_hevc_over_h264)
        .map(VideoCodec::as_str);

    let body = json!({
        "ok": true,
        "version": MEDIA_CODEC_VERSION,
        "silicon": {
            "arch": profile.arch.as_str(),
            "has_supported_gpu": has_gpu,
            "gpu_temp_c": pwr.gpu_temp_c,
            "max_nvenc_sessions": profile.max_nvenc_sessions,
            "max_nvdec_sessions": profile.max_nvdec_sessions,
            "max_enc_mpps": profile.max_enc_mpps,
            "max_dec_mpps": profile.max_dec_mpps,
            "supports_av1_encode": profile.supports(VideoCodec::Av1, EngineDirection::Encode),
            "supports_av1_decode": profile.supports(VideoCodec::Av1, EngineDirection::Decode),
            "preferred_vr_codec": preferred_vr,
        },
        "policy": {
            "vr_reserved_mpps": policy.vr_reserved_mpps,
            "max_sessions_per_container": policy.max_sessions_per_container,
            "prefer_hevc_over_h264": policy.prefer_hevc_over_h264,
            "allow_software_fallback": policy.allow_software_fallback,
            "thermal_throttle_c": policy.thermal_throttle_c,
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
    let runs = {
        let mut guard = MEDIA_CODEC_STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.selftest_runs
    };
    let body = json!({
        "ok": true,
        "version": MEDIA_CODEC_VERSION,
        "selftest_runs": runs,
        "report": report_json(report),
    })
    .to_string();
    Ok(format!("{body}\n"))
}
