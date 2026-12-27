use alloc::string::String;

use cranos_runtime::kernel_audio_acpi_native_hotpath::display_to_string;

use cranos_runtime::kernel_policy_endpoints_hotpath::{
    MediaCodecStatusView, write_media_codec_selftest_json_into, write_media_codec_status_json_into,
};
use cranos_runtime::media_codec_arbiter::{
    MediaArbiterSelftestReport, MediaCodecPolicy, MediaSiliconProfile, run_selftest,
};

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
    let view = MediaCodecStatusView {
        profile,
        has_supported_gpu: has_gpu,
        gpu_temp_c: pwr.gpu_temp_c,
        policy,
        selftest_runs: runs,
        last_report: last,
    };
    let mut out = String::with_capacity(768);
    write_media_codec_status_json_into(&mut out, &view);
    out
}

pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest().map_err(|e| display_to_string(&e, 96))?;
    let runs = {
        let mut guard = MEDIA_CODEC_STATE.lock();
        guard.selftest_runs = guard.selftest_runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.selftest_runs
    };
    let mut out = String::with_capacity(320);
    write_media_codec_selftest_json_into(&mut out, runs, &report);
    Ok(out)
}
