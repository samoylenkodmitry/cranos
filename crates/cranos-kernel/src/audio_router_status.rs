// Kernel status and selftest endpoints for the unified hotplug audio router and VR/speakers
// sink arbiter (`GET /audio/router/status` and `POST /audio/router/selftest`, #274 / #279 / #1).

use alloc::{format, string::String};

use cranos_runtime::audio::OutputSink;
use cranos_runtime::audio_router::{
    AudioEndpoint, AudioQuantum, AudioRouter, AudioRouterSelftestReport, EndpointId, EndpointKind,
    EndpointState, OutputRouteMode, run_selftest,
};

use crate::sync::SpinMutex;
use crate::{hda, vr_runtime};

#[derive(Clone, Copy, Default)]
struct AudioRouterKernelState {
    runs: u64,
    last_report: Option<AudioRouterSelftestReport>,
}

static AUDIO_ROUTER_STATUS: SpinMutex<AudioRouterKernelState> =
    SpinMutex::new(AudioRouterKernelState {
        runs: 0,
        last_report: None,
    });

// Builds a live point-in-time `AudioRouter` view from current hardware readiness and audio config.
fn live_router_view() -> AudioRouter {
    let cfg = crate::audio::config();
    let hda_usable = hda::is_usable();
    let headset_connected = vr_runtime::is_connected();

    let mut router = AudioRouter::new();
    let speakers = EndpointId(1);
    let mic_in = EndpointId(2);
    let vr_sink = EndpointId(3);
    let vr_mic = EndpointId(4);

    let spk_state = if hda_usable {
        EndpointState::Available
    } else {
        EndpointState::Disconnected
    };
    let _ = router.connect_endpoint(
        AudioEndpoint::new(speakers, EndpointKind::InternalSpeakers)
            .with_state(spk_state)
            .with_volume_pct(cfg.effective_speakers_volume_pct())
            .with_muted(cfg.muted || cfg.speakers_muted),
    );
    let _ = router.connect_endpoint(
        AudioEndpoint::new(mic_in, EndpointKind::InternalMic)
            .with_state(spk_state)
            .with_muted(!cfg.mic_enabled),
    );

    if headset_connected {
        let _ = router.connect_endpoint(
            AudioEndpoint::new(vr_sink, EndpointKind::VrHeadsetSink { session_id: 1 })
                .with_volume_pct(cfg.effective_headset_volume_pct())
                .with_muted(cfg.muted || cfg.headset_muted),
        );
        let _ = router.connect_endpoint(
            AudioEndpoint::new(vr_mic, EndpointKind::VrHeadsetMic { session_id: 1 })
                .with_muted(!cfg.mic_enabled),
        );
        router.set_quantum(AudioQuantum::VrLowLatency128);
    }

    router.set_hardware_mic_mute(!cfg.mic_enabled);

    match cfg.output_sink {
        OutputSink::Auto => {}
        OutputSink::Speakers if hda_usable => {
            let _ = router.set_route_mode(OutputRouteMode::SingleActive(speakers));
        }
        OutputSink::Headset if headset_connected => {
            let _ = router.set_route_mode(OutputRouteMode::SingleActive(vr_sink));
        }
        OutputSink::Both if hda_usable && headset_connected => {
            let _ = router.set_route_mode(OutputRouteMode::DualMirror {
                primary: vr_sink,
                secondary: speakers,
                secondary_gain_pct: 100,
            });
        }
        _ => {}
    }

    router
}

// Returns read-only live audio router status for `GET /audio/router/status`.
pub(crate) fn status_json() -> String {
    let router = live_router_view();
    let snap = router.snapshot();
    let mode_str = match snap.active_output_mode {
        Some(OutputRouteMode::SingleActive(_)) => "single_active",
        Some(OutputRouteMode::DualMirror { .. }) => "dual_mirror",
        None => "none",
    };

    let guard = AUDIO_ROUTER_STATUS.lock();
    let last_selftest = match &guard.last_report {
        Some(rep) => {
            let trimmed = rep.to_json();
            String::from(trimmed.trim_end())
        }
        None => String::from("null"),
    };

    format!(
        "{{\"ok\":true,\"route_mode\":\"{}\",\"active_output\":{},\"active_input\":{},\"routable_endpoints\":{},\"hardware_mic_mute\":{},\"quantum_frames\":{},\"sample_rate_hz\":{},\"duck_pct\":{},\"last_reason\":\"{}\",\"selftest_runs\":{},\"last_selftest\":{}}}\n",
        mode_str,
        snap.active_output.map_or(0, |id| id.0),
        snap.active_input.map_or(0, |id| id.0),
        snap.routable_endpoints,
        snap.hardware_mic_mute,
        snap.pacing.quantum.frames(),
        snap.pacing.sample_rate_hz,
        router.ducking_config().duck_pct,
        snap.last_route_reason.as_str(),
        guard.runs,
        last_selftest,
    )
}

// Runs `cranos_runtime::audio_router::run_selftest` inside kernel space and returns JSON.
pub(crate) fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let ok = report.ok;
    let json = report.to_json();
    let runs = {
        let mut guard = AUDIO_ROUTER_STATUS.lock();
        guard.runs = guard.runs.saturating_add(1);
        guard.last_report = Some(report);
        guard.runs
    };
    let with_runs = match json.trim_end().strip_suffix('}') {
        Some(prefix) => format!("{prefix},\"runs\":{runs}}}\n"),
        None => json,
    };
    if ok { Ok(with_runs) } else { Err(with_runs) }
}
