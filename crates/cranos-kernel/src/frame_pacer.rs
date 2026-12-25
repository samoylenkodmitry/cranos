//! Kernel wrapper around CranOS's mixed-refresh multi-display frame pacer, drag coalescer,
//! adaptive glass-LOD scheduler, and input-to-present latency telemetry (`/desktop/pacer/*`).

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::frame_pacer::{
    DEFAULT_REFRESH_MHZ, DisplayId, DisplaySpec, DragMotionCoalescer, FramePacer,
    FramePacerSelftestReport, GlassLodConfig, GlassLodController, P99_INPUT_TO_PRESENT_BUDGET_US,
    PresentLatencyRing, TELEMETRY_WINDOW_FRAMES, run_selftest,
};

use crate::sync::SpinMutex;

struct FramePacerKernelState {
    pacer: FramePacer,
    coalescer: DragMotionCoalescer,
    lod: GlassLodController,
    telemetry: PresentLatencyRing,
    last_selftest: Option<FramePacerSelftestReport>,
}

impl FramePacerKernelState {
    fn new() -> Self {
        let mut pacer = FramePacer::default();
        let _ = pacer.add_or_update_display(DisplaySpec {
            id: DisplayId(0),
            connector: String::from("primary-0"),
            refresh_mhz: DEFAULT_REFRESH_MHZ,
            vrr_range_mhz: None,
            vblank_phase_us: 0,
        });
        Self {
            pacer,
            coalescer: DragMotionCoalescer::default(),
            lod: GlassLodController::new(GlassLodConfig::default()),
            telemetry: PresentLatencyRing::new(),
            last_selftest: None,
        }
    }
}

static PACER_STATE: SpinMutex<Option<FramePacerKernelState>> = SpinMutex::new(None);

fn selftest_json_obj(report: &FramePacerSelftestReport) -> serde_json::Value {
    serde_json::json!({
        "passed": report.passed,
        "edp_frames_in_1s": report.edp_frames_in_1s,
        "hdmi_frames_in_1s": report.hdmi_frames_in_1s,
        "raw_drag_samples": report.raw_drag_samples,
        "coalesced_drag_frames": report.coalesced_drag_frames,
        "lod_stepped_down": report.lod_stepped_down,
        "lod_recovered_to_full": report.lod_recovered_to_full,
        "p99_input_to_present_us": report.p99_input_to_present_us,
        "p99_budget_passed": report.p99_budget_passed,
    })
}

/// Returns mixed-refresh display cadence, glass-LOD tier, and rolling input-to-present latency
/// telemetry (`GET /desktop/pacer/status`).
pub fn status_json() -> String {
    let mut guard = PACER_STATE.lock();
    let st = guard.get_or_insert_with(FramePacerKernelState::new);
    let stats = st.telemetry.snapshot(&st.coalescer, &st.lod);
    let displays: Vec<serde_json::Value> = st
        .pacer
        .displays()
        .iter()
        .map(|d| {
            serde_json::json!({
                "display_id": d.spec().id.0,
                "connector": d.spec().connector,
                "refresh_mhz": d.spec().refresh_mhz,
                "vrr_range_mhz": d.spec().vrr_range_mhz,
                "frame_budget_us": d.frame_budget_us(),
                "presented_frames": d.presented_frames(),
                "missed_vblanks": d.missed_vblanks(),
                "last_present_us": d.last_present_us(),
                "next_vblank_us": d.next_vblank_us(),
            })
        })
        .collect();

    let out = serde_json::json!({
        "ok": true,
        "margin_us": st.pacer.margin_us(),
        "glass_lod_tier": st.lod.current_tier().as_str(),
        "ema_render_us": st.lod.ema_render_us(),
        "p99_budget_us": P99_INPUT_TO_PRESENT_BUDGET_US,
        "telemetry_window_frames": TELEMETRY_WINDOW_FRAMES,
        "telemetry": {
            "sample_count": stats.sample_count,
            "p50_us": stats.p50_us,
            "p95_us": stats.p95_us,
            "p99_us": stats.p99_us,
            "max_us": stats.max_us,
            "mean_us": stats.mean_us,
            "total_frames": stats.total_frames,
            "missed_vblanks": stats.missed_vblanks,
            "raw_input_events": stats.raw_input_events,
            "coalesced_frames": stats.coalesced_frames,
            "lod_downgrades": stats.lod_downgrades,
            "lod_upgrades": stats.lod_upgrades,
            "p99_budget_passed": stats.p99_budget_passed,
        },
        "displays": displays,
        "last_selftest": st.last_selftest.as_ref().map(selftest_json_obj),
    });
    format!("{out}\n")
}

/// Runs the deterministic mixed-refresh cadence, 1000 Hz drag coalescing, adaptive glass-LOD,
/// and `p99 < 50 ms` self-test (`POST /desktop/pacer/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    let obj = selftest_json_obj(&report);
    let passed = report.passed;
    let mut guard = PACER_STATE.lock();
    let st = guard.get_or_insert_with(FramePacerKernelState::new);
    st.last_selftest = Some(report);
    format!(
        "{}\n",
        serde_json::json!({
            "ok": passed,
            "report": obj,
        })
    )
}
