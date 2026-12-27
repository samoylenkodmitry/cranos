//! Kernel wrapper around CranOS's mixed-refresh multi-display frame pacer, drag coalescer,
//! adaptive glass-LOD scheduler, and input-to-present latency telemetry (`/desktop/pacer/*`).

use alloc::string::String;

use cranos_runtime::frame_pacer::{
    DEFAULT_REFRESH_MHZ, DisplayId, DisplaySpec, DragMotionCoalescer, FramePacer,
    FramePacerSelftestReport, GlassLodConfig, GlassLodController, PresentLatencyRing, run_selftest,
};
use cranos_runtime::kernel_policy_tail_hotpath::{
    FramePacerKernelView, write_frame_pacer_selftest_json, write_frame_pacer_status_json,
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

/// Returns mixed-refresh display cadence, glass-LOD tier, and rolling input-to-present latency
/// telemetry (`GET /desktop/pacer/status`).
pub fn status_json() -> String {
    let mut guard = PACER_STATE.lock();
    let st = guard.get_or_insert_with(FramePacerKernelState::new);
    let stats = st.telemetry.snapshot(&st.coalescer, &st.lod);
    let mut out = String::with_capacity(1024);
    write_frame_pacer_status_json(
        &mut out,
        &FramePacerKernelView {
            margin_us: st.pacer.margin_us(),
            glass_lod_tier: st.lod.current_tier().as_str(),
            ema_render_us: st.lod.ema_render_us(),
            stats,
            displays: st.pacer.displays(),
            last_selftest: st.last_selftest,
        },
    );
    out
}

/// Runs the deterministic mixed-refresh cadence, 1000 Hz drag coalescing, adaptive glass-LOD,
/// and `p99 < 50 ms` self-test (`POST /desktop/pacer/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    let mut out = String::with_capacity(384);
    write_frame_pacer_selftest_json(&mut out, &report);
    let mut guard = PACER_STATE.lock();
    let st = guard.get_or_insert_with(FramePacerKernelState::new);
    st.last_selftest = Some(report);
    out
}
