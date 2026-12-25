#![forbid(unsafe_code)]

//! Mixed-refresh multi-display vblank cadence pacer, high-frequency pointer/drag
//! coalescer, adaptive glass-LOD budget controller, and rolling input-to-present telemetry.

mod cadence;
mod coalescer;
mod glass_lod;
mod telemetry;

pub use cadence::{
    DEFAULT_REFRESH_MHZ, DEFAULT_VBLANK_MARGIN_US, DisplayCadence, DisplayError, DisplayId,
    DisplaySpec, FramePacer, MAX_PACED_DISPLAYS, PresentGrant, US_PER_SEC,
};
pub use coalescer::{
    DEFAULT_MAX_LOOKAHEAD_US, DEFAULT_STOP_DECAY_US, DragFrameSample, DragMotionCoalescer,
    PointerSample,
};
pub use glass_lod::{GlassLodConfig, GlassLodController, GlassLodTier};
pub use telemetry::{
    FramePacerSelftestReport, P99_INPUT_TO_PRESENT_BUDGET_US, PresentLatencyRing,
    PresentLatencyStats, TELEMETRY_WINDOW_FRAMES, run_selftest,
};
