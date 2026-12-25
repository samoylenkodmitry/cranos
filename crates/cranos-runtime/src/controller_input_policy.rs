#![forbid(unsafe_code)]

//! Gamepad and Quest VR controller calibration, anti-drift radial/axial deadzones with
//! monotonic integer curves, single-dominant-hand VR desktop pointer arbitration, stuck-safe
//! haptics governor, and CRC32-authenticated `CRNCTL01` policy persistence.

mod calibration;
mod haptics;
mod persistence;
mod policy;
mod vr_pointer;

pub use calibration::{
    AppControlProfile, AppId, ButtonId, ButtonRemapTable, ControllerError, ControllerKind,
    MAX_APP_PROFILES, MAX_BUTTONS, ResponseCurve, StickCalibration,
};
pub use haptics::{HapticsCommand, HapticsSafetyConfig, HapticsSafetyState};
pub use persistence::{
    CONTROLLER_POLICY_MAGIC, CONTROLLER_POLICY_VERSION, CONTROLLER_POLICY_WIRE_BYTES,
    ControllerInputPersistedPolicy, ControllerInputSelftestReport, decode_controller_policy,
    decode_controller_policy_or_default, encode_controller_policy, run_selftest,
};
pub use policy::{
    ControllerFrameInput, ControllerFrameOutput, ControllerInputEngine, MAX_CONTROLLERS,
};
pub use vr_pointer::{
    DEFAULT_HANDOFF_DWELL_MS, HandPreference, HandSide, VrControllerAim, VrPointerArbitrator,
    VrPointerOutput,
};
