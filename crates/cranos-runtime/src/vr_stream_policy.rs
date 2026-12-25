#![forbid(unsafe_code)]

//! CranVR multi-transport failover, link/encode recommended-settings auto-tuner,
//! 120 Hz adaptive bitrate & ASW reprojection pacer, playspace eye-height calibration
//! guard, and CRC32-authenticated `CRNVRS01` policy persistence.

mod adaptive;
mod calibration;
mod persistence;
mod transport;
mod tuner;

pub use adaptive::{
    AdaptiveStreamController, AdaptiveStreamState, MTP_WINDOW_FRAMES, ReprojectionMode,
    StreamFrameMetrics, TARGET_120HZ_MTP_US,
};
pub use calibration::{
    CalibrationError, CalibrationUpdateResult, MAX_FLOOR_OFFSET_MM, MAX_SEATED_EYE_MM,
    MAX_STANDING_EYE_MM, MIN_FLOOR_OFFSET_MM, MIN_SEATED_EYE_MM, MIN_STANDING_EYE_MM,
    PlayspaceMode, VrPlayspaceCalibration,
};
pub use persistence::{
    POLICY_MAGIC, POLICY_VERSION, POLICY_WIRE_BYTES, VrPersistedPolicy,
    VrStreamPolicySelftestReport, decode_policy, decode_policy_or_default, encode_policy,
    run_selftest,
};
pub use transport::{
    DEFAULT_DWELL_US, DEFAULT_STALE_TIMEOUT_US, LOSS_FAILOVER_PPM, MAX_TRANSPORTS, RTT_FAILOVER_US,
    TransportArbiter, TransportDecision, TransportHealth, TransportSwitchReason, VrTransportKind,
};
pub use tuner::{PolicyError, VrCodec, VrLinkProbe, VrRecommendedProfile, recommend_settings};
