#![forbid(unsafe_code)]

//! Multi-host VR spatial workspace, window lift-out lifecycle, ergonomic eye-height
//! placement, CRC32-authenticated layout persistence, and dual-controller pointer arbitration.

mod math;
mod persistence;
mod pointer;
mod workspace;

pub use math::{
    DEFAULT_ARC_RADIUS_M, EyeHeightProfile, MAX_EYE_HEIGHT_M, MIN_EYE_HEIGHT_M,
    SEATED_EYE_HEIGHT_M, STANDING_EYE_HEIGHT_M, SpatialPose, SpatialQuat, SpatialVec3,
    curved_arc_pose,
};
pub use persistence::{
    LAYOUT_STORE_MAGIC, MAX_SAVED_PANELS, SavedPanelLayout, WorkspaceLayoutSnapshot, decode_layout,
    encode_layout,
};
pub use pointer::{
    ControllerHand, ControllerRay, DualControllerArbiter, MAX_RAY_DIST_M, SpatialPointerEvent,
    SpatialPointerOutput, SpatialPointerRelease,
};
pub use workspace::{
    HostTransport, MAX_PANELS_PER_HOST, MAX_SPATIAL_HOSTS, MAX_SPATIAL_PANELS, PanelSource,
    SpatialHostId, SpatialHostInfo, SpatialPanel, SpatialPanelId, VrSpatialWorkspace,
    WorkspaceError,
};
