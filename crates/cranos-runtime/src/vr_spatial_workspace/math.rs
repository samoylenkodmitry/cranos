use alloc::fmt::{Display, Formatter};
use alloc::string::String;
use core::fmt::Write as _;

use super::workspace::WorkspaceError;

/// Default horizontal arc distance in meters from the user's eye origin.
pub const DEFAULT_ARC_RADIUS_M: f32 = 2.0;
/// Minimum allowed eye height in meters (never collapses panels onto the room floor).
pub const MIN_EYE_HEIGHT_M: f32 = 0.50;
/// Maximum allowed eye height in meters.
pub const MAX_EYE_HEIGHT_M: f32 = 2.50;
/// Ergonomic seated desktop workspace eye height in meters.
pub const SEATED_EYE_HEIGHT_M: f32 = 1.20;
/// Ergonomic standing desktop workspace eye height in meters.
pub const STANDING_EYE_HEIGHT_M: f32 = 1.60;

/// Minimum allowed panel scale factor.
pub const MIN_PANEL_SCALE: f32 = 0.25;
/// Maximum allowed panel scale factor.
pub const MAX_PANEL_SCALE: f32 = 4.0;
/// Maximum allowed horizontal cylindrical panel curvature in radians.
pub const MAX_PANEL_CURVATURE_RAD: f32 = 1.5;

/// User eye-height anchor profile keeping workspace panels at eye level, never on the floor.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum EyeHeightProfile {
    /// Standard seated posture (`1.20 m`).
    #[default]
    Seated,
    /// Standard standing posture (`1.60 m`).
    Standing,
    /// Custom calibrated eye height in meters (`0.50..=2.50`).
    Custom(f32),
}

impl EyeHeightProfile {
    /// Validates the profile and returns its finite height in meters.
    pub fn meters(self) -> Result<f32, WorkspaceError> {
        let h = match self {
            Self::Seated => SEATED_EYE_HEIGHT_M,
            Self::Standing => STANDING_EYE_HEIGHT_M,
            Self::Custom(v) => v,
        };
        if !h.is_finite() || !(MIN_EYE_HEIGHT_M..=MAX_EYE_HEIGHT_M).contains(&h) {
            return Err(WorkspaceError::InvalidEyeHeight(h));
        }
        Ok(h)
    }

    /// Returns a compact wire identifier string (`"seated"`, `"standing"`, or `"custom"`).
    pub const fn kind_str(self) -> &'static str {
        match self {
            Self::Seated => "seated",
            Self::Standing => "standing",
            Self::Custom(_) => "custom",
        }
    }
}

/// 3D right-handed spatial vector (`+X` right, `+Y` up, `-Z` forward), in meters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialVec3 {
    /// X coordinate in meters.
    pub x: f32,
    /// Y coordinate in meters.
    pub y: f32,
    /// Z coordinate in meters.
    pub z: f32,
}

impl SpatialVec3 {
    /// Zero vector `(0, 0, 0)`.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// Constructs a 3D vector from `[x, y, z]`.
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Returns `true` when all three components are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Uniform scalar product `self * s`.
    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }

    /// Dot product `self · rhs`.
    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    /// Cross product `self × rhs`.
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    /// Squared Euclidean length.
    #[inline]
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    /// Euclidean length in meters.
    #[inline]
    pub fn length(self) -> f32 {
        libm::sqrtf(self.length_squared())
    }

    /// Returns unit-length vector, or `None` when finite non-zero normalization is impossible.
    #[inline]
    pub fn normalized(self) -> Option<Self> {
        if !self.is_finite() {
            return None;
        }
        let len_sq = self.length_squared();
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return None;
        }
        let inv = 1.0 / libm::sqrtf(len_sq);
        Some(self.scale(inv))
    }
}

impl core::ops::Add for SpatialVec3 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}

impl core::ops::Sub for SpatialVec3 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}

/// Unit quaternion representing panel or controller orientation in room space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialQuat {
    /// Vector X component.
    pub x: f32,
    /// Vector Y component.
    pub y: f32,
    /// Vector Z component.
    pub z: f32,
    /// Scalar W component.
    pub w: f32,
}

impl Default for SpatialQuat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl SpatialQuat {
    /// Identity orientation (`+X` right, `+Y` up, `+Z` toward viewer).
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    /// Constructs a quaternion from `(x, y, z, w)`.
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Returns `true` when all four components are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
    }

    /// Unit yaw rotation around the room `+Y` axis in radians.
    #[inline]
    pub fn from_yaw(yaw_rad: f32) -> Self {
        let half = 0.5 * yaw_rad;
        Self {
            x: 0.0,
            y: libm::sinf(half),
            z: 0.0,
            w: libm::cosf(half),
        }
    }

    /// Validates finiteness and non-degeneracy (`|q| > 1e-6`), returning the unit quaternion.
    #[inline]
    pub fn normalized_strict(self) -> Result<Self, WorkspaceError> {
        if !self.is_finite() {
            return Err(WorkspaceError::InvalidPose("non-finite quaternion"));
        }
        let len_sq = self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w;
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return Err(WorkspaceError::InvalidPose(
                "degenerate zero-norm quaternion",
            ));
        }
        let inv = 1.0 / libm::sqrtf(len_sq);
        Ok(Self {
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
            w: self.w * inv,
        })
    }

    /// Returns the conjugate (inverse for unit quaternions).
    #[inline]
    pub const fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    /// Rotates a 3D vector by this unit quaternion.
    #[inline]
    pub fn rotate(self, v: SpatialVec3) -> SpatialVec3 {
        let qv = SpatialVec3::new(self.x, self.y, self.z);
        let t = qv.cross(v).scale(2.0);
        v + t.scale(self.w) + qv.cross(t)
    }

    /// Orients a panel located at `panel_pos` to horizontally face `viewer_pos`.
    #[inline]
    pub fn face_viewer_yaw(panel_pos: SpatialVec3, viewer_pos: SpatialVec3) -> Self {
        let dx = viewer_pos.x - panel_pos.x;
        let dz = viewer_pos.z - panel_pos.z;
        if dx * dx + dz * dz <= 1e-8 {
            return Self::IDENTITY;
        }
        Self::from_yaw(libm::atan2f(dx, dz))
    }
}

/// Complete 3D pose, scale, and curvature of one panel inside the VR workspace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialPose {
    /// World-space center of the panel in meters.
    pub position: SpatialVec3,
    /// Panel orientation (`+Z` local faces the viewer).
    pub orientation: SpatialQuat,
    /// Uniform size multiplier (`0.25..=4.0`).
    pub scale: f32,
    /// Cylindrical horizontal curve angle across panel width (`0.0..=1.5` rad; `0.0` = flat).
    pub curvature_rad: f32,
}

impl SpatialPose {
    /// Validates and normalizes `self` fail-closed against NaN, Inf, degenerate quaternions,
    /// out-of-bounds positions, or invalid scale/curvature.
    pub fn validated(mut self) -> Result<Self, WorkspaceError> {
        if !self.position.is_finite() {
            return Err(WorkspaceError::InvalidPose("non-finite panel position"));
        }
        if self.position.x.abs() > 12.0
            || self.position.z.abs() > 12.0
            || self.position.y < -0.5
            || self.position.y > 4.0
        {
            return Err(WorkspaceError::InvalidPose(
                "panel position outside workspace bounds",
            ));
        }
        self.orientation = self.orientation.normalized_strict()?;
        if !self.scale.is_finite() || !(MIN_PANEL_SCALE..=MAX_PANEL_SCALE).contains(&self.scale) {
            return Err(WorkspaceError::InvalidPose("panel scale out of bounds"));
        }
        if !self.curvature_rad.is_finite()
            || !(0.0..=MAX_PANEL_CURVATURE_RAD).contains(&self.curvature_rad)
        {
            return Err(WorkspaceError::InvalidPose("panel curvature out of bounds"));
        }
        Ok(self)
    }

    /// Formats this pose into `out` (matching [`Display`] byte-for-byte) with zero heap
    /// allocations once `out` has capacity.
    pub fn write_display_into(&self, out: &mut String) {
        out.clear();
        let _ = write!(out, "{self}");
    }
}

impl Display for SpatialPose {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "pos=({:.3},{:.3},{:.3}) scale={:.2} curv={:.2}",
            self.position.x, self.position.y, self.position.z, self.scale, self.curvature_rad
        )
    }
}

/// Computes an ergonomic curved-arc [`SpatialPose`] at azimuth `theta_rad` (positive to user's
/// right) around `(0, eye_height_m, 0)` facing directly back toward the user.
pub fn curved_arc_pose(
    theta_rad: f32,
    radius_m: f32,
    eye_height_m: f32,
    y_offset_m: f32,
    curvature_rad: f32,
) -> SpatialPose {
    let x = radius_m * libm::sinf(theta_rad);
    let z = -radius_m * libm::cosf(theta_rad);
    SpatialPose {
        position: SpatialVec3::new(x, eye_height_m + y_offset_m, z),
        orientation: SpatialQuat::from_yaw(-theta_rad),
        scale: 1.0,
        curvature_rad,
    }
}

pub(crate) fn raycast_quad_or_curved(
    pose: SpatialPose,
    physical_size_m: [f32; 2],
    ray_origin: SpatialVec3,
    ray_dir: SpatialVec3,
    max_dist_m: f32,
) -> Option<(f32, f32, f32)> {
    let rd_world = ray_dir.normalized()?;
    if !ray_origin.is_finite() {
        return None;
    }
    let width = physical_size_m[0] * pose.scale;
    let height = physical_size_m[1] * pose.scale;
    if !width.is_finite() || !height.is_finite() || width <= 1e-4 || height <= 1e-4 {
        return None;
    }

    let inv_q = pose.orientation.conjugate();
    let ro = inv_q.rotate(ray_origin - pose.position);
    let rd = inv_q.rotate(rd_world);

    if pose.curvature_rad <= 1e-4 {
        if rd.z >= -1e-6 {
            return None;
        }
        let t = -ro.z / rd.z;
        if !(0.01..=max_dist_m).contains(&t) {
            return None;
        }
        let lx = ro.x + t * rd.x;
        let ly = ro.y + t * rd.y;
        let half_w = 0.5 * width;
        let half_h = 0.5 * height;
        if lx < -half_w || lx > half_w || ly < -half_h || ly > half_h {
            return None;
        }
        let u = (0.5 + lx / width).clamp(0.0, 1.0);
        let v = (0.5 - ly / height).clamp(0.0, 1.0);
        return Some((t, u, v));
    }

    let r_cyl = width / pose.curvature_rad;
    let dz0 = ro.z - r_cyl;
    let a = rd.x * rd.x + rd.z * rd.z;
    if a <= 1e-10 {
        return None;
    }
    let b = 2.0 * (ro.x * rd.x + dz0 * rd.z);
    let c = ro.x * ro.x + dz0 * dz0 - r_cyl * r_cyl;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 || !disc.is_finite() {
        return None;
    }
    let sqrt_d = libm::sqrtf(disc);
    let inv_2a = 0.5 / a;
    let candidates = [(-b - sqrt_d) * inv_2a, (-b + sqrt_d) * inv_2a];
    let half_curv = 0.5 * pose.curvature_rad;
    let half_h = 0.5 * height;

    let mut best: Option<(f32, f32, f32)> = None;
    for t in candidates {
        if !(0.01..=max_dist_m).contains(&t) {
            continue;
        }
        // Reject vertical misses before evaluating radial dot and transcendental `atan2f`.
        let hy = ro.y + t * rd.y;
        if hy < -half_h || hy > half_h {
            continue;
        }
        let hx = ro.x + t * rd.x;
        let hz = ro.z + t * rd.z;
        // Ray must approach the concave viewer-facing interior wall from inside the cylinder.
        let radial_dot = hx * rd.x + (hz - r_cyl) * rd.z;
        if radial_dot <= 1e-6 {
            continue;
        }
        let theta = libm::atan2f(hx, r_cyl - hz);
        if theta < -half_curv || theta > half_curv {
            continue;
        }
        let u = (0.5 + theta / pose.curvature_rad).clamp(0.0, 1.0);
        let v = (0.5 - hy / height).clamp(0.0, 1.0);
        // `candidates` is ordered `t0 <= t1` since `a > 0` and `sqrt_d >= 0`, so the first
        // valid intersection is guaranteed to be the nearest.
        best = Some((t, u, v));
        break;
    }
    best
}
