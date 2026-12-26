#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{Display, Formatter};

use super::math::{
    DEFAULT_ARC_RADIUS_M, EyeHeightProfile, SpatialPose, SpatialVec3, curved_arc_pose,
};
use super::persistence::SavedPanelLayout;

/// Maximum simultaneously connected host sources aggregated in one VR workspace.
pub const MAX_SPATIAL_HOSTS: usize = 8;
/// Maximum total desktop and lifted-window panels in one VR workspace.
pub const MAX_SPATIAL_PANELS: usize = 32;
/// Maximum active panels owned by a single host source.
pub const MAX_PANELS_PER_HOST: usize = 16;

const DEFAULT_DESKTOP_CURVATURE_RAD: f32 = 0.25;
const DEFAULT_WINDOW_CURVATURE_RAD: f32 = 0.10;
const MIN_PANEL_WIDTH_M: f32 = 0.45;
const MAX_PANEL_WIDTH_M: f32 = 1.65;
const ARC_PANEL_GAP_M: f32 = 0.16;

pub(crate) fn valid_workspace_ident(raw: &str, max_bytes: usize) -> bool {
    !raw.is_empty()
        && raw.len() <= max_bytes
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':' | b'/'))
}

pub(crate) fn valid_title(raw: &str, max_bytes: usize) -> bool {
    !raw.is_empty() && raw.len() <= max_bytes && !raw.chars().any(char::is_control)
}

/// Opaque monotonic identifier for a connected host contributing spatial panels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpatialHostId(pub u64);

/// Opaque monotonic identifier for one spatial 3D panel inside [`VrSpatialWorkspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpatialPanelId(pub u64);

/// Transport medium linking a host source into the user's VR workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostTransport {
    /// Local CranOS bare-metal desktop and lifted container/native windows.
    LocalCranOs,
    /// Remote host streaming over Wi-Fi or wired LAN (e.g. CranOS-over-Wi-Fi).
    WifiLan,
    /// Tethered host streaming over USB CDC-NCM / direct cable (e.g. macOS over USB).
    UsbDirect,
}

impl HostTransport {
    /// Returns the lowercase wire label for this transport kind.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalCranOs => "local_cranos",
            Self::WifiLan => "wifi_lan",
            Self::UsbDirect => "usb_direct",
        }
    }

    /// Parses a lowercase transport identifier.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "local_cranos" => Some(Self::LocalCranOs),
            "wifi_lan" => Some(Self::WifiLan),
            "usb_direct" => Some(Self::UsbDirect),
            _ => None,
        }
    }
}

/// Metadata describing one host connected to [`VrSpatialWorkspace`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpatialHostInfo {
    /// Workspace-allocated monotonic host identifier.
    pub id: SpatialHostId,
    /// Stable host identifier preserved across reconnects and saved layouts.
    pub host_key: String,
    /// User-visible host display label.
    pub label: String,
    /// Transport carrying video/input for this host.
    pub transport: HostTransport,
    /// Whether this host currently holds an active transport session.
    pub connected: bool,
    /// Nominal pixel dimensions of this host's primary desktop surface.
    pub desktop_size_px: [u32; 2],
}

/// Provenance of a spatial panel rendered in the VR workspace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PanelSource {
    /// Primary full desktop framebuffer of its owning host.
    HostDesktop,
    /// Individual application or containerized window lifted out of its host desktop.
    LiftedWindow {
        /// Host-assigned window identifier.
        window_id: u32,
        /// Optional isolation container key when originating inside a sandboxed guest.
        container_key: Option<String>,
    },
}

/// Live spatial panel placed inside the user's 3D VR workspace.
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialPanel {
    /// Workspace-allocated panel identifier.
    pub id: SpatialPanelId,
    /// Owning connected host identifier.
    pub host_id: SpatialHostId,
    /// Stable per-host panel key (`"desktop"` or `"win:<id>"`) for persistence.
    pub panel_key: String,
    /// Display title shown above the panel or in workspace switcher.
    pub title: String,
    /// Desktop vs lifted-window provenance.
    pub source: PanelSource,
    /// Logical framebuffer pixel extent `[width, height]`.
    pub size_px: [u32; 2],
    /// Physical quad extents `[width_m, height_m]` at `scale == 1.0`.
    pub physical_size_m: [f32; 2],
    /// Current 3D pose, scale, and cylindrical curvature.
    pub pose: SpatialPose,
    /// Whether the panel is visible for rendering and raycasting.
    pub visible: bool,
    /// Whether this panel holds current spatial workspace focus.
    pub focused: bool,
    /// Monotonic revision bumped on placement, pose, or property edits.
    pub revision: u64,
}

/// Validation and lifecycle error returned by [`VrSpatialWorkspace`].
#[derive(Clone, Debug, PartialEq)]
pub enum WorkspaceError {
    /// Eye height is non-finite, floor-level (`< 0.50 m`), or above `2.50 m`.
    InvalidEyeHeight(f32),
    /// Pose fields are non-finite, out of bounds, or contain a degenerate quaternion.
    InvalidPose(&'static str),
    /// Panel pixel dimensions or curvature outside valid bounds.
    InvalidDimensions(&'static str),
    /// Identifier or title is empty, oversized, or contains control characters.
    InvalidIdentifier(&'static str),
    /// Connected host limit or panel quota exceeded.
    QuotaExceeded(&'static str),
    /// Referenced host does not exist or is disconnected.
    HostNotFound(SpatialHostId),
    /// Host is registered but currently disconnected.
    HostDisconnected(SpatialHostId),
    /// Referenced panel or lifted window does not exist.
    PanelNotFound(SpatialPanelId),
    /// Window is already lifted onto its own spatial panel.
    AlreadyLifted(SpatialPanelId),
    /// Persistence encoding, decoding, or CRC verification failure.
    InvalidPersistence(&'static str),
}

impl Display for WorkspaceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidEyeHeight(h) => write!(f, "invalid eye height {h:.2} m"),
            Self::InvalidPose(msg)
            | Self::InvalidDimensions(msg)
            | Self::InvalidIdentifier(msg)
            | Self::QuotaExceeded(msg)
            | Self::InvalidPersistence(msg) => write!(f, "{msg}"),
            Self::HostNotFound(id) => write!(f, "spatial host {} not found", id.0),
            Self::HostDisconnected(id) => write!(f, "spatial host {} is disconnected", id.0),
            Self::PanelNotFound(id) => write!(f, "spatial panel {} not found", id.0),
            Self::AlreadyLifted(id) => write!(f, "window already lifted as panel {}", id.0),
        }
    }
}

fn physical_size_from_px(
    size_px: [u32; 2],
    target_width_m: f32,
) -> Result<[f32; 2], WorkspaceError> {
    let [w, h] = size_px;
    if !(64..=7680).contains(&w) || !(64..=7680).contains(&h) {
        return Err(WorkspaceError::InvalidDimensions(
            "panel pixel dimensions out of 64..=7680",
        ));
    }
    let width = target_width_m.clamp(MIN_PANEL_WIDTH_M, MAX_PANEL_WIDTH_M);
    let aspect = h as f32 / w as f32;
    let height = (width * aspect).clamp(0.22, 1.40);
    Ok([width, height])
}

/// Multi-host spatial desktop workspace anchoring connected desktops and individually lifted
/// windows on non-overlapping ergonomic arcs centered at the user's calibrated eye height.
#[derive(Clone, Debug)]
pub struct VrSpatialWorkspace {
    next_host_id: u64,
    next_panel_id: u64,
    revision: u64,
    eye_profile: EyeHeightProfile,
    eye_height_m: f32,
    hosts: Vec<SpatialHostInfo>,
    panels: Vec<SpatialPanel>,
    saved_layouts: Vec<SavedPanelLayout>,
}

impl Default for VrSpatialWorkspace {
    fn default() -> Self {
        Self::new(EyeHeightProfile::Seated).expect("default seated eye height must be valid")
    }
}

impl VrSpatialWorkspace {
    /// Creates an empty spatial workspace calibrated to `eye_profile`.
    pub fn new(eye_profile: EyeHeightProfile) -> Result<Self, WorkspaceError> {
        let eye_height_m = eye_profile.meters()?;
        Ok(Self {
            next_host_id: 1,
            next_panel_id: 1,
            revision: 0,
            eye_profile,
            eye_height_m,
            hosts: Vec::new(),
            panels: Vec::new(),
            saved_layouts: Vec::new(),
        })
    }

    /// Current calibrated eye-height profile.
    pub const fn eye_profile(&self) -> EyeHeightProfile {
        self.eye_profile
    }

    /// Current validated vertical anchor height in meters (`0.50..=2.50`).
    pub const fn eye_height_m(&self) -> f32 {
        self.eye_height_m
    }

    /// Current workspace mutation revision.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Registered host entries across local, Wi-Fi, and USB transports.
    pub fn hosts(&self) -> &[SpatialHostInfo] {
        &self.hosts
    }

    /// Active spatial panels across all connected hosts.
    pub fn panels(&self) -> &[SpatialPanel] {
        &self.panels
    }

    /// Cached persistent layout overrides keyed by `(host_key, panel_key)`.
    pub fn saved_layouts(&self) -> &[SavedPanelLayout] {
        &self.saved_layouts
    }

    /// Looks up a host entry by [`SpatialHostId`].
    pub fn host(&self, host_id: SpatialHostId) -> Option<&SpatialHostInfo> {
        self.hosts.iter().find(|h| h.id == host_id)
    }

    /// Looks up a spatial panel by [`SpatialPanelId`].
    pub fn panel(&self, panel_id: SpatialPanelId) -> Option<&SpatialPanel> {
        self.panels.iter().find(|p| p.id == panel_id)
    }

    /// Returns the currently focused spatial panel, if any.
    pub fn focused_panel(&self) -> Option<&SpatialPanel> {
        self.panels.iter().find(|p| p.focused && p.visible)
    }

    fn bump_revision(&mut self) -> u64 {
        self.revision = self.revision.wrapping_add(1).max(1);
        self.revision
    }

    /// Updates eye height and shifts active panels vertically by the calibration delta so they
    /// remain anchored at comfortable eye level instead of sinking toward the floor.
    pub fn set_eye_height(&mut self, profile: EyeHeightProfile) -> Result<(), WorkspaceError> {
        let next = profile.meters()?;
        let delta = next - self.eye_height_m;
        self.eye_profile = profile;
        self.eye_height_m = next;
        for panel in &mut self.panels {
            panel.pose.position.y = (panel.pose.position.y + delta).clamp(0.35, 3.20);
        }
        self.bump_revision();
        Ok(())
    }

    fn saved_pose_for(&self, host_key: &str, panel_key: &str) -> Option<SpatialPose> {
        self.saved_layouts
            .iter()
            .find(|s| s.host_key == host_key && s.panel_key == panel_key)
            .map(|s| s.pose)
    }

    fn upsert_saved_layout_borrowed(
        saved_layouts: &mut Vec<SavedPanelLayout>,
        host_key: &str,
        panel_key: &str,
        pose: SpatialPose,
    ) {
        if let Some(existing) = saved_layouts
            .iter_mut()
            .find(|s| s.host_key == host_key && s.panel_key == panel_key)
        {
            existing.pose = pose;
        } else if saved_layouts.len() < super::persistence::MAX_SAVED_PANELS {
            saved_layouts.push(SavedPanelLayout {
                host_key: String::from(host_key),
                panel_key: String::from(panel_key),
                pose,
            });
        }
    }

    fn set_focused_internal(&mut self, target_id: Option<SpatialPanelId>) {
        for p in &mut self.panels {
            p.focused = Some(p.id) == target_id;
        }
    }

    fn next_arc_pose(&self, phys_w: f32, curvature_rad: f32) -> SpatialPose {
        let half_w = 0.5 * phys_w;
        // Precompute visible panel arc intervals once per shelf (<=32 panels) instead of calling
        // sqrtf/atan2f inside the candidate angle loop (~180x fewer trig operations).
        let mut occupied = [(0.0f32, 0.0f32); MAX_SPATIAL_PANELS];
        for &(radius, y_off) in &[(DEFAULT_ARC_RADIUS_M, 0.0f32), (2.30, 0.58)] {
            let mut occ_len = 0usize;
            for existing in &self.panels {
                if !existing.visible {
                    continue;
                }
                if (existing.pose.position.y - (self.eye_height_m + y_off)).abs() > 0.35 {
                    continue;
                }
                let ex = existing.pose.position.x;
                let ez = existing.pose.position.z;
                let er = libm::sqrtf(ex * ex + ez * ez);
                if (er - radius).abs() > 0.35 {
                    continue;
                }
                let e_theta = libm::atan2f(ex, -ez);
                let e_half = (0.5 * existing.physical_size_m[0] * existing.pose.scale
                    + 0.5 * ARC_PANEL_GAP_M)
                    / radius;
                occupied[occ_len] = (e_theta - e_half, e_theta + e_half);
                occ_len += 1;
            }

            let half_span = (half_w + 0.5 * ARC_PANEL_GAP_M) / radius;
            let step = 0.05f32;
            let max_steps = (2.35 / step) as i32;
            let mut k = 0i32;
            while k <= max_steps {
                let angles = if k == 0 {
                    [0.0, 0.0]
                } else {
                    [k as f32 * step, -(k as f32) * step]
                };
                let limit = if k == 0 { 1 } else { 2 };
                for &theta in &angles[..limit] {
                    let c_min = theta - half_span;
                    let c_max = theta + half_span;
                    let overlaps = occupied[..occ_len]
                        .iter()
                        .any(|&(e_min, e_max)| !(c_max <= e_min || c_min >= e_max));
                    if !overlaps {
                        return curved_arc_pose(
                            theta,
                            radius,
                            self.eye_height_m,
                            y_off,
                            curvature_rad,
                        );
                    }
                }
                k += 1;
            }
        }
        curved_arc_pose(
            0.0,
            DEFAULT_ARC_RADIUS_M,
            self.eye_height_m,
            0.40,
            curvature_rad,
        )
    }

    /// Registers or reconnects a host source and ensures its primary desktop panel is placed
    /// without overlapping existing hosts or lifted windows.
    pub fn register_host(
        &mut self,
        host_key: impl Into<String>,
        label: impl Into<String>,
        transport: HostTransport,
        desktop_size_px: [u32; 2],
    ) -> Result<SpatialHostId, WorkspaceError> {
        let host_key = host_key.into();
        let label = label.into();
        if !valid_workspace_ident(&host_key, 64) {
            return Err(WorkspaceError::InvalidIdentifier(
                "invalid spatial host_key",
            ));
        }
        if !valid_title(&label, 96) {
            return Err(WorkspaceError::InvalidIdentifier(
                "invalid spatial host label",
            ));
        }
        let phys = physical_size_from_px(desktop_size_px, 1.50)?;

        let (host_id, is_new_host, host_idx) =
            if let Some(pos) = self.hosts.iter().position(|h| h.host_key == host_key) {
                let existing = &mut self.hosts[pos];
                existing.label.clear();
                existing.label.push_str(&label);
                existing.transport = transport;
                existing.connected = true;
                existing.desktop_size_px = desktop_size_px;
                (existing.id, false, pos)
            } else {
                let connected_count = self.hosts.iter().filter(|h| h.connected).count();
                if connected_count >= MAX_SPATIAL_HOSTS {
                    return Err(WorkspaceError::QuotaExceeded(
                        "maximum spatial hosts connected",
                    ));
                }
                if self.hosts.len() >= MAX_SPATIAL_HOSTS
                    && let Some(stale_idx) = self.hosts.iter().position(|h| !h.connected)
                {
                    self.hosts.remove(stale_idx);
                }
                let id = SpatialHostId(self.next_host_id);
                self.next_host_id = self.next_host_id.wrapping_add(1).max(1);
                let pos = self.hosts.len();
                self.hosts.push(SpatialHostInfo {
                    id,
                    host_key,
                    label,
                    transport,
                    connected: true,
                    desktop_size_px,
                });
                (id, true, pos)
            };

        let existing_desktop_pos = self
            .panels
            .iter()
            .position(|p| p.host_id == host_id && matches!(p.source, PanelSource::HostDesktop));
        if let Some(dpos) = existing_desktop_pos {
            let new_title = self.hosts[host_idx].label.as_str();
            let p = &mut self.panels[dpos];
            p.title.clear();
            p.title.push_str(new_title);
            p.size_px = desktop_size_px;
            p.physical_size_m = phys;
            p.visible = true;
            self.bump_revision();
        } else {
            if self.panels.len() >= MAX_SPATIAL_PANELS {
                if is_new_host {
                    self.hosts.pop();
                }
                return Err(WorkspaceError::QuotaExceeded(
                    "global spatial panel limit reached",
                ));
            }
            let pose = self
                .saved_pose_for(&self.hosts[host_idx].host_key, "desktop")
                .unwrap_or_else(|| self.next_arc_pose(phys[0], DEFAULT_DESKTOP_CURVATURE_RAD));
            let pid = SpatialPanelId(self.next_panel_id);
            self.next_panel_id = self.next_panel_id.wrapping_add(1).max(1);
            let rev = self.bump_revision();
            let focus_this = self.focused_panel().is_none();
            let title = self.hosts[host_idx].label.clone();
            self.panels.push(SpatialPanel {
                id: pid,
                host_id,
                panel_key: String::from("desktop"),
                title,
                source: PanelSource::HostDesktop,
                size_px: desktop_size_px,
                physical_size_m: phys,
                pose,
                visible: true,
                focused: focus_this,
                revision: rev,
            });
        }

        Ok(host_id)
    }

    /// Lifts an individual native or containerized window onto its own independent 3D spatial panel.
    pub fn lift_window(
        &mut self,
        host_id: SpatialHostId,
        window_id: u32,
        container_key: Option<String>,
        title: impl Into<String>,
        size_px: [u32; 2],
    ) -> Result<SpatialPanelId, WorkspaceError> {
        if window_id == 0 {
            return Err(WorkspaceError::InvalidIdentifier(
                "window_id must be non-zero",
            ));
        }
        let title = title.into();
        if !valid_title(&title, 128) {
            return Err(WorkspaceError::InvalidIdentifier(
                "invalid lifted window title",
            ));
        }
        if let Some(ref ckey) = container_key
            && !valid_workspace_ident(ckey, 64)
        {
            return Err(WorkspaceError::InvalidIdentifier("invalid container_key"));
        }
        let Some(host_idx) = self.hosts.iter().position(|h| h.id == host_id) else {
            return Err(WorkspaceError::HostNotFound(host_id));
        };
        if !self.hosts[host_idx].connected {
            return Err(WorkspaceError::HostDisconnected(host_id));
        }

        if let Some(existing) = self.panels.iter().find(|p| {
            p.host_id == host_id
                && matches!(p.source, PanelSource::LiftedWindow { window_id: w, .. } if w == window_id)
        }) {
            return Err(WorkspaceError::AlreadyLifted(existing.id));
        }

        let host_panel_count = self.panels.iter().filter(|p| p.host_id == host_id).count();
        if host_panel_count >= MAX_PANELS_PER_HOST {
            return Err(WorkspaceError::QuotaExceeded(
                "per-host spatial panel limit reached",
            ));
        }
        if self.panels.len() >= MAX_SPATIAL_PANELS {
            return Err(WorkspaceError::QuotaExceeded(
                "global spatial panel limit reached",
            ));
        }

        let scale_w = ((size_px[0] as f32) / 1400.0).clamp(0.55, 1.35);
        let phys = physical_size_from_px(size_px, scale_w)?;
        let mut key_buf = [0u8; 16];
        let panel_key_str = format_win_panel_key_buf(window_id, &mut key_buf);
        let pose = self
            .saved_pose_for(&self.hosts[host_idx].host_key, panel_key_str)
            .unwrap_or_else(|| self.next_arc_pose(phys[0], DEFAULT_WINDOW_CURVATURE_RAD));
        let panel_key = String::from(panel_key_str);

        let pid = SpatialPanelId(self.next_panel_id);
        self.next_panel_id = self.next_panel_id.wrapping_add(1).max(1);
        let rev = self.bump_revision();
        self.panels.push(SpatialPanel {
            id: pid,
            host_id,
            panel_key,
            title,
            source: PanelSource::LiftedWindow {
                window_id,
                container_key,
            },
            size_px,
            physical_size_m: phys,
            pose,
            visible: true,
            focused: false,
            revision: rev,
        });
        self.set_focused_internal(Some(pid));
        Ok(pid)
    }

    /// Docks (removes) a lifted window panel by `(host_id, window_id)` back to its host desktop.
    pub fn dock_window(
        &mut self,
        host_id: SpatialHostId,
        window_id: u32,
    ) -> Result<SpatialPanelId, WorkspaceError> {
        let Some(pos) = self.panels.iter().position(|p| {
            p.host_id == host_id
                && matches!(p.source, PanelSource::LiftedWindow { window_id: w, .. } if w == window_id)
        }) else {
            return Err(WorkspaceError::PanelNotFound(SpatialPanelId(0)));
        };
        let removed = self.panels.remove(pos);
        if removed.focused {
            let fallback = self
                .panels
                .iter()
                .find(|p| p.host_id == host_id && p.visible)
                .or_else(|| self.panels.iter().find(|p| p.visible))
                .map(|p| p.id);
            self.set_focused_internal(fallback);
        }
        self.bump_revision();
        Ok(removed.id)
    }

    /// Docks (removes) a lifted window panel by its [`SpatialPanelId`].
    pub fn dock_panel(&mut self, panel_id: SpatialPanelId) -> Result<(), WorkspaceError> {
        let Some(pos) = self.panels.iter().position(|p| p.id == panel_id) else {
            return Err(WorkspaceError::PanelNotFound(panel_id));
        };
        if matches!(self.panels[pos].source, PanelSource::HostDesktop) {
            return Err(WorkspaceError::InvalidIdentifier(
                "primary host desktop panel cannot be docked as a window",
            ));
        }
        let host_id = self.panels[pos].host_id;
        let was_focused = self.panels[pos].focused;
        self.panels.remove(pos);
        if was_focused {
            let fallback = self
                .panels
                .iter()
                .find(|p| p.host_id == host_id && p.visible)
                .or_else(|| self.panels.iter().find(|p| p.visible))
                .map(|p| p.id);
            self.set_focused_internal(fallback);
        }
        self.bump_revision();
        Ok(())
    }

    /// Reclaims a closed lifted window cleanly (`false` if not lifted).
    pub fn reclaim_window(&mut self, host_id: SpatialHostId, window_id: u32) -> bool {
        self.dock_window(host_id, window_id).is_ok()
    }

    /// Moves or resizes a spatial panel to a validated [`SpatialPose`] and records it for persistence
    /// with zero heap allocations once the panel already has a layout slot.
    pub fn reposition_panel(
        &mut self,
        panel_id: SpatialPanelId,
        pose: SpatialPose,
    ) -> Result<(), WorkspaceError> {
        let validated = pose.validated()?;
        let Some(pos) = self.panels.iter().position(|p| p.id == panel_id) else {
            return Err(WorkspaceError::PanelNotFound(panel_id));
        };
        let rev = self.bump_revision();
        self.panels[pos].pose = validated;
        self.panels[pos].revision = rev;
        let host_id = self.panels[pos].host_id;
        if let Some(host_idx) = self.hosts.iter().position(|h| h.id == host_id) {
            let host_key = self.hosts[host_idx].host_key.as_str();
            let panel_key = self.panels[pos].panel_key.as_str();
            Self::upsert_saved_layout_borrowed(
                &mut self.saved_layouts,
                host_key,
                panel_key,
                validated,
            );
        }
        Ok(())
    }

    /// Updates horizontal cylindrical curvature (`0.0..=1.5` rad) of an existing spatial panel.
    pub fn set_panel_curvature(
        &mut self,
        panel_id: SpatialPanelId,
        curvature_rad: f32,
    ) -> Result<(), WorkspaceError> {
        let Some(panel) = self.panel(panel_id) else {
            return Err(WorkspaceError::PanelNotFound(panel_id));
        };
        let mut next = panel.pose;
        next.curvature_rad = curvature_rad;
        self.reposition_panel(panel_id, next)
    }

    /// Sets spatial focus explicitly to `panel_id`.
    pub fn focus_panel(&mut self, panel_id: SpatialPanelId) -> Result<(), WorkspaceError> {
        if !self.panels.iter().any(|p| p.id == panel_id && p.visible) {
            return Err(WorkspaceError::PanelNotFound(panel_id));
        }
        self.set_focused_internal(Some(panel_id));
        self.bump_revision();
        Ok(())
    }

    /// Disconnects `host_id` and removes ONLY that host's live panels while preserving saved poses
    /// and leaving every other connected host's panels untouched. Returns removed panel count.
    pub fn on_host_disconnected(&mut self, host_id: SpatialHostId) -> usize {
        if let Some(host) = self.hosts.iter_mut().find(|h| h.id == host_id) {
            host.connected = false;
        }
        let had_focus = self
            .panels
            .iter()
            .any(|p| p.host_id == host_id && p.focused);
        let before = self.panels.len();
        self.panels.retain(|p| p.host_id != host_id);
        let removed = before - self.panels.len();
        if had_focus {
            let next_focus = self.panels.iter().find(|p| p.visible).map(|p| p.id);
            self.set_focused_internal(next_focus);
        }
        if removed > 0 {
            self.bump_revision();
        }
        removed
    }

    pub(crate) fn apply_imported_layout(
        &mut self,
        eye_profile: EyeHeightProfile,
        entries: Vec<SavedPanelLayout>,
    ) {
        self.eye_profile = eye_profile;
        if let Ok(m) = eye_profile.meters() {
            self.eye_height_m = m;
        }
        self.saved_layouts = entries;
        for panel in &mut self.panels {
            if let Some(host_key) = self
                .hosts
                .iter()
                .find(|h| h.id == panel.host_id)
                .map(|h| h.host_key.as_str())
                && let Some(saved) = self
                    .saved_layouts
                    .iter()
                    .find(|s| s.host_key == host_key && s.panel_key == panel.panel_key)
            {
                panel.pose = saved.pose;
            }
        }
        self.bump_revision();
    }

    /// Raycasts `ray` against every visible spatial panel and returns the nearest front-facing hit
    /// `(host_id, panel_id, depth_m, u, v)`.
    pub fn raycast_nearest(
        &self,
        origin: SpatialVec3,
        direction: SpatialVec3,
        max_dist_m: f32,
    ) -> Option<(SpatialHostId, SpatialPanelId, f32, f32, f32)> {
        let mut best: Option<(SpatialHostId, SpatialPanelId, f32, f32, f32)> = None;
        for panel in &self.panels {
            if !panel.visible {
                continue;
            }
            if let Some((t, u, v)) = super::math::raycast_quad_or_curved(
                panel.pose,
                panel.physical_size_m,
                origin,
                direction,
                max_dist_m,
            ) && best.is_none_or(|(_, _, bt, _, _)| t < bt)
            {
                best = Some((panel.host_id, panel.id, t, u, v));
            }
        }
        best
    }
}

fn format_win_panel_key_buf(window_id: u32, buf: &mut [u8; 16]) -> &str {
    buf[..4].copy_from_slice(b"win:");
    let mut digits = [0u8; 10];
    let mut n = window_id;
    let mut d = 0usize;
    loop {
        digits[d] = b'0' + (n % 10) as u8;
        d += 1;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    for i in 0..d {
        buf[4 + i] = digits[d - 1 - i];
    }
    core::str::from_utf8(&buf[..4 + d]).unwrap_or("win:0")
}
