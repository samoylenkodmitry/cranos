use super::math::{SpatialPose, SpatialQuat, SpatialVec3};
use super::workspace::{SpatialHostId, SpatialPanelId, VrSpatialWorkspace};

/// Maximum pointer raycast distance in meters.
pub const MAX_RAY_DIST_M: f32 = 20.0;

/// Controller hand side tracked by [`DualControllerArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerHand {
    /// Left OpenXR controller or hand pointer.
    Left,
    /// Right OpenXR controller or hand pointer.
    Right,
}

impl ControllerHand {
    /// Returns the opposite controller hand.
    pub const fn other(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }

    /// Lowercase wire identifier (`"left"` or `"right"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }
}

/// Raw per-frame controller aim ray and button input sampled from OpenXR / hand tracking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControllerRay {
    /// Whether this controller's aim pose is actively tracked on this frame.
    pub tracked: bool,
    /// World-space aim ray origin in meters.
    pub origin: SpatialVec3,
    /// Aim ray direction vector in world space.
    pub direction: SpatialVec3,
    /// Analog/digital primary trigger depressed state.
    pub trigger_pressed: bool,
    /// Side grip button depressed state for 3D panel grab-repositioning.
    pub grip_pressed: bool,
    /// Explicit primary pointer button state.
    pub primary_click: bool,
    /// Secondary (context menu) pointer button state.
    pub secondary_click: bool,
    /// Vertical thumbstick scroll rate (`-1.0..=1.0` or wheel ticks).
    pub scroll_y: f32,
}

impl Default for ControllerRay {
    fn default() -> Self {
        Self {
            tracked: false,
            origin: SpatialVec3::ZERO,
            direction: SpatialVec3::new(0.0, 0.0, -1.0),
            trigger_pressed: false,
            grip_pressed: false,
            primary_click: false,
            secondary_click: false,
            scroll_y: 0.0,
        }
    }
}

impl ControllerRay {
    fn is_primary_down(self) -> bool {
        self.trigger_pressed || self.primary_click
    }

    fn button_mask(self) -> u8 {
        let mut mask = 0u8;
        if self.is_primary_down() {
            mask |= 1 << 0;
        }
        if self.secondary_click {
            mask |= 1 << 1;
        }
        mask
    }
}

/// Routed pointer event delivered strictly to the intersected panel's owning host.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialPointerEvent {
    /// Owning host of the targeted panel.
    pub host_id: SpatialHostId,
    /// Targeted panel identifier.
    pub panel_id: SpatialPanelId,
    /// Hand currently holding single active cursor control.
    pub hand: ControllerHand,
    /// Normalized horizontal panel coordinate in `[0.0, 1.0]` (`0` = left edge).
    pub u: f32,
    /// Normalized vertical panel coordinate in `[0.0, 1.0]` (`0` = top edge).
    pub v: f32,
    /// Distance in meters from controller ray origin to intersection point.
    pub depth_m: f32,
    /// Active button bitmask (`bit 0` = primary/trigger, `bit 1` = secondary).
    pub buttons: u8,
    /// Finite scroll value (`0.0` when non-finite input supplied).
    pub scroll_y: f32,
}

/// Leave / button-release notification emitted when focus transfers off a panel or ray drops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialPointerRelease {
    /// Owning host of the vacated panel.
    pub host_id: SpatialHostId,
    /// Vacated panel identifier.
    pub panel_id: SpatialPanelId,
}

/// Combined single-cursor pointer update produced per frame by [`DualControllerArbiter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialPointerOutput {
    /// Currently dominant pointer hand (`Left` or `Right`).
    pub active_hand: ControllerHand,
    /// Intersected panel hit under the active pointer, if any.
    pub hovered_panel: Option<(SpatialHostId, SpatialPanelId)>,
    /// Pointer event routed to the hovered panel, if hit on this frame.
    pub event: Option<SpatialPointerEvent>,
    /// Previous panel to notify of pointer leave / button-up when target changed.
    pub release: Option<SpatialPointerRelease>,
    /// Currently grip-dragged panel identifier, if grabbing.
    pub grabbed_panel: Option<SpatialPanelId>,
}

#[derive(Clone, Copy, Debug)]
struct GrabState {
    hand: ControllerHand,
    panel_id: SpatialPanelId,
    dist_m: f32,
    center_offset: SpatialVec3,
    curvature_rad: f32,
    scale: f32,
}

#[derive(Clone, Copy, Debug)]
struct RayHit {
    host_id: SpatialHostId,
    panel_id: SpatialPanelId,
    depth_m: f32,
    u: f32,
    v: f32,
}

/// Eliminates left/right controller cursor fighting and single-hand click drops by maintaining a
/// single deterministic [`ControllerHand`] with click-edge handover and smooth grip-repositioning.
#[derive(Clone, Debug)]
pub struct DualControllerArbiter {
    active_hand: ControllerHand,
    prev_primary: [bool; 2],
    prev_secondary: [bool; 2],
    prev_grip: [bool; 2],
    last_target: Option<(SpatialHostId, SpatialPanelId)>,
    grab: Option<GrabState>,
}

impl Default for DualControllerArbiter {
    fn default() -> Self {
        Self::new(ControllerHand::Right)
    }
}

impl DualControllerArbiter {
    /// Creates an arbiter starting with `initial_hand` preferred when both hands point equally.
    pub const fn new(initial_hand: ControllerHand) -> Self {
        Self {
            active_hand: initial_hand,
            prev_primary: [false; 2],
            prev_secondary: [false; 2],
            prev_grip: [false; 2],
            last_target: None,
            grab: None,
        }
    }

    /// Currently dominant controller hand owning the single spatial cursor.
    pub const fn active_hand(&self) -> ControllerHand {
        self.active_hand
    }

    /// Panel currently held by a controller grip-drag, if any.
    pub fn grabbed_panel(&self) -> Option<SpatialPanelId> {
        self.grab.map(|g| g.panel_id)
    }

    const fn hand_index(hand: ControllerHand) -> usize {
        match hand {
            ControllerHand::Left => 0,
            ControllerHand::Right => 1,
        }
    }

    fn cast(workspace: &VrSpatialWorkspace, ray: &ControllerRay) -> Option<RayHit> {
        if !ray.tracked {
            return None;
        }
        let (host_id, panel_id, depth_m, u, v) =
            workspace.raycast_nearest(ray.origin, ray.direction, MAX_RAY_DIST_M)?;
        Some(RayHit {
            host_id,
            panel_id,
            depth_m,
            u,
            v,
        })
    }

    /// Evaluates Left and Right controller rays against `workspace`, resolves a single conflict-free
    /// pointer stream, updates any active grip-drag pose, and returns typed panel routing events.
    pub fn update(
        &mut self,
        workspace: &mut VrSpatialWorkspace,
        left: &ControllerRay,
        right: &ControllerRay,
    ) -> SpatialPointerOutput {
        let rays = [*left, *right];
        let hits = [Self::cast(workspace, left), Self::cast(workspace, right)];

        let primary_now = [
            rays[0].tracked && rays[0].is_primary_down(),
            rays[1].tracked && rays[1].is_primary_down(),
        ];
        let secondary_now = [
            rays[0].tracked && rays[0].secondary_click,
            rays[1].tracked && rays[1].secondary_click,
        ];
        let grip_now = [
            rays[0].tracked && rays[0].grip_pressed,
            rays[1].tracked && rays[1].grip_pressed,
        ];

        let primary_edge = [
            primary_now[0] && !self.prev_primary[0],
            primary_now[1] && !self.prev_primary[1],
        ];
        let secondary_edge = [
            secondary_now[0] && !self.prev_secondary[0],
            secondary_now[1] && !self.prev_secondary[1],
        ];
        let grip_edge = [
            grip_now[0] && !self.prev_grip[0],
            grip_now[1] && !self.prev_grip[1],
        ];

        // 1. Update or finish any active grip-grab panel repositioning.
        if let Some(grab) = self.grab {
            let gi = Self::hand_index(grab.hand);
            if grip_now[gi]
                && workspace.panel(grab.panel_id).is_some_and(|p| p.visible)
                && let Some(dir) = rays[gi].direction.normalized()
                && rays[gi].origin.is_finite()
            {
                let target_pos = rays[gi].origin + dir.scale(grab.dist_m) + grab.center_offset;
                let new_pose = SpatialPose {
                    position: target_pos,
                    orientation: SpatialQuat::face_viewer_yaw(
                        target_pos,
                        SpatialVec3::new(0.0, workspace.eye_height_m(), 0.0),
                    ),
                    scale: grab.scale,
                    curvature_rad: grab.curvature_rad,
                };
                let _ = workspace.reposition_panel(grab.panel_id, new_pose);
            } else {
                self.grab = None;
            }
        }

        // 2. Arbitrate dominant pointer hand with zero simultaneous oscillation.
        if let Some(grab) = self.grab {
            self.active_hand = grab.hand;
        } else {
            let cur_i = Self::hand_index(self.active_hand);
            let opp = self.active_hand.other();
            let opp_i = Self::hand_index(opp);

            let opp_clicked = primary_edge[opp_i] || secondary_edge[opp_i] || grip_edge[opp_i];
            match (hits[cur_i], hits[opp_i]) {
                // Active hand hits, opposite does not: active keeps cursor.
                (Some(_), None) => {}
                // Only opposite hand hits (including when active is untracked/off-panel): immediate single-hand switch.
                (None, Some(_)) => {
                    self.active_hand = opp;
                }
                // Both hands hit panels simultaneously: keep active_hand with zero fighting unless
                // the inactive hand explicitly initiates a fresh click or grip edge.
                (Some(_), Some(_)) => {
                    if opp_clicked {
                        self.active_hand = opp;
                    }
                }
                (None, None) => {}
            }
        }

        let act_i = Self::hand_index(self.active_hand);
        let active_hit = hits[act_i];

        // Start a fresh grip-grab if the active hand pressed grip while intersecting a panel.
        if self.grab.is_none()
            && grip_edge[act_i]
            && let Some(hit) = active_hit
            && let Some(panel) = workspace.panel(hit.panel_id)
            && let Some(dir) = rays[act_i].direction.normalized()
        {
            let hit_world = rays[act_i].origin + dir.scale(hit.depth_m);
            let center_offset = panel.pose.position - hit_world;
            self.grab = Some(GrabState {
                hand: self.active_hand,
                panel_id: hit.panel_id,
                dist_m: hit.depth_m,
                center_offset,
                curvature_rad: panel.pose.curvature_rad,
                scale: panel.pose.scale,
            });
            let _ = workspace.focus_panel(hit.panel_id);
        }

        // Focus panel when clicked cleanly on a rising primary/secondary edge.
        if (primary_edge[act_i] || secondary_edge[act_i])
            && let Some(hit) = active_hit
        {
            let _ = workspace.focus_panel(hit.panel_id);
        }

        let hovered_panel = active_hit.map(|h| (h.host_id, h.panel_id));
        let release = match (self.last_target, hovered_panel) {
            (Some((old_h, old_p)), Some((new_h, new_p))) if old_h != new_h || old_p != new_p => {
                Some(SpatialPointerRelease {
                    host_id: old_h,
                    panel_id: old_p,
                })
            }
            (Some((old_h, old_p)), None) => Some(SpatialPointerRelease {
                host_id: old_h,
                panel_id: old_p,
            }),
            _ => None,
        };

        let event = active_hit.map(|hit| {
            let scroll = if rays[act_i].scroll_y.is_finite() {
                rays[act_i].scroll_y.clamp(-32.0, 32.0)
            } else {
                0.0
            };
            SpatialPointerEvent {
                host_id: hit.host_id,
                panel_id: hit.panel_id,
                hand: self.active_hand,
                u: hit.u,
                v: hit.v,
                depth_m: hit.depth_m,
                buttons: rays[act_i].button_mask(),
                scroll_y: scroll,
            }
        });

        self.last_target = hovered_panel;
        self.prev_primary = primary_now;
        self.prev_secondary = secondary_now;
        self.prev_grip = grip_now;

        SpatialPointerOutput {
            active_hand: self.active_hand,
            hovered_panel,
            event,
            release,
            grabbed_panel: self.grab.map(|g| g.panel_id),
        }
    }
}
