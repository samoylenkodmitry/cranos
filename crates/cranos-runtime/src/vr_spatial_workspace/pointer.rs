use alloc::string::String;

use crate::openai_sse::push_u64_dec;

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
    // Packed bitset: bits 0..1 = primary[L,R], 2..3 = secondary[L,R], 4..5 = grip[L,R].
    prev_buttons: u8,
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
            prev_buttons: 0,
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

    /// Writes a compact JSON status snapshot of arbiter hand, grab, and hover state into `out`
    /// with zero heap allocations once `out` has capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"active_hand\":\"");
        out.push_str(self.active_hand.as_str());
        out.push_str("\",\"grabbed_panel\":");
        match self.grab {
            Some(g) => push_u64_dec(out, g.panel_id.0),
            None => out.push_str("null"),
        }
        out.push_str(",\"hovered_host\":");
        match self.last_target {
            Some((h, _)) => push_u64_dec(out, h.0),
            None => out.push_str("null"),
        }
        out.push_str(",\"hovered_panel\":");
        match self.last_target {
            Some((_, p)) => push_u64_dec(out, p.0),
            None => out.push_str("null"),
        }
        out.push('}');
    }

    #[inline]
    const fn hand_index(hand: ControllerHand) -> usize {
        match hand {
            ControllerHand::Left => 0,
            ControllerHand::Right => 1,
        }
    }

    #[inline]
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

        let mut now_buttons = 0u8;
        if rays[0].tracked {
            if rays[0].is_primary_down() {
                now_buttons |= 1 << 0;
            }
            if rays[0].secondary_click {
                now_buttons |= 1 << 2;
            }
            if rays[0].grip_pressed {
                now_buttons |= 1 << 4;
            }
        }
        if rays[1].tracked {
            if rays[1].is_primary_down() {
                now_buttons |= 1 << 1;
            }
            if rays[1].secondary_click {
                now_buttons |= 1 << 3;
            }
            if rays[1].grip_pressed {
                now_buttons |= 1 << 5;
            }
        }
        let edge_buttons = now_buttons & !self.prev_buttons;

        // Cast only the ray(s) that can affect the result. When grabbing, the pre-reposition hit
        // of the grabbed hand is preserved while skipping the unused opposite-hand raycast.
        let mut hits: [Option<RayHit>; 2] = [None, None];
        let mut casted = [false; 2];

        // 1. Update or finish any active grip-grab panel repositioning.
        if let Some(grab) = self.grab {
            let gi = Self::hand_index(grab.hand);
            let grip_held = (now_buttons & (1 << (4 + gi))) != 0;
            if grip_held
                && workspace.panel(grab.panel_id).is_some_and(|p| p.visible)
                && let Some(dir) = rays[gi].direction.normalized()
                && rays[gi].origin.is_finite()
            {
                hits[gi] = Self::cast(workspace, &rays[gi]);
                casted[gi] = true;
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

            if !casted[cur_i] {
                hits[cur_i] = Self::cast(workspace, &rays[cur_i]);
                casted[cur_i] = true;
            }
            let opp_clicked =
                (edge_buttons & ((1 << opp_i) | (1 << (2 + opp_i)) | (1 << (4 + opp_i)))) != 0;
            // Opposite-hand raycast can only alter the active hand when the current hand missed
            // or the opposite hand initiated a fresh click/grip edge.
            if hits[cur_i].is_none() || opp_clicked {
                if !casted[opp_i] {
                    hits[opp_i] = Self::cast(workspace, &rays[opp_i]);
                }
                if hits[opp_i].is_some() {
                    self.active_hand = opp;
                }
            }
        }

        let act_i = Self::hand_index(self.active_hand);
        let active_hit = hits[act_i];
        let act_grip_edge = (edge_buttons & (1 << (4 + act_i))) != 0;
        let act_click_edge = (edge_buttons & ((1 << act_i) | (1 << (2 + act_i)))) != 0;

        // Start a fresh grip-grab if the active hand pressed grip while intersecting a panel.
        if self.grab.is_none()
            && act_grip_edge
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
        if act_click_edge && let Some(hit) = active_hit {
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
        self.prev_buttons = now_buttons;

        SpatialPointerOutput {
            active_hand: self.active_hand,
            hovered_panel,
            event,
            release,
            grabbed_panel: self.grab.map(|g| g.panel_id),
        }
    }
}
