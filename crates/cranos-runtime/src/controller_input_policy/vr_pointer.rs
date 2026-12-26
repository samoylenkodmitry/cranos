use super::calibration::ControllerError;

/// Default anti-flap handoff dwell preventing rapid cursor ping-pong (`250 ms`).
pub const DEFAULT_HANDOFF_DWELL_MS: u16 = 250;

/// User preference governing dominant-hand VR desktop cursor ownership.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum HandPreference {
    /// Right controller takes cursor ownership when both hands point simultaneously.
    #[default]
    PreferRight = 0,
    /// Left controller takes cursor ownership when both hands point simultaneously.
    PreferLeft = 1,
    /// Most recent hand to engage aim or press trigger owns the cursor smoothly.
    LastTriggerOrAimActive = 2,
}

impl HandPreference {
    /// Stable lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PreferRight => "prefer_right",
            Self::PreferLeft => "prefer_left",
            Self::LastTriggerOrAimActive => "last_trigger_or_aim_active",
        }
    }

    /// Wire byte representation.
    pub const fn to_wire(self) -> u8 {
        self as u8
    }

    /// Decodes from wire byte.
    pub const fn from_wire(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::PreferRight),
            1 => Some(Self::PreferLeft),
            2 => Some(Self::LastTriggerOrAimActive),
            _ => None,
        }
    }
}

/// Physical VR controller hand side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HandSide {
    /// Left hand controller.
    Left = 0,
    /// Right hand controller.
    Right = 1,
}

/// Current tracking and virtual-desktop raycast hit state of one VR hand controller.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VrControllerAim {
    /// Controller link is online.
    pub connected: bool,
    /// 6-DoF tracking pose is valid.
    pub tracked: bool,
    /// Aim ray currently intersects a virtual desktop or spatial panel.
    pub aim_hit: bool,
    /// Hit X coordinate normalized on surface in permille (`0..=1_000` or screen scaled).
    pub hit_x_permille: i16,
    /// Hit Y coordinate normalized on surface in permille.
    pub hit_y_permille: i16,
    /// Primary pointer trigger is pressed down.
    pub trigger_pressed: bool,
    /// Secondary grip/drag button is pressed down.
    pub grip_pressed: bool,
}

impl VrControllerAim {
    /// Returns `true` when controller is tracked and pointing cleanly onto a surface.
    pub const fn is_valid_pointer(self) -> bool {
        self.connected && self.tracked && self.aim_hit
    }

    /// Returns `true` if user is holding trigger or grip drag on this controller.
    pub const fn is_dragging(self) -> bool {
        self.trigger_pressed || self.grip_pressed
    }
}

/// Arbitrated single-cursor VR desktop pointer state emitted each frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrPointerOutput {
    /// Currently authoritative hand controlling the cursor (`None` when neither hand points cleanly).
    pub dominant_hand: Option<HandSide>,
    /// `true` when virtual cursor is active over a UI target.
    pub cursor_active: bool,
    /// Arbitrated cursor X coordinate in permille.
    pub cursor_x_permille: i16,
    /// Arbitrated cursor Y coordinate in permille.
    pub cursor_y_permille: i16,
    /// Primary click state strictly from `dominant_hand`.
    pub primary_click_down: bool,
    /// Secondary/grip state strictly from `dominant_hand`.
    pub secondary_click_down: bool,
    /// `true` if pointer authority changed hand on this tick.
    pub handed_off: bool,
    /// Total dominant-hand handoffs completed cleanly since creation.
    pub handoff_count: u64,
}

/// Single-dominant-hand VR desktop pointer arbitrator eliminating two-hand cursor fighting
/// while ensuring either Left or Right single-hand clicks always work seamlessly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrPointerArbitrator {
    preference: HandPreference,
    handoff_dwell_ms: u16,
    dominant: Option<HandSide>,
    last_handoff_ms: u64,
    prev_left_trigger: bool,
    prev_right_trigger: bool,
    handoff_count: u64,
}

impl Default for VrPointerArbitrator {
    fn default() -> Self {
        Self::new(HandPreference::PreferRight, DEFAULT_HANDOFF_DWELL_MS)
            .expect("default VR pointer arbitrator config valid")
    }
}

impl VrPointerArbitrator {
    /// Creates a pointer arbitrator with `preference` and anti-flap `handoff_dwell_ms` (`<= 5000`).
    pub const fn new(
        preference: HandPreference,
        handoff_dwell_ms: u16,
    ) -> Result<Self, ControllerError> {
        if handoff_dwell_ms > 5_000 {
            return Err(ControllerError::InvalidPointerDwell(handoff_dwell_ms));
        }
        Ok(Self {
            preference,
            handoff_dwell_ms,
            dominant: None,
            last_handoff_ms: 0,
            prev_left_trigger: false,
            prev_right_trigger: false,
            handoff_count: 0,
        })
    }

    /// Active dominant-hand preference.
    pub const fn preference(&self) -> HandPreference {
        self.preference
    }

    /// Configured anti-flap dwell in milliseconds.
    pub const fn handoff_dwell_ms(&self) -> u16 {
        self.handoff_dwell_ms
    }

    /// Updates hand preference and dwell threshold cleanly.
    pub fn set_config(
        &mut self,
        preference: HandPreference,
        handoff_dwell_ms: u16,
    ) -> Result<(), ControllerError> {
        if handoff_dwell_ms > 5_000 {
            return Err(ControllerError::InvalidPointerDwell(handoff_dwell_ms));
        }
        self.preference = preference;
        self.handoff_dwell_ms = handoff_dwell_ms;
        Ok(())
    }

    /// Evaluates both hand rays at `now_ms`, producing zero-fight cursor & click output.
    pub fn arbitrate(
        &mut self,
        now_ms: u64,
        left: VrControllerAim,
        right: VrControllerAim,
    ) -> VrPointerOutput {
        let left_ok = left.is_valid_pointer();
        let right_ok = right.is_valid_pointer();
        let left_click_edge = left.trigger_pressed && !self.prev_left_trigger;
        let right_click_edge = right.trigger_pressed && !self.prev_right_trigger;
        self.prev_left_trigger = left.trigger_pressed;
        self.prev_right_trigger = right.trigger_pressed;

        let prev_dom = self.dominant;
        let next_dom = match (left_ok, right_ok) {
            // Single-hand pointing ALWAYS works immediately regardless of preference!
            (true, false) => Some(HandSide::Left),
            (false, true) => Some(HandSide::Right),
            (false, false) => None,
            (true, true) => {
                let current = self.dominant.unwrap_or(match self.preference {
                    HandPreference::PreferLeft => HandSide::Left,
                    HandPreference::PreferRight => HandSide::Right,
                    HandPreference::LastTriggerOrAimActive => {
                        if left_click_edge && !right_click_edge {
                            HandSide::Left
                        } else {
                            HandSide::Right
                        }
                    }
                });
                let cur_aim = match current {
                    HandSide::Left => left,
                    HandSide::Right => right,
                };
                if cur_aim.is_dragging() {
                    // Never allow opposite controller movement or clicks to steal mid-drag cursor!
                    Some(current)
                } else {
                    let dwell_ok = now_ms.saturating_sub(self.last_handoff_ms)
                        >= u64::from(self.handoff_dwell_ms);
                    match (current, left_click_edge, right_click_edge) {
                        (HandSide::Right, true, false) if dwell_ok => Some(HandSide::Left),
                        (HandSide::Left, false, true) if dwell_ok => Some(HandSide::Right),
                        _ => Some(current),
                    }
                }
            }
        };

        let handed_off = prev_dom != next_dom && next_dom.is_some();
        if prev_dom != next_dom {
            self.dominant = next_dom;
            self.last_handoff_ms = now_ms;
            if prev_dom.is_some() && next_dom.is_some() {
                self.handoff_count = self.handoff_count.saturating_add(1);
            }
        }

        match self.dominant {
            Some(HandSide::Left) => VrPointerOutput {
                dominant_hand: Some(HandSide::Left),
                cursor_active: true,
                cursor_x_permille: left.hit_x_permille,
                cursor_y_permille: left.hit_y_permille,
                primary_click_down: left.trigger_pressed,
                secondary_click_down: left.grip_pressed,
                handed_off,
                handoff_count: self.handoff_count,
            },
            Some(HandSide::Right) => VrPointerOutput {
                dominant_hand: Some(HandSide::Right),
                cursor_active: true,
                cursor_x_permille: right.hit_x_permille,
                cursor_y_permille: right.hit_y_permille,
                primary_click_down: right.trigger_pressed,
                secondary_click_down: right.grip_pressed,
                handed_off,
                handoff_count: self.handoff_count,
            },
            None => VrPointerOutput {
                dominant_hand: None,
                cursor_active: false,
                cursor_x_permille: 0,
                cursor_y_permille: 0,
                primary_click_down: false,
                secondary_click_down: false,
                handed_off: false,
                handoff_count: self.handoff_count,
            },
        }
    }
}
