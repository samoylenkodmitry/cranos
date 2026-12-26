use super::calibration::{
    AppControlProfile, AppId, ButtonRemapTable, ControllerError, ControllerKind, MAX_APP_PROFILES,
    StickCalibration,
};
use super::haptics::{HapticsCommand, HapticsSafetyConfig, HapticsSafetyState};
use super::vr_pointer::{HandPreference, VrControllerAim, VrPointerArbitrator, VrPointerOutput};

/// Maximum concurrent controllers managed inline with zero heap allocation.
pub const MAX_CONTROLLERS: usize = 8;

#[derive(Clone, Copy, Debug)]
struct ControllerSlot {
    controller_id: u32,
    kind: ControllerKind,
    connected: bool,
    last_app_id: AppId,
    held_raw_mask: u16,
    held_mapped_mask: u16,
    haptics: HapticsSafetyState,
}

/// Raw hardware/XR controller sample submitted every frame (`120 Hz`+) with zero heap allocs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControllerFrameInput {
    /// Logical controller device ID.
    pub controller_id: u32,
    /// Controller hardware family.
    pub kind: ControllerKind,
    /// `true` while controller is connected and responsive.
    pub connected: bool,
    /// Monotonic frame timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Remaining controller battery percentage (`0..=100`).
    pub battery_pct: u8,
    /// Raw left/primary analog stick X (`i16`).
    pub raw_left_x: i16,
    /// Raw left/primary analog stick Y (`i16`).
    pub raw_left_y: i16,
    /// Raw right/secondary analog stick X (`i16`).
    pub raw_right_x: i16,
    /// Raw right/secondary analog stick Y (`i16`).
    pub raw_right_y: i16,
    /// Raw physical button bitmask (`0..16`).
    pub buttons_mask: u16,
    /// Currently focused foreground application ID selecting remap/curve profile.
    pub focused_app_id: AppId,
    /// Lock screen active (`StopAllHaptics`).
    pub lock_screen: bool,
    /// CranVR session paused (`StopAllHaptics`).
    pub vr_paused: bool,
    /// Foreground application exiting (`StopAllHaptics` + button release flush).
    pub app_exiting: bool,
    /// Game-requested haptic amplitude in permille (`0..=1_000`).
    pub requested_haptic_intensity_permille: u16,
    /// Game-requested haptic pulse length in milliseconds.
    pub requested_haptic_duration_ms: u16,
}

/// Shaped stick axes, safe mapped buttons, release flush mask, and bounded haptics command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControllerFrameOutput {
    /// Logical controller device ID.
    pub controller_id: u32,
    /// Shaped left stick X (`-32_767..=32_767`).
    pub left_x: i16,
    /// Shaped left stick Y (`-32_767..=32_767`).
    pub left_y: i16,
    /// Shaped right stick X (`-32_767..=32_767`).
    pub right_x: i16,
    /// Shaped right stick Y (`-32_767..=32_767`).
    pub right_y: i16,
    /// Active remapped logical button bitmask (`0` on disconnect or app exit).
    pub mapped_buttons_mask: u16,
    /// Synthetic button release mask emitted when focus switch or disconnect cleared held buttons.
    pub flushed_release_mask: u16,
    /// Safe haptic actuator command (`StopAllHaptics` when paused/locked/disconnected/exhausted).
    pub haptics: HapticsCommand,
}

/// Unified controller calibration, per-app remap, single-dominant-hand VR pointer, and
/// stuck-safe haptics engine operating with zero steady-state heap allocations.
#[derive(Clone, Debug)]
pub struct ControllerInputEngine {
    default_stick: StickCalibration,
    default_haptics: HapticsSafetyConfig,
    controllers: [Option<ControllerSlot>; MAX_CONTROLLERS],
    controller_len: usize,
    last_controller_slot: usize,
    app_profiles: [Option<AppControlProfile>; MAX_APP_PROFILES],
    app_profile_len: usize,
    last_app_id: AppId,
    last_app_slot: u8,
    pointer_arbiter: VrPointerArbitrator,
    frames_processed: u64,
    stuck_buttons_flushed: u64,
}

impl Default for ControllerInputEngine {
    fn default() -> Self {
        Self::new(
            StickCalibration::default(),
            HapticsSafetyConfig::default(),
            HandPreference::PreferRight,
            super::vr_pointer::DEFAULT_HANDOFF_DWELL_MS,
        )
        .expect("default controller input policy valid")
    }
}

impl ControllerInputEngine {
    /// Creates an engine initialized with validated defaults.
    pub fn new(
        default_stick: StickCalibration,
        default_haptics: HapticsSafetyConfig,
        hand_preference: HandPreference,
        handoff_dwell_ms: u16,
    ) -> Result<Self, ControllerError> {
        default_stick.validate()?;
        default_haptics.validate()?;
        let pointer_arbiter = VrPointerArbitrator::new(hand_preference, handoff_dwell_ms)?;
        Ok(Self {
            default_stick,
            default_haptics,
            controllers: [None; MAX_CONTROLLERS],
            controller_len: 0,
            last_controller_slot: 0,
            app_profiles: [None; MAX_APP_PROFILES],
            app_profile_len: 0,
            last_app_id: AppId(0),
            last_app_slot: u8::MAX,
            pointer_arbiter,
            frames_processed: 0,
            stuck_buttons_flushed: 0,
        })
    }

    /// Active default stick calibration.
    pub const fn default_stick(&self) -> StickCalibration {
        self.default_stick
    }

    /// Updates default stick calibration after bounds validation.
    pub fn set_default_stick(&mut self, stick: StickCalibration) -> Result<(), ControllerError> {
        stick.validate()?;
        self.default_stick = stick;
        Ok(())
    }

    /// Active default haptics safety configuration.
    pub const fn default_haptics(&self) -> HapticsSafetyConfig {
        self.default_haptics
    }

    /// Updates haptics safety settings across all controller slots cleanly.
    pub fn set_default_haptics(
        &mut self,
        haptics: HapticsSafetyConfig,
    ) -> Result<(), ControllerError> {
        haptics.validate()?;
        self.default_haptics = haptics;
        for slot in self.controllers[..self.controller_len].iter_mut().flatten() {
            slot.haptics.set_config(haptics)?;
        }
        Ok(())
    }

    /// Mutable access to single-dominant-hand VR desktop pointer arbitrator.
    pub fn pointer_arbitrator_mut(&mut self) -> &mut VrPointerArbitrator {
        &mut self.pointer_arbiter
    }

    /// Read-only access to VR pointer arbitrator.
    pub const fn pointer_arbitrator(&self) -> &VrPointerArbitrator {
        &self.pointer_arbiter
    }

    /// Registers or updates a per-app stick & button remap override.
    pub fn set_app_profile(&mut self, profile: AppControlProfile) -> Result<(), ControllerError> {
        profile.validate()?;
        for idx in 0..self.app_profile_len {
            if self.app_profiles[idx].is_some_and(|p| p.app_id == profile.app_id) {
                self.app_profiles[idx] = Some(profile);
                if self.last_app_id == profile.app_id {
                    self.last_app_slot = idx as u8;
                }
                return Ok(());
            }
        }
        if self.app_profile_len >= MAX_APP_PROFILES {
            return Err(ControllerError::AppProfileTableFull);
        }
        let idx = self.app_profile_len;
        self.app_profiles[idx] = Some(profile);
        self.app_profile_len += 1;
        if self.last_app_id == profile.app_id {
            self.last_app_slot = idx as u8;
        }
        Ok(())
    }

    fn find_app_profile_slot(&self, app_id: AppId) -> u8 {
        if app_id == self.last_app_id {
            return self.last_app_slot;
        }
        for (idx, p) in self.app_profiles[..self.app_profile_len].iter().enumerate() {
            if p.is_some_and(|prof| prof.app_id == app_id) {
                return idx as u8;
            }
        }
        u8::MAX
    }

    fn resolve_app_profile_slot(&mut self, app_id: AppId) -> u8 {
        let slot = self.find_app_profile_slot(app_id);
        self.last_app_id = app_id;
        self.last_app_slot = slot;
        slot
    }

    /// Looks up stick calibration + remap table for `app_id`, falling back to defaults.
    pub fn profile_for(&self, app_id: AppId) -> (StickCalibration, ButtonRemapTable) {
        let slot = self.find_app_profile_slot(app_id);
        if slot != u8::MAX
            && let Some(p) = self.app_profiles[usize::from(slot)]
        {
            (p.stick, p.remap)
        } else {
            (self.default_stick, ButtonRemapTable::identity())
        }
    }

    /// Copies registered per-app profiles into caller array without heap allocation.
    pub fn copy_app_profiles(
        &self,
        out: &mut [Option<AppControlProfile>; MAX_APP_PROFILES],
    ) -> usize {
        *out = [None; MAX_APP_PROFILES];
        let mut n = 0usize;
        for p in self.app_profiles[..self.app_profile_len].iter().flatten() {
            out[n] = Some(*p);
            n += 1;
        }
        n
    }

    fn find_or_insert_controller(
        &mut self,
        input: &ControllerFrameInput,
    ) -> Result<usize, ControllerError> {
        if self.controller_len > 0
            && self.controllers[self.last_controller_slot]
                .as_ref()
                .is_some_and(|c| c.controller_id == input.controller_id)
        {
            return Ok(self.last_controller_slot);
        }
        for (idx, slot) in self.controllers[..self.controller_len].iter().enumerate() {
            if slot
                .as_ref()
                .is_some_and(|c| c.controller_id == input.controller_id)
            {
                self.last_controller_slot = idx;
                return Ok(idx);
            }
        }
        if self.controller_len >= MAX_CONTROLLERS {
            return Err(ControllerError::ControllerTableFull);
        }
        let idx = self.controller_len;
        self.controllers[idx] = Some(ControllerSlot {
            controller_id: input.controller_id,
            kind: input.kind,
            connected: input.connected,
            last_app_id: input.focused_app_id,
            held_raw_mask: 0,
            held_mapped_mask: 0,
            haptics: HapticsSafetyState::new(self.default_haptics)?,
        });
        self.controller_len += 1;
        self.last_controller_slot = idx;
        Ok(idx)
    }

    /// Processes a single 120 Hz controller frame with ZERO heap allocations:
    /// shapes sticks, applies per-app remaps, flushes held buttons on focus swap/disconnect/exit,
    /// and guards haptics against disconnects, locks, pauses, low battery, and continuous buzz.
    pub fn process_controller_frame(
        &mut self,
        input: &ControllerFrameInput,
    ) -> Result<ControllerFrameOutput, ControllerError> {
        let slot_idx = self.find_or_insert_controller(input)?;
        let disconnecting = !input.connected || input.app_exiting || input.lock_screen;
        let app_slot = if disconnecting {
            u8::MAX
        } else {
            self.resolve_app_profile_slot(input.focused_app_id)
        };

        let profile_ref = if app_slot != u8::MAX {
            self.app_profiles[usize::from(app_slot)].as_ref()
        } else {
            None
        };
        let stick = match profile_ref {
            Some(p) => &p.stick,
            None => &self.default_stick,
        };
        let remap = profile_ref.map(|p| &p.remap);

        let slot = self.controllers[slot_idx]
            .as_mut()
            .expect("slot_idx guarantees occupied controller slot");
        slot.kind = input.kind;
        self.frames_processed = self.frames_processed.saturating_add(1);

        let app_switched = slot.last_app_id != input.focused_app_id;

        let mut flushed_release_mask = 0u16;
        if (app_switched || disconnecting) && slot.held_mapped_mask != 0 {
            flushed_release_mask = slot.held_mapped_mask;
            slot.held_mapped_mask = 0;
            slot.held_raw_mask = 0;
            self.stuck_buttons_flushed = self
                .stuck_buttons_flushed
                .saturating_add(u64::from(flushed_release_mask.count_ones()));
        }
        slot.last_app_id = input.focused_app_id;
        slot.connected = input.connected;

        let (left_x, left_y, right_x, right_y, mapped_buttons_mask) = if disconnecting {
            (0, 0, 0, 0, 0)
        } else if app_switched {
            // Require a clean edge after remap switch so an already-held raw key cannot latch new mapping blindly.
            slot.held_raw_mask = input.buttons_mask;
            let (lx, ly) = stick.shape_stick(input.raw_left_x, input.raw_left_y);
            let (rx, ry) = stick.shape_stick(input.raw_right_x, input.raw_right_y);
            (lx, ly, rx, ry, 0)
        } else {
            let (lx, ly) = stick.shape_stick(input.raw_left_x, input.raw_left_y);
            let (rx, ry) = stick.shape_stick(input.raw_right_x, input.raw_right_y);
            let mapped = match remap {
                Some(table) => table.apply_mask(input.buttons_mask),
                None => input.buttons_mask,
            };
            slot.held_raw_mask = input.buttons_mask;
            slot.held_mapped_mask = mapped;
            (lx, ly, rx, ry, mapped)
        };

        let haptics = slot.haptics.evaluate_pulse(
            input.timestamp_ms,
            input.battery_pct,
            input.connected,
            input.lock_screen,
            input.vr_paused,
            input.app_exiting,
            input.requested_haptic_intensity_permille,
            input.requested_haptic_duration_ms,
        );

        Ok(ControllerFrameOutput {
            controller_id: input.controller_id,
            left_x,
            left_y,
            right_x,
            right_y,
            mapped_buttons_mask,
            flushed_release_mask,
            haptics,
        })
    }

    /// Arbitrates VR desktop pointer raycasts cleanly on the hot path with zero allocations.
    pub fn arbitrate_vr_pointer(
        &mut self,
        now_ms: u64,
        left: VrControllerAim,
        right: VrControllerAim,
    ) -> VrPointerOutput {
        self.pointer_arbiter.arbitrate(now_ms, left, right)
    }

    /// Number of active controller slots registered.
    pub const fn controller_count(&self) -> usize {
        self.controller_len
    }

    /// Total frames processed cleanly since engine creation.
    pub const fn frames_processed(&self) -> u64 {
        self.frames_processed
    }

    /// Cumulative held buttons safely released across app switches / disconnects / locks.
    pub const fn stuck_buttons_flushed(&self) -> u64 {
        self.stuck_buttons_flushed
    }

    /// Cumulative emergency haptics stops across all registered controller slots.
    pub fn total_emergency_haptics_stops(&self) -> u64 {
        self.controllers[..self.controller_len]
            .iter()
            .flatten()
            .map(|c| c.haptics.emergency_stops())
            .sum()
    }
}
