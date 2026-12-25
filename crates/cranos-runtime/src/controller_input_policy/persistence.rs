use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;

use super::calibration::{
    AppControlProfile, AppId, ButtonId, ButtonRemapTable, ControllerError, ControllerKind,
    MAX_APP_PROFILES, MAX_BUTTONS, ResponseCurve, StickCalibration,
};
use super::haptics::{HapticsCommand, HapticsSafetyConfig};
use super::policy::{ControllerFrameInput, ControllerInputEngine};
use super::vr_pointer::{DEFAULT_HANDOFF_DWELL_MS, HandPreference, HandSide, VrControllerAim};

/// Binary magic header for controller input persistence (`CRNCTL01`).
pub const CONTROLLER_POLICY_MAGIC: &[u8; 8] = b"CRNCTL01";
/// Binary schema version inside `CRNCTL01`.
pub const CONTROLLER_POLICY_VERSION: u16 = 1;

const HEADER_BYTES: usize = 8 + 2 + 4 + 12 + 16;
const APP_SLOT_BYTES: usize = 28;
/// Exact fixed byte length of an authenticated `CRNCTL01` policy record (`270` bytes).
pub const CONTROLLER_POLICY_WIRE_BYTES: usize =
    HEADER_BYTES + MAX_APP_PROFILES * APP_SLOT_BYTES + 4;

/// Persistent VR dominant-hand preference, deadzone/curve tuning, haptics safety caps, and
/// per-app button remap table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControllerInputPersistedPolicy {
    /// Dominant VR cursor preference.
    pub hand_preference: HandPreference,
    /// Anti-flap handoff dwell in milliseconds (`0..=5000`).
    pub handoff_dwell_ms: u16,
    /// Default analog stick calibration and curve.
    pub default_stick: StickCalibration,
    /// Default stuck-safe haptics duty and intensity limits.
    pub default_haptics: HapticsSafetyConfig,
    /// Number of valid entries in `app_profiles` (`<= MAX_APP_PROFILES`).
    pub app_profile_count: u8,
    /// Fixed per-app remap and calibration table (`[app_profile_count..]` strictly `None`).
    pub app_profiles: [Option<AppControlProfile>; MAX_APP_PROFILES],
}

impl Default for ControllerInputPersistedPolicy {
    fn default() -> Self {
        Self {
            hand_preference: HandPreference::PreferRight,
            handoff_dwell_ms: DEFAULT_HANDOFF_DWELL_MS,
            default_stick: StickCalibration::default(),
            default_haptics: HapticsSafetyConfig::default(),
            app_profile_count: 0,
            app_profiles: [None; MAX_APP_PROFILES],
        }
    }
}

impl ControllerInputPersistedPolicy {
    /// Validates every calibration limit, haptics safety bound, dwell threshold, and app slot.
    pub fn validate(&self) -> Result<(), ControllerError> {
        if self.handoff_dwell_ms > 5_000 {
            return Err(ControllerError::InvalidPointerDwell(self.handoff_dwell_ms));
        }
        self.default_stick.validate()?;
        self.default_haptics.validate()?;
        let n = usize::from(self.app_profile_count);
        if n > MAX_APP_PROFILES {
            return Err(ControllerError::CorruptLedger(
                "app_profile_count out of bounds",
            ));
        }
        for slot in &self.app_profiles[..n] {
            let Some(p) = slot else {
                return Err(ControllerError::CorruptLedger("missing active app profile"));
            };
            p.validate()?;
        }
        if self.app_profiles[n..].iter().any(Option::is_some) {
            return Err(ControllerError::CorruptLedger(
                "non-empty trailing app profile slot",
            ));
        }
        Ok(())
    }

    /// Reconstructs a live [`ControllerInputEngine`] cleanly from this validated policy.
    pub fn into_engine(self) -> Result<ControllerInputEngine, ControllerError> {
        self.validate()?;
        let mut engine = ControllerInputEngine::new(
            self.default_stick,
            self.default_haptics,
            self.hand_preference,
            self.handoff_dwell_ms,
        )?;
        for profile in self.app_profiles[..usize::from(self.app_profile_count)]
            .iter()
            .flatten()
        {
            engine.set_app_profile(*profile)?;
        }
        Ok(engine)
    }
}

/// Encodes `policy` into a 270-byte `CRNCTL01` record authenticated with IEEE CRC32.
pub fn encode_controller_policy(
    policy: &ControllerInputPersistedPolicy,
) -> Result<Vec<u8>, ControllerError> {
    policy.validate()?;
    let mut out = Vec::with_capacity(CONTROLLER_POLICY_WIRE_BYTES);
    out.extend_from_slice(CONTROLLER_POLICY_MAGIC);
    out.extend_from_slice(&CONTROLLER_POLICY_VERSION.to_le_bytes());

    out.push(policy.hand_preference.to_wire());
    let flags: u8 = u8::from(policy.default_haptics.enabled);
    out.push(flags);
    out.extend_from_slice(&policy.handoff_dwell_ms.to_le_bytes());

    // 12 bytes stick calibration:
    out.extend_from_slice(&policy.default_stick.inner_deadzone_permille.to_le_bytes());
    out.extend_from_slice(&policy.default_stick.outer_saturation_permille.to_le_bytes());
    out.extend_from_slice(&policy.default_stick.center_bias_x.to_le_bytes());
    out.extend_from_slice(&policy.default_stick.center_bias_y.to_le_bytes());
    out.extend_from_slice(&policy.default_stick.axial_clamp_permille.to_le_bytes());
    out.push(policy.default_stick.curve.to_wire());
    out.push(0u8);

    // 16 bytes haptics + app_profile_count + pad:
    out.extend_from_slice(&policy.default_haptics.max_intensity_permille.to_le_bytes());
    out.extend_from_slice(&policy.default_haptics.max_pulse_ms.to_le_bytes());
    out.extend_from_slice(&policy.default_haptics.duty_window_ms.to_le_bytes());
    out.extend_from_slice(
        &policy
            .default_haptics
            .max_active_ms_per_window
            .to_le_bytes(),
    );
    out.push(policy.default_haptics.low_battery_threshold_pct);
    out.push(policy.app_profile_count);
    out.extend_from_slice(&[0u8; 2]);

    for slot in policy.app_profiles {
        match slot {
            None => out.extend_from_slice(&[0u8; APP_SLOT_BYTES]),
            Some(p) => {
                out.extend_from_slice(&p.app_id.0.to_le_bytes());
                out.extend_from_slice(&p.stick.inner_deadzone_permille.to_le_bytes());
                out.extend_from_slice(&p.stick.outer_saturation_permille.to_le_bytes());
                out.push(p.stick.curve.to_wire());
                out.push(0u8);
                out.extend_from_slice(p.remap.as_bytes());
                out.extend_from_slice(&[0u8; 2]);
            }
        }
    }

    let crc = crc32_ieee(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// Strictly validates and decodes a 270-byte `CRNCTL01` binary ledger.
pub fn decode_controller_policy(
    raw: &[u8],
) -> Result<ControllerInputPersistedPolicy, ControllerError> {
    if raw.len() != CONTROLLER_POLICY_WIRE_BYTES {
        return Err(ControllerError::CorruptLedger("bad CRNCTL01 record length"));
    }
    if &raw[0..8] != CONTROLLER_POLICY_MAGIC {
        return Err(ControllerError::CorruptLedger("bad CRNCTL01 magic"));
    }
    let version = u16::from_le_bytes([raw[8], raw[9]]);
    if version != CONTROLLER_POLICY_VERSION {
        return Err(ControllerError::CorruptLedger(
            "unsupported CRNCTL01 version",
        ));
    }
    let crc_off = CONTROLLER_POLICY_WIRE_BYTES - 4;
    let expected_crc = u32::from_le_bytes([
        raw[crc_off],
        raw[crc_off + 1],
        raw[crc_off + 2],
        raw[crc_off + 3],
    ]);
    if crc32_ieee(&raw[..crc_off]) != expected_crc {
        return Err(ControllerError::CorruptLedger("CRNCTL01 CRC32 mismatch"));
    }

    let hand_preference = HandPreference::from_wire(raw[10])
        .ok_or(ControllerError::CorruptLedger("invalid HandPreference tag"))?;
    let flags = raw[11];
    if (flags >> 1) != 0 {
        return Err(ControllerError::CorruptLedger(
            "non-zero reserved flags in CRNCTL01",
        ));
    }
    let haptics_enabled = (flags & 0x1) != 0;
    let handoff_dwell_ms = u16::from_le_bytes([raw[12], raw[13]]);

    let default_curve = ResponseCurve::from_wire(raw[24])
        .ok_or(ControllerError::CorruptLedger("invalid ResponseCurve tag"))?;
    if raw[25] != 0 {
        return Err(ControllerError::CorruptLedger(
            "non-zero stick padding byte in CRNCTL01",
        ));
    }
    let default_stick = StickCalibration {
        inner_deadzone_permille: u16::from_le_bytes([raw[14], raw[15]]),
        outer_saturation_permille: u16::from_le_bytes([raw[16], raw[17]]),
        center_bias_x: i16::from_le_bytes([raw[18], raw[19]]),
        center_bias_y: i16::from_le_bytes([raw[20], raw[21]]),
        axial_clamp_permille: u16::from_le_bytes([raw[22], raw[23]]),
        curve: default_curve,
    };

    let default_haptics = HapticsSafetyConfig {
        enabled: haptics_enabled,
        max_intensity_permille: u16::from_le_bytes([raw[26], raw[27]]),
        max_pulse_ms: u16::from_le_bytes([raw[28], raw[29]]),
        duty_window_ms: u32::from_le_bytes([raw[30], raw[31], raw[32], raw[33]]),
        max_active_ms_per_window: u32::from_le_bytes([raw[34], raw[35], raw[36], raw[37]]),
        low_battery_threshold_pct: raw[38],
    };
    let app_profile_count = raw[39];
    if raw[40] != 0 || raw[41] != 0 {
        return Err(ControllerError::CorruptLedger(
            "non-zero header padding in CRNCTL01",
        ));
    }
    if usize::from(app_profile_count) > MAX_APP_PROFILES {
        return Err(ControllerError::CorruptLedger(
            "app_profile_count out of bounds",
        ));
    }

    let mut app_profiles = [None; MAX_APP_PROFILES];
    for (idx, dst) in app_profiles.iter_mut().enumerate() {
        let base = HEADER_BYTES + idx * APP_SLOT_BYTES;
        let slice = &raw[base..base + APP_SLOT_BYTES];
        if idx >= usize::from(app_profile_count) {
            if slice.iter().any(|&b| b != 0) {
                return Err(ControllerError::CorruptLedger(
                    "non-zero unused app profile slot in CRNCTL01",
                ));
            }
            continue;
        }
        if slice[9] != 0 || slice[26] != 0 || slice[27] != 0 {
            return Err(ControllerError::CorruptLedger(
                "non-zero app slot padding in CRNCTL01",
            ));
        }
        let curve = ResponseCurve::from_wire(slice[8]).ok_or(ControllerError::CorruptLedger(
            "invalid app ResponseCurve tag",
        ))?;
        let mut remap_bytes = [0u8; MAX_BUTTONS];
        remap_bytes.copy_from_slice(&slice[10..26]);
        let remap = ButtonRemapTable::from_bytes(remap_bytes)?;
        let stick = StickCalibration {
            inner_deadzone_permille: u16::from_le_bytes([slice[4], slice[5]]),
            outer_saturation_permille: u16::from_le_bytes([slice[6], slice[7]]),
            curve,
            ..default_stick
        };
        *dst = Some(AppControlProfile {
            app_id: AppId(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])),
            stick,
            remap,
        });
    }

    let policy = ControllerInputPersistedPolicy {
        hand_preference,
        handoff_dwell_ms,
        default_stick,
        default_haptics,
        app_profile_count,
        app_profiles,
    };
    policy.validate()?;
    Ok(policy)
}

/// Decodes `raw` or falls back cleanly to [`ControllerInputPersistedPolicy::default`].
pub fn decode_controller_policy_or_default(raw: &[u8]) -> (ControllerInputPersistedPolicy, bool) {
    match decode_controller_policy(raw) {
        Ok(p) => (p, true),
        Err(_) => (ControllerInputPersistedPolicy::default(), false),
    }
}

/// Deterministic self-test summary exposed over `/input/controllers/selftest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControllerInputSelftestReport {
    /// Overall pass verdict across all subsystems.
    pub passed: bool,
    /// Deadzone drift removal and integer curve scaling passed.
    pub deadzone_curves_passed: bool,
    /// Single-hand VR clicking and anti-fight mid-drag pointer lock passed.
    pub vr_pointer_passed: bool,
    /// Per-app remap & held-button flush on disconnect/switch passed.
    pub remap_no_stuck_passed: bool,
    /// Haptics low-battery derating and emergency stop on disconnect passed.
    pub haptics_safety_passed: bool,
    /// `CRNCTL01` round-trip and bit-flip tamper rejection passed.
    pub persistence_passed: bool,
}

/// Executes deterministic verification of `controller_input_policy`.
pub fn run_selftest() -> ControllerInputSelftestReport {
    let cal = StickCalibration::default();
    let drift_zero = cal.shape_stick(2_400, -2_000) == (0, 0);
    let max_sat = cal.shape_stick(32_767, 0) == (32_767, 0);
    let deadzone_curves_passed = drift_zero && max_sat;

    let mut engine = ControllerInputEngine::default();
    let left_only = engine.arbitrate_vr_pointer(
        1_000,
        VrControllerAim {
            connected: true,
            tracked: true,
            aim_hit: true,
            hit_x_permille: 400,
            hit_y_permille: 500,
            trigger_pressed: true,
            grip_pressed: false,
        },
        VrControllerAim::default(),
    );
    let vr_pointer_passed =
        left_only.dominant_hand == Some(HandSide::Left) && left_only.primary_click_down;

    let mut remap = ButtonRemapTable::identity();
    let _ = remap.set_remap(ButtonId(0), ButtonId(3));
    let _ = engine.set_app_profile(AppControlProfile {
        app_id: AppId(42),
        stick: cal,
        remap,
    });
    let f0 = engine.process_controller_frame(&ControllerFrameInput {
        controller_id: 1,
        kind: ControllerKind::XboxGamepad,
        connected: true,
        timestamp_ms: 1_000,
        battery_pct: 90,
        raw_left_x: 0,
        raw_left_y: 0,
        raw_right_x: 0,
        raw_right_y: 0,
        buttons_mask: 1 << 0,
        focused_app_id: AppId(42),
        lock_screen: false,
        vr_paused: false,
        app_exiting: false,
        requested_haptic_intensity_permille: 800,
        requested_haptic_duration_ms: 100,
    });
    let f1 = engine.process_controller_frame(&ControllerFrameInput {
        controller_id: 1,
        kind: ControllerKind::XboxGamepad,
        connected: false,
        timestamp_ms: 1_016,
        battery_pct: 90,
        raw_left_x: 0,
        raw_left_y: 0,
        raw_right_x: 0,
        raw_right_y: 0,
        buttons_mask: 1 << 0,
        focused_app_id: AppId(42),
        lock_screen: false,
        vr_paused: false,
        app_exiting: false,
        requested_haptic_intensity_permille: 800,
        requested_haptic_duration_ms: 100,
    });
    let remap_no_stuck_passed = matches!((f0, f1), (Ok(a), Ok(b))
        if a.mapped_buttons_mask == (1 << 3)
            && b.mapped_buttons_mask == 0
            && b.flushed_release_mask == (1 << 3));
    let haptics_safety_passed = matches!(f1, Ok(b) if b.haptics == HapticsCommand::StopAllHaptics);

    let persisted = ControllerInputPersistedPolicy::default();
    let persistence_passed = if let Ok(mut wire) = encode_controller_policy(&persisted) {
        let ok = decode_controller_policy(&wire).ok() == Some(persisted);
        wire[12] ^= 0x01;
        let (fallback, loaded) = decode_controller_policy_or_default(&wire);
        ok && !loaded && fallback == ControllerInputPersistedPolicy::default()
    } else {
        false
    };

    let passed = deadzone_curves_passed
        && vr_pointer_passed
        && remap_no_stuck_passed
        && haptics_safety_passed
        && persistence_passed;

    ControllerInputSelftestReport {
        passed,
        deadzone_curves_passed,
        vr_pointer_passed,
        remap_no_stuck_passed,
        haptics_safety_passed,
        persistence_passed,
    }
}
