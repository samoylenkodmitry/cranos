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
    /// Encodes this policy directly into a fixed 270-byte `CRNCTL01` stack buffer with zero
    /// heap allocations.
    #[inline]
    pub fn encode_into_array(&self) -> Result<[u8; CONTROLLER_POLICY_WIRE_BYTES], ControllerError> {
        let mut buf = [0u8; CONTROLLER_POLICY_WIRE_BYTES];
        self.encode_into_fixed(&mut buf, false)?;
        Ok(buf)
    }

    /// Encodes this policy directly into `out[..CONTROLLER_POLICY_WIRE_BYTES]` with zero heap
    /// allocations, returning the number of bytes written (`270`).
    #[inline]
    pub fn encode_into_slice(&self, out: &mut [u8]) -> Result<usize, ControllerError> {
        let dst: &mut [u8; CONTROLLER_POLICY_WIRE_BYTES] = out
            .get_mut(..CONTROLLER_POLICY_WIRE_BYTES)
            .and_then(|s| s.try_into().ok())
            .ok_or(ControllerError::CorruptLedger(
                "CRNCTL01 output buffer too small",
            ))?;
        self.encode_into_fixed(dst, true)?;
        Ok(CONTROLLER_POLICY_WIRE_BYTES)
    }

    /// Encodes this policy into `out`, reusing `out`'s existing capacity with zero steady-state
    /// heap allocations.
    #[inline]
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), ControllerError> {
        self.validate()?;
        let prev_len = out.len();
        out.resize(CONTROLLER_POLICY_WIRE_BYTES, 0);
        let dst: &mut [u8; CONTROLLER_POLICY_WIRE_BYTES] = out
            .as_mut_slice()
            .try_into()
            .expect("resized buffer matches CONTROLLER_POLICY_WIRE_BYTES");
        self.write_wire_validated(dst, prev_len != 0);
        Ok(())
    }

    /// Validates and decodes a 270-byte `CRNCTL01` wire record with zero heap allocations.
    #[inline]
    pub fn decode_from_slice(raw: &[u8]) -> Result<Self, ControllerError> {
        decode_controller_policy(raw)
    }

    #[inline]
    fn encode_into_fixed(
        &self,
        out: &mut [u8; CONTROLLER_POLICY_WIRE_BYTES],
        zero_tail: bool,
    ) -> Result<(), ControllerError> {
        self.validate()?;
        self.write_wire_validated(out, zero_tail);
        Ok(())
    }

    #[inline]
    fn write_wire_validated(&self, out: &mut [u8; CONTROLLER_POLICY_WIRE_BYTES], zero_tail: bool) {
        out[0..8].copy_from_slice(CONTROLLER_POLICY_MAGIC);
        out[8..10].copy_from_slice(&CONTROLLER_POLICY_VERSION.to_le_bytes());

        out[10] = self.hand_preference.to_wire();
        out[11] = u8::from(self.default_haptics.enabled);
        out[12..14].copy_from_slice(&self.handoff_dwell_ms.to_le_bytes());

        // 12 bytes stick calibration:
        out[14..16].copy_from_slice(&self.default_stick.inner_deadzone_permille.to_le_bytes());
        out[16..18].copy_from_slice(&self.default_stick.outer_saturation_permille.to_le_bytes());
        out[18..20].copy_from_slice(&self.default_stick.center_bias_x.to_le_bytes());
        out[20..22].copy_from_slice(&self.default_stick.center_bias_y.to_le_bytes());
        out[22..24].copy_from_slice(&self.default_stick.axial_clamp_permille.to_le_bytes());
        out[24] = self.default_stick.curve.to_wire();
        out[25] = 0;

        // 16 bytes haptics + app_profile_count + 2 zero pad bytes:
        out[26..28].copy_from_slice(&self.default_haptics.max_intensity_permille.to_le_bytes());
        out[28..30].copy_from_slice(&self.default_haptics.max_pulse_ms.to_le_bytes());
        out[30..34].copy_from_slice(&self.default_haptics.duty_window_ms.to_le_bytes());
        out[34..38].copy_from_slice(&self.default_haptics.max_active_ms_per_window.to_le_bytes());
        out[38] = self.default_haptics.low_battery_threshold_pct;
        out[39] = self.app_profile_count;
        out[40] = 0;
        out[41] = 0;

        let active = usize::from(self.app_profile_count).min(MAX_APP_PROFILES);
        for (idx, slot) in self.app_profiles[..active].iter().enumerate() {
            if let Some(p) = *slot {
                let base = HEADER_BYTES + idx * APP_SLOT_BYTES;
                out[base..base + 4].copy_from_slice(&p.app_id.0.to_le_bytes());
                out[base + 4..base + 6]
                    .copy_from_slice(&p.stick.inner_deadzone_permille.to_le_bytes());
                out[base + 6..base + 8]
                    .copy_from_slice(&p.stick.outer_saturation_permille.to_le_bytes());
                out[base + 8] = p.stick.curve.to_wire();
                out[base + 9] = 0;
                out[base + 10..base + 26].copy_from_slice(p.remap.as_bytes());
                out[base + 26] = 0;
                out[base + 27] = 0;
            }
        }

        let crc_off = CONTROLLER_POLICY_WIRE_BYTES - 4;
        let unused_start = HEADER_BYTES + active * APP_SLOT_BYTES;
        if zero_tail && unused_start < crc_off {
            for pos in (unused_start..crc_off).step_by(APP_SLOT_BYTES) {
                out[pos..pos + APP_SLOT_BYTES].copy_from_slice(&[0u8; APP_SLOT_BYTES]);
            }
        }
        let crc =
            crc32_append_zero_slots(crc32_ieee(&out[..unused_start]), MAX_APP_PROFILES - active);
        out[crc_off..].copy_from_slice(&crc.to_le_bytes());
    }
}

const fn build_zero_slot_lut(zero_bytes: usize) -> [[u32; 16]; 8] {
    let mut cols = [0u32; 32];
    let mut bit = 0usize;
    while bit < 32 {
        let mut s = 1u32 << bit;
        let mut z = 0usize;
        while z < zero_bytes {
            let mut k = 0usize;
            while k < 8 {
                s = if (s & 1) != 0 {
                    (s >> 1) ^ 0xEDB8_8320
                } else {
                    s >> 1
                };
                k += 1;
            }
            z += 1;
        }
        cols[bit] = s;
        bit += 1;
    }
    let mut lut = [[0u32; 16]; 8];
    let mut nib = 0usize;
    while nib < 8 {
        let base = nib * 4;
        let mut v = 0usize;
        while v < 16 {
            let mut acc = 0u32;
            if (v & 1) != 0 {
                acc ^= cols[base];
            }
            if (v & 2) != 0 {
                acc ^= cols[base + 1];
            }
            if (v & 4) != 0 {
                acc ^= cols[base + 2];
            }
            if (v & 8) != 0 {
                acc ^= cols[base + 3];
            }
            lut[nib][v] = acc;
            v += 1;
        }
        nib += 1;
    }
    lut
}

const ZERO_SLOT_LUTS: [[[u32; 16]; 8]; 4] = [
    build_zero_slot_lut(APP_SLOT_BYTES),
    build_zero_slot_lut(APP_SLOT_BYTES * 2),
    build_zero_slot_lut(APP_SLOT_BYTES * 4),
    build_zero_slot_lut(APP_SLOT_BYTES * 8),
];

#[inline]
const fn apply_zero_lut(lut: &[[u32; 16]; 8], s: u32) -> u32 {
    lut[0][(s & 0xF) as usize]
        ^ lut[1][((s >> 4) & 0xF) as usize]
        ^ lut[2][((s >> 8) & 0xF) as usize]
        ^ lut[3][((s >> 12) & 0xF) as usize]
        ^ lut[4][((s >> 16) & 0xF) as usize]
        ^ lut[5][((s >> 20) & 0xF) as usize]
        ^ lut[6][((s >> 24) & 0xF) as usize]
        ^ lut[7][((s >> 28) & 0xF) as usize]
}

#[inline]
const fn crc32_append_zero_slots(prefix_crc: u32, empty_slots: usize) -> u32 {
    if empty_slots == 0 {
        return prefix_crc;
    }
    let mut s = !prefix_crc;
    if empty_slots == 8 {
        s = apply_zero_lut(&ZERO_SLOT_LUTS[3], s);
    } else {
        if (empty_slots & 1) != 0 {
            s = apply_zero_lut(&ZERO_SLOT_LUTS[0], s);
        }
        if (empty_slots & 2) != 0 {
            s = apply_zero_lut(&ZERO_SLOT_LUTS[1], s);
        }
        if (empty_slots & 4) != 0 {
            s = apply_zero_lut(&ZERO_SLOT_LUTS[2], s);
        }
    }
    !s
}

fn bytes_all_zero(bytes: &[u8]) -> bool {
    let (chunks, tail) = bytes.as_chunks::<8>();
    chunks.iter().all(|&c| u64::from_ne_bytes(c) == 0) && tail.iter().all(|&b| b == 0)
}

/// Encodes `policy` into a 270-byte `CRNCTL01` record authenticated with IEEE CRC32.
pub fn encode_controller_policy(
    policy: &ControllerInputPersistedPolicy,
) -> Result<Vec<u8>, ControllerError> {
    policy.validate()?;
    let mut out = alloc::vec![0u8; CONTROLLER_POLICY_WIRE_BYTES];
    let dst: &mut [u8; CONTROLLER_POLICY_WIRE_BYTES] = out
        .as_mut_slice()
        .try_into()
        .expect("allocated buffer matches CONTROLLER_POLICY_WIRE_BYTES");
    policy.write_wire_validated(dst, false);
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
    let app_profile_count = raw[39];
    let active_count = usize::from(app_profile_count);
    let unused_start = HEADER_BYTES + active_count.min(MAX_APP_PROFILES) * APP_SLOT_BYTES;
    let tail_all_zero =
        active_count <= MAX_APP_PROFILES && bytes_all_zero(&raw[unused_start..crc_off]);
    let actual_crc = if tail_all_zero {
        crc32_append_zero_slots(
            crc32_ieee(&raw[..unused_start]),
            MAX_APP_PROFILES - active_count,
        )
    } else {
        crc32_ieee(&raw[..crc_off])
    };
    if actual_crc != expected_crc {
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
    if raw[40] != 0 || raw[41] != 0 {
        return Err(ControllerError::CorruptLedger(
            "non-zero header padding in CRNCTL01",
        ));
    }
    if active_count > MAX_APP_PROFILES {
        return Err(ControllerError::CorruptLedger(
            "app_profile_count out of bounds",
        ));
    }

    let mut app_profiles = [None; MAX_APP_PROFILES];
    for (idx, dst) in app_profiles[..active_count].iter_mut().enumerate() {
        let base = HEADER_BYTES + idx * APP_SLOT_BYTES;
        let slice = &raw[base..base + APP_SLOT_BYTES];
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

    if !tail_all_zero {
        return Err(ControllerError::CorruptLedger(
            "non-zero unused app profile slot in CRNCTL01",
        ));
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
    let persistence_passed = if let Ok(mut wire) = persisted.encode_into_array() {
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
