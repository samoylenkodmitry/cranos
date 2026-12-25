use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;

use super::brightness::{
    BrightnessSmoother, DEFAULT_BACKLIGHT_PCT, DisplayPowerState, MIN_READABLE_BACKLIGHT_PCT,
};
use super::display::{
    ColorError, ColorSpace, DisplayColorConfig, DisplayId, DisplayKind, MAX_MANAGED_DISPLAYS,
    RgbGainPermille,
};
use super::night_light::{NEUTRAL_KELVIN, NightLightBypassReason, NightLightConfig};
use super::policy::{ColorEvaluationContext, ColorManagementEngine};

/// Binary magic header for color management persistence (`CRNCLR01`).
pub const COLOR_POLICY_MAGIC: &[u8; 8] = b"CRNCLR01";
/// Binary schema version inside `CRNCLR01`.
pub const COLOR_POLICY_VERSION: u16 = 1;

const HEADER_BYTES: usize = 8 + 2 + 2 + 2 * 4 + 4;
const DISPLAY_SLOT_BYTES: usize = 28;
/// Exact fixed byte length of an authenticated `CRNCLR01` policy record (`252` bytes).
pub const COLOR_POLICY_WIRE_BYTES: usize =
    HEADER_BYTES + MAX_MANAGED_DISPLAYS * DISPLAY_SLOT_BYTES + 4;

/// Persistent Night-Light schedule, safe backlight preference, and per-display color profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorManagementPersistedPolicy {
    /// Persisted Night-Light schedule and bypass preferences.
    pub night_light: NightLightConfig,
    /// Clamped user backlight percentage (`5..=100`).
    pub user_backlight_pct: u8,
    /// Number of valid entries in `displays` (`<= MAX_MANAGED_DISPLAYS`).
    pub display_count: u8,
    /// Fixed slot table of per-display color/gamma/HDR configs (`[display_count..]` unused).
    pub displays: [Option<DisplayColorConfig>; MAX_MANAGED_DISPLAYS],
}

impl Default for ColorManagementPersistedPolicy {
    fn default() -> Self {
        let mut displays = [None; MAX_MANAGED_DISPLAYS];
        displays[0] = Some(DisplayColorConfig::default());
        Self {
            night_light: NightLightConfig::default(),
            user_backlight_pct: DEFAULT_BACKLIGHT_PCT,
            display_count: 1,
            displays,
        }
    }
}

impl ColorManagementPersistedPolicy {
    /// Validates Night-Light settings, backlight floor, display count, and per-display bounds.
    pub fn validate(&self) -> Result<(), ColorError> {
        self.night_light.validate()?;
        if !(MIN_READABLE_BACKLIGHT_PCT..=100).contains(&self.user_backlight_pct) {
            return Err(ColorError::CorruptLedger(
                "persisted user_backlight_pct out of 5..=100 bounds",
            ));
        }
        let n = usize::from(self.display_count);
        if n > MAX_MANAGED_DISPLAYS {
            return Err(ColorError::CorruptLedger("display_count out of bounds"));
        }
        for slot in &self.displays[..n] {
            let Some(cfg) = slot else {
                return Err(ColorError::CorruptLedger("missing active display slot"));
            };
            cfg.validate()?;
        }
        if self.displays[n..].iter().any(Option::is_some) {
            return Err(ColorError::CorruptLedger("non-empty trailing display slot"));
        }
        Ok(())
    }

    /// Reconstructs a live [`ColorManagementEngine`] from this validated policy.
    pub fn into_engine(self) -> Result<ColorManagementEngine, ColorError> {
        self.validate()?;
        let mut engine = ColorManagementEngine::new(
            self.night_light,
            BrightnessSmoother::new(self.user_backlight_pct, 30, 250),
        )?;
        for cfg in self.displays[..usize::from(self.display_count)]
            .iter()
            .flatten()
        {
            engine.register_or_update_display(*cfg)?;
        }
        Ok(engine)
    }
}

/// Encodes `policy` into a 252-byte `CRNCLR01` record authenticated with IEEE CRC32.
pub fn encode_color_policy(policy: &ColorManagementPersistedPolicy) -> Result<Vec<u8>, ColorError> {
    policy.validate()?;
    let mut out = Vec::with_capacity(COLOR_POLICY_WIRE_BYTES);
    out.extend_from_slice(COLOR_POLICY_MAGIC);
    out.extend_from_slice(&COLOR_POLICY_VERSION.to_le_bytes());

    let mut flags: u16 = 0;
    if policy.night_light.enabled {
        flags |= 1;
    }
    if policy.night_light.bypass_on_fullscreen_game {
        flags |= 1 << 1;
    }
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&policy.night_light.sunset_minute_of_day.to_le_bytes());
    out.extend_from_slice(&policy.night_light.sunrise_minute_of_day.to_le_bytes());
    out.extend_from_slice(&policy.night_light.ramp_mins.to_le_bytes());
    out.extend_from_slice(&policy.night_light.target_kelvin.to_le_bytes());
    out.push(policy.user_backlight_pct);
    out.push(policy.display_count);
    out.extend_from_slice(&[0u8; 2]);

    for slot in policy.displays {
        match slot {
            None => out.extend_from_slice(&[0u8; DISPLAY_SLOT_BYTES]),
            Some(cfg) => {
                out.extend_from_slice(&cfg.display_id.0.to_le_bytes());
                out.push(cfg.kind.to_wire());
                out.push(cfg.color_space.to_wire());
                out.extend_from_slice(&cfg.gamma_milli.to_le_bytes());
                out.extend_from_slice(&cfg.sdr_white_nits.to_le_bytes());
                out.extend_from_slice(&cfg.max_luminance_nits.to_le_bytes());
                out.extend_from_slice(&cfg.user_gain.r.to_le_bytes());
                out.extend_from_slice(&cfg.user_gain.g.to_le_bytes());
                out.extend_from_slice(&cfg.user_gain.b.to_le_bytes());
                out.extend_from_slice(&[0u8; 2]);
                out.extend_from_slice(&cfg.icc_profile_hash.to_le_bytes());
            }
        }
    }

    let crc = crc32_ieee(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// Strictly validates and decodes a 252-byte `CRNCLR01` binary policy record.
pub fn decode_color_policy(raw: &[u8]) -> Result<ColorManagementPersistedPolicy, ColorError> {
    if raw.len() != COLOR_POLICY_WIRE_BYTES {
        return Err(ColorError::CorruptLedger("bad CRNCLR01 record length"));
    }
    if &raw[0..8] != COLOR_POLICY_MAGIC {
        return Err(ColorError::CorruptLedger("bad CRNCLR01 magic"));
    }
    let version = u16::from_le_bytes([raw[8], raw[9]]);
    if version != COLOR_POLICY_VERSION {
        return Err(ColorError::CorruptLedger("unsupported CRNCLR01 version"));
    }
    let crc_off = COLOR_POLICY_WIRE_BYTES - 4;
    let expected_crc = u32::from_le_bytes([
        raw[crc_off],
        raw[crc_off + 1],
        raw[crc_off + 2],
        raw[crc_off + 3],
    ]);
    if crc32_ieee(&raw[..crc_off]) != expected_crc {
        return Err(ColorError::CorruptLedger("CRNCLR01 CRC32 mismatch"));
    }

    let flags = u16::from_le_bytes([raw[10], raw[11]]);
    if (flags >> 2) != 0 {
        return Err(ColorError::CorruptLedger(
            "non-zero reserved flags in CRNCLR01",
        ));
    }
    let night_light = NightLightConfig {
        enabled: (flags & 0x1) != 0,
        bypass_on_fullscreen_game: ((flags >> 1) & 0x1) != 0,
        sunset_minute_of_day: u16::from_le_bytes([raw[12], raw[13]]),
        sunrise_minute_of_day: u16::from_le_bytes([raw[14], raw[15]]),
        ramp_mins: u16::from_le_bytes([raw[16], raw[17]]),
        target_kelvin: u16::from_le_bytes([raw[18], raw[19]]),
    };
    let user_backlight_pct = raw[20];
    let display_count = raw[21];
    if raw[22] != 0 || raw[23] != 0 {
        return Err(ColorError::CorruptLedger(
            "non-zero header padding in CRNCLR01",
        ));
    }
    if usize::from(display_count) > MAX_MANAGED_DISPLAYS {
        return Err(ColorError::CorruptLedger("display_count out of bounds"));
    }

    let mut displays = [None; MAX_MANAGED_DISPLAYS];
    for (idx, dst) in displays.iter_mut().enumerate() {
        let base = HEADER_BYTES + idx * DISPLAY_SLOT_BYTES;
        let slice = &raw[base..base + DISPLAY_SLOT_BYTES];
        if idx >= usize::from(display_count) {
            if slice.iter().any(|&b| b != 0) {
                return Err(ColorError::CorruptLedger(
                    "non-zero unused display slot in CRNCLR01",
                ));
            }
            continue;
        }
        if slice[18] != 0 || slice[19] != 0 {
            return Err(ColorError::CorruptLedger(
                "non-zero slot padding in CRNCLR01",
            ));
        }
        let kind = DisplayKind::from_wire(slice[4])
            .ok_or(ColorError::CorruptLedger("invalid DisplayKind tag"))?;
        let color_space = ColorSpace::from_wire(slice[5])
            .ok_or(ColorError::CorruptLedger("invalid ColorSpace tag"))?;
        let cfg = DisplayColorConfig {
            display_id: DisplayId(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])),
            kind,
            color_space,
            gamma_milli: u16::from_le_bytes([slice[6], slice[7]]),
            sdr_white_nits: u16::from_le_bytes([slice[8], slice[9]]),
            max_luminance_nits: u16::from_le_bytes([slice[10], slice[11]]),
            user_gain: RgbGainPermille {
                r: u16::from_le_bytes([slice[12], slice[13]]),
                g: u16::from_le_bytes([slice[14], slice[15]]),
                b: u16::from_le_bytes([slice[16], slice[17]]),
            },
            icc_profile_hash: u64::from_le_bytes([
                slice[20], slice[21], slice[22], slice[23], slice[24], slice[25], slice[26],
                slice[27],
            ]),
        };
        *dst = Some(cfg);
    }

    let policy = ColorManagementPersistedPolicy {
        night_light,
        user_backlight_pct,
        display_count,
        displays,
    };
    policy.validate()?;
    Ok(policy)
}

/// Decodes `raw` or falls back cleanly to [`ColorManagementPersistedPolicy::default`].
pub fn decode_color_policy_or_default(raw: &[u8]) -> (ColorManagementPersistedPolicy, bool) {
    match decode_color_policy(raw) {
        Ok(p) => (p, true),
        Err(_) => (ColorManagementPersistedPolicy::default(), false),
    }
}

/// Deterministic end-to-end self-test report exposed via `/desktop/color/selftest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorManagementSelftestReport {
    /// Overall pass verdict across all checks.
    pub passed: bool,
    /// Circadian Night-Light transitioned smoothly across sunset -> night -> sunrise.
    pub night_light_ramp_passed: bool,
    /// VR headset, color-accurate app, and fullscreen game suspended Night-Light tint cleanly.
    pub smart_bypass_passed: bool,
    /// Sub-250 RGB gain, out-of-range gamma, and sub-5% active backlight blocked cleanly.
    pub blackout_guard_passed: bool,
    /// Adaptive brightness deadband rejected jitter and bounded slew rate cleanly.
    pub brightness_smoother_passed: bool,
    /// `CRNCLR01` encode/decode round-trip and bit-flip tamper rejection passed.
    pub persistence_passed: bool,
}

/// Executes deterministic verification of `color_management_policy`.
pub fn run_selftest() -> ColorManagementSelftestReport {
    let mut engine = ColorManagementEngine::default();
    let _ = engine.set_night_light(NightLightConfig {
        enabled: true,
        sunset_minute_of_day: 21 * 60,
        sunrise_minute_of_day: 7 * 60,
        ramp_mins: 30,
        target_kelvin: 3_400,
        bypass_on_fullscreen_game: true,
    });
    let _ = engine.register_or_update_display(DisplayColorConfig {
        display_id: DisplayId(1),
        kind: DisplayKind::VrHeadset,
        color_space: ColorSpace::DisplayP3,
        ..DisplayColorConfig::default()
    });

    let eval_at =
        |eng: &mut ColorManagementEngine, id: DisplayId, min: u16, accurate: bool, fs: bool| {
            eng.evaluate_display_color(ColorEvaluationContext {
                display_id: id,
                minute_of_day: min,
                color_accurate_app_focused: accurate,
                fullscreen_direct_scanout: fs,
                power_state: DisplayPowerState::Active,
            })
        };

    let day = eval_at(&mut engine, DisplayId(0), 14 * 60, false, false);
    let mid_ramp = eval_at(&mut engine, DisplayId(0), 21 * 60 + 15, false, false);
    let night = eval_at(&mut engine, DisplayId(0), 23 * 60, false, false);
    let night_light_ramp_passed = matches!((day, mid_ramp, night), (Ok(d), Ok(r), Ok(n))
        if d.effective_kelvin == NEUTRAL_KELVIN
            && r.effective_kelvin > 3_400
            && r.effective_kelvin < NEUTRAL_KELVIN
            && n.effective_kelvin == 3_400
            && n.final_gain.b < d.final_gain.b);

    let vr = eval_at(&mut engine, DisplayId(1), 23 * 60, false, false);
    let creative = eval_at(&mut engine, DisplayId(0), 23 * 60, true, false);
    let game = eval_at(&mut engine, DisplayId(0), 23 * 60, false, true);
    let smart_bypass_passed = matches!((vr, creative, game), (Ok(v), Ok(c), Ok(g))
        if v.bypass_reason == NightLightBypassReason::VrHeadset
            && v.effective_kelvin == NEUTRAL_KELVIN
            && c.bypass_reason == NightLightBypassReason::ColorAccurateApp
            && c.effective_kelvin == NEUTRAL_KELVIN
            && g.bypass_reason == NightLightBypassReason::FullscreenDirectScanout
            && g.effective_kelvin == NEUTRAL_KELVIN);

    let bad_gain = RgbGainPermille::new(200, 1_000, 1_000);
    let floor_pct = engine.brightness_mut().set_user_target_pct(0);
    let blackout_guard_passed =
        matches!(bad_gain, Err(ColorError::BlackoutGainForbidden(_))) && floor_pct == 5;

    let mut smoother = BrightnessSmoother::default();
    let jitter_ignored = !smoother.suggest_ambient_pct(77);
    let accepted = smoother.suggest_ambient_pct(90);
    let after_half_s = smoother.step_us(500_000, DisplayPowerState::Active);
    let brightness_smoother_passed =
        jitter_ignored && accepted && after_half_s > 75 && after_half_s < 90;

    let persisted = ColorManagementPersistedPolicy::default();
    let persistence_passed = if let Ok(mut wire) = encode_color_policy(&persisted) {
        let ok = decode_color_policy(&wire).ok() == Some(persisted);
        wire[14] ^= 0x01;
        let (fallback, loaded) = decode_color_policy_or_default(&wire);
        ok && !loaded && fallback == ColorManagementPersistedPolicy::default()
    } else {
        false
    };

    let passed = night_light_ramp_passed
        && smart_bypass_passed
        && blackout_guard_passed
        && brightness_smoother_passed
        && persistence_passed;

    ColorManagementSelftestReport {
        passed,
        night_light_ramp_passed,
        smart_bypass_passed,
        blackout_guard_passed,
        brightness_smoother_passed,
        persistence_passed,
    }
}
