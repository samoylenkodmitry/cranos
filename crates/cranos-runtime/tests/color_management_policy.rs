use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::color_management_policy::{
    BrightnessSmoother, COLOR_POLICY_MAGIC, COLOR_POLICY_WIRE_BYTES, ColorError,
    ColorEvaluationContext, ColorManagementEngine, ColorManagementPersistedPolicy, ColorSpace,
    DisplayColorConfig, DisplayId, DisplayKind, DisplayPowerState, MAX_GAMMA_MILLI,
    MAX_MANAGED_DISPLAYS, MAX_MAX_LUMINANCE_NITS, MAX_SDR_WHITE_NITS, MIN_GAMMA_MILLI,
    MIN_MAX_LUMINANCE_NITS, MIN_READABLE_BACKLIGHT_PCT, MIN_SAFE_GAIN_PERMILLE, MIN_SDR_WHITE_NITS,
    NEUTRAL_KELVIN, NightLightBypassReason, NightLightConfig, RgbGainPermille, decode_color_policy,
    decode_color_policy_or_default, encode_color_policy, kelvin_to_rgb_permille, run_selftest,
};

struct CountingAlloc;

std::thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs(f: impl FnOnce()) -> usize {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    f();
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.get())
}

#[test]
fn circadian_night_light_smooth_ramp_and_kelvin_rgb_monotonicity() {
    // 1. Kelvin-to-RGB table monotonically warms (g & b strictly rise with Kelvin, >= 250 floor).
    let mut prev = kelvin_to_rgb_permille(2_700);
    assert!(prev.r >= MIN_SAFE_GAIN_PERMILLE);
    assert!(prev.g >= MIN_SAFE_GAIN_PERMILLE);
    assert!(prev.b >= MIN_SAFE_GAIN_PERMILLE);
    for k in (2_750..=6_500).step_by(50) {
        let cur = kelvin_to_rgb_permille(k as u16);
        assert_eq!(cur.r, 1_000);
        assert!(cur.g >= prev.g, "g decreased at {k}K");
        assert!(cur.b >= prev.b, "b decreased at {k}K");
        assert!(cur.b >= MIN_SAFE_GAIN_PERMILLE);
        prev = cur;
    }
    assert_eq!(kelvin_to_rgb_permille(6_500), RgbGainPermille::neutral());

    // 2. Overnight cycle: day -> sunset ramp -> full night -> midnight -> sunrise ramp -> day.
    let mut engine = ColorManagementEngine::default();
    engine
        .set_night_light(NightLightConfig {
            enabled: true,
            sunset_minute_of_day: 21 * 60,
            sunrise_minute_of_day: 7 * 60,
            ramp_mins: 30,
            target_kelvin: 3_400,
            bypass_on_fullscreen_game: true,
        })
        .unwrap();

    let eval_min = |eng: &mut ColorManagementEngine, min: u16| {
        eng.evaluate_display_color(ColorEvaluationContext {
            display_id: DisplayId(0),
            minute_of_day: min,
            color_accurate_app_focused: false,
            fullscreen_direct_scanout: false,
            power_state: DisplayPowerState::Active,
        })
        .unwrap()
    };

    let day_1400 = eval_min(&mut engine, 14 * 60);
    let sunset_start = eval_min(&mut engine, 21 * 60);
    let sunset_mid = eval_min(&mut engine, 21 * 60 + 15);
    let night_2300 = eval_min(&mut engine, 23 * 60);
    let night_0200 = eval_min(&mut engine, 2 * 60);
    let sunrise_mid = eval_min(&mut engine, 6 * 60 + 45);
    let day_0700 = eval_min(&mut engine, 7 * 60);

    assert_eq!(day_1400.effective_kelvin, NEUTRAL_KELVIN);
    assert_eq!(day_1400.bypass_reason, NightLightBypassReason::Disabled);
    assert_eq!(sunset_start.effective_kelvin, NEUTRAL_KELVIN);
    assert_eq!(sunset_mid.effective_kelvin, 4_950);
    assert_eq!(sunset_mid.bypass_reason, NightLightBypassReason::None);
    assert_eq!(night_2300.effective_kelvin, 3_400);
    assert_eq!(night_0200.effective_kelvin, 3_400);
    assert_eq!(sunrise_mid.effective_kelvin, 4_950);
    assert_eq!(day_0700.effective_kelvin, NEUTRAL_KELVIN);

    // Sunset ramp spanning midnight (23:50 -> 00:20) transitions monotonically across 00:00.
    let late_cfg = NightLightConfig {
        enabled: true,
        sunset_minute_of_day: 23 * 60 + 50,
        sunrise_minute_of_day: 6 * 60,
        ramp_mins: 30,
        target_kelvin: 3_000,
        bypass_on_fullscreen_game: true,
    };
    let (k_2355, _) =
        late_cfg.effective_kelvin(DisplayKind::ExternalMonitor, 23 * 60 + 55, false, false);
    let (k_0005, _) = late_cfg.effective_kelvin(DisplayKind::ExternalMonitor, 5, false, false);
    let (k_0025, _) = late_cfg.effective_kelvin(DisplayKind::ExternalMonitor, 25, false, false);
    assert!(k_2355 < NEUTRAL_KELVIN && k_0005 < k_2355 && k_0025 == 3_000);
}

#[test]
fn vr_headset_color_accurate_app_and_fullscreen_game_bypass_night_light() {
    let mut engine = ColorManagementEngine::default();
    engine
        .set_night_light(NightLightConfig {
            enabled: true,
            sunset_minute_of_day: 21 * 60,
            sunrise_minute_of_day: 7 * 60,
            ramp_mins: 30,
            target_kelvin: 3_200,
            bypass_on_fullscreen_game: true,
        })
        .unwrap();

    // Register 4K HDR external monitor (DisplayP3/BT2020) and Quest VR headset.
    engine
        .register_or_update_display(DisplayColorConfig {
            display_id: DisplayId(1),
            kind: DisplayKind::ExternalMonitor,
            color_space: ColorSpace::Bt2020Hdr,
            gamma_milli: 2_200,
            sdr_white_nits: 240,
            max_luminance_nits: 1_000,
            user_gain: RgbGainPermille::neutral(),
            icc_profile_hash: 0xDEAD_BEEF_CAFE_0001,
        })
        .unwrap();
    engine
        .register_or_update_display(DisplayColorConfig {
            display_id: DisplayId(2),
            kind: DisplayKind::VrHeadset,
            color_space: ColorSpace::DisplayP3,
            gamma_milli: 2_200,
            sdr_white_nits: 150,
            max_luminance_nits: 150,
            user_gain: RgbGainPermille::neutral(),
            icc_profile_hash: 0,
        })
        .unwrap();

    // At 23:30: laptop + monitor warm to 3200K, while Quest VR headset bypasses completely.
    let laptop_night = engine
        .evaluate_display_color(ColorEvaluationContext {
            display_id: DisplayId(0),
            minute_of_day: 23 * 60 + 30,
            color_accurate_app_focused: false,
            fullscreen_direct_scanout: false,
            power_state: DisplayPowerState::Active,
        })
        .unwrap();
    assert_eq!(laptop_night.effective_kelvin, 3_200);
    assert_eq!(laptop_night.bypass_reason, NightLightBypassReason::None);

    let monitor_hdr = engine
        .evaluate_display_color(ColorEvaluationContext {
            display_id: DisplayId(1),
            minute_of_day: 23 * 60 + 30,
            color_accurate_app_focused: false,
            fullscreen_direct_scanout: false,
            power_state: DisplayPowerState::Active,
        })
        .unwrap();
    assert_eq!(monitor_hdr.effective_kelvin, 3_200);
    assert_eq!(monitor_hdr.color_space, ColorSpace::Bt2020Hdr);
    assert_eq!(monitor_hdr.sdr_white_scale_permille, 240);

    let vr_night = engine
        .evaluate_display_color(ColorEvaluationContext {
            display_id: DisplayId(2),
            minute_of_day: 23 * 60 + 30,
            color_accurate_app_focused: false,
            fullscreen_direct_scanout: false,
            power_state: DisplayPowerState::Active,
        })
        .unwrap();
    assert_eq!(vr_night.effective_kelvin, NEUTRAL_KELVIN);
    assert_eq!(vr_night.bypass_reason, NightLightBypassReason::VrHeadset);
    assert_eq!(vr_night.final_gain, RgbGainPermille::neutral());

    // Color-accurate creative app focused bypasses Night-Light on external 4K monitor.
    let creative_bypass = engine
        .evaluate_display_color(ColorEvaluationContext {
            display_id: DisplayId(1),
            minute_of_day: 23 * 60 + 30,
            color_accurate_app_focused: true,
            fullscreen_direct_scanout: false,
            power_state: DisplayPowerState::Active,
        })
        .unwrap();
    assert_eq!(creative_bypass.effective_kelvin, NEUTRAL_KELVIN);
    assert_eq!(
        creative_bypass.bypass_reason,
        NightLightBypassReason::ColorAccurateApp
    );

    // Fullscreen direct-scanout game bypasses Night-Light when bypass_on_fullscreen_game == true.
    let game_bypass = engine
        .evaluate_display_color(ColorEvaluationContext {
            display_id: DisplayId(1),
            minute_of_day: 23 * 60 + 30,
            color_accurate_app_focused: false,
            fullscreen_direct_scanout: true,
            power_state: DisplayPowerState::Active,
        })
        .unwrap();
    assert_eq!(game_bypass.effective_kelvin, NEUTRAL_KELVIN);
    assert_eq!(
        game_bypass.bypass_reason,
        NightLightBypassReason::FullscreenDirectScanout
    );
}

#[test]
fn blackout_guards_deny_120_plus_bad_gains_gammas_luminance_and_sub_5pct_backlight() {
    let mut engine = ColorManagementEngine::default();
    let mut denied = 0usize;

    // 1. Over 100 invalid RGB gain / gamma / luminance combinations rejected fail-closed.
    for low in (0..MIN_SAFE_GAIN_PERMILLE).step_by(5) {
        assert!(matches!(
            RgbGainPermille::new(low, 1_000, 1_000),
            Err(ColorError::BlackoutGainForbidden(_))
        ));
        assert!(matches!(
            RgbGainPermille::new(1_000, low, 1_000),
            Err(ColorError::BlackoutGainForbidden(_))
        ));
        assert!(matches!(
            RgbGainPermille::new(1_000, 1_000, low),
            Err(ColorError::BlackoutGainForbidden(_))
        ));
        denied += 3;
    }

    assert!(matches!(
        RgbGainPermille::new(1_001, 1_000, 1_000),
        Err(ColorError::BlackoutGainForbidden(_))
    ));
    denied += 1;

    for &bad_gamma in &[0, 500, MIN_GAMMA_MILLI - 1, MAX_GAMMA_MILLI + 1, 3_500] {
        let cfg = DisplayColorConfig {
            gamma_milli: bad_gamma,
            ..DisplayColorConfig::default()
        };
        assert_eq!(
            engine.register_or_update_display(cfg),
            Err(ColorError::InvalidGammaMilli(bad_gamma))
        );
        denied += 1;
    }

    for (sdr, max_nits) in [
        (MIN_SDR_WHITE_NITS - 1, 400),
        (MAX_SDR_WHITE_NITS + 1, 1_000),
        (100, MIN_MAX_LUMINANCE_NITS - 1),
        (400, MAX_MAX_LUMINANCE_NITS + 1),
        (350, 300),
    ] {
        let cfg = DisplayColorConfig {
            sdr_white_nits: sdr,
            max_luminance_nits: max_nits,
            ..DisplayColorConfig::default()
        };
        assert!(matches!(
            engine.register_or_update_display(cfg),
            Err(ColorError::InvalidLuminance(_))
        ));
        denied += 1;
    }

    assert!(denied >= 150);

    // 2. Composing minimum legal user gain (250) with warmest 2700K Night-Light never dips < 250!
    let warm_floor = RgbGainPermille::new(250, 250, 250)
        .unwrap()
        .compose_safe(kelvin_to_rgb_permille(2_700));
    assert!(warm_floor.r >= MIN_SAFE_GAIN_PERMILLE);
    assert!(warm_floor.g >= MIN_SAFE_GAIN_PERMILLE);
    assert!(warm_floor.b >= MIN_SAFE_GAIN_PERMILLE);

    // 3. Interactive backlight below 5% clamps up to 5%; ONLY DisplayBlanked outputs 0%.
    for raw in 0..MIN_READABLE_BACKLIGHT_PCT {
        assert_eq!(engine.brightness_mut().set_user_target_pct(raw), 5);
        assert_eq!(
            engine
                .brightness_mut()
                .step_us(3_000_000, DisplayPowerState::Active),
            5
        );
        let active_out = engine
            .evaluate_display_color(ColorEvaluationContext {
                display_id: DisplayId(0),
                minute_of_day: 12 * 60,
                color_accurate_app_focused: false,
                fullscreen_direct_scanout: false,
                power_state: DisplayPowerState::Active,
            })
            .unwrap();
        assert_eq!(active_out.backlight_pct, 5);
    }

    let blanked = engine
        .evaluate_display_color(ColorEvaluationContext {
            display_id: DisplayId(0),
            minute_of_day: 12 * 60,
            color_accurate_app_focused: false,
            fullscreen_direct_scanout: false,
            power_state: DisplayPowerState::DisplayBlanked,
        })
        .unwrap();
    assert_eq!(blanked.backlight_pct, 0);
}

#[test]
fn brightness_smoother_rejects_ambient_jitter_and_limits_slew_rate() {
    let mut smoother = BrightnessSmoother::new(60, 30, 200);

    // Ambient oscillations inside +/-3% deadband (58..=62%) are ignored cleanly.
    for &ambient in &[58, 62, 59, 61, 60] {
        assert!(!smoother.suggest_ambient_pct(ambient));
        assert_eq!(smoother.target_pct(), 60);
    }

    // Large ambient step (60% -> 90%) is accepted and ramps smoothly at 20%/s (never jumps!).
    assert!(smoother.suggest_ambient_pct(90));
    let mut prev = smoother.current_pct();
    for _ in 0..10 {
        let next = smoother.step_us(100_000, DisplayPowerState::Active);
        assert!(
            next >= prev && next <= prev + 3,
            "step jumped {prev} -> {next}"
        );
        prev = next;
    }
    assert!(
        (78..=82).contains(&prev),
        "expected ~80% after 1.0s at 20%/s, got {prev}%"
    );

    for _ in 0..10 {
        prev = smoother.step_us(100_000, DisplayPowerState::Active);
    }
    assert_eq!(prev, 90);
}

#[test]
fn hot_path_5000_display_color_and_brightness_evaluations_zero_heap_allocations() {
    let mut engine = ColorManagementEngine::default();
    engine
        .set_night_light(NightLightConfig {
            enabled: true,
            sunset_minute_of_day: 21 * 60,
            sunrise_minute_of_day: 7 * 60,
            ramp_mins: 30,
            target_kelvin: 3_400,
            bypass_on_fullscreen_game: true,
        })
        .unwrap();
    engine
        .register_or_update_display(DisplayColorConfig {
            display_id: DisplayId(1),
            kind: DisplayKind::ExternalMonitor,
            color_space: ColorSpace::Bt2020Hdr,
            gamma_milli: 2_200,
            sdr_white_nits: 220,
            max_luminance_nits: 1_000,
            user_gain: RgbGainPermille::new(980, 990, 970).unwrap(),
            icc_profile_hash: 42,
        })
        .unwrap();
    engine
        .register_or_update_display(DisplayColorConfig {
            display_id: DisplayId(2),
            kind: DisplayKind::VrHeadset,
            color_space: ColorSpace::DisplayP3,
            ..DisplayColorConfig::default()
        })
        .unwrap();

    let allocs = measure_allocs(|| {
        for i in 0..5_000u64 {
            let id = DisplayId((i % 3) as u32);
            let min = ((i * 7) % 1_440) as u16;
            if i % 40 == 0 {
                let target = (20 + (i % 75)) as u8;
                let _ = engine.brightness_mut().suggest_ambient_pct(target);
            }
            let _ = engine
                .brightness_mut()
                .step_us(8_333, DisplayPowerState::Active);
            let out = engine
                .evaluate_display_color(ColorEvaluationContext {
                    display_id: id,
                    minute_of_day: min,
                    color_accurate_app_focused: (i % 13) == 0,
                    fullscreen_direct_scanout: (i % 17) == 0,
                    power_state: DisplayPowerState::Active,
                })
                .expect("registered display must evaluate cleanly");
            assert!(out.final_gain.b >= MIN_SAFE_GAIN_PERMILLE);
            assert!(out.backlight_pct >= MIN_READABLE_BACKLIGHT_PCT);
        }
    });

    assert_eq!(allocs, 0, "hot path performed {allocs} heap allocations");
    assert_eq!(engine.evaluations(), 5_000);
}

#[test]
fn crnclr01_persistence_round_trip_every_byte_tamper_rejection_and_selftest() {
    let mut displays = [None; MAX_MANAGED_DISPLAYS];
    displays[0] = Some(DisplayColorConfig {
        display_id: DisplayId(0),
        kind: DisplayKind::InternalLaptopPanel,
        color_space: ColorSpace::DisplayP3,
        gamma_milli: 2_200,
        sdr_white_nits: 200,
        max_luminance_nits: 500,
        user_gain: RgbGainPermille::new(980, 990, 960).unwrap(),
        icc_profile_hash: 0x1122_3344_5566_7788,
    });
    displays[1] = Some(DisplayColorConfig {
        display_id: DisplayId(2),
        kind: DisplayKind::VrHeadset,
        color_space: ColorSpace::Srgb,
        gamma_milli: 2_150,
        sdr_white_nits: 140,
        max_luminance_nits: 140,
        user_gain: RgbGainPermille::neutral(),
        icc_profile_hash: 0,
    });

    let persisted = ColorManagementPersistedPolicy {
        night_light: NightLightConfig {
            enabled: true,
            sunset_minute_of_day: 20 * 60 + 45,
            sunrise_minute_of_day: 6 * 60 + 30,
            ramp_mins: 45,
            target_kelvin: 3_600,
            bypass_on_fullscreen_game: true,
        },
        user_backlight_pct: 68,
        display_count: 2,
        displays,
    };

    let wire = encode_color_policy(&persisted).expect("valid policy encodes");
    assert_eq!(wire.len(), COLOR_POLICY_WIRE_BYTES);
    assert_eq!(&wire[0..8], COLOR_POLICY_MAGIC);
    assert_eq!(decode_color_policy(&wire), Ok(persisted));

    let restored = persisted.into_engine().expect("rebuilds engine cleanly");
    assert_eq!(restored.display_count(), 2);
    assert_eq!(restored.brightness().user_target_pct(), 68);
    assert_eq!(restored.night_light().target_kelvin, 3_600);

    // Every single bit flip across all 252 wire bytes rejects fail-closed cleanly.
    for idx in 0..wire.len() {
        let mut tampered = wire.clone();
        tampered[idx] ^= 0x01;
        assert!(
            matches!(
                decode_color_policy(&tampered),
                Err(ColorError::CorruptLedger(_))
            ),
            "bit flip at byte {idx} must fail validation"
        );
        let (fallback, loaded) = decode_color_policy_or_default(&tampered);
        assert!(!loaded);
        assert_eq!(fallback, ColorManagementPersistedPolicy::default());
    }

    assert!(matches!(
        decode_color_policy(&wire[..wire.len() - 1]),
        Err(ColorError::CorruptLedger(_))
    ));
    let mut longer = wire.clone();
    longer.push(0);
    assert!(matches!(
        decode_color_policy(&longer),
        Err(ColorError::CorruptLedger(_))
    ));

    let report = run_selftest();
    assert!(report.passed);
    assert!(report.night_light_ramp_passed);
    assert!(report.smart_bypass_passed);
    assert!(report.blackout_guard_passed);
    assert!(report.brightness_smoother_passed);
    assert!(report.persistence_passed);
}
