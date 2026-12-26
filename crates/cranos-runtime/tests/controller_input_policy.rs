use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::controller_input_policy::{
    AppControlProfile, AppId, ButtonId, ButtonRemapTable, CONTROLLER_POLICY_MAGIC,
    CONTROLLER_POLICY_WIRE_BYTES, ControllerError, ControllerFrameInput, ControllerInputEngine,
    ControllerInputPersistedPolicy, ControllerKind, HandPreference, HandSide, HapticsCommand,
    HapticsSafetyConfig, HapticsSafetyState, ResponseCurve, StickCalibration, VrControllerAim,
    VrPointerArbitrator, decode_controller_policy, decode_controller_policy_or_default,
    encode_controller_policy, run_selftest,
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
fn anti_drift_deadzones_curves_are_monotonic_and_overflow_safe() {
    // Biased worn stick resting at (1800, -2100) stays strictly at (0, 0) inside 15% deadzone.
    let cal = StickCalibration {
        inner_deadzone_permille: 150,
        outer_saturation_permille: 950,
        center_bias_x: 1_800,
        center_bias_y: -2_100,
        axial_clamp_permille: 30,
        curve: ResponseCurve::Linear,
    };
    assert!(cal.validate().is_ok());

    for dx in (-2_500i16..=2_500).step_by(500) {
        for dy in (-2_500i16..=2_500).step_by(500) {
            if i64::from(dx) * i64::from(dx) + i64::from(dy) * i64::from(dy) <= 4_800_i64 * 4_800 {
                let out = cal.shape_stick(1_800 + dx, -2_100 + dy);
                assert_eq!(out, (0, 0), "drift inside deadzone at ({dx},{dy})");
            }
        }
    }

    // All three integer curves are strictly non-decreasing along active sweep & hit full scale.
    for curve in [
        ResponseCurve::Linear,
        ResponseCurve::PrecisionCubic,
        ResponseCurve::FastSnap,
    ] {
        let c = StickCalibration {
            inner_deadzone_permille: 120,
            outer_saturation_permille: 950,
            center_bias_x: 0,
            center_bias_y: 0,
            axial_clamp_permille: 0,
            curve,
        };
        let mut prev_x = 0i16;
        for raw in (0..=32_767i32).step_by(256) {
            let (sx, sy) = c.shape_stick(raw as i16, 0);
            assert_eq!(sy, 0);
            assert!(
                sx >= prev_x,
                "non-monotonic {curve:?} at {raw}: {prev_x} -> {sx}"
            );
            prev_x = sx;
        }
        assert_eq!(c.shape_stick(32_767, 0), (32_767, 0));
    }

    // Shape separation at mid-travel: PrecisionCubic < Linear < FastSnap.
    let mid_raw = 18_000i16;
    let lin = StickCalibration {
        curve: ResponseCurve::Linear,
        ..StickCalibration::default()
    }
    .shape_stick(mid_raw, 0)
    .0;
    let cubic = StickCalibration {
        curve: ResponseCurve::PrecisionCubic,
        ..StickCalibration::default()
    }
    .shape_stick(mid_raw, 0)
    .0;
    let snap = StickCalibration {
        curve: ResponseCurve::FastSnap,
        ..StickCalibration::default()
    }
    .shape_stick(mid_raw, 0)
    .0;
    assert!(cubic < lin && lin < snap, "{cubic} < {lin} < {snap}");

    // Extreme i16::MIN/MAX + max bias never overflows or panics.
    let ext = StickCalibration {
        inner_deadzone_permille: 200,
        outer_saturation_permille: 900,
        center_bias_x: -6_000,
        center_bias_y: 6_000,
        axial_clamp_permille: 20,
        curve: ResponseCurve::PrecisionCubic,
    };
    for &x in &[i16::MIN, i16::MIN + 1, 0, i16::MAX - 1, i16::MAX] {
        for &y in &[i16::MIN, i16::MIN + 1, 0, i16::MAX - 1, i16::MAX] {
            let (ox, oy) = ext.shape_stick(x, y);
            assert!(ox >= -32_767 && oy >= -32_767);
        }
    }

    // Invalid deadzones / bias rejected cleanly.
    assert!(matches!(
        StickCalibration {
            inner_deadzone_permille: 401,
            ..StickCalibration::default()
        }
        .validate(),
        Err(ControllerError::InvalidDeadzone(_))
    ));
    assert!(matches!(
        StickCalibration {
            outer_saturation_permille: 699,
            ..StickCalibration::default()
        }
        .validate(),
        Err(ControllerError::InvalidDeadzone(_))
    ));
    assert!(matches!(
        StickCalibration {
            center_bias_x: 6_001,
            ..StickCalibration::default()
        }
        .validate(),
        Err(ControllerError::InvalidCenterBias(_))
    ));
}

#[test]
fn vr_pointer_arbitrator_supports_single_hand_clicks_and_blocks_mid_drag_stealing() {
    let mut arbiter = VrPointerArbitrator::new(HandPreference::PreferRight, 250).unwrap();

    let aim = |x: i16, y: i16, trig: bool, grip: bool| VrControllerAim {
        connected: true,
        tracked: true,
        aim_hit: true,
        hit_x_permille: x,
        hit_y_permille: y,
        trigger_pressed: trig,
        grip_pressed: grip,
    };

    // 1. Single-hand Left pointing & clicking works IMMEDIATELY even with PreferRight!
    let left_click = arbiter.arbitrate(
        1_000,
        aim(320, 480, true, false),
        VrControllerAim::default(),
    );
    assert_eq!(left_click.dominant_hand, Some(HandSide::Left));
    assert!(left_click.cursor_active);
    assert_eq!(
        (left_click.cursor_x_permille, left_click.cursor_y_permille),
        (320, 480)
    );
    assert!(left_click.primary_click_down);

    // 2. While Left is mid-drag (trigger held), moving OR clicking Right does NOT yank cursor!
    let dragged = arbiter.arbitrate(
        1_300,
        aim(350, 500, true, false),
        aim(900, 100, true, false),
    );
    assert_eq!(dragged.dominant_hand, Some(HandSide::Left));
    assert_eq!(
        (dragged.cursor_x_permille, dragged.cursor_y_permille),
        (350, 500)
    );

    // 3. Release Left; within dwell (< 250ms), spurious Right movement keeps Left cursor steady.
    let released = arbiter.arbitrate(
        1_320,
        aim(350, 500, false, false),
        aim(900, 100, false, false),
    );
    assert_eq!(released.dominant_hand, Some(HandSide::Left));

    // After dwell window (250 ms), explicit fresh Right trigger edge hands off cleanly!
    let right_handoff = arbiter.arbitrate(
        1_600,
        aim(350, 500, false, false),
        aim(880, 220, true, false),
    );
    assert_eq!(right_handoff.dominant_hand, Some(HandSide::Right));
    assert!(right_handoff.handed_off);
    assert!(right_handoff.primary_click_down);
    assert_eq!(
        (
            right_handoff.cursor_x_permille,
            right_handoff.cursor_y_permille
        ),
        (880, 220)
    );

    // Neither hand pointing cleanly disables cursor and drops click state.
    let idle = arbiter.arbitrate(
        1_700,
        VrControllerAim::default(),
        VrControllerAim::default(),
    );
    assert_eq!(idle.dominant_hand, None);
    assert!(!idle.cursor_active);
    assert!(!idle.primary_click_down);
}

#[test]
fn per_app_button_remap_flushes_held_buttons_on_focus_switch_exit_and_disconnect() {
    let mut engine = ControllerInputEngine::default();
    let mut app_remap = ButtonRemapTable::identity();
    app_remap.set_remap(ButtonId(0), ButtonId(3)).unwrap();
    app_remap.set_remap(ButtonId(1), ButtonId(4)).unwrap();

    engine
        .set_app_profile(AppControlProfile {
            app_id: AppId(101),
            stick: StickCalibration::default(),
            remap: app_remap,
        })
        .unwrap();

    let base = ControllerFrameInput {
        controller_id: 7,
        kind: ControllerKind::XboxGamepad,
        connected: true,
        timestamp_ms: 1_000,
        battery_pct: 80,
        raw_left_x: 0,
        raw_left_y: 0,
        raw_right_x: 0,
        raw_right_y: 0,
        buttons_mask: (1 << 0) | (1 << 1),
        focused_app_id: AppId(101),
        lock_screen: false,
        vr_paused: false,
        app_exiting: false,
        requested_haptic_intensity_permille: 0,
        requested_haptic_duration_ms: 0,
    };

    // In app 101, holding physical 0+1 emits mapped bits 3+4.
    let out1 = engine.process_controller_frame(&base).unwrap();
    assert_eq!(out1.mapped_buttons_mask, (1 << 3) | (1 << 4));
    assert_eq!(out1.flushed_release_mask, 0);

    // Focus switches to desktop (AppId(0)) while physical 0+1 stay held: old mapped 3+4 flush!
    let mut switched = base;
    switched.timestamp_ms = 1_008;
    switched.focused_app_id = AppId(0);
    let out2 = engine.process_controller_frame(&switched).unwrap();
    assert_eq!(out2.flushed_release_mask, (1 << 3) | (1 << 4));
    assert_eq!(out2.mapped_buttons_mask, 0);

    // Pressing button 2 in AppId(0) maps normally, then controller disconnect flushes button 2.
    switched.timestamp_ms = 1_016;
    switched.buttons_mask = 1 << 2;
    let out3 = engine.process_controller_frame(&switched).unwrap();
    assert_eq!(out3.mapped_buttons_mask, 1 << 2);

    switched.timestamp_ms = 1_024;
    switched.connected = false;
    let out4 = engine.process_controller_frame(&switched).unwrap();
    assert_eq!(out4.flushed_release_mask, 1 << 2);
    assert_eq!(out4.mapped_buttons_mask, 0);
    assert_eq!(engine.stuck_buttons_flushed(), 3);
}

#[test]
fn haptics_governor_enforces_duty_cycle_low_battery_derating_and_emergency_stops() {
    let mut haptics = HapticsSafetyState::new(HapticsSafetyConfig {
        enabled: true,
        max_intensity_permille: 800,
        max_pulse_ms: 400,
        duty_window_ms: 1_000,
        max_active_ms_per_window: 500,
        low_battery_threshold_pct: 15,
    })
    .unwrap();

    // Pulse request exceeding caps gets clamped cleanly (1000 -> 800, 1200ms -> 400ms).
    let p1 = haptics.evaluate_pulse(1_000, 80, true, false, false, false, 1_000, 1_200);
    assert_eq!(
        p1,
        HapticsCommand::PlayPulse {
            intensity_permille: 800,
            duration_ms: 400,
        }
    );

    // Second pulse inside same 1s window only gets remaining 100ms budget!
    let p2 = haptics.evaluate_pulse(1_100, 80, true, false, false, false, 600, 400);
    assert_eq!(
        p2,
        HapticsCommand::PlayPulse {
            intensity_permille: 600,
            duration_ms: 100,
        }
    );

    // Third pulse inside same window is throttled cleanly to StopAllHaptics.
    let p3 = haptics.evaluate_pulse(1_200, 80, true, false, false, false, 600, 200);
    assert_eq!(p3, HapticsCommand::StopAllHaptics);
    assert_eq!(haptics.duty_throttled_pulses(), 1);

    // Next 1s window + low battery (10% < 15%) derates intensity 50% (800 -> 400).
    let p4 = haptics.evaluate_pulse(2_050, 10, true, false, false, false, 800, 200);
    assert_eq!(
        p4,
        HapticsCommand::PlayPulse {
            intensity_permille: 400,
            duration_ms: 200,
        }
    );
    assert_eq!(haptics.battery_derated_pulses(), 1);

    // Disconnect, lock screen, VR pause, and app exit each unconditionally stop all haptics!
    for (conn, lock, vr_pause, exit) in [
        (false, false, false, false),
        (true, true, false, false),
        (true, false, true, false),
        (true, false, false, true),
    ] {
        assert_eq!(
            haptics.evaluate_pulse(2_100, 90, conn, lock, vr_pause, exit, 700, 100),
            HapticsCommand::StopAllHaptics
        );
    }
    assert_eq!(haptics.emergency_stops(), 4);
}

#[test]
fn hot_path_5000_frames_at_120hz_and_vr_pointer_perform_zero_heap_allocations() {
    let mut engine = ControllerInputEngine::default();
    let mut remap = ButtonRemapTable::identity();
    remap.set_remap(ButtonId(0), ButtonId(1)).unwrap();
    engine
        .set_app_profile(AppControlProfile {
            app_id: AppId(77),
            stick: StickCalibration {
                curve: ResponseCurve::PrecisionCubic,
                ..StickCalibration::default()
            },
            remap,
        })
        .unwrap();

    let allocs = measure_allocs(|| {
        for i in 0..5_000u64 {
            let ms = i * 8;
            let raw = ((i as i64 * 137) % 65_535 - 32_767) as i16;
            let out = engine
                .process_controller_frame(&ControllerFrameInput {
                    controller_id: (i % 4) as u32,
                    kind: if i % 2 == 0 {
                        ControllerKind::QuestTouchRight
                    } else {
                        ControllerKind::QuestTouchLeft
                    },
                    connected: true,
                    timestamp_ms: ms,
                    battery_pct: 65,
                    raw_left_x: raw,
                    raw_left_y: -raw,
                    raw_right_x: raw / 2,
                    raw_right_y: raw / 2,
                    buttons_mask: ((i % 7) as u16) & 0xF,
                    focused_app_id: if i % 100 == 0 { AppId(77) } else { AppId(0) },
                    lock_screen: false,
                    vr_paused: false,
                    app_exiting: false,
                    requested_haptic_intensity_permille: if i % 10 == 0 { 500 } else { 0 },
                    requested_haptic_duration_ms: 40,
                })
                .expect("4 controllers fit well inside 8-slot engine");
            assert!(out.left_x >= -32_767 && out.right_y >= -32_767);

            let _ptr = engine.arbitrate_vr_pointer(
                ms,
                VrControllerAim {
                    connected: true,
                    tracked: true,
                    aim_hit: (i % 3) != 0,
                    hit_x_permille: 450,
                    hit_y_permille: 550,
                    trigger_pressed: (i % 19) == 0,
                    grip_pressed: false,
                },
                VrControllerAim {
                    connected: true,
                    tracked: true,
                    aim_hit: true,
                    hit_x_permille: 700,
                    hit_y_permille: 300,
                    trigger_pressed: (i % 23) == 0,
                    grip_pressed: false,
                },
            );
        }
    });

    assert_eq!(allocs, 0, "120 Hz hot path performed {allocs} heap allocs");
    assert_eq!(engine.frames_processed(), 5_000);
}

#[test]
fn crnctl01_persistence_round_trip_every_byte_tamper_rejection_and_selftest() {
    let mut remap = ButtonRemapTable::identity();
    remap.set_remap(ButtonId(0), ButtonId(4)).unwrap();
    remap.set_remap(ButtonId(2), ButtonId(1)).unwrap();

    let mut app_profiles = [None; 8];
    app_profiles[0] = Some(AppControlProfile {
        app_id: AppId(909),
        stick: StickCalibration {
            inner_deadzone_permille: 180,
            outer_saturation_permille: 920,
            center_bias_x: 350,
            center_bias_y: -410,
            axial_clamp_permille: 45,
            curve: ResponseCurve::FastSnap,
        },
        remap,
    });

    let persisted = ControllerInputPersistedPolicy {
        hand_preference: HandPreference::LastTriggerOrAimActive,
        handoff_dwell_ms: 350,
        default_stick: StickCalibration {
            inner_deadzone_permille: 140,
            outer_saturation_permille: 960,
            center_bias_x: 350,
            center_bias_y: -410,
            axial_clamp_permille: 45,
            curve: ResponseCurve::PrecisionCubic,
        },
        default_haptics: HapticsSafetyConfig {
            enabled: true,
            max_intensity_permille: 750,
            max_pulse_ms: 350,
            duty_window_ms: 1_200,
            max_active_ms_per_window: 650,
            low_battery_threshold_pct: 18,
        },
        app_profile_count: 1,
        app_profiles,
    };

    let wire = encode_controller_policy(&persisted).expect("valid policy encodes");
    assert_eq!(wire.len(), CONTROLLER_POLICY_WIRE_BYTES);
    assert_eq!(&wire[0..8], CONTROLLER_POLICY_MAGIC);
    assert_eq!(decode_controller_policy(&wire), Ok(persisted));

    let restored = persisted.into_engine().expect("rebuilds engine");
    assert_eq!(
        restored.pointer_arbitrator().preference(),
        HandPreference::LastTriggerOrAimActive
    );
    assert_eq!(restored.pointer_arbitrator().handoff_dwell_ms(), 350);
    let (_, mapped_app) = restored.profile_for(AppId(909));
    assert_eq!(mapped_app.apply_mask(1 << 0), 1 << 4);

    // Every single bit flip across all 270 wire bytes rejects fail-closed cleanly.
    for idx in 0..wire.len() {
        let mut tampered = wire.clone();
        tampered[idx] ^= 0x01;
        assert!(
            matches!(
                decode_controller_policy(&tampered),
                Err(ControllerError::CorruptLedger(_))
            ),
            "tamper at byte {idx} must be rejected"
        );
        let (fallback, loaded) = decode_controller_policy_or_default(&tampered);
        assert!(!loaded);
        assert_eq!(fallback, ControllerInputPersistedPolicy::default());
    }

    assert!(matches!(
        decode_controller_policy(&wire[..wire.len() - 1]),
        Err(ControllerError::CorruptLedger(_))
    ));
    let mut longer = wire.clone();
    longer.push(0);
    assert!(matches!(
        decode_controller_policy(&longer),
        Err(ControllerError::CorruptLedger(_))
    ));

    let report = run_selftest();
    assert!(report.passed);
    assert!(report.deadzone_curves_passed);
    assert!(report.vr_pointer_passed);
    assert!(report.remap_no_stuck_passed);
    assert!(report.haptics_safety_passed);
    assert!(report.persistence_passed);
}
