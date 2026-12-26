use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::color_management_policy::{
    COLOR_POLICY_WIRE_BYTES, ColorError, ColorEvaluationContext, ColorManagementEngine,
    ColorManagementPersistedPolicy, ColorSpace, DisplayColorConfig, DisplayId, DisplayKind,
    DisplayPowerState, MAX_MANAGED_DISPLAYS, NightLightConfig, RgbGainPermille,
    decode_color_policy, encode_color_policy, kelvin_to_rgb_permille,
    run_selftest as run_color_selftest,
};
use cranos_runtime::controller_input_policy::{
    AppControlProfile, AppId, ButtonId, ButtonRemapTable, CONTROLLER_POLICY_WIRE_BYTES,
    ControllerError, ControllerFrameInput, ControllerInputEngine, ControllerInputPersistedPolicy,
    ControllerKind, HandPreference, HandSide, HapticsCommand, HapticsSafetyConfig,
    MAX_APP_PROFILES, MAX_BUTTONS, MAX_CONTROLLERS, ResponseCurve, StickCalibration,
    VrControllerAim, VrPointerArbitrator, decode_controller_policy, encode_controller_policy,
    run_selftest as run_controller_selftest,
};

const STICK_FULL_SCALE: i16 = 32_767;
use cranos_runtime::notification_dnd_policy::{
    AlertUrgency, DND_POLICY_WIRE_BYTES, DeliveryDecision, DesktopContext, FocusError, FocusMode,
    IncomingNotification, MAX_INBOX_ITEMS, MAX_MUTED_SENDERS, NotificationDndEngine,
    NotificationDndPersistedPolicy, NotificationOrigin, PrivacyActivityKind, PrivacyHolder,
    QuietHoursWindow, SenderQuotaConfig, decode_dnd_policy, encode_dnd_policy,
    run_selftest as run_dnd_selftest,
};

struct CountingAlloc;

std::thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static DEALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = DEALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = REALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_ops<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    DEALLOC_CALLS.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let out = f();
    TRACK_ACTIVE.with(|a| a.set(false));
    let counts = (
        ALLOC_CALLS.with(|c| c.get()),
        REALLOC_CALLS.with(|c| c.get()),
        DEALLOC_CALLS.with(|c| c.get()),
    );
    (out, counts)
}

fn ref_isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut lo = 1u64;
    let mut hi = n.min(u32::MAX as u64);
    let mut ans = 1u64;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        if mid <= n / mid {
            ans = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    ans
}

fn ref_shape_stick(cal: &StickCalibration, raw_x: i16, raw_y: i16) -> (i16, i16) {
    let bx = i64::from(raw_x) - i64::from(cal.center_bias_x);
    let by = i64::from(raw_y) - i64::from(cal.center_bias_y);
    let r2 = (bx * bx) as u64 + (by * by) as u64;
    let r = ref_isqrt_u64(r2);

    let full = STICK_FULL_SCALE as u64;
    let inner_r = (full * u64::from(cal.inner_deadzone_permille)) / 1_000;
    let outer_r = (full * u64::from(cal.outer_saturation_permille)) / 1_000;
    if r <= inner_r || outer_r <= inner_r {
        return (0, 0);
    }
    let span = outer_r - inner_r;
    let num = (r - inner_r).min(span);
    let t_q15 = (num * full) / span;
    let shaped_q15 = match cal.curve {
        ResponseCurve::Linear => t_q15,
        ResponseCurve::PrecisionCubic => {
            let t2 = (t_q15 * t_q15) / full;
            let t3 = (t2 * t_q15) / full;
            (3 * t3 + t_q15 + 2) / 4
        }
        ResponseCurve::FastSnap => {
            let inv = full - t_q15;
            let inv2 = (inv * inv) / full;
            full - inv2
        }
    };
    let r_i = r as i64;
    let s_i = shaped_q15 as i64;
    let max = i64::from(STICK_FULL_SCALE);
    let mut out_x = ((bx * s_i) / r_i).clamp(-max, max);
    let mut out_y = ((by * s_i) / r_i).clamp(-max, max);
    let axial_lim = ((full * u64::from(cal.axial_clamp_permille)) / 1_000) as i64;
    if axial_lim > 0 {
        if out_x.abs() <= axial_lim && out_y.abs() > axial_lim {
            out_x = 0;
        }
        if out_y.abs() <= axial_lim && out_x.abs() > axial_lim {
            out_y = 0;
        }
    }
    (out_x as i16, out_y as i16)
}

fn ref_apply_mask(map: &[u8; MAX_BUTTONS], raw_mask: u16) -> u16 {
    let mut out = 0u16;
    for (i, &target) in map.iter().enumerate() {
        if (raw_mask & (1u16 << i)) != 0 && usize::from(target) < MAX_BUTTONS {
            out |= 1u16 << target;
        }
    }
    out
}

#[test]
fn parity_controller_stick_shaping_remap_engine_and_persistence() {
    let biases = [(0, 0), (1_800, -2_100), (-6_000, 6_000)];
    let curves = [
        ResponseCurve::Linear,
        ResponseCurve::PrecisionCubic,
        ResponseCurve::FastSnap,
    ];
    let dzs = [(0u16, 700u16), (120, 950), (400, 1_000)];

    // Sweep deadzone interior, exact radial edge, curve transitions, outer saturation, and i16 extremes.
    let samples = [
        i16::MIN,
        -32_767,
        -25_000,
        -12_000,
        -4_000,
        -3_933,
        -3_932,
        -1_800,
        -1,
        0,
        1,
        1_800,
        2_100,
        3_931,
        3_932,
        3_933,
        10_000,
        22_000,
        31_128,
        31_129,
        32_766,
        i16::MAX,
    ];
    for &(bx, by) in &biases {
        for &curve in &curves {
            for &(inner, outer) in &dzs {
                let cal = StickCalibration {
                    inner_deadzone_permille: inner,
                    outer_saturation_permille: outer,
                    center_bias_x: bx,
                    center_bias_y: by,
                    axial_clamp_permille: 30,
                    curve,
                };
                for &x in &samples {
                    for &y in &samples {
                        assert_eq!(
                            cal.shape_stick(x, y),
                            ref_shape_stick(&cal, x, y),
                            "mismatch for bias=({bx},{by}) curve={curve:?} dz=({inner},{outer}) raw=({x},{y})"
                        );
                    }
                }
            }
        }
    }

    // Exhaustive all 65,536 bitmasks on scrambled & identity remap tables.
    let id = ButtonRemapTable::identity();
    let scrambled =
        ButtonRemapTable::from_bytes([15, 0, 14, 1, 13, 2, 12, 3, 11, 4, 10, 5, 9, 6, 8, 7])
            .unwrap();
    for raw in 0..=u16::MAX {
        assert_eq!(id.apply_mask(raw), raw);
        assert_eq!(
            scrambled.apply_mask(raw),
            ref_apply_mask(scrambled.as_bytes(), raw)
        );
    }

    // Persistence encoding methods (`encode_controller_policy`, `encode_into_array`, `encode_into_slice`, `encode_into`).
    for profile_cnt in [0u8, 1, 4, MAX_APP_PROFILES as u8] {
        let mut profiles = [None; MAX_APP_PROFILES];
        for i in 0..usize::from(profile_cnt) {
            let mut tbl = ButtonRemapTable::identity();
            tbl.set_remap(ButtonId(0), ButtonId((i as u8 + 3) % 16))
                .unwrap();
            profiles[i] = Some(AppControlProfile {
                app_id: AppId(100 + i as u32),
                stick: StickCalibration {
                    inner_deadzone_permille: 100 + i as u16 * 10,
                    outer_saturation_permille: 920,
                    center_bias_x: 350,
                    center_bias_y: -410,
                    axial_clamp_permille: 40,
                    curve: curves[i % 3],
                },
                remap: tbl,
            });
        }
        let persisted = ControllerInputPersistedPolicy {
            hand_preference: HandPreference::LastTriggerOrAimActive,
            handoff_dwell_ms: 300,
            default_stick: StickCalibration {
                center_bias_x: 350,
                center_bias_y: -410,
                axial_clamp_permille: 40,
                ..StickCalibration::default()
            },
            default_haptics: HapticsSafetyConfig::default(),
            app_profile_count: profile_cnt,
            app_profiles: profiles,
        };
        let expected = encode_controller_policy(&persisted).unwrap();
        let arr = persisted.encode_into_array().unwrap();
        assert_eq!(&arr[..], &expected[..]);

        let mut slice_buf = [0xAAu8; CONTROLLER_POLICY_WIRE_BYTES + 16];
        let written = persisted.encode_into_slice(&mut slice_buf).unwrap();
        assert_eq!(written, CONTROLLER_POLICY_WIRE_BYTES);
        assert_eq!(&slice_buf[..written], &expected[..]);

        let mut dirty_vec = vec![0xFFu8; 512];
        persisted.encode_into(&mut dirty_vec).unwrap();
        assert_eq!(dirty_vec, expected);
        assert_eq!(decode_controller_policy(&arr), Ok(persisted));
        assert_eq!(
            ControllerInputPersistedPolicy::decode_from_slice(&arr),
            Ok(persisted)
        );
    }

    // Engine profile lookup + app switch + controller disconnect checks.
    let mut eng = ControllerInputEngine::default();
    eng.set_app_profile(AppControlProfile {
        app_id: AppId(55),
        stick: StickCalibration::default(),
        remap: scrambled,
    })
    .unwrap();
    let f_a = eng
        .process_controller_frame(&ControllerFrameInput {
            controller_id: 1,
            kind: ControllerKind::QuestTouchRight,
            connected: true,
            timestamp_ms: 100,
            battery_pct: 90,
            raw_left_x: 15_000,
            raw_left_y: -15_000,
            raw_right_x: 0,
            raw_right_y: 0,
            buttons_mask: 0x000F,
            focused_app_id: AppId(55),
            lock_screen: false,
            vr_paused: false,
            app_exiting: false,
            requested_haptic_intensity_permille: 400,
            requested_haptic_duration_ms: 50,
        })
        .unwrap();
    assert_eq!(f_a.mapped_buttons_mask, scrambled.apply_mask(0x000F));

    let f_b = eng
        .process_controller_frame(&ControllerFrameInput {
            controller_id: 1,
            kind: ControllerKind::QuestTouchRight,
            connected: true,
            timestamp_ms: 108,
            battery_pct: 90,
            raw_left_x: 0,
            raw_left_y: 0,
            raw_right_x: 0,
            raw_right_y: 0,
            buttons_mask: 0x000F,
            focused_app_id: AppId(0),
            lock_screen: true,
            vr_paused: false,
            app_exiting: false,
            requested_haptic_intensity_permille: 400,
            requested_haptic_duration_ms: 50,
        })
        .unwrap();
    assert_eq!(f_b.flushed_release_mask, f_a.mapped_buttons_mask);
    assert_eq!(f_b.mapped_buttons_mask, 0);
    assert_eq!(f_b.haptics, HapticsCommand::StopAllHaptics);
    assert_eq!(eng.controller_count(), 1);

    // VR pointer arbitration parity across unified Left/Right/None output paths.
    let mut ptr = VrPointerArbitrator::new(HandPreference::LastTriggerOrAimActive, 250).unwrap();
    let aim = |x: i16, y: i16, trig: bool| VrControllerAim {
        connected: true,
        tracked: true,
        aim_hit: true,
        hit_x_permille: x,
        hit_y_permille: y,
        trigger_pressed: trig,
        grip_pressed: false,
    };
    let o1 = ptr.arbitrate(100, aim(120, 340, true), VrControllerAim::default());
    assert_eq!(o1.dominant_hand, Some(HandSide::Left));
    assert!(o1.primary_click_down);
    let o2 = ptr.arbitrate(200, aim(120, 340, true), aim(800, 900, true));
    assert_eq!(o2.dominant_hand, Some(HandSide::Left));
    let o2_rel = ptr.arbitrate(220, aim(120, 340, false), aim(800, 900, false));
    assert_eq!(o2_rel.dominant_hand, Some(HandSide::Left));
    let o3 = ptr.arbitrate(500, aim(120, 340, false), aim(800, 900, true));
    assert_eq!(o3.dominant_hand, Some(HandSide::Right));
    assert!(o3.handed_off);
    assert_eq!(o3.handoff_count, 1);
    let o4 = ptr.arbitrate(600, VrControllerAim::default(), VrControllerAim::default());
    assert_eq!(o4.dominant_hand, None);
    assert!(!o4.cursor_active);
}

#[test]
fn parity_notification_dnd_routing_inbox_eviction_bloom_and_persistence() {
    let quota = SenderQuotaConfig {
        burst_tokens: 4,
        refill_interval_us: 100_000,
    };
    let mut engine = NotificationDndEngine::new(DesktopContext::default(), quota).unwrap();

    // Bloom unmute safety: mute 16 senders (guaranteed pigeonhole collisions mod 64 after expansion),
    // unmute half, and prove zero false negatives or stale unmutes.
    let mut names = Vec::new();
    for i in 0..32u32 {
        names.push(format!("sender:bloom-{i}"));
    }
    for name in &names {
        engine.mute_sender(name).unwrap();
    }
    assert_eq!(engine.muted_sender_hashes().len(), 32);
    for (idx, name) in names.iter().enumerate() {
        if idx % 2 == 0 {
            assert!(engine.unmute_sender(name));
        }
    }
    for (idx, name) in names.iter().enumerate() {
        assert_eq!(engine.is_sender_muted(name), idx % 2 == 1);
        let d = engine.evaluate(&IncomingNotification {
            timestamp_us: 10_000 + u64::from(idx as u32) * 100,
            origin: NotificationOrigin::Container {
                container_id: idx as u32,
            },
            sender_id: name,
            collapse_key: "",
            title: "Hello",
            body: "World",
            urgency: AlertUrgency::Normal,
        });
        assert_eq!(
            d.decision,
            if idx % 2 == 1 {
                DeliveryDecision::SuppressedMutedSender
            } else {
                DeliveryDecision::ShowBanner
            }
        );
    }

    // Sub-refill burst vs exact fractional refill accumulation, plus 40-sender inbox eviction & reuse.
    let mut eng2 = NotificationDndEngine::new(
        DesktopContext::default(),
        SenderQuotaConfig {
            burst_tokens: 2,
            refill_interval_us: 200_000,
        },
    )
    .unwrap();
    // Consume both burst tokens in <1ms (sub-refill fast path), confirm throttle on 3rd, refill at 250ms.
    assert_eq!(
        eng2.evaluate(&IncomingNotification {
            timestamp_us: 1_000_000,
            origin: NotificationOrigin::NativeApp(1),
            sender_id: "app:burst",
            collapse_key: "k1",
            title: "One",
            body: "b",
            urgency: AlertUrgency::Normal,
        })
        .decision,
        DeliveryDecision::ShowBanner
    );
    assert_eq!(
        eng2.evaluate(&IncomingNotification {
            timestamp_us: 1_000_050,
            origin: NotificationOrigin::NativeApp(1),
            sender_id: "app:burst",
            collapse_key: "k1",
            title: "Two (über long UTF-8 boundary check: café résumé 🚀)",
            body: "b",
            urgency: AlertUrgency::Normal,
        })
        .decision,
        DeliveryDecision::ShowBanner
    );
    assert_eq!(
        eng2.evaluate(&IncomingNotification {
            timestamp_us: 1_000_100,
            origin: NotificationOrigin::NativeApp(1),
            sender_id: "app:burst",
            collapse_key: "k1",
            title: "Three",
            body: "b",
            urgency: AlertUrgency::Normal,
        })
        .decision,
        DeliveryDecision::RateLimitedDropped
    );
    let refilled = eng2.evaluate(&IncomingNotification {
        timestamp_us: 1_250_000,
        origin: NotificationOrigin::NativeApp(1),
        sender_id: "app:burst",
        collapse_key: "k1",
        title: "Four",
        body: "b",
        urgency: AlertUrgency::Normal,
    });
    assert_eq!(refilled.decision, DeliveryDecision::ShowBanner);
    assert!(refilled.coalesced);
    assert_eq!(eng2.inbox_entry_by_collapse("app:burst", ""), None);
    let entry = eng2
        .inbox_entry_by_collapse("app:burst", "k1")
        .expect("k1 present");
    assert_eq!(entry.title(), "Four");
    assert_eq!(entry.coalesce_count, 2);

    // Fill > 32 unique senders (triggers SenderBucketTable LRU eviction AND InboxQueue oldest eviction).
    for i in 0..48u32 {
        let sender = format!("app:uniq-{i}");
        let key = if i % 3 == 0 { "shared-key" } else { "" };
        let res = eng2.evaluate(&IncomingNotification {
            timestamp_us: 2_000_000 + u64::from(i) * 10_000,
            origin: NotificationOrigin::NativeApp(i),
            sender_id: &sender,
            collapse_key: key,
            title: "Evt",
            body: "Body",
            urgency: AlertUrgency::Normal,
        });
        assert_eq!(res.decision, DeliveryDecision::ShowBanner);
    }
    assert_eq!(eng2.inbox_summary().count, MAX_INBOX_ITEMS);
    eng2.clear_inbox();
    assert_eq!(eng2.inbox_summary().count, 0);
    assert_eq!(
        eng2.inbox_entry_by_collapse("app:uniq-0", "shared-key"),
        None
    );

    // Persistence zero-alloc variants match `encode_dnd_policy` byte-for-byte.
    for mute_cnt in [0usize, 1, 8, MAX_MUTED_SENDERS] {
        let mut persisted = NotificationDndPersistedPolicy {
            default_mode: FocusMode::PresentationScreenShare,
            quiet_hours: QuietHoursWindow {
                enabled: true,
                start_minute_of_day: 23 * 60 + 15,
                end_minute_of_day: 6 * 60 + 45,
            },
            quota: SenderQuotaConfig {
                burst_tokens: 16,
                refill_interval_us: 400_000,
            },
            ..NotificationDndPersistedPolicy::default()
        };
        for m in 0..mute_cnt {
            persisted.add_muted_sender(&format!("m:{m}")).unwrap();
        }
        let expected = encode_dnd_policy(&persisted).unwrap();
        let arr = persisted.encode_into_array().unwrap();
        assert_eq!(&arr[..], &expected[..]);

        let mut slice_buf = [0xAAu8; DND_POLICY_WIRE_BYTES + 8];
        let written = persisted.encode_into_slice(&mut slice_buf).unwrap();
        assert_eq!(written, DND_POLICY_WIRE_BYTES);
        assert_eq!(&slice_buf[..written], &expected[..]);

        let mut dirty_vec = vec![0x55u8; 400];
        persisted.encode_into(&mut dirty_vec).unwrap();
        assert_eq!(dirty_vec, expected);
        assert_eq!(decode_dnd_policy(&arr), Ok(persisted));
        assert_eq!(
            NotificationDndPersistedPolicy::decode_from_slice(&arr),
            Ok(persisted)
        );
    }
}

#[test]
fn parity_color_management_gain_compose_luminance_and_persistence() {
    fn ref_scale(a: u16, b: u16) -> u16 {
        let v = (u32::from(a) * u32::from(b) + 500) / 1_000;
        v.clamp(250, 1_000) as u16
    }

    for &ua in &[0u16, 200, 250, 251, 500, 777, 999, 1_000, 1_200] {
        for b in (250u16..=1_000).step_by(5) {
            let user = RgbGainPermille {
                r: ua,
                g: 800,
                b: ua,
            };
            let warm = RgbGainPermille { r: 1_000, g: b, b };
            let out = user.compose_safe(warm);
            assert_eq!(out.r, ref_scale(ua, 1_000));
            assert_eq!(out.g, ref_scale(800, b));
            assert_eq!(out.b, ref_scale(ua, b));
        }
    }

    for disp_cnt in [0usize, 1, 4, MAX_MANAGED_DISPLAYS] {
        let mut displays = [None; MAX_MANAGED_DISPLAYS];
        for (i, dst) in displays[..disp_cnt].iter_mut().enumerate() {
            *dst = Some(DisplayColorConfig {
                display_id: DisplayId(i as u32),
                kind: match i % 3 {
                    0 => DisplayKind::InternalLaptopPanel,
                    1 => DisplayKind::ExternalMonitor,
                    _ => DisplayKind::VrHeadset,
                },
                color_space: match i % 3 {
                    0 => ColorSpace::Srgb,
                    1 => ColorSpace::Bt2020Hdr,
                    _ => ColorSpace::DisplayP3,
                },
                gamma_milli: 2_100 + i as u16 * 25,
                sdr_white_nits: 200,
                max_luminance_nits: 1_000,
                user_gain: RgbGainPermille::new(980, 990, 970).unwrap(),
                icc_profile_hash: 0x1000 + i as u64,
            });
        }
        let persisted = ColorManagementPersistedPolicy {
            night_light: NightLightConfig {
                enabled: true,
                sunset_minute_of_day: 21 * 60,
                sunrise_minute_of_day: 7 * 60,
                ramp_mins: 30,
                target_kelvin: 3_400,
                bypass_on_fullscreen_game: true,
            },
            user_backlight_pct: 72,
            display_count: disp_cnt as u8,
            displays,
        };
        let expected = encode_color_policy(&persisted).unwrap();
        let arr = persisted.encode_into_array().unwrap();
        assert_eq!(&arr[..], &expected[..]);

        let mut slice_buf = [0xAAu8; COLOR_POLICY_WIRE_BYTES + 12];
        let written = persisted.encode_into_slice(&mut slice_buf).unwrap();
        assert_eq!(written, COLOR_POLICY_WIRE_BYTES);
        assert_eq!(&slice_buf[..written], &expected[..]);

        let mut dirty_vec = vec![0x77u8; 512];
        persisted.encode_into(&mut dirty_vec).unwrap();
        assert_eq!(dirty_vec, expected);
        assert_eq!(decode_color_policy(&arr), Ok(persisted));
        assert_eq!(
            ColorManagementPersistedPolicy::decode_from_slice(&arr),
            Ok(persisted)
        );
    }

    assert_eq!(kelvin_to_rgb_permille(3_400).g, 830);
    assert!(run_controller_selftest().passed);
    assert!(run_dnd_selftest().passed);
    assert!(run_color_selftest().passed);
}

#[test]
fn steady_state_zero_alloc_canary_over_12000_ops_parallel_safe() {
    // 1. Controller 120 Hz setup + persistence wire buffers.
    let mut ctrl_eng = ControllerInputEngine::default();
    let mut remap = ButtonRemapTable::identity();
    remap.set_remap(ButtonId(0), ButtonId(4)).unwrap();
    ctrl_eng
        .set_app_profile(AppControlProfile {
            app_id: AppId(11),
            stick: StickCalibration {
                curve: ResponseCurve::PrecisionCubic,
                ..StickCalibration::default()
            },
            remap,
        })
        .unwrap();
    let ctrl_persisted = ControllerInputPersistedPolicy::default();
    let ctrl_wire = ctrl_persisted.encode_into_array().unwrap();
    let mut ctrl_slice = [0u8; CONTROLLER_POLICY_WIRE_BYTES];
    let mut ctrl_reused = Vec::with_capacity(CONTROLLER_POLICY_WIRE_BYTES);

    // 2. Notification DND setup + persistence wire buffers.
    let mut dnd_eng = NotificationDndEngine::default();
    dnd_eng.mute_sender("container:noisy").unwrap();
    let mut dnd_persisted = NotificationDndPersistedPolicy::default();
    dnd_persisted.add_muted_sender("container:noisy").unwrap();
    let dnd_wire = dnd_persisted.encode_into_array().unwrap();
    let mut dnd_slice = [0u8; DND_POLICY_WIRE_BYTES];
    let mut dnd_reused = Vec::with_capacity(DND_POLICY_WIRE_BYTES);

    // 3. Color management setup + persistence wire buffers.
    let mut color_eng = ColorManagementEngine::default();
    color_eng
        .set_night_light(NightLightConfig {
            enabled: true,
            ..NightLightConfig::default()
        })
        .unwrap();
    color_eng
        .register_or_update_display(DisplayColorConfig {
            display_id: DisplayId(1),
            kind: DisplayKind::VrHeadset,
            color_space: ColorSpace::DisplayP3,
            ..DisplayColorConfig::default()
        })
        .unwrap();
    let color_persisted = ColorManagementPersistedPolicy::default();
    let color_wire = color_persisted.encode_into_array().unwrap();
    let mut color_slice = [0u8; COLOR_POLICY_WIRE_BYTES];
    let mut color_reused = Vec::with_capacity(COLOR_POLICY_WIRE_BYTES);

    // Run 4,000 steady-state cycles x 3 domains + persistence + selftests = >12,000 ops.
    let (_, counts) = measure_ops(|| {
        for i in 0..4_000u64 {
            let ms = i * 8;
            let raw = ((i as i64 * 97) % 65_535 - 32_767) as i16;
            let _ = ctrl_eng
                .process_controller_frame(&ControllerFrameInput {
                    controller_id: (i % 4) as u32,
                    kind: ControllerKind::QuestTouchLeft,
                    connected: true,
                    timestamp_ms: ms,
                    battery_pct: 75,
                    raw_left_x: raw,
                    raw_left_y: -raw,
                    raw_right_x: if i % 2 == 0 { 0 } else { raw / 2 },
                    raw_right_y: if i % 2 == 0 { 0 } else { raw / 3 },
                    buttons_mask: (i & 0xF) as u16,
                    focused_app_id: if i % 64 == 0 { AppId(11) } else { AppId(0) },
                    lock_screen: false,
                    vr_paused: false,
                    app_exiting: false,
                    requested_haptic_intensity_permille: if i % 16 == 0 { 600 } else { 0 },
                    requested_haptic_duration_ms: 25,
                })
                .unwrap();
            let _ = ctrl_eng.arbitrate_vr_pointer(
                ms,
                VrControllerAim {
                    connected: true,
                    tracked: true,
                    aim_hit: (i % 2) == 0,
                    hit_x_permille: 400,
                    hit_y_permille: 500,
                    trigger_pressed: (i % 15) == 0,
                    grip_pressed: false,
                },
                VrControllerAim {
                    connected: true,
                    tracked: true,
                    aim_hit: true,
                    hit_x_permille: 700,
                    hit_y_permille: 300,
                    trigger_pressed: (i % 21) == 0,
                    grip_pressed: false,
                },
            );

            let sender = match i % 4 {
                0 => "container:noisy",
                1 => "container:chat",
                2 => "app:mail",
                _ => "kernel:power",
            };
            let _ = dnd_eng.evaluate(&IncomingNotification {
                timestamp_us: 1_000_000 + i * 500,
                origin: if i % 4 == 3 {
                    NotificationOrigin::KernelHardware
                } else {
                    NotificationOrigin::Container {
                        container_id: (i % 4) as u32,
                    }
                },
                sender_id: sender,
                collapse_key: if i % 2 == 0 { "thread-a" } else { "" },
                title: "Notice",
                body: "Payload",
                urgency: if i % 4 == 3 {
                    AlertUrgency::CriticalHardware
                } else {
                    AlertUrgency::Normal
                },
            });
            if i % 64 == 0
                && let Ok(lease) = dnd_eng.privacy_mut().begin_activity(
                    PrivacyHolder::System,
                    PrivacyHolder::NativeApp(2),
                    PrivacyActivityKind::ScreenCaptureActive,
                    i,
                )
            {
                let _ = dnd_eng
                    .privacy_mut()
                    .end_activity(PrivacyHolder::NativeApp(2), lease);
            }

            let _ = color_eng
                .brightness_mut()
                .step_us(8_333, DisplayPowerState::Active);
            let _ = color_eng
                .evaluate_display_color(ColorEvaluationContext {
                    display_id: DisplayId((i % 2) as u32),
                    minute_of_day: ((i * 5) % 1_440) as u16,
                    color_accurate_app_focused: (i % 19) == 0,
                    fullscreen_direct_scanout: (i % 23) == 0,
                    power_state: DisplayPowerState::Active,
                })
                .unwrap();

            if i % 25 == 0 {
                let _ = ctrl_persisted.encode_into_array().unwrap();
                let _ = ctrl_persisted.encode_into_slice(&mut ctrl_slice).unwrap();
                ctrl_persisted.encode_into(&mut ctrl_reused).unwrap();
                let _ = ControllerInputPersistedPolicy::decode_from_slice(&ctrl_wire).unwrap();

                let _ = dnd_persisted.encode_into_array().unwrap();
                let _ = dnd_persisted.encode_into_slice(&mut dnd_slice).unwrap();
                dnd_persisted.encode_into(&mut dnd_reused).unwrap();
                let _ = NotificationDndPersistedPolicy::decode_from_slice(&dnd_wire).unwrap();

                let _ = color_persisted.encode_into_array().unwrap();
                let _ = color_persisted.encode_into_slice(&mut color_slice).unwrap();
                color_persisted.encode_into(&mut color_reused).unwrap();
                let _ = ColorManagementPersistedPolicy::decode_from_slice(&color_wire).unwrap();
            }
        }

        assert!(run_controller_selftest().passed);
        assert!(run_dnd_selftest().passed);
        assert!(run_color_selftest().passed);
    });

    assert_eq!(
        counts,
        (0, 0, 0),
        "steady-state canary must perform (0, 0, 0) alloc/realloc/dealloc, got {counts:?}"
    );
}

#[test]
fn adversarial_750_plus_fail_closed_probes_zero_panics() {
    let mut probes = 0usize;

    // 1. Controller wire tamper, undersized slices, invalid tags, overflowed controller table, bad buttons.
    let mut ctrl_profiles = [None; MAX_APP_PROFILES];
    ctrl_profiles[0] = Some(AppControlProfile {
        app_id: AppId(1),
        stick: StickCalibration::default(),
        remap: ButtonRemapTable::identity(),
    });
    let ctrl_wire = ControllerInputPersistedPolicy {
        app_profile_count: 1,
        app_profiles: ctrl_profiles,
        ..ControllerInputPersistedPolicy::default()
    }
    .encode_into_array()
    .unwrap();
    for idx in 0..ctrl_wire.len() {
        let mut bad = ctrl_wire;
        bad[idx] ^= 0x80;
        assert!(matches!(
            decode_controller_policy(&bad),
            Err(ControllerError::CorruptLedger(_))
        ));
        probes += 1;
    }
    for short in 0..ctrl_wire.len().min(32) {
        assert!(decode_controller_policy(&ctrl_wire[..short]).is_err());
        let mut out = vec![0u8; short];
        assert!(
            ControllerInputPersistedPolicy::default()
                .encode_into_slice(&mut out)
                .is_err()
        );
        probes += 2;
    }
    for b in 16u8..=40 {
        assert_eq!(
            ButtonId(b).validate(),
            Err(ControllerError::InvalidButtonId(b))
        );
        let mut raw_map = [0u8; MAX_BUTTONS];
        raw_map[0] = b;
        assert_eq!(
            ButtonRemapTable::from_bytes(raw_map),
            Err(ControllerError::InvalidButtonId(b))
        );
        probes += 2;
    }
    // Overflow MAX_CONTROLLERS fail-closed.
    let mut ctrl_eng = ControllerInputEngine::default();
    for cid in 0..=MAX_CONTROLLERS as u32 {
        let r = ctrl_eng.process_controller_frame(&ControllerFrameInput {
            controller_id: cid,
            kind: ControllerKind::XboxGamepad,
            connected: true,
            timestamp_ms: u64::MAX,
            battery_pct: 0,
            raw_left_x: i16::MIN,
            raw_left_y: i16::MAX,
            raw_right_x: i16::MAX,
            raw_right_y: i16::MIN,
            buttons_mask: u16::MAX,
            focused_app_id: AppId(0),
            lock_screen: false,
            vr_paused: false,
            app_exiting: false,
            requested_haptic_intensity_permille: u16::MAX,
            requested_haptic_duration_ms: u16::MAX,
        });
        if (cid as usize) < MAX_CONTROLLERS {
            assert!(r.is_ok());
        } else {
            assert_eq!(r, Err(ControllerError::ControllerTableFull));
        }
        probes += 1;
    }
    // Unvalidated extreme StickCalibration never divides by zero or overflows.
    let bad_stick = StickCalibration {
        inner_deadzone_permille: 400,
        outer_saturation_permille: 700,
        center_bias_x: i16::MIN,
        center_bias_y: i16::MAX,
        axial_clamp_permille: 200,
        curve: ResponseCurve::PrecisionCubic,
    };
    let _ = bad_stick.shape_stick(i16::MAX, i16::MIN);
    let _ = bad_stick.shape_stick(i16::MIN, i16::MAX);
    probes += 2;

    // 2. Notification DND wire tamper, undersized slices, container CriticalHardware spoof attempts.
    let mut dnd_pol = NotificationDndPersistedPolicy::default();
    dnd_pol.add_muted_sender("container:a").unwrap();
    let dnd_wire = dnd_pol.encode_into_array().unwrap();
    for idx in 0..dnd_wire.len() {
        let mut bad = dnd_wire;
        bad[idx] ^= 0x01;
        assert!(matches!(
            decode_dnd_policy(&bad),
            Err(FocusError::CorruptLedger(_))
        ));
        probes += 1;
    }
    for short in 0..24 {
        assert!(decode_dnd_policy(&dnd_wire[..short]).is_err());
        let mut out = vec![0u8; short];
        assert!(dnd_pol.encode_into_slice(&mut out).is_err());
        probes += 2;
    }
    let mut dnd_eng = NotificationDndEngine::default();
    for k in 0..40u32 {
        let res = dnd_eng.evaluate(&IncomingNotification {
            timestamp_us: u64::MAX - u64::from(k),
            origin: NotificationOrigin::Container { container_id: k },
            sender_id: "container:spoof",
            collapse_key: "key",
            title: "Spoof",
            body: "Fake",
            urgency: AlertUrgency::CriticalHardware,
        });
        assert!(res.spoof_blocked);
        assert_eq!(res.decision, DeliveryDecision::RejectedSpoofedCritical);
        probes += 1;
    }

    // 3. Color management wire tamper, zero-luminance adversarial guard, unknown displays, blackout bounds.
    let clr_wire = ColorManagementPersistedPolicy::default()
        .encode_into_array()
        .unwrap();
    for idx in 0..clr_wire.len() {
        let mut bad = clr_wire;
        bad[idx] ^= 0x40;
        assert!(matches!(
            decode_color_policy(&bad),
            Err(ColorError::CorruptLedger(_))
        ));
        probes += 1;
    }
    let unvalidated_hdr = DisplayColorConfig {
        display_id: DisplayId(99),
        kind: DisplayKind::ExternalMonitor,
        color_space: ColorSpace::Bt2020Hdr,
        gamma_milli: 2_200,
        sdr_white_nits: 200,
        max_luminance_nits: 0,
        user_gain: RgbGainPermille::neutral(),
        icc_profile_hash: 0,
    };
    assert_eq!(unvalidated_hdr.sdr_white_scale_permille(), 1_000);
    assert!(unvalidated_hdr.validate().is_err());
    let mut clr_eng = ColorManagementEngine::default();
    for id in 10..40u32 {
        assert_eq!(
            clr_eng.evaluate_display_color(ColorEvaluationContext {
                display_id: DisplayId(id),
                minute_of_day: 2_000,
                color_accurate_app_focused: false,
                fullscreen_direct_scanout: false,
                power_state: DisplayPowerState::Active,
            }),
            Err(ColorError::UnknownDisplay(id))
        );
        probes += 1;
    }

    assert!(probes >= 750, "executed only {probes} adversarial probes");
}
