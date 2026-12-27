extern crate alloc;

use core::sync::atomic::{AtomicU8, Ordering};
use cranos_runtime::power_policy::{
    ACTIVE_HOLD_NS, CLEVO_ALL_CHANNELS_MASK, CLEVO_EC_CMD_SET_FAN, CLEVO_EC_FBUF, CLEVO_EC_FCMD,
    CLEVO_EC_FDAT, ClevoEcIo, CpuTempStep, FanCurve, PowerProfile, WorkloadState,
    advance_thermal_tier, clevo_restore_auto_fans_with, clevo_write_fan_duties_with,
    evaluate_cpu_temp_sample, evaluate_workload, is_light_work, is_too_warm_for_extra_work,
    is_within_hold, select_fan_curves, select_fan_duty_step, select_pstate, should_poll_gpu_temp,
    should_reconcile_pstate, speed_tier,
};

#[path = "../../cranos-kernel/src/forensics/thermal.rs"]
mod thermal;

#[test]
fn diagnostics_follows_the_limit_until_the_processor_cools() {
    let hot = advance_thermal_tier(0, 93);
    let cooling = advance_thermal_tier(hot, 91);
    assert_eq!(
        thermal::cpu_line(91, cooling, 2200, None, Some(80)),
        "[WARN] CPU thermal: 91 C @ 2200 MHz, thermal tier 3/3, fan setting 31%"
    );
    let cooler = advance_thermal_tier(cooling, 88);
    assert_eq!(
        thermal::cpu_line(88, cooler, 0, None, None),
        "[OK] CPU thermal: 88 C, thermal tier 2/3"
    );
}

#[test]
fn diagnostics_keeps_the_temperature_warning_with_a_lower_limit() {
    let tier = cranos_runtime::power_policy::advance_thermal_tier_for_workload(0, 95, true);
    assert_eq!(
        thermal::cpu_line(95, tier, 3500, Some(142), Some(255)),
        "[WARN] CPU thermal: 95 C @ 3500 MHz, 142 W, thermal tier 2/3, fan setting 100%"
    );
    assert_eq!(
        thermal::cpu_line(68, 0, 3500, None, None),
        "[OK] CPU thermal: 68 C @ 3500 MHz, thermal tier 0/3"
    );
}

#[test]
fn idle_boot_never_treats_zero_timestamp_as_active() {
    assert!(!is_within_hold(500_000_000, 0, ACTIVE_HOLD_NS));
    let state = evaluate_workload(500_000_000, false, false, 0, 0);
    assert!(!state.is_active());
    assert_eq!(select_pstate(PowerProfile::Auto, state, 0, 2), (2, false));
    assert_eq!(
        select_fan_curves(PowerProfile::Auto, state),
        (FanCurve::Quiet, FanCurve::Quiet)
    );
}

#[test]
fn sustained_gpu_guest_boosts_cpu_pstate_while_keeping_quiet_auto_fan_curve() {
    let t0 = 10_000_000_000u64;
    let state = evaluate_workload(t0 + 200_000_000, false, false, t0, t0);
    assert!(state.cpu_active);
    assert!(state.gpu_active);
    assert!(!state.llm_busy);
    assert!(!state.vr_active);
    assert_eq!(select_pstate(PowerProfile::Auto, state, 0, 2), (0, true));
    assert_eq!(select_pstate(PowerProfile::Auto, state, 1, 2), (0, false));
    assert_eq!(select_pstate(PowerProfile::Auto, state, 2, 2), (1, false));
    assert_eq!(select_pstate(PowerProfile::Auto, state, 3, 2), (2, false));
    assert_eq!(
        select_fan_curves(PowerProfile::Auto, state),
        (FanCurve::Quiet, FanCurve::Quiet)
    );
}

#[test]
fn active_vr_game_engages_turbo_cpu_and_gpu_fans_and_holds_p0_headroom() {
    let t0 = 10_000_000_000u64;
    let state = evaluate_workload(t0 + 200_000_000, false, true, t0, t0);
    assert!(state.vr_active);
    assert!(state.cpu_active);
    assert!(state.gpu_active);
    assert_eq!(select_pstate(PowerProfile::Auto, state, 0, 2), (0, true));
    assert_eq!(
        select_fan_curves(PowerProfile::Auto, state),
        (FanCurve::Turbo, FanCurve::Turbo)
    );
    assert_eq!(
        select_fan_curves(PowerProfile::Quiet, state),
        (FanCurve::Quiet, FanCurve::Quiet)
    );
    let tier_vr_93 = cranos_runtime::power_policy::advance_thermal_tier_for_workload(0, 93, true);
    assert_eq!(tier_vr_93, 1);
    assert_eq!(
        select_pstate(PowerProfile::Auto, state, tier_vr_93, 2),
        (0, false)
    );
}

#[test]
fn bare_metal_llm_engages_active_cpu_fan_while_keeping_gpu_fan_quiet() {
    let t0 = 10_000_000_000u64;
    let state = evaluate_workload(t0 + 200_000_000, true, false, t0, 0);
    assert!(state.llm_busy);
    assert!(state.cpu_active);
    assert!(!state.gpu_active);
    assert_eq!(select_pstate(PowerProfile::Auto, state, 0, 2), (0, true));
    assert_eq!(
        select_fan_curves(PowerProfile::Auto, state),
        (FanCurve::ActiveCpu, FanCurve::Quiet)
    );
}

#[test]
fn guest_returns_to_silent_idle_after_hold_window_expires() {
    let t0 = 10_000_000_000u64;
    let state = evaluate_workload(t0 + ACTIVE_HOLD_NS, false, false, t0, t0);
    assert!(!state.is_active());
    assert_eq!(select_pstate(PowerProfile::Auto, state, 0, 2), (2, false));
    assert_eq!(
        select_fan_curves(PowerProfile::Auto, state),
        (FanCurve::Quiet, FanCurve::Quiet)
    );
}

#[test]
fn quiet_and_turbo_profiles_preserve_explicit_user_choice() {
    let active_gpu = WorkloadState {
        llm_busy: false,
        cpu_active: true,
        gpu_active: true,
        vr_active: false,
    };
    assert_eq!(
        select_pstate(PowerProfile::Quiet, active_gpu, 0, 2),
        (1, false)
    );
    assert_eq!(
        select_pstate(PowerProfile::Quiet, active_gpu, 3, 2),
        (2, false)
    );
    assert_eq!(
        select_fan_curves(PowerProfile::Quiet, active_gpu),
        (FanCurve::Quiet, FanCurve::Quiet)
    );

    let idle = WorkloadState {
        llm_busy: false,
        cpu_active: false,
        gpu_active: false,
        vr_active: false,
    };
    assert_eq!(
        select_pstate(PowerProfile::Turbo, active_gpu, 3, 2),
        (1, false)
    );
    assert_eq!(
        select_fan_curves(PowerProfile::Turbo, idle),
        (FanCurve::Turbo, FanCurve::Turbo)
    );
}

#[test]
fn thermal_tier_gates_cpb_boost_at_84c_and_steps_down_quietly_with_hysteresis() {
    let mut tier = 0;
    for t in [55u8, 72, 80, 83] {
        tier = advance_thermal_tier(tier, t);
        assert_eq!(tier, 0, "expected tier 0 at {t} C");
    }
    // 84 C disables CPB boost (tier 1: P0 base clock), hysteresis holds until <= 80 C.
    tier = advance_thermal_tier(tier, 84);
    assert_eq!(tier, 1);
    assert_eq!(advance_thermal_tier(tier, 81), 1);
    assert_eq!(advance_thermal_tier(tier, 80), 0);

    // 88 C enters tier 2 (P1), 92 C enters tier 3 (P2), stepping down cleanly with hysteresis.
    tier = advance_thermal_tier(1, 88);
    assert_eq!(tier, 2);
    assert_eq!(advance_thermal_tier(tier, 87), 2);
    assert_eq!(advance_thermal_tier(tier, 86), 1);
    tier = advance_thermal_tier(2, 92);
    assert_eq!(tier, 3);
    assert_eq!(advance_thermal_tier(tier, 89), 3);
    assert_eq!(advance_thermal_tier(tier, 88), 2);
}

#[test]
fn a_program_starts_at_the_base_speed_on_a_warm_computer() {
    let t0 = 10_000_000_000u64;
    let work = evaluate_workload(t0 + 200_000_000, false, false, t0, 0);
    let rest = evaluate_workload(t0 + ACTIVE_HOLD_NS, false, false, t0, 0);
    let speed = |state, temp, light| {
        let tier = speed_tier(advance_thermal_tier(3, temp), temp, light);
        select_pstate(PowerProfile::Auto, state, tier, 2)
    };

    let light = is_light_work(false, Some(40));
    assert!(light);
    assert_eq!(speed(work, 93, light), (0, false));
    assert_eq!(speed(rest, 93, light), (2, false), "no work, no speed");
    assert_eq!(
        speed(work, 95, light),
        (2, false),
        "the fans would get loud"
    );

    // More cores work. A short peak changes nothing, long work gets the old limits.
    let light = is_light_work(light, Some(70));
    assert!(light);
    let light = is_light_work(light, Some(75));
    assert_eq!((light, speed(work, 93, light)), (false, (2, false)));
    let light = is_light_work(light, Some(60));
    assert_eq!((light, speed(work, 93, light)), (false, (2, false)));
    assert!(is_light_work(light, Some(55)));

    assert!(
        !is_light_work(true, None),
        "a computer without a power meter keeps the tiers"
    );
    assert_eq!(
        speed_tier(0, 70, true),
        0,
        "a cool computer keeps the boost"
    );
}

#[test]
fn extra_work_waits_only_for_loud_fans() {
    for temp in [0, 45, 80, 88, 93, 94] {
        assert!(
            !is_too_warm_for_extra_work(false, temp),
            "{temp} C is a resting computer"
        );
    }
    assert!(is_too_warm_for_extra_work(false, 95));
    // It goes on after a real pause, so the fans do not follow each program.
    assert!(is_too_warm_for_extra_work(true, 94));
    // A resting computer can have 93 C, so the work must go on there.
    assert!(!is_too_warm_for_extra_work(true, 93));
}

#[test]
fn a_start_has_the_base_speed_with_quiet_fans() {
    let click = 5_000_000_000;
    let start = evaluate_workload(click + 1_000_000, false, false, click, 0);
    for profile in [PowerProfile::Auto, PowerProfile::Quiet] {
        assert_eq!(
            select_fan_curves(profile, start),
            (FanCurve::Quiet, FanCurve::Quiet)
        );
    }
    assert_eq!(
        select_pstate(PowerProfile::Auto, start, speed_tier(3, 93, true), 2),
        (0, false)
    );
    let rest = evaluate_workload(click + 1_000_000, false, false, 0, 0);
    assert_eq!(
        select_pstate(PowerProfile::Auto, rest, speed_tier(3, 93, true), 2),
        (2, false)
    );
}

#[test]
fn missing_first_temp_sample_fails_closed_then_recovers_to_initial_fan_duty() {
    // Missing first sample on either AMD SMN or Intel DTS with Clevo EC must fail closed
    // to firmware automatic fan control rather than falling back to a low 40 C quiet floor.
    assert_eq!(
        evaluate_cpu_temp_sample(true, true, None, 0),
        CpuTempStep::FailClosedToFirmware
    );
    assert_eq!(
        evaluate_cpu_temp_sample(true, true, Some(0), 0),
        CpuTempStep::FailClosedToFirmware
    );
    // Non-EC platforms (e.g. desktop or hypervisor) continue safely with cached temperature.
    assert_eq!(
        evaluate_cpu_temp_sample(true, false, None, 58),
        CpuTempStep::UseCached(58)
    );
    assert_eq!(
        evaluate_cpu_temp_sample(false, false, None, 0),
        CpuTempStep::UseCached(0)
    );

    // First valid sample after a missing-sample tick keeps last_written == 0, so duty jumps
    // directly to initial_duty instead of slewing upward from zero.
    assert_eq!(
        evaluate_cpu_temp_sample(true, true, Some(62), 0),
        CpuTempStep::Valid(62)
    );
    assert_eq!(select_fan_duty_step(0, 48, 2, 0), 48);
    // Subsequent ticks once EC has been written use the slewed duty.
    assert_eq!(select_fan_duty_step(48, 60, 52, 0), 52);
    // Explicit manual override wins in both initial and steady-state ticks.
    assert_eq!(select_fan_duty_step(0, 48, 2, 180), 180);
    assert_eq!(select_fan_duty_step(48, 60, 52, 180), 180);
}

#[test]
fn gpu_inference_waits_for_a_real_cool_sample() {
    use cranos_runtime::power_policy::{card_temperature, gpu_cooling};

    let mut cooling = false;
    for (controller, sensor, expected) in [
        (None, None, false),
        (Some(89), Some(77.6), false),
        (Some(90), Some(77.7), true),
        (Some(89), Some(74.0), true),
        (None, None, true),
        (Some(86), None, true),
        (Some(85), None, false),
        (Some(89), None, false),
        (Some(91), None, true),
        (Some(82), None, false),
        // A computer without a controller.
        (None, Some(78.5), false),
        (None, Some(79.0), true),
        (None, Some(75.0), true),
        (None, Some(74.0), false),
    ] {
        cooling = gpu_cooling(cooling, card_temperature(controller, sensor));
        assert_eq!(
            cooling, expected,
            "controller {controller:?} sensor {sensor:?}"
        );
    }
}

fn answer_on_a_warm_card(
    full_c: f32,
    (slow_c, slow_s): (f32, f32),
    paced: bool,
) -> (f32, u32, u64, f32) {
    use cranos_runtime::power_policy::{ModelPace, gpu_cooling};

    const PIECE_MS: u64 = 12;
    let cold = full_c - 7.0 - slow_c;
    let (mut fast, mut slow, mut cooling, mut controller) = (0.0, 0.0, false, cold);
    let (mut pace, mut busy_until, mut last_work) = (ModelPace::default(), 0, 1);
    let (mut work, mut stops, mut gap, mut peak) = (0, 0, 0, 0f32);
    let total = 180_000;
    for ms in 1..=total {
        let card = cold + fast + slow;
        peak = peak.max(card);
        if ms % 5000 == 1400 {
            controller = card.round();
        }
        if ms % 200 == 0 {
            let was = cooling;
            cooling = gpu_cooling(cooling, Some(controller));
            stops += u32::from(cooling && !was);
        }
        if cooling && paced {
            pace.look(ms * 1_000_000, Some(controller));
        }
        let value = || Some(if paced { controller } else { 0.0 });
        if ms >= busy_until && !cooling && pace.may_begin(ms * 1_000_000, value) {
            busy_until = ms + PIECE_MS;
        }
        let works = ms < busy_until;
        if works {
            work += 1;
            gap = gap.max(ms - last_work);
            last_work = ms;
        }
        fast += (if works { 7.0 } else { 0.0 } - fast) / 400.0;
        slow += (if works { slow_c } else { 0.0 } - slow) / (slow_s * 1000.0);
    }
    (work as f32 / total as f32, stops, gap, peak)
}

// Nobody measured the slow part at a steady full load, so the test takes a wide range.
const METAL: [(f32, f32); 3] = [(4.0, 8.0), (6.0, 15.0), (9.0, 30.0)];

#[test]
fn a_warm_card_gets_short_rests_and_no_stop() {
    for metal in METAL {
        for full_c in [80.0, 88.0] {
            let (work, stops, ..) = answer_on_a_warm_card(full_c, metal, true);
            assert!(
                work > 0.97 && stops == 0,
                "{full_c} C, {metal:?}: works {work} of the time, {stops} stops"
            );
        }
        let (work, stops, gap, peak) = answer_on_a_warm_card(90.0, metal, true);
        assert!(
            work > 0.75 && stops == 0 && gap < 100 && peak < 90.0,
            "{metal:?}: {work}, {stops}, {gap} ms, {peak} C"
        );
        // A warmer room. The first rise can stop the card once, and then the rests take over.
        let (work, stops, _, peak) = answer_on_a_warm_card(92.0, metal, true);
        let (without, many, gap, _) = answer_on_a_warm_card(92.0, metal, false);
        assert!(
            work > 0.55 && stops <= 1 && peak < 91.0,
            "{metal:?}: works {work}, {stops} stops, {peak} C"
        );
        assert!(
            many > stops + 5 && gap > 4000,
            "{metal:?} without rests: works {without}, {many} stops, {gap} ms"
        );
    }
}

#[test]
fn the_share_follows_the_temperature() {
    use cranos_runtime::power_policy::ModelPace;

    const S: u64 = 1_000_000_000;
    let mut pace = ModelPace::default();
    let share = |pace: &ModelPace| (pace.share_and_rests().0 * 100.0).round() as i32;
    for (at, card_c, expected) in [
        (10, Some(87.0), 100),
        (11, Some(89.0), 85),
        (12, Some(89.0), 85),
        (13, None, 85),
        (16, Some(89.0), 70),
        (17, Some(90.0), 40),
        (22, Some(88.0), 40),
        (27, Some(84.0), 45),
        (28, Some(84.0), 45),
    ] {
        pace.look(at * S, card_c);
        assert_eq!(share(&pace), expected, "{card_c:?} at {at} s");
    }
    for at in 0..20 {
        pace.look((100 + at * 5) * S, Some(95.0));
    }
    assert_eq!(share(&pace), 20);
}

#[test]
fn a_rest_has_the_length_of_its_work_at_half_the_share() {
    use cranos_runtime::power_policy::ModelPace;

    const MS: u64 = 1_000_000;
    let mut pace = ModelPace::default();
    assert!(
        pace.may_begin(5000 * MS, || None),
        "the first piece has no rest"
    );
    for step in 0..2 {
        pace.look((10_000 + 5000 * step) * MS, Some(90.0));
    }
    // The share is 40 %. The person asks again.
    assert!(pace.may_begin(65_000 * MS, || unreachable!("a pause is no work")));
    assert!(!pace.may_begin(65_020 * MS, || None));
    assert!(!pace.may_begin(65_049 * MS, || unreachable!("the rest is known")));
    assert!(pace.may_begin(65_051 * MS, || unreachable!()));
    assert_eq!(pace.share_and_rests().1 / MS, 30);
}

#[test]
fn manual_resume_and_cooling_only_release_their_own_pause() {
    use cranos_runtime::power_policy::gpu_inference_paused;

    assert!(gpu_inference_paused(true, true, true));
    assert!(gpu_inference_paused(true, false, true));
    assert!(gpu_inference_paused(true, true, false));
    assert!(!gpu_inference_paused(true, false, false));
    assert!(!gpu_inference_paused(false, true, true));
}

#[test]
fn active_gpu_inference_samples_even_a_cold_card_at_each_power_tick() {
    use cranos_runtime::power_policy::gpu_poll_interval_ns;

    for temp in [0, 72, 82, 88] {
        let interval = gpu_poll_interval_ns(temp, true);
        assert!(!should_poll_gpu_temp(299_999_999, 100_000_000, interval));
        assert!(should_poll_gpu_temp(300_000_000, 100_000_000, interval));
    }
    assert_eq!(gpu_poll_interval_ns(79, false), 2_000_000_000);
    assert_eq!(gpu_poll_interval_ns(80, false), 500_000_000);
}

#[test]
fn initial_gpu_poll_fires_under_two_seconds_and_first_tick_forces_pstate_reconcile() {
    // At 120 ms uptime, last_poll_ns == 0 must trigger the first EC GPU read immediately.
    assert!(should_poll_gpu_temp(120_000_000, 0, 2_000_000_000));
    // Subsequent polls respect the 2 s idle interval.
    assert!(!should_poll_gpu_temp(
        500_000_000,
        120_000_000,
        2_000_000_000
    ));
    assert!(should_poll_gpu_temp(
        2_120_000_000,
        120_000_000,
        2_000_000_000
    ));

    // Forced first-tick reconciliation pushes P-state/CPB even if target matches boot P0+boost.
    assert!(should_reconcile_pstate(0, true, 0, true, true));
    assert!(!should_reconcile_pstate(0, true, 0, true, false));
    assert!(should_reconcile_pstate(0, true, 2, false, false));
}

struct FakeClevoEc {
    writes: Vec<(u8, u8)>,
    fail_on_call: Option<usize>,
    calls: usize,
    delays_us: Vec<u64>,
}

impl FakeClevoEc {
    fn new(fail_on_call: Option<usize>) -> Self {
        Self {
            writes: Vec::new(),
            fail_on_call,
            calls: 0,
            delays_us: Vec::new(),
        }
    }
}

impl ClevoEcIo for FakeClevoEc {
    fn write_ram(&mut self, offset: u8, val: u8) -> bool {
        self.calls += 1;
        if self.fail_on_call == Some(self.calls) {
            return false;
        }
        self.writes.push((offset, val));
        true
    }

    fn delay_us(&mut self, us: u64) {
        self.delays_us.push(us);
    }
}

#[test]
fn partial_fan_write_after_channel_one_still_restores_automatic_control() {
    let manual_mask = AtomicU8::new(0);
    // Channel 1 writes 1..=3 succeed, then write 4 (FDAT for channel 2) fails.
    let mut write_io = FakeClevoEc::new(Some(4));
    assert!(!clevo_write_fan_duties_with(
        &manual_mask,
        48,
        42,
        &mut write_io
    ));
    assert_eq!(manual_mask.load(Ordering::Acquire), 0b0001);
    assert_eq!(
        write_io.writes,
        vec![
            (CLEVO_EC_FDAT, 1),
            (CLEVO_EC_FBUF, 48),
            (CLEVO_EC_FCMD, CLEVO_EC_CMD_SET_FAN),
        ]
    );

    // Restoring automatic control must still issue the restore sequence for channel 1.
    let mut restore_io = FakeClevoEc::new(None);
    assert!(clevo_restore_auto_fans_with(&manual_mask, &mut restore_io));
    assert_eq!(manual_mask.load(Ordering::Acquire), 0);
    assert_eq!(
        restore_io.writes,
        vec![
            (CLEVO_EC_FDAT, 0xFF),
            (CLEVO_EC_FBUF, 1),
            (CLEVO_EC_FCMD, CLEVO_EC_CMD_SET_FAN),
        ]
    );

    // Once all channels have returned to automatic control, further restores are no-ops.
    let mut noop_io = FakeClevoEc::new(None);
    assert!(clevo_restore_auto_fans_with(&manual_mask, &mut noop_io));
    assert!(noop_io.writes.is_empty());

    // Ambiguous failure on FCMD itself (write 3 of channel 1) also arms restoration.
    let mut fcmd_fail_io = FakeClevoEc::new(Some(3));
    assert!(!clevo_write_fan_duties_with(
        &manual_mask,
        55,
        50,
        &mut fcmd_fail_io
    ));
    assert_eq!(manual_mask.load(Ordering::Acquire), 0b0001);
    let mut recover_io = FakeClevoEc::new(None);
    assert!(clevo_restore_auto_fans_with(&manual_mask, &mut recover_io));
    assert_eq!(manual_mask.load(Ordering::Acquire), 0);
    assert_eq!(recover_io.writes.len(), 3);
}

#[test]
fn incomplete_auto_fan_restore_retries_until_all_channels_succeed() {
    let manual_mask = AtomicU8::new(0);
    let mut write_io = FakeClevoEc::new(None);
    assert!(clevo_write_fan_duties_with(
        &manual_mask,
        60,
        52,
        &mut write_io
    ));
    assert_eq!(manual_mask.load(Ordering::Acquire), CLEVO_ALL_CHANNELS_MASK);
    assert_eq!(write_io.writes.len(), 12);

    // First restore attempt fails on write 5 (FBUF for channel 2); channels 1, 3, and 4 succeed.
    let mut first_restore = FakeClevoEc::new(Some(5));
    assert!(!clevo_restore_auto_fans_with(
        &manual_mask,
        &mut first_restore
    ));
    assert_eq!(manual_mask.load(Ordering::Acquire), 0b0010);

    // Second restore attempt retries channel 2 and clears the last pending restoration bit.
    let mut retry_restore = FakeClevoEc::new(None);
    assert!(clevo_restore_auto_fans_with(
        &manual_mask,
        &mut retry_restore
    ));
    assert_eq!(manual_mask.load(Ordering::Acquire), 0);
    assert_eq!(
        retry_restore.writes,
        vec![
            (CLEVO_EC_FDAT, 0xFF),
            (CLEVO_EC_FBUF, 2),
            (CLEVO_EC_FCMD, CLEVO_EC_CMD_SET_FAN),
        ]
    );

    // Third call makes zero EC writes now that every channel is back in automatic control.
    let mut done_restore = FakeClevoEc::new(None);
    assert!(clevo_restore_auto_fans_with(
        &manual_mask,
        &mut done_restore
    ));
    assert!(done_restore.writes.is_empty());
}

#[test]
fn the_sensor_of_the_card_needs_its_valid_bit() {
    use cranos_runtime::power_policy::card_sensor_c;

    assert_eq!(card_sensor_c(0x2000_0000 | 61 << 8), Some(61.0));
    assert_eq!(card_sensor_c(0x6000_0000 | 87 << 8 | 0x80), Some(87.5));
    for raw in [61 << 8, 0x2000_0000, 0xFFFF_FFFF, 0] {
        assert_eq!(card_sensor_c(raw), None, "{raw:#x}");
    }
}
