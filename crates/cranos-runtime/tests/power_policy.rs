use cranos_runtime::power_policy::{
    ACTIVE_HOLD_NS, FanCurve, PowerProfile, WorkloadState, advance_thermal_tier,
    evaluate_workload, is_within_hold, select_fan_curves, select_pstate,
};

#[test]
fn idle_boot_never_treats_zero_timestamp_as_active() {
    assert!(!is_within_hold(500_000_000, 0, ACTIVE_HOLD_NS));
    let state = evaluate_workload(500_000_000, false, 0, 0);
    assert!(!state.is_active());
    assert_eq!(select_pstate(PowerProfile::Auto, state, 0, 2), (2, false));
    assert_eq!(
        select_fan_curves(PowerProfile::Auto, state),
        (FanCurve::Quiet, FanCurve::Quiet)
    );
}

#[test]
fn active_gpu_guest_boosts_cpu_pstate_and_enables_proactive_gpu_cooling() {
    let t0 = 10_000_000_000u64;
    let state = evaluate_workload(t0 + 200_000_000, false, t0, t0);
    assert!(state.cpu_active);
    assert!(state.gpu_active);
    assert_eq!(select_pstate(PowerProfile::Auto, state, 0, 2), (0, true));
    assert_eq!(select_pstate(PowerProfile::Auto, state, 1, 2), (0, false));
    assert_eq!(select_pstate(PowerProfile::Auto, state, 2, 2), (1, false));
    assert_eq!(select_pstate(PowerProfile::Auto, state, 3, 2), (2, false));
    assert_eq!(
        select_fan_curves(PowerProfile::Auto, state),
        (FanCurve::ActiveCpu, FanCurve::Turbo)
    );
}

#[test]
fn cpu_only_guest_or_llm_keeps_gpu_fan_quiet_while_boosting_cpu() {
    let t0 = 10_000_000_000u64;
    let state = evaluate_workload(t0 + 200_000_000, false, t0, 0);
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
    let state = evaluate_workload(t0 + ACTIVE_HOLD_NS, false, t0, t0);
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
        cpu_active: true,
        gpu_active: true,
    };
    assert_eq!(select_pstate(PowerProfile::Quiet, active_gpu, 0, 2), (1, false));
    assert_eq!(select_pstate(PowerProfile::Quiet, active_gpu, 3, 2), (2, false));
    assert_eq!(
        select_fan_curves(PowerProfile::Quiet, active_gpu),
        (FanCurve::Quiet, FanCurve::Quiet)
    );

    let idle = WorkloadState {
        cpu_active: false,
        gpu_active: false,
    };
    assert_eq!(select_pstate(PowerProfile::Turbo, active_gpu, 3, 2), (1, false));
    assert_eq!(
        select_fan_curves(PowerProfile::Turbo, idle),
        (FanCurve::Turbo, FanCurve::Turbo)
    );
}

#[test]
fn thermal_tier_keeps_cpb_boost_until_93c_and_preserves_safety_clamps() {
    // 86..92 C remains tier 0 (CPB boost ON) so warm Zen laptops stay at full single-thread boost.
    let mut tier = 0;
    for t in [75u8, 86, 88, 92] {
        tier = advance_thermal_tier(tier, t);
        assert_eq!(tier, 0, "expected tier 0 at {t} C");
    }
    // 93 C enters tier 1 (P0 without boost), hysteresis holds until <= 89 C.
    tier = advance_thermal_tier(tier, 93);
    assert_eq!(tier, 1);
    assert_eq!(advance_thermal_tier(tier, 90), 1);
    assert_eq!(advance_thermal_tier(tier, 89), 0);

    // 96 C enters tier 2 (P1), 98 C enters tier 3 (P2), stepping down cleanly with hysteresis.
    tier = advance_thermal_tier(1, 96);
    assert_eq!(tier, 2);
    assert_eq!(advance_thermal_tier(tier, 94), 2);
    assert_eq!(advance_thermal_tier(tier, 93), 1);
    tier = advance_thermal_tier(2, 98);
    assert_eq!(tier, 3);
    assert_eq!(advance_thermal_tier(tier, 96), 3);
    assert_eq!(advance_thermal_tier(tier, 95), 2);
}
