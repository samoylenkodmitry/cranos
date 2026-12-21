use cranos_runtime::power_policy::{
    ACTIVE_HOLD_NS, FanCurve, PowerProfile, WorkloadState, advance_thermal_tier,
    evaluate_workload, is_within_hold, select_fan_curves, select_pstate,
};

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
    assert_eq!(select_pstate(PowerProfile::Quiet, active_gpu, 0, 2), (1, false));
    assert_eq!(select_pstate(PowerProfile::Quiet, active_gpu, 3, 2), (2, false));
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
    assert_eq!(select_pstate(PowerProfile::Turbo, active_gpu, 3, 2), (1, false));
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
