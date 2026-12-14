use cranos_runtime::power_policy::{
    ACTIVE_HOLD_NS, FanCurve, PowerProfile, WorkloadState, evaluate_workload, is_within_hold,
    select_fan_curves, select_pstate,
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
