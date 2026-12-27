//! Kernel status and self-test HTTP wrapper for [`cranos_runtime::battery_power_policy`].

use alloc::string::String;

use cranos_runtime::battery_power_policy::{
    AcPowerPreferences, BatteryCriticalMonitor, BatteryPowerPolicyConfig,
    BatteryPowerSelftestReport, ChargeGovernor, LidAction, LidCloseStateMachine,
    PowerProfileArbiter, PowerSource, run_selftest,
};
use cranos_runtime::kernel_policy_tail_hotpath::{
    BatteryPolicyKernelView, write_battery_policy_selftest_json, write_battery_policy_status_json,
};

use crate::sync::SpinMutex;
use crate::{battery, brightness, cpu, power};

struct KernelBatteryPolicyState {
    config: BatteryPowerPolicyConfig,
    charge_gov: ChargeGovernor,
    power_arbiter: PowerProfileArbiter,
    lid_state: LidCloseStateMachine,
    critical_mon: BatteryCriticalMonitor,
    last_selftest: Option<BatteryPowerSelftestReport>,
    queries: u64,
}

impl KernelBatteryPolicyState {
    fn new() -> Self {
        let config = BatteryPowerPolicyConfig::default();
        let charge_gov =
            ChargeGovernor::new(config.charge_profile).unwrap_or_else(|_| unreachable!());
        let power_arbiter = PowerProfileArbiter::new(
            config.adaptation,
            PowerSource::AcPlugged,
            AcPowerPreferences::default(),
        )
        .unwrap_or_else(|_| unreachable!());
        let critical_mon =
            BatteryCriticalMonitor::new(config.critical_thresholds, config.emergency_mode)
                .unwrap_or_else(|_| unreachable!());
        Self {
            config,
            charge_gov,
            power_arbiter,
            lid_state: LidCloseStateMachine::new(),
            critical_mon,
            last_selftest: None,
            queries: 0,
        }
    }
}

static BATTERY_POLICY_STATE: SpinMutex<Option<KernelBatteryPolicyState>> = SpinMutex::new(None);

/// Evaluates an ACPI lid notification against the active clamshell-aware lid policy and live
/// AC/battery power source.
pub fn on_lid_event(external_display_connected: bool) -> LidAction {
    let ac_plugged = battery::supply().is_none_or(|s| s.plugged);
    let source = PowerSource::from_plugged(ac_plugged);
    let mut guard = BATTERY_POLICY_STATE.lock();
    let st = guard.get_or_insert_with(KernelBatteryPolicyState::new);
    st.lid_state
        .evaluate(
            true,
            source,
            external_display_connected,
            &st.config.lid_policy,
        )
        .action
}

/// Clears clamshell lid latch state after ACPI S3 wake.
pub fn reset_lid_after_wake() {
    let mut guard = BATTERY_POLICY_STATE.lock();
    if let Some(st) = guard.as_mut() {
        let _ = st
            .lid_state
            .evaluate(false, PowerSource::AcPlugged, false, &st.config.lid_policy);
    }
}

/// Evaluates current read-only battery/AC/brightness telemetry against the active battery &
/// power policy and formats `GET /power/battery/policy` JSON.
pub fn policy_json() -> String {
    let supply = battery::supply();
    let pwr = power::snapshot();
    let bright = brightness::percent();
    let now_ms = cpu::now_nanos() / 1_000_000;

    let ac_plugged = supply.is_none_or(|s| s.plugged);
    let bat_pct = supply.and_then(|s| s.battery).map(|b| b.percent);
    let source = PowerSource::from_plugged(ac_plugged);

    let mut out = String::with_capacity(1024);
    {
        let mut guard = BATTERY_POLICY_STATE.lock();
        let st = guard.get_or_insert_with(KernelBatteryPolicyState::new);
        st.queries = st.queries.saturating_add(1);
        let charge_decision = st.charge_gov.evaluate(ac_plugged, bat_pct.unwrap_or(100));
        let adaptation = st.power_arbiter.evaluate(source, now_ms, false);
        let lid_decision = st
            .lid_state
            .evaluate(false, source, false, &st.config.lid_policy);
        let _ = st.critical_mon.evaluate(ac_plugged, bat_pct.unwrap_or(100));
        write_battery_policy_status_json(
            &mut out,
            &BatteryPolicyKernelView {
                queries: st.queries,
                config: st.config,
                ac_plugged,
                supply_detected: supply.is_some(),
                battery: supply.and_then(|s| s.battery),
                panel_brightness_pct: bright,
                thermal_profile: pwr.profile.label(),
                cpu_temp_c: pwr.temp_c,
                gpu_temp_c: pwr.gpu_temp_c,
                is_hypervisor: pwr.is_hypervisor,
                charge_decision,
                adaptation,
                lid_decision,
                critical_stage: st.critical_mon.stage().as_str(),
                last_selftest: st.last_selftest.as_ref(),
            },
        );
    }
    out
}

/// Executes the built-in battery/power policy self-test (`POST /power/battery/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let mut body = String::with_capacity(384);
    write_battery_policy_selftest_json(&mut body, &report);
    {
        let mut guard = BATTERY_POLICY_STATE.lock();
        let st = guard.get_or_insert_with(KernelBatteryPolicyState::new);
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
