//! Kernel status and self-test HTTP wrapper for [`cranos_runtime::battery_power_policy`].

use alloc::format;
use alloc::string::String;

use cranos_runtime::battery::Flow;
use cranos_runtime::battery_power_policy::{
    AcPowerPreferences, BATTERY_POLICY_VERSION, BatteryCriticalMonitor, BatteryPowerPolicyConfig,
    BatteryPowerSelftestReport, ChargeGovernor, LidCloseStateMachine, PowerProfileArbiter,
    PowerSource, run_selftest,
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

fn flow_str(flow: Flow) -> &'static str {
    match flow {
        Flow::Out => "discharging",
        Flow::Charging => "charging",
        Flow::Rest => "idle_on_ac",
    }
}

/// Evaluates current read-only battery/AC/brightness telemetry against the active battery &
/// power policy and formats `GET /power/battery/policy` JSON.
pub fn policy_json() -> String {
    let supply = battery::supply();
    let pwr = power::snapshot();
    let bright = brightness::percent();
    let now_ms = cpu::now_nanos() / 1_000_000;

    let ac_plugged = supply.map_or(true, |s| s.plugged);
    let bat_pct = supply.and_then(|s| s.battery).map(|b| b.percent);
    let source = PowerSource::from_plugged(ac_plugged);

    let (queries, config, charge_decision, adaptation, lid_decision, critical_stage, selftest_json) = {
        let mut guard = BATTERY_POLICY_STATE.lock();
        let st = guard.get_or_insert_with(KernelBatteryPolicyState::new);
        st.queries = st.queries.saturating_add(1);
        let charge = st.charge_gov.evaluate(ac_plugged, bat_pct.unwrap_or(100));
        let adapt = st.power_arbiter.evaluate(source, now_ms, false);
        let lid = st
            .lid_state
            .evaluate(false, source, false, &st.config.lid_policy);
        let crit_action = st.critical_mon.evaluate(ac_plugged, bat_pct.unwrap_or(100));
        let _ = crit_action;
        let selftest = st.last_selftest.as_ref().map(|r| {
            serde_json::json!({
                "passed": r.passed,
                "charge_hysteresis_verified": r.charge_hysteresis_verified,
                "boost_once_revert_verified": r.boost_once_revert_verified,
                "ac_dc_adaptation_verified": r.ac_dc_adaptation_verified,
                "clamshell_unplug_suspend_verified": r.clamshell_unplug_suspend_verified,
                "critical_flush_ladder_verified": r.critical_flush_ladder_verified,
                "codec_crc_verified": r.codec_crc_verified,
                "detail": r.detail,
            })
        });
        (
            st.queries,
            st.config,
            charge,
            adapt,
            lid,
            st.critical_mon.stage().as_str(),
            selftest,
        )
    };

    let battery_json = supply.and_then(|s| s.battery).map(|b| {
        serde_json::json!({
            "percent": b.percent,
            "flow": flow_str(b.flow),
            "minutes_remaining": b.minutes,
            "health_percent": b.health_percent,
        })
    });

    let out = serde_json::json!({
        "ok": true,
        "queries": queries,
        "codec": {
            "magic": "CRNPWR01",
            "version": BATTERY_POLICY_VERSION,
            "generation": config.generation,
        },
        "hardware": {
            "ac_plugged": ac_plugged,
            "supply_detected": supply.is_some(),
            "battery": battery_json,
            "panel_brightness_pct": bright,
            "thermal_profile": pwr.profile.label(),
            "cpu_temp_c": pwr.temp_c,
            "gpu_temp_c": pwr.gpu_temp_c,
            "is_hypervisor": pwr.is_hypervisor,
        },
        "charge_governor": {
            "base_profile": config.charge_profile.as_str(),
            "active_profile": charge_decision.active_profile.as_str(),
            "start_pct": charge_decision.thresholds.start_pct,
            "stop_pct": charge_decision.thresholds.stop_pct,
            "charge_enabled": charge_decision.charge_enabled,
            "action": charge_decision.action.as_str(),
            "boost_active": charge_decision.boost_active,
        },
        "ac_dc_adaptation": {
            "committed_source": adaptation.committed_source.as_str(),
            "display_refresh_hz": adaptation.display_refresh_hz,
            "brightness_pct": adaptation.brightness_pct,
            "pause_background_jobs": adaptation.pause_background_jobs,
            "gpu_power_cap_watts": adaptation.gpu_power_cap_watts,
            "llm_power_cap_watts": adaptation.llm_power_cap_watts,
            "ac_debounce_ms": config.adaptation.ac_debounce_ms,
        },
        "lid_policy": {
            "on_battery": config.lid_policy.on_battery.as_str(),
            "on_ac_no_external_display": config.lid_policy.on_ac_no_external_display.as_str(),
            "on_ac_with_external_display": config.lid_policy.on_ac_with_external_display.as_str(),
            "external_unplug_fallback": config.lid_policy.external_unplug_fallback.as_str(),
            "clamshell_active": lid_decision.clamshell_active,
        },
        "critical_battery": {
            "stage": critical_stage,
            "warn_pct": config.critical_thresholds.warn_pct,
            "flush_snapshots_pct": config.critical_thresholds.flush_snapshots_pct,
            "emergency_action_pct": config.critical_thresholds.emergency_action_pct,
            "emergency_mode": config.emergency_mode.as_str(),
        },
        "last_selftest": selftest_json,
    })
    .to_string();
    format!("{out}\n")
}

/// Executes the built-in battery/power policy self-test (`POST /power/battery/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let body = format!("{}\n", report.to_json());
    {
        let mut guard = BATTERY_POLICY_STATE.lock();
        let st = guard.get_or_insert_with(KernelBatteryPolicyState::new);
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
