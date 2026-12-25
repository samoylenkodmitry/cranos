#![forbid(unsafe_code)]

use alloc::{format, string::String, vec::Vec};

use cranos_runtime::color_management_policy::{
    COLOR_POLICY_WIRE_BYTES, ColorEvaluationContext, ColorManagementEngine,
    ColorManagementSelftestReport, ColorSpace, DisplayColorConfig, DisplayId, DisplayKind,
    DisplayPowerState, MAX_MANAGED_DISPLAYS, run_selftest,
};

use crate::sync::SpinMutex;

struct ColorKernelState {
    engine: Option<ColorManagementEngine>,
    last_selftest: Option<ColorManagementSelftestReport>,
    selftest_runs: u64,
}

impl ColorKernelState {
    const fn new() -> Self {
        Self {
            engine: None,
            last_selftest: None,
            selftest_runs: 0,
        }
    }

    fn engine_mut(&mut self) -> &mut ColorManagementEngine {
        self.engine
            .get_or_insert_with(ColorManagementEngine::default)
    }
}

static COLOR_POLICY_STATE: SpinMutex<ColorKernelState> = SpinMutex::new(ColorKernelState::new());

fn selftest_json_obj(report: &ColorManagementSelftestReport) -> serde_json::Value {
    serde_json::json!({
        "passed": report.passed,
        "night_light_ramp_passed": report.night_light_ramp_passed,
        "smart_bypass_passed": report.smart_bypass_passed,
        "blackout_guard_passed": report.blackout_guard_passed,
        "brightness_smoother_passed": report.brightness_smoother_passed,
        "persistence_passed": report.persistence_passed,
    })
}

/// Returns active per-display color space, Night-Light status, and blackout-safe brightness
/// telemetry (`GET /desktop/color/policy`).
pub fn policy_json() -> String {
    let mut guard = COLOR_POLICY_STATE.lock();
    let selftest_runs = guard.selftest_runs;
    let last_selftest = guard.last_selftest;
    let eng = guard.engine_mut();
    let nl = eng.night_light();
    let mut slots: [Option<DisplayColorConfig>; MAX_MANAGED_DISPLAYS] =
        [None; MAX_MANAGED_DISPLAYS];
    let count = eng.copy_displays(&mut slots);

    let mut displays_json = Vec::with_capacity(count);
    for cfg in slots[..count].iter().flatten() {
        let eval = eng.evaluate_display_color(ColorEvaluationContext {
            display_id: cfg.display_id,
            minute_of_day: 12 * 60,
            color_accurate_app_focused: false,
            fullscreen_direct_scanout: false,
            power_state: DisplayPowerState::Active,
        });
        let (kelvin, bypass, gain) = match eval {
            Ok(out) => (
                out.effective_kelvin,
                out.bypass_reason.as_str(),
                [out.final_gain.r, out.final_gain.g, out.final_gain.b],
            ),
            Err(_) => (
                6_500,
                "error",
                [cfg.user_gain.r, cfg.user_gain.g, cfg.user_gain.b],
            ),
        };
        displays_json.push(serde_json::json!({
            "display_id": cfg.display_id.0,
            "kind": cfg.kind.as_str(),
            "color_space": cfg.color_space.as_str(),
            "gamma_milli": cfg.gamma_milli,
            "sdr_white_nits": cfg.sdr_white_nits,
            "max_luminance_nits": cfg.max_luminance_nits,
            "sdr_white_scale_permille": cfg.sdr_white_scale_permille(),
            "effective_kelvin": kelvin,
            "bypass_reason": bypass,
            "final_gain_permille": gain,
            "icc_profile_hash": cfg.icc_profile_hash,
        }));
    }

    let primary_sample = DisplayColorConfig {
        display_id: DisplayId(0),
        kind: DisplayKind::InternalLaptopPanel,
        color_space: ColorSpace::Srgb,
        ..DisplayColorConfig::default()
    };

    let out = serde_json::json!({
        "ok": true,
        "policy_wire_bytes": COLOR_POLICY_WIRE_BYTES,
        "night_light": {
            "enabled": nl.enabled,
            "sunset_minute_of_day": nl.sunset_minute_of_day,
            "sunrise_minute_of_day": nl.sunrise_minute_of_day,
            "ramp_mins": nl.ramp_mins,
            "target_kelvin": nl.target_kelvin,
            "bypass_on_fullscreen_game": nl.bypass_on_fullscreen_game,
        },
        "brightness": {
            "current_pct": eng.brightness().current_pct(),
            "target_pct": eng.brightness().target_pct(),
            "user_target_pct": eng.brightness().user_target_pct(),
        },
        "default_gamma_milli": primary_sample.gamma_milli,
        "evaluations": eng.evaluations(),
        "bypassed_evaluations": eng.bypassed_evaluations(),
        "displays": displays_json,
        "selftest_runs": selftest_runs,
        "last_selftest": last_selftest.as_ref().map(selftest_json_obj),
    });
    format!("{out}\n")
}

/// Runs deterministic Night-Light ramp, smart bypass, blackout prevention, brightness smoother,
/// and `CRNCLR01` verification (`POST /desktop/color/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    let report_obj = selftest_json_obj(&report);
    let passed = report.passed;
    let mut guard = COLOR_POLICY_STATE.lock();
    guard.selftest_runs = guard.selftest_runs.saturating_add(1);
    guard.last_selftest = Some(report);
    format!(
        "{}\n",
        serde_json::json!({
            "ok": passed,
            "report": report_obj,
        })
    )
}
