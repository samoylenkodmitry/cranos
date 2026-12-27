#![forbid(unsafe_code)]

use alloc::string::String;

use cranos_runtime::color_management_policy::{
    ColorEvaluationContext, ColorManagementEngine, ColorManagementSelftestReport, ColorSpace,
    DisplayColorConfig, DisplayId, DisplayKind, DisplayPowerState, MAX_MANAGED_DISPLAYS,
    run_selftest,
};
use cranos_runtime::kernel_policy_tail_hotpath::{
    ColorDisplayEvalView, ColorPolicyKernelView, write_color_policy_selftest_json,
    write_color_policy_status_json,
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

    let dummy = ColorDisplayEvalView {
        display_id: 0,
        kind: "",
        color_space: "",
        gamma_milli: 0,
        sdr_white_nits: 0,
        max_luminance_nits: 0,
        sdr_white_scale_permille: 0,
        effective_kelvin: 0,
        bypass_reason: "",
        final_gain_permille: [0; 3],
        icc_profile_hash: 0,
    };
    let mut evals = [dummy; MAX_MANAGED_DISPLAYS];
    let mut evals_len = 0usize;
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
        evals[evals_len] = ColorDisplayEvalView {
            display_id: cfg.display_id.0,
            kind: cfg.kind.as_str(),
            color_space: cfg.color_space.as_str(),
            gamma_milli: cfg.gamma_milli,
            sdr_white_nits: cfg.sdr_white_nits,
            max_luminance_nits: cfg.max_luminance_nits,
            sdr_white_scale_permille: cfg.sdr_white_scale_permille(),
            effective_kelvin: kelvin,
            bypass_reason: bypass,
            final_gain_permille: gain,
            icc_profile_hash: cfg.icc_profile_hash,
        };
        evals_len += 1;
    }

    let primary_sample = DisplayColorConfig {
        display_id: DisplayId(0),
        kind: DisplayKind::InternalLaptopPanel,
        color_space: ColorSpace::Srgb,
        ..DisplayColorConfig::default()
    };

    let mut out = String::with_capacity(512 + evals_len * 256);
    write_color_policy_status_json(
        &mut out,
        &ColorPolicyKernelView {
            night_light: nl,
            current_pct: eng.brightness().current_pct(),
            target_pct: eng.brightness().target_pct(),
            user_target_pct: eng.brightness().user_target_pct(),
            default_gamma_milli: primary_sample.gamma_milli,
            evaluations: eng.evaluations(),
            bypassed_evaluations: eng.bypassed_evaluations(),
            displays: &evals[..evals_len],
            selftest_runs,
            last_selftest,
        },
    );
    out
}

/// Runs deterministic Night-Light ramp, smart bypass, blackout prevention, brightness smoother,
/// and `CRNCLR01` verification (`POST /desktop/color/selftest`).
pub fn selftest_json() -> String {
    let report = run_selftest();
    let mut out = String::with_capacity(384);
    write_color_policy_selftest_json(&mut out, &report);
    let mut guard = COLOR_POLICY_STATE.lock();
    guard.selftest_runs = guard.selftest_runs.saturating_add(1);
    guard.last_selftest = Some(report);
    out
}
