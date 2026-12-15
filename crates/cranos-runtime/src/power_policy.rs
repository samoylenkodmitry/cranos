//! Pure CPU P-state, thermal hysteresis, and fan-curve selection policy.
//!
//! Shared between bare-metal `cranos-kernel::power` and host-side tests so
//! idle desktop silence, active LLM inference, and active Linux/GPU/VR guests
//! follow one verified policy.

/// Hold duration after the most recent CPU or GPU workload activity before
/// dropping back to silent idle P-state and fan curves.
pub const ACTIVE_HOLD_NS: u64 = 1_500_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PowerProfile {
    Auto = 0,
    Quiet = 1,
    Turbo = 2,
}

impl PowerProfile {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Quiet,
            2 => Self::Turbo,
            _ => Self::Auto,
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        let lower = s.trim();
        if lower.eq_ignore_ascii_case("auto") || lower.eq_ignore_ascii_case("balanced") {
            Some(Self::Auto)
        } else if lower.eq_ignore_ascii_case("quiet") || lower.eq_ignore_ascii_case("silent") {
            Some(Self::Quiet)
        } else if lower.eq_ignore_ascii_case("turbo") || lower.eq_ignore_ascii_case("performance") {
            Some(Self::Turbo)
        } else {
            None
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Quiet => "Quiet",
            Self::Turbo => "Turbo",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Auto => Self::Quiet,
            Self::Quiet => Self::Turbo,
            Self::Turbo => Self::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FanCurve {
    Quiet,
    ActiveCpu,
    Turbo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkloadState {
    pub cpu_active: bool,
    pub gpu_active: bool,
}

impl WorkloadState {
    pub const fn is_active(self) -> bool {
        self.cpu_active || self.gpu_active
    }
}

/// Returns `true` when `last_ns` records a valid activity timestamp strictly
/// within `hold_ns` of `now_ns`. A zero timestamp always means "never active".
#[inline]
pub const fn is_within_hold(now_ns: u64, last_ns: u64, hold_ns: u64) -> bool {
    last_ns != 0 && now_ns >= last_ns && (now_ns - last_ns) < hold_ns
}

/// Evaluates whether CPU and GPU workloads are currently active given live
/// LLM busy state and the most recent recorded CPU/GPU activity timestamps.
#[inline]
pub const fn evaluate_workload(
    now_ns: u64,
    llm_busy: bool,
    last_busy_ns: u64,
    last_gpu_busy_ns: u64,
) -> WorkloadState {
    let gpu_active = is_within_hold(now_ns, last_gpu_busy_ns, ACTIVE_HOLD_NS);
    let cpu_active = llm_busy || gpu_active || is_within_hold(now_ns, last_busy_ns, ACTIVE_HOLD_NS);
    WorkloadState {
        cpu_active,
        gpu_active,
    }
}

/// Advances the CPU thermal throttle tier (`0..=3`) with hysteresis for an effective
/// temperature aligned to a 95 C target (`eff_cpu_c`):
/// - Tier 0 (`< 93 C`, recover `<= 89 C`): P0 + CPB boost ON
/// - Tier 1 (`93..95 C`, recover `<= 93 C`): P0 + CPB boost OFF
/// - Tier 2 (`96..97 C`, recover `<= 95 C`): P1 + CPB boost OFF
/// - Tier 3 (`>= 98 C`): P2 + CPB boost OFF
pub const fn advance_thermal_tier(current_tier: u8, eff_cpu_c: u8) -> u8 {
    let mut tier = current_tier;
    if eff_cpu_c >= 98 {
        tier = 3;
    } else if eff_cpu_c >= 96 {
        if tier < 2 {
            tier = 2;
        }
    } else if eff_cpu_c >= 93 && tier < 1 {
        tier = 1;
    }
    if tier == 3 && eff_cpu_c <= 95 {
        tier = 2;
    }
    if tier == 2 && eff_cpu_c <= 93 {
        tier = 1;
    }
    if tier == 1 && eff_cpu_c <= 89 {
        tier = 0;
    }
    tier
}

/// Computes the AMD Zen P-state (`0..=max_p`) and CPB boost enable flag for
/// the current profile, workload activity, and thermal tier (`0..=3`).
pub const fn select_pstate(
    profile: PowerProfile,
    workload: WorkloadState,
    tier: u8,
    max_p: u8,
) -> (u8, bool) {
    if !workload.is_active() {
        return (max_p, false);
    }
    let p1 = if max_p < 1 { max_p } else { 1 };
    match profile {
        PowerProfile::Quiet => match tier {
            3 => (max_p, false),
            _ => (p1, false),
        },
        PowerProfile::Auto => match tier {
            3 => (max_p, false),
            2 => (p1, false),
            1 => (0, false),
            _ => (0, true),
        },
        PowerProfile::Turbo => match tier {
            3 => (p1, false),
            2 => (0, false),
            _ => (0, true),
        },
    }
}

/// Selects the `(cpu_curve, gpu_curve)` pair for dual-sensor fan control.
///
/// Active GPU workloads (Venus/NVENC/VR) switch the GPU fan curve to proactive
/// `Turbo` cooling in `Auto` mode so discrete GPUs stay below thermal throttle
/// limits instead of baking on the silent idle curve, while idle desktops and
/// explicit `Quiet` mode stay on the silent curve.
pub const fn select_fan_curves(
    profile: PowerProfile,
    workload: WorkloadState,
) -> (FanCurve, FanCurve) {
    match profile {
        PowerProfile::Turbo => (FanCurve::Turbo, FanCurve::Turbo),
        PowerProfile::Quiet => (FanCurve::Quiet, FanCurve::Quiet),
        PowerProfile::Auto => {
            if workload.gpu_active {
                (FanCurve::ActiveCpu, FanCurve::Turbo)
            } else if workload.is_active() {
                (FanCurve::ActiveCpu, FanCurve::Quiet)
            } else {
                (FanCurve::Quiet, FanCurve::Quiet)
            }
        }
    }
}
