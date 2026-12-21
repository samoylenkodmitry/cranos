//! Pure CPU P-state, thermal hysteresis, activity-rate gating, and fan-curve selection policy.
//!
//! Shared between bare-metal `cranos-kernel::power` and host-side tests so idle desktop silence,
//! light apps, sustained GPU/VR workloads, and bare-metal LLM inference follow one verified policy.

/// Hold duration after sustained CPU or GPU workload activity before dropping back to silent idle.
pub const ACTIVE_HOLD_NS: u64 = 1_500_000_000;

/// Sliding window duration used to separate real sustained load from sparse background wakeups
/// (such as idle browser timers or low-rate desktop keepalive frames).
pub const ACTIVITY_WINDOW_NS: u64 = 500_000_000;

/// Minimum non-halted CPU activity samples within [`ACTIVITY_WINDOW_NS`] required to leave
/// silent idle `P2` clocks (`~16` active slices/sec).
pub const SUSTAINED_CPU_HITS: u32 = 8;

/// Minimum GPU/Venus/NVENC submission samples within [`ACTIVITY_WINDOW_NS`] required to treat
/// the GPU as actively loaded (`~24` submits/sec; ignores 2-3 FPS idle desktop refreshes).
pub const SUSTAINED_GPU_HITS: u32 = 12;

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
    pub llm_busy: bool,
    pub cpu_active: bool,
    pub gpu_active: bool,
    pub vr_active: bool,
}

impl WorkloadState {
    pub const fn is_active(self) -> bool {
        self.llm_busy || self.cpu_active || self.gpu_active || self.vr_active
    }
}

/// Returns `true` when `last_ns` records a valid activity timestamp strictly
/// within `hold_ns` of `now_ns`. A zero timestamp always means "never active".
#[inline]
pub const fn is_within_hold(now_ns: u64, last_ns: u64, hold_ns: u64) -> bool {
    last_ns != 0 && now_ns >= last_ns && (now_ns - last_ns) < hold_ns
}

/// Evaluates whether CPU, GPU, and LLM workloads are currently active given live
/// LLM busy state and the most recent sustained CPU/GPU activity timestamps.
#[inline]
pub const fn evaluate_workload(
    now_ns: u64,
    llm_busy: bool,
    vr_active: bool,
    last_busy_ns: u64,
    last_gpu_busy_ns: u64,
) -> WorkloadState {
    let gpu_active = vr_active || is_within_hold(now_ns, last_gpu_busy_ns, ACTIVE_HOLD_NS);
    let cpu_active =
        llm_busy || gpu_active || is_within_hold(now_ns, last_busy_ns, ACTIVE_HOLD_NS);
    WorkloadState {
        llm_busy,
        cpu_active,
        gpu_active,
        vr_active,
    }
}

/// Advances the CPU thermal throttle tier (`0..=3`) with hysteresis aligned to quiet-first
/// desktop laptops (`eff_cpu_c` = smoothed temperature shifted for `target_temp_c`):
/// - Tier 0 (`< 84 C`, recover `<= 80 C`): P0 + CPB boost ON (cool bursts only)
/// - Tier 1 (`84..87 C`, recover `<= 83 C`): P0 + CPB boost OFF (base clock, ~50 W cooler)
/// - Tier 2 (`88..91 C`, recover `<= 86 C`): P1 + CPB boost OFF
/// - Tier 3 (`>= 92 C`, recover `<= 88 C`): P2 + CPB boost OFF
pub const fn advance_thermal_tier(current_tier: u8, eff_cpu_c: u8) -> u8 {
    advance_thermal_tier_for_workload(current_tier, eff_cpu_c, false)
}

/// Workload-aware CPU thermal tier selector. During active VR gaming (`vr_active == true`),
/// turbo fan cooling is active and sustained CPU clocks matter more than whisper-quiet
/// acoustics, so the tier curve shifts upward by 7 C (holding P0 3.5+ GHz up to 94 C, P1 at
/// 95..98 C, and P2 only at >=99 C).
pub const fn advance_thermal_tier_for_workload(
    current_tier: u8,
    eff_cpu_c: u8,
    vr_active: bool,
) -> u8 {
    let adj = if vr_active {
        eff_cpu_c.saturating_sub(7)
    } else {
        eff_cpu_c
    };
    let mut tier = current_tier;
    if adj >= 92 {
        tier = 3;
    } else if adj >= 88 {
        if tier < 2 {
            tier = 2;
        }
    } else if adj >= 84 && tier < 1 {
        tier = 1;
    }
    if tier == 3 && adj <= 88 {
        tier = 2;
    }
    if tier == 2 && adj <= 86 {
        tier = 1;
    }
    if tier == 1 && adj <= 80 {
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
/// `Auto` keeps the quiet laptop curve for idle desktop and light apps so fans stay whisper-quiet,
/// engages `ActiveCpu` during bare-metal LLM inference, and engages `(ActiveCpu, Turbo)` during
/// active VR gaming so sustained CPU+GPU workloads hold full P0/boost clocks instead of hitting
/// Tier 3 thermal throttling (`2200 MHz`). Explicit `Turbo`/`Quiet` always win.
pub const fn select_fan_curves(
    profile: PowerProfile,
    workload: WorkloadState,
) -> (FanCurve, FanCurve) {
    match profile {
        PowerProfile::Turbo => (FanCurve::Turbo, FanCurve::Turbo),
        PowerProfile::Quiet => (FanCurve::Quiet, FanCurve::Quiet),
        PowerProfile::Auto => {
            if workload.vr_active {
                (FanCurve::Turbo, FanCurve::Turbo)
            } else if workload.llm_busy {
                (FanCurve::ActiveCpu, FanCurve::Quiet)
            } else {
                (FanCurve::Quiet, FanCurve::Quiet)
            }
        }
    }
}
