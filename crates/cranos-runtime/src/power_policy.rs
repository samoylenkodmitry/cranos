//! Pure CPU P-state, thermal hysteresis, activity-rate gating, and fan-curve selection policy.
//!
//! Shared between bare-metal `cranos-kernel::power` and host-side tests so idle desktop silence,
//! light apps, sustained GPU/VR workloads, and bare-metal LLM inference follow one verified policy.

use core::sync::atomic::{AtomicU8, Ordering};

/// Clevo NH5xAx EC81 RAM mailbox offsets (ACPI `ssdt4.dsl` `OperationRegion EC81`).
pub const CLEVO_EC_FCMD: u8 = 0xF8;
pub const CLEVO_EC_FDAT: u8 = 0xF9;
pub const CLEVO_EC_FBUF: u8 = 0xFA;
pub const CLEVO_EC_CMD_SET_FAN: u8 = 0xC1;

/// Bitmask covering all four Clevo EC fan channels (`ch 1..=4`, bits `0..=3`).
pub const CLEVO_ALL_CHANNELS_MASK: u8 = 0x0F;

/// Hardware I/O interface for Clevo EC RAM fan-duty writes and automatic-control restoration.
pub trait ClevoEcIo {
    fn write_ram(&mut self, offset: u8, val: u8) -> bool;
    fn delay_us(&mut self, us: u64);
}

/// Hold duration after sustained CPU or GPU workload activity before dropping back to silent idle.
pub const ACTIVE_HOLD_NS: u64 = 1_500_000_000;
/// A start keeps the speed of the cores for this time. A program that shows no picture then rests like any other one.
pub const START_HOLD_NS: u64 = 30_000_000_000;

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

/// Up to this power of the whole processor only few cores work.
const LIGHT_W: u32 = 55;
/// Light work ends at this power. The distance keeps the speed steady.
const HEAVY_W: u32 = 75;
/// From this temperature on the fans get loud, so the tiers count for light work too.
const LIGHT_LIMIT_C: u8 = 95;

/// Returns `true` while only few cores work. Without a power meter all work counts as heavy.
pub const fn is_light_work(was_light: bool, cpu_w: Option<u32>) -> bool {
    match cpu_w {
        Some(watts) => watts <= LIGHT_W || was_light && watts < HEAVY_W,
        None => false,
    }
}

/// The tier for the speed of the cores.
///
/// The quiet fan curve lets a resting computer stay at 93 C. The tiers alone then hold the slowest speed
/// for ever, because they need 88 C to go down. A few cores at the base speed heat the processor little, so
/// light work gets it (tier 1) below [`LIGHT_LIMIT_C`].
pub const fn speed_tier(tier: u8, eff_cpu_c: u8, light: bool) -> u8 {
    if light && eff_cpu_c < LIGHT_LIMIT_C && tier > 1 { 1 } else { tier }
}

/// Work that stood still because of the heat goes on below this temperature. A computer rests at up to 93 C, so
/// a lower limit could stop this work for ever.
const EXTRA_WORK_C: u8 = 94;

/// Returns `true` while the processor is too warm for work that nobody waits for, for example the
/// preparation of a program.
///
/// The quiet fan curve lets a resting computer stay between 80 and 93 C. So the limit is the start of the
/// loud fans.
pub const fn is_too_warm_for_extra_work(was: bool, eff_cpu_c: u8) -> bool {
    eff_cpu_c >= LIGHT_LIMIT_C || was && eff_cpu_c >= EXTRA_WORK_C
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

/// Decision for handling a CPU temperature sample inside `power::tick`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuTempStep {
    /// Live temperature reading (`> 0` °C) ready for smoothing, P-states, and fan curves.
    Valid(u8),
    /// A CPU temperature sensor is expected on a laptop with EC fan control, but returned no
    /// valid reading: fail closed to firmware automatic fan control and skip manual EC writes.
    FailClosedToFirmware,
    /// Platform has no mandatory sensor+EC pairing; continue with the previously cached reading.
    UseCached(u8),
}

/// Evaluates whether a CPU temperature poll can drive manual fan/P-state policy or must fail
/// closed to firmware automatic fan control.
#[inline]
pub const fn evaluate_cpu_temp_sample(
    has_cpu_sensor: bool,
    has_ec: bool,
    sample: Option<u8>,
    cached_c: u8,
) -> CpuTempStep {
    match sample {
        Some(t) if t > 0 => CpuTempStep::Valid(t),
        _ if has_cpu_sensor && has_ec => CpuTempStep::FailClosedToFirmware,
        _ => CpuTempStep::UseCached(cached_c),
    }
}

/// The temperature of a card on the scale of its maker, by which the limits below stand.
///
/// The controller of a laptop has this scale. It follows the load within a second, but it gives a new value only each
/// 5 s. The sensor in the card misses the fast part: on a laptop with an RTX 2070 it gave 4 C less at rest and 11 C
/// less at full work. So it counts only for a computer without a controller, with the larger difference.
pub fn card_temperature(controller_c: Option<u8>, sensor_c: Option<f32>) -> Option<f32> {
    controller_c.map(f32::from).or(sensor_c.map(|c| c + 11.0))
}

/// Use raw validated samples. The display average can lag a fast temperature rise.
/// A missed read cannot release a pause. Cards without a sensor start unpaused.
///
/// The driver of the maker reduces the clock from 87 C on. With quiet fans it held a laptop between 88 and 90 C.
/// [`ModelPace`] does the same work here, so this pause is for a card that gets warmer all the same.
pub fn gpu_cooling(was_cooling: bool, card_c: Option<f32>) -> bool {
    match card_c {
        Some(c) if c >= 90.0 => true,
        Some(c) if c <= 85.0 => false,
        _ => was_cooling,
    }
}

/// The rests of the model between two pieces of work of the card. A warm card gets a part of the work, so that it
/// stays below the pause of [`gpu_cooling`].
pub struct ModelPace {
    began_ns: u64,
    rests_until_ns: u64,
    /// The share of the time in which the model may use the card.
    share: f32,
    warmth: usize,
    stepped_ns: u64,
    rested_ns: u64,
}

impl Default for ModelPace {
    fn default() -> Self {
        Self { began_ns: 0, rests_until_ns: 0, share: 1.0, warmth: 0, stepped_ns: 0, rested_ns: 0 }
    }
}

impl ModelPace {
    /// More time than this between two calls is a pause of the model and no work.
    const LONGEST_WORK_NS: u64 = 1_000_000_000;
    /// The controller of a laptop gives a new value each 5 s.
    const STEP_NS: u64 = 5_000_000_000;
    /// The change of the share below 88 C, at 88 C, at 89 C and from 90 C on.
    const STEPS: [f32; 4] = [0.05, 0.0, -0.15, -0.3];

    /// True when the next piece of work may begin. The caller asks only while the card has no work of the model.
    pub fn may_begin(&mut self, now_ns: u64, card_c: impl FnOnce() -> Option<f32>) -> bool {
        let began = core::mem::take(&mut self.began_ns);
        let work = now_ns.saturating_sub(began);
        if began != 0 && work < Self::LONGEST_WORK_NS {
            self.look(now_ns, card_c());
            let rest = (work as f32 * (1.0 / self.share - 1.0)) as u64;
            self.rests_until_ns = now_ns + rest;
            self.rested_ns += rest;
        }
        let begins = now_ns >= self.rests_until_ns;
        if begins {
            self.began_ns = now_ns;
        }
        begins
    }

    /// Fits the share to the temperature. A pause of the model needs this call too, because its cause is the warmest
    /// value. A warmer card counts at once. Otherwise one value counts once.
    pub fn look(&mut self, now_ns: u64, card_c: Option<f32>) {
        let Some(card_c) = card_c else { return };
        let warmth = [88.0, 89.0, 90.0].iter().filter(|&&from| card_c >= from).count();
        if warmth > self.warmth || now_ns.saturating_sub(self.stepped_ns) >= Self::STEP_NS {
            (self.warmth, self.stepped_ns) = (warmth, now_ns);
            self.share = (self.share + Self::STEPS[warmth]).clamp(0.2, 1.0);
        }
    }

    /// The share of the time for the model, and the time of all its rests.
    pub fn share_and_rests(&self) -> (f32, u64) {
        (self.share, self.rested_ns)
    }
}

/// Read the sensor register of an NVIDIA card since Pascal (`0x020460`) in degrees Celsius.
/// The value is None without the valid bit, also when the card does not answer and all bits read as one.
pub fn card_sensor_c(raw: u32) -> Option<f32> {
    let c = (raw & 0x0001_FFF8) as f32 / 256.0;
    (raw & 0x2000_0000 != 0 && c > 0.0 && c < 128.0).then_some(c)
}

/// Only the model waits. Neither pause owns or clears the other one.
pub const fn gpu_inference_paused(attached: bool, manual: bool, cooling: bool) -> bool {
    attached && (manual || cooling)
}

pub const fn gpu_poll_interval_ns(last_c: u8, gpu_inference: bool) -> u64 {
    if gpu_inference {
        200_000_000
    } else if last_c >= 80 {
        500_000_000
    } else {
        2_000_000_000
    }
}

/// Returns `true` when the EC GPU temperature sensor should be polled now.
/// A zero `last_poll_ns` means no poll has occurred yet since boot, so early ticks (< 2 s uptime)
/// still read the GPU sensor immediately.
#[inline]
pub const fn should_poll_gpu_temp(now_ns: u64, last_poll_ns: u64, interval_ns: u64) -> bool {
    last_poll_ns == 0 || now_ns.saturating_sub(last_poll_ns) >= interval_ns
}

/// Chooses the fan duty before emergency clamps are applied.
/// On the first post-boot EC write (`last_written == 0`), jumps straight to `initial_duty` instead
/// of slewing upward from zero duty.
#[inline]
pub const fn select_fan_duty_step(
    last_written: u8,
    initial_duty: u8,
    slewed_duty: u8,
    manual_duty: u8,
) -> u8 {
    if manual_duty > 0 {
        manual_duty
    } else if last_written == 0 {
        initial_duty
    } else {
        slewed_duty
    }
}

/// Returns `true` when P-state/CPB MSRs must be pushed to all online primary cores.
#[inline]
pub const fn should_reconcile_pstate(
    prev_pstate: u8,
    prev_boost: bool,
    want_pstate: u8,
    want_boost: bool,
    force: bool,
) -> bool {
    force || prev_pstate != want_pstate || prev_boost != want_boost
}

/// Programs manual fan duties across Clevo EC channels 1..=4, recording each channel's bit in
/// `manual_mask` before issuing `SET_FAN` so partial writes or ambiguous command timeouts always
/// leave restoration armed for every channel that could have left firmware automatic control.
pub fn clevo_write_fan_duties_with(
    manual_mask: &AtomicU8,
    cpu_duty: u8,
    gpu_duty: u8,
    io: &mut impl ClevoEcIo,
) -> bool {
    let duties = [
        (1u8, cpu_duty),
        (2u8, gpu_duty),
        (3u8, gpu_duty),
        (4u8, gpu_duty),
    ];
    for (ch, duty) in duties {
        let bit = 1u8 << (ch - 1);
        if !io.write_ram(CLEVO_EC_FDAT, ch) || !io.write_ram(CLEVO_EC_FBUF, duty) {
            return false;
        }
        manual_mask.fetch_or(bit, Ordering::AcqRel);
        if !io.write_ram(CLEVO_EC_FCMD, CLEVO_EC_CMD_SET_FAN) {
            return false;
        }
        io.delay_us(200);
    }
    true
}

/// Restores every Clevo EC fan channel marked in `manual_mask` back to firmware automatic control
/// (`FDAT = 0xFF, FBUF = ch, FCMD = SET_FAN`). Clears a channel's bit only after all three EC RAM
/// writes succeed, so incomplete restores stay armed and retry on subsequent calls until every
/// channel has returned to automatic control.
pub fn clevo_restore_auto_fans_with(manual_mask: &AtomicU8, io: &mut impl ClevoEcIo) -> bool {
    let pending = manual_mask.load(Ordering::Acquire) & CLEVO_ALL_CHANNELS_MASK;
    if pending == 0 {
        return true;
    }
    let mut all_ok = true;
    for ch in 1..=4u8 {
        let bit = 1u8 << (ch - 1);
        if (pending & bit) == 0 {
            continue;
        }
        let ok = io.write_ram(CLEVO_EC_FDAT, 0xFF)
            && io.write_ram(CLEVO_EC_FBUF, ch)
            && io.write_ram(CLEVO_EC_FCMD, CLEVO_EC_CMD_SET_FAN);
        if ok {
            manual_mask.fetch_and(!bit, Ordering::AcqRel);
        } else {
            all_ok = false;
        }
        io.delay_us(200);
    }
    all_ok
}
