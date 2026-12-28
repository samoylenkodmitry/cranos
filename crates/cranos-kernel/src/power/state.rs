use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::energy::EnergyMeter;
use cranos_runtime::kernel_tail_13mod_hotpath::format_power_header_pill;
use cranos_runtime::power_policy::{PowerProfile, card_temperature};

use crate::sync::SpinMutex;

#[derive(Clone, Copy, Debug)]
pub struct PowerSnapshot {
    pub profile: PowerProfile,
    pub temp_c: Option<u8>,
    pub gpu_temp_c: Option<u8>,
    pub target_temp_c: u8,
    pub pstate: u8,
    pub pstate_mhz: u32,
    pub boost_enabled: bool,
    /// The mean power of the processor in the last second. Some processors have no counter for it.
    pub cpu_w: Option<u32>,
    pub fan_duty: Option<u8>,
    pub gpu_fan_duty: Option<u8>,
    pub has_pstate: bool,
    pub is_hypervisor: bool,
}

pub(super) static IS_HYPERVISOR: AtomicBool = AtomicBool::new(false);
pub(super) static HAS_AMD_PSTATES: AtomicBool = AtomicBool::new(false);
pub(super) static HAS_AMD_SMN_TEMP: AtomicBool = AtomicBool::new(false);
pub(super) static HAS_INTEL_DTS_TEMP: AtomicBool = AtomicBool::new(false);
pub(super) static INTEL_USE_PKG_DTS: AtomicBool = AtomicBool::new(false);
pub(super) static INTEL_TJMAX_C: AtomicU8 = AtomicU8::new(100);
pub(super) static INTEL_CUR_MHZ: AtomicU32 = AtomicU32::new(0);
pub(super) static ENERGY: SpinMutex<Option<(EnergyMeter, u32)>> = SpinMutex::new(None);
pub(super) static CPU_W: AtomicU32 = AtomicU32::new(u32::MAX);
pub(super) static LIGHT_WORK: AtomicBool = AtomicBool::new(false);
pub(super) static HAS_CLEVO_EC: AtomicBool = AtomicBool::new(false);
pub(super) static CLEVO_SUBSYS: AtomicU32 = AtomicU32::new(0);
pub(super) static CLEVO_MANUAL_MASK: AtomicU8 = AtomicU8::new(0);
pub(super) static CLEVO_LOGGED_ENABLED: AtomicBool = AtomicBool::new(false);
pub(super) static PSTATE_RECONCILED: AtomicBool = AtomicBool::new(false);

pub(super) static MAX_PSTATE: AtomicU8 = AtomicU8::new(0);
pub(super) static PSTATE_MHZ: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];

pub(super) static PROFILE: AtomicU8 = AtomicU8::new(PowerProfile::Auto as u8);
// Default 95 C quiet ceiling matching samarch clevo-thermald / QUIET-90-84 policy
pub(super) static TARGET_TEMP_C: AtomicU8 = AtomicU8::new(95);
pub(super) static TARGET_PSTATE: AtomicU8 = AtomicU8::new(0);
pub(super) static TARGET_BOOST: AtomicBool = AtomicBool::new(false);
pub(super) static POLICY_EPOCH: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_TEMP_C: AtomicU8 = AtomicU8::new(0);
pub(super) static LAST_GPU_TEMP_C: AtomicU8 = AtomicU8::new(0);
pub(super) static MODEL_PACE: (AtomicU8, AtomicU64) = (AtomicU8::new(100), AtomicU64::new(0));
pub(super) static GPU_COOLING: AtomicBool = AtomicBool::new(false);
pub(super) static LAST_CPU_DUTY: AtomicU8 = AtomicU8::new(0);
pub(super) static LAST_GPU_DUTY: AtomicU8 = AtomicU8::new(0);
pub(super) static LAST_WRITTEN_CPU: AtomicU8 = AtomicU8::new(0);
pub(super) static LAST_WRITTEN_GPU: AtomicU8 = AtomicU8::new(0);
// 0 = curve control, 35..=255 = os_tune manual duty
pub(super) static MANUAL_CPU_FAN: AtomicU8 = AtomicU8::new(0);
pub(super) static MANUAL_GPU_FAN: AtomicU8 = AtomicU8::new(0);
pub(super) static CPU_EMERG_STREAK: AtomicU8 = AtomicU8::new(0);
pub(super) static LAST_TICK_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_BUSY_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static START_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_GPU_BUSY_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_GPU_POLL_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_PILL_UPDATE_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_PILL_CPU_C: AtomicU8 = AtomicU8::new(0);
pub(super) static LAST_PILL_GPU_C: AtomicU8 = AtomicU8::new(0);
pub(super) static LAST_PILL_DUTY: AtomicU8 = AtomicU8::new(0);
pub(super) static ACTIVITY_WIN_START_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static ACTIVITY_CPU_HITS: AtomicU32 = AtomicU32::new(0);
pub(super) static ACTIVITY_GPU_HITS: AtomicU32 = AtomicU32::new(0);
pub(super) static FORCE_TICK: AtomicBool = AtomicBool::new(false);
// 0 = P0+boost, 1 = P0 no-boost, 2 = P1 no-boost, 3 = P2 no-boost
pub(super) static THERMAL_TIER: AtomicU8 = AtomicU8::new(0);
pub(super) static TOO_WARM: AtomicBool = AtomicBool::new(false);

// 10-sample moving average ring buffers (`SMOOTH_SAMPLES=10`)
// so single-sample Tctl spikes never rev fans or jitter the header pill.
pub(super) const SMOOTH_SAMPLES: usize = 10;
pub(super) static CPU_HIST: [AtomicU8; SMOOTH_SAMPLES] =
    [const { AtomicU8::new(0) }; SMOOTH_SAMPLES];
pub(super) static CPU_HIST_IDX: AtomicU8 = AtomicU8::new(0);
pub(super) static CPU_HIST_LEN: AtomicU8 = AtomicU8::new(0);
pub(super) static SMOOTH_CPU_C: AtomicU8 = AtomicU8::new(0);

pub(super) static GPU_HIST: [AtomicU8; SMOOTH_SAMPLES] =
    [const { AtomicU8::new(0) }; SMOOTH_SAMPLES];
pub(super) static GPU_HIST_IDX: AtomicU8 = AtomicU8::new(0);
pub(super) static GPU_HIST_LEN: AtomicU8 = AtomicU8::new(0);
pub(super) static SMOOTH_GPU_C: AtomicU8 = AtomicU8::new(0);

pub(super) fn record_smoothed(
    hist: &[AtomicU8; SMOOTH_SAMPLES],
    idx_atom: &AtomicU8,
    len_atom: &AtomicU8,
    out_atom: &AtomicU8,
    sample: u8,
) -> u8 {
    let idx = (idx_atom.load(Ordering::Relaxed) as usize) % SMOOTH_SAMPLES;
    hist[idx].store(sample, Ordering::Relaxed);
    idx_atom.store(((idx + 1) % SMOOTH_SAMPLES) as u8, Ordering::Relaxed);
    let len = len_atom
        .load(Ordering::Relaxed)
        .saturating_add(1)
        .min(SMOOTH_SAMPLES as u8);
    len_atom.store(len, Ordering::Relaxed);
    let mut sum = 0u32;
    for slot in &hist[..len as usize] {
        sum += slot.load(Ordering::Relaxed) as u32;
    }
    let avg = (sum / (len as u32).max(1)) as u8;
    out_atom.store(avg, Ordering::Release);
    avg
}

pub(super) fn cpu_w() -> Option<u32> {
    Some(CPU_W.load(Ordering::Relaxed)).filter(|&watts| watts != u32::MAX)
}

pub fn set_profile(profile: PowerProfile) {
    PROFILE.store(profile as u8, Ordering::Release);
    LAST_TICK_NS.store(0, Ordering::Relaxed);
}

pub fn set_temp_target(target_c: u8) -> u8 {
    let clamped = target_c.clamp(80, 96);
    TARGET_TEMP_C.store(clamped, Ordering::Release);
    LAST_TICK_NS.store(0, Ordering::Relaxed);
    clamped
}

/// Optional live fan override for `os_tune`: pass `Some(0)` or `None` to return to automatic curves.
/// Safety emergency overrides (>= 96 C CPU or >= 89 C GPU) always remain enforced.
pub fn set_manual_fan_override(cpu_duty: Option<u8>, gpu_duty: Option<u8>) {
    if let Some(d) = cpu_duty {
        let v = if d == 0 { 0 } else { d.clamp(35, 255) };
        MANUAL_CPU_FAN.store(v, Ordering::Release);
    }
    if let Some(d) = gpu_duty {
        let v = if d == 0 { 0 } else { d.clamp(35, 255) };
        MANUAL_GPU_FAN.store(v, Ordering::Release);
    }
    LAST_TICK_NS.store(0, Ordering::Relaxed);
}

pub fn cycle_profile() -> PowerProfile {
    let next = PowerProfile::from_u8(PROFILE.load(Ordering::Acquire)).next();
    set_profile(next);
    next
}

pub fn profile() -> PowerProfile {
    PowerProfile::from_u8(PROFILE.load(Ordering::Acquire))
}

pub fn thermal_tier() -> u8 {
    THERMAL_TIER.load(Ordering::Acquire)
}

/// See [`cranos_runtime::power_policy::is_too_warm_for_extra_work`].
pub fn is_too_warm() -> bool {
    TOO_WARM.load(Ordering::Relaxed)
}

pub(crate) fn set_model_pace(share: f32, rests_ns: u64) {
    MODEL_PACE
        .0
        .store((share * 100.0 + 0.5) as u8, Ordering::Relaxed);
    MODEL_PACE.1.store(rests_ns / 1_000_000, Ordering::Relaxed);
}

pub(crate) fn model_pace() -> (u8, u64) {
    (
        MODEL_PACE.0.load(Ordering::Relaxed),
        MODEL_PACE.1.load(Ordering::Relaxed),
    )
}

pub(crate) fn card_c() -> Option<f32> {
    let controller = Some(LAST_GPU_TEMP_C.load(Ordering::Acquire)).filter(|&c| c > 0);
    card_temperature(controller, crate::nvgpu::sensor_c())
}

pub fn is_gpu_cooling() -> bool {
    GPU_COOLING.load(Ordering::Acquire)
}

/// Emergency yield for active work at CPU >= 97 C or GPU >= 91 C.
pub fn thermal_cooldown_ms() -> u64 {
    let cpu_t =
        if HAS_AMD_SMN_TEMP.load(Ordering::Acquire) || HAS_INTEL_DTS_TEMP.load(Ordering::Acquire) {
            LAST_TEMP_C.load(Ordering::Acquire)
        } else {
            0
        };
    let gpu_t = if HAS_CLEVO_EC.load(Ordering::Acquire) {
        LAST_GPU_TEMP_C.load(Ordering::Acquire)
    } else {
        0
    };
    if cpu_t >= 98 || gpu_t >= 93 {
        120
    } else if cpu_t >= 97 || gpu_t >= 91 {
        40
    } else {
        0
    }
}

pub fn snapshot() -> PowerSnapshot {
    let p = TARGET_PSTATE.load(Ordering::Acquire);
    let mhz = if HAS_AMD_PSTATES.load(Ordering::Acquire) {
        PSTATE_MHZ[(p as usize).min(7)].load(Ordering::Relaxed)
    } else {
        INTEL_CUR_MHZ.load(Ordering::Acquire)
    };
    let temp = LAST_TEMP_C.load(Ordering::Acquire);
    let gpu_t = LAST_GPU_TEMP_C.load(Ordering::Acquire);
    let fan = LAST_CPU_DUTY.load(Ordering::Acquire);
    let gfan = LAST_GPU_DUTY.load(Ordering::Acquire);
    let has_cpu_temp =
        HAS_AMD_SMN_TEMP.load(Ordering::Acquire) || HAS_INTEL_DTS_TEMP.load(Ordering::Acquire);
    PowerSnapshot {
        profile: profile(),
        temp_c: if has_cpu_temp && temp > 0 {
            Some(temp)
        } else {
            None
        },
        gpu_temp_c: if HAS_CLEVO_EC.load(Ordering::Acquire) && gpu_t >= 25 {
            Some(gpu_t)
        } else {
            None
        },
        target_temp_c: TARGET_TEMP_C.load(Ordering::Acquire),
        pstate: p,
        pstate_mhz: mhz,
        boost_enabled: TARGET_BOOST.load(Ordering::Acquire),
        cpu_w: cpu_w(),
        fan_duty: if HAS_CLEVO_EC.load(Ordering::Acquire) && fan > 0 {
            Some(fan)
        } else {
            None
        },
        gpu_fan_duty: if HAS_CLEVO_EC.load(Ordering::Acquire) && gfan > 0 {
            Some(gfan)
        } else {
            None
        },
        has_pstate: HAS_AMD_PSTATES.load(Ordering::Acquire),
        is_hypervisor: IS_HYPERVISOR.load(Ordering::Acquire),
    }
}

/// Heat and speed for the control center. It is empty when the computer has no sensor.
pub fn format_header_pill() -> String {
    let s = snapshot();
    let smooth_cpu = SMOOTH_CPU_C.load(Ordering::Acquire);
    let smooth_gpu = SMOOTH_GPU_C.load(Ordering::Acquire);
    let display_cpu = if smooth_cpu > 0 {
        Some(smooth_cpu)
    } else {
        s.temp_c
    };
    let display_gpu = if smooth_gpu >= 25 {
        Some(smooth_gpu)
    } else {
        s.gpu_temp_c
    };
    format_power_header_pill(display_cpu, display_gpu, s.pstate_mhz, s.fan_duty)
}
