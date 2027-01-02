use core::sync::atomic::Ordering;

use cranos_runtime::power_policy::{
    FanCurve, PowerProfile, WorkloadState, select_fan_curves, select_fan_duty_step,
};

use super::super::state::{
    CLEVO_LOGGED_ENABLED, CLEVO_SUBSYS, CPU_EMERG_STREAK, LAST_CPU_DUTY, LAST_GPU_DUTY,
    LAST_WRITTEN_CPU, LAST_WRITTEN_GPU, MANUAL_CPU_FAN, MANUAL_GPU_FAN,
};
use super::clevo::clevo_write_fan_duties;
use crate::kprintln;

// Exact QUIET-90-84 silent idle fan curves (base target = 95 C)
const QUIET95_CPU_T: [u8; 7] = [55, 85, 90, 93, 96, 98, 99];
const QUIET95_CPU_D: [u8; 7] = [42, 48, 55, 75, 190, 235, 255];

const QUIET95_GPU_T: [u8; 7] = [60, 78, 84, 85, 87, 89, 90];
const QUIET95_GPU_D: [u8; 7] = [38, 45, 50, 55, 85, 130, 255];

// Active LLM cooling curve for Auto mode while busy: proactively cools the CPU
// between 68..88 C so sustained prefill/decode stays locked in P0 without hitting 95 C.
const LLM_ACTIVE_CPU_T: [u8; 7] = [55, 68, 76, 82, 87, 91, 95];
const LLM_ACTIVE_CPU_D: [u8; 7] = [85, 130, 175, 210, 235, 250, 255];

const TURBO_CPU_T: [u8; 7] = [50, 65, 74, 80, 85, 90, 94];
const TURBO_CPU_D: [u8; 7] = [55, 120, 165, 205, 235, 255, 255];

const TURBO_GPU_T: [u8; 7] = [55, 70, 78, 82, 85, 88, 90];
const TURBO_GPU_D: [u8; 7] = [50, 95, 140, 175, 210, 240, 255];

// Safe GPU fan fallback if EC GPU temperature ever fails to read
const GPU_FAIL_DUTY_IDLE: u8 = 64;
const GPU_FAIL_DUTY_ACTIVE: u8 = 165;

fn interpolate_curve_shifted(temp_c: u8, ts: &[u8; 7], ds: &[u8; 7], shift_down: u8) -> u8 {
    let eff = temp_c.saturating_add(shift_down);
    if eff <= ts[0] {
        return ds[0];
    }
    for i in 1..ts.len() {
        if eff <= ts[i] {
            let t0 = ts[i - 1] as i32;
            let t1 = ts[i] as i32;
            let d0 = ds[i - 1] as i32;
            let d1 = ds[i] as i32;
            let num = (eff as i32 - t0) * (d1 - d0);
            let den = (t1 - t0).max(1);
            return (d0 + num / den).clamp(0, 255) as u8;
        }
    }
    ds[ts.len() - 1]
}

pub(in crate::power) struct FanStep {
    pub(in crate::power) prof: PowerProfile,
    pub(in crate::power) workload: WorkloadState,
    pub(in crate::power) cpu_t: u8,
    pub(in crate::power) smooth_cpu_t: u8,
    pub(in crate::power) gpu_t: u8,
    pub(in crate::power) smooth_gpu_t: u8,
    pub(in crate::power) shift_down: u8,
    pub(in crate::power) dt_ms: u64,
}

pub(in crate::power) fn update_clevo_fans(step: FanStep) {
    let FanStep {
        prof,
        workload,
        cpu_t,
        smooth_cpu_t,
        gpu_t,
        smooth_gpu_t,
        shift_down,
        dt_ms,
    } = step;
    let is_active = workload.is_active();
    let (cpu_curve, gpu_curve) = select_fan_curves(prof, workload);
    let (cpu_ts, cpu_ds) = match cpu_curve {
        FanCurve::Turbo => (&TURBO_CPU_T, &TURBO_CPU_D),
        FanCurve::ActiveCpu => (&LLM_ACTIVE_CPU_T, &LLM_ACTIVE_CPU_D),
        FanCurve::Quiet => (&QUIET95_CPU_T, &QUIET95_CPU_D),
    };
    let (gpu_ts, gpu_ds) = match gpu_curve {
        FanCurve::Turbo => (&TURBO_GPU_T, &TURBO_GPU_D),
        FanCurve::ActiveCpu | FanCurve::Quiet => (&QUIET95_GPU_T, &QUIET95_GPU_D),
    };

    let m_cpu = MANUAL_CPU_FAN.load(Ordering::Acquire);
    let m_gpu = MANUAL_GPU_FAN.load(Ordering::Acquire);
    let target_cpu = if m_cpu > 0 {
        m_cpu
    } else {
        interpolate_curve_shifted(smooth_cpu_t.max(40), cpu_ts, cpu_ds, shift_down)
    };
    let target_gpu = if m_gpu > 0 {
        m_gpu
    } else if smooth_gpu_t >= 25 {
        interpolate_curve_shifted(smooth_gpu_t, gpu_ts, gpu_ds, 0)
    } else if is_active || cpu_t >= 90 {
        GPU_FAIL_DUTY_ACTIVE
    } else {
        GPU_FAIL_DUTY_IDLE
    };

    let cur_cpu = LAST_CPU_DUTY.load(Ordering::Relaxed);
    let cur_gpu = LAST_GPU_DUTY.load(Ordering::Relaxed);
    let w_cpu = LAST_WRITTEN_CPU.load(Ordering::Relaxed);
    let w_gpu = LAST_WRITTEN_GPU.load(Ordering::Relaxed);

    // Gentle silent ramp (+20/s up, -7/s down) at idle; brisk cooling during LLM/VR/Turbo.
    let up_rate: u64 = if ((workload.llm_busy || workload.vr_active) && prof != PowerProfile::Quiet)
        || prof == PowerProfile::Turbo
    {
        80
    } else {
        20
    };
    let slew = |cur: u8, target: u8, cooled_c: u8| -> u8 {
        if target > cur {
            let step = ((up_rate * dt_ms) / 1000).max(2) as u8;
            cur.saturating_add(step).min(target)
        } else if target < cur {
            // Step down briskly (-25/s) when far above target and already cool,
            // then glide smoothly (-7/s) once near steady-state silence.
            let down_rate: u64 = if cur.saturating_sub(target) > 30 && cooled_c < 93 {
                25
            } else {
                7
            };
            let step = ((down_rate * dt_ms) / 1000).max(1) as u8;
            cur.saturating_sub(step).max(target)
        } else {
            cur
        }
    };

    // On the first post-boot EC write (or first recovery after firmware fallback), cap
    // initial curve lookup at 93 C against transient POST spikes while bypassing slew-from-0.
    let init_cpu = interpolate_curve_shifted(cpu_t.clamp(45, 93), cpu_ts, cpu_ds, shift_down);
    let mut next_cpu =
        select_fan_duty_step(w_cpu, init_cpu, slew(cur_cpu, target_cpu, cpu_t), m_cpu);
    let mut next_gpu =
        select_fan_duty_step(w_gpu, target_gpu, slew(cur_gpu, target_gpu, gpu_t), m_gpu);

    // Fast firm clamps (bypass gentle up-slew): CPU >= 96 C -> 190, GPU >= 89 C -> 185
    let cpu_high_t = 96u8.saturating_sub(shift_down);
    let cpu_emerg_t = 98u8.saturating_sub(shift_down);
    if cpu_t >= cpu_high_t && next_cpu < 190 {
        next_cpu = 190;
    }
    if gpu_t >= 89 && next_gpu < 185 {
        next_gpu = 185;
    }

    // Two-sample CPU emergency (>= 98 C) and immediate GPU emergency (>= 90 C)
    if cpu_t >= cpu_emerg_t {
        let streak = CPU_EMERG_STREAK
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        if streak >= 2 || cpu_t >= 99 {
            next_cpu = 255;
        }
    } else {
        CPU_EMERG_STREAK.store(0, Ordering::Relaxed);
    }
    if gpu_t >= 90 {
        next_gpu = 255;
    }

    LAST_CPU_DUTY.store(next_cpu, Ordering::Release);
    LAST_GPU_DUTY.store(next_gpu, Ordering::Release);

    let emerg = next_cpu == 255 || next_gpu == 255 || cpu_t >= cpu_high_t || gpu_t >= 89;
    if (emerg && (next_cpu != w_cpu || next_gpu != w_gpu))
        || next_cpu.abs_diff(w_cpu) >= 8
        || next_gpu.abs_diff(w_gpu) >= 8
        || w_cpu == 0
    {
        let ok = clevo_write_fan_duties(next_cpu, next_gpu);
        if ok && !CLEVO_LOGGED_ENABLED.swap(true, Ordering::AcqRel) {
            kprintln!(
                "[power] Clevo EC QUIET-95 control enabled (subsys={:#010x} cpu_t={}C gpu_t={:?}C cpu_d={} gpu_d={})",
                CLEVO_SUBSYS.load(Ordering::Relaxed),
                cpu_t,
                (gpu_t >= 25).then_some(gpu_t),
                next_cpu,
                next_gpu
            );
        }
    }
}
