use core::sync::atomic::Ordering;

use cranos_runtime::power_policy::{
    ACTIVE_HOLD_NS, ACTIVITY_WINDOW_NS, CpuTempStep, PowerProfile, START_HOLD_NS,
    SUSTAINED_CPU_HITS, SUSTAINED_GPU_HITS, advance_thermal_tier_for_workload, card_temperature,
    evaluate_cpu_temp_sample, evaluate_workload, gpu_cooling, gpu_poll_interval_ns, is_light_work,
    is_too_warm_for_extra_work, is_within_hold, select_pstate, should_poll_gpu_temp, speed_tier,
};

use super::ec_fan::{
    FanStep, clevo_write_fan_duties, read_clevo_ec_gpu_temp_c, restore_auto_fans, update_clevo_fans,
};
use super::sensors_pstate::{apply_policy_all_cores, read_cpu_temp_c, read_intel_cur_mhz};
use super::state::{
    ACTIVITY_CPU_HITS, ACTIVITY_GPU_HITS, ACTIVITY_WIN_START_NS, CPU_HIST, CPU_HIST_IDX,
    CPU_HIST_LEN, CPU_W, ENERGY, FORCE_TICK, GPU_COOLING, GPU_HIST, GPU_HIST_IDX, GPU_HIST_LEN,
    HAS_AMD_PSTATES, HAS_AMD_SMN_TEMP, HAS_CLEVO_EC, HAS_INTEL_DTS_TEMP, INTEL_CUR_MHZ,
    LAST_BUSY_NS, LAST_CPU_DUTY, LAST_GPU_BUSY_NS, LAST_GPU_DUTY, LAST_GPU_POLL_NS,
    LAST_GPU_TEMP_C, LAST_PILL_CPU_C, LAST_PILL_DUTY, LAST_PILL_GPU_C, LAST_PILL_UPDATE_NS,
    LAST_TEMP_C, LAST_TICK_NS, LIGHT_WORK, MANUAL_CPU_FAN, MANUAL_GPU_FAN, MAX_PSTATE,
    PSTATE_RECONCILED, SMOOTH_CPU_C, SMOOTH_GPU_C, START_NS, TARGET_BOOST, TARGET_PSTATE,
    TARGET_TEMP_C, THERMAL_TIER, TOO_WARM, cpu_w, is_gpu_cooling, is_too_warm, profile,
    record_smoothed,
};
use crate::cpu;
use crate::kprintln;

fn pre_spin_fans(include_gpu: bool) {
    let now = cpu::now_nanos().max(1);
    let prof = profile();
    if prof == PowerProfile::Turbo {
        LAST_BUSY_NS.store(now, Ordering::Relaxed);
        if include_gpu {
            LAST_GPU_BUSY_NS.store(now, Ordering::Relaxed);
        }
        if HAS_CLEVO_EC.load(Ordering::Acquire) {
            let m_cpu = MANUAL_CPU_FAN.load(Ordering::Acquire);
            let m_gpu = MANUAL_GPU_FAN.load(Ordering::Acquire);
            let cpu_floor: u8 = 215;
            let gpu_floor: u8 = if include_gpu { 210 } else { 45 };
            let cur_cpu = LAST_CPU_DUTY.load(Ordering::Relaxed);
            let cur_gpu = LAST_GPU_DUTY.load(Ordering::Relaxed);
            let next_cpu = if m_cpu > 0 {
                m_cpu
            } else {
                cur_cpu.max(cpu_floor)
            };
            let next_gpu = if m_gpu > 0 {
                m_gpu
            } else {
                cur_gpu.max(gpu_floor)
            };
            if next_cpu != cur_cpu || next_gpu != cur_gpu {
                LAST_CPU_DUTY.store(next_cpu, Ordering::Release);
                LAST_GPU_DUTY.store(next_gpu, Ordering::Release);
                let _ = clevo_write_fan_duties(next_cpu, next_gpu);
            }
        }
        LAST_TICK_NS.store(0, Ordering::Relaxed);
        tick(!include_gpu);
    } else if !include_gpu {
        // Bare-metal LLM inference starts: promote CPU P-state immediately while letting the
        // smooth curve ramp fans organically without an abrupt jet-engine pre-spin blast.
        LAST_BUSY_NS.store(now, Ordering::Relaxed);
        LAST_TICK_NS.store(0, Ordering::Relaxed);
        tick(true);
    }
}

/// Promotes clocks when a bare-metal LLM prefill/generation starts (and pre-spins fans in Turbo).
pub fn pre_spin_for_workload() {
    pre_spin_fans(false);
}

/// Pre-spins CPU and GPU fans in explicit `Turbo` mode before launching a GPU guest; in `Auto`
/// and `Quiet` modes, leaves the silent laptop fan curve undisturbed.
pub fn pre_spin_for_gpu_workload() {
    pre_spin_fans(true);
}

/// Keeps the speed of the cores while a person waits for the first picture of a program. Without this hold the
/// cores slow down after the click, until the guest has worked for a while. The fans do not change.
pub fn note_start(waits: bool) {
    if !waits {
        START_NS.store(0, Ordering::Relaxed);
        return;
    }
    let now = cpu::now_nanos().max(1);
    let since = match START_NS.load(Ordering::Relaxed) {
        0 => now,
        since => since,
    };
    START_NS.store(since, Ordering::Relaxed);
    if is_within_hold(now, since, START_HOLD_NS)
        && !is_within_hold(
            now,
            LAST_BUSY_NS.swap(now, Ordering::Relaxed),
            ACTIVE_HOLD_NS,
        )
    {
        FORCE_TICK.store(true, Ordering::Release);
    }
}

/// Records one non-idle CPU (and optionally GPU/Venus/NVENC) activity sample from a guest VM.
/// Sparse background wakeups (idle browser timers or 2-3 FPS VR desktop refreshes) stay below the
/// sliding-window threshold so idle desktops remain locked in silent `P2` + quiet fan curves.
pub fn note_guest_activity(gpu_active: bool) {
    let now = cpu::now_nanos().max(1);
    let win_start = ACTIVITY_WIN_START_NS.load(Ordering::Relaxed);
    if win_start == 0 || now.saturating_sub(win_start) >= ACTIVITY_WINDOW_NS {
        ACTIVITY_WIN_START_NS.store(now, Ordering::Relaxed);
        ACTIVITY_CPU_HITS.store(1, Ordering::Relaxed);
        ACTIVITY_GPU_HITS.store(u32::from(gpu_active), Ordering::Relaxed);
        return;
    }
    let cpu_hits = ACTIVITY_CPU_HITS
        .fetch_add(1, Ordering::Relaxed)
        .saturating_add(1);
    let gpu_hits = if gpu_active {
        ACTIVITY_GPU_HITS
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1)
    } else {
        0
    };
    let mut woke = false;
    if cpu_hits >= SUSTAINED_CPU_HITS {
        let prev_cpu = LAST_BUSY_NS.swap(now, Ordering::Relaxed);
        if !is_within_hold(now, prev_cpu, ACTIVE_HOLD_NS) {
            woke = true;
        }
    }
    if gpu_active && gpu_hits >= SUSTAINED_GPU_HITS {
        let prev_gpu = LAST_GPU_BUSY_NS.swap(now, Ordering::Relaxed);
        if !is_within_hold(now, prev_gpu, ACTIVE_HOLD_NS) {
            woke = true;
        }
    }
    if woke {
        FORCE_TICK.store(true, Ordering::Release);
    }
}

/// Periodic bare-metal thermal, P-state, and dual-sensor Clevo EC fan tick.
/// Rate-limited internally to 200 ms while busy and 500 ms while idle.
pub fn tick(busy: bool) -> bool {
    let now = cpu::now_nanos().max(1);
    if busy {
        LAST_BUSY_NS.store(now, Ordering::Relaxed);
    }
    let vr_active = crate::vr_runtime::is_game_running() || crate::svm::has_active_vr_guest();
    let workload = evaluate_workload(
        now,
        busy,
        vr_active,
        LAST_BUSY_NS.load(Ordering::Relaxed),
        LAST_GPU_BUSY_NS.load(Ordering::Relaxed),
    );
    let is_active = workload.is_active();
    let forced = FORCE_TICK.swap(false, Ordering::AcqRel);

    let interval_ns: u64 = if is_active { 200_000_000 } else { 500_000_000 };
    let last = LAST_TICK_NS.load(Ordering::Relaxed);
    if !forced && last != 0 && now.saturating_sub(last) < interval_ns {
        return false;
    }
    let dt_ms = if last == 0 {
        300
    } else {
        (now.saturating_sub(last) / 1_000_000).clamp(100, 2000)
    };
    LAST_TICK_NS.store(now, Ordering::Relaxed);
    if let Some((meter, register)) = ENERGY
        .lock()
        .as_mut()
        .filter(|(meter, _)| meter.is_due(now))
    {
        let power = meter.read(unsafe { cpu::rdmsr(*register) } as u32, now);
        CPU_W.store(
            power.map_or(u32::MAX, |milliwatts| (milliwatts + 500) / 1000),
            Ordering::Relaxed,
        );
    }

    let prev_pstate = TARGET_PSTATE.load(Ordering::Relaxed);
    let prev_boost = TARGET_BOOST.load(Ordering::Relaxed);
    let has_cpu_sensor =
        HAS_AMD_SMN_TEMP.load(Ordering::Acquire) || HAS_INTEL_DTS_TEMP.load(Ordering::Acquire);
    let has_ec = HAS_CLEVO_EC.load(Ordering::Acquire);
    let cpu_t = match evaluate_cpu_temp_sample(
        has_cpu_sensor,
        has_ec,
        read_cpu_temp_c(),
        LAST_TEMP_C.load(Ordering::Relaxed),
    ) {
        CpuTempStep::Valid(t) => {
            LAST_TEMP_C.store(t, Ordering::Release);
            t
        }
        CpuTempStep::FailClosedToFirmware => {
            TOO_WARM.store(true, Ordering::Relaxed);
            restore_auto_fans();
            if HAS_AMD_PSTATES.load(Ordering::Acquire) {
                let max_p = MAX_PSTATE.load(Ordering::Relaxed);
                let force = !PSTATE_RECONCILED.swap(true, Ordering::AcqRel);
                apply_policy_all_cores(max_p, false, force);
            }
            return false;
        }
        CpuTempStep::UseCached(t) => t,
    };
    if HAS_INTEL_DTS_TEMP.load(Ordering::Acquire) {
        let mhz = read_intel_cur_mhz();
        if mhz > 0 {
            INTEL_CUR_MHZ.store(mhz, Ordering::Release);
        }
    }
    let smooth_cpu_t = if cpu_t > 0 {
        record_smoothed(
            &CPU_HIST,
            &CPU_HIST_IDX,
            &CPU_HIST_LEN,
            &SMOOTH_CPU_C,
            cpu_t,
        )
    } else {
        0
    };

    // A cold card can reach the pause threshold within the normal idle poll interval.
    let prev_gpu_t = LAST_GPU_TEMP_C.load(Ordering::Relaxed);
    let sensor = crate::nvgpu::sensor_c();
    if has_ec || sensor.is_some() {
        let gpu_iv = gpu_poll_interval_ns(prev_gpu_t, busy && crate::nvgpu_llm::is_active());
        let last_gpu = LAST_GPU_POLL_NS.load(Ordering::Relaxed);
        if should_poll_gpu_temp(now, last_gpu, gpu_iv) {
            LAST_GPU_POLL_NS.store(now, Ordering::Relaxed);
            let sample = read_clevo_ec_gpu_temp_c();
            // A controller that misses one read keeps the state.
            let card = card_temperature(sample, sensor.filter(|_| !has_ec));
            let cooling = gpu_cooling(is_gpu_cooling(), card);
            if let Some(gt) = sample {
                LAST_GPU_TEMP_C.store(gt, Ordering::Release);
                let _ = record_smoothed(&GPU_HIST, &GPU_HIST_IDX, &GPU_HIST_LEN, &SMOOTH_GPU_C, gt);
            }
            if GPU_COOLING.swap(cooling, Ordering::AcqRel) != cooling {
                let gpu_t = card.unwrap_or(0.0);
                kprintln!(
                    "[power] graphics card {gpu_t:.0} C, work of the model {}",
                    if cooling { "waits" } else { "goes on" }
                );
            }
        }
    }
    let gpu_t = LAST_GPU_TEMP_C.load(Ordering::Acquire);
    let smooth_gpu_t = {
        let s = SMOOTH_GPU_C.load(Ordering::Acquire);
        if s >= 25 { s } else { gpu_t }
    };

    let target_c = TARGET_TEMP_C.load(Ordering::Acquire);
    let shift_down = 95u8.saturating_sub(target_c);

    // Load-aware P-state thresholds use smoothed CPU temp (raw safety clamps stay instant below).
    let eff_cpu = smooth_cpu_t
        .max(cpu_t.saturating_sub(4))
        .saturating_add(shift_down);
    let tier =
        advance_thermal_tier_for_workload(THERMAL_TIER.load(Ordering::Relaxed), eff_cpu, vr_active);
    THERMAL_TIER.store(tier, Ordering::Relaxed);
    let too_warm = is_too_warm_for_extra_work(is_too_warm(), eff_cpu);
    if TOO_WARM.swap(too_warm, Ordering::Relaxed) != too_warm {
        kprintln!(
            "[power] {cpu_t} C, extra work {}",
            if too_warm { "waits" } else { "goes on" }
        );
    }

    let prof = profile();
    let max_p = MAX_PSTATE.load(Ordering::Relaxed);

    if HAS_AMD_PSTATES.load(Ordering::Acquire) {
        let light = is_light_work(LIGHT_WORK.load(Ordering::Relaxed), cpu_w());
        LIGHT_WORK.store(light, Ordering::Relaxed);
        let (want_p, want_boost) =
            select_pstate(prof, workload, speed_tier(tier, eff_cpu, light), max_p);
        let force = !PSTATE_RECONCILED.swap(true, Ordering::AcqRel);
        apply_policy_all_cores(want_p, want_boost, force);
    }

    if has_ec {
        update_clevo_fans(FanStep {
            prof,
            workload,
            cpu_t,
            smooth_cpu_t,
            gpu_t,
            smooth_gpu_t,
            shift_down,
            dt_ms,
        });
    }

    let cur_pstate = TARGET_PSTATE.load(Ordering::Relaxed);
    let cur_boost = TARGET_BOOST.load(Ordering::Relaxed);
    let cur_cpu_duty = LAST_CPU_DUTY.load(Ordering::Relaxed);
    let pill_cpu = LAST_PILL_CPU_C.load(Ordering::Relaxed);
    let pill_gpu = LAST_PILL_GPU_C.load(Ordering::Relaxed);
    let pill_duty = LAST_PILL_DUTY.load(Ordering::Relaxed);
    let pill_age_ns = now.saturating_sub(LAST_PILL_UPDATE_NS.load(Ordering::Relaxed));
    // Avoid idle top-bar repaint loops that bump `fb::content_seq()` and wake VR NVENC.
    let pill_changed = prev_pstate != cur_pstate
        || prev_boost != cur_boost
        || last == 0
        || pill_cpu.abs_diff(smooth_cpu_t) >= 4
        || pill_gpu.abs_diff(smooth_gpu_t) >= 4
        || (pill_age_ns >= 30_000_000_000
            && (pill_cpu.abs_diff(smooth_cpu_t) >= 2
                || pill_gpu.abs_diff(smooth_gpu_t) >= 2
                || pill_duty.abs_diff(cur_cpu_duty) >= 12));
    if pill_changed {
        LAST_PILL_UPDATE_NS.store(now, Ordering::Relaxed);
        LAST_PILL_CPU_C.store(smooth_cpu_t, Ordering::Relaxed);
        LAST_PILL_GPU_C.store(smooth_gpu_t, Ordering::Relaxed);
        LAST_PILL_DUTY.store(cur_cpu_duty, Ordering::Relaxed);
    }
    pill_changed
}
