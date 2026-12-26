use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use cranos_runtime::maintenance_sched_policy::{
    DeferReason, MAINT_CODEC_MAGIC, MaintAction, MaintActionBatch, MaintConditions, MaintJobId,
    MaintJobKind, MaintJobOverride, MaintJobSpec, MaintJobState, MaintPolicyConfig,
    MaintPolicyError, MaintScheduler, SystemEnvSnapshot, run_selftest,
};

struct CountingAlloc;

static THREAD_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static THREAD_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                THREAD_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                THREAD_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

fn base_idle_env(now_secs: u64) -> SystemEnvSnapshot {
    SystemEnvSnapshot {
        now_secs,
        on_ac_power: true,
        battery_pct: 90,
        cpu_c: 50,
        gpu_c: 45,
        user_idle_secs: 180,
        vr_active: false,
        fullscreen_game_active: false,
        llm_inference_active: false,
        airgap_enabled: false,
        s3_suspend_pending: false,
    }
}

#[test]
fn gating_thermal_hysteresis_quiet_window_and_preemption_checkpoint_resume() {
    let mut sched = MaintScheduler::new();
    let job_a = MaintJobId(1);
    let job_b = MaintJobId(2);
    sched
        .register_job(
            MaintJobSpec::new(job_a, MaintJobKind::SnapshotCompaction, 80, 3_600).with_conditions(
                MaintConditions {
                    require_ac_power: true,
                    min_battery_pct: 50,
                    max_cpu_c: 78,
                    min_idle_secs: 60,
                    defer_during_vr_or_fullscreen: true,
                    defer_during_llm: true,
                    requires_network: false,
                },
            ),
        )
        .unwrap();
    sched
        .register_job(
            MaintJobSpec::new(job_b, MaintJobKind::OfflineDocIndex, 40, 3_600).with_conditions(
                MaintConditions {
                    require_ac_power: false,
                    min_battery_pct: 30,
                    max_cpu_c: 78,
                    min_idle_secs: 30,
                    defer_during_vr_or_fullscreen: true,
                    defer_during_llm: true,
                    requires_network: true,
                },
            ),
        )
        .unwrap();

    let mut batch = MaintActionBatch::new();
    let mut env = base_idle_env(1_700_000_000);
    sched.tick_into(&env, &mut batch);
    assert_eq!(
        batch.actions(),
        &[MaintAction::Start {
            job_id: job_a,
            kind: MaintJobKind::SnapshotCompaction,
        }]
    );
    sched.report_job_progress(job_a, 420).unwrap();

    // Instant preemption on user return preserving 420 permille checkpoint.
    env.user_idle_secs = 2;
    env.now_secs += 10;
    sched.tick_into(&env, &mut batch);
    assert_eq!(
        batch.actions(),
        &[MaintAction::PauseAndCheckpoint {
            job_id: job_a,
            kind: MaintJobKind::SnapshotCompaction,
            progress_permille: 420,
            reason: DeferReason::UserActive,
        }]
    );
    assert_eq!(
        sched
            .job_status(job_a)
            .map(|s| (s.state, s.progress_permille, s.preempt_count)),
        Some((MaintJobState::Checkpointed, 420, 1))
    );

    // Resume from checkpoint when idle, then preempt on VR start -> resume -> preempt on LLM -> resume.
    env.user_idle_secs = 120;
    env.now_secs += 70;
    sched.tick_into(&env, &mut batch);
    assert_eq!(
        batch.actions(),
        &[MaintAction::ResumeFromCheckpoint {
            job_id: job_a,
            kind: MaintJobKind::SnapshotCompaction,
            progress_permille: 420,
        }]
    );
    sched.report_job_progress(job_a, 780).unwrap();

    env.vr_active = true;
    sched.tick_into(&env, &mut batch);
    assert_eq!(
        batch.actions(),
        &[MaintAction::PauseAndCheckpoint {
            job_id: job_a,
            kind: MaintJobKind::SnapshotCompaction,
            progress_permille: 780,
            reason: DeferReason::VrOrFullscreenActive,
        }]
    );

    env.vr_active = false;
    env.llm_inference_active = true;
    sched.tick_into(&env, &mut batch);
    assert!(batch.is_empty());
    assert_eq!(
        sched.defer_reason(job_a, &env),
        Some(DeferReason::LlmInferenceActive)
    );

    // Clear LLM, spike CPU to 78°C -> latches thermal hysteresis (stays blocked at 75°C, unlocks at 73°C!).
    env.llm_inference_active = false;
    env.cpu_c = 78;
    sched.tick_into(&env, &mut batch);
    assert!(batch.is_empty());
    assert_eq!(
        sched.defer_reason(job_a, &env),
        Some(DeferReason::ThermalCeiling)
    );

    env.cpu_c = 75;
    sched.tick_into(&env, &mut batch);
    assert!(batch.is_empty());
    assert_eq!(
        sched.defer_reason(job_a, &env),
        Some(DeferReason::ThermalHysteresisHold)
    );

    env.cpu_c = 73;
    sched.tick_into(&env, &mut batch);
    assert_eq!(
        batch.actions(),
        &[MaintAction::ResumeFromCheckpoint {
            job_id: job_a,
            kind: MaintJobKind::SnapshotCompaction,
            progress_permille: 780,
        }]
    );
    sched.complete_job(job_a, env.now_secs + 15).unwrap();
    assert_eq!(
        sched
            .job_status(job_a)
            .map(|s| (s.state, s.progress_permille, s.completed_runs)),
        Some((MaintJobState::Idle, 0, 1))
    );

    // On battery -> job_a stays gated by AC requirement while job_b runs unless airgap is enabled.
    env.now_secs += 30;
    env.on_ac_power = false;
    env.battery_pct = 85;
    env.airgap_enabled = true;
    sched.tick_into(&env, &mut batch);
    assert!(batch.is_empty());
    assert_eq!(
        sched.defer_reason(job_a, &env),
        Some(DeferReason::OnBatteryAcRequired)
    );
    assert_eq!(
        sched.defer_reason(job_b, &env),
        Some(DeferReason::AirgapNetworkBlocked)
    );

    env.airgap_enabled = false;
    sched.tick_into(&env, &mut batch);
    assert_eq!(
        batch.actions(),
        &[MaintAction::Start {
            job_id: job_b,
            kind: MaintJobKind::OfflineDocIndex,
        }]
    );

    // Battery drops below job_b's 30% minimum -> immediate checkpoint pause.
    sched.report_job_progress(job_b, 510).unwrap();
    env.battery_pct = 25;
    sched.tick_into(&env, &mut batch);
    assert_eq!(
        batch.actions(),
        &[MaintAction::PauseAndCheckpoint {
            job_id: job_b,
            kind: MaintJobKind::OfflineDocIndex,
            progress_permille: 510,
            reason: DeferReason::LowBattery,
        }]
    );

    // Quiet window wrap-around check (23:00 .. 05:00): hour 12 blocked, hour 23 allowed.
    let mut cfg = sched.policy();
    cfg.quiet_hours = Some((23, 5));
    sched.set_policy(cfg).unwrap();
    env.on_ac_power = true;
    env.battery_pct = 90;
    env.now_secs = 12 * 3_600;
    sched.tick_into(&env, &mut batch);
    assert!(batch.is_empty());
    assert_eq!(
        sched.defer_reason(job_b, &env),
        Some(DeferReason::OutsideQuietWindow)
    );

    env.now_secs = 23 * 3_600 + 60;
    sched.tick_into(&env, &mut batch);
    assert_eq!(
        batch.actions(),
        &[MaintAction::ResumeFromCheckpoint {
            job_id: job_b,
            kind: MaintJobKind::OfflineDocIndex,
            progress_permille: 510,
        }]
    );

    // S3 suspend unconditionally pauses running job.
    env.s3_suspend_pending = true;
    sched.tick_into(&env, &mut batch);
    assert_eq!(
        batch.actions(),
        &[MaintAction::PauseAndCheckpoint {
            job_id: job_b,
            kind: MaintJobKind::OfflineDocIndex,
            progress_permille: 510,
            reason: DeferReason::S3SuspendPending,
        }]
    );
}

#[test]
fn priority_serialization_and_overdue_anti_starvation_fairness() {
    let mut sched = MaintScheduler::new();
    let high = MaintJobId(1);
    let low = MaintJobId(2);
    sched
        .register_job(MaintJobSpec::new(
            high,
            MaintJobKind::PackageCacheGc,
            90,
            600,
        ))
        .unwrap();
    sched
        .register_job(MaintJobSpec::new(
            low,
            MaintJobKind::MemoryIntegrityCheck,
            10,
            600,
        ))
        .unwrap();

    let mut batch = MaintActionBatch::new();
    let mut now = 1_700_000_000u64;
    let mut env = base_idle_env(now);

    // On initial launch at Unix epoch, max_concurrent_jobs == 1 dispatches high priority alone.
    sched.tick_into(&env, &mut batch);
    assert_eq!(
        batch.actions(),
        &[MaintAction::Start {
            job_id: high,
            kind: MaintJobKind::PackageCacheGc,
        }]
    );

    // Repeatedly complete `high` as each 600s interval passes; eventually `low`'s overdue ratio
    // exceeds high's priority gap and `low` MUST win without starving!
    let mut low_scheduled = false;
    for _ in 0..20 {
        sched.complete_job(high, now + 5).unwrap();
        now += 600;
        env.now_secs = now;
        sched.tick_into(&env, &mut batch);
        assert_eq!(batch.len(), 1);
        if let MaintAction::Start { job_id, .. } = batch.actions()[0]
            && job_id == low
        {
            low_scheduled = true;
            break;
        }
    }
    assert!(
        low_scheduled,
        "overdue low-priority job must not starve indefinitely"
    );
}

#[test]
fn adversarial_1200_env_matrix_zero_gate_violations_and_crnmnt01_codec() {
    let mut sched = MaintScheduler::new();
    let job_net = MaintJobId(1);
    let job_bat = MaintJobId(2);
    sched
        .register_job(
            MaintJobSpec::new(job_net, MaintJobKind::ConfigBackupExport, 70, 60).with_conditions(
                MaintConditions {
                    require_ac_power: true,
                    min_battery_pct: 50,
                    max_cpu_c: 75,
                    min_idle_secs: 60,
                    defer_during_vr_or_fullscreen: true,
                    defer_during_llm: true,
                    requires_network: true,
                },
            ),
        )
        .unwrap();
    sched
        .register_job(
            MaintJobSpec::new(job_bat, MaintJobKind::PrewarmBaseRefresh, 50, 60).with_conditions(
                MaintConditions {
                    require_ac_power: false,
                    min_battery_pct: 35,
                    max_cpu_c: 80,
                    min_idle_secs: 45,
                    defer_during_vr_or_fullscreen: true,
                    defer_during_llm: true,
                    requires_network: false,
                },
            ),
        )
        .unwrap();

    // 1,200 deterministic pseudo-random environmental probes asserting zero illegal runs.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut batch = MaintActionBatch::new();
    for step in 0..1_200u64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let env = SystemEnvSnapshot {
            now_secs: 100_000 + step * 30,
            on_ac_power: (state & 1) != 0,
            battery_pct: ((state >> 2) % 101) as u8,
            cpu_c: (40 + ((state >> 10) % 55)) as u8,
            gpu_c: (38 + ((state >> 18) % 55)) as u8,
            user_idle_secs: ((state >> 26) % 180) as u32,
            vr_active: (state & (1 << 34)) != 0,
            fullscreen_game_active: (state & (1 << 35)) != 0,
            llm_inference_active: (state & (1 << 36)) != 0,
            airgap_enabled: (state & (1 << 37)) != 0,
            s3_suspend_pending: (state & (1 << 38)) != 0,
        };

        sched.tick_into(&env, &mut batch);

        for id in [job_net, job_bat] {
            let status = sched.job_status(id).unwrap();
            if status.state == MaintJobState::Running {
                let cond = status.spec.conditions;
                assert!(!env.s3_suspend_pending, "job ran during S3 suspend");
                assert!(
                    !(cond.defer_during_vr_or_fullscreen
                        && (env.vr_active || env.fullscreen_game_active)),
                    "job ran during VR/fullscreen"
                );
                assert!(
                    !(cond.defer_during_llm && env.llm_inference_active),
                    "job ran during LLM inference"
                );
                assert!(
                    !(cond.requires_network && env.airgap_enabled),
                    "network job ran during airgap"
                );
                assert!(
                    !(cond.require_ac_power && !env.on_ac_power),
                    "AC-required job ran on battery"
                );
                assert!(
                    !(!env.on_ac_power && env.battery_pct < cond.min_battery_pct),
                    "job ran below min battery"
                );
                assert!(
                    env.cpu_c < cond.max_cpu_c.min(sched.policy().global_thermal_pause_c),
                    "job ran above thermal ceiling"
                );
                assert!(
                    env.user_idle_secs >= cond.min_idle_secs,
                    "job ran while user active"
                );
                sched.report_job_progress(id, 500).unwrap();
            }
        }
    }

    // CRNMNT01 round-trip + every-byte tamper rejection + decode_or_default.
    let mut cfg = MaintPolicyConfig {
        enabled: true,
        max_concurrent_jobs: 2,
        global_thermal_pause_c: 82,
        force_ac_only: true,
        quiet_hours: Some((1, 5)),
        override_count: 0,
        overrides: [None; 16],
    };
    cfg.set_job_override(MaintJobOverride {
        job_id: job_net,
        enabled: false,
        interval_secs: 14_400,
    })
    .unwrap();
    cfg.set_job_override(MaintJobOverride {
        job_id: job_bat,
        enabled: true,
        interval_secs: 900,
    })
    .unwrap();

    let encoded = cfg.encode().unwrap();
    assert_eq!(&encoded[..8], MAINT_CODEC_MAGIC);
    assert_eq!(MaintPolicyConfig::decode(&encoded), Ok(cfg));

    for idx in 0..encoded.len() {
        let mut bad = encoded.clone();
        bad[idx] ^= 0x01;
        assert!(
            MaintPolicyConfig::decode(&bad).is_err(),
            "bit flip at byte {idx} must fail CRNMNT01 decode"
        );
        assert_eq!(
            MaintPolicyConfig::decode_or_default(&bad),
            MaintPolicyConfig::default_const()
        );
    }
    assert_eq!(
        MaintPolicyConfig::decode(&encoded[..10]),
        Err(MaintPolicyError::InvalidCodecLength)
    );
}

#[test]
fn zero_allocation_hot_path_5000_ticks_and_selftest() {
    let mut sched = MaintScheduler::new();
    let j1 = MaintJobId(1);
    let j2 = MaintJobId(2);
    sched
        .register_job(MaintJobSpec::new(
            j1,
            MaintJobKind::SnapshotCompaction,
            80,
            120,
        ))
        .unwrap();
    sched
        .register_job(MaintJobSpec::new(j2, MaintJobKind::PackageCacheGc, 40, 180))
        .unwrap();

    let mut batch = MaintActionBatch::new();
    let mut env = base_idle_env(5_000);
    // Warm up first tick outside measured window, then measure 5,000 ticks + progress/complete calls.
    sched.tick_into(&env, &mut batch);
    THREAD_ALLOC_CALLS.store(0, Ordering::SeqCst);
    THREAD_ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|f| f.set(true));

    for tick in 0..5_000u64 {
        env.now_secs += 10;
        env.user_idle_secs = if tick % 17 == 0 { 0 } else { 120 };
        env.vr_active = tick % 29 == 0;
        env.cpu_c = if tick % 41 == 0 { 80 } else { 52 };
        sched.tick_into(&env, &mut batch);

        for id in [j1, j2] {
            if sched
                .job_status(id)
                .is_some_and(|s| s.state == MaintJobState::Running)
            {
                if tick % 5 == 0 {
                    sched.complete_job(id, env.now_secs).unwrap();
                } else {
                    sched
                        .report_job_progress(id, ((tick % 10) as u16) * 100)
                        .unwrap();
                }
            }
        }
    }

    TRACK_THIS_THREAD.with(|f| f.set(false));
    let calls = THREAD_ALLOC_CALLS.load(Ordering::SeqCst);
    let bytes = THREAD_ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(calls, 0, "expected 0 heap alloc calls, got {calls}");
    assert_eq!(bytes, 0, "expected 0 heap alloc bytes, got {bytes}");

    let report = run_selftest();
    assert!(report.ok, "selftest failed: {}", report.to_json());
}
