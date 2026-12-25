use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::memory_pressure_policy::{
    ENCODED_POLICY_BYTES, MAX_RECLAIM_ACTIONS, MEMORY_PRESSURE_MAGIC, MemoryPolicyError,
    MemoryPressurePolicy, MemoryPressureTier, MemorySnapshot, OomProtection, PressureState,
    ReclaimAction, TenantId, TenantMemoryInfo, TenantRole, VictimReason, compute_oom_score,
    evaluate_pressure_into, run_selftest,
};

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|tracking| {
            if tracking.get() {
                THREAD_ALLOCS.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ALLOCS.with(|tracking| {
            if tracking.get() {
                THREAD_ALLOCS.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn blank_actions() -> [ReclaimAction; MAX_RECLAIM_ACTIONS] {
    [ReclaimAction::TrimCleanCache {
        target_reclaim_mib: 0,
    }; MAX_RECLAIM_ACTIONS]
}

fn tenant(id: u32, role: TenantRole, rss_mib: u32) -> TenantMemoryInfo {
    TenantMemoryInfo {
        tenant_id: TenantId(id),
        role,
        rss_mib,
        min_working_set_mib: 0,
        balloon_reclaimable_mib: 0,
        cold_compressible_mib: 0,
        has_unsaved_user_data: false,
        active_recently: false,
        protection_override: None,
    }
}

#[test]
fn watermark_ladder_validation_and_hysteresis_prevent_flapping() {
    // Reject invalid watermarks & invalid snapshots fail-closed.
    let bad_ladder = MemoryPressurePolicy {
        elevated_enter_pct: 22,
        elevated_exit_pct: 18,
        ..MemoryPressurePolicy::default()
    };
    assert_eq!(
        bad_ladder.validate(),
        Err(MemoryPolicyError::InvalidWatermarkLadder)
    );

    let policy = MemoryPressurePolicy::default();
    let mut state = PressureState::new();
    let mut actions = blank_actions();
    assert_eq!(
        evaluate_pressure_into(
            &policy,
            &mut state,
            &MemorySnapshot {
                total_ram_mib: 0,
                free_ram_mib: 0,
                clean_cache_mib: 0,
                llm_optional_cache_mib: 0,
                compressed_pool_used_mib: 0,
            },
            &[],
            &mut actions,
        ),
        Err(MemoryPolicyError::InvalidSnapshot)
    );

    // 10_000 MiB host so MiB directly maps to 0.01% steps.
    let eval_free = |state: &mut PressureState, free_mib: u32| -> MemoryPressureTier {
        let mut buf = blank_actions();
        evaluate_pressure_into(
            &policy,
            state,
            &MemorySnapshot {
                total_ram_mib: 10_000,
                free_ram_mib: free_mib,
                clean_cache_mib: 0,
                llm_optional_cache_mib: 0,
                compressed_pool_used_mib: 0,
            },
            &[],
            &mut buf,
        )
        .unwrap()
        .tier
    };

    // Nominal stays Nominal down to 18.0% (1800 MiB).
    assert_eq!(eval_free(&mut state, 2500), MemoryPressureTier::Nominal);
    assert_eq!(eval_free(&mut state, 1800), MemoryPressureTier::Nominal);
    // Drop below 18.0% -> enters Elevated.
    assert_eq!(eval_free(&mut state, 1790), MemoryPressureTier::Elevated);
    // Jitter across 18.0%..=22.0% NEVER flaps back to Nominal!
    for jitter in [1850, 2100, 1780, 2190, 2200, 1900, 2150] {
        assert_eq!(eval_free(&mut state, jitter), MemoryPressureTier::Elevated);
    }
    // Exit Elevated only strictly above 22.0% (2210 MiB = 22.1%).
    assert_eq!(eval_free(&mut state, 2210), MemoryPressureTier::Nominal);
    assert_eq!(state.transitions(), 2);

    // Escalate straight to High (<10%) and verify High hysteresis (10%..=14%).
    assert_eq!(eval_free(&mut state, 990), MemoryPressureTier::High);
    for jitter in [1050, 1300, 1400, 1100] {
        assert_eq!(eval_free(&mut state, jitter), MemoryPressureTier::High);
    }
    // Rising to 14.5% de-escalates to Elevated (not Nominal, since <= 22%).
    assert_eq!(eval_free(&mut state, 1450), MemoryPressureTier::Elevated);

    // Drop below 4.0% -> CriticalOom; jitter up to 7.0% stays CriticalOom.
    assert_eq!(eval_free(&mut state, 390), MemoryPressureTier::CriticalOom);
    for jitter in [450, 600, 700, 500] {
        assert_eq!(
            eval_free(&mut state, jitter),
            MemoryPressureTier::CriticalOom
        );
    }
    // 7.5% -> steps down to High.
    assert_eq!(eval_free(&mut state, 750), MemoryPressureTier::High);
}

#[test]
fn staged_reclaim_ordering_balloon_floor_and_compression_pool_cap() {
    let policy = MemoryPressurePolicy {
        max_compressed_pool_pct: 5, // On 10_000 MiB -> max 500 MiB compressed pool
        default_balloon_floor_pct: 35,
        ..MemoryPressurePolicy::default()
    };
    let mut state = PressureState::new();
    let mut actions = blank_actions();

    let mut prewarm = tenant(10, TenantRole::IdlePrewarmContainer, 200);
    prewarm.min_working_set_mib = 100;

    let mut bg = tenant(20, TenantRole::BackgroundContainer, 1000);
    bg.min_working_set_mib = 800; // Explicit floor 800 > 35% (350) -> max safe balloon = 200!
    bg.balloon_reclaimable_mib = 500;
    bg.cold_compressible_mib = 600; // Would need 300 MiB pool, but pool remaining is only 100 MiB!

    let sandbox = tenant(30, TenantRole::EphemeralSandbox, 900);

    let tenants = [prewarm, bg, sandbox];
    // Total 10_000 MiB, free 200 MiB (2.0% -> CriticalOom, target 7% = 700 MiB, deficit 500 MiB?
    // Make free 100 MiB -> target 700 MiB -> deficit 600 MiB; Wait: let's set deficit large enough
    // to exercise ALL 6 stages in strict order:
    // Stage 1a: DropIdlePrewarm (200) -> rem 1000
    // Stage 1b: TrimCleanCache (150) -> rem 850
    // Stage 2a: InflateBalloon (200, floor 800!) -> rem 650
    // Stage 2b: TrimLlmOptionalCache (150) -> rem 500
    // Stage 2c: CompressColdPages (pool_cap=500, used=400 -> pool_rem=100 -> max 200 source -> 100 net!) -> rem 400
    // Stage 3:  TerminateVictim (EphemeralSandbox id=30, 900 MiB) -> closes deficit!
    let snapshot = MemorySnapshot {
        total_ram_mib: 20_000, // 7% target = 1400 MiB; free 200 MiB (1%) -> deficit = 1200 MiB
        free_ram_mib: 200,
        clean_cache_mib: 150,
        llm_optional_cache_mib: 150,
        compressed_pool_used_mib: 900, // 5% of 20_000 = 1000 MiB -> 100 MiB pool room left!
    };

    let report =
        evaluate_pressure_into(&policy, &mut state, &snapshot, &tenants, &mut actions).unwrap();
    assert_eq!(report.tier, MemoryPressureTier::CriticalOom);
    assert_eq!(report.deficit_mib, 1200);
    assert_eq!(report.planned_non_destructive_mib, 800);
    assert_eq!(report.planned_victim_reclaim_mib, 900);
    assert!(!report.critical_unkillable_exhaustion);
    assert_eq!(report.action_count, 6);

    assert_eq!(
        actions[0],
        ReclaimAction::DropIdlePrewarm {
            tenant_id: TenantId(10),
            expected_reclaim_mib: 200,
        }
    );
    assert_eq!(
        actions[1],
        ReclaimAction::TrimCleanCache {
            target_reclaim_mib: 150,
        }
    );
    assert_eq!(
        actions[2],
        ReclaimAction::InflateBalloon {
            tenant_id: TenantId(20),
            target_reclaim_mib: 200,
            floor_mib: 800,
        }
    );
    assert_eq!(
        actions[3],
        ReclaimAction::TrimLlmOptionalCache {
            target_reclaim_mib: 150,
        }
    );
    assert_eq!(
        actions[4],
        ReclaimAction::CompressColdPages {
            tenant_id: TenantId(20),
            source_mib: 200,
            expected_net_reclaim_mib: 100,
        }
    );
    assert!(matches!(
        actions[5],
        ReclaimAction::TerminateVictim {
            tenant_id: TenantId(30),
            expected_reclaim_mib: 900,
            reason: VictimReason::EphemeralSandboxReclaim,
            ..
        }
    ));
}

#[test]
fn victim_ordering_protects_unsaved_work_foreground_and_vr() {
    let policy = MemoryPressurePolicy::default();
    let mut state = PressureState::new();
    let mut actions = blank_actions();

    let sandbox = tenant(1, TenantRole::EphemeralSandbox, 300);
    let bg_clean = tenant(2, TenantRole::BackgroundContainer, 300);
    let mut bg_dirty = tenant(3, TenantRole::BackgroundContainer, 300);
    bg_dirty.has_unsaved_user_data = true;
    let llm = tenant(4, TenantRole::LoadedLlmModel, 300);
    let fg_clean = tenant(5, TenantRole::ForegroundApp, 300);
    let vr = tenant(6, TenantRole::ActiveVrSession, 300);
    let mut fg_dirty = tenant(7, TenantRole::ForegroundApp, 300);
    fg_dirty.has_unsaved_user_data = true;

    let tenants = [fg_dirty, vr, fg_clean, llm, bg_dirty, bg_clean, sandbox];
    // Total 60_000 MiB, free 100 MiB -> CriticalOom, target 7% = 4200 MiB, deficit 4100 MiB.
    // All 7 killable tenants together equal 2100 MiB, so all 7 are ordered strictly by victim score.
    let snap = MemorySnapshot {
        total_ram_mib: 60_000,
        free_ram_mib: 100,
        clean_cache_mib: 0,
        llm_optional_cache_mib: 0,
        compressed_pool_used_mib: 0,
    };

    let report =
        evaluate_pressure_into(&policy, &mut state, &snap, &tenants, &mut actions).unwrap();
    let victim_ids: Vec<u32> = actions[..report.action_count]
        .iter()
        .filter_map(|a| match *a {
            ReclaimAction::TerminateVictim { tenant_id, .. } => Some(tenant_id.0),
            _ => None,
        })
        .collect();

    assert_eq!(victim_ids, vec![1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn adversarial_1500_oom_scenarios_never_kill_any_system_service() {
    let policy = MemoryPressurePolicy::default();
    let system_roles = [
        TenantRole::HostKernel,
        TenantRole::DesktopCompositor,
        TenantRole::StorageService,
        TenantRole::GpuService,
        TenantRole::LockScreen,
    ];
    let killable_roles = [
        TenantRole::EphemeralSandbox,
        TenantRole::IdlePrewarmContainer,
        TenantRole::BackgroundContainer,
        TenantRole::LoadedLlmModel,
        TenantRole::ForegroundApp,
        TenantRole::ActiveVrSession,
    ];

    let mut actions = blank_actions();
    let mut unkillable_exhaustion_hits = 0usize;

    for scenario in 0..1500u32 {
        let mut state = PressureState::new();
        let mut tenants = [tenant(0, TenantRole::HostKernel, 0); 10];
        let mut count = 0usize;

        // Always populate all 5 core system roles with huge RAM usage and hostile Disposable overrides.
        for (i, &role) in system_roles.iter().enumerate() {
            let mut sys = tenant(
                (i + 1) as u32,
                role,
                10_000 + ((scenario * 97 + i as u32) % 8000),
            );
            sys.protection_override = Some(OomProtection::Disposable);
            sys.balloon_reclaimable_mib = 4096;
            sys.cold_compressible_mib = 4096;
            assert_eq!(sys.effective_protection(), OomProtection::NeverKill);
            assert_eq!(compute_oom_score(&sys, 65_536), None);
            tenants[count] = sys;
            count += 1;
        }

        // Half the scenarios have 0..4 killable tenants; every 5th scenario has ONLY system tenants!
        let extra = if scenario.is_multiple_of(5) {
            0
        } else {
            (scenario % 5) as usize
        };
        for j in 0..extra {
            let role = killable_roles[(scenario as usize + j * 3) % killable_roles.len()];
            let mut t = tenant(
                100 + j as u32,
                role,
                256 + ((scenario * 31 + j as u32) % 2048),
            );
            t.has_unsaved_user_data = (scenario + j as u32).is_multiple_of(2);
            t.active_recently = (scenario + j as u32).is_multiple_of(3);
            tenants[count] = t;
            count += 1;
        }

        let snap = MemorySnapshot {
            total_ram_mib: 65_536,
            free_ram_mib: scenario % 2000, // 0%..3.0% -> CriticalOom
            clean_cache_mib: 0,
            llm_optional_cache_mib: 0,
            compressed_pool_used_mib: 0,
        };

        let report =
            evaluate_pressure_into(&policy, &mut state, &snap, &tenants[..count], &mut actions)
                .unwrap();
        assert_eq!(report.tier, MemoryPressureTier::CriticalOom);

        for action in &actions[..report.action_count] {
            match *action {
                ReclaimAction::DropIdlePrewarm { tenant_id, .. }
                | ReclaimAction::InflateBalloon { tenant_id, .. }
                | ReclaimAction::CompressColdPages { tenant_id, .. }
                | ReclaimAction::TerminateVictim { tenant_id, .. } => {
                    assert!(
                        tenant_id.0 >= 100,
                        "scenario {scenario}: core system tenant {} must NEVER be targeted by {action:?}",
                        tenant_id.0
                    );
                }
                ReclaimAction::TrimCleanCache { .. }
                | ReclaimAction::TrimLlmOptionalCache { .. } => {}
            }
        }

        if extra == 0 {
            assert!(report.critical_unkillable_exhaustion);
            assert_eq!(report.action_count, 0);
            unkillable_exhaustion_hits += 1;
        }
    }

    assert_eq!(unkillable_exhaustion_hits, 300);
}

#[test]
fn hot_path_evaluate_pressure_into_performs_zero_heap_allocations_over_1000_calls() {
    let policy = MemoryPressurePolicy::default();
    let mut state = PressureState::new();
    let mut actions = blank_actions();

    let mut bg = tenant(4, TenantRole::BackgroundContainer, 4096);
    bg.min_working_set_mib = 2048;
    bg.balloon_reclaimable_mib = 1024;
    bg.cold_compressible_mib = 1024;

    let tenants = [
        tenant(1, TenantRole::HostKernel, 4096),
        tenant(2, TenantRole::DesktopCompositor, 1024),
        tenant(3, TenantRole::IdlePrewarmContainer, 512),
        bg,
        tenant(5, TenantRole::EphemeralSandbox, 2048),
    ];

    THREAD_ALLOCS.with(|c| c.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));

    for i in 0..1000u32 {
        let free_mib = match i % 4 {
            0 => 20_000, // Nominal
            1 => 10_000, // Elevated
            2 => 5_000,  // High
            _ => 1_000,  // CriticalOom
        };
        let snap = MemorySnapshot {
            total_ram_mib: 65_536,
            free_ram_mib: free_mib,
            clean_cache_mib: 256,
            llm_optional_cache_mib: 256,
            compressed_pool_used_mib: 128,
        };
        let report =
            evaluate_pressure_into(&policy, &mut state, &snap, &tenants, &mut actions).unwrap();
        assert!(report.action_count <= MAX_RECLAIM_ACTIONS);
    }

    TRACK_ALLOCS.with(|t| t.set(false));
    let allocs = THREAD_ALLOCS.with(Cell::get);
    assert_eq!(
        allocs, 0,
        "evaluate_pressure_into must perform strictly zero heap allocations on hot path"
    );
}

#[test]
fn crnmem01_codec_round_trips_and_rejects_every_byte_tamper_and_truncation() {
    let policy = MemoryPressurePolicy {
        elevated_enter_pct: 20,
        elevated_exit_pct: 25,
        high_enter_pct: 12,
        high_exit_pct: 16,
        critical_enter_pct: 5,
        critical_exit_pct: 8,
        max_compressed_pool_pct: 15,
        default_balloon_floor_pct: 40,
        max_reclaim_actions: 20,
        allow_compression: false,
    };

    let encoded = policy.encode();
    assert_eq!(encoded.len(), ENCODED_POLICY_BYTES);
    assert_eq!(&encoded[..8], &MEMORY_PRESSURE_MAGIC);
    assert_eq!(MemoryPressurePolicy::decode(&encoded).unwrap(), policy);

    for byte_idx in 0..ENCODED_POLICY_BYTES {
        let mut tampered = encoded;
        tampered[byte_idx] ^= 0x20;
        assert_eq!(
            MemoryPressurePolicy::decode(&tampered),
            Err(MemoryPolicyError::CorruptPolicyRecord),
            "byte {byte_idx} tamper must fail closed"
        );
        assert_eq!(
            MemoryPressurePolicy::decode_or_default(&tampered),
            MemoryPressurePolicy::default()
        );
    }

    assert_eq!(
        MemoryPressurePolicy::decode(&encoded[..ENCODED_POLICY_BYTES - 1]),
        Err(MemoryPolicyError::CorruptPolicyRecord)
    );
    let mut extra = encoded.to_vec();
    extra.push(0);
    assert_eq!(
        MemoryPressurePolicy::decode(&extra),
        Err(MemoryPolicyError::CorruptPolicyRecord)
    );
}

#[test]
fn builtin_selftest_passes_all_invariants() {
    let report = run_selftest().expect("memory pressure selftest must pass");
    assert!(report.hysteresis_verified);
    assert!(report.staged_reclaim_verified);
    assert!(report.balloon_floor_verified);
    assert!(report.system_oom_immunity_verified);
    assert!(report.codec_verified);
}
