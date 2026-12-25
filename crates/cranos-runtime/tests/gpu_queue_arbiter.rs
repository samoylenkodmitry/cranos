use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::gpu_queue_arbiter::{
    DESKTOP_SLICE_US, ENCODED_POLICY_BYTES, GPU_ARBITER_MAGIC, GpuArbiter, GpuArbiterError,
    GpuArbiterPolicy, GpuJobId, GpuTenantClass, GpuTenantId, VramRebalanceAction, run_selftest,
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

fn blank_rebalance() -> [VramRebalanceAction; 16] {
    [VramRebalanceAction::ShrinkElasticCache {
        tenant_id: GpuTenantId(0),
        previous_cache_mib: 0,
        target_cache_mib: 0,
        freed_mib: 0,
    }; 16]
}

#[test]
fn rtx_8gib_coexistence_shrinks_and_regrows_llm_elastic_cache_without_overcommit() {
    let policy = GpuArbiterPolicy::default(); // reserve=512, headroom=128 -> usable=7680, elastic ceiling=7552
    let mut arb = GpuArbiter::new(8192, policy).unwrap();
    let mut actions = blank_rebalance();

    // Desktop compositor: 128 MiB pinned.
    let _ = arb
        .register_tenant_into(
            GpuTenantId(1),
            GpuTenantClass::DesktopCompositor,
            128,
            0,
            &mut actions,
        )
        .unwrap();

    // Qwen4 hybrid GPU: 2048 MiB pinned dense weights + up to 6000 MiB elastic MoE cache.
    let n = arb
        .register_tenant_into(
            GpuTenantId(2),
            GpuTenantClass::LlmHybridCompute,
            2048,
            6000,
            &mut actions,
        )
        .unwrap();
    assert!(n >= 1);
    let llm_solo = arb.grant(GpuTenantId(2)).unwrap();
    // 8192 - 512 (driver) - 128 (headroom) - 128 (desktop) - 2048 (dense) = 5376 MiB elastic MoE cache!
    assert_eq!(llm_solo.pinned_mib, 2048);
    assert_eq!(llm_solo.cache_mib, 5376);
    assert!(arb.vram_conservation_holds());

    // Launch two GPU-accelerated Venus apps (640 MiB each) + 120 Hz CranVR/NVENC (1600 MiB).
    let n_v1 = arb
        .register_tenant_into(
            GpuTenantId(3),
            GpuTenantClass::ForegroundVenusApp,
            640,
            0,
            &mut actions,
        )
        .unwrap();
    assert!(actions[..n_v1].iter().any(|a| matches!(
        *a,
        VramRebalanceAction::ShrinkElasticCache {
            tenant_id: GpuTenantId(2),
            ..
        }
    )));
    let _ = arb
        .register_tenant_into(
            GpuTenantId(4),
            GpuTenantClass::ForegroundVenusApp,
            640,
            0,
            &mut actions,
        )
        .unwrap();
    let n_vr = arb
        .register_tenant_into(
            GpuTenantId(5),
            GpuTenantClass::VrRenderAndNvenc,
            1600,
            0,
            &mut actions,
        )
        .unwrap();
    assert!(actions[..n_vr].iter().any(|a| matches!(
        *a,
        VramRebalanceAction::ShrinkElasticCache {
            tenant_id: GpuTenantId(2),
            ..
        }
    )));

    // LLM dense weights MUST remain 100% pinned while elastic cache shrank cleanly by 2880 MiB!
    let llm_shared = arb.grant(GpuTenantId(2)).unwrap();
    assert_eq!(llm_shared.pinned_mib, 2048);
    assert_eq!(llm_shared.cache_mib, 5376 - 640 - 640 - 1600);
    assert!(arb.vram_conservation_holds());

    // Trying to pin 4000 MiB more (exceeds remaining elastic cache + free headroom) fails atomically
    // without disturbing ANY existing tenant's VRAM grant!
    let before_tel = arb.telemetry();
    assert_eq!(
        arb.register_tenant_into(
            GpuTenantId(6),
            GpuTenantClass::ForegroundVenusApp,
            4000,
            0,
            &mut actions,
        ),
        Err(GpuArbiterError::VramExhausted)
    );
    assert_eq!(
        arb.telemetry().total_pinned_mib,
        before_tel.total_pinned_mib
    );
    assert_eq!(arb.telemetry().total_cache_mib, before_tel.total_cache_mib);
    assert!(arb.vram_conservation_holds());

    // Releasing VR + both Venus windows immediately regrows LLM elastic cache back to 5376 MiB!
    let _ = arb
        .release_tenant_into(GpuTenantId(5), &mut actions)
        .unwrap();
    let _ = arb
        .release_tenant_into(GpuTenantId(4), &mut actions)
        .unwrap();
    let n_rel = arb
        .release_tenant_into(GpuTenantId(3), &mut actions)
        .unwrap();
    assert!(actions[..n_rel].iter().any(|a| matches!(
        *a,
        VramRebalanceAction::ExpandElasticCache {
            tenant_id: GpuTenantId(2),
            ..
        }
    )));
    assert_eq!(arb.grant(GpuTenantId(2)).unwrap().cache_mib, 5376);
    assert!(arb.vram_conservation_holds());
}

#[test]
fn priority_preemption_slice_clamping_weighted_fairness_and_anti_starvation() {
    let policy = GpuArbiterPolicy::default();
    let mut arb = GpuArbiter::new(8192, policy).unwrap();
    let mut actions = blank_rebalance();

    let _ = arb
        .register_tenant_into(
            GpuTenantId(1),
            GpuTenantClass::DesktopCompositor,
            128,
            0,
            &mut actions,
        )
        .unwrap();
    let _ = arb
        .register_tenant_into(
            GpuTenantId(2),
            GpuTenantClass::LlmHybridCompute,
            2048,
            4096,
            &mut actions,
        )
        .unwrap();

    // Graphics idle -> LLM gets full 16 ms slice.
    let idle_budget = arb.time_slice_budget(GpuTenantClass::LlmHybridCompute, 20_000);
    assert_eq!(idle_budget.max_slice_us, policy.idle_llm_slice_us);
    assert!(idle_budget.chunk_preemptible);

    // Register Foreground Venus -> LLM slice clamps to 8 ms.
    let _ = arb
        .register_tenant_into(
            GpuTenantId(3),
            GpuTenantClass::ForegroundVenusApp,
            512,
            0,
            &mut actions,
        )
        .unwrap();
    let venus_budget = arb.time_slice_budget(GpuTenantClass::LlmHybridCompute, 12_000);
    assert_eq!(venus_budget.max_slice_us, policy.venus_slice_us);

    // Register 120 Hz VR -> LLM slice clamps strictly to <= 4 ms!
    let _ = arb
        .register_tenant_into(
            GpuTenantId(4),
            GpuTenantClass::VrRenderAndNvenc,
            1024,
            0,
            &mut actions,
        )
        .unwrap();
    let vr_budget = arb.time_slice_budget(GpuTenantClass::LlmHybridCompute, 12_000);
    assert_eq!(vr_budget.max_slice_us, policy.vr_slice_us);
    assert!(vr_budget.max_slice_us <= 4_000);

    // Submit jobs across all classes simultaneously.
    arb.submit_job(GpuJobId(10), GpuTenantId(2), 0, 10_000, None)
        .unwrap();
    arb.submit_job(GpuJobId(11), GpuTenantId(3), 100, 6_000, None)
        .unwrap();
    arb.submit_job(GpuJobId(12), GpuTenantId(3), 200, 6_000, None)
        .unwrap();
    arb.submit_job(GpuJobId(13), GpuTenantId(3), 300, 6_000, None)
        .unwrap();
    arb.submit_job(GpuJobId(14), GpuTenantId(4), 400, 3_200, Some(8_333))
        .unwrap();
    arb.submit_job(GpuJobId(15), GpuTenantId(1), 500, 1_500, Some(16_000))
        .unwrap();

    // 1. Desktop preempts everything with 2 ms slice.
    let d1 = arb.schedule_next(600).unwrap();
    assert_eq!(d1.job.job_id, GpuJobId(15));
    assert_eq!(d1.budget.max_slice_us, DESKTOP_SLICE_US);
    assert!(d1.preempted_lower_priority);

    // 2. VR preempts Venus + LLM with 4 ms slice.
    let d2 = arb.schedule_next(2_000).unwrap();
    assert_eq!(d2.job.job_id, GpuJobId(14));
    assert_eq!(d2.budget.max_slice_us, policy.vr_slice_us);
    assert!(d2.preempted_lower_priority);

    // 3. Weighted 2:1 fairness: 2 Venus dispatches then 1 LLM dispatch.
    assert_eq!(
        arb.schedule_next(5_000).unwrap().job.class,
        GpuTenantClass::ForegroundVenusApp
    );
    assert_eq!(
        arb.schedule_next(10_000).unwrap().job.class,
        GpuTenantClass::ForegroundVenusApp
    );
    assert_eq!(
        arb.schedule_next(15_000).unwrap().job.class,
        GpuTenantClass::LlmHybridCompute
    );

    // 4. Anti-starvation aging: aged BackgroundContainer/LLM preempts fresh Venus once wait >= 32 ms.
    let _ = arb
        .register_tenant_into(
            GpuTenantId(5),
            GpuTenantClass::BackgroundVenusContainer,
            256,
            0,
            &mut actions,
        )
        .unwrap();
    arb.submit_job(GpuJobId(20), GpuTenantId(5), 20_000, 2_000, None)
        .unwrap();
    arb.submit_job(GpuJobId(21), GpuTenantId(3), 50_000, 2_000, None)
        .unwrap();
    let aged = arb.schedule_next(55_000).unwrap();
    assert_eq!(aged.job.job_id, GpuJobId(20));
    assert!(aged.anti_starvation_boosted);
}

#[test]
fn per_tenant_queue_flood_is_contained_without_blocking_other_tenants() {
    let policy = GpuArbiterPolicy {
        max_queued_jobs_per_tenant: 4,
        ..GpuArbiterPolicy::default()
    };
    let mut arb = GpuArbiter::new(8192, policy).unwrap();
    let mut actions = blank_rebalance();

    let _ = arb
        .register_tenant_into(
            GpuTenantId(1),
            GpuTenantClass::DesktopCompositor,
            128,
            0,
            &mut actions,
        )
        .unwrap();
    let _ = arb
        .register_tenant_into(
            GpuTenantId(2),
            GpuTenantClass::ForegroundVenusApp,
            512,
            0,
            &mut actions,
        )
        .unwrap();

    for i in 0..4u64 {
        arb.submit_job(GpuJobId(i + 1), GpuTenantId(2), i * 100, 2_000, None)
            .unwrap();
    }
    // 5th job from runaway Venus tab MUST be rejected!
    assert_eq!(
        arb.submit_job(GpuJobId(5), GpuTenantId(2), 500, 2_000, None),
        Err(GpuArbiterError::TenantQueueFull)
    );
    assert_eq!(arb.telemetry().queue_flood_rejections, 1);

    // Desktop compositor STILL submits and preempts immediately!
    arb.submit_job(GpuJobId(99), GpuTenantId(1), 600, 1_000, Some(16_000))
        .unwrap();
    let d = arb.schedule_next(700).unwrap();
    assert_eq!(d.job.job_id, GpuJobId(99));
    assert_eq!(d.job.class, GpuTenantClass::DesktopCompositor);
}

#[test]
fn adversarial_1600_overcommit_flood_starvation_and_zero_reserve_probes_preserve_invariants() {
    // Reject invalid zero/undersized VRAM and invalid policy reserves fail-closed.
    let bad_zero_reserve = GpuArbiterPolicy {
        driver_gsp_reserve_mib: 0,
        ..GpuArbiterPolicy::default()
    };
    assert_eq!(
        GpuArbiter::new(8192, bad_zero_reserve).unwrap_err(),
        GpuArbiterError::InvalidPolicyParameter
    );
    assert_eq!(
        GpuArbiter::new(512, GpuArbiterPolicy::default()).unwrap_err(),
        GpuArbiterError::InvalidTotalVram
    );

    let policy = GpuArbiterPolicy::default();
    let mut arb = GpuArbiter::new(8192, policy).unwrap();
    let mut actions = blank_rebalance();

    // Pin desktop + LLM base.
    let _ = arb
        .register_tenant_into(
            GpuTenantId(1),
            GpuTenantClass::DesktopCompositor,
            128,
            0,
            &mut actions,
        )
        .unwrap();
    let _ = arb
        .register_tenant_into(
            GpuTenantId(2),
            GpuTenantClass::LlmHybridCompute,
            2048,
            5500,
            &mut actions,
        )
        .unwrap();

    let classes = [
        GpuTenantClass::VrRenderAndNvenc,
        GpuTenantClass::ForegroundVenusApp,
        GpuTenantClass::BackgroundVenusContainer,
    ];

    let mut now_us = 1_000u64;
    for step in 0..1600u32 {
        now_us += 1_500;
        let tid = GpuTenantId(10 + (step % 12));
        let class = classes[(step as usize) % classes.len()];
        let pinned = 256 + ((step * 521) % 7000);
        let elastic = (step * 173) % 1024;

        match step % 5 {
            0 => {
                // Attempt registration (mix of valid sizes and huge overcommits).
                let _ = arb.register_tenant_into(tid, class, pinned, elastic, &mut actions);
            }
            1 => {
                // Attempt pinned resize (mix of growth overcommits and shrinks).
                let _ = arb.resize_pinned_into(tid, pinned, &mut actions);
            }
            2 => {
                // Attempt job flood on current tenant + desktop heartbeat.
                for burst in 0..3u64 {
                    let _ = arb.submit_job(
                        GpuJobId((step as u64) * 10 + burst),
                        tid,
                        now_us,
                        2_000 + (step % 12_000),
                        None,
                    );
                }
                let _ = arb.submit_job(
                    GpuJobId((step as u64) * 10 + 9),
                    GpuTenantId(1),
                    now_us,
                    1_200,
                    Some(now_us + 16_000),
                );
            }
            3 => {
                // Dispatch up to 3 jobs and verify invariants.
                for _ in 0..3 {
                    let _ = arb.schedule_next(now_us);
                }
            }
            _ => {
                // Release tenant to trigger elastic cache regrowth.
                let _ = arb.release_tenant_into(tid, &mut actions);
            }
        }

        // HARD INVARIANTS MUST HOLD AFTER EVERY SINGLE ADVERSARIAL STEP!
        assert!(
            arb.vram_conservation_holds(),
            "step {step}: VRAM conservation violated: {:?}",
            arb.telemetry()
        );
        assert_eq!(
            arb.grant(GpuTenantId(1)).unwrap().pinned_mib,
            128,
            "step {step}: Desktop pinned VRAM must never be evicted"
        );
        assert_eq!(
            arb.grant(GpuTenantId(2)).unwrap().pinned_mib,
            2048,
            "step {step}: LLM dense pinned weights must never be evicted"
        );
    }
}

#[test]
fn hot_path_1000_rebalance_and_dispatch_cycles_perform_zero_heap_allocations() {
    let policy = GpuArbiterPolicy::default();
    let mut arb = GpuArbiter::new(8192, policy).unwrap();
    let mut actions = blank_rebalance();

    let _ = arb
        .register_tenant_into(
            GpuTenantId(1),
            GpuTenantClass::DesktopCompositor,
            128,
            0,
            &mut actions,
        )
        .unwrap();
    let _ = arb
        .register_tenant_into(
            GpuTenantId(2),
            GpuTenantClass::LlmHybridCompute,
            2048,
            5500,
            &mut actions,
        )
        .unwrap();
    let _ = arb
        .register_tenant_into(
            GpuTenantId(3),
            GpuTenantClass::ForegroundVenusApp,
            512,
            0,
            &mut actions,
        )
        .unwrap();

    THREAD_ALLOCS.with(|c| c.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));

    for cycle in 0..1000u64 {
        let now_us = cycle * 4_000;
        let venus_pinned = if cycle.is_multiple_of(2) { 1024 } else { 512 };
        let _ = arb
            .resize_pinned_into(GpuTenantId(3), venus_pinned, &mut actions)
            .unwrap();
        let _ = arb.rebalance_vram_into(&mut actions);

        arb.submit_job(GpuJobId(cycle * 3 + 1), GpuTenantId(2), now_us, 8_000, None)
            .unwrap();
        arb.submit_job(
            GpuJobId(cycle * 3 + 2),
            GpuTenantId(3),
            now_us + 50,
            4_000,
            None,
        )
        .unwrap();
        arb.submit_job(
            GpuJobId(cycle * 3 + 3),
            GpuTenantId(1),
            now_us + 100,
            1_000,
            Some(now_us + 16_000),
        )
        .unwrap();

        let d1 = arb.schedule_next(now_us + 200).unwrap();
        assert_eq!(d1.job.class, GpuTenantClass::DesktopCompositor);
        let _ = arb.schedule_next(now_us + 1_500).unwrap();
        let _ = arb.schedule_next(now_us + 3_000).unwrap();
    }

    TRACK_ALLOCS.with(|t| t.set(false));
    let allocs = THREAD_ALLOCS.with(Cell::get);
    assert_eq!(
        allocs, 0,
        "1,000 VRAM rebalance + GPU job dispatch cycles must perform zero heap allocations"
    );
    assert!(arb.vram_conservation_holds());
}

#[test]
fn crngpq01_codec_round_trips_and_rejects_every_byte_tamper_and_truncation() {
    let policy = GpuArbiterPolicy {
        driver_gsp_reserve_mib: 640,
        safety_headroom_mib: 192,
        vr_slice_us: 3_500,
        venus_slice_us: 7_500,
        idle_llm_slice_us: 14_000,
        starvation_age_us: 28_000,
        max_queued_jobs_per_tenant: 12,
    };

    let encoded = policy.encode();
    assert_eq!(encoded.len(), ENCODED_POLICY_BYTES);
    assert_eq!(&encoded[..8], &GPU_ARBITER_MAGIC);
    assert_eq!(GpuArbiterPolicy::decode(&encoded).unwrap(), policy);

    for byte_idx in 0..ENCODED_POLICY_BYTES {
        let mut tampered = encoded;
        tampered[byte_idx] ^= 0x10;
        assert_eq!(
            GpuArbiterPolicy::decode(&tampered),
            Err(GpuArbiterError::CorruptPolicyRecord),
            "byte {byte_idx} flip must be rejected"
        );
        assert_eq!(
            GpuArbiterPolicy::decode_or_default(&tampered),
            GpuArbiterPolicy::default()
        );
    }

    assert_eq!(
        GpuArbiterPolicy::decode(&encoded[..ENCODED_POLICY_BYTES - 1]),
        Err(GpuArbiterError::CorruptPolicyRecord)
    );
    let mut extra = encoded.to_vec();
    extra.push(0);
    assert_eq!(
        GpuArbiterPolicy::decode(&extra),
        Err(GpuArbiterError::CorruptPolicyRecord)
    );
}

#[test]
fn builtin_selftest_passes_all_invariants() {
    let report = run_selftest().expect("gpu queue arbiter selftest must pass");
    assert!(report.solo_llm_cache_mib > report.shrunk_llm_cache_mib);
    assert_eq!(report.regrown_llm_cache_mib, report.solo_llm_cache_mib);
    assert!(report.vram_conservation_verified);
    assert!(report.realtime_preemption_verified);
    assert!(report.anti_starvation_verified);
    assert!(report.queue_flood_contained);
    assert!(report.codec_verified);
}
