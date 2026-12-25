use cranos_runtime::snapshot_retention_policy::{
    CompactionAction, CompactionDeferReason, DEFAULT_MIN_HOST_FREE_RESERVE_MIB, EvictionDecision,
    GrowthBlockReason, GrowthDecision, LockedMemoryRemovalAuth, MIB, PromotionError,
    ReclaimRequester, RetentionGuard, RetentionPlanner, RetentionPolicyError,
    SNAPSHOT_RETENTION_MAGIC, SlotPromotionBaseline, SlotPromotionCandidate, SnapshotClass,
    SnapshotRetentionPolicy, SnapshotSlotMeta, StoreGeometry, authorize_locked_memory_removal,
    evictable_bytes_for_policy, plan_compaction, plan_evictions_no_alloc, plan_growth,
    run_selftest, verify_slot_promotion,
};

fn slot(
    slot_id: u64,
    app_key: &'static str,
    class: SnapshotClass,
    mib: u64,
    generation: u64,
    last_used_seq: u64,
) -> SnapshotSlotMeta<'static> {
    SnapshotSlotMeta {
        slot_id,
        app_key,
        class,
        bytes: mib * MIB,
        generation,
        last_used_seq,
        pinned: matches!(class, SnapshotClass::PinnedPrewarmBase),
        encrypted_locked: matches!(class, SnapshotClass::EncryptedLockedUserMemory),
    }
}

fn empty_decisions<const N: usize>() -> [EvictionDecision; N] {
    [EvictionDecision::Retain {
        slot_index: 0,
        slot_id: 0,
        class: SnapshotClass::FactoryRecovery,
        guard: RetentionGuard::ProtectedUserData,
    }; N]
}

#[test]
fn strict_reclaim_priority_order_and_revision_floor() {
    let policy = SnapshotRetentionPolicy {
        keep_revisions_per_app: 2,
        ..SnapshotRetentionPolicy::default()
    };

    let mut unpinned_base = slot(
        10,
        "base:@linux",
        SnapshotClass::PinnedPrewarmBase,
        512,
        1,
        2,
    );
    unpinned_base.pinned = false;

    let slots = [
        slot(
            1,
            "factory:golden",
            SnapshotClass::FactoryRecovery,
            1024,
            1,
            1,
        ),
        slot(
            2,
            "user:vault",
            SnapshotClass::EncryptedLockedUserMemory,
            512,
            2,
            1,
        ),
        slot(
            3,
            "user:blender",
            SnapshotClass::UserSavedAppState,
            768,
            9,
            1,
        ),
        slot(
            4,
            "base:@windows",
            SnapshotClass::PinnedPrewarmBase,
            1024,
            1,
            1,
        ),
        unpinned_base,
        // LRU prewarm caches: id 21 (seq 3) before id 20 (seq 9).
        slot(
            20,
            "cache:gimp",
            SnapshotClass::OptionalPrewarmCache,
            128,
            1,
            9,
        ),
        slot(
            21,
            "cache:inkscape",
            SnapshotClass::OptionalPrewarmCache,
            128,
            1,
            3,
        ),
        // Superseded generations for "user:blender": newest 2 (gen 8, gen 7) must remain protected.
        slot(
            30,
            "user:blender",
            SnapshotClass::SupersededGeneration,
            128,
            5,
            10,
        ),
        slot(
            31,
            "user:blender",
            SnapshotClass::SupersededGeneration,
            128,
            6,
            12,
        ),
        slot(
            32,
            "user:blender",
            SnapshotClass::SupersededGeneration,
            128,
            7,
            14,
        ),
        slot(
            33,
            "user:blender",
            SnapshotClass::SupersededGeneration,
            128,
            8,
            16,
        ),
        // Another app with 2 superseded revisions: newest 2 kept, nothing evictable.
        slot(
            34,
            "user:vlc",
            SnapshotClass::SupersededGeneration,
            128,
            1,
            1,
        ),
        slot(
            35,
            "user:vlc",
            SnapshotClass::SupersededGeneration,
            128,
            2,
            2,
        ),
        // Ephemeral scratch: oldest seq 4 before seq 18.
        slot(
            40,
            "scratch:shader",
            SnapshotClass::EphemeralScratch,
            64,
            1,
            18,
        ),
        slot(41, "scratch:pkg", SnapshotClass::EphemeralScratch, 64, 1, 4),
    ];

    let mut stack_out = empty_decisions::<32>();
    let summary = plan_evictions_no_alloc(
        &slots,
        &policy,
        ReclaimRequester::SpacePressure,
        2 * 1024 * MIB,
        &mut stack_out,
    );
    let evicted_ids: Vec<u64> = stack_out[..summary.decisions_written]
        .iter()
        .map(EvictionDecision::slot_id)
        .collect();

    // Expect exact order:
    // 1. EphemeralScratch oldest->newest: 41, 40 (128 MiB)
    // 2. SupersededGeneration oldest beyond keep=2: 30, 31 (256 MiB)
    // 3. OptionalPrewarmCache LRU->MRU: 21, 20 (256 MiB)
    // 4. Unpinned PinnedPrewarmBase: 10 (512 MiB)
    assert_eq!(evicted_ids, vec![41, 40, 30, 31, 21, 20, 10]);
    assert_eq!(summary.reclaimed_bytes, 1152 * MIB);
    assert_eq!(summary.protected_user_slots_skipped, 3);
    assert_eq!(summary.encrypted_locked_skipped, 1);
    assert_eq!(summary.pinned_base_skipped, 1);
    assert_eq!(summary.revision_floor_skipped, 4);

    // RetentionPlanner must produce bit-for-bit identical eviction order and stop early when demand fits.
    let mut planner = RetentionPlanner::with_capacity(64);
    let mut vec_out = Vec::with_capacity(32);
    let full_summary = planner.plan_evictions_into(
        &slots,
        &policy,
        ReclaimRequester::SpacePressure,
        2 * 1024 * MIB,
        &mut vec_out,
    );
    assert_eq!(full_summary, summary);
    assert_eq!(vec_out.as_slice(), &stack_out[..summary.decisions_written]);

    let small_summary = planner.plan_evictions_into(
        &slots,
        &policy,
        ReclaimRequester::SpacePressure,
        200 * MIB,
        &mut vec_out,
    );
    let small_ids: Vec<u64> = vec_out.iter().map(EvictionDecision::slot_id).collect();
    assert_eq!(small_ids, vec![41, 40, 30]);
    assert_eq!(small_summary.reclaimed_bytes, 256 * MIB);
    assert!(small_summary.satisfied());

    // Disposable OptionalPrewarmCache write must NOT evict unpinned PinnedPrewarmBase (id 10).
    let cache_summary = planner.plan_evictions_into(
        &slots,
        &policy,
        ReclaimRequester::IncomingSave(SnapshotClass::OptionalPrewarmCache),
        2 * 1024 * MIB,
        &mut vec_out,
    );
    let cache_ids: Vec<u64> = vec_out.iter().map(EvictionDecision::slot_id).collect();
    assert_eq!(cache_ids, vec![41, 40, 30, 31, 21, 20]);
    assert!(!cache_ids.contains(&10));
    assert!(!cache_summary.satisfied());

    // Disabling auto_evict_optional_prewarm preserves OptionalPrewarmCache & unpinned base.
    let no_prewarm_policy = SnapshotRetentionPolicy {
        auto_evict_optional_prewarm: false,
        ..policy
    };
    let mut disabled_out = empty_decisions::<16>();
    let disabled_summary = plan_evictions_no_alloc(
        &slots,
        &no_prewarm_policy,
        ReclaimRequester::SpacePressure,
        2 * 1024 * MIB,
        &mut disabled_out,
    );
    let disabled_ids: Vec<u64> = disabled_out[..disabled_summary.decisions_written]
        .iter()
        .map(EvictionDecision::slot_id)
        .collect();
    assert_eq!(disabled_ids, vec![41, 40, 30, 31]);
    assert_eq!(
        evictable_bytes_for_policy(&slots, &no_prewarm_policy, ReclaimRequester::SpacePressure),
        384 * MIB
    );

    // Fixed output slice smaller than matching candidates triggers output_truncated safely without panic.
    let mut tiny_out = empty_decisions::<2>();
    let trunc_summary = plan_evictions_no_alloc(
        &slots,
        &policy,
        ReclaimRequester::SpacePressure,
        2 * 1024 * MIB,
        &mut tiny_out,
    );
    assert!(trunc_summary.output_truncated);
    assert_eq!(trunc_summary.decisions_written, 2);
    assert_eq!(trunc_summary.selected_count, 7);
    assert!(tiny_out[0].is_evict());
    assert_eq!(
        RetentionGuard::ProtectedUserData.as_str(),
        "protected_user_data"
    );
    assert_eq!(
        SnapshotClass::EncryptedLockedUserMemory.as_str(),
        "encrypted_locked_user_memory"
    );
}

#[test]
fn adversarial_1200_space_exhaustion_zero_user_or_locked_evictions() {
    let classes = [
        SnapshotClass::FactoryRecovery,
        SnapshotClass::EncryptedLockedUserMemory,
        SnapshotClass::UserSavedAppState,
        SnapshotClass::PinnedPrewarmBase,
        SnapshotClass::OptionalPrewarmCache,
        SnapshotClass::SupersededGeneration,
        SnapshotClass::EphemeralScratch,
    ];
    let app_keys = [
        "factory:base",
        "user:wallet",
        "user:browser",
        "user:editor",
        "base:@linux",
        "cache:steam",
        "scratch:tmp",
    ];
    let requesters = [
        ReclaimRequester::SpacePressure,
        ReclaimRequester::IncomingSave(SnapshotClass::OptionalPrewarmCache),
        ReclaimRequester::IncomingSave(SnapshotClass::EphemeralScratch),
        ReclaimRequester::IncomingSave(SnapshotClass::UserSavedAppState),
        ReclaimRequester::IncomingSave(SnapshotClass::FactoryRecovery),
    ];

    let mut planner = RetentionPlanner::with_capacity(32);
    let mut vec_out = Vec::with_capacity(32);
    let mut stack_out = empty_decisions::<32>();
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;

    for scenario in 0..1500usize {
        let mut next_u64 = || {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };

        let policy = SnapshotRetentionPolicy {
            generation: (scenario as u64) + 1,
            keep_revisions_per_app: (next_u64() % 4) as u16,
            auto_evict_optional_prewarm: (next_u64() & 1) == 1,
            ..SnapshotRetentionPolicy::default()
        };

        let slot_count = 12 + (next_u64() % 20) as usize;
        let mut slots = Vec::with_capacity(slot_count);
        for i in 0..slot_count {
            let class = classes[(next_u64() as usize) % classes.len()];
            let app_key = app_keys[(next_u64() as usize) % app_keys.len()];
            let mib = 16 + (next_u64() % 512);
            let generation = 1 + (next_u64() % 12);
            let seq = next_u64() % 1000;
            // Hostile edge case: even a scratch slot marked encrypted_locked must never evict.
            let encrypted_locked =
                class == SnapshotClass::EncryptedLockedUserMemory || (next_u64() % 11 == 0);
            let pinned = (next_u64() & 1) == 1;
            slots.push(SnapshotSlotMeta {
                slot_id: (scenario as u64) * 100 + i as u64,
                app_key,
                class,
                bytes: mib * MIB,
                generation,
                last_used_seq: seq,
                pinned,
                encrypted_locked,
            });
        }

        let requester = requesters[scenario % requesters.len()];
        let demand = if scenario % 5 == 0 {
            u64::MAX / 4
        } else {
            ((next_u64() % 8192) + 64) * MIB
        };

        let s1 = plan_evictions_no_alloc(&slots, &policy, requester, demand, &mut stack_out);
        let s2 = planner.plan_evictions_into(&slots, &policy, requester, demand, &mut vec_out);
        assert_eq!(s1, s2, "scenario {scenario} summary mismatch");
        assert_eq!(&stack_out[..s1.decisions_written], vec_out.as_slice());

        for d in &vec_out {
            let meta = slots[d.slot_index()];
            assert!(
                !meta.class.is_protected_user_data(),
                "scenario {scenario} illegally evicted protected class {:?}",
                meta.class
            );
            assert!(
                !meta.encrypted_locked,
                "scenario {scenario} illegally evicted encrypted-locked slot"
            );
            if meta.class != SnapshotClass::EphemeralScratch {
                assert!(
                    !meta.pinned,
                    "scenario {scenario} illegally evicted pinned slot"
                );
            }
            if matches!(
                requester,
                ReclaimRequester::IncomingSave(
                    SnapshotClass::OptionalPrewarmCache | SnapshotClass::EphemeralScratch
                )
            ) {
                assert_ne!(
                    meta.class,
                    SnapshotClass::PinnedPrewarmBase,
                    "disposable save illegally evicted base slot"
                );
            }
        }
    }

    // EncryptedLockedUserMemory deletion guards fail closed on everything except valid key/owner nonce.
    let locked_slot = slot(
        99,
        "user:secret",
        SnapshotClass::EncryptedLockedUserMemory,
        256,
        4,
        1,
    );
    assert_eq!(
        authorize_locked_memory_removal(&locked_slot, LockedMemoryRemovalAuth::AutoSpacePressure),
        Err(RetentionGuard::ProtectedUserData)
    );
    assert_eq!(
        authorize_locked_memory_removal(
            &locked_slot,
            LockedMemoryRemovalAuth::ExplicitUnlock { key_matches: false }
        ),
        Err(RetentionGuard::ProtectedUserData)
    );
    assert_eq!(
        authorize_locked_memory_removal(
            &locked_slot,
            LockedMemoryRemovalAuth::OwnerConfirmedDelete {
                confirmation_nonce: 0,
                expected_nonce: 0,
            }
        ),
        Err(RetentionGuard::ProtectedUserData)
    );
    assert_eq!(
        authorize_locked_memory_removal(
            &locked_slot,
            LockedMemoryRemovalAuth::OwnerConfirmedDelete {
                confirmation_nonce: 0xDEAD,
                expected_nonce: 0xBEEF,
            }
        ),
        Err(RetentionGuard::ProtectedUserData)
    );
    assert!(
        authorize_locked_memory_removal(
            &locked_slot,
            LockedMemoryRemovalAuth::ExplicitUnlock { key_matches: true }
        )
        .is_ok()
    );
    assert!(
        authorize_locked_memory_removal(
            &locked_slot,
            LockedMemoryRemovalAuth::OwnerConfirmedDelete {
                confirmation_nonce: 0xA11CE5EED,
                expected_nonce: 0xA11CE5EED,
            }
        )
        .is_ok()
    );

    // Unknown app keys default fail-safely to UserSavedAppState.
    assert_eq!(
        SnapshotClass::classify_slot_key("com.example.userapp", false, false, false),
        SnapshotClass::UserSavedAppState
    );
    assert_eq!(
        SnapshotClass::classify_slot_key("cache:foo", true, false, false),
        SnapshotClass::OptionalPrewarmCache
    );
    assert_eq!(
        SnapshotClass::classify_slot_key("prewarm:firefox", true, false, false),
        SnapshotClass::PinnedPrewarmBase
    );
}

#[test]
fn large_slot_count_planner_handles_1000_slots() {
    let policy = SnapshotRetentionPolicy::default();
    let mut slots = Vec::with_capacity(1000);
    for i in 0..1000u64 {
        let class = match i % 4 {
            0 => SnapshotClass::UserSavedAppState,
            1 => SnapshotClass::SupersededGeneration,
            2 => SnapshotClass::OptionalPrewarmCache,
            _ => SnapshotClass::EphemeralScratch,
        };
        slots.push(SnapshotSlotMeta {
            slot_id: i,
            app_key: if i % 2 == 0 { "app:alpha" } else { "app:beta" },
            class,
            bytes: 32 * MIB,
            generation: i,
            last_used_seq: 2000 - i,
            pinned: false,
            encrypted_locked: class == SnapshotClass::UserSavedAppState && i % 8 == 0,
        });
    }

    let mut planner = RetentionPlanner::with_capacity(1000);
    let mut out = Vec::with_capacity(1000);
    let summary = planner.plan_evictions_into(
        &slots,
        &policy,
        ReclaimRequester::SpacePressure,
        20_000 * MIB,
        &mut out,
    );
    assert!(summary.satisfied());
    assert!(out.windows(2).all(|w| match (w[0], w[1]) {
        (
            EvictionDecision::Evict {
                tier: t0,
                last_used_seq: s0,
                ..
            },
            EvictionDecision::Evict {
                tier: t1,
                last_used_seq: s1,
                ..
            },
        ) => (t0, s0) <= (t1, s1),
        _ => false,
    }));
}

#[test]
fn fragmentation_compaction_and_safe_growth_guards() {
    let policy = SnapshotRetentionPolicy::default();
    assert_eq!(
        policy.min_host_free_reserve_mib,
        DEFAULT_MIN_HOST_FREE_RESERVE_MIB
    );
    assert_eq!(policy.min_host_free_reserve_mib, 4096);

    let below_threshold = StoreGeometry {
        capacity_mib: 4096,
        live_bytes: 2048 * MIB,
        dead_reclaimable_bytes: 1024 * MIB - 1,
        free_contiguous_bytes: 512 * MIB,
        host_volume_free_mib: 16_384,
        store_wipes_in_progress: false,
        open_copies_sealing: false,
    };
    assert!(below_threshold.dead_ratio_ppm() < 250_000);
    assert_eq!(
        plan_compaction(&below_threshold, &policy, false),
        CompactionAction::NoCompactionNeeded
    );

    let at_threshold = StoreGeometry {
        dead_reclaimable_bytes: 1024 * MIB,
        ..below_threshold
    };
    assert_eq!(at_threshold.dead_ratio_ppm(), 250_000);
    assert_eq!(
        plan_compaction(&at_threshold, &policy, false),
        CompactionAction::CompactDeadChunks {
            estimated_reclaim_bytes: 1024 * MIB,
            max_chunk_budget_per_tick: 16,
        }
    );
    assert_eq!(
        plan_compaction(&at_threshold, &policy, true),
        CompactionAction::CompactDeadChunks {
            estimated_reclaim_bytes: 1024 * MIB,
            max_chunk_budget_per_tick: 8,
        }
    );
    assert_eq!(
        plan_compaction(
            &StoreGeometry {
                open_copies_sealing: true,
                ..at_threshold
            },
            &policy,
            false,
        ),
        CompactionAction::Deferred(CompactionDeferReason::OpenCopiesSealing)
    );
    assert_eq!(
        plan_compaction(
            &StoreGeometry {
                store_wipes_in_progress: true,
                ..at_threshold
            },
            &policy,
            false,
        ),
        CompactionAction::Deferred(CompactionDeferReason::StoreWipesInProgress)
    );

    // Reclaim + compaction satisfying demand must prevent growth.
    let reclaim_covers = StoreGeometry {
        capacity_mib: 4096,
        live_bytes: 3400 * MIB,
        dead_reclaimable_bytes: 256 * MIB,
        free_contiguous_bytes: 128 * MIB,
        host_volume_free_mib: 20_000,
        store_wipes_in_progress: false,
        open_copies_sealing: false,
    };
    assert_eq!(
        plan_growth(&reclaim_covers, &policy, 256 * MIB, 600 * MIB),
        GrowthDecision::ReclaimBeforeGrowth {
            deficit_bytes: 472 * MIB,
            available_reclaim_bytes: 512 * MIB,
        }
    );

    // Growth fires only when reclaim + evictable fall short AND host free >= delta + 4096 MiB.
    let grow_exact = StoreGeometry {
        capacity_mib: 4096,
        live_bytes: 3968 * MIB,
        dead_reclaimable_bytes: 64 * MIB,
        free_contiguous_bytes: 0,
        host_volume_free_mib: 5120,
        store_wipes_in_progress: false,
        open_copies_sealing: false,
    };
    assert_eq!(
        plan_growth(&grow_exact, &policy, 64 * MIB, 256 * MIB),
        GrowthDecision::GrowStore {
            delta_mib: 1024,
            new_capacity_mib: 5120,
        }
    );

    // Even 1 MiB below host reserve (5119 < 1024 + 4096) fails closed.
    let reserve_violated = StoreGeometry {
        host_volume_free_mib: 5119,
        ..grow_exact
    };
    assert_eq!(
        plan_growth(&reserve_violated, &policy, 64 * MIB, 256 * MIB),
        GrowthDecision::Blocked(GrowthBlockReason::InsufficientHostFreeReserve {
            host_volume_free_mib: 5119,
            min_host_free_reserve_mib: 4096,
            required_host_free_mib: 5120,
        })
    );

    // Wipes or open copies sealing block growth even with abundant host NVMe space.
    let host_plenty = StoreGeometry {
        host_volume_free_mib: 65_536,
        ..grow_exact
    };
    assert_eq!(
        plan_growth(
            &StoreGeometry {
                store_wipes_in_progress: true,
                ..host_plenty
            },
            &policy,
            0,
            256 * MIB,
        ),
        GrowthDecision::Blocked(GrowthBlockReason::StoreWipesInProgress)
    );
    assert_eq!(
        plan_growth(
            &StoreGeometry {
                open_copies_sealing: true,
                ..host_plenty
            },
            &policy,
            0,
            256 * MIB,
        ),
        GrowthDecision::Blocked(GrowthBlockReason::OpenCopiesSealing)
    );

    // Large save (> grow_step_mib) subtracts reclaimable dead space and scales remaining delta to 2 MiB alignment.
    assert_eq!(
        plan_growth(&host_plenty, &policy, 0, 1537 * MIB),
        GrowthDecision::GrowStore {
            delta_mib: 1474,
            new_capacity_mib: 4096 + 1474,
        }
    );
    let host_plenty_no_dead = StoreGeometry {
        dead_reclaimable_bytes: 0,
        ..host_plenty
    };
    assert_eq!(
        plan_growth(&host_plenty_no_dead, &policy, 0, 1537 * MIB),
        GrowthDecision::GrowStore {
            delta_mib: 1538,
            new_capacity_mib: 4096 + 1538,
        }
    );

    // Cannot exceed max_store_capacity_mib.
    let capped = StoreGeometry {
        capacity_mib: policy.max_store_capacity_mib - 128,
        ..host_plenty
    };
    assert_eq!(
        plan_growth(&capped, &policy, 0, 256 * MIB),
        GrowthDecision::Blocked(GrowthBlockReason::MaxCapacityReached {
            current_capacity_mib: policy.max_store_capacity_mib - 128,
            max_store_capacity_mib: policy.max_store_capacity_mib,
        })
    );
}

#[test]
fn atomic_generation_promotion_integrity_gate() {
    let initial = SlotPromotionCandidate {
        app_key: "user:terminal",
        generation: 1,
        prev_generation: 0,
        sha256: [0xA1; 32],
        parent_sha256: [0u8; 32],
        chunks: 8,
        byte_len: 16 * MIB,
        header_seal_valid: true,
        parent_seal_valid: true,
    };
    let receipt1 = verify_slot_promotion(None, &initial).expect("initial generation commits");
    assert_eq!(receipt1.promoted_generation, 1);
    assert_eq!(receipt1.previous_generation, 0);

    let baseline = SlotPromotionBaseline {
        app_key: "user:terminal",
        generation: 1,
        sha256: [0xA1; 32],
        header_seal_valid: true,
    };
    let gen2 = SlotPromotionCandidate {
        app_key: "user:terminal",
        generation: 2,
        prev_generation: 1,
        sha256: [0xB2; 32],
        parent_sha256: [0xA1; 32],
        chunks: 9,
        byte_len: 18 * MIB,
        header_seal_valid: true,
        parent_seal_valid: true,
    };
    let receipt2 = verify_slot_promotion(Some(&baseline), &gen2).expect("gen2 commits");
    assert_eq!(receipt2.promoted_generation, 2);
    assert_eq!(receipt2.previous_generation, 1);

    // Zero generation, downgrade/replay, empty key, zero hash, zero chunks, broken seals all fail closed.
    assert!(matches!(
        verify_slot_promotion(
            None,
            &SlotPromotionCandidate {
                generation: 0,
                ..initial
            }
        ),
        Err(PromotionError::NonMonotonicGeneration { .. })
    ));
    assert!(matches!(
        verify_slot_promotion(
            Some(&baseline),
            &SlotPromotionCandidate {
                generation: 1,
                ..gen2
            }
        ),
        Err(PromotionError::NonMonotonicGeneration { .. })
    ));
    assert_eq!(
        verify_slot_promotion(
            Some(&baseline),
            &SlotPromotionCandidate {
                sha256: [0u8; 32],
                ..gen2
            }
        ),
        Err(PromotionError::ZeroPayloadSha256)
    );
    assert_eq!(
        verify_slot_promotion(
            Some(&baseline),
            &SlotPromotionCandidate { chunks: 0, ..gen2 }
        ),
        Err(PromotionError::EmptyChunksOrBytes)
    );
    assert_eq!(
        verify_slot_promotion(
            Some(&baseline),
            &SlotPromotionCandidate {
                header_seal_valid: false,
                ..gen2
            }
        ),
        Err(PromotionError::CorruptHeaderSeal)
    );
    assert_eq!(
        verify_slot_promotion(
            Some(&baseline),
            &SlotPromotionCandidate {
                parent_seal_valid: false,
                ..gen2
            }
        ),
        Err(PromotionError::CorruptParentSeal)
    );
    assert_eq!(
        verify_slot_promotion(
            Some(&baseline),
            &SlotPromotionCandidate {
                parent_sha256: [0xFF; 32],
                ..gen2
            }
        ),
        Err(PromotionError::ParentDigestMismatch)
    );
    assert_eq!(
        verify_slot_promotion(
            Some(&baseline),
            &SlotPromotionCandidate {
                app_key: "user:other",
                ..gen2
            }
        ),
        Err(PromotionError::AppKeyMismatch)
    );
    assert!(matches!(
        verify_slot_promotion(
            Some(&baseline),
            &SlotPromotionCandidate {
                prev_generation: 0,
                ..gen2
            }
        ),
        Err(PromotionError::PrevGenerationMismatch { .. })
    ));
}

#[test]
fn crnsnp01_codec_tamper_validation_and_selftest() {
    let default_policy = SnapshotRetentionPolicy::default();
    let encoded_default = default_policy.encode().expect("default encodes");
    assert_eq!(&encoded_default[..8], SNAPSHOT_RETENTION_MAGIC);
    assert_eq!(
        SnapshotRetentionPolicy::decode(&encoded_default),
        Ok(default_policy)
    );

    let custom = SnapshotRetentionPolicy {
        generation: 42,
        keep_revisions_per_app: 4,
        compaction_threshold_ppm: 333_000,
        max_compaction_chunks_per_tick: 32,
        grow_step_mib: 512,
        max_store_capacity_mib: 65_536,
        min_host_free_reserve_mib: 8_192,
        auto_evict_optional_prewarm: false,
    };
    let encoded = custom.encode().expect("custom encodes");
    assert_eq!(SnapshotRetentionPolicy::decode(&encoded), Ok(custom));

    // Bit-flip at every single byte offset is rejected fail-closed.
    for offset in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[offset] ^= 0x01;
        let (fallback, err) = SnapshotRetentionPolicy::decode_or_default(&tampered);
        assert_eq!(err, Some(RetentionPolicyError::CorruptCrc));
        assert_eq!(fallback, default_policy);
    }

    // Truncated and trailing payloads fail closed.
    assert_eq!(
        SnapshotRetentionPolicy::decode(&encoded[..encoded.len() - 1]),
        Err(RetentionPolicyError::Truncated)
    );
    let mut with_extra = encoded.clone();
    with_extra.push(0xAA);
    assert_eq!(
        SnapshotRetentionPolicy::decode(&with_extra),
        Err(RetentionPolicyError::CorruptCrc)
    );

    // Invalid policy bounds are rejected before encoding.
    assert!(
        SnapshotRetentionPolicy {
            min_host_free_reserve_mib: 256,
            ..default_policy
        }
        .encode()
        .is_err()
    );
    assert!(
        SnapshotRetentionPolicy {
            grow_step_mib: 513,
            ..default_policy
        }
        .encode()
        .is_err()
    );
    assert!(
        SnapshotRetentionPolicy {
            compaction_threshold_ppm: 10_000,
            ..default_policy
        }
        .encode()
        .is_err()
    );

    let report = run_selftest();
    assert!(report.passed, "{}", report.detail);
    let json = report.to_json();
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"passed\":true"));
}
