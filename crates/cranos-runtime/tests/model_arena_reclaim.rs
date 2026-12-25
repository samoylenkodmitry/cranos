use cranos_runtime::model_arena_reclaim::{
    AsyncReclaimTiming, CARD_VA_BASE, CARD_VA_LIMIT, CARD_WINDOW_VA_BASE, CardLeavePoll,
    ModelArenaReclaimCoordinator, ModelArenaReclaimState, SharedVaKind, SharedVaPartitionTracker,
    UnloadTimingBreakdown,
};

#[test]
fn async_weights_window_teardown_pins_arena_until_reply_and_blocks_premature_reuse() {
    let mut coord = ModelArenaReclaimCoordinator::new();
    assert!(!coord.is_arena_pinned());
    assert!(coord.can_acquire_model_arena());
    assert!(coord.can_release_pages_to_guests());

    // Begin non-blocking unload of a 25 GiB MoE model while GPU service unmaps the ReadWindow.
    let model_bytes = 25usize << 30;
    let state = coord.begin_release(model_bytes, true, true, false);
    assert_eq!(
        state,
        ModelArenaReclaimState::DrainingGpu {
            weights_window_open: true,
        }
    );
    assert!(coord.is_arena_pinned());
    assert_eq!(coord.pinned_bytes(), model_bytes);
    assert!(
        !coord.can_acquire_model_arena(),
        "new model load must wait while GPU still holds DMA mappings to weights arena"
    );
    assert!(
        !coord.can_release_pages_to_guests(),
        "guest VMs must never receive weights arena pages before GPU unmap completes"
    );

    // Pending poll must keep the arena pinned without prematurely releasing or marking confirmed.
    assert_eq!(
        coord.finish_gpu_teardown(CardLeavePoll::Pending, true),
        ModelArenaReclaimState::DrainingGpu {
            weights_window_open: true,
        }
    );
    assert!(coord.is_arena_pinned());
    assert!(!coord.service_confirmed());
    assert!(!coord.timed_out());

    // Once GPU service confirms CardClose/CardGive AND IOMMU confirms ReadWindow removal,
    // arena pages become reusable immediately and service_confirmed is true.
    let done = coord.finish_gpu_teardown(CardLeavePoll::Confirmed, true);
    assert_eq!(done, ModelArenaReclaimState::Idle);
    assert!(!coord.is_arena_pinned());
    assert!(coord.service_confirmed());
    assert!(!coord.timed_out());
    assert_eq!(coord.pinned_bytes(), 0);
    assert!(coord.can_acquire_model_arena());
    assert!(coord.can_release_pages_to_guests());
}

#[test]
fn card_leave_deadline_expiry_distinguished_from_confirmed_service_cleanup() {
    // Deadline expires before CardClose confirmation, but hardware IOMMU closed the ReadWindow.
    // Weights are hardware-protected, yet service_confirmed MUST be false and timed_out true.
    let mut coord = ModelArenaReclaimCoordinator::new();
    coord.begin_release(35usize << 30, true, true, false);
    assert_eq!(
        coord.finish_gpu_teardown(CardLeavePoll::TimedOut, true),
        ModelArenaReclaimState::Idle
    );
    assert!(!coord.service_confirmed());
    assert!(coord.timed_out());
    assert!(!coord.is_arena_pinned());

    let timing = AsyncReclaimTiming {
        gpu_unmap_us: 10_000_000,
        arena_release_us: 30,
        total_us: 10_000_030,
        service_confirmed: coord.service_confirmed(),
        timed_out: coord.timed_out(),
        quarantined: false,
    };
    assert!(!timing.service_confirmed);
    assert!(timing.timed_out);
    assert!(!timing.quarantined);

    // Deadline expires AND IOMMU close fails: permanently quarantined AND timed_out=true.
    let mut stuck = ModelArenaReclaimCoordinator::new();
    stuck.begin_release(35usize << 30, true, true, false);
    assert_eq!(
        stuck.finish_gpu_teardown(CardLeavePoll::TimedOut, false),
        ModelArenaReclaimState::Quarantined
    );
    assert!(!stuck.service_confirmed());
    assert!(stuck.timed_out());
    assert!(stuck.is_arena_pinned());
    assert!(!stuck.can_release_pages_to_guests());
}

#[test]
fn failed_iommu_close_quarantines_arena_permanently_for_both_sync_and_async_unload() {
    // Async path: GPU reply arrived, but hardware IOMMU failed to confirm window removal.
    let mut async_coord = ModelArenaReclaimCoordinator::new();
    async_coord.begin_release(25usize << 30, true, true, false);
    assert_eq!(
        async_coord.finish_gpu_teardown(CardLeavePoll::Confirmed, false),
        ModelArenaReclaimState::Quarantined
    );
    assert!(async_coord.service_confirmed());
    assert!(!async_coord.timed_out());
    assert!(async_coord.is_arena_pinned());
    assert!(!async_coord.can_acquire_model_arena());
    assert!(!async_coord.can_release_pages_to_guests());
    // Subsequent release attempts cannot escape quarantine.
    assert_eq!(
        async_coord.begin_release(0, false, false, true),
        ModelArenaReclaimState::Quarantined
    );

    // Sync path (e.g. CPU or native): immediate release succeeds when no open window remains,
    // or quarantines if IOMMU close failed.
    let mut sync_coord = ModelArenaReclaimCoordinator::new();
    assert_eq!(
        sync_coord.begin_release(4usize << 30, false, false, true),
        ModelArenaReclaimState::Idle
    );
    assert!(sync_coord.can_acquire_model_arena());

    let mut sync_fail = ModelArenaReclaimCoordinator::new();
    assert_eq!(
        sync_fail.begin_release(4usize << 30, true, false, false),
        ModelArenaReclaimState::Quarantined
    );
    assert!(!sync_fail.can_release_pages_to_guests());

    let timing = UnloadTimingBreakdown {
        gpu_drop_us: 420,
        win_close_us: 180,
        arena_us: 35,
        deferred: true,
    };
    assert!(timing.deferred);
    assert!(timing.gpu_drop_us + timing.win_close_us + timing.arena_us < 50_000);
}

#[test]
fn shared_va_partitions_keep_qwen4_window_and_llama_vram_disjoint_with_zero_leaks() {
    let mut va = SharedVaPartitionTracker::new();

    // Fixed compute-worker allocations: open queues, local_mem, code_mem, stage_mem.
    let (_open_id, open_va) = va.alloc(SharedVaKind::RwMemory, 136 << 10).unwrap();
    let (_lmem_id, _lmem_va) = va.alloc(SharedVaKind::RwMemory, 32 << 20).unwrap();
    let (_code_id, _code_va) = va.alloc(SharedVaKind::RwMemory, 8 << 20).unwrap();
    let (_stage_id, _stage_va) = va.alloc(SharedVaKind::RwMemory, 4 << 20).unwrap();
    assert_eq!(open_va, CARD_VA_BASE);
    let fixed_count = va.active_count();

    // 1. Load 35B Qwen4: 25 GiB RO ReadWindow + RW VRAM/sys slabs.
    let (q4_win_id, q4_win_va) = va.alloc(SharedVaKind::ReadWindow, 25u64 << 30).unwrap();
    assert!(q4_win_va >= CARD_WINDOW_VA_BASE && q4_win_va + (25u64 << 30) <= CARD_VA_LIMIT);
    let (q4_w_id, q4_w_va) = va.alloc(SharedVaKind::RwMemory, 800u64 << 20).unwrap();
    let (q4_sys_id, q4_sys_va) = va.alloc(SharedVaKind::RwMemory, 4u64 << 20).unwrap();
    assert!(q4_w_va < CARD_WINDOW_VA_BASE && q4_sys_va < CARD_WINDOW_VA_BASE);

    // 2. Unload 35B: release all model slabs and window -> only fixed allocations remain.
    assert!(va.free(q4_win_id));
    assert!(va.free(q4_w_id));
    assert!(va.free(q4_sys_id));
    assert_eq!(va.active_count(), fixed_count);

    // 3. Load 2B dense model: 2.5 GiB RO ReadWindow + 4 MiB raw_stage + 2.5 GiB w_slab.
    // Even on the same channel, RW VRAM slabs NEVER overlap 35B's prior ReadWindow VA range!
    let (b2_win_id, b2_win_va) = va.alloc(SharedVaKind::ReadWindow, 2560u64 << 20).unwrap();
    let (b2_raw_id, b2_raw_va) = va.alloc(SharedVaKind::RwMemory, 4u64 << 20).unwrap();
    let (b2_w_id, b2_w_va) = va.alloc(SharedVaKind::RwMemory, 2560u64 << 20).unwrap();
    assert!(b2_win_va >= CARD_WINDOW_VA_BASE);
    assert!(b2_raw_va + (4u64 << 20) <= CARD_WINDOW_VA_BASE);
    assert!(b2_w_va + (2560u64 << 20) <= CARD_WINDOW_VA_BASE);
    assert!(b2_raw_va < q4_win_va && b2_w_va < q4_win_va);

    // Verify all active ranges are pairwise disjoint.
    let ranges = va.active_ranges();
    for (i, (_, r1)) in ranges.iter().enumerate() {
        for (_, r2) in ranges.iter().skip(i + 1) {
            assert!(
                r1.end <= r2.start || r2.end <= r1.start,
                "overlapping GPU VA ranges: {r1:?} vs {r2:?}"
            );
        }
    }

    // 4. Full CardClose teardown leaves zero active spans.
    assert!(va.free(b2_win_id));
    assert!(va.free(b2_raw_id));
    assert!(va.free(b2_w_id));
    va.close_all();
    assert_eq!(va.active_count(), 0);
}
