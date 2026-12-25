use cranos_runtime::vram_layout::{
    CacheLimit, DEFAULT_PT_VRAM_BYTES, PartClass, SHARED_CACHE_HEADROOM_MIB,
    SHARED_LLM_FALLBACK_TOTAL_MIB, SlabRange, TextureFootprint, UiVramPool, VRAM_PAGE_ALIGN,
    VRAM_REGION_ALIGN, VramAllocError, VramLayout, VramLayoutError, VramLayoutRequest,
    align_up_checked, divide_parts, resolve_slab_slot_va, shared_cache_limit_mib,
    shared_llm_budget_mib,
};

fn memory(counts: &[usize], classes: &[PartClass]) -> u64 {
    counts.iter().zip(classes).map(|(&n, class)| n as u64 * class.part_bytes as u64).sum()
}

#[test]
fn a_smaller_budget_leaves_fewer_parts_in_each_class() {
    // 40 layers with 256 experts each, two sizes of an expert.
    let classes = [
        PartClass { parts: 34 * 256, part_bytes: 1_100_000 },
        PartClass { parts: 6 * 256, part_bytes: 1_400_000 },
    ];
    let mut before = vec![usize::MAX; 2];
    for mib in [5_873u64, 4_849, 3_825, 1_777] {
        let budget = mib << 20;
        let counts = divide_parts(budget, &classes);
        assert!(counts.iter().zip(&before).all(|(now, before)| now < before), "{mib} MiB: {counts:?}");
        let used = memory(&counts, &classes);
        assert!(used <= budget && budget - used < 1_100_000, "{mib} MiB: {used}");
        // Both classes hold the same share of their experts.
        let share = |i: usize| counts[i] as f64 / classes[i].parts as f64;
        assert!((share(0) - share(1)).abs() < 0.01, "{mib} MiB: {counts:?}");
        before = counts;
    }
}

#[test]
fn a_budget_never_gives_more_parts_than_there_are() {
    let classes = [PartClass { parts: 3, part_bytes: 100 }, PartClass { parts: 5, part_bytes: 10 }];
    assert_eq!(divide_parts(u64::MAX, &classes), [3, 5]);
    assert_eq!(divide_parts(350, &classes), [3, 5]);
    assert_eq!(divide_parts(9, &classes), [0, 0]);
    assert_eq!(divide_parts(0, &classes), [0, 0]);
    assert_eq!(divide_parts(1_000, &[]), [0usize; 0]);
}

#[test]
fn layout_supports_1080p_1440p_and_4k_with_strict_non_overlap_and_alignment() {
    let modes = [
        ("1080p", 1920u64, 1080u64),
        ("1440p", 2560u64, 1440u64),
        ("4K", 3840u64, 2160u64),
    ];
    let total_vram = 8000u64 << 20; // 8,000 MiB RTX 2070 Mobile

    for (name, w, h) in modes {
        let layout = VramLayout::compute(VramLayoutRequest {
            fb_off: 0,
            pitch_bytes: w * 4,
            scanout_rows: h,
            total_vram_bytes: total_vram,
            pt_bytes: DEFAULT_PT_VRAM_BYTES,
            min_ui_pool_bytes: 64 << 20,
            swap_slots: 3,
            swap_include_block_linear: true,
        })
        .unwrap_or_else(|e| panic!("{name} layout failed: {e:?}"));

        assert_eq!(layout.gop_end % VRAM_REGION_ALIGN, 0, "{name} gop_end alignment");
        assert_eq!(layout.gop_scratch_base, layout.gop_end);
        assert_eq!(layout.gop_scratch_end % VRAM_REGION_ALIGN, 0);
        assert_eq!(layout.ui_pool_base, layout.gop_scratch_end);
        assert_eq!(layout.ui_pool_end % VRAM_REGION_ALIGN, 0);
        assert_eq!(layout.pt_vram_base, layout.ui_pool_end);
        assert_eq!(layout.pt_vram_limit, layout.pt_vram_base + DEFAULT_PT_VRAM_BYTES);
        assert_eq!(layout.vram_alloc_base, layout.pt_vram_limit);
        assert!(layout.vram_alloc_base < layout.vram_alloc_limit);
        assert!(layout.gop_end >= layout.fb_bytes);
        assert!(layout.gop_scratch_bytes() >= layout.fb_bytes);

        // Fixed UI range covers GOP + scratch + persistent UI pool, never page tables.
        assert!(layout.covers_fixed_ui_range(0, layout.fb_bytes));
        assert!(layout.covers_fixed_ui_range(layout.gop_scratch_base, layout.gop_scratch_bytes()));
        assert!(layout.covers_fixed_ui_range(layout.ui_pool_base, layout.ui_pool_bytes()));
        assert!(!layout.covers_fixed_ui_range(layout.pt_vram_base, VRAM_PAGE_ALIGN));
        assert!(!layout.covers_fixed_ui_range(layout.pt_vram_base - VRAM_PAGE_ALIGN, VRAM_PAGE_ALIGN * 2));
    }
}

#[test]
fn layout_handles_4kib_fb_offset_and_rejects_overflow_and_insufficient_vram() {
    // 4 KiB non-zero framebuffer offset must still produce 2 MiB aligned region boundaries.
    let fb_off = 4096u64;
    let layout = VramLayout::compute(VramLayoutRequest {
        fb_off,
        pitch_bytes: 3840 * 4,
        scanout_rows: 2160,
        total_vram_bytes: 8000u64 << 20,
        pt_bytes: DEFAULT_PT_VRAM_BYTES,
        min_ui_pool_bytes: 64 << 20,
        swap_slots: 3,
        swap_include_block_linear: true,
    })
    .expect("4 KiB offset 4K layout must succeed");

    assert_eq!(layout.fb_off, fb_off);
    assert!(layout.gop_end >= fb_off + 3840 * 2160 * 4);
    assert_eq!(layout.gop_end % VRAM_REGION_ALIGN, 0);
    assert_eq!(layout.gop_scratch_base % VRAM_REGION_ALIGN, 0);
    assert_eq!(layout.ui_pool_base % VRAM_REGION_ALIGN, 0);
    assert_eq!(layout.pt_vram_base % VRAM_REGION_ALIGN, 0);
    assert!(layout.covers_fixed_ui_range(fb_off, layout.fb_bytes));

    // Unaligned fb_off must be rejected.
    assert_eq!(
        VramLayout::compute(VramLayoutRequest {
            fb_off: 512,
            pitch_bytes: 1920 * 4,
            scanout_rows: 1080,
            total_vram_bytes: 8000u64 << 20,
            pt_bytes: DEFAULT_PT_VRAM_BYTES,
            min_ui_pool_bytes: 64 << 20,
            swap_slots: 3,
            swap_include_block_linear: true,
        }),
        Err(VramLayoutError::InvalidGeometry)
    );

    // Checked overflow on fb_off + pitch * rows and align_up_checked.
    assert_eq!(align_up_checked(u64::MAX, VRAM_REGION_ALIGN), None);
    assert_eq!(
        VramLayout::compute(VramLayoutRequest {
            fb_off: u64::MAX - 4095,
            pitch_bytes: 1920 * 4,
            scanout_rows: 1080,
            total_vram_bytes: u64::MAX,
            pt_bytes: DEFAULT_PT_VRAM_BYTES,
            min_ui_pool_bytes: 64 << 20,
            swap_slots: 3,
            swap_include_block_linear: true,
        }),
        Err(VramLayoutError::Overflow)
    );

    // Insufficient VRAM ceiling must fail cleanly without panicking.
    assert_eq!(
        VramLayout::compute(VramLayoutRequest {
            fb_off: 0,
            pitch_bytes: 3840 * 4,
            scanout_rows: 2160,
            total_vram_bytes: 64 << 20,
            pt_bytes: DEFAULT_PT_VRAM_BYTES,
            min_ui_pool_bytes: 64 << 20,
            swap_slots: 3,
            swap_include_block_linear: true,
        }),
        Err(VramLayoutError::InsufficientVram)
    );
}

#[test]
fn texture_footprint_budgets_pitch_and_block_linear_backing() {
    // Odd dimensions verify 256B pitch alignment, 64B BL stride, and 8-row GOB height padding.
    let pitch_only = TextureFootprint::compute(1001, 503, 4, false).unwrap();
    assert_eq!(pitch_only.pitch_bytes, 4096); // align_up(4004, 256)
    assert_eq!(pitch_only.bl_size, 0);
    assert_eq!(pitch_only.total_bytes, pitch_only.pitch_size);

    let with_bl = TextureFootprint::compute(1001, 503, 4, true).unwrap();
    assert_eq!(with_bl.pitch_bytes, 4096);
    assert_eq!(with_bl.bl_row_stride, 4032); // align_up(4004, 64)
    assert_eq!(with_bl.bl_padded_height, 504); // align_up(503, 8)
    assert!(with_bl.bl_size >= 4032 * 504);
    assert_eq!(with_bl.bl_size % VRAM_PAGE_ALIGN, 0);
    assert_eq!(with_bl.total_bytes, with_bl.pitch_size + with_bl.bl_size);

    assert_eq!(TextureFootprint::compute(0, 100, 4, true), None);
    assert_eq!(TextureFootprint::compute(u32::MAX, u32::MAX, 4, true), None);
}

#[test]
fn pool_atomic_bundle_failure_preserves_prior_mode_and_allocations() {
    let base = 64u64 << 20;
    let cap = 64u64 << 20;
    let mut pool = UiVramPool::new(base, cap);

    // Allocate a working 1080p 3-slot swapchain (pitch only ~8.1 MiB * 3 = 24.3 MiB).
    let fp_1080 = TextureFootprint::compute(1920, 1080, 4, false).unwrap();
    let active_mode = pool
        .alloc_bundle(
            &[
                (fp_1080.total_bytes, 4096),
                (fp_1080.total_bytes, 4096),
                (fp_1080.total_bytes, 4096),
            ],
            1,
        )
        .expect("1080p mode fits in 64 MiB pool");
    let before_live = pool.live_bytes();
    let before_free = pool.free_bytes();
    let before_frags = pool.free_fragment_count();

    // Attempt an oversized 4K pitch+BL 3-slot mode (~200 MiB) — must fail atomically with
    // zero partial allocations leaked and the active 1080p mode 100% preserved.
    let fp_4k = TextureFootprint::compute(3840, 2160, 4, true).unwrap();
    let err = pool.alloc_bundle(
        &[
            (fp_4k.total_bytes, 4096),
            (fp_4k.total_bytes, 4096),
            (fp_4k.total_bytes, 4096),
        ],
        2,
    );
    assert_eq!(err, Err(VramAllocError::OutOfSpace));
    assert_eq!(pool.live_count(), active_mode.len());
    assert_eq!(pool.live_bytes(), before_live);
    assert_eq!(pool.free_bytes(), before_free);
    assert_eq!(pool.free_fragment_count(), before_frags);
    assert_eq!(pool.live_bytes() + pool.free_bytes(), cap);
}

#[test]
fn pool_defers_retirement_until_gpu_fence_and_capture_unpin_and_coalesces_over_500_cycles() {
    let base = 128u64 << 20;
    let cap = 32u64 << 20;
    let mut pool = UiVramPool::new(base, cap);

    // Verify fence + capture-pin gating on retirement.
    let a = pool.alloc(4 << 20, 4096, 1).unwrap();
    assert!(pool.retire(a.id, 10, Some(1)));
    assert_eq!(pool.live_bytes(), 0);
    assert_eq!(pool.pending_retire_bytes(), 4 << 20);

    // Fence not yet complete, slot unpinned -> still pending.
    assert_eq!(pool.reclaim(9, &[0, 0, 0]), 0);
    assert_eq!(pool.pending_retire_count(), 1);

    // Fence complete, slot 1 pinned by capture -> STILL pending!
    assert_eq!(pool.reclaim(10, &[0, 1, 0]), 0);
    assert_eq!(pool.pending_retire_count(), 1);

    // Capture releases pin on slot 1 -> immediately reclaimed & coalesced to 1 free block!
    assert_eq!(pool.reclaim(10, &[0, 0, 0]), 1);
    assert_eq!(pool.pending_retire_count(), 0);
    assert_eq!(pool.free_bytes(), cap);
    assert_eq!(pool.free_fragment_count(), 1);

    // Fail-closed pin-slice check: a span pinned to slot 2 MUST NOT reclaim when the caller
    // passes a short slice `&[0, 0]` that omits slot 2!
    let b = pool.alloc(4 << 20, 4096, 2).unwrap();
    assert!(pool.retire(b.id, 15, Some(2)));
    assert_eq!(pool.reclaim(20, &[0, 0]), 0);
    assert_eq!(pool.pending_retire_count(), 1);
    // Clamping an aborted fence down to a completed fence also respects explicit slot pins.
    let c = pool.alloc(2 << 20, 4096, 3).unwrap();
    assert!(pool.retire(c.id, 99, Some(2)));
    pool.clamp_aborted_fence(99, 20);
    assert_eq!(pool.reclaim(20, &[0, 0]), 0);
    assert_eq!(pool.reclaim(20, &[0, 0, 1]), 0);
    assert_eq!(pool.reclaim(20, &[0, 0, 0]), 2);
    assert_eq!(pool.pending_retire_count(), 0);
    assert_eq!(pool.free_bytes(), cap);
    assert_eq!(pool.free_fragment_count(), 1);

    // Verify cancelling a failed unsubmitted mapping OR freeing a single live completed handle
    // rolls back ONLY that allocation and NEVER reclaims an unrelated retired span waiting on
    // fence N+1!
    let unrelated = pool.alloc(4 << 20, 4096, 10).unwrap();
    assert!(pool.retire_handle(unrelated.handle(), 42, None));
    let failed_map = pool.alloc(4 << 20, 4096, 11).unwrap();
    assert!(pool.cancel_unsubmitted(failed_map.id));
    assert!(!pool.cancel_unsubmitted(failed_map.id));
    let single_buf = pool.alloc(2 << 20, 4096, 12).unwrap();
    assert!(pool.free_live_handle(single_buf.handle()));
    assert!(!pool.free_live_handle(single_buf.handle()));
    assert_eq!(pool.live_count(), 0);
    assert_eq!(pool.pending_retire_count(), 1);
    assert_eq!(pool.pending_retire_bytes(), 4 << 20);
    // Unrelated span still waits for fence 42!
    assert_eq!(pool.reclaim(41, &[0, 0, 0]), 0);
    assert_eq!(pool.pending_retire_count(), 1);
    assert_eq!(pool.reclaim(42, &[0, 0, 0]), 1);
    assert_eq!(pool.pending_retire_count(), 0);
    assert_eq!(pool.free_bytes(), cap);
    assert_eq!(pool.free_fragment_count(), 1);

    // Detach + reattach generation guard: a stale handle from an older pool generation with the
    // same numeric `id == 1` MUST NOT free or retire the freshly reattached pool's live buffer!
    let stale_old_gen = pool.alloc(4 << 20, 4096, 13).unwrap().handle();
    let mut reattached = UiVramPool::new(base, cap);
    assert_ne!(reattached.generation(), pool.generation());
    let fresh_live = reattached.alloc(4 << 20, 4096, 1).unwrap();
    assert_eq!(fresh_live.id, 1);
    assert!(!reattached.free_live_handle(stale_old_gen));
    assert!(!reattached.retire_handle(stale_old_gen, 0, None));
    assert_eq!(reattached.live_count(), 1);
    assert_eq!(reattached.live_bytes(), 4 << 20);
    assert!(reattached.free_live_handle(fresh_live.handle()));
    assert_eq!(reattached.live_count(), 0);
    assert_eq!(reattached.free_bytes(), cap);
    assert!(pool.free_live_handle(stale_old_gen));

    // 500 repeated open/resize/close cycles across 4 windows: steady-state VRAM must stay flat.
    let mut fence = 100u64;
    for cycle in 0..500u64 {
        let sz_a = (((cycle % 5) + 1) * 512) << 10; // 512 KiB .. 2.5 MiB
        let sz_b = (((cycle % 3) + 2) * 1024) << 10; // 2 MiB .. 4 MiB
        let x1 = pool.alloc(sz_a, 4096, cycle * 2 + 1).unwrap();
        let x2 = pool.alloc(sz_b, 4096, cycle * 2 + 2).unwrap();
        assert_eq!(
            pool.live_bytes() + pool.pending_retire_bytes() + pool.free_bytes(),
            cap
        );
        fence += 1;
        assert!(pool.retire(x1.id, fence, None));
        assert!(pool.retire(x2.id, fence, None));
        assert_eq!(pool.reclaim(fence, &[0, 0, 0]), 2);
    }

    assert_eq!(pool.live_bytes(), 0);
    assert_eq!(pool.pending_retire_bytes(), 0);
    assert_eq!(pool.free_bytes(), cap);
    assert_eq!(pool.free_fragment_count(), 1);
}

#[test]
fn shared_llm_budget_expands_solo_and_scales_down_for_venus_clients() {
    assert_eq!(shared_llm_budget_mib(8192, 0), 6912);
    assert_eq!(shared_llm_budget_mib(8192, 1), 5632);
    assert_eq!(shared_llm_budget_mib(8192, 2), 5120);
    assert_eq!(shared_llm_budget_mib(8192, 5), 5120);
    // Fallback total when BAR0 size is unavailable matches 8 GiB policy.
    assert_eq!(shared_llm_budget_mib(0, 0), shared_llm_budget_mib(SHARED_LLM_FALLBACK_TOTAL_MIB, 0));
    // Smaller 4 GiB card clamps cleanly and never underflows.
    assert_eq!(shared_llm_budget_mib(4096, 0), 2816);
    assert_eq!(shared_llm_budget_mib(4096, 2), 1024);
    assert_eq!(shared_llm_budget_mib(512, 2), 512);

    // Cache limit subtracts fixed base VRAM + headroom and respects a stricter manual cap.
    assert_eq!(shared_cache_limit_mib(8192, 0, 3050, SHARED_CACHE_HEADROOM_MIB, None), 3606);
    assert_eq!(shared_cache_limit_mib(8192, 1, 3050, SHARED_CACHE_HEADROOM_MIB, None), 2326);
    assert_eq!(shared_cache_limit_mib(8192, 2, 3050, SHARED_CACHE_HEADROOM_MIB, None), 1814);
    assert_eq!(shared_cache_limit_mib(8192, 0, 3050, SHARED_CACHE_HEADROOM_MIB, Some(1024)), 1024);
    // Tight VRAM yields 0 MiB (explicit MaxMib(0) eviction, never sentinel "unlimited").
    assert_eq!(shared_cache_limit_mib(4096, 2, 2000, SHARED_CACHE_HEADROOM_MIB, None), 0);
    assert_eq!(CacheLimit::from_config_mib(0), CacheLimit::All);
    assert_eq!(CacheLimit::from_config_mib(512), CacheLimit::MaxMib(512));
}

#[test]
fn resolve_slab_slot_va_handles_partial_slab_growth_without_oob() {
    // Slab 0 allocated 150 slots under Venus pressure, then Slab 1 grew by 200 more slots
    // after apps closed. A naive `slot / 200` would address slot 150 past the end of Slab 0!
    let stride = 1_100_000usize;
    let slabs = [
        SlabRange { va: 0x26_0000_0000, slot_start: 0, slot_count: 150 },
        SlabRange { va: 0x26_2000_0000, slot_start: 150, slot_count: 200 },
    ];
    assert_eq!(resolve_slab_slot_va(&slabs, stride, 0), Some(0x26_0000_0000));
    assert_eq!(
        resolve_slab_slot_va(&slabs, stride, 149),
        Some(0x26_0000_0000 + 149 * stride as u64)
    );
    assert_eq!(resolve_slab_slot_va(&slabs, stride, 150), Some(0x26_2000_0000));
    assert_eq!(
        resolve_slab_slot_va(&slabs, stride, 349),
        Some(0x26_2000_0000 + 199 * stride as u64)
    );
    assert_eq!(resolve_slab_slot_va(&slabs, stride, 350), None);
    assert_eq!(resolve_slab_slot_va(&[], stride, 0), None);
}
