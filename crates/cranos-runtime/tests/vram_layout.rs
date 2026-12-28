use cranos_runtime::vram_layout::{
    ACTIVE_COMPOSITOR_DEADLINE_US, COLD_HYBRID_FIRST_CHUNK_MAX_TOKENS, CacheLimit,
    DEFAULT_PT_VRAM_BYTES, FencePollDecision, GPU_STATE_RESET_CHUNK_BYTES, GpuStateResetPhase,
    GpuStateResetState, GraphBuildPhase, IDLE_COMPOSITOR_DEADLINE_US, PartClass,
    ResumableBatchPhase, ResumableBatchState, ResumableGraphBuildState, SHARED_CACHE_HEADROOM_MIB,
    SHARED_LLM_FALLBACK_TOTAL_MIB, SlabRange, TextureFootprint, UiVramPool, VRAM_PAGE_ALIGN,
    VRAM_REGION_ALIGN, VramAllocError, VramLayout, VramLayoutError, VramLayoutRequest,
    align_up_checked, decide_fence_poll, divide_parts, plan_first_prompt_chunk,
    plan_prefill_chunk_tokens, remaining_step_budget_ns, resolve_slab_slot_va,
    responsive_ui_vram_budget, shared_cache_limit_mib, shared_llm_budget_mib,
};

fn memory(counts: &[usize], classes: &[PartClass]) -> u64 {
    counts
        .iter()
        .zip(classes)
        .map(|(&n, class)| n as u64 * class.part_bytes as u64)
        .sum()
}

#[test]
fn a_smaller_budget_leaves_fewer_parts_in_each_class() {
    // 40 layers with 256 experts each, two sizes of an expert.
    let classes = [
        PartClass {
            parts: 34 * 256,
            part_bytes: 1_100_000,
        },
        PartClass {
            parts: 6 * 256,
            part_bytes: 1_400_000,
        },
    ];
    let mut before = vec![usize::MAX; 2];
    for mib in [5_873u64, 4_849, 3_825, 1_777] {
        let budget = mib << 20;
        let counts = divide_parts(budget, &classes);
        assert!(
            counts.iter().zip(&before).all(|(now, before)| now < before),
            "{mib} MiB: {counts:?}"
        );
        let used = memory(&counts, &classes);
        assert!(
            used <= budget && budget - used < 1_100_000,
            "{mib} MiB: {used}"
        );
        // Both classes hold the same share of their experts.
        let share = |i: usize| counts[i] as f64 / classes[i].parts as f64;
        assert!((share(0) - share(1)).abs() < 0.01, "{mib} MiB: {counts:?}");
        before = counts;
    }
}

#[test]
fn a_budget_never_gives_more_parts_than_there_are() {
    let classes = [
        PartClass {
            parts: 3,
            part_bytes: 100,
        },
        PartClass {
            parts: 5,
            part_bytes: 10,
        },
    ];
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

        assert_eq!(
            layout.gop_end % VRAM_REGION_ALIGN,
            0,
            "{name} gop_end alignment"
        );
        assert_eq!(layout.gop_scratch_base, layout.gop_end);
        assert_eq!(layout.gop_scratch_end % VRAM_REGION_ALIGN, 0);
        assert_eq!(layout.ui_pool_base, layout.gop_scratch_end);
        assert_eq!(layout.ui_pool_end % VRAM_REGION_ALIGN, 0);
        assert_eq!(layout.pt_vram_base, layout.ui_pool_end);
        assert_eq!(
            layout.pt_vram_limit,
            layout.pt_vram_base + DEFAULT_PT_VRAM_BYTES
        );
        assert_eq!(layout.vram_alloc_base, layout.pt_vram_limit);
        assert!(layout.vram_alloc_base < layout.vram_alloc_limit);
        assert!(layout.gop_end >= layout.fb_bytes);
        assert!(layout.gop_scratch_bytes() >= layout.fb_bytes);

        // Fixed UI range covers GOP + scratch + persistent UI pool, never page tables.
        assert!(layout.covers_fixed_ui_range(0, layout.fb_bytes));
        assert!(layout.covers_fixed_ui_range(layout.gop_scratch_base, layout.gop_scratch_bytes()));
        assert!(layout.covers_fixed_ui_range(layout.ui_pool_base, layout.ui_pool_bytes()));
        assert!(!layout.covers_fixed_ui_range(layout.pt_vram_base, VRAM_PAGE_ALIGN));
        assert!(
            !layout
                .covers_fixed_ui_range(layout.pt_vram_base - VRAM_PAGE_ALIGN, VRAM_PAGE_ALIGN * 2)
        );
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
    assert_eq!(
        shared_llm_budget_mib(0, 0),
        shared_llm_budget_mib(SHARED_LLM_FALLBACK_TOTAL_MIB, 0)
    );
    // Smaller 4 GiB card clamps cleanly and never underflows.
    assert_eq!(shared_llm_budget_mib(4096, 0), 2816);
    assert_eq!(shared_llm_budget_mib(4096, 2), 1024);
    assert_eq!(shared_llm_budget_mib(512, 2), 512);

    // Cache limit subtracts fixed base VRAM + headroom and respects a stricter manual cap.
    assert_eq!(
        shared_cache_limit_mib(8192, 0, 3050, SHARED_CACHE_HEADROOM_MIB, None),
        3606
    );
    assert_eq!(
        shared_cache_limit_mib(8192, 1, 3050, SHARED_CACHE_HEADROOM_MIB, None),
        2326
    );
    assert_eq!(
        shared_cache_limit_mib(8192, 2, 3050, SHARED_CACHE_HEADROOM_MIB, None),
        1814
    );
    assert_eq!(
        shared_cache_limit_mib(8192, 0, 3050, SHARED_CACHE_HEADROOM_MIB, Some(1024)),
        1024
    );
    // Tight VRAM yields 0 MiB (explicit MaxMib(0) eviction, never sentinel "unlimited").
    assert_eq!(
        shared_cache_limit_mib(4096, 2, 2000, SHARED_CACHE_HEADROOM_MIB, None),
        0
    );
    assert_eq!(CacheLimit::from_config_mib(0), CacheLimit::All);
    assert_eq!(CacheLimit::from_config_mib(512), CacheLimit::MaxMib(512));
}

#[test]
fn resolve_slab_slot_va_handles_partial_slab_growth_without_oob() {
    // Slab 0 allocated 150 slots under Venus pressure, then Slab 1 grew by 200 more slots
    // after apps closed. A naive `slot / 200` would address slot 150 past the end of Slab 0!
    let stride = 1_100_000usize;
    let slabs = [
        SlabRange {
            va: 0x26_0000_0000,
            slot_start: 0,
            slot_count: 150,
        },
        SlabRange {
            va: 0x26_2000_0000,
            slot_start: 150,
            slot_count: 200,
        },
    ];
    assert_eq!(
        resolve_slab_slot_va(&slabs, stride, 0),
        Some(0x26_0000_0000)
    );
    assert_eq!(
        resolve_slab_slot_va(&slabs, stride, 149),
        Some(0x26_0000_0000 + 149 * stride as u64)
    );
    assert_eq!(
        resolve_slab_slot_va(&slabs, stride, 150),
        Some(0x26_2000_0000)
    );
    assert_eq!(
        resolve_slab_slot_va(&slabs, stride, 349),
        Some(0x26_2000_0000 + 199 * stride as u64)
    );
    assert_eq!(resolve_slab_slot_va(&slabs, stride, 350), None);
    assert_eq!(resolve_slab_slot_va(&[], stride, 0), None);
}

#[test]
fn responsive_ui_vram_budget_scales_with_resolution_displays_and_gpu_size() {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    // 8 GiB RTX-class GPU: 1080p single-display vs 1440p vs 4K single vs 4K dual-display.
    let b_8g_1080 = responsive_ui_vram_budget(8 * GIB, 1920, 1080, 1, 0);
    let b_8g_1440 = responsive_ui_vram_budget(8 * GIB, 2560, 1440, 1, 0);
    let b_8g_4k_1 = responsive_ui_vram_budget(8 * GIB, 3840, 2160, 1, 0);
    let b_8g_4k_2 = responsive_ui_vram_budget(8 * GIB, 3840, 2160, 2, 0);
    let b_8g_1080_v2 = responsive_ui_vram_budget(8 * GIB, 1920, 1080, 1, 2);

    assert_eq!(b_8g_1080.buffers_per_display, 3);
    assert!(
        (64 * MIB..=96 * MIB).contains(&b_8g_1080.ui_reserve_bytes),
        "expected 64..=96 MiB on 8 GiB 1080p, got {} MiB",
        b_8g_1080.ui_reserve_mib()
    );
    assert!(
        (64 * MIB..=96 * MIB).contains(&b_8g_1440.ui_reserve_bytes),
        "expected 64..=96 MiB on 8 GiB 1440p, got {} MiB",
        b_8g_1440.ui_reserve_mib()
    );
    assert!(b_8g_1080.ui_reserve_bytes < b_8g_1440.ui_reserve_bytes);
    assert!(b_8g_1440.ui_reserve_bytes < b_8g_4k_1.ui_reserve_bytes);
    assert!(b_8g_4k_1.ui_reserve_bytes < b_8g_4k_2.ui_reserve_bytes);
    assert!(b_8g_1080_v2.ui_reserve_bytes > b_8g_1080.ui_reserve_bytes);
    assert!(b_8g_1080_v2.model_budget_bytes < b_8g_1080.model_budget_bytes);

    // 4 GiB and 2 GiB GPUs: proportionally bounded so models still fit cleanly.
    let b_4g_1080 = responsive_ui_vram_budget(4 * GIB, 1920, 1080, 1, 0);
    let b_4g_4k_2 = responsive_ui_vram_budget(4 * GIB, 3840, 2160, 2, 0);
    let b_2g_1080 = responsive_ui_vram_budget(2 * GIB, 1920, 1080, 1, 0);
    let b_2g_4k_2 = responsive_ui_vram_budget(2 * GIB, 3840, 2160, 2, 0);

    assert_eq!(b_2g_1080.buffers_per_display, 2);
    assert_eq!(b_4g_1080.buffers_per_display, 3);
    assert!(b_2g_1080.ui_reserve_bytes <= b_4g_1080.ui_reserve_bytes);
    assert!(b_4g_1080.ui_reserve_bytes <= b_8g_1080.ui_reserve_bytes);
    assert!(b_2g_4k_2.ui_reserve_bytes < b_8g_4k_2.ui_reserve_bytes);
    assert!(b_2g_4k_2.ui_reserve_bytes <= (2 * GIB) / 8);
    assert!(b_4g_4k_2.ui_reserve_bytes <= (4 * GIB) / 8);
    // Small GPUs retain >85% of VRAM for models/KV even on dual 4K!
    assert!(b_2g_4k_2.model_budget_bytes >= 1700 * MIB);
    assert!(b_4g_4k_2.model_budget_bytes >= 3600 * MIB);

    // Exact partition invariant and non-underflowing KV remainder across all configurations.
    for b in [
        b_8g_1080,
        b_8g_1440,
        b_8g_4k_1,
        b_8g_4k_2,
        b_8g_1080_v2,
        b_4g_1080,
        b_4g_4k_2,
        b_2g_1080,
        b_2g_4k_2,
        responsive_ui_vram_budget(0, 0, 0, 0, 0),
        responsive_ui_vram_budget(64 * MIB, 3840, 2160, 4, 4),
    ] {
        assert_eq!(
            b.ui_reserve_bytes,
            b.scanout_bytes + b.scratch_bytes + b.window_pool_bytes
        );
        assert_eq!(
            b.ui_reserve_bytes + b.runtime_overhead_bytes + b.model_budget_bytes,
            b.total_vram_bytes
        );
        assert!(b.kv_budget_bytes <= b.model_budget_bytes);
        // Oversized model weights must saturate KV remainder to 0 without starving UI reserve.
        assert_eq!(b.remaining_kv_budget_bytes(b.total_vram_bytes, 64 * MIB), 0);
        let half = b.model_budget_bytes / 2;
        assert_eq!(
            b.remaining_kv_budget_bytes(half, 0),
            b.model_budget_bytes - half
        );
    }
}

#[test]
fn prefill_chunk_planner_enforces_frame_deadline_when_compositor_active_and_full_batch_when_idle() {
    // Active compositor with 8 ms deadline: clamps batch to stay within deadline.
    let c_2ms = plan_prefill_chunk_tokens(ACTIVE_COMPOSITOR_DEADLINE_US, 2.0, 8, true);
    assert_eq!(c_2ms.chunk_tokens, 4);
    assert_eq!(c_2ms.effective_deadline_us, 8_000);
    assert!(c_2ms.estimated_chunk_us <= 8_000);
    assert!(c_2ms.clamped_for_compositor);
    assert!(c_2ms.yield_after_chunk);

    let c_3_5ms = plan_prefill_chunk_tokens(ACTIVE_COMPOSITOR_DEADLINE_US, 3.5, 8, true);
    assert_eq!(c_3_5ms.chunk_tokens, 2);
    assert!(c_3_5ms.estimated_chunk_us <= 8_000);
    assert!(c_3_5ms.clamped_for_compositor);

    // Slow model (> deadline per token): still guarantees 1 token forward progress then yields.
    let c_slow = plan_prefill_chunk_tokens(ACTIVE_COMPOSITOR_DEADLINE_US, 15.0, 8, true);
    assert_eq!(c_slow.chunk_tokens, 1);
    assert!(c_slow.clamped_for_compositor);
    assert!(c_slow.yield_after_chunk);

    // Fast model fitting entire batch inside 8 ms deadline: uses full batch without clamping.
    let c_fast = plan_prefill_chunk_tokens(ACTIVE_COMPOSITOR_DEADLINE_US, 0.5, 8, true);
    assert_eq!(c_fast.chunk_tokens, 8);
    assert!(!c_fast.clamped_for_compositor);
    assert!(c_fast.estimated_chunk_us <= 8_000);

    // Idle desktop: allows full batch even for slower models while keeping boundary yield enabled.
    let c_idle = plan_prefill_chunk_tokens(0, 15.0, 8, false);
    assert_eq!(c_idle.chunk_tokens, 8);
    assert_eq!(c_idle.effective_deadline_us, IDLE_COMPOSITOR_DEADLINE_US);
    assert!(!c_idle.clamped_for_compositor);
    assert!(c_idle.yield_after_chunk);

    // Cold-start / unmeasured / NaN timing uses conservative estimate instead of stalling UI.
    let c_cold = plan_prefill_chunk_tokens(0, 0.0, 8, true);
    assert_eq!(c_cold.chunk_tokens, 2);
    assert!(c_cold.clamped_for_compositor);
    let c_nan = plan_prefill_chunk_tokens(0, f32::NAN, 8, true);
    assert_eq!(c_nan.chunk_tokens, 2);

    // Zero batch returns zero tokens cleanly.
    let c_zero = plan_prefill_chunk_tokens(ACTIVE_COMPOSITOR_DEADLINE_US, 2.0, 0, true);
    assert_eq!(c_zero.chunk_tokens, 0);
    assert!(!c_zero.yield_after_chunk);
}

#[test]
fn resumable_batch_state_bounds_cold_layer_ticks_and_protects_partial_commit_abort() {
    // 1. Cold 40-layer Q4_K_M prefill (~4 ms/layer) under 8 ms budget yields every ~2 layers
    //    and defers VRAM reconciliation until completion.
    let mut cold = ResumableBatchState::new(40, true);
    assert_eq!(cold.phase(), ResumableBatchPhase::PrepareGraph);
    assert!(cold.is_in_flight());
    assert!(!cold.can_reconcile_vram());

    cold.finish_prepare();
    assert_eq!(
        cold.phase(),
        ResumableBatchPhase::Layers {
            next_layer: 0,
            total_layers: 40,
        }
    );
    // First layer probes timing conservatively with window=1.
    assert_eq!(cold.next_layer_window(8_000_000, 8), 1);

    let mut ticks = 0u32;
    let mut max_tick_ns = 0u64;
    while cold.is_in_flight() {
        ticks += 1;
        let mut tick_ns = 0u64;
        loop {
            match cold.phase() {
                ResumableBatchPhase::PrepareGraph => unreachable!(),
                ResumableBatchPhase::Layers { .. } => {
                    let win = cold.next_layer_window(8_000_000, 8);
                    assert_eq!(
                        win, 1,
                        "slow 4 ms layers must keep window=1 under 8 ms budget"
                    );
                    let dur = win as u64 * 4_000_000;
                    tick_ns += dur;
                    cold.record_layers_done(win, dur);
                    if cold.should_yield_after_unit(tick_ns, 8_000_000) {
                        break;
                    }
                }
                ResumableBatchPhase::Tail => {
                    tick_ns += 500_000;
                    cold.finish_tail();
                    break;
                }
                ResumableBatchPhase::Done => break,
            }
        }
        max_tick_ns = max_tick_ns.max(tick_ns);
    }
    assert!(
        ticks >= 20,
        "cold 160 ms batch must yield across >=20 Core 0 ticks, got {ticks}"
    );
    assert!(
        max_tick_ns <= 12_000_000,
        "no tick may stall past 12 ms, got {max_tick_ns} ns"
    );
    assert!(cold.yields() >= 19);
    assert!(cold.can_reconcile_vram());

    // 2. Warm fast layers (~0.25 ms/layer) automatically expand to window=8 and finish in 1 tick.
    let mut warm = ResumableBatchState::new(40, true);
    warm.finish_prepare();
    warm.record_layers_done(1, 250_000);
    assert_eq!(warm.next_layer_window(8_000_000, 8), 8);
    // Synchronous mode (`u64::MAX`) patches all remaining layers in a single window.
    assert_eq!(warm.next_layer_window(u64::MAX, 48), 39);

    // 3. Abort invariants:
    //    - Commit batch aborted during PrepareGraph (0 layers run): no GPU reset needed.
    let mut abort_prep = ResumableBatchState::new(40, true);
    let o_prep = abort_prep.abort();
    assert!(!o_prep.requires_gpu_state_reset);
    assert_eq!(o_prep.completed_layers, 0);
    assert!(abort_prep.can_reconcile_vram());

    //    - Commit batch aborted after Layer 3 mutated recurrent state: MUST reset GPU state.
    let mut abort_mid = ResumableBatchState::new(40, true);
    abort_mid.finish_prepare();
    abort_mid.record_layers_done(3, 9_000_000);
    let o_mid = abort_mid.abort();
    assert!(o_mid.requires_gpu_state_reset);
    assert_eq!(o_mid.completed_layers, 3);
    assert!(abort_mid.can_reconcile_vram());

    //    - Read-only speculative verify batch (`commit == false`) aborted mid-flight: NO reset!
    let mut abort_spec = ResumableBatchState::new(40, false);
    abort_spec.finish_prepare();
    abort_spec.record_layers_done(12, 24_000_000);
    let o_spec = abort_spec.abort();
    assert!(!o_spec.requires_gpu_state_reset);
    assert_eq!(o_spec.completed_layers, 12);
}

#[test]
fn chunked_gpu_state_reset_bounds_core0_ticks_across_primary_and_drafter_slabs() {
    // Model 64 MiB primary recurrent state + 10 MiB DFlash2 KV ring zeroed in 4 MiB chunks
    // (~2 ms/chunk) under an 8 ms Core 0 frame budget.
    let primary = 64usize << 20;
    let drafter = 10usize << 20;
    let mut reset = GpuStateResetState::new(primary, drafter, GPU_STATE_RESET_CHUNK_BYTES);
    assert_eq!(reset.phase(), GpuStateResetPhase::FlushPending);
    assert!(!reset.is_done());
    assert!(reset.next_zero_slice().is_none());

    reset.finish_flush();
    assert_eq!(
        reset.phase(),
        GpuStateResetPhase::ZeroPrimary {
            off: 0,
            total: primary,
        }
    );

    let mut primary_zeroed = 0usize;
    let mut drafter_zeroed = 0usize;
    let mut ticks = 0u32;
    let mut max_tick_ns = 0u64;
    while !reset.is_done() {
        ticks += 1;
        let mut tick_ns = 0u64;
        while let Some(slice) = reset.next_zero_slice() {
            assert!(slice.len > 0 && slice.len <= GPU_STATE_RESET_CHUNK_BYTES);
            if slice.is_drafter {
                assert_eq!(slice.offset, drafter_zeroed);
                drafter_zeroed += slice.len;
            } else {
                assert_eq!(slice.offset, primary_zeroed);
                primary_zeroed += slice.len;
            }
            reset.advance_zero(slice.len);
            tick_ns += 2_000_000; // 2 ms per 4 MiB staging DMA
            if reset.should_yield_after_chunk(tick_ns, 8_000_000) {
                break;
            }
        }
        max_tick_ns = max_tick_ns.max(tick_ns);
    }

    assert_eq!(primary_zeroed, primary);
    assert_eq!(drafter_zeroed, drafter);
    assert!(
        ticks >= 5,
        "74 MiB reset at 2 ms/4 MiB must span >= 5 ticks, got {ticks}"
    );
    assert!(
        max_tick_ns <= 8_000_000,
        "no reset tick may exceed 8 ms, got {max_tick_ns}"
    );
    assert!(reset.yields() >= 4);

    // Model without drafter (`drafter_bytes == 0`) skips ZeroDrafter directly to Done.
    let mut no_df = GpuStateResetState::new(6usize << 20, 0, GPU_STATE_RESET_CHUNK_BYTES);
    no_df.finish_flush();
    let s1 = no_df.next_zero_slice().unwrap();
    assert!(!s1.is_drafter && s1.offset == 0 && s1.len == 4 << 20);
    no_df.advance_zero(s1.len);
    let s2 = no_df.next_zero_slice().unwrap();
    assert!(!s2.is_drafter && s2.offset == 4 << 20 && s2.len == 2 << 20);
    no_df.advance_zero(s2.len);
    assert!(no_df.is_done());

    // Empty slabs finish immediately after flush.
    let mut empty = GpuStateResetState::new(0, 0, 0);
    empty.finish_flush();
    assert!(empty.is_done());
}

#[test]
fn cold_hybrid_first_prompt_chunk_clamps_until_live_timing_recorded() {
    // Cold unmeasured hybrid MoE model MUST clamp to <= 2 tokens even before any compositor
    // activity has been recorded, avoiding an 8-token cold-expert miss stall on Turn 1.
    let cold_idle = plan_first_prompt_chunk(8_000, 0.0, 8, false, true);
    assert_eq!(cold_idle.chunk_tokens, COLD_HYBRID_FIRST_CHUNK_MAX_TOKENS);
    assert!(cold_idle.yield_after_chunk);

    let cold_active = plan_first_prompt_chunk(8_000, 0.0, 8, true, true);
    assert_eq!(cold_active.chunk_tokens, COLD_HYBRID_FIRST_CHUNK_MAX_TOKENS);
    assert!(cold_active.yield_after_chunk);

    // A 1-token prompt tail stays 1 token.
    let cold_single = plan_first_prompt_chunk(8_000, 0.0, 1, true, true);
    assert_eq!(cold_single.chunk_tokens, 1);

    // Dense non-hybrid GPU model keeps full batching when compositor is idle.
    let dense_idle = plan_first_prompt_chunk(8_000, 0.0, 8, false, false);
    assert_eq!(dense_idle.chunk_tokens, 8);
    assert!(!dense_idle.clamped_for_compositor);

    // Once real per-token timing is measured on hybrid MoE, chunks scale from live latency.
    let warm_fast = plan_first_prompt_chunk(8_000, 1.0, 8, true, true);
    assert_eq!(warm_fast.chunk_tokens, 8);
    let warm_slow = plan_first_prompt_chunk(8_000, 4.0, 8, true, true);
    assert_eq!(warm_slow.chunk_tokens, 2);
}

#[test]
fn resumable_graph_build_slices_layers_and_dma_within_frame_budget() {
    let mut gb = ResumableGraphBuildState::new(40);
    assert_eq!(
        gb.phase(),
        GraphBuildPhase::Layers {
            next_layer: 0,
            total_layers: 40,
        }
    );
    assert!(!gb.is_done());
    // Cold unmeasured build starts conservatively at <= 4 layers per slice.
    assert_eq!(gb.next_layer_chunk(8_000_000, 8), 4);
    assert_eq!(gb.next_layer_chunk(u64::MAX, 8), 8);
    assert_eq!(gb.next_layer_chunk(u64::MAX, 48), 40);

    let mut ticks = 0u32;
    let mut max_tick_ns = 0u64;
    while !gb.is_done() {
        ticks += 1;
        let mut tick_ns = 0u64;
        loop {
            match gb.phase() {
                GraphBuildPhase::Layers {
                    next_layer,
                    total_layers,
                } => {
                    let rem = remaining_step_budget_ns(tick_ns, 8_000_000);
                    let chunk = gb.next_layer_chunk(rem, 8);
                    let take = chunk.min(total_layers - next_layer);
                    assert!(take > 0);
                    let slice_ns = (take as u64) * 1_500_000; // 1.5 ms/layer
                    tick_ns += slice_ns;
                    gb.record_layers_done(take, slice_ns);
                    if gb.should_yield(tick_ns, 8_000_000) {
                        break;
                    }
                }
                GraphBuildPhase::Tail => {
                    tick_ns += 1_000_000;
                    gb.finish_tail_submit_dma();
                    if gb.should_yield(tick_ns, 8_000_000) {
                        break;
                    }
                }
                GraphBuildPhase::DmaWait => {
                    tick_ns += 500_000;
                    gb.finish_dma();
                    break;
                }
                GraphBuildPhase::Done => break,
            }
        }
        max_tick_ns = max_tick_ns.max(tick_ns);
    }

    assert!(gb.is_done());
    assert!(
        ticks >= 8,
        "40-layer 60 ms build must span >= 8 ticks, got {ticks}"
    );
    assert!(
        max_tick_ns <= 8_000_000,
        "no graph-build tick may exceed 8 ms, got {max_tick_ns}"
    );
    assert!(gb.yields() >= 7);

    // Zero-layer graph transitions straight to Tail -> DmaWait -> Done.
    let mut empty = ResumableGraphBuildState::new(0);
    assert_eq!(empty.phase(), GraphBuildPhase::Tail);
    empty.finish_tail_submit_dma();
    assert_eq!(empty.phase(), GraphBuildPhase::DmaWait);
    empty.finish_dma();
    assert!(empty.is_done());
}

#[test]
fn fence_poll_decision_and_remaining_budget_bound_pass_work() {
    assert_eq!(
        decide_fence_poll(0, 8_000_000),
        FencePollDecision::ContinueSpin
    );
    assert_eq!(
        decide_fence_poll(7_999_999, 8_000_000),
        FencePollDecision::ContinueSpin
    );
    assert_eq!(
        decide_fence_poll(8_000_000, 8_000_000),
        FencePollDecision::YieldPending
    );
    assert_eq!(
        decide_fence_poll(12_000_000, 8_000_000),
        FencePollDecision::YieldPending
    );
    assert_eq!(
        decide_fence_poll(500_000_000, u64::MAX),
        FencePollDecision::ContinueSpin
    );

    assert_eq!(remaining_step_budget_ns(0, 8_000_000), 8_000_000);
    assert_eq!(remaining_step_budget_ns(3_000_000, 8_000_000), 5_000_000);
    assert_eq!(remaining_step_budget_ns(8_000_000, 8_000_000), 0);
    assert_eq!(remaining_step_budget_ns(99_000_000, 8_000_000), 0);
    assert_eq!(remaining_step_budget_ns(99_000_000, u64::MAX), u64::MAX);
}
