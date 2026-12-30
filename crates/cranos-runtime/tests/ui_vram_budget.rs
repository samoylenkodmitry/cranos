#![forbid(unsafe_code)]

use cranos_runtime::gpu_audio_session_hotpath::{
    VramArbiterStatusView, write_vram_arbiter_status_json_into,
};
use cranos_runtime::vram_layout::{
    ACTIVE_COMPOSITOR_DEADLINE_US, DEFAULT_PT_VRAM_BYTES, IDLE_COMPOSITOR_DEADLINE_US,
    KvBudgetError, KvCacheSizingRequest, ResumableBatchPhase, ResumableBatchState,
    VRAM_ZERO_BATCH_COPIES, VRAM_ZERO_SEED_BYTES, VramBudgetDetailView, VramLayout,
    VramLayoutRequest, append_vram_budget_detail_json_into, fill_vram_seed_copies,
    plan_prefill_chunk_tokens, plan_remainder_kv_cache, responsive_ui_vram_budget,
    run_vram_budget_selftest, write_vram_budget_selftest_json_into,
};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

#[test]
fn scanout_resolution_and_vram_tier_scaling_replaces_legacy_8mib_reserve() {
    let b_1080 = responsive_ui_vram_budget(8 * GIB, 1920, 1080, 1, 0);
    let b_1440 = responsive_ui_vram_budget(8 * GIB, 2560, 1440, 1, 0);
    let b_1080_v2 = responsive_ui_vram_budget(8 * GIB, 1920, 1080, 1, 2);
    let b_4k_1 = responsive_ui_vram_budget(8 * GIB, 3840, 2160, 1, 0);
    let b_4k_2 = responsive_ui_vram_budget(8 * GIB, 3840, 2160, 2, 0);
    let b_2g_4k_2 = responsive_ui_vram_budget(2 * GIB, 3840, 2160, 2, 0);
    let b_4g_4k_2 = responsive_ui_vram_budget(4 * GIB, 3840, 2160, 2, 0);

    // Explicitly far above the legacy 8.09 MiB spare GOP slice; ~96 MiB on 8 GiB VRAM.
    assert_eq!(b_1080.ui_reserve_mib(), 64);
    assert_eq!(b_1440.ui_reserve_mib(), 92);
    assert_eq!(b_1080_v2.ui_reserve_mib(), 96);
    assert_eq!(b_4k_1.ui_reserve_mib(), 160);
    assert_eq!(b_4k_2.ui_reserve_mib(), 286);

    // Small GPUs clamp UI reserve to <= 12.5% while preserving scanout and >85% model capacity.
    assert!(b_2g_4k_2.ui_reserve_bytes <= (2 * GIB) / 8);
    assert!(b_4g_4k_2.ui_reserve_bytes <= (4 * GIB) / 8);
    assert!(b_2g_4k_2.model_budget_bytes >= 1700 * MIB);
    assert!(b_4g_4k_2.model_budget_bytes >= 3600 * MIB);

    // Dynamic Vulkan slab replaces fixed 4 MiB / 8.09 MiB GOP reserve constant.
    assert_eq!(b_1080.vulkan_slab_bytes(32 * MIB), 8 * MIB);
    assert_eq!(b_4k_2.vulkan_slab_bytes(128 * MIB), 16 * MIB);
    assert_eq!(b_2g_4k_2.vulkan_slab_bytes(8 * MIB), 4 * MIB);

    // VramLayout reserves non-overlapping GOP + scratch + persistent UI pool strictly before page tables.
    for (w, h, b) in [
        (1920u32, 1080u32, b_1080),
        (2560, 1440, b_1440),
        (3840, 2160, b_4k_1),
    ] {
        let layout = VramLayout::compute(VramLayoutRequest {
            fb_off: 4096,
            pitch_bytes: u64::from(w) * 4,
            scanout_rows: u64::from(h),
            total_vram_bytes: 8 * GIB,
            pt_bytes: DEFAULT_PT_VRAM_BYTES,
            min_ui_pool_bytes: b.ui_pool_min_bytes(),
            swap_slots: b.buffers_per_display,
            swap_include_block_linear: true,
        })
        .expect("layout must succeed on 8 GiB VRAM");
        assert!(layout.gop_end <= layout.gop_scratch_base);
        assert!(layout.gop_scratch_end <= layout.ui_pool_base);
        assert!(layout.ui_pool_end <= layout.pt_vram_base);
        assert!(layout.pt_vram_limit <= layout.vram_alloc_base);
        assert!(layout.ui_pool_bytes() >= b.ui_pool_min_bytes());
    }
}

#[test]
fn remainder_kv_cache_sizer_shrinks_cleanly_and_never_encroaches_on_ui_vram() {
    let b_1440 = responsive_ui_vram_budget(8 * GIB, 2560, 1440, 1, 0);
    let b_4k = responsive_ui_vram_budget(8 * GIB, 3840, 2160, 1, 0);
    let kv_stride = 128 * 1024u64; // 128 KiB/token (32L * 2 * 1024 * f16)

    // 1. Plenty of remainder -> preserves full requested 4096 context without shrinking.
    let full = plan_remainder_kv_cache(KvCacheSizingRequest {
        budget: b_1440,
        live_free_vram_bytes: b_1440.model_budget_bytes,
        weights_bytes: 4 * GIB,
        runtime_scratch_bytes: 128 * MIB,
        headroom_bytes: 32 * MIB,
        kv_bytes_per_token: kv_stride,
        pool_bytes_per_group: 0,
        layer_align_overhead_bytes: 16 * 1024,
        requested_max_seq: 4096,
        min_seq: 256,
        align_tokens: 64,
    })
    .expect("full context must fit");
    assert_eq!(full.effective_max_seq, 4096);
    assert!(!full.shrunk_from_requested);
    assert!(full.kv_bytes <= full.remainder_bytes);
    assert_eq!(full.ui_reserve_bytes, b_1440.ui_reserve_bytes);

    // 2. Tight remainder on 4K display (even if caller passes live_free == total_vram > model_budget!):
    //    usable VRAM is strictly capped at budget.model_budget_bytes so UI reserve is untouchable,
    //    and KV context shrinks deterministically to an aligned multiple of 64 tokens.
    let tight = plan_remainder_kv_cache(KvCacheSizingRequest {
        budget: b_4k,
        live_free_vram_bytes: b_4k.total_vram_bytes,
        weights_bytes: b_4k.model_budget_bytes - 320 * MIB,
        runtime_scratch_bytes: 96 * MIB,
        headroom_bytes: 32 * MIB,
        kv_bytes_per_token: kv_stride,
        pool_bytes_per_group: 0,
        layer_align_overhead_bytes: 16 * 1024,
        requested_max_seq: 4096,
        min_seq: 256,
        align_tokens: 64,
    })
    .expect("tight remainder must shrink cleanly instead of failing or eating UI VRAM");
    assert!(tight.shrunk_from_requested);
    assert_eq!(tight.usable_model_vram_bytes, b_4k.model_budget_bytes);
    assert_eq!(tight.ui_reserve_bytes, b_4k.ui_reserve_bytes);
    assert_eq!(tight.remainder_bytes, 192 * MIB);
    assert!(tight.effective_max_seq >= 256 && tight.effective_max_seq < 4096);
    assert_eq!(tight.effective_max_seq % 64, 0);
    assert!(tight.kv_bytes <= tight.remainder_bytes);

    // 3. Qwen4 sparse pool-aligned remainder sizing (kpool = 64).
    let q4 = plan_remainder_kv_cache(KvCacheSizingRequest {
        budget: b_4k,
        live_free_vram_bytes: b_4k.model_budget_bytes,
        weights_bytes: b_4k.model_budget_bytes - 192 * MIB,
        runtime_scratch_bytes: 120 * MIB,
        headroom_bytes: 32 * MIB,
        kv_bytes_per_token: 10 * 2 * 1024, // 10 attn layers * 2 * 512 * f16
        pool_bytes_per_group: 10 * 256,
        layer_align_overhead_bytes: 0,
        requested_max_seq: 4096,
        min_seq: 256,
        align_tokens: 64,
    })
    .expect("qwen4 remainder sizing must align cleanly to kpool");
    assert!(q4.shrunk_from_requested);
    assert_eq!(q4.effective_max_seq % 64, 0);
    assert!(q4.kv_bytes <= q4.remainder_bytes);

    // 4. Oversized weights fail closed without ever encroaching on UI reserve.
    assert_eq!(
        plan_remainder_kv_cache(KvCacheSizingRequest {
            budget: b_4k,
            live_free_vram_bytes: b_4k.total_vram_bytes,
            weights_bytes: b_4k.model_budget_bytes + MIB,
            runtime_scratch_bytes: 64 * MIB,
            headroom_bytes: 32 * MIB,
            kv_bytes_per_token: kv_stride,
            pool_bytes_per_group: 0,
            layer_align_overhead_bytes: 0,
            requested_max_seq: 4096,
            min_seq: 256,
            align_tokens: 64,
        })
        .unwrap_err(),
        KvBudgetError::WeightsExceedModelBudget
    );

    // 5. Remainder too tiny for min_seq fails closed cleanly.
    assert_eq!(
        plan_remainder_kv_cache(KvCacheSizingRequest {
            budget: b_4k,
            live_free_vram_bytes: b_4k.model_budget_bytes,
            weights_bytes: b_4k.model_budget_bytes - 48 * MIB,
            runtime_scratch_bytes: 15 * MIB,
            headroom_bytes: 32 * MIB,
            kv_bytes_per_token: kv_stride,
            pool_bytes_per_group: 0,
            layer_align_overhead_bytes: 0,
            requested_max_seq: 4096,
            min_seq: 256,
            align_tokens: 64,
        })
        .unwrap_err(),
        KvBudgetError::InsufficientKvRemainder
    );
}

#[test]
fn deadline_chunked_dispatch_and_selftest_hit_compositor_frame_deadlines_with_zero_steady_allocs() {
    let live = responsive_ui_vram_budget(8 * GIB, 1920, 1080, 1, 0);
    let report = run_vram_budget_selftest(live, ACTIVE_COMPOSITOR_DEADLINE_US);
    assert!(report.ok, "selftest failed: {report:?}");
    assert_eq!(report.mib_8g_1080p, 64);
    assert_eq!(report.mib_8g_1440p, 92);
    assert_eq!(report.mib_8g_1080p_2venus, 96);
    assert_eq!(report.mib_8g_4k, 160);
    assert_eq!(report.mib_8g_dual_4k, 286);
    assert!(report.mib_2g_dual_4k <= 256);
    assert_eq!(report.kv_full_seq, 4096);
    assert!(report.kv_shrunk_seq >= 256 && report.kv_shrunk_seq < 4096);
    assert!(report.kv_overflow_rejected);
    assert!(report.chunk_active_tokens < report.chunk_idle_tokens);
    assert!(report.batch_yields >= 1);
    assert!(report.batch_max_tick_us <= ACTIVE_COMPOSITOR_DEADLINE_US + 5_000);

    // Verify zero heap allocations (fixed buffer capacity, 0 growth) across 5,000 steady-state
    // chunk planning, remainder KV planning, status JSON extension, and selftest formatting cycles.
    let mut status_buf = String::with_capacity(2048);
    let mut self_buf = String::with_capacity(512);
    let status_cap_before = status_buf.capacity();
    let self_cap_before = self_buf.capacity();

    let view = VramArbiterStatusView {
        mode: "llm_loaded",
        llm_loaded: true,
        gpu_attached: true,
        backend: "hybrid",
        startup_policy: "native_gsp",
        gpu_owner: "native_gsp",
        llm_compute_busy: false,
        scanout_width: live.scanout_width,
        scanout_height: live.scanout_height,
        display_count: live.display_count,
        ui_reserve_mib: live.ui_reserve_mib(),
        model_budget_mib: live.model_budget_mib(),
        kv_budget_mib: live.kv_budget_mib(),
        chunk_deadline_us: ACTIVE_COMPOSITOR_DEADLINE_US,
        compositor_active: true,
        measured_us_per_token: 2_500,
        chunks_planned: 120,
        chunks_clamped: 40,
        gop_end_kib: 10_240,
        gop_scratch_va: 0x10_2000_0000,
        gop_scratch_kib: 8_192,
        gop_scratch_used_kib: 0,
        ui_pool_kib: 49_152,
        ui_pool_live_kib: 8_192,
        ui_pool_pending_retire_kib: 0,
        ui_pool_free_kib: 40_960,
        ui_pool_fragments: 1,
        pt_vram_base_kib: 67_584,
        arena_base_kib: 100_352,
        opt_in_ui_pool_mib: 0,
        arena_ui_used_kib: 0,
        arena_free_mib: 4_096,
        yields_during_llm: 3,
    };
    let detail = VramBudgetDetailView {
        ui_scanout_mib: live.scanout_bytes >> 20,
        ui_scratch_mib: live.scratch_bytes >> 20,
        ui_window_pool_mib: live.window_pool_bytes >> 20,
        runtime_overhead_mib: live.runtime_overhead_bytes >> 20,
        vulkan_slab_mib: live.vulkan_slab_bytes(40 * MIB) >> 20,
        active_kv_max_seq: 4096,
        active_kv_allocated_mib: 512,
        active_kv_remainder_mib: 1024,
        active_kv_shrunk: false,
        chunk_yields: 25,
    };

    for i in 0..5_000u64 {
        let active = (i & 1) == 0;
        let plan = plan_prefill_chunk_tokens(
            if active {
                ACTIVE_COMPOSITOR_DEADLINE_US
            } else {
                IDLE_COMPOSITOR_DEADLINE_US
            },
            2.5,
            16,
            active,
        );
        if active {
            assert!(plan.chunk_tokens <= 3 && plan.clamped_for_compositor);
        } else {
            assert_eq!(plan.chunk_tokens, 16);
        }

        let mut batch = ResumableBatchState::new(8, true);
        batch.finish_prepare();
        while batch.is_in_flight() {
            match batch.phase() {
                ResumableBatchPhase::Layers { .. } => {
                    let w = batch.next_layer_window(8_000_000, 4);
                    batch.record_layers_done(w, (w as u64) * 1_500_000);
                }
                ResumableBatchPhase::Tail => batch.finish_tail(),
                _ => break,
            }
        }

        status_buf.clear();
        write_vram_arbiter_status_json_into(&mut status_buf, &view);
        append_vram_budget_detail_json_into(&mut status_buf, &detail);
        assert!(status_buf.contains("\"legacy_8mib_reserve_removed\":true"));
        assert!(status_buf.contains("\"ui_scanout_mib\":24"));

        write_vram_budget_selftest_json_into(&mut self_buf, &report);
        assert!(self_buf.starts_with("{\"ok\":true,"));
    }

    assert_eq!(
        status_buf.capacity(),
        status_cap_before,
        "status JSON extension must perform 0 reallocations in steady state"
    );
    assert_eq!(
        self_buf.capacity(),
        self_cap_before,
        "selftest JSON must perform 0 reallocations in steady state"
    );
}

#[test]
fn vram_seed_replication_covers_large_kv_slab_in_disjoint_batches() {
    let seed_va = 0x10_0000_0000u64;
    let total = 672 * (1 << 20);
    let seed = VRAM_ZERO_SEED_BYTES;
    let mut off = seed;
    let mut batches = 0usize;
    let mut copies = [(0u64, 0u64, 0usize); VRAM_ZERO_BATCH_COPIES];
    while off < total {
        let (count, advanced) = fill_vram_seed_copies(
            seed_va + off as u64,
            seed_va,
            seed,
            total - off,
            &mut copies,
        );
        assert!(count > 0 && count <= VRAM_ZERO_BATCH_COPIES);
        assert!(advanced > 0);
        let mut cursor = seed_va + off as u64;
        for &(dst, src, len) in &copies[..count] {
            assert_eq!(src, seed_va);
            assert_eq!(dst, cursor);
            assert!(dst >= seed_va + seed as u64);
            assert!(len > 0 && len <= seed);
            cursor += len as u64;
        }
        assert_eq!(cursor, seed_va + (off + advanced) as u64);
        off += advanced;
        batches += 1;
    }
    assert_eq!(off, total);
    assert_eq!(batches, 11);

    let (tail_count, tail_bytes) = fill_vram_seed_copies(
        seed_va + seed as u64,
        seed_va,
        seed,
        seed + 4096,
        &mut copies,
    );
    assert_eq!(tail_count, 2);
    assert_eq!(tail_bytes, seed + 4096);
    assert_eq!(copies[0], (seed_va + seed as u64, seed_va, seed));
    assert_eq!(copies[1], (seed_va + (2 * seed) as u64, seed_va, 4096));
    assert_eq!(
        fill_vram_seed_copies(seed_va, seed_va, 0, 4096, &mut copies),
        (0, 0)
    );
    assert_eq!(
        fill_vram_seed_copies(seed_va, seed_va, seed, 0, &mut copies),
        (0, 0)
    );
}
