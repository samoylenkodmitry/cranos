use cranos_runtime::expert_cache::{
    CacheBucketState, CacheLookup, CacheSlotEntry, ExpertCacheDirectory, ExpertResizeAction,
    ExpertSlabBackend, INVALID_CACHE_SLOT, MAX_CACHE_EXPERTS, MAX_CACHE_LAYERS,
    SHARED_CACHE_SLAB_BYTES,
};
use cranos_runtime::model_arena_reclaim::{
    CARD_VA_BASE, CARD_WINDOW_VA_BASE, SharedVaKind, SharedVaPartitionTracker,
};
use cranos_runtime::vram_layout::{
    CacheLimit, PartClass, SHARED_CACHE_HEADROOM_MIB, divide_parts, shared_cache_limit_mib,
};

struct MockSlabAlloc {
    va: SharedVaPartitionTracker,
    live_slabs: Vec<(u32, u64, u64)>,
    fail_drain: bool,
}

impl MockSlabAlloc {
    fn new() -> Self {
        Self {
            va: SharedVaPartitionTracker::new(),
            live_slabs: Vec::new(),
            fail_drain: false,
        }
    }

    fn alloc(&mut self, bytes: u64) -> Option<(u64, u32)> {
        let (id, va) = self.va.alloc(SharedVaKind::RwMemory, bytes)?;
        self.live_slabs.push((id, va, bytes));
        Some((va, id))
    }

    fn give(&mut self, id: u32) -> bool {
        let Some(pos) = self.live_slabs.iter().position(|&(sid, _, _)| sid == id) else {
            return false;
        };
        self.live_slabs.remove(pos);
        self.va.free(id)
    }

    fn contains_span(&self, addr: u64, len: u64) -> bool {
        self.live_slabs
            .iter()
            .any(|&(_, base, bytes)| addr >= base && addr + len <= base + bytes)
    }
}

impl ExpertSlabBackend for MockSlabAlloc {
    fn flush_and_drain(&mut self, _dir: &mut ExpertCacheDirectory) -> bool {
        !self.fail_drain
    }

    fn give_slab(&mut self, card_id: u32) -> bool {
        assert!(!self.fail_drain, "give_slab must not run when drain fails");
        self.give(card_id)
    }

    fn alloc_slab(&mut self, slab_bytes: u64) -> Option<(u64, u32)> {
        assert!(!self.fail_drain, "alloc_slab must not run when drain fails");
        self.alloc(slab_bytes)
    }
}

fn build_prewarmed_directory(
    alloc: &mut MockSlabAlloc,
    bucket_specs: &[(usize, Vec<usize>)],
    total_vram_mib: u64,
    base_vram_mib: u64,
    venus_clients: usize,
) -> ExpertCacheDirectory {
    let mut layer_bucket = [u8::MAX; MAX_CACHE_LAYERS];
    let mut buckets = Vec::new();
    for (bi, (stride, layers)) in bucket_specs.iter().enumerate() {
        for &il in layers {
            layer_bucket[il] = bi as u8;
        }
        buckets.push(CacheBucketState::new(*stride, layers.clone()));
    }

    let classes: Vec<PartClass> = buckets
        .iter()
        .map(|b| PartClass {
            parts: b.layers.len() * MAX_CACHE_EXPERTS,
            part_bytes: b.stride,
        })
        .collect();
    let solo_mib = shared_cache_limit_mib(
        total_vram_mib,
        0,
        base_vram_mib,
        SHARED_CACHE_HEADROOM_MIB,
        None,
    );
    let active_mib = shared_cache_limit_mib(
        total_vram_mib,
        venus_clients,
        base_vram_mib,
        SHARED_CACHE_HEADROOM_MIB,
        None,
    );
    let solo_counts = divide_parts(solo_mib << 20, &classes);
    let active_counts = divide_parts(active_mib << 20, &classes);

    for (bi, b) in buckets.iter_mut().enumerate() {
        b.slots_per_slab = ((SHARED_CACHE_SLAB_BYTES as usize) / b.stride).max(1);
        b.max_slots = solo_counts[bi];
        let want = active_counts[bi];
        let mut allocated = 0usize;
        while allocated < want {
            let chunk = (want - allocated).min(b.slots_per_slab);
            let raw = (chunk as u64) * (b.stride as u64);
            let slab_bytes = (raw + (2 << 20) - 1) & !((2 << 20) - 1);
            let (va, id) = alloc.alloc(slab_bytes).expect("mock slab alloc");
            b.push_slab(va, id, allocated, chunk);
            allocated += chunk;
        }
        b.slots = vec![CacheSlotEntry::EMPTY; allocated];
        b.in_use = allocated;
    }

    let mut dir = ExpertCacheDirectory::new(buckets, layer_bucket);
    for bi in 0..dir.buckets.len() {
        let n_slots = dir.buckets[bi].slots.len();
        let n_lay = dir.buckets[bi].layers.len();
        let mut eid = 0usize;
        let mut li = 0usize;
        for si in 0..n_slots {
            if eid >= MAX_CACHE_EXPERTS {
                break;
            }
            let il = dir.buckets[bi].layers[li];
            dir.bind_prewarmed(bi, si, il, eid);
            li += 1;
            if li >= n_lay {
                li = 0;
                eid += 1;
            }
        }
    }
    dir
}

#[test]
fn direct_client_budget_matches_solo_shrunk_to_client_budget() {
    // 40-layer Q2_K geometry on 8 GiB GPU matching ~3334 solo slots -> ~2150 client-1 slots.
    let stride = 1_133_568; // ~1.08 MiB per expert slot
    let specs = vec![(stride, (0..40).collect::<Vec<_>>())];
    let total_vram_mib = 8192;
    let base_vram_mib = 3059;

    for target_clients in [1usize, 2usize] {
        let mut direct_alloc = MockSlabAlloc::new();
        let mut direct = build_prewarmed_directory(
            &mut direct_alloc,
            &specs,
            total_vram_mib,
            base_vram_mib,
            target_clients,
        );
        direct.verify_invariants().expect("direct init invariants");

        let mut shrunk_alloc = MockSlabAlloc::new();
        let mut shrunk =
            build_prewarmed_directory(&mut shrunk_alloc, &specs, total_vram_mib, base_vram_mib, 0);
        let (solo_slots, _) = shrunk.active_totals();
        assert!(
            solo_slots > 3000,
            "expected >3000 solo slots, got {solo_slots}"
        );
        shrunk.verify_invariants().expect("solo init invariants");

        let target_mib = shared_cache_limit_mib(
            total_vram_mib,
            target_clients,
            base_vram_mib,
            SHARED_CACHE_HEADROOM_MIB,
            None,
        );
        let (shrunk_slots, shrunk_mib) =
            shrunk.set_limit_reclaim(CacheLimit::MaxMib(target_mib), &mut shrunk_alloc);
        shrunk.verify_invariants().expect("post-shrink invariants");

        let (direct_slots, direct_mib) = direct.active_totals();
        assert_eq!(shrunk_slots, direct_slots);
        assert_eq!(shrunk_mib, direct_mib);

        // Every (layer, eid) must have the EXACT SAME residency and slot index in both caches,
        // and every surviving slot's GPU VA must lie strictly inside a still-live RW slab.
        for il in 0..40 {
            for eid in 0..MAX_CACHE_EXPERTS {
                assert_eq!(
                    shrunk.slot_of[il][eid], direct.slot_of[il][eid],
                    "mismatch at layer={il} eid={eid} for clients={target_clients}"
                );
                let direct_hit = direct.lookup_va(il, eid, 1, |_| true);
                let shrunk_hit = shrunk.lookup_va(il, eid, 1, |_| true);
                assert_eq!(
                    matches!(direct_hit, CacheLookup::Hit { .. }),
                    matches!(shrunk_hit, CacheLookup::Hit { .. })
                );
                if let CacheLookup::Hit { bucket, base_va } = shrunk_hit {
                    assert_eq!(bucket, 0);
                    assert!(
                        base_va >= CARD_VA_BASE && base_va + (stride as u64) <= CARD_WINDOW_VA_BASE
                    );
                    assert!(
                        shrunk_alloc.contains_span(base_va, stride as u64),
                        "surviving slot VA {base_va:#x} points outside live VRAM slabs"
                    );
                }
            }
        }
    }
}

#[test]
fn multi_bucket_shrink_regrowth_and_failures_preserve_all_slot_invariants() {
    // Heterogeneous two-bucket layout (e.g. Q2_K body layers + Q4_K/Q6_K edge layers).
    let specs = vec![
        (1_133_568usize, (4..36).collect::<Vec<_>>()),
        (1_867_776usize, vec![0, 1, 2, 3, 36, 37, 38, 39]),
    ];
    let total_vram_mib = 8192;
    let base_vram_mib = 3059;

    let mut alloc = MockSlabAlloc::new();
    let mut dir = build_prewarmed_directory(&mut alloc, &specs, total_vram_mib, base_vram_mib, 0);
    dir.verify_invariants().expect("initial multi-bucket");
    let (solo_slots, _) = dir.active_totals();

    // Advance clock_hand deep into both buckets to verify shrink resets it safely.
    for b in &mut dir.buckets {
        b.clock_hand = b.in_use.saturating_sub(1);
    }

    // Shrink 0 -> 1 client -> 2 clients -> 0 MiB -> regrow 1 client -> regrow solo.
    for clients in [1usize, 2usize] {
        let cap = shared_cache_limit_mib(
            total_vram_mib,
            clients,
            base_vram_mib,
            SHARED_CACHE_HEADROOM_MIB,
            None,
        );
        dir.set_limit_reclaim(CacheLimit::MaxMib(cap), &mut alloc);
        dir.verify_invariants().expect("after multi-bucket shrink");
        for il in 0..40 {
            for eid in 0..MAX_CACHE_EXPERTS {
                if let CacheLookup::Hit { bucket, base_va } = dir.lookup_va(il, eid, 1, |_| true) {
                    let stride = dir.buckets[bucket].stride as u64;
                    assert!(alloc.contains_span(base_va, stride));
                }
            }
        }
    }

    // Drop all the way to 0 MiB: every slab must be returned cleanly and slot_of must be empty.
    let (zero_slots, zero_mib) = dir.set_limit_reclaim(CacheLimit::MaxMib(0), &mut alloc);
    assert_eq!((zero_slots, zero_mib), (0, 0));
    assert!(alloc.live_slabs.is_empty());
    dir.verify_invariants().expect("after zero shrink");
    for row in &dir.slot_of {
        for &slot in row {
            assert_eq!(slot, INVALID_CACHE_SLOT);
        }
    }

    // Regrow back to client-1, then solo, binding fresh experts into the regrown slabs.
    let cap1 = shared_cache_limit_mib(
        total_vram_mib,
        1,
        base_vram_mib,
        SHARED_CACHE_HEADROOM_MIB,
        None,
    );
    let (slots1, _) = dir.set_limit_reclaim(CacheLimit::MaxMib(cap1), &mut alloc);
    assert!(slots1 > 0);
    dir.bind_prewarmed(0, 0, 4, 17);
    dir.bind_prewarmed(1, 0, 0, 9);
    dir.verify_invariants()
        .expect("after partial regrowth + bind");

    let (regrown_slots, _) = dir.set_limit_reclaim(CacheLimit::All, &mut alloc);
    assert_eq!(regrown_slots, solo_slots);
    dir.verify_invariants().expect("after full solo regrowth");
    assert!(matches!(
        dir.lookup_va(4, 17, 1, |_| true),
        CacheLookup::Hit { .. }
    ));
    assert!(matches!(
        dir.lookup_va(0, 9, 1, |_| true),
        CacheLookup::Hit { .. }
    ));

    // Fail-closed test: if drain fails on shrink, slots past limit stay evicted while slabs stay pinned.
    let slabs_before_fail = alloc.live_slabs.len();
    alloc.fail_drain = true;
    let (held_slots, _) = dir.set_limit_reclaim(CacheLimit::MaxMib(cap1), &mut alloc);
    alloc.fail_drain = false;
    assert_eq!(held_slots, slots1);
    assert_eq!(alloc.live_slabs.len(), slabs_before_fail);
    dir.verify_invariants().expect("after failed drain shrink");
}

fn drive_stepped_resize(
    dir: &mut ExpertCacheDirectory,
    alloc: &mut MockSlabAlloc,
    limit: CacheLimit,
) -> ((usize, u64), usize) {
    let mut plan = dir.begin_resize(limit);
    let mut rpcs = 0usize;
    loop {
        match dir.next_resize_action(&mut plan) {
            ExpertResizeAction::DrainGpu => {
                rpcs += 1;
                let ok = !alloc.fail_drain;
                dir.finish_resize_drain(&mut plan, ok);
            }
            ExpertResizeAction::GiveSlab { bucket, card_id } => {
                rpcs += 1;
                let ok = alloc.give(card_id);
                dir.finish_resize_give(&mut plan, bucket, ok);
            }
            ExpertResizeAction::AllocSlab {
                bucket,
                slab_bytes,
                chunk_slots,
            } => {
                rpcs += 1;
                let res = alloc.alloc(slab_bytes);
                dir.finish_resize_alloc(&mut plan, bucket, chunk_slots, res);
            }
            ExpertResizeAction::Done => {
                assert!(plan.is_done());
                return (dir.active_totals(), rpcs);
            }
        }
    }
}

#[test]
fn stepped_resize_matches_sync_reclaim_across_shrink_regrow_and_failures() {
    let specs = vec![
        (1_133_568usize, (4..36).collect::<Vec<_>>()),
        (1_867_776usize, vec![0, 1, 2, 3, 36, 37, 38, 39]),
    ];
    let total_vram_mib = 8192;
    let base_vram_mib = 3059;

    let mut alloc_sync = MockSlabAlloc::new();
    let mut dir_sync =
        build_prewarmed_directory(&mut alloc_sync, &specs, total_vram_mib, base_vram_mib, 0);
    let mut alloc_step = MockSlabAlloc::new();
    let mut dir_step =
        build_prewarmed_directory(&mut alloc_step, &specs, total_vram_mib, base_vram_mib, 0);

    let limits = [
        CacheLimit::MaxMib(shared_cache_limit_mib(
            total_vram_mib,
            1,
            base_vram_mib,
            SHARED_CACHE_HEADROOM_MIB,
            None,
        )),
        CacheLimit::MaxMib(shared_cache_limit_mib(
            total_vram_mib,
            2,
            base_vram_mib,
            SHARED_CACHE_HEADROOM_MIB,
            None,
        )),
        CacheLimit::MaxMib(0),
        CacheLimit::MaxMib(shared_cache_limit_mib(
            total_vram_mib,
            1,
            base_vram_mib,
            SHARED_CACHE_HEADROOM_MIB,
            None,
        )),
        CacheLimit::All,
    ];

    for &lim in &limits {
        let sync_res = dir_sync.set_limit_reclaim(lim, &mut alloc_sync);
        let (step_res, rpcs) = drive_stepped_resize(&mut dir_step, &mut alloc_step, lim);
        assert!(rpcs >= 1, "expected >= 1 non-blocking step for {lim:?}");
        assert_eq!(
            step_res, sync_res,
            "stepped resize must match sync for {lim:?}"
        );
        assert_eq!(alloc_step.live_slabs.len(), alloc_sync.live_slabs.len());
        dir_step.verify_invariants().expect("stepped invariants");
        for b in 0..dir_step.buckets.len() {
            assert_eq!(dir_step.buckets[b].in_use, dir_sync.buckets[b].in_use);
            assert_eq!(
                dir_step.buckets[b].slabs.len(),
                dir_sync.buckets[b].slabs.len()
            );
        }
        for il in 0..40 {
            assert_eq!(dir_step.slot_of[il], dir_sync.slot_of[il]);
        }
    }

    // Failure recovery 1: drain fails on shrink -> slabs stay pinned, invariants hold.
    let cap1 = CacheLimit::MaxMib(shared_cache_limit_mib(
        total_vram_mib,
        1,
        base_vram_mib,
        SHARED_CACHE_HEADROOM_MIB,
        None,
    ));
    let slabs_before = alloc_step.live_slabs.len();
    alloc_step.fail_drain = true;
    let (_, _) = drive_stepped_resize(&mut dir_step, &mut alloc_step, cap1);
    alloc_step.fail_drain = false;
    assert_eq!(alloc_step.live_slabs.len(), slabs_before);
    dir_step
        .verify_invariants()
        .expect("after stepped drain failure");

    // Failure recovery 2: mid-shrink give_slab fails -> stop cleanly, no slab leaked.
    let mut plan = dir_step.begin_resize(CacheLimit::MaxMib(0));
    let mut failed_give = false;
    loop {
        match dir_step.next_resize_action(&mut plan) {
            ExpertResizeAction::DrainGpu => {
                dir_step.finish_resize_drain(&mut plan, true);
            }
            ExpertResizeAction::GiveSlab { bucket, card_id } => {
                if !failed_give {
                    failed_give = true;
                    dir_step.finish_resize_give(&mut plan, bucket, false);
                } else {
                    let ok = alloc_step.give(card_id);
                    dir_step.finish_resize_give(&mut plan, bucket, ok);
                }
            }
            ExpertResizeAction::AllocSlab { .. } => unreachable!(),
            ExpertResizeAction::Done => break,
        }
    }
    assert!(failed_give);
    assert!(!alloc_step.live_slabs.is_empty());
    dir_step
        .verify_invariants()
        .expect("after stepped give failure");

    // Failure recovery 3: alloc failure during grow stops cleanly with valid partial capacity.
    let mut plan_grow = dir_step.begin_resize(CacheLimit::All);
    let mut alloc_attempts = 0usize;
    loop {
        match dir_step.next_resize_action(&mut plan_grow) {
            ExpertResizeAction::AllocSlab {
                bucket,
                slab_bytes,
                chunk_slots,
            } => {
                alloc_attempts += 1;
                if alloc_attempts == 1 {
                    let res = alloc_step.alloc(slab_bytes);
                    dir_step.finish_resize_alloc(&mut plan_grow, bucket, chunk_slots, res);
                } else {
                    dir_step.finish_resize_alloc(&mut plan_grow, bucket, chunk_slots, None);
                }
            }
            ExpertResizeAction::DrainGpu | ExpertResizeAction::GiveSlab { .. } => unreachable!(),
            ExpertResizeAction::Done => break,
        }
    }
    dir_step
        .verify_invariants()
        .expect("after stepped alloc failure");
}
