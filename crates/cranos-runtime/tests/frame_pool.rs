use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId, auto_guest_resources};

#[test]
fn contiguous_and_sparse_frames_coexist_with_model_limit_and_quarantine() {
    let base = 0x1_0000_0000u64;
    let mut pool = FramePool::new(base, 16 * FRAME_2M);
    assert_eq!(pool.total_frames(), 16);
    assert_eq!(pool.model_limit_bytes(), 16 * FRAME_2M);

    // Model occupies bottom 4 frames (8 MiB).
    let model = 4 * FRAME_2M;
    assert_eq!(pool.free_frames_above(model), 12);

    // IOMMU service claims top 4 frames contiguously (frames 12..16).
    let svc = pool.reserve_contiguous(model, 4 * FRAME_2M).unwrap();
    assert_eq!(svc.offset(), 12 * FRAME_2M);
    assert_eq!(pool.model_limit_bytes(), 12 * FRAME_2M);

    // Two demand-paged VMs claim sparse frames top-down below svc.
    let vm1 = SparseVmId(1);
    let vm2 = SparseVmId(2);
    let f1 = pool.alloc_sparse_frame(vm1, model).unwrap();
    let f2 = pool.alloc_sparse_frame(vm2, model).unwrap();
    let f3 = pool.alloc_sparse_frame(vm1, model).unwrap();
    assert_eq!(f1, base + (11 * FRAME_2M) as u64);
    assert_eq!(f2, base + (10 * FRAME_2M) as u64);
    assert_eq!(f3, base + (9 * FRAME_2M) as u64);
    assert_eq!(pool.sparse_bytes(), 3 * FRAME_2M);
    assert_eq!(pool.model_limit_bytes(), 9 * FRAME_2M);

    // Wrong VM cannot free another VM's sparse frame.
    assert!(!pool.free_sparse_frame(vm2, f1));
    assert!(pool.free_sparse_frame(vm1, f3));
    assert_eq!(pool.sparse_bytes(), 2 * FRAME_2M);
    assert_eq!(pool.model_limit_bytes(), 10 * FRAME_2M);

    // Quarantining svc permanently withholds its frames and slot.
    assert!(pool.quarantine_contiguous(svc));
    assert!(!pool.accessible_contiguous(svc));
    assert!(!pool.release_contiguous(svc));
    assert_eq!(pool.quarantined_bytes(), 4 * FRAME_2M);

    // Releasing vm1 & vm2 returns all sparse frames; model limit rises up to quarantined svc.
    assert_eq!(pool.release_all_sparse(vm1), 1);
    assert_eq!(pool.release_all_sparse(vm2), 1);
    assert_eq!(pool.sparse_bytes(), 0);
    assert_eq!(pool.model_limit_bytes(), 12 * FRAME_2M);
    assert_eq!(pool.free_frames_above(model), 8);
}

#[test]
fn the_count_of_the_free_frames_is_right_after_any_calls() {
    const FRAMES: usize = 64;
    let mut pool = FramePool::new(0x1_0000_0000, FRAMES * FRAME_2M);
    let mut state = 1u64;
    let mut random = |below: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % below
    };
    let (mut leases, mut frames, mut kept) = (Vec::new(), Vec::new(), Vec::new());
    let (mut model, mut full) = (0, 0);
    for _ in 0..20_000 {
        let vm = SparseVmId(random(3) as u64);
        match random(12) {
            0..5 => frames.extend(pool.alloc_sparse_frame(vm, model).map(|hpa| (vm, hpa))),
            5 if !frames.is_empty() => {
                let (vm, hpa) = frames.swap_remove(random(frames.len()));
                pool.free_sparse_frame(vm, hpa);
            }
            6 => leases.extend(pool.reserve_contiguous(model, (1 + random(6)) * FRAME_2M)),
            7 if !leases.is_empty() => {
                // A frame in quarantine never comes back, so only a few leases go there.
                let lease = leases.swap_remove(random(leases.len()));
                if random(200) == 0 {
                    pool.quarantine_contiguous(lease);
                } else {
                    pool.release_contiguous(lease);
                }
            }
            8 => {
                let own: Vec<_> = frames.iter().filter(|f| f.0 == vm).map(|f| f.1).collect();
                if pool.keep_frames(vm, own.iter().copied()) {
                    frames.retain(|f| f.0 != vm);
                    kept.push(own);
                }
            }
            9 if !kept.is_empty() => {
                let frames = kept.swap_remove(random(kept.len())).into_iter();
                let alone = pool.kept_alone_bytes(frames.clone());
                assert_eq!(pool.release_kept(frames) * FRAME_2M, alone);
            }
            10 => {
                pool.release_all_sparse(vm);
                frames.retain(|f| f.0 != vm);
            }
            // A model takes any size below the used frames.
            11 => model = random(pool.model_limit_bytes() + 1),
            _ => {}
        }
        assert_eq!(pool.free_frames(model), pool.free_frames_above(model));
        full += (pool.free_frames(model) == 0) as usize;
    }
    assert!(full > 0 && pool.quarantined_bytes() > 0);
}

#[test]
fn the_shared_frames_of_two_snapshots_do_not_come_back_with_one_of_them() {
    let mut pool = FramePool::new(0x1_0000_0000, 8 * FRAME_2M);
    let vm = SparseVmId(1);
    let system: Vec<_> = (0..3)
        .map(|_| pool.alloc_sparse_frame(vm, 0).unwrap())
        .collect();
    assert!(pool.keep_frames(vm, system.iter().copied()));
    // The copy of a program has the frames of the common system and one of its own.
    let program: Vec<_> = system
        .iter()
        .copied()
        .chain(pool.alloc_sparse_frame(vm, 0))
        .collect();
    assert!(pool.keep_frames(vm, program.iter().copied()));
    assert_eq!(pool.kept_alone_bytes(program.iter().copied()), FRAME_2M);
    assert_eq!(pool.release_kept(program.into_iter()), 1);
    assert_eq!(pool.kept_alone_bytes(system.iter().copied()), 3 * FRAME_2M);
}

#[test]
fn sparse_allocation_respects_model_floor_and_never_collides() {
    let base = 0x2_0000_0000u64;
    let mut pool = FramePool::new(base, 6 * FRAME_2M);
    let model = 4 * FRAME_2M;
    let vm = SparseVmId(7);
    assert!(pool.alloc_sparse_frame(vm, model).is_some());
    assert!(pool.alloc_sparse_frame(vm, model).is_some());
    assert!(pool.alloc_sparse_frame(vm, model).is_none());
    assert_eq!(pool.model_limit_bytes(), 4 * FRAME_2M);
    assert_eq!(pool.release_all_sparse(vm), 2);
    assert_eq!(pool.model_limit_bytes(), 6 * FRAME_2M);
}

#[test]
fn auto_guest_resources_scales_ram_and_vcpus_without_manual_knobs() {
    // 52 GiB arena on 16-core machine: automatic containers cap at 4 vCPUs so 2-3 concurrent
    // containers fit cleanly across the AP pool without oversubscription preemption storms.
    let gpu = auto_guest_resources(52usize << 30, 13, true, 0, 0);
    assert_eq!(gpu.virtual_ram_mib, 8192);
    assert_eq!(gpu.vcpus, 4);

    let light = auto_guest_resources(52usize << 30, 13, false, 0, 0);
    assert_eq!(light.virtual_ram_mib, 8192);
    assert_eq!(light.vcpus, 4);

    // Explicit `vcpus=8` override still scales up to `MAX_VM_VCPUS`.
    let explicit = auto_guest_resources(52usize << 30, 13, true, 0, 8);
    assert_eq!(explicit.vcpus, 8);

    // Graceful degradation when only 3 APs remain free, even if static vcpus=6 was configured.
    let clamped = auto_guest_resources(8usize << 30, 3, true, 0, 6);
    assert_eq!(clamped.virtual_ram_mib, 4096);
    assert_eq!(clamped.vcpus, 3);

    // Single-core or 1-AP fallback degrades to 1 vCPU without failing launch.
    let single = auto_guest_resources(4usize << 30, 1, false, 0, 4);
    assert_eq!(single.vcpus, 1);
}

const BASE: u64 = 0x1_0000_0000;

fn at(frame: usize) -> u64 {
    BASE + (frame * FRAME_2M) as u64
}

#[test]
fn nobody_gets_a_bad_frame_and_guests_use_both_sides_of_it() {
    let mut pool = FramePool::new(BASE, 10 * FRAME_2M);
    assert!(pool.retire_frame(at(7) + 0x1748, 0));
    pool.place_models();
    assert_eq!(
        (pool.model_offset(), pool.model_limit_bytes()),
        (0, 7 * FRAME_2M)
    );
    assert_eq!(
        (
            pool.used_bytes(),
            pool.free_frames_above(0),
            pool.free_frames(0)
        ),
        (0, 9, 9)
    );
    assert!(!pool.has_free_frame(at(7), 0) && !pool.retire_frame(at(7), 0));

    let vm = SparseVmId(1);
    let frames: Vec<u64> = std::iter::from_fn(|| pool.alloc_sparse_frame(vm, FRAME_2M)).collect();
    assert_eq!(frames, [9, 8, 6, 5, 4, 3, 2, 1].map(at));
    assert_eq!(pool.release_all_sparse(vm), 8);
    assert!(!pool.free_sparse_frame(vm, at(7)));

    // Two frames on one side and seven on the other are no run of eight.
    assert!(pool.reserve_contiguous(0, 8 * FRAME_2M).is_err());
    let lease = pool.reserve_contiguous(0, 3 * FRAME_2M).unwrap();
    assert_eq!(lease.offset(), 4 * FRAME_2M);
}

#[test]
fn a_model_takes_the_larger_side_and_guests_take_the_other_side_first() {
    let mut pool = FramePool::new(BASE, 10 * FRAME_2M);
    assert!(pool.retire_frame(at(2), 0));
    // The frame came out of use while a model could be there. The place changes with the next model.
    assert_eq!(
        (pool.model_offset(), pool.model_limit_bytes()),
        (0, 2 * FRAME_2M)
    );
    pool.place_models();
    assert_eq!(
        (pool.model_offset(), pool.model_limit_bytes()),
        (3 * FRAME_2M, 7 * FRAME_2M)
    );

    let model = 4 * FRAME_2M;
    assert_eq!(
        (pool.free_frames_above(model), pool.free_frames(model)),
        (5, 5)
    );
    assert!(!pool.has_free_frame(at(3), model) && !pool.retire_frame(at(6), model));
    assert!(pool.has_free_frame(at(7), model) && pool.has_free_frame(at(0), model));
    let vm = SparseVmId(1);
    let frames: Vec<u64> = std::iter::from_fn(|| pool.alloc_sparse_frame(vm, model)).collect();
    assert_eq!(frames, [1, 0, 9, 8, 7].map(at));
    assert_eq!(pool.model_limit_bytes(), model);
    pool.release_all_sparse(vm);
    // The frames 0 and 9 are no neighbors.
    assert_eq!(
        pool.reserve_contiguous(model, 3 * FRAME_2M)
            .unwrap()
            .offset(),
        7 * FRAME_2M
    );
}

#[test]
fn a_frame_in_use_does_not_become_bad() {
    let mut pool = FramePool::new(BASE, 4 * FRAME_2M);
    let frame = pool.alloc_sparse_frame(SparseVmId(1), FRAME_2M).unwrap();
    assert!(!pool.retire_frame(frame, FRAME_2M) && !pool.retire_frame(at(0), FRAME_2M));
    assert!(!pool.retire_frame(BASE - 1, 0) && !pool.retire_frame(at(4), 0));
    assert!(pool.free_sparse_frame(SparseVmId(1), frame));
    assert!(pool.retire_frame(frame, FRAME_2M));
}

struct Guest {
    id: SparseVmId,
    frames: Vec<u64>,
}

fn start(pool: &mut FramePool, id: u64, copy: &[u64], new: usize) -> Guest {
    let id = SparseVmId(id);
    let own = std::iter::repeat_with(|| pool.alloc_sparse_frame(id, 0).unwrap()).take(new);
    Guest {
        id,
        frames: copy.iter().copied().chain(own).collect(),
    }
}

fn close(pool: &mut FramePool, guest: Guest) -> Vec<u64> {
    let before = pool.used_bytes();
    assert!(pool.keep_frames(guest.id, guest.frames.iter().copied()));
    assert_eq!(pool.used_bytes(), before);
    pool.release_all_sparse(guest.id);
    guest.frames
}

#[test]
fn a_snapshot_takes_the_memory_of_an_ended_guest() {
    // The guest uses three of four frames. A copy would find no memory.
    let mut pool = FramePool::new(1 << 32, 4 * FRAME_2M);
    let guest = start(&mut pool, 1, &[], 3);
    let id = guest.id;
    let copy = close(&mut pool, guest);
    assert_eq!(pool.sparse_bytes(), 3 * FRAME_2M);
    assert!(
        !pool.free_sparse_frame(id, copy[0]),
        "the guest no longer owns the frame"
    );
    // A new guest gets none of the frames.
    let other = pool.alloc_sparse_frame(SparseVmId(2), 0).unwrap();
    assert!(!copy.contains(&other));
    assert_eq!(pool.alloc_sparse_frame(SparseVmId(2), 0), None);
    assert_eq!(pool.release_kept(copy.iter().copied()), 3);
    assert_eq!(
        pool.release_kept(copy.iter().copied()),
        0,
        "a second release frees nothing"
    );
    assert_eq!(pool.sparse_bytes(), FRAME_2M);
}

#[test]
fn each_close_of_a_restored_guest_needs_the_same_memory() {
    let mut pool = FramePool::new(1 << 32, 16 * FRAME_2M);
    let first = start(&mut pool, 1, &[], 5);
    let mut copy = close(&mut pool, first);
    for id in 2..100 {
        // The program changes the first two frames and reads the other ones.
        let next = start(&mut pool, id, &copy[2..], 2);
        assert_eq!(pool.used_bytes() - pool.snapshot_bytes(), 2 * FRAME_2M);
        let newer = close(&mut pool, next);
        assert_eq!(pool.sparse_bytes(), 7 * FRAME_2M);
        assert_eq!(
            pool.snapshot_bytes(),
            7 * FRAME_2M,
            "three frames belong to both copies"
        );
        assert_eq!(pool.release_kept(copy.iter().copied()), 2);
        assert_eq!(pool.snapshot_bytes(), 5 * FRAME_2M);
        assert_eq!(pool.sparse_bytes(), 5 * FRAME_2M, "close {id}");
        copy = newer;
    }
    assert_eq!(pool.release_kept(copy.iter().copied()), 5);
    assert_eq!(pool.snapshot_bytes(), 0);
    assert_eq!(pool.model_limit_bytes(), 16 * FRAME_2M);
}

#[test]
fn a_snapshot_takes_no_memory_of_anybody_else() {
    let mut pool = FramePool::new(1 << 32, 8 * FRAME_2M);
    let device = pool.reserve_contiguous(0, 2 * FRAME_2M).unwrap();
    let guest = start(&mut pool, 1, &[], 2);
    let other = start(&mut pool, 2, &[], 1);
    let base = pool.base_hpa();
    for foreign in [
        other.frames[0],
        base + device.offset() as u64,
        base,
        base - 1,
        base + 1,
        u64::MAX,
    ] {
        let list = [guest.frames[0], foreign];
        assert!(
            !pool.keep_frames(guest.id, list.into_iter()),
            "{foreign:#x}"
        );
    }
    // Every refused call changed nothing.
    assert_eq!(pool.snapshot_bytes(), 0);
    assert_eq!(pool.release_kept(guest.frames.iter().copied()), 0);
    assert_eq!(pool.release_all_sparse(guest.id), 2);
    assert_eq!(pool.release_all_sparse(other.id), 1);
}

#[test]
fn a_bad_frame_and_the_memory_of_a_snapshot_stay_out_of_reach_together() {
    let mut pool = FramePool::new(BASE, 10 * FRAME_2M);
    assert!(pool.retire_frame(at(2), 0));
    pool.place_models();
    let guest = start(&mut pool, 1, &[], 3);
    let kept = close(&mut pool, guest);
    assert_eq!(kept, [1, 0, 9].map(at));
    assert!(
        kept.iter()
            .all(|&frame| !pool.has_free_frame(frame, 0) && !pool.retire_frame(frame, 0))
    );
    // The models get the frames 3 to 8.
    assert_eq!(
        (pool.model_offset(), pool.model_limit_bytes()),
        (3 * FRAME_2M, 6 * FRAME_2M)
    );
    for used in [0, FRAME_2M, 6 * FRAME_2M] {
        assert_eq!(
            pool.free_frames(used),
            pool.free_frames_above(used),
            "{used:#x}"
        );
    }
    assert!(pool.reserve_contiguous(0, 7 * FRAME_2M).is_err());
    let lease = pool.reserve_contiguous(0, 2 * FRAME_2M).unwrap();
    assert_eq!(lease.offset(), 7 * FRAME_2M);
    let vm = SparseVmId(2);
    let frames: Vec<u64> = std::iter::from_fn(|| pool.alloc_sparse_frame(vm, 0)).collect();
    assert_eq!(frames, [6, 5, 4, 3].map(at));
    assert_eq!((pool.free_frames(0), pool.free_frames_above(0)), (0, 0));
    // The bad frame stays out after the snapshot ends.
    assert_eq!(pool.release_kept(kept.iter().copied()), 3);
    assert_eq!((pool.free_frames(0), pool.free_frames_above(0)), (3, 3));
    assert!(!pool.has_free_frame(at(2), 0) && !pool.keep_frames(vm, [at(2)].into_iter()));
}

#[test]
fn quarantine_range_withholds_weight_frames_from_models_and_guests() {
    let mut pool = FramePool::new(BASE, 10 * FRAME_2M);
    // Quarantine frames 0..3 (simulating a failed IOMMU ReadWindow close over model weights).
    assert!(pool.quarantine_range(at(0), 3 * FRAME_2M));
    assert_eq!(pool.quarantined_bytes(), 3 * FRAME_2M);
    assert!(!pool.quarantine_range(at(0) + 4096, FRAME_2M));
    assert!(!pool.quarantine_range(at(0), 0));

    // Re-placing models skips the quarantined run and starts at frame 3.
    pool.place_models();
    assert_eq!(
        (pool.model_offset(), pool.model_limit_bytes()),
        (3 * FRAME_2M, 7 * FRAME_2M)
    );
    assert_eq!(pool.free_frames(0), 7);
    assert_eq!(pool.free_frames_above(0), 7);

    // Neither sparse guests nor contiguous leases ever receive frames 0..3.
    let vm = SparseVmId(9);
    let mut got = Vec::new();
    while let Some(hpa) = pool.alloc_sparse_frame(vm, 0) {
        assert!(
            hpa >= at(3),
            "guest received quarantined weight frame {hpa:#x}"
        );
        got.push(hpa);
    }
    assert_eq!(got.len(), 7);
    assert_eq!(pool.free_frames(0), 0);
}

#[test]
fn quarantine_range_returns_false_without_mutating_pool_when_occupied_or_out_of_bounds() {
    let mut pool = FramePool::new(BASE, 8 * FRAME_2M);
    let lease = pool.reserve_contiguous(0, 2 * FRAME_2M).unwrap(); // frames 6..8
    let vm = SparseVmId(11);
    let sparse = pool.alloc_sparse_frame(vm, 0).unwrap(); // frame 5
    let kept = pool.alloc_sparse_frame(vm, 0).unwrap(); // frame 4
    assert!(pool.keep_frames(vm, [kept].into_iter()));

    // Overlapping a contiguous, sparse, kept, out-of-bounds, or unaligned span returns false
    // without modifying any frame state.
    for (hpa, bytes) in [
        (BASE - FRAME_2M as u64, FRAME_2M),
        (at(0), 9 * FRAME_2M),
        (at(0), FRAME_2M + 4096),
        (at(4), FRAME_2M),
        (at(3), 2 * FRAME_2M),
        (sparse, FRAME_2M),
        (BASE + lease.offset() as u64, 2 * FRAME_2M),
    ] {
        assert!(
            !pool.quarantine_range(hpa, bytes),
            "expected false for {hpa:#x}+{bytes:#x}"
        );
    }
    assert_eq!(pool.quarantined_bytes(), 0);
    assert_eq!(pool.free_frames(0), 4);

    // Holding the full arena in use (`model_used_bytes = capacity`) after a false quarantine
    // guarantees no guest can allocate any remaining frame.
    let cap = pool.capacity_bytes();
    assert_eq!(pool.free_frames(cap), 0);
    assert_eq!(pool.alloc_sparse_frame(SparseVmId(12), cap), None);
    assert!(pool.reserve_contiguous(cap, FRAME_2M).is_err());
}

#[test]
fn the_growth_of_a_guest_counts_from_its_first_picture() {
    let mut pool = FramePool::new(0x4000_0000, 12 * FRAME_2M);
    let (guest, other) = (SparseVmId(1), SparseVmId(2));
    let take = |pool: &mut FramePool, vm| pool.alloc_sparse_frame(vm, 0).unwrap();
    // The start needs three frames and gives two back.
    let start: Vec<u64> = (0..3).map(|_| take(&mut pool, guest)).collect();
    assert!(pool.free_sparse_frame(guest, start[0]) && pool.free_sparse_frame(guest, start[1]));
    assert_eq!(
        pool.guest_frames(guest).growth_bytes(),
        None,
        "no picture yet"
    );
    pool.guest_shows_picture(guest);
    assert_eq!(
        pool.guest_frames(guest).growth_bytes(),
        Some(0),
        "the start does not count"
    );

    take(&mut pool, other);
    let more: Vec<u64> = (0..4).map(|_| take(&mut pool, guest)).collect();
    // A frame that comes back and goes out again counts one time.
    assert!(pool.free_sparse_frame(guest, more[0]));
    take(&mut pool, guest);
    pool.guest_shows_picture(guest);
    let own = pool.guest_frames(guest);
    assert_eq!(
        (own.now, own.most, own.growth_bytes()),
        (5, 5, Some(4 * FRAME_2M))
    );

    // The closed program gives its memory to its copy. The largest number stays until the end.
    assert!(pool.keep_frames(guest, [start[2], more[1]].into_iter()));
    let own = pool.guest_frames(guest);
    assert_eq!(
        (own.now, own.most, own.growth_bytes()),
        (3, 5, Some(4 * FRAME_2M))
    );
    assert_eq!(own.grown_now_bytes(), 2 * FRAME_2M);
    assert_eq!(pool.release_all_sparse(guest), 3);
    assert_eq!(pool.guest_frames(guest), Default::default());
    assert_eq!(pool.guest_frames(other).now, 1);
}

#[test]
fn prezeroed_frames_stay_free_serve_demand_zero_and_invalidate_on_check_or_model_growth() {
    let base = 0x1_0000_0000u64;
    let mut pool = FramePool::new(base, 32 * FRAME_2M);
    assert_eq!(pool.clean_frames(), 0);
    assert_eq!(pool.used_bytes(), 0);

    // Claim and finish zeroing 4 top-down free frames.
    let mut zeroed = Vec::new();
    for _ in 0..4 {
        let hpa = pool.claim_frame_for_zeroing(0, 4).expect("claim dirty");
        // While Zeroing, frame is excluded from free_frames and used_bytes stays 0.
        assert_eq!(pool.used_bytes(), 0);
        assert!(!pool.has_free_frame(hpa, 0));
        assert!(pool.finish_zeroing(hpa));
        zeroed.push(hpa);
    }
    assert_eq!(pool.clean_frames(), 4);
    assert_eq!(pool.claim_frame_for_zeroing(0, 4), None);
    assert_eq!(pool.used_bytes(), 0);
    assert_eq!(pool.free_frames(0), 32);

    // CoW/overwrite allocations (`alloc_sparse_frame`) prefer dirty frames and preserve clean ones.
    let vm = SparseVmId(77);
    let dirty_hpa = pool.alloc_sparse_frame(vm, 0).expect("dirty sparse");
    assert!(!zeroed.contains(&dirty_hpa));
    assert_eq!(pool.clean_frames(), 4);

    // Demand-zero allocations (`alloc_sparse_frame_zeroed`) consume clean frames first.
    let (clean_hpa, was_zeroed) = pool.alloc_sparse_frame_zeroed(vm, 0).expect("clean sparse");
    assert!(was_zeroed);
    assert!(zeroed.contains(&clean_hpa));
    assert_eq!(pool.clean_frames(), 3);

    // Returning an untouched clean frame preserves its clean bit.
    assert!(pool.free_sparse_frame_clean(vm, clean_hpa));
    assert_eq!(pool.clean_frames(), 4);

    // Memory check claiming a clean free frame clears its clean bit immediately.
    assert!(pool.claim_free_for_check(zeroed[0], 0));
    assert_eq!(pool.clean_frames(), 3);

    // Model expansion over a range clears clean bits across the overlapped frames.
    pool.mark_dirty_range(zeroed[1], FRAME_2M);
    assert_eq!(pool.clean_frames(), 2);

    // Draining the remaining 2 clean frames falls back to dirty frames seamlessly.
    let (_, z1) = pool.alloc_sparse_frame_zeroed(vm, 0).unwrap();
    let (_, z2) = pool.alloc_sparse_frame_zeroed(vm, 0).unwrap();
    let (_, z3) = pool.alloc_sparse_frame_zeroed(vm, 0).unwrap();
    assert_eq!((z1, z2, z3), (true, true, false));
    assert_eq!(pool.clean_frames(), 0);
    assert_eq!(pool.release_all_sparse(vm), 4);
    assert_eq!(pool.used_bytes(), 0);
    assert_eq!(pool.free_frames(0), 32);
}
