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
    assert_eq!((pool.model_offset(), pool.model_limit_bytes()), (0, 7 * FRAME_2M));
    assert_eq!((pool.used_bytes(), pool.free_frames_above(0)), (0, 9));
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
    assert_eq!((pool.model_offset(), pool.model_limit_bytes()), (0, 2 * FRAME_2M));
    pool.place_models();
    assert_eq!((pool.model_offset(), pool.model_limit_bytes()), (3 * FRAME_2M, 7 * FRAME_2M));

    let model = 4 * FRAME_2M;
    assert_eq!(pool.free_frames_above(model), 5);
    assert!(!pool.has_free_frame(at(3), model) && !pool.retire_frame(at(6), model));
    assert!(pool.has_free_frame(at(7), model) && pool.has_free_frame(at(0), model));
    let vm = SparseVmId(1);
    let frames: Vec<u64> = std::iter::from_fn(|| pool.alloc_sparse_frame(vm, model)).collect();
    assert_eq!(frames, [1, 0, 9, 8, 7].map(at));
    assert_eq!(pool.model_limit_bytes(), model);
    pool.release_all_sparse(vm);
    // The frames 0 and 9 are no neighbors.
    assert_eq!(pool.reserve_contiguous(model, 3 * FRAME_2M).unwrap().offset(), 7 * FRAME_2M);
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
