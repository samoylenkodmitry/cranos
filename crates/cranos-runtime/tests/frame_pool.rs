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
