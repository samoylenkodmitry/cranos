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
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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
                pool.release_kept(kept.swap_remove(random(kept.len())).into_iter());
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

/// A guest as a list of its frames, the way its page table names them.
struct Guest {
    id: SparseVmId,
    frames: Vec<u64>,
}

fn start(pool: &mut FramePool, id: u64, copy: &[u64], new: usize) -> Guest {
    let id = SparseVmId(id);
    let own = std::iter::repeat_with(|| pool.alloc_sparse_frame(id, 0).unwrap()).take(new);
    Guest { id, frames: copy.iter().copied().chain(own).collect() }
}

/// The guest ends. The snapshot takes its memory over and needs no second memory.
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
    assert!(!pool.free_sparse_frame(id, copy[0]), "the guest no longer owns the frame");
    // A new guest gets none of the frames.
    let other = pool.alloc_sparse_frame(SparseVmId(2), 0).unwrap();
    assert!(!copy.contains(&other));
    assert_eq!(pool.alloc_sparse_frame(SparseVmId(2), 0), None);
    assert_eq!(pool.release_kept(copy.iter().copied()), 3);
    assert_eq!(pool.release_kept(copy.iter().copied()), 0, "a second release frees nothing");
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
        let newer = close(&mut pool, next);
        assert_eq!(pool.sparse_bytes(), 7 * FRAME_2M);
        assert_eq!(pool.release_kept(copy.iter().copied()), 2);
        assert_eq!(pool.sparse_bytes(), 5 * FRAME_2M, "close {id}");
        copy = newer;
    }
    assert_eq!(pool.release_kept(copy.iter().copied()), 5);
    assert_eq!(pool.model_limit_bytes(), 16 * FRAME_2M);
}

#[test]
fn a_snapshot_takes_no_memory_of_anybody_else() {
    let mut pool = FramePool::new(1 << 32, 8 * FRAME_2M);
    let device = pool.reserve_contiguous(0, 2 * FRAME_2M).unwrap();
    let guest = start(&mut pool, 1, &[], 2);
    let other = start(&mut pool, 2, &[], 1);
    let base = pool.base_hpa();
    for foreign in [other.frames[0], base + device.offset() as u64, base, base - 1, base + 1, u64::MAX] {
        let list = [guest.frames[0], foreign];
        assert!(!pool.keep_frames(guest.id, list.into_iter()), "{foreign:#x}");
    }
    // Every refused call changed nothing.
    assert_eq!(pool.release_kept(guest.frames.iter().copied()), 0);
    assert_eq!(pool.release_all_sparse(guest.id), 2);
    assert_eq!(pool.release_all_sparse(other.id), 1);
}
