use super::*;

#[test]
fn out_of_order_release_and_stale_cleanup() {
    let mut a = Arena::new();
    let mut reserve = |n| a.reserve(16 * PAGE, 2 * PAGE, n).unwrap();
    let service = reserve(PAGE + 1);
    let first = reserve(4 * PAGE);
    let second = reserve(6 * PAGE);
    assert_eq!(
        (service.offset(), first.offset(), second.offset()),
        (14 * PAGE, 10 * PAGE, 4 * PAGE)
    );
    assert!(a.release(first));
    assert_eq!(a.used(), 8 * PAGE);
    assert_eq!(a.model_limit(16 * PAGE), 4 * PAGE);
    assert!(a.reserve(16 * PAGE, 2 * PAGE, 5 * PAGE).is_err());
    let next = a.reserve(16 * PAGE, 2 * PAGE, 4 * PAGE).unwrap();
    assert_eq!((next.slot(), next.offset()), (first.slot(), first.offset()));
    assert!(!a.accessible(first));
    assert!(!a.release(first));
    assert!(!a.quarantine(first));
    assert!(a.contains(next));
    for lease in [second, service, next] {
        assert!(a.release(lease));
    }
    assert_eq!(a.used(), 0);
}

#[test]
fn failed_dma_detach_prevents_guest_and_model_reuse() {
    let mut a = Arena::new();
    let lease = a.reserve(4 * PAGE, 1, 3 * PAGE).unwrap();
    assert!(a.accessible(lease));
    assert!(a.quarantine(lease));
    assert!(!a.accessible(lease));
    assert!(!a.release(lease));
    assert_eq!(a.model_limit(4 * PAGE), PAGE);
    assert!(a.reserve(4 * PAGE, 1, PAGE).is_err());
    assert_ne!(a.reserve(4 * PAGE, 0, PAGE).unwrap().slot(), lease.slot());
}

#[test]
fn bounded_slots_alignment_and_overflow() {
    let mut a = Arena::new();
    assert!(a.reserve(2 * PAGE - 1, 1, 1).is_err());
    assert!(a.reserve(usize::MAX, 0, usize::MAX).is_err());
    let cap = (MAX_DYNAMIC_SLOTS + 1) * PAGE;
    for _ in 0..MAX_DYNAMIC_SLOTS {
        assert_eq!(a.reserve(cap, 0, 0).unwrap().bytes(), PAGE);
    }
    assert!(a.reserve(cap, 0, 1).is_err());
}

#[test]
fn guest_ram_layout_splits_above_3gib_without_crossing_mmio_hole() {
    let small = GuestRamLayout::new(3072 << 20);
    assert_eq!(small.low_bytes(), LOW_RAM_MAX_BYTES);
    assert_eq!(small.high_bytes(), 0);
    assert!(!small.has_high_ram());
    assert_eq!(small.high_gpa_range(), None);
    assert_eq!(
        small.gpa_to_offset(0xBFF0_0000, 0x10_0000),
        Some(0xBFF0_0000)
    );
    assert_eq!(small.gpa_to_offset(0xC000_0000, 4096), None);
    assert_eq!(small.gpa_to_offset(HIGH_RAM_GPA_BASE, 4096), None);

    let large = GuestRamLayout::new(6144 << 20);
    assert_eq!(large.low_bytes(), LOW_RAM_MAX_BYTES);
    assert_eq!(large.high_bytes(), 3072 << 20);
    assert!(large.has_high_ram());
    assert_eq!(
        large.high_gpa_range(),
        Some(HIGH_RAM_GPA_BASE..(HIGH_RAM_GPA_BASE + (3072 << 20)))
    );
    // Low RAM maps 1:1.
    assert_eq!(large.gpa_to_offset(0x0010_0000, 4096), Some(0x0010_0000));
    // 32-bit MMIO hole [3 GiB, 4 GiB) is rejected.
    assert_eq!(large.gpa_to_offset(0xC000_0000, 4096), None);
    assert_eq!(large.gpa_to_offset(0xD000_0000, 4096), None);
    assert_eq!(large.gpa_to_offset(0xFFFF_F000, 4096), None);
    // Boundary-crossing range at top of low RAM is rejected.
    assert_eq!(large.gpa_to_offset(0xBFFF_F000, 8192), None);
    // High RAM [4 GiB, 7 GiB) maps immediately after low_bytes in the contiguous backing arena.
    assert_eq!(
        large.gpa_to_offset(HIGH_RAM_GPA_BASE, 4096),
        Some(LOW_RAM_MAX_BYTES as usize)
    );
    assert_eq!(
        large.gpa_to_offset(HIGH_RAM_GPA_BASE + (3072 << 20) - 4096, 4096),
        Some((6144 << 20) - 4096)
    );
    assert_eq!(
        large.gpa_to_offset(HIGH_RAM_GPA_BASE + (3072 << 20), 4096),
        None
    );
    assert_eq!(large.gpa_to_offset(u64::MAX - 16, 64), None);

    // NPT overlap protection covers both low and high RAM but leaves MMIO hole and 16 GiB SHM free.
    assert!(large.overlaps_guest_ram(&(0x1000..0x2000)));
    assert!(!large.overlaps_guest_ram(&(0xC000_0000..0x1_0000_0000)));
    assert!(large.overlaps_guest_ram(&(0xF000_0000..0x1_0000_1000)));
    assert!(large.overlaps_guest_ram(&(HIGH_RAM_GPA_BASE..HIGH_RAM_GPA_BASE + 4096)));
    assert!(!large.overlaps_guest_ram(&(0x4_0000_0000..0x5_0000_0000)));
}

#[test]
fn scrub_worker_slice_partitions_every_byte_disjointly_across_cores() {
    for &(slab_len, workers) in &[
        (64 << 20, 8),
        (64 << 20, 7),
        ((8 << 20) + 123, 3),
        (4096, 8),
        (512, 4),
        (0, 4),
        (64 << 20, 1),
    ] {
        let mut covered = 0usize;
        for w in 0..workers {
            let r = scrub_worker_slice(slab_len, w, workers);
            assert!(
                r.start <= r.end && r.end <= slab_len,
                "{slab_len}/{workers}/{w}: {r:?}"
            );
            if !r.is_empty() {
                assert_eq!(
                    r.start, covered,
                    "gap or overlap at {slab_len}/{workers}/{w}"
                );
                if r.end < slab_len {
                    assert_eq!(r.end % 4096, 0, "interior boundary must stay page aligned");
                }
                covered = r.end;
            }
        }
        assert_eq!(
            covered, slab_len,
            "missing tail bytes for {slab_len}/{workers}"
        );
    }
}

#[test]
fn plan_async_ap_scrub_workers_bounds_and_disjoint_coverage() {
    assert_eq!(plan_async_ap_scrub_workers(1, 3072 << 20), 0);
    assert_eq!(plan_async_ap_scrub_workers(2, 3072 << 20), 0);
    assert_eq!(plan_async_ap_scrub_workers(3, 3072 << 20), 0);
    assert_eq!(
        plan_async_ap_scrub_workers(16, ASYNC_AP_SCRUB_MIN_BYTES - 4096),
        0
    );
    assert_eq!(plan_async_ap_scrub_workers(4, ASYNC_AP_SCRUB_MIN_BYTES), 2);
    assert_eq!(plan_async_ap_scrub_workers(8, 3072 << 20), 4);
    assert_eq!(plan_async_ap_scrub_workers(16, 3072 << 20), 8);
    assert_eq!(plan_async_ap_scrub_workers(32, 3072 << 20), 8);

    let total = 3072 << 20;
    let workers = plan_async_ap_scrub_workers(16, total);
    let mut covered = 0usize;
    for w in 0..workers {
        let r = scrub_worker_slice(total, w, workers);
        assert_eq!(r.start, covered);
        assert_eq!(r.start % 4096, 0);
        assert_eq!(r.end % 4096, 0);
        covered = r.end;
    }
    assert_eq!(covered, total);
}
