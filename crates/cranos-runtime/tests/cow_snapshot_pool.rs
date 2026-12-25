// Host integration tests for Stream 41 (#1 / #7 / #274):
// multi-container Copy-on-Write shared snapshot page pool, deduplication ratio,
// LRU clean-base eviction + NVMe demand reload, 1,000+ adversarial probes, and 100-cycle churn.

use cranos_runtime::cow_snapshot_pool::{
    AccessMode, ContainerForkId, CowPoolError, CowSnapshotPool, DeterministicNvmeStore, Gfn,
    PAGE_SIZE_4K, PAGES_PER_2M, PageGranularity, SnapshotBaseDescriptor, SnapshotBaseId,
    SnapshotGuestKind, run_selftest,
};
use sha2::{Digest, Sha256};

fn hash(tag: &str) -> [u8; 32] {
    Sha256::digest(tag.as_bytes()).into()
}

fn make_descriptor(
    id: u64,
    guest_kind: SnapshotGuestKind,
    total_gfns: u64,
    hot_count: u64,
) -> SnapshotBaseDescriptor {
    SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(id),
        guest_kind,
        total_gfns,
        backing_nvme_blocks: total_gfns,
        hot_working_set: (0..hot_count).map(Gfn).collect(),
        digest_sha256: hash(&format!("base-{id}-{}", guest_kind.as_str())),
    }
}

#[test]
fn multi_container_isolation_dedup_and_clean_lru_eviction_reload() {
    let capacity = 128usize;
    let mut pool = CowSnapshotPool::new(capacity).expect("create pool");
    let store = DeterministicNvmeStore::new();

    let linux_base = SnapshotBaseId(10);
    let win_base = SnapshotBaseId(20);
    pool.register_base(make_descriptor(
        10,
        SnapshotGuestKind::LinuxBase,
        PAGES_PER_2M * 4,
        64,
    ))
    .expect("register linux base");
    pool.register_base(make_descriptor(
        20,
        SnapshotGuestKind::WindowsBase,
        PAGES_PER_2M * 4,
        32,
    ))
    .expect("register windows base");

    // Prefetch working sets: 64 Linux + 32 Windows = 96 shared read-only frames.
    let lp = pool
        .prefetch_working_set(linux_base, 64, &store)
        .expect("prefetch linux");
    assert_eq!(lp.loaded, 64);
    let wp = pool
        .prefetch_working_set(win_base, 32, &store)
        .expect("prefetch win");
    assert_eq!(wp.loaded, 32);

    // Fork 8 isolated Linux containers and 4 isolated Windows containers -> 0 private pages at fork!
    let mut linux_forks = Vec::new();
    for _ in 0..8 {
        let fid = pool.fork_from_base(linux_base).expect("fork linux");
        assert_eq!(pool.fork_private_frame_count(fid).unwrap(), 0);
        linux_forks.push(fid);
    }
    let mut win_forks = Vec::new();
    for _ in 0..4 {
        let fid = pool.fork_from_base(win_base).expect("fork windows");
        assert_eq!(pool.fork_private_frame_count(fid).unwrap(), 0);
        win_forks.push(fid);
    }
    assert_eq!(pool.base_refcount(linux_base).unwrap(), 8);
    assert_eq!(pool.base_refcount(win_base).unwrap(), 4);

    // Unwritten reads on a full 2 MiB region resolve as shared 2 MiB read-only mappings.
    let (m_ro, base_gfn0_bytes) = pool
        .read_page(linux_forks[0], Gfn(0), &store)
        .expect("read shared gfn 0");
    assert!(m_ro.is_shared_base);
    assert_eq!(m_ro.granularity, PageGranularity::Page2MiB);
    assert_eq!(m_ro.access, AccessMode::Read);
    assert_eq!(
        pool.enforce_access(linux_forks[0], Gfn(0), AccessMode::Write),
        Err(CowPoolError::AccessModeDenied {
            gfn: Gfn(0),
            mode: AccessMode::Write
        })
    );

    // Write distinct private mutations ONLY into Container A (linux_forks[0]) and Windows fork 0.
    let marker_a = [0x5Au8; 64];
    let wm = pool
        .write_page_slice(linux_forks[0], Gfn(0), 128, &marker_a, &store)
        .expect("cow write container A");
    assert!(!wm.is_shared_base);
    assert_eq!(wm.granularity, PageGranularity::Page4KiB);
    assert_eq!(wm.access, AccessMode::Write);
    assert!(wm.triggered_cow_copy);
    assert!(wm.triggered_huge_split);
    assert_eq!(pool.fork_private_frame_count(linux_forks[0]).unwrap(), 1);
    assert_eq!(pool.fork_split_region_count(linux_forks[0]).unwrap(), 1);

    // Second write into a sibling 4 KiB page inside the SAME 2 MiB region does NOT double-count
    // the huge-page split, and untouched sibling pages remain shared read-only.
    let wm2 = pool
        .write_page_slice(linux_forks[0], Gfn(2), 256, &[0x3Cu8; 32], &store)
        .expect("second cow write same 2M region");
    assert!(wm2.triggered_cow_copy);
    assert!(!wm2.triggered_huge_split);
    let (m_sib, _) = pool
        .read_page(linux_forks[0], Gfn(1), &store)
        .expect("untouched sibling in split region");
    assert!(m_sib.is_shared_base);
    assert_eq!(m_sib.granularity, PageGranularity::Page4KiB);

    // Verify Container B..H reads of GFN 0 and GFN 2 are byte-for-byte identical to the immutable base.
    let mut expected_gfn2 = [0u8; PAGE_SIZE_4K];
    DeterministicNvmeStore::fill_deterministic_page(linux_base, Gfn(2), &mut expected_gfn2);
    for &sib in &linux_forks[1..] {
        assert_eq!(pool.fork_private_frame_count(sib).unwrap(), 0);
        let (m0, bytes0) = pool
            .read_page(sib, Gfn(0), &store)
            .expect("read sibling gfn 0");
        assert!(m0.is_shared_base);
        assert_eq!(m0.granularity, PageGranularity::Page2MiB);
        assert_eq!(bytes0, base_gfn0_bytes);
        let (m2, bytes2) = pool
            .read_page(sib, Gfn(2), &store)
            .expect("read sibling gfn 2");
        assert!(m2.is_shared_base);
        assert_eq!(bytes2.as_slice(), expected_gfn2.as_slice());
    }

    // Verify deduplication savings > 5x (`dedup_ratio_x100 > 500`, `dedup_savings_bps > 8000`).
    let tel = pool.telemetry();
    assert!(
        tel.dedup_ratio_x100 > 500,
        "expected > 5x dedup ratio, got {:.2}x ({tel:?})",
        tel.dedup_ratio_x100 as f64 / 100.0
    );
    assert!(tel.dedup_savings_bps > 8000);
    pool.verify_conservation().expect("conservation holds");

    // Drive tight memory pressure: read 80 cold GFNs on Windows fork 0 to force clean-base LRU
    // evictions while preserving Container A's private dirty CoW frames intact!
    let evictions_before = pool.telemetry().clean_base_evictions;
    for g in 32..112u64 {
        let _ = pool
            .read_page(win_forks[0], Gfn(g), &store)
            .expect("demand load under pressure");
    }
    let tel_after_pressure = pool.telemetry();
    assert!(tel_after_pressure.clean_base_evictions > evictions_before);
    assert_eq!(tel_after_pressure.private_cow_frames, 2);
    pool.verify_conservation()
        .expect("conservation holds after LRU eviction");

    // Verify Container A's private dirty CoW pages survived pressure completely intact, AND
    // evicted Linux base pages transparently demand-reload with byte-exact content.
    let (_, a_gfn0) = pool
        .read_page(linux_forks[0], Gfn(0), &store)
        .expect("read private A gfn0");
    assert_eq!(&a_gfn0[128..192], &marker_a);
    let (m_reload, b_gfn0) = pool
        .read_page(linux_forks[1], Gfn(0), &store)
        .expect("demand reload evicted linux base gfn0");
    assert!(m_reload.is_shared_base);
    assert_eq!(b_gfn0, base_gfn0_bytes);

    // Tear down all containers and verify zero leaked frames.
    for fid in linux_forks.into_iter().chain(win_forks) {
        pool.destroy_fork(fid).expect("destroy fork");
    }
    assert_eq!(pool.telemetry().private_cow_frames, 0);
    pool.unregister_base(linux_base).expect("unregister linux");
    pool.unregister_base(win_base).expect("unregister windows");
    pool.verify_conservation().expect("final conservation");
    assert_eq!(pool.telemetry().free_frames, capacity);
}

#[test]
fn adversarial_isolation_suite_1200_probes_and_pool_exhaustion_fail_closed() {
    let capacity = 16usize;
    let mut pool = CowSnapshotPool::new(capacity).expect("create tight pool");
    let mut store = DeterministicNvmeStore::new();

    let base_a = SnapshotBaseId(101);
    let base_b = SnapshotBaseId(202);
    pool.register_base(make_descriptor(101, SnapshotGuestKind::LinuxBase, 1024, 8))
        .expect("register base A");
    pool.register_base(make_descriptor(
        202,
        SnapshotGuestKind::WindowsBase,
        1024,
        8,
    ))
    .expect("register base B");

    let fork_a = pool.fork_from_base(base_a).expect("fork A");
    let fork_b = pool.fork_from_base(base_a).expect("fork B");
    let fork_dead = pool.fork_from_base(base_b).expect("fork dead");
    pool.destroy_fork(fork_dead).expect("destroy fork_dead");

    // Write known sentinel into fork_a GFN 5 so we can confirm zero corruption after 1,200 probes.
    let sentinel = [0xE7u8; 32];
    pool.write_page_slice(fork_a, Gfn(5), 32, &sentinel, &store)
        .expect("write sentinel");

    let mut blocked = 0u64;
    for i in 0..1_200u64 {
        match i % 8 {
            0 => {
                // Out-of-range GFN read.
                assert!(matches!(
                    pool.read_page(fork_a, Gfn(1024 + i), &store),
                    Err(CowPoolError::GfnOutOfRange { .. })
                ));
                blocked += 1;
            }
            1 => {
                // Out-of-range GFN write.
                assert!(matches!(
                    pool.write_page_slice(fork_a, Gfn(1024 + i), 0, &[1, 2, 3, 4], &store),
                    Err(CowPoolError::GfnOutOfRange { .. })
                ));
                blocked += 1;
            }
            2 => {
                // Forged ContainerForkId read/write.
                let forged = ContainerForkId(500_000 + i);
                assert_eq!(
                    pool.read_page(forged, Gfn(0), &store),
                    Err(CowPoolError::ForkNotFound(forged))
                );
                blocked += 1;
            }
            3 => {
                // Use-after-destroy ContainerForkId probe.
                assert_eq!(
                    pool.write_page_slice(fork_dead, Gfn(0), 0, &[0xFF], &store),
                    Err(CowPoolError::ForkNotFound(fork_dead))
                );
                blocked += 1;
            }
            4 => {
                // Direct write permission check against shared read-only mapping on fork_b.
                assert_eq!(
                    pool.enforce_access(fork_b, Gfn(5), AccessMode::Write),
                    Err(CowPoolError::AccessModeDenied {
                        gfn: Gfn(5),
                        mode: AccessMode::Write
                    })
                );
                blocked += 1;
            }
            5 => {
                // Attempt to unregister a base snapshot with active forks attached.
                assert!(matches!(
                    pool.unregister_base(base_a),
                    Err(CowPoolError::BaseStillReferenced {
                        base_id,
                        active_forks: 2
                    }) if base_id == base_a
                ));
                blocked += 1;
            }
            6 => {
                // Page slice out-of-bounds write past 4 KiB page boundary.
                assert!(matches!(
                    pool.write_page_slice(fork_a, Gfn(5), PAGE_SIZE_4K - 2, &[1, 2, 3, 4], &store),
                    Err(CowPoolError::PageSliceOutOfBounds { .. })
                ));
                blocked += 1;
            }
            _ => {
                // Simulated NVMe backing store read failure must leave conservation intact.
                store.set_fail_on(Some((base_a, Gfn(777))));
                assert!(matches!(
                    pool.read_page(fork_b, Gfn(777), &store),
                    Err(CowPoolError::BackingStoreError(_))
                ));
                store.set_fail_on(None);
                blocked += 1;
            }
        }
    }
    assert_eq!(blocked, 1_200);
    pool.verify_conservation()
        .expect("conservation after 1,200 probes");

    // Fill ALL remaining 15 physical frames with dirty private CoW frames on fork_a, then prove
    // pool exhaustion fails closed WITHOUT evicting any private dirty frame or corrupting fork_a.
    for g in 10..25u64 {
        pool.write_page_slice(fork_a, Gfn(g), 0, &[(g as u8); 16], &store)
            .expect("fill private frame");
    }
    assert_eq!(pool.telemetry().private_cow_frames, capacity);
    assert_eq!(pool.telemetry().free_frames, 0);
    assert_eq!(pool.telemetry().shared_resident_frames, 0);

    assert!(matches!(
        pool.write_page_slice(fork_b, Gfn(30), 0, &[0xBB; 8], &store),
        Err(CowPoolError::PoolExhausted {
            needed: 1,
            free: 0,
            evictable: 0
        })
    ));
    assert!(matches!(
        pool.read_page(fork_b, Gfn(30), &store),
        Err(CowPoolError::PoolExhausted {
            needed: 1,
            free: 0,
            evictable: 0
        })
    ));

    // Confirm fork_a's sentinel and all 15 dirty frames remain 100% intact.
    let (_, check5) = pool
        .read_page(fork_a, Gfn(5), &store)
        .expect("read sentinel");
    assert_eq!(&check5[32..64], &sentinel);
    for g in 10..25u64 {
        let (_, page) = pool
            .read_page(fork_a, Gfn(g), &store)
            .expect("read dirty page");
        assert_eq!(&page[0..16], &[(g as u8); 16]);
    }
    pool.verify_conservation()
        .expect("conservation intact under exhaustion");

    // Reclaim fork_a -> fork_b immediately succeeds again and sees untouched base content on GFN 5!
    let rep = pool.destroy_fork(fork_a).expect("destroy fork_a");
    assert_eq!(rep.reclaimed_private_frames, capacity);
    let mut expected_gfn5 = [0u8; PAGE_SIZE_4K];
    DeterministicNvmeStore::fill_deterministic_page(base_a, Gfn(5), &mut expected_gfn5);
    let (_, b_gfn5) = pool
        .read_page(fork_b, Gfn(5), &store)
        .expect("fork_b reads untouched base gfn5");
    assert_eq!(b_gfn5.as_slice(), expected_gfn5.as_slice());

    pool.destroy_fork(fork_b).expect("destroy fork_b");
    pool.unregister_base(base_a).expect("unregister base_a");
    pool.unregister_base(base_b).expect("unregister base_b");
    pool.verify_conservation().expect("final conservation");
    assert_eq!(pool.telemetry().free_frames, capacity);
}

#[test]
fn hundred_cycle_multi_container_churn_zero_leaks_and_selftest_pass() {
    let capacity = 48usize;
    let mut pool = CowSnapshotPool::new(capacity).expect("create churn pool");
    let store = DeterministicNvmeStore::new();

    let linux_base = SnapshotBaseId(1);
    let win_base = SnapshotBaseId(2);
    pool.register_base(make_descriptor(
        1,
        SnapshotGuestKind::LinuxBase,
        PAGES_PER_2M * 2,
        16,
    ))
    .expect("register linux");
    pool.register_base(make_descriptor(
        2,
        SnapshotGuestKind::WindowsBase,
        PAGES_PER_2M * 2,
        12,
    ))
    .expect("register windows");

    for cycle in 0..100u64 {
        let base = if cycle % 2 == 0 { linux_base } else { win_base };
        let _ = pool
            .prefetch_working_set(base, 8, &store)
            .expect("prefetch");
        let f1 = pool.fork_from_base(base).expect("fork 1");
        let f2 = pool.fork_from_base(base).expect("fork 2");
        let gfn = Gfn((cycle * 7) % 128);
        let tag = [(cycle as u8).wrapping_mul(3).wrapping_add(1); 16];

        pool.write_page_slice(f1, gfn, 0, &tag, &store)
            .expect("write f1");
        let (_, p1) = pool.read_page(f1, gfn, &store).expect("read f1");
        assert_eq!(&p1[0..16], &tag);

        let mut expected_base = [0u8; PAGE_SIZE_4K];
        DeterministicNvmeStore::fill_deterministic_page(base, gfn, &mut expected_base);
        let (m2, p2) = pool.read_page(f2, gfn, &store).expect("read f2");
        assert!(m2.is_shared_base);
        assert_eq!(p2.as_slice(), expected_base.as_slice());

        // Trigger clean eviction pressure every 5th cycle.
        if cycle % 5 == 0 {
            for cold in 200..240u64 {
                let _ = pool.read_page(f2, Gfn(cold), &store).expect("cold read");
            }
        }

        let r1 = pool.destroy_fork(f1).expect("destroy f1");
        assert_eq!(r1.reclaimed_private_frames, 1);
        let r2 = pool.destroy_fork(f2).expect("destroy f2");
        assert_eq!(r2.reclaimed_private_frames, 0);
        assert_eq!(pool.base_refcount(base).unwrap(), 0);
        pool.verify_conservation().expect("cycle conservation");
    }

    pool.unregister_base(linux_base).expect("unregister linux");
    pool.unregister_base(win_base).expect("unregister windows");
    pool.verify_conservation().expect("post-churn conservation");
    let tel = pool.telemetry();
    assert_eq!(tel.free_frames, capacity);
    assert_eq!(tel.shared_resident_frames, 0);
    assert_eq!(tel.private_cow_frames, 0);
    assert_eq!(tel.active_forks, 0);
    assert_eq!(tel.registered_bases, 0);
    assert!(tel.clean_base_evictions > 0);
    assert_eq!(tel.cow_copies, 100);

    // Built-in kernel selftest entry point must also pass with > 5x dedup and 0 leaked frames.
    let report = run_selftest().expect("run_selftest passes");
    assert!(report.conservation_verified);
    assert_eq!(report.leaked_frames, 0);
    assert_eq!(report.linux_forks_tested, 8);
    assert_eq!(report.windows_forks_tested, 4);
    assert!(report.peak_dedup_ratio_x100 > 500);
    assert!(report.clean_base_evictions > 0);
    assert!(report.blocked_invalid_probes >= 4);
}
