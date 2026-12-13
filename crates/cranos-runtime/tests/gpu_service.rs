use cranos_runtime::gpu_service::{
    BLOB_PAGE_SIZE, BlobCacheMode, BlobQuarantineReason, BlobSpec, GpuServiceBroker,
    MAX_CONTEXTS_PER_CLIENT, ShmWindow, VIRTIO_GPU_CAPSET_VENUS, VIRTIO_GPU_SHM_ID_HOST_VISIBLE,
};

#[test]
fn parallel_isolated_clients_map_disjoint_blobs_and_export_frames() {
    let mut broker = GpuServiceBroker::new(512 << 20, 4).unwrap();
    let chrome_shm = ShmWindow::new(0x1_0000_0000, 128 << 20).unwrap();
    let steam_shm = ShmWindow::new(0x1_0000_0000, 256 << 20).unwrap();

    // VirtIO 1.2 SHM MMIO register check
    assert_eq!(chrome_shm.read_mmio_reg(VIRTIO_GPU_SHM_ID_HOST_VISIBLE, 0x0B0), 128 << 20);
    assert_eq!(chrome_shm.read_mmio_reg(VIRTIO_GPU_SHM_ID_HOST_VISIBLE, 0x0B4), 0);
    assert_eq!(chrome_shm.read_mmio_reg(VIRTIO_GPU_SHM_ID_HOST_VISIBLE, 0x0B8), 0);
    assert_eq!(chrome_shm.read_mmio_reg(VIRTIO_GPU_SHM_ID_HOST_VISIBLE, 0x0BC), 1);
    assert_eq!(chrome_shm.read_mmio_reg(0, 0x0B0), u32::MAX);
    assert_eq!(chrome_shm.read_mmio_reg(2, 0x0BC), u32::MAX);

    let chrome = broker.register_client(chrome_shm, 64 << 20).unwrap();
    let steam = broker.register_client(steam_shm, 128 << 20).unwrap();
    assert_ne!(chrome.client_generation, steam.client_generation);

    broker.create_venus_context(chrome, 1, VIRTIO_GPU_CAPSET_VENUS).unwrap();
    broker.create_venus_context(steam, 1, VIRTIO_GPU_CAPSET_VENUS).unwrap();
    // Non-Venus capset rejected
    assert!(broker.create_venus_context(chrome, 2, 1).is_err());

    let c_map = broker
        .map_blob(
            chrome,
            BlobSpec {
                resource_id: 10,
                context_id: 1,
                guest_offset: 0,
                service_offset: 0,
                size: 8 << 20,
                cache_mode: BlobCacheMode::WriteCombining,
            },
        )
        .unwrap();
    assert_eq!(c_map.guest_gpa, 0x1_0000_0000);

    // A compromised worker trying to hand Steam the same service-slab pages as Chrome must fail.
    assert!(
        broker
            .map_blob(
                steam,
                BlobSpec {
                    resource_id: 10,
                    context_id: 1,
                    guest_offset: 0,
                    service_offset: 4 << 20, // overlaps Chrome's 0..8 MiB
                    size: 8 << 20,
                    cache_mode: BlobCacheMode::Cached,
                },
            )
            .is_err()
    );

    // Disjoint service-slab region succeeds for Steam in parallel.
    let s_map = broker
        .map_blob(
            steam,
            BlobSpec {
                resource_id: 10,
                context_id: 1,
                guest_offset: 0,
                service_offset: 16 << 20,
                size: 16 << 20,
                cache_mode: BlobCacheMode::Cached,
            },
        )
        .unwrap();
    assert_eq!(s_map.service_offset, 16 << 20);

    // Present export requires a completed fence and valid RGBA8 bounds.
    assert!(broker.export_present_surface(steam, 10, 1920, 1080, 1920 * 4, 1).is_err());
    broker.complete_fence(steam, 1).unwrap();
    assert!(broker.complete_fence(steam, 1).is_err()); // non-monotonic rejected
    let surf = broker
        .export_present_surface(steam, 10, 1920, 1080, 1920 * 4, 1)
        .unwrap();
    assert_eq!(surf.service_offset, 16 << 20);
    assert_eq!(surf.size, 1920 * 1080 * 4);
}

#[test]
fn two_phase_npt_flush_blocks_recycling_until_confirmed_and_quarantines_unconfirmed_slabs() {
    let mut broker = GpuServiceBroker::new(64 << 20, 4).unwrap();
    let shm = ShmWindow::new(0x2_0000_0000, 32 << 20).unwrap();
    let c1 = broker.register_client(shm, 16 << 20).unwrap();
    let c2 = broker.register_client(shm, 16 << 20).unwrap();
    broker.create_venus_context(c1, 1, VIRTIO_GPU_CAPSET_VENUS).unwrap();
    broker.create_venus_context(c2, 1, VIRTIO_GPU_CAPSET_VENUS).unwrap();

    broker
        .map_blob(
            c1,
            BlobSpec {
                resource_id: 1,
                context_id: 1,
                guest_offset: 0,
                service_offset: 0,
                size: 4 << 20,
                cache_mode: BlobCacheMode::Cached,
            },
        )
        .unwrap();

    let unmap = broker.unmap_blob(c1, 1).unwrap();
    assert_eq!(broker.pending_flush_count(), 1);

    // Before NPT + TLB flush is confirmed, neither c1's guest SHM offset nor c2's service slab
    // offset may be reused.
    assert!(
        broker
            .map_blob(
                c1,
                BlobSpec {
                    resource_id: 2,
                    context_id: 1,
                    guest_offset: 0,
                    service_offset: 8 << 20,
                    size: 4 << 20,
                    cache_mode: BlobCacheMode::Cached,
                },
            )
            .is_err()
    );
    assert!(
        broker
            .map_blob(
                c2,
                BlobSpec {
                    resource_id: 1,
                    context_id: 1,
                    guest_offset: 0,
                    service_offset: 0,
                    size: 4 << 20,
                    cache_mode: BlobCacheMode::Cached,
                },
            )
            .is_err()
    );

    // Confirm flush -> now recycling succeeds cleanly.
    broker.confirm_revocation_flushed(unmap.revocation_id).unwrap();
    assert_eq!(broker.pending_flush_count(), 0);
    broker
        .map_blob(
            c2,
            BlobSpec {
                resource_id: 1,
                context_id: 1,
                guest_offset: 0,
                service_offset: 0,
                size: 4 << 20,
                cache_mode: BlobCacheMode::Cached,
            },
        )
        .unwrap();

    // Now unmap c2's blob and quarantine due to unconfirmed NPT flush.
    let unmap2 = broker.unmap_blob(c2, 1).unwrap();
    let q = broker
        .quarantine_revocation(unmap2.revocation_id, BlobQuarantineReason::UnconfirmedNptFlush)
        .unwrap();
    assert_eq!(q.grant, c2);
    assert_eq!(q.guest_offset, 0);
    assert_eq!(q.service_offset, 0);
    assert_eq!(q.size, 4 << 20);
    assert_eq!(broker.quarantined_slabs().len(), 1);

    // Same live client c2 CANNOT remap the quarantined guest SHM interval (0..4 MiB) to a fresh
    // service slab because its guest TLB flush was unconfirmed.
    assert!(
        broker
            .map_blob(
                c2,
                BlobSpec {
                    resource_id: 2,
                    context_id: 1,
                    guest_offset: 0,
                    service_offset: 12 << 20,
                    size: BLOB_PAGE_SIZE,
                    cache_mode: BlobCacheMode::Cached,
                },
            )
            .is_err()
    );
    // A disjoint guest SHM interval on a fresh service slab still works for c2.
    broker
        .map_blob(
            c2,
            BlobSpec {
                resource_id: 2,
                context_id: 1,
                guest_offset: 4 << 20,
                service_offset: 12 << 20,
                size: BLOB_PAGE_SIZE,
                cache_mode: BlobCacheMode::Cached,
            },
        )
        .unwrap();

    // Quarantined range stays blocked even after a full GPU-service restart!
    let _ = broker.restart_service().unwrap();
    let c3 = broker.register_client(shm, 16 << 20).unwrap();
    broker.create_venus_context(c3, 1, VIRTIO_GPU_CAPSET_VENUS).unwrap();
    assert!(
        broker
            .map_blob(
                c3,
                BlobSpec {
                    resource_id: 1,
                    context_id: 1,
                    guest_offset: 0,
                    service_offset: 2 << 20, // inside quarantined 0..4 MiB
                    size: BLOB_PAGE_SIZE,
                    cache_mode: BlobCacheMode::Cached,
                },
            )
            .is_err()
    );
    // Clean non-quarantined range at 4 MiB still succeeds.
    broker
        .map_blob(
            c3,
            BlobSpec {
                resource_id: 1,
                context_id: 1,
                guest_offset: 0,
                service_offset: 4 << 20,
                size: BLOB_PAGE_SIZE,
                cache_mode: BlobCacheMode::Cached,
            },
        )
        .unwrap();
}

#[test]
fn renderer_crash_and_service_restart_isolate_siblings_and_reject_stale_grants() {
    let mut broker = GpuServiceBroker::new(64 << 20, 4).unwrap();
    let shm = ShmWindow::new(0x1_0000_0000, 32 << 20).unwrap();

    let chrome = broker.register_client(shm, 16 << 20).unwrap();
    let steam = broker.register_client(shm, 16 << 20).unwrap();
    broker.create_venus_context(chrome, 1, VIRTIO_GPU_CAPSET_VENUS).unwrap();
    broker.create_venus_context(steam, 1, VIRTIO_GPU_CAPSET_VENUS).unwrap();

    broker
        .map_blob(
            chrome,
            BlobSpec {
                resource_id: 5,
                context_id: 1,
                guest_offset: 0,
                service_offset: 0,
                size: 2 << 20,
                cache_mode: BlobCacheMode::Cached,
            },
        )
        .unwrap();
    broker
        .map_blob(
            steam,
            BlobSpec {
                resource_id: 7,
                context_id: 1,
                guest_offset: 0,
                service_offset: 8 << 20,
                size: 4 << 20,
                cache_mode: BlobCacheMode::Cached,
            },
        )
        .unwrap();

    // Chrome's renderer crashes: its blobs revoke into PendingFlush; stale Chrome grant rejected.
    let revoked = broker.revoke_client(chrome).unwrap();
    assert_eq!(revoked.len(), 1);
    assert_eq!(revoked[0].grant, chrome);
    assert_eq!(revoked[0].resource_id, 5);
    assert!(broker.complete_fence(chrome, 1).is_err());
    assert!(broker.revoke_client(chrome).is_err());

    // Steam continues uninterrupted.
    broker.complete_fence(steam, 42).unwrap();
    assert!(broker.export_present_surface(steam, 7, 640, 480, 640 * 4, 42).is_ok());

    // New Chrome instance gets a strictly new client_generation (never reusing chrome's grant).
    let chrome_restarted = broker.register_client(shm, 16 << 20).unwrap();
    assert_ne!(chrome_restarted.client_generation, chrome.client_generation);
    assert!(broker.complete_fence(chrome, 2).is_err());

    // Full GPU-service VM restart bumps service_generation and revokes all live clients.
    let gen_before = broker.service_generation();
    let svc_revoked = broker.restart_service().unwrap();
    assert_eq!(broker.service_generation(), gen_before + 1);
    assert_eq!(svc_revoked.len(), 1);
    assert_eq!(svc_revoked[0].grant, steam);
    assert_eq!(broker.active_client_count(), 0);
    assert!(broker.complete_fence(steam, 43).is_err());
    assert!(broker.complete_fence(chrome_restarted, 1).is_err());
}

#[test]
fn wrapped_ranges_quotas_and_unaligned_requests_are_rejected() {
    assert!(ShmWindow::new(u64::MAX - 0xFFF, 0x2000).is_err());
    assert!(ShmWindow::new(0x1001, 0x2000).is_err());
    assert!(GpuServiceBroker::new(4095, 4).is_err());

    let mut broker = GpuServiceBroker::new(16 << 20, 2).unwrap();
    let shm = ShmWindow::new(0x1_0000_0000, 16 << 20).unwrap();
    let c1 = broker.register_client(shm, 4 << 20).unwrap();
    let _c2 = broker.register_client(shm, 4 << 20).unwrap();
    // Third client exceeds bounded max_clients=2.
    assert!(broker.register_client(shm, 4 << 20).is_err());

    broker.create_venus_context(c1, 1, VIRTIO_GPU_CAPSET_VENUS).unwrap();
    // Wrapped guest_offset + size
    assert!(
        broker
            .map_blob(
                c1,
                BlobSpec {
                    resource_id: 1,
                    context_id: 1,
                    guest_offset: u64::MAX - 0xFFF,
                    service_offset: 0,
                    size: 0x2000,
                    cache_mode: BlobCacheMode::Cached,
                },
            )
            .is_err()
    );
    // Wrapped service_offset + size
    assert!(
        broker
            .map_blob(
                c1,
                BlobSpec {
                    resource_id: 1,
                    context_id: 1,
                    guest_offset: 0,
                    service_offset: u64::MAX - 0xFFF,
                    size: 0x2000,
                    cache_mode: BlobCacheMode::Cached,
                },
            )
            .is_err()
    );
    // Exceeds per-client 4 MiB quota
    assert!(
        broker
            .map_blob(
                c1,
                BlobSpec {
                    resource_id: 1,
                    context_id: 1,
                    guest_offset: 0,
                    service_offset: 0,
                    size: 8 << 20,
                    cache_mode: BlobCacheMode::Cached,
                },
            )
            .is_err()
    );
}

#[test]
fn present_rejects_fence_predating_blob_mapping_and_context_list_is_bounded() {
    let mut broker = GpuServiceBroker::new(64 << 20, 4).unwrap();
    let shm = ShmWindow::new(0x1_0000_0000, 32 << 20).unwrap();
    let client = broker.register_client(shm, 16 << 20).unwrap();

    // Context count is strictly bounded per client grant.
    for id in 1..=(MAX_CONTEXTS_PER_CLIENT as u32) {
        broker.create_venus_context(client, id, VIRTIO_GPU_CAPSET_VENUS).unwrap();
    }
    assert!(
        broker
            .create_venus_context(client, (MAX_CONTEXTS_PER_CLIENT as u32) + 1, VIRTIO_GPU_CAPSET_VENUS)
            .is_err()
    );

    // Complete fence 10 BEFORE mapping resource 1.
    broker.complete_fence(client, 10).unwrap();
    broker
        .map_blob(
            client,
            BlobSpec {
                resource_id: 1,
                context_id: 1,
                guest_offset: 0,
                service_offset: 0,
                size: 4 << 20,
                cache_mode: BlobCacheMode::Cached,
            },
        )
        .unwrap();

    // Exporting resource 1 using old fence 10 (which predates the mapping) must be rejected.
    assert!(broker.export_present_surface(client, 1, 64, 64, 256, 10).is_err());

    // Completing fence 11 AFTER the mapping allows export.
    broker.complete_fence(client, 11).unwrap();
    assert!(broker.export_present_surface(client, 1, 64, 64, 256, 11).is_ok());

    // Unmapping, confirming flush, and remapping resource 1 requires a fence > 11.
    let u = broker.unmap_blob(client, 1).unwrap();
    broker.confirm_revocation_flushed(u.revocation_id).unwrap();
    broker
        .map_blob(
            client,
            BlobSpec {
                resource_id: 1,
                context_id: 1,
                guest_offset: 0,
                service_offset: 0,
                size: 4 << 20,
                cache_mode: BlobCacheMode::Cached,
            },
        )
        .unwrap();
    assert!(broker.export_present_surface(client, 1, 64, 64, 256, 11).is_err());
    broker.complete_fence(client, 12).unwrap();
    assert!(broker.export_present_surface(client, 1, 64, 64, 256, 12).is_ok());
}
