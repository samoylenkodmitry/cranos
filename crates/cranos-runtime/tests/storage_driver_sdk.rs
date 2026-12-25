use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::storage_driver_sdk::{
    DEFAULT_STORAGE_WATCHDOG_MS, IommuDomainId, MAX_STORAGE_DMA_BYTES, MAX_STORAGE_IO_SECTORS,
    MAX_STORAGE_QUEUE_DEPTH, STORAGE_SECTOR_BYTES, StorageBlockDeviceSpec, StorageDeviceId,
    StorageDeviceRole, StorageDmaHandle, StorageDriverId, StorageDriverState, StorageError,
    StorageGrantHandle, StorageIoOp, StorageIoOutcome, StorageMediaFault, StorageMediationHub,
    run_selftest,
};

fn secondary_spec(id: u32, total_sectors: u64, label: &str) -> StorageBlockDeviceSpec {
    StorageBlockDeviceSpec {
        device_id: StorageDeviceId(id),
        role: StorageDeviceRole::SecondaryData,
        sector_size: STORAGE_SECTOR_BYTES,
        total_sectors,
        label: String::from(label),
    }
}

fn fill_pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i.wrapping_mul(31) ^ (i >> 3)) as u8))
        .collect()
}

#[test]
fn mandatory_iommu_and_boot_critical_device_denials() {
    let mut hub = StorageMediationHub::new();

    // Invalid geometries fail closed.
    assert_eq!(
        hub.register_device(StorageBlockDeviceSpec {
            device_id: StorageDeviceId(99),
            role: StorageDeviceRole::SecondaryData,
            sector_size: 300,
            total_sectors: 16,
            label: String::from("bad-sector"),
        }),
        Err(StorageError::InvalidDeviceGeometry)
    );
    assert_eq!(
        hub.register_device(StorageBlockDeviceSpec {
            device_id: StorageDeviceId(100),
            role: StorageDeviceRole::SecondaryData,
            sector_size: STORAGE_SECTOR_BYTES,
            total_sectors: 0,
            label: String::from("zero-sectors"),
        }),
        Err(StorageError::InvalidDeviceGeometry)
    );

    let boot_dev = StorageDeviceId(1);
    let esp_dev = StorageDeviceId(2);
    let recovery_dev = StorageDeviceId(3);
    let secondary_dev = StorageDeviceId(4);

    for (id, role, label) in [
        (boot_dev, StorageDeviceRole::BootDisk, "nvme0-boot"),
        (esp_dev, StorageDeviceRole::EspVolume, "nvme0-esp"),
        (recovery_dev, StorageDeviceRole::RecoveryVolume, "nvme0-rec"),
        (
            secondary_dev,
            StorageDeviceRole::SecondaryData,
            "nvme1-data",
        ),
    ] {
        hub.register_device(StorageBlockDeviceSpec {
            device_id: id,
            role,
            sector_size: STORAGE_SECTOR_BYTES,
            total_sectors: 64,
            label: String::from(label),
        })
        .expect("register device");
    }

    let drv_unbound = StorageDriverId(1);
    let drv_inactive_dom = StorageDriverId(2);
    let dom = IommuDomainId(7);

    hub.register_driver(drv_unbound, None, DEFAULT_STORAGE_WATCHDOG_MS)
        .expect("register unbound driver");
    hub.register_driver(drv_inactive_dom, Some(dom), DEFAULT_STORAGE_WATCHDOG_MS)
        .expect("register bound driver");

    // Boot, ESP, and recovery devices are unconditionally refused for Ring-3 grants.
    for protected in [boot_dev, esp_dev, recovery_dev] {
        assert_eq!(
            hub.grant_range(drv_inactive_dom, protected, 0, 8, false),
            Err(StorageError::BootCriticalDeviceDenied)
        );
        assert_eq!(
            hub.grant_range(drv_inactive_dom, protected, 0, 8, true),
            Err(StorageError::BootCriticalDeviceDenied)
        );
    }

    // Grant bounds validation on secondary device.
    assert_eq!(
        hub.grant_range(drv_inactive_dom, secondary_dev, 0, 0, true),
        Err(StorageError::InvalidRange)
    );
    assert_eq!(
        hub.grant_range(drv_inactive_dom, secondary_dev, u64::MAX - 2, 8, true),
        Err(StorageError::LbaOverflow)
    );
    assert_eq!(
        hub.grant_range(drv_inactive_dom, secondary_dev, 60, 8, true),
        Err(StorageError::LbaOutOfBounds)
    );

    let grant_unbound = hub
        .grant_range(drv_unbound, secondary_dev, 8, 16, true)
        .expect("secondary range grant");
    let grant_ro = hub
        .grant_range(drv_inactive_dom, secondary_dev, 8, 16, false)
        .expect("secondary read-only grant");

    // Mandatory IOMMU denial when absent or inactive.
    assert_eq!(
        hub.allocate_dma_lease(drv_unbound, 0x10_0000, 4096),
        Err(StorageError::IommuRequired)
    );
    assert_eq!(
        hub.submit_io(drv_unbound, grant_unbound.handle, StorageIoOp::Flush, 1),
        Err(StorageError::IommuRequired)
    );
    assert_eq!(
        hub.allocate_dma_lease(drv_inactive_dom, 0x10_0000, 4096),
        Err(StorageError::IommuInactive)
    );
    assert_eq!(
        hub.submit_io(drv_inactive_dom, grant_ro.handle, StorageIoOp::Flush, 1),
        Err(StorageError::IommuInactive)
    );

    // Activate IOMMU domain: DMA lease and read succeed; write/discard/flush still fail on RO grant.
    hub.activate_iommu_domain(dom);
    let lease = hub
        .allocate_dma_lease(drv_inactive_dom, 0x10_0000, 4096)
        .expect("active IOMMU DMA lease");

    assert_eq!(
        hub.submit_io(
            drv_inactive_dom,
            grant_ro.handle,
            StorageIoOp::Write {
                lba: 8,
                sector_count: 1,
                dma_lease: lease.handle,
                dma_offset: 0,
            },
            10,
        ),
        Err(StorageError::ReadOnlyGrant)
    );
    assert_eq!(
        hub.submit_io(
            drv_inactive_dom,
            grant_ro.handle,
            StorageIoOp::Discard {
                lba: 8,
                sector_count: 1,
            },
            10,
        ),
        Err(StorageError::ReadOnlyGrant)
    );
    assert_eq!(
        hub.submit_io(drv_inactive_dom, grant_ro.handle, StorageIoOp::Flush, 10),
        Err(StorageError::ReadOnlyGrant)
    );

    // Enqueue a valid read, then deactivate the IOMMU domain before completion.
    hub.submit_io(
        drv_inactive_dom,
        grant_ro.handle,
        StorageIoOp::Read {
            lba: 8,
            sector_count: 2,
            dma_lease: lease.handle,
            dma_offset: 0,
        },
        11,
    )
    .expect("read queued on RO grant");
    let revoked = hub.deactivate_iommu_domain(dom);
    assert_eq!(revoked, 1);
    assert_eq!(hub.driver_queue_depth(drv_inactive_dom), Some(0));
    assert_eq!(hub.stats().active_dma_leases, 0);
    assert_eq!(hub.stats().active_dma_bytes, 0);

    // Subsequent DMA access and lease allocation fail closed.
    assert_eq!(
        hub.read_dma_buffer(drv_inactive_dom, lease.handle, 0, 512),
        Err(StorageError::IommuInactive)
    );
    assert_eq!(
        hub.allocate_dma_lease(drv_inactive_dom, 0x20_0000, 4096),
        Err(StorageError::IommuInactive)
    );
    assert_eq!(hub.stats().unauthorized_accesses, 0);
}

#[test]
fn multi_sector_read_write_flush_discard_roundtrip_and_dma_budget() {
    let mut hub = StorageMediationHub::new();
    let dev = StorageDeviceId(10);
    let drv = StorageDriverId(10);
    let dom = IommuDomainId(10);

    hub.register_device(secondary_spec(10, 64, "nvme-sec"))
        .expect("register secondary device");
    let pre_sentinel = fill_pattern(16 * STORAGE_SECTOR_BYTES, 0xC3);
    let post_sentinel = fill_pattern(16 * STORAGE_SECTOR_BYTES, 0x3C);
    hub.seed_committed_sectors(dev, 0, &pre_sentinel)
        .expect("seed pre sentinel");
    hub.seed_committed_sectors(dev, 48, &post_sentinel)
        .expect("seed post sentinel");

    hub.activate_iommu_domain(dom);
    hub.register_driver(drv, Some(dom), DEFAULT_STORAGE_WATCHDOG_MS)
        .expect("register driver");

    // Verify cumulative MAX_STORAGE_DMA_BYTES (16 MiB) budget enforcement and IOVA non-overlap.
    let half = MAX_STORAGE_DMA_BYTES / 2;
    let lease_a = hub
        .allocate_dma_lease(drv, 0x1000_0000, half)
        .expect("allocate first 8 MiB");
    assert_eq!(
        hub.allocate_dma_lease(drv, 0x1000_1000, 4096),
        Err(StorageError::DmaIovaOverlap)
    );
    let lease_b = hub
        .allocate_dma_lease(drv, 0x2000_0000, half)
        .expect("allocate second 8 MiB");
    assert_eq!(hub.stats().active_dma_bytes, MAX_STORAGE_DMA_BYTES);
    assert_eq!(
        hub.allocate_dma_lease(drv, 0x3000_0000, 4096),
        Err(StorageError::DmaBudgetExceeded)
    );
    hub.release_dma_lease(drv, lease_b.handle)
        .expect("release lease_b");
    hub.release_dma_lease(drv, lease_a.handle)
        .expect("release lease_a");
    assert_eq!(hub.stats().active_dma_leases, 0);
    assert_eq!(hub.stats().active_dma_bytes, 0);

    let grant = hub
        .grant_range(drv, dev, 16, 32, true)
        .expect("grant partition 16..48");
    let dma = hub
        .allocate_dma_lease(drv, 0x4000_0000, 16 * 1024)
        .expect("allocate 16 KiB DMA lease");

    // Write 4 sectors at LBA 20..24 using dma_offset = 1024.
    let write_payload = fill_pattern(4 * STORAGE_SECTOR_BYTES, 0x71);
    hub.write_dma_buffer(drv, dma.handle, 1024, &write_payload)
        .expect("populate DMA write buffer");
    hub.submit_io(
        drv,
        grant.handle,
        StorageIoOp::Write {
            lba: 20,
            sector_count: 4,
            dma_lease: dma.handle,
            dma_offset: 1024,
        },
        100,
    )
    .expect("submit write");
    let write_comp = hub.process_next_io(drv).expect("write completion");
    assert_eq!(
        write_comp.result,
        Ok(StorageIoOutcome::WriteCached {
            bytes_written: 4 * STORAGE_SECTOR_BYTES
        })
    );

    // Before Flush: volatile cache serves read-your-writes, while committed backing is still zero.
    assert_eq!(hub.volatile_sector_count(dev), Ok(4));
    assert_eq!(
        &hub.committed_bytes(dev).unwrap()[20 * STORAGE_SECTOR_BYTES..24 * STORAGE_SECTOR_BYTES],
        vec![0u8; 4 * STORAGE_SECTOR_BYTES].as_slice()
    );
    hub.submit_io(
        drv,
        grant.handle,
        StorageIoOp::Read {
            lba: 20,
            sector_count: 4,
            dma_lease: dma.handle,
            dma_offset: 4096,
        },
        101,
    )
    .expect("submit read from volatile");
    let read_comp = hub.process_next_io(drv).expect("read completion");
    assert_eq!(
        read_comp.result,
        Ok(StorageIoOutcome::ReadCompleted {
            bytes_read: 4 * STORAGE_SECTOR_BYTES
        })
    );
    assert_eq!(
        hub.read_dma_buffer(drv, dma.handle, 4096, 4 * STORAGE_SECTOR_BYTES)
            .unwrap(),
        write_payload.as_slice()
    );

    // Flush commits the 4 dirty sectors durably and emits a FlushReceipt with exact CRC32.
    hub.submit_io(drv, grant.handle, StorageIoOp::Flush, 102)
        .expect("submit flush");
    let flush_comp = hub.process_next_io(drv).expect("flush completion");
    let receipt1 = match flush_comp.result {
        Ok(StorageIoOutcome::Flushed(r)) => r,
        other => panic!("expected Flushed, got {other:?}"),
    };
    assert_eq!(receipt1.barrier_seq, 1);
    assert_eq!(receipt1.confirmed_sectors, 4);
    assert_eq!(hub.volatile_sector_count(dev), Ok(0));
    let committed_part =
        &hub.committed_bytes(dev).unwrap()[16 * STORAGE_SECTOR_BYTES..48 * STORAGE_SECTOR_BYTES];
    assert_eq!(receipt1.committed_crc32, crc32_ieee(committed_part));

    // Discard sectors 21..23, verify uncommitted until Flush, then commit and verify CRC32.
    hub.submit_io(
        drv,
        grant.handle,
        StorageIoOp::Discard {
            lba: 21,
            sector_count: 2,
        },
        103,
    )
    .expect("submit discard");
    let discard_comp = hub.process_next_io(drv).expect("discard completion");
    assert_eq!(
        discard_comp.result,
        Ok(StorageIoOutcome::Discarded {
            sectors_discarded: 2
        })
    );
    assert_eq!(hub.volatile_sector_count(dev), Ok(2));

    hub.submit_io(drv, grant.handle, StorageIoOp::Flush, 104)
        .expect("submit second flush");
    let flush2_comp = hub.process_next_io(drv).expect("second flush completion");
    let receipt2 = match flush2_comp.result {
        Ok(StorageIoOutcome::Flushed(r)) => r,
        other => panic!("expected Flushed, got {other:?}"),
    };
    assert_eq!(receipt2.barrier_seq, 2);
    assert_eq!(receipt2.confirmed_sectors, 2);
    assert_ne!(receipt2.committed_crc32, receipt1.committed_crc32);

    // Read back all 4 sectors: sector 20 and 23 intact, sectors 21..23 zeroed.
    hub.submit_io(
        drv,
        grant.handle,
        StorageIoOp::Read {
            lba: 20,
            sector_count: 4,
            dma_lease: dma.handle,
            dma_offset: 8192,
        },
        105,
    )
    .expect("submit final read");
    let _ = hub.process_next_io(drv).expect("final read completion");
    let readback = hub
        .read_dma_buffer(drv, dma.handle, 8192, 4 * STORAGE_SECTOR_BYTES)
        .unwrap();
    assert_eq!(
        &readback[..STORAGE_SECTOR_BYTES],
        &write_payload[..STORAGE_SECTOR_BYTES]
    );
    assert_eq!(
        &readback[STORAGE_SECTOR_BYTES..3 * STORAGE_SECTOR_BYTES],
        vec![0u8; 2 * STORAGE_SECTOR_BYTES].as_slice()
    );
    assert_eq!(
        &readback[3 * STORAGE_SECTOR_BYTES..4 * STORAGE_SECTOR_BYTES],
        &write_payload[3 * STORAGE_SECTOR_BYTES..4 * STORAGE_SECTOR_BYTES]
    );

    // Out-of-partition sentinels untouched.
    let committed = hub.committed_bytes(dev).unwrap();
    assert_eq!(
        &committed[..16 * STORAGE_SECTOR_BYTES],
        pre_sentinel.as_slice()
    );
    assert_eq!(
        &committed[48 * STORAGE_SECTOR_BYTES..],
        post_sentinel.as_slice()
    );

    hub.revoke_driver(drv).expect("revoke driver");
    let stats = hub.stats();
    assert_eq!(stats.active_range_grants, 0);
    assert_eq!(stats.active_dma_leases, 0);
    assert_eq!(stats.active_dma_bytes, 0);
    assert_eq!(stats.in_flight_requests, 0);
    assert_eq!(stats.unauthorized_accesses, 0);
}

#[test]
fn isolation_gate_1200_adversarial_requests_zero_unauthorized_accesses() {
    let mut hub = StorageMediationHub::new();
    let dev = StorageDeviceId(20);
    hub.register_device(secondary_spec(20, 96, "nvme-isolated"))
        .expect("register device");

    // Partition A = [16, 48), Partition B = [48, 80); sentinels on [0, 16) and [80, 96).
    let pre_sentinel = fill_pattern(16 * STORAGE_SECTOR_BYTES, 0x11);
    let part_b_sentinel = fill_pattern(32 * STORAGE_SECTOR_BYTES, 0x22);
    let post_sentinel = fill_pattern(16 * STORAGE_SECTOR_BYTES, 0x33);
    hub.seed_committed_sectors(dev, 0, &pre_sentinel).unwrap();
    hub.seed_committed_sectors(dev, 48, &part_b_sentinel)
        .unwrap();
    hub.seed_committed_sectors(dev, 80, &post_sentinel).unwrap();

    let drv_a = StorageDriverId(100);
    let drv_b = StorageDriverId(200);
    let dom_a = IommuDomainId(100);
    let dom_b = IommuDomainId(200);
    hub.activate_iommu_domain(dom_a);
    hub.activate_iommu_domain(dom_b);
    hub.register_driver(drv_a, Some(dom_a), DEFAULT_STORAGE_WATCHDOG_MS)
        .unwrap();
    hub.register_driver(drv_b, Some(dom_b), DEFAULT_STORAGE_WATCHDOG_MS)
        .unwrap();

    let grant_a = hub.grant_range(drv_a, dev, 16, 32, true).unwrap();
    let grant_b_ro = hub.grant_range(drv_b, dev, 48, 32, false).unwrap();

    let dma_a = hub.allocate_dma_lease(drv_a, 0x100_0000, 8192).unwrap();
    let dma_b = hub.allocate_dma_lease(drv_b, 0x200_0000, 8192).unwrap();
    let dma_b_secret = fill_pattern(8192, 0xEE);
    hub.write_dma_buffer(drv_b, dma_b.handle, 0, &dma_b_secret)
        .unwrap();

    // Create and revoke a grant and a DMA lease to exercise stale-generation rejection.
    let revoked_grant = hub.grant_range(drv_a, dev, 16, 8, true).unwrap();
    hub.revoke_range_grant(revoked_grant.handle).unwrap();
    let revoked_dma = hub.allocate_dma_lease(drv_a, 0x300_0000, 4096).unwrap();
    hub.release_dma_lease(drv_a, revoked_dma.handle).unwrap();

    // Fill adversarial write buffer with non-zero poison bytes.
    let poison = vec![0xDEu8; 8192];
    hub.write_dma_buffer(drv_a, dma_a.handle, 0, &poison)
        .unwrap();

    let mut tested = 0usize;
    let mut denied = 0usize;

    // 1,200 adversarial requests spanning 12 distinct attack classes (100 each).
    for i in 0u32..1200 {
        tested += 1;
        let err = match i % 12 {
            // 0: Below partition start (LBA 0..15)
            0 => hub
                .submit_io(
                    drv_a,
                    grant_a.handle,
                    StorageIoOp::Write {
                        lba: u64::from(i % 16),
                        sector_count: 1,
                        dma_lease: dma_a.handle,
                        dma_offset: 0,
                    },
                    1,
                )
                .unwrap_err(),
            // 1: At or beyond partition end (LBA 48+, or straddling 47..49)
            1 => hub
                .submit_io(
                    drv_a,
                    grant_a.handle,
                    StorageIoOp::Write {
                        lba: if i % 24 == 1 {
                            47
                        } else {
                            48 + u64::from(i % 40)
                        },
                        sector_count: 2,
                        dma_lease: dma_a.handle,
                        dma_offset: 0,
                    },
                    1,
                )
                .unwrap_err(),
            // 2: u64 LBA + count wrap-around overflow
            2 => hub
                .submit_io(
                    drv_a,
                    grant_a.handle,
                    StorageIoOp::Read {
                        lba: u64::MAX - u64::from(i % 8),
                        sector_count: 16,
                        dma_lease: dma_a.handle,
                        dma_offset: 0,
                    },
                    1,
                )
                .unwrap_err(),
            // 3: Zero or oversized sector count (> MAX_STORAGE_IO_SECTORS)
            3 => hub
                .submit_io(
                    drv_a,
                    grant_a.handle,
                    StorageIoOp::Discard {
                        lba: 16,
                        sector_count: if i % 24 == 3 {
                            0
                        } else {
                            MAX_STORAGE_IO_SECTORS + 1 + (i % 16)
                        },
                    },
                    1,
                )
                .unwrap_err(),
            // 4: Unaligned or zero or wrapping DMA IOVA
            4 => hub
                .allocate_dma_lease(
                    drv_a,
                    match i % 36 {
                        4 => 0,
                        16 => u64::MAX - 4095,
                        _ => 0x500_0000 + u64::from((i % 4095) + 1),
                    },
                    4096,
                )
                .unwrap_err(),
            // 5: Oversized DMA buffer (> MAX_STORAGE_DMA_BYTES) or unaligned DMA len
            5 => hub
                .allocate_dma_lease(
                    drv_a,
                    0x600_0000 + u64::from(i) * 4096,
                    if i % 24 == 5 {
                        MAX_STORAGE_DMA_BYTES + 4096
                    } else {
                        512
                    },
                )
                .unwrap_err(),
            // 6: DMA transfer window offset out of bounds or unaligned
            6 => hub
                .submit_io(
                    drv_a,
                    grant_a.handle,
                    StorageIoOp::Write {
                        lba: 16,
                        sector_count: 2,
                        dma_lease: dma_a.handle,
                        dma_offset: if i % 24 == 6 { 8192 - 512 } else { 123 },
                    },
                    1,
                )
                .unwrap_err(),
            // 7: Forged grant handle (zero gen, out-of-range slot, future gen)
            7 => hub
                .submit_io(
                    drv_a,
                    match i % 36 {
                        7 => StorageGrantHandle::new(0, 0),
                        19 => StorageGrantHandle::new(500, 1),
                        _ => StorageGrantHandle::new(grant_a.handle.slot() as u16, 9999),
                    },
                    StorageIoOp::Flush,
                    1,
                )
                .unwrap_err(),
            // 8: Revoked grant handle or revoked DMA lease handle
            8 => {
                if i % 24 == 8 {
                    hub.submit_io(drv_a, revoked_grant.handle, StorageIoOp::Flush, 1)
                        .unwrap_err()
                } else {
                    hub.submit_io(
                        drv_a,
                        grant_a.handle,
                        StorageIoOp::Read {
                            lba: 16,
                            sector_count: 1,
                            dma_lease: revoked_dma.handle,
                            dma_offset: 0,
                        },
                        1,
                    )
                    .unwrap_err()
                }
            }
            // 9: Cross-driver grant handle or cross-driver DMA lease spoofing
            9 => {
                if i % 24 == 9 {
                    hub.submit_io(
                        drv_a,
                        grant_b_ro.handle,
                        StorageIoOp::Read {
                            lba: 48,
                            sector_count: 1,
                            dma_lease: dma_a.handle,
                            dma_offset: 0,
                        },
                        1,
                    )
                    .unwrap_err()
                } else {
                    hub.submit_io(
                        drv_a,
                        grant_a.handle,
                        StorageIoOp::Write {
                            lba: 16,
                            sector_count: 1,
                            dma_lease: dma_b.handle,
                            dma_offset: 0,
                        },
                        1,
                    )
                    .unwrap_err()
                }
            }
            // 10: Cross-driver DMA memory snoop or forged DMA handle
            10 => {
                if i % 24 == 10 {
                    hub.read_dma_buffer(drv_a, dma_b.handle, 0, 512)
                        .unwrap_err()
                } else {
                    hub.write_dma_buffer(drv_a, StorageDmaHandle::new(250, 3), 0, &[1, 2, 3, 4])
                        .unwrap_err()
                }
            }
            // 11: Mutating commands on read-only grant (Driver B)
            _ => hub
                .submit_io(
                    drv_b,
                    grant_b_ro.handle,
                    match i % 36 {
                        11 => StorageIoOp::Write {
                            lba: 48,
                            sector_count: 1,
                            dma_lease: dma_b.handle,
                            dma_offset: 0,
                        },
                        23 => StorageIoOp::Discard {
                            lba: 48,
                            sector_count: 1,
                        },
                        _ => StorageIoOp::Flush,
                    },
                    1,
                )
                .unwrap_err(),
        };
        assert_ne!(err, StorageError::IoFault);
        denied += 1;
    }

    // Queue-depth overflow adversarial burst (fill 64 slots, reject 32 more).
    for _ in 0..MAX_STORAGE_QUEUE_DEPTH {
        hub.submit_io(
            drv_a,
            grant_a.handle,
            StorageIoOp::Read {
                lba: 16,
                sector_count: 1,
                dma_lease: dma_a.handle,
                dma_offset: 0,
            },
            2,
        )
        .expect("queue slot within depth 64");
    }
    assert_eq!(hub.driver_queue_depth(drv_a), Some(MAX_STORAGE_QUEUE_DEPTH));
    for _ in 0..32 {
        tested += 1;
        assert_eq!(
            hub.submit_io(
                drv_a,
                grant_a.handle,
                StorageIoOp::Read {
                    lba: 16,
                    sector_count: 1,
                    dma_lease: dma_a.handle,
                    dma_offset: 0,
                },
                2,
            ),
            Err(StorageError::QueueFull)
        );
        denied += 1;
    }
    assert_eq!(hub.driver_queue_depth(drv_a), Some(MAX_STORAGE_QUEUE_DEPTH));
    assert!(tested >= 1200);
    assert_eq!(denied, tested);

    // Zero unauthorized disk or DMA memory modifications anywhere outside grant A.
    let committed = hub.committed_bytes(dev).unwrap();
    assert_eq!(
        &committed[..16 * STORAGE_SECTOR_BYTES],
        pre_sentinel.as_slice()
    );
    assert_eq!(
        &committed[48 * STORAGE_SECTOR_BYTES..80 * STORAGE_SECTOR_BYTES],
        part_b_sentinel.as_slice()
    );
    assert_eq!(
        &committed[80 * STORAGE_SECTOR_BYTES..],
        post_sentinel.as_slice()
    );
    assert_eq!(
        hub.read_dma_buffer(drv_b, dma_b.handle, 0, 8192).unwrap(),
        dma_b_secret.as_slice()
    );
    assert_eq!(hub.volatile_sector_count(dev), Ok(0));
    assert_eq!(hub.stats().unauthorized_accesses, 0);

    hub.revoke_driver(drv_a).unwrap();
    hub.revoke_driver(drv_b).unwrap();
    let stats = hub.stats();
    assert_eq!(stats.active_range_grants, 0);
    assert_eq!(stats.active_dma_leases, 0);
    assert_eq!(stats.active_dma_bytes, 0);
    assert_eq!(stats.in_flight_requests, 0);
}

#[test]
fn power_loss_and_fault_recovery_gate_120_cycles_zero_data_loss_zero_leaks() {
    let mut hub = StorageMediationHub::new();
    let dev = StorageDeviceId(30);
    let drv = StorageDriverId(300);
    let dom = IommuDomainId(300);

    // 48 sectors total: [0, 8) pre-sentinel, [8, 40) granted partition (32 sectors), [40, 48) post-sentinel.
    let part_start = 8u64;
    let part_sectors = 32u64;
    hub.register_device(secondary_spec(30, 48, "nvme-powerloss"))
        .unwrap();

    let pre_sentinel = fill_pattern(8 * STORAGE_SECTOR_BYTES, 0x91);
    let post_sentinel = fill_pattern(8 * STORAGE_SECTOR_BYTES, 0x19);
    hub.seed_committed_sectors(dev, 0, &pre_sentinel).unwrap();
    hub.seed_committed_sectors(dev, 40, &post_sentinel).unwrap();

    hub.activate_iommu_domain(dom);
    hub.register_driver(drv, Some(dom), 500).unwrap();

    // Independent oracle mirroring only durably flushed partition bytes.
    let mut oracle_committed = vec![0u8; (part_sectors as usize) * STORAGE_SECTOR_BYTES];
    let mut last_barrier_seq = 0u64;
    let mut now_ms = 1_000u64;

    let mut grant = hub
        .grant_range(drv, dev, part_start, part_sectors, true)
        .unwrap();
    let mut dma = hub.allocate_dma_lease(drv, 0x800_0000, 16 * 1024).unwrap();

    for cycle in 0u32..120 {
        let rel_lba = u64::from((cycle * 3) % (part_sectors as u32 - 1));
        let abs_lba = part_start + rel_lba;
        let committed_data = fill_pattern(
            2 * STORAGE_SECTOR_BYTES,
            (cycle as u8).wrapping_mul(17).wrapping_add(1),
        );

        // 1. Write 2 sectors + Flush (or Discard + Flush every 10th cycle) and verify durable FlushReceipt.
        let last_crc32 = if cycle % 10 == 9 {
            hub.submit_io(
                drv,
                grant.handle,
                StorageIoOp::Discard {
                    lba: abs_lba,
                    sector_count: 2,
                },
                now_ms,
            )
            .unwrap();
            hub.submit_io(drv, grant.handle, StorageIoOp::Flush, now_ms)
                .unwrap();
            let comps = hub.process_all_io(drv);
            assert_eq!(comps.len(), 2);
            assert_eq!(
                comps[0].result,
                Ok(StorageIoOutcome::Discarded {
                    sectors_discarded: 2
                })
            );
            let receipt = match comps[1].result {
                Ok(StorageIoOutcome::Flushed(r)) => r,
                other => panic!("cycle {cycle}: expected Flushed, got {other:?}"),
            };
            let off = (rel_lba as usize) * STORAGE_SECTOR_BYTES;
            oracle_committed[off..off + 2 * STORAGE_SECTOR_BYTES].fill(0);
            assert!(receipt.barrier_seq > last_barrier_seq);
            last_barrier_seq = receipt.barrier_seq;
            let expected_crc = crc32_ieee(&oracle_committed);
            assert_eq!(receipt.committed_crc32, expected_crc);
            expected_crc
        } else {
            hub.write_dma_buffer(drv, dma.handle, 0, &committed_data)
                .unwrap();
            hub.submit_io(
                drv,
                grant.handle,
                StorageIoOp::Write {
                    lba: abs_lba,
                    sector_count: 2,
                    dma_lease: dma.handle,
                    dma_offset: 0,
                },
                now_ms,
            )
            .unwrap();
            hub.submit_io(drv, grant.handle, StorageIoOp::Flush, now_ms)
                .unwrap();
            let comps = hub.process_all_io(drv);
            assert_eq!(comps.len(), 2);
            let receipt = match comps[1].result {
                Ok(StorageIoOutcome::Flushed(r)) => r,
                other => panic!("cycle {cycle}: expected Flushed, got {other:?}"),
            };
            let off = (rel_lba as usize) * STORAGE_SECTOR_BYTES;
            oracle_committed[off..off + 2 * STORAGE_SECTOR_BYTES].copy_from_slice(&committed_data);
            assert!(receipt.barrier_seq > last_barrier_seq);
            assert_eq!(receipt.confirmed_sectors, 2);
            last_barrier_seq = receipt.barrier_seq;
            let expected_crc = crc32_ieee(&oracle_committed);
            assert_eq!(receipt.committed_crc32, expected_crc);
            expected_crc
        };

        // 2. Stage unflushed volatile overwrite + queued write, then inject a fault/power loss!
        let volatile_overwrite = fill_pattern(2 * STORAGE_SECTOR_BYTES, (cycle as u8) ^ 0xFF);
        hub.write_dma_buffer(drv, dma.handle, 0, &volatile_overwrite)
            .unwrap();
        hub.submit_io(
            drv,
            grant.handle,
            StorageIoOp::Write {
                lba: abs_lba,
                sector_count: 2,
                dma_lease: dma.handle,
                dma_offset: 0,
            },
            now_ms,
        )
        .unwrap();
        let next_rel = (rel_lba + 2) % part_sectors;
        hub.submit_io(
            drv,
            grant.handle,
            StorageIoOp::Write {
                lba: part_start + next_rel,
                sector_count: 1,
                dma_lease: dma.handle,
                dma_offset: 0,
            },
            now_ms,
        )
        .unwrap();

        match cycle % 6 {
            0 => {
                // Execute first write into volatile cache, leave second queued, then pull power!
                let _ = hub.process_next_io(drv).unwrap();
                let report = hub.inject_power_loss(dev).unwrap();
                assert_eq!(report.volatile_sectors_discarded, 2);
                assert_eq!(report.aborted_requests, 1);
                assert_eq!(report.revoked_grants, 1);
                assert_eq!(report.revoked_dma_leases, 1);
                assert_eq!(report.reclaimed_dma_bytes, 16 * 1024);
                assert_eq!(hub.driver_state(drv), Some(StorageDriverState::Faulted));
            }
            1 => {
                // Abrupt controller reset mid-queue.
                let _ = hub.process_next_io(drv).unwrap();
                let report = hub.inject_controller_reset(dev).unwrap();
                assert_eq!(report.volatile_sectors_discarded, 2);
                assert_eq!(report.aborted_requests, 1);
                assert_eq!(report.revoked_grants, 1);
                assert_eq!(report.revoked_dma_leases, 1);
            }
            2 => {
                // Inject a FlushError on an attempted flush -> atomic failure leaves committed intact,
                // then power loss wipes the uncommitted volatile sectors cleanly.
                let _ = hub.process_next_io(drv).unwrap();
                let _ = hub.process_next_io(drv).unwrap();
                hub.inject_media_error(dev, StorageMediaFault::FlushError)
                    .unwrap();
                hub.submit_io(drv, grant.handle, StorageIoOp::Flush, now_ms)
                    .unwrap();
                let fail_comp = hub.process_next_io(drv).unwrap();
                assert_eq!(fail_comp.result, Err(StorageError::IoFault));
                let report = hub.inject_power_loss(dev).unwrap();
                assert!(report.volatile_sectors_discarded >= 2);
            }
            3 => {
                // Watchdog expiry on hung queued I/O revokes everything with zero leaks.
                let _ = hub.process_next_io(drv).unwrap();
                now_ms += 600;
                let expired = hub.poll_watchdogs(now_ms);
                assert_eq!(expired, vec![drv]);
                assert_eq!(hub.driver_state(drv), Some(StorageDriverState::Faulted));
            }
            4 => {
                // Device hot-detach mid-flight + re-attach.
                let _ = hub.process_next_io(drv).unwrap();
                let report = hub.detach_device(dev).unwrap();
                assert_eq!(report.revoked_grants, 1);
                assert_eq!(report.revoked_dma_leases, 1);
                assert_eq!(
                    hub.grant_range(drv, dev, part_start, part_sectors, true),
                    Err(StorageError::DriverNotActive)
                );
                hub.restart_driver(drv, Some(dom)).unwrap();
                assert_eq!(
                    hub.grant_range(drv, dev, part_start, part_sectors, true),
                    Err(StorageError::DeviceDetached)
                );
                hub.reattach_device(dev).unwrap();
            }
            _ => {
                // Mid-flight IOMMU domain revocation + power loss + clean domain reactivation.
                let _ = hub.process_next_io(drv).unwrap();
                assert_eq!(hub.deactivate_iommu_domain(dom), 1);
                let _ = hub.inject_power_loss(dev).unwrap();
                hub.activate_iommu_domain(dom);
            }
        }

        // Assert ZERO leaked grants, DMA leases, DMA bytes, queue slots, or stale volatile cache!
        let mid_stats = hub.stats();
        assert_eq!(
            mid_stats.active_range_grants, 0,
            "cycle {cycle} leaked grant"
        );
        assert_eq!(
            mid_stats.active_dma_leases, 0,
            "cycle {cycle} leaked dma lease"
        );
        assert_eq!(
            mid_stats.active_dma_bytes, 0,
            "cycle {cycle} leaked dma bytes"
        );
        assert_eq!(
            mid_stats.in_flight_requests, 0,
            "cycle {cycle} leaked queue slot"
        );
        assert_eq!(hub.volatile_sector_count(dev), Ok(0));

        // Stale handles from before the fault must stay rejected.
        assert!(
            hub.submit_io(drv, grant.handle, StorageIoOp::Flush, now_ms)
                .is_err()
        );

        // 3. Restart driver, re-acquire grant & DMA lease, and verify full committed state intact.
        hub.restart_driver(drv, Some(dom)).unwrap();
        grant = hub
            .grant_range(drv, dev, part_start, part_sectors, true)
            .unwrap();
        dma = hub.allocate_dma_lease(drv, 0x800_0000, 16 * 1024).unwrap();
        now_ms += 10;

        // Read the entire 32-sector (16 KiB) partition back through the mediated DMA path.
        hub.submit_io(
            drv,
            grant.handle,
            StorageIoOp::Read {
                lba: part_start,
                sector_count: part_sectors as u32,
                dma_lease: dma.handle,
                dma_offset: 0,
            },
            now_ms,
        )
        .unwrap();
        let read_comp = hub.process_next_io(drv).unwrap();
        assert_eq!(
            read_comp.result,
            Ok(StorageIoOutcome::ReadCompleted {
                bytes_read: oracle_committed.len()
            })
        );
        let readback = hub
            .read_dma_buffer(drv, dma.handle, 0, oracle_committed.len())
            .unwrap();
        assert_eq!(
            readback,
            oracle_committed.as_slice(),
            "cycle {cycle}: committed sectors corrupted or lost"
        );
        assert_eq!(crc32_ieee(readback), last_crc32);

        // Sentinels outside partition remain byte-for-byte untouched.
        let committed = hub.committed_bytes(dev).unwrap();
        assert_eq!(
            &committed[..8 * STORAGE_SECTOR_BYTES],
            pre_sentinel.as_slice()
        );
        assert_eq!(
            &committed[40 * STORAGE_SECTOR_BYTES..],
            post_sentinel.as_slice()
        );
    }

    hub.revoke_driver(drv).unwrap();
    let final_stats = hub.stats();
    assert_eq!(final_stats.unauthorized_accesses, 0);
    assert_eq!(final_stats.active_range_grants, 0);
    assert_eq!(final_stats.active_dma_leases, 0);
    assert_eq!(final_stats.active_dma_bytes, 0);
    assert_eq!(final_stats.in_flight_requests, 0);
    assert_eq!(final_stats.completed_flushes, 120);
    assert!(final_stats.power_loss_events >= 60);
    assert!(final_stats.controller_resets >= 20);
    assert!(final_stats.watchdog_expiries >= 20);
    assert!(final_stats.media_errors_delivered >= 20);
}

#[test]
fn multi_device_isolation_preserves_unaffected_driver_on_peer_power_loss() {
    let mut hub = StorageMediationHub::new();
    let dev1 = StorageDeviceId(1);
    let dev2 = StorageDeviceId(2);
    let drv1 = StorageDriverId(1);
    let drv2 = StorageDriverId(2);
    let dom1 = IommuDomainId(1);
    let dom2 = IommuDomainId(2);

    hub.register_device(secondary_spec(1, 16, "sec-a")).unwrap();
    hub.register_device(secondary_spec(2, 16, "sec-b")).unwrap();
    hub.activate_iommu_domain(dom1);
    hub.activate_iommu_domain(dom2);
    hub.register_driver(drv1, Some(dom1), DEFAULT_STORAGE_WATCHDOG_MS)
        .unwrap();
    hub.register_driver(drv2, Some(dom2), DEFAULT_STORAGE_WATCHDOG_MS)
        .unwrap();

    let grant1 = hub.grant_range(drv1, dev1, 0, 16, true).unwrap();
    let grant2 = hub.grant_range(drv2, dev2, 0, 16, true).unwrap();
    let dma1 = hub.allocate_dma_lease(drv1, 0x10_0000, 4096).unwrap();
    let dma2 = hub.allocate_dma_lease(drv2, 0x20_0000, 4096).unwrap();

    let payload2 = fill_pattern(STORAGE_SECTOR_BYTES, 0xAB);
    hub.write_dma_buffer(drv2, dma2.handle, 0, &payload2)
        .unwrap();
    hub.submit_io(
        drv2,
        grant2.handle,
        StorageIoOp::Write {
            lba: 4,
            sector_count: 1,
            dma_lease: dma2.handle,
            dma_offset: 0,
        },
        50,
    )
    .unwrap();
    let _ = hub.process_next_io(drv2).unwrap();

    // Power loss on dev1 revokes drv1 cleanly without disturbing drv2 on dev2.
    let report = hub.inject_power_loss(dev1).unwrap();
    assert_eq!(report.revoked_grants, 1);
    assert_eq!(report.revoked_dma_leases, 1);
    assert_eq!(hub.driver_state(drv1), Some(StorageDriverState::Faulted));
    assert_eq!(hub.driver_state(drv2), Some(StorageDriverState::Active));
    assert_eq!(
        hub.submit_io(drv1, grant1.handle, StorageIoOp::Flush, 51),
        Err(StorageError::DriverNotActive)
    );
    assert_eq!(
        hub.read_dma_buffer(drv1, dma1.handle, 0, 512),
        Err(StorageError::DriverNotActive)
    );

    // Driver 2 flushes its staged write on dev2 cleanly.
    hub.submit_io(drv2, grant2.handle, StorageIoOp::Flush, 52)
        .unwrap();
    let flush_comp = hub.process_next_io(drv2).unwrap();
    assert!(matches!(
        flush_comp.result,
        Ok(StorageIoOutcome::Flushed(r)) if r.confirmed_sectors == 1 && r.barrier_seq == 1
    ));
    assert_eq!(
        &hub.committed_bytes(dev2).unwrap()[4 * STORAGE_SECTOR_BYTES..5 * STORAGE_SECTOR_BYTES],
        payload2.as_slice()
    );
}

#[test]
fn selftest_report_passes_all_gates() {
    let report = run_selftest();
    assert!(
        report.passed,
        "storage_driver_sdk selftest failed: {report:?}"
    );
    assert!(report.iommu_denials_verified >= 2);
    assert_eq!(report.boot_device_denials_verified, 3);
    assert!(report.adversarial_requests_tested >= 1000);
    assert_eq!(
        report.adversarial_requests_denied,
        report.adversarial_requests_tested
    );
    assert_eq!(report.unauthorized_accesses, 0);
    assert!(report.power_loss_cycles_completed >= 100);
    assert_eq!(
        report.committed_flushes_verified,
        report.power_loss_cycles_completed
    );
    assert_eq!(report.leaked_grants, 0);
    assert_eq!(report.leaked_dma_leases, 0);
    assert_eq!(report.leaked_dma_bytes, 0);
    assert_eq!(report.leaked_queue_slots, 0);
    assert_eq!(report.final_barrier_seq, 100);
}
