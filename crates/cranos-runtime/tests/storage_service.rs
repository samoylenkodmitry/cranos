use cranos_runtime::block_volume::{PhysicalExtent, places};
use cranos_runtime::storage_service::{
    CLAIMED_WRITE, DirectRead, FileMap, FsKind, FsProbe, LeasedPartitionSlot, PartitionDesc,
    PartitionOwner, Restarts, STORAGE_PART_MMIO_BASE, STORAGE_PART_MMIO_STRIDE, StorageLeaseTable,
    VIRTIO_BLK_ID_BYTES, detect_fs_from_probe, ext4_is_settled, parts_from_bytes, parts_to_bytes,
    parts_with_holes,
};
use cranos_runtime::unsaved_files::Unsaved;

fn make_part(
    vol: &str,
    disk: usize,
    start: u64,
    len: u64,
    fs: FsKind,
    is_esp: bool,
) -> PartitionDesc {
    PartitionDesc {
        vol_name: String::from(vol),
        disk_idx: disk,
        part_num: 1,
        byte_start: start,
        byte_len: len,
        sector_size: 512,
        fs_kind: fs,
        is_esp,
        writable_backing: disk == 0,
        volume_id: Vec::new(),
    }
}

#[test]
fn detects_all_supported_multi_fs_superblocks() {
    let empty = [0u8; 512];

    let mut ext4_1k = [0u8; 128];
    ext4_1k[56..58].copy_from_slice(&0xEF53u16.to_le_bytes());
    assert_eq!(
        detect_fs_from_probe(&empty, &ext4_1k, &empty, &empty),
        FsKind::Ext4
    );

    let mut ntfs_0 = [0u8; 512];
    ntfs_0[3..11].copy_from_slice(b"NTFS    ");
    assert_eq!(
        detect_fs_from_probe(&ntfs_0, &empty, &empty, &empty),
        FsKind::Ntfs
    );

    let mut btrfs_64k = [0u8; 128];
    btrfs_64k[64..72].copy_from_slice(b"_BHRfS_M");
    assert_eq!(
        detect_fs_from_probe(&empty, &empty, &empty, &btrfs_64k),
        FsKind::Btrfs
    );

    let mut xfs_0 = [0u8; 512];
    xfs_0[0..4].copy_from_slice(b"XFSB");
    assert_eq!(
        detect_fs_from_probe(&xfs_0, &empty, &empty, &empty),
        FsKind::Xfs
    );

    let mut exfat_0 = [0u8; 512];
    exfat_0[3..11].copy_from_slice(b"EXFAT   ");
    assert_eq!(
        detect_fs_from_probe(&exfat_0, &empty, &empty, &empty),
        FsKind::Exfat
    );

    let mut fat32_0 = [0u8; 512];
    fat32_0[82..87].copy_from_slice(b"FAT32");
    fat32_0[510] = 0x55;
    fat32_0[511] = 0xAA;
    assert_eq!(
        detect_fs_from_probe(&fat32_0, &empty, &empty, &empty),
        FsKind::Vfat
    );

    let mut f2fs_1k = [0u8; 128];
    f2fs_1k[0..4].copy_from_slice(&0xF2F5_2010u32.to_le_bytes());
    assert_eq!(
        detect_fs_from_probe(&empty, &f2fs_1k, &empty, &empty),
        FsKind::F2fs
    );

    let mut iso_32k = [0u8; 16];
    iso_32k[0..6].copy_from_slice(b"\x01CD001");
    assert_eq!(
        detect_fs_from_probe(&empty, &empty, &iso_32k, &empty),
        FsKind::Iso9660
    );

    assert_eq!(
        detect_fs_from_probe(&empty, &empty, &empty, &empty),
        FsKind::Unknown
    );
}

#[test]
fn enforces_single_owner_exclusivity_bounds_and_clean_handback() {
    let mut table = StorageLeaseTable::new();
    let gib = 1u64 << 30;
    assert!(table.register_partition(make_part("esp0", 0, 1 << 20, 512 << 20, FsKind::Vfat, true)));
    assert!(table.register_partition(make_part("vol0", 0, gib, 100 * gib, FsKind::Ext4, false)));
    assert!(table.register_partition(make_part(
        "ntfs2",
        0,
        110 * gib,
        200 * gib,
        FsKind::Ntfs,
        false
    )));
    assert!(table.register_partition(make_part(
        "btrfs0",
        0,
        320 * gib,
        50 * gib,
        FsKind::Btrfs,
        false
    )));
    assert!(table.register_partition(make_part("iso0", 1, 0, 4 * gib, FsKind::Iso9660, false)));
    // Overlapping partition on disk 0 is rejected.
    assert!(!table.register_partition(make_part("dup", 0, 2 * gib, gib, FsKind::Xfs, false)));

    let (gen1, slots) = table.claim_partitions_for_service(|_| true);
    assert_eq!(gen1, 1);
    // ESP is excluded; vol0 (rw), ntfs2 (rw), btrfs0 (rw), iso0 (ro) are leased.
    assert_eq!(slots.len(), 4);
    assert_eq!(slots[0].desc.vol_name, "vol0");
    assert!(slots[0].rw);
    assert_eq!(slots[0].mmio_base, STORAGE_PART_MMIO_BASE);
    assert_eq!(
        slots[1].mmio_base,
        STORAGE_PART_MMIO_BASE + STORAGE_PART_MMIO_STRIDE
    );
    assert_eq!(slots[3].desc.vol_name, "iso0");
    assert!(!slots[3].rw);
    for s in &slots {
        assert!(s.serial.len() <= VIRTIO_BLK_ID_BYTES);
    }

    // Legacy CRANVOL1 claim overlapping vol0 must fail while storage-service owns it!
    assert!(table.claim_legacy_range(0, 2 * gib, 64 << 20).is_err());

    // Confirm mounts; simulate dirty NTFS downgrading rw -> ro cleanly.
    assert!(table.confirm_mounted(gen1, "vol0", true));
    assert!(table.confirm_mounted(gen1, "ntfs2", false));
    assert!(table.confirm_mounted(gen1, "iso0", true)); // cannot escalate ro -> rw!
    assert_eq!(table.active_service_vol("vol0"), Some((gen1, true)));
    assert_eq!(table.active_service_vol("ntfs2"), Some((gen1, false)));
    assert_eq!(table.active_service_vol("iso0"), Some((gen1, false)));

    // Exact partition bounds checking + RW gate.
    assert_eq!(
        table.bounds_check_io(gen1, 0, 4096, 4096, true),
        Ok((0, gib + 4096))
    );
    assert!(
        table
            .bounds_check_io(gen1, 0, 100 * gib, 512, false)
            .is_err()
    );
    assert!(table.bounds_check_io(gen1, 1, 0, 512, true).is_err()); // downgraded ntfs2 RO
    assert!(table.bounds_check_io(gen1, 3, 0, 512, true).is_err()); // iso0 RO
    assert!(table.bounds_check_io(gen1 + 1, 0, 0, 512, false).is_err()); // stale generation

    // Clean unmount + handback unlocks legacy CRANVOL1 again.
    assert_eq!(table.begin_unmount(gen1), 4);
    assert!(table.active_service_vol("vol0").is_none());
    assert!(table.is_owned_by_service("vol0"));
    // Nobody else may read the disk before the service has written its last changes.
    assert_eq!(table.direct_read("vol0"), DirectRead::AfterUnmount);
    assert_eq!(table.direct_read("ntfs2"), DirectRead::AfterUnmount);
    // The unmount writes to vol0. A read-only volume stays read-only.
    assert!(table.bounds_check_io(gen1, 0, 4096, 4096, true).is_ok());
    assert!(table.bounds_check_io(gen1, 1, 0, 512, true).is_err());

    // The service never got the eject, so each volume is there again as before.
    table.cancel_unmount(gen1 + 1);
    assert!(table.active_service_vol("vol0").is_none());
    table.cancel_unmount(gen1);
    assert_eq!(table.active_service_vol("vol0"), Some((gen1, true)));
    assert_eq!(table.active_service_vol("ntfs2"), Some((gen1, false)));
    assert_eq!(table.begin_unmount(gen1), 4);
    table.unmounted(gen1);
    assert_eq!(table.direct_read("vol0"), DirectRead::Allowed);
    assert_eq!(table.release_service_generation(gen1, 1), 4);
    assert!(!table.is_owned_by_service("vol0"));
    assert_eq!(table.direct_read("vol0"), DirectRead::Allowed);
    assert!(table.claim_legacy_range(0, 2 * gib, 64 << 20).is_ok());

    // Next storage-service generation skips vol0 while legacy CRANVOL1 holds it.
    let (gen2, slots2) = table.claim_partitions_for_service(|_| true);
    assert_eq!(gen2, 2);
    assert!(!slots2.iter().any(|s| s.desc.vol_name == "vol0"));
    assert!(
        table
            .snapshot()
            .iter()
            .any(|(d, o)| d.vol_name == "vol0" && *o == PartitionOwner::LegacyCranvol)
    );
}

const GIB: u64 = 1 << 30;

fn extents(parts: &[(u64, u64)]) -> Vec<PhysicalExtent> {
    let mut log_start = 0;
    parts
        .iter()
        .map(|&(phys_start, len)| {
            log_start += len;
            PhysicalExtent {
                log_start: log_start - len,
                phys_start,
                len,
            }
        })
        .collect()
}

fn shared_partition() -> (StorageLeaseTable, u64) {
    let mut table = StorageLeaseTable::new();
    assert!(table.register_partition(make_part("vol0", 0, GIB, 10 * GIB, FsKind::Ext4, false)));
    assert!(table.register_partition(make_part("vol1", 0, 20 * GIB, GIB, FsKind::Ext4, false)));
    // The parts of the store are not in the order of the disk.
    let store = extents(&[(3 * GIB, 8192), (2 * GIB, 4096), (2 * GIB + 4096, 4096)]);
    let id = table
        .claim_file(0, "/vol0/cranos/snapshots.img", store)
        .unwrap();
    (table, id)
}

#[test]
fn two_services_cannot_use_the_volumes_of_each_other() {
    let (mut table, _) = shared_partition();
    let (first, slots) = table.claim_partitions_for_service(|_| true);
    assert_eq!(slots.len(), 2);
    assert!(table.register_partition(make_part("vol2", 3, GIB, GIB, FsKind::Ext4, false)));
    let (second, slots) = table.claim_partitions_for_service(|_| true);
    assert_eq!(
        slots
            .iter()
            .map(|slot| slot.desc.vol_name.as_str())
            .collect::<Vec<_>>(),
        ["vol2"]
    );
    assert_ne!(first, second);

    assert_eq!(
        table.bounds_check_io(first, 0, 512, 512, false),
        Ok((0, GIB + 512))
    );
    assert_eq!(
        table.bounds_check_io(second, 0, 512, 512, false),
        Ok((3, GIB + 512))
    );
    assert!(table.bounds_check_io(second, 1, 512, 512, false).is_err());
    assert_eq!(
        (
            table.files_of_service(first).len(),
            table.files_of_service(second).len()
        ),
        (1, 0)
    );

    // The protection of a claimed file belongs to one service.
    table.add_protector(first);
    let protectors = ["/vol0/a", "/vol2/a", "/vol9/a"].map(|path| table.protector_of(path));
    assert_eq!(protectors, [Some(first), None, None]);
    assert!(table.protects_files(first) && !table.protects_files(second));

    // A service cannot open a volume of the other one.
    assert!(!table.confirm_mounted(second, "vol0", true));
    assert!(
        table.confirm_mounted(first, "vol0", true) && table.confirm_mounted(second, "vol2", true)
    );
    assert_eq!(table.active_service_vol("vol0"), Some((first, true)));
    // Its end takes away only its own volumes.
    assert_eq!(table.release_service_generation(second, 1), 1);
    assert_eq!(
        (
            table.active_service_vol("vol0"),
            table.active_service_vol("vol2")
        ),
        (Some((first, true)), None)
    );
    assert_eq!(table.protector_of("/vol0/a"), Some(first));
    table.release_service_generation(first, 1);
    assert!(!table.has_protector());
}

#[test]
fn a_service_gets_only_the_disk_that_it_takes() {
    let (mut table, _) = shared_partition();
    assert!(table.register_partition(make_part("usb1", 9, GIB, GIB, FsKind::Exfat, false)));
    let names = |slots: &[LeasedPartitionSlot]| {
        slots
            .iter()
            .map(|slot| slot.desc.vol_name.clone())
            .collect::<Vec<_>>()
    };
    let (main, slots) = table.claim_partitions_for_service(|disk| disk < 9);
    assert_eq!(names(&slots), ["vol0", "vol1"]);
    let (stick, slots) = table.claim_partitions_for_service(|disk| disk == 9);
    assert_eq!(
        (names(&slots), slots[0].serial.as_str()),
        (vec!["usb1".to_string()], "p0:usb1:exfat:ro")
    );
    assert!(table.confirm_mounted(stick, "usb1", true));
    assert_eq!(
        table.active_service_vol("usb1"),
        Some((stick, false)),
        "nobody writes to a disk without a driver for it"
    );
    assert!(table.bounds_check_io(stick, 0, 0, 512, true).is_err());

    // Somebody pulls the stick out. Its guest still runs.
    table.remove_disk(9);
    assert!(table.bounds_check_io(stick, 0, 0, 512, false).is_err());
    assert_eq!(table.active_service_vol("usb1"), None);
    assert!(table.bounds_check_io(main, 0, 0, 512, false).is_ok());
    // The next stick gets the same place in its own guest.
    assert!(table.register_partition(make_part("usb2", 10, GIB, GIB, FsKind::Vfat, false)));
    let (_, slots) = table.claim_partitions_for_service(|disk| disk == 10);
    assert_eq!(names(&slots), ["usb2"]);
}

#[test]
fn the_service_gets_a_partition_with_a_claimed_file() {
    let (mut table, id) = shared_partition();
    let (generation, slots) = table.claim_partitions_for_service(|_| true);
    let serials: Vec<_> = slots.iter().map(|slot| slot.serial.as_str()).collect();
    assert_eq!(serials, ["p0:vol0:ext4:rc", "p1:vol1:ext4:rw"]);
    assert!(slots[0].rw);
    let files = table.files_of_service(generation);
    assert_eq!(files.len(), 1);
    assert_eq!(
        (files[0].0.as_str(), files[0].1),
        ("/vol0/cranos/snapshots.img", 16384)
    );
    // The service counts from the start of the partition.
    let expected: Vec<u8> = [2 * GIB, 8192, GIB, 4096, GIB + 4096, 4096]
        .iter()
        .flat_map(|n| n.to_le_bytes())
        .collect();
    assert_eq!(files[0].2, expected);

    // Another program can still use the partition without the service.
    assert!(table.confirm_mounted(generation, "vol0", true));
    assert_eq!(
        table.release_file(id).as_deref(),
        Some("/vol0/cranos/snapshots.img")
    );
    assert_eq!(table.release_file(id), None);
    assert!(table.files_of_service(generation).is_empty());
    let (_, slots) = table.claim_partitions_for_service(|_| true);
    assert!(slots.iter().all(|slot| slot.serial.ends_with(":rw")));
}

#[test]
fn a_write_of_the_service_into_a_claimed_file_ends_its_writes() {
    let write = |table: &mut StorageLeaseTable, generation, slot, at: u64, len| {
        table.bounds_check_io(generation, slot, at - GIB, len, true)
    };
    // The last byte before a part, the first one and the last one of it, and a write around it.
    for (at, len, refused) in [
        (2 * GIB - 4096, 4096, false),
        (2 * GIB - 4096, 8192, true),
        (2 * GIB, 512, true),
        (2 * GIB + 8192 - 512, 512, true),
        (2 * GIB + 8192, 4096, false),
        (3 * GIB - 4096, 4096, false),
        (3 * GIB - 4096, 65536, true),
        (3 * GIB + 8191, 1, true),
        (3 * GIB + 8192, 4096, false),
        (GIB, 4096, false),
        (2 * GIB - 4096, 2 << 30, true),
    ] {
        let (mut table, _) = shared_partition();
        let (generation, _) = table.claim_partitions_for_service(|_| true);
        // The repair of the journal writes before the end of the mount.
        for mounted in [false, true] {
            if mounted {
                assert!(table.confirm_mounted(generation, "vol0", true));
                assert!(table.confirm_mounted(generation, "vol1", true));
            }
            assert_eq!(
                table.bounds_check_io(generation, 0, at - GIB, len, false),
                Ok((0, at))
            );
            let expected = if refused {
                Err(CLAIMED_WRITE)
            } else {
                Ok((0, at))
            };
            let first = write(&mut table, generation, 0, at, len);
            if mounted && refused {
                assert!(first.is_err());
            } else {
                assert_eq!(first, expected, "{at} {len}");
            }
        }
        // After a fault the whole volume is read-only. The other volume is not.
        assert_eq!(
            write(&mut table, generation, 0, GIB, 4096).is_err(),
            refused
        );
        assert_eq!(
            table.bounds_check_io(generation, 1, 0, 4096, true),
            Ok((0, 20 * GIB))
        );
        assert_eq!(
            table.bounds_check_io(generation, 0, at - GIB, len, false),
            Ok((0, at))
        );
    }
}

#[test]
fn two_claims_never_share_a_block() {
    let (mut table, id) = shared_partition();
    let used = Err("the file is already in use");
    let unclear = Err("the file has no clear place on the disk");
    for parts in [
        vec![(3 * GIB + 4096, 4096)],
        vec![(5 * GIB, 4096), (2 * GIB, 65536)],
        vec![(GIB, 5 * GIB)],
    ] {
        assert_eq!(table.claim_file(0, "/vol0/two.img", extents(&parts)), used);
    }
    assert_eq!(
        table.claim_file(0, "/vol0/cranos/snapshots.img", extents(&[(6 * GIB, 4096)])),
        used
    );
    assert_eq!(table.claim_file(0, "/vol0/two.img", Vec::new()), unclear);
    assert_eq!(
        table.claim_file(
            0,
            "/vol0/two.img",
            extents(&[(6 * GIB, 8192), (6 * GIB + 4096, 8192)])
        ),
        unclear
    );
    // The same place on another disk is another place.
    assert!(
        table
            .claim_file(1, "/vol9/two.img", extents(&[(3 * GIB, 4096)]))
            .is_ok()
    );
    assert!(
        table
            .claim_file(0, "/vol0/two.img", extents(&[(3 * GIB + 8192, 4096)]))
            .is_ok()
    );
    assert!(table.release_file(id).is_some());
    assert!(
        table
            .claim_file(0, "/vol0/three.img", extents(&[(3 * GIB, 8192)]))
            .is_ok()
    );

    // A home on a raw partition, in both orders.
    assert!(table.claim_legacy_range(0, 20 * GIB, GIB).is_ok());
    assert_eq!(
        table.claim_file(0, "/vol1/four.img", extents(&[(20 * GIB, 4096)])),
        used
    );
}

#[test]
fn the_owner_of_the_partition_tells_the_blocks() {
    let (mut table, _) = shared_partition();
    let map = |table: &StorageLeaseTable| {
        table
            .file_map(0, GIB)
            .map(|(part, map)| (part.vol_name, map))
    };
    let is = |map| Some((String::from("vol0"), map));
    assert_eq!(map(&table), is(FileMap::Host));
    assert_eq!(table.file_map(0, GIB + 4096), None);
    assert_eq!(table.file_map(1, GIB), None);
    let (first, _) = table.claim_partitions_for_service(|_| true);
    assert_eq!(map(&table), is(FileMap::Later));
    assert!(table.confirm_mounted(first, "vol0", true));
    assert_eq!(map(&table), is(FileMap::Service(first)));
    table.begin_unmount(first);
    assert_eq!(map(&table), is(FileMap::Later));
    table.release_service_generation(first, 1);
    assert_eq!(map(&table), is(FileMap::Host));
    let (second, _) = table.claim_partitions_for_service(|_| true);
    assert!(second != first && table.confirm_mounted(second, "vol0", false));
    assert_eq!(map(&table), is(FileMap::ReadOnly));
}

#[test]
fn the_reply_of_the_service_must_fit_the_partition() {
    let part = make_part("vol0", 0, GIB, GIB, FsKind::Ext4, false);
    let bytes = |parts: &[u64]| {
        parts
            .iter()
            .flat_map(|n| n.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let good = bytes(&[8192, 4096, 65536, 8192]);
    let found = parts_from_bytes(&part, 12288, &good).unwrap();
    assert_eq!(found, extents(&[(GIB + 8192, 4096), (GIB + 65536, 8192)]));
    assert_eq!(parts_to_bytes(&part, &found), good);
    assert!(parts_from_bytes(&part, 4096, &bytes(&[GIB - 4096, 4096])).is_some());
    for (size, reply) in [
        (8192, good.clone()),
        (16384, good.clone()),
        (12288, good[..31].to_vec()),
        (0, Vec::new()),
        (4096, bytes(&[GIB, 4096])),
        (8192, bytes(&[GIB - 4096, 8192])),
        (4096, bytes(&[512, 4096])),
        (512, bytes(&[4096, 512])),
        (4096, bytes(&[4096, 4096, 8192, 0])),
        (4096, bytes(&[u64::MAX - 4095, 4096])),
        (
            4096 * 4097,
            bytes(&(0..4097).flat_map(|i| [i * 8192, 4096]).collect::<Vec<_>>()),
        ),
    ] {
        assert_eq!(parts_from_bytes(&part, size, &reply), None, "{size}");
    }
}

#[test]
fn a_file_that_cranos_only_reads_can_have_holes() {
    const HOLE: u64 = u64::MAX;
    let bytes = |parts: &[u64]| {
        parts
            .iter()
            .flat_map(|n| n.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let (mut table, _) = shared_partition();
    let part = make_part("vol0", 0, GIB, 10 * GIB, FsKind::Ext4, false);
    let good = bytes(&[
        HOLE, 4096, 8192, 4096, 65536, 8192, HOLE, 8192, 4096, 4096, HOLE, 4096,
    ]);
    let size = 7 * 4096 + 4096;
    let found = parts_with_holes(&part, size, &good).unwrap();
    let place = |log_start, at, len| PhysicalExtent {
        log_start,
        phys_start: part.byte_start + at,
        len,
    };
    assert_eq!(
        found,
        [
            place(4096, 8192, 4096),
            place(8192, 65536, 8192),
            place(24576, 4096, 4096)
        ]
    );
    let at = |offset, len| places(&found, size, offset, len);
    let disk = |at| Some(part.byte_start + at);
    assert_eq!(
        at(0, 1 << 20),
        [
            (None, 4096),
            (disk(8192), 4096),
            (disk(65536), 8192),
            (None, 8192),
            (disk(4096), 4096),
            (None, 4096)
        ]
    );
    assert_eq!(at(4608, 512), [(disk(8704), 512)]);
    assert_eq!(at(8191, 2), [(disk(12287), 1), (disk(65536), 1)]);
    assert_eq!(at(16383, 2), [(disk(73727), 1), (None, 1)]);
    // The data ends at the end of the file.
    assert_eq!(at(size - 1, 512), [(None, 1)]);
    assert!(at(size, 512).is_empty() && at(u64::MAX, 512).is_empty());
    assert!(at(4096, 0).is_empty());
    for (size, reply) in [
        (size - 4096, good.clone()),
        (size, good[..good.len() - 1].to_vec()),
        // An older service answers without a place.
        (0, Vec::new()),
        (4096, Vec::new()),
        (4096, bytes(&[part.byte_len, 4096])),
        (4096, bytes(&[512, 4096])),
        (512, bytes(&[4096, 512])),
        (4096, bytes(&[HOLE, 4096, HOLE, 0])),
        (4096, bytes(&[HOLE - 4095, 4096])),
    ] {
        assert_eq!(parts_with_holes(&part, size, &reply), None, "{size}");
    }

    let (first, _) = table.claim_partitions_for_service(|_| true);
    let path = "/vol0/cranos/images/one.img";
    let id = table.claim_for_reading(0, path, size, found).unwrap();
    assert!(table.has_file(path) && table.holds_claim(id));
    // The service gets the same question after its next start.
    let writes = table.files_of_service(first);
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].0, "/vol0/cranos/snapshots.img");
    let files = table.read_files_of_service(first);
    assert_eq!(files.len(), 1);
    assert_eq!((files[0].id, files[0].bytes), (id, size));
    assert_eq!((files[0].path.as_str(), &files[0].parts), (path, &good));
    assert!(table.read_files_of_service(first + 1).is_empty());
    // A second claim, and a write of the service into the file.
    assert!(
        table
            .claim_file(0, "/vol0/two.img", vec![place(0, 65536, 4096)])
            .is_err()
    );
    assert!(table.confirm_mounted(first, "vol0", true));
    assert!(table.bounds_check_io(first, 0, 65536, 4096, false).is_ok());
    assert_eq!(
        table.bounds_check_io(first, 0, 65536, 4096, true),
        Err(CLAIMED_WRITE)
    );
    assert_eq!(table.release_file(id).as_deref(), Some(path));
    assert!(!table.holds_claim(id));
}

#[test]
fn an_unmounted_ext4_has_no_change_in_its_journal() {
    let mut settled = [0u8; 1024];
    settled[0x3A] = 1;
    assert!(ext4_is_settled(&settled));
    // Not unmounted, a journal with changes, files without a name, a list of such files.
    for (at, value) in [(0x3A, 0), (0x60, 4), (0xEA, 1), (0x66, 1)] {
        let mut other = settled;
        other[at] = value;
        assert!(!ext4_is_settled(&other), "{at:#x}");
    }
}

#[test]
fn a_volume_keeps_its_number() {
    let id: Vec<u8> = (1..=16).collect();
    let mut ext4 = FsProbe::EMPTY;
    ext4.off_1024[56..58].copy_from_slice(&0xEF53u16.to_le_bytes());
    ext4.off_1024[0x68..0x78].copy_from_slice(&id);
    assert_eq!((ext4.kind(), ext4.volume_id()), (FsKind::Ext4, &id[..]));

    let mut btrfs = FsProbe::EMPTY;
    btrfs.off_65536[64..72].copy_from_slice(b"_BHRfS_M");
    btrfs.off_65536[0x20..0x30].copy_from_slice(&id);
    assert_eq!((btrfs.kind(), btrfs.volume_id()), (FsKind::Btrfs, &id[..]));

    for (kind, at) in [(&b"FAT32"[..], 0x43), (b"FAT16", 0x27)] {
        let mut fat = FsProbe::EMPTY;
        fat.off_0[510..].copy_from_slice(&[0x55, 0xAA]);
        fat.off_0[at..at + 4].copy_from_slice(&id[..4]);
        let name = if at == 0x43 { 82 } else { 54 };
        fat.off_0[name..name + 5].copy_from_slice(kind);
        assert_eq!((fat.kind(), fat.volume_id()), (FsKind::Vfat, &id[..4]));
    }
    assert!(FsProbe::EMPTY.volume_id().is_empty());
}

#[test]
fn a_disk_after_a_crash_waits_for_the_next_mount() {
    let mut table = StorageLeaseTable::new();
    for (vol, disk) in [("vol0", 0), ("vol1", 1)] {
        assert!(table.register_partition(make_part(vol, disk, GIB, GIB, FsKind::Ext4, false)));
    }
    let reads =
        |table: &StorageLeaseTable| ["vol0", "vol1", "vol9"].map(|vol| table.direct_read(vol));
    let lost = |table: &StorageLeaseTable, at| {
        ["vol0", "vol1"].map(|vol| table.lost_changes(vol, Unsaved::at(at)))
    };
    use DirectRead::{AfterMount, AfterUnmount, Allowed};
    assert_eq!(reads(&table), [Allowed; 3]);

    // The service could only read vol1, so its crash changes nothing there.
    let (first, _) = table.claim_partitions_for_service(|_| true);
    assert!(
        table.confirm_mounted(first, "vol0", true) && table.confirm_mounted(first, "vol1", false)
    );
    assert!(!table.is_asked_to_end(first) && !table.needs_mount());
    // Programs learn it at the end of the guest. The lease can end later.
    table.service_ended(first, 100);
    assert_eq!(reads(&table), [AfterMount, Allowed, Allowed]);
    assert!(table.needs_mount() && table.is_owned_by_service("vol0"));
    table.release_service_generation(first, 105);
    assert_eq!(
        (reads(&table), table.last_crash("vol0")),
        ([AfterMount, Allowed, Allowed], Some(100))
    );
    assert!(table.needs_mount() && !table.is_owned_by_service("vol0"));
    assert_eq!(
        (lost(&table, 100), lost(&table, 101)),
        ([true, false], [false; 2])
    );

    // The next service ends before it mounted the disk. No program could write.
    let (second, _) = table.claim_partitions_for_service(|_| true);
    assert_eq!(reads(&table), [AfterMount, Allowed, Allowed]);
    table.release_service_generation(second, 120);
    assert!(table.needs_mount());
    assert_eq!(
        (table.last_crash("vol0"), table.last_crash("vol1")),
        (Some(100), None)
    );

    // The mount repairs the disk. The lost changes stay lost.
    let (third, _) = table.claim_partitions_for_service(|_| true);
    assert!(table.confirm_mounted(third, "vol0", true));
    assert_eq!(table.direct_read("vol0"), Allowed);
    assert_eq!(
        (lost(&table, 100), lost(&table, 130)),
        ([true, false], [false; 2])
    );

    // An unmount that fails leaves the disk like a crash.
    table.begin_unmount(third);
    assert!(table.is_asked_to_end(third) && !table.is_asked_to_end(second));
    assert_eq!(table.direct_read("vol0"), AfterUnmount);
    table.release_service_generation(third, 200);
    assert_eq!(
        (table.direct_read("vol0"), table.last_crash("vol0")),
        (AfterMount, Some(200))
    );

    // The guest can end before CranOS reads its answer.
    table.unmounted(third);
    assert_eq!(
        (reads(&table), table.last_crash("vol0")),
        ([Allowed; 3], Some(100))
    );
}

#[test]
fn a_service_that_ends_again_and_again_stays_off() {
    const SECOND: u64 = 1_000_000_000;
    let mut restarts = Restarts::new();
    let next =
        [100, 103, 110, 120].map(|now| restarts.after_crash(now * SECOND).map(|at| at / SECOND));
    assert_eq!(next, [Some(100), Some(105), Some(118), None]);
    assert_eq!(
        restarts.after_crash(121 * SECOND),
        None,
        "a person started it"
    );
    assert_eq!(
        restarts.after_crash(800 * SECOND),
        Some(800 * SECOND),
        "it worked for a long time"
    );
}
