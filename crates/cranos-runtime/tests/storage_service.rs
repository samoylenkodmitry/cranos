use cranos_runtime::storage_service::{
    FsKind, PartitionDesc, PartitionOwner, STORAGE_PART_MMIO_BASE, STORAGE_PART_MMIO_STRIDE,
    StorageLeaseTable, VIRTIO_BLK_ID_BYTES, detect_fs_from_probe,
};

fn make_part(vol: &str, disk: usize, start: u64, len: u64, fs: FsKind, is_esp: bool) -> PartitionDesc {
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
    }
}

#[test]
fn detects_all_supported_multi_fs_superblocks() {
    let empty = [0u8; 512];

    let mut ext4_1k = [0u8; 128];
    ext4_1k[56..58].copy_from_slice(&0xEF53u16.to_le_bytes());
    assert_eq!(detect_fs_from_probe(&empty, &ext4_1k, &empty, &empty), FsKind::Ext4);

    let mut ntfs_0 = [0u8; 512];
    ntfs_0[3..11].copy_from_slice(b"NTFS    ");
    assert_eq!(detect_fs_from_probe(&ntfs_0, &empty, &empty, &empty), FsKind::Ntfs);

    let mut btrfs_64k = [0u8; 128];
    btrfs_64k[64..72].copy_from_slice(b"_BHRfS_M");
    assert_eq!(detect_fs_from_probe(&empty, &empty, &empty, &btrfs_64k), FsKind::Btrfs);

    let mut xfs_0 = [0u8; 512];
    xfs_0[0..4].copy_from_slice(b"XFSB");
    assert_eq!(detect_fs_from_probe(&xfs_0, &empty, &empty, &empty), FsKind::Xfs);

    let mut exfat_0 = [0u8; 512];
    exfat_0[3..11].copy_from_slice(b"EXFAT   ");
    assert_eq!(detect_fs_from_probe(&exfat_0, &empty, &empty, &empty), FsKind::Exfat);

    let mut fat32_0 = [0u8; 512];
    fat32_0[82..87].copy_from_slice(b"FAT32");
    fat32_0[510] = 0x55;
    fat32_0[511] = 0xAA;
    assert_eq!(detect_fs_from_probe(&fat32_0, &empty, &empty, &empty), FsKind::Vfat);

    let mut f2fs_1k = [0u8; 128];
    f2fs_1k[0..4].copy_from_slice(&0xF2F5_2010u32.to_le_bytes());
    assert_eq!(detect_fs_from_probe(&empty, &f2fs_1k, &empty, &empty), FsKind::F2fs);

    let mut iso_32k = [0u8; 16];
    iso_32k[0..6].copy_from_slice(b"\x01CD001");
    assert_eq!(detect_fs_from_probe(&empty, &empty, &iso_32k, &empty), FsKind::Iso9660);

    assert_eq!(detect_fs_from_probe(&empty, &empty, &empty, &empty), FsKind::Unknown);
}

#[test]
fn enforces_single_owner_exclusivity_bounds_and_clean_handback() {
    let mut table = StorageLeaseTable::new();
    let gib = 1u64 << 30;
    assert!(table.register_partition(make_part("esp0", 0, 1 << 20, 512 << 20, FsKind::Vfat, true)));
    assert!(table.register_partition(make_part("vol0", 0, gib, 100 * gib, FsKind::Ext4, false)));
    assert!(table.register_partition(make_part("ntfs2", 0, 110 * gib, 200 * gib, FsKind::Ntfs, false)));
    assert!(table.register_partition(make_part("btrfs0", 0, 320 * gib, 50 * gib, FsKind::Btrfs, false)));
    assert!(table.register_partition(make_part("iso0", 1, 0, 4 * gib, FsKind::Iso9660, false)));
    // Overlapping partition on disk 0 is rejected.
    assert!(!table.register_partition(make_part("dup", 0, 2 * gib, gib, FsKind::Xfs, false)));

    let (gen1, slots) = table.claim_partitions_for_service();
    assert_eq!(gen1, 1);
    // ESP is excluded; vol0 (rw), ntfs2 (rw), btrfs0 (rw), iso0 (ro) are leased.
    assert_eq!(slots.len(), 4);
    assert_eq!(slots[0].desc.vol_name, "vol0");
    assert!(slots[0].rw);
    assert_eq!(slots[0].mmio_base, STORAGE_PART_MMIO_BASE);
    assert_eq!(slots[1].mmio_base, STORAGE_PART_MMIO_BASE + STORAGE_PART_MMIO_STRIDE);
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
    assert_eq!(table.bounds_check_io(gen1, 0, 4096, 4096, true), Ok((0, gib + 4096)));
    assert!(table.bounds_check_io(gen1, 0, 100 * gib, 512, false).is_err());
    assert!(table.bounds_check_io(gen1, 1, 0, 512, true).is_err()); // downgraded ntfs2 RO
    assert!(table.bounds_check_io(gen1, 3, 0, 512, true).is_err()); // iso0 RO
    assert!(table.bounds_check_io(gen1 + 1, 0, 0, 512, false).is_err()); // stale generation

    // Clean unmount + handback unlocks legacy CRANVOL1 again.
    assert_eq!(table.begin_unmount(gen1), 4);
    assert!(table.active_service_vol("vol0").is_none());
    assert!(table.is_owned_by_service("vol0"));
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
    assert_eq!(table.release_service_generation(gen1), 4);
    assert!(!table.is_owned_by_service("vol0"));
    assert!(table.claim_legacy_range(0, 2 * gib, 64 << 20).is_ok());

    // Next storage-service generation skips vol0 while legacy CRANVOL1 holds it.
    let (gen2, slots2) = table.claim_partitions_for_service();
    assert_eq!(gen2, 2);
    assert!(!slots2.iter().any(|s| s.desc.vol_name == "vol0"));
    assert!(table
        .snapshot()
        .iter()
        .any(|(d, o)| d.vol_name == "vol0" && *o == PartitionOwner::LegacyCranvol));
}
