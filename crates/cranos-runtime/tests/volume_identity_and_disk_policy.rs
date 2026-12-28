use std::collections::BTreeMap;

use cranos_runtime::disk_look::{Look, look};
use cranos_runtime::file_ops::Place as FilePlace;
use cranos_runtime::home_volume::volume_of_home_dir_str;
use cranos_runtime::sleeping_linux::{ASLEEP, Closed, OnDisk, Place, look as sleep_look};
use cranos_runtime::storage_fs_hotpath::write_ntfs_summary_line_numbered_into;
use cranos_runtime::storage_service::{
    FAULTED_DISK_READ_ONLY, FsKind, PartitionDesc, StorageLeaseTable, VIRTIO_BLK_ID_BYTES,
};
use cranos_runtime::storage_vfs_hotpath::{
    StorageClosedView, StoragePartitionView, parse_canonical_service_vol_tail,
    write_storage_status_json_with_closed,
};
use cranos_runtime::volume_identity::{
    DiskIdentity, VolumeIdentity, VolumeIdentityMap, disk_serial_is_unique,
};
use cranos_runtime::volume_path::volume_kind;

const MIB: usize = 1 << 20;
const PAGE: usize = 4096;
const SECTOR: usize = 512;

fn put(disk: &mut [u8], at: usize, bytes: &[u8]) {
    disk[at..at + bytes.len()].copy_from_slice(bytes);
}

fn gpt(disk: &mut [u8], sector: usize, parts: &[(usize, usize)]) {
    put(disk, sector, b"EFI PART");
    put(disk, sector + 72, &2u64.to_le_bytes());
    put(disk, sector + 80, &128u32.to_le_bytes());
    put(disk, sector + 84, &128u32.to_le_bytes());
    for (index, (from, to)) in parts.iter().enumerate() {
        let entry = 2 * sector + index * 128;
        put(disk, entry, &[1; 16]);
        put(
            disk,
            entry + 32,
            &((from * MIB / sector) as u64).to_le_bytes(),
        );
        put(
            disk,
            entry + 40,
            &((to * MIB / sector - 1) as u64).to_le_bytes(),
        );
    }
}

fn write_ext4(disk: &mut [u8], at: usize, uuid: [u8; 16]) {
    put(disk, at + 1024 + 56, &[0x53, 0xef]);
    put(disk, at + 1024 + 104, &uuid);
}

fn write_ntfs(disk: &mut [u8], at: usize, serial: [u8; 8]) {
    put(disk, at + 3, b"NTFS    ");
    put(disk, at + 0x48, &serial);
}

fn write_exfat(disk: &mut [u8], at: usize, serial: [u8; 4]) {
    put(disk, at + 3, b"EXFAT   ");
    put(disk, at + 0x64, &serial);
}

fn scan_disk(disk: &[u8], fails: impl Fn(usize) -> bool) -> (Look, usize) {
    let mut reads = 0usize;
    let found = look(None, SECTOR, disk.len() as u64, |at, bytes| {
        reads += 1;
        let source = disk.get(at as usize..at as usize + bytes.len());
        !fails(reads - 1) && source.map(|src| bytes.copy_from_slice(src)).is_some()
    });
    (found, reads)
}

fn nvme_id(bus: u8, dev: u8, nsid: u32, serial: &str) -> DiskIdentity {
    DiskIdentity::Nvme {
        pci: (bus, dev, 0),
        nsid,
        serial: String::from(serial),
    }
}

fn sata_id(bus: u8, dev: u8, port: u8, serial: &str) -> DiskIdentity {
    DiskIdentity::Sata {
        pci: (bus, dev, 0),
        port,
        serial: String::from(serial),
    }
}

fn awake_disk() -> Option<OnDisk> {
    let mut page = [0u8; PAGE];
    page[PAGE - 10..].copy_from_slice(b"SWAPSPACE2");
    sleep_look(None, &[(0, PAGE as u64)], |_, dst| {
        dst.copy_from_slice(&page);
        true
    })
}

fn sleeping_disk() -> Option<OnDisk> {
    let mut page = [0u8; PAGE];
    page[PAGE - 10..].copy_from_slice(b"S1SUSPEND\0");
    sleep_look(None, &[(0, PAGE as u64)], |_, dst| {
        dst.copy_from_slice(&page);
        true
    })
}

fn flush_map(table: &mut StorageLeaseTable) -> Option<Vec<u8>> {
    let (rev, bytes) = table.encode_dirty_volume_identities()?;
    table.mark_volume_identities_persisted(rev);
    Some(bytes)
}

#[test]
fn volume_identity_map_round_trips_and_rejects_corrupt_lines() {
    let mut map = VolumeIdentityMap::new();
    let id0 = VolumeIdentity {
        disk: nvme_id(1, 0, 1, "SN 990 PRO #1"),
        part_num: 1,
        byte_start: 1024 * 1024,
        fs_kind: FsKind::Ext4,
        volume_id: vec![0xAA; 16],
    };
    let id1 = VolumeIdentity {
        disk: sata_id(0, 0x17, 2, "WD-SATA-002"),
        part_num: 2,
        byte_start: 2 * 1024 * 1024,
        fs_kind: FsKind::Ntfs,
        volume_id: vec![1, 2, 3, 4, 5, 6, 7, 8],
    };
    let id2 = VolumeIdentity {
        disk: DiskIdentity::Slot(4),
        part_num: 1,
        byte_start: 4096,
        fs_kind: FsKind::Exfat,
        volume_id: vec![0xDE, 0xAD, 0xBE, 0xEF],
    };
    assert_eq!(map.resolve_or_assign(&id0, true, |_| false), "vol0");
    assert_eq!(map.resolve_or_assign(&id1, true, |_| false), "ntfs0");
    assert_eq!(map.resolve_or_assign(&id2, false, |_| false), "exfat0");
    assert!(map.is_dirty());
    let rev = map.revision();
    let encoded = map.encode();
    map.mark_persisted_through(rev);
    assert!(!map.is_dirty());
    assert!(map.is_persisted("vol0"));
    assert!(map.is_persisted("ntfs0"));
    assert!(map.is_persisted("exfat0"));

    // Corrupt header fails closed to empty map.
    assert!(
        VolumeIdentityMap::decode(b"BAD-HEADER\nvol0 ext4 nvme 01:00.0 1 - 1 0 -\n")
            .bindings()
            .is_empty()
    );

    // Valid lines survive alongside malformed/duplicate lines.
    let mut mixed = String::from_utf8(encoded).unwrap();
    mixed.push_str("# comment line\n");
    mixed.push_str("vol0 ext4 nvme 09:00.0 1 - 1 0 -\n"); // duplicate vol0 ignored
    mixed.push_str("badname ext4 nvme 02:00.0 1 - 1 0 -\n"); // invalid prefix
    mixed.push_str("vol9999 ext4 nvme 02:00.0 1 - 1 0 -\n"); // > 3 digits rejected
    mixed.push_str("vol1 unknown_fs nvme 02:00.0 1 - 1 0 -\n");
    mixed.push_str("vol1 ext4 nvme 02:00.9 1 - 1 0 -\n"); // invalid PCI func > 7
    mixed.push_str("vol1 ext4 nvme 02:00.0 1 zz - 1 0 -\n"); // invalid hex / arity

    let decoded = VolumeIdentityMap::decode(mixed.as_bytes());
    assert_eq!(decoded.bindings().len(), 3);
    assert!(!decoded.is_dirty());
    assert!(decoded.is_persisted("vol0"));
    assert!(decoded.is_persisted("ntfs0"));
    assert!(decoded.is_persisted("exfat0"));
    assert_eq!(decoded.bindings()[0].identity, id0);
    assert_eq!(decoded.bindings()[1].identity, id1);
    assert_eq!(decoded.bindings()[2].identity, id2);
}

#[test]
fn silent_disk_zero_on_returning_boot_preserves_pinned_names_and_unlocks_rw_without_restart() {
    let mut disk0 = vec![0u8; 5 * MIB];
    gpt(&mut disk0, SECTOR, &[(1, 2), (2, 3), (3, 4)]);
    write_ext4(&mut disk0, MIB, [0x10; 16]);
    write_ntfs(&mut disk0, 2 * MIB, [0x20; 8]);
    write_exfat(&mut disk0, 3 * MIB, [0x30; 4]);

    let mut disk1 = vec![0u8; 5 * MIB];
    gpt(&mut disk1, SECTOR, &[(1, 2), (2, 3), (3, 4)]);
    write_ext4(&mut disk1, MIB, [0x11; 16]);
    write_ntfs(&mut disk1, 2 * MIB, [0x21; 8]);
    write_exfat(&mut disk1, 3 * MIB, [0x31; 4]);

    let ids = [nvme_id(0, 4, 1, "DRIVE-A"), nvme_id(0, 5, 1, "DRIVE-B")];
    assert!(disk_serial_is_unique(&ids, 0) && disk_serial_is_unique(&ids, 1));

    // Boot 1 (normal ordered boot): canonical names vol0/ntfs0/exfat0 on disk 0, vol1/ntfs1/exfat1 on disk 1.
    let mut boot1 = StorageLeaseTable::new();
    boot1.enable_identity_store();
    let look0 = scan_disk(&disk0, |_| false).0;
    let look1 = scan_disk(&disk1, |_| false).0;
    let named0 = boot1.name_volumes_with_identity(0, &ids[0], true, &look0, SECTOR, true);
    let named1 = boot1.name_volumes_with_identity(1, &ids[1], true, &look1, SECTOR, true);
    assert_eq!(named0.ext4[0].number, 0);
    assert_eq!(named0.ntfs[0].number, 0);
    assert_eq!(named0.exfat[0].number, 0);
    assert_eq!(named1.ext4[0].number, 1);
    assert_eq!(named1.ntfs[0].number, 1);
    assert_eq!(named1.exfat[0].number, 1);
    let saved_map = flush_map(&mut boot1).expect("boot 1 must emit dirty VOLUMES.MAP");

    // Boot 2: Disk 0 is SILENT at power-on! Only Disk 1 answers initially.
    let mut boot2 = StorageLeaseTable::new();
    boot2.load_volume_identities(&saved_map);
    let named1_b2 = boot2.name_volumes_with_identity(1, &ids[1], true, &look1, SECTOR, true);
    boot2.looked_at(1, look1.memory, &[]);
    boot2.look_for_linux(None, 2, None);
    // Disk 1 keeps vol1/ntfs1/exfat1 — NEVER steals vol0/ntfs0/exfat0!
    assert_eq!(named1_b2.ext4[0].number, 1);
    assert_eq!(named1_b2.ntfs[0].number, 1);
    assert_eq!(named1_b2.exfat[0].number, 1);
    assert_eq!(boot2.closed, Closed::Unknown(0));
    // Any brand-new partition cannot steal reserved vol0/ntfs0/exfat0 either.
    assert_eq!(boot2.free_name(FsKind::Ext4), "vol2");
    assert_eq!(boot2.free_name(FsKind::Ntfs), "ntfs2");
    assert_eq!(boot2.free_name(FsKind::Exfat), "exfat2");

    // 10 seconds later, Disk 0 answers!
    let named0_b2 = boot2.name_volumes_with_identity(0, &ids[0], true, &look0, SECTOR, true);
    boot2.looked_at(0, look0.memory, &[]);
    boot2.look_for_linux(None, 2, None);
    assert_eq!(named0_b2.ext4[0].number, 0);
    assert_eq!(named0_b2.ntfs[0].number, 0);
    assert_eq!(named0_b2.exfat[0].number, 0);
    // NO Closed::Renamed! Clean transition to Closed::No -> RW unlocked without restarting!
    assert_eq!(boot2.closed, Closed::No);
    let (generation, slots) = boot2.claim_partitions_for_service(|_| true);
    assert_eq!(slots.len(), 6);
    assert!(slots.iter().all(|s| s.rw));
    for slot in &slots {
        assert!(slot.serial.len() <= VIRTIO_BLK_ID_BYTES, "{}", slot.serial);
        let root_path = format!("/{}/file", slot.desc.vol_name);
        assert_eq!(
            parse_canonical_service_vol_tail(&root_path),
            Some((slot.desc.vol_name.as_str(), "file"))
        );
        assert!(FilePlace::parse(&root_path).is_ok());
        if matches!(slot.desc.fs_kind, FsKind::Ext4 | FsKind::Ntfs) {
            assert_eq!(
                volume_of_home_dir_str(&root_path),
                Some(slot.desc.vol_name.as_str())
            );
        }
        if slot.desc.fs_kind == FsKind::Ntfs {
            assert_eq!(volume_kind(&root_path), Some("ntfs"));
        } else if slot.desc.fs_kind == FsKind::Exfat {
            assert_eq!(volume_kind(&root_path), Some("exfat"));
        }
    }
    boot2.release_service_generation(generation, 1);
}

#[test]
fn first_boot_with_silent_disk_zero_persists_identities_and_stays_stable_across_reboots() {
    let mut disk0 = vec![0u8; 3 * MIB];
    gpt(&mut disk0, SECTOR, &[(1, 2)]);
    write_ext4(&mut disk0, MIB, [0xA0; 16]);

    let mut disk1 = vec![0u8; 3 * MIB];
    gpt(&mut disk1, SECTOR, &[(1, 2)]);
    write_ext4(&mut disk1, MIB, [0xB1; 16]);

    let ids = [nvme_id(0, 4, 1, "PVFSDATA"), nvme_id(0, 5, 1, "PVFSVOL0")];
    let look0 = scan_disk(&disk0, |_| false).0;
    let look1 = scan_disk(&disk1, |_| false).0;

    // Boot 1 (brand-new ESP, no VOLUMES.MAP yet): disk 0 is silent, disk 1 answers first.
    let mut boot1 = StorageLeaseTable::new();
    boot1.enable_identity_store();
    let named1 = boot1.name_volumes_with_identity(1, &ids[1], true, &look1, SECTOR, true);
    boot1.looked_at(1, look1.memory, &[]);
    boot1.look_for_linux(None, 2, None);
    assert_eq!(named1.ext4[0].number, 0);
    assert_eq!(boot1.closed, Closed::Unknown(0));
    let _ = flush_map(&mut boot1).expect("disk 1 binding saved to ESP");

    // Disk 0 answers late -> gets vol1, NO Closed::Renamed because vol0 is durably bound to disk 1!
    let named0 = boot1.name_volumes_with_identity(0, &ids[0], true, &look0, SECTOR, true);
    boot1.looked_at(0, look0.memory, &[]);
    boot1.look_for_linux(None, 2, None);
    assert_eq!(named0.ext4[0].number, 1);
    assert_eq!(boot1.closed, Closed::No);
    let saved_map = flush_map(&mut boot1).expect("disk 0 binding saved to ESP");

    // Boot 2: BOTH disks answer immediately in order 0, 1 -> exact same names as Boot 1!
    let mut boot2 = StorageLeaseTable::new();
    boot2.load_volume_identities(&saved_map);
    let b2_d0 = boot2.name_volumes_with_identity(0, &ids[0], true, &look0, SECTOR, true);
    let b2_d1 = boot2.name_volumes_with_identity(1, &ids[1], true, &look1, SECTOR, true);
    boot2.looked_at(0, look0.memory, &[]);
    boot2.looked_at(1, look1.memory, &[]);
    boot2.look_for_linux(None, 2, None);
    assert_eq!(b2_d0.ext4[0].number, 1);
    assert_eq!(b2_d1.ext4[0].number, 0);
    assert_eq!(boot2.closed, Closed::No);

    // Boot 3: Drives physically swapped between M.2 PCI slots (00:04.0 <-> 00:07.0) -> serial
    // tracking STILL keeps the exact same volume names!
    let swapped = [nvme_id(0, 7, 1, "PVFSVOL0"), nvme_id(0, 4, 1, "PVFSDATA")];
    let mut boot3 = StorageLeaseTable::new();
    boot3.load_volume_identities(&saved_map);
    let b3_d0 = boot3.name_volumes_with_identity(0, &swapped[0], true, &look1, SECTOR, true);
    let b3_d1 = boot3.name_volumes_with_identity(1, &swapped[1], true, &look0, SECTOR, true);
    assert_eq!(b3_d0.ext4[0].number, 0);
    assert_eq!(b3_d1.ext4[0].number, 1);
}

#[test]
fn unpersisted_esp_write_failure_still_fails_closed_to_renamed() {
    let mut disk0 = vec![0u8; 3 * MIB];
    gpt(&mut disk0, SECTOR, &[(1, 2)]);
    write_ext4(&mut disk0, MIB, [0x44; 16]);
    let mut disk1 = vec![0u8; 3 * MIB];
    gpt(&mut disk1, SECTOR, &[(1, 2)]);
    write_ext4(&mut disk1, MIB, [0x55; 16]);
    let ids = [nvme_id(0, 4, 1, "A"), nvme_id(0, 5, 1, "B")];
    let look0 = scan_disk(&disk0, |_| false).0;
    let look1 = scan_disk(&disk1, |_| false).0;

    let mut table = StorageLeaseTable::new();
    table.enable_identity_store();
    let _ = table.name_volumes_with_identity(1, &ids[1], true, &look1, SECTOR, true);
    table.looked_at(1, look1.memory, &[]);
    // Deliberately DO NOT call mark_volume_identities_persisted (simulating read-only/failed ESP)!
    let late = table.name_volumes_with_identity(0, &ids[0], true, &look0, SECTOR, true);
    assert!(late.ext4.is_empty());
    table.looked_at(0, look0.memory, &[]);
    table.look_for_linux(None, 2, None);
    assert_eq!(table.closed, Closed::Renamed(0));
}

#[test]
fn duplicate_serials_cloned_uuids_and_reformats_stay_disambiguated() {
    let mut map = VolumeIdentityMap::new();
    // Two disks with identical serial strings -> serial_is_unique = false, disambiguated by PCI slot.
    let dup_ids = [nvme_id(0, 4, 1, "QEMU"), nvme_id(0, 5, 1, "QEMU")];
    assert!(!disk_serial_is_unique(&dup_ids, 0));
    assert!(!disk_serial_is_unique(&dup_ids, 1));
    let v0 = VolumeIdentity {
        disk: dup_ids[0].clone(),
        part_num: 1,
        byte_start: MIB as u64,
        fs_kind: FsKind::Ext4,
        volume_id: vec![0x77; 16],
    };
    // Exact cloned UUID on the second physical disk must receive a distinct volume name!
    let v1_clone = VolumeIdentity {
        disk: dup_ids[1].clone(),
        part_num: 1,
        byte_start: MIB as u64,
        fs_kind: FsKind::Ext4,
        volume_id: vec![0x77; 16],
    };
    assert_eq!(map.resolve_or_assign(&v0, false, |_| false), "vol0");
    assert_eq!(
        map.resolve_or_assign(&v1_clone, false, |n| n == "vol0"),
        "vol1"
    );

    // In-place reformat of same FS kind reuses vol0 and updates UUID.
    let v0_reformatted = VolumeIdentity {
        volume_id: vec![0x88; 16],
        ..v0.clone()
    };
    assert_eq!(
        map.resolve_or_assign(&v0_reformatted, false, |n| n == "vol1"),
        "vol0"
    );

    // Reformat to a different FS kind (ext4 -> btrfs) evicts stale ext4 binding and assigns btrfs0.
    let v0_btrfs = VolumeIdentity {
        fs_kind: FsKind::Btrfs,
        volume_id: vec![0x99; 16],
        ..v0
    };
    assert_eq!(
        map.resolve_or_assign(&v0_btrfs, false, |n| n == "vol1"),
        "btrfs0"
    );
    assert!(!map.reserves("vol0"));

    // Async revision tracking: marking rev N persisted must never mark rev N+1 persisted.
    let rev_before = map.revision();
    let extra = VolumeIdentity {
        disk: nvme_id(0, 6, 1, "EXTRA"),
        part_num: 1,
        byte_start: MIB as u64,
        fs_kind: FsKind::Ntfs,
        volume_id: vec![1; 8],
    };
    assert_eq!(map.resolve_or_assign(&extra, true, |_| false), "ntfs0");
    map.mark_persisted_through(rev_before);
    assert!(map.is_dirty());
    assert!(!map.is_persisted("ntfs0"));
    map.mark_persisted_through(map.revision());
    assert!(!map.is_dirty());
    assert!(map.is_persisted("ntfs0"));
}

#[test]
fn step_b_user_acknowledgment_unlocks_healthy_disks_but_never_bypasses_sleeping_linux() {
    let awake = awake_disk();
    let asleep = sleeping_disk();
    let place0 = Place {
        pci: (0, 0x17, 0),
        sata_port: Some(1),
    };
    let place1 = Place {
        pci: (2, 0, 0),
        sata_port: None,
    };

    // 1. Multiple unstarted hardware places: acknowledging place0 still locks on place1.
    assert_eq!(
        Closed::new_with_acknowledged(None, &[awake], &[place0, place1], &[], &[place0]),
        Closed::NotStarted(place1)
    );
    assert_eq!(
        Closed::new_with_acknowledged(None, &[awake], &[place0, place1], &[], &[place0, place1]),
        Closed::No
    );

    // 2. Permanent read-fault / silent disk 1: default RO -> user acknowledges -> healthy disk 0
    // becomes RW while readable partition on faulted disk 1 stays strictly RO!
    let mut table = StorageLeaseTable::new();
    for (vol, disk) in [("vol0", 0usize), ("vol1", 1usize)] {
        assert!(table.register_partition(PartitionDesc {
            vol_name: String::from(vol),
            disk_idx: disk,
            part_num: 1,
            byte_start: 4096,
            byte_len: 1 << 30,
            sector_size: 512,
            fs_kind: FsKind::Ext4,
            is_esp: false,
            writable_backing: true,
            volume_id: Vec::new(),
        }));
    }
    table.looked_at(0, awake, &[]);
    table.looked_at(1, None, &[]);
    table.looked_at(1, None, &[]);
    assert_eq!(table.disk_read_fault_count(1), 2);
    table.look_for_linux_places(None, 2, &[place0]);
    assert_eq!(table.closed, Closed::NotStarted(place0));
    assert!(table.closed.can_allow_writes_on_other_disks());

    // Default safety: all disks RO.
    let (gen0, slots0) = table.claim_partitions_for_service(|_| true);
    assert!(slots0.iter().all(|s| !s.rw));
    table.release_service_generation(gen0, 1);

    // Explicit user acknowledgment unlocks disk 0 RW, keeps faulted disk 1 RO!
    assert_eq!(
        table.acknowledge_unreadable_disks(None, 2, &[place0]),
        Ok(true)
    );
    assert_eq!(table.closed, Closed::No);
    assert!(table.is_disk_acknowledged_faulted(1));
    assert_eq!(
        table.closed_by_faulted_disk("vol1"),
        Some(FAULTED_DISK_READ_ONLY)
    );
    assert_eq!(table.closed_by_faulted_disk("vol0"), None);

    let (gen1, slots1) = table.claim_partitions_for_service(|_| true);
    let rw_by_vol: BTreeMap<_, _> = slots1
        .iter()
        .map(|s| (s.desc.vol_name.as_str(), s.rw))
        .collect();
    assert!(rw_by_vol["vol0"]);
    assert!(!rw_by_vol["vol1"]);
    assert!(table.bounds_check_io(gen1, 0, 0, 4096, true).is_ok());
    assert!(table.bounds_check_io(gen1, 1, 0, 4096, true).is_err());
    assert!(table.bounds_check_io(gen1, 1, 0, 4096, false).is_ok());
    // open_late on faulted disk 1 also stays strictly :ro.
    assert_eq!(
        table.open_late(gen1, 1),
        Some((String::from("vol1"), String::from("p1:vol1:ext4:ro")))
    );
    table.release_service_generation(gen1, 2);

    // If faulted disk 1 later answers and holds a sleeping Linux, Closed::Asleep overrides IMMEDIATELY!
    table.looked_at(1, asleep, &[]);
    table.look_for_linux_places(None, 2, &[place0]);
    assert_eq!(table.closed, Closed::Asleep);
    assert!(!table.closed.can_allow_writes_on_other_disks());
    assert_eq!(
        table.acknowledge_unreadable_disks(None, 2, &[place0]),
        Err(ASLEEP)
    );

    // 3. Unrefuted UEFI HibernateLocation variable + silent disk MUST NEVER unlock!
    let mut hiber_table = StorageLeaseTable::new();
    hiber_table.looked_at(0, awake, &[]);
    hiber_table.looked_at(1, None, &[]);
    let var = Some(r#"{"uuid":"0f3e0001-0203-0405-0607-08090a0b0cfd","offset":7}"#);
    hiber_table.look_for_linux_places(var, 2, &[]);
    assert_eq!(hiber_table.closed, Closed::Unknown(1));
    assert_eq!(
        hiber_table.acknowledge_unreadable_disks(var, 2, &[]),
        Err(ASLEEP)
    );
    assert!(hiber_table.acknowledged_faulted_disks().is_empty());
}

#[test]
fn step_c_ext4_ntfs_exfat_kernel_and_service_names_never_diverge_under_read_faults() {
    let mut disk0 = vec![0u8; 5 * MIB];
    gpt(&mut disk0, SECTOR, &[(1, 2), (2, 3), (3, 4)]);
    write_ext4(&mut disk0, MIB, [1; 16]);
    write_ntfs(&mut disk0, 2 * MIB, [2; 8]);
    write_exfat(&mut disk0, 3 * MIB, [3; 4]);

    let mut disk1 = vec![0u8; 5 * MIB];
    gpt(&mut disk1, SECTOR, &[(1, 2), (2, 3), (3, 4)]);
    write_ext4(&mut disk1, MIB, [4; 16]);
    write_ntfs(&mut disk1, 2 * MIB, [5; 8]);
    write_exfat(&mut disk1, 3 * MIB, [6; 4]);

    let disks = [disk0, disk1];
    let ids = [nvme_id(0, 4, 1, "SSD-0"), nvme_id(0, 5, 1, "SSD-1")];

    let total_reads: usize = disks.iter().map(|d| scan_disk(d, |_| false).1).sum();
    for lost in 0..total_reads {
        let mut table = StorageLeaseTable::new();
        table.enable_identity_store();
        let mut kernel_vols: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut offset = 0usize;
        for (idx, disk) in disks.iter().enumerate() {
            let (found, reads) = scan_disk(disk, |r| offset + r == lost);
            let named =
                table.name_volumes_with_identity(idx, &ids[idx], true, &found, SECTOR, true);
            for v in named.ext4 {
                kernel_vols.insert(
                    format!("vol{}", v.number),
                    v.superblock[0x68..0x78].to_vec(),
                );
            }
            for v in named.ntfs {
                let id = table
                    .file_map_by_vol_ref(&format!("ntfs{}", v.number))
                    .unwrap()
                    .0
                    .volume_id
                    .clone();
                kernel_vols.insert(format!("ntfs{}", v.number), id);
            }
            for v in named.exfat {
                let id = table
                    .file_map_by_vol_ref(&format!("exfat{}", v.number))
                    .unwrap()
                    .0
                    .volume_id
                    .clone();
                kernel_vols.insert(format!("exfat{}", v.number), id);
            }
            table.looked_at(idx, found.memory, &[]);
            offset += reads;
        }
        let _ = flush_map(&mut table);
        let (gen0, slots0) = table.claim_partitions_for_service(|_| true);
        let svc_vols0: BTreeMap<String, Vec<u8>> = slots0
            .into_iter()
            .map(|s| (s.desc.vol_name, s.desc.volume_id))
            .collect();
        table.release_service_generation(gen0, 1);
        assert_eq!(
            kernel_vols, svc_vols0,
            "initial parity failed on lost read {lost}"
        );

        // Second pass succeeds completely: late volumes fill in with ZERO renaming and 100% parity!
        for (idx, disk) in disks.iter().enumerate() {
            let (found, _) = scan_disk(disk, |_| false);
            let named =
                table.name_volumes_with_identity(idx, &ids[idx], true, &found, SECTOR, true);
            for v in named.ext4 {
                assert!(
                    kernel_vols
                        .insert(
                            format!("vol{}", v.number),
                            v.superblock[0x68..0x78].to_vec()
                        )
                        .is_none()
                );
            }
            for v in named.ntfs {
                let name = format!("ntfs{}", v.number);
                let id = table
                    .file_map_by_vol_ref(&name)
                    .unwrap()
                    .0
                    .volume_id
                    .clone();
                assert!(kernel_vols.insert(name, id).is_none());
            }
            for v in named.exfat {
                let name = format!("exfat{}", v.number);
                let id = table
                    .file_map_by_vol_ref(&name)
                    .unwrap()
                    .0
                    .volume_id
                    .clone();
                assert!(kernel_vols.insert(name, id).is_none());
            }
            table.looked_at(idx, found.memory, &[]);
        }
        table.look_for_linux(None, disks.len(), None);
        assert_eq!(
            table.closed,
            Closed::No,
            "unexpected lock on lost read {lost}"
        );
        let (gen1, slots1) = table.claim_partitions_for_service(|_| true);
        let svc_vols1: BTreeMap<String, Vec<u8>> = slots1
            .into_iter()
            .map(|s| (s.desc.vol_name, s.desc.volume_id))
            .collect();
        table.release_service_generation(gen1, 2);
        assert_eq!(kernel_vols.len(), 6, "lost read {lost}");
        assert_eq!(
            kernel_vols, svc_vols1,
            "post-recovery parity failed on lost read {lost}"
        );
    }
}

#[test]
fn numbered_ntfs_summary_and_storage_status_closed_json_format_cleanly() {
    let mut ntfs_out = String::new();
    write_ntfs_summary_line_numbered_into(
        &[(1, "sata0", 2, "Data"), (3, "nvme1", 1, "")],
        &mut ntfs_out,
    );
    assert_eq!(
        ntfs_out,
        "2 NTFS vol(s): ntfs1('Data',sata0p2) ntfs3(nvme1p1)"
    );

    let mut json_out = String::new();
    let parts = [StoragePartitionView {
        vol: "vol1",
        fs: "ext4",
        disk: 1,
        part: 1,
        mib: 4096,
        esp: false,
        owner: "storage_service",
        rw: false,
    }];
    write_storage_status_json_with_closed(
        &mut json_out,
        "ready",
        2,
        "none",
        true,
        "{}",
        &[],
        &parts,
        StorageClosedView {
            reason: Some("The disk nvme0 gave no answer yet."),
            can_allow_writes: true,
            acknowledged_faulted_disks: &[0],
        },
    );
    assert!(json_out.contains("\"closed\":\"The disk nvme0 gave no answer yet.\""));
    assert!(json_out.contains("\"can_allow_writes\":true"));
    assert!(json_out.contains("\"acknowledged_faulted_disks\":[0]"));
}
