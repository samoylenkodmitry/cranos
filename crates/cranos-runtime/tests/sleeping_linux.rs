use cranos_boot_info::slots::HibernateLocation;
use cranos_runtime::sleeping_linux::{Closed, OnDisk, Place, look};
use cranos_runtime::storage_service::{FsKind, PartitionDesc, StorageLeaseTable};
use cranos_runtime::windows_disk::WindowsDisk;

const PAGE: usize = 4096;
const FILES: usize = 1 << 20;
const SWAP: usize = 2 << 20;
const UUID: [u8; 16] = [0x0f, 0x3e, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0xfd];
const VARIABLE: &str = r#"{"uuid":"0f3e0001-0203-0405-0607-08090a0b0cfd","offset":7,"kernelVersion":"6.18.1","osReleaseId":"arch"}"#;

fn put(disk: &mut [u8], at: usize, bytes: &[u8]) {
    disk[at..at + bytes.len()].copy_from_slice(bytes);
}

fn disk() -> Vec<u8> {
    let mut disk = vec![0; 3 << 20];
    put(&mut disk, FILES + 1024 + 56, &[0x53, 0xef]);
    put(&mut disk, FILES + 1024 + 104, &UUID);
    put(&mut disk, FILES + 7 * PAGE + PAGE - 10, b"SWAPSPACE2");
    put(&mut disk, SWAP + PAGE - 10, b"SWAPSPACE2");
    put(&mut disk, SWAP + 1024 + 12, &[7; 16]);
    disk
}

fn asleep(disk: &[u8], variable: Option<&str>) -> bool {
    // A disk without a system comes first.
    let closed = Closed::new(
        variable,
        &[
            look(variable, &[(0, 512)], |_, _| false),
            found(disk, variable),
        ],
        None,
    );
    assert!(!matches!(closed, Closed::Unknown(_)));
    closed.is_closed()
}

fn found(disk: &[u8], variable: Option<&str>) -> Option<OnDisk> {
    look(
        variable,
        &[(0, 512), (FILES as u64, 1 << 20), (SWAP as u64, 1 << 20)],
        |at, bytes| {
            bytes.copy_from_slice(&disk[at as usize..at as usize + bytes.len()]);
            true
        },
    )
}

#[test]
fn a_swap_partition_holds_a_sleeping_system() {
    let mut disk = disk();
    assert!(!asleep(&disk, None));
    for kind in [
        &b"S1SUSPEND\0"[..],
        b"S2SUSPEND\0",
        b"ULSUSPEND\0",
        b"LINHIB0001",
    ] {
        put(&mut disk, SWAP + PAGE - 10, kind);
        assert!(asleep(&disk, None));
    }
}

#[test]
fn the_variable_names_a_swap_file() {
    let mut disk = disk();
    // Linux started again, but nobody removed the variable.
    assert!(!asleep(&disk, Some(VARIABLE)));
    put(&mut disk, FILES + 7 * PAGE + PAGE - 10, b"S1SUSPEND\0");
    assert!(asleep(&disk, Some(VARIABLE)));
    // Without the variable nobody can find the swap file.
    assert!(!asleep(&disk, None));
}

#[test]
fn other_file_systems_have_an_identifier_too() {
    let clean = |at: usize, bytes: &[u8], id: usize| {
        let mut disk = vec![0; 3 << 20];
        put(&mut disk, FILES + at, bytes);
        put(&mut disk, FILES + id, &UUID);
        assert!(!asleep(&disk, Some(VARIABLE)));
        put(&mut disk, FILES + 7 * PAGE + PAGE - 10, b"S1SUSPEND\0");
        assert!(asleep(&disk, Some(VARIABLE)));
    };
    clean(0, b"XFSB", 32);
    clean(65536 + 64, b"_BHRfS_M", 65536 + 32);
    clean(PAGE - 10, b"SWAPSPACE2", 1024 + 12);
}

#[test]
fn an_unknown_place_counts_as_a_sleeping_system() {
    let disk = disk();
    // The place is in an encrypted partition, outside of its partition, or the text is another one.
    let far = VARIABLE.replace(":7,", ":256,");
    let huge = VARIABLE.replace(":7,", ":18446744073709551615,");
    for text in [
        &VARIABLE.replace("0f3e", "0f3f"),
        &far,
        &huge,
        "",
        "{}",
        r#"{"uuid":"0f3e","offset":7}"#,
        r#"{"uuid":"0f3e00010203"#,
    ] {
        assert!(asleep(&disk, Some(text)), "{text}");
    }
    assert_eq!(Closed::new(None, &[], None), Closed::No);
}

#[test]
fn a_disk_that_never_answered_can_hold_a_sleeping_system() {
    let mut disk = disk();
    assert_eq!(
        look(None, &[(0, 1 << 20)], |_, _| false),
        None,
        "a disk without an answer"
    );
    let (awake, none) = (found(&disk, None), None);
    assert_eq!(Closed::new(None, &[awake, none], None), Closed::Unknown(1));
    // The place of the variable holds no memory, but another Linux can sleep without a variable.
    assert_eq!(
        Closed::new(Some(VARIABLE), &[none, found(&disk, Some(VARIABLE))], None),
        Closed::Unknown(0)
    );
    put(&mut disk, SWAP + PAGE - 10, b"S1SUSPEND\0");
    assert_eq!(
        Closed::new(None, &[none, found(&disk, None)], None),
        Closed::Asleep
    );

    // The table keeps the last look. A disk that is silent now had no sleeping system at the power-on.
    let mut table = StorageLeaseTable::new();
    table.looked_at(0, awake, &[]);
    assert!(table.look_for_linux(None, 2, None));
    assert_eq!(table.closed, Closed::Unknown(1));
    table.looked_at(1, awake, &[]);
    table.looked_at(0, None, &[]);
    assert!(table.look_for_linux(None, 2, None) && !table.look_for_linux(None, 2, None));
    assert_eq!(table.closed, Closed::No);
}

#[test]
fn a_disk_that_did_not_start_closes_all_disks_until_the_next_power_on() {
    let mut disk = disk();
    let awake = found(&disk, None);
    let place = Place {
        pci: (0, 0x17, 0),
        sata_port: Some(2),
    };
    let closed = Closed::new(None, &[awake], Some(place));
    assert_eq!(closed, Closed::NotStarted(place));
    let text = "The disk at PCI 00:17.0, SATA port 2 did not start, and a Linux can sleep there. \
                CranOS only reads the disks. Restart the computer or remove the disk.";
    assert_eq!(closed.tell(|_| unreachable!()).unwrap(), text);
    assert!(
        closed
            .why()
            .unwrap()
            .starts_with("A disk did not start, and a Linux can sleep there.")
    );
    // The place of the variable can be there too.
    assert_eq!(
        Closed::new(Some(VARIABLE), &[], Some(place)),
        Closed::NotStarted(place)
    );
    put(&mut disk, SWAP + PAGE - 10, b"S1SUSPEND\0");
    assert_eq!(
        Closed::new(None, &[found(&disk, None)], Some(place)),
        Closed::Asleep
    );

    // CranOS still waits for the disk that can answer.
    let mut table = StorageLeaseTable::new();
    assert!(table.look_for_linux(None, 2, Some(place)));
    assert_eq!(
        (table.closed, table.unknown_disk(2)),
        (Closed::NotStarted(place), Some(0))
    );
    table.looked_at(0, awake, &[]);
    assert_eq!(table.unknown_disk(2), Some(1));
    table.looked_at(1, awake, &[]);
    assert!(!table.look_for_linux(None, 2, Some(place)));
    assert_eq!(
        (table.closed, table.unknown_disk(2)),
        (Closed::NotStarted(place), None)
    );
}

#[test]
fn the_loader_hands_over_the_variable() {
    let bytes = |text: &str| {
        text.encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    };
    let variable = HibernateLocation::new(&bytes(&format!("{VARIABLE}\0")));
    assert_eq!(variable.text(), Some(VARIABLE));
    assert_eq!(HibernateLocation::NONE.text(), None);
    assert_eq!(HibernateLocation::new(&[]).text(), Some(""));
    // Only the first values count, so the end of a long text can go.
    let long = VARIABLE.replace("arch", &"ä".repeat(600));
    let text = HibernateLocation::new(&bytes(&long))
        .text()
        .unwrap()
        .to_string();
    assert!(text.len() == 512 && text.ends_with("??") && !asleep(&disk(), Some(&text)));
    // An older loader leaves other bytes in the page.
    for other in [0u8, 0xff, 0x43] {
        let old: HibernateLocation =
            unsafe { core::mem::transmute([other; size_of::<HibernateLocation>()]) };
        assert_eq!(old.text(), None);
    }
}

#[test]
fn a_sleeping_system_makes_each_partition_read_only() {
    let mut table = StorageLeaseTable::new();
    for (number, fs_kind) in [FsKind::Ext4, FsKind::Btrfs, FsKind::Exfat]
        .into_iter()
        .enumerate()
    {
        assert!(table.register_partition(PartitionDesc {
            vol_name: format!("vol{number}"),
            disk_idx: number,
            part_num: 1,
            byte_start: 0,
            byte_len: 1 << 30,
            sector_size: 512,
            fs_kind,
            is_esp: false,
            writable_backing: true,
            volume_id: Vec::new(),
        }));
    }
    let place = Place {
        pci: (1, 0, 0),
        sata_port: None,
    };
    for closed in [
        Closed::Asleep,
        Closed::NotStarted(place),
        Closed::Unknown(7),
        Closed::Renamed(0),
        Closed::No,
    ] {
        table.closed = closed;
        let asleep = closed != Closed::No;
        let (generation, slots) = table.claim_partitions_for_service(|_| true);
        assert_eq!(slots.len(), 3);
        for slot in slots {
            assert_eq!(slot.rw, !asleep);
            assert_eq!(slot.serial.ends_with(":ro"), asleep, "{}", slot.serial);
            // The service cannot write, whatever it answers.
            table.confirm_mounted(generation, &slot.desc.vol_name, true);
            assert_eq!(
                table.active_service_vol(&slot.desc.vol_name),
                Some((generation, !asleep))
            );
            assert_eq!(
                table
                    .bounds_check_io(generation, slot.slot, 0, 4096, true)
                    .is_err(),
                asleep
            );
            assert!(
                table
                    .bounds_check_io(generation, slot.slot, 0, 4096, false)
                    .is_ok()
            );
        }
        table.release_service_generation(generation, 1);
    }
}

fn part(vol: &str, disk_idx: usize, fs_kind: FsKind) -> PartitionDesc {
    PartitionDesc {
        vol_name: vol.into(),
        disk_idx,
        part_num: 1,
        byte_start: 4096,
        byte_len: 1 << 30,
        sector_size: 512,
        fs_kind,
        is_esp: false,
        writable_backing: true,
        volume_id: Vec::new(),
    }
}

#[test]
fn a_disk_that_answers_after_the_names_are_given_keeps_all_disks_closed() {
    let awake = found(&disk(), None);
    let mut table = StorageLeaseTable::new();
    // Disk 1 is silent at the power-on, so the volume of disk 2 gets its name.
    assert!(
        !table.answers_too_late(0, &[(1, FsKind::Ntfs)])
            && table.register_partition(part("ntfs0", 0, FsKind::Ntfs))
    );
    assert!(
        !table.answers_too_late(2, &[(1, FsKind::Ext4)])
            && table.register_partition(part("vol0", 2, FsKind::Ext4))
    );
    // The names of a USB stick have no order.
    assert!(table.register_partition(part("usb0", 9, FsKind::Exfat)));
    table.looked_at(0, awake, &[]);
    table.looked_at(2, awake, &[]);
    assert!(table.look_for_linux(None, 3, None));
    assert_eq!(table.closed, Closed::Unknown(1));

    // The disk has other volumes than the one behind it. No name is wrong.
    assert!(!table.answers_too_late(1, &[(1, FsKind::Ntfs), (2, FsKind::Exfat)]));
    // `vol0` was its name in each power-on before. A program would find an empty home.
    assert!(table.answers_too_late(1, &[(1, FsKind::Exfat), (2, FsKind::Ext4)]));
    table.looked_at(1, awake, &[]);
    assert!(table.look_for_linux(None, 3, None));
    assert_eq!(table.closed, Closed::Renamed(1));
    let (_, slots) = table.claim_partitions_for_service(|disk| disk < 3);
    assert!(
        slots.iter().all(|slot| !slot.rw),
        "a program can write to the wrong volume"
    );

    // A known disk that was silent for some time keeps its names.
    assert!(!table.answers_too_late(0, &[(1, FsKind::Ntfs), (2, FsKind::Ext4)]));
}

#[test]
fn a_partition_without_an_answer_shifts_no_name() {
    let awake = found(&disk(), None);
    let (ext4, ntfs) = (FsKind::Ext4, FsKind::Ntfs);
    // The first partition gives no answer at the power-on, so the second one gets its name.
    let [mut table, mut other] = [(); 2].map(|()| {
        let mut table = StorageLeaseTable::new();
        assert!(!table.answers_too_late(0, &[(2, ext4)]));
        assert!(table.register_partition(PartitionDesc {
            part_num: 2,
            byte_start: 2 << 30,
            ..part("vol0", 0, ext4)
        }));
        table.looked_at(0, None, &[]);
        assert!(table.look_for_linux(None, 1, None));
        assert_eq!(table.closed, Closed::Unknown(0));
        table
    });

    // The first partition was `vol0` in each power-on before.
    assert!(table.answers_too_late(0, &[(1, ext4), (2, ext4)]));
    table.looked_at(0, awake, &[]);
    assert!(table.look_for_linux(None, 1, None));
    assert_eq!(table.closed, Closed::Renamed(0));

    // It has another kind of name, so no name is wrong.
    assert!(!other.answers_too_late(0, &[(1, ntfs), (2, ext4)]));
    assert!(other.register_partition(part("ntfs0", 0, ntfs)));
    other.looked_at(0, awake, &[]);
    assert!(other.look_for_linux(None, 1, None));
    assert_eq!(other.closed, Closed::No);
    // Somebody makes a partition while CranOS runs. It is new and takes the next name.
    assert!(!other.answers_too_late(0, &[(0, ext4), (1, ntfs), (2, ext4)]));
}

#[test]
fn a_volume_of_a_silent_disk_opens_later_with_no_more_rights() {
    let mut table = StorageLeaseTable::new();
    for (vol, disk, fs) in [
        ("vol0", 0, FsKind::Ext4),
        ("vol1", 1, FsKind::Ext4),
        ("ntfs0", 1, FsKind::Ntfs),
    ] {
        let mut part = part(vol, disk, fs);
        part.byte_start += if vol == "ntfs0" { 2 << 30 } else { 0 };
        assert!(table.register_partition(part));
    }
    // The disk of `vol0` never answered before. Its next volume takes no name of another one.
    assert_eq!(
        (table.free_name(FsKind::Ext4), table.free_name(FsKind::Vfat)),
        ("vol2".into(), "vfat0".into())
    );
    table.note_silence(1);
    let (generation, slots) = table.claim_partitions_for_service(|_| true);
    // Nobody looked at the NTFS volume yet.
    assert_eq!(
        slots.iter().map(|slot| slot.rw).collect::<Vec<_>>(),
        [true, true, false]
    );
    assert!(table.confirm_mounted(generation, "vol0", true));
    assert_eq!(table.mounted_slots(generation), [0]);
    assert_eq!(table.open_late(generation, 0), None, "it is open already");
    assert_eq!(
        table.open_late(generation + 1, 1),
        None,
        "another start of the service"
    );

    // The disk answers. Windows closed its volume, but the service got the disk only for reading.
    assert!(
        table
            .looked_at(1, None, &[(4096 + (2 << 30), WindowsDisk::Closed)])
            .is_empty()
    );
    assert_eq!(
        table.open_late(generation, 1),
        Some(("vol1".into(), "p1:vol1:ext4:rw".into()))
    );
    assert_eq!(
        table.open_late(generation, 2),
        Some(("ntfs0".into(), "p2:ntfs0:ntfs3:ro".into()))
    );
    // A sleeping Linux closes the volume for changes before the service opens it.
    table.closed = Closed::Asleep;
    assert_eq!(
        table.open_late(generation, 1),
        Some(("vol1".into(), "p1:vol1:ext4:ro".into()))
    );
    assert!(table.bounds_check_io(generation, 1, 0, 4096, true).is_err());
    assert!(table.confirm_mounted(generation, "vol1", true));
    assert_eq!(table.active_service_vol("vol1"), Some((generation, false)));
    assert_eq!(table.mounted_slots(generation), [0, 1]);
}
