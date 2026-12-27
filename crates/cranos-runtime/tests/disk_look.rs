use cranos_runtime::disk_look::{DiskPartition, Look, SataPort, look, partitions, sata_port};
use cranos_runtime::sleeping_linux::Closed;
use cranos_runtime::storage_service::{FsKind, StorageLeaseTable};
use std::collections::BTreeMap;

const MIB: usize = 1 << 20;
const PAGE: usize = 4096;
const SECTOR: usize = 512;
const UUID: [u8; 16] = *b"0123456789abcdef";
const VARIABLE: &str = r#"{"uuid":"30313233-3435-3637-3839-616263646566","offset":7}"#;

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

fn ext4(disk: &mut [u8], at: usize) {
    ext4_with(disk, at, UUID);
}

fn ext4_with(disk: &mut [u8], at: usize, uuid: [u8; 16]) {
    put(disk, at + 1024 + 56, &[0x53, 0xef]);
    put(disk, at + 1024 + 104, &uuid);
}

fn disk() -> Vec<u8> {
    let mut disk = vec![0; 5 * MIB];
    gpt(&mut disk, SECTOR, &[(1, 2), (2, 3), (3, 5)]);
    ext4(&mut disk, MIB);
    put(&mut disk, MIB + 7 * PAGE + PAGE - 10, b"SWAPSPACE2");
    put(&mut disk, 2 * MIB + 65536 + 64, b"_BHRfS_M");
    put(&mut disk, 3 * MIB + PAGE - 10, b"SWAPSPACE2");
    disk
}

fn look_at(disk: &[u8], variable: Option<&str>, fails: impl Fn(usize) -> bool) -> (Look, usize) {
    let mut reads = 0;
    let found = look(variable, SECTOR, disk.len() as u64, |at, bytes| {
        reads += 1;
        let source = disk.get(at as usize..at as usize + bytes.len());
        !fails(reads - 1) && source.map(|source| bytes.copy_from_slice(source)).is_some()
    });
    (found, reads)
}

fn names(found: &Look) -> Vec<(usize, FsKind)> {
    found
        .parts
        .iter()
        .map(|(part, probe)| (part.part_num, probe.kind()))
        .collect()
}

#[test]
fn a_read_without_an_answer_never_hides_a_sleeping_system() {
    let mut asleep = disk();
    put(&mut asleep, 3 * MIB + PAGE - 10, b"S1SUSPEND\0");
    // Linux sleeps in the swap file, and only the variable names it.
    let mut in_file = disk();
    put(&mut in_file, MIB + 7 * PAGE + PAGE - 10, b"S1SUSPEND\0");
    let mut old_table = vec![0; 2 * MIB];
    put(&mut old_table, 446 + 4, &[0x82]);
    put(&mut old_table, 446 + 8, &2048u32.to_le_bytes());
    put(&mut old_table, 446 + 12, &2048u32.to_le_bytes());
    put(&mut old_table, 510, &[0x55, 0xAA]);
    put(&mut old_table, MIB + PAGE - 10, b"S1SUSPEND\0");
    for (disk, variable) in [(asleep, None), (in_file, Some(VARIABLE)), (old_table, None)] {
        let (whole, reads) = look_at(&disk, variable, |_| false);
        assert_eq!(Closed::new(variable, &[whole.memory], None), Closed::Asleep);
        for lost in 0..reads {
            // The controller works again at the next read, or the first reads get no answer.
            let looks = [
                look_at(&disk, variable, |read| read == lost),
                look_at(&disk, variable, |read| read <= lost),
            ];
            for (found, _) in looks {
                assert_eq!(found.memory, None, "read {lost} of {reads}");
                assert_eq!(
                    Closed::new(variable, &[found.memory], None),
                    Closed::Unknown(0)
                );
                assert!(
                    names(&found)
                        .iter()
                        .all(|name| names(&whole).contains(name)),
                    "read {lost}: {:?}",
                    names(&found)
                );
            }
        }
    }
}

#[test]
fn a_partition_without_an_answer_has_no_file_system() {
    let whole = look_at(&disk(), None, |_| false).0;
    assert_eq!(
        names(&whole),
        [(1, FsKind::Ext4), (2, FsKind::Btrfs), (3, FsKind::Unknown)]
    );
    assert_eq!(Closed::new(None, &[whole.memory], None), Closed::No);
    // The first partition has a bad place. A person can still read the other ones.
    let (disk, bad) = (disk(), MIB as u64 + 1024);
    let found = look(None, SECTOR, disk.len() as u64, |at, bytes| {
        bytes.copy_from_slice(&disk[at as usize..at as usize + bytes.len()]);
        !(at..at + bytes.len() as u64).contains(&bad)
    });
    assert_eq!(
        (names(&found), found.memory),
        (vec![(2, FsKind::Btrfs), (3, FsKind::Unknown)], None)
    );
}

type Names = BTreeMap<String, Vec<u8>>;

fn name(
    table: &mut StorageLeaseTable,
    disks: &[Vec<u8>; 2],
    fails: impl Fn(usize) -> bool,
) -> (Names, usize) {
    let (mut names, mut before) = (Names::new(), 0);
    for (number, disk) in disks.iter().enumerate() {
        let (found, reads) = look_at(disk, None, |read| fails(before + read));
        for volume in table.name_volumes(number, &found, SECTOR, true) {
            assert_eq!(volume.disk, number);
            names.insert(
                format!("vol{}", volume.number),
                volume.superblock[0x68..0x78].to_vec(),
            );
        }
        table.looked_at(number, found.memory, &[]);
        before += reads;
    }
    table.look_for_linux(None, disks.len(), None);
    (names, before)
}

fn service(table: &mut StorageLeaseTable) -> (Names, bool) {
    let (generation, slots) = table.claim_partitions_for_service(|_| true);
    table.release_service_generation(generation, 1);
    let can_write = slots.iter().any(|slot| slot.rw);
    (
        slots
            .into_iter()
            .map(|slot| (slot.desc.vol_name, slot.desc.volume_id))
            .collect(),
        can_write,
    )
}

#[test]
fn a_lost_read_gives_no_name_to_two_volumes() {
    let mut first = vec![0; 5 * MIB];
    gpt(&mut first, SECTOR, &[(1, 2), (2, 3), (3, 5)]);
    let mut second = vec![0; 2 * MIB];
    gpt(&mut second, SECTOR, &[(1, 2)]);
    ext4_with(&mut first, MIB, [1; 16]);
    ext4_with(&mut first, 2 * MIB, [2; 16]);
    put(&mut first, 3 * MIB + PAGE - 10, b"SWAPSPACE2");
    ext4_with(&mut second, MIB, [3; 16]);
    let disks = [first, second];

    let mut table = StorageLeaseTable::new();
    let (usual, reads) = name(&mut table, &disks, |_| false);
    assert_eq!(
        usual.values().map(|id| id[0]).collect::<Vec<_>>(),
        [1, 2, 3]
    );
    assert_eq!(service(&mut table), (usual.clone(), true));
    let mut renamed = 0;
    for lost in 0..reads {
        for only_one in [true, false] {
            let mut table = StorageLeaseTable::new();
            let kernel = name(&mut table, &disks, |read| {
                read == lost || !only_one && read < lost
            })
            .0;
            assert_eq!(
                service(&mut table),
                (kernel.clone(), false),
                "read {lost} of {reads}"
            );
            // Each read of the next look has an answer. The reader of the kernel gets no new volume.
            name(&mut table, &disks, |_| false);
            let (names, can_write) = service(&mut table);
            assert!(
                kernel.iter().all(|(name, id)| names.get(name) == Some(id)),
                "read {lost} of {reads}"
            );
            match table.closed {
                Closed::Renamed(_) => renamed += 1,
                closed => assert_eq!(
                    (closed, &names),
                    (Closed::No, &usual),
                    "read {lost} of {reads}"
                ),
            }
            assert_eq!(can_write, names == usual, "read {lost} of {reads}");
        }
    }
    assert!((1..2 * reads).contains(&renamed));
}

#[test]
fn a_disk_without_a_table_is_one_volume() {
    let mut disk = vec![0; MIB];
    ext4(&mut disk, 0);
    let found = look_at(&disk, None, |_| false).0;
    let whole = DiskPartition {
        part_num: 0,
        byte_start: 0,
        byte_len: MIB as u64,
        is_esp: false,
    };
    assert_eq!(
        (found.parts[0].0, names(&found)),
        (whole, vec![(0, FsKind::Ext4)])
    );
    assert!(found.memory.is_some());
}

#[test]
fn a_table_with_wrong_places_is_no_silent_disk() {
    // Each of these disks answers, so nobody waits for it.
    let mut far_table = disk();
    put(&mut far_table, SECTOR + 72, &u64::MAX.to_le_bytes());
    let mut copy = disk();
    gpt(&mut copy, SECTOR, &[(1, 9), (7, 9)]);
    let tiny = vec![0; SECTOR];
    for (disk, names_there) in [
        (far_table, vec![(0, FsKind::Unknown)]),
        (
            copy,
            vec![
                (1, FsKind::Ext4),
                (2, FsKind::Unknown),
                (3, FsKind::Unknown),
            ],
        ),
        (tiny, vec![(0, FsKind::Unknown)]),
    ] {
        let found = look_at(&disk, None, |_| false).0;
        assert!(found.memory.is_some());
        assert_eq!(names(&found), names_there);
    }
}

#[test]
fn a_table_can_have_large_sectors() {
    let mut disk = vec![0; 4 * MIB];
    gpt(&mut disk, 4096, &[(1, 2)]);
    put(
        &mut disk,
        2 * 4096 + 128,
        &[
            0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E,
            0xC9, 0x3B,
        ],
    );
    put(&mut disk, 2 * 4096 + 128 + 32, &[0, 2]);
    put(&mut disk, 2 * 4096 + 128 + 40, &[0, 3]);
    let found = partitions(4096, disk.len() as u64, |at, bytes| {
        bytes.copy_from_slice(&disk[at as usize..at as usize + bytes.len()]);
        true
    });
    let part = |part_num, byte_start, byte_len, is_esp| DiskPartition {
        part_num,
        byte_start,
        byte_len,
        is_esp,
    };
    assert_eq!(
        found.unwrap(),
        [
            part(1, MIB as u64, MIB as u64, false),
            part(2, 2 * MIB as u64, 257 * 4096, true)
        ]
    );
}

#[test]
fn a_sata_device_that_does_not_talk_can_be_a_disk() {
    let (disk, optical_drive, silent) = (0x0000_0101, 0xEB14_0101, 0xFFFF_FFFF);
    assert_eq!(sata_port(0x133, disk), SataPort::Disk);
    // An empty port, a port that is off and an optical drive are in many computers.
    for (status, signature) in [
        (0, silent),
        (0, disk),
        (4, silent),
        (0x133, optical_drive),
        (0x101, optical_drive),
    ] {
        assert_eq!(
            sata_port(status, signature),
            SataPort::NoDisk,
            "{status:#x}"
        );
    }
    // A restart out of Linux can leave the connection like this. CranOS wakes it.
    for status in [0x233, 0x633, 0x833] {
        assert_eq!(
            [disk, silent, optical_drive].map(|kind| sata_port(status, kind)),
            [SataPort::Asleep, SataPort::Asleep, SataPort::NoDisk]
        );
    }
    // No connection, a disk that the firmware did not start, a box with more disks.
    for (status, signature) in [
        (1, silent),
        (0x601, disk),
        (0x133, silent),
        (0x133, 0x9669_0101),
    ] {
        assert_eq!(
            sata_port(status, signature),
            SataPort::Unknown,
            "{status:#x}"
        );
    }
}
