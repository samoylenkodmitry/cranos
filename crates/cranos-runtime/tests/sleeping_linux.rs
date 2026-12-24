use cranos_boot_info::slots::HibernateLocation;
use cranos_runtime::sleeping_linux::is_asleep;
use cranos_runtime::storage_service::{FsKind, PartitionDesc, StorageLeaseTable};

const PAGE: usize = 4096;
const FILES: usize = 1 << 20;
const SWAP: usize = 2 << 20;
const UUID: [u8; 16] = [0x0f, 0x3e, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0xfd];
const VARIABLE: &str = r#"{"uuid":"0f3e0001-0203-0405-0607-08090a0b0cfd","offset":7,"kernelVersion":"6.18.1","osReleaseId":"arch"}"#;

fn put(disk: &mut [u8], at: usize, bytes: &[u8]) {
    disk[at..at + bytes.len()].copy_from_slice(bytes);
}

/// A disk with an ext4 partition and a swap partition. The ext4 partition has a swap file at page 7.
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
    let parts = [(0, 0, 512), (3, FILES as u64, 1 << 20), (3, SWAP as u64, 1 << 20)];
    is_asleep(variable, &parts, |number, at, bytes| {
        assert_eq!(number, 3);
        bytes.copy_from_slice(&disk[at as usize..at as usize + bytes.len()]);
        true
    })
}

#[test]
fn a_swap_partition_holds_a_sleeping_system() {
    let mut disk = disk();
    assert!(!asleep(&disk, None));
    for kind in [&b"S1SUSPEND\0"[..], b"S2SUSPEND\0", b"ULSUSPEND\0", b"LINHIB0001"] {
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
    for text in [&VARIABLE.replace("0f3e", "0f3f"), &far, &huge, "", "{}", r#"{"uuid":"0f3e","offset":7}"#, r#"{"uuid":"0f3e00010203"#] {
        assert!(asleep(&disk, Some(text)), "{text}");
    }
    assert!(is_asleep(None, &[(0, 0, 1 << 20)], |_, _, _| false), "a disk without an answer");
    assert!(!is_asleep(None, &[], |_, _, _| false));
}

#[test]
fn the_loader_hands_over_the_variable() {
    let bytes = |text: &str| text.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<_>>();
    let variable = HibernateLocation::new(&bytes(&format!("{VARIABLE}\0")));
    assert_eq!(variable.text(), Some(VARIABLE));
    assert_eq!(HibernateLocation::NONE.text(), None);
    assert_eq!(HibernateLocation::new(&[]).text(), Some(""));
    // Only the first values count, so the end of a long text can go.
    let long = VARIABLE.replace("arch", &"ä".repeat(600));
    let text = HibernateLocation::new(&bytes(&long)).text().unwrap().to_string();
    assert!(text.len() == 512 && text.ends_with("??") && !asleep(&disk(), Some(&text)));
    // An older loader leaves other bytes in the page.
    for other in [0u8, 0xff, 0x43] {
        let old: HibernateLocation = unsafe { core::mem::transmute([other; size_of::<HibernateLocation>()]) };
        assert_eq!(old.text(), None);
    }
}

#[test]
fn a_sleeping_system_makes_each_partition_read_only() {
    let mut table = StorageLeaseTable::new();
    for (number, fs_kind) in [FsKind::Ext4, FsKind::Btrfs, FsKind::Exfat].into_iter().enumerate() {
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
    for asleep in [true, false] {
        table.linux_is_asleep = asleep;
        let (generation, slots) = table.claim_partitions_for_service(|_| true);
        assert_eq!(slots.len(), 3);
        for slot in slots {
            assert_eq!(slot.rw, !asleep);
            assert_eq!(slot.serial.ends_with(":ro"), asleep, "{}", slot.serial);
            // The service cannot write, whatever it answers.
            table.confirm_mounted(generation, &slot.desc.vol_name, true);
            assert_eq!(table.active_service_vol(&slot.desc.vol_name), Some((generation, !asleep)));
            assert_eq!(table.bounds_check_io(generation, slot.slot, 0, 4096, true).is_err(), asleep);
            assert!(table.bounds_check_io(generation, slot.slot, 0, 4096, false).is_ok());
        }
        table.release_service_generation(generation, 1);
    }
}
