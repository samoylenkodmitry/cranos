//! CranOS writes to no disk that Windows left open.
use cranos_runtime::file_ops::rules::{Hiberfile, WINDOWS_SLEEPS};
use cranos_runtime::storage_service::{FsKind, PartitionDesc, StorageLeaseTable};
use cranos_runtime::windows_disk::{CUT_OFF, LOG_BYTES, NOT_CLOSED, UNREADABLE, WindowsDisk};

/// A restart page with this number. `nobody`: the log has no user. `clean`: Windows closed it.
fn page(number: u64, nobody: bool, clean: bool) -> Vec<u8> {
    let mut page = vec![0; 4096];
    page[..4].copy_from_slice(b"RSTR");
    page[24..26].copy_from_slice(&48u16.to_le_bytes());
    page[48..56].copy_from_slice(&number.to_le_bytes());
    page[60..62].copy_from_slice(&if nobody { 0xffffu16 } else { 0 }.to_le_bytes());
    page[62..64].copy_from_slice(&if clean { 2u16 } else { 0 }.to_le_bytes());
    page
}

fn state(flags: u16, pages: [Vec<u8>; 2]) -> WindowsDisk {
    WindowsDisk::new(Some(flags), Some(&pages.concat()), &Hiberfile::Missing)
}

#[test]
fn the_newest_page_of_the_log_counts() {
    use WindowsDisk::{Closed, CutOff, NotClosed, Unknown};
    let empty = || vec![0xff; 4096];
    for (pages, expected) in [
        ([page(5, false, true), page(4, false, false)], Closed),
        ([page(5, false, true), page(6, false, false)], NotClosed),
        ([page(5, true, false), page(5, true, false)], Closed),
        ([empty(), empty()], Closed),
        ([empty(), page(1, false, false)], NotClosed),
        ([vec![0; 4096], vec![0; 4096]], Unknown),
    ] {
        assert_eq!(state(0, pages.clone()), expected);
        // The volume waits for a check. Only a driver of Linux leaves an empty log.
        let dirty = match expected {
            Unknown => Unknown,
            _ if pages == [empty(), empty()] => CutOff,
            _ => NotClosed,
        };
        assert_eq!(state(1, pages), dirty);
    }
    let mut far = page(1, true, true);
    far[24..26].copy_from_slice(&500u16.to_le_bytes());
    assert_eq!(state(0, [far.clone(), far]), Unknown, "an area over the end of the sector");
    let log = [page(5, true, true), page(4, true, true)].concat();
    assert_eq!(WindowsDisk::new(None, Some(&log), &Hiberfile::Missing), Unknown);
    assert_eq!(WindowsDisk::new(Some(0), None, &Hiberfile::Missing), Unknown);
    assert_eq!(WindowsDisk::new(Some(0), Some(&log[..LOG_BYTES - 1]), &Hiberfile::Missing), Unknown);
}

#[test]
fn a_hibernation_file_comes_first() {
    let log = [page(5, true, true), page(4, true, true)].concat();
    let with = |hiberfile| WindowsDisk::new(Some(0), Some(&log), &hiberfile);
    let file = |start: &[u8]| Hiberfile::Found(8192, [start, &[0; 4092]].concat());
    assert_eq!(with(file(b"hibr")), WindowsDisk::Asleep);
    assert_eq!(with(file(b"wake")), WindowsDisk::Closed);
    assert_eq!(with(Hiberfile::Unknown), WindowsDisk::Unknown);
    assert_eq!(WindowsDisk::new(Some(1), None, &file(b"HIBR")), WindowsDisk::Asleep);
}

#[test]
fn the_service_opens_the_disks_of_windows_for_reading() {
    let mut table = StorageLeaseTable::new();
    for (number, (name, fs_kind)) in
        [("vol0", FsKind::Ext4), ("ntfs0", FsKind::Ntfs), ("ntfs1", FsKind::Ntfs), ("exfat0", FsKind::Exfat)].into_iter().enumerate()
    {
        assert!(table.register_partition(PartitionDesc {
            vol_name: name.into(),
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
    use WindowsDisk::{Asleep, Closed, CutOff, NotClosed, Unknown};
    for (states, writable, why) in [
        ([Closed, Closed], &["vol0", "ntfs0", "ntfs1", "exfat0"][..], None),
        ([Closed, Asleep], &["vol0"], Some(WINDOWS_SLEEPS)),
        ([NotClosed, Closed], &["vol0", "ntfs1", "exfat0"], Some(NOT_CLOSED)),
        ([Unknown, Closed], &["vol0", "ntfs1", "exfat0"], Some(UNREADABLE)),
        ([CutOff, Closed], &["vol0", "ntfs1", "exfat0"], Some(CUT_OFF)),
    ] {
        table.windows = vec![("ntfs0".into(), states[0]), ("ntfs1".into(), states[1])];
        let (generation, slots) = table.claim_partitions_for_service(|_| true);
        let open: Vec<_> = slots.iter().filter(|slot| slot.rw).map(|slot| slot.desc.vol_name.as_str()).collect();
        assert_eq!(open, writable, "{states:?}");
        assert_eq!(table.closed_by_windows("ntfs0"), why, "{states:?}");
        assert_eq!(table.closed_by_windows("vol0"), None);
        for slot in &slots {
            assert_eq!(slot.serial.ends_with(":ro"), !slot.rw, "{}", slot.serial);
        }
        table.release_service_generation(generation);
    }
}

/// A stick has two partitions. The person allows changes on it while Windows sleeps on another disk.
#[test]
fn a_stick_has_own_rules_and_its_ntfs_stays_closed() {
    let mut table = StorageLeaseTable::new();
    for (vol_name, disk_idx, part_num, fs_kind) in
        [("ntfs0", 0, 1, FsKind::Ntfs), ("usb1", 100, 1, FsKind::Exfat), ("usb2", 100, 2, FsKind::Ntfs)]
    {
        assert!(table.register_partition(PartitionDesc {
            vol_name: vol_name.into(),
            disk_idx,
            part_num,
            byte_start: (part_num as u64) << 30,
            byte_len: 1 << 30,
            sector_size: 512,
            fs_kind,
            is_esp: false,
            writable_backing: true,
            volume_id: Vec::new(),
        }));
    }
    table.windows = vec![("ntfs0".into(), WindowsDisk::Asleep)];
    let (_, slots) = table.claim_partitions_for_service(|disk| disk == 100);
    let open: Vec<_> = slots.iter().map(|slot| (slot.desc.vol_name.as_str(), slot.rw)).collect();
    // Nobody looked at the log of the NTFS partition, and a mount for writing empties it.
    assert_eq!(open, [("usb1", true), ("usb2", false)]);
    assert_eq!(table.closed_by_windows("usb1"), None);
}
