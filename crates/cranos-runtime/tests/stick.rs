//! The volumes of a stick, read from disks in memory.
use cranos_runtime::stick::{Blocks, Found, Volume, guids_now, look};
use cranos_runtime::storage_service::FsKind;
use std::cell::Cell;
use std::future::Future;
use std::task::{Context, Poll, Waker};

const MIB: usize = 1 << 20;
const EXFAT_ID: [u8; 4] = [0x7A, 1, 0, 0x5C];

fn now<T>(job: impl Future<Output = T>) -> T {
    match std::pin::pin!(job).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => panic!("the disk waits"),
    }
}

struct Disk {
    bytes: Vec<u8>,
    /// The disk goes away after this number of reads.
    reads: Cell<usize>,
}

impl Blocks for Disk {
    async fn read(&self, offset: u64, len: usize) -> Option<Vec<u8>> {
        self.reads.set(self.reads.get().checked_sub(1)?);
        let start = offset as usize;
        Some(self.bytes.get(start..start + len).expect("a read past the end of the disk").to_vec())
    }
}

fn found(bytes: Vec<u8>, sector: usize, hibernation: Option<&str>) -> Found {
    let size = bytes.len() as u64;
    now(look(&Disk { bytes, reads: Cell::new(1000) }, sector, size, hibernation)).unwrap()
}

fn survey(bytes: Vec<u8>, sector: usize) -> Vec<Volume> {
    found(bytes, sector, None).volumes
}

fn put(bytes: &mut [u8], at: usize, data: &[u8]) {
    bytes[at..at + data.len()].copy_from_slice(data);
}

fn entry(name: &[u8; 11], kind: u8) -> [u8; 32] {
    let mut entry = [0; 32];
    entry[..11].copy_from_slice(name);
    entry[11] = kind;
    entry
}

/// `label` is the name in the root folder. The start of the volume has another one.
fn fat(fat32: bool, label: Option<&[u8; 11]>) -> Vec<u8> {
    let mut fs = vec![0; 2 * MIB];
    put(&mut fs, 11, &512u16.to_le_bytes());
    fs[13] = 8;
    put(&mut fs, 14, &32u16.to_le_bytes());
    fs[16] = 2;
    put(&mut fs, 510, &[0x55, 0xAA]);
    let root = if fat32 {
        put(&mut fs, 36, &100u32.to_le_bytes());
        put(&mut fs, 44, &5u32.to_le_bytes());
        put(&mut fs, 71, b"OLD NAME   ");
        put(&mut fs, 82, b"FAT32   ");
        (32 + 200 + 3 * 8) * 512
    } else {
        put(&mut fs, 17, &512u16.to_le_bytes());
        put(&mut fs, 22, &100u16.to_le_bytes());
        put(&mut fs, 43, b"NO NAME    ");
        put(&mut fs, 54, b"FAT16   ");
        (32 + 200) * 512
    };
    let mut entries = vec![entry(b"\xE5OTHER     ", 0x08), entry(b"A LONG NAME", 0x0F), entry(b"FILE    TXT", 0x20)];
    entries.extend(label.map(|label| entry(label, 0x08)));
    put(&mut fs, root, &entries.concat());
    fs
}

fn exfat(label: &str) -> Vec<u8> {
    let mut fs = vec![0; 2 * MIB];
    put(&mut fs, 3, b"EXFAT   ");
    put(&mut fs, 88, &256u32.to_le_bytes());
    put(&mut fs, 96, &4u32.to_le_bytes());
    put(&mut fs, 100, &EXFAT_ID);
    (fs[108], fs[109]) = (9, 3);
    put(&mut fs, 510, &[0x55, 0xAA]);
    let units: Vec<u8> = label.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let mut entry = [vec![0x83, (units.len() / 2) as u8], units].concat();
    entry.resize(32, 0);
    put(&mut fs, (256 + 2 * 8) * 512, &[[0x81; 32].as_slice(), &entry].concat());
    fs
}

fn ext4(label: &str) -> Vec<u8> {
    let mut fs = vec![0; MIB];
    put(&mut fs, 1024 + 56, &[0x53, 0xEF]);
    put(&mut fs, 1024 + 0x78, label.as_bytes());
    fs
}

fn cd(label: &str) -> Vec<u8> {
    let mut fs = vec![0; MIB];
    put(&mut fs, 32 * 1024, b"\x01CD001\x01\x00");
    put(&mut fs, 32 * 1024 + 40, format!("{label:32}").as_bytes());
    fs
}

/// Puts the volumes behind a table in the first sector. Each one starts at a whole MiB.
fn mbr(sector: usize, parts: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut disk = vec![0; MIB];
    for (index, (kind, fs)) in parts.iter().enumerate() {
        let at = 446 + index * 16;
        disk[at + 4] = *kind;
        let start = disk.len();
        put(&mut disk, at + 8, &((start / sector) as u32).to_le_bytes());
        put(&mut disk, at + 12, &((fs.len() / sector) as u32).to_le_bytes());
        disk.extend(fs);
    }
    put(&mut disk, 510, &[0x55, 0xAA]);
    disk
}

fn gpt(sector: usize, parts: &[([u8; 16], Vec<u8>)]) -> Vec<u8> {
    let mut disk = vec![0; MIB];
    put(&mut disk, 446 + 4, &[0xEE]);
    put(&mut disk, 510, &[0x55, 0xAA]);
    put(&mut disk, sector, b"EFI PART");
    put(&mut disk, sector + 72, &2u64.to_le_bytes());
    put(&mut disk, sector + 80, &128u32.to_le_bytes());
    put(&mut disk, sector + 84, &128u32.to_le_bytes());
    for (index, (kind, fs)) in parts.iter().enumerate() {
        let at = 2 * sector + index * 128;
        let start = disk.len();
        put(&mut disk, at, kind);
        put(&mut disk, at + 32, &((start / sector) as u64).to_le_bytes());
        put(&mut disk, at + 40, &(((start + fs.len()) / sector - 1) as u64).to_le_bytes());
        disk.extend(fs);
    }
    disk.resize(disk.len() + MIB, 0);
    disk
}

const ESP: [u8; 16] =
    [0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B];

fn brief(found: &[Volume]) -> Vec<(usize, FsKind, &str)> {
    found.iter().map(|volume| (volume.part, volume.fs, volume.label.as_str())).collect()
}

#[test]
fn a_stick_from_the_shop_has_one_volume() {
    let found = survey(mbr(512, &[(0x0C, fat(true, Some(b"HOLIDAY 26 ")))]), 512);
    assert_eq!(brief(&found), [(1, FsKind::Vfat, "HOLIDAY 26")]);
    assert_eq!((found[0].start, found[0].len), (MIB as u64, 2 * MIB as u64));
    for sector in [512, 4096] {
        let found = survey(mbr(sector, &[(0x07, exfat("Фото 2026"))]), sector);
        assert_eq!(brief(&found), [(1, FsKind::Exfat, "Фото 2026")]);
        assert_eq!(found[0].id, EXFAT_ID);
    }
}

#[test]
fn a_disk_without_a_table_is_one_volume() {
    for (fs, kind) in [
        (fat(true, Some(b"WHOLE      ")), FsKind::Vfat),
        (fat(false, Some(b"WHOLE      ")), FsKind::Vfat),
        (exfat("WHOLE"), FsKind::Exfat),
        (ext4("WHOLE"), FsKind::Ext4),
        (cd("WHOLE"), FsKind::Iso9660),
    ] {
        let len = fs.len() as u64;
        let found = survey(fs, 512);
        assert_eq!(brief(&found), [(0, kind, "WHOLE")]);
        assert_eq!((found[0].start, found[0].len), (0, len));
    }
}

#[test]
fn the_program_text_in_the_first_sector_is_no_table() {
    let mut fs = fat(true, Some(b"WHOLE      "));
    // The start program of a FAT volume has its messages in this place.
    put(&mut fs, 446, b"\r\nRemove disks or other media.\xFF\r\nDisk error\xFF\r\nPress any key");
    assert_eq!(brief(&survey(fs, 512)), [(0, FsKind::Vfat, "WHOLE")]);
}

#[test]
fn the_volume_for_the_firmware_stays_hidden() {
    let data = [7; 16];
    for sector in [512, 4096] {
        let disk = gpt(sector, &[(ESP, fat(true, Some(b"EFI        "))), (data, exfat("Data")), (data, ext4("Linux"))]);
        assert_eq!(brief(&survey(disk, sector)), [(2, FsKind::Exfat, "Data"), (3, FsKind::Ext4, "Linux")]);
    }
    let disk = mbr(512, &[(0x07, exfat("Ventoy")), (0xEF, fat(false, None))]);
    assert_eq!(brief(&survey(disk, 512)), [(1, FsKind::Exfat, "Ventoy")]);
}

#[test]
fn an_installer_is_one_disc() {
    let mut disk = cd("ARCH_202612");
    disk.resize(8 * MIB, 0);
    let table = mbr(512, &[(0x00, Vec::new())]);
    put(&mut disk, 0, &table[..512]);
    // The first partition covers the disc. The second one is for the firmware.
    for (at, start, kind) in [(446, 64u32, 0x17), (462, 4096, ESP_BYTE)] {
        disk[at + 4] = kind;
        put(&mut disk, at + 8, &start.to_le_bytes());
        put(&mut disk, at + 12, &2048u32.to_le_bytes());
    }
    assert_eq!(brief(&survey(disk, 512)), [(0, FsKind::Iso9660, "ARCH_202612")]);
}
const ESP_BYTE: u8 = 0xEF;

#[test]
fn a_new_table_hides_the_old_file_system() {
    // Nobody removed the old disc or the old Linux volume from the start of the stick.
    for old in [cd("OLD"), ext4("OLD")] {
        let mut disk = mbr(512, &[(0x0C, fat(true, Some(b"NEW        ")))]);
        put(&mut disk, 1024, &old[1024..MIB]);
        assert_eq!(brief(&survey(disk, 512)), [(1, FsKind::Vfat, "NEW")]);
    }
}

#[test]
fn a_volume_without_a_name_has_an_empty_one() {
    assert_eq!(survey(fat(false, None), 512)[0].label, "");
    // An old system wrote the name only into the first sector.
    assert_eq!(survey(fat(true, None), 512)[0].label, "OLD NAME");
    assert_eq!(survey(exfat(""), 512)[0].label, "");
}

#[test]
fn a_label_cannot_change_the_row() {
    assert_eq!(survey(ext4("a\nb\u{202E}c\td"), 512)[0].label, "a b c d");
    assert_eq!(survey(fat(true, Some(b"B\x99CHER     ")), 512)[0].label, "B_CHER");
}

#[test]
fn a_wrong_table_gives_no_volume() {
    let mut disk = mbr(512, &[(0x0C, fat(true, None)), (0x07, exfat("Real"))]);
    // The first partition ends behind the disk.
    put(&mut disk, 446 + 12, &u32::MAX.to_le_bytes());
    assert_eq!(brief(&survey(disk.clone(), 512)), [(2, FsKind::Exfat, "Real")]);
    let mut disk = gpt(512, &[([7; 16], exfat("Real"))]);
    put(&mut disk, 512 + 72, &u64::MAX.to_le_bytes());
    assert_eq!(survey(disk, 512), []);
    assert_eq!(survey(vec![0; 4 * MIB], 512), []);
    assert_eq!(survey(vec![0; 512], 512), []);
}

#[test]
fn wild_numbers_in_a_volume_do_no_harm() {
    let mut number = 1u64;
    for fs in [fat(true, None), fat(false, None), exfat("Real"), ext4("Real"), cd("Real")] {
        for _ in 0..3000 {
            let mut disk = fs.clone();
            for _ in 0..8 {
                number = number.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                disk[(number >> 33) as usize % 512] = (number >> 24) as u8;
            }
            survey(disk, 512);
        }
    }
}

#[test]
fn a_stick_can_go_away_during_the_survey() {
    let bytes = gpt(512, &[(ESP, fat(true, None)), ([7; 16], exfat("Data"))]);
    let size = bytes.len() as u64;
    let disk = Disk { bytes, reads: Cell::new(1000) };
    now(look(&disk, 512, size, None)).unwrap();
    for last in 0..1000 - disk.reads.get() {
        disk.reads.set(last);
        assert_eq!(now(look(&disk, 512, size, None)), None, "after {last} reads");
    }
}

#[test]
fn the_look_finds_what_closes_a_stick() {
    const SWAP: &str = r#"{"uuid":"0f3e0001-0203-0405-0607-08090a0b0cfd","offset":7}"#;
    let mut swap = vec![0; MIB];
    put(&mut swap, 4096 - 10, b"SWAPSPACE2");
    let mut disk = gpt(512, &[(ESP, fat(true, None)), ([1; 16], fat(true, Some(b"PHOTOS     "))), ([2; 16], swap)]);
    for (index, id) in [[7; 16], [8; 16], [9; 16]].iter().enumerate() {
        put(&mut disk, 1024 + index * 128 + 16, id);
    }
    // The start partition has no row in Files, but its identifier counts.
    let look = |disk: &[u8], variable| found(disk.to_vec(), 512, variable);
    let clean = look(&disk, None);
    assert_eq!(clean.guids, [[7; 16], [8; 16], [9; 16]]);
    assert_eq!(brief(&clean.volumes), [(2, FsKind::Vfat, "PHOTOS")]);
    assert_eq!((clean.first.as_slice(), clean.linux_sleeps), (&disk[..512], false));
    assert!(!look(&disk, Some(SWAP)).linux_sleeps, "the variable names another disk");
    let size = disk.len() as u64;
    let read = |at: u64, bytes: &mut [u8]| {
        bytes.copy_from_slice(&disk[at as usize..at as usize + bytes.len()]);
        true
    };
    assert_eq!(guids_now(read, 512, size), clean.guids);
    assert!(guids_now(|_, _: &mut [u8]| false, 512, size).is_empty());
    let start = disk.len() - 2 * MIB;
    put(&mut disk, start + 4096 - 10, b"S1SUSPEND\0");
    assert!(look(&disk, None).linux_sleeps);
}
