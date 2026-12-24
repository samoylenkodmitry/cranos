//! What a container of Windows gets from CranOS before Windows starts (#415 point 102).
//!
//! Windows starts without its desktop: the agent of CranOS is the program that Windows opens after the
//! sign-in. The agent lies on a small disk that CranOS makes itself, so it always fits this CranOS. The
//! settings go into the changed blocks of the container. The installed Windows stays as it is.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;
use crate::registry::{File, Registry, Value};

/// The name of the partition with the agent. Windows keeps a drive letter for it.
const PARTITION: [u8; 16] = *b"CranOS WinAgent1";
const DISK: [u8; 16] = *b"CranOS WinAgent0";
/// A partition with data, EBD0A0A2-B9E5-4433-87C0-68B6B72699C7.
const DATA_PARTITION: [u8; 16] =
    [0xA2, 0xA0, 0xD0, 0xEB, 0xE5, 0xB9, 0x33, 0x44, 0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26, 0x99, 0xC7];
const SECTOR: usize = 512;
const START: usize = 64;
const ENTRIES: usize = 128;
const FILE: &[u8; 11] = b"CRANOS  EXE";

fn put(to: &mut [u8], at: usize, bytes: &[u8]) {
    to[at..at + bytes.len()].copy_from_slice(bytes);
}

/// A disk with one FAT16 partition and the agent in it.
pub fn agent_disk(agent: &[u8]) -> Vec<u8> {
    let file_sectors = agent.len().div_ceil(SECTOR);
    // A file system with fewer blocks is no FAT16.
    let blocks = (file_sectors + 1024).max(4200);
    let fat = ((blocks + 2) * 2).div_ceil(SECTOR);
    let data = 1 + 2 * fat + 32;
    let size = data + blocks;
    let last = START + size - 1;
    let sectors = (last + 1 + ENTRIES * 128 / SECTOR + 1).next_multiple_of(8);
    let mut disk = vec![0; sectors * SECTOR];

    // The table of the partitions, once at each end of the disk.
    disk[446 + 4] = 0xEE;
    put(&mut disk, 446 + 8, &1u32.to_le_bytes());
    put(&mut disk, 446 + 12, &(sectors as u32 - 1).to_le_bytes());
    put(&mut disk, 510, &[0x55, 0xAA]);
    let mut entries = vec![0; ENTRIES * 128];
    put(&mut entries, 0, &DATA_PARTITION);
    put(&mut entries, 16, &PARTITION);
    put(&mut entries, 32, &(START as u64).to_le_bytes());
    put(&mut entries, 40, &(last as u64).to_le_bytes());
    let back = sectors - 1;
    for (here, other, table) in [(1, back, 2), (back, 1, back - ENTRIES * 128 / SECTOR)] {
        let mut head = [0; 92];
        put(&mut head, 0, b"EFI PART\0\0\x01\0");
        put(&mut head, 12, &92u32.to_le_bytes());
        put(&mut head, 24, &(here as u64).to_le_bytes());
        put(&mut head, 32, &(other as u64).to_le_bytes());
        put(&mut head, 40, &(START as u64).to_le_bytes());
        put(&mut head, 48, &(last as u64).to_le_bytes());
        put(&mut head, 56, &DISK);
        put(&mut head, 72, &(table as u64).to_le_bytes());
        put(&mut head, 80, &(ENTRIES as u32).to_le_bytes());
        put(&mut head, 84, &128u32.to_le_bytes());
        put(&mut head, 88, &crc32_ieee(&entries).to_le_bytes());
        let sum = crc32_ieee(&head);
        put(&mut head, 16, &sum.to_le_bytes());
        put(&mut disk, here * SECTOR, &head);
        put(&mut disk, table * SECTOR, &entries);
    }

    let volume = &mut disk[START * SECTOR..];
    put(volume, 0, b"\xEB\x3C\x90MSDOS5.0");
    put(volume, 11, &(SECTOR as u16).to_le_bytes());
    // Blocks of one sector, one sector before the first of two tables, 512 names in the folder.
    put(volume, 13, &[1, 1, 0, 2, 0, 2]);
    volume[21] = 0xF8;
    put(volume, 22, &(fat as u16).to_le_bytes());
    put(volume, 24, &[63, 0, 255, 0]);
    put(volume, 28, &(START as u32).to_le_bytes());
    put(volume, 32, &(size as u32).to_le_bytes());
    put(volume, 36, &[0x80, 0, 0x29]);
    put(volume, 39, &crc32_ieee(agent).to_le_bytes());
    put(volume, 43, b"CRANOS     FAT16   ");
    put(volume, 510, &[0x55, 0xAA]);
    for table in [1, 1 + fat] {
        let table = &mut volume[table * SECTOR..];
        put(table, 0, &[0xF8, 0xFF, 0xFF, 0xFF]);
        for block in 0..file_sectors {
            let next = if block + 1 == file_sectors { 0xFFFF } else { block as u16 + 3 };
            put(table, (block + 2) * 2, &next.to_le_bytes());
        }
    }
    let folder = &mut volume[(1 + 2 * fat) * SECTOR..];
    put(folder, 0, b"CRANOS     \x08");
    put(folder, 32, FILE);
    // Read only, and a day that every system accepts.
    folder[32 + 11] = 1;
    put(folder, 32 + 24, &0x5A21u16.to_le_bytes());
    if file_sectors > 0 {
        put(folder, 32 + 26, &2u16.to_le_bytes());
    }
    put(folder, 32 + 28, &(agent.len() as u32).to_le_bytes());
    put(volume, data * SECTOR, agent);
    disk
}

/// Gives the disk of the agent a drive letter that this Windows does not use. The letter comes back.
pub fn give_letter<F: File>(system: &mut Registry<F>) -> Result<char, &'static str> {
    let key = system.find_or_create("MountedDevices")?;
    let used = system.names(key)?;
    let name = |letter: char| format!(r"\DosDevices\{letter}:");
    let letter = ('D'..='Z')
        .rev()
        .find(|&letter| !used.iter().any(|one| one.eq_ignore_ascii_case(&name(letter))))
        .ok_or("this Windows uses all drive letters")?;
    let mut place = b"DMIO:ID:".to_vec();
    place.extend_from_slice(&PARTITION);
    system.set(key, &name(letter), &Value::Bytes(&place))?;
    Ok(letter)
}

/// Opens the agent after the sign-in instead of the desktop, and changes no installed program.
pub fn set_programs<F: File>(software: &mut Registry<F>, letter: char) -> Result<(), &'static str> {
    let key = software.find(r"Microsoft\Windows NT\CurrentVersion\Winlogon")?.ok_or("this Windows has no sign-in")?;
    software.set(key, "Shell", &Value::Text(&format!(r"{letter}:\CRANOS.EXE")))?;
    // Windows cannot keep an update in a container. See "The stored Windows" in docs/windows.md.
    let key = software.find_or_create(r"Policies\Microsoft\Windows\WindowsUpdate\AU")?;
    software.set(key, "NoAutoUpdate", &Value::Number(1))
}

/// Where the settings lie on the partition of Windows.
pub const SOFTWARE: &str = "Windows/System32/config/SOFTWARE";
pub const SYSTEM: &str = "Windows/System32/config/SYSTEM";

/// The starts of the partitions on a disk, in bytes. `read` gives one sector.
pub fn partitions(mut read: impl FnMut(u64, &mut [u8; SECTOR]) -> bool) -> Result<Vec<u64>, String> {
    let mut sector = [0; SECTOR];
    let word = |sector: &[u8; SECTOR], at: usize| u32::from_le_bytes(core::array::from_fn(|i| sector[at + i]));
    if !read(1, &mut sector) || &sector[..8] != b"EFI PART" {
        return Err(String::from("the disk has no table of partitions"));
    }
    let table = u64::from(word(&sector, 72));
    let (count, size) = (word(&sector, 80).min(256) as usize, word(&sector, 84) as usize);
    if size != 128 {
        return Err(String::from("the table of partitions has an unknown form"));
    }
    let mut found = Vec::new();
    for at in 0..count.div_ceil(4) {
        if !read(table + at as u64, &mut sector) {
            return Err(String::from("the table of partitions is damaged"));
        }
        for entry in sector.chunks_exact(128).filter(|entry| entry[..16] != [0; 16]) {
            found.push(u64::from_le_bytes(core::array::from_fn(|i| entry[32 + i])) * SECTOR as u64);
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_disk_holds_the_agent() {
        for len in [0, 1, 512, 700_001, 3 << 20] {
            let agent: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let disk = agent_disk(&agent);
            let read = |at: u64, to: &mut [u8; SECTOR]| {
                to.copy_from_slice(&disk[at as usize * SECTOR..][..SECTOR]);
                true
            };
            assert_eq!(partitions(read), Ok(vec![START as u64 * 512]));
            let back = &disk[disk.len() - SECTOR..];
            assert_eq!(&back[..8], b"EFI PART");
            let volume = &disk[START * SECTOR..];
            let half = |at: usize| usize::from(u16::from_le_bytes([volume[at], volume[at + 1]]));
            let (fat, folder) = (half(22), half(14) + 2 * half(22));
            let blocks = u32::from_le_bytes(volume[32..36].try_into().unwrap()) as usize - folder - 32;
            assert!((4085..65_525).contains(&blocks) && fat * 256 >= blocks + 2, "{blocks} blocks");
            let entry = &volume[folder * SECTOR + 32..][..32];
            assert_eq!(&entry[..11], FILE);
            let mut block = usize::from(u16::from_le_bytes([entry[26], entry[27]]));
            let mut found = Vec::new();
            while (2..0xFFF8).contains(&block) {
                found.extend_from_slice(&volume[(folder + 32 + block - 2) * SECTOR..][..SECTOR]);
                block = half(SECTOR + block * 2);
            }
            found.truncate(u32::from_le_bytes(entry[28..32].try_into().unwrap()) as usize);
            assert!(found == agent, "the file of {len} bytes is wrong");
        }
    }
}
