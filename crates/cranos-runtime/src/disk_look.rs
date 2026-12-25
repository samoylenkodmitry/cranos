//! What is on a disk of the computer: its partitions, their file systems and the memory of a sleeping Linux.
//! A failed read stays visible, so nobody takes a disk without an answer for an empty one.
use crate::sleeping_linux::{self, OnDisk};
use crate::storage_service::FsProbe;
use alloc::vec;
use alloc::vec::Vec;

/// The type of the EFI partition in a GPT: `C12A7328-F81F-11D2-BA4B-00A0C93EC93B`.
const ESP: [u8; 16] = [0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskPartition {
    /// The number in the table. A disk without a table is one volume with the number 0.
    pub part_num: usize,
    pub byte_start: u64,
    pub byte_len: u64,
    pub is_esp: bool,
}

pub struct Look {
    /// The partitions whose file system CranOS could read, and the places with its name.
    pub parts: Vec<(DiskPartition, FsProbe)>,
    /// `None`: a read of this look failed, so a sleeping Linux can be on the disk.
    pub memory: Option<OnDisk>,
}

/// Looks at a disk of `size` bytes. `variable` is the text of `HibernateLocation`. `read` returns false when the
/// disk does not give the bytes.
pub fn look(variable: Option<&str>, sector: usize, size: u64, mut read: impl FnMut(u64, &mut [u8]) -> bool) -> Look {
    let mut has_all = true;
    let mut read = |at: u64, bytes: &mut [u8]| {
        let has_it = read(at, bytes);
        has_all &= has_it;
        has_it
    };
    let Some(mut parts) = partitions(sector, size, &mut read) else {
        return Look { parts: Vec::new(), memory: None };
    };
    if parts.is_empty() {
        // The whole disk can be one volume, for example an image with ISO 9660 or ext4.
        parts.push(DiskPartition { part_num: 0, byte_start: 0, byte_len: size, is_esp: false });
    }
    // A table can name places behind the end of the disk, for example after a copy to a smaller one.
    let inside = |part: &DiskPartition| (part.byte_start, part.byte_len.min(size.saturating_sub(part.byte_start)));
    let places: Vec<_> = parts.iter().map(inside).collect();
    let memory = sleeping_linux::look(variable, &places, &mut read);
    let names = parts.into_iter().zip(places).filter_map(|(part, place)| Some((part, probe(place, &mut read)?)));
    Look { parts: names.collect(), memory: memory.filter(|_| has_all) }
}

/// Returns the partitions of the GPT or MBR. A disk without a table gives an empty list. `None`: the disk did not
/// give its table.
pub fn partitions(
    sector: usize,
    size: u64,
    mut read: impl FnMut(u64, &mut [u8]) -> bool,
) -> Option<Vec<DiskPartition>> {
    let sector = sector.max(512);
    let unit = sector as u64;
    let le32 = |bytes: &[u8], at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let le64 = |bytes: &[u8], at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let mut parts = Vec::new();
    if size < 2 * unit {
        return Some(parts);
    }
    let mut head = vec![0; sector];
    if !read(unit, &mut head) {
        return None;
    }
    if head.starts_with(b"EFI PART") {
        let count = le32(&head, 80).min(128) as usize;
        let entry = le32(&head, 84).clamp(128, 512) as usize;
        let at = le64(&head, 72).saturating_mul(unit);
        let mut table = vec![0; count * entry];
        if table.is_empty() || at.saturating_add(table.len() as u64) > size {
            return Some(parts);
        }
        if !read(at, &mut table) {
            return None;
        }
        for (index, entry) in table.chunks_exact(entry).enumerate() {
            let (first, last) = (le64(entry, 32), le64(entry, 40));
            if entry[..16] != [0; 16] && first != 0 && last > first {
                parts.push(DiskPartition {
                    part_num: index + 1,
                    byte_start: first.saturating_mul(unit),
                    byte_len: (last - first).saturating_add(1).saturating_mul(unit),
                    is_esp: entry[..16] == ESP,
                });
            }
        }
        return Some(parts);
    }
    if !read(0, &mut head) {
        return None;
    }
    if head[510..512] == [0x55, 0xAA] {
        for (index, entry) in head[446..510].chunks_exact(16).enumerate() {
            let (kind, first, sectors) = (entry[4], u64::from(le32(entry, 8)), u64::from(le32(entry, 12)));
            // 0xEE covers a GPT that is gone.
            if !matches!(kind, 0 | 0xEE) && first != 0 && sectors != 0 {
                parts.push(DiskPartition {
                    part_num: index + 1,
                    byte_start: first * unit,
                    byte_len: sectors * unit,
                    is_esp: kind == 0xEF,
                });
            }
        }
    }
    Some(parts)
}

/// Reads the places where file systems keep their names. `None`: the disk did not give one of them.
fn probe((start, len): (u64, u64), mut read: impl FnMut(u64, &mut [u8]) -> bool) -> Option<FsProbe> {
    let mut probe = FsProbe::EMPTY;
    let FsProbe { off_0, off_1024, off_32768, off_65536 } = &mut probe;
    for (at, bytes) in [(0, &mut off_0[..]), (1024, off_1024), (32 * 1024, off_32768), (64 * 1024, off_65536)] {
        if at + bytes.len() as u64 <= len && !read(start + at, bytes) {
            return None;
        }
    }
    Some(probe)
}

/// What is at a port of a SATA controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SataPort {
    /// No disk, for example an optical drive.
    NoDisk,
    Disk,
    /// The connection of a device saves power, for example after a restart out of another system.
    Asleep,
    /// A device is here, but it does not talk to the controller yet.
    Unknown,
}

/// Reads the registers `PxSSTS` and `PxSIG`.
pub fn sata_port(status: u32, signature: u32) -> SataPort {
    const OPTICAL_DRIVE: u32 = 0xEB14_0101;
    const ENCLOSURE: u32 = 0xC33C_0101;
    let (detected, power) = (status & 0xF, status >> 8 & 0xF);
    match signature {
        // 1: a device without a connection. 3: a device with a connection.
        _ if !matches!(detected, 1 | 3) => SataPort::NoDisk,
        OPTICAL_DRIVE | ENCLOSURE => SataPort::NoDisk,
        // Partial, slumber and the sleep of the device.
        _ if detected == 3 && matches!(power, 2 | 6 | 8) => SataPort::Asleep,
        0x0000_0101 if detected == 3 && power == 1 => SataPort::Disk,
        _ => SataPort::Unknown,
    }
}
