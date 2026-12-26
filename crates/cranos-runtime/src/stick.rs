//! What is on a USB stick: its volumes and their names. A stick comes and goes while CranOS runs, so
//! each function here waits for its blocks and never stops the desktop.
use crate::storage_service::{FsKind, FsProbe};
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;

/// The blocks of a disk.
pub trait Blocks {
    /// Returns exactly `len` bytes. `None`: the disk is gone or reports an error.
    fn read(&self, offset: u64, len: usize) -> impl Future<Output = Option<Vec<u8>>>;
}

/// A volume that Files can show.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Volume {
    /// The number in the table of the disk. A disk without a table has one volume with the number 0.
    pub part: usize,
    pub start: u64,
    pub len: u64,
    pub fs: FsKind,
    /// See [`FsProbe::volume_id`].
    pub id: Vec<u8>,
    /// The name that a person gave to the volume. It can be empty.
    pub label: String,
}

// A row of the partition table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Row {
    part: usize,
    start: u64,
    len: u64,
    // The firmware starts a computer from here. Files does not show it.
    starts_computer: bool,
}

const ESP: [u8; 16] = [
    0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B,
];
const ESP_BYTE: u8 = 0xEF;
// The first partition of a disk image with a CD file system starts here or before it. After a new
// partition table the old CD file system can still be on the stick, but then the first partition
// starts later.
const CD_START: u64 = 32 * 1024;
// The label is at the start of the root folder. More of it makes no sense for a name.
const ROOT_BYTES: usize = 64 * 1024;
const LABEL_CHARS: usize = 32;

fn le16(bytes: &[u8], at: usize) -> u64 {
    bytes
        .get(at..at + 2)
        .map_or(0, |b| u64::from(u16::from_le_bytes([b[0], b[1]])))
}

fn le32(bytes: &[u8], at: usize) -> u64 {
    bytes.get(at..at + 4).map_or(0, |b| {
        u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    })
}

fn le64(bytes: &[u8], at: usize) -> u64 {
    le32(bytes, at) | le32(bytes, at + 4) << 32
}

/// Returns the volumes of a disk with `size` bytes. `None`: the disk could not be read.
pub async fn volumes(disk: &impl Blocks, sector: usize, size: u64) -> Option<Vec<Volume>> {
    let whole = Row {
        part: 0,
        start: 0,
        len: size,
        starts_computer: false,
    };
    let first = disk.read(0, sector.max(512)).await?;
    let fs = probe(disk, &whole).await?.kind();
    // These file systems use the first sector themselves, so there is no table in it.
    let mut rows = if !matches!(fs, FsKind::Vfat | FsKind::Exfat | FsKind::Ntfs) {
        let mut parsed = table(disk, &first, sector, size).await?;
        let cd = fs == FsKind::Iso9660 && parsed.iter().any(|row| row.start <= CD_START);
        if cd {
            parsed.clear();
        }
        parsed
    } else {
        Vec::new()
    };
    if rows.is_empty() {
        rows.push(whole);
    }
    let mut found = Vec::with_capacity(rows.len());
    let mut raw_buf = String::with_capacity(64);
    for row in rows.iter().filter(|row| !row.starts_computer) {
        let probe = probe(disk, row).await?;
        let fs = probe.kind();
        if fs != FsKind::Unknown {
            if !label_into(disk, row, fs, &mut raw_buf).await {
                return None;
            }
            let mut label = String::with_capacity(raw_buf.len().min(LABEL_CHARS * 4));
            tidy_label_into(&raw_buf, &mut label);
            found.push(Volume {
                part: row.part,
                start: row.start,
                len: row.len,
                fs,
                id: probe.volume_id().to_vec(),
                label,
            });
        }
    }
    Some(found)
}

async fn table(disk: &impl Blocks, first: &[u8], sector: usize, size: u64) -> Option<Vec<Row>> {
    let unit = sector.max(512) as u64;
    let row = |part, start: u64, sectors: u64, starts_computer| {
        let (start, len) = (start.checked_mul(unit)?, sectors.checked_mul(unit)?);
        let inside = start >= unit && len > 0 && start.checked_add(len)? <= size;
        inside.then_some(Row {
            part,
            start,
            len,
            starts_computer,
        })
    };
    let mut rows = Vec::new();
    if size < 3 * unit {
        return Some(rows);
    }
    let head = disk.read(unit, unit as usize).await?;
    if head.starts_with(b"EFI PART") {
        let count = le32(&head, 80).min(128) as usize;
        let entry = le32(&head, 84).clamp(128, 512) as usize;
        let at = le64(&head, 72).saturating_mul(unit);
        if at.saturating_add((count * entry) as u64) > size {
            return Some(rows);
        }
        let entries = disk.read(at, count * entry).await?;
        for (index, entry) in entries.chunks_exact(entry).enumerate() {
            let (start, last) = (le64(entry, 32), le64(entry, 40));
            if entry[..16] != [0; 16] && last >= start {
                rows.extend(row(index + 1, start, last - start + 1, entry[..16] == ESP));
            }
        }
    } else if first.get(510..512) == Some(&[0x55, 0xAA]) {
        for (index, entry) in first[446..510].as_chunks::<16>().0.iter().enumerate() {
            // 0xEE covers a table that is gone.
            if !matches!(entry[4], 0 | 0xEE) {
                rows.extend(row(
                    index + 1,
                    le32(entry, 8),
                    le32(entry, 12),
                    entry[4] == ESP_BYTE,
                ));
            }
        }
    }
    Some(rows)
}

async fn probe(disk: &impl Blocks, row: &Row) -> Option<FsProbe> {
    let mut probe = FsProbe::EMPTY;
    let FsProbe {
        off_0,
        off_1024,
        off_32768,
        off_65536,
    } = &mut probe;
    for (at, bytes) in [
        (0, &mut off_0[..]),
        (1024, off_1024),
        (32 * 1024, off_32768),
        (64 * 1024, off_65536),
    ] {
        if at + bytes.len() as u64 <= row.len {
            bytes.copy_from_slice(
                disk.read(row.start + at, bytes.len())
                    .await?
                    .get(..bytes.len())?,
            );
        }
    }
    Some(probe)
}

async fn label_into(disk: &impl Blocks, row: &Row, fs: FsKind, out: &mut String) -> bool {
    out.clear();
    let head = |at: u64, len: usize| async move {
        if at.checked_add(len as u64).is_some_and(|end| end <= row.len) {
            disk.read(row.start + at, len).await
        } else {
            Some(Vec::new())
        }
    };
    let write_cstr = |bytes: &[u8], dst: &mut String| {
        let end = bytes
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(bytes.len());
        for chunk in bytes[..end].utf8_chunks() {
            dst.push_str(chunk.valid());
            if !chunk.invalid().is_empty() {
                dst.push('\u{FFFD}');
            }
        }
    };
    match fs {
        FsKind::Vfat => {
            let Some(boot) = head(0, 512).await else {
                return false;
            };
            let unit = le16(&boot, 11);
            let tables =
                le16(&boot, 14) + u64::from(boot[16]) * le16(&boot, 22).max(le32(&boot, 36));
            let fat32 = le16(&boot, 17) == 0;
            let cluster = u64::from(boot[13]) * unit;
            let (at, len) = if fat32 {
                (
                    tables * unit + le32(&boot, 44).saturating_sub(2).saturating_mul(cluster),
                    cluster as usize,
                )
            } else {
                (tables * unit, le16(&boot, 17) as usize * 32)
            };
            let Some(root) = head(at, len.min(ROOT_BYTES)).await else {
                return false;
            };
            if !fat_label_into(&root, out) {
                write_cstr(
                    boot.get(if fat32 { 71..82 } else { 43..54 })
                        .unwrap_or_default(),
                    out,
                );
                if out.trim() == "NO NAME" {
                    out.clear();
                }
            }
        }
        FsKind::Exfat => {
            let Some(boot) = head(0, 512).await else {
                return false;
            };
            let (unit, cluster) = (u32::from(boot[108]).min(12), u32::from(boot[109]).min(25));
            let root = le32(&boot, 88) + (le32(&boot, 96).saturating_sub(2) << cluster);
            let Some(root_bytes) =
                head(root << unit, (1usize << (unit + cluster)).min(ROOT_BYTES)).await
            else {
                return false;
            };
            exfat_label_into(&root_bytes, out);
        }
        FsKind::Ext4 => {
            let Some(b) = head(1024 + 0x78, 16).await else {
                return false;
            };
            write_cstr(&b, out);
        }
        FsKind::Btrfs => {
            let Some(b) = head(64 * 1024 + 0x12B, 64).await else {
                return false;
            };
            write_cstr(&b, out);
        }
        FsKind::Xfs => {
            let Some(b) = head(108, 12).await else {
                return false;
            };
            write_cstr(&b, out);
        }
        FsKind::Iso9660 => {
            let Some(b) = head(32 * 1024 + 40, 32).await else {
                return false;
            };
            write_cstr(&b, out);
        }
        FsKind::Ntfs | FsKind::F2fs | FsKind::Unknown => {}
    }
    true
}

// The name in the root folder of a FAT volume. Windows changes only this one.
fn fat_label_into(root: &[u8], out: &mut String) -> bool {
    const VOLUME: u8 = 0x08;
    const LONG_NAME: u8 = 0x0F;
    const DELETED: u8 = 0xE5;
    let mut entries = root
        .as_chunks::<32>()
        .0
        .iter()
        .take_while(|entry| entry[0] != 0);
    let Some(entry) = entries.find(|entry| {
        entry[0] != DELETED && entry[11] & 0x3F != LONG_NAME && entry[11] & VOLUME != 0
    }) else {
        return false;
    };
    // CranOS does not know the code page of the other letters.
    for &byte in &entry[..11] {
        out.push(if byte.is_ascii() {
            char::from(byte)
        } else {
            '_'
        });
    }
    true
}

fn exfat_label_into(root: &[u8], out: &mut String) {
    const LABEL: u8 = 0x83;
    let mut entries = root
        .as_chunks::<32>()
        .0
        .iter()
        .take_while(|entry| entry[0] != 0);
    if let Some(entry) = entries.find(|entry| entry[0] == LABEL) {
        let units = entry[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .take(usize::from(entry[1]).min(11));
        for c in char::decode_utf16(units.map(|unit| u16::from_le_bytes([unit[0], unit[1]]))) {
            out.push(c.unwrap_or('_'));
        }
    }
}

/// Sanitizes an untrusted volume label into `out` (cleared first) in one pass with zero extra allocations.
pub fn tidy_label_into(label: &str, out: &mut String) {
    out.clear();
    let mut pending_space = false;
    let mut count = 0usize;
    for raw in label.chars() {
        let clean = if raw.is_control()
            || matches!(raw, '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2069}' | '\u{FEFF}')
        {
            ' '
        } else {
            raw
        };
        if clean.is_whitespace() {
            if count > 0 {
                pending_space = true;
            }
            continue;
        }
        if pending_space {
            if count >= LABEL_CHARS {
                break;
            }
            out.push(' ');
            count += 1;
            pending_space = false;
        }
        if count >= LABEL_CHARS {
            break;
        }
        out.push(clean);
        count += 1;
    }
}
