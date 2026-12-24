//! What is on a USB stick: its volumes and their names. A stick comes and goes while CranOS runs, so
//! each function here waits for its blocks and never stops the desktop.
use crate::sleeping_linux::{self, Memory};
use crate::storage_service::{FsKind, FsProbe};
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::future::{Future, ready};
use core::pin::pin;
use core::task::{Context, Poll, Waker};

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

/// What CranOS knows about a stick after the first look.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Found {
    pub volumes: Vec<Volume>,
    /// The identifiers of the partitions in a GPT table.
    pub guids: Vec<[u8; 16]>,
    /// The first sector. CranOS knows a stick again by it.
    pub first: Vec<u8>,
    /// The memory of a Linux system is on this stick.
    pub linux_sleeps: bool,
}

/// A row of the partition table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Row {
    part: usize,
    start: u64,
    len: u64,
    /// The firmware starts a computer from here. Files does not show it.
    starts_computer: bool,
    guid: [u8; 16],
}

const ESP: [u8; 16] =
    [0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B];
const ESP_BYTE: u8 = 0xEF;
/// The first partition of a disk image with a CD file system starts here or before it. After a new
/// partition table the old CD file system can still be on the stick, but then the first partition
/// starts later.
const CD_START: u64 = 32 * 1024;
/// The label is at the start of the root folder. More of it makes no sense for a name.
const ROOT_BYTES: usize = 64 * 1024;
const LABEL_CHARS: usize = 32;

fn le16(bytes: &[u8], at: usize) -> u64 {
    bytes.get(at..at + 2).map_or(0, |b| u64::from(u16::from_le_bytes([b[0], b[1]])))
}

fn le32(bytes: &[u8], at: usize) -> u64 {
    bytes.get(at..at + 4).map_or(0, |b| u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
}

fn le64(bytes: &[u8], at: usize) -> u64 {
    le32(bytes, at) | le32(bytes, at + 4) << 32
}

/// Looks at a disk with `size` bytes. `hibernation` is the text of the EFI variable
/// `HibernateLocation`. `None`: the disk could not be read.
pub async fn look(disk: &impl Blocks, sector: usize, size: u64, hibernation: Option<&str>) -> Option<Found> {
    let whole = Row { part: 0, start: 0, len: size, starts_computer: false, guid: [0; 16] };
    let first = disk.read(0, sector.max(512)).await?;
    let fs = probe(disk, &whole).await?.kind();
    // These file systems use the first sector themselves, so there is no table in it.
    let mut rows = Vec::new();
    if !matches!(fs, FsKind::Vfat | FsKind::Exfat | FsKind::Ntfs) {
        rows = table(disk, &first, sector, size).await?;
        let cd = fs == FsKind::Iso9660 && rows.iter().any(|row| row.start <= CD_START);
        if cd {
            rows.clear();
        }
    }
    if rows.is_empty() {
        rows.push(whole);
    }
    let mut found = Found { guids: rows.iter().map(|row| row.guid).filter(|guid| *guid != [0; 16]).collect(), first, ..Found::default() };
    for row in &rows {
        found.linux_sleeps |= sleeping_linux::look(hibernation, disk, row.start, row.len).await == Memory::Asleep;
        let probe = probe(disk, row).await?;
        let fs = probe.kind();
        if fs != FsKind::Unknown && !row.starts_computer {
            let label = tidy(&label(disk, row, fs).await?);
            found.volumes.push(Volume { part: row.part, start: row.start, len: row.len, fs, id: probe.volume_id().to_vec(), label });
        }
    }
    Some(found)
}

/// A disk that answers at once.
pub struct Now<F>(RefCell<F>);

impl<F: FnMut(u64, &mut [u8]) -> bool> Now<F> {
    /// `read` returns false when it could not fill the bytes from this offset.
    pub fn new(read: F) -> Self {
        Self(RefCell::new(read))
    }

    /// Runs a look at this disk. It never waits.
    pub fn run<T>(&self, look: impl Future<Output = T>) -> Option<T> {
        match pin!(look).poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(found) => Some(found),
            Poll::Pending => None,
        }
    }
}

impl<F: FnMut(u64, &mut [u8]) -> bool> Blocks for Now<F> {
    fn read(&self, offset: u64, len: usize) -> impl Future<Output = Option<Vec<u8>>> {
        let mut bytes = alloc::vec![0; len];
        let found = (self.0.borrow_mut())(offset, &mut bytes);
        ready(found.then_some(bytes))
    }
}

/// Like [`guids`] for a disk that answers at once. A disk that cannot be read has none.
pub fn guids_now(read: impl FnMut(u64, &mut [u8]) -> bool, sector: usize, size: u64) -> Vec<[u8; 16]> {
    let disk = Now::new(read);
    disk.run(guids(&disk, sector, size)).flatten().unwrap_or_default()
}

/// Returns the identifiers of the partitions of a disk with a GPT table.
async fn guids(disk: &impl Blocks, sector: usize, size: u64) -> Option<Vec<[u8; 16]>> {
    let first = disk.read(0, sector.max(512)).await?;
    Some(table(disk, &first, sector, size).await?.iter().map(|row| row.guid).filter(|guid| *guid != [0; 16]).collect())
}

async fn table(disk: &impl Blocks, first: &[u8], sector: usize, size: u64) -> Option<Vec<Row>> {
    let unit = sector.max(512) as u64;
    let row = |part, start: u64, sectors: u64, starts_computer, guid| {
        let (start, len) = (start.checked_mul(unit)?, sectors.checked_mul(unit)?);
        let inside = start >= unit && len > 0 && start.checked_add(len)? <= size;
        inside.then_some(Row { part, start, len, starts_computer, guid })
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
                rows.extend(row(index + 1, start, last - start + 1, entry[..16] == ESP, entry[16..32].try_into().unwrap_or_default()));
            }
        }
    } else if first.get(510..512) == Some(&[0x55, 0xAA]) {
        for (index, entry) in first[446..510].chunks_exact(16).enumerate() {
            // 0xEE covers a table that is gone.
            if !matches!(entry[4], 0 | 0xEE) {
                rows.extend(row(index + 1, le32(entry, 8), le32(entry, 12), entry[4] == ESP_BYTE, [0; 16]));
            }
        }
    }
    Some(rows)
}

async fn probe(disk: &impl Blocks, row: &Row) -> Option<FsProbe> {
    let mut probe = FsProbe::EMPTY;
    let FsProbe { off_0, off_1024, off_32768, off_65536 } = &mut probe;
    for (at, bytes) in [(0, &mut off_0[..]), (1024, off_1024), (32 * 1024, off_32768), (64 * 1024, off_65536)] {
        if at + bytes.len() as u64 <= row.len {
            bytes.copy_from_slice(disk.read(row.start + at, bytes.len()).await?.get(..bytes.len())?);
        }
    }
    Some(probe)
}

async fn label(disk: &impl Blocks, row: &Row, fs: FsKind) -> Option<String> {
    let head = |at: u64, len: usize| async move {
        if at.checked_add(len as u64).is_some_and(|end| end <= row.len) {
            disk.read(row.start + at, len).await
        } else {
            Some(Vec::new())
        }
    };
    let text = |bytes: &[u8]| {
        let end = bytes.iter().position(|&byte| byte == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).into_owned()
    };
    Some(match fs {
        FsKind::Vfat => {
            let boot = head(0, 512).await?;
            let unit = le16(&boot, 11);
            let tables = le16(&boot, 14) + u64::from(boot[16]) * le16(&boot, 22).max(le32(&boot, 36));
            let fat32 = le16(&boot, 17) == 0;
            let cluster = u64::from(boot[13]) * unit;
            let (at, len) = if fat32 {
                (tables * unit + le32(&boot, 44).saturating_sub(2).saturating_mul(cluster), cluster as usize)
            } else {
                (tables * unit, le16(&boot, 17) as usize * 32)
            };
            let root = head(at, len.min(ROOT_BYTES)).await?;
            fat_label(&root).unwrap_or_else(|| {
                let old = text(boot.get(if fat32 { 71..82 } else { 43..54 }).unwrap_or_default());
                if old.trim() == "NO NAME" { String::new() } else { old }
            })
        }
        FsKind::Exfat => {
            let boot = head(0, 512).await?;
            let (unit, cluster) = (u32::from(boot[108]).min(12), u32::from(boot[109]).min(25));
            let root = le32(&boot, 88) + (le32(&boot, 96).saturating_sub(2) << cluster);
            exfat_label(&head(root << unit, (1usize << (unit + cluster)).min(ROOT_BYTES)).await?)
        }
        FsKind::Ext4 => text(&head(1024 + 0x78, 16).await?),
        FsKind::Btrfs => text(&head(64 * 1024 + 0x12B, 64).await?),
        FsKind::Xfs => text(&head(108, 12).await?),
        FsKind::Iso9660 => text(&head(32 * 1024 + 40, 32).await?),
        FsKind::Ntfs | FsKind::F2fs | FsKind::Unknown => String::new(),
    })
}

/// The name in the root folder of a FAT volume. Windows changes only this one.
fn fat_label(root: &[u8]) -> Option<String> {
    const VOLUME: u8 = 0x08;
    const LONG_NAME: u8 = 0x0F;
    const DELETED: u8 = 0xE5;
    let mut entries = root.chunks_exact(32).take_while(|entry| entry[0] != 0);
    let entry = entries.find(|entry| entry[0] != DELETED && entry[11] & 0x3F != LONG_NAME && entry[11] & VOLUME != 0)?;
    // CranOS does not know the code page of the other letters.
    Some(entry[..11].iter().map(|&byte| if byte.is_ascii() { char::from(byte) } else { '_' }).collect())
}

fn exfat_label(root: &[u8]) -> String {
    const LABEL: u8 = 0x83;
    let mut entries = root.chunks_exact(32).take_while(|entry| entry[0] != 0);
    entries.find(|entry| entry[0] == LABEL).map_or_else(String::new, |entry| {
        let units = entry[2..].chunks_exact(2).take(usize::from(entry[1]).min(11));
        char::decode_utf16(units.map(|unit| u16::from_le_bytes([unit[0], unit[1]])))
            .map(|c| c.unwrap_or('_'))
            .collect()
    })
}

/// A foreign disk chooses this text. It goes into one line of the desktop.
fn tidy(label: &str) -> String {
    let clean = |c: char| if c.is_control() || matches!(c, '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2069}' | '\u{FEFF}') { ' ' } else { c };
    let clean: String = label.chars().map(clean).collect();
    clean.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(LABEL_CHARS).collect()
}
