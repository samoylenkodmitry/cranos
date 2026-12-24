//! The list of the pages of the memory that failed a check. The kernel writes it into a file on the
//! EFI partition. The loader reads the file at the next start and takes the pages from the firmware,
//! so no part of CranOS gets them. A list that does not fit gives no list. It never stops a start.

use crate::{MemoryKind, MemoryRegion, digest::sha256};

/// The name in the root folder of the EFI partition.
pub const FILE: &str = "CRANMEM.DAT";
pub const PAGE: u64 = 4096;
pub const MAX_RANGES: usize = 64;
/// 16 MiB. A computer with more bad pages needs new memory modules.
pub const MAX_PAGES: u32 = 4096;
pub const MAX_BYTES: usize = HEAD + MAX_RANGES * ENTRY + 32;

const MAGIC: &[u8; 8] = b"CRNMEM01";
const HEAD: usize = 24;
const ENTRY: usize = 16;
/// A physical address has at most 52 bits.
const PAGE_LIMIT: u64 = 1 << 40;

/// Neighboring pages. `first` is a page number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub first: u64,
    pub pages: u32,
}

impl Range {
    pub const fn start(self) -> u64 {
        self.first * PAGE
    }

    pub const fn bytes(self) -> u64 {
        self.pages as u64 * PAGE
    }

    pub const fn end(self) -> u64 {
        self.start() + self.bytes()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Added {
    New,
    Known,
    /// The list has no place for the page.
    Full,
}

/// Ranges in the order of their addresses. Two ranges never touch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadPages {
    modules: u64,
    ranges: [Range; MAX_RANGES],
    count: usize,
}

impl BadPages {
    /// `modules` names the memory modules of the computer. See [`modules`].
    pub const fn new(modules: u64) -> Self {
        Self { modules, ranges: [Range { first: 0, pages: 0 }; MAX_RANGES], count: 0 }
    }

    pub const fn modules(&self) -> u64 {
        self.modules
    }

    pub fn ranges(&self) -> &[Range] {
        &self.ranges[..self.count]
    }

    pub fn pages(&self) -> u32 {
        self.ranges().iter().map(|range| range.pages).sum()
    }

    pub fn contains(&self, address: u64) -> bool {
        self.ranges().iter().any(|range| (range.start()..range.end()).contains(&address))
    }

    pub fn add(&mut self, address: u64) -> Added {
        let page = address / PAGE;
        if self.contains(address) {
            return Added::Known;
        }
        if self.pages() >= MAX_PAGES || page >= PAGE_LIMIT {
            return Added::Full;
        }
        let next = self.ranges().iter().position(|range| range.first > page).unwrap_or(self.count);
        let joins_next = next < self.count && self.ranges[next].first == page + 1;
        let joins_last = next > 0 && self.ranges[next - 1].first + u64::from(self.ranges[next - 1].pages) == page;
        match (joins_last, joins_next) {
            (true, true) => {
                self.ranges[next - 1].pages += 1 + self.ranges[next].pages;
                self.ranges.copy_within(next + 1..self.count, next);
                self.count -= 1;
            }
            (true, false) => self.ranges[next - 1].pages += 1,
            (false, true) => {
                self.ranges[next].first = page;
                self.ranges[next].pages += 1;
            }
            (false, false) if self.count == MAX_RANGES => return Added::Full,
            (false, false) => {
                self.ranges.copy_within(next..self.count, next + 1);
                self.ranges[next] = Range { first: page, pages: 1 };
                self.count += 1;
            }
        }
        Added::New
    }

    /// Returns the length of the file.
    pub fn encode(&self, out: &mut [u8; MAX_BYTES]) -> usize {
        out[..8].copy_from_slice(MAGIC);
        out[8..16].copy_from_slice(&self.modules.to_le_bytes());
        out[16..24].copy_from_slice(&(self.count as u64).to_le_bytes());
        let mut at = HEAD;
        for range in self.ranges() {
            out[at..at + 8].copy_from_slice(&range.first.to_le_bytes());
            out[at + 8..at + 16].copy_from_slice(&u64::from(range.pages).to_le_bytes());
            at += ENTRY;
        }
        let sum = sha256(&out[..at]);
        out[at..at + 32].copy_from_slice(&sum);
        at + 32
    }

    /// Takes only a file that [`Self::encode`] can write.
    pub fn decode(raw: &[u8]) -> Option<Self> {
        let number = |at: usize| Some(u64::from_le_bytes(raw.get(at..at + 8)?.try_into().ok()?));
        if raw.get(..8)? != MAGIC {
            return None;
        }
        let count = usize::try_from(number(16)?).ok().filter(|&count| count <= MAX_RANGES)?;
        let end = HEAD + count * ENTRY;
        if raw.len() != end + 32 || raw[end..] != sha256(&raw[..end]) {
            return None;
        }
        let mut list = Self::new(number(8)?);
        let (mut free, mut total) = (0, 0);
        for index in 0..count {
            let first = number(HEAD + index * ENTRY)?;
            let pages = u32::try_from(number(HEAD + index * ENTRY + 8)?).ok()?;
            total = u32::checked_add(total, pages)?;
            let last = first.checked_add(u64::from(pages))?;
            if first < free || pages == 0 || total > MAX_PAGES || last > PAGE_LIMIT {
                return None;
            }
            free = last + 1;
            list.ranges[index] = Range { first, pages };
        }
        list.count = count;
        Some(list)
    }
}

/// The mark of a page of the list in [`MemoryRegion::note`]. An older kernel does not read it. It
/// sees reserved memory.
pub const NOTE: u32 = 0x4241_444D;

/// The loader took `ranges` as its own memory. Gives them a region of their own with [`NOTE`] in the
/// first `count` regions of the map. A map without place for more regions keeps the pages reserved.
/// Returns the new number of regions.
pub fn mark(map: &mut [MemoryRegion], mut count: usize, ranges: &[Range]) -> usize {
    for range in ranges {
        let (start, end) = (range.start(), range.end());
        let Some(at) = map[..count].iter().position(|region| {
            region.kind == MemoryKind::Reserved && region.start <= start && end <= region.start + region.len
        }) else {
            continue;
        };
        let whole = map[at];
        let parts = [
            MemoryRegion { len: start - whole.start, ..whole },
            MemoryRegion { start, len: end - start, note: NOTE, ..whole },
            MemoryRegion { start: end, len: whole.start + whole.len - end, ..whole },
        ];
        let used = parts.iter().filter(|part| part.len > 0).count();
        if count + used - 1 > map.len() {
            continue;
        }
        map.copy_within(at + 1..count, at + used);
        for (place, part) in map[at..at + used].iter_mut().zip(parts.into_iter().filter(|part| part.len > 0)) {
            *place = part;
        }
        count += used - 1;
    }
    count
}

/// Names the memory modules by the numbers and texts that the firmware gives for them. A list of other
/// modules says nothing about the memory of this computer. `entry` is the address of the SMBIOS entry
/// point, or 0.
///
/// # Safety
/// `entry` and the table named by it must be readable.
pub unsafe fn modules(entry: u64) -> u64 {
    if entry == 0 {
        return 0;
    }
    let head = unsafe { core::slice::from_raw_parts(entry as *const u8, 32) };
    let Some((table, len)) = table(head) else { return 0 };
    modules_in(unsafe { core::slice::from_raw_parts(table as *const u8, len) })
}

fn table(head: &[u8]) -> Option<(u64, usize)> {
    let (address, len) = if head.starts_with(b"_SM3_") {
        (u64::from_le_bytes(head[16..24].try_into().ok()?), u32::from_le_bytes(head[12..16].try_into().ok()?) as usize)
    } else if head.starts_with(b"_SM_") {
        (u64::from(u32::from_le_bytes(head[24..28].try_into().ok()?)), usize::from(u16::from_le_bytes([head[22], head[23]])))
    } else {
        return None;
    };
    (address != 0).then_some((address, len.min(256 << 10)))
}

fn modules_in(table: &[u8]) -> u64 {
    const MEMORY_DEVICE: u8 = 17;
    const END: u8 = 127;
    // FNV-1a. The mark tells modules apart. It protects nothing.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut take = |bytes: &[u8]| {
        for &byte in bytes {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    let mut rest = table;
    while let &[kind, len, ..] = rest {
        let texts = usize::from(len);
        if texts < 4 || kind == END {
            break;
        }
        let Some(end) = rest.get(texts..).and_then(|tail| tail.windows(2).position(|pair| pair == [0, 0])) else {
            break;
        };
        let end = texts + end + 2;
        if kind == MEMORY_DEVICE {
            // The size, then the texts: the slot, the maker, the serial number and the part number.
            take(rest[..texts].get(12..14).unwrap_or_default());
            take(&rest[texts..end]);
        }
        rest = &rest[end..];
    }
    hash
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    const REGION: MemoryRegion = MemoryRegion { start: 0, len: 0, kind: MemoryKind::Usable, note: 0 };

    fn file(list: &BadPages) -> Vec<u8> {
        let mut out = [0; MAX_BYTES];
        let len = list.encode(&mut out);
        out[..len].to_vec()
    }

    fn pages(list: &BadPages) -> Vec<(u64, u32)> {
        list.ranges().iter().map(|range| (range.first, range.pages)).collect()
    }

    #[test]
    fn neighbors_become_one_range_and_the_order_stays() {
        let mut list = BadPages::new(7);
        for page in [9, 3, 5, 4, 20] {
            assert_eq!(list.add(page * PAGE + 0x748), Added::New);
        }
        assert_eq!(list.add(4 * PAGE), Added::Known);
        assert_eq!(pages(&list), [(3, 3), (9, 1), (20, 1)]);
        assert_eq!(list.add(8 * PAGE), Added::New);
        assert_eq!(list.add(10 * PAGE), Added::New);
        assert_eq!(pages(&list), [(3, 3), (8, 3), (20, 1)]);
        assert_eq!(list.pages(), 7);
        assert!(list.contains(5 * PAGE + 4095) && !list.contains(6 * PAGE));
        assert_eq!(BadPages::decode(&file(&list)), Some(list));
        assert_eq!(BadPages::decode(&file(&BadPages::new(0))), Some(BadPages::new(0)));
    }

    #[test]
    fn a_full_list_takes_no_more_and_still_loads() {
        let mut list = BadPages::new(1);
        for index in 0..MAX_RANGES as u64 {
            assert_eq!(list.add(index * 2 * PAGE), Added::New);
        }
        assert_eq!(list.add(1000 * PAGE), Added::Full);
        // A page between two ranges makes one of them, so it still fits.
        assert_eq!(list.add(PAGE), Added::New);
        assert_eq!(list.add(1000 * PAGE), Added::New);
        assert_eq!(list.ranges().len(), MAX_RANGES);
        assert_eq!(file(&list).len(), MAX_BYTES);
        assert_eq!(BadPages::decode(&file(&list)), Some(list));

        let mut wide = BadPages::new(1);
        for page in 0..u64::from(MAX_PAGES) {
            assert_eq!(wide.add(page * PAGE), Added::New);
        }
        assert_eq!(wide.add(u64::from(MAX_PAGES) * PAGE), Added::Full);
        assert_eq!(BadPages::decode(&file(&wide)), Some(wide));
    }

    #[test]
    fn a_damaged_list_gives_no_list() {
        let mut list = BadPages::new(3);
        list.add(0x1234_5000);
        list.add(0x9_8765_4000);
        let good = file(&list);
        for len in 0..good.len() {
            assert_eq!(BadPages::decode(&good[..len]), None);
        }
        for bit in 0..good.len() * 8 {
            let mut bad = good.clone();
            bad[bit / 8] ^= 1 << (bit % 8);
            assert_eq!(BadPages::decode(&bad), None, "bit {bit}");
        }
        assert_eq!(BadPages::decode(&[good.clone(), Vec::from([0])].concat()), None);
        assert_eq!(BadPages::decode(&[0xff; 4096]), None);
    }

    /// The sum is right in each of these files. Only the numbers do not fit.
    #[test]
    fn a_list_with_wrong_numbers_gives_no_list() {
        let raw = |count: u64, entries: &[(u64, u64)]| {
            let mut raw = Vec::from(*MAGIC);
            raw.extend(5u64.to_le_bytes());
            raw.extend(count.to_le_bytes());
            for (first, pages) in entries {
                raw.extend(first.to_le_bytes());
                raw.extend(pages.to_le_bytes());
            }
            let sum = sha256(&raw);
            raw.extend(sum);
            raw
        };
        assert!(BadPages::decode(&raw(2, &[(5, 1), (7, 1)])).is_some());
        for entries in [
            [(5, 1), (5, 1)].as_slice(),
            &[(5, 1), (6, 1)],
            &[(9, 1), (5, 1)],
            &[(5, 0)],
            &[(5, 4097)],
            &[(5, 4000), (9000, 97)],
            &[(5, u64::MAX)],
            &[(u64::MAX, 2)],
            &[(PAGE_LIMIT, 1)],
        ] {
            assert_eq!(BadPages::decode(&raw(entries.len() as u64, entries)), None, "{entries:?}");
        }
        assert_eq!(BadPages::decode(&raw(u64::MAX, &[])), None);
        let many: Vec<_> = (0..65).map(|index| (index * 2, 1)).collect();
        assert_eq!(BadPages::decode(&raw(65, &many)), None);
    }

    #[test]
    fn a_page_gets_its_own_region_in_the_map() {
        let own = |first, pages| Range { first, pages };
        let mut map = [REGION; 8];
        map[0] = MemoryRegion { start: 0, len: 0x10_0000, ..REGION };
        map[1] = MemoryRegion { start: 0x10_0000, len: 0x5000, kind: MemoryKind::Reserved, ..REGION };
        map[2] = MemoryRegion { start: 0x10_5000, len: 0x1000, ..REGION };
        // A page in the middle, a page at the end, and a page that the loader does not hold.
        let count = mark(&mut map, 3, &[own(0x101, 1), own(0x104, 1), own(0x105, 1)]);
        let view: Vec<_> = map[..count].iter().map(|r| (r.start, r.len, r.kind, r.note)).collect();
        assert_eq!(view, [
            (0, 0x10_0000, MemoryKind::Usable, 0),
            (0x10_0000, 0x1000, MemoryKind::Reserved, 0),
            (0x10_1000, 0x1000, MemoryKind::Reserved, NOTE),
            (0x10_2000, 0x2000, MemoryKind::Reserved, 0),
            (0x10_4000, 0x1000, MemoryKind::Reserved, NOTE),
            (0x10_5000, 0x1000, MemoryKind::Usable, 0),
        ]);
        // A full map loses the mark. The page stays reserved.
        let mut small = [MemoryRegion { start: 0, len: 0x5000, kind: MemoryKind::Reserved, ..REGION }; 1];
        assert_eq!(mark(&mut small, 1, &[own(2, 1)]), 1);
        assert_eq!((small[0].len, small[0].note), (0x5000, 0));
        assert_eq!(mark(&mut small, 1, &[own(0, 5)]), 1);
        assert_eq!(small[0].note, NOTE);
    }

    #[test]
    fn a_range_over_memory_of_the_firmware_changes_no_region() {
        let mut map = [REGION; 8];
        map[0] = MemoryRegion { start: 0, len: 0x10_0000, ..REGION };
        map[1] = MemoryRegion { start: 0x10_0000, len: 0x2000, kind: MemoryKind::AcpiReclaimable, ..REGION };
        map[2] = MemoryRegion { start: 0x10_2000, len: 0x2000, kind: MemoryKind::Reserved, ..REGION };
        map[3] = MemoryRegion { start: 0x10_4000, len: 0x1000, kind: MemoryKind::Mmio, ..REGION };
        let before: Vec<_> = map.iter().map(|r| (r.start, r.len, r.kind, r.note)).collect();
        // Free and firmware memory, two kinds of the firmware, firmware only, and no memory at all.
        let ranges = [(0xff, 2), (0x101, 2), (0x103, 2), (0x100, 1), (0x104, 1), (0x900, 1)];
        assert_eq!(mark(&mut map, 4, &ranges.map(|(first, pages)| Range { first, pages })), 4);
        assert!(before.iter().eq(map.iter().map(|r| (r.start, r.len, r.kind, r.note)).collect::<Vec<_>>().iter()));
    }

    fn device(size: u16, texts: &str) -> Vec<u8> {
        let mut entry = Vec::from([0; 40]);
        entry[..2].copy_from_slice(&[17, 40]);
        entry[12..14].copy_from_slice(&size.to_le_bytes());
        entry.extend(texts.bytes().map(|byte| if byte == b'|' { 0 } else { byte }));
        entry.extend([0, 0]);
        entry
    }

    #[test]
    fn other_modules_have_another_mark() {
        let bios = Vec::from([0, 5, 0, 0, 9, 0, 0]);
        let end = Vec::from([127, 4, 0, 0, 0, 0]);
        let table = |serial: &str, size| {
            [bios.clone(), device(size, "DIMM_A|Maker|S1"), device(size, serial), end.clone()].concat()
        };
        let first = modules_in(&table("DIMM_B|Maker|S2", 0x4000));
        assert_eq!(first, modules_in(&table("DIMM_B|Maker|S2", 0x4000)));
        assert_ne!(first, modules_in(&table("DIMM_B|Maker|S3", 0x4000)));
        assert_ne!(first, modules_in(&table("DIMM_B|Maker|S2", 0x2000)));
        let whole = table("DIMM_B|Maker|S2", 0x4000);
        for len in 0..whole.len() {
            modules_in(&whole[..len]);
        }
        modules_in(&[17; 300]);

        let mut head = [0; 32];
        assert_eq!(super::table(&head), None);
        head[..5].copy_from_slice(b"_SM3_");
        head[12..16].copy_from_slice(&900u32.to_le_bytes());
        assert_eq!(super::table(&head), None);
        head[16..24].copy_from_slice(&0x7f00_1000u64.to_le_bytes());
        assert_eq!(super::table(&head), Some((0x7f00_1000, 900)));
        assert_eq!(unsafe { modules(0) }, 0);
    }
}
