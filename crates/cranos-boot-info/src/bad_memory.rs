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
        Self {
            modules,
            ranges: [Range { first: 0, pages: 0 }; MAX_RANGES],
            count: 0,
        }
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

    #[inline]
    pub fn contains(&self, address: u64) -> bool {
        let page = address / PAGE;
        let ranges = self.ranges();
        let idx = ranges.partition_point(|range| range.first <= page);
        idx > 0 && page < ranges[idx - 1].first + u64::from(ranges[idx - 1].pages)
    }

    pub fn add(&mut self, address: u64) -> Added {
        let page = address / PAGE;
        let ranges = &self.ranges[..self.count];
        let next = ranges.partition_point(|range| range.first <= page);
        if next > 0 && page < ranges[next - 1].first + u64::from(ranges[next - 1].pages) {
            return Added::Known;
        }
        if self.pages() >= MAX_PAGES || page >= PAGE_LIMIT {
            return Added::Full;
        }
        let joins_next = next < self.count && self.ranges[next].first == page + 1;
        let joins_last = next > 0
            && self.ranges[next - 1].first + u64::from(self.ranges[next - 1].pages) == page;
        match (joins_last, joins_next) {
            (true, true) => {
                self.ranges[next - 1].pages += 1 + self.ranges[next].pages;
                self.ranges.copy_within(next + 1..self.count, next);
                self.count -= 1;
                self.ranges[self.count] = Range { first: 0, pages: 0 };
            }
            (true, false) => self.ranges[next - 1].pages += 1,
            (false, true) => {
                self.ranges[next].first = page;
                self.ranges[next].pages += 1;
            }
            (false, false) if self.count == MAX_RANGES => return Added::Full,
            (false, false) => {
                self.ranges.copy_within(next..self.count, next + 1);
                self.ranges[next] = Range {
                    first: page,
                    pages: 1,
                };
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
        if raw.len() < HEAD + 32 || raw[..8] != *MAGIC {
            return None;
        }
        let modules = u64::from_le_bytes(raw[8..16].try_into().ok()?);
        let count = usize::try_from(u64::from_le_bytes(raw[16..24].try_into().ok()?))
            .ok()
            .filter(|&count| count <= MAX_RANGES)?;
        let end = HEAD + count * ENTRY;
        if raw.len() != end + 32 || raw[end..] != sha256(&raw[..end]) {
            return None;
        }
        let mut list = Self::new(modules);
        let (mut free, mut total) = (0u64, 0u32);
        let entries = raw[HEAD..end].as_chunks::<ENTRY>().0;
        for (slot, chunk) in list.ranges[..count].iter_mut().zip(entries) {
            let first = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let pages_u64 = u64::from_le_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                chunk[15],
            ]);
            let pages = u32::try_from(pages_u64).ok()?;
            total = u32::checked_add(total, pages)?;
            let last = first.checked_add(u64::from(pages))?;
            if first < free || pages == 0 || total > MAX_PAGES || last > PAGE_LIMIT {
                return None;
            }
            free = last + 1;
            *slot = Range { first, pages };
        }
        list.count = count;
        Some(list)
    }
}

/// The mark of a page of the list in [`MemoryRegion::note`]. An older kernel does not read it. It
/// sees memory that is not free.
pub const NOTE: u32 = 0x4241_444D;

/// The loader took `ranges` as its own memory. Gives them a region of their own with [`NOTE`] in the
/// first `count` regions of the map. A map without place for more regions keeps the pages without a mark.
/// Returns the new number of regions.
pub fn mark(map: &mut [MemoryRegion], mut count: usize, ranges: &[Range]) -> usize {
    for range in ranges {
        let (start, end) = (range.start(), range.end());
        let Some(at) = map[..count].iter().position(|region| {
            region.kind == MemoryKind::Kernel
                && region.start <= start
                && end <= region.start + region.len
        }) else {
            continue;
        };
        let whole = map[at];
        let head_len = start - whole.start;
        let tail_len = whole.start + whole.len - end;
        let used = 1 + usize::from(head_len > 0) + usize::from(tail_len > 0);
        if count + used - 1 > map.len() {
            continue;
        }
        if used > 1 {
            map.copy_within(at + 1..count, at + used);
        }
        let mut write = at;
        if head_len > 0 {
            map[write] = MemoryRegion {
                len: head_len,
                ..whole
            };
            write += 1;
        }
        map[write] = MemoryRegion {
            start,
            len: end - start,
            note: NOTE,
            ..whole
        };
        write += 1;
        if tail_len > 0 {
            map[write] = MemoryRegion {
                start: end,
                len: tail_len,
                ..whole
            };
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
    let Some((table, len)) = table(head) else {
        return 0;
    };
    modules_in(unsafe { core::slice::from_raw_parts(table as *const u8, len) })
}

fn table(head: &[u8]) -> Option<(u64, usize)> {
    let (address, len) = if head.starts_with(b"_SM3_") {
        (
            u64::from_le_bytes(head[16..24].try_into().ok()?),
            u32::from_le_bytes(head[12..16].try_into().ok()?) as usize,
        )
    } else if head.starts_with(b"_SM_") {
        (
            u64::from(u32::from_le_bytes(head[24..28].try_into().ok()?)),
            usize::from(u16::from_le_bytes([head[22], head[23]])),
        )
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
        let Some(end) = rest
            .get(texts..)
            .and_then(|tail| tail.windows(2).position(|pair| pair == [0, 0]))
        else {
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
#[path = "tests/bad_memory_tests.rs"]
mod tests;
