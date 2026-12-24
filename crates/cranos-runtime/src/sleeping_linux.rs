//! Finds a Linux system that sleeps on a disk (hibernation). The memory of such a system holds its
//! open file systems. A change on the disk would destroy them after the system wakes up.

use crate::stick::{Blocks, Now};
use alloc::vec::Vec;

/// The person reads this text.
pub const ASLEEP: &str = "Linux is asleep on this disk. Start it and shut it down, then CranOS can write here.";

const PAGE: usize = 4096;

/// Returns true for the first page of a swap space that holds the memory of a system.
fn holds_memory(page: &[u8]) -> bool {
    let kinds: [&[u8]; 4] = [b"S1SUSPEND", b"S2SUSPEND", b"ULSUSPEND", b"LINHIB0001"];
    kinds.iter().any(|kind| page[PAGE - 10..].starts_with(kind))
}

/// The place of the memory in the EFI variable `HibernateLocation` of systemd.
struct Location {
    /// The identifier of the swap partition, or of the file system with the swap file.
    uuid: [u8; 16],
    page: u64,
}

impl Location {
    /// Reads a text like `{"uuid":"0f3e…","offset":38912,"kernelVersion":"6.18"}`.
    fn parse(text: &str) -> Option<Self> {
        let value = |name| Some(text.split_once(name)?.1.trim_start_matches([' ', ':', '"']));
        let mut digits = value("\"uuid\"")?.chars().filter(|c| *c != '-').map(|c| c.to_digit(16));
        let mut uuid = [0; 16];
        for byte in &mut uuid {
            *byte = (digits.next()?? << 4 | digits.next()??) as u8;
        }
        let offset = value("\"offset\"")?;
        let end = offset.find(|c: char| !c.is_ascii_digit())?;
        Some(Self { uuid, page: offset[..end].parse().ok()? })
    }
}

/// Reads the identifier of a swap space or of a file system that can hold a swap file.
async fn uuid(first: &[u8], part: &Part<'_, impl Blocks>) -> Option<[u8; 16]> {
    let at = if first[1024 + 56..].starts_with(&[0x53, 0xef]) {
        1024 + 104
    } else if first.starts_with(b"XFSB") {
        32
    } else if first[PAGE - 10..] == *b"SWAPSPACE2" || holds_memory(first) {
        1024 + 12
    } else {
        let btrfs = part.read(65536, 72).await.filter(|btrfs| btrfs[64..] == *b"_BHRfS_M")?;
        return btrfs[32..48].try_into().ok();
    };
    first[at..at + 16].try_into().ok()
}

/// A partition: its first byte and its length.
struct Part<'a, B> {
    disk: &'a B,
    start: u64,
    len: u64,
}

impl<B: Blocks> Part<'_, B> {
    async fn read(&self, at: u64, len: usize) -> Option<Vec<u8>> {
        at.checked_add(len as u64).filter(|end| *end <= self.len)?;
        self.disk.read(self.start + at, len).await.filter(|bytes| bytes.len() == len)
    }
}

/// What a look at a partition found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    None,
    /// The variable names this partition, and the place holds no memory. The variable can stay after a
    /// normal start of Linux.
    Old,
    /// A system sleeps here. An unknown answer counts as a sleeping system.
    Asleep,
}

/// Looks for the memory of a system in one partition. `variable` is the text of `HibernateLocation`.
pub async fn look(variable: Option<&str>, disk: &impl Blocks, start: u64, len: u64) -> Memory {
    let part = Part { disk, start, len };
    if len < PAGE as u64 {
        return Memory::None;
    }
    let Some(first) = part.read(0, PAGE).await.filter(|page| !holds_memory(page)) else { return Memory::Asleep };
    let Some(location) = variable.and_then(Location::parse) else { return Memory::None };
    if uuid(&first, &part).await != Some(location.uuid) {
        return Memory::None;
    }
    let page = match location.page.checked_mul(PAGE as u64) {
        Some(at) => part.read(at, PAGE).await,
        None => None,
    };
    if page.is_some_and(|page| !holds_memory(&page)) { Memory::Old } else { Memory::Asleep }
}

/// Looks at each partition: its disk, its first byte and its length.
pub fn is_asleep(
    variable: Option<&str>,
    partitions: &[(usize, u64, u64)],
    read: impl FnMut(usize, u64, &mut [u8]) -> bool,
) -> bool {
    let mut read = read;
    let mut is_old = false;
    for &(number, start, len) in partitions {
        let disk = Now::new(|at, bytes: &mut [u8]| read(number, at, bytes));
        match disk.run(look(variable, &disk, start, len)) {
            Some(Memory::None) => {}
            Some(Memory::Old) => is_old = true,
            Some(Memory::Asleep) | None => return true,
        }
    }
    variable.is_some() && !is_old
}
