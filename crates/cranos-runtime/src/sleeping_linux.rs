//! Finds a Linux system that sleeps on a disk (hibernation). The memory of such a system holds its
//! open file systems. A change on the disk would destroy them after the system wakes up.

/// The person reads this text.
pub const ASLEEP: &str = "Linux is asleep on this disk. Start it and shut it down, then CranOS can write here.";

const PAGE: usize = 4096;

/// Returns true for the first page of a swap space that holds the memory of a system.
fn holds_memory(page: &[u8; PAGE]) -> bool {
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
fn uuid(first: &[u8; PAGE], mut read: impl FnMut(u64, &mut [u8]) -> bool) -> Option<[u8; 16]> {
    let mut btrfs = [0; 72];
    let at = if first[1024 + 56..].starts_with(&[0x53, 0xef]) {
        1024 + 104
    } else if first.starts_with(b"XFSB") {
        32
    } else if first[PAGE - 10..] == *b"SWAPSPACE2" || holds_memory(first) {
        1024 + 12
    } else if read(65536, &mut btrfs) && btrfs[64..] == *b"_BHRfS_M" {
        return btrfs[32..48].try_into().ok();
    } else {
        return None;
    };
    first[at..at + 16].try_into().ok()
}

/// Looks at each partition: its disk, its first byte and its length. `variable` is the text of
/// `HibernateLocation`. An unknown answer counts as a sleeping system.
pub fn is_asleep(
    variable: Option<&str>,
    partitions: &[(usize, u64, u64)],
    mut read: impl FnMut(usize, u64, &mut [u8]) -> bool,
) -> bool {
    let location = variable.and_then(Location::parse);
    // The variable can stay after a normal start of Linux. Then its place holds no memory.
    let mut is_old = false;
    for &(disk, start, len) in partitions.iter().filter(|part| part.2 >= PAGE as u64) {
        let mut inside = |at: u64, bytes: &mut [u8]| {
            at.checked_add(bytes.len() as u64).is_some_and(|end| end <= len) && read(disk, start + at, bytes)
        };
        let mut page = [0; PAGE];
        if !inside(0, &mut page) || holds_memory(&page) {
            return true;
        }
        if let Some(location) = &location
            && uuid(&page, &mut inside) == Some(location.uuid)
        {
            let at = location.page.checked_mul(PAGE as u64);
            if !at.is_some_and(|at| inside(at, &mut page)) || holds_memory(&page) {
                return true;
            }
            is_old = true;
        }
    }
    variable.is_some() && !is_old
}
