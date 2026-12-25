//! Finds a Linux system that sleeps on a disk (hibernation). The memory of such a system holds its
//! open file systems. A change on the disk would destroy them after the system wakes up.
use alloc::format;
use alloc::string::String;
use core::fmt;

/// The person reads this text.
pub const ASLEEP: &str = "Linux is asleep on this disk. Start it and shut it down, then CranOS can write here.";

const NO_ANSWER_YET: &str = " gave no answer yet, and a Linux can sleep there. CranOS only reads the disks until it answers.";
const ANSWERED_LATE: &str = " answered too late, so CranOS only reads the disks. Restart the computer.";
const NO_LOOK: &str = "A disk gave no answer yet, and a Linux can sleep there. CranOS only reads the disks until it answers.";
const NOT_STARTED: &str = " did not start, and a Linux can sleep there. CranOS only reads the disks. Restart the computer or remove the disk.";
const NO_START: &str = "A disk did not start, and a Linux can sleep there. CranOS only reads the disks. Restart the computer or remove the disk.";
const TOO_LATE: &str = "A disk answered too late, so CranOS only reads the disks. Restart the computer.";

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

/// What the look at one disk found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnDisk {
    /// A swap space here holds the memory of a system, or nobody can see whether it does.
    is_asleep: bool,
    /// The place of the variable is here, and it holds no memory.
    is_old: bool,
}

/// Looks at each partition of one disk: its first byte and its length. `variable` is the text of
/// `HibernateLocation`. Returns nothing when the disk does not give the first page of a partition.
pub fn look(
    variable: Option<&str>,
    partitions: &[(u64, u64)],
    mut read: impl FnMut(u64, &mut [u8]) -> bool,
) -> Option<OnDisk> {
    let location = variable.and_then(Location::parse);
    let mut found = OnDisk { is_asleep: false, is_old: false };
    for &(start, len) in partitions.iter().filter(|part| part.1 >= PAGE as u64) {
        let mut inside = |at: u64, bytes: &mut [u8]| {
            at.checked_add(bytes.len() as u64).is_some_and(|end| end <= len) && read(start + at, bytes)
        };
        let mut page = [0; PAGE];
        if !inside(0, &mut page) {
            return None;
        }
        found.is_asleep |= holds_memory(&page);
        if let Some(location) = &location
            && uuid(&page, &mut inside) == Some(location.uuid)
        {
            let at = location.page.checked_mul(PAGE as u64);
            let holds = !at.is_some_and(|at| inside(at, &mut page)) || holds_memory(&page);
            found.is_asleep |= holds;
            // The variable can stay after a normal start of Linux. Then its place holds no memory.
            found.is_old |= !holds;
        }
    }
    Some(found)
}

/// The place of a disk without a name, because CranOS could not start it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub pci: (u8, u8, u8),
    pub sata_port: Option<u8>,
}

impl fmt::Display for Place {
    fn fmt(&self, to: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (bus, device, function) = self.pci;
        write!(to, "at PCI {bus:02x}:{device:02x}.{function}")?;
        self.sata_port.map_or(Ok(()), |port| write!(to, ", SATA port {port}"))
    }
}

/// Why nobody may write to a disk of the computer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Closed {
    #[default]
    No,
    /// A Linux sleeps on a disk.
    Asleep,
    /// The disk at this place did not start at the power-on, so CranOS cannot read it before the next one.
    NotStarted(Place),
    /// The disk with this number never answered since the power-on. The memory of a sleeping system can be
    /// there and its files on another disk, so nobody may write to any disk.
    Unknown(usize),
    /// The disk with this number answered after the disks behind it got the names of their volumes. After the
    /// next power-on these names are different, so a program could write to the wrong volume now.
    Renamed(usize),
}

impl Closed {
    /// `disks` has the last look at each disk. No system falls asleep while CranOS runs, so a look counts
    /// until the next start of CranOS. `not_started` is a disk without a number.
    pub fn new(variable: Option<&str>, disks: &[Option<OnDisk>], not_started: Option<Place>) -> Self {
        let known = || disks.iter().flatten();
        if known().any(|disk| disk.is_asleep) {
            Self::Asleep
        } else if let Some(place) = not_started {
            Self::NotStarted(place)
        } else if let Some(disk) = disks.iter().position(Option::is_none) {
            Self::Unknown(disk)
        } else if variable.is_some() && !known().any(|disk| disk.is_old) {
            Self::Asleep
        } else {
            Self::No
        }
    }

    pub fn is_closed(self) -> bool {
        self != Self::No
    }

    /// The reason without the name of a disk.
    pub fn why(self) -> Option<&'static str> {
        match self {
            Self::No => None,
            Self::Asleep => Some(ASLEEP),
            Self::NotStarted(_) => Some(NO_START),
            Self::Unknown(_) => Some(NO_LOOK),
            Self::Renamed(_) => Some(TOO_LATE),
        }
    }

    /// The reason for a person. `name` gives the name of a disk.
    pub fn tell(self, name: impl Fn(usize) -> String) -> Option<String> {
        Some(match self {
            Self::NotStarted(place) => format!("The disk {place}{NOT_STARTED}"),
            Self::Unknown(disk) => format!("The disk {}{NO_ANSWER_YET}", name(disk)),
            Self::Renamed(disk) => format!("The disk {}{ANSWERED_LATE}", name(disk)),
            _ => String::from(self.why()?),
        })
    }
}
