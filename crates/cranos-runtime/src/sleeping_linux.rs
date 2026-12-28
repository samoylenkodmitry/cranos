//! Finds a Linux system that sleeps on a disk (hibernation). The memory of such a system holds its
//! open file systems. A change on the disk would destroy them after the system wakes up.
use alloc::string::String;
use core::fmt::{self, Write};

/// The person reads this text.
pub const ASLEEP: &str =
    "Linux is asleep on this disk. Start it and shut it down, then CranOS can write here.";

const NO_ANSWER_YET: &str = " gave no answer yet, and a Linux can sleep there. CranOS only reads the disks until it answers.";
const ANSWERED_LATE: &str =
    " answered too late, so CranOS only reads the disks. Restart the computer.";
const NO_LOOK: &str = "A disk gave no answer yet, and a Linux can sleep there. CranOS only reads the disks until it answers.";
const NOT_STARTED: &str = " did not start, and a Linux can sleep there. CranOS only reads the disks. Restart the computer or remove the disk.";
const NO_START: &str = "A disk did not start, and a Linux can sleep there. CranOS only reads the disks. Restart the computer or remove the disk.";
const TOO_LATE: &str =
    "A disk answered too late, so CranOS only reads the disks. Restart the computer.";

const PAGE: usize = 4096;

// Returns true for the first page of a swap space that holds the memory of a system.
#[inline]
fn holds_memory(page: &[u8; PAGE]) -> bool {
    let tail = &page[PAGE - 10..];
    matches!(&tail[..9], b"S1SUSPEND" | b"S2SUSPEND" | b"ULSUSPEND") || tail == *b"LINHIB0001"
}

// The place of the memory in the EFI variable `HibernateLocation` of systemd.
struct Location {
    // The identifier of the swap partition, or of the file system with the swap file.
    uuid: [u8; 16],
    page: u64,
}

#[inline]
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    let first = needle[0];
    let mut pos = 0usize;
    let limit = haystack.len().checked_sub(needle.len())?;
    while pos <= limit {
        let rel = crate::acpi_fields::find_byte(&haystack[pos..=limit], first)?;
        let idx = pos + rel;
        if haystack[idx..idx + needle.len()] == *needle {
            return Some(idx);
        }
        pos = idx + 1;
    }
    None
}

#[inline]
fn split_once_after<'a>(bytes: &'a [u8], key: &[u8]) -> Option<&'a [u8]> {
    let pos = find_subslice(bytes, key)?;
    let mut rest = &bytes[pos + key.len()..];
    while let Some(&b) = rest.first() {
        if matches!(b, b' ' | b':' | b'"') {
            rest = &rest[1..];
        } else {
            break;
        }
    }
    Some(rest)
}

#[inline]
const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl Location {
    // Reads a text like `{"uuid":"0f3e…","offset":38912,"kernelVersion":"6.18"}`.
    fn parse(text: &str) -> Option<Self> {
        let bytes = text.as_bytes();
        let uuid_bytes = split_once_after(bytes, b"\"uuid\"")?;
        let mut uuid = [0u8; 16];
        let mut idx = 0usize;
        for byte in &mut uuid {
            let mut next_nibble = || -> Option<u8> {
                while let Some(&b) = uuid_bytes.get(idx) {
                    idx += 1;
                    if b == b'-' {
                        continue;
                    }
                    return hex_nibble(b);
                }
                None
            };
            let hi = next_nibble()?;
            let lo = next_nibble()?;
            *byte = (hi << 4) | lo;
        }
        let offset = split_once_after(bytes, b"\"offset\"")?;
        let end = offset.iter().position(|b| !b.is_ascii_digit())?;
        if end == 0 {
            return None;
        }
        let mut page = 0u64;
        for &b in &offset[..end] {
            page = page.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
        }
        Some(Self { uuid, page })
    }
}

// Reads the identifier of a swap space or of a file system that can hold a swap file.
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
    // A swap space here holds the memory of a system, or nobody can see whether it does.
    is_asleep: bool,
    // The place of the variable is here, and it holds no memory.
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
    let mut found = OnDisk {
        is_asleep: false,
        is_old: false,
    };
    let mut page = [0u8; PAGE];
    for &(start, len) in partitions.iter().filter(|part| part.1 >= PAGE as u64) {
        let mut inside = |at: u64, bytes: &mut [u8]| {
            at.checked_add(bytes.len() as u64)
                .is_some_and(|end| end <= len)
                && read(start + at, bytes)
        };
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
        self.sata_port
            .map_or(Ok(()), |port| write!(to, ", SATA port {port}"))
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
    pub fn new(
        variable: Option<&str>,
        disks: &[Option<OnDisk>],
        not_started: Option<Place>,
    ) -> Self {
        let mut places = [Place {
            pci: (0, 0, 0),
            sata_port: None,
        }; 1];
        let slice = match not_started {
            Some(place) => {
                places[0] = place;
                &places[..]
            }
            None => &[],
        };
        Self::new_with_acknowledged(variable, disks, slice, &[], &[])
    }

    /// Evaluates system-wide write locking while honoring explicit per-disk and per-place user
    /// acknowledgments for unreadable or unstarted hardware.
    ///
    /// An actually detected sleeping Linux (`is_asleep`) or an unrefuted UEFI `HibernateLocation`
    /// variable can never be bypassed by acknowledgments.
    pub fn new_with_acknowledged(
        variable: Option<&str>,
        disks: &[Option<OnDisk>],
        not_started: &[Place],
        acknowledged_unknown: &[usize],
        acknowledged_not_started: &[Place],
    ) -> Self {
        let known = || disks.iter().flatten();
        if known().any(|disk| disk.is_asleep) {
            Self::Asleep
        } else if let Some(&place) = not_started
            .iter()
            .find(|place| !acknowledged_not_started.contains(place))
        {
            Self::NotStarted(place)
        } else if let Some(disk) = disks.iter().enumerate().find_map(|(disk, state)| {
            (state.is_none() && !acknowledged_unknown.contains(&disk)).then_some(disk)
        }) {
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

    /// Returns `true` when the user may explicitly acknowledge the unreadable/unstarted disk to
    /// unlock writes on the remaining healthy disks (never `true` for a detected sleeping Linux).
    pub const fn can_allow_writes_on_other_disks(self) -> bool {
        matches!(self, Self::NotStarted(_) | Self::Unknown(_))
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

    /// Formats the user-facing reason directly into `out` (after clearing it), returning `false` when open.
    pub fn write_tell_with_into(
        self,
        mut write_name: impl FnMut(usize, &mut String),
        out: &mut String,
    ) -> bool {
        out.clear();
        match self {
            Self::No => return false,
            Self::Asleep => out.push_str(ASLEEP),
            Self::NotStarted(place) => {
                out.push_str("The disk ");
                let _ = write!(out, "{place}");
                out.push_str(NOT_STARTED);
            }
            Self::Unknown(disk) => {
                out.push_str("The disk ");
                write_name(disk, out);
                out.push_str(NO_ANSWER_YET);
            }
            Self::Renamed(disk) => {
                out.push_str("The disk ");
                write_name(disk, out);
                out.push_str(ANSWERED_LATE);
            }
        }
        true
    }

    /// Formats the user-facing reason into `out` (after clearing it), returning `false` when open.
    pub fn tell_into(self, name: impl Fn(usize) -> String, out: &mut String) -> bool {
        self.write_tell_with_into(|disk, dst| dst.push_str(&name(disk)), out)
    }

    /// The reason for a person. `name` gives the name of a disk.
    pub fn tell(self, name: impl Fn(usize) -> String) -> Option<String> {
        let mut out = String::new();
        self.tell_into(name, &mut out).then_some(out)
    }
}
