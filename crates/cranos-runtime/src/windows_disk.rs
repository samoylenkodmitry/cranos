//! What Windows left on an NTFS volume. Windows keeps open state for its disks while it sleeps, and
//! Fast Startup is a kind of sleep. A change from outside breaks this state.
//!
//! The driver of Linux makes the log of a volume empty when it mounts the volume for writing. It
//! does this before anybody changes a file and before it looks at the mark of an unclean volume. So
//! CranOS looks first, and the storage service opens such volumes for reading.
use crate::file_ops::rules::{Hiberfile, WINDOWS_SLEEPS, windows_sleeps};
use crate::storage_service::FsKind;

/// Text for a person whose Windows did not close a volume.
pub const NOT_CLOSED: &str =
    "Windows did not close this disk. Start Windows, let it check the disk and shut it down. Then CranOS can write here.";
/// Text for a volume that the reader of CranOS does not understand.
pub const UNREADABLE: &str = "CranOS cannot see whether Windows closed this disk, so the disk is open for reading only.";

/// Bytes at the start of the log that [`log_is_closed`] needs.
pub const LOG_BYTES: usize = 8192;
const PAGE: usize = 4096;
/// Bit of the volume flags: the volume needs a check.
const DIRTY: u16 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowsDisk {
    /// Windows was shut down completely, or it never used the volume.
    Closed,
    /// Windows sleeps. Each disk that Windows can read has open state.
    Asleep,
    /// Windows lost power, or the volume waits for a check.
    NotClosed,
    /// A fact is missing.
    Unknown,
}

impl WindowsDisk {
    /// `flags`: the flags of the volume. `log`: the first [`LOG_BYTES`] of the log.
    pub fn new(flags: Option<u16>, log: Option<&[u8]>, hiberfile: &Hiberfile) -> Self {
        match hiberfile {
            Hiberfile::Found(size, start) if windows_sleeps(*size, start) => return Self::Asleep,
            Hiberfile::Unknown => return Self::Unknown,
            Hiberfile::Found(..) | Hiberfile::Missing => {}
        }
        match (flags, log.and_then(log_is_closed)) {
            (Some(flags), Some(closed)) if closed && flags & DIRTY == 0 => Self::Closed,
            (Some(_), Some(_)) => Self::NotClosed,
            _ => Self::Unknown,
        }
    }

    /// Reason why nobody writes to a volume with this file system. `own`: the state is from this
    /// volume. Windows keeps open state for every volume that it can read.
    pub fn closes(self, fs: FsKind, own: bool) -> Option<&'static str> {
        match self {
            Self::Asleep if matches!(fs, FsKind::Ntfs | FsKind::Exfat | FsKind::Vfat) => Some(WINDOWS_SLEEPS),
            Self::NotClosed if own => Some(NOT_CLOSED),
            Self::Unknown if own => Some(UNREADABLE),
            _ => None,
        }
    }
}

/// Returns true when the log holds no open work. `None`: this is no log.
///
/// The log starts with two restart pages, and the one with the higher number counts. A page of ones
/// is a log that the driver of Linux made empty.
fn log_is_closed(log: &[u8]) -> Option<bool> {
    let pages = log.get(..LOG_BYTES)?.chunks_exact(PAGE);
    if pages.clone().all(|page| page.iter().all(|byte| *byte == 0xff)) {
        return Some(true);
    }
    pages.filter_map(restart_page).max_by_key(|(number, _)| *number).map(|(_, closed)| closed)
}

/// The number of a restart page, and whether the log is closed there.
fn restart_page(page: &[u8]) -> Option<(u64, bool)> {
    let word = |at: usize| page.get(at..at + 2).map(|raw| u16::from_le_bytes([raw[0], raw[1]]));
    if !page.starts_with(b"RSTR") {
        return None;
    }
    let area = usize::from(word(24)?);
    // The sector ends with a check value, so nothing of this area may reach it.
    let number = page.get(area..area + 8).filter(|_| area + 16 <= 510)?;
    let nobody = word(area + 12)? == 0xffff;
    let clean = word(area + 14)? & 2 != 0;
    Some((u64::from_le_bytes(number.try_into().ok()?), nobody || clean))
}
