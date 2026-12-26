//! What Windows left on an NTFS volume. Windows keeps open state for its disks while it sleeps, and
//! Fast Startup is a kind of sleep. A change from outside breaks this state.
//!
//! The driver `ntfs3` of Linux 6.18 does not look for `hiberfil.sys`. A mount for writing fills the log
//! of a volume with ones, and only after that it looks at the mark of an unclean volume. So CranOS
//! looks before the mount, and the storage service opens such volumes for reading.
//!
//! A log of ones has no work of Windows. An unclean volume with such a log comes from CranOS or Linux,
//! and no Windows sleeps on it. `ntfs3` has no repair for it: the map of the free space can miss a file.
use crate::file_ops::rules::{Hiberfile, WINDOWS_SLEEPS, windows_sleeps};
use crate::storage_service::FsKind;

/// Text for a person whose Windows did not close a volume.
pub const NOT_CLOSED: &str = "Windows did not close this disk. Start Windows, let it check the disk and shut it down. Then CranOS can write here.";
/// Text for a person after a power cut in the middle of a change.
pub const CUT_OFF: &str = "CranOS or Linux stopped while it changed this disk. Start Windows, let it check the disk and shut it down. Then CranOS can write here.";
/// Text for a volume that the reader of CranOS does not understand.
pub const UNREADABLE: &str =
    "CranOS cannot see whether Windows closed this disk, so the disk is open for reading only.";

/// Bytes at the start of the log that [`WindowsDisk::new`] needs.
pub const LOG_BYTES: usize = 8192;
const PAGE: usize = 4096;
// Bit of the volume flags: the volume needs a check.
const DIRTY: u16 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowsDisk {
    /// Windows was shut down completely, or it never used the volume.
    Closed,
    /// Windows sleeps. Each disk that Windows can read has open state.
    Asleep,
    /// Windows lost power, or the volume waits for a check.
    NotClosed,
    /// CranOS or Linux lost power in the middle of a change.
    CutOff,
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
        match (
            flags.map(|flags| flags & DIRTY != 0),
            log.and_then(Log::new),
        ) {
            (Some(false), Some(Log::Empty | Log::Closed)) => Self::Closed,
            (Some(true), Some(Log::Empty)) => Self::CutOff,
            (Some(_), Some(_)) => Self::NotClosed,
            _ => Self::Unknown,
        }
    }

    /// Reason why nobody writes to a volume with this file system. `own`: the state is from this
    /// volume. Windows keeps open state for every volume that it can read.
    pub fn closes(self, fs: FsKind, own: bool) -> Option<&'static str> {
        match self {
            Self::Asleep if matches!(fs, FsKind::Ntfs | FsKind::Exfat | FsKind::Vfat) => {
                Some(WINDOWS_SLEEPS)
            }
            Self::NotClosed if own => Some(NOT_CLOSED),
            Self::CutOff if own => Some(CUT_OFF),
            Self::Unknown if own => Some(UNREADABLE),
            _ => None,
        }
    }
}

// What the log of a volume says about Windows.
enum Log {
    // The driver of Linux made it empty, or the volume is new.
    Empty,
    // Windows closed the volume.
    Closed,
    // Windows has open work in it.
    Open,
}

impl Log {
    // The log starts with two restart pages, and the one with the higher number counts. `None`: this
    // is no log.
    fn new(log: &[u8]) -> Option<Self> {
        let ([p0, p1], _) = log.get(..LOG_BYTES)?.as_chunks::<PAGE>() else {
            return None;
        };
        if is_all_ff(p0) && is_all_ff(p1) {
            return Some(Self::Empty);
        }
        let closed = match (restart_page(p0), restart_page(p1)) {
            (Some((n0, c0)), Some((n1, c1))) => {
                if n1 >= n0 {
                    c1
                } else {
                    c0
                }
            }
            (Some((_, c)), None) | (None, Some((_, c))) => c,
            (None, None) => return None,
        };
        Some(if closed { Self::Closed } else { Self::Open })
    }
}

#[inline]
fn is_all_ff(page: &[u8; PAGE]) -> bool {
    let (words, _) = page.as_chunks::<8>();
    words.iter().all(|&w| u64::from_ne_bytes(w) == u64::MAX)
}

// The number of a restart page, and whether the log is closed there.
fn restart_page(page: &[u8]) -> Option<(u64, bool)> {
    let word = |at: usize| {
        page.get(at..at + 2)
            .map(|raw| u16::from_le_bytes([raw[0], raw[1]]))
    };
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
