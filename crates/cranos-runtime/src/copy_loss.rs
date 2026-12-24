//! The texts about a saved memory that a program cannot use. A close keeps the memory without a
//! question. So a person can expect a text in a closed program that is in no file. CranOS says it each
//! time such a memory goes away.

use alloc::format;
use alloc::string::String;

/// The index of the store is not readable, so nobody knows the programs.
pub const LOST_INDEX: &str = "CranOS cannot read the list of the saved programs. Closed programs start new. Text that \
                              you did not save in them before is gone.";

/// Why the saved memory of a program is gone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// It belongs to another CranOS, image, memory size or processor.
    Refused,
    /// Somebody changed the home after the copy.
    HomeChanged,
    /// Nothing proves that the home is still the same.
    HomeUnknown,
    Unreadable,
    /// The memory cannot leave the store, so a later start could use it a second time.
    Stuck,
    /// It left the disk for the memory of another program.
    DiskFull,
    /// The disk did not take it before the computer turned off.
    NotWritten,
    /// The computer needed the RAM, and the disk has no copy.
    RamFull,
    /// The program ended with an error before it showed a window.
    Failed,
}

impl Loss {
    pub fn text(self, label: &str) -> String {
        let why = match self {
            Self::Refused => format!("{label} started new after a change of CranOS or of {label}."),
            Self::HomeChanged => format!("{label} started new, because its files changed."),
            Self::HomeUnknown => format!("{label} started new, because CranOS could not check its files."),
            Self::Unreadable => format!("{label} started new, because CranOS cannot read its saved memory."),
            Self::Stuck => format!("{label} started new, because CranOS cannot write to the disk with its saved memory."),
            Self::DiskFull => format!("{label} starts new next time, because the disk has no place for its memory."),
            Self::NotWritten => format!("{label} starts new next time, because CranOS could not write its memory."),
            Self::RamFull => format!("{label} starts new next time, because the computer needed its memory."),
            Self::Failed => format!("{label} starts new next time, because it could not go on with its saved memory."),
        };
        format!("{why} Text that you did not save in it before is gone.")
    }
}

/// The memory of a closed program stays in the RAM only. `full`: the disk has no place. Otherwise it gave
/// an error.
pub fn only_in_ram(label: &str, full: bool) -> String {
    let why = if full { "The disk has no place for" } else { "CranOS cannot write" };
    let what = if full { "" } else { " to the disk" };
    format!("{why} the memory of {label}{what}. Open {label} and save your text before you restart the computer.")
}
