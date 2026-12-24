//! What CranOS remembers about a program for its next preparation. The notes stand behind the entries
//! in the index of the store. An older CranOS ignores them there and drops them with its next write.

use alloc::string::String;
use alloc::vec::Vec;

const MAGIC: &[u8; 4] = b"NOTE";
const PREPARED: u8 = 1 << 0;
const NO_WINDOW: u8 = 1 << 1;
const INSTALLED: u8 = 1 << 2;
const MAX_KEY: usize = 128;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProgramNote {
    pub key: String,
    /// The version of the program that `refused` and `mib` mean.
    pub version: u64,
    /// The size of its last copy. 0: unknown.
    pub mib: u32,
    /// The entry in the store has the program before its first use. It holds nothing of a person.
    pub prepared: bool,
    /// The build of CranOS that could not keep this version. Another build tries again. 0: none.
    pub refused: u32,
    /// `refused` means a program that shows no window by itself.
    pub no_window: bool,
    /// The settings of the container in its prepared copy. 0: unknown.
    pub settings: u32,
    /// A person installed the program with CranOS.
    pub installed: bool,
    /// Rises with each start by a person. 0: never.
    pub used: u32,
}

impl ProgramNote {
    pub fn refuses(&self, version: u64, build: u32) -> bool {
        self.refused == build && build != 0 && self.version == version
    }

    /// A person wants this program. CranOS can also find programs on a disk or read them from a list that
    /// somebody wrote. An installer or a launcher does harm by itself, so such a program never starts
    /// before a person opened it.
    pub fn is_wanted(&self) -> bool {
        self.installed || self.used > 0
    }

    fn bytes(&self) -> usize {
        1 + self.key.len() + 8 + 4 + 1 + 4 + 4 + 4
    }
}

/// Changes the note of `key`, also a new one.
pub fn change(notes: &mut Vec<ProgramNote>, key: &str, change: impl FnOnce(&mut ProgramNote)) {
    if key.is_empty() || key.len() > MAX_KEY {
        return;
    }
    let at = notes.iter().position(|note| note.key == key).unwrap_or_else(|| {
        notes.push(ProgramNote { key: key.into(), ..ProgramNote::default() });
        notes.len() - 1
    });
    change(&mut notes[at]);
}

/// Makes `key` the last used program.
pub fn use_now(notes: &mut Vec<ProgramNote>, key: &str) {
    let newest = notes.iter().map(|note| note.used).max().unwrap_or(0);
    change(notes, key, |note| note.used = newest.saturating_add(1));
}

/// Returns the notes that fit into `room` bytes. The programs that nobody used for the longest time go
/// first.
pub fn encode(notes: &[ProgramNote], room: usize) -> Vec<u8> {
    let mut left = room.saturating_sub(MAGIC.len() + 1);
    let mut kept: Vec<&ProgramNote> = notes.iter().collect();
    kept.sort_by_key(|note| core::cmp::Reverse((note.prepared, note.used, note.installed)));
    kept.truncate(u8::MAX as usize);
    kept.retain(|note| {
        let fits = note.bytes() <= left;
        left -= if fits { note.bytes() } else { 0 };
        fits
    });
    if kept.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::from(MAGIC.as_slice());
    out.push(kept.len() as u8);
    for note in kept {
        out.push(note.key.len() as u8);
        out.extend_from_slice(note.key.as_bytes());
        out.extend_from_slice(&note.version.to_le_bytes());
        out.extend_from_slice(&note.mib.to_le_bytes());
        let mark = |set: bool, mark: u8| if set { mark } else { 0 };
        out.push(mark(note.prepared, PREPARED) | mark(note.no_window, NO_WINDOW) | mark(note.installed, INSTALLED));
        out.extend_from_slice(&note.refused.to_le_bytes());
        out.extend_from_slice(&note.settings.to_le_bytes());
        out.extend_from_slice(&note.used.to_le_bytes());
    }
    out
}

/// Reads the notes at the start of `bytes`. An index without notes gives an empty list.
pub fn decode(bytes: &[u8]) -> Vec<ProgramNote> {
    read(bytes).unwrap_or_default()
}

fn read(bytes: &[u8]) -> Option<Vec<ProgramNote>> {
    let mut rest = bytes.strip_prefix(MAGIC.as_slice())?;
    let mut take = |len: usize| {
        let (part, after) = rest.split_at_checked(len)?;
        rest = after;
        Some(part)
    };
    let count = take(1)?[0];
    (0..count)
        .map(|_| {
            let len = take(1)?[0] as usize;
            let key = core::str::from_utf8(take(len)?).ok().filter(|key| !key.is_empty())?;
            let version = u64::from_le_bytes(take(8)?.try_into().ok()?);
            let mib = u32::from_le_bytes(take(4)?.try_into().ok()?);
            let marks = take(1)?[0];
            let refused = u32::from_le_bytes(take(4)?.try_into().ok()?);
            let settings = u32::from_le_bytes(take(4)?.try_into().ok()?);
            let used = u32::from_le_bytes(take(4)?.try_into().ok()?);
            Some(ProgramNote {
                key: key.into(),
                version,
                mib,
                prepared: marks & PREPARED != 0,
                installed: marks & INSTALLED != 0,
                refused,
                no_window: marks & NO_WINDOW != 0,
                settings,
                used,
            })
        })
        .collect()
}
