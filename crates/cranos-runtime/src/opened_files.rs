//! The files that a person opened in each program. A program finds them again after its next start,
//! for reading only.
//!
//! The list belongs to CranOS. No program can read or change it.

use alloc::{format, string::String, vec::Vec};
use core::fmt::Write;

/// The name of the list on the boot volume.
pub const STORE_FILE_NAME: &str = "OPENLIST.DAT";
/// A program keeps this many files.
pub const MAX_FILES: usize = 50;
/// A program keeps a file for 30 days after its last open.
pub const KEEP_SECONDS: u64 = 30 * DAY_SECONDS;
const DAY_SECONDS: u64 = 24 * 60 * 60;
/// The list on the disk has at most this size. The oldest files leave first.
pub const MAX_BYTES: usize = 256 << 10;

const HEADER: &str = "cranos opened files 1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenedFile {
    /// The number that the format gave to the volume. See `FsProbe::volume_id`.
    pub volume: Vec<u8>,
    /// The path on the volume. It starts with "/".
    pub path: String,
    /// The mark of the file itself. A new file with the old name has another mark.
    pub mark: Vec<u8>,
    /// The number in the address of the file in a guest.
    pub number: u64,
    /// The time of the last open in seconds of Unix time.
    pub opened_at: u64,
}

impl OpenedFile {
    /// Without these parts nobody can find the same file again.
    fn is_complete(&self) -> bool {
        !self.volume.is_empty()
            && !self.mark.is_empty()
            && self.path.starts_with('/')
            && !self.path.contains(char::is_control)
    }

    fn is_fresh(&self, now: u64) -> bool {
        now.saturating_sub(self.opened_at) <= KEEP_SECONDS
    }
}

/// The newest file is the first one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpenedFiles(Vec<(String, OpenedFile)>);

impl OpenedFiles {
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Reads the list. It skips a damaged line. A list from a newer version gives an empty one.
    pub fn decode(bytes: &[u8]) -> Self {
        let text = core::str::from_utf8(bytes).unwrap_or("");
        let mut lines = text.lines();
        if lines.next() != Some(HEADER) {
            return Self::new();
        }
        Self(lines.filter_map(read_line).collect())
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = format!("{HEADER}\n");
        for (program, file) in &self.0 {
            let volume = hex(&file.volume);
            let line = format!(
                "{}\t{}\t{volume}\t{}\t{program}\t{}\n",
                file.opened_at,
                file.number,
                hex(&file.mark),
                file.path
            );
            if out.len() + line.len() > MAX_BYTES {
                break;
            }
            out.push_str(&line);
        }
        out.into_bytes()
    }

    /// The person opened this file in this program. Returns `true` when the list must go to the disk.
    /// A second open on the same day only changes the order, and that can wait for the next change.
    pub fn opened(&mut self, program: &str, file: OpenedFile) -> bool {
        if !file.is_complete() || program.is_empty() || program.contains(char::is_control) {
            return false;
        }
        let now = file.opened_at;
        let is_same = |old: &OpenedFile| {
            old.number == file.number || (old.volume == file.volume && old.path == file.path)
        };
        let known = self.0.iter().any(|(owner, old)| {
            let same_day = old.opened_at <= now && now - old.opened_at < DAY_SECONDS;
            owner == program && same_day && *old == OpenedFile { opened_at: old.opened_at, ..file.clone() }
        });
        self.0.retain(|(owner, old)| old.is_fresh(now) && !(owner == program && is_same(old)));
        self.0.insert(0, (program.into(), file));
        let mut count = 0;
        self.0.retain(|(owner, _)| {
            count += usize::from(owner == program);
            owner != program || count <= MAX_FILES
        });
        !known
    }

    /// The program saved the file through a new one, so the file has a new mark.
    pub fn saved(&mut self, program: &str, number: u64, mark: Vec<u8>) -> bool {
        let found = self.0.iter_mut().find(|(owner, file)| owner == program && file.number == number);
        let Some((_, file)) = found else { return false };
        !mark.is_empty() && core::mem::replace(&mut file.mark, mark) != file.mark
    }

    /// The files of a program that it can still read, the newest first.
    pub fn of<'a>(&'a self, program: &str, now: u64) -> impl Iterator<Item = &'a OpenedFile> {
        self.0.iter().filter(move |(owner, file)| owner == program && file.is_fresh(now)).map(|(_, file)| file)
    }

    /// The programs that have files.
    pub fn programs(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for (owner, _) in &self.0 {
            if !out.contains(&owner.as_str()) {
                out.push(owner);
            }
        }
        out
    }

    /// The file with this number in its address. `programs` run in the guest that asks.
    pub fn find(&self, programs: &[String], number: u64, now: u64) -> Option<&OpenedFile> {
        let mut files = self.0.iter().filter(|(owner, _)| programs.contains(owner)).map(|(_, file)| file);
        files.find(|file| file.number == number && file.is_fresh(now))
    }

    /// The person takes this file away from the program. Returns `true` when the list changed.
    pub fn forget(&mut self, program: &str, number: u64) -> bool {
        self.keep(|owner, file| owner != program || file.number != number)
    }

    /// The person removed this program. Returns `true` when the list changed.
    pub fn remove_program(&mut self, program: &str) -> bool {
        self.keep(|owner, _| owner != program)
    }

    /// The key of a program changed. The part after the first "+" names settings, for example the
    /// graphics. Another program in the same place gets no file of the old one.
    pub fn rename_program(&mut self, old: &str, new: &str) -> bool {
        let changed = self.keep(|owner, _| owner != new);
        if old.split('+').next() != new.split('+').next() {
            return self.remove_program(old) | changed;
        }
        let files = self.0.iter_mut().filter(|(owner, _)| owner == old);
        files.map(|(owner, _)| *owner = new.into()).count() > 0 || changed
    }

    fn keep(&mut self, stays: impl Fn(&str, &OpenedFile) -> bool) -> bool {
        let before = self.0.len();
        self.0.retain(|(owner, file)| stays(owner, file));
        self.0.len() != before
    }
}

fn read_line(line: &str) -> Option<(String, OpenedFile)> {
    let mut parts = line.splitn(6, '\t');
    let opened_at = parts.next()?.parse().ok()?;
    let number = parts.next()?.parse().ok()?;
    let volume = from_hex(parts.next()?)?;
    let mark = from_hex(parts.next()?)?;
    let program = parts.next()?;
    let file = OpenedFile { volume, path: parts.next()?.into(), mark, number, opened_at };
    (file.is_complete() && !program.is_empty()).then(|| (program.into(), file))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::new();
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn from_hex(text: &str) -> Option<Vec<u8>> {
    if !text.is_ascii() || text.len() % 2 != 0 {
        return None;
    }
    (0..text.len()).step_by(2).map(|at| u8::from_str_radix(&text[at..at + 2], 16).ok()).collect()
}
