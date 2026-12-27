//! What CranOS remembers about a program for its next preparation. The notes stand behind the entries
//! in the index of the store. An older CranOS ignores them there and drops them with its next write.

use alloc::string::String;
use alloc::vec::Vec;

const MAGIC: &[u8; 4] = b"NOTE";
const PREPARED: u8 = 1 << 0;
// The second way of the preparation has the mark between these two.
const INSTALLED: u8 = 1 << 2;
const HOLDS_CARD: u8 = 1 << 3;
const MAX_KEY: usize = 128;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProgramNote {
    pub key: String,
    /// The version of the program that `refused`, `holds_card` and `mib` mean.
    pub version: u64,
    /// The size of its last copy. 0: unknown.
    pub mib: u32,
    /// The entry in the store has the program before its first use. It holds nothing of a person.
    pub prepared: bool,
    /// The build of CranOS that could not keep this version. Another build tries again. 0: none.
    pub refused: u32,
    /// This version keeps its graphics card, so its copy needs a place in the graphics service.
    pub holds_card: bool,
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

    /// The last preparation of `version` tells whether it keeps its graphics card.
    pub fn set_holds_card(&mut self, version: u64, holds_card: bool) {
        if self.version != version {
            (self.version, self.refused) = (version, 0);
        }
        self.holds_card = holds_card;
    }

    pub fn needs_card_place(&self, version: u64) -> bool {
        self.holds_card && self.version == version
    }

    /// A person wants this program. CranOS can also find programs on a disk or read them from a list that
    /// somebody wrote. An installer or a launcher does harm by itself, so such a program never starts
    /// before a person opened it.
    pub fn is_wanted(&self) -> bool {
        self.installed || self.used > 0
    }

    fn bytes(&self) -> usize {
        bytes(self.key.len())
    }
}

/// The length of a note in the index.
pub const fn bytes(key_len: usize) -> usize {
    1 + key_len + 8 + 4 + 1 + 4 + 4 + 4
}

/// Changes the note of `key`, also a new one.
pub fn change(notes: &mut Vec<ProgramNote>, key: &str, change: impl FnOnce(&mut ProgramNote)) {
    if key.is_empty() || key.len() > MAX_KEY {
        return;
    }
    let at = notes
        .iter()
        .position(|note| note.key == key)
        .unwrap_or_else(|| {
            notes.push(ProgramNote {
                key: key.into(),
                ..ProgramNote::default()
            });
            notes.len() - 1
        });
    change(&mut notes[at]);
}

/// Makes `key` the last used program.
pub fn use_now(notes: &mut Vec<ProgramNote>, key: &str) {
    let newest = notes.iter().map(|note| note.used).max().unwrap_or(0);
    change(notes, key, |note| note.used = newest.saturating_add(1));
}

#[inline]
const fn note_sort_key(note: &ProgramNote) -> core::cmp::Reverse<(bool, u32, bool)> {
    core::cmp::Reverse((note.prepared, note.used, note.installed))
}

#[inline]
const fn note_packed_key(note: &ProgramNote, idx: usize) -> u64 {
    let prepared = if note.prepared { 0u64 } else { 1u64 };
    let used = (!note.used) as u64;
    let installed = if note.installed { 0u64 } else { 1u64 };
    (prepared << 49) | (used << 17) | (installed << 16) | (idx as u64 & 0xFFFF)
}

#[inline]
fn push_note_record(out: &mut Vec<u8>, note: &ProgramNote) {
    out.push(note.key.len() as u8);
    out.extend_from_slice(note.key.as_bytes());
    out.extend_from_slice(&note.version.to_le_bytes());
    out.extend_from_slice(&note.mib.to_le_bytes());
    out.push(
        if note.prepared { PREPARED } else { 0 }
            | if note.installed { INSTALLED } else { 0 }
            | if note.holds_card { HOLDS_CARD } else { 0 },
    );
    out.extend_from_slice(&note.refused.to_le_bytes());
    out.extend_from_slice(&note.settings.to_le_bytes());
    out.extend_from_slice(&note.used.to_le_bytes());
}

#[inline]
fn write_encoded<'a>(
    out: &mut Vec<u8>,
    total_bytes: usize,
    count: usize,
    notes: impl Iterator<Item = &'a ProgramNote>,
) {
    out.clear();
    if count == 0 {
        return;
    }
    out.reserve(total_bytes);
    out.extend_from_slice(MAGIC);
    out.push(count as u8);
    for note in notes {
        push_note_record(out, note);
    }
}

fn encode_small<const CAP: usize>(notes: &[ProgramNote], room: usize, out: &mut Vec<u8>) {
    let mut keys = [0u64; CAP];
    let slice = &mut keys[..notes.len()];
    for (i, (slot, note)) in slice.iter_mut().zip(notes.iter()).enumerate() {
        *slot = note_packed_key(note, i);
    }
    slice.sort_unstable();
    let limit = slice.len().min(u8::MAX as usize);
    let mut left = room.saturating_sub(MAGIC.len() + 1);
    let mut total_bytes = MAGIC.len() + 1;
    let mut kept_count = 0usize;
    for i in 0..limit {
        let packed = slice[i];
        let note_bytes = notes[(packed & 0xFFFF) as usize].bytes();
        if note_bytes <= left {
            left -= note_bytes;
            total_bytes += note_bytes;
            slice[kept_count] = packed;
            kept_count += 1;
        }
    }
    write_encoded(
        out,
        total_bytes,
        kept_count,
        slice[..kept_count]
            .iter()
            .map(|&packed| &notes[(packed & 0xFFFF) as usize]),
    );
}

/// Encodes the notes that fit into `room` bytes directly into `out`, reusing `out` capacity and
/// avoiding intermediate heap allocations for stores up to 256 notes.
pub fn encode_into(notes: &[ProgramNote], room: usize, out: &mut Vec<u8>) {
    if notes.len() <= 64 {
        encode_small::<64>(notes, room, out);
        return;
    }
    if notes.len() <= 256 {
        encode_small::<256>(notes, room, out);
        return;
    }

    let mut left = room.saturating_sub(MAGIC.len() + 1);
    let mut kept: Vec<&ProgramNote> = Vec::with_capacity(notes.len());
    for note in notes {
        kept.push(note);
    }
    kept.sort_by_key(|note| note_sort_key(note));
    kept.truncate(u8::MAX as usize);
    let mut total_bytes = MAGIC.len() + 1;
    kept.retain(|note| {
        let fits = note.bytes() <= left;
        if fits {
            left -= note.bytes();
            total_bytes += note.bytes();
        }
        fits
    });
    write_encoded(out, total_bytes, kept.len(), kept.into_iter());
}

/// Returns the notes that fit into `room` bytes. The programs that nobody used for the longest time go
/// first.
pub fn encode(notes: &[ProgramNote], room: usize) -> Vec<u8> {
    let mut out = Vec::new();
    encode_into(notes, room, &mut out);
    out
}

/// Decodes the notes at the start of `bytes` into `out`, reusing `out` and existing `key` string
/// buffers with zero steady-state allocations when already sized.
pub fn decode_into(bytes: &[u8], out: &mut Vec<ProgramNote>) {
    if !read_into(bytes, out) {
        out.clear();
    }
}

/// Reads the notes at the start of `bytes`. An index without notes gives an empty list.
pub fn decode(bytes: &[u8]) -> Vec<ProgramNote> {
    let mut out = Vec::new();
    decode_into(bytes, &mut out);
    out
}

fn take_slice<'a>(rest: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
    let (part, after) = rest.split_at_checked(len)?;
    *rest = after;
    Some(part)
}

fn take_u32(rest: &mut &[u8]) -> Option<u32> {
    Some(u32::from_le_bytes(take_slice(rest, 4)?.try_into().ok()?))
}

fn read_into(bytes: &[u8], out: &mut Vec<ProgramNote>) -> bool {
    let Some(mut rest) = bytes.strip_prefix(MAGIC.as_slice()) else {
        return false;
    };
    let Some(count_bytes) = take_slice(&mut rest, 1) else {
        return false;
    };
    let count = count_bytes[0] as usize;
    if out.len() < count {
        out.reserve(count - out.len());
    }
    for idx in 0..count {
        let Some(len_bytes) = take_slice(&mut rest, 1) else {
            return false;
        };
        let len = len_bytes[0] as usize;
        let Some(key_bytes) = take_slice(&mut rest, len) else {
            return false;
        };
        let Some(key) = core::str::from_utf8(key_bytes)
            .ok()
            .filter(|key| !key.is_empty())
        else {
            return false;
        };
        let Some(ver_bytes) = take_slice(&mut rest, 8) else {
            return false;
        };
        let Ok(ver_arr) = ver_bytes.try_into() else {
            return false;
        };
        let version = u64::from_le_bytes(ver_arr);
        let Some(mib) = take_u32(&mut rest) else {
            return false;
        };
        let Some(marks_bytes) = take_slice(&mut rest, 1) else {
            return false;
        };
        let marks = marks_bytes[0];
        let Some(refused) = take_u32(&mut rest) else {
            return false;
        };
        let Some(settings) = take_u32(&mut rest) else {
            return false;
        };
        let Some(used) = take_u32(&mut rest) else {
            return false;
        };
        let prepared = marks & PREPARED != 0;
        let installed = marks & INSTALLED != 0;
        let holds_card = marks & HOLDS_CARD != 0;
        if idx < out.len() {
            let slot = &mut out[idx];
            slot.key.clear();
            slot.key.push_str(key);
            slot.version = version;
            slot.mib = mib;
            slot.prepared = prepared;
            slot.installed = installed;
            slot.holds_card = holds_card;
            slot.refused = refused;
            slot.settings = settings;
            slot.used = used;
        } else {
            out.push(ProgramNote {
                key: key.into(),
                version,
                mib,
                prepared,
                installed,
                holds_card,
                refused,
                settings,
                used,
            });
        }
    }
    out.truncate(count);
    true
}
