//! The parts of an image that a program reads until its first picture.
//!
//! A program reads the same parts at each start, one small part after the other. CranOS keeps a list of them.
//! At the next start it asks the disk for large pieces before the program needs them.
//!
//! A list is only a hint. The data always comes from the open image, so an old or a wrong list costs some
//! reads and never gives wrong data.
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

/// CranOS asks for at most so many bytes at one time. The largest request of a guest has this size too.
pub const PIECE: u64 = 1 << 20;
const GAP: u64 = 32 << 10;
const MOST_PARTS: usize = 4096;
const MOST_BYTES: u64 = 1 << 30;
/// A computer with little free memory holds so many bytes at one time.
pub const LEAST_ROOM: usize = 64 << 20;
/// More room is of no use, because no list is longer.
pub const MOST_ROOM: usize = MOST_BYTES as usize;
const MOST_PROGRAMS: usize = 8;
/// So many pieces are on their way at one time by default.
const MOST_ASKED: usize = 4;
/// Upper bound on concurrent prefetch pieces for multi-queue NVMe drives.
pub const MAX_ASKED: usize = 16;

const AFTER_PICTURE_NS: u64 = 1_000_000_000;
const LONGEST_START_NS: u64 = 30_000_000_000;

/// The end of a start. `began` is the time of its first work, and `picture` is the time of its first picture.
pub fn end_of_start(began: u64, picture: Option<u64>) -> u64 {
    let longest = began.saturating_add(LONGEST_START_NS);
    picture.map_or(longest, |at| {
        at.saturating_add(AFTER_PICTURE_NS).min(longest)
    })
}

const TITLE: &str = "cranos start reads 1";

/// The number of a program in the lists of its image (FNV-1a).
pub fn key(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

/// The parts of one start in the order of their first use.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reads {
    parts: Vec<Range<u64>>,
    bytes: u64,
}

fn size(part: &Range<u64>) -> u64 {
    part.end - part.start
}

fn holds(part: &Range<u64>, other: &Range<u64>) -> bool {
    part.start <= other.start && other.end <= part.end
}

impl Reads {
    /// The program read `len` bytes at `at`. A part near an earlier one joins it.
    pub fn add(&mut self, at: u64, len: usize) {
        let Some(end) = at.checked_add(len as u64) else {
            return;
        };
        let mut new = at..end;
        if len == 0 || self.parts.iter().any(|part| holds(part, &new)) {
            return;
        }
        let mut place = None;
        let mut index = 0;
        while let Some(part) = self.parts.get(index) {
            let both = part.start.min(new.start)..part.end.max(new.end);
            let near = part.start <= new.end.saturating_add(GAP)
                && new.start <= part.end.saturating_add(GAP);
            if !near || size(&both) > PIECE {
                index += 1;
                continue;
            }
            self.bytes -= size(part);
            new = both;
            if place.is_none() {
                place = Some(index);
                index += 1;
            } else {
                self.parts.remove(index);
            }
        }
        if place.is_none() && self.parts.len() >= MOST_PARTS || self.bytes + size(&new) > MOST_BYTES
        {
            // The old part stays as it was.
            self.bytes += place.map_or(0, |place| size(&self.parts[place]));
            return;
        }
        self.bytes += size(&new);
        match place {
            Some(place) => self.parts[place] = new,
            None => self.parts.push(new),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    pub fn parts(&self) -> &[Range<u64>] {
        &self.parts
    }

    /// The number of bytes in all parts.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn missing_in(&self, other: &Self) -> u64 {
        let mut sorted = other.parts.clone();
        sorted.sort_unstable_by_key(|part| part.start);
        let covered = |part: &Range<u64>| {
            let mut at = part.start;
            let mut found = 0;
            let first = sorted.partition_point(|other| other.end <= part.start);
            for other in sorted[first..]
                .iter()
                .take_while(|other| other.start < part.end)
            {
                let from = other.start.max(at);
                let to = other.end.min(part.end);
                if to > from {
                    found += to - from;
                    at = to;
                }
            }
            found
        };
        self.parts
            .iter()
            .map(|part| size(part).saturating_sub(covered(part)))
            .sum()
    }

    /// A start that read almost the same parts as the list is no reason for a write to the disk.
    pub fn differs(&self, list: &Self) -> bool {
        self.missing_in(list) > (self.bytes / 32).max(256 << 10)
            || list.missing_in(self) > (list.bytes / 4).max(1 << 20)
    }
}

/// The lists of the programs of one image. The program of the last start is the last one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lists(Vec<(u64, Reads)>);

impl Lists {
    pub fn get(&self, program: u64) -> Option<&Reads> {
        self.0
            .iter()
            .find(|(key, _)| *key == program)
            .map(|(_, reads)| reads)
    }

    pub fn put(&mut self, program: u64, reads: Reads) {
        self.0.retain(|(key, _)| *key != program);
        if self.0.len() >= MOST_PROGRAMS {
            self.0.remove(0);
        }
        self.0.push((program, reads));
    }

    pub fn text(&self) -> String {
        let mut cap = TITLE.len() + 1;
        for (_, reads) in &self.0 {
            cap = cap
                .saturating_add(26)
                .saturating_add(reads.parts.len().saturating_mul(24));
        }
        let mut text = String::with_capacity(cap);
        text.push_str(TITLE);
        text.push('\n');
        for (program, reads) in &self.0 {
            text.push_str("program ");
            push_u64_hex(&mut text, *program);
            text.push('\n');
            for part in &reads.parts {
                push_u64_hex(&mut text, part.start);
                text.push(' ');
                push_u64_hex(&mut text, size(part));
                text.push('\n');
            }
        }
        text
    }

    /// `None`: another program or a broken disk wrote this file.
    pub fn from_text(text: &str) -> Option<Self> {
        let mut lines = text.strip_suffix('\n')?.split('\n');
        if lines.next()? != TITLE {
            return None;
        }
        let number = |text: &str| u64::from_str_radix(text, 16).ok();
        let mut lists = Self::default();
        for line in lines {
            let (first, second) = line.split_once(' ')?;
            if first == "program" {
                if lists.0.len() >= MOST_PROGRAMS {
                    return None;
                }
                lists.0.push((number(second)?, Reads::default()));
                continue;
            }
            let (start, len) = (number(first)?, number(second)?);
            let (_, reads) = lists.0.last_mut()?;
            reads.bytes = reads.bytes.checked_add(len)?;
            if len == 0
                || len > PIECE
                || reads.parts.len() >= MOST_PARTS
                || reads.bytes > MOST_BYTES
            {
                return None;
            }
            reads.parts.push(start..start.checked_add(len)?);
        }
        Some(lists)
    }
}

struct Held {
    at: u64,
    data: Arc<Vec<u8>>,
    unread: usize,
}

impl Held {
    fn end(&self) -> u64 {
        self.at + self.data.len() as u64
    }

    fn is_used(&self) -> bool {
        self.unread < self.data.len()
    }

    fn is_finished(&self) -> bool {
        self.is_used() && self.unread as u64 <= 2 * GAP
    }
}

/// The data of one read. It can lie in several pieces of the memory. Nobody copies it before the program gets it.
#[derive(Debug, Default)]
pub struct Bytes(Vec<(Arc<Vec<u8>>, Range<usize>)>);

impl Bytes {
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    pub fn len(&self) -> usize {
        self.0.iter().map(|(_, range)| range.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The data in its order.
    pub fn slices(&self) -> impl Iterator<Item = &[u8]> + Clone {
        self.0.iter().map(|(piece, range)| &piece[range.clone()])
    }
}

impl From<Vec<u8>> for Bytes {
    fn from(data: Vec<u8>) -> Self {
        let range = 0..data.len();
        Self(vec![(Arc::new(data), range)])
    }
}

impl PartialEq for Bytes {
    fn eq(&self, other: &Self) -> bool {
        self.slices().flatten().eq(other.slices().flatten())
    }
}

impl Eq for Bytes {}

/// The answer to a read of the program.
#[derive(Debug, PartialEq, Eq)]
pub enum Answer {
    Data(Bytes),
    /// The disk works on this part, or it is the next one.
    Soon,
    /// The program reads this part itself.
    None,
}

/// Reads the parts of a list before the program needs them.
#[derive(Default)]
pub struct Ahead {
    left: VecDeque<Range<u64>>,
    asked: VecDeque<Range<u64>>,
    is_wanted: bool,
    held: VecDeque<Held>,
    /// The bytes in the memory and the ones on their way.
    held_bytes: usize,
    /// The limit of `held_bytes`.
    room: usize,
    /// Maximum concurrent pieces in flight (`0` defaults to `MOST_ASKED`).
    most_asked: usize,
    given: (u32, u64),
}

impl Ahead {
    /// `len` is the length of the image. A part past its end belongs to an older image.
    pub fn new(list: &Reads, len: u64) -> Self {
        let mut left = VecDeque::with_capacity(list.parts.len());
        for part in &list.parts {
            if part.end <= len {
                left.push_back(part.clone());
            }
        }
        Self {
            left,
            room: LEAST_ROOM,
            most_asked: MOST_ASKED,
            ..Self::default()
        }
    }

    /// The computer has memory for more bytes. The pieces then stay until the program read them.
    pub fn with_room(self, bytes: usize) -> Self {
        Self {
            room: bytes.clamp(LEAST_ROOM, MOST_ROOM),
            ..self
        }
    }

    /// Sets how many pieces may be in flight concurrently, clamped to `1..=MAX_ASKED`.
    pub fn with_most_asked(self, count: usize) -> Self {
        Self {
            most_asked: count.clamp(1, MAX_ASKED),
            ..self
        }
    }

    /// The next piece for the disk: its place and its length. The caller calls [`Self::came`] with the answer.
    #[expect(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<(u64, usize)> {
        let limit = if self.most_asked == 0 {
            MOST_ASKED
        } else {
            self.most_asked
        };
        if self.asked.len() >= limit {
            return None;
        }
        let len = size(self.left.front()?) as usize;
        if !self.make_room(len) {
            return None;
        }
        self.is_wanted = false;
        let part = self.left.pop_front()?;
        let at = part.start;
        self.asked.push_back(part);
        self.held_bytes += len;
        Some((at, len))
    }

    fn make_room(&mut self, len: usize) -> bool {
        while self.held_bytes + len > self.room {
            let mut old = self.held.iter().position(Held::is_finished);
            if old.is_none() && self.is_wanted {
                old = self.held.iter().position(Held::is_used).or(Some(0));
            }
            let Some(old) = old.and_then(|index| self.held.remove(index)) else {
                return false;
            };
            self.held_bytes -= old.data.len();
        }
        true
    }

    /// The disk answered the piece at `at`. An error ends all reads of the list. The program then gets the
    /// error from its own read.
    pub fn came(&mut self, at: u64, data: Option<Vec<u8>>) {
        let index = self.asked.iter().position(|part| part.start == at);
        let Some(part) = index.and_then(|index| self.asked.remove(index)) else {
            return;
        };
        let Some(data) = data.filter(|data| data.len() as u64 == size(&part)) else {
            self.held_bytes -= size(&part) as usize;
            self.left.clear();
            return;
        };
        self.held.push_back(Held {
            at: part.start,
            unread: data.len(),
            data: Arc::new(data),
        });
    }

    /// The program reads `len` bytes at `at`. The bytes can lie in several pieces.
    pub fn read(&mut self, at: u64, len: usize) -> Answer {
        let Some(end) = at.checked_add(len as u64).filter(|&end| end != at) else {
            return Answer::None;
        };
        let mut found = Vec::new();
        let mut later = Vec::new();
        let mut is_here = true;
        let mut next = at;
        while next < end {
            if let Some(index) = self
                .held
                .iter()
                .position(|held| (held.at..held.end()).contains(&next))
            {
                let held = &self.held[index];
                let until = held.end().min(end);
                found.push((index, (next - held.at) as usize..(until - held.at) as usize));
                next = until;
                continue;
            }
            is_here = false;
            if let Some(part) = self.asked.iter().find(|part| part.contains(&next)) {
                next = part.end;
            } else if let Some(part) = self.left.iter().find(|part| part.contains(&next)) {
                later.push(part.start);
                next = part.end;
            } else {
                return Answer::None;
            }
        }
        if !is_here {
            // The program goes another way than the last time. Its parts are the next ones.
            for start in later.into_iter().rev() {
                let index = self.left.iter().position(|part| part.start == start);
                if let Some(part) = index.and_then(|index| self.left.remove(index)) {
                    self.left.push_front(part);
                    self.is_wanted = true;
                }
            }
            return Answer::Soon;
        }
        let data = found.into_iter().map(|(index, range)| {
            let held = &mut self.held[index];
            held.unread = held.unread.saturating_sub(range.len());
            (held.data.clone(), range)
        });
        let data = Bytes(data.collect());
        self.given = (self.given.0 + 1, self.given.1 + len as u64);
        let held_bytes = &mut self.held_bytes;
        self.held.retain(|held| {
            if held.unread == 0 {
                *held_bytes -= held.data.len();
            }
            held.unread != 0
        });
        Answer::Data(data)
    }

    /// No piece is left and none is on its way.
    pub fn is_done(&self) -> bool {
        self.left.is_empty() && self.asked.is_empty()
    }

    /// So many reads of the program got their data from the memory, with so many bytes.
    pub fn given(&self) -> (u32, u64) {
        self.given
    }
}

#[inline]
fn push_u64_hex(out: &mut String, mut val: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = HEX[(val & 0xF) as usize];
        val >>= 4;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}
