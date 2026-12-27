//! Answers for a reader that must not wait for a disk.
//!
//! The readers of the file systems are plain functions. They ask a disk or the storage service and wait
//! for each answer. The desktop core has no time for that. It gives a reader these [`Answers`] and runs
//! it. A question without an answer returns an error to the reader and stays here. The caller gets the
//! missing answers in the background and runs the reader again from its start. The last run finds each
//! answer in the memory.
//!
//! The memory holds whole blocks. A folder with many files reads many small records next to each other. They
//! share a block, and blocks next to each other make one request.
//!
//! A reader asks the same questions in each run. It changes nothing outside of its result.
use alloc::string::String;
use alloc::vec::Vec;

use crate::storage_rpc::VfsMessage;
use crate::vfs_bridge::STATUS_EIO;

pub type Error = &'static str;

pub const NOT_HERE: Error = "the data is not in the memory yet";
pub const TOO_MUCH: Error = "too much data for one look at a disk";
// All answers of one reader together.
const MAX_BYTES: usize = 64 * 1024 * 1024;
// The memory of an answer without its data.
const EACH: usize = 128;
pub const BLOCK: usize = 4096;
// The longest request for blocks next to each other.
const LONGEST: usize = 64 * BLOCK;

/// A range of a disk with whole blocks. The disk can end inside of its last block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Range {
    pub disk: usize,
    pub at: u64,
    pub len: usize,
}

/// A request to the storage service that changes nothing.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Request {
    pub vol: String,
    pub op: u16,
    pub arg0: u64,
    pub arg1: u32,
    pub aux0: u32,
    pub aux1: u32,
    pub payload: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Question {
    Disk(Range),
    Service(Request),
}

#[derive(Debug)]
struct DiskSlot {
    key: (usize, u64),
    value: Result<Vec<u8>, Error>,
}

#[derive(Debug, Default)]
struct FlatDiskCache {
    len: usize,
    slots: Vec<Option<DiskSlot>>,
}

impl FlatDiskCache {
    #[inline]
    fn hash_key(key: (usize, u64)) -> usize {
        let mut h = (key.0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ key.1;
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        (h ^ (h >> 31)) as usize
    }

    #[inline]
    fn get(&self, key: (usize, u64)) -> Option<&Result<Vec<u8>, Error>> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = Self::hash_key(key) & mask;
        loop {
            match &self.slots[idx] {
                Some(slot) if slot.key == key => return Some(&slot.value),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    fn grow(&mut self, min_cap: usize) {
        let new_cap = min_cap.max(32).next_power_of_two();
        let mut new_slots: Vec<Option<DiskSlot>> = Vec::with_capacity(new_cap);
        new_slots.resize_with(new_cap, || None);
        let mask = new_cap - 1;
        for slot in self.slots.drain(..).flatten() {
            let mut idx = Self::hash_key(slot.key) & mask;
            while new_slots[idx].is_some() {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = Some(slot);
        }
        self.slots = new_slots;
    }

    fn insert(&mut self, key: (usize, u64), value: Result<Vec<u8>, Error>) {
        let cap = self.slots.len();
        if cap == 0 || (self.len + 1) * 2 > cap {
            self.grow(cap.saturating_mul(2).max(32));
        }
        let mask = self.slots.len() - 1;
        let mut idx = Self::hash_key(key) & mask;
        loop {
            match &mut self.slots[idx] {
                Some(slot) if slot.key == key => {
                    slot.value = value;
                    return;
                }
                Some(_) => idx = (idx + 1) & mask,
                None => {
                    self.slots[idx] = Some(DiskSlot { key, value });
                    self.len += 1;
                    return;
                }
            }
        }
    }
}

#[derive(Debug, Default)]
pub struct Answers {
    // The blocks by their disk and number in a dense O(1) open-addressed table.
    disk: FlatDiskCache,
    // Sorted unique `(disk, block_num)` pending reads; sequential reads append in O(1).
    missing: Vec<(usize, u64)>,
    // Sorted unique blocks whose coalesced read failed and must be fetched individually.
    alone: Vec<(usize, u64)>,
    // Sorted cached storage-service answers.
    service: Vec<(Request, Result<VfsMessage, i16>)>,
    open: Vec<Request>,
    bytes: usize,
    failures: usize,
}

impl Answers {
    /// The number of errors that readers got. The result of a reader is complete when this number did not
    /// grow. A reader can keep going after an error, so its result does not show one.
    pub fn failures(&self) -> usize {
        self.failures
    }

    /// Reads a range of a disk for the reader.
    pub fn read(&mut self, disk: usize, at: u64, out: &mut [u8]) -> Result<(), Error> {
        let result = self.read_known(disk, at, out);
        self.failures += usize::from(result.is_err());
        result
    }

    fn read_known(&mut self, disk: usize, at: u64, out: &mut [u8]) -> Result<(), Error> {
        let mut missing = None;
        let mut done = 0;
        while done < out.len() {
            let at = at
                .checked_add(done as u64)
                .ok_or("no such place on a disk")?;
            let (number, skip) = (at / BLOCK as u64, (at % BLOCK as u64) as usize);
            let len = (BLOCK - skip).min(out.len() - done);
            match self.disk.get((disk, number)) {
                Some(Ok(data)) => {
                    let data = data
                        .get(skip..skip + len)
                        .ok_or("the disk ends before this place")?;
                    out[done..done + len].copy_from_slice(data);
                }
                Some(Err(why)) => return Err(why),
                None => {
                    if !self.note(disk, number) {
                        return Err(TOO_MUCH);
                    }
                    missing = Some(NOT_HERE);
                }
            }
            done += len;
        }
        missing.map_or(Ok(()), Err)
    }

    fn note(&mut self, disk: usize, number: u64) -> bool {
        let key = (disk, number);
        if self.missing.last() == Some(&key) {
            return true;
        }
        let append_tail = self.missing.last().is_none_or(|&last| last < key);
        if self.bytes + (self.missing.len() + 1) * (BLOCK + EACH) > MAX_BYTES {
            return !append_tail && self.missing.binary_search(&key).is_ok();
        }
        if append_tail {
            self.missing.push(key);
        } else if let Err(pos) = self.missing.binary_search(&key) {
            self.missing.insert(pos, key);
        }
        true
    }

    /// Borrows a cached storage-service answer if present without cloning its payload.
    pub fn peek_service(&self, request: &Request) -> Option<Result<&VfsMessage, i16>> {
        let pos = self
            .service
            .binary_search_by(|(k, _)| k.cmp(request))
            .ok()?;
        Some(match &self.service[pos].1 {
            Ok(msg) => Ok(msg),
            Err(status) => Err(*status),
        })
    }

    /// Borrows a cached storage-service answer or queues `request` once without cloning on hits.
    pub fn ask_ref(&mut self, request: &Request) -> Result<&VfsMessage, i16> {
        let Ok(pos) = self.service.binary_search_by(|(k, _)| k.cmp(request)) else {
            if self.bytes <= MAX_BYTES && !self.open.contains(request) {
                self.open.push(request.clone());
            }
            self.failures += 1;
            return Err(STATUS_EIO);
        };
        match &self.service[pos].1 {
            Ok(reply) => Ok(reply),
            Err(status) => {
                self.failures += 1;
                Err(*status)
            }
        }
    }

    /// Asks the storage service for the reader. The error is a status.
    pub fn ask(&mut self, request: Request) -> Result<VfsMessage, i16> {
        self.ask_ref(&request).cloned()
    }

    /// Populates `out` (after clearing it) with the open disk and service questions, reusing `out`.
    pub fn take_open_into(&mut self, out: &mut Vec<Question>) {
        out.clear();
        if self.missing.is_empty() && self.open.is_empty() {
            return;
        }
        let mut joins = false;
        let has_alone = !self.alone.is_empty();
        for &block in &self.missing {
            let (disk, at) = (block.0, block.1 * BLOCK as u64);
            let alone = has_alone && self.alone.binary_search(&block).is_ok();
            match out.last_mut() {
                Some(Question::Disk(last))
                    if joins
                        && !alone
                        && last.disk == disk
                        && last.at + last.len as u64 == at
                        && last.len < LONGEST =>
                {
                    last.len += BLOCK;
                }
                _ => out.push(Question::Disk(Range {
                    disk,
                    at,
                    len: BLOCK,
                })),
            }
            joins = !alone;
        }
        self.missing.clear();
        out.extend(self.open.drain(..).map(Question::Service));
    }

    /// Returns the questions of the last run that had no answer. The run counts only when there is none.
    pub fn take_open(&mut self) -> Vec<Question> {
        let mut out = Vec::new();
        self.take_open_into(&mut out);
        out
    }

    /// Takes the data of a request. It is shorter than the range only at the end of the disk.
    pub fn put_disk(&mut self, range: Range, data: Result<Vec<u8>, Error>) {
        let first = range.at / BLOCK as u64;
        let count = range.len.div_ceil(BLOCK);
        match data {
            Ok(mut data) => {
                if count == 0 {
                    return;
                }
                if count == 1 {
                    if data.len() > BLOCK {
                        data.truncate(BLOCK);
                    }
                    self.put_block((range.disk, first), Ok(data));
                    return;
                }
                for index in 0..count {
                    let start = (index * BLOCK).min(data.len());
                    let slice = data[start..(start + BLOCK).min(data.len())].to_vec();
                    self.put_block((range.disk, first + index as u64), Ok(slice));
                }
            }
            // One bad place must not hide the good ones next to it.
            Err(_) if range.len > BLOCK => {
                self.alone.reserve(count);
                for index in 0..count {
                    self.alone.push((range.disk, first + index as u64));
                }
                self.alone.sort_unstable();
                self.alone.dedup();
            }
            Err(why) => {
                for index in 0..count {
                    self.put_block((range.disk, first + index as u64), Err(why));
                }
            }
        }
    }

    fn put_block(&mut self, block: (usize, u64), data: Result<Vec<u8>, Error>) {
        self.bytes += EACH + data.as_ref().map_or(0, Vec::len);
        self.disk.insert(block, data);
    }

    pub fn put_service(&mut self, request: Request, reply: Result<VfsMessage, i16>) {
        self.bytes += EACH + reply.as_ref().map_or(0, |reply| reply.payload.len());
        match self.service.binary_search_by(|(k, _)| k.cmp(&request)) {
            Ok(pos) => self.service[pos].1 = reply,
            Err(pos) => self.service.insert(pos, (request, reply)),
        }
    }
}

/// What earlier looks found in files, each with a mark of the content. A changed file has another mark.
pub struct Kept<M, T> {
    found: Vec<(String, M, T)>,
}

impl<M: PartialEq, T> Kept<M, T> {
    /// The file with the longest wait since its last look goes first.
    pub const MOST: usize = 64;

    pub const fn new() -> Self {
        Self { found: Vec::new() }
    }

    pub fn get(&mut self, path: &str, mark: &M) -> Option<&T> {
        let index = self.found.iter().position(|(known, content, _)| known == path && content == mark)?;
        self.found[index..].rotate_left(1);
        self.found.last().map(|(_, _, found)| found)
    }

    pub fn put(&mut self, path: &str, mark: M, found: T) {
        self.found.retain(|(known, _, _)| known != path);
        if self.found.len() == Self::MOST {
            self.found.remove(0);
        }
        self.found.push((String::from(path), mark, found));
    }

    pub fn clear(&mut self) {
        self.found.clear();
    }
}

impl<M: PartialEq, T> Default for Kept<M, T> {
    fn default() -> Self {
        Self::new()
    }
}

/// A whole file that comes from a disk in parts.
pub struct Parts {
    pub bytes: Vec<u8>,
    size: usize,
    part: usize,
}

impl Parts {
    const LONGEST: usize = 512 * 1024;

    pub fn new(size: u64, limit: usize) -> Result<Self, &'static str> {
        let size = usize::try_from(size)
            .ok()
            .filter(|size| *size <= limit)
            .ok_or("the file is too large")?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| "not enough memory for the file")?;
        Ok(Self {
            bytes,
            size,
            part: 0,
        })
    }

    /// The place of the next part in the file and its buffer. `None`: the file is complete.
    pub fn next_part(&mut self) -> Option<(u64, &mut [u8])> {
        let start = self.bytes.len();
        self.part = (self.size - start).min(Self::LONGEST);
        self.bytes.resize(start + self.part, 0);
        (self.part > 0).then(|| (start as u64, &mut self.bytes[start..]))
    }

    /// Takes the length of the last read.
    pub fn took(&self, read: usize) -> Result<(), &'static str> {
        if read == self.part {
            Ok(())
        } else {
            Err("the file is shorter than its size")
        }
    }
}
