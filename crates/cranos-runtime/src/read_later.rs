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
use alloc::collections::{BTreeMap, BTreeSet};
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

#[derive(Debug, Default)]
pub struct Answers {
    // The blocks by their disk and number.
    disk: BTreeMap<(usize, u64), Result<Vec<u8>, Error>>,
    missing: BTreeSet<(usize, u64)>,
    // A request for these blocks and others failed. Each one gets its own request.
    alone: BTreeSet<(usize, u64)>,
    service: BTreeMap<Request, Result<VfsMessage, i16>>,
    open: Vec<Request>,
    bytes: usize,
}

impl Answers {
    /// Reads a range of a disk for the reader.
    pub fn read(&mut self, disk: usize, at: u64, out: &mut [u8]) -> Result<(), Error> {
        let mut missing = None;
        let mut done = 0;
        while done < out.len() {
            let at = at
                .checked_add(done as u64)
                .ok_or("no such place on a disk")?;
            let (number, skip) = (at / BLOCK as u64, (at % BLOCK as u64) as usize);
            let len = (BLOCK - skip).min(out.len() - done);
            match self.disk.get(&(disk, number)) {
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
        if self.bytes + (self.missing.len() + 1) * (BLOCK + EACH) > MAX_BYTES {
            return self.missing.contains(&(disk, number));
        }
        self.missing.insert((disk, number));
        true
    }

    /// Borrows a cached storage-service answer if present without cloning its payload.
    pub fn peek_service(&self, request: &Request) -> Option<Result<&VfsMessage, i16>> {
        self.service.get(request).map(|reply| match reply {
            Ok(msg) => Ok(msg),
            Err(status) => Err(*status),
        })
    }

    /// Borrows a cached storage-service answer or queues `request` once without cloning on hits.
    pub fn ask_ref(&mut self, request: &Request) -> Result<&VfsMessage, i16> {
        if !self.service.contains_key(request) {
            if self.bytes <= MAX_BYTES && !self.open.contains(request) {
                self.open.push(request.clone());
            }
            return Err(STATUS_EIO);
        }
        match self.service.get(request) {
            Some(Ok(reply)) => Ok(reply),
            Some(Err(status)) => Err(*status),
            None => Err(STATUS_EIO),
        }
    }

    /// Asks the storage service for the reader. The error is a status.
    pub fn ask(&mut self, request: Request) -> Result<VfsMessage, i16> {
        if let Some(reply) = self.service.get(&request) {
            return reply.clone();
        }
        if self.bytes <= MAX_BYTES && !self.open.contains(&request) {
            self.open.push(request);
        }
        Err(STATUS_EIO)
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
            let alone = has_alone && self.alone.contains(&block);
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
                self.alone
                    .extend((0..count).map(|index| (range.disk, first + index as u64)));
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
        self.service.insert(request, reply);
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
