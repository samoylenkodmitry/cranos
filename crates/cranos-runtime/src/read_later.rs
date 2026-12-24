//! Answers for a reader that must not wait for a disk.
//!
//! The readers of the file systems are plain functions. They ask a disk or the storage service and wait
//! for each answer. The desktop core has no time for that. It gives a reader these [`Answers`] and runs
//! it. A question without an answer returns an error to the reader and stays here. The caller gets the
//! missing answers in the background and runs the reader again from its start. The last run finds each
//! answer in the memory.
//!
//! A reader asks the same questions in each run. It changes nothing outside of its result.
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::storage_rpc::VfsMessage;
use crate::vfs_bridge::STATUS_EIO;

pub type Error = &'static str;

pub const NOT_HERE: Error = "the data is not in the memory yet";
pub const TOO_MUCH: Error = "too much data for one look at a disk";
/// All answers of one reader together.
const MAX_BYTES: usize = 64 * 1024 * 1024;
/// The memory of an answer without its data.
const EACH: usize = 128;

/// A range of a disk.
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
    disk: BTreeMap<Range, Result<Vec<u8>, Error>>,
    service: BTreeMap<Request, Result<VfsMessage, i16>>,
    open: Vec<Question>,
    bytes: usize,
}

impl Answers {
    /// Reads a range of a disk for the reader.
    pub fn read(&mut self, disk: usize, at: u64, out: &mut [u8]) -> Result<(), Error> {
        let range = Range { disk, at, len: out.len() };
        match self.disk.get(&range) {
            Some(Ok(data)) => out.copy_from_slice(data),
            Some(Err(why)) => return Err(why),
            None => return Err(if self.note(Question::Disk(range)) { NOT_HERE } else { TOO_MUCH }),
        }
        Ok(())
    }

    /// Asks the storage service for the reader. The error is a status.
    pub fn ask(&mut self, request: Request) -> Result<VfsMessage, i16> {
        if let Some(reply) = self.service.get(&request) {
            return reply.clone();
        }
        self.note(Question::Service(request));
        Err(STATUS_EIO)
    }

    fn note(&mut self, question: Question) -> bool {
        let len = if let Question::Disk(range) = &question { range.len } else { 0 };
        let fits = self.bytes.saturating_add(len) <= MAX_BYTES;
        if fits && !self.open.contains(&question) {
            self.open.push(question);
        }
        fits
    }

    /// Returns the questions of the last run that had no answer. The run counts only when there is none.
    pub fn take_open(&mut self) -> Vec<Question> {
        core::mem::take(&mut self.open)
    }

    pub fn put_disk(&mut self, range: Range, data: Result<Vec<u8>, Error>) {
        let data = data.and_then(|data| if data.len() == range.len { Ok(data) } else { Err("short read") });
        self.bytes += EACH + data.as_ref().map_or(0, Vec::len);
        self.disk.insert(range, data);
    }

    pub fn put_service(&mut self, request: Request, reply: Result<VfsMessage, i16>) {
        self.bytes += EACH + reply.as_ref().map_or(0, |reply| reply.payload.len());
        self.service.insert(request, reply);
    }
}
