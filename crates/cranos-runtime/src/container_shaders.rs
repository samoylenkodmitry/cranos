//! The compiled shaders of the containers, see `docs/venus-guest.md`.
//!
//! The graphics service keeps them in its memory for the next start of a container. CranOS takes them after the
//! end of a worker and stores the sets of all containers as one record beside the started systems. After a power-off
//! the first worker of a container gets its set back. Each worker also gets the sets from the clean starts of all its
//! programs. The service does not mix them with the files of the container. CranOS never reads the files in a set.
#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::num::NonZeroU64;

use crate::gpu_protocol::MAX_PAYLOAD;
use crate::win_snapshot::BinReader;

/// The name of the record in the store.
pub const RECORD: &str = "base:@shaders";
/// The service gives no larger set, see `protocol.h`.
pub const MOST_IN_SET: usize = 32 << 20;
/// All sets together. The set with the longest wait goes first.
pub const MOST_IN_ALL: usize = 64 << 20;

const HEAD: &[u8; 8] = b"CRNSHDR1";
/// The number of the container and the place of the bytes in its set.
const PLACE: usize = 16;
/// The size of the set before the bytes of an answer.
const SIZE: usize = 8;

const CLEAN: &str = "clean:";

/// Stands before each set from a clean start: a file without a name and without bytes, see `shader_files.h`.
const CLEAN_SET: [u8; 6] = [0; 6];

/// The name of the set from a clean start: CranOS started this version of the image by itself, with an empty home
/// and without the network. The set has nothing of a person, so each container with the program starts with it.
/// `program` is the key of the program in the catalog.
pub fn clean_name(program: &str, version: u64) -> String {
    format!("{CLEAN}{program}@{version:016x}")
}

/// The program of a set from a clean start.
pub fn clean_program(name: &str) -> Option<&str> {
    let (program, _) = name.strip_prefix(CLEAN)?.rsplit_once('@')?;
    Some(program)
}

/// The stored files for one start.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct StartFiles {
    /// The files that the container made itself.
    pub own: Option<Arc<[u8]>>,
    /// The names and the sets from the clean starts of its programs. The program that starts first is the first one.
    pub clean: Vec<(String, Arc<[u8]>)>,
}

/// The sets of all containers. The container that started last is at the end.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ShaderSets(Vec<(String, Arc<[u8]>)>);

impl ShaderSets {
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    fn place(&self, container: &str) -> Option<usize> {
        self.0.iter().position(|(name, _)| name == container)
    }

    pub fn has(&self, name: &str) -> bool {
        self.place(name).is_some()
    }

    /// The set for a start of the container.
    pub fn start(&mut self, container: &str) -> Option<Arc<[u8]>> {
        let at = self.place(container)?;
        self.0[at..].rotate_left(1);
        self.0.last().map(|(_, set)| Arc::clone(set))
    }

    /// The files for a start with the sets of these clean starts. The service takes at most [`MOST_IN_SET`] bytes.
    pub fn for_start(&mut self, container: Option<&str>, clean: &[String]) -> StartFiles {
        let own = container.and_then(|name| self.start(name));
        let mut left = MOST_IN_SET - own.as_ref().map_or(0, |set| set.len());
        let clean = clean.iter().filter_map(|name| {
            let set = self.start(name)?;
            left = left.checked_sub(CLEAN_SET.len() + set.len())?;
            Some((name.clone(), set))
        });
        StartFiles { clean: clean.collect(), own }
    }

    /// Takes the set after the end of a container. Returns true for another set than before.
    pub fn put(&mut self, container: &str, set: Vec<u8>) -> bool {
        // A container without a name is gone.
        if container.is_empty() || set.is_empty() || set.len() > MOST_IN_SET {
            return false;
        }
        // An update of the image makes the set from the old version useless.
        if let Some(program) = clean_program(container) {
            self.0.retain(|(name, _)| name == container || clean_program(name) != Some(program));
        }
        let old = self.place(container).map(|at| self.0.remove(at));
        let changed = old.as_ref().is_none_or(|(_, old)| old[..] != set[..]);
        self.0.push(old.filter(|_| !changed).unwrap_or_else(|| (container.into(), set.into())));
        let mut all: usize = self.0.iter().map(|(_, set)| set.len()).sum();
        let gone = self.0.iter().take_while(|(_, set)| {
            let goes = all > MOST_IN_ALL;
            all -= if goes { set.len() } else { 0 };
            goes
        });
        let gone = gone.count();
        self.0.drain(..gone);
        changed
    }

    /// Removes the containers that keep nothing. Returns true after a change.
    pub fn retain(&mut self, keeps: impl Fn(&str) -> bool) -> bool {
        let before = self.0.len();
        self.0.retain(|(name, _)| keeps(name));
        self.0.len() < before
    }

    /// Adds the sets of the record from the disk. A set from this power-on is newer.
    pub fn add_older(&mut self, mut older: Self) {
        older.0.retain(|(name, _)| self.place(name).is_none());
        older.0.append(&mut self.0);
        self.0 = older.0;
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let len: usize = self.0.iter().map(|(name, set)| 6 + name.len() + set.len()).sum();
        let mut bytes = Vec::with_capacity(HEAD.len() + 4 + len);
        bytes.extend_from_slice(HEAD);
        bytes.extend_from_slice(&(self.0.len() as u32).to_le_bytes());
        for (name, set) in &self.0 {
            bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
            bytes.extend_from_slice(&(set.len() as u32).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(set);
        }
        bytes
    }

    /// The sets from [`Self::to_bytes`]. More bytes can follow. `None`: another version of CranOS wrote it.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut reader = BinReader::new(bytes.strip_prefix(HEAD)?);
        let mut sets = Vec::new();
        for _ in 0..reader.take_u32().ok()? {
            let name = usize::from(reader.take_u16().ok()?);
            let len = reader.take_u32().ok()? as usize;
            let name = core::str::from_utf8(reader.take_slice(name).ok()?).ok()?;
            sets.push((name.into(), reader.take_slice(len).ok()?.into()));
        }
        Some(Self(sets))
    }
}

/// A set on its way from the service.
#[derive(Debug)]
struct Taking {
    container: NonZeroU64,
    seq: u64,
    set: Vec<u8>,
}

/// The way of the sets between CranOS and one run of the service. The service hands out one set at a time.
#[derive(Debug, Default)]
pub struct ShaderLink {
    /// The service has the newer files of these containers.
    known: Vec<NonZeroU64>,
    waiting: VecDeque<NonZeroU64>,
    taking: Option<Taking>,
    ready: VecDeque<(NonZeroU64, Vec<u8>)>,
}

impl ShaderLink {
    pub fn knows(&self, container: NonZeroU64) -> bool {
        self.known.contains(&container)
    }

    /// A worker of the container starts. Returns true when the service needs the stored set.
    pub fn opens(&mut self, container: NonZeroU64) -> bool {
        let is_new = !self.knows(container);
        if is_new {
            self.known.push(container);
        }
        is_new
    }

    /// The worker of the container ended.
    pub fn closed(&mut self, container: NonZeroU64) {
        if !self.waiting.contains(&container) {
            self.waiting.push_back(container);
        }
    }

    /// The next request: its number is `seq`, and it has these bytes.
    pub fn next_request(&mut self, seq: u64) -> Option<[u8; PLACE]> {
        if self.taking.is_some() {
            return None;
        }
        let container = self.waiting.pop_front()?;
        self.taking = Some(Taking { container, seq, set: Vec::new() });
        Some(place(container, 0))
    }

    /// Takes an answer. Returns the bytes of the request for the rest of the set, which has the number `next_seq`.
    /// `None` for the payload: the service refused. The set in the store then stays.
    pub fn answer(&mut self, seq: u64, payload: Option<&[u8]>, next_seq: u64) -> Option<[u8; PLACE]> {
        let mut taking = self.taking.take_if(|taking| taking.seq == seq)?;
        let (size, part) = payload?.split_first_chunk::<SIZE>()?;
        let size = usize::try_from(u64::from_le_bytes(*size)).ok()?;
        taking.set.extend_from_slice(part);
        if size > MOST_IN_SET || taking.set.len() > size || (part.is_empty() && size > 0) {
            return None;
        }
        let (container, len) = (taking.container, taking.set.len());
        if len == size {
            if size > 0 {
                self.ready.push_back((container, taking.set));
            }
            return None;
        }
        self.taking = Some(Taking { seq: next_seq, ..taking });
        Some(place(container, len))
    }

    /// A set that arrived.
    pub fn take_ready(&mut self) -> Option<(NonZeroU64, Vec<u8>)> {
        self.ready.pop_front()
    }

    /// The service still has to send a set.
    pub fn is_moving(&self) -> bool {
        self.taking.is_some() || !self.waiting.is_empty()
    }

    /// Nobody took all sets yet.
    pub fn is_busy(&self) -> bool {
        self.is_moving() || !self.ready.is_empty()
    }
}

fn place(container: impl Into<Option<NonZeroU64>>, at: usize) -> [u8; PLACE] {
    let mut bytes = [0; PLACE];
    let number = container.into().map_or(0, NonZeroU64::get);
    bytes[..8].copy_from_slice(&number.to_le_bytes());
    bytes[8..].copy_from_slice(&(at as u64).to_le_bytes());
    bytes
}

/// The messages that give the files to the service: the place and the bytes of each part. A temporary start has no
/// number. The service removes its files after its end. `is_new`: the service has no files of this container.
pub fn parts(
    container: Option<NonZeroU64>,
    files: &StartFiles,
    is_new: bool,
) -> impl Iterator<Item = ([u8; PLACE], &[u8])> {
    let own = files.own.as_deref().filter(|_| is_new);
    let clean = files.clean.iter().flat_map(|(_, set)| [&CLEAN_SET[..], set]);
    let mut at = 0;
    own.into_iter().chain(clean).flat_map(|piece| piece.chunks(MAX_PAYLOAD - PLACE)).map(move |bytes| {
        let place = place(container, at);
        at += bytes.len();
        (place, bytes)
    })
}
