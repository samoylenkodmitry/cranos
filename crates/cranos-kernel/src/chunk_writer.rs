//! Writes chunks of guest memory to the drive. The drive works on several requests at a time.
//!
//! The desktop core only sends the requests and takes the answers. A free processor copies the memory into
//! the buffers of the driver and computes the hashes, see [`crate::spare_work`]. `source` keeps the memory
//! until the last processor has left it, also when the writer ends early.
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::vm_snapshot::ChunkCheck;

use crate::chunk_reader::{CHUNK, CHECKED};
use crate::nvme::{OpenDisk, Piece, Stream, Ticket};
use crate::spare_work::{self, Work};
use crate::sync::SpinMutex;

/// So many parts have a buffer at one time. The loads can use the other buffers.
const OPEN: usize = 8;

type Result<T> = core::result::Result<T, &'static str>;

struct Part {
    place: u64,
    len: usize,
    chunk: usize,
    at: usize,
}

struct Shared<T> {
    /// Keeps the frames.
    _source: T,
    frames: Vec<u64>,
    hashes: SpinMutex<Vec<Option<[u8; 32]>>>,
    /// Parts with their data in a buffer of the driver.
    filled: SpinMutex<Vec<(Part, Piece)>>,
    /// The writer ended. The rest of the work has no use.
    left: AtomicBool,
}

impl<T: Send + Sync + 'static> Shared<T> {
    fn data(&self, chunk: usize, at: usize, len: usize) -> &[u8] {
        assert!(at + len <= CHUNK);
        // SAFETY: the source keeps the frame, and nobody writes into it.
        unsafe { core::slice::from_raw_parts((self.frames[chunk] as *const u8).add(at), len) }
    }

    fn hash(self: Arc<Self>, chunk: usize, at: usize, mut check: ChunkCheck) -> Option<Work> {
        if self.left.load(Ordering::Relaxed) {
            return None;
        }
        check.add(self.data(chunk, at, CHECKED));
        let at = at + CHECKED;
        if at < CHUNK {
            return Some(Work::new(move || self.hash(chunk, at, check)));
        }
        self.hashes.lock()[chunk] = Some(check.end());
        None
    }
}

/// Writes a list of chunks and gives their hashes.
pub struct ChunkWriter<T: Send + Sync + 'static> {
    shared: Arc<Shared<T>>,
    stream: Stream,
    piece: usize,
    /// The places of the chunks, in the order of the disk. The next one is the last one.
    chunks: Vec<Vec<(u64, usize)>>,
    /// The parts of the chunks that began. The next one is the last one.
    parts: Vec<Part>,
    running: Vec<(Ticket, usize)>,
    /// So many parts wait for a copy or for the drive, or the drive works on them.
    open: usize,
    /// So many bytes have an answer of the drive.
    written: usize,
}

impl<T: Send + Sync + 'static> Drop for ChunkWriter<T> {
    fn drop(&mut self) {
        self.shared.left.store(true, Ordering::Relaxed);
    }
}

impl<T: Send + Sync + 'static> ChunkWriter<T> {
    /// `frames` has one address for each chunk and `chunks` the places of each chunk on the disk.
    pub fn new(disk: OpenDisk, source: T, frames: Vec<u64>, mut chunks: Vec<Vec<(u64, usize)>>) -> Result<Self> {
        if frames.len() != chunks.len() || chunks.iter().any(|places| places.iter().map(|place| place.1).sum::<usize>() != CHUNK) {
            return Err("the chunks do not fit to their places");
        }
        chunks.reverse();
        let stream = Stream::new(disk);
        let piece = stream.piece()?;
        let hashes = SpinMutex::new(alloc::vec![None; frames.len()]);
        let filled = SpinMutex::new(Vec::new());
        let shared = Arc::new(Shared { _source: source, frames, hashes, filled, left: AtomicBool::new(false) });
        Ok(Self { shared, stream, piece, chunks, parts: Vec::new(), running: Vec::new(), open: 0, written: 0 })
    }

    /// The number of chunks that did not begin.
    pub fn left(&self) -> usize {
        self.chunks.len()
    }

    pub fn written(&self) -> usize {
        self.written
    }

    /// Works without a wait and begins no chunk after the first `end` ones. Returns true when the drive has
    /// answered all their writes. The data can still be in the cache of the drive, see [`Self::flush`].
    pub fn step(&mut self, end: usize, limit: u64) -> Result<bool> {
        let mut works = Vec::new();
        let mut index = 0;
        while let Some((ticket, len)) = self.running.get_mut(index) {
            match ticket.poll() {
                Some(answer) => {
                    answer?;
                    self.written += *len;
                    self.running.swap_remove(index);
                    self.open -= 1;
                }
                None => index += 1,
            }
        }
        loop {
            // A copy on another processor can end at any time, so the lock does not stay.
            let Some((part, piece)) = self.shared.filled.lock().pop() else { break };
            let Some(ticket) = self.stream.write(part.place, &piece, false)? else {
                self.shared.filled.lock().push((part, piece));
                break;
            };
            self.running.push((ticket, part.len));
        }
        while self.open < OPEN
            && let Some(part) = self.next_part(end, &mut works)
        {
            let Some(blank) = self.stream.blank()? else {
                self.parts.push(part);
                break;
            };
            self.open += 1;
            let shared = self.shared.clone();
            works.push(Work::new(move || {
                if !shared.left.load(Ordering::Relaxed) {
                    let piece = blank.fill(shared.data(part.chunk, part.at, part.len));
                    shared.filled.lock().push((part, piece));
                }
                None
            }));
        }
        spare_work::give(works);
        spare_work::help(limit);
        Ok(self.open == 0 && self.parts.is_empty() && self.began() >= end.min(self.shared.frames.len()))
    }

    fn began(&self) -> usize {
        self.shared.frames.len() - self.chunks.len()
    }

    fn next_part(&mut self, end: usize, works: &mut Vec<Work>) -> Option<Part> {
        if self.parts.is_empty() && self.began() < end {
            let chunk = self.began();
            let mut at = 0;
            for (mut place, mut len) in self.chunks.pop()? {
                while len > 0 {
                    let take = len.min(self.piece);
                    self.parts.push(Part { place, len: take, chunk, at });
                    (place, len, at) = (place + take as u64, len - take, at + take);
                }
            }
            self.parts.reverse();
            let shared = self.shared.clone();
            works.push(Work::new(move || shared.hash(chunk, 0, ChunkCheck::new())));
        }
        self.parts.pop()
    }

    /// Call it after a true answer of [`Self::step`].
    pub async fn flush(&mut self) -> Result<()> {
        self.stream.flush().await
    }

    /// The hashes of all chunks. `None`: a processor still works on them.
    pub fn hashes(&self) -> Option<Vec<[u8; 32]>> {
        self.shared.hashes.lock().iter().copied().collect()
    }

    /// The number of requests that the drive had at one time.
    pub fn most(&self) -> usize {
        self.stream.most()
    }
}
