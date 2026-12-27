//! Writes blocks of saved memory to the drive. The drive works on several requests at a time.
//!
//! The desktop core only sends the requests and takes the answers. A free processor copies a block into the
//! buffers of the driver, see [`crate::spare_work`]. The writer keeps the block until its last copy.
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::nvme::{OpenDisk, Piece, Stream, Ticket};
use crate::spare_work::{self, Work};
use crate::sync::SpinMutex;
use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    chunk_writer_next_take, count_chunk_parts, validate_chunk_places_fit,
};

const OPEN: usize = 8;

type Result<T> = core::result::Result<T, &'static str>;

/// The data of one block. It does not change.
pub trait Data: Send + Sync + 'static {
    fn bytes(&self) -> &[u8];
}

struct Part<T> {
    place: u64,
    len: usize,
    block: Arc<T>,
    at: usize,
}

struct Shared {
    filled: SpinMutex<Vec<(u64, Piece)>>,
    has_filled: AtomicBool,
    left: AtomicBool,
}

pub struct ChunkWriter<T: Data> {
    shared: Arc<Shared>,
    stream: Stream,
    piece: usize,
    parts: VecDeque<Part<T>>,
    running: Vec<Ticket>,
    open: usize,
}

impl<T: Data> Drop for ChunkWriter<T> {
    fn drop(&mut self) {
        self.shared.left.store(true, Ordering::Relaxed);
    }
}

impl<T: Data> ChunkWriter<T> {
    pub fn new(disk: OpenDisk) -> Result<Self> {
        let stream = Stream::new(disk);
        let piece = stream.piece()?;
        let shared = Arc::new(Shared {
            filled: SpinMutex::new(Vec::new()),
            has_filled: AtomicBool::new(false),
            left: AtomicBool::new(false),
        });
        Ok(Self {
            shared,
            stream,
            piece,
            parts: VecDeque::new(),
            running: Vec::new(),
            open: 0,
        })
    }

    /// Returns false while enough blocks wait. More of them would only fill the RAM.
    pub fn wants_more(&self) -> bool {
        self.parts.len() < OPEN
    }

    /// Takes a block for these places on the disk.
    pub fn add(&mut self, places: Vec<(u64, usize)>, block: T) -> Result<()> {
        validate_chunk_places_fit(&places, block.bytes().len())?;
        self.parts.reserve(count_chunk_parts(&places, self.piece));
        let block = Arc::new(block);
        let mut at = 0;
        for (mut place, mut len) in places {
            while len > 0 {
                let take = chunk_writer_next_take(len, self.piece);
                self.parts.push_back(Part {
                    place,
                    len: take,
                    block: Arc::clone(&block),
                    at,
                });
                (place, len, at) = (place + take as u64, len - take, at + take);
            }
        }
        Ok(())
    }

    /// Works without a wait. Returns true when the drive has answered the writes of all blocks. The data can
    /// still be in the cache of the drive, see [`Self::flush`].
    pub fn step(&mut self) -> Result<bool> {
        let mut index = 0;
        while let Some(ticket) = self.running.get_mut(index) {
            let Some(answer) = ticket.poll() else {
                index += 1;
                continue;
            };
            answer?;
            self.running.swap_remove(index);
            self.open -= 1;
        }
        while self.shared.has_filled.load(Ordering::Acquire) {
            // A copy on another processor can end at any time, so the lock does not stay.
            let next = {
                let mut filled = self.shared.filled.lock();
                let next = filled.pop();
                if filled.is_empty() {
                    self.shared.has_filled.store(false, Ordering::Release);
                }
                next
            };
            let Some((place, piece)) = next else { break };
            let Some(ticket) = self.stream.write(place, &piece, false)? else {
                let mut filled = self.shared.filled.lock();
                filled.push((place, piece));
                self.shared.has_filled.store(true, Ordering::Release);
                break;
            };
            self.running.push(ticket);
        }
        let max_new = OPEN.saturating_sub(self.open).min(self.parts.len());
        let mut works = Vec::with_capacity(max_new);
        while self.open < OPEN && !self.parts.is_empty() {
            let Some(blank) = self.stream.blank()? else {
                break;
            };
            let Some(Part {
                place,
                len,
                block,
                at,
            }) = self.parts.pop_front()
            else {
                break;
            };
            self.open += 1;
            let shared = Arc::clone(&self.shared);
            works.push(Work::new(move || {
                if !shared.left.load(Ordering::Relaxed) {
                    let piece = blank.fill(&block.bytes()[at..at + len]);
                    let mut filled = shared.filled.lock();
                    filled.push((place, piece));
                    shared.has_filled.store(true, Ordering::Release);
                }
                None
            }));
        }
        if !works.is_empty() {
            spare_work::give(works);
        }
        Ok(self.open == 0 && self.parts.is_empty())
    }

    /// Brings the blocks to the disk. Call it after a true answer of [`Self::step`].
    pub async fn flush(&mut self) -> Result<()> {
        self.stream.flush().await
    }

    /// The number of requests that the drive had at one time.
    pub fn most(&self) -> usize {
        self.stream.most()
    }
}
