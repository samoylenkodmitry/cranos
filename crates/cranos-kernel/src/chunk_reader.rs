//! Reads chunks of guest memory from the drive. The drive works on several requests at a time.
//!
//! The desktop core only sends the requests and takes the answers. A free processor copies an answer into
//! the memory of the guest, checks each chunk, decrypts it when the copy has a key, and unpacks it, see
//! [`crate::spare_work`]. A reader that ends early drops its part. The memory goes back after the last processor has left it, so no other guest gets it before.
//! The owner of the chunks knows their places on the disk and keeps them in its own file.
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::kernel_policy_tail_hotpath::total_chunk_parts;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::packed_chunk::{self, BLOCK};
use cranos_runtime::sealed::SaveKey;
use cranos_runtime::vm_snapshot::ChunkCheck;

use crate::mem;
use crate::nvme::{OpenDisk, Piece, Stream, Ticket};
use crate::spare_work::{self, Work};
use crate::sync::SpinMutex;

pub const CHUNK: usize = PAGE_2M as usize;
const WORK_BATCH: usize = 4 * BLOCK;
const UNPACK_BATCH_BLOCKS: usize = 4;
const WAITING: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The guest cannot use this memory, or the RAM has no place for it.
    Refused,
    Read,
    Hash,
}

struct Chunk {
    frame: u64,
    hash: [u8; 32],
    len: usize,
    missing: AtomicUsize,
    packed: SpinMutex<Vec<u8>>,
}

impl Chunk {
    #[allow(clippy::mut_from_ref)]
    unsafe fn block(&self, number: usize) -> &mut [u8] {
        assert!((number + 1) * BLOCK <= CHUNK);
        // SAFETY: the frame has the size of a chunk.
        unsafe {
            core::slice::from_raw_parts_mut((self.frame as *mut u8).add(number * BLOCK), BLOCK)
        }
    }
}

struct Memory {
    id: SparseVmId,
    chunks: Vec<Chunk>,
    key: Option<Arc<SaveKey>>,
    checked: AtomicUsize,
    wrong: AtomicBool,
    left: AtomicBool,
    kept: AtomicBool,
}

impl Drop for Memory {
    fn drop(&mut self) {
        if !*self.kept.get_mut() {
            let _ = mem::release_all_sparse_guest_frames(self.id);
        }
    }
}

impl Memory {
    fn is_useless(&self) -> bool {
        self.left.load(Ordering::Relaxed) || self.wrong.load(Ordering::Relaxed)
    }

    fn copy(self: Arc<Self>, chunk: usize, at: usize, answer: Piece) -> Option<Work> {
        if self.is_useless() {
            return None;
        }
        let bytes = answer.bytes();
        let to = &self.chunks[chunk];
        assert!(at + bytes.len() <= to.len && to.len <= CHUNK);
        if to.len < CHUNK && bytes.len() == to.len {
            let packed = bytes.to_vec();
            let missing = to.missing.fetch_sub(bytes.len(), Ordering::AcqRel) - bytes.len();
            // The driver gets its buffer back here.
            drop(answer);
            debug_assert_eq!(missing, 0);
            return Some(Work::new(move || {
                self.check(chunk, packed, 0, ChunkCheck::new())
            }));
        }
        if to.len < CHUNK {
            let mut packed = to.packed.lock();
            if packed.is_empty() {
                packed.resize(to.len, 0);
            }
            packed[at..][..bytes.len()].copy_from_slice(bytes);
        } else {
            // SAFETY: the frame has the size of a chunk and belongs to `self`. No other answer has this part.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    (to.frame as *mut u8).add(at),
                    bytes.len(),
                )
            };
        }
        let missing = to.missing.fetch_sub(bytes.len(), Ordering::AcqRel) - bytes.len();
        // The driver gets its buffer back here.
        drop(answer);
        let packed = (missing == 0).then(|| core::mem::take(&mut *to.packed.lock()))?;
        Some(Work::new(move || {
            self.check(chunk, packed, 0, ChunkCheck::new())
        }))
    }

    fn check(
        self: Arc<Self>,
        chunk: usize,
        packed: Vec<u8>,
        at: usize,
        mut check: ChunkCheck,
    ) -> Option<Work> {
        if self.is_useless() {
            return None;
        }
        let Chunk {
            frame, hash, len, ..
        } = &self.chunks[chunk];
        let end = (*len).min(at + WORK_BATCH);
        if packed.is_empty() {
            // SAFETY: all bytes of the frame are there, and nobody writes to it before the end of the load.
            check.add(unsafe {
                core::slice::from_raw_parts((*frame as *const u8).add(at), end - at)
            });
        } else {
            check.add(&packed[at..end]);
        }
        if end < *len {
            return Some(Work::new(move || self.check(chunk, packed, end, check)));
        }
        if !check.ends_with(hash) {
            self.wrong.store(true, Ordering::Release);
            return None;
        }
        if self.key.is_some() {
            return Some(Work::new(move || self.decrypt(chunk, packed, 0)));
        }
        self.after_check(chunk, packed)
    }

    fn decrypt(self: Arc<Self>, chunk: usize, mut packed: Vec<u8>, at: usize) -> Option<Work> {
        if self.is_useless() {
            return None;
        }
        let end = self.chunks[chunk].len.min(at + WORK_BATCH);
        if packed.is_empty() {
            let first_block = at / BLOCK;
            let blocks = (end - at).div_ceil(BLOCK);
            for b in 0..blocks {
                let block_at = (first_block + b) * BLOCK;
                let block_len = (end - block_at).min(BLOCK);
                // SAFETY: only this work writes into this block of the frame before load completion.
                let bytes = unsafe { &mut self.chunks[chunk].block(first_block + b)[..block_len] };
                if let Some(key) = &self.key {
                    key.crypt(chunk as u64, block_at, bytes);
                }
            }
        } else if let Some(key) = &self.key {
            key.crypt(chunk as u64, at, &mut packed[at..end]);
        }
        if end < self.chunks[chunk].len {
            return Some(Work::new(move || self.decrypt(chunk, packed, end)));
        }
        self.after_check(chunk, packed)
    }

    fn after_check(self: Arc<Self>, chunk: usize, packed: Vec<u8>) -> Option<Work> {
        if packed.is_empty() {
            self.checked.fetch_add(1, Ordering::Release);
            return None;
        }
        Some(Work::new(move || self.unpack(chunk, packed, 0)))
    }

    fn unpack(self: Arc<Self>, chunk: usize, packed: Vec<u8>, number: usize) -> Option<Work> {
        if self.is_useless() {
            return None;
        }
        let total_blocks = CHUNK / BLOCK;
        let count = UNPACK_BATCH_BLOCKS.min(total_blocks - number);
        // SAFETY: only this work writes into blocks `number..number + count` of this frame.
        let raw = unsafe {
            core::slice::from_raw_parts_mut(
                (self.chunks[chunk].frame as *mut u8).add(number * BLOCK),
                count * BLOCK,
            )
        };
        if packed_chunk::unpack_range(&packed, number, count, raw).is_err() {
            self.wrong.store(true, Ordering::Release);
        } else if number + count == total_blocks {
            self.checked.fetch_add(1, Ordering::Release);
        } else {
            return Some(Work::new(move || {
                self.unpack(chunk, packed, number + count)
            }));
        }
        None
    }
}

struct Part {
    place: u64,
    len: usize,
    chunk: usize,
    at: usize,
}

/// The places of one chunk on the disk with their lengths, and the hash of its data there. A chunk that is
/// shorter than [`CHUNK`] there is packed.
pub struct ChunkPlaces {
    pub places: Vec<(u64, usize)>,
    pub sha256: [u8; 32],
}

/// Reads a list of chunks into new memory for a guest.
pub struct ChunkReader {
    memory: Arc<Memory>,
    stream: Stream,
    left: Vec<Part>,
    running: Vec<(Ticket, Part)>,
}

impl Drop for ChunkReader {
    fn drop(&mut self) {
        self.memory.left.store(true, Ordering::Relaxed);
    }
}

impl ChunkReader {
    /// `key`: the key of an encrypted copy.
    pub fn new(
        disk: OpenDisk,
        chunks: &[ChunkPlaces],
        key: Option<Arc<SaveKey>>,
    ) -> Result<Self, Fault> {
        let stream = Stream::new(disk);
        let piece = stream.piece().map_err(|_| Fault::Read)?;
        let part_cap = total_chunk_parts(
            chunks
                .iter()
                .flat_map(|c| c.places.iter().map(|&(_, len)| len)),
            piece,
        );
        let mut left = Vec::with_capacity(part_cap);
        let mut memory = Memory {
            id: mem::next_sparse_vm_id(),
            chunks: Vec::with_capacity(chunks.len()),
            key,
            checked: AtomicUsize::new(0),
            wrong: AtomicBool::new(false),
            left: AtomicBool::new(false),
            kept: AtomicBool::new(false),
        };
        for (chunk, ChunkPlaces { places, sha256 }) in chunks.iter().enumerate() {
            let mut at = 0;
            for &(mut place, mut len) in places {
                while len > 0 {
                    let take = len.min(piece);
                    left.push(Part {
                        place,
                        len: take,
                        chunk,
                        at,
                    });
                    (place, len, at) = (place + take as u64, len - take, at + take);
                }
            }
            let frame = (1..=CHUNK)
                .contains(&at)
                .then(|| mem::alloc_sparse_guest_frame(memory.id))
                .flatten();
            let frame = frame.ok_or(Fault::Refused)?;
            memory.chunks.push(Chunk {
                frame,
                hash: *sha256,
                len: at,
                missing: AtomicUsize::new(at),
                packed: SpinMutex::new(Vec::new()),
            });
        }
        left.reverse();
        let running_cap = WAITING.min(left.len());
        Ok(Self {
            memory: Arc::new(memory),
            stream,
            left,
            running: Vec::with_capacity(running_cap),
        })
    }

    /// Works without a wait. Returns true when each chunk is there and has the right hash. A person waits for
    /// an `urgent` reader. The other ones leave the drive to its other users. The desktop core works on the
    /// data until `limit` when no other processor is free.
    pub fn step(&mut self, urgent: bool, limit: u64) -> Result<bool, Fault> {
        self.take_answers()?;
        self.send(urgent)?;
        spare_work::help(limit);
        if self.memory.wrong.load(Ordering::Acquire) {
            return Err(Fault::Hash);
        }
        Ok(self.memory.checked.load(Ordering::Acquire) == self.memory.chunks.len())
    }

    /// The new owner of the memory and its frames in the order of the chunks. Call it after the last step.
    pub fn keep(self) -> (SparseVmId, Vec<u64>) {
        assert_eq!(
            self.memory.checked.load(Ordering::Acquire),
            self.memory.chunks.len(),
            "unchecked memory"
        );
        self.memory.kept.store(true, Ordering::Release);
        let mut frames = Vec::with_capacity(self.memory.chunks.len());
        for chunk in &self.memory.chunks {
            frames.push(chunk.frame);
        }
        (self.memory.id, frames)
    }

    /// The number of requests that the drive had at one time.
    pub fn most(&self) -> usize {
        self.stream.most()
    }

    /// The chunks that are ready and all chunks.
    pub fn count(&self) -> (usize, usize) {
        (
            self.memory.checked.load(Ordering::Relaxed),
            self.memory.chunks.len(),
        )
    }

    fn take_answers(&mut self) -> Result<(), Fault> {
        let mut index = 0usize;
        let mut works = Vec::new();
        while let Some((ticket, part)) = self.running.get_mut(index) {
            let Some(answer) = ticket.poll() else {
                index += 1;
                continue;
            };
            let answer = answer.map_err(|_| Fault::Read)?;
            let (memory, chunk, at) = (self.memory.clone(), part.chunk, part.at);
            if works.is_empty() {
                works.reserve(self.running.len().saturating_sub(index));
            }
            works.push(Work::new(move || memory.copy(chunk, at, answer)));
            self.running.swap_remove(index);
        }
        if !works.is_empty() {
            spare_work::give(works);
        }
        Ok(())
    }

    fn send(&mut self, urgent: bool) -> Result<(), Fault> {
        let checked = self.memory.checked.load(Ordering::Relaxed);
        while let Some(part) = self.left.pop_if(|part| part.chunk < checked + WAITING) {
            match self
                .stream
                .read(part.place, part.len, urgent)
                .map_err(|_| Fault::Read)?
            {
                Some(ticket) => self.running.push((ticket, part)),
                None => {
                    self.left.push(part);
                    break;
                }
            }
        }
        Ok(())
    }
}
