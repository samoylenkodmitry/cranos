//! Reads chunks of guest memory from the drive. The drive works on several requests at a time.
//!
//! The desktop core only sends the requests and takes the answers. Adjacent contiguous chunk slices are
//! coalesced up to one NVMe bulk piece (`512 KiB`) so compressed snapshots issue full-size transfers
//! instead of short tail reads at every chunk boundary. A free processor copies an answer into
//! the memory of the guest, checks each chunk, decrypts it when the copy has a key, and unpacks it, see
//! [`crate::spare_work`]. Packed chunks reuse a bounded pool of scratch buffers without per-chunk locks
//! or repeated zero-fill. A reader that ends early drops its part. The memory goes back after the last
//! processor has left it, so no other guest gets it before.
//! The owner of the chunks knows their places on the disk and keeps them in its own file.
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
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
// Bound how many chunks a single coalesced NVMe transfer may span so the oldest incomplete chunk
// always satisfies `batch.max_chunk < checked + WAITING` without stalling.
const MAX_BATCH_CHUNK_SPAN: usize = WAITING / 2;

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
    // Populated once on the desktop core before submitting any NVMe read for this chunk when
    // `len < CHUNK`, written in parallel at disjoint `[dst_at..dst_at + len]` ranges by copy
    // workers, then moved out exclusively by the sole worker whose `missing` fetch_sub hits 0.
    packed: UnsafeCell<Vec<u8>>,
}

// SAFETY: Access to `packed` is strictly phased: Core 0 initializes it once before any worker can
// observe a segment for that chunk; workers write only disjoint byte ranges and synchronize via
// `missing.fetch_sub(..., AcqRel)`; only the single worker that observes `missing == 0` takes the
// `Vec<u8>` out. Any unconsumed buffer is dropped only in `Memory::drop` after all workers exit.
unsafe impl Sync for Chunk {}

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
    scratch_pool: SpinMutex<Vec<Vec<u8>>>,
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

struct PooledPacked {
    buf: Vec<u8>,
    memory: Arc<Memory>,
}

impl Drop for PooledPacked {
    fn drop(&mut self) {
        if self.buf.capacity() >= CHUNK && !self.memory.is_useless() {
            let buf = core::mem::take(&mut self.buf);
            self.memory.scratch_pool.lock().push(buf);
        }
    }
}

impl Memory {
    fn is_useless(&self) -> bool {
        self.left.load(Ordering::Relaxed) || self.wrong.load(Ordering::Relaxed)
    }

    fn prepare_packed(&self, chunk: usize) {
        let to = &self.chunks[chunk];
        if to.len >= CHUNK {
            return;
        }
        let mut buf = self.scratch_pool.lock().pop().unwrap_or_else(|| {
            let mut v = Vec::new();
            v.resize(CHUNK, 0);
            v
        });
        if buf.len() < CHUNK {
            buf.resize(CHUNK, 0);
        }
        // SAFETY: Called strictly once on Core 0 before any read targeting `chunk` is submitted.
        unsafe {
            *to.packed.get() = buf;
        }
    }

    fn copy_batch(self: Arc<Self>, segments: Vec<Segment>, answer: Piece) -> Option<Work> {
        if self.is_useless() {
            return None;
        }
        let bytes = answer.bytes();
        let mut ready: Vec<(usize, PooledPacked)> = Vec::new();
        for seg in segments {
            let src = &bytes[seg.src_at..seg.src_at + seg.len];
            let to = &self.chunks[seg.chunk];
            assert!(seg.dst_at + seg.len <= to.len && to.len <= CHUNK);
            if to.len < CHUNK {
                // SAFETY: `to.packed` holds a `CHUNK`-byte buffer prepared before any segment of
                // this chunk was submitted, and segments target disjoint `[dst_at..dst_at + len]`
                // byte ranges within `0..to.len`.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        (*to.packed.get()).as_mut_ptr().add(seg.dst_at),
                        seg.len,
                    );
                }
            } else {
                // SAFETY: the frame has the size of a chunk and belongs to `self`. No other answer
                // writes to this range.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        (to.frame as *mut u8).add(seg.dst_at),
                        seg.len,
                    );
                }
            }
            let missing = to.missing.fetch_sub(seg.len, Ordering::AcqRel) - seg.len;
            if missing == 0 {
                // SAFETY: `fetch_sub(..., AcqRel)` synchronizes all prior segment writes to this
                // chunk, and only the single worker observing `missing == 0` takes `to.packed`.
                let buf = if to.len < CHUNK {
                    unsafe { core::mem::take(&mut *to.packed.get()) }
                } else {
                    Vec::new()
                };
                ready.push((
                    seg.chunk,
                    PooledPacked {
                        buf,
                        memory: self.clone(),
                    },
                ));
            }
        }
        // The driver gets its buffer back here.
        drop(answer);
        let mut iter = ready.into_iter();
        let (first_chunk, first_packed) = iter.next()?;
        let mut extra = Vec::new();
        for (chunk, packed) in iter {
            let mem = self.clone();
            extra.push(Work::new(move || {
                mem.check(chunk, packed, 0, ChunkCheck::new())
            }));
        }
        if !extra.is_empty() {
            spare_work::give(extra);
        }
        Some(Work::new(move || {
            self.check(first_chunk, first_packed, 0, ChunkCheck::new())
        }))
    }

    fn check(
        self: Arc<Self>,
        chunk: usize,
        packed: PooledPacked,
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
        if packed.buf.is_empty() {
            // SAFETY: all bytes of the frame are there, and nobody writes to it before the end of the load.
            check.add(unsafe {
                core::slice::from_raw_parts((*frame as *const u8).add(at), end - at)
            });
        } else {
            check.add(&packed.buf[at..end]);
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

    fn decrypt(self: Arc<Self>, chunk: usize, mut packed: PooledPacked, at: usize) -> Option<Work> {
        if self.is_useless() {
            return None;
        }
        let end = self.chunks[chunk].len.min(at + WORK_BATCH);
        if packed.buf.is_empty() {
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
            key.crypt(chunk as u64, at, &mut packed.buf[at..end]);
        }
        if end < self.chunks[chunk].len {
            return Some(Work::new(move || self.decrypt(chunk, packed, end)));
        }
        self.after_check(chunk, packed)
    }

    fn after_check(self: Arc<Self>, chunk: usize, packed: PooledPacked) -> Option<Work> {
        if packed.buf.is_empty() {
            self.checked.fetch_add(1, Ordering::Release);
            return None;
        }
        Some(Work::new(move || self.unpack(chunk, packed, 0)))
    }

    fn unpack(self: Arc<Self>, chunk: usize, packed: PooledPacked, number: usize) -> Option<Work> {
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
        let stored = &packed.buf[..self.chunks[chunk].len];
        if packed_chunk::unpack_range(stored, number, count, raw).is_err() {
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

#[derive(Clone, Copy)]
struct Segment {
    src_at: usize,
    len: usize,
    chunk: usize,
    dst_at: usize,
}

struct ReadBatch {
    place: u64,
    len: usize,
    min_chunk: usize,
    max_chunk: usize,
    segments: Vec<Segment>,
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
    prepared: Vec<bool>,
    left: Vec<ReadBatch>,
    running: Vec<(Ticket, Vec<Segment>)>,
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
        let mut left: Vec<ReadBatch> = Vec::with_capacity(part_cap);
        let mut memory = Memory {
            id: mem::next_sparse_vm_id(),
            chunks: Vec::with_capacity(chunks.len()),
            key,
            scratch_pool: SpinMutex::new(Vec::new()),
            checked: AtomicUsize::new(0),
            wrong: AtomicBool::new(false),
            left: AtomicBool::new(false),
            kept: AtomicBool::new(false),
        };
        for (chunk, ChunkPlaces { places, sha256 }) in chunks.iter().enumerate() {
            let mut at = 0;
            for &(mut place, mut len) in places {
                while len > 0 {
                    if let Some(last) = left.last_mut()
                        && last.place.checked_add(last.len as u64) == Some(place)
                        && last.len < piece
                        && chunk - last.min_chunk < MAX_BATCH_CHUNK_SPAN
                    {
                        let take = len.min(piece - last.len);
                        last.segments.push(Segment {
                            src_at: last.len,
                            len: take,
                            chunk,
                            dst_at: at,
                        });
                        last.len += take;
                        last.max_chunk = chunk;
                        (place, len, at) = (place + take as u64, len - take, at + take);
                    } else {
                        let take = len.min(piece);
                        let mut segments = Vec::with_capacity(1);
                        segments.push(Segment {
                            src_at: 0,
                            len: take,
                            chunk,
                            dst_at: at,
                        });
                        left.push(ReadBatch {
                            place,
                            len: take,
                            min_chunk: chunk,
                            max_chunk: chunk,
                            segments,
                        });
                        (place, len, at) = (place + take as u64, len - take, at + take);
                    }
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
                packed: UnsafeCell::new(Vec::new()),
            });
        }
        left.reverse();
        let running_cap = WAITING.min(left.len());
        let chunk_count = memory.chunks.len();
        Ok(Self {
            memory: Arc::new(memory),
            stream,
            prepared: alloc::vec![false; chunk_count],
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
        while let Some((ticket, _)) = self.running.get_mut(index) {
            let Some(answer) = ticket.poll() else {
                index += 1;
                continue;
            };
            let answer = answer.map_err(|_| Fault::Read)?;
            let (_, segments) = self.running.swap_remove(index);
            let memory = self.memory.clone();
            if works.is_empty() {
                works.reserve(self.running.len().saturating_sub(index).saturating_add(1));
            }
            works.push(Work::new(move || memory.copy_batch(segments, answer)));
        }
        if !works.is_empty() {
            spare_work::give(works);
        }
        Ok(())
    }

    fn send(&mut self, urgent: bool) -> Result<(), Fault> {
        let checked = self.memory.checked.load(Ordering::Relaxed);
        while let Some(batch) = self
            .left
            .pop_if(|batch| batch.max_chunk < checked + WAITING)
        {
            for seg in &batch.segments {
                if !self.prepared[seg.chunk] {
                    self.prepared[seg.chunk] = true;
                    self.memory.prepare_packed(seg.chunk);
                }
            }
            match self
                .stream
                .read(batch.place, batch.len, urgent)
                .map_err(|_| Fault::Read)?
            {
                Some(ticket) => self.running.push((ticket, batch.segments)),
                None => {
                    self.left.push(batch);
                    break;
                }
            }
        }
        Ok(())
    }
}
