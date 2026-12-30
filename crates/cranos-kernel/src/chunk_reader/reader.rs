use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::kernel_policy_tail_hotpath::total_chunk_parts;
use cranos_runtime::sealed::SaveKey;

use crate::mem;
use crate::nvme::{OpenDisk, Stream, Ticket};
use crate::spare_work::{self, Work};
use crate::sync::SpinMutex;

use super::memory::{Chunk, Memory};
use super::types::{CHUNK, ChunkPlaces, Fault, MAX_BATCH_CHUNK_SPAN, ReadBatch, Segment, WAITING};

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
                        let segments = alloc::vec![Segment {
                            src_at: 0,
                            len: take,
                            chunk,
                            dst_at: at,
                        }];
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
