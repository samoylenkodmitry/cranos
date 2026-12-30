use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::packed_chunk::{self, BLOCK};
use cranos_runtime::vm_snapshot::ChunkCheck;

use crate::nvme::Piece;
use crate::spare_work::{self, Work};

use super::memory::{Chunk, Memory, PooledPacked};
use super::types::{CHUNK, Segment, UNPACK_BATCH_BLOCKS, WORK_BATCH};

impl Memory {
    pub(super) fn copy_batch(
        self: Arc<Self>,
        segments: Vec<Segment>,
        answer: Piece,
    ) -> Option<Work> {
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
