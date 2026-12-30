use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::packed_chunk::BLOCK;
use cranos_runtime::sealed::SaveKey;

use crate::mem;
use crate::sync::SpinMutex;

use super::types::CHUNK;

pub(super) struct Chunk {
    pub(super) frame: u64,
    pub(super) hash: [u8; 32],
    pub(super) len: usize,
    pub(super) missing: AtomicUsize,
    // Populated once on the desktop core before submitting any NVMe read for this chunk when
    // `len < CHUNK`, written in parallel at disjoint `[dst_at..dst_at + len]` ranges by copy
    // workers, then moved out exclusively by the sole worker whose `missing` fetch_sub hits 0.
    pub(super) packed: UnsafeCell<Vec<u8>>,
}

// SAFETY: Access to `packed` is strictly phased: Core 0 initializes it once before any worker can
// observe a segment for that chunk; workers write only disjoint byte ranges and synchronize via
// `missing.fetch_sub(..., AcqRel)`; only the single worker that observes `missing == 0` takes the
// `Vec<u8>` out. Any unconsumed buffer is dropped only in `Memory::drop` after all workers exit.
unsafe impl Sync for Chunk {}

impl Chunk {
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn block(&self, number: usize) -> &mut [u8] {
        assert!((number + 1) * BLOCK <= CHUNK);
        // SAFETY: the frame has the size of a chunk.
        unsafe {
            core::slice::from_raw_parts_mut((self.frame as *mut u8).add(number * BLOCK), BLOCK)
        }
    }
}

pub(super) struct Memory {
    pub(super) id: SparseVmId,
    pub(super) chunks: Vec<Chunk>,
    pub(super) key: Option<Arc<SaveKey>>,
    pub(super) scratch_pool: SpinMutex<Vec<Vec<u8>>>,
    pub(super) checked: AtomicUsize,
    pub(super) wrong: AtomicBool,
    pub(super) left: AtomicBool,
    pub(super) kept: AtomicBool,
}

impl Drop for Memory {
    fn drop(&mut self) {
        if !*self.kept.get_mut() {
            let _ = mem::release_all_sparse_guest_frames(self.id);
        }
    }
}

pub(super) struct PooledPacked {
    pub(super) buf: Vec<u8>,
    pub(super) memory: Arc<Memory>,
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
    pub(super) fn is_useless(&self) -> bool {
        self.left.load(Ordering::Relaxed) || self.wrong.load(Ordering::Relaxed)
    }

    pub(super) fn prepare_packed(&self, chunk: usize) {
        let to = &self.chunks[chunk];
        if to.len >= CHUNK {
            return;
        }
        let mut buf = self
            .scratch_pool
            .lock()
            .pop()
            .unwrap_or_else(|| alloc::vec![0; CHUNK]);
        if buf.len() < CHUNK {
            buf.resize(CHUNK, 0);
        }
        // SAFETY: Called strictly once on Core 0 before any read targeting `chunk` is submitted.
        unsafe {
            *to.packed.get() = buf;
        }
    }
}
