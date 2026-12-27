//! Packs memory for the store and encrypts it when it has a key. Free processors do it, see
//! [`crate::spare_work`].
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::checkpoint;
use cranos_runtime::packed_chunk::{BLOCK, CHUNK, Packer};
use cranos_runtime::sealed::SaveKey;
use sha2::{Digest, Sha256};

use super::STEP_NS;
use crate::chunk_writer::Data;
use crate::cpu::now_nanos;
use crate::spare_work::{self, Work};
use crate::sync::SpinMutex;
use crate::vm_snapshot_host::LiveVmSnapshot;

// So many chunks are in work or wait for the drive at one time.
const WINDOW: usize = 12;

/// The parts of a copy with the length [`CHUNK`]. Nobody writes into them.
pub trait Memory: Send + Sync {
    fn chunks(&self) -> usize;
    /// `None`: the bytes of this part lie at many places in the RAM.
    fn chunk(&self, number: usize) -> Option<&[u8]>;
    /// Puts such a part together.
    fn collect(&self, _number: usize) -> Vec<u8> {
        Vec::new()
    }
}

/// A small record with zeros behind it.
pub struct Bytes(Vec<u8>);

impl Bytes {
    pub fn new(mut bytes: Vec<u8>) -> Self {
        bytes.resize(bytes.len().next_multiple_of(CHUNK).max(CHUNK), 0);
        Self(bytes)
    }

    pub fn mib(&self) -> u32 {
        (self.0.len() >> 20) as u32
    }
}

impl Memory for Bytes {
    fn chunks(&self) -> usize {
        self.0.len() / CHUNK
    }

    fn chunk(&self, number: usize) -> Option<&[u8]> {
        self.0.chunks_exact(CHUNK).nth(number)
    }
}

impl Memory for LiveVmSnapshot {
    fn chunks(&self) -> usize {
        self.chunk_frames.len()
    }

    fn chunk(&self, number: usize) -> Option<&[u8]> {
        // SAFETY: the snapshot keeps the frame, and nobody writes into it.
        Some(unsafe {
            core::slice::from_raw_parts(self.chunk_frames[number].1 as *const u8, CHUNK)
        })
    }
}

// One chunk for the disk.
pub(super) struct Packed {
    pub len: u32,
    pub sha256: [u8; 32],
    // `None`: the chunk goes to the disk as it is.
    own: Option<Vec<u8>>,
    memory: Arc<dyn Memory>,
    number: usize,
}

impl Data for Packed {
    fn bytes(&self) -> &[u8] {
        self.own
            .as_deref()
            .or_else(|| self.memory.chunk(self.number))
            .unwrap_or_default()
    }
}

struct Shared {
    memory: Arc<dyn Memory>,
    // Each chunk gets the number of its place, and no key gets two saves.
    key: Option<Arc<SaveKey>>,
    ready: SpinMutex<Vec<(usize, Packed)>>,
    // Only the lengths are of interest.
    measure: bool,
    left: AtomicBool,
}

impl Shared {
    fn raw<'a>(&'a self, number: usize, own: &'a Option<Vec<u8>>) -> &'a [u8] {
        own.as_deref()
            .or_else(|| self.memory.chunk(number))
            .unwrap_or_default()
    }

    fn begin(self: Arc<Self>, number: usize) -> Option<Work> {
        if self.left.load(Ordering::Relaxed) {
            return None;
        }
        let own = self
            .memory
            .chunk(number)
            .is_none()
            .then(|| self.memory.collect(number));
        Some(Work::new(move || self.pack(number, own, Packer::default())))
    }

    fn pack(
        self: Arc<Self>,
        number: usize,
        own: Option<Vec<u8>>,
        mut packer: Packer,
    ) -> Option<Work> {
        if self.left.load(Ordering::Relaxed) {
            return None;
        }
        if !packer.step(self.raw(number, &own)) {
            return Some(Work::new(move || self.pack(number, own, packer)));
        }
        let packed = packer.finish();
        if self.measure {
            self.end(number, packed, [0; 32]);
            return None;
        }
        let bytes = packed.or(own);
        let bytes = if self.key.is_some() {
            Some(bytes.unwrap_or_else(|| self.raw(number, &None).to_vec()))
        } else {
            bytes
        };
        Some(Work::new(move || {
            self.seal(number, bytes, 0, Sha256::new())
        }))
    }

    // Encrypts a part of the chunk and adds it to the hash.
    fn seal(
        self: Arc<Self>,
        number: usize,
        mut bytes: Option<Vec<u8>>,
        at: usize,
        mut hash: Sha256,
    ) -> Option<Work> {
        let all_len = self.raw(number, &bytes).len();
        let end = all_len.min(at + BLOCK);
        if let (Some(key), Some(bytes)) = (&self.key, &mut bytes) {
            key.crypt(number as u64, at, &mut bytes[at..end]);
        }
        hash.update(&self.raw(number, &bytes)[at..end]);
        if end < all_len {
            return Some(Work::new(move || self.seal(number, bytes, end, hash)));
        }
        self.end(number, bytes, hash.finalize().into());
        None
    }

    fn end(&self, number: usize, bytes: Option<Vec<u8>>, sha256: [u8; 32]) {
        let len = bytes.as_ref().map_or(CHUNK, Vec::len) as u32;
        let own = bytes.filter(|_| !self.measure);
        let packed = Packed {
            len,
            sha256,
            own,
            memory: Arc::clone(&self.memory),
            number,
        };
        let mut ready = self.ready.lock();
        if let Some((_, slot)) = ready.iter_mut().find(|(n, _)| *n == number) {
            *slot = packed;
        } else {
            ready.push((number, packed));
        }
    }
}

// Gives the packed chunks in their order.
pub(super) struct Chunks {
    shared: Arc<Shared>,
    given: usize,
    taken: usize,
}

impl Drop for Chunks {
    fn drop(&mut self) {
        self.shared.left.store(true, Ordering::Relaxed);
    }
}

impl Chunks {
    /// Finds only the lengths of the chunks on the disk.
    pub fn measure(memory: &Arc<dyn Memory>) -> Self {
        Self::start(memory, None, true)
    }

    /// Packs the chunks and encrypts them with `key`. A save does this once.
    pub fn new(memory: &Arc<dyn Memory>, key: Option<Arc<SaveKey>>) -> Self {
        Self::start(memory, key, false)
    }

    fn start(memory: &Arc<dyn Memory>, key: Option<Arc<SaveKey>>, measure: bool) -> Self {
        let (memory, ready) = (
            Arc::clone(memory),
            SpinMutex::new(Vec::with_capacity(WINDOW)),
        );
        let shared = Shared {
            memory,
            key,
            ready,
            measure,
            left: AtomicBool::new(false),
        };
        Self {
            shared: Arc::new(shared),
            given: 0,
            taken: 0,
        }
    }

    /// The next chunk, when it is ready. Free processors work on some chunks behind it.
    pub fn take(&mut self) -> Option<Packed> {
        let end = self.shared.memory.chunks().min(self.taken + WINDOW);
        if self.given < end {
            let mut batch = Vec::with_capacity(end - self.given);
            for number in self.given..end {
                let shared = Arc::clone(&self.shared);
                batch.push(Work::new(move || shared.begin(number)));
            }
            spare_work::give(batch);
            self.given = end;
        }
        let mut ready = self.shared.ready.lock();
        let pos = ready.iter().position(|(n, _)| *n == self.taken)?;
        let (_, packed) = ready.swap_remove(pos);
        self.taken += 1;
        Some(packed)
    }

    /// Waits for the next chunk. `None`: the caller has all of them.
    pub async fn next(&mut self) -> Option<Packed> {
        while self.taken < self.shared.memory.chunks() {
            if let Some(packed) = self.take() {
                return Some(packed);
            }
            spare_work::help(now_nanos() + STEP_NS);
            checkpoint().await;
        }
        None
    }
}
