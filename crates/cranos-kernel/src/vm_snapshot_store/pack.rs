//! Packs memory for the store and encrypts it when it has a key. Free processors do it, see
//! [`crate::spare_work`].
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cranos_runtime::checkpoint;
use cranos_runtime::packed_chunk::{BLOCK, CHUNK, Packer, SECTOR};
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
        self.0
            .as_chunks::<CHUNK>()
            .0
            .get(number)
            .map(<[u8; CHUNK]>::as_slice)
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

// Outcome of measuring one 2 MiB chunk on the exact-size fallback path so the subsequent write
// pass reuses compression results instead of packing every chunk a second time.
pub(super) enum MeasuredChunk {
    Zero,
    Raw,
    RawOwned(Vec<u8>),
    Packed(Vec<u8>),
    Repack(u32),
}

impl MeasuredChunk {
    pub(super) fn len(&self) -> u32 {
        match self {
            Self::Zero => SECTOR as u32,
            Self::Raw | Self::RawOwned(_) => CHUNK as u32,
            Self::Packed(bytes) => bytes.len() as u32,
            Self::Repack(len) => *len,
        }
    }
}

struct Shared {
    memory: Arc<dyn Memory>,
    // Each chunk gets the number of its place, and no key gets two saves.
    key: Option<Arc<SaveKey>>,
    ready: SpinMutex<Vec<(usize, Packed)>>,
    ready_measured: SpinMutex<Vec<(usize, MeasuredChunk)>>,
    packers: SpinMutex<Vec<Packer>>,
    cache_budget: usize,
    cached_bytes: AtomicUsize,
    // Only the lengths (plus optional bounded packed cache) are of interest.
    measure: bool,
    left: AtomicBool,
}

impl Shared {
    fn raw<'a>(&'a self, number: usize, own: &'a Option<Vec<u8>>) -> &'a [u8] {
        own.as_deref()
            .or_else(|| self.memory.chunk(number))
            .unwrap_or_default()
    }

    fn take_packer(&self) -> Packer {
        self.packers.lock().pop().unwrap_or_default()
    }

    fn return_packer(&self, packer: Packer) {
        let mut pool = self.packers.lock();
        if pool.len() < WINDOW {
            pool.push(packer);
        }
    }

    fn try_reserve_cache(&self, bytes: usize) -> bool {
        if bytes == 0 || bytes > self.cache_budget {
            return false;
        }
        let mut cur = self.cached_bytes.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return false;
            };
            if next > self.cache_budget {
                return false;
            }
            match self.cached_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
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
        let packer = self.take_packer();
        Some(Work::new(move || self.pack(number, own, packer)))
    }

    fn begin_measured(self: Arc<Self>, number: usize, measured: MeasuredChunk) -> Option<Work> {
        if self.left.load(Ordering::Relaxed) {
            return None;
        }
        let bytes = match measured {
            MeasuredChunk::Zero => Some(vec![0u8; SECTOR]),
            MeasuredChunk::Packed(buf) | MeasuredChunk::RawOwned(buf) => Some(buf),
            MeasuredChunk::Raw => {
                let own = self
                    .memory
                    .chunk(number)
                    .is_none()
                    .then(|| self.memory.collect(number));
                if self.key.is_some() {
                    Some(own.unwrap_or_else(|| self.raw(number, &None).to_vec()))
                } else {
                    own
                }
            }
            MeasuredChunk::Repack(_) => return self.begin(number),
        };
        Some(Work::new(move || {
            self.seal(number, bytes, 0, Sha256::new())
        }))
    }

    fn pack(
        self: Arc<Self>,
        number: usize,
        own: Option<Vec<u8>>,
        mut packer: Packer,
    ) -> Option<Work> {
        if self.left.load(Ordering::Relaxed) {
            self.return_packer(packer);
            return None;
        }
        if !packer.step(self.raw(number, &own)) {
            return Some(Work::new(move || self.pack(number, own, packer)));
        }
        let packed = packer.finish_and_reset();
        self.return_packer(packer);
        if self.measure {
            let chunk = match packed {
                None => match own {
                    Some(buf) if self.try_reserve_cache(buf.len()) => MeasuredChunk::RawOwned(buf),
                    _ => MeasuredChunk::Raw,
                },
                Some(buf) if buf.len() == SECTOR && buf[..32].iter().all(|&b| b == 0) => {
                    MeasuredChunk::Zero
                }
                Some(buf) => {
                    let len = buf.len() as u32;
                    if self.try_reserve_cache(buf.len()) {
                        MeasuredChunk::Packed(buf)
                    } else {
                        MeasuredChunk::Repack(len)
                    }
                }
            };
            self.end_measured(number, chunk);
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
        let packed = Packed {
            len,
            sha256,
            own: bytes,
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

    fn end_measured(&self, number: usize, chunk: MeasuredChunk) {
        let mut ready = self.ready_measured.lock();
        if let Some((_, slot)) = ready.iter_mut().find(|(n, _)| *n == number) {
            *slot = chunk;
        } else {
            ready.push((number, chunk));
        }
    }
}

// Gives the packed chunks in their order.
pub(super) struct Chunks {
    shared: Arc<Shared>,
    measured: Vec<Option<MeasuredChunk>>,
    given: usize,
    taken: usize,
}

impl Drop for Chunks {
    fn drop(&mut self) {
        self.shared.left.store(true, Ordering::Relaxed);
    }
}

impl Chunks {
    /// Measures compressed lengths and retains packed chunks within `cache_budget` bytes so the
    /// subsequent write pass avoids compressing each chunk a second time.
    pub fn measure(memory: &Arc<dyn Memory>, cache_budget: usize) -> Self {
        Self::start(memory, None, true, cache_budget, Vec::new())
    }

    /// Packs the chunks and encrypts them with `key`. A save does this once.
    pub fn new(memory: &Arc<dyn Memory>, key: Option<Arc<SaveKey>>) -> Self {
        Self::start(memory, key, false, 0, Vec::new())
    }

    /// Encrypts, hashes, and streams chunks already measured by [`Self::measure`], skipping
    /// redundant compression for every cached, all-zero, or incompressible chunk.
    pub fn from_measured(
        memory: &Arc<dyn Memory>,
        key: Option<Arc<SaveKey>>,
        measured: Vec<Option<MeasuredChunk>>,
    ) -> Self {
        Self::start(memory, key, false, 0, measured)
    }

    fn start(
        memory: &Arc<dyn Memory>,
        key: Option<Arc<SaveKey>>,
        measure: bool,
        cache_budget: usize,
        measured: Vec<Option<MeasuredChunk>>,
    ) -> Self {
        let shared = Shared {
            memory: Arc::clone(memory),
            key,
            ready: SpinMutex::new(if measure {
                Vec::new()
            } else {
                Vec::with_capacity(WINDOW)
            }),
            ready_measured: SpinMutex::new(if measure {
                Vec::with_capacity(WINDOW)
            } else {
                Vec::new()
            }),
            packers: SpinMutex::new(Vec::with_capacity(WINDOW)),
            cache_budget,
            cached_bytes: AtomicUsize::new(0),
            measure,
            left: AtomicBool::new(false),
        };
        Self {
            shared: Arc::new(shared),
            measured,
            given: 0,
            taken: 0,
        }
    }

    fn dispatch(&mut self) {
        let end = self.shared.memory.chunks().min(self.taken + WINDOW);
        if self.given >= end {
            return;
        }
        let mut batch = Vec::with_capacity(end - self.given);
        for number in self.given..end {
            let shared = Arc::clone(&self.shared);
            if let Some(cached) = self.measured.get_mut(number).and_then(Option::take) {
                batch.push(Work::new(move || shared.begin_measured(number, cached)));
            } else {
                batch.push(Work::new(move || shared.begin(number)));
            }
        }
        spare_work::give(batch);
        self.given = end;
    }

    /// The next chunk, when it is ready. Free processors work on some chunks behind it.
    pub fn take(&mut self) -> Option<Packed> {
        self.dispatch();
        let mut ready = self.shared.ready.lock();
        let pos = ready.iter().position(|(n, _)| *n == self.taken)?;
        let (_, packed) = ready.swap_remove(pos);
        self.taken += 1;
        Some(packed)
    }

    /// Waits for the next measured chunk. `None`: the caller has all of them.
    pub async fn next_measured(&mut self) -> Option<MeasuredChunk> {
        while self.taken < self.shared.memory.chunks() {
            self.dispatch();
            let hit = {
                let mut ready = self.shared.ready_measured.lock();
                ready
                    .iter()
                    .position(|(n, _)| *n == self.taken)
                    .map(|pos| ready.swap_remove(pos).1)
            };
            if let Some(chunk) = hit {
                self.taken += 1;
                return Some(chunk);
            }
            spare_work::help(now_nanos() + STEP_NS);
            checkpoint().await;
        }
        None
    }
}
