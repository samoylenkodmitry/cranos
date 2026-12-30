use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cranos_runtime::packed_chunk::{BLOCK, CHUNK, Packer, SECTOR};
use cranos_runtime::sealed::SaveKey;
use sha2::{Digest, Sha256};

use crate::spare_work::Work;
use crate::sync::SpinMutex;

use super::memory::Memory;
use super::packed::{MeasuredChunk, Packed};

// So many chunks are in work or wait for the drive at one time.
pub(super) const WINDOW: usize = 12;

pub(super) struct Shared {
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
    pub(super) fn new(
        memory: &Arc<dyn Memory>,
        key: Option<Arc<SaveKey>>,
        measure: bool,
        cache_budget: usize,
    ) -> Self {
        Self {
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
        }
    }

    pub(super) fn chunk_count(&self) -> usize {
        self.memory.chunks()
    }

    pub(super) fn cancel(&self) {
        self.left.store(true, Ordering::Relaxed);
    }

    pub(super) fn take_ready(&self, number: usize) -> Option<Packed> {
        let mut ready = self.ready.lock();
        let pos = ready.iter().position(|(n, _)| *n == number)?;
        Some(ready.swap_remove(pos).1)
    }

    pub(super) fn take_ready_measured(&self, number: usize) -> Option<MeasuredChunk> {
        let mut ready = self.ready_measured.lock();
        let pos = ready.iter().position(|(n, _)| *n == number)?;
        Some(ready.swap_remove(pos).1)
    }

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

    pub(super) fn begin(self: Arc<Self>, number: usize) -> Option<Work> {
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

    pub(super) fn begin_measured(
        self: Arc<Self>,
        number: usize,
        measured: MeasuredChunk,
    ) -> Option<Work> {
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
        let packed = Packed::new(len, sha256, bytes, Arc::clone(&self.memory), number);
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
