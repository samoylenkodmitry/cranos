//! Packs the memory of a program for the store. Free processors do it, see [`crate::spare_work`].
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::checkpoint;
use cranos_runtime::packed_chunk::{BLOCK, CHUNK, Packer};
use sha2::{Digest, Sha256};

use super::STEP_NS;
use crate::cpu::now_nanos;
use crate::spare_work::{self, Work};
use crate::sync::SpinMutex;
use crate::vm_snapshot_host::LiveVmSnapshot;

/// So many chunks are in work or wait for the drive at one time.
const WINDOW: usize = 12;

/// One chunk for the disk.
pub(super) struct Packed {
    pub len: u32,
    pub sha256: [u8; 32],
    /// `None`: the chunk goes to the disk as it is.
    pub bytes: Option<Vec<u8>>,
}

struct Shared {
    snap: Arc<LiveVmSnapshot>,
    ready: SpinMutex<BTreeMap<usize, Packed>>,
    /// Only the lengths are of interest.
    measure: bool,
    left: AtomicBool,
}

impl Shared {
    fn chunk(&self, number: usize) -> &[u8] {
        // SAFETY: the snapshot keeps the frame, and nobody writes into it.
        unsafe { core::slice::from_raw_parts(self.snap.chunk_frames[number].1 as *const u8, CHUNK) }
    }

    fn pack(self: Arc<Self>, number: usize, mut packer: Packer) -> Option<Work> {
        if self.left.load(Ordering::Relaxed) {
            return None;
        }
        if !packer.step(self.chunk(number)) {
            return Some(Work::new(move || self.pack(number, packer)));
        }
        let bytes = packer.finish();
        if self.measure {
            self.end(number, bytes, [0; 32]);
            return None;
        }
        Some(Work::new(move || self.hash(number, bytes, 0, Sha256::new())))
    }

    fn hash(self: Arc<Self>, number: usize, bytes: Option<Vec<u8>>, at: usize, mut hash: Sha256) -> Option<Work> {
        let all = bytes.as_deref().unwrap_or_else(|| self.chunk(number));
        let end = all.len().min(at + BLOCK);
        hash.update(&all[at..end]);
        if end < all.len() {
            return Some(Work::new(move || self.hash(number, bytes, end, hash)));
        }
        self.end(number, bytes, hash.finalize().into());
        None
    }

    fn end(&self, number: usize, bytes: Option<Vec<u8>>, sha256: [u8; 32]) {
        let len = bytes.as_ref().map_or(CHUNK, Vec::len) as u32;
        let bytes = bytes.filter(|_| !self.measure);
        self.ready.lock().insert(number, Packed { len, sha256, bytes });
    }
}

/// Gives the packed chunks in their order.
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
    pub fn new(snap: &Arc<LiveVmSnapshot>, measure: bool) -> Self {
        let shared =
            Shared { snap: snap.clone(), ready: SpinMutex::new(BTreeMap::new()), measure, left: AtomicBool::new(false) };
        Self { shared: Arc::new(shared), given: 0, taken: 0 }
    }

    pub async fn next(&mut self) -> Option<Packed> {
        let count = self.shared.snap.chunk_frames.len();
        if self.taken == count {
            return None;
        }
        loop {
            let end = count.min(self.taken + WINDOW);
            spare_work::give(
                (self.given..end)
                    .map(|number| {
                        let shared = self.shared.clone();
                        Work::new(move || shared.pack(number, Packer::default()))
                    })
                    .collect(),
            );
            self.given = end;
            if let Some(packed) = self.shared.ready.lock().remove(&self.taken) {
                self.taken += 1;
                return Some(packed);
            }
            spare_work::help(now_nanos() + STEP_NS);
            checkpoint().await;
        }
    }

    /// The bytes of the chunk that [`Self::next`] returned last.
    pub fn raw(&self) -> &[u8] {
        self.shared.chunk(self.taken - 1)
    }
}
