use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::checkpoint;
use cranos_runtime::sealed::SaveKey;

use super::super::STEP_NS;
use crate::cpu::now_nanos;
use crate::spare_work::{self, Work};

use super::memory::Memory;
use super::packed::{MeasuredChunk, Packed};
use super::worker::{Shared, WINDOW};

// Gives the packed chunks in their order.
pub(in super::super) struct Chunks {
    shared: Arc<Shared>,
    measured: Vec<Option<MeasuredChunk>>,
    given: usize,
    taken: usize,
}

impl Drop for Chunks {
    fn drop(&mut self) {
        self.shared.cancel();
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
        Self {
            shared: Arc::new(Shared::new(memory, key, measure, cache_budget)),
            measured,
            given: 0,
            taken: 0,
        }
    }

    fn dispatch(&mut self) {
        let end = self.shared.chunk_count().min(self.taken + WINDOW);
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
        let packed = self.shared.take_ready(self.taken)?;
        self.taken += 1;
        Some(packed)
    }

    /// Waits for the next measured chunk. `None`: the caller has all of them.
    pub async fn next_measured(&mut self) -> Option<MeasuredChunk> {
        while self.taken < self.shared.chunk_count() {
            self.dispatch();
            if let Some(chunk) = self.shared.take_ready_measured(self.taken) {
                self.taken += 1;
                return Some(chunk);
            }
            spare_work::help(now_nanos() + STEP_NS);
            checkpoint().await;
        }
        None
    }
}
