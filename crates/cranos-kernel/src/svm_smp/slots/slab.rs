use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

// Lock-free, non-relocating chunked slot slab backed by lazily initialized `OnceLock<Box<[T]>>`
// chunks. Hot-path lookups perform a single acquire load with zero allocation; chunks beyond
// Chunk 0 remain unallocated until higher slot indices are actually claimed.
pub(crate) struct ChunkedSlab<T, const CHUNK: usize, const MAX_CHUNKS: usize> {
    chunks: [std::sync::OnceLock<Box<[T]>>; MAX_CHUNKS],
    allocated_chunks: AtomicUsize,
}

impl<T, const CHUNK: usize, const MAX_CHUNKS: usize> ChunkedSlab<T, CHUNK, MAX_CHUNKS> {
    pub(crate) const fn new() -> Self {
        Self {
            chunks: [const { std::sync::OnceLock::new() }; MAX_CHUNKS],
            allocated_chunks: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub(crate) fn get(&self, idx: usize) -> Option<&T> {
        let chunk = idx / CHUNK;
        let offset = idx % CHUNK;
        self.chunks.get(chunk)?.get()?.get(offset)
    }

    #[inline]
    pub(crate) fn get_or_init(&self, idx: usize, mut make: impl FnMut() -> T) -> Option<&T> {
        let chunk = idx / CHUNK;
        let offset = idx % CHUNK;
        let cell = self.chunks.get(chunk)?;
        if let Some(slice) = cell.get() {
            return slice.get(offset);
        }
        let slice = cell.get_or_init(|| {
            let mut entries = Vec::with_capacity(CHUNK);
            for _ in 0..CHUNK {
                entries.push(make());
            }
            entries.into_boxed_slice()
        });
        self.allocated_chunks.fetch_max(chunk + 1, Ordering::AcqRel);
        slice.get(offset)
    }

    #[inline]
    pub(crate) fn for_each_allocated(&self, mut f: impl FnMut(usize, &T)) {
        let count = self
            .allocated_chunks
            .load(Ordering::Acquire)
            .min(MAX_CHUNKS);
        for (chunk_idx, cell) in self.chunks.iter().enumerate().take(count) {
            if let Some(slice) = cell.get() {
                let base = chunk_idx * CHUNK;
                for (off, item) in slice.iter().enumerate() {
                    f(base + off, item);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn find_allocated(
        &self,
        mut pred: impl FnMut(usize, &T) -> bool,
    ) -> Option<(usize, &T)> {
        let count = self
            .allocated_chunks
            .load(Ordering::Acquire)
            .min(MAX_CHUNKS);
        for (chunk_idx, cell) in self.chunks.iter().enumerate().take(count) {
            if let Some(slice) = cell.get() {
                let base = chunk_idx * CHUNK;
                for (off, item) in slice.iter().enumerate() {
                    if pred(base + off, item) {
                        return Some((base + off, item));
                    }
                }
            }
        }
        None
    }
}
