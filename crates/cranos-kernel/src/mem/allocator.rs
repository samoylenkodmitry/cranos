use core::alloc::{GlobalAlloc, Layout};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_boot_info::bad_memory::Range;

use crate::memory_check;

use super::arena::{MODEL_ARENA_CAP, MODEL_ARENA_USED};
use super::large;

pub(super) const PAGE_SIZE: usize = 4096;
// Keep 4 KiB page allocations on `large_free` so freed page tables and Ring-3 pages coalesce
// back into contiguous multi-MiB ranges instead of fragmenting the heap permanently.
const SLAB_CLASSES: [usize; 8] = [16, 32, 64, 128, 256, 512, 1024, 2048];
pub(super) const MAX_REGIONS: usize = 128;

pub(super) struct SpinLock {
    locked: AtomicBool,
}

impl SpinLock {
    const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
        }
    }

    #[inline]
    pub(super) fn lock(&self) {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.locked.load(Ordering::Relaxed) {
                core::hint::spin_loop();
            }
        }
    }

    #[inline]
    pub(super) fn unlock(&self) {
        self.locked.store(false, Ordering::Release);
    }
}

#[repr(C)]
struct FreeNode {
    next: *mut FreeNode,
}

pub(super) struct Region {
    pub(super) start: usize,
    pub(super) cur: usize,
    pub(super) end: usize,
}

pub(super) struct HeapInner {
    pub(super) regions: [Region; MAX_REGIONS],
    pub(super) region_count: usize,
    pub(super) total_bytes: usize,
    pub(super) allocated_bytes: usize,
    slabs: [*mut FreeNode; SLAB_CLASSES.len()],
    pub(super) large_free: large::FreeList,
}

impl HeapInner {
    const fn new() -> Self {
        Self {
            regions: [const {
                Region {
                    start: 0,
                    cur: 0,
                    end: 0,
                }
            }; MAX_REGIONS],
            region_count: 0,
            total_bytes: 0,
            allocated_bytes: 0,
            slabs: [null_mut(); SLAB_CLASSES.len()],
            large_free: large::FreeList::new(),
        }
    }

    pub(super) fn add_region(&mut self, start: usize, end: usize) {
        let aligned_start = (start + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let aligned_end = end & !(PAGE_SIZE - 1);
        if aligned_end <= aligned_start || self.region_count >= self.regions.len() {
            return;
        }
        self.regions[self.region_count] = Region {
            start: aligned_start,
            cur: aligned_start,
            end: aligned_end,
        };
        self.region_count += 1;
    }

    pub(super) fn join(&mut self, hole: Range) -> bool {
        let regions = &self.regions[..self.region_count];
        let below = regions.iter().position(|r| r.end == hole.start() as usize);
        let above = regions.iter().position(|r| r.cur == hole.end() as usize);
        let (Some(below), Some(above)) = (below, above) else {
            return false;
        };
        self.regions[below].end = self.regions[above].end;
        self.region_count -= 1;
        self.regions.swap(above, self.region_count);
        true
    }

    pub(super) fn cut_region(&mut self, page: usize) -> bool {
        let Some(at) = self.regions[..self.region_count]
            .iter()
            .position(|r| r.cur <= page && page + PAGE_SIZE <= r.end)
        else {
            return false;
        };
        let above = Region {
            start: page + PAGE_SIZE,
            cur: page + PAGE_SIZE,
            end: self.regions[at].end,
        };
        let below = page - self.regions[at].cur;
        if self.region_count < self.regions.len() {
            // The upper part follows directly. The regions after it keep their order.
            self.regions[at].end = page;
            self.regions[at + 1..=self.region_count].rotate_right(1);
            self.regions[at + 1] = above;
            self.region_count += 1;
        } else if below >= above.end - above.cur {
            self.regions[at].end = page;
        } else {
            self.regions[at] = above;
        }
        true
    }

    pub(super) fn cut(&mut self, page: usize) -> bool {
        self.cut_region(page) || unsafe { self.large_free.cut(page) }
    }

    unsafe fn take_large(&mut self, size: usize, align: usize) -> *mut u8 {
        memory_check::take_back_listed();
        unsafe { self.large_free.take(size, align) }
    }

    pub(super) fn bump_raw(&mut self, size: usize, align: usize) -> *mut u8 {
        self.bump_raw_limit(size, align, usize::MAX)
    }

    pub(super) fn bump_raw_limit(&mut self, size: usize, align: usize, max_addr: usize) -> *mut u8 {
        let align = align.max(16);
        for r in &mut self.regions[..self.region_count] {
            let aligned = (r.cur + align - 1) & !(align - 1);
            if let Some(next) = aligned.checked_add(size)
                && next <= r.end
                && next <= max_addr
            {
                memory_check::take_back(r.cur as u64, next as u64);
                r.cur = next;
                self.allocated_bytes += size;
                return aligned as *mut u8;
            }
        }
        null_mut()
    }

    #[inline]
    fn slab_index(size: usize, align: usize) -> Option<usize> {
        cranos_runtime::kernel_core_npt_fat32_hotpath::slab_class_index(size, align)
    }

    unsafe fn alloc(&mut self, layout: Layout) -> *mut u8 {
        let size = layout.size().max(1);
        let align = layout.align().max(8);

        if let Some(idx) = Self::slab_index(size, align) {
            let head = self.slabs[idx];
            if !head.is_null() {
                unsafe {
                    self.slabs[idx] = (*head).next;
                }
                return head as *mut u8;
            }
            // Refill this slab class with a 64 KiB chunk (or 16 KiB for 2 KiB slabs).
            let cls = SLAB_CLASSES[idx];
            let chunk_size = if cls <= 1024 { 64 * 1024 } else { 16 * 1024 };
            let mut chunk = self.bump_raw(chunk_size, PAGE_SIZE);
            if chunk.is_null() {
                chunk = unsafe { self.take_large(chunk_size, PAGE_SIZE) };
            }
            if chunk.is_null() {
                return null_mut();
            }
            let count = chunk_size / cls;
            for n in 1..count {
                let node = unsafe { chunk.add(n * cls) as *mut FreeNode };
                unsafe {
                    (*node).next = self.slabs[idx];
                }
                self.slabs[idx] = node;
            }
            return chunk;
        }

        // Large allocation (> 4096 B): align to page size (or requested alignment)
        // and check the large free list first.
        let eff_align = align.max(PAGE_SIZE);
        let alloc_size = (size + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);

        let reused = unsafe { self.take_large(alloc_size, eff_align) };
        if reused.is_null() {
            self.bump_raw(alloc_size, eff_align)
        } else {
            reused
        }
    }

    unsafe fn dealloc(&mut self, ptr: *mut u8, layout: Layout) {
        if ptr.is_null() {
            return;
        }
        let size = layout.size().max(1);
        let align = layout.align().max(8);

        if let Some(idx) = Self::slab_index(size, align) {
            let node = ptr as *mut FreeNode;
            unsafe {
                (*node).next = self.slabs[idx];
            }
            self.slabs[idx] = node;
            return;
        }

        let alloc_size = (size + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        unsafe { self.large_free.release(ptr, alloc_size) };
    }
}

pub(crate) struct KernelAllocator {
    pub(super) lock: SpinLock,
    pub(super) inner: core::cell::UnsafeCell<HeapInner>,
}

unsafe impl Sync for KernelAllocator {}

#[global_allocator]
pub(crate) static ALLOCATOR: KernelAllocator = KernelAllocator {
    lock: SpinLock::new(),
    inner: core::cell::UnsafeCell::new(HeapInner::new()),
};

unsafe impl GlobalAlloc for KernelAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.lock.lock();
        let ptr = unsafe { (*self.inner.get()).alloc(layout) };
        #[cfg(feature = "wgpu-custom")]
        if !ptr.is_null() {
            ALLOC_COUNT.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, core::sync::atomic::Ordering::Relaxed);
        }
        self.lock.unlock();
        ptr
    }

    // Keep the GlobalAlloc::dealloc symbol out-of-line so check_kernel_atomics.py
    // can audit its LOCK cmpxchg directly after O(1) slab_class_index shrinks the body.
    #[inline(never)]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.lock.lock();
        unsafe { (*self.inner.get()).dealloc(ptr, layout) };
        self.lock.unlock();
    }
}

pub struct MemoryStats {
    pub total_bytes: usize,
    pub allocated_bytes: usize,
    pub model_arena_cap: usize,
    pub model_arena_used: usize,
}

#[cfg(feature = "wgpu-custom")]
static ALLOC_COUNT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "wgpu-custom")]
static ALLOC_BYTES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

#[cfg(feature = "wgpu-custom")]
pub fn alloc_counters() -> (u64, u64) {
    (
        ALLOC_COUNT.load(core::sync::atomic::Ordering::Relaxed),
        ALLOC_BYTES.load(core::sync::atomic::Ordering::Relaxed),
    )
}

pub fn heap_free_bytes() -> usize {
    ALLOCATOR.lock.lock();
    let inner = unsafe { &*ALLOCATOR.inner.get() };
    let mut free = inner.large_free.free_bytes();
    for r in &inner.regions[..inner.region_count] {
        free = free.saturating_add(r.end.saturating_sub(r.cur));
    }
    ALLOCATOR.lock.unlock();
    free
}

pub fn stats() -> MemoryStats {
    ALLOCATOR.lock.lock();
    let inner = unsafe { &*ALLOCATOR.inner.get() };
    let stats = MemoryStats {
        total_bytes: inner.total_bytes,
        allocated_bytes: inner.allocated_bytes,
        model_arena_cap: MODEL_ARENA_CAP.load(Ordering::Acquire),
        model_arena_used: MODEL_ARENA_USED.load(Ordering::Acquire),
    };
    ALLOCATOR.lock.unlock();
    stats
}
