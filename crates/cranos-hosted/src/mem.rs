//! Grow the heap through the worker's page quota. Each mapping is a separate
//! arena because tools can also issue mmap directly between allocations.
use crate::sys::{self, WORKER_PAGE};
use core::alloc::{GlobalAlloc, Layout};
use core::ptr::{NonNull, null_mut};
use core::sync::atomic::{AtomicUsize, Ordering};
use linked_list_allocator::LockedHeap;

const GROW: usize = 8 << 20;
// Cover up to 4 GiB of heap arenas; the kernel strictly enforces each worker's memory_limit.
const MAX_HEAP_BYTES: usize = 4 << 30;
const ARENAS: usize = MAX_HEAP_BYTES.div_ceil(GROW);

pub struct Allocator {
    heaps: [LockedHeap; ARENAS],
    bottoms: [AtomicUsize; ARENAS],
    tops: [AtomicUsize; ARENAS],
    initialized: AtomicUsize,
    hint: AtomicUsize,
}

#[global_allocator]
pub static ALLOCATOR: Allocator = Allocator {
    heaps: [const { LockedHeap::empty() }; ARENAS],
    bottoms: [const { AtomicUsize::new(0) }; ARENAS],
    tops: [const { AtomicUsize::new(0) }; ARENAS],
    initialized: AtomicUsize::new(0),
    hint: AtomicUsize::new(0),
};

impl Allocator {
    fn try_alloc_slot(&self, idx: usize, layout: Layout) -> *mut u8 {
        let mut heap = self.heaps[idx].lock();
        if heap.bottom().is_null() {
            // Allow for the aligned prefix and a free-list node.
            let Some(need) = layout
                .size()
                .checked_add(layout.align())
                .and_then(|size| size.checked_add(WORKER_PAGE))
                .and_then(|n| n.checked_next_multiple_of(WORKER_PAGE))
            else {
                return null_mut();
            };
            let mut bytes = need.max(GROW);
            let mut base = sys::mmap(bytes / WORKER_PAGE);
            if base < 0 && bytes > need {
                // A small allocation can still fit near the quota.
                bytes = need;
                base = sys::mmap(bytes / WORKER_PAGE);
            }
            if base <= 0 {
                return null_mut();
            }
            let base_addr = base as usize;
            unsafe { heap.init(base as *mut u8, bytes) };
            self.tops[idx].store(base_addr + bytes, Ordering::Release);
            self.bottoms[idx].store(base_addr, Ordering::Release);
            self.initialized.fetch_max(idx + 1, Ordering::AcqRel);
        }
        match heap.allocate_first_fit(layout) {
            Ok(ptr) => ptr.as_ptr(),
            Err(()) => null_mut(),
        }
    }
}

// SAFETY: Every arena owns a distinct writable mapping. Its lock protects
// all free-list operations. The kernel releases the mappings on process exit.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let hint = self.hint.load(Ordering::Relaxed).min(ARENAS - 1);
        let tried_hint = self.bottoms[hint].load(Ordering::Acquire) != 0;
        if tried_hint {
            let ptr = self.try_alloc_slot(hint, layout);
            if !ptr.is_null() {
                return ptr;
            }
        }
        for idx in 0..ARENAS {
            if tried_hint && idx == hint {
                continue;
            }
            let ptr = self.try_alloc_slot(idx, layout);
            if !ptr.is_null() {
                self.hint.store(idx, Ordering::Relaxed);
                return ptr;
            }
        }
        null_mut()
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let addr = ptr as usize;
        let limit = self.initialized.load(Ordering::Acquire).min(ARENAS);
        for idx in 0..limit {
            let bottom = self.bottoms[idx].load(Ordering::Acquire);
            if bottom == 0 {
                continue;
            }
            let top = self.tops[idx].load(Ordering::Acquire);
            if addr >= bottom && addr < top {
                let mut heap = self.heaps[idx].lock();
                unsafe { heap.deallocate(NonNull::new_unchecked(ptr), layout) };
                return;
            }
        }
    }
}
