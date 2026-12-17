//! Grow the heap through the worker's page quota. Each mapping is a separate
//! arena because tools can also issue mmap directly between allocations.
use crate::sys::{self, WORKER_PAGE};
use core::alloc::{GlobalAlloc, Layout};
use core::ptr::{NonNull, null_mut};
use linked_list_allocator::LockedHeap;

const GROW: usize = 4 << 20;
// Cover up to 1 GiB of heap arenas; the kernel strictly enforces each worker's memory_limit.
const MAX_HEAP_BYTES: usize = 1 << 30;
const ARENAS: usize = MAX_HEAP_BYTES.div_ceil(GROW);

pub struct Allocator([LockedHeap; ARENAS]);

#[global_allocator]
pub static ALLOCATOR: Allocator = Allocator([const { LockedHeap::empty() }; ARENAS]);

// SAFETY: Every arena owns a distinct writable mapping. Its lock protects
// all free-list operations. The kernel releases the mappings on process exit.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        for slot in &self.0 {
            let mut heap = slot.lock();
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
                unsafe { heap.init(base as *mut u8, bytes) };
            }
            if let Ok(ptr) = heap.allocate_first_fit(layout) {
                return ptr.as_ptr();
            }
        }
        null_mut()
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        for slot in &self.0 {
            let mut heap = slot.lock();
            if heap.bottom().is_null() {
                break;
            }
            if ptr >= heap.bottom() && ptr < heap.top() {
                unsafe { heap.deallocate(NonNull::new_unchecked(ptr), layout) };
                break;
            }
        }
    }
}
