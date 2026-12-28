use super::allocator::{ALLOCATOR, PAGE_SIZE};

/// Allocates a single zeroed 4 KiB-aligned physical page (identity-mapped).
pub fn alloc_zeroed_page_phys() -> Option<u64> {
    ALLOCATOR.lock.lock();
    let ptr = unsafe { (*ALLOCATOR.inner.get()).bump_raw(PAGE_SIZE, PAGE_SIZE) };
    ALLOCATOR.lock.unlock();
    if ptr.is_null() {
        return None;
    }
    unsafe {
        core::ptr::write_bytes(ptr, 0, PAGE_SIZE);
    }
    Some(ptr as u64)
}

/// Allocates contiguous 4 KiB-aligned zeroed physical memory (e.g. for xHCI rings / AP stacks).
/// Prefers memory below 4 GiB for maximum DMA controller compatibility, falling back to high RAM.
pub fn alloc_dma_zeroed(size: usize, align: usize) -> Option<u64> {
    let align = align.max(PAGE_SIZE);
    let size = (size + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
    ALLOCATOR.lock.lock();
    let inner = unsafe { &mut *ALLOCATOR.inner.get() };
    let mut ptr = inner.bump_raw_limit(size, align, 0x1_0000_0000usize);
    if ptr.is_null() {
        ptr = inner.bump_raw(size, align);
    }
    ALLOCATOR.lock.unlock();
    if ptr.is_null() {
        return None;
    }
    unsafe {
        core::ptr::write_bytes(ptr, 0, size);
    }
    Some(ptr as u64)
}
