//! Page ranges returned to the kernel heap. The heap lock protects every link.
//! Each free range stores its own header so allocation never needs the heap.

use core::ptr::null_mut;

#[repr(C)]
struct Block {
    size: usize,
    next: *mut Block,
}

pub(crate) struct FreeList {
    head: *mut Block,
    free_bytes: usize,
}

impl FreeList {
    pub(crate) const fn new() -> Self {
        Self {
            head: null_mut(),
            free_bytes: 0,
        }
    }

    pub(crate) fn free_bytes(&self) -> usize {
        self.free_bytes
    }

    /// The caller returns a page-aligned allocation of `size` bytes.
    /// The allocation spans whole pages. Keep address order to join either or both neighbors.
    pub(crate) unsafe fn release(&mut self, ptr: *mut u8, size: usize) {
        self.free_bytes = self.free_bytes.saturating_add(size);
        let addr = ptr as usize;
        let mut link = &mut self.head as *mut *mut Block;
        let mut prev: *mut Block = null_mut();
        unsafe {
            while !(*link).is_null() && (*link as usize) < addr {
                prev = *link;
                link = &raw mut (*prev).next;
            }
            let next = *link;
            let block = if !prev.is_null() && prev as usize + (*prev).size == addr {
                (*prev).size += size;
                prev
            } else {
                let block = ptr.cast::<Block>();
                block.write(Block { size, next });
                *link = block;
                block
            };
            if !next.is_null() && addr + size == next as usize {
                (*block).size += (*next).size;
                (*block).next = (*next).next;
            }
        }
    }

    /// Size must be a positive page multiple. Alignment must be a power of two
    /// at least as large as a page. Both fragments can then hold a header.
    pub(crate) unsafe fn take(&mut self, size: usize, align: usize) -> *mut u8 {
        let mut link = &mut self.head as *mut *mut Block;
        unsafe {
            while !(*link).is_null() {
                let block = *link;
                let addr = block as usize;
                let padding = addr.wrapping_neg() & (align - 1);
                let len = (*block).size;
                if padding > len || size > len - padding {
                    link = &raw mut (*block).next;
                    continue;
                }
                let result = (addr + padding) as *mut u8;
                let mut next = (*block).next;
                let remaining = len - padding - size;
                if remaining > 0 {
                    let tail = result.add(size).cast::<Block>();
                    tail.write(Block {
                        size: remaining,
                        next,
                    });
                    next = tail;
                }
                if padding == 0 {
                    *link = next;
                } else {
                    (*block).size = padding;
                    (*block).next = next;
                }
                self.free_bytes = self.free_bytes.saturating_sub(size);
                return result;
            }
        }
        null_mut()
    }

    /// The first free part of at least `least` bytes in `start..end`. The first page of a range holds
    /// its header, so it never belongs to a part. Call [`Self::take`] only after the user of the part
    /// has ended, because a header can move into it.
    pub(crate) unsafe fn part(&self, start: usize, end: usize, least: usize) -> Option<(usize, usize)> {
        let mut block = self.head;
        unsafe {
            while !block.is_null() && (block as usize) < end {
                let from = start.max(block as usize + PAGE);
                let to = end.min(block as usize + (*block).size);
                if from + least <= to {
                    return Some((from, to));
                }
                block = (*block).next;
            }
        }
        None
    }

    /// Takes the page at `page` out of use. Returns `false` when the page is not free.
    pub(crate) unsafe fn cut(&mut self, page: usize) -> bool {
        let mut link = &mut self.head as *mut *mut Block;
        unsafe {
            while !(*link).is_null() && (*link as usize) <= page {
                let block = *link;
                let end = block as usize + (*block).size;
                if page >= end {
                    link = &raw mut (*block).next;
                    continue;
                }
                let mut next = (*block).next;
                if page + PAGE < end {
                    let tail = (page + PAGE) as *mut Block;
                    tail.write(Block { size: end - page - PAGE, next });
                    next = tail;
                }
                if block as usize == page {
                    *link = next;
                } else {
                    (*block).size = page - block as usize;
                    (*block).next = next;
                }
                self.free_bytes = self.free_bytes.saturating_sub(PAGE);
                return true;
            }
        }
        false
    }
}

const PAGE: usize = 4096;

#[cfg(test)]
#[path = "tests/large_tests.rs"]
mod tests;
