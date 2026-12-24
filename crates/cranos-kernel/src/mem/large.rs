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
mod tests {
    use super::*;

    const PAGES: usize = 32;

    #[repr(align(65536))]
    struct Region([u8; PAGES * PAGE]);

    #[test]
    fn reuse_preserves_the_tail_and_restores_the_whole_range() {
        let mut region = Region([0; PAGES * PAGE]);
        let start = region.0.as_mut_ptr();
        let mut free = FreeList::new();
        unsafe {
            free.release(start, 5 * PAGE);
            for _ in 0..1000 {
                let a = free.take(3 * PAGE, PAGE);
                let b = free.take(2 * PAGE, PAGE);
                assert_eq!(a, start);
                assert_eq!(b, start.add(3 * PAGE));
                assert!(free.take(PAGE, PAGE).is_null());
                free.release(a, 3 * PAGE);
                free.release(b, 2 * PAGE);
            }
            assert_eq!(free.free_bytes(), 5 * PAGE);
            assert_eq!(free.take(5 * PAGE, PAGE), start);
            assert_eq!(free.free_bytes(), 0);
        }
    }

    #[test]
    fn aligned_middle_returns_both_fragments_then_joins_both_neighbors() {
        let mut region = Region([0; PAGES * PAGE]);
        let base = region.0.as_mut_ptr();
        let mut free = FreeList::new();
        unsafe {
            let start = base.add(PAGE);
            free.release(start, 22 * PAGE);
            assert!(free.take(8 * PAGE, 16 * PAGE).is_null());
            let middle = free.take(4 * PAGE, 16 * PAGE);
            assert_eq!(middle, base.add(16 * PAGE));
            let prefix = free.take(15 * PAGE, PAGE);
            assert_eq!(prefix, start);
            let suffix = free.take(3 * PAGE, 4 * PAGE);
            assert_eq!(suffix, base.add(20 * PAGE));
            free.release(suffix, 3 * PAGE);
            free.release(prefix, 15 * PAGE);
            assert!(free.take(16 * PAGE, PAGE).is_null());
            free.release(middle, 4 * PAGE);
            assert_eq!(free.take(22 * PAGE, PAGE), start);
            assert!(free.take(PAGE, PAGE).is_null());
        }
    }

    #[test]
    fn mixed_allocations_match_a_page_bitmap() {
        let mut region = Region([0; PAGES * PAGE]);
        let base = region.0.as_mut_ptr();
        let mut free = FreeList::new();
        let mut used = [false; PAGES];
        let mut live = Vec::new();
        let mut seed = 17u32;
        unsafe { free.release(base, PAGES * PAGE) };
        for _ in 0..10_000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = seed as usize;
            if !live.is_empty() && n % 5 < 2 {
                let (start, pages) = live.swap_remove(n % live.len());
                used[start..start + pages].fill(false);
                unsafe { free.release(base.add(start * PAGE), pages * PAGE) };
            } else {
                let align = 1 << ((n >> 16) % 5);
                let pages = 1 + (n >> 8) % 9;
                let expected = (0..=PAGES - pages)
                    .step_by(align)
                    .find(|&i| !used[i..i + pages].contains(&true));
                let ptr = unsafe { free.take(pages * PAGE, align * PAGE) };
                if let Some(start) = expected {
                    assert_eq!(ptr, unsafe { base.add(start * PAGE) });
                    used[start..start + pages].fill(true);
                    unsafe { ptr.write_bytes(0xa5, pages * PAGE) };
                    live.push((start, pages));
                } else {
                    assert!(ptr.is_null());
                }
            }
        }
        for (start, pages) in live {
            unsafe { free.release(base.add(start * PAGE), pages * PAGE) };
        }
        assert_eq!(free.free_bytes(), PAGES * PAGE);
        assert_eq!(unsafe { free.take(PAGES * PAGE, PAGE) }, base);
        assert_eq!(free.free_bytes(), 0);
    }

    #[test]
    fn a_cut_page_never_comes_back_and_its_neighbors_stay_free() {
        let mut region = Region([0; PAGES * PAGE]);
        let base = region.0.as_mut_ptr();
        // The page of the header, a page in the middle and the last page.
        for cut in [0, 5, 9] {
            let mut free = FreeList::new();
            unsafe {
                free.release(base, 10 * PAGE);
                assert!(!free.cut(base as usize + 10 * PAGE));
                assert!(free.cut(base as usize + cut * PAGE));
                assert!(!free.cut(base as usize + cut * PAGE));
                assert_eq!(free.free_bytes(), 9 * PAGE);
                let mut pages = Vec::new();
                loop {
                    let page = free.take(PAGE, PAGE);
                    if page.is_null() {
                        break;
                    }
                    pages.push((page as usize - base as usize) / PAGE);
                }
                assert_eq!(pages, (0..10).filter(|&page| page != cut).collect::<Vec<_>>());
                // The pages come back one by one. The two sides never join over the hole.
                for page in pages {
                    free.release(base.add(page * PAGE), PAGE);
                }
                assert!(free.take(10 * PAGE, PAGE).is_null());
                assert_eq!(free.free_bytes(), 9 * PAGE);
            }
        }
    }

    #[test]
    fn a_part_is_free_and_holds_no_header() {
        let mut region = Region([0; PAGES * PAGE]);
        let base = region.0.as_mut_ptr();
        let at = |page: usize| base as usize + page * PAGE;
        let mut free = FreeList::new();
        unsafe {
            free.release(base.add(2 * PAGE), 2 * PAGE);
            free.release(base.add(8 * PAGE), 10 * PAGE);
            assert_eq!(free.part(at(0), at(32), 2 * PAGE), Some((at(9), at(18))));
            assert_eq!(free.part(at(0), at(32), PAGE), Some((at(3), at(4))));
            assert_eq!(free.part(at(10), at(16), 2 * PAGE), Some((at(10), at(16))));
            assert_eq!(free.part(at(0), at(8), 2 * PAGE), None);
            assert_eq!(free.part(at(18), at(32), PAGE), None);
            assert_eq!(FreeList::new().part(0, usize::MAX, PAGE), None);
        }
    }
}
