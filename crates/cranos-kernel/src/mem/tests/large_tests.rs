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
            assert_eq!(
                pages,
                (0..10).filter(|&page| page != cut).collect::<Vec<_>>()
            );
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
