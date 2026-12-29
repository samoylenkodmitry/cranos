use core::sync::atomic::Ordering;

use cranos_runtime::memory_check::{Area, MIN_BLOCK};

use super::allocator::{ALLOCATOR, MAX_REGIONS, PAGE_SIZE};
use super::arena::{MODEL_ARENA_USED, in_arena, model_arena_cap_range};
use super::guests::guest_ram;

/// The memory that a check goes over. Allocations hold parts of it.
pub fn check_areas() -> std::vec::Vec<Area> {
    let mut areas = std::vec::Vec::with_capacity(MAX_REGIONS + 1);
    let (base, cap) = model_arena_cap_range();
    ALLOCATOR.lock.lock();
    let inner = unsafe { &*ALLOCATOR.inner.get() };
    // The vector has its memory already. An allocation under this lock would wait for itself.
    for r in &inner.regions[..inner.region_count] {
        areas.push(Area {
            start: r.start as u64,
            end: r.end as u64,
            guests: false,
        });
    }
    ALLOCATOR.lock.unlock();
    if cap > 0 {
        areas.push(Area {
            start: base,
            end: base + cap as u64,
            guests: true,
        });
    }
    areas
}

/// Finds the first part of `start..end` that nobody uses and gives it to `claim` before anybody else
/// can get it. The part stays free. Each grant of memory calls [`crate::memory_check::take_back`]
/// first. The last value tells that the part comes from the list of returned memory.
pub fn claim_free(start: u64, end: u64, claim: impl FnOnce(u64, u64, bool)) -> Option<(u64, u64)> {
    if in_arena(start) {
        let mut guests = guest_ram();
        let used = MODEL_ARENA_USED.load(Ordering::Acquire);
        let free = guests
            .as_mut()
            .is_some_and(|pool| pool.claim_free_for_check(start, used));
        return free.then(|| {
            claim(start, end, false);
            (start, end)
        });
    }
    let least = MIN_BLOCK as usize;
    let (from, to) = (start as usize, end as usize);
    ALLOCATOR.lock.lock();
    let inner = unsafe { &*ALLOCATOR.inner.get() };
    let returned = unsafe { inner.large_free.part(from, to, least) }.map(|(a, b)| (a, b, true));
    let new = inner.regions[..inner.region_count].iter().find_map(|r| {
        let (a, b) = (from.max(r.cur.next_multiple_of(PAGE_SIZE)), to.min(r.end));
        (a + least <= b).then_some((a, b, false))
    });
    let part = returned.or(new).map(|(a, b, listed)| {
        claim(a as u64, b as u64, listed);
        (a as u64, b as u64)
    });
    ALLOCATOR.lock.unlock();
    part
}

/// Tells if CranOS can have this page in use. The other pages belong to the firmware and to devices.
pub fn may_use(page: u64) -> bool {
    ALLOCATOR.lock.lock();
    let inner = unsafe { &*ALLOCATOR.inner.get() };
    let ours = inner.regions[..inner.region_count]
        .iter()
        .any(|r| (r.start..r.end).contains(&(page as usize)));
    ALLOCATOR.lock.unlock();
    ours || in_arena(page) || crate::forensics::is_from_loader(page)
}

/// Takes a page with a wrong word out of use. In the memory of the guests its whole frame goes, until
/// the next start. Returns `false` when somebody uses the page now.
pub fn retire_page(page: u64) -> bool {
    if in_arena(page) {
        let used = MODEL_ARENA_USED.load(Ordering::Acquire);
        return guest_ram()
            .as_mut()
            .is_some_and(|pool| pool.retire_frame(page, used));
    }
    ALLOCATOR.lock.lock();
    let cut = unsafe { (*ALLOCATOR.inner.get()).cut(page as usize) };
    ALLOCATOR.lock.unlock();
    cut
}
