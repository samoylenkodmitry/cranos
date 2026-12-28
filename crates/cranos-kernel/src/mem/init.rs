use core::sync::atomic::Ordering;

use cranos_boot_info::bad_memory::{self, BadPages, Range};
use cranos_boot_info::{BootInfo, MemoryKind};

use crate::sync::SpinMutex;

use super::allocator::{ALLOCATOR, MemoryStats, PAGE_SIZE};
use super::arena::{MODEL_ARENA_BASE, MODEL_ARENA_CAP, MODEL_ARENA_USED};

pub(super) static HELD: SpinMutex<BadPages> = SpinMutex::new(BadPages::new(0));

pub fn held_bad_pages() -> BadPages {
    *HELD.lock()
}

pub fn init(boot_info: &BootInfo) -> MemoryStats {
    let regions = unsafe { boot_info.memory_regions() };
    ALLOCATOR.lock.lock();
    let inner = unsafe { &mut *ALLOCATOR.inner.get() };

    // Keep low 2 MiB untouched for legacy/AP trampoline/ACPI tables.
    const MIN_HEAP_ADDR: u64 = 2 * 1024 * 1024;
    const SMALL: usize = 64 * 1024;
    // A small piece at a bad page joins its neighbors below.
    let at_bad_page = |r: &cranos_boot_info::MemoryRegion| {
        let is_near = |bad: &cranos_boot_info::MemoryRegion| {
            bad.start == r.start + r.len || bad.start + bad.len == r.start
        };
        regions
            .iter()
            .any(|bad| bad.note == bad_memory::NOTE && is_near(bad))
    };
    for r in regions {
        if r.kind != MemoryKind::Usable {
            continue;
        }
        let start = r.start.max(MIN_HEAP_ADDR) as usize;
        let end = r.start.saturating_add(r.len) as usize;
        if end > start + SMALL || (end > start && at_bad_page(r)) {
            inner.add_region(start, end);
        }
    }

    let mut held = HELD.lock();
    let mut holes = [Range::default(); bad_memory::MAX_RANGES];
    let mut hole_count = 0;
    for r in regions.iter().filter(|r| r.note == bad_memory::NOTE) {
        for page in (r.start..r.start + r.len).step_by(PAGE_SIZE) {
            held.add(page);
        }
    }
    for &range in held.ranges() {
        if inner.join(range) {
            holes[hole_count] = range;
            hole_count += 1;
        }
    }
    drop(held);
    // Small pieces are not worth a region.
    let mut kept = 0;
    for i in 0..inner.region_count {
        if inner.regions[i].end - inner.regions[i].cur >= SMALL {
            inner.regions.swap(kept, i);
            kept += 1;
        }
    }
    inner.region_count = kept;
    inner.total_bytes = inner.regions[..kept].iter().map(|r| r.end - r.cur).sum();

    // Sort regions largest-first so big contiguous allocations succeed immediately.
    for i in 0..inner.region_count {
        for j in (i + 1)..inner.region_count {
            let len_i = inner.regions[i].end - inner.regions[i].cur;
            let len_j = inner.regions[j].end - inner.regions[j].cur;
            if len_j > len_i {
                inner.regions.swap(i, j);
            }
        }
    }

    // Carve a dedicated 2 MiB-aligned reclaimable Model Arena from the top of the largest
    // usable RAM region so users can load, unload, and switch multi-GiB GGUF models freely
    // with zero memory leaks while keeping generous headroom for kernel/Cranpose/KV heap.
    let mut arena_cap = 0usize;
    if inner.region_count > 0 {
        const ALIGN_2M: usize = 2 * 1024 * 1024;
        let largest_len = inner.regions[0].end - inner.regions[0].cur;
        let other_bytes = inner.total_bytes.saturating_sub(largest_len);
        let desired_heap: usize = if inner.total_bytes >= 32usize << 30 {
            12usize << 30 // keep 12 GiB heap on >= 32 GiB hosts (leaves 52 GiB arena on 64 GiB)
        } else if inner.total_bytes >= 20usize << 30 {
            10usize << 30 // keep 10 GiB heap on 20-31 GiB hosts
        } else if inner.total_bytes >= 16usize << 30 {
            8usize << 30 // keep 8 GiB heap on 16-19 GiB hosts
        } else if inner.total_bytes >= 12usize << 30 {
            6usize << 30 // keep 6 GiB heap on 12-15 GiB hosts
        } else if inner.total_bytes >= 6usize << 30 {
            4usize << 30 // keep 4 GiB heap on 6-11 GiB hosts (e.g. 8 GiB QEMU)
        } else if inner.total_bytes >= 2usize << 30 {
            768usize << 20 // keep 768 MiB on 2-5 GiB hosts (e.g. 4 GiB QEMU)
        } else {
            largest_len
        };
        let heap_reserve = desired_heap.saturating_sub(other_bytes);
        if largest_len > heap_reserve + (64 << 20) {
            let arena_start =
                (inner.regions[0].cur + heap_reserve + ALIGN_2M - 1) & !(ALIGN_2M - 1);
            let arena_end = inner.regions[0].end & !(ALIGN_2M - 1);
            if arena_end > arena_start + (64 << 20) {
                inner.regions[0].end = arena_start;
                arena_cap = arena_end - arena_start;
                MODEL_ARENA_BASE.store(arena_start as u64, Ordering::Release);
                MODEL_ARENA_CAP.store(arena_cap, Ordering::Release);
                MODEL_ARENA_USED.store(0, Ordering::Release);
            }
        }
    }

    // The pages in the memory of the guests come out of use with the frames of the pool.
    for hole in &holes[..hole_count] {
        for page in (hole.start()..hole.end()).step_by(PAGE_SIZE) {
            inner.cut_region(page as usize);
        }
    }

    let stats = MemoryStats {
        total_bytes: inner.total_bytes,
        allocated_bytes: inner.allocated_bytes,
        model_arena_cap: arena_cap,
        model_arena_used: 0,
    };
    ALLOCATOR.lock.unlock();
    stats
}
