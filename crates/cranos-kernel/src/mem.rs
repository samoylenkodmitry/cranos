use core::alloc::{GlobalAlloc, Layout};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_boot_info::bad_memory::{self, BadPages, Range};
use cranos_boot_info::{BootInfo, MemoryKind};
use cranos_runtime::model_arena_reclaim::{
    AsyncReclaimTiming, ModelArenaReclaimCoordinator, UnloadTimingBreakdown,
};
use cranos_runtime::memory_check::{Area, BLOCK, MIN_BLOCK};

use crate::memory_check;
use crate::sync::SpinMutex;

const PAGE_SIZE: usize = 4096;
// Keep 4 KiB page allocations on `large_free` so freed page tables and Ring-3 pages coalesce
// back into contiguous multi-MiB ranges instead of fragmenting the heap permanently.
const SLAB_CLASSES: [usize; 8] = [16, 32, 64, 128, 256, 512, 1024, 2048];

struct SpinLock {
    locked: AtomicBool,
}

impl SpinLock {
    const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
        }
    }

    #[inline]
    fn lock(&self) {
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
    fn unlock(&self) {
        self.locked.store(false, Ordering::Release);
    }
}

#[repr(C)]
struct FreeNode {
    next: *mut FreeNode,
}

mod large;

const MAX_REGIONS: usize = 128;

struct Region {
    start: usize,
    cur: usize,
    end: usize,
}

struct HeapInner {
    regions: [Region; MAX_REGIONS],
    region_count: usize,
    total_bytes: usize,
    allocated_bytes: usize,
    slabs: [*mut FreeNode; SLAB_CLASSES.len()],
    large_free: large::FreeList,
}

impl HeapInner {
    const fn new() -> Self {
        Self {
            regions: [const { Region { start: 0, cur: 0, end: 0 } }; MAX_REGIONS],
            region_count: 0,
            total_bytes: 0,
            allocated_bytes: 0,
            slabs: [null_mut(); SLAB_CLASSES.len()],
            large_free: large::FreeList::new(),
        }
    }

    fn add_region(&mut self, start: usize, end: usize) {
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

    /// Makes one region of the memory below and above a bad range, so that one bad page does not split
    /// the large region. Returns `false` when the range has no free memory at one side.
    fn join(&mut self, hole: Range) -> bool {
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

    /// Takes a page out of the memory that no allocation has reached yet.
    fn cut_region(&mut self, page: usize) -> bool {
        let Some(at) = self.regions[..self.region_count]
            .iter()
            .position(|r| r.cur <= page && page + PAGE_SIZE <= r.end)
        else {
            return false;
        };
        let above = Region { start: page + PAGE_SIZE, cur: page + PAGE_SIZE, end: self.regions[at].end };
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

    /// Takes a page out of use. Returns `false` when an allocation holds it.
    fn cut(&mut self, page: usize) -> bool {
        self.cut_region(page) || unsafe { self.large_free.cut(page) }
    }

    /// Ends a check of memory from the free list. Headers can move into that memory.
    unsafe fn take_large(&mut self, size: usize, align: usize) -> *mut u8 {
        memory_check::take_back_listed();
        unsafe { self.large_free.take(size, align) }
    }

    fn bump_raw(&mut self, size: usize, align: usize) -> *mut u8 {
        self.bump_raw_limit(size, align, usize::MAX)
    }

    fn bump_raw_limit(&mut self, size: usize, align: usize, max_addr: usize) -> *mut u8 {
        let align = align.max(16);
        for i in 0..self.region_count {
            let r = &mut self.regions[i];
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

    fn slab_index(size: usize, align: usize) -> Option<usize> {
        let req = size.max(align);
        for (i, &cls) in SLAB_CLASSES.iter().enumerate() {
            if req <= cls {
                return Some(i);
            }
        }
        None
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
    lock: SpinLock,
    inner: core::cell::UnsafeCell<HeapInner>,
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

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.lock.lock();
        unsafe { (*self.inner.get()).dealloc(ptr, layout) };
        self.lock.unlock();
    }
}

pub struct MemoryStats {
    pub total_bytes: usize,
    pub allocated_bytes: usize,
    pub region_count: usize,
    pub model_arena_cap: usize,
    pub model_arena_used: usize,
}

static MODEL_ARENA_BASE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static MODEL_ARENA_CAP: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static MODEL_ARENA_USED: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static MODEL_WEIGHTS_BASE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static MODEL_WEIGHTS_BYTES: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
/// Set if `quarantine_range` ever rejects an unclosed `ReadWindow`: holds the entire model arena
/// permanently in use (`MODEL_ARENA_USED = MODEL_ARENA_CAP`, no `place_models`) until reboot.
static MODEL_ARENA_HELD_UNQUARANTINED: AtomicBool = AtomicBool::new(false);
static MODEL_ARENA_RELEASE_PENDING: AtomicBool = AtomicBool::new(false);

struct PendingArenaReclaim {
    coord: ModelArenaReclaimCoordinator,
    leave_job: crate::nvgpu_card::SharedCardLeaveJob,
    started_ns: u64,
}

static PENDING_ARENA_RECLAIM: SpinMutex<Option<PendingArenaReclaim>> = SpinMutex::new(None);
static NEXT_SPARSE_VM_ID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);
use cranos_runtime::frame_pool::{ContiguousLease, FRAME_2M, FramePool, GuestFrames, SparseVmId};

static GUEST_RAM: std::sync::Mutex<Option<FramePool>> = std::sync::Mutex::new(None);

fn guest_ram() -> std::sync::MutexGuard<'static, Option<FramePool>> {
    let mut guard = GUEST_RAM.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let base = MODEL_ARENA_BASE.load(Ordering::Acquire);
        let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
        if base != 0 && cap > 0 {
            let mut pool = FramePool::new(base, cap);
            for range in HELD.lock().ranges() {
                for page in (range.start()..range.end()).step_by(PAGE_SIZE) {
                    pool.retire_frame(page, 0);
                }
            }
            pool.place_models();
            *guard = Some(pool);
        }
    }
    guard
}

/// The bad pages that the loader kept away from everybody.
static HELD: SpinMutex<BadPages> = SpinMutex::new(BadPages::new(0));

pub fn held_bad_pages() -> BadPages {
    *HELD.lock()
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

pub fn init(boot_info: &BootInfo) -> MemoryStats {
    let regions = unsafe { boot_info.memory_regions() };
    ALLOCATOR.lock.lock();
    let inner = unsafe { &mut *ALLOCATOR.inner.get() };

    // Keep low 2 MiB untouched for legacy/AP trampoline/ACPI tables.
    const MIN_HEAP_ADDR: u64 = 2 * 1024 * 1024;
    const SMALL: usize = 64 * 1024;
    // A small piece at a bad page joins its neighbors below.
    let at_bad_page = |r: &cranos_boot_info::MemoryRegion| {
        let is_near = |bad: &cranos_boot_info::MemoryRegion| bad.start == r.start + r.len || bad.start + bad.len == r.start;
        regions.iter().any(|bad| bad.note == bad_memory::NOTE && is_near(bad))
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
            let arena_start = (inner.regions[0].cur + heap_reserve + ALIGN_2M - 1) & !(ALIGN_2M - 1);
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
        region_count: inner.region_count,
        model_arena_cap: arena_cap,
        model_arena_used: 0,
    };
    ALLOCATOR.lock.unlock();
    stats
}

pub fn heap_free_bytes() -> usize {
    ALLOCATOR.lock.lock();
    let inner = unsafe { &*ALLOCATOR.inner.get() };
    let mut free = inner.large_free.free_bytes();
    for i in 0..inner.region_count {
        free = free.saturating_add(inner.regions[i].end.saturating_sub(inner.regions[i].cur));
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
        region_count: inner.region_count,
        model_arena_cap: MODEL_ARENA_CAP.load(Ordering::Acquire),
        model_arena_used: MODEL_ARENA_USED.load(Ordering::Acquire),
    };
    ALLOCATOR.lock.unlock();
    stats
}

/// Reserves the reclaimable 2 MiB-aligned physical Model Arena for loading a `.gguf` file.
///
/// Rounds the reservation up to a 2 MiB boundary and zeroes the trailing padding so an IOMMU
/// [`cranos_runtime::iommu_domain::ReadWindow`] over weights covers strictly this model and
/// never shares a 2 MiB page with dense KV or stale bytes from earlier sessions.
pub fn acquire_model_arena(size_bytes: usize) -> Result<u64, &'static str> {
    if MODEL_ARENA_HELD_UNQUARANTINED.load(Ordering::Acquire) {
        return Err("model arena held after failed ReadWindow quarantine; reboot required");
    }
    if MODEL_ARENA_RELEASE_PENDING.load(Ordering::Acquire) {
        return Err("previous model arena release still draining on GPU");
    }
    let base = MODEL_ARENA_BASE.load(Ordering::Acquire);
    let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
    if base == 0 || cap == 0 {
        return Err("no model arena reserved (insufficient RAM)");
    }
    let aligned_bytes = size_bytes
        .max(1)
        .checked_next_multiple_of(FRAME_2M)
        .ok_or("model size exceeds address space")?;
    let mut guests = guest_ram();
    if let Some(pool) = guests.as_mut()
        && MODEL_ARENA_USED.load(Ordering::Acquire) == 0
    {
        pool.place_models();
    }
    let limit = guests.as_ref().map_or(cap, FramePool::model_limit_bytes);
    if aligned_bytes > limit {
        return Err("model exceeds available physical RAM arena");
    }
    let start = base + guests.as_ref().map_or(0, FramePool::model_offset) as u64;
    memory_check::take_back(start, start + aligned_bytes as u64);
    if aligned_bytes > size_bytes {
        // SAFETY: `[start + size_bytes, start + aligned_bytes)` is identity-mapped physical RAM
        // exclusively owned by the model reservation just validated against `FramePool`.
        unsafe {
            core::ptr::write_bytes((start as usize + size_bytes) as *mut u8, 0, aligned_bytes - size_bytes);
        }
    }
    MODEL_WEIGHTS_BASE.store(start, Ordering::Release);
    MODEL_WEIGHTS_BYTES.store(aligned_bytes, Ordering::Release);
    MODEL_ARENA_USED.store(aligned_bytes, Ordering::Release);
    Ok(start)
}

/// Reserves dense KV storage inside the model arena without zeroing it so callers can zero
/// large KV buffers incrementally off Core 0.
///
/// # Safety
/// The BSP must serialize this reservation with model and VM creation. The caller must zero the
/// returned slice before reading it and drop all references before releasing the model arena.
pub unsafe fn reserve_dense_kv_unzeroed(elements: usize) -> Result<&'static mut [u16], &'static str> {
    let guests = guest_ram();
    let (base, capacity) = model_arena_cap_range();
    let offset = guests.as_ref().map_or(0, FramePool::model_offset);
    let (base, capacity) = (base + offset as u64, capacity - offset);
    let used = MODEL_ARENA_USED.load(Ordering::Acquire);
    let limit = guests.as_ref().map_or(capacity, FramePool::model_limit_bytes);
    let vm = capacity.saturating_sub(limit);
    let range = cranos_runtime::dense_kv_range(used, elements, capacity, vm)
        .ok_or("insufficient model arena for dense KV cache")?;
    memory_check::take_back(base + range.start as u64, base + range.end as u64);
    MODEL_ARENA_USED.store(range.end, Ordering::Release);
    drop(guests);
    let ptr = (base as usize + range.start) as *mut u16;
    unsafe { Ok(core::slice::from_raw_parts_mut(ptr, elements)) }
}

/// Append dense KV storage to the session's reservation. Firmware-preloaded
/// weights live outside this arena, so they start with zero bytes reserved.
///
/// # Safety
/// The BSP must serialize this reservation with model and VM creation. Drop
/// the session and all references before releasing or reusing the model arena.
pub unsafe fn reserve_dense_kv(elements: usize) -> Result<&'static mut [u16], &'static str> {
    let slice = unsafe { reserve_dense_kv_unzeroed(elements)? };
    unsafe {
        core::ptr::write_bytes(slice.as_mut_ptr(), 0, elements);
    }
    Ok(slice)
}

fn finalize_model_arena_release_now() {
    MODEL_WEIGHTS_BASE.store(0, Ordering::Release);
    MODEL_WEIGHTS_BYTES.store(0, Ordering::Release);
    if MODEL_ARENA_HELD_UNQUARANTINED.load(Ordering::Acquire) {
        let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
        MODEL_ARENA_USED.store(cap.max(1), Ordering::Release);
        MODEL_ARENA_RELEASE_PENDING.store(false, Ordering::Release);
        crate::kprintln!(
            "[iommu] keeping model arena permanently in use after failed ReadWindow quarantine"
        );
        return;
    }
    MODEL_ARENA_USED.store(0, Ordering::Release);
    if let Some(pool) = guest_ram().as_mut() {
        pool.place_models();
    }
    MODEL_ARENA_RELEASE_PENDING.store(false, Ordering::Release);
}

/// Returns `true` while an asynchronous GPU-service weights-window teardown is still draining
/// and keeping the physical Model Arena pinned against guest VM or model reuse.
pub fn is_model_arena_release_pending() -> bool {
    MODEL_ARENA_RELEASE_PENDING.load(Ordering::Acquire)
}

/// Adopts an already-started non-blocking [`crate::nvgpu_card::SharedCardLeaveJob`] so the
/// physical Model Arena remains pinned until GPU teardown completes off Core 0.
pub fn adopt_pending_leave_job(mut leave_job: crate::nvgpu_card::SharedCardLeaveJob) {
    let mut slot = PENDING_ARENA_RECLAIM.lock();
    if let Some(existing) = slot.as_mut() {
        existing.leave_job.merge_from(&mut leave_job);
        leave_job.disarm();
        return;
    }
    let weights_window_open = crate::iommu::active_gpu_read_window().is_some();
    let arena_used = MODEL_ARENA_USED.load(Ordering::Acquire);
    let mut coord = ModelArenaReclaimCoordinator::new();
    coord.begin_release(arena_used, weights_window_open, true, false);
    *slot = Some(PendingArenaReclaim {
        coord,
        leave_job,
        started_ns: crate::cpu::now_nanos(),
    });
    MODEL_ARENA_RELEASE_PENDING.store(true, Ordering::Release);
}

/// Begins releasing the active Model Arena without stalling Core 0 on shared-GPU unmap RPCs.
///
/// When shared compute or `CardLink` is active, detaches the compute worker via asynchronous
/// `CardClose` and keeps `MODEL_ARENA_USED` and `MODEL_WEIGHTS_*` pinned until
/// [`poll_pending_model_arena_release`] confirms both GPU unmap and hardware IOMMU window close.
pub fn begin_release_model_arena() -> UnloadTimingBreakdown {
    if MODEL_ARENA_RELEASE_PENDING.load(Ordering::Acquire) {
        return UnloadTimingBreakdown {
            gpu_drop_us: 0,
            win_close_us: 0,
            arena_us: 0,
            deferred: true,
        };
    }

    let t0 = crate::cpu::now_nanos();
    let weights_window_open = crate::iommu::active_gpu_read_window().is_some();
    let shared_active = crate::nvgpu_exec::is_shared_compute_ready()
        || crate::nvgpu_exec::is_shared_compute_lost()
        || !crate::gpu_bridge::is_card_link_closed();

    if shared_active
        && let Some(leave_job) = crate::nvgpu_exec::begin_teardown_shared()
    {
        let t1 = crate::cpu::now_nanos();
        let arena_used = MODEL_ARENA_USED.load(Ordering::Acquire);
        let mut coord = ModelArenaReclaimCoordinator::new();
        coord.begin_release(arena_used, weights_window_open, true, false);
        *PENDING_ARENA_RECLAIM.lock() = Some(PendingArenaReclaim {
            coord,
            leave_job,
            started_ns: t0,
        });
        MODEL_ARENA_RELEASE_PENDING.store(true, Ordering::Release);
        let t2 = crate::cpu::now_nanos();
        return UnloadTimingBreakdown {
            gpu_drop_us: 0,
            win_close_us: t1.saturating_sub(t0) / 1_000,
            arena_us: t2.saturating_sub(t1) / 1_000,
            deferred: true,
        };
    }

    if weights_window_open {
        crate::nvgpu_exec::release_shared_weights_window();
        if let Some(w) = crate::iommu::active_gpu_read_window()
            && !crate::iommu::close_gpu_read_window()
        {
            quarantine_model_weights(w);
        }
    }
    let t1 = crate::cpu::now_nanos();
    finalize_model_arena_release_now();
    let t2 = crate::cpu::now_nanos();
    UnloadTimingBreakdown {
        gpu_drop_us: 0,
        win_close_us: t1.saturating_sub(t0) / 1_000,
        arena_us: t2.saturating_sub(t1) / 1_000,
        deferred: false,
    }
}

/// Polls any in-flight asynchronous shared-GPU teardown and returns the physical Model Arena
/// back to the unified frame pool once both GPU unmap and IOMMU close have completed.
/// Returns `true` on the tick that completes a pending release.
pub fn poll_pending_model_arena_release() -> bool {
    if !MODEL_ARENA_RELEASE_PENDING.load(Ordering::Acquire) {
        return false;
    }
    let Some(mut pending) = PENDING_ARENA_RECLAIM.lock().take() else {
        return false;
    };
    if !pending.leave_job.poll() {
        *PENDING_ARENA_RECLAIM.lock() = Some(pending);
        return false;
    }
    let t_unmap_done = crate::cpu::now_nanos();
    let leave_outcome = pending.leave_job.leave_outcome();
    let mut quarantined = pending.leave_job.quarantined();
    if !quarantined
        && let Some(w) = crate::iommu::active_gpu_read_window()
        && !crate::iommu::close_gpu_read_window()
    {
        quarantine_model_weights(w);
        quarantined = true;
    }
    let _ = pending
        .coord
        .finish_gpu_teardown(leave_outcome, !quarantined);
    let t_arena0 = crate::cpu::now_nanos();
    finalize_model_arena_release_now();
    let t_done = crate::cpu::now_nanos();
    let timing = AsyncReclaimTiming {
        gpu_unmap_us: t_unmap_done.saturating_sub(pending.started_ns) / 1_000,
        arena_release_us: t_done.saturating_sub(t_arena0) / 1_000,
        total_us: t_done.saturating_sub(pending.started_ns) / 1_000,
        service_confirmed: pending.coord.service_confirmed(),
        timed_out: pending.coord.timed_out(),
        quarantined,
    };
    let status = if timing.timed_out {
        "deadline expired"
    } else {
        "complete"
    };
    crate::kprintln!(
        "[llm] async model arena reclaim {}: gpu_unmap_us={} arena_release_us={} total_us={} service_confirmed={} timed_out={} quarantined={}",
        status,
        timing.gpu_unmap_us,
        timing.arena_release_us,
        timing.total_us,
        timing.service_confirmed,
        timing.timed_out,
        timing.quarantined,
    );
    true
}

/// Releases the active model arena reservation after dropping `LlmSession`, cooperatively
/// draining any asynchronous GPU teardown before returning (used by reboot/warm-handoff paths).
/// Never frees physical frames while an IOMMU [`cranos_runtime::iommu_domain::ReadWindow`]
/// still exposes them: unmaps/tears down the shared compute window first, and permanently
/// quarantines those frames if the IOMMU fails to confirm close.
pub fn release_model_arena() {
    let _ = begin_release_model_arena();
    if !is_model_arena_release_pending() {
        return;
    }
    let mut last_pump = crate::cpu::now_nanos();
    while is_model_arena_release_pending() {
        if poll_pending_model_arena_release() {
            break;
        }
        let now = crate::cpu::now_nanos();
        if now.saturating_sub(last_pump) >= 4_000_000 {
            crate::fb::pump_live_without_net();
            crate::input::poll_serial();
            last_pump = now;
        }
        crate::tools::tick_gpu_service_once();
        core::hint::spin_loop();
    }
}

/// Returns the weights-only 2 MiB-aligned [`cranos_runtime::iommu_domain::ReadWindow`] for the
/// currently loaded GGUF weights, strictly disjoint from dense KV and guest RAM.
pub fn model_weights_window() -> Option<cranos_runtime::iommu_domain::ReadWindow> {
    let base = MODEL_WEIGHTS_BASE.load(Ordering::Acquire);
    let bytes = MODEL_WEIGHTS_BYTES.load(Ordering::Acquire);
    if base == 0 || bytes == 0 {
        return None;
    }
    cranos_runtime::iommu_domain::ReadWindow::new(base, bytes as u64)
}

/// Permanently quarantines physical weight frames after an IOMMU `close_read_window()` failure so
/// neither future models, dense KV caches, nor guest VMs may ever receive those pages.
/// If `quarantine_range` returns `false`, holds the entire model arena permanently in use until reboot.
pub fn quarantine_model_weights(window: cranos_runtime::iommu_domain::ReadWindow) {
    crate::kprintln!(
        "[iommu] quarantining model weights window {:#x} ({} MiB) after unconfirmed IOMMU close",
        window.hpa(),
        window.bytes() >> 20
    );
    let quarantined = guest_ram()
        .as_mut()
        .is_some_and(|pool| pool.quarantine_range(window.hpa(), window.bytes() as usize));
    if !quarantined {
        MODEL_ARENA_HELD_UNQUARANTINED.store(true, Ordering::Release);
        let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
        MODEL_ARENA_USED.store(cap.max(1), Ordering::Release);
        crate::kprintln!(
            "[iommu] ERROR: quarantine_range refused weights window {:#x} ({} MiB); holding model arena in use until reboot",
            window.hpa(),
            window.bytes() >> 20
        );
        return;
    }
    if MODEL_ARENA_USED.load(Ordering::Acquire) == 0
        && !MODEL_ARENA_HELD_UNQUARANTINED.load(Ordering::Acquire)
        && let Some(pool) = guest_ram().as_mut()
    {
        pool.place_models();
    }
}

/// Model growth and guest reservations share a single unified 2 MiB frame pool lock.
pub fn acquire_vm_arena(size_bytes: usize) -> Result<(u64, ContiguousLease), &'static str> {
    let mut guests = guest_ram();
    let Some(pool) = guests.as_mut() else {
        return Err("no physical arena for micro-VM");
    };
    let lease = pool.reserve_contiguous(MODEL_ARENA_USED.load(Ordering::Acquire), size_bytes)?;
    let start = pool.base_hpa() + lease.offset() as u64;
    memory_check::take_back(start, start + lease.bytes() as u64);
    Ok((start, lease))
}

pub fn vm_arena_accessible(lease: ContiguousLease) -> bool {
    guest_ram()
        .as_ref()
        .is_some_and(|pool| pool.accessible_contiguous(lease))
}

pub fn vm_arena_reserved(lease: ContiguousLease) -> bool {
    guest_ram()
        .as_ref()
        .is_some_and(|pool| pool.contains_contiguous(lease))
}

pub fn release_vm_arena(lease: ContiguousLease) -> bool {
    guest_ram()
        .as_mut()
        .is_some_and(|pool| pool.release_contiguous(lease))
}

pub fn quarantine_vm_arena(lease: ContiguousLease) {
    if let Some(pool) = guest_ram().as_mut() {
        pool.quarantine_contiguous(lease);
    }
}

/// Allocates a fresh owner ID for a demand-paged sparse VM in the unified 2 MiB frame pool.
pub fn next_sparse_vm_id() -> SparseVmId {
    SparseVmId(NEXT_SPARSE_VM_ID.fetch_add(1, Ordering::Relaxed))
}

/// Allocates one 2 MiB physical frame top-down above active GGUF model weights.
pub fn alloc_sparse_guest_frame(vm_id: SparseVmId) -> Option<u64> {
    let mut guests = guest_ram();
    let pool = guests.as_mut()?;
    let frame = pool.alloc_sparse_frame(vm_id, MODEL_ARENA_USED.load(Ordering::Acquire))?;
    memory_check::take_back(frame, frame + BLOCK);
    Some(frame)
}

/// Returns one reclaimed 2 MiB physical frame back to the unified frame pool.
pub fn free_sparse_guest_frame(vm_id: SparseVmId, hpa: u64) -> bool {
    guest_ram()
        .as_mut()
        .is_some_and(|pool| pool.free_sparse_frame(vm_id, hpa))
}

/// Releases all sparse 2 MiB physical frames belonging to `vm_id` on VM exit.
pub fn release_all_sparse_guest_frames(vm_id: SparseVmId) -> usize {
    guest_ram()
        .as_mut()
        .map_or(0, |pool| pool.release_all_sparse(vm_id))
}

/// The memory that comes back with the end of this snapshot. See [`FramePool::kept_alone_bytes`].
pub fn kept_alone_bytes(chunks: &[(usize, u64)]) -> u64 {
    guest_ram().as_mut().map_or(0, |pool| pool.kept_alone_bytes(chunks.iter().map(|&(_, hpa)| hpa)) as u64)
}

/// The memory that a guest has of its own. See [`GuestFrames`].
pub fn guest_frames(vm_id: SparseVmId) -> GuestFrames {
    guest_ram().as_ref().map_or_else(GuestFrames::default, |pool| pool.guest_frames(vm_id))
}

/// The person sees the first picture of this guest now.
pub fn guest_shows_picture(vm_id: SparseVmId) {
    if let Some(pool) = guest_ram().as_mut() {
        pool.guest_shows_picture(vm_id);
    }
}

/// Gives the frames of `chunks` to a snapshot. See [`FramePool::keep_frames`].
pub fn keep_guest_frames(vm_id: SparseVmId, chunks: &[(usize, u64)]) -> bool {
    guest_ram()
        .as_mut()
        .is_some_and(|pool| pool.keep_frames(vm_id, chunks.iter().map(|&(_, hpa)| hpa)))
}

/// A snapshot with these `chunks` ends.
pub fn release_kept_guest_frames(chunks: &[(usize, u64)]) {
    if let Some(pool) = guest_ram().as_mut() {
        pool.release_kept(chunks.iter().map(|&(_, hpa)| hpa));
    }
}

/// Memory that a new guest can get.
pub fn free_guest_ram_bytes() -> usize {
    let used = MODEL_ARENA_USED.load(Ordering::Acquire);
    guest_ram().as_ref().map_or(0, |pool| pool.free_frames(used) * FRAME_2M)
}

/// Actual reserved guest RAM bytes across contiguous leases, sparse demand frames, and quarantine.
pub fn vm_arena_used_bytes() -> usize {
    guest_ram().as_ref().map_or(0, FramePool::used_bytes)
}

/// Bytes currently held by sparse non-contiguous demand-paged guest frames.
pub fn sparse_guest_ram_bytes() -> usize {
    guest_ram().as_ref().map_or(0, FramePool::sparse_bytes)
}

/// Closing a guest can transfer its frames to a snapshot between two requests.
pub fn guest_memory_usage() -> (usize, usize, usize) {
    guest_ram().as_ref().map_or((0, 0, 0), |pool| {
        (pool.used_bytes(), pool.sparse_bytes(), pool.snapshot_bytes())
    })
}

/// Returns `(phys_base, capacity_bytes)` of the 2 MiB-aligned Model Arena (`(0, 0)` if unreserved).
pub fn model_arena_cap_range() -> (u64, usize) {
    (
        MODEL_ARENA_BASE.load(Ordering::Acquire),
        MODEL_ARENA_CAP.load(Ordering::Acquire),
    )
}

/// Returns `(phys_base, capacity_bytes)` when the Model Arena is currently unused
/// (safe for non-destructive full-RAM multi-core torture tests).
pub fn free_arena_range() -> Option<(u64, usize)> {
    let base = MODEL_ARENA_BASE.load(Ordering::Acquire);
    let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
    let used = MODEL_ARENA_USED.load(Ordering::Acquire);
    let vm_used = vm_arena_used_bytes();
    if base != 0 && cap >= (16 << 20) && used == 0 && vm_used == 0 {
        memory_check::take_back(base, base + cap as u64);
        Some((base, cap))
    } else {
        None
    }
}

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

static FAST_ZERO_AVX2: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

#[inline]
fn fast_zero_has_avx2() -> bool {
    let cached = FAST_ZERO_AVX2.load(Ordering::Relaxed);
    if cached != 0 {
        return cached == 2;
    }
    let ok = crate::cpu::detect_features().avx2;
    FAST_ZERO_AVX2.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

#[target_feature(enable = "avx2")]
unsafe fn zero_bytes_avx2_nt(mut dst: *mut u8, mut len: usize) {
    use core::arch::x86_64::{__m256i, _mm_sfence, _mm256_setzero_si256, _mm256_stream_si256};

    let misalign = (dst as usize) & 31;
    if misalign != 0 {
        let head = (32 - misalign).min(len);
        unsafe { core::ptr::write_bytes(dst, 0, head) };
        dst = unsafe { dst.add(head) };
        len -= head;
    }
    let zero = _mm256_setzero_si256();
    let mut ptr = dst as *mut __m256i;
    while len >= 128 {
        unsafe {
            _mm256_stream_si256(ptr, zero);
            _mm256_stream_si256(ptr.add(1), zero);
            _mm256_stream_si256(ptr.add(2), zero);
            _mm256_stream_si256(ptr.add(3), zero);
            ptr = ptr.add(4);
        }
        len -= 128;
    }
    while len >= 32 {
        unsafe {
            _mm256_stream_si256(ptr, zero);
            ptr = ptr.add(1);
        }
        len -= 32;
    }
    _mm_sfence();
    if len > 0 {
        unsafe { core::ptr::write_bytes(ptr as *mut u8, 0, len) };
    }
}

/// Zeroes a physical guest RAM slab using non-temporal AVX2 streaming stores (`vmovntdq` +
/// `sfence`) for buffers >= 4 KiB so multi-GiB VM scrubs avoid cache-line RFO traffic and
/// preserve desktop/browser L1/L2/L3 cache residency.
pub unsafe fn zero_bytes_fast(dst: *mut u8, len: usize) {
    if len >= 4096 && fast_zero_has_avx2() {
        unsafe { zero_bytes_avx2_nt(dst, len) };
    } else if len > 0 {
        unsafe { core::ptr::write_bytes(dst, 0, len) };
    }
}

/// The memory that a check goes over. Allocations hold parts of it.
pub fn check_areas() -> std::vec::Vec<Area> {
    let mut areas = std::vec::Vec::with_capacity(MAX_REGIONS + 1);
    let (base, cap) = model_arena_cap_range();
    ALLOCATOR.lock.lock();
    let inner = unsafe { &*ALLOCATOR.inner.get() };
    // The vector has its memory already. An allocation under this lock would wait for itself.
    for r in &inner.regions[..inner.region_count] {
        areas.push(Area { start: r.start as u64, end: r.end as u64, guests: false });
    }
    ALLOCATOR.lock.unlock();
    if cap > 0 {
        areas.push(Area { start: base, end: base + cap as u64, guests: true });
    }
    areas
}

fn in_arena(address: u64) -> bool {
    let (base, cap) = model_arena_cap_range();
    (base..base + cap as u64).contains(&address)
}

/// Finds the first part of `start..end` that nobody uses and gives it to `claim` before anybody else
/// can get it. The part stays free. Each grant of memory calls [`memory_check::take_back`] first. The
/// last value tells that the part comes from the list of returned memory.
pub fn claim_free(start: u64, end: u64, claim: impl FnOnce(u64, u64, bool)) -> Option<(u64, u64)> {
    if in_arena(start) {
        let guests = guest_ram();
        let used = MODEL_ARENA_USED.load(Ordering::Acquire);
        let free = guests.as_ref().is_some_and(|pool| pool.has_free_frame(start, used));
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

/// Takes a page with a wrong word out of use. In the memory of the guests its whole frame goes, until
/// the next start. Returns `false` when somebody uses the page now.
/// Tells if CranOS can have this page in use. The other pages belong to the firmware and to devices.
pub fn may_use(page: u64) -> bool {
    ALLOCATOR.lock.lock();
    let inner = unsafe { &*ALLOCATOR.inner.get() };
    let ours = inner.regions[..inner.region_count].iter().any(|r| (r.start..r.end).contains(&(page as usize)));
    ALLOCATOR.lock.unlock();
    ours || in_arena(page) || crate::forensics::is_from_loader(page)
}

pub fn retire_page(page: u64) -> bool {
    if in_arena(page) {
        let used = MODEL_ARENA_USED.load(Ordering::Acquire);
        return guest_ram().as_mut().is_some_and(|pool| pool.retire_frame(page, used));
    }
    ALLOCATOR.lock.lock();
    let cut = unsafe { (*ALLOCATOR.inner.get()).cut(page as usize) };
    ALLOCATOR.lock.unlock();
    cut
}
