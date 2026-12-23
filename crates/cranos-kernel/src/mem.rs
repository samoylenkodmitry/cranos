use core::alloc::{GlobalAlloc, Layout};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_boot_info::{BootInfo, MemoryKind};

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

struct Region {
    cur: usize,
    end: usize,
}

struct HeapInner {
    regions: [Region; 128],
    region_count: usize,
    total_bytes: usize,
    allocated_bytes: usize,
    slabs: [*mut FreeNode; SLAB_CLASSES.len()],
    large_free: large::FreeList,
}

impl HeapInner {
    const fn new() -> Self {
        Self {
            regions: [const { Region { cur: 0, end: 0 } }; 128],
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
        if aligned_end <= aligned_start + PAGE_SIZE || self.region_count >= self.regions.len() {
            return;
        }
        self.regions[self.region_count] = Region {
            cur: aligned_start,
            end: aligned_end,
        };
        self.region_count += 1;
        self.total_bytes += aligned_end - aligned_start;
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
                chunk = unsafe { self.large_free.take(chunk_size, PAGE_SIZE) };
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

        let reused = unsafe { self.large_free.take(alloc_size, eff_align) };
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
static NEXT_SPARSE_VM_ID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);
use cranos_runtime::frame_pool::{ContiguousLease, FRAME_2M, FramePool, SparseVmId};

static GUEST_RAM: std::sync::Mutex<Option<FramePool>> = std::sync::Mutex::new(None);

fn guest_ram() -> std::sync::MutexGuard<'static, Option<FramePool>> {
    let mut guard = GUEST_RAM.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let base = MODEL_ARENA_BASE.load(Ordering::Acquire);
        let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
        if base != 0 && cap > 0 {
            *guard = Some(FramePool::new(base, cap));
        }
    }
    guard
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
    for r in regions {
        if r.kind != MemoryKind::Usable {
            continue;
        }
        let start = r.start.max(MIN_HEAP_ADDR);
        let end = r.start.saturating_add(r.len);
        if end > start + 64 * 1024 {
            inner.add_region(start as usize, end as usize);
        }
    }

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
pub fn acquire_model_arena(size_bytes: usize) -> Result<u64, &'static str> {
    let base = MODEL_ARENA_BASE.load(Ordering::Acquire);
    let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
    if base == 0 || cap == 0 {
        return Err("no model arena reserved (insufficient RAM)");
    }
    let guests = guest_ram();
    let limit = guests.as_ref().map_or(cap, FramePool::model_limit_bytes);
    if size_bytes > limit {
        return Err("model exceeds available physical RAM arena");
    }
    MODEL_ARENA_USED.store(size_bytes, Ordering::Release);
    Ok(base)
}

/// Append dense KV storage to the session's reservation. Firmware-preloaded
/// weights live outside this arena, so they start with zero bytes reserved.
///
/// # Safety
/// The BSP must serialize this reservation with model and VM creation. Drop
/// the session and all references before releasing or reusing the model arena.
pub unsafe fn reserve_dense_kv(elements: usize) -> Result<&'static mut [u16], &'static str> {
    let guests = guest_ram();
    let (base, capacity) = model_arena_cap_range();
    let used = MODEL_ARENA_USED.load(Ordering::Acquire);
    let limit = guests.as_ref().map_or(capacity, FramePool::model_limit_bytes);
    let vm = capacity.saturating_sub(limit);
    let range = cranos_runtime::dense_kv_range(used, elements, capacity, vm)
        .ok_or("insufficient model arena for dense KV cache")?;
    MODEL_ARENA_USED.store(range.end, Ordering::Release);
    drop(guests);
    let ptr = (base as usize + range.start) as *mut u16;
    unsafe {
        core::ptr::write_bytes(ptr, 0, elements);
        Ok(core::slice::from_raw_parts_mut(ptr, elements))
    }
}

/// Releases the active model arena reservation after dropping `LlmSession`.
pub fn release_model_arena() {
    MODEL_ARENA_USED.store(0, Ordering::Release);
}

/// Model growth and guest reservations share a single unified 2 MiB frame pool lock.
pub fn acquire_vm_arena(size_bytes: usize) -> Result<(u64, ContiguousLease), &'static str> {
    let mut guests = guest_ram();
    let Some(pool) = guests.as_mut() else {
        return Err("no physical arena for micro-VM");
    };
    let lease = pool.reserve_contiguous(MODEL_ARENA_USED.load(Ordering::Acquire), size_bytes)?;
    Ok((pool.base_hpa() + lease.offset() as u64, lease))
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
    pool.alloc_sparse_frame(vm_id, MODEL_ARENA_USED.load(Ordering::Acquire))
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
    guest_ram().as_ref().map_or(0, |pool| pool.free_frames_above(used) * FRAME_2M)
}

/// Actual reserved guest RAM bytes across contiguous leases, sparse demand frames, and quarantine.
pub fn vm_arena_used_bytes() -> usize {
    guest_ram().as_ref().map_or(0, FramePool::used_bytes)
}

/// Bytes currently held by sparse non-contiguous demand-paged guest frames.
pub fn sparse_guest_ram_bytes() -> usize {
    guest_ram().as_ref().map_or(0, FramePool::sparse_bytes)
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
