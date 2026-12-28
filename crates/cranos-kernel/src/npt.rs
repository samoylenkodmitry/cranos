//! Dynamic 4-level AMD `NPT` (Nested Page Table) page-table allocator and transition engine.
//!
//! Consumes validated [`NptDiff`] and [`NptSpan`] plans from [`cranos_runtime::npt_plan`] to
//! map guest RAM (2 MiB WB leaves), PCIe passthrough BARs (2 MiB/4 KiB WC/UC/RO leaves with
//! 4 KiB MSI-X trap holes), and future host-visible Venus blobs while guaranteeing:
//! - Guest RAM `[0, ram_end)` is immutable after construction (no BAR or blob diff can clobber it).
//! - Unmaps execute and issue a full fence + TLB flush callback before any replacement mapping. When a
//!   `flush_tlb` callback returns, no processor of the guest uses an entry that left the table, see
//!   [`cranos_runtime::page_change`].
//! - Dynamically allocated PDPT/PD/PT pages live in CranOS's identity-mapped 4 KiB slab and are
//!   reclaimed automatically on [`Drop`] once `VMRUN` has exited.

use alloc::alloc::{Layout, alloc_zeroed};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::{AtomicU64, Ordering, fence};

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::{GuestRamLayout, HIGH_RAM_GPA_BASE};
use cranos_runtime::kernel_core_npt_fat32_hotpath::InlineKeySet;
use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    bitmap_word_mask, fmt_npt_cow_frame_align_err, fmt_npt_cow_ram_align_err,
    fmt_npt_diff_pages_limit_err, fmt_npt_guest_ram_align_err, fmt_npt_invalid_dynamic_range_err,
    fmt_npt_invalid_page_alloc_err, fmt_npt_live_pages_limit_err, fmt_npt_range_overlaps_ram_err,
    fmt_npt_snapshot_chunk_oob_err, fmt_npt_snapshot_frame_align_err, fmt_npt_span_too_many_err,
    fmt_npt_sparse_frame_align_err, fmt_npt_sparse_ram_align_err, fmt_npt_unexpected_1g_leaf_err,
    fmt_npt_untracked_table_page_err,
};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::{
    npt_range_word_masks, npt_unmap_2m_batch_run, npt_visit_set_bits_in_word,
};
use cranos_runtime::npt_plan::{NptDiff, NptPageSize, NptSpan, PAGE_2M, PAGE_4K};
use cranos_runtime::page_change;
use cranos_runtime::page_copies::{PAGES, PageCopies, PageSet, Step};

const NPT_PRESENT: u64 = 1 << 0;
const NPT_WRITABLE: u64 = 1 << 1;
const NPT_USER: u64 = 1 << 2;
const NPT_DIRTY: u64 = 1 << 6;
const NPT_PS_HUGE: u64 = 1 << 7;
const NPT_TABLE_FLAGS: u64 = NPT_PRESENT | NPT_WRITABLE | NPT_USER;
const NPT_ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;
const MAX_CANONICAL_GPA: u64 = 1u64 << 48;
const MAX_DIFF_TABLE_PAGES: usize = 4096;
const MAX_LIVE_TABLE_PAGES: usize = 4096;

#[repr(C, align(4096))]
struct NptPage([u64; 512]);

#[inline]
pub(crate) unsafe fn zero_page_2m(hpa: u64) {
    #[cfg(not(test))]
    unsafe {
        crate::mem::zero_bytes_fast(hpa as *mut u8, PAGE_2M as usize);
    }
    #[cfg(test)]
    unsafe {
        core::ptr::write_bytes(hpa as *mut u8, 0, PAGE_2M as usize);
    }
}

fn alloc_zeroed_page() -> Result<Box<NptPage>, String> {
    let layout = Layout::new::<NptPage>();
    let ptr = unsafe { alloc_zeroed(layout) as *mut NptPage };
    if ptr.is_null() {
        return Err(String::from("out of memory allocating 4 KiB NPT page"));
    }
    let pa = ptr as u64;
    if !pa.is_multiple_of(PAGE_4K) || (pa & !NPT_ADDR_MASK) != 0 {
        // Reconstruct Box so allocation is freed before returning error.
        let _ = unsafe { Box::from_raw(ptr) };
        return Err(fmt_npt_invalid_page_alloc_err(pa));
    }
    Ok(unsafe { Box::from_raw(ptr) })
}

/// Lock-free 1-bit-per-2MiB-chunk tracker for demand-zeroed guest RAM so host DMA paths can
/// verify a target GPA range is already zeroed & NPT-mapped in ~2 ns without locking `NptTable`.
pub struct DemandRamBitmap {
    ram: GuestRamLayout,
    chunk_count: usize,
    bits: Box<[AtomicU64]>,
}

impl DemandRamBitmap {
    fn new(ram: GuestRamLayout, pre_mapped_chunks: usize) -> Self {
        let chunk_count = (ram.total_bytes() / PAGE_2M) as usize;
        let words = chunk_count.div_ceil(64);
        let mut vec = Vec::with_capacity(words);
        for w in 0..words {
            let base = w * 64;
            let val = if base + 64 <= pre_mapped_chunks {
                u64::MAX
            } else if base < pre_mapped_chunks {
                (1u64 << (pre_mapped_chunks - base)) - 1
            } else {
                0
            };
            vec.push(AtomicU64::new(val));
        }
        Self {
            ram,
            chunk_count,
            bits: vec.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn is_chunk_mapped(&self, chunk_idx: usize) -> bool {
        if chunk_idx >= self.chunk_count {
            return true;
        }
        let word = self.bits[chunk_idx >> 6].load(Ordering::Acquire);
        (word & (1u64 << (chunk_idx & 63))) != 0
    }

    #[inline]
    fn mark_chunk_mapped(&self, chunk_idx: usize) {
        if chunk_idx < self.chunk_count {
            self.bits[chunk_idx >> 6].fetch_or(1u64 << (chunk_idx & 63), Ordering::Release);
        }
    }

    #[inline]
    fn clear_chunk_mapped(&self, chunk_idx: usize) {
        if chunk_idx < self.chunk_count {
            self.bits[chunk_idx >> 6].fetch_and(!(1u64 << (chunk_idx & 63)), Ordering::Release);
        }
    }

    /// Returns `true` when at least one valid 2 MiB chunk `< chunk_count` is currently unmapped.
    #[inline]
    pub fn has_any_unmapped(&self) -> bool {
        for (idx, word) in self.bits.iter().enumerate() {
            let mask = bitmap_word_mask(idx, self.chunk_count);
            if mask != 0 && (word.load(Ordering::Acquire) & mask) != mask {
                return true;
            }
        }
        false
    }

    /// Returns `true` when at least one valid 2 MiB chunk `< chunk_count` is currently mapped.
    #[inline]
    pub fn has_any_mapped(&self) -> bool {
        for (idx, word) in self.bits.iter().enumerate() {
            let mask = bitmap_word_mask(idx, self.chunk_count);
            if mask != 0 && (word.load(Ordering::Acquire) & mask) != 0 {
                return true;
            }
        }
        false
    }

    /// Counts how many valid 2 MiB chunks currently have their bit set.
    #[inline]
    pub fn count_mapped(&self) -> usize {
        let mut total = 0usize;
        for (idx, word) in self.bits.iter().enumerate() {
            let mask = bitmap_word_mask(idx, self.chunk_count);
            if mask != 0 {
                total += (word.load(Ordering::Acquire) & mask).count_ones() as usize;
            }
        }
        total
    }

    /// Returns `true` when every 2 MiB guest RAM chunk overlapping `[gpa, gpa + len)` is already
    /// zeroed and mapped in NPT. Out-of-RAM GPAs return `true` (not demand-paged RAM).
    #[inline]
    pub fn is_range_mapped(&self, gpa: u64, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        let Some(start_off) = self.ram.gpa_to_offset(gpa, len) else {
            return true;
        };
        let first = start_off >> 21;
        if first >= self.chunk_count {
            return true;
        }
        let last = ((start_off + len - 1) >> 21).min(self.chunk_count - 1);
        let (w_first, w_last, head_mask, tail_mask) = npt_range_word_masks(first, last);
        if w_first == w_last {
            return (self.bits[w_first].load(Ordering::Acquire) & head_mask) == head_mask;
        }
        if (self.bits[w_first].load(Ordering::Acquire) & head_mask) != head_mask {
            return false;
        }
        for w in (w_first + 1)..w_last {
            if self.bits[w].load(Ordering::Acquire) != u64::MAX {
                return false;
            }
        }
        (self.bits[w_last].load(Ordering::Acquire) & tail_mask) == tail_mask
    }

    /// Returns `true` when any 2 MiB guest RAM chunk overlapping `[gpa, gpa + len)` has its bit set.
    /// Out-of-RAM GPAs return `false`.
    #[inline]
    pub fn any_in_range_mapped(&self, gpa: u64, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let Some(start_off) = self.ram.gpa_to_offset(gpa, len) else {
            return false;
        };
        let first = start_off >> 21;
        if first >= self.chunk_count {
            return false;
        }
        let last = ((start_off + len - 1) >> 21).min(self.chunk_count - 1);
        let (w_first, w_last, head_mask, tail_mask) = npt_range_word_masks(first, last);
        if w_first == w_last {
            return (self.bits[w_first].load(Ordering::Acquire) & head_mask) != 0;
        }
        if (self.bits[w_first].load(Ordering::Acquire) & head_mask) != 0 {
            return true;
        }
        for w in (w_first + 1)..w_last {
            if self.bits[w].load(Ordering::Acquire) != 0 {
                return true;
            }
        }
        (self.bits[w_last].load(Ordering::Acquire) & tail_mask) != 0
    }
}

const NO_MEMORY: &str = "out of physical 2 MiB frames for CoW write fault";

fn copy_page(table: &GuestMemTable, piece: usize, page: usize, to: u64) -> Result<(), String> {
    let from = table
        .page_hpa(piece, page)
        .ok_or("internal NPT error: a shared page has no place")?;
    unsafe { core::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, PAGE_4K as usize) };
    Ok(())
}

// Flat sorted directory of owned 4 KiB NPT hierarchy pages keyed by physical address.
// Eliminates tree internal-node allocations and pointer chasing on
// `VMEXIT_NPF`, CoW faults, and `dynamic_hpa` walks.
struct NptPageDir(Vec<(u64, Box<NptPage>)>);

impl NptPageDir {
    fn with_capacity(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }

    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn get(&self, pa: &u64) -> Option<&NptPage> {
        let idx = self.0.binary_search_by_key(pa, |&(k, _)| k).ok()?;
        Some(&self.0[idx].1)
    }

    #[inline]
    fn get_mut(&mut self, pa: &u64) -> Option<&mut NptPage> {
        let idx = self.0.binary_search_by_key(pa, |&(k, _)| k).ok()?;
        Some(&mut self.0[idx].1)
    }

    fn insert(&mut self, pa: u64, page: Box<NptPage>) {
        match self.0.binary_search_by_key(&pa, |&(k, _)| k) {
            Ok(idx) => self.0[idx].1 = page,
            Err(idx) => self.0.insert(idx, (pa, page)),
        }
    }

    fn remove(&mut self, pa: &u64) -> Option<Box<NptPage>> {
        let idx = self.0.binary_search_by_key(pa, |&(k, _)| k).ok()?;
        Some(self.0.remove(idx).1)
    }
}

/// Owned 4-level AMD NPT hierarchy supporting mixed 2 MiB and 4 KiB mappings across 48-bit GPAs.
pub struct NptTable {
    pml4: Box<NptPage>,
    pages: NptPageDir,
    // Pages that left the table. A processor can read them until the next `flush_tlb` returns.
    old_pages: Vec<Box<NptPage>>,
    ram: GuestRamLayout,
    mem_table: Arc<GuestMemTable>,
    demand: Option<Arc<DemandRamBitmap>>,
    cow_shared: Option<Arc<DemandRamBitmap>>,
    demand_faults: u64,
    cow_faults: u64,
    small: Option<PageCopies>,
    copy_frames: u64,
    others_leave: Option<Box<dyn Fn() + Send + Sync>>,
}

impl NptTable {
    /// Builds a fresh NPT mapping all guest RAM upfront across `[0, low_bytes)` and high RAM
    /// via 2 MiB Write-Back leaf PDEs (required when an IOMMU hardware device can DMA directly).
    pub fn new_guest_ram(guest_hpa: u64, size_bytes: usize) -> Result<Self, String> {
        Self::new_guest_ram_inner(guest_hpa, size_bytes, None)
    }

    /// Builds a demand-zeroed NPT over a contiguous slab that maps only `[0, initial_mapped_bytes)`
    /// upfront (caller must zero that prefix) and lazily zeroes + maps each remaining 2 MiB chunk.
    pub fn new_guest_ram_demand(
        guest_hpa: u64,
        size_bytes: usize,
        initial_mapped_bytes: usize,
    ) -> Result<Self, String> {
        Self::new_guest_ram_inner(guest_hpa, size_bytes, Some(initial_mapped_bytes))
    }

    /// Builds a sparse non-contiguous 2 MiB demand-zeroed NPT allocating ONLY the initial boot
    /// prefix frames via `alloc_frame()`, zeroing each frame and recording its HPA in
    /// [`GuestMemTable`] so untouched virtual RAM consumes zero physical frames.
    pub fn new_guest_ram_sparse(
        size_bytes: usize,
        initial_mapped_bytes: usize,
        mut alloc_frame: impl FnMut() -> Option<u64>,
    ) -> Result<Self, String> {
        let size_u64 = size_bytes as u64;
        if size_bytes == 0 || !size_u64.is_multiple_of(PAGE_2M) {
            return Err(fmt_npt_sparse_ram_align_err(size_u64));
        }
        let ram = GuestRamLayout::new(size_bytes);
        let total_chunks = (ram.total_bytes() / PAGE_2M) as usize;
        let clamped = (initial_mapped_bytes as u64).min(ram.low_bytes());
        let pre_chunks = ((clamped / PAGE_2M) as usize).max(1).min(total_chunks);
        let mem_table = Arc::new(GuestMemTable::sparse(size_bytes));
        let demand = Some(Arc::new(DemandRamBitmap::new(ram, pre_chunks)));
        let low_gibs = ram.low_bytes().div_ceil(1u64 << 30) as usize;
        let high_gibs = if ram.has_high_ram() {
            ram.high_bytes().div_ceil(1u64 << 30) as usize
        } else {
            0
        };
        let mut table = Self {
            pml4: alloc_zeroed_page()?,
            pages: NptPageDir::with_capacity(1 + low_gibs + high_gibs),
            old_pages: Vec::new(),
            ram,
            mem_table,
            demand,
            cow_shared: None,
            demand_faults: 0,
            cow_faults: 0,
            small: None,
            copy_frames: 0,
            others_leave: None,
        };
        for gib in 0..ram.low_bytes().div_ceil(1u64 << 30) {
            table.ensure_pd_pa(gib << 30, None)?;
        }
        if ram.has_high_ram() {
            for gib in 0..ram.high_bytes().div_ceil(1u64 << 30) {
                table.ensure_pd_pa(HIGH_RAM_GPA_BASE + (gib << 30), None)?;
            }
        }
        let low_chunks = (ram.low_bytes() / PAGE_2M) as usize;
        for i in 0..pre_chunks {
            let hpa = alloc_frame()
                .ok_or_else(|| String::from("insufficient physical 2 MiB frames for guest boot"))?;
            if !hpa.is_multiple_of(PAGE_2M) {
                return Err(fmt_npt_sparse_frame_align_err(hpa));
            }
            unsafe {
                zero_page_2m(hpa);
            }
            table.mem_table.set_chunk_hpa(i, hpa);
            let gpa = if i < low_chunks {
                (i as u64) * PAGE_2M
            } else {
                HIGH_RAM_GPA_BASE + ((i - low_chunks) as u64) * PAGE_2M
            };
            let entry = (hpa & NPT_ADDR_MASK) | NPT_TABLE_FLAGS | NPT_PS_HUGE;
            table.install_2m_leaf(gpa, entry, None)?;
        }
        fence(Ordering::SeqCst);
        Ok(table)
    }

    /// Builds a sparse 2 MiB AMD NPT backed by immutable shared snapshot frames mapped
    /// **READ-ONLY** (`NPT_WRITABLE = 0`). Guest reads execute at full native speed with zero
    /// VMExits; guest writes trigger `VMEXIT_NPF` (`P=1, W=1`) and copy-on-write ONLY the
    /// mutated 2 MiB chunk via [`Self::fault_cow_write_with`].
    pub fn new_guest_ram_cow_snapshot(
        size_bytes: usize,
        snapshot_chunks: &[(usize, u64)],
    ) -> Result<Self, String> {
        let size_u64 = size_bytes as u64;
        if size_bytes == 0 || !size_u64.is_multiple_of(PAGE_2M) {
            return Err(fmt_npt_cow_ram_align_err(size_u64));
        }
        let ram = GuestRamLayout::new(size_bytes);
        let total_chunks = (ram.total_bytes() / PAGE_2M) as usize;
        let mem_table = Arc::new(GuestMemTable::sparse(size_bytes));
        let demand = Arc::new(DemandRamBitmap::new(ram, 0));
        let cow_shared = Arc::new(DemandRamBitmap::new(ram, 0));
        let low_gibs = ram.low_bytes().div_ceil(1u64 << 30) as usize;
        let high_gibs = if ram.has_high_ram() {
            ram.high_bytes().div_ceil(1u64 << 30) as usize
        } else {
            0
        };
        let mut table = Self {
            pml4: alloc_zeroed_page()?,
            pages: NptPageDir::with_capacity(1 + low_gibs + high_gibs),
            old_pages: Vec::new(),
            ram,
            mem_table,
            demand: Some(demand),
            cow_shared: Some(cow_shared),
            demand_faults: 0,
            cow_faults: 0,
            small: None,
            copy_frames: 0,
            others_leave: None,
        };
        for gib in 0..ram.low_bytes().div_ceil(1u64 << 30) {
            table.ensure_pd_pa(gib << 30, None)?;
        }
        if ram.has_high_ram() {
            for gib in 0..ram.high_bytes().div_ceil(1u64 << 30) {
                table.ensure_pd_pa(HIGH_RAM_GPA_BASE + (gib << 30), None)?;
            }
        }
        let low_chunks = (ram.low_bytes() / PAGE_2M) as usize;
        for &(chunk_idx, ro_hpa) in snapshot_chunks {
            if chunk_idx >= total_chunks {
                return Err(fmt_npt_snapshot_chunk_oob_err(chunk_idx));
            }
            if !ro_hpa.is_multiple_of(PAGE_2M) {
                return Err(fmt_npt_snapshot_frame_align_err(ro_hpa));
            }
            table.mem_table.set_shared_chunk_hpa(chunk_idx, ro_hpa);
            let gpa = if chunk_idx < low_chunks {
                (chunk_idx as u64) * PAGE_2M
            } else {
                HIGH_RAM_GPA_BASE + ((chunk_idx - low_chunks) as u64) * PAGE_2M
            };
            // Map strictly READ-ONLY (no NPT_WRITABLE) so writes fault into CoW!
            let ro_entry = (ro_hpa & NPT_ADDR_MASK) | NPT_PRESENT | NPT_USER | NPT_PS_HUGE;
            table.install_2m_leaf(gpa, ro_entry, None)?;
            if let Some(ref bm) = table.demand {
                bm.mark_chunk_mapped(chunk_idx);
            }
            if let Some(ref cbm) = table.cow_shared {
                cbm.mark_chunk_mapped(chunk_idx);
            }
        }
        fence(Ordering::SeqCst);
        Ok(table)
    }

    fn new_guest_ram_inner(
        guest_hpa: u64,
        size_bytes: usize,
        demand_initial_bytes: Option<usize>,
    ) -> Result<Self, String> {
        let size_u64 = size_bytes as u64;
        if size_bytes == 0
            || !guest_hpa.is_multiple_of(PAGE_2M)
            || !size_u64.is_multiple_of(PAGE_2M)
        {
            return Err(fmt_npt_guest_ram_align_err(guest_hpa, size_u64));
        }
        let ram = GuestRamLayout::new(size_bytes);
        let total_chunks = (ram.total_bytes() / PAGE_2M) as usize;
        let pre_chunks = match demand_initial_bytes {
            Some(init_bytes) => {
                let clamped = (init_bytes as u64).min(ram.low_bytes());
                ((clamped / PAGE_2M) as usize).max(1).min(total_chunks)
            }
            None => total_chunks,
        };
        let demand =
            (pre_chunks < total_chunks).then(|| Arc::new(DemandRamBitmap::new(ram, pre_chunks)));
        let mem_table = Arc::new(GuestMemTable::linear(guest_hpa, size_bytes));
        let low_gibs = ram.low_bytes().div_ceil(1u64 << 30) as usize;
        let high_gibs = if ram.has_high_ram() {
            ram.high_bytes().div_ceil(1u64 << 30) as usize
        } else {
            0
        };
        let mut table = Self {
            pml4: alloc_zeroed_page()?,
            pages: NptPageDir::with_capacity(1 + low_gibs + high_gibs),
            old_pages: Vec::new(),
            ram,
            mem_table,
            demand,
            cow_shared: None,
            demand_faults: 0,
            cow_faults: 0,
            small: None,
            copy_frames: 0,
            others_leave: None,
        };
        // Pre-allocate PD pages for every 1 GiB region overlapping guest RAM so lazy 2 MiB
        // `fault_demand_ram` calls perform zero heap allocations inside VMEXIT_NPF.
        for gib in 0..ram.low_bytes().div_ceil(1u64 << 30) {
            table.ensure_pd_pa(gib << 30, None)?;
        }
        if ram.has_high_ram() {
            for gib in 0..ram.high_bytes().div_ceil(1u64 << 30) {
                table.ensure_pd_pa(HIGH_RAM_GPA_BASE + (gib << 30), None)?;
            }
        }
        let low_chunks = (ram.low_bytes() / PAGE_2M) as usize;
        let map_low = pre_chunks.min(low_chunks);
        for i in 0..map_low {
            let gpa = (i as u64) * PAGE_2M;
            let hpa = guest_hpa + gpa;
            let entry = (hpa & NPT_ADDR_MASK) | NPT_TABLE_FLAGS | NPT_PS_HUGE;
            table.install_2m_leaf(gpa, entry, None)?;
        }
        if pre_chunks > low_chunks {
            let map_high = pre_chunks - low_chunks;
            for i in 0..map_high {
                let gpa = HIGH_RAM_GPA_BASE + (i as u64) * PAGE_2M;
                let hpa = guest_hpa + ram.low_bytes() + (i as u64) * PAGE_2M;
                let entry = (hpa & NPT_ADDR_MASK) | NPT_TABLE_FLAGS | NPT_PS_HUGE;
                table.install_2m_leaf(gpa, entry, None)?;
            }
        }
        fence(Ordering::SeqCst);
        Ok(table)
    }

    /// Returns the lock-free guest GPA->HPA translation table shared across vCPUs and DMA paths.
    pub fn mem_table(&self) -> Arc<GuestMemTable> {
        self.mem_table.clone()
    }

    /// Returns the lock-free demand-zero bitmap if this NPT uses lazy 2 MiB RAM zeroing.
    pub fn demand_bitmap(&self) -> Option<Arc<DemandRamBitmap>> {
        self.demand.clone()
    }

    /// Returns the lock-free CoW read-only snapshot bitmap if this NPT is a CoW snapshot fork.
    pub fn cow_bitmap(&self) -> Option<Arc<DemandRamBitmap>> {
        self.cow_shared.clone()
    }

    /// Number of 2 MiB guest RAM chunks lazily zeroed and mapped after boot.
    pub fn demand_fault_count(&self) -> u64 {
        self.demand_faults
    }

    /// Number of 2 MiB read-only shared snapshot chunks privatized via Copy-on-Write.
    pub fn cow_fault_count(&self) -> u64 {
        self.cow_faults
    }

    /// The guest can still ask CranOS for memory: a piece is new or belongs to a copy.
    pub fn can_grow(&self) -> bool {
        let new = self
            .demand
            .as_deref()
            .is_some_and(DemandRamBitmap::has_any_unmapped);
        new || self
            .cow_shared
            .as_deref()
            .is_some_and(DemandRamBitmap::has_any_mapped)
    }

    /// The guest can read and write this page. Two processors can meet the same missing page, and the second
    /// one finds it here.
    pub fn is_private_ram(&self, gpa: u64) -> bool {
        self.ram.gpa_to_offset(gpa, 1).is_some_and(|offset| {
            self.demand
                .as_ref()
                .is_none_or(|demand| demand.is_chunk_mapped(offset >> 21))
                && !self.is_cow_gpa(gpa)
        })
    }

    /// Returns `true` when the 2 MiB chunk containing `gpa` is currently mapped read-only CoW.
    pub fn is_cow_gpa(&self, gpa: u64) -> bool {
        let Some(off) = self.ram.gpa_to_offset(gpa, 1) else {
            return false;
        };
        let chunk_idx = off >> 21;
        self.cow_shared
            .as_ref()
            .is_some_and(|bm| chunk_idx < bm.chunk_count && bm.is_chunk_mapped(chunk_idx))
    }

    /// Returns the immutable source snapshot HPA for a CoW chunk so an SMP vCPU can allocate
    /// and copy the 2 MiB private frame outside `NptTable`'s lock.
    pub fn cow_source_hpa(&self, gpa: u64) -> Option<u64> {
        let off = self.ram.gpa_to_offset(gpa, 1)?;
        let chunk_idx = off >> 21;
        if !self
            .cow_shared
            .as_ref()
            .is_some_and(|bm| chunk_idx < bm.chunk_count && bm.is_chunk_mapped(chunk_idx))
        {
            return None;
        }
        self.mem_table.chunk_hpa(chunk_idx)
    }

    /// Visits every currently mapped `(chunk_idx, gpa, hpa)` 2 MiB guest RAM chunk with zero
    /// heap allocations.
    pub fn visit_mapped_chunks(&self, mut visitor: impl FnMut(usize, u64, u64)) {
        let total = (self.ram.total_bytes() / PAGE_2M) as usize;
        let low_chunks = (self.ram.low_bytes() / PAGE_2M) as usize;
        let mut emit = |chunk_idx: usize| {
            let Some(hpa) = self.mem_table.chunk_hpa(chunk_idx) else {
                return;
            };
            if hpa == 0 {
                return;
            }
            let gpa = if chunk_idx < low_chunks {
                (chunk_idx as u64) * PAGE_2M
            } else {
                HIGH_RAM_GPA_BASE + ((chunk_idx - low_chunks) as u64) * PAGE_2M
            };
            visitor(chunk_idx, gpa, hpa);
        };
        if let Some(ref bm) = self.demand {
            let limit = total.min(bm.chunk_count);
            for (word_idx, word) in bm.bits.iter().enumerate() {
                npt_visit_set_bits_in_word(
                    word_idx,
                    word.load(Ordering::Acquire),
                    limit,
                    &mut emit,
                );
            }
        } else {
            for chunk_idx in 0..total {
                emit(chunk_idx);
            }
        }
    }

    /// Populates `out` with all currently mapped `(chunk_idx, gpa, hpa)` 2 MiB guest RAM chunks,
    /// reusing `out`'s existing heap capacity.
    pub fn mapped_chunks_into(&self, out: &mut Vec<(usize, u64, u64)>) {
        out.clear();
        let expected = match self.demand.as_ref() {
            Some(bm) => bm.count_mapped(),
            None => (self.ram.total_bytes() / PAGE_2M) as usize,
        };
        out.reserve(expected);
        self.visit_mapped_chunks(|chunk_idx, gpa, hpa| out.push((chunk_idx, gpa, hpa)));
    }

    /// Returns all currently mapped `(chunk_idx, gpa, hpa)` 2 MiB guest RAM chunks.
    pub fn mapped_chunks(&self) -> Vec<(usize, u64, u64)> {
        let mut out = Vec::new();
        self.mapped_chunks_into(&mut out);
        out
    }

    /// Returns the total guest RAM size covered by this NPT.
    pub fn total_ram_bytes(&self) -> usize {
        self.ram.total_bytes() as usize
    }

    /// A guest with more than one processor. `leave` returns when no processor is inside the guest. The caller
    /// of each change holds the lock without which no processor goes in again. So a processor never sees the old
    /// place of a page after another one wrote to the new place.
    pub fn with_others(mut self, leave: impl Fn() + Send + Sync + 'static) -> Self {
        self.others_leave = Some(Box::new(leave));
        self
    }

    /// Call it before a change that takes the place of an entry.
    pub fn others_leave(&self) {
        if let Some(leave) = &self.others_leave {
            leave();
        }
    }

    /// Lets a container copy small groups of pages, see [`cranos_runtime::page_copies`]. Only for a guest
    /// whose loop owns this table. The copy of a page is not safe beside a running processor, so a guest with more of
    /// them needs [`Self::with_others`] too. No caller may take the pieces of such a guest away or store them.
    pub fn with_small_copies(mut self) -> Self {
        self.small = Some(PageCopies::default());
        self
    }

    /// The memory that the copies of this container took.
    pub fn copied_bytes(&self) -> u64 {
        self.copy_frames * PAGE_2M
    }

    fn copy_pages(
        &mut self,
        gpa: u64,
        alloc_frame: impl FnOnce() -> Option<u64>,
        mut flush_tlb: impl FnMut(),
    ) -> Result<bool, String> {
        let (Some(offset), Some(small)) = (self.ram.gpa_to_offset(gpa, 1), self.small.as_mut())
        else {
            return Ok(false);
        };
        let piece = offset >> 21;
        match small.step(piece, (offset >> 12) % PAGES) {
            // The processor used an old entry of its TLB.
            Step::Nothing => {
                flush_tlb();
                Ok(true)
            }
            // The processors of the guest write into the private pages of this piece.
            Step::Join => {
                self.others_leave();
                self.copy_piece(piece, gpa, alloc_frame, flush_tlb)
            }
            Step::Copy(pages) => {
                self.others_leave();
                self.copy_some(piece, gpa, pages, alloc_frame)?;
                flush_tlb();
                Ok(true)
            }
        }
    }

    fn copy_piece(
        &mut self,
        piece: usize,
        gpa: u64,
        alloc_frame: impl FnOnce() -> Option<u64>,
        flush_tlb: impl FnMut(),
    ) -> Result<bool, String> {
        let to = alloc_frame().ok_or_else(|| String::from(NO_MEMORY))?;
        self.copy_frames += 1;
        for page in 0..PAGES {
            copy_page(&self.mem_table, piece, page, to + page as u64 * PAGE_4K)?;
        }
        let mem_table = &self.mem_table;
        if let Some(small) = self.small.as_mut() {
            small.joined(piece, |page| mem_table.page_hpa(piece, page));
        }
        self.commit_cow_frame(gpa, to, flush_tlb)
    }

    fn copy_some(
        &mut self,
        piece: usize,
        gpa: u64,
        pages: impl ExactSizeIterator<Item = usize>,
        alloc_frame: impl FnOnce() -> Option<u64>,
    ) -> Result<(), String> {
        const NO_TABLE: &str = "internal NPT error: no table of the copies";
        let start = gpa & !(PAGE_2M - 1);
        // The steps that can fail come first.
        let pd = self.ensure_pd_pa(start, None)?;
        let pt_pa = self.ensure_pt_pa(pd, ((gpa >> 21) & 511) as usize, None)?;
        let mut took_frame = false;
        let counted = || alloc_frame().inspect(|_| took_frame = true);
        let has_place = self
            .small
            .as_mut()
            .ok_or(NO_TABLE)?
            .reserve(pages.len(), counted);
        self.copy_frames += u64::from(took_frame);
        if !has_place || !(self.mem_table.is_split(piece) || self.mem_table.split_chunk(piece)) {
            return Err(String::from(NO_MEMORY));
        }
        for page in pages {
            let to = self
                .small
                .as_mut()
                .ok_or(NO_TABLE)?
                .take(piece, page)
                .ok_or_else(|| String::from(NO_MEMORY))?;
            copy_page(&self.mem_table, piece, page, to)?;
            let entry = (to & NPT_ADDR_MASK) | NPT_TABLE_FLAGS;
            self.page_mut(pt_pa)?[page] = entry;
            self.mem_table.set_page_hpa(piece, page, to);
        }
        fence(Ordering::SeqCst);
        self.cow_faults += 1;
        Ok(())
    }

    fn piece_gpa(&self, piece: usize) -> u64 {
        let low = (self.ram.low_bytes() / PAGE_2M) as usize;
        if piece < low {
            piece as u64 * PAGE_2M
        } else {
            HIGH_RAM_GPA_BASE + (piece - low) as u64 * PAGE_2M
        }
    }

    /// Copies pages before the first step of the guest, see [`cranos_runtime::page_copies::StartPages`].
    /// Without enough memory the rest stays shared, and the container copies it at its first write.
    pub fn copy_before_start(
        &mut self,
        known: &PageSet,
        mut alloc_frame: impl FnMut() -> Option<u64>,
    ) {
        for (piece, pages) in known.pieces() {
            let gpa = self.piece_gpa(piece);
            if self.small.is_none() || !self.is_cow_gpa(gpa) {
                continue;
            }
            let done = if pages.len() > PageCopies::MANY {
                self.copy_piece(piece, gpa, &mut alloc_frame, || {})
                    .map(|_| ())
            } else {
                self.copy_some(piece, gpa, pages.into_iter(), &mut alloc_frame)
            };
            if done.is_err() {
                return;
            }
        }
    }

    /// The private pages that the processor of the guest changed. CranOS alone writes the other ones, for
    /// example with the data of a disk. The processor marks a whole piece only once, so all its pages count.
    pub fn changed_pages(&self) -> PageSet {
        let mut changed = PageSet::default();
        let Some(small) = &self.small else {
            return changed;
        };
        let (parts, whole) = small.private();
        let entry = |table: u64, at: usize| {
            // SAFETY: the page lives as long as `self`. The processor of the guest can write into it.
            self.pages
                .get(&table)
                .map_or(0, |table| unsafe { core::ptr::read_volatile(&table.0[at]) })
        };
        let in_directory = |piece: usize| {
            let gpa = self.piece_gpa(piece);
            self.lookup_pd_pa(gpa)
                .map_or(0, |pd| entry(pd, ((gpa >> 21) & 511) as usize))
        };
        for (piece, pages) in parts.pieces() {
            let table = in_directory(piece) & NPT_ADDR_MASK;
            let Some(pt) = self.pages.get(&table) else {
                continue;
            };
            for page in pages
                .into_iter()
                .filter(|&page| unsafe { core::ptr::read_volatile(&pt.0[page]) } & NPT_DIRTY != 0)
            {
                changed.insert(piece, page);
            }
        }
        for &piece in whole
            .iter()
            .filter(|&&piece| in_directory(piece) & NPT_DIRTY != 0)
        {
            changed.insert_piece(piece);
        }
        changed
    }

    /// Installs an already-copied private 2 MiB frame `dst_hpa` for the CoW chunk containing
    /// `gpa`. Returns `Ok(true)` when this caller won the CoW transition, or `Ok(false)` when
    /// another vCPU already upgraded or reclaimed the chunk (caller must free `dst_hpa`).
    pub fn commit_cow_frame(
        &mut self,
        gpa: u64,
        dst_hpa: u64,
        mut flush_tlb: impl FnMut(),
    ) -> Result<bool, String> {
        let Some(off) = self.ram.gpa_to_offset(gpa, 1) else {
            return Ok(false);
        };
        let chunk_idx = off >> 21;
        if !self
            .cow_shared
            .as_ref()
            .is_some_and(|bm| chunk_idx < bm.chunk_count && bm.is_chunk_mapped(chunk_idx))
        {
            return Ok(false);
        }
        if !dst_hpa.is_multiple_of(PAGE_2M) {
            return Err(fmt_npt_cow_frame_align_err(dst_hpa));
        }
        let rw_entry = (dst_hpa & NPT_ADDR_MASK) | NPT_TABLE_FLAGS | NPT_PS_HUGE;
        let pd_pa = self.ensure_pd_pa(gpa, None)?;
        let mem_table = &self.mem_table;
        let pd = self
            .pages
            .get_mut(&pd_pa)
            .ok_or_else(|| fmt_npt_untracked_table_page_err(pd_pa))?;
        let entry = &mut pd.0[((gpa >> 21) & 0x1FF) as usize];
        // SAFETY: the entry stays where it is during the call. The processors of the guest read it.
        let old = page_change::replace(unsafe { AtomicU64::from_ptr(entry) }, rw_entry, || {
            flush_tlb();
            mem_table.set_chunk_hpa(chunk_idx, dst_hpa);
        });
        if (old & NPT_PRESENT) != 0 && (old & NPT_PS_HUGE) == 0 {
            self.pages.remove(&(old & NPT_ADDR_MASK));
        }
        // Publish copied bytes, GuestMemTable HPA, and writable leaf before clearing CoW bit.
        fence(Ordering::SeqCst);
        if let Some(ref cbm) = self.cow_shared {
            cbm.clear_chunk_mapped(chunk_idx);
        }
        fence(Ordering::SeqCst);
        self.cow_faults = self.cow_faults.saturating_add(1);
        Ok(true)
    }

    /// Breaks Copy-on-Write for the 2 MiB chunk containing `gpa`: allocates a private 2 MiB frame
    /// via `alloc_frame`, copies the immutable snapshot bytes, updates `GuestMemTable` + the 2 MiB
    /// NPT leaf to writable, clears the CoW bit, fences, and calls `flush_tlb` (Flush-by-ASID).
    pub fn fault_cow_write_with(
        &mut self,
        gpa: u64,
        alloc_frame: impl FnOnce() -> Option<u64>,
        flush_tlb: impl FnMut(),
    ) -> Result<bool, String> {
        if self.small.is_some() && self.is_cow_gpa(gpa) {
            return self.copy_pages(gpa, alloc_frame, flush_tlb);
        }
        let Some(src_hpa) = self.cow_source_hpa(gpa) else {
            return Ok(false);
        };
        let dst_hpa = alloc_frame()
            .ok_or_else(|| String::from("out of physical 2 MiB frames for CoW write fault"))?;
        if !dst_hpa.is_multiple_of(PAGE_2M) {
            return Err(fmt_npt_cow_frame_align_err(dst_hpa));
        }
        self.copy_frames += 1;
        self.others_leave();
        unsafe {
            core::ptr::copy_nonoverlapping(
                src_hpa as *const u8,
                dst_hpa as *mut u8,
                PAGE_2M as usize,
            );
        }
        self.commit_cow_frame(gpa, dst_hpa, flush_tlb)
    }

    /// Reclaims one 2 MiB demand-paged guest RAM chunk (e.g. reported free by `virtio-balloon`):
    /// clears its 2 MiB NPT leaf, clears its demand bitmap bit, issues a full memory fence, and
    /// invokes `flush_tlb` so any future guest touch cleanly re-faults a freshly zeroed chunk.
    /// Returns the reclaimed host physical address `Some(hpa)` when a mapped chunk was unmapped.
    pub fn reclaim_demand_chunk(
        &mut self,
        chunk_gpa: u64,
        mut flush_tlb: impl FnMut(),
    ) -> Option<u64> {
        if !chunk_gpa.is_multiple_of(PAGE_2M) {
            return None;
        }
        let off = self.ram.gpa_to_offset(chunk_gpa, PAGE_2M as usize)?;
        let chunk_idx = off >> 21;
        {
            let bitmap = self.demand.as_ref()?;
            if !bitmap.is_chunk_mapped(chunk_idx) {
                return None;
            }
        }
        let pd_pa = self.lookup_pd_pa(chunk_gpa)?;
        let i2 = ((chunk_gpa >> 21) & 0x1FF) as usize;
        let old = self.pages.get(&pd_pa)?.0[i2];
        if (old & NPT_PRESENT) == 0 || (old & NPT_PS_HUGE) == 0 {
            return None;
        }
        if let Some(pd) = self.pages.get_mut(&pd_pa) {
            pd.0[i2] = 0;
        }
        if let Some(ref bitmap) = self.demand {
            bitmap.clear_chunk_mapped(chunk_idx);
        }
        // Order demand clear before CoW clear so lock-free readers checking CoW then demand
        // never observe `(cow=0, demand=1)` across a concurrent balloon reclaim.
        fence(Ordering::SeqCst);
        let was_cow = self
            .cow_shared
            .as_ref()
            .is_some_and(|cbm| chunk_idx < cbm.chunk_count && cbm.is_chunk_mapped(chunk_idx));
        if was_cow && let Some(ref cbm) = self.cow_shared {
            cbm.clear_chunk_mapped(chunk_idx);
        }
        let hpa = if self.mem_table.is_sparse() {
            self.mem_table.clear_chunk_hpa(chunk_idx)
        } else {
            old & 0x000F_FFFF_FFE0_0000
        };
        fence(Ordering::SeqCst);
        flush_tlb();
        // Never recycle an immutable shared snapshot frame into FramePool on balloon reclaim!
        (!was_cow && hpa != 0).then_some(hpa)
    }

    /// Installs an already-zeroed private sparse 2 MiB frame `chunk_hpa` for the unmapped
    /// demand-RAM chunk containing `gpa`. Returns `Ok(true)` if installed, or `Ok(false)` if
    /// another vCPU already populated the chunk (caller must free `chunk_hpa`).
    pub fn commit_demand_frame(&mut self, gpa: u64, chunk_hpa: u64) -> Result<bool, String> {
        let Some(off) = self.ram.gpa_to_offset(gpa, 1) else {
            return Ok(false);
        };
        let chunk_idx = off >> 21;
        match self.demand.as_ref() {
            None => return Ok(false),
            Some(bitmap) if bitmap.is_chunk_mapped(chunk_idx) => return Ok(false),
            Some(_) => {}
        }
        if !self.mem_table.is_sparse() {
            return Err(String::from(
                "commit_demand_frame requires sparse GuestMemTable",
            ));
        }
        if !chunk_hpa.is_multiple_of(PAGE_2M) {
            return Err(fmt_npt_sparse_frame_align_err(chunk_hpa));
        }
        let chunk_gpa = gpa & !(PAGE_2M - 1);
        let entry = (chunk_hpa & NPT_ADDR_MASK) | NPT_TABLE_FLAGS | NPT_PS_HUGE;
        self.ensure_pd_pa(chunk_gpa, None)?;
        // The guest can use the piece as soon as it has an entry. The devices of CranOS then need the place.
        self.mem_table.set_chunk_hpa(chunk_idx, chunk_hpa);
        self.install_2m_leaf(chunk_gpa, entry, None)?;
        fence(Ordering::SeqCst);
        if let Some(ref bitmap) = self.demand {
            bitmap.mark_chunk_mapped(chunk_idx);
        }
        self.demand_faults = self.demand_faults.saturating_add(1);
        Ok(true)
    }

    /// Lazily zeroes and maps the 2 MiB guest RAM chunk containing `gpa`, calling `alloc_frame`
    /// when this NPT uses sparse non-contiguous 2 MiB physical backing.
    pub fn fault_demand_ram_with(
        &mut self,
        gpa: u64,
        alloc_frame: impl FnOnce() -> Option<u64>,
    ) -> Result<bool, String> {
        let Some(off) = self.ram.gpa_to_offset(gpa, 1) else {
            return Ok(false);
        };
        let chunk_idx = off >> 21;
        match self.demand.as_ref() {
            None => return Ok(false),
            Some(bitmap) if bitmap.is_chunk_mapped(chunk_idx) => return Ok(true),
            Some(_) => {}
        }
        let chunk_gpa = gpa & !(PAGE_2M - 1);
        let chunk_hpa = if let Some(base) = self.mem_table.linear_base() {
            base + (chunk_idx as u64) * PAGE_2M
        } else {
            let hpa = alloc_frame().ok_or_else(|| {
                String::from("out of physical 2 MiB frames for guest demand fault")
            })?;
            if !hpa.is_multiple_of(PAGE_2M) {
                return Err(fmt_npt_sparse_frame_align_err(hpa));
            }
            hpa
        };
        unsafe {
            zero_page_2m(chunk_hpa);
        }
        if self.mem_table.is_sparse() {
            self.mem_table.set_chunk_hpa(chunk_idx, chunk_hpa);
        }
        let entry = (chunk_hpa & NPT_ADDR_MASK) | NPT_TABLE_FLAGS | NPT_PS_HUGE;
        self.install_2m_leaf(chunk_gpa, entry, None)?;
        fence(Ordering::SeqCst);
        if let Some(ref bitmap) = self.demand {
            bitmap.mark_chunk_mapped(chunk_idx);
        }
        self.demand_faults = self.demand_faults.saturating_add(1);
        Ok(true)
    }

    /// Ensures every 2 MiB guest RAM chunk overlapping `[gpa, gpa + len)` is allocated, zeroed,
    /// and mapped before a host DMA write touches that physical memory.
    pub fn ensure_ram_range_mapped_with(
        &mut self,
        gpa: u64,
        len: usize,
        mut alloc_frame: impl FnMut() -> Option<u64>,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        if self
            .demand
            .as_ref()
            .is_none_or(|bitmap| bitmap.is_range_mapped(gpa, len))
        {
            return Ok(());
        }
        let Some(start_off) = self.ram.gpa_to_offset(gpa, len) else {
            return Ok(());
        };
        let first = start_off >> 21;
        let last = (start_off + len - 1) >> 21;
        let low_chunks = (self.ram.low_bytes() / PAGE_2M) as usize;
        for chunk in first..=last {
            let chunk_gpa = if chunk < low_chunks {
                (chunk as u64) * PAGE_2M
            } else {
                HIGH_RAM_GPA_BASE + ((chunk - low_chunks) as u64) * PAGE_2M
            };
            let _ = self.fault_demand_ram_with(chunk_gpa, &mut alloc_frame)?;
        }
        Ok(())
    }

    /// Ensures every 2 MiB guest RAM chunk overlapping `[gpa, gpa + len)` is both mapped and
    /// **private writable** (privatizing any read-only CoW snapshot chunk first) before a host
    /// DMA or hypercall writes into guest memory.
    pub fn ensure_ram_range_writable_with(
        &mut self,
        gpa: u64,
        len: usize,
        mut alloc_frame: impl FnMut() -> Option<u64>,
        mut flush_tlb: impl FnMut(),
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        if self
            .demand
            .as_ref()
            .is_none_or(|bitmap| bitmap.is_range_mapped(gpa, len))
            && self
                .cow_shared
                .as_ref()
                .is_none_or(|cbm| !cbm.any_in_range_mapped(gpa, len))
        {
            return Ok(());
        }
        let Some(start_off) = self.ram.gpa_to_offset(gpa, len) else {
            return Ok(());
        };
        let first = start_off >> 21;
        let last = (start_off + len - 1) >> 21;
        let low_chunks = (self.ram.low_bytes() / PAGE_2M) as usize;
        for chunk in first..=last {
            let chunk_gpa = if chunk < low_chunks {
                (chunk as u64) * PAGE_2M
            } else {
                HIGH_RAM_GPA_BASE + ((chunk - low_chunks) as u64) * PAGE_2M
            };
            if self
                .demand
                .as_ref()
                .is_some_and(|bitmap| !bitmap.is_chunk_mapped(chunk))
            {
                let _ = self.fault_demand_ram_with(chunk_gpa, &mut alloc_frame)?;
            }
            if self
                .cow_shared
                .as_ref()
                .is_some_and(|cbm| cbm.is_chunk_mapped(chunk))
            {
                if self.small.is_none() {
                    let _ =
                        self.fault_cow_write_with(chunk_gpa, &mut alloc_frame, &mut flush_tlb)?;
                    continue;
                }
                let begin = start_off.max(chunk << 21) >> 12;
                let end = (start_off + len - 1).min((chunk << 21) + PAGE_2M as usize - 1) >> 12;
                for page in begin..=end {
                    let page_gpa = chunk_gpa + (page % PAGES) as u64 * PAGE_4K;
                    let private = self
                        .small
                        .as_ref()
                        .is_some_and(|small| small.is_private(chunk, page % PAGES));
                    if !private && self.is_cow_gpa(page_gpa) {
                        let _ = self.copy_pages(page_gpa, &mut alloc_frame, &mut flush_tlb)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Physical address of the 4 KiB PML4 root page to write into `VMCB_N_CR3`.
    pub fn root_pa(&self) -> u64 {
        (&*self.pml4 as *const NptPage) as u64
    }

    /// Number of dynamically allocated non-root NPT table pages (PDPT, PD, PT) currently live.
    pub fn table_page_count(&self) -> usize {
        self.pages.len()
    }

    /// Applies an [`NptDiff`] atomically with respect to page-table allocation:
    /// 1. Validates every range/span and pre-allocates enough 4 KiB table pages for all worst-case
    ///    splits and new leaves before mutating any PTE/PDE (if allocation fails, the existing NPT
    ///    remains completely untouched).
    /// 2. Unmaps all ranges in `diff.unmap_guest_ranges`, fences, and invokes `flush_tlb`.
    /// 3. Installs all spans in `diff.map_spans`, fences, and invokes `flush_tlb`.
    ///
    /// Rejects any attempt to modify guest RAM `[0, ram_end)` or non-4 KiB / out-of-range GPAs.
    pub fn apply_diff(
        &mut self,
        diff: &NptDiff,
        mut flush_tlb: impl FnMut(),
    ) -> Result<(), String> {
        let pages_needed = self.estimate_diff_table_pages(diff)?;

        if pages_needed > MAX_DIFF_TABLE_PAGES {
            return Err(fmt_npt_diff_pages_limit_err(
                pages_needed,
                MAX_DIFF_TABLE_PAGES,
            ));
        }
        if self.pages.len().saturating_add(pages_needed) > MAX_LIVE_TABLE_PAGES {
            return Err(fmt_npt_live_pages_limit_err(
                self.pages.len(),
                pages_needed,
                MAX_LIVE_TABLE_PAGES,
            ));
        }

        // Pre-allocate all potentially needed 4 KiB table pages upfront so neither Phase 1 nor
        // Phase 2 can fail mid-transition with OOM and leave a half-split or half-mapped NPT.
        let mut pool = Vec::with_capacity(pages_needed);
        for _ in 0..pages_needed {
            pool.push(alloc_zeroed_page()?);
        }

        self.others_leave();
        if !diff.unmap_guest_ranges.is_empty() {
            for range in &diff.unmap_guest_ranges {
                self.unmap_range(range.start..range.end, Some(&mut pool))?;
            }
            fence(Ordering::SeqCst);
            flush_tlb();
            self.old_pages.clear();
        }

        if !diff.map_spans.is_empty() {
            for &span in &diff.map_spans {
                self.map_span(span, Some(&mut pool))?;
            }
            fence(Ordering::SeqCst);
            flush_tlb();
            self.old_pages.clear();
        }

        Ok(())
    }

    fn estimate_diff_table_pages(&self, diff: &NptDiff) -> Result<usize, String> {
        let mut pdpt_keys: InlineKeySet<16> = InlineKeySet::new();
        let mut pd_keys: InlineKeySet<32> = InlineKeySet::new();
        let mut pt_keys: InlineKeySet<64> = InlineKeySet::new();
        // Phase 1 unmap_range prunes empty PDPT/PD/PT pages, so mixed unmap+map diffs must
        // budget every distinct destination table path rather than assuming pre-unmap paths stay.
        let may_prune_paths = !diff.unmap_guest_ranges.is_empty();
        let diff_has_2m = diff
            .map_spans
            .iter()
            .any(|s| s.page_size == NptPageSize::Page2M);

        for range in &diff.unmap_guest_ranges {
            self.validate_dynamic_range(range)?;
            // At most two 2 MiB huge pages (head and tail) can require a 4 KiB PT split.
            if !range.start.is_multiple_of(PAGE_2M) && !self.has_4k_pt(range.start) {
                pt_keys.push(range.start >> 21);
            }
            if !range.end.is_multiple_of(PAGE_2M) {
                let tail = range.end - PAGE_4K;
                if !self.has_4k_pt(tail) {
                    pt_keys.push(tail >> 21);
                }
            }
        }

        for span in &diff.map_spans {
            let range = span.guest_gpa..span.guest_end();
            self.validate_dynamic_range(&range)?;
            let start = span.guest_gpa;
            let end_incl = span.guest_end().saturating_sub(1);

            let pml4_lo = start >> 39;
            let pml4_hi = end_incl >> 39;
            if pml4_hi - pml4_lo + 1 > MAX_DIFF_TABLE_PAGES as u64 {
                return Err(fmt_npt_span_too_many_err(
                    "PML4 entries",
                    pml4_hi - pml4_lo + 1,
                ));
            }
            for k in pml4_lo..=pml4_hi {
                if may_prune_paths || (self.pml4.0[(k & 0x1FF) as usize] & NPT_PRESENT) == 0 {
                    pdpt_keys.push(k);
                }
            }

            let pdpt_lo = start >> 30;
            let pdpt_hi = end_incl >> 30;
            if pdpt_hi - pdpt_lo + 1 > MAX_DIFF_TABLE_PAGES as u64 {
                return Err(fmt_npt_span_too_many_err(
                    "PDPT entries",
                    pdpt_hi - pdpt_lo + 1,
                ));
            }
            for k in pdpt_lo..=pdpt_hi {
                if may_prune_paths || self.lookup_pd_pa(k << 30).is_none() {
                    pd_keys.push(k);
                }
            }

            if span.page_size == NptPageSize::Page4K {
                let pt_lo = start >> 21;
                let pt_hi = end_incl >> 21;
                if pt_hi - pt_lo + 1 > MAX_DIFF_TABLE_PAGES as u64 {
                    return Err(fmt_npt_span_too_many_err(
                        "4 KiB PT tables",
                        pt_hi - pt_lo + 1,
                    ));
                }
                for k in pt_lo..=pt_hi {
                    if may_prune_paths || diff_has_2m || !self.has_4k_pt(k << 21) {
                        pt_keys.push(k);
                    }
                }
            }
        }

        Ok(pdpt_keys
            .distinct_count()
            .saturating_add(pd_keys.distinct_count())
            .saturating_add(pt_keys.distinct_count()))
    }

    fn has_4k_pt(&self, gpa: u64) -> bool {
        let Some(pd_pa) = self.lookup_pd_pa(gpa) else {
            return false;
        };
        let Some(pd) = self.pages.get(&pd_pa) else {
            return false;
        };
        let pde = pd.0[((gpa >> 21) & 0x1FF) as usize];
        (pde & NPT_PRESENT) != 0 && (pde & NPT_PS_HUGE) == 0
    }

    fn validate_dynamic_range(&self, range: &Range<u64>) -> Result<(), String> {
        if range.is_empty()
            || !range.start.is_multiple_of(PAGE_4K)
            || !range.end.is_multiple_of(PAGE_4K)
            || range.end > MAX_CANONICAL_GPA
        {
            return Err(fmt_npt_invalid_dynamic_range_err(range.start, range.end));
        }
        if self.ram.overlaps_guest_ram(range) {
            return Err(fmt_npt_range_overlaps_ram_err(
                range.start,
                range.end,
                self.ram.low_bytes(),
                self.ram.high_gpa_range(),
            ));
        }
        Ok(())
    }

    fn alloc_child_page(&mut self, pool: Option<&mut Vec<Box<NptPage>>>) -> Result<u64, String> {
        let page = match pool.and_then(Vec::pop) {
            Some(p) => p,
            None => alloc_zeroed_page()?,
        };
        let pa = (&*page as *const NptPage) as u64;
        self.pages.insert(pa, page);
        Ok(pa)
    }

    fn take_out(&mut self, pa: u64) {
        self.old_pages.extend(self.pages.remove(&pa));
    }

    fn page_mut(&mut self, pa: u64) -> Result<&mut [u64; 512], String> {
        self.pages
            .get_mut(&pa)
            .map(|p| &mut p.0)
            .ok_or_else(|| fmt_npt_untracked_table_page_err(pa))
    }

    fn ensure_pd_pa(
        &mut self,
        gpa: u64,
        mut pool: Option<&mut Vec<Box<NptPage>>>,
    ) -> Result<u64, String> {
        let i4 = ((gpa >> 39) & 0x1FF) as usize;
        let i3 = ((gpa >> 30) & 0x1FF) as usize;

        let pdpt_pa = if (self.pml4.0[i4] & NPT_PRESENT) != 0 {
            self.pml4.0[i4] & NPT_ADDR_MASK
        } else {
            let pa = self.alloc_child_page(pool.as_deref_mut())?;
            self.pml4.0[i4] = pa | NPT_TABLE_FLAGS;
            pa
        };

        let pdpt_entry = self.page_mut(pdpt_pa)?[i3];
        if (pdpt_entry & NPT_PRESENT) != 0 {
            if (pdpt_entry & NPT_PS_HUGE) != 0 {
                return Err(fmt_npt_unexpected_1g_leaf_err(gpa));
            }
            Ok(pdpt_entry & NPT_ADDR_MASK)
        } else {
            let pa = self.alloc_child_page(pool)?;
            self.page_mut(pdpt_pa)?[i3] = pa | NPT_TABLE_FLAGS;
            Ok(pa)
        }
    }

    /// Resolve a dynamic guest mapping without ever dereferencing a guest
    /// address. The caller must separately verify the active allocation grant.
    pub fn dynamic_hpa(&self, gpa: u64) -> Option<u64> {
        if gpa >= MAX_CANONICAL_GPA || self.ram.overlaps_guest_ram(&(gpa..gpa.saturating_add(1))) {
            return None;
        }
        let pd = self.pages.get(&self.lookup_pd_pa(gpa)?)?;
        let entry = pd.0[((gpa >> 21) & 511) as usize];
        if entry & NPT_PRESENT == 0 {
            return None;
        }
        if entry & NPT_PS_HUGE != 0 {
            return Some((entry & NPT_ADDR_MASK & !(PAGE_2M - 1)) | (gpa & (PAGE_2M - 1)));
        }
        let pt = self.pages.get(&(entry & NPT_ADDR_MASK))?;
        let leaf = pt.0[((gpa >> 12) & 511) as usize];
        (leaf & NPT_PRESENT != 0).then_some((leaf & NPT_ADDR_MASK) | (gpa & (PAGE_4K - 1)))
    }

    fn lookup_pd_pa(&self, gpa: u64) -> Option<u64> {
        let i4 = ((gpa >> 39) & 0x1FF) as usize;
        let i3 = ((gpa >> 30) & 0x1FF) as usize;
        let e4 = self.pml4.0[i4];
        if (e4 & NPT_PRESENT) == 0 {
            return None;
        }
        let pdpt = self.pages.get(&(e4 & NPT_ADDR_MASK))?;
        let e3 = pdpt.0[i3];
        if (e3 & NPT_PRESENT) == 0 || (e3 & NPT_PS_HUGE) != 0 {
            return None;
        }
        Some(e3 & NPT_ADDR_MASK)
    }

    fn ensure_pt_pa(
        &mut self,
        pd_pa: u64,
        i2: usize,
        pool: Option<&mut Vec<Box<NptPage>>>,
    ) -> Result<u64, String> {
        let pde = self.page_mut(pd_pa)?[i2];
        if (pde & NPT_PRESENT) != 0 && (pde & NPT_PS_HUGE) == 0 {
            return Ok(pde & NPT_ADDR_MASK);
        }
        let pt_pa = self.alloc_child_page(pool)?;
        if (pde & NPT_PRESENT) != 0 && (pde & NPT_PS_HUGE) != 0 {
            // Split existing 2 MiB leaf PDE into 512 identical 4 KiB PTEs.
            // PWT (bit 3) and PCD (bit 4) occupy the same positions in 2 MiB and 4 KiB entries;
            // translate PDE PAT (bit 12) -> PTE PAT (bit 7) if present.
            let base_hpa = pde & 0x000F_FFFF_FFE0_0000;
            let mut flags_4k = pde & (NPT_PRESENT | NPT_WRITABLE | NPT_USER | (1 << 3) | (1 << 4));
            if (pde & (1 << 12)) != 0 {
                flags_4k |= 1 << 7;
            }
            let pt = self.page_mut(pt_pa)?;
            for (slot, entry) in pt.iter_mut().enumerate() {
                *entry = (base_hpa + (slot as u64) * PAGE_4K) | flags_4k;
            }
        }
        self.page_mut(pd_pa)?[i2] = pt_pa | NPT_TABLE_FLAGS;
        Ok(pt_pa)
    }

    fn install_2m_leaf(
        &mut self,
        gpa: u64,
        leaf_entry: u64,
        pool: Option<&mut Vec<Box<NptPage>>>,
    ) -> Result<(), String> {
        let pd_pa = self.ensure_pd_pa(gpa, pool)?;
        let i2 = ((gpa >> 21) & 0x1FF) as usize;
        let slot = &mut self.page_mut(pd_pa)?[i2];
        let old = *slot;
        *slot = leaf_entry;
        if (old & NPT_PRESENT) != 0 && (old & NPT_PS_HUGE) == 0 {
            self.take_out(old & NPT_ADDR_MASK);
        }
        Ok(())
    }

    fn map_span(
        &mut self,
        span: NptSpan,
        mut pool: Option<&mut Vec<Box<NptPage>>>,
    ) -> Result<(), String> {
        let step = span.page_size.bytes();
        let mut idx = 0u64;
        match span.page_size {
            NptPageSize::Page2M => {
                let mut replaced_pts = [0u64; 512];
                while idx < span.page_count {
                    let gpa = span.guest_gpa + idx * step;
                    let pd_pa = self.ensure_pd_pa(gpa, pool.as_deref_mut())?;
                    let i2 = ((gpa >> 21) & 0x1FF) as usize;
                    let run = (512 - i2).min((span.page_count - idx) as usize);
                    let mut replaced_count = 0usize;
                    {
                        let pd = self.page_mut(pd_pa)?;
                        for k in 0..run {
                            let entry = span
                                .leaf_entry(idx + k as u64)
                                .ok_or_else(|| String::from("NPT span page index out of bounds"))?;
                            let slot = &mut pd[i2 + k];
                            let old = *slot;
                            *slot = entry;
                            if (old & NPT_PRESENT) != 0 && (old & NPT_PS_HUGE) == 0 {
                                replaced_pts[replaced_count] = old & NPT_ADDR_MASK;
                                replaced_count += 1;
                            }
                        }
                    }
                    for &old_pt in &replaced_pts[..replaced_count] {
                        self.take_out(old_pt);
                    }
                    idx += run as u64;
                }
            }
            NptPageSize::Page4K => {
                while idx < span.page_count {
                    let gpa = span.guest_gpa + idx * step;
                    let pd_pa = self.ensure_pd_pa(gpa, pool.as_deref_mut())?;
                    let i2 = ((gpa >> 21) & 0x1FF) as usize;
                    let i1 = ((gpa >> 12) & 0x1FF) as usize;
                    let pt_pa = self.ensure_pt_pa(pd_pa, i2, pool.as_deref_mut())?;
                    let run = (512 - i1).min((span.page_count - idx) as usize);
                    let pt = self.page_mut(pt_pa)?;
                    for k in 0..run {
                        pt[i1 + k] = span
                            .leaf_entry(idx + k as u64)
                            .ok_or_else(|| String::from("NPT span page index out of bounds"))?;
                    }
                    idx += run as u64;
                }
            }
        }
        Ok(())
    }

    fn unmap_range(
        &mut self,
        range: Range<u64>,
        mut pool: Option<&mut Vec<Box<NptPage>>>,
    ) -> Result<(), String> {
        let mut cur = range.start;
        let mut removed_pts = [0u64; 512];
        while cur < range.end {
            let rem = range.end - cur;
            let Some(pd_pa) = self.lookup_pd_pa(cur) else {
                let next_gib = (cur & !((1u64 << 30) - 1)).saturating_add(1u64 << 30);
                cur = next_gib.min(range.end);
                continue;
            };
            let i2 = ((cur >> 21) & 0x1FF) as usize;
            if cur.is_multiple_of(PAGE_2M) && rem >= PAGE_2M {
                let run = npt_unmap_2m_batch_run(i2, rem);
                let mut removed_count = 0usize;
                let mut cleared_any = false;
                {
                    let pd = self.page_mut(pd_pa)?;
                    for slot in &mut pd[i2..i2 + run] {
                        let old = *slot;
                        if (old & NPT_PRESENT) != 0 {
                            *slot = 0;
                            cleared_any = true;
                            if (old & NPT_PS_HUGE) == 0 {
                                removed_pts[removed_count] = old & NPT_ADDR_MASK;
                                removed_count += 1;
                            }
                        }
                    }
                }
                for &old_pt in &removed_pts[..removed_count] {
                    self.take_out(old_pt);
                }
                if cleared_any {
                    self.prune_empty_ancestors(cur);
                }
                cur += (run as u64) * PAGE_2M;
                continue;
            }
            let pde = self.page_mut(pd_pa)?[i2];
            if (pde & NPT_PRESENT) == 0 {
                let next_2m = (cur & !(PAGE_2M - 1)).saturating_add(PAGE_2M);
                cur = next_2m.min(range.end);
                continue;
            }
            let pt_pa = self.ensure_pt_pa(pd_pa, i2, pool.as_deref_mut())?;
            let next_2m = (cur & !(PAGE_2M - 1)).saturating_add(PAGE_2M);
            let sub_end = range.end.min(next_2m);
            let pt = self.page_mut(pt_pa)?;
            let page_gpa = cur;
            let i1_start = ((cur >> 12) & 0x1FF) as usize;
            let count = ((sub_end - cur) >> 12) as usize;
            pt[i1_start..i1_start + count].fill(0);
            cur = sub_end;
            if pt.iter().all(|&e| (e & NPT_PRESENT) == 0) {
                self.page_mut(pd_pa)?[i2] = 0;
                self.take_out(pt_pa);
                self.prune_empty_ancestors(page_gpa);
            }
        }
        Ok(())
    }

    fn prune_empty_ancestors(&mut self, gpa: u64) {
        let i4 = ((gpa >> 39) & 0x1FF) as usize;
        let i3 = ((gpa >> 30) & 0x1FF) as usize;
        let e4 = self.pml4.0[i4];
        if (e4 & NPT_PRESENT) == 0 {
            return;
        }
        let pdpt_pa = e4 & NPT_ADDR_MASK;
        let Some(e3) = self.pages.get(&pdpt_pa).map(|p| p.0[i3]) else {
            return;
        };
        if (e3 & NPT_PRESENT) == 0 || (e3 & NPT_PS_HUGE) != 0 {
            return;
        }
        let pd_pa = e3 & NPT_ADDR_MASK;
        if self.demand.is_some() {
            let gib_base = gpa & !((1u64 << 30) - 1);
            if self
                .ram
                .overlaps_guest_ram(&(gib_base..gib_base + (1u64 << 30)))
            {
                return;
            }
        }
        let pd_empty = self
            .pages
            .get(&pd_pa)
            .is_some_and(|pd| pd.0.iter().all(|&e| (e & NPT_PRESENT) == 0));
        if !pd_empty {
            return;
        }
        if let Some(pdpt) = self.pages.get_mut(&pdpt_pa) {
            pdpt.0[i3] = 0;
        }
        self.take_out(pd_pa);
        let pdpt_empty = self
            .pages
            .get(&pdpt_pa)
            .is_some_and(|pdpt| pdpt.0.iter().all(|&e| (e & NPT_PRESENT) == 0));
        if pdpt_empty {
            self.pml4.0[i4] = 0;
            self.take_out(pdpt_pa);
        }
    }
}
