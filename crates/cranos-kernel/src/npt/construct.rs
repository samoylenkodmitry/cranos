use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::{GuestRamLayout, HIGH_RAM_GPA_BASE};
use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    fmt_npt_cow_ram_align_err, fmt_npt_guest_ram_align_err, fmt_npt_snapshot_chunk_oob_err,
    fmt_npt_snapshot_frame_align_err, fmt_npt_sparse_frame_align_err, fmt_npt_sparse_ram_align_err,
};
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::page_copies::PageCopies;

use super::bitmap::DemandRamBitmap;
use super::pages::{
    NPT_ADDR_MASK, NPT_PRESENT, NPT_PS_HUGE, NPT_TABLE_FLAGS, NPT_USER, NptPage, NptPageDir,
    alloc_zeroed_page, zero_page_2m,
};

/// Coordinates multi-vCPU NPT page-table shootdowns and commit windows.
pub trait NptShootdown: Send + Sync {
    /// Kicks sibling vCPUs out of guest execution and opens a page-table commit window.
    fn begin_commit(&self);
    /// Closes the active page-table commit window after PTE publication and fencing.
    fn end_commit(&self);
}

/// Owned 4-level AMD NPT hierarchy supporting mixed 2 MiB and 4 KiB mappings across 48-bit GPAs.
pub struct NptTable {
    pub(super) pml4: Box<NptPage>,
    pub(super) pages: NptPageDir,
    // Pages that left the table. A processor can read them until the next `flush_tlb` returns.
    pub(super) old_pages: Vec<Box<NptPage>>,
    pub(super) ram: GuestRamLayout,
    pub(super) mem_table: Arc<GuestMemTable>,
    pub(super) demand: Option<Arc<DemandRamBitmap>>,
    pub(super) cow_shared: Option<Arc<DemandRamBitmap>>,
    pub(super) demand_faults: u64,
    pub(super) cow_faults: u64,
    pub(super) small: Option<PageCopies>,
    pub(super) copy_frames: u64,
    pub(super) others_leave: Option<Box<dyn NptShootdown>>,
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
}
