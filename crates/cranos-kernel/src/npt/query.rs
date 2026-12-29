use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::HIGH_RAM_GPA_BASE;
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::npt_visit_set_bits_in_word;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::page_copies::PageCopies;

use super::bitmap::DemandRamBitmap;
use super::construct::{NptShootdown, NptTable};
use super::pages::NptPage;

impl NptTable {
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

    /// Registers a multi-vCPU shootdown coordinator that brackets each page-table commit window
    /// with `begin_commit` / `end_commit` so sibling vCPUs can re-enter lock-free after flushing.
    pub fn with_shootdown(mut self, shootdown: impl NptShootdown + 'static) -> Self {
        self.others_leave = Some(Box::new(shootdown));
        self
    }

    // Runs `f` inside a `begin_commit`..`end_commit` shootdown window without allocating.
    pub(super) fn with_others_commit<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let Some(shootdown) = self.others_leave.take() else {
            return f(self);
        };
        shootdown.begin_commit();
        let res = f(self);
        shootdown.end_commit();
        self.others_leave = Some(shootdown);
        res
    }

    /// Lets a container copy small groups of pages, see [`cranos_runtime::page_copies`]. Only for a guest
    /// whose loop owns this table. The copy of a page is not safe beside a running processor, so a guest with more of
    /// them needs [`Self::with_shootdown`] too. No caller may take the pieces of such a guest away or store them.
    pub fn with_small_copies(mut self) -> Self {
        self.small = Some(PageCopies::default());
        self
    }

    /// The memory that the copies of this container took.
    pub fn copied_bytes(&self) -> u64 {
        self.copy_frames * PAGE_2M
    }

    pub(super) fn piece_gpa(&self, piece: usize) -> u64 {
        let low = (self.ram.low_bytes() / PAGE_2M) as usize;
        if piece < low {
            piece as u64 * PAGE_2M
        } else {
            HIGH_RAM_GPA_BASE + (piece - low) as u64 * PAGE_2M
        }
    }

    /// Physical address of the 4 KiB PML4 root page to write into `VMCB_N_CR3`.
    pub fn root_pa(&self) -> u64 {
        (&*self.pml4 as *const NptPage) as u64
    }

    /// Number of dynamically allocated non-root NPT table pages (PDPT, PD, PT) currently live.
    pub fn table_page_count(&self) -> usize {
        self.pages.len()
    }
}
