use alloc::string::String;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    fmt_npt_cow_frame_align_err, fmt_npt_untracked_table_page_err,
};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::page_copies::{BatchStep, PAGES, PageBatch, PageCopies};

use super::super::construct::NptTable;
use super::super::pages::{
    NO_MEMORY, NPT_ADDR_MASK, NPT_PRESENT, NPT_PS_HUGE, NPT_TABLE_FLAGS, NptPage, copy_page_2m,
    copy_page_runs,
};
use super::helpers::{CommitGuard, build_split_ro_pt, iter_bitset_pages, publish_cow_pde};

impl NptTable {
    pub(in crate::npt) fn copy_pages(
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
        match small.step_batch(piece, (offset >> 12) % PAGES) {
            // The processor used an old entry of its TLB.
            BatchStep::Nothing => {
                flush_tlb();
                Ok(true)
            }
            // The processors of the guest write into the private pages of this piece.
            BatchStep::Join => self.copy_piece(piece, gpa, alloc_frame, flush_tlb),
            BatchStep::Copy(batch) => {
                self.copy_batch_two_phase(piece, gpa, batch, alloc_frame)?;
                flush_tlb();
                Ok(true)
            }
        }
    }

    pub(super) fn copy_piece(
        &mut self,
        piece: usize,
        gpa: u64,
        alloc_frame: impl FnOnce() -> Option<u64>,
        flush_tlb: impl FnMut(),
    ) -> Result<bool, String> {
        const MISSING_PAGE: &str = "internal NPT error: a shared page has no place";
        let is_mapped = self
            .cow_shared
            .as_ref()
            .is_some_and(|bm| piece < bm.chunk_count && bm.is_chunk_mapped(piece));
        if !is_mapped {
            return Ok(false);
        }
        // Allocate the private 2 MiB frame, copy all immutable shared pages, and resolve the PD
        // entry before pausing sibling vCPUs.
        let to = alloc_frame().ok_or_else(|| String::from(NO_MEMORY))?;
        if !to.is_multiple_of(PAGE_2M) {
            return Err(fmt_npt_cow_frame_align_err(to));
        }
        let pd_pa = self.ensure_pd_pa(gpa, None)?;
        self.copy_frames += 1;
        let remaining_private = if !self.mem_table.is_split(piece)
            && let Some(src_hpa) = self.cow_source_hpa(gpa)
        {
            unsafe {
                copy_page_2m(to, src_hpa);
            }
            None
        } else {
            for page in 0..PAGES {
                if self.mem_table.page_hpa(piece, page).is_none() {
                    return Err(String::from(MISSING_PAGE));
                }
            }
            let private_bits = self
                .small
                .as_ref()
                .and_then(|s| s.private().0.bits(piece))
                .copied()
                .unwrap_or([u64::MAX; PAGES / 64]);
            // Shared (non-private) pages remain read-only while we hold `&mut self`, so copy
            // them outside the shootdown pause window.
            unsafe {
                copy_page_runs(
                    iter_bitset_pages(private_bits, true).filter_map(|page| {
                        self.mem_table
                            .page_hpa(piece, page)
                            .map(|from| (from, to + page as u64 * PAGE_4K))
                    }),
                    64 * 1024,
                );
            }
            Some(private_bits)
        };
        let pd = self
            .pages
            .get_mut(&pd_pa)
            .ok_or_else(|| fmt_npt_untracked_table_page_err(pd_pa))?;
        let entry = &mut pd.0[((gpa >> 21) & 0x1FF) as usize];
        // Recycle old private 4 KiB slots before entering the pause window; `&mut self` ensures
        // no other caller can reuse them until after the shootdown commit finishes.
        let mem_table = &self.mem_table;
        if let Some(small) = self.small.as_mut() {
            small.joined(piece, |page| mem_table.page_hpa(piece, page));
        }
        let old_pt_pa = {
            let _commit = CommitGuard::enter(self.others_leave.as_deref());
            if let Some(private_bits) = remaining_private {
                unsafe {
                    copy_page_runs(
                        iter_bitset_pages(private_bits, false).filter_map(|page| {
                            self.mem_table
                                .page_hpa(piece, page)
                                .map(|from| (from, to + page as u64 * PAGE_4K))
                        }),
                        64 * 1024,
                    );
                }
            }
            self.cow_faults = self.cow_faults.saturating_add(1);
            publish_cow_pde(
                entry,
                &self.mem_table,
                self.cow_shared.as_deref(),
                piece,
                to,
                flush_tlb,
            )
        };
        if let Some(old_pt_pa) = old_pt_pa {
            self.pages.remove(&old_pt_pa);
        }
        Ok(true)
    }

    // Two-phase CoW for `BatchStep::Copy(batch)`: every page in `batch` is guaranteed read-only in
    // the shared snapshot, so frame allocation, split-PT preparation, `NptPageDir` updates, and
    // all page copies run BEFORE `begin_commit()`. Sibling vCPUs stall only for direct PTE/PDE
    // and `GuestMemTable` publication plus the memory fence.
    fn copy_batch_two_phase(
        &mut self,
        piece: usize,
        gpa: u64,
        batch: PageBatch,
        alloc_frame: impl FnOnce() -> Option<u64>,
    ) -> Result<(), String> {
        enum CommitTarget<'a> {
            SplitPde { pd_entry: &'a mut u64, pde_val: u64 },
            LeafPt(&'a mut NptPage),
        }

        const NO_TABLE: &str = "internal NPT error: no table of the copies";
        let count = batch.len();
        debug_assert!(count > 0 && count <= PageCopies::LONGEST);
        let start = gpa & !(PAGE_2M - 1);
        let i2 = ((gpa >> 21) & 511) as usize;
        // Phase 1 (fallible allocations, immutable RO copies, and `NptPageDir` lookups/inserts)
        // runs while sibling vCPUs keep executing.
        let pd_pa = self.ensure_pd_pa(start, None)?;
        let pde = self.page_mut(pd_pa)?[i2];
        let mut pending_pt = if (pde & NPT_PRESENT) != 0 && (pde & NPT_PS_HUGE) == 0 {
            None
        } else {
            Some(build_split_ro_pt(pde)?)
        };
        let mut pages_buf = [0usize; PageCopies::LONGEST];
        let mut n_pages = 0usize;
        batch.visit(|page| {
            pages_buf[n_pages] = page;
            n_pages += 1;
        });
        debug_assert_eq!(n_pages, count);
        let mut src_hpas = [0u64; PageCopies::LONGEST];
        for (dst_slot, &page) in src_hpas[..count].iter_mut().zip(&pages_buf[..count]) {
            *dst_slot = self
                .mem_table
                .page_hpa(piece, page)
                .ok_or("internal NPT error: a shared page has no place")?;
        }
        let mut dst_hpas = [0u64; PageCopies::LONGEST];
        let mut took_frame = false;
        let counted = || alloc_frame().inspect(|_| took_frame = true);
        let claimed = self.small.as_mut().ok_or(NO_TABLE)?.reserve_and_take_batch(
            piece,
            batch,
            counted,
            &mut dst_hpas[..count],
        );
        self.copy_frames += u64::from(took_frame);
        if !claimed || !(self.mem_table.is_split(piece) || self.mem_table.split_chunk(piece)) {
            return Err(String::from(NO_MEMORY));
        }
        // Live 4 KiB CoW faults keep small runs (< 64 KiB) cached for the immediately retried
        // guest write instruction, while larger sequential bursts stream non-temporally.
        unsafe {
            copy_page_runs(
                src_hpas[..count]
                    .iter()
                    .copied()
                    .zip(dst_hpas[..count].iter().copied()),
                64 * 1024,
            );
        }
        let target = if let Some(mut pt) = pending_pt.take() {
            for (&page, &to) in pages_buf[..count].iter().zip(&dst_hpas[..count]) {
                pt.0[page] = (to & NPT_ADDR_MASK) | NPT_TABLE_FLAGS;
            }
            let pt_pa = (&*pt as *const NptPage) as u64;
            // Invisible to sibling vCPUs until `pd[i2]` points to `pt_pa` inside the commit window.
            self.pages.insert(pt_pa, pt);
            let pd = self
                .pages
                .get_mut(&pd_pa)
                .ok_or_else(|| fmt_npt_untracked_table_page_err(pd_pa))?;
            CommitTarget::SplitPde {
                pd_entry: &mut pd.0[i2],
                pde_val: pt_pa | NPT_TABLE_FLAGS,
            }
        } else {
            let pt_pa = pde & NPT_ADDR_MASK;
            let pt = self
                .pages
                .get_mut(&pt_pa)
                .ok_or_else(|| fmt_npt_untracked_table_page_err(pt_pa))?;
            CommitTarget::LeafPt(pt)
        };
        // Phase 2: pause sibling vCPUs only for direct PTE/PDE publication + fence.
        {
            let _commit = CommitGuard::enter(self.others_leave.as_deref());
            match target {
                CommitTarget::SplitPde { pd_entry, pde_val } => {
                    *pd_entry = pde_val;
                }
                CommitTarget::LeafPt(pt) => {
                    for (&page, &to) in pages_buf[..count].iter().zip(&dst_hpas[..count]) {
                        pt.0[page] = (to & NPT_ADDR_MASK) | NPT_TABLE_FLAGS;
                    }
                }
            }
            for (&page, &to) in pages_buf[..count].iter().zip(&dst_hpas[..count]) {
                self.mem_table.set_page_hpa(piece, page, to);
            }
            fence(Ordering::SeqCst);
            self.cow_faults += 1;
        }
        Ok(())
    }
}
