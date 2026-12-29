use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::{AtomicU64, Ordering, fence};

use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    fmt_npt_cow_frame_align_err, fmt_npt_untracked_table_page_err,
};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::page_change;
use cranos_runtime::page_copies::{PAGES, PageCopies, PageSet, Step};

use super::construct::NptTable;
use super::pages::{
    CopyRun, NO_MEMORY, NPT_ADDR_MASK, NPT_DIRTY, NPT_PRESENT, NPT_PS_HUGE, NPT_TABLE_FLAGS,
    NPT_USER, NPT_WRITABLE, NptPage, alloc_page_filled, coalesce_page_runs, copy_page,
    copy_page_2m, copy_page_runs, copy_run_nt_unfenced, nt_store_fence,
};

#[inline]
fn split_pde_4k_flags(pde: u64) -> u64 {
    let mut flags_4k = pde & (NPT_PRESENT | NPT_WRITABLE | NPT_USER | (1 << 3) | (1 << 4));
    if (pde & (1 << 12)) != 0 {
        flags_4k |= 1 << 7;
    }
    flags_4k
}

fn build_split_ro_pt(pde: u64) -> Result<Box<NptPage>, String> {
    let base_hpa = pde & 0x000F_FFFF_FFE0_0000;
    let flags_4k = split_pde_4k_flags(pde);
    alloc_page_filled(|slot| (base_hpa + (slot as u64) * PAGE_4K) | flags_4k)
}

impl NptTable {
    pub(super) fn copy_pages(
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
                self.with_others_commit(|this| this.copy_piece(piece, gpa, alloc_frame, flush_tlb))
            }
            Step::Copy(pages) => {
                self.copy_range_two_phase(piece, gpa, pages, alloc_frame)?;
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
        if !self.mem_table.is_split(piece)
            && let Some(src_hpa) = self.cow_source_hpa(gpa)
        {
            unsafe {
                copy_page_2m(to, src_hpa);
            }
        } else {
            for page in 0..PAGES {
                copy_page(&self.mem_table, piece, page, to + page as u64 * PAGE_4K)?;
            }
        }
        let mem_table = &self.mem_table;
        if let Some(small) = self.small.as_mut() {
            small.joined(piece, |page| mem_table.page_hpa(piece, page));
        }
        self.commit_cow_frame(gpa, to, flush_tlb)
    }

    // Two-phase CoW for `Step::Copy(range)`: every page in `range` is guaranteed read-only in
    // the shared snapshot, so frame allocation, split-PT preparation, and all page copies run
    // BEFORE `others_leave()`. Sibling vCPUs stall only for the ~50 ns PTE + `GuestMemTable` commit.
    fn copy_range_two_phase(
        &mut self,
        piece: usize,
        gpa: u64,
        range: Range<usize>,
        alloc_frame: impl FnOnce() -> Option<u64>,
    ) -> Result<(), String> {
        const NO_TABLE: &str = "internal NPT error: no table of the copies";
        let count = range.len();
        debug_assert!(count > 0 && count <= PageCopies::LONGEST);
        let start = gpa & !(PAGE_2M - 1);
        let i2 = ((gpa >> 21) & 511) as usize;
        // Phase 1 (fallible allocations & immutable RO copies) runs while sibling vCPUs keep executing.
        let pd_pa = self.ensure_pd_pa(start, None)?;
        let pde = self.page_mut(pd_pa)?[i2];
        let mut pending_pt = if (pde & NPT_PRESENT) != 0 && (pde & NPT_PS_HUGE) == 0 {
            None
        } else {
            Some(build_split_ro_pt(pde)?)
        };
        let mut src_hpas = [0u64; PageCopies::LONGEST];
        for (dst_slot, page) in src_hpas[..count].iter_mut().zip(range.clone()) {
            *dst_slot = self
                .mem_table
                .page_hpa(piece, page)
                .ok_or("internal NPT error: a shared page has no place")?;
        }
        let mut dst_hpas = [0u64; PageCopies::LONGEST];
        let mut took_frame = false;
        let counted = || alloc_frame().inspect(|_| took_frame = true);
        let claimed = self.small.as_mut().ok_or(NO_TABLE)?.reserve_and_take_range(
            piece,
            range.clone(),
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
        // Phase 2: pause sibling vCPUs only for the PTE publication + fence.
        self.with_others_commit(|this| -> Result<(), String> {
            if let Some(mut pt) = pending_pt.take() {
                for (page, &to) in range.clone().zip(&dst_hpas[..count]) {
                    pt.0[page] = (to & NPT_ADDR_MASK) | NPT_TABLE_FLAGS;
                }
                let pt_pa = (&*pt as *const NptPage) as u64;
                this.pages.insert(pt_pa, pt);
                this.page_mut(pd_pa)?[i2] = pt_pa | NPT_TABLE_FLAGS;
            } else {
                let pt_pa = pde & NPT_ADDR_MASK;
                let pt = this
                    .pages
                    .get_mut(&pt_pa)
                    .ok_or_else(|| fmt_npt_untracked_table_page_err(pt_pa))?;
                for (page, &to) in range.clone().zip(&dst_hpas[..count]) {
                    pt.0[page] = (to & NPT_ADDR_MASK) | NPT_TABLE_FLAGS;
                }
            }
            for (page, &to) in range.zip(&dst_hpas[..count]) {
                this.mem_table.set_page_hpa(piece, page, to);
            }
            fence(Ordering::SeqCst);
            this.cow_faults += 1;
            Ok(())
        })
    }

    pub fn prepare_copy_before_start(
        &mut self,
        known: &PageSet,
        mut alloc_frame: impl FnMut() -> Option<u64>,
    ) -> Vec<CopyRun> {
        let mut new_pts: Vec<(u64, Box<NptPage>)> = Vec::new();
        let mut runs: Vec<CopyRun> = Vec::new();
        let mut failed = false;
        let mut page_hpas = [0u64; PAGES];
        let mut cached_pd: Option<(u64, u64)> = None;

        known.visit_pieces(|piece, bits| {
            if failed {
                return;
            }
            let gpa = self.piece_gpa(piece);
            if self.small.is_none() || !self.is_cow_gpa(gpa) {
                return;
            }
            let page_count: usize = bits.iter().map(|w| w.count_ones() as usize).sum();
            if page_count == 0 {
                return;
            }
            let start = gpa & !(PAGE_2M - 1);
            let pd_slot = start >> 30;
            let pd_pa = if let Some((slot, pa)) = cached_pd
                && slot == pd_slot
            {
                pa
            } else {
                let Ok(pa) = self.ensure_pd_pa(start, None) else {
                    failed = true;
                    return;
                };
                cached_pd = Some((pd_slot, pa));
                pa
            };
            let i2 = ((gpa >> 21) & 511) as usize;
            if page_count > PageCopies::MANY {
                if self.mem_table.is_split(piece) {
                    if self
                        .copy_piece(piece, gpa, &mut alloc_frame, || {})
                        .is_err()
                    {
                        failed = true;
                    }
                    return;
                }
                let Some(src_hpa) = self.cow_source_hpa(gpa) else {
                    return;
                };
                let Some(to) = alloc_frame() else {
                    failed = true;
                    return;
                };
                if !to.is_multiple_of(PAGE_2M) {
                    failed = true;
                    return;
                }
                self.copy_frames += 1;
                runs.push(CopyRun {
                    src: src_hpa,
                    dst: to,
                    len: PAGE_2M as usize,
                });
                let mem_table = &self.mem_table;
                if let Some(small) = self.small.as_mut() {
                    small.joined(piece, |page| mem_table.page_hpa(piece, page));
                }
                if let Ok(pd) = self.page_mut(pd_pa) {
                    pd[i2] = (to & NPT_ADDR_MASK) | NPT_TABLE_FLAGS | NPT_PS_HUGE;
                } else {
                    failed = true;
                    return;
                }
                self.mem_table.set_chunk_hpa(piece, to);
                if let Some(ref cbm) = self.cow_shared {
                    cbm.clear_chunk_mapped(piece);
                }
                self.cow_faults = self.cow_faults.saturating_add(1);
                return;
            }
            let Some(src_base) = self.mem_table.chunk_hpa(piece) else {
                return;
            };
            let Ok(pde) = self.page_mut(pd_pa).map(|pd| pd[i2]) else {
                failed = true;
                return;
            };
            let Ok(mut pt) = build_split_ro_pt(pde) else {
                failed = true;
                return;
            };
            for (slot, dst) in page_hpas.iter_mut().enumerate() {
                *dst = src_base + (slot as u64) * PAGE_4K;
            }
            let mut took_frame = false;
            let counted = || alloc_frame().inspect(|_| took_frame = true);
            let claimed = self.small.as_mut().is_some_and(|small| {
                small.reserve_and_claim_piece(piece, bits, page_count, counted, &mut page_hpas)
            });
            self.copy_frames += u64::from(took_frame);
            if !claimed {
                failed = true;
                return;
            }
            // Coalesce contiguous `(src, dst)` runs and update RW PTEs; caller copies the
            // disjoint runs sequentially or across parallel cores before starting vCPUs.
            let mut copy_pairs = [(0u64, 0u64); PageCopies::MANY];
            let mut n_pairs = 0usize;
            for (wi, &word) in bits.iter().enumerate() {
                let mut w = word;
                let base = wi * 64;
                while w != 0 {
                    let page = base + w.trailing_zeros() as usize;
                    w &= w - 1;
                    let src = src_base + (page as u64) * PAGE_4K;
                    let dst = page_hpas[page];
                    pt.0[page] = (dst & NPT_ADDR_MASK) | NPT_TABLE_FLAGS;
                    copy_pairs[n_pairs] = (src, dst);
                    n_pairs += 1;
                }
            }
            coalesce_page_runs(copy_pairs[..n_pairs].iter().copied(), |run| runs.push(run));
            if !self.mem_table.split_chunk_with_pages(piece, &page_hpas) {
                failed = true;
                return;
            }
            let pt_pa = (&*pt as *const NptPage) as u64;
            if let Ok(pd) = self.page_mut(pd_pa) {
                pd[i2] = pt_pa | NPT_TABLE_FLAGS;
            }
            new_pts.push((pt_pa, pt));
            self.cow_faults += 1;
        });

        self.pages.extend_and_sort(new_pts);
        runs
    }

    pub fn copy_before_start(&mut self, known: &PageSet, alloc_frame: impl FnMut() -> Option<u64>) {
        let runs = self.prepare_copy_before_start(known, alloc_frame);
        if !runs.is_empty() {
            for run in runs {
                unsafe { copy_run_nt_unfenced(run) };
            }
            nt_store_fence();
            fence(Ordering::SeqCst);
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
        let mut cached_pd: Option<(u64, &NptPage)> = None;
        let mut in_directory = |piece: usize| -> u64 {
            let gpa = self.piece_gpa(piece);
            let pd_slot = gpa >> 30;
            let pd = if let Some((slot, pd)) = cached_pd
                && slot == pd_slot
            {
                pd
            } else {
                let Some(pd_pa) = self.lookup_pd_pa(gpa) else {
                    return 0;
                };
                let Some(pd) = self.pages.get(&pd_pa) else {
                    return 0;
                };
                cached_pd = Some((pd_slot, pd));
                pd
            };
            // SAFETY: the page lives as long as `self`. The processor of the guest can write into it.
            unsafe { core::ptr::read_volatile(&pd.0[((gpa >> 21) & 511) as usize]) }
        };
        parts.visit_pieces(|piece, bits| {
            let table = in_directory(piece) & NPT_ADDR_MASK;
            let Some(pt) = self.pages.get(&table) else {
                return;
            };
            let mut dirty = [0u64; PAGES / 64];
            for (wi, &word) in bits.iter().enumerate() {
                let mut w = word;
                let base = wi * 64;
                let mut dirty_word = 0u64;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    // SAFETY: the page lives as long as `self`.
                    if unsafe { core::ptr::read_volatile(&pt.0[base + bit]) } & NPT_DIRTY != 0 {
                        dirty_word |= 1u64 << bit;
                    }
                }
                dirty[wi] = dirty_word;
            }
            changed.insert_mask(piece, dirty);
        });
        for &piece in whole {
            if in_directory(piece) & NPT_DIRTY != 0 {
                changed.insert_piece(piece);
            }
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
        // `src_hpa` is an immutable read-only snapshot frame, so the 2 MiB copy runs before
        // pausing sibling vCPUs for the atomic PDE/GuestMemTable swap.
        unsafe {
            copy_page_2m(dst_hpa, src_hpa);
        }
        self.with_others_commit(|this| this.commit_cow_frame(gpa, dst_hpa, flush_tlb))
    }
}
