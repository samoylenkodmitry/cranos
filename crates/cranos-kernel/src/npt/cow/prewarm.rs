use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::page_copies::{PAGES, PageCopies, PageSet};

use super::super::construct::NptTable;
use super::super::pages::{
    CopyRun, NPT_ADDR_MASK, NPT_DIRTY, NPT_PS_HUGE, NPT_TABLE_FLAGS, NptPage, coalesce_page_runs,
    copy_run_nt_unfenced, nt_store_fence,
};
use super::helpers::build_split_ro_pt;

impl NptTable {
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
}
