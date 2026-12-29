use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::kernel_core_npt_fat32_hotpath::InlineKeySet;
use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    fmt_npt_diff_pages_limit_err, fmt_npt_invalid_dynamic_range_err, fmt_npt_live_pages_limit_err,
    fmt_npt_range_overlaps_ram_err, fmt_npt_span_too_many_err,
};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::npt_unmap_2m_batch_run;
use cranos_runtime::npt_plan::{NptDiff, NptPageSize, NptSpan, PAGE_2M, PAGE_4K};

use super::construct::NptTable;
use super::pages::{
    MAX_CANONICAL_GPA, MAX_DIFF_TABLE_PAGES, MAX_LIVE_TABLE_PAGES, NPT_ADDR_MASK, NPT_PRESENT,
    NPT_PS_HUGE, NptPage, alloc_zeroed_page,
};

impl NptTable {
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

        self.with_others_commit(|this| -> Result<(), String> {
            if !diff.unmap_guest_ranges.is_empty() {
                for range in &diff.unmap_guest_ranges {
                    this.unmap_range(range.start..range.end, Some(&mut pool))?;
                }
                fence(Ordering::SeqCst);
                flush_tlb();
                this.old_pages.clear();
            }

            if !diff.map_spans.is_empty() {
                for &span in &diff.map_spans {
                    this.map_span(span, Some(&mut pool))?;
                }
                fence(Ordering::SeqCst);
                flush_tlb();
                this.old_pages.clear();
            }

            Ok(())
        })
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
}
