use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::{AtomicU64, Ordering, fence};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::{
    EPT_ACCESSED_BIT, EPT_ADDR_MASK_4K, EPT_DIRTY_BIT, EPT_PRESENT_MASK, EPT_PS_2M_BIT,
    EptDirtySummary, ept_entry_is_accessed, ept_entry_is_dirty, ept_entry_make_read_only,
};

use super::super::vmx_ops::{InveptKind, invept};
use super::EptTable;

#[allow(dead_code)]
impl EptTable {
    /// Walks all active EPT leaves, atomically clears Accessed/Dirty flags, collects dirty GPAs,
    /// and optionally issues single-context `INVEPT` when dirty pages were cleared.
    pub fn harvest_dirty_pages(&mut self, flush_invept: bool) -> Result<EptDirtySummary, String> {
        let mut summary = EptDirtySummary::default();
        let mut pdpts = Vec::new();
        for (pml4_idx, &pml4e) in self.pml4.0.iter().enumerate() {
            if (pml4e & EPT_PRESENT_MASK) != 0 {
                pdpts.push(((pml4_idx as u64) << 39, pml4e & EPT_ADDR_MASK_4K));
            }
        }

        let mut pds = Vec::new();
        for (pml4_base, pdpt_pa) in pdpts {
            if let Some(pdpt) = self.pages.get(&pdpt_pa) {
                for (pdpt_idx, &pdpte) in pdpt.0.iter().enumerate() {
                    if (pdpte & EPT_PRESENT_MASK) != 0 {
                        pds.push((
                            pml4_base | ((pdpt_idx as u64) << 30),
                            pdpte & EPT_ADDR_MASK_4K,
                        ));
                    }
                }
            }
        }

        let clear_mask = !(EPT_ACCESSED_BIT | EPT_DIRTY_BIT);
        let mut pts = Vec::new();
        for (pd_base, pd_pa) in pds {
            if let Some(pd) = self.pages.get_mut(&pd_pa) {
                for (pd_idx, slot) in pd.0.iter_mut().enumerate() {
                    let raw = *slot;
                    if (raw & EPT_PRESENT_MASK) == 0 {
                        continue;
                    }
                    let entry_gpa = pd_base | ((pd_idx as u64) << 21);
                    if (raw & EPT_PS_2M_BIT) != 0 {
                        let prev = unsafe {
                            AtomicU64::from_ptr(slot as *mut u64)
                                .fetch_and(clear_mask, Ordering::AcqRel)
                        };
                        if ept_entry_is_accessed(prev) {
                            summary.accessed_2m_count += 1;
                        }
                        if ept_entry_is_dirty(prev) {
                            summary.dirty_2m_gpas.push(entry_gpa);
                        }
                    } else {
                        pts.push((entry_gpa, raw & EPT_ADDR_MASK_4K));
                    }
                }
            }
        }

        for (pt_base, pt_pa) in pts {
            if let Some(pt) = self.pages.get_mut(&pt_pa) {
                for (pt_idx, slot) in pt.0.iter_mut().enumerate() {
                    let raw = *slot;
                    if (raw & EPT_PRESENT_MASK) == 0 {
                        continue;
                    }
                    let prev = unsafe {
                        AtomicU64::from_ptr(slot as *mut u64)
                            .fetch_and(clear_mask, Ordering::AcqRel)
                    };
                    if ept_entry_is_accessed(prev) {
                        summary.accessed_4k_count += 1;
                    }
                    if ept_entry_is_dirty(prev) {
                        summary
                            .dirty_4k_gpas
                            .push(pt_base | ((pt_idx as u64) << 12));
                    }
                }
            }
        }

        fence(Ordering::SeqCst);
        if flush_invept && !summary.is_empty() {
            if self.invept_single_context {
                unsafe { invept(InveptKind::SingleContext, self.eptp) }
                    .map_err(|err| format!("INVEPT(single) after dirty harvest failed: {err:?}"))?;
            } else if self.invept_all_context {
                unsafe { invept(InveptKind::AllContext, 0) }
                    .map_err(|err| format!("INVEPT(all) after dirty harvest failed: {err:?}"))?;
            }
        }
        Ok(summary)
    }

    /// Marks every present EPT leaf overlapping `gpa_range` read-only (`W = 0`) for Copy-on-Write
    /// snapshot protection, splitting any partially-covered 2 MiB leaves into 4 KiB leaves first.
    /// Returns the number of modified leaf entries.
    pub fn set_read_only_for_cow(&mut self, gpa_range: Range<u64>) -> Result<usize, String> {
        if gpa_range.start >= gpa_range.end
            || !gpa_range.start.is_multiple_of(PAGE_4K)
            || !gpa_range.end.is_multiple_of(PAGE_4K)
        {
            return Err(format!(
                "invalid CoW EPT range [{:#x}..{:#x})",
                gpa_range.start, gpa_range.end
            ));
        }
        let mut modified = 0usize;
        let mut gpa = gpa_range.start;
        while gpa < gpa_range.end {
            let next_2m = (gpa & !(PAGE_2M - 1)).saturating_add(PAGE_2M);
            let Some((pd_pa, pd_idx)) = self.find_pd_slot(gpa) else {
                gpa = next_2m;
                continue;
            };
            let pde = self.read_entry(pd_pa, pd_idx);
            if (pde & EPT_PRESENT_MASK) == 0 {
                gpa = next_2m;
                continue;
            }
            if (pde & EPT_PS_2M_BIT) != 0 {
                if gpa.is_multiple_of(PAGE_2M) && gpa + PAGE_2M <= gpa_range.end {
                    if let Some(ro) = ept_entry_make_read_only(pde)
                        && ro != pde
                    {
                        self.write_entry(pd_pa, pd_idx, ro);
                        modified += 1;
                    }
                    gpa += PAGE_2M;
                    continue;
                }
                self.split_2m_leaf(pd_pa, pd_idx, pde)?;
            }
            let pt_pa = self.read_entry(pd_pa, pd_idx) & EPT_ADDR_MASK_4K;
            let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
            let pte = self.read_entry(pt_pa, pt_idx);
            if let Some(ro) = ept_entry_make_read_only(pte)
                && ro != pte
            {
                self.write_entry(pt_pa, pt_idx, ro);
                modified += 1;
            }
            gpa += PAGE_4K;
        }
        fence(Ordering::SeqCst);
        Ok(modified)
    }
}
