use alloc::format;
use alloc::string::String;
use core::sync::atomic::{Ordering, fence};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::{
    EPT_ADDR_MASK_2M, EPT_ADDR_MASK_4K, EPT_PRESENT_MASK, EPT_PS_2M_BIT, EptPageSize, EptSpan,
    encode_ept_table_entry,
};
use cranos_runtime::vtx_smp_huge::{EPT_4K_PER_2M, VtxEptHugepageStats};

use super::EptTable;

#[allow(dead_code)]
impl EptTable {
    /// Splits a present 2 MiB EPT leaf at 2 MiB-aligned `gpa` into 512 equivalent 4 KiB leaves,
    /// preserving permissions, memory type, ignore-PAT, and Accessed/Dirty bits.
    /// Returns `Ok(true)` if a 2 MiB leaf was split, or `Ok(false)` if already 4 KiB / unmapped.
    pub fn split_2m_page(&mut self, gpa: u64) -> Result<bool, String> {
        if !gpa.is_multiple_of(PAGE_2M) {
            return Err(format!("EPT 2 MiB split GPA {gpa:#x} is not 2 MiB aligned"));
        }
        let Some((pd_pa, pd_idx)) = self.find_pd_slot(gpa) else {
            return Ok(false);
        };
        let pde = self.read_entry(pd_pa, pd_idx);
        if (pde & EPT_PRESENT_MASK) == 0 || (pde & EPT_PS_2M_BIT) == 0 {
            return Ok(false);
        }
        self.split_2m_leaf(pd_pa, pd_idx, pde)?;
        fence(Ordering::SeqCst);
        Ok(true)
    }

    /// Walks the active 4-level EPT hierarchy and returns exact 2 MiB hugepage, split-PT, and
    /// 4 KiB leaf statistics for `ram_bytes` guest RAM with `cow_4k_pages` private CoW copies.
    pub fn hugepage_stats(&self, ram_bytes: u64, cow_4k_pages: usize) -> VtxEptHugepageStats {
        let mut huge_2m_leaves = 0usize;
        let mut split_pt_pages = 0usize;
        for &pml4e in &self.pml4.0 {
            if (pml4e & EPT_PRESENT_MASK) == 0 {
                continue;
            }
            let pdpt_pa = pml4e & EPT_ADDR_MASK_4K;
            let Some(pdpt) = self.pages.get(&pdpt_pa) else {
                continue;
            };
            for &pdpte in &pdpt.0 {
                if (pdpte & EPT_PRESENT_MASK) == 0 {
                    continue;
                }
                let pd_pa = pdpte & EPT_ADDR_MASK_4K;
                let Some(pd) = self.pages.get(&pd_pa) else {
                    continue;
                };
                for &pde in &pd.0 {
                    if (pde & EPT_PRESENT_MASK) == 0 {
                        continue;
                    }
                    if (pde & EPT_PS_2M_BIT) != 0 {
                        huge_2m_leaves += 1;
                    } else {
                        split_pt_pages += 1;
                    }
                }
            }
        }
        VtxEptHugepageStats {
            ram_bytes,
            huge_2m_leaves,
            leaf_4k_entries: split_pt_pages.saturating_mul(EPT_4K_PER_2M),
            table_pages_4k: self.table_page_count(),
            split_pt_pages,
            cow_4k_pages,
            lazy_splits_2m_to_4k: self.lazy_splits_2m_to_4k,
        }
    }

    /// Installs every leaf entry described by `span` into this 4-level EPT hierarchy.
    pub fn map_span(&mut self, span: EptSpan) -> Result<(), String> {
        if span.page_count == 0 {
            return Err(String::from("cannot map zero-length EPT span"));
        }
        span.permissions
            .validate(self.allow_execute_only)
            .map_err(|err| format!("invalid EPT permissions: {err:?}"))?;
        if matches!(span.page_size, EptPageSize::Page2M) && !self.allow_2m {
            return Err(String::from(
                "2 MiB EPT huge pages are unsupported on this CPU",
            ));
        }
        for idx in 0..span.page_count {
            let gpa = span.guest_gpa + idx * span.page_size.bytes();
            let entry = span
                .leaf_entry(idx)
                .ok_or_else(|| format!("invalid EPT leaf at GPA {gpa:#x}"))?;
            match span.page_size {
                EptPageSize::Page2M => self.install_2m_leaf(gpa, entry)?,
                EptPageSize::Page4K => self.install_4k_leaf(gpa, entry)?,
            }
        }
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Unmaps a single 4 KiB guest physical page, splitting an enclosing 2 MiB leaf if needed.
    /// Returns `true` if a present mapping was cleared.
    pub fn unmap_4k(&mut self, gpa: u64) -> Result<bool, String> {
        if !gpa.is_multiple_of(PAGE_4K) {
            return Err(format!("EPT unmap GPA {gpa:#x} is not 4 KiB aligned"));
        }
        let Some((pd_pa, pd_idx)) = self.find_pd_slot(gpa) else {
            return Ok(false);
        };
        let pde = self.read_entry(pd_pa, pd_idx);
        if (pde & EPT_PRESENT_MASK) == 0 {
            return Ok(false);
        }
        let pt_pa = if (pde & EPT_PS_2M_BIT) != 0 {
            self.split_2m_leaf(pd_pa, pd_idx, pde)?
        } else {
            pde & EPT_ADDR_MASK_4K
        };
        let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
        let prev = self.read_entry(pt_pa, pt_idx);
        if (prev & EPT_PRESENT_MASK) == 0 {
            return Ok(false);
        }
        self.write_entry(pt_pa, pt_idx, 0);
        fence(Ordering::SeqCst);
        Ok(true)
    }

    pub fn unmap_2m(&mut self, gpa: u64) -> Result<bool, String> {
        if !gpa.is_multiple_of(PAGE_2M) {
            return Err(format!("EPT unmap_2m GPA {gpa:#x} is not 2 MiB aligned"));
        }
        let Some((pd_pa, pd_idx)) = self.find_pd_slot(gpa) else {
            return Ok(false);
        };
        let pde = self.read_entry(pd_pa, pd_idx);
        if (pde & EPT_PRESENT_MASK) == 0 {
            return Ok(false);
        }
        self.write_entry(pd_pa, pd_idx, 0);
        fence(Ordering::SeqCst);
        Ok(true)
    }

    /// Walks the 4-level EPT tables for `gpa`, returning the raw leaf entry and page size.
    pub fn lookup_leaf(&self, gpa: u64) -> Option<(u64, EptPageSize)> {
        let (pd_pa, pd_idx) = self.find_pd_slot(gpa)?;
        let pde = self.read_entry(pd_pa, pd_idx);
        if (pde & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        if (pde & EPT_PS_2M_BIT) != 0 {
            return Some((pde, EptPageSize::Page2M));
        }
        let pt_pa = pde & EPT_ADDR_MASK_4K;
        let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
        let pte = self.read_entry(pt_pa, pt_idx);
        if (pte & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        Some((pte, EptPageSize::Page4K))
    }

    pub fn translate_gpa(&self, gpa: u64) -> Option<u64> {
        let (entry, size) = self.lookup_leaf(gpa)?;
        let hpa = match size {
            EptPageSize::Page2M => (entry & EPT_ADDR_MASK_2M) | (gpa & (PAGE_2M - 1)),
            EptPageSize::Page4K => (entry & EPT_ADDR_MASK_4K) | (gpa & (PAGE_4K - 1)),
        };
        Some(hpa)
    }

    pub(in crate::vtx) fn install_2m_leaf(&mut self, gpa: u64, entry: u64) -> Result<(), String> {
        if !gpa.is_multiple_of(PAGE_2M) {
            return Err(format!("2 MiB EPT GPA {gpa:#x} is not aligned"));
        }
        let (pd_pa, pd_idx) = self.ensure_pd_slot(gpa)?;
        let prev = self.read_entry(pd_pa, pd_idx);
        if (prev & EPT_PRESENT_MASK) != 0 && (prev & EPT_PS_2M_BIT) == 0 {
            let old_pt_pa = prev & EPT_ADDR_MASK_4K;
            self.write_entry(pd_pa, pd_idx, entry);
            self.pages.remove(&old_pt_pa);
        } else {
            self.write_entry(pd_pa, pd_idx, entry);
        }
        Ok(())
    }

    pub(in crate::vtx) fn install_4k_leaf(&mut self, gpa: u64, entry: u64) -> Result<(), String> {
        if !gpa.is_multiple_of(PAGE_4K) {
            return Err(format!("4 KiB EPT GPA {gpa:#x} is not aligned"));
        }
        let (pd_pa, pd_idx) = self.ensure_pd_slot(gpa)?;
        let pde = self.read_entry(pd_pa, pd_idx);
        let pt_pa = if (pde & EPT_PRESENT_MASK) == 0 {
            let pa = self.alloc_child_table()?;
            let pd_entry = encode_ept_table_entry(pa)
                .map_err(|err| format!("invalid EPT PT PA {pa:#x}: {err:?}"))?;
            self.write_entry(pd_pa, pd_idx, pd_entry);
            pa
        } else if (pde & EPT_PS_2M_BIT) != 0 {
            self.split_2m_leaf(pd_pa, pd_idx, pde)?
        } else {
            pde & EPT_ADDR_MASK_4K
        };
        let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
        self.write_entry(pt_pa, pt_idx, entry);
        Ok(())
    }
}
