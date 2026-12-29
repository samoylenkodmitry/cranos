use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{Ordering, fence};
use cranos_runtime::vtx_ept::{
    EPT_ADDR_MASK_4K, EPT_PRESENT_MASK, EPTP_ENABLE_AD_BITS, EptMemoryType, EptPlan,
    VmxCapabilities, build_eptp, encode_ept_table_entry, split_ept_2m_leaf_into_4k,
};

use super::super::vmx_ops::{AlignedPage4K, MAX_EPT_TABLE_PAGES, alloc_zeroed_page_4k};

/// Owned 4-level Intel EPT paging hierarchy supporting mixed 2 MiB and 4 KiB leaf mappings.
///
/// Every dynamically allocated PML4/PDPT/PD/PT 4 KiB page is owned by this struct and
/// automatically freed when dropped (after the caller exits VMX / invalidates EPT).
#[allow(dead_code)]
pub struct EptTable {
    pub(in crate::vtx) pml4: Box<AlignedPage4K>,
    pub(in crate::vtx) pages: BTreeMap<u64, Box<AlignedPage4K>>,
    pub(in crate::vtx) eptp: u64,
    pub(in crate::vtx) allow_2m: bool,
    pub(in crate::vtx) allow_execute_only: bool,
    pub(in crate::vtx) ad_supported: bool,
    pub(in crate::vtx) invept_single_context: bool,
    pub(in crate::vtx) invept_all_context: bool,
    pub(in crate::vtx) lazy_splits_2m_to_4k: usize,
}

#[allow(dead_code)]
impl EptTable {
    /// Allocates an empty 4-level Intel EPT root table configured from validated hardware `caps`.
    pub fn new(caps: &VmxCapabilities) -> Result<Self, String> {
        if !caps.ept_supported || !caps.ept_4level_walk || !caps.ept_wb {
            return Err(String::from(
                "CPU lacks mandatory 4-level Write-Back Intel EPT support",
            ));
        }
        let pml4 = alloc_zeroed_page_4k("EPT PML4")?;
        let root_pa = pml4.as_ref() as *const AlignedPage4K as u64;
        let eptp = build_eptp(root_pa, EptMemoryType::WriteBack, caps.ept_ad_flags)
            .map_err(|err| format!("failed to build EPTP for {root_pa:#x}: {err:?}"))?;
        Ok(Self {
            pml4,
            pages: BTreeMap::new(),
            eptp,
            allow_2m: caps.ept_2m_pages,
            allow_execute_only: caps.ept_execute_only,
            ad_supported: caps.ept_ad_flags,
            invept_single_context: caps.invept_single_context,
            invept_all_context: caps.invept_all_context,
            lazy_splits_2m_to_4k: 0,
        })
    }

    /// Allocates and populates a 4-level Intel EPT hierarchy from a validated [`EptPlan`].
    pub fn from_plan(caps: &VmxCapabilities, plan: &EptPlan) -> Result<Self, String> {
        let mut table = Self::new(caps)?;
        for &span in plan.spans() {
            table.map_span(span)?;
        }
        fence(Ordering::SeqCst);
        Ok(table)
    }

    /// Physical address of the 4 KiB-aligned EPT PML4 root page.
    pub fn root_pa(&self) -> u64 {
        self.pml4.as_ref() as *const AlignedPage4K as u64
    }

    /// Ready-to-program 64-bit `EPTP` value for `VmcsField::EptPointer`.
    pub fn eptp(&self) -> u64 {
        self.eptp
    }

    /// Returns `true` when hardware EPT Accessed/Dirty tracking is enabled in `EPTP[6]`.
    pub fn ad_enabled(&self) -> bool {
        (self.eptp & EPTP_ENABLE_AD_BITS) != 0
    }

    /// Enables hardware EPT Accessed/Dirty tracking (`EPTP[6]`) when supported by this CPU.
    /// Returns `Ok(true)` if enabled, or `Ok(false)` when hardware lacks EPT A/D support.
    pub fn enable_ad_bits(&mut self) -> Result<bool, String> {
        if !self.ad_supported {
            return Ok(false);
        }
        self.eptp |= EPTP_ENABLE_AD_BITS;
        Ok(true)
    }

    /// Total number of owned 4 KiB EPT paging-structure pages (including PML4).
    pub fn table_page_count(&self) -> usize {
        1 + self.pages.len()
    }

    pub(in crate::vtx) fn alloc_child_table(&mut self) -> Result<u64, String> {
        if self.table_page_count() >= MAX_EPT_TABLE_PAGES {
            return Err(format!(
                "EPT table page budget exhausted ({MAX_EPT_TABLE_PAGES} pages)"
            ));
        }
        let page = alloc_zeroed_page_4k("EPT child table")?;
        let pa = page.as_ref() as *const AlignedPage4K as u64;
        self.pages.insert(pa, page);
        Ok(pa)
    }

    pub(in crate::vtx) fn read_entry(&self, table_pa: u64, idx: usize) -> u64 {
        if table_pa == self.root_pa() {
            self.pml4.0[idx]
        } else {
            self.pages.get(&table_pa).map_or(0, |p| p.0[idx])
        }
    }

    pub(in crate::vtx) fn write_entry(&mut self, table_pa: u64, idx: usize, val: u64) {
        if table_pa == self.root_pa() {
            self.pml4.0[idx] = val;
        } else if let Some(page) = self.pages.get_mut(&table_pa) {
            page.0[idx] = val;
        }
    }

    pub(in crate::vtx) fn find_pd_slot(&self, gpa: u64) -> Option<(u64, usize)> {
        let pml4_idx = ((gpa >> 39) & 0x1FF) as usize;
        let pml4e = self.pml4.0[pml4_idx];
        if (pml4e & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        let pdpt_pa = pml4e & EPT_ADDR_MASK_4K;
        let pdpt_idx = ((gpa >> 30) & 0x1FF) as usize;
        let pdpte = self.read_entry(pdpt_pa, pdpt_idx);
        if (pdpte & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        let pd_pa = pdpte & EPT_ADDR_MASK_4K;
        let pd_idx = ((gpa >> 21) & 0x1FF) as usize;
        Some((pd_pa, pd_idx))
    }

    pub(in crate::vtx) fn ensure_pd_slot(&mut self, gpa: u64) -> Result<(u64, usize), String> {
        let pml4_idx = ((gpa >> 39) & 0x1FF) as usize;
        let pdpt_pa = {
            let pml4e = self.pml4.0[pml4_idx];
            if (pml4e & EPT_PRESENT_MASK) != 0 {
                pml4e & EPT_ADDR_MASK_4K
            } else {
                let pa = self.alloc_child_table()?;
                let entry = encode_ept_table_entry(pa)
                    .map_err(|err| format!("invalid EPT PDPT PA {pa:#x}: {err:?}"))?;
                self.pml4.0[pml4_idx] = entry;
                pa
            }
        };

        let pdpt_idx = ((gpa >> 30) & 0x1FF) as usize;
        let pd_pa = {
            let pdpte = self.read_entry(pdpt_pa, pdpt_idx);
            if (pdpte & EPT_PRESENT_MASK) != 0 {
                pdpte & EPT_ADDR_MASK_4K
            } else {
                let pa = self.alloc_child_table()?;
                let entry = encode_ept_table_entry(pa)
                    .map_err(|err| format!("invalid EPT PD PA {pa:#x}: {err:?}"))?;
                self.write_entry(pdpt_pa, pdpt_idx, entry);
                pa
            }
        };

        let pd_idx = ((gpa >> 21) & 0x1FF) as usize;
        Ok((pd_pa, pd_idx))
    }

    pub(in crate::vtx) fn split_2m_leaf(
        &mut self,
        pd_pa: u64,
        pd_idx: usize,
        leaf_2m: u64,
    ) -> Result<u64, String> {
        let split_entries = split_ept_2m_leaf_into_4k(leaf_2m)
            .map_err(|err| format!("invalid 2 MiB EPT leaf {leaf_2m:#x}: {err:?}"))?;
        let pt_pa = self.alloc_child_table()?;
        if let Some(pt_page) = self.pages.get_mut(&pt_pa) {
            pt_page.0.copy_from_slice(&split_entries);
        }
        let pd_entry = encode_ept_table_entry(pt_pa)
            .map_err(|err| format!("invalid split EPT PT PA {pt_pa:#x}: {err:?}"))?;
        self.write_entry(pd_pa, pd_idx, pd_entry);
        self.lazy_splits_2m_to_4k = self.lazy_splits_2m_to_4k.saturating_add(1);
        Ok(pt_pa)
    }
}

impl Drop for EptTable {
    fn drop(&mut self) {
        self.pml4.0.fill(0);
        self.pages.clear();
        fence(Ordering::SeqCst);
    }
}
